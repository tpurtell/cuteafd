//! Qwen4-35B-A3B-FP8 (qwen4_moe): the hybrid Qwen backbone (Gated DeltaNet with a QSA
//! full-attention layer every fourth, hyper-connections, PLE) with 256 per-expert FP8
//! routed experts top-8. Placement is the shared `QwenMoe` recipe; serving admission
//! stays refused until its device-measured owners qualify.
use super::qwen::{classify, vision_shape};
use super::{bf16, bf16_or_f32, describe, leaf, require};
use crate::families::qwen4::{moe_fp8::Qwen4MoeFp8, Qwen4Attention, Qwen4Config};
use crate::placement::families::qwen4::moe_experts::PACKAGE;
use crate::plan::checkpoint::Checkpoint;
use crate::plan::family::{ConfigError, ExpertContract, Family, FamilyModel, Hint, RuntimeStatus};
use crate::plan::format::{Encoding, QuantOperand, ScaleEncoding};
use crate::plan::spec::*;

mod placement;
#[cfg(test)]
mod tests;

pub struct Qwen4Moe;
pub static QWEN4_MOE: Qwen4Moe = Qwen4Moe;

/// Prefill and decode capacities of the qwen4moe core and routed programs.
pub const CAPACITIES: [u32; 5] = [64, 128, 2048, 2752, 4096];

/// Prefill wave limits for Qwen4 MoE: up to 4 waves with Spark experts
/// (`3 x 2752` default, plus `1 x 4096`, `2 x 4096`, `4 x 2048`), capped to 1
/// wave when running all-local on RTX.
pub fn prefill_limits(local: bool) -> crate::serving_capacity::prefill_waves::PrefillLimits {
    crate::serving_capacity::prefill_waves::PrefillLimits {
        max_unit_rows: 4096,
        max_waves: if local { 1 } else { crate::serving_capacity::prefill_waves::MAX_WAVES },
        capacities: &CAPACITIES,
        ..Default::default()
    }
}

impl Family for Qwen4Moe {
    fn whole_expert_combine(&self) -> crate::plan::family::WholeExpertCombine {
        crate::plan::family::WholeExpertCombine::RoundRoutedThenAdd
    }
    fn decode_lanes(&self) -> crate::plan::decode_lanes::LaneSupport {
        crate::plan::decode_lanes::LaneSupport::One {
            reason: "Qwen4 MoE prices one decode slot per coordinator; a second lane's step workspaces and \
                Spark decode execution have no measured schedule yet (#744)",
        }
    }
    fn decode_rows(&self) -> crate::plan::decode_rows::DecodeRowSupport {
        crate::plan::decode_rows::DecodeRowSupport::fixed(
            64,
            3,
            "the Qwen4 MoE recipe admits one 64-row decode slot (qwen4moe_*_m64 and 64-row routed programs)",
        )
    }
    fn spark_decode(&self) -> Option<crate::plan::spark_executions::SparkDecode> {
        Some(crate::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn prefill_limits(&self) -> crate::serving_capacity::prefill_waves::PrefillLimits {
        prefill_limits(false)
    }
    fn id(&self) -> &'static str {
        "qwen4_moe"
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Planned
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
        let cfg = Qwen4MoeFp8::configuration(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?;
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
                "hyper-connections {} (low rank {}), indexer budget {}; routed experts {PACKAGE} \
                 (per-expert E4M3 with FP32 128x128 scales, W8A8)",
                cfg.hc_count, cfg.hc_lowrank, cfg.index_budget
            )],
        };
        Ok(Box::new(Model { cfg, spec }))
    }

    fn classify(&self, _spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        classify(name)
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::RoutedExpert => (
                "256 experts top-8 (hidden 2048, intermediate 512, SiLU unclamped) outside the official FP8 storage"
                    .to_string(),
                format!("{PACKAGE} runs per-expert E4M3 with FP32 128x128 scales as W8A8 rank units; serve the \
                    official FP8 publication.")
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native MTP layer (full attention + 256 experts) is not qualified".to_string(),
                "The QwenMoe recipe prices the MTP owners; its device forward and rollback need the hardware \
                 gates of #267."
                    .to_string(),
            ),
            Component::Vision => (
                "Qwen resident BF16 ViT with native-id M-RoPE".to_string(),
                "27 blocks, H1152, merger output H2048; the bundled tower's device encode is unqualified (#779)."
                    .to_string(),
            ),
            Component::MappedTable | Component::TableProjection => (
                "PLE n-gram table outside unscaled E4M3 shards with one BF16 scale".to_string(),
                "qwen4moe_ple_fp8 gathers 16 rows of 128 per token from the preloaded host table.".to_string(),
            ),
            _ => (
                format!("{} tensors in a format other than BF16", component.label()),
                "The qwen4moe coordinator programs take the publication's BF16 core weights.".to_string(),
            ),
        };
        Some(Hint { what, how })
    }
}

struct Model {
    cfg: Qwen4Config,
    spec: ModelSpec,
}

impl FamilyModel for Model {
    /// The QwenMoe recipe owns host admission (the shared Qwen host ledger) and the prefill shape.
    fn contract_admission(&self) -> bool {
        true
    }

    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn placement(&self, input: &crate::plan::PlanInput, report: &mut crate::plan::PlanReport,
        options: &mut crate::plan::layout::LayoutOptions, requested: crate::plan::ExpertPlacement)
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
    fn cache_geometry(&self, options: crate::serving_capacity::CacheOptions)
        -> Result<Option<crate::serving_capacity::FamilyCacheGeometry>, crate::serving_capacity::CacheGeometryError> {
        use crate::serving_capacity::{
            qwen_cache_geometry_rows, qwen_graphs::qwen_cache_geometry_placed_rows, CacheGeometryError,
        };
        if !(1..=2).contains(&options.coordinator_ranks) || options.native_mtp_layers > 1 {
            return Err(CacheGeometryError::Unsupported {
                family: "qwen4_moe",
                what: "supports 1 or 2 coordinator ranks and at most one native MTP layer",
            });
        }
        let mtp = options.native_mtp_layers == 1;
        if options.coordinator_ranks == 1 {
            qwen_cache_geometry_rows(&self.cfg, self.cfg.layers, mtp, options.qwen_kv, 64)
                .map_err(|error| CacheGeometryError::Unsupported {
                    family: "qwen4_moe",
                    what: if error.to_string().contains("kv") { "unsupported Qwen4 MoE KV format" } else { "invalid Qwen4 MoE cache geometry" },
                })
                .map(Some)
        } else {
            // Illustrative balanced midpoint split for budget-free shape reporting;
            // the placement solver searches all contiguous cuts `1..self.cfg.layers`.
            let illustrative_balanced_cut = self.cfg.layers / 2;
            let owners: Vec<_> = (0..self.cfg.layers)
                .map(|layer| usize::from(layer >= illustrative_balanced_cut))
                .collect();
            qwen_cache_geometry_placed_rows(&self.cfg, &owners, mtp, options.qwen_kv, 64)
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
            Component::Speculator | Component::SpeculatorExpert => {
                Err("the native MTP forward is not qualified on device".into())
            }
            Component::Vision => {
                let shape = vision_shape(stem, self.cfg.hidden)
                    .ok_or_else(|| format!("{stem} is not read by the resident Qwen tower"))?;
                require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, ||
                    format!("{stem} needs BF16 {shape:?}, found {}", describe(operand)))
            }
            Component::RoutedExpert => {
                let shape = super::deepseek::routed_shape(stem, self.cfg.hidden, self.cfg.moe_intermediate)
                    .ok_or("not a routed projection (gate/up/down_proj)")?;
                require(operand.logical == shape, || format!("experts are {shape:?}, found {}", describe(operand)))?;
                require(operand.is_fp8_block(128, &[ScaleEncoding::F32]), ||
                    format!("{PACKAGE} runs E4M3 with FP32 128x128 scales; found {}", describe(operand)))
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
        (geometry == cuteafd_core::ExpertGeometry::QWEN4_MOE && operand.is_fp8_block(128, &[ScaleEncoding::F32]))
            .then(|| ExpertContract {
                package: PACKAGE.into(),
                block: 128,
                // Every rank map the package declares; program coverage is the recipe's own gap.
                spark_worlds: crate::plan::experts::TRANSPORT_WORLDS.to_vec(),
                local: Ok("serve-qwen4 (resident qwen4moe:fp8 RTX ranks through the QwenMoe recipe)".into()),
            })
    }
}
