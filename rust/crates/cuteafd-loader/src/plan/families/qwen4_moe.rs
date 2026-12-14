//! Qwen4-35B-A3B (qwen4_moe): the hybrid Qwen backbone (Gated DeltaNet with a QSA
//! full-attention layer every fourth, hyper-connections, PLE) with 256 per-expert routed
//! experts top-8: the official FP8 release (unit-major `qwen4moe:fp8` W8A8), or an MC EXL3
//! quant (MCG, MUL1 or FITQ K4 experts, MCG or MUL1 K2, FITQ SyAv K2/K3 or K2.5, on the shared
//! EXL3 executor) with a BF16 original or K8/K6 compact trellis core view (#610, #619, #631), or the
//! original BF16 keep-list converted to block FP8 at load (fp8-compact, #613). Placement
//! is the shared `QwenMoe` recipe; serving admission stays
//! refused until its device-measured owners qualify.
use super::qwen::{classify, vision_shape};
use super::{bf16, bf16_or_f32, describe, leaf, require};
use crate::families::qwen4::{moe_fp8::{Publication, Qwen4MoeFp8}, Qwen4Attention, Qwen4Config};
use crate::placement::families::qwen4::moe_experts::PACKAGE;
use crate::plan::checkpoint::Checkpoint;
use crate::plan::family::{ConfigError, ExpertContract, Family, FamilyModel, Hint, RuntimeStatus};
use crate::plan::format::{Encoding, QuantOperand, ScaleEncoding};
use crate::plan::spec::*;

mod placement;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod mc_tests;
#[cfg(test)]
mod spark_tests;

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
    // MCQ keeps the two source expert stacks private to original. They are not
    // target projections and the derived FP8 view must leave them in BF16.
    fn fp8_native_tensor(&self, _config: &serde_json::Value, name: &str) -> bool {
        matches!(name, "mtp.layers.0.mlp.experts.gate_up_proj" | "mtp.layers.0.mlp.experts.down_proj")
    }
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
        let cfg = Qwen4MoeFp8::geometry(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?;
        let publication = Qwen4MoeFp8::publication(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?;
        let codebook = (publication == Publication::Exl3).then(|| Qwen4MoeFp8::mc_codebook(&checkpoint.config))
            .transpose().map_err(|e| ConfigError(e.to_string()))?;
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
                    Publication::Exl3 => "MC EXL3 K2/K3/K4 (exl3-qwen4moe packages, BF16 token rows)".into(),
                }
            )],
        };
        Ok(Box::new(Model { cfg, spec, publication, codebook, core_view: checkpoint.core_view(),
            fitq_t2p5: routed_fitq_t2p5(checkpoint) }))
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
                    run per-expert EXL3 K4 (MCG, MUL1 or FITQ), K2 (MCG or MUL1) or FITQ SyAv K2/K3 on the \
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
}

struct Model {
    cfg: Qwen4Config,
    spec: ModelSpec,
    publication: Publication,
    /// An MC checkpoint's EXL3 codebook (routed experts and compact core share it).
    codebook: Option<crate::formats::exl3_storage::Exl3Codebook>,
    /// The selected core view: fixes the keep-list's storage (BF16 at `original`, K8/K6
    /// trellis at `k8-compact`/`k6-compact`).
    core_view: crate::plan::checkpoint::CoreView,
    /// Whether any routed expert stores FITQ t2p5 (#631): its t3 projections then decode in
    /// the t2p5/t3 package, as the expert catalog resolves the checkpoint's tiers.
    fitq_t2p5: bool,
}

/// Whether a target routed-expert trellis header has FITQ t2p5's 40-int16 tile. Only a `.fitq`
/// module takes that width (any other marker refuses it at operand detection). The native MTP
/// layer's experts (`mtp.*`) are a draft stage the expert catalog leaves out of the decoder
/// tiers, so they never select the package either (review #2590).
fn routed_fitq_t2p5(checkpoint: &Checkpoint) -> bool {
    use crate::formats::exl3_storage::{trellis_width, FITQ_T2P5};
    checkpoint.tensors.iter().any(|tensor| tensor.meta.name.strip_suffix(".trellis")
        .is_some_and(|stem| !stem.starts_with("mtp.") && crate::formats::exl3_contract::routed(stem))
        && tensor.meta.shape.last() == Some(&trellis_width(FITQ_T2P5)))
}

impl Model {
    /// The trellis width the selected view stores the keep-list at (`None`: BF16).
    fn compact_width(&self) -> Option<usize> {
        match self.core_view {
            crate::plan::checkpoint::CoreView::K8Compact => Some(8),
            crate::plan::checkpoint::CoreView::K6Compact => Some(6),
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
        -> Option<crate::formats::mapped_preload::MappedPlacement> {
        Some(Qwen4MoeFp8::mapped_ple_headers(checkpoint, &self.cfg).unwrap_or_else(|error| {
            crate::formats::mapped_preload::MappedPlacement {
                reason: format!("Qwen4 MoE PLE headers unverified: {error}"),
                ..Default::default()
            }
        }))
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
            qwen_cache_geometry_rows_for_moe_rht128,
            qwen_graphs::{qwen_cache_geometry_placed_rows, qwen_cache_geometry_placed_rows_bms_candidate},
            CacheGeometryError,
        };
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
                    Publication::Exl3 => mc_routed(operand, self.fitq_t2p5, "MC native MTP experts"),
                }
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
                match self.publication {
                    Publication::Fp8 => require(operand.is_fp8_block(128, &[ScaleEncoding::F32]), ||
                        format!("{PACKAGE} runs E4M3 with FP32 128x128 scales; found {}", describe(operand))),
                    Publication::Exl3 => mc_routed(operand, self.fitq_t2p5, "MC routed experts"),
                }
            }
            // Compact core views (k8-compact, k6-compact): every keep-list projection is one whole
            // EXL3 trellis module at K6 or K8 in the routed experts' codebook.
            _ if operand.exl3_codebook().is_some() => {
                use crate::families::qwen4::core::{compact_core_shape, COMPACT_CORE_WIDTHS};
                let (bits, codebook) = operand.exl3_codebook().expect("trellis operand");
                let shape = compact_core_shape(&self.cfg, stem)
                    .ok_or_else(|| format!("{stem}: outside the Qwen4 MoE trellis core keep-list"))?;
                let declared = self.codebook.ok_or_else(|| format!(
                    "{stem}: a trellis core needs an MC EXL3 checkpoint (the official FP8 core is BF16)"))?;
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
            _ if self.core_view == crate::plan::checkpoint::CoreView::Fp8Compact
                && crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).is_some() => {
                let shape = crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).expect("keep-list stem");
                require(self.codebook.is_some(), || format!("{stem}: CORE_VIEW=fp8-compact needs an MC EXL3 \
                    checkpoint (the official FP8 publication has no fp8-compact view)"))?;
                require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, || format!(
                    "{stem}: CORE_VIEW=fp8-compact converts the BF16 {shape:?} keep-list projection to block FP8; \
                     found {}", describe(operand)))
            }
            // A compact view stores the whole keep-list as trellis: a native operand there is
            // not the view the engine would select.
            _ if self.compact_width().is_some()
                && crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).is_some() => Err(format!(
                "{stem}: CORE_VIEW={} stores this Qwen4 MoE keep-list projection as K{} trellis; found {}",
                self.core_view.name(), self.compact_width().unwrap_or_default(), describe(operand))),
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
            let package = mc_package(bits, codebook, self.fitq_t2p5)?;
            return Some(ExpertContract {
                // Spark ranks take the even worlds of the K4 and FITQ SyAv K2/K3 exl3-qwen4moe
                // packages (1, 2 or 4): no compact storage. MCG/MUL1 K2 and FITQ t2p5 have no
                // Spark layouts yet (#630, #631).
                spark_worlds: crate::plan::experts::spark_worlds(&package, self.cfg.moe_intermediate),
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
                spark_worlds: crate::plan::experts::TRANSPORT_WORLDS.to_vec(),
                local: Ok("serve-qwen4 (resident qwen4moe:fp8 RTX ranks through the QwenMoe recipe)".into()),
            })
    }
}

/// An MC EXL3 routed operand (target or MTP layer) at a width some qwen4moe package decodes
/// ([`mc_package`]); whether the target's package decodes the MTP layer's width is checked
/// where the package is known (`moe_plan::Exl3Experts::with_mtp`).
fn mc_routed(operand: &QuantOperand, fitq_t2p5: bool, what: &str) -> Result<(), String> {
    require(operand.exl3_codebook().is_some_and(|(bits, codebook)| mc_package(bits, codebook, fitq_t2p5).is_some()), || format!(
        "{what} run EXL3 K4/K5 MCG or MUL1 (qwen4moe:exl3-k45[-mul1]), K2 MCG or MUL1 \
         (qwen4moe:exl3-k23[-mul1]), FITQ t4/t6 (qwen4moe:exl3-k46-fitq), FITQ SyAv t2/t3 \
         (qwen4moe:exl3-k23-fitq) or FITQ SyAv t2p5/t3 (qwen4moe:exl3-k2p53-fitq); found {}", describe(operand)))
}

/// The `qwen4moe` routed package decoding an MC expert projection of `bits` in `codebook`,
/// at the decoder tiers the expert catalog resolves from the target layers: K4/K5 MCG or
/// MUL1 (k45), K2 MCG or MUL1 (k23, an empty K3 tier), FITQ t4/t6 (k46), FITQ SyAv t2/t3
/// (k23, #619) and FITQ SyAv t2p5/t3 (k2p53, #631; t3 joins it when the checkpoint's routed
/// experts include t2p5, `fitq_t2p5`). Other widths have no package.
fn mc_package(bits: usize, codebook: crate::Exl3Codebook, fitq_t2p5: bool) -> Option<String> {
    use crate::formats::exl3_storage::FITQ_T2P5;
    use crate::Exl3Codebook::Fitq;
    let tiers = match (bits, codebook) {
        (4 | 5, codebook) if codebook != Fitq => "k45",
        (2, codebook) if codebook != Fitq => "k23",
        (4 | 6, Fitq) => "k46",
        (FITQ_T2P5, Fitq) => "k2p53",
        (3, Fitq) if fitq_t2p5 => "k2p53",
        (2 | 3, Fitq) => "k23",
        _ => return None,
    };
    Some(format!("qwen4moe:exl3-{tiers}{}", codebook.package_suffix()))
}

/// Exact shapes for the 29 non-routed BF16 tensors of Qwen4 MoE's single native
/// MTP layer (`mtp.*` and `mtp.layers.0.*`). Extra layers and unknown stems return `None`.
fn mtp_dense_shape(cfg: &Qwen4Config, stem: &str) -> Option<Vec<usize>> {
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
