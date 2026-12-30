//! Planner-owned launch decisions. Live artifact proof and measured placement
//! remain launcher/runtime responsibilities, not offline identity claims.
use super::{encoder::EncoderPlacement, sidecar::{SparkBlas, SparkSidecarRole}, PlanReport};
use cuteafd_loader_placement::placement::Placement;
use anyhow::{ensure, Context, Result};
use serde::Serialize;

#[derive(Debug, Clone, Default)]
pub struct DeploymentOptions {
    pub rtx_gpus: usize,
    pub peers: Vec<String>,
    pub speculator: String,
    pub admission: AdmissionArgs,
}

/// Preserve the requested spelling for the resolved-config fingerprint, plus
/// the one memory policy (caps, reserves, KV target/min/max) the plan used.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AdmissionArgs {
    pub kv_pool_size: Option<String>,
    pub pool_tokens: Option<u64>,
    pub memory_policy: cuteafd_core::memory_policy::MemoryPolicy,
}

/// Every Spark rank holds a TP slice of every expert of its layers and
/// receives the same canonical request: TP is the expert rank count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Topology {
    pub tp: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SparkRole {
    pub rank: usize,
    pub peer: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SparkRankRoles {
    pub rank: usize,
    pub experts: bool,
    #[serde(default)]
    pub engram: bool,
    pub layers: Vec<u32>,
    pub encoder: Option<EncoderPlacement>,
    pub audio_encoder: Option<EncoderPlacement>,
    pub drafter: Option<EncoderPlacement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecars: Vec<SparkSidecarRole>,
}

/// All Spark owners are selected over the startup TCP protocol after the live solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SparkAdmission {
    CoordinatorAuthoritative,
}

#[derive(Debug, Serialize)]
pub struct ArtifactRequirements {
    /// Exact package-relative directories required on every expert host.
    pub spark_packages: std::collections::BTreeMap<String, Vec<String>>,
    pub verify_live_identity: bool,
    pub verify_resolved_config_fingerprint: bool,
    pub spark_tp_role: Option<String>,
    pub spark_tp_manifest: Option<&'static str>,
    pub require_symbols_verified: bool,
    pub verify_native_library_sha256: bool,
}

#[derive(Debug, Serialize)]
pub struct AsrSizing {
    pub pool_tokens: u32,
    pub native_ledger_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct TtsOwnerBytes {
    pub weights: u64,
    pub kv: u64,
    pub workspace: u64,
    pub graphs: u64,
}

#[derive(Debug, Serialize)]
pub struct TtsSparkSizing {
    pub solo_existing_worker: super::sidecar::SparkSidecarPrice,
    /// Media encoder owns GEMM. TTS still pays for the first Lt plan.
    pub shared_gemm_existing_worker: super::sidecar::SparkSidecarPrice,
    /// Another audio sidecar owns both GEMM and Lt initialization.
    pub shared_blas_existing_worker: super::sidecar::SparkSidecarPrice,
    pub sidecar_only_new_worker: super::sidecar::SparkSidecarPrice,
}

#[derive(Debug, Serialize)]
pub struct TtsSizing {
    pub native_ledger_bytes: u64,
    pub owner_bytes: TtsOwnerBytes,
    pub spark: TtsSparkSizing,
}

/// Retained TP1 owners on one candidate coordinator for the static LFM3 sidecar.
/// The graph reserve includes growth. Load staging retires before primary admission.
#[derive(Debug, Clone, Serialize)]
pub struct Lfm3Sizing {
    pub sms: u32,
    pub pool_tokens: u64,
    pub max_sequences: usize,
    pub prefill_rows: usize,
    pub dflash2: bool,
    /// Per-thread vocabulary handle and shared device initialization still
    /// missing from the primary plan. Both are sampled at runtime.
    pub blas_handle_bytes: u64,
    pub blas_init_bytes: u64,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub workspace_bytes: u64,
    pub graphs_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct DeploymentSpec<'a> {
    pub version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lfm3_sizing: Option<Vec<Lfm3Sizing>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_sizing: Option<AsrSizing>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tts_sizing: Option<TtsSizing>,
    pub family: &'a str,
    pub snapshot: &'a str,
    pub rtx_gpus: usize,
    pub spark_ranks: usize,
    pub spark_expert_world: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay_records: Option<&'static str>,
    pub spark_roles: Vec<SparkRankRoles>,
    pub prefill_unit_rows: u64,
    pub prefill_waves: u64,
    pub decode_lanes: u8,
    pub decode_rows: u32,
    /// Graphs with kernel nodes on more than one coordinator GPU (see `PlanReport`).
    pub cross_device_graph_kernels: bool,
    pub prefill_span_rows: u64,
    /// The reserve the depth cuts (the standard 8192, or the planner's fit
    /// cap below it); launches pass it back.
    pub prefill_reserve_rows: u64,
    pub topology: Topology,
    pub roles: Vec<SparkRole>,
    pub peers: Vec<String>,
    pub speculator: &'a str,
    pub admission: &'a AdmissionArgs,
    pub spark_admission: SparkAdmission,
    pub launch: Option<&'a super::spec::LaunchDescription>,
    pub estimated_placement: Option<&'a Placement>,
    /// Independently placed draft/MTP expert residency (mode, home, layers,
    /// arena bytes, and per-layer unit-map fingerprints), when solved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_experts: Option<&'a cuteafd_loader_placement::placement::DraftExpertPlacement>,
    pub memory_layout: &'a cuteafd_core::memory_layout::MemoryLayout,
    pub encoder: Option<&'a EncoderPlacement>,
    pub audio_encoder: Option<&'a EncoderPlacement>,
    pub encoder_plan_hash: &'a str,
    #[serde(skip_serializing_if = "str::is_empty")]
    pub sidecar_plan_hash: &'a str,
    pub artifact_requirements: ArtifactRequirements,
    pub executable: bool,
    /// Includes release-ready deployments and native-admitted, unqualified WIP runtimes.
    pub wip_launchable: bool,
    /// Keep the full unsupported/tensor diagnostics available to consumers.
    pub report: &'a PlanReport,
}

/// Probe decode binaries only. Short prefill steps also use the decode ladder.
/// The worker checks the separate prefill exports and workspace before mounting weights.
fn routed_spark_layouts(report: &PlanReport, ranks: usize) -> Result<Vec<String>> {
    use cuteafd_loader_placement::plan::fitq_decode::{Policy, RoutedPrograms};
    let decode = report.exl3_decode.as_ref().map_or(Policy::Exact, |decision| decision.decode.routed);
    let layouts = if decode == Policy::Int8 {
        let rows = u64::from(report.decode_rows).max(report.prefill_unit_rows.unwrap_or_default());
        RoutedPrograms::int8_decode_capacities(usize::try_from(rows)?)
            .iter().copied().map(RoutedPrograms::int8_decode_export).collect::<Vec<_>>()
    } else {
        vec!["m1".to_owned()]
    };
    Ok((0..ranks).flat_map(|rank| layouts.iter().map(move |layout| {
        format!("tp{ranks}-rank{rank}/{layout}")
    })).collect())
}

impl<'a> DeploymentSpec<'a> {
    /// Price the DFlash2 vocabulary head once per candidate. Its cuBLAS
    /// handle belongs to the sidecar thread, initialization is device-wide.
    pub fn with_lfm3_sizing(mut self, mut sizes: Vec<Lfm3Sizing>) -> Self {
        use cuteafd_loader_placement::placement::planner::serving::BLAS_INITIALIZATION_OWNER;
        for (rank, size) in sizes.iter_mut().enumerate() {
            if let Some(device) = self.memory_layout.devices.iter().find(|d|
                d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && d.index as usize == rank)
            {
                for owner in &device.items {
                    if owner.group.starts_with(BLAS_INITIALIZATION_OWNER) {
                        size.blas_init_bytes = size.blas_init_bytes.saturating_sub(owner.bytes);
                    }
                }
            }
        }
        self.lfm3_sizing = Some(sizes);
        self
    }

    /// Price the requested pool before the launcher chooses an RTX or Spark rank.
    pub fn with_asr_pool(mut self, pool_tokens: Option<u32>) -> Result<Self> {
        if let Some(pool_tokens) = pool_tokens {
            self.asr_sizing = Some(AsrSizing {
                pool_tokens,
                native_ledger_bytes: super::sidecar::qwen3_asr_native_ledger_bytes(pool_tokens)?,
            });
        }
        Ok(self)
    }

    /// Price `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` from the single Rust ledger
    /// (both RTX owner breakdown and exact SM121 Spark pricing) when enabled.
    pub fn with_tts_sizing(mut self, enabled: bool) -> Result<Self> {
        if enabled {
            let ledger = super::sidecar::qwen3_tts_native_ledger()?;
            ensure!(
                ledger.other_bytes == 0,
                "Qwen3-TTS offline ledger carries forbidden nonzero other_bytes ({})",
                ledger.other_bytes
            );
            let native_ledger_bytes = ledger
                .total_bytes()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let price = |worker, blas| super::sidecar::price_spark_sidecar(
                super::sidecar::SidecarKind::Tts, native_ledger_bytes, worker, blas,
            );
            self.tts_sizing = Some(TtsSizing {
                native_ledger_bytes,
                owner_bytes: TtsOwnerBytes {
                    weights: ledger.weights_bytes,
                    kv: ledger.kv_bytes,
                    workspace: ledger.workspace_bytes,
                    graphs: ledger.graphs_bytes,
                },
                spark: TtsSparkSizing {
                    solo_existing_worker: price(true, SparkBlas::Cold)?,
                    shared_gemm_existing_worker: price(true, SparkBlas::Gemm)?,
                    shared_blas_existing_worker: price(true, SparkBlas::GemmAndLt)?,
                    sidecar_only_new_worker: price(false, SparkBlas::Cold)?,
                },
            });
        }
        Ok(self)
    }

    pub fn from_report(report: &'a PlanReport, options: &'a DeploymentOptions) -> Result<Self> {
        let family = report.family.as_deref().context("deployment requires a recognized family")?;
        let memory_layout = report.memory_layout.as_ref().with_context(|| format!("deployment requires a memory layout: {}",
            report.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; ")))?;
        ensure!((1..=2).contains(&options.rtx_gpus), "deployment requires one or two RTX GPUs");
        let layers = report.spark_expert_layers();
        let ranks = report.spark_expert_world();
        let engram_ranks = if report
            .engram_placement
            .as_ref()
            .is_some_and(|p| p.resolved == cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark)
        {
            if ranks > 0 {
                ranks
            } else {
                report
                    .spark_remote_arena_plan
                    .as_ref()
                    .map(|p| p.per_rank_remaining_bytes.len())
                    .unwrap_or(report.spark_ranks)
            }
        } else {
            0
        };
        let encoder_ranks = report.encoder.as_ref().map_or_else(Vec::new, EncoderPlacement::spark_ranks);
        let audio_ranks = report.audio_encoder.as_ref().map_or_else(Vec::new, EncoderPlacement::spark_ranks);
        let sidecar_ranks = report
            .sidecar_plan
            .as_ref()
            .map_or_else(Vec::new, super::sidecar::SidecarPlan::spark_ranks);
        ensure!(
            sidecar_ranks.iter().all(|&rank| rank < 8),
            "Spark sidecar placement supports at most eight ranks (0..7)"
        );
        let transport_ranks = ranks.max(engram_ranks);
        let physical = encoder_ranks
            .iter()
            .chain(&audio_ranks)
            .chain(&sidecar_ranks)
            .copied()
            .max()
            .map_or(transport_ranks, |r| transport_ranks.max(r + 1));
        let spark_roles = (0..physical).map(|rank| SparkRankRoles { rank,
            experts: rank < ranks,
            engram: rank < engram_ranks,
            layers: if rank < ranks { layers.clone() } else { Vec::new() },
            encoder: encoder_ranks.contains(&rank).then(|| report.encoder.clone()).flatten(),
            audio_encoder: audio_ranks.contains(&rank).then(|| report.audio_encoder.clone()).flatten(),
            // Drafter placement is coordinator-only until a solved Spark owner exists.
            drafter: None,
            sidecars: report
                .sidecar_plan
                .as_ref()
                .map_or_else(Vec::new, |plan| plan.roles_for_rank(rank)),
        }).filter(|role| role.experts || role.engram || role.encoder.is_some()
            || role.audio_encoder.is_some() || role.drafter.is_some() || !role.sidecars.is_empty()).collect::<Vec<_>>();
        let physical = spark_roles.len();
        let exl3 = report.experts.as_ref().is_some_and(|e| e.package.contains("exl3"));
        let topology = Topology { tp: ranks };
        let mut spark_packages = std::collections::BTreeMap::new();
        ensure!(ranks <= 8 && engram_ranks <= 8, "Spark transport supports at most eight ranks");
        if ranks > 0 {
            let experts = report.experts.as_ref().context("Spark deployment requires an expert package")?;
            let intermediate = report.spec.as_ref().and_then(|spec| spec.moe.as_ref())
                .context("Spark deployment requires routed expert geometry")?.intermediate;
            for package in experts.package.split(" + ") {
                let package = package.split_whitespace().next().context("expert package key")?;
                // Ergo workers bind their native Spark programs (ergo_mxfp4,
                // ergo_exl3) from the sealed union PROGRAMS.json; they read no
                // fp8/ or exl3/ package directory.
                if family == "ergo" { continue; }
                if report.fitq2.is_some() {
                    ensure!(
                        experts.spark_worlds.contains(&ranks),
                        "native FITQ 2.0 Spark deployment {package} does not support {ranks} Spark ranks (supported: {:?})",
                        experts.spark_worlds
                    );
                    let (pkg_family, format) = package.split_once(':').context("expert package format")?;
                    let tiers = format.strip_prefix("exl3-").with_context(|| {
                        format!("native FITQ 2.0 Spark deployment requires an exl3-* package, got {package:?}")
                    })?;
                    let root = format!("exl3/exl3-{pkg_family}-{tiers}");
                    let layouts = routed_spark_layouts(report, ranks)?;
                    spark_packages.insert(root, layouts);
                    continue;
                }
                // Union-backed packages carry no generic fp8/ or exl3/ layouts.
                let recipe = match cuteafd_loader_placement::plan::experts_core::spark_package_recipe(package, intermediate, topology.tp)? {
                    cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::FixedWidth(recipe) => recipe,
                    cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::UnitLookup(_) => continue,
                };
                if !recipe.native_artifacts.is_empty() { continue; }
                let (family, format) = package.split_once(':').context("expert package format")?;
                let (root, layouts) = if let Some(tiers) = format.strip_prefix("exl3-") {
                    let layouts = if family == "v41" && report.exl3_decode.as_ref().is_some_and(|d| d.decode.routed.routed()) {
                        routed_spark_layouts(report, ranks)?
                    } else {
                        recipe.required_layouts.iter().map(|layout| format!("{layout}/m1")).collect()
                    };
                    (format!("exl3/exl3-{family}-{tiers}"), layouts)
                } else {
                    let suffix = match format { "fp8" | "mxfp4" => String::new(), "bf16" => "-bf16-weights".into(), "nvfp4" => "-nvfp4a4".into(),
                        other => format!("-{other}") };
                    (format!("fp8/fp8-{family}{suffix}"), recipe.required_layouts)
                };
                spark_packages.insert(root, layouts);
            }
        }
        ensure!(options.peers.is_empty() || options.peers.len() >= transport_ranks,
            "deployment peer inventory does not cover selected Spark ranks");
        for peer in &options.peers {
            let (host, port) = peer.rsplit_once(':').context("deployment peer must be HOST:PORT")?;
            ensure!(!host.is_empty() && !host.chars().any(char::is_whitespace)
                && port.parse::<u16>().is_ok_and(|port| port != 0), "invalid deployment peer {peer:?}");
        }
        let peers = options.peers.iter().take(ranks).cloned().collect::<Vec<_>>();
        let roles = (0..ranks).map(|rank| SparkRole { rank, peer: peers.get(rank).cloned() }).collect();
        // Canonical TP4 has no namespaced role; every other native V4.1 TP does.
        let spark_tp_role = (family == "deepseek_v41" && !exl3 && ranks != 0 && ranks != 4)
            .then(|| format!("tp{ranks}"));
        let draft_experts = report.solver_placement.as_ref().and_then(|placement| placement.draft_experts.as_ref());
        if let Some(placement) = report.solver_placement.as_ref() {
            if let Some(draft) = draft_experts {
                let exec = cuteafd_loader_placement::placement::executor_modes::executor(family)
                    .with_context(|| format!("{family}: draft experts placed but no executor modes are registered"))?;
                exec.check_draft_experts(placement)?;
                if matches!(draft.experts, cuteafd_loader_placement::placement::ExpertHome::RtxWhole { .. } | cuteafd_loader_placement::placement::ExpertHome::RtxTp2) {
                    ensure!(
                        spark_roles.iter().all(|role| role.drafter.is_none()),
                        "{family}: RTX-resident draft experts conflict with a Spark drafter role"
                    );
                }
            }
        }
        Ok(Self { version: 1, lfm3_sizing: None, asr_sizing: None, tts_sizing: None, family, snapshot: &report.snapshot,
            rtx_gpus: options.rtx_gpus, spark_ranks: physical, spark_expert_world: ranks,
            replay_records: report.replay_records, spark_roles,
            prefill_unit_rows: report.prefill_unit_rows.unwrap_or(0),
            prefill_waves: report.prefill_waves.unwrap_or(0),
            decode_lanes: report.decode_lanes,
            decode_rows: report.decode_rows,
            cross_device_graph_kernels: report.cross_device_graph_kernels,
            prefill_span_rows: report.prefill_span_rows.unwrap_or(0),
            prefill_reserve_rows: report.prefill_reserve_rows
                .unwrap_or(cuteafd_loader_placement::serving_capacity::prefill_waves::RESERVE_ROWS), topology, roles, peers,
            speculator: report.speculator.unwrap_or(&options.speculator), admission: &options.admission,
            spark_admission: SparkAdmission::CoordinatorAuthoritative,
            launch: report.launch.as_ref(),
            estimated_placement: report.solver_placement.as_ref(), draft_experts, memory_layout,
            encoder: report.encoder.as_ref(), audio_encoder: report.audio_encoder.as_ref(),
            encoder_plan_hash: &report.encoder_plan_hash,
            sidecar_plan_hash: report
                .sidecar_plan
                .as_ref()
                .map(|p| p.sidecar_plan_hash.as_str())
                .unwrap_or(report.sidecar_plan_hash.as_str()),
            artifact_requirements: ArtifactRequirements { spark_packages, verify_live_identity: true,
                verify_resolved_config_fingerprint: family == "deepseek_v41",
                require_symbols_verified: spark_tp_role.is_some(),
                verify_native_library_sha256: spark_tp_role.is_some(), spark_tp_role,
                spark_tp_manifest: (family == "deepseek_v41").then_some("V41_EXPERT_TP_AOT.json") },
            executable: report.executable(), wip_launchable: report.wip_launchable(), report })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::plan::{ExpertPlacement, MediaMode, PlanReport, PlannedEngramPlacement};
    use cuteafd_core::memory_layout::MemoryLayout;
    use cuteafd_core::remote_arena::{
        plan_spark_remote_arenas, EngramColumnMap, EngramPlacementDecision, EngramPlacementMode,
        ResolvedEngramPlacement, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
    };
    use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
    use std::collections::BTreeMap;

    pub(in crate::plan) fn minimal_report(family: &str, spark_ranks: usize) -> PlanReport {
        PlanReport {
            fitq2: None,
            companion: None,
            fp8_prefill: Vec::new(),
            exl3_decode: None,
            mapped_placement: MappedPlacement::default(),
            host_cache_placement: None,
            engram_placement: None,
            unqualified_work_warnings: Vec::new(),
            spark_remote_arena_plan: None,
            spark_leftover_bytes: None,
            host_budget_bytes: 0,
            host_ledger: None,
            phase_ledger: None,
            admission_timing: None,
            attention_placement: cuteafd_loader_placement::placement::AttentionPlacement::default(),
            spark_budget_bytes: 0,
            requested_attention: None,
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            disabled_media_bytes: 0,
            encoder: None,
            vision_attention_label: None,
            audio_encoder: None,
            encoder_plan_hash: String::new(),
            sidecar_plan: None,
            sidecar_plan_hash: String::new(),
            max_image_tokens: None,
            snapshot: "/tmp/snapshot".into(),
            family: Some(family.into()),
            architectures: Vec::new(),
            quantization: None,
            module_numerics: BTreeMap::new(),
            precision_optimizations: Vec::new(),
            numerics_deviations: Vec::new(),
            runtime: None,
            native_serving_admitted: true,
            sizing_admitted: false,
            config_error: None,
            spec: None,
            cache_requirements: None,
            components: Vec::new(),
            unclassified: Vec::new(),
            missing_shards: Vec::new(),
            role_readiness: Vec::new(),
            unneeded_missing_shards: Vec::new(),
            bytes_by_owner: BTreeMap::new(),
            placement: ExpertPlacement::Local,
            spark_ranks,
            spark_count_warning: None,
            spark_range_refusal: None,
            prefill_span_rows: None,
            prefill_unit_rows: None,
            prefill_waves: None,
            onboard_layers: None,
            max_pool_tokens_no_onboard: None,
            decode_lanes: 1,
            decode_rows: 64,
            attention_precision: None,
            cross_device_graph_kernels: false,
            prefill_transports: None,
            prefill_reserve_rows: None,
            experts: None,
            placement_supported: true,
            min_spark_ranks: None,
            spark_rank_share: 0.0,
            fits: true,
            launch: None,
            expert_storage: None,
            hints: Vec::new(),
            replay_records: None,
            speculator: None,
            memory_layout: Some(MemoryLayout {
                devices: Vec::new(),
                pool_tokens: 0,
                waste: Vec::new(),
                notes: Vec::new(),
            }),
            card_memory_sample: None,
            untabled_baseline_bytes: 0,
            memory_policy_lines: Vec::new(),
            solver_placement: None,
            solved_spark_expert_layers: None,
            tp2_dflash: None,
        }
    }

    #[test]
    fn routed_spark_layouts_follow_the_routed_decision() -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_decode::{Decision, Request};
        let mut report = minimal_report("nemochonk", 2);
        let exact = ["tp2-rank0/m1", "tp2-rank1/m1"];
        assert_eq!(routed_spark_layouts(&report, 2)?, exact);
        report.exl3_decode = Some(Decision { decode: Request::CORE_INT8.opt_in(), why_exact: None });
        assert_eq!(routed_spark_layouts(&report, 2)?, exact);
        report.exl3_decode = Some(Decision { decode: Request::INT8.opt_in(), why_exact: None });
        report.decode_rows = 1;
        assert_eq!(routed_spark_layouts(&report, 1)?, ["tp1-rank0/m1-a8-decode"]);
        report.prefill_unit_rows = Some(256);
        assert_eq!(routed_spark_layouts(&report, 2)?, [
            "tp2-rank0/m1-a8-decode", "tp2-rank0/m16-a8-decode", "tp2-rank0/m64-a8-decode",
            "tp2-rank1/m1-a8-decode", "tp2-rank1/m16-a8-decode", "tp2-rank1/m64-a8-decode",
        ]);
        Ok(())
    }

    #[test]
    fn spark_rank_roles_engram_supports_table_only_and_hybrid_topologies() -> Result<()> {
        let cols = [2048u64; 16];
        let map = EngramColumnMap::from_layer_columns(&[&cols[..]], ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, 4)?;
        let engram_cost = map.per_rank_accounting(4096)?.total_bytes();
        let spark_plan = plan_spark_remote_arenas(&[engram_cost * 2; 4], 0, &map, 4096)?;
        assert!(spark_plan.engram_granted());

        let spark_engram = PlannedEngramPlacement::from_decision(&EngramPlacementDecision {
            requested: EngramPlacementMode::Auto,
            resolved: ResolvedEngramPlacement::Spark,
            reason: "fits on 4 Sparks".into(),
        });
        let local_engram = PlannedEngramPlacement::from_decision(&EngramPlacementDecision {
            requested: EngramPlacementMode::Local,
            resolved: ResolvedEngramPlacement::Local,
            reason: "explicit local".into(),
        });

        let options = DeploymentOptions {
            rtx_gpus: 1,
            peers: (0..4).map(|r| format!("spark-{r}:9200")).collect(),
            speculator: "off".into(),
            admission: AdmissionArgs::default(),
        };

        // 1. Table-only Spark topology (`experts: false, engram: true`):
        //    4 active physical Spark ranks while `spark_expert_world == 0` and expert `peers` is empty.
        let mut table_only = minimal_report("qwen4_moe", 0);
        table_only.engram_placement = Some(spark_engram.clone());
        table_only.spark_remote_arena_plan = Some(spark_plan.clone());
        let spec = DeploymentSpec::from_report(&table_only, &options)?;
        assert_eq!(spec.spark_ranks, 4);
        assert_eq!(spec.spark_expert_world, 0);
        assert_eq!(spec.topology.tp, 0);
        assert!(spec.peers.is_empty(), "table-only Sparks must not populate routed-expert --peers");
        assert!(spec.roles.is_empty());
        assert_eq!(spec.spark_roles.len(), 4);
        for (rank, role) in spec.spark_roles.iter().enumerate() {
            assert_eq!(role.rank, rank);
            assert!(!role.experts);
            assert!(role.engram);
            assert!(role.layers.is_empty());
        }
        // Serialized JSON exposes `engram: true` alongside `experts: false`.
        let json = serde_json::to_value(&spec)?;
        assert_eq!(json["spark_ranks"], 4);
        assert_eq!(json["spark_expert_world"], 0);
        assert_eq!(json["spark_roles"][0]["experts"], false);
        assert_eq!(json["spark_roles"][0]["engram"], true);

        // 2. Local Engram with 0 expert ranks drops Sparks cleanly.
        let mut local_only = minimal_report("qwen4_moe", 0);
        local_only.engram_placement = Some(local_engram);
        let local_spec = DeploymentSpec::from_report(&local_only, &options)?;
        assert_eq!(local_spec.spark_ranks, 0);
        assert_eq!(local_spec.spark_expert_world, 0);
        assert!(local_spec.spark_roles.is_empty());

        // 3. Hybrid topology (`experts: true, engram: true`) across 4 ranks:
        let mut hybrid = minimal_report("ergo", 4);
        hybrid.placement = ExpertPlacement::Sparks { ranks: 4 };
        hybrid.solved_spark_expert_layers = Some(vec![0, 1, 2, 3]);
        hybrid.experts = Some(crate::plan::ExpertContract {
            package: "ergo:mxfp4".into(),
            block: 32,
            spark_worlds: vec![4],
            local: Err("hybrid".into()),
        });
        hybrid.spec = Some(crate::plan::spec::ModelSpec {
            family: "ergo",
            architecture: "ErgoForCausalLM".into(),
            hidden: 4096,
            vocab: 1024,
            layers: Vec::new(),
            moe: Some(crate::plan::spec::MoeSpec {
                experts: 64,
                top_k: 8,
                intermediate: 2048,
                shared_experts: 0,
                shared_intermediate: 0,
                scoring: "softmax".into(),
                routed_scaling: None,
                groups: None,
            }),
            speculator: None,
            tables: Vec::new(),
            vision: false,
            notes: Vec::new(),
        });
        hybrid.engram_placement = Some(spark_engram);
        hybrid.spark_remote_arena_plan = Some(spark_plan);
        let hybrid_spec = DeploymentSpec::from_report(&hybrid, &options)?;
        assert_eq!(hybrid_spec.spark_ranks, 4);
        assert_eq!(hybrid_spec.spark_expert_world, 4);
        assert_eq!(hybrid_spec.peers.len(), 4);
        assert_eq!(hybrid_spec.spark_roles.len(), 4);
        for (rank, role) in hybrid_spec.spark_roles.iter().enumerate() {
            assert_eq!(role.rank, rank);
            assert!(role.experts);
            assert!(role.engram);
            assert_eq!(role.layers, vec![0, 1, 2, 3]);
        }

        // 4. Peer inventory shorter than table-only Engram ranks fails closed.
        let short_peers = DeploymentOptions {
            peers: vec!["spark-0:9200".into(), "spark-1:9200".into()],
            ..options.clone()
        };
        assert!(DeploymentSpec::from_report(&table_only, &short_peers).is_err());

        // 5. Table-only Engram ranks exceeding 8 fails closed.
        let mut too_many = minimal_report("qwen4_moe", 9);
        too_many.engram_placement = hybrid.engram_placement.clone();
        assert!(DeploymentSpec::from_report(&too_many, &DeploymentOptions { rtx_gpus: 1, ..Default::default() }).is_err());
        Ok(())
    }

    #[test]
    fn lfm3_credits_only_primary_blas_initialization_on_the_same_device() -> Result<()> {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
        let mut report = minimal_report("deepseek_v41", 0);
        let options = DeploymentOptions { rtx_gpus: 2, ..Default::default() };
        let owner = |name: &str, bytes| Item::new(Category::Runtime, name, "", bytes, Basis::Calibrated);
        let device = DeviceLayout {
            kind: DeviceKind::Rtx, index: 1, capacity_bytes: 96 << 30, worker_budget_bytes: 0, kv_tokens: 0,
            items: vec![owner("BLAS device initialization (cuBLAS/cuBLASLt shared)", 2 << 20),
                        owner("cuBLAS handles: primary", 64 << 20)],
        };
        let price = Lfm3Sizing {
            sms: 188, pool_tokens: 131072, max_sequences: 8, prefill_rows: 4096, dflash2: true,
            weights_bytes: 2_336_345_472, kv_bytes: 926_248_960, workspace_bytes: 344_790_032,
            graphs_bytes: 132_120_576, blas_handle_bytes: 64 << 20, blas_init_bytes: 246 << 20,
        };
        report.memory_layout.as_mut().unwrap().devices.push(device);
        let prices = |report: &PlanReport| -> Result<Vec<Lfm3Sizing>> {
            Ok(DeploymentSpec::from_report(report, &options)?.with_lfm3_sizing(vec![price.clone(); 2]).lfm3_sizing.unwrap())
        };
        let sizes = prices(&report)?;
        assert_eq!(sizes[0].blas_init_bytes, 246 << 20);
        assert_eq!(sizes[1].blas_init_bytes, 244 << 20);
        report.memory_layout.as_mut().unwrap().devices[0].items.push(
            owner("BLAS device initialization (CUDA_MODULE_LOADING=EAGER)", 244 << 20));
        let sizes = prices(&report)?;
        assert_eq!(sizes[1].blas_init_bytes, 0);
        assert_eq!(sizes[1].blas_handle_bytes, 64 << 20);
        Ok(())
    }

    #[test]
    fn deployment_prices_asr_only_for_requested_pool() -> Result<()> {
        let report = minimal_report("deepseek_v41", 0);
        let options = DeploymentOptions { rtx_gpus: 2, ..Default::default() };
        let plan = || DeploymentSpec::from_report(&report, &options);
        assert!(serde_json::to_value(plan()?.with_asr_pool(None)?)?.get("asr_sizing").is_none());
        assert!(plan()?.with_asr_pool(Some(4097)).is_err());
        // Keep the launcher sandbox in sync, including the page-table alignment step at 8256.
        for (pool, expected) in [
            (4096, 2_134_407_168_u64),
            (8192, 2_604_170_240),
            (8256, 2_611_510_528),
            (65536, 9_180_853_248),
        ] {
            let value = serde_json::to_value(plan()?.with_asr_pool(Some(pool))?)?;
            assert_eq!(value["asr_sizing"]["pool_tokens"], pool);
            assert_eq!(value["asr_sizing"]["native_ledger_bytes"], expected);
        }
        Ok(())
    }

    #[test]
    fn deployment_prices_tts_only_when_requested() -> Result<()> {
        let report = minimal_report("deepseek_v41", 0);
        let options = DeploymentOptions { rtx_gpus: 2, ..Default::default() };
        let plan = || DeploymentSpec::from_report(&report, &options);
        assert!(serde_json::to_value(plan()?.with_tts_sizing(false)?)?.get("tts_sizing").is_none());

        let value = serde_json::to_value(plan()?.with_tts_sizing(true)?)?;
        assert_eq!(value["tts_sizing"]["native_ledger_bytes"], 2_845_968_640_u64);
        assert_eq!(value["tts_sizing"]["owner_bytes"]["weights"], 2_268_872_960_u64);
        assert_eq!(value["tts_sizing"]["owner_bytes"]["kv"], 474_284_032_u64);
        assert_eq!(value["tts_sizing"]["owner_bytes"]["workspace"], 102_811_648_u64);
        assert_eq!(value["tts_sizing"]["owner_bytes"]["graphs"], 0_u64);
        let solo = super::super::sidecar::price_spark_sidecar(
            super::super::sidecar::SidecarKind::Tts,
            2_845_968_640,
            true,
            SparkBlas::Cold,
        )?;
        let shared = super::super::sidecar::price_spark_sidecar(
            super::super::sidecar::SidecarKind::Tts,
            2_845_968_640,
            true,
            SparkBlas::GemmAndLt,
        )?;
        let sidecar_only = super::super::sidecar::price_spark_sidecar(
            super::super::sidecar::SidecarKind::Tts,
            2_845_968_640,
            false,
            SparkBlas::Cold,
        )?;
        assert_eq!(
            value["tts_sizing"]["spark"]["solo_existing_worker"]["total_bytes"],
            solo.total_bytes
        );
        assert_eq!(
            value["tts_sizing"]["spark"]["shared_gemm_existing_worker"]["total_bytes"],
            shared.total_bytes + super::super::sidecar::SM121_CUBLASLT_INIT_BYTES
        );
        assert_eq!(
            value["tts_sizing"]["spark"]["shared_blas_existing_worker"]["total_bytes"],
            shared.total_bytes
        );
        assert_eq!(
            value["tts_sizing"]["spark"]["sidecar_only_new_worker"]["total_bytes"],
            sidecar_only.total_bytes
        );
        Ok(())
    }

    #[test]
    fn spark_rank_roles_carry_sidecar_only_and_cohosted_roles_with_plan_hash() -> Result<()> {
        use super::super::sidecar::{
            solve_sidecar_placement, SidecarDevicePolicy, SidecarGpuOverride,
            SidecarPlacementHardware, SidecarRequest, SidecarSparkBudget,
        };
        let asr = SidecarRequest::asr(
            "Qwen/Qwen3-ASR-0.6B",
            "/snap/asr",
            SidecarGpuOverride::Auto,
            8_192,
            512,
        )?;
        let hw = SidecarPlacementHardware {
            sparks: vec![SidecarSparkBudget {
                rank: 0,
                host: "ostrich".into(),
                is_idle_spark: true,
                has_existing_worker: false,
                has_media_encoder: false,
                has_blas: false,
                remaining_free_bytes: 120u64 << 30,
            }],
            rtx: Vec::new(),
            sidecar_port: 9203,
        };
        let plan = solve_sidecar_placement(SidecarDevicePolicy::SparkIdle, &[asr], &hw)?;
        let mut report = minimal_report("deepseek_v41", 0);
        report.sidecar_plan_hash = plan.sidecar_plan_hash.clone();
        report.sidecar_plan = Some(plan.clone());

        let deploy_opts = DeploymentOptions {
            rtx_gpus: 2,
            ..Default::default()
        };
        let spec = DeploymentSpec::from_report(&report, &deploy_opts)?;
        assert_eq!(spec.spark_expert_world, 0);
        assert_eq!(spec.spark_ranks, 1);
        assert_eq!(spec.sidecar_plan_hash, plan.sidecar_plan_hash);
        assert_eq!(spec.spark_roles.len(), 1);
        assert!(!spec.spark_roles[0].experts);
        assert!(!spec.spark_roles[0].engram);
        assert_eq!(spec.spark_roles[0].sidecars.len(), 1);
        assert!(spec.spark_roles[0].sidecars[0].sidecar_only);
        assert!(spec.spark_roles[0].sidecars[0].truly_dedicated);
        Ok(())
    }
}
