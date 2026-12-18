//! Planner-owned launch decisions. Live artifact proof and measured placement
//! remain launcher/runtime responsibilities, not offline identity claims.
use super::{encoder::EncoderPlacement, PlanReport};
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
    pub layers: Vec<u32>,
    pub encoder: Option<EncoderPlacement>,
    pub audio_encoder: Option<EncoderPlacement>,
    pub drafter: Option<EncoderPlacement>,
}

/// All Spark owners are selected over the startup TCP protocol after the live solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SparkAdmission {
    CoordinatorAuthoritative,
}

#[derive(Debug, Serialize)]
pub struct ArtifactRequirements<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pmul_roles: Option<&'a cuteafd_loader_placement::family_options::DeploymentRoles>,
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
pub struct DeploymentSpec<'a> {
    pub version: u32,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exlr8: Option<&'a cuteafd_loader_placement::plan::exlr8::NativeSelection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spark_requirements: Option<&'a cuteafd_loader_placement::plan::exlr8::SparkRequirements>,
    pub estimated_placement: Option<&'a Placement>,
    /// Independently placed draft/MTP expert residency (mode, home, layers,
    /// arena bytes, and per-layer unit-map fingerprints), when solved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_experts: Option<&'a cuteafd_loader_placement::placement::DraftExpertPlacement>,
    pub memory_layout: &'a cuteafd_core::memory_layout::MemoryLayout,
    pub encoder: Option<&'a EncoderPlacement>,
    pub audio_encoder: Option<&'a EncoderPlacement>,
    pub encoder_plan_hash: &'a str,
    pub artifact_requirements: ArtifactRequirements<'a>,
    pub executable: bool,
    /// Includes release-ready deployments and native-admitted, unqualified WIP runtimes.
    pub wip_launchable: bool,
    /// Keep the full unsupported/tensor diagnostics available to consumers.
    pub report: &'a PlanReport,
}

impl<'a> DeploymentSpec<'a> {
    pub fn from_report(report: &'a PlanReport, options: &'a DeploymentOptions) -> Result<Self> {
        Self::build(report, options, None)
    }

    pub fn from_exlr8(native: &'a crate::plan::exlr8_native_plan::NativePlan, options: &'a DeploymentOptions) -> Result<Self> {
        ensure!((1..=2).contains(&options.rtx_gpus) && matches!(options.speculator.as_str(), "off" | "dflash2"),
            "EXLR8 deployment requires one or two RTX GPUs and off or dflash2 speculation");
        Self::build(&native.report, options, Some(native))
    }

    fn build(report: &'a PlanReport, options: &'a DeploymentOptions,
        native: Option<&'a crate::plan::exlr8_native_plan::NativePlan>) -> Result<Self> {
        let family = report.family.as_deref().context("deployment requires a recognized family")?;
        let memory_layout = report.memory_layout.as_ref().context("deployment requires a memory layout")?;
        ensure!((1..=2).contains(&options.rtx_gpus), "deployment requires one or two RTX GPUs");
        let layers = report.spark_expert_layers();
        let ranks = report.spark_expert_world();
        let encoder_ranks = report.encoder.as_ref().map_or_else(Vec::new, EncoderPlacement::spark_ranks);
        let audio_ranks = report.audio_encoder.as_ref().map_or_else(Vec::new, EncoderPlacement::spark_ranks);
        let physical = encoder_ranks.iter().chain(&audio_ranks).copied().max().map_or(ranks, |r| ranks.max(r + 1));
        let spark_roles = (0..physical).map(|rank| SparkRankRoles { rank,
            experts: rank < ranks, layers: if rank < ranks { layers.clone() } else { Vec::new() },
            encoder: encoder_ranks.contains(&rank).then(|| report.encoder.clone()).flatten(),
            audio_encoder: audio_ranks.contains(&rank).then(|| report.audio_encoder.clone()).flatten(),
            // Drafter placement is coordinator-only until a solved Spark owner exists.
            drafter: None,
        }).filter(|role| role.experts || role.encoder.is_some() || role.audio_encoder.is_some()
            || role.drafter.is_some()).collect::<Vec<_>>();
        let physical = spark_roles.len();
        let exl3 = report.experts.as_ref().is_some_and(|e| e.package.contains("exl3"));
        let topology = Topology { tp: ranks };
        let mut spark_packages = std::collections::BTreeMap::new();
        let pmul = report.hybrid_codec == Some(cuteafd_loader_placement::plan::checkpoint::Exlr8Codec::Pmul1xF16K1p5);
        let pmul_roles = report.pmul_roles.as_ref();
        ensure!(pmul_roles.is_some() == report.startup_admission.is_some()
            && pmul_roles.is_some() == (pmul && report.wip_launchable()),
            "incomplete Kimi PMUL role or pending startup admission");
        if pmul {
            ensure!(family == "kimi_k3" && native.is_none() && report.experts.is_none(),
                "Kimi PMUL deployment requires its native expert format");
            ensure!(pmul_roles.is_none() || (report.placement_supported && report.solver_placement.is_some()),
                "Kimi PMUL deployment requires its selected native roles and placement");
        }
        ensure!(ranks <= 8, "Spark transport supports at most eight ranks");
        if ranks > 0 && !pmul {
            let experts = report.experts.as_ref().context("Spark deployment requires an expert package")?;
            let intermediate = report.spec.as_ref().and_then(|spec| spec.moe.as_ref())
                .context("Spark deployment requires routed expert geometry")?.intermediate;
            if native.is_none() {
                for package in experts.package.split(" + ") {
                    let package = package.split_whitespace().next().context("expert package key")?;
                    // Ergo workers bind their native Spark programs (ergo_mxfp4,
                    // ergo_exl3) from the sealed union PROGRAMS.json; they read no
                    // fp8/ or exl3/ package directory.
                    if family == "ergo" { continue; }
                    // Union-backed packages carry no generic fp8/ or exl3/ layouts.
                    let recipe = match cuteafd_loader_placement::plan::experts_core::spark_package_recipe(package, intermediate, topology.tp)? {
                        cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::FixedWidth(recipe) => recipe,
                        cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::UnitLookup(_)
                        | cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::LingBanks { .. }
                        | cuteafd_loader_placement::plan::experts_core::SparkPackageRecipe::LayerShard { .. } => continue,
                    };
                    if !recipe.native_artifacts.is_empty() { continue; }
                    let (family, format) = package.split_once(':').context("expert package format")?;
                    let (root, layouts) = if let Some(tiers) = format.strip_prefix("exl3-") {
                        (format!("exl3/exl3-{family}-{tiers}"), recipe.required_layouts.iter()
                            .map(|layout| format!("{layout}/m1")).collect())
                    } else {
                        let suffix = match format { "fp8" | "mxfp4" => String::new(), "bf16" => "-bf16-weights".into(), "nvfp4" => "-nvfp4a4".into(),
                            other => format!("-{other}") };
                        (format!("fp8/fp8-{family}{suffix}"), recipe.required_layouts)
                    };
                    spark_packages.insert(root, layouts);
                }
            }
            else { ensure!((1..=8).contains(&ranks) && matches!((family, experts.package.as_str()),
                ("glm5", "glm:exlr8") | ("glm5_flash", "glmf:exlr8")),
                "EXLR8 deployment requires a matching native family/package and canonical Sparks"); }
        }
        ensure!(options.peers.is_empty() || options.peers.len() >= ranks,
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
        Ok(Self { version: 1, family, snapshot: &report.snapshot,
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
            launch: report.launch.as_ref(), exlr8: native.map(|n| &n.selection),
            spark_requirements: native.map(|n| &n.sparks),
            estimated_placement: report.solver_placement.as_ref(), draft_experts, memory_layout,
            encoder: report.encoder.as_ref(), audio_encoder: report.audio_encoder.as_ref(),
            encoder_plan_hash: &report.encoder_plan_hash,
            artifact_requirements: ArtifactRequirements { pmul_roles, spark_packages, verify_live_identity: true,
                verify_resolved_config_fingerprint: family == "deepseek_v41",
                require_symbols_verified: spark_tp_role.is_some(),
                verify_native_library_sha256: spark_tp_role.is_some(), spark_tp_role,
                spark_tp_manifest: (family == "deepseek_v41").then_some("V41_EXPERT_TP_AOT.json") },
            executable: report.executable(), wip_launchable: report.wip_launchable(), report })
    }
}
