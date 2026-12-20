//! Independently retired draft weights and one serialized expert lane per RTX.
use super::projections::ProjectionScratch;
use super::{experts, projections::RankProjections};
use crate::shared::{
    experts::rtx::exl3::{Exl3Tp2, Exl3Tp2Weights},
    memory::device::Device,
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::{ernie55_flash::dspark::DraftAttention, programs::Programs};
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::fit::DRAFT_EXPERT_ROWS, families::ernie55_flash::fit::DraftRank, families::ernie55_flash::fit::ResidentExpertRank, families::ernie55_flash::projections::WeightPlan};
use cuteafd_loader_plan::plan::PlanInput;
use std::path::Path;

pub(super) struct DraftWeights<'a> {
    pub whole_outer: bool,
    pub projections: RankProjections<'a>,
    pub stages: super::stage::Stages<'a>,
    pub io: super::wave::WaveIo<'a>,
    pub noise: u32,
    pub proposal: super::proposal::Proposal<'a>,
    pub attention: DraftAttention<'a>,
    pub experts: Exl3Tp2<'a>,
    pub projection_scratch: Option<ProjectionScratch<'a>>,
}

impl<'a> DraftWeights<'a> {
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, input: &PlanInput, package: &Path,
        rank: usize, ranks: usize, admitted: &DraftRank, modules: experts::PreloadedExpertModules<'a>,
        diagnostics: &super::attribution::StartupAttribution) -> Result<Self> {
        ensure!(ranks == admitted.ranks && (!admitted.whole_outer || ranks == 1),
            "ERNIE draft placement differs from admission");
        let checkpoint = input.checkpoint();
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        ensure!(cfg.dspark_taps == [40, 41, 42] && cfg.dspark_block == 7 && cfg.dspark_markov_rank == 256
            && cfg.hidden == 4096 && cfg.vocab == 201216 && cfg.heads == 64 && cfg.sliding_window == 128, "ERNIE private dSpark checkpoint geometry");
        let noise = u32::try_from(checkpoint.config["dspark_noise_token_id"].as_u64().context("missing ERNIE dSpark noise token")?)?;
        ensure!(noise == 1024, "ERNIE dSpark noise token differs from checkpoint contract");
        let catalog = input.expert_catalog()?;
        let manifest = catalog.exl3().context("ERNIE dSpark requires its native EXL3 package")?;
        let plan = WeightPlan::draft_with_outer(&cfg, checkpoint, rank, ranks, manifest, admitted.whole_outer)?;
        ensure!(plan.arena == admitted.arena, "ERNIE draft arena differs from checkpoint admission");
        let scratch_bytes = plan.projection_scratch(admitted.tap_rows)?.map(|s| s.packed_bytes()).transpose()?.unwrap_or(0);
        ensure!(scratch_bytes == admitted.projection_scratch, "ERNIE draft scratch differs from admission");
        let modules = modules.into_modules(device, package, DRAFT_EXPERT_ROWS, ranks)?;
        let io = super::wave::WaveIo::new(device, rank, admitted)?;
        let stages = super::stage::Stages::new(device, programs, &cfg, rank, ranks, admitted)?;
        let proposal = super::proposal::Proposal::load(device, programs, rank, ranks, &admitted.proposal, diagnostics)?;
        let attention = device.run(|| device.library.ernie_draft_attention(64 / ranks, admitted.ring_layout))?;
        let projections = RankProjections::load(device, programs, checkpoint, &plan, admitted.tap_rows, 64, admitted.arena.bytes(), None)?;
        let regions: Vec<_> = (0..cfg.dspark_stages()).map(|stage| format!("expert.{stage}")).collect();
        // Pin draft waves (`1..=DRAFT_EXPERT_ROWS`) to one static compiled capacity so live
        // member count never crosses reduction buckets (e.g. m80 -> m256 at 11 -> 12).
        let weights = Exl3Tp2Weights::draft_regions(device, catalog, catalog.routed_experts().geometry()?, package, rank,
            ranks, &regions, DRAFT_EXPERT_ROWS, crate::shared::experts::rtx::RtxSelectionPolicy::FixedCapacity,
            &projections.arena)?;
        let experts = weights.execution_with_modules(Some(modules))?;
        let expert_bytes = regions.iter().map(|name| admitted.arena.view(name).context("missing draft expert region")
            .map(|v| v.bytes() as u64)).sum::<Result<u64>>()?;
        let admission = ResidentExpertRank { rank, ranks, rows: DRAFT_EXPERT_ROWS, layers: (0..regions.len()).collect(),
            weights: expert_bytes, workspace: admitted.expert_workspace.clone() };
        experts::reconcile_arena(&experts, &admission, Category::Drafter, admitted.arena.bytes() as u64)?;
        ensure!(projections.scratch_bytes()? == scratch_bytes, "ERNIE draft bound scratch differs from admission");
        let projection_scratch = projections.scratch()?;
        Ok(Self { whole_outer: admitted.whole_outer, projections, attention, experts, proposal, stages, io, noise, projection_scratch })
    }
}
