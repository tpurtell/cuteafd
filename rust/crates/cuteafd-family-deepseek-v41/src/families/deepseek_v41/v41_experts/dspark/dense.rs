//! Sizes of a drafter whose dense matrices are EXL3, from checkpoint headers alone: what the
//! `new_trellis` owners allocate, known before any payload is read.
use super::{DsparkAttentionOutput, DsparkAttentionWave, DsparkMainContext, DsparkProjection, DsparkSharedFfn, ProjectionKind};
use crate::families::deepseek_v41::v41_trellis_core::{self, DsparkDenseTrellisWeights};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_deepseek::serving_capacity::v41_workspace;
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::{core_layout, core_modules},
    formats::trellis_core::{CoreWeightLayout, ProjectionScratchLayout}, OfficialV41Catalog};

struct Stage {
    wq_a: CoreWeightLayout,
    wq_b: CoreWeightLayout,
    wkv: CoreWeightLayout,
    /// One of the eight equal groups; they run in turn over one scratch set.
    wo_a: CoreWeightLayout,
    wo_b: CoreWeightLayout,
    /// w1 (w3 shares its program) and w2.
    shared: [CoreWeightLayout; 2],
}

pub struct DenseLayouts {
    main: CoreWeightLayout,
    stages: [Stage; 3],
    /// The drafter's dense payload in its weight arena.
    pub resident_bytes: usize,
}

fn scratch(weight: &CoreWeightLayout, rows: usize) -> Result<usize> {
    ProjectionScratchLayout::for_weight(weight, rows)?.packed_aligned_64k_bytes()
}

fn arena_scratch(weight: &CoreWeightLayout, rows: usize) -> Result<usize> {
    ProjectionScratchLayout::for_weight(weight, rows)?.packed_rotated_first_bytes()
}

impl DenseLayouts {
    /// `None` when the drafter stores its matrices natively.
    pub fn of(catalog: &OfficialV41Catalog) -> Result<Option<Self>> {
        if !DsparkDenseTrellisWeights::is_exl3(catalog) { return Ok(None); }
        let core = catalog.exl3_core();
        let one = |stem: &str, groups: usize| -> Result<CoreWeightLayout> {
            let modules = core_modules(core, stem);
            ensure!(modules.len() == groups, "{stem}: expected {groups} EXL3 modules, found {}", modules.len());
            let layouts = modules.into_iter().map(|module| core_layout(module, 0, 1)).collect::<Result<Vec<_>>>()?;
            ensure!(layouts.iter().all(|l| (l.shape, l.bits, l.codebook) == (layouts[0].shape, layouts[0].bits, layouts[0].codebook)),
                "{stem}: EXL3 groups differ in geometry");
            layouts.into_iter().next().context("EXL3 module")
        };
        let stage = |stage: usize| -> Result<Stage> {
            let attn = |name| format!("mtp.{stage}.attn.{name}");
            let ffn = |name| format!("mtp.{stage}.ffn.shared_experts.{name}");
            let (w1, w3) = (one(&ffn("w1"), 1)?, one(&ffn("w3"), 1)?);
            ensure!((w1.shape, w1.bits, w1.codebook) == (w3.shape, w3.bits, w3.codebook), "mtp.{stage}: w1 and w3 differ");
            Ok(Stage { wq_a: one(&attn("wq_a"), 1)?, wq_b: one(&attn("wq_b"), 1)?, wkv: one(&attn("wkv"), 1)?,
                wo_a: one(&attn("wo_a"), v41_trellis_core::WO_A_SLICES)?, wo_b: one(&attn("wo_b"), 1)?,
                shared: [w1, one(&ffn("w2"), 1)?] })
        };
        Ok(Some(Self { main: one("mtp.0.main_proj", 1)?, stages: [stage(0)?, stage(1)?, stage(2)?],
            resident_bytes: DsparkDenseTrellisWeights::device_bytes(catalog)? }))
    }

    fn weight(&self, kind: ProjectionKind) -> Result<&CoreWeightLayout> {
        let stage = |stage: usize| self.stages.get(stage).context("invalid dSpark EXL3 stage");
        Ok(match kind {
            ProjectionKind::Main => &self.main,
            ProjectionKind::QueryA(s) => &stage(s)?.wq_a,
            ProjectionKind::QueryB(s) => &stage(s)?.wq_b,
            ProjectionKind::Kv(s) => &stage(s)?.wkv,
            ProjectionKind::OutputB(s) => &stage(s)?.wo_b,
        })
    }
    pub fn projection_bytes(&self, kind: ProjectionKind, capacity: u32, external_input: bool) -> Result<usize> {
        let weight = self.weight(kind)?;
        let rows = capacity as usize;
        Ok(v41_workspace::projection(rows, weight.shape[1], weight.shape[0], arena_scratch(weight, rows)?, !external_input)?.bytes())
    }
    /// The thirteen projections one draft wave and its main context run.
    pub fn projection_wave_bytes(&self, capacity: u32) -> Result<usize> {
        (0..3).flat_map(|s| [ProjectionKind::QueryA(s), ProjectionKind::QueryB(s), ProjectionKind::Kv(s), ProjectionKind::OutputB(s)])
            .chain([ProjectionKind::Main]).try_fold(0usize, |sum, kind| sum.checked_add(self.projection_bytes(kind, capacity, false)?)
                .context("dSpark projection wave budget overflow"))
    }
    /// All three stages' grouped output work beyond their `wo_b` projections.
    pub fn attention_output_additional_bytes(&self, capacity: u32) -> Result<usize> {
        (0..3).try_fold(0, |sum, stage| Ok(sum + self.attention_output_bytes(stage, capacity)?
            - self.projection_bytes(ProjectionKind::OutputB(stage), capacity, false)?))
    }
    pub fn attention_output_bytes(&self, stage: usize, capacity: u32) -> Result<usize> {
        let rows = capacity as usize;
        let wo_a = &self.stages.get(stage).context("invalid dSpark EXL3 stage")?.wo_a;
        self.projection_bytes(ProjectionKind::OutputB(stage), capacity, false)?
            .checked_add(
                scratch(wo_a, rows)?
                    + rows * (65536 + 256 + v41_trellis_core::WO_A_SLICE_STAGING_ROW_BYTES)
                    + 2 * cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD,
            )
            .context("dSpark attention output overflow")
    }
    /// The widest stage, so every stage fits one budget.
    pub fn attention_wave_bytes(&self, requests: u32, width: usize) -> Result<usize> {
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, width)?;
        let fixed = DsparkAttentionWave::additional_bytes(requests * width as u32)?;
        (0..3).try_fold(0, |widest, stage| {
            let kinds = [ProjectionKind::QueryA(stage), ProjectionKind::QueryB(stage), ProjectionKind::Kv(stage)];
            let bytes = kinds.into_iter().try_fold(fixed + self.attention_output_bytes(stage, capacity)?, |sum, kind|
                Ok::<_, anyhow::Error>(sum + self.projection_bytes(kind, capacity, false)?))?;
            Ok(bytes.max(widest))
        })
    }
    pub fn shared_ffn_bytes(&self, capacity: u32) -> Result<usize> {
        let rows = capacity as usize;
        self.stages.iter().try_fold(0, |widest, stage| {
            Ok((scratch(&stage.shared[0], rows)?
                + scratch(&stage.shared[1], rows)?
                + rows * 4608 * 3
                + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
                .max(widest))
        })
    }
    pub fn main_context_bytes(&self, capacity: u32) -> Result<usize> {
        let kv = (0..3).try_fold(0usize, |sum, stage|
            Ok::<_, anyhow::Error>(sum + self.projection_bytes(ProjectionKind::Kv(stage), capacity, true)?))?;
        Ok(self.projection_bytes(ProjectionKind::Main, capacity, false)?
            + kv
            + 3 * cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES
            + capacity as usize * (10240 + 256 + 8 + 3 * 1024)
            + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }

    /// The loaded weights' own sizes must be these: admission was made with them.
    pub fn check_loaded(&self, library: &NativeLibrary, trellis: &DsparkDenseTrellisWeights<'_>, requests: u32,
        width: usize) -> Result<()> {
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, width)?;
        let mut pairs = vec![("main context", self.main_context_bytes(capacity)?,
            DsparkMainContext::trellis_device_bytes(library, trellis, capacity)?)];
        for stage in 0..3 {
            pairs.push(("attention output", self.attention_output_bytes(stage, capacity)?,
                DsparkAttentionOutput::trellis_device_bytes(library, trellis, stage, capacity)?));
            for kind in [ProjectionKind::QueryA(stage), ProjectionKind::QueryB(stage), ProjectionKind::Kv(stage)] {
                pairs.push(("projection", self.projection_bytes(kind, capacity, false)?,
                    DsparkProjection::trellis_device_bytes(library, trellis, kind, capacity, false)?));
            }
        }
        let attention = (0..3).try_fold(0, |widest, stage| Ok::<_, anyhow::Error>(widest.max(
            DsparkAttentionWave::trellis_device_bytes_with_width(library, trellis, stage, requests, width)?)))?;
        let shared = (0..3).try_fold(0, |widest, stage| Ok::<_, anyhow::Error>(widest.max(
            DsparkSharedFfn::trellis_device_bytes(library, trellis, stage, capacity)?)))?;
        pairs.push(("attention wave", self.attention_wave_bytes(requests, width)?, attention));
        pairs.push(("shared FFN", self.shared_ffn_bytes(capacity)?, shared));
        for (owner, planned, loaded) in pairs {
            ensure!(planned == loaded, "EXL3 dSpark {owner}: planned {planned} B, its programs need {loaded} B");
        }
        Ok(())
    }
}

/// An EXL3 vocabulary, whole and as its two halves: the scratch each draft lane binds for it.
pub struct HeadLayouts { whole: CoreWeightLayout, halves: [CoreWeightLayout; 2] }
impl HeadLayouts {
    /// `None` when the checkpoint stores its vocabulary natively.
    pub fn of(catalog: &OfficialV41Catalog) -> Result<Option<Self>> {
        catalog.exl3_core().get("head").map(|head| Ok(Self { whole: core_layout(head, 0, 1)?,
            halves: [core_layout(head, 0, 2)?, core_layout(head, 1, 2)?] })).transpose()
    }
    pub fn whole_scratch(&self, rows: usize) -> Result<usize> { scratch(&self.whole, rows) }
    pub fn half_scratch(&self, rows: usize) -> Result<[usize; 2]> {
        Ok([scratch(&self.halves[0], rows)?, scratch(&self.halves[1], rows)?])
    }
}
