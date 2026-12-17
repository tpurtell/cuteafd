//! Sizes of a drafter whose dense matrices are EXL3, from checkpoint headers alone: what its owners allocate, known before
//! any payload is read.
use super::{DsparkAttentionWave, ProjectionKind};
use crate::families::deepseek_v41::v41_core_matrix::CoreScratch;
use crate::families::deepseek_v41::v41_shared_ffn::SharedFfnStorage;
use crate::families::deepseek_v41::v41_trellis_core::{self, DsparkDenseTrellisWeights};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_deepseek::serving_capacity::{v41_routes::{Matrix, Rows}, v41_workspace};
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::{core_layout, core_modules}, OfficialV41Catalog};

struct Stage {
    /// wq_a, wq_b, wkv, wo_a, wo_b, w1 (w3 shares its programs) and w2.
    matrices: [Matrix; 7],
    wkv: Matrix,
}

pub struct DenseLayouts {
    main: Matrix,
    stages: [Stage; 3],
    /// The drafter's dense payload in its weight arena.
    pub resident_bytes: usize,
}

impl DenseLayouts {
    /// `None` when the drafter stores its matrices natively.
    pub fn of(catalog: &OfficialV41Catalog) -> Result<Option<Self>> {
        if !DsparkDenseTrellisWeights::is_exl3(catalog) { return Ok(None); }
        let core = catalog.exl3_core();
        let one = |stem: &str, groups: usize| -> Result<Matrix> {
            let modules = core_modules(core, stem);
            ensure!(modules.len() == groups, "{stem}: expected {groups} EXL3 modules, found {}", modules.len());
            let matrices = modules.into_iter().map(|module| Matrix::of(&core_layout(module, 0, 1)?)).collect::<Result<Vec<_>>>()?;
            ensure!(matrices.iter().all(|matrix| *matrix == matrices[0]), "{stem}: EXL3 groups differ in geometry or bits");
            matrices.first().copied().context("EXL3 module")
        };
        let stage = |stage: usize| -> Result<Stage> {
            let attn = |name| one(&format!("mtp.{stage}.attn.{name}"), 1);
            let ffn = |name| one(&format!("mtp.{stage}.ffn.shared_experts.{name}"), 1);
            let (w1, wkv) = (ffn("w1")?, attn("wkv")?);
            ensure!(w1 == ffn("w3")?, "mtp.{stage}: w1 and w3 differ");
            Ok(Stage { wkv, matrices: [attn("wq_a")?, attn("wq_b")?, wkv,
                one(&format!("mtp.{stage}.attn.wo_a"), v41_trellis_core::WO_A_SLICES)?, attn("wo_b")?, w1, ffn("w2")?] })
        };
        Ok(Some(Self { main: one("mtp.0.main_proj", 1)?, stages: [stage(0)?, stage(1)?, stage(2)?],
            resident_bytes: DsparkDenseTrellisWeights::device_bytes(catalog)? }))
    }

    /// Everything a draft lane runs, stage after stage, over one scratch.
    pub fn chain_matrices(&self) -> Vec<Matrix> { self.stages.iter().flat_map(|stage| stage.matrices).collect() }
    /// The main projection and the three committed-KV ones, over another.
    pub fn main_context_matrices(&self) -> [Matrix; 4] {
        [self.main, self.stages[0].wkv, self.stages[1].wkv, self.stages[2].wkv]
    }

    /// One projection's input and output planes.
    pub fn projection_bytes(&self, kind: ProjectionKind, capacity: u32, external_input: bool) -> Result<usize> {
        let (_, _, k, n) = kind.binding()?;
        Ok(v41_workspace::projection(capacity as usize, k as usize, n as usize, None, !external_input)?.bytes())
    }
    /// The thirteen projections one draft wave and its main context run, and the scratch the wave's matrices share.
    pub fn projection_wave_bytes(&self, library: &NativeLibrary, capacity: u32) -> Result<usize> {
        (0..3).flat_map(|s| [ProjectionKind::QueryA(s), ProjectionKind::QueryB(s), ProjectionKind::Kv(s), ProjectionKind::OutputB(s)])
            .chain([ProjectionKind::Main]).try_fold(self.chain_scratch_bytes(library, capacity)?, |sum: usize, kind|
                sum.checked_add(self.projection_bytes(kind, capacity, false)?).context("dSpark projection wave budget overflow"))
    }
    pub fn chain_scratch_bytes(&self, library: &NativeLibrary, capacity: u32) -> Result<usize> {
        CoreScratch::device_bytes(library, &self.chain_matrices(), Rows::of(capacity as usize, true))
    }
    pub fn attention_output_bytes(&self, capacity: u32) -> Result<usize> {
        let rows = capacity as usize;
        self.projection_bytes(ProjectionKind::OutputB(0), capacity, false)?.checked_add(
            rows * 256 + cuteafd_core::aligned_device::aligned_64k_backing_bytes(rows * 65536))
            .context("dSpark attention output overflow")
    }
    pub fn attention_wave_bytes(&self, requests: u32, width: usize) -> Result<usize> {
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, width)?;
        let fixed = DsparkAttentionWave::additional_bytes(requests * width as u32)? + self.attention_output_bytes(capacity)?;
        [ProjectionKind::QueryA(0), ProjectionKind::QueryB(0), ProjectionKind::Kv(0)].into_iter().try_fold(fixed, |sum, kind|
            sum.checked_add(self.projection_bytes(kind, capacity, false)?).context("dSpark attention wave overflow"))
    }
    pub fn shared_ffn_bytes(&self, capacity: u32) -> Result<usize> { SharedFfnStorage::trellis_plane_bytes(capacity) }
    pub fn main_context_bytes(&self, library: &NativeLibrary, lane: Rows) -> Result<usize> {
        let rows = lane.decode.max(lane.prefill);
        let capacity = u32::try_from(rows)?;
        Ok(CoreScratch::device_bytes(library, &self.main_context_matrices(), lane)?
            + self.projection_bytes(ProjectionKind::Main, capacity, false)?
            + 3 * self.projection_bytes(ProjectionKind::Kv(0), capacity, true)?
            + 3 * cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES
            + rows * (10240 + 256 + 8 + 3 * 1024)
            + cuteafd_core::aligned_device::aligned_64k_pad(rows * 10240))
    }
}

/// An EXL3 vocabulary, whole and as its two halves: the scratch each draft lane binds for it.
pub struct HeadLayouts { whole: Matrix, halves: [Matrix; 2] }
impl HeadLayouts {
    /// `None` when the checkpoint stores its vocabulary natively.
    pub fn of(catalog: &OfficialV41Catalog) -> Result<Option<Self>> {
        catalog.exl3_core().get("head").map(|head| Ok(Self { whole: Matrix::of(&core_layout(head, 0, 1)?)?,
            halves: [Matrix::of(&core_layout(head, 0, 2)?)?, Matrix::of(&core_layout(head, 1, 2)?)?] })).transpose()
    }
    pub fn whole_scratch(&self, library: &NativeLibrary, rows: usize) -> Result<usize> {
        CoreScratch::device_bytes(library, &[self.whole], Rows::of(rows, true))
    }
    pub fn half_scratch(&self, library: &NativeLibrary, rows: usize) -> Result<[usize; 2]> {
        let [left, right] = self.halves.map(|half| CoreScratch::device_bytes(library, &[half], Rows::of(rows, true)));
        Ok([left?, right?])
    }
}
