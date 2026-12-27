//! Header-only counterpart of the transformed steps in the GLM coordinator group.
//! Direct operands (including the BF16 Pixtral tower, embedding and router
//! replicas), peer copies and generated finishes never enter the staging pool.
use super::super::weights::{dequant_window, kv_b_window};
use crate::families::glm5::{GlmDsaConfig, GlmIndexer, core::CoreInventory, names::Operand as Op};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::tile_bytes};
use cuteafd_loader_placement::{
    formats::{native_attention::NativeLayout, trellis_core::{CoreSplit, CoreWeightLayout}},
    plan::{Checkpoint, exlr8::dense::{DensePlan, DenseRange, DenseRecord, DenseTransform}},
    shared::dense_read::PushWindows,
};
use std::{ops::Range, path::PathBuf};

#[derive(Debug, Clone, Default)]
pub(super) struct Rank {
    pub windows: PushWindows,
    pub tables: usize,
}

/// A rank owns one pool and the largest job table through DenseArena::done.
pub(super) fn limits(target: &[Rank], draft: &super::DraftFacts, home: Option<u8>) -> Result<Vec<u64>> {
    target.iter().enumerate().map(|(rank, target)| {
        let mut windows = target.windows.clone();
        if draft.is_tp2() || home == Some(rank as u8) {
            windows.extend(&draft.push[if draft.is_tp2() { rank } else { 0 }])?;
        }
        Ok(windows.staging_bytes()?.checked_add(target.tables).context("GLM push staging overflow")? as u64)
    }).collect()
}

struct Source {
    path: PathBuf,
    base: u64,
    bytes: usize,
}

impl From<&DenseRange> for Source {
    fn from(range: &DenseRange) -> Self {
        Self { path: range.path.clone(), base: range.offset, bytes: range.bytes }
    }
}

fn tensor<'a>(checkpoint: &'a Checkpoint, name: &str)
    -> Result<&'a cuteafd_loader_placement::plan::checkpoint::CheckpointTensor> {
    let i = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name))
        .map_err(|_| anyhow::anyhow!("missing GLM push source {name}"))?;
    Ok(&checkpoint.tensors[i])
}

impl Source {
    fn new(checkpoint: &Checkpoint, name: &str) -> Result<Self> {
        let t = tensor(checkpoint, name)?;
        Ok(Self { path: checkpoint.snapshot.join(&t.shard), base: t.meta.byte_offset,
            bytes: usize::try_from(t.meta.byte_length)? })
    }

    fn grid(checkpoint: &Checkpoint, name: &str) -> Result<Self> {
        let hf = format!("{name}_scale_inv");
        if tensor(checkpoint, &hf).is_ok() { return Self::new(checkpoint, &hf); }
        Self::new(checkpoint, &format!("{}.qscale_weight", name.strip_suffix(".weight").context("FP8 weight")?))
    }

    fn span(&self, bytes: Range<usize>) -> Result<Range<u64>> {
        ensure!(!bytes.is_empty() && bytes.end <= self.bytes, "GLM push step outside source");
        let end = self.base.checked_add(bytes.end as u64).context("GLM push offset overflow")?;
        Ok(self.base + bytes.start as u64..end)
    }

    /// KV-B reuses its entire grid for each step. Row dequantization slices
    /// the grid instead. Either way the two rectangles are one open step.
    fn step(&self, windows: &mut PushWindows, bytes: Range<usize>, grid: Option<(&Source, Range<usize>)>) -> Result<()> {
        let mut span = self.span(bytes.clone())?;
        let mut size = bytes.len();
        if let Some((grid, scales)) = grid {
            let other = grid.span(scales.clone())?;
            size = size.checked_add(scales.len()).context("GLM push step overflow")?;
            if self.path != grid.path { return windows.add(None, size); }
            span = span.start.min(other.start)..span.end.max(other.end);
        }
        windows.add(Some((&self.path, span)), size)
    }

    fn absorb(&self, windows: &mut PushWindows, first: usize, heads: usize, head: usize, grid: Option<&Source>) -> Result<()> {
        let per = kv_b_window(head, grid.map_or(0, |g| g.bytes))?;
        ensure!(first.checked_add(heads).is_some_and(|n| n <= self.bytes / head), "GLM push absorption extent");
        for at in (0..heads).step_by(per) {
            let start = (first + at) * head;
            self.step(windows, start..start + per.min(heads - at) * head, grid.map(|g| (g, 0..g.bytes)))?;
        }
        Ok(())
    }

    /// Strided shard windows charge packed bytes but keep holes in the source
    /// interval, as in DenseArena. Return the largest row count for the quantization table.
    fn rows(&self, windows: &mut PushWindows, stride: usize, rows: Range<usize>, cols: Range<usize>, unit: usize) -> Result<usize> {
        ensure!(!rows.is_empty() && !cols.is_empty() && cols.end <= stride && rows.end <= self.bytes / stride,
            "GLM staged rectangle outside source");
        let per = (cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES / cols.len() / unit).max(1) * unit;
        for first in rows.clone().step_by(per) {
            let n = per.min(rows.end - first);
            let span = self.span(first * stride + cols.start..(first + n - 1) * stride + cols.end)?;
            windows.add(Some((&self.path, span)), n * cols.len())?;
        }
        Ok(per.min(rows.len()))
    }
}

fn dequant(checkpoint: &Checkpoint, name: &str, windows: &mut PushWindows) -> Result<()> {
    let meta = &tensor(checkpoint, name)?.meta;
    if meta.dtype != DType::F8E4M3 { return Ok(()); }
    let (n, k) = (meta.shape[0], meta.shape[1]);
    let values = Source::new(checkpoint, name)?;
    let grid = Source::grid(checkpoint, name)?;
    let stride = k.div_ceil(128) * 4;
    let per = dequant_window(k)?;
    for first in (0..n).step_by(per) {
        let end = n.min(first + per);
        values.step(windows, first*k..end*k, Some((&grid, first/128*stride..end.div_ceil(128)*stride)))?;
    }
    Ok(())
}

impl Rank {
    fn trellis(&mut self, checkpoint: &Checkpoint, layout: &CoreWeightLayout, outputs: usize) -> Result<()> {
        let source = Source::new(checkpoint, &format!("{}.trellis", layout.stem))?;
        let [n, k] = layout.shape;
        let tile = tile_bytes(layout.bits);
        let (r, c) = match layout.side {
            TrellisSide::Input => (layout.rank * (k / 16), 0),
            TrellisSide::Output => (0, layout.rank * (n / 16) * tile),
        };
        source.rows(&mut self.windows, outputs / 16 * tile, r..r + k / 16, c..c + n / 16 * tile, 1)?;
        Ok(())
    }

    fn convert(&mut self, checkpoint: &Checkpoint, layout: &NativeLayout) -> Result<()> {
        let name = format!("{}.weight", layout.stem);
        if !checkpoint.converts_to_fp8(&name) { return Ok(()); }
        let meta = &tensor(checkpoint, &name)?.meta;
        let [n, k] = layout.shape;
        let first = if layout.split == CoreSplit::Output { layout.rank * n } else { 0 };
        let col = if layout.split == CoreSplit::Input { layout.rank * k * 2 } else { 0 };
        let rows = Source::new(checkpoint, &name)?.rows(&mut self.windows, meta.shape[1] * 2,
            first..(first + n).min(meta.shape[0]), col..col + k * 2, 128)?;
        self.tables = self.tables.max(cuteafd_ffi::programs::fp8_load_table_bytes(rows.next_multiple_of(128), 128)?);
        Ok(())
    }
}

pub(super) fn checkpoint(checkpoint: &Checkpoint, cfg: &GlmDsaConfig, core: &CoreInventory, layers: usize,
    ranks: usize, owners: Option<&[u8]>) -> Result<[Rank; 2]> {
    let mut out = [Rank::default(), Rank::default()];
    for layer in 0..layers {
        let owner = owners.map(|o| o[layer]);
        let lead = usize::from(owner.unwrap_or(0));
        let parts = if owner.is_some() { 1 } else { ranks };
        let name = cfg.weight(layer, Op::KvB).context("KV-B push source")?;
        let values = Source::new(checkpoint, &name)?;
        let grid = (tensor(checkpoint, &name)?.meta.dtype == DType::F8E4M3)
            .then(|| Source::grid(checkpoint, &name)).transpose()?;
        let share = cfg.heads / parts;
        for rank in 0..parts {
            values.absorb(&mut out[lead + rank].windows, rank * share, share, values.bytes / cfg.heads, grid.as_ref())?;
        }
        // Only the first attention owner transforms these rows. Peers copy its result.
        if cfg.indexers[layer] == GlmIndexer::Full {
            for op in [Op::IndexK, Op::IndexWeights] {
                dequant(checkpoint, &cfg.weight(layer, op).context("indexer push source")?, &mut out[lead].windows)?;
            }
        }
        for (rank, layouts) in core.layer_weights(cfg, layer, ranks, owner)?.into_iter().enumerate() {
            for layout in layouts.values() {
                out[rank].trellis(checkpoint, layout, core.get_weight(&layout.stem).context("trellis source")?.stored_outputs)?;
            }
        }
        for (rank, layouts) in core.layer_native(cfg, layer, ranks, owner)?.into_iter().enumerate() {
            for layout in layouts.values() { out[rank].convert(checkpoint, layout)?; }
        }
    }
    if let Some(head) = core.get_weight(cfg.head()) {
        out[0].trellis(checkpoint, &CoreWeightLayout::new(head, TrellisSide::Output, 0, 1)?, head.stored_outputs)?;
    } else if let Some(head) = core.native.get(cfg.head()) {
        out[0].convert(checkpoint, &NativeLayout { stem: cfg.head().into(), shape: head.shape, fp8: true,
            rank: 0, ranks: 1, split: CoreSplit::Whole })?;
    } else {
        dequant(checkpoint, &format!("{}.weight", cfg.head()), &mut out[0].windows)?;
    }
    Ok(out)
}

pub(super) fn native(plans: &[DensePlan], records: &[DenseRecord]) -> Result<[Rank; 2]> {
    let mut out = [Rank::default(), Rank::default()];
    let records = records.iter().map(|r| (r.tensor.as_str(), r)).collect::<std::collections::HashMap<_, _>>();
    for (rank, plan) in plans.iter().enumerate() {
        for slice in &plan.tensors {
            if let Some(layout) = &slice.absorbed {
                let record = records.get(slice.tensor.as_str()).context("native KV-B source")?;
                let [values, grid] = record.components.as_slice() else { anyhow::bail!("native KV-B components"); };
                let head = (layout.geometry.nope + layout.geometry.values) * layout.geometry.latent;
                Source::from(&values.source).absorb(&mut out[rank].windows, layout.first_head, layout.heads,
                    head, Some(&Source::from(&grid.source)))?;
            } else if slice.transform == DenseTransform::WidenBf16 {
                for component in &slice.components {
                    let w = slice.transform.read_window(component)?;
                    Source::from(&component.source).rows(&mut out[rank].windows, w.row_bytes, w.rows, w.cols, 1)?;
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn ml4(checkpoint: &Checkpoint, layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout)
    -> Result<PushWindows> {
    use cuteafd_loader_plan::formats::dflash::{MlaDraftPacking, MlaDraftShardAxis};
    let mut windows = PushWindows::default();
    for weight in layout.weight_destinations().iter().filter(|w| w.packing == MlaDraftPacking::Uk) {
        let (name, shape) = weight.sources.first().context("ML4 KV-B source")?;
        let meta = &tensor(checkpoint, name)?.meta;
        let source = Source::new(checkpoint, name)?;
        let (rank, ranks) = weight.shard.map_or((0, 1), |s| (s.rank, s.ranks));
        let heads = weight.shape[0];
        let total = heads.checked_mul(ranks).context("ML4 push head count")?;
        ensure!(weight.shard.is_none_or(|s| s.axis == MlaDraftShardAxis::Rows) && rank < ranks && total > 0
            && meta.dtype == DType::Bf16 && &meta.shape == shape && shape.len() == 2 && shape[0] % total == 0
            && shape[0].checked_mul(shape[1]).and_then(|n| n.checked_mul(2)) == Some(source.bytes),
            "invalid ML4 push absorption geometry for {name}");
        source.absorb(&mut windows, rank * heads, heads, source.bytes / total, None)?;
    }
    Ok(windows)
}
