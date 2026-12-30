//! The dense weights of one GPU. [`DenseCard`] says what lies where; [`fills`] lists what goes there, and
//! [`Weights`] holds the result by the names of the launch list.
use super::{owners::Owner, schedule::{Matrix, Weight}};
use crate::shared::{
    dense_trellis::{projections::Matrices, CoreWeights},
    fitq2_staging::{
        stage_bf16_rows, stage_dense_projections, stage_plain8_rot64, take_dense_weights,
        take_plain8_rot64_weights, DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2SourceReader,
        Plain8Rot64Weights,
    },
    memory::{device::{Allocation, Device}, weight_arena::DeviceWeightArena},
    token_io::{EmbedSource, TokenEmbedding},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_glm54::families::glm54::{
    catalog::{self, core_split, layer_tensor, Operand},
    dense::{DenseCard, INDEX_KW, KV_B},
    Catalog, GlmLoopConfig, Stored,
};
use cuteafd_loader_io::formats::fitq2::Bf16Rows;
use cuteafd_loader_placement::{formats::{fitq2::PhysicalPart, trellis_core::CoreSplit}, placement::AttentionPlacement,
    plan::checkpoint::CheckpointView};
use std::{collections::BTreeMap, ops::Range};

/// Host bytes read at a time.
const WINDOW: usize = cuteafd_loader_glm54::families::glm54::mtp::EXACT_WINDOW;

/// The region of a weight operand.
pub fn region(cfg: &GlmLoopConfig, weight: Weight) -> String {
    let layer = |layer, operand| layer_tensor(cfg, layer, operand);
    match weight {
        Weight::InputNorm(l) => layer(l, Operand::InputNorm),
        Weight::PostNorm(l) => layer(l, Operand::PostAttentionNorm),
        Weight::FinalNorm => catalog::FINAL_NORM.into(),
        Weight::QNorm(l) => layer(l, Operand::QANorm),
        Weight::KvNorm(l) => layer(l, Operand::KvANorm),
        Weight::KeyUp(l) => format!("{}.{}", layer(l, Operand::KvB), KV_B[0]),
        Weight::ValueUp(l) => format!("{}.{}", layer(l, Operand::KvB), KV_B[1]),
        Weight::IndexNorm(l) => layer(l, Operand::IndexKNorm),
        Weight::IndexNormBias(l) => layer(l, Operand::IndexKNormBias),
        Weight::Router(l) => layer(l, Operand::Router),
        Weight::LoopGate(cycle) => format!("loop_region_gate_1_{cycle}.weight"),
        Weight::LoopGateBias(cycle) => format!("loop_region_gate_1_{cycle}.bias"),
    }
}

pub fn router_bias(cfg: &GlmLoopConfig, layer: usize) -> String { layer_tensor(cfg, layer, Operand::RouterBias) }

/// The name of a matrix: an encoded one is found by its stem, one in 16 bits by its region.
pub fn matrix(cfg: &GlmLoopConfig, layer: usize, matrix: Matrix) -> String {
    let name = |operand| layer_tensor(cfg, layer, operand);
    match matrix {
        Matrix::QA => name(Operand::QA),
        Matrix::KvA => name(Operand::KvA),
        Matrix::QB => name(Operand::QB),
        Matrix::O => name(Operand::O),
        Matrix::IndexQ => name(Operand::IndexQ),
        Matrix::IndexKw => {
            let key = name(Operand::IndexK);
            format!("{}{INDEX_KW}", key.strip_suffix("wk.weight").expect("the indexer's key projection"))
        }
        Matrix::IndexK => name(Operand::IndexK),
        Matrix::IndexWeights => name(Operand::IndexWeights),
        Matrix::Gate => name(Operand::Gate),
        Matrix::Up => name(Operand::Up),
        Matrix::Down => name(Operand::Down),
    }
}

/// Inputs and outputs of a matrix on one of `gpus` GPUs.
pub fn matrix_shape(cfg: &GlmLoopConfig, layer: usize, matrix: Matrix, gpus: usize) -> [usize; 2] {
    let inter = if cfg.is_moe(layer) { cfg.moe_intermediate * cfg.shared_experts } else { cfg.dense_intermediate } / gpus;
    let heads = cfg.heads / gpus;
    match matrix {
        Matrix::QA => [cfg.hidden, cfg.q_lora_rank],
        Matrix::KvA => [cfg.hidden, cfg.kv_lora_rank + cfg.qk_rope_head_dim],
        Matrix::QB => [cfg.q_lora_rank, heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)],
        Matrix::O => [heads * cfg.v_head_dim, cfg.hidden],
        Matrix::IndexQ => [cfg.q_lora_rank, cfg.index_heads * cfg.index_head_dim],
        Matrix::IndexKw => [cfg.hidden, cfg.index_head_dim + cfg.index_heads],
        Matrix::IndexK => [cfg.hidden, cfg.index_head_dim],
        Matrix::IndexWeights => [cfg.hidden, cfg.index_heads],
        Matrix::Gate | Matrix::Up => [cfg.hidden, inter],
        Matrix::Down => [inter, cfg.hidden],
    }
}

/// What goes into one region, encoded matrices aside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fill {
    /// Byte `columns` of `rows` from a tensor with `stride` bytes a row, from byte `at` of the region on.
    Slice { region: String, at: usize, part: PhysicalPart, stride: usize, rows: Range<usize>, columns: Range<usize> },
    /// `kv_b` of these heads, taken apart into its two regions.
    KvB { tensor: String, part: PhysicalPart, heads: Range<usize> },
    /// A host-decoded matrix (`int8row` embedding, input-rotated `lm_head`, or decoded `kv_a`), via `Bf16Rows`.
    Rows { tensor: String },
    /// cos and sin of every position.
    Angles,
}

impl Fill {
    /// The regions it writes, with the bytes in each.
    pub fn bytes(&self, cfg: &GlmLoopConfig, regions: &BTreeMap<String, usize>) -> Vec<(String, usize)> {
        match self {
            Self::Slice { region, rows, columns, .. } => vec![(region.clone(), rows.len() * columns.len())],
            Self::KvB { tensor, heads, .. } => KV_B.iter().zip([cfg.qk_nope_head_dim, cfg.v_head_dim])
                .map(|(half, dim)| (format!("{tensor}.{half}"), heads.len() * dim * cfg.kv_lora_rank * 2)).collect(),
            Self::Rows { tensor } => vec![(tensor.clone(), regions.get(tensor).copied().unwrap_or(0))],
            Self::Angles => vec![("cos_sin".into(), regions.get("cos_sin").copied().unwrap_or(0))],
        }
    }
}

/// Everything that fills the regions of `card` but the encoded matrices.
pub fn fills(catalog: &Catalog, view: &CheckpointView, card: &DenseCard, gpu: usize, gpus: usize) -> Result<Vec<Fill>> {
    let encoded = card.staging.iter().flat_map(|matrix| matrix.arena_regions()).chain(card.plain8_rot64.iter().flat_map(|matrix| matrix.arena_regions())).map(|(name, _)| name)
        .collect::<std::collections::BTreeSet<_>>();
    exact_fills(catalog, view, gpu, gpus, card.arena.views().iter()
        .filter(|(name, _)| !encoded.contains(*name)).map(|(name, extent)| (name, extent.bytes())))
}

fn exact_fills<'r>(catalog: &Catalog, view: &CheckpointView, gpu: usize, gpus: usize,
    regions: impl Iterator<Item = (&'r String, usize)>) -> Result<Vec<Fill>> {
    let cfg = &catalog.cfg;
    let manifest = view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?;
    let part = |name: &str| PhysicalPart::from_record(manifest.records.get(name).with_context(|| format!("the package lacks {name}"))?, "data");
    let mut out = Vec::new();
    for (region, extent) in regions {
        if region == "cos_sin" { out.push(Fill::Angles); continue; }
        if let Some(tensor) = region.strip_suffix(KV_B[0]).and_then(|name| name.strip_suffix('.')) {
            let heads = cfg.heads / gpus;
            out.push(Fill::KvB { tensor: tensor.into(), part: part(tensor)?, heads: gpu * heads..(gpu + 1) * heads });
            continue;
        }
        if region.ends_with(&format!(".{}", KV_B[1])) { continue; }
        // The indexer's two matrices over the hidden state lie one behind the other.
        let tensors = match region.strip_suffix(INDEX_KW) {
            Some(indexer) if indexer.ends_with("indexer.") => vec![format!("{indexer}wk.weight"), format!("{indexer}weights_proj.weight")],
            _ => vec![region.clone()],
        };
        let mut at = 0;
        for tensor in tensors {
            let found = catalog.get(&tensor)?;
            let element = match &found.stored {
                Stored::Exact(dtype) => if *dtype == cuteafd_core::DType::F32 { 4 } else { 2 },
                Stored::Int8Row | Stored::Decoded { .. } => { out.push(Fill::Rows { tensor }); at = extent; continue; }
                Stored::Fitq { .. } | Stored::Plain8Rot64 | Stored::NativeVisionFq6 { .. } | Stored::Fp8 => {
                    bail!("{tensor} is encoded and has no region of its own")
                }
            };
            let (height, stride) = match found.shape[..] { [n, k] => (n, k * element), _ => (1, found.shape.iter().product::<usize>() * element) };
            let split = core_split(tensor.strip_suffix(".weight").unwrap_or(&tensor), AttentionPlacement::Context);
            let (rows, columns) = match split.filter(|_| gpus > 1) {
                Some(CoreSplit::Output) => (gpu * (height / gpus)..(gpu + 1) * (height / gpus), 0..stride),
                Some(CoreSplit::Input) => {
                    ensure!(stride % (gpus * element) == 0, "{tensor}: {gpus} cards cannot split {stride}-byte rows");
                    let width = stride / gpus;
                    (0..height, gpu * width..(gpu + 1) * width)
                }
                Some(CoreSplit::Whole) | None => (0..height, 0..stride),
            };
            let bytes = rows.len() * columns.len();
            out.push(Fill::Slice { region: region.clone(), at, part: part(&tensor)?, stride, rows, columns });
            at += bytes;
        }
        ensure!(at == extent, "{region}: {at} bytes for a region of {}", extent);
    }
    Ok(out)
}

/// Takes one head of `kv_b`, BF16 `[nope + v, latent]`, apart: `[latent, nope]` rotates into the query, and
/// `[v, latent]` makes the values.
fn split_head(head: &[u8], nope: usize, latent: usize, key: &mut [u8]) -> usize {
    for n in 0..nope {
        for l in 0..latent {
            let (from, to) = ((n * latent + l) * 2, (l * nope + n) * 2);
            key[to..to + 2].copy_from_slice(&head[from..from + 2]);
        }
    }
    nope * latent * 2
}

/// cos and sin of `position * theta^(-2i / dim)` in FP32, all cosines of a position first, as for GLM-5.3.
fn angles(cfg: &GlmLoopConfig, positions: Range<usize>) -> Vec<u8> {
    let dim = cfg.qk_rope_head_dim;
    let mut out = vec![0; positions.len() * dim * 4];
    write_angles(dim, cfg.rope_theta as f32, positions.start, &mut out);
    out
}

fn write_angles(dim: usize, theta: f32, start: usize, out: &mut [u8]) {
    for i in 0..dim / 2 {
        let f = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
        for (row, dst) in out.chunks_exact_mut(dim * 4).enumerate() {
            let angle = (start + row) as f32 * f;
            let at = i * 4;
            dst[at..at + 4].copy_from_slice(&angle.cos().to_le_bytes());
            let at = at + dim * 2;
            dst[at..at + 4].copy_from_slice(&angle.sin().to_le_bytes());
        }
    }
}

#[path = "weights_push.rs"]
pub mod push;

/// Reads what [`fills`] lists and writes it to `sink`. `context` is the number of positions of the RoPE table.
pub fn stage(view: &CheckpointView, cfg: &GlmLoopConfig, fills: &[Fill], context: usize, sink: &mut impl Fitq2ArenaSink) -> Result<()> {
    stage_window(view, cfg, fills, context, sink, Vec::new())
}

fn stage_window(view: &CheckpointView, cfg: &GlmLoopConfig, fills: &[Fill], context: usize, sink: &mut impl Fitq2ArenaSink,
    mut window: Vec<u8>) -> Result<()> {
    let mut reader = Fitq2SourceReader::new(view.snapshot());
    for fill in fills {
        match fill {
            Fill::Slice { region, at, part, stride, rows, columns } => {
                let width = columns.len();
                if *columns == (0..*stride) {
                    let batch = (WINDOW / stride).max(1);
                    for start in rows.clone().step_by(batch) {
                        let count = batch.min(rows.end - start);
                        window.resize(count * stride, 0);
                        reader.read_exact_at(part, (start * stride) as u64, &mut window)?;
                        sink.write_view(region, at + (start - rows.start) * stride, &window)?;
                    }
                } else {
                    let batch = (WINDOW / (stride + width)).max(1);
                    let mut packed = Vec::new();
                    for start in rows.clone().step_by(batch) {
                        let count = batch.min(rows.end - start);
                        window.resize(count * stride, 0);
                        reader.read_exact_at(part, (start * stride) as u64, &mut window)?;
                        packed.clear();
                        packed.reserve(count * width);
                        for row in window.chunks_exact(*stride) {
                            packed.extend_from_slice(&row[columns.clone()]);
                        }
                        sink.write_view(region, at + (start - rows.start) * width, &packed)?;
                    }
                }
            }
            Fill::KvB { tensor, part, heads } => {
                let (nope, v, latent) = (cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank);
                let mut key = vec![0; nope * latent * 2];
                window.resize((nope + v) * latent * 2, 0);
                for (n, head) in heads.clone().enumerate() {
                    reader.read_exact_at(part, (head * window.len()) as u64, &mut window)?;
                    let values = split_head(&window, nope, latent, &mut key);
                    sink.write_view(&format!("{tensor}.{}", KV_B[0]), n * key.len(), &key)?;
                    sink.write_view(&format!("{tensor}.{}", KV_B[1]), n * v * latent * 2, &window[values..])?;
                }
            }
            Fill::Rows { tensor } => {
                let manifest = view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?;
                stage_bf16_rows(&Bf16Rows::open(view.snapshot(), manifest, tensor)?, tensor, sink)?;
            }
            Fill::Angles => for start in (0..context).step_by(1 << 16) {
                let end = context.min(start + (1 << 16));
                sink.write_view("cos_sin", start * cfg.qk_rope_head_dim * 4, &angles(cfg, start..end))?;
            }
        }
    }
    Ok(())
}

/// The loaded weights of one GPU.
pub struct Weights<'a> {
    cfg: GlmLoopConfig,
    exact: BTreeMap<String, Allocation<'a>>,
    encoded: BTreeMap<String, CoreWeights<'a>>,
    plain8_rot64: BTreeMap<String, Plain8Rot64Weights<'a>>,
    /// On GPU 0.
    embedding: Option<TokenEmbedding<'a>>,
}

pub use crate::shared::dense_trellis::projections::Loaded;

impl<'a> Weights<'a> {
    pub fn load(device: Device<'a>, catalog: &Catalog, view: &CheckpointView, card: &DenseCard, arena: &DeviceWeightArena<'a>,
        gpu: usize, gpus: usize, context: usize) -> Result<Self> {
        ensure!(arena.layout().views() == card.arena.views(), "GLM-5.4's weight arena differs from the plan");
        let mut sink = DeviceWeightArenaSink::new(device, arena)?;
        stage(view, &catalog.cfg, &fills(catalog, view, card, gpu, gpus)?, context, &mut sink)?;
        stage_dense_projections(view.snapshot(), &card.staging, &mut sink)?;
        stage_plain8_rot64(view.snapshot(), &card.plain8_rot64, &mut sink)?;
        // Refuses a region that is not covered completely.
        let exact = sink.into_allocations()?;
        let manifest = view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?;
        Self::bind(catalog, card, gpu, exact, |table| {
            if matches!(catalog.get(catalog::EMBEDDING)?.stored, Stored::Int8Row) {
                return TokenEmbedding::resident(Bf16Rows::open(view.snapshot(), manifest, catalog::EMBEDDING)?, table);
            }
            let record = manifest.records.get(catalog::EMBEDDING).context("the package has no embedding")?;
            let part = PhysicalPart::from_record(record, "data")?;
            TokenEmbedding::resident_shard(EmbedSource { path: view.snapshot().join(part.shard), offset: part.byte_offset,
                vocab: catalog.cfg.vocab_size, hidden: catalog.cfg.hidden, snapshot: Some(view.snapshot().to_owned()), tensor_name: part.tensor_name }, table)
        })
    }

    fn bind(catalog: &Catalog, card: &DenseCard, gpu: usize, mut exact: BTreeMap<String, Allocation<'a>>,
        bind_embedding: impl FnOnce(Allocation<'a>) -> Result<TokenEmbedding<'a>>) -> Result<Self> {
        let encoded = take_dense_weights(&card.staging, &mut exact)?;
        let plain8_rot64 = take_plain8_rot64_weights(&card.plain8_rot64, &mut exact)?;
        let embedding = exact.remove(catalog::EMBEDDING).map(bind_embedding).transpose()?;
        ensure!(embedding.is_some() == (gpu == 0), "GLM-5.4's embedding belongs on GPU 0");
        Ok(Self { cfg: catalog.cfg.clone(), exact, encoded, plain8_rot64, embedding })
    }

    /// The allocation behind all of them.
    pub fn owner(&self) -> Result<Owner> {
        let backing = self.exact.values().find_map(Allocation::weight_backing).context("GLM-5.4's weights are in no arena")?;
        Ok(Owner::device(backing.id, backing.buffer))
    }

    pub fn embedding(&self) -> Result<&TokenEmbedding<'a>> { self.embedding.as_ref().context("GLM-5.4 has its embedding on GPU 0") }

    /// An unencoded region.
    pub fn buffer(&self, name: &str) -> Result<Buffer> {
        Ok(self.exact.get(name).with_context(|| format!("GLM-5.4 has no weight {name}"))?.buffer)
    }

    pub fn weight(&self, weight: Weight) -> Result<Buffer> { self.buffer(&region(&self.cfg, weight)) }

    pub fn matrix(&self, layer: usize, which: Matrix) -> Result<Loaded<'_, 'a>> { self.named(&matrix(&self.cfg, layer, which)) }

    /// Whether `layer`'s `indexer.wk` is stored as a native FITQ encoded matrix (kept separate from `weights_proj`).
    pub fn is_encoded_index_k(&self, layer: usize) -> bool {
        let name = layer_tensor(&self.cfg, layer, Operand::IndexK);
        self.encoded.contains_key(name.strip_suffix(".weight").unwrap_or(&name))
    }

    pub fn head(&self) -> Result<Loaded<'_, 'a>> { self.named(catalog::HEAD) }

    fn named(&self, name: &str) -> Result<Loaded<'_, 'a>> {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        if let Some(weights) = self.plain8_rot64.get(stem) {
            return Ok(Loaded::Plain8Rot64(weights));
        }
        match self.encoded.get(stem) {
            Some(weights) => Ok(Loaded::Encoded(weights)),
            None => Ok(Loaded::Bf16(self.buffer(name)?)),
        }
    }

    pub fn encoded(&self) -> impl Iterator<Item = &CoreWeights<'a>> { self.encoded.values() }
}

impl<'a> Matrices<'a> for Weights<'a> {
    type Matrix = Matrix;

    fn matrix(&self, layer: usize, which: Matrix) -> Result<Loaded<'_, 'a>> { Weights::matrix(self, layer, which) }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;


#[path = "weights_mtp.rs"]
pub mod mtp;
