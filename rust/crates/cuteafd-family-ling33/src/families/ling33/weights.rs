//! The dense weights of one card. The card's arena layout says what it holds; [`fills`] finds what goes into each
//! region, for the mount and for a push, and [`Weights`] holds the result by the names of the launch list.
//!
//! The dSpark drafter is a checkpoint of its own with a weight set of its own, in `draft.rs` (#1396).
use super::layers::{Matrix, Weight};
use crate::shared::{
    dense_trellis::{projections::Matrices, CoreWeights},
    fitq2_staging::{stage_bf16_rows, take_dense_weights, DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2Stager},
    memory::{device::{Allocation, Device}, weight_arena::DeviceWeightArena},
    token_io::{EmbedSource, TokenEmbedding},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_io::formats::fitq2::{Bf16Rows, Kind, Manifest, Record};
use cuteafd_loader_ling33::families::ling33::{
    catalog::{core_split, layer_tensor, Operand, EMBEDDING, FINAL_NORM, HEAD, LAYERS},
    dense::{DenseCard, CONV_W, INDEX_W_IKW, INV_FREQ, W_KC_T, W_VC_T},
    launch::Launch,
    Ling33Config,
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{dense_batch_peak_transient_bytes, exact_batch_peak_transient_bytes, DenseProjectionStaging,
            ExactTensorStaging, PhysicalPart, EXACT_STREAM_CHUNK_BYTES},
        trellis_core::CoreSplit,
    },
    placement::AttentionPlacement,
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

/// The dense plan of one card.
#[derive(Clone, Copy)]
pub struct Card<'p> {
    pub cfg: &'p Ling33Config,
    pub view: &'p CheckpointView,
    /// Everything the card holds but the experts.
    pub arena: &'p WeightArenaLayout,
    /// Its encoded matrices.
    pub staging: &'p [DenseProjectionStaging],
    pub gpu: usize,
    pub gpus: usize,
}

impl<'p> Card<'p> {
    pub fn of(launch: &'p Launch, gpu: usize) -> Self {
        let DenseCard { arena, staging, .. } = &launch.dense.cards[gpu];
        Self { cfg: &launch.catalog.cfg, view: &launch.view, arena, staging, gpu, gpus: launch.shape.gpus }
    }

    /// How the cards share an encoded matrix, by its stem.
    pub fn split(gpus: usize, stem: &str) -> Option<CoreSplit> {
        core_split(stem, AttentionPlacement::Layers).map(|split| if gpus == 1 { CoreSplit::Whole } else { split })
    }
}

/// The region of an operand.
pub fn region(cfg: &Ling33Config, weight: Weight) -> String {
    let layer = |layer, operand| layer_tensor(cfg, layer, operand);
    let joined = |layer: usize, name: &str| format!("{LAYERS}{layer}.attention.{name}");
    match weight {
        Weight::InputNorm(l) => layer(l, Operand::InputNorm),
        Weight::PostNorm(l) => layer(l, Operand::PostAttentionNorm),
        Weight::FinalNorm => FINAL_NORM.into(),
        Weight::InvFreq => INV_FREQ.into(),
        Weight::Router(l) => layer(l, Operand::Router),
        Weight::RouterBias(l) => layer(l, Operand::RouterBias),
        Weight::ConvW(l) => joined(l, CONV_W),
        Weight::ALog(l) => layer(l, Operand::ALog),
        Weight::DtBias(l) => layer(l, Operand::DtBias),
        Weight::ONorm(l) => layer(l, Operand::ONorm),
        Weight::QNorm(l) => layer(l, Operand::QANorm),
        Weight::KvNorm(l) => layer(l, Operand::KvANorm),
        Weight::KeyUp(l) => joined(l, W_KC_T),
        Weight::ValueUp(l) => joined(l, W_VC_T),
        Weight::IndexQ(l) => layer(l, Operand::IndexQ),
        Weight::IndexKw(l) => joined(l, &format!("indexer.{INDEX_W_IKW}")),
        Weight::IndexNorm(l) => layer(l, Operand::IndexKNorm),
        Weight::IndexNormBias(l) => layer(l, Operand::IndexKNormBias),
        Weight::IndexApe(l) => layer(l, Operand::IndexApe),
    }
}

/// The name of a matrix: an encoded one is found by its stem, one in 16 bits by its region.
pub fn matrix(cfg: &Ling33Config, layer: usize, matrix: Matrix) -> String {
    layer_tensor(cfg, layer, match matrix {
        Matrix::Q => Operand::Q,
        Matrix::K => Operand::K,
        Matrix::V => Operand::V,
        Matrix::Decay => Operand::F,
        Matrix::OutGate => Operand::G,
        Matrix::Beta => Operand::B,
        Matrix::QA => Operand::QA,
        Matrix::KvA => Operand::KvA,
        Matrix::QB => Operand::QB,
        Matrix::HeadGate => Operand::HeadGate,
        Matrix::O => Operand::O,
        Matrix::Gate => Operand::Gate,
        Matrix::Up => Operand::Up,
        Matrix::Down => Operand::Down,
    })
}

/// `rows` of a stored tensor with `stride` bytes a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Source {
    pub name: String,
    pub part: PhysicalPart,
    pub stride: usize,
    pub rows: Range<usize>,
}

impl Source {
    fn bytes(&self) -> usize { self.rows.len() * self.stride }
}

/// What becomes of the stored bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convert {
    Copy,
    /// BF16 to FP32.
    Widen,
    /// Every BF16 `[rows, columns]` block of a head to `[columns, rows]`.
    Transpose([usize; 2]),
}

impl Convert {
    fn growth(self) -> usize { if self == Self::Widen { 2 } else { 1 } }

    /// `input` is a whole number of values, or of heads.
    fn apply(self, input: &[u8], out: &mut [u8]) {
        match self {
            Self::Copy => out.copy_from_slice(input),
            Self::Widen => for (value, out) in input.chunks_exact(2).zip(out.chunks_exact_mut(4)) {
                out.copy_from_slice(&[0, 0, value[0], value[1]]);
            },
            Self::Transpose(shape) => {
                let block = shape[0] * shape[1] * 2;
                for (head, out) in input.chunks_exact(block).zip(out.chunks_exact_mut(block)) { transpose(head, shape, out); }
            }
        }
    }
}

pub(super) fn transpose(head: &[u8], [rows, columns]: [usize; 2], out: &mut [u8]) {
    for (row, values) in head.chunks_exact(columns * 2).enumerate() {
        for (column, value) in values.chunks_exact(2).enumerate() {
            out[(column * rows + row) * 2..][..2].copy_from_slice(value);
        }
    }
}

/// What goes into one region, encoded matrices aside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fill {
    /// Stored tensors, one behind the other.
    Stored { sources: Vec<Source>, convert: Convert },
    /// A matrix whose rows the host decodes to BF16.
    Rows,
    /// The frequencies of the RoPE pairs.
    InvFreq,
}

/// The stored tensors of a region that has another name than its tensor.
fn joined(region: &str) -> Option<(Vec<String>, bool)> {
    let (attention, name) = region.rsplit_once('.')?;
    let of = |names: [&str; 3]| names.map(|name| format!("{attention}.{name}.weight")).to_vec();
    match name {
        CONV_W => Some((of(["q_conv1d", "k_conv1d", "v_conv1d"]), false)),
        INDEX_W_IKW => Some((of(["wk", "weights_proj", "wk_gate"]), false)),
        W_KC_T => Some((vec![format!("{attention}.w_kc")], true)),
        W_VC_T => Some((vec![format!("{attention}.w_vc")], true)),
        _ => None,
    }
}

/// Decoded to BF16 while loading: the embedding, `kv_a`, and a head without output rotation. FITQ may store a single
/// one of them as it is.
fn decoded(record: &Record) -> bool { record.kind == Kind::Int8Row || record.kind.encoding().is_some() }

fn manifest(view: &CheckpointView) -> Result<&Manifest> { view.fitq2().context("Ling-3.3 needs a FITQ 2.0 manifest") }

/// What fills each region of `card` but the encoded matrices.
pub fn fills(card: &Card) -> Result<BTreeMap<String, Fill>> {
    let manifest = manifest(card.view)?;
    let encoded = card.staging.iter().flat_map(DenseProjectionStaging::arena_regions).map(|(name, _)| name).collect::<BTreeSet<_>>();
    ensure!(encoded.iter().all(|name| card.arena.view(name).is_some()), "Ling-3.3 card {}: an encoded matrix has no region", card.gpu);
    card.arena.views().iter().filter(|(name, _)| !encoded.contains(*name))
        .map(|(name, extent)| Ok((name.clone(), fill(card, manifest, name, extent.bytes())?))).collect()
}

fn fill(card: &Card, manifest: &Manifest, region: &str, bytes: usize) -> Result<Fill> {
    if region == INV_FREQ {
        ensure!(bytes == card.cfg.qk_rope_dim / 2 * 4, "{region}: {bytes} bytes for {} pairs", card.cfg.qk_rope_dim / 2);
        return Ok(Fill::InvFreq);
    }
    let (names, transposed) = joined(region).unwrap_or_else(|| (vec![region.to_owned()], false));
    let mut convert = Convert::Copy;
    let mut sources = Vec::new();
    for name in names {
        let record = manifest.records.get(&name).with_context(|| format!("{region}: the package lacks {name}"))?;
        if decoded(record) {
            let &[rows, columns] = record.shape.as_slice() else { bail!("{name}: not a matrix") };
            ensure!(name == region && bytes == 2 * rows * columns, "{region}: {bytes} bytes for all rows of {name} in BF16");
            return Ok(Fill::Rows);
        }
        ensure!(record.kind == Kind::Exact, "{name} is encoded and has no region of its own");
        let part = PhysicalPart::from_record(record, "data")?;
        let &[rows, ref row @ ..] = record.shape.as_slice() else { bail!("{name}: a scalar") };
        let stride = usize::try_from(part.byte_length)? / rows;
        let dtype = &record.parts["data"].dtype;
        if region.ends_with(CONV_W) {
            ensure!(*dtype == DType::Bf16, "{name}: expected BF16, found {dtype:?}");
            convert = Convert::Widen;
        } else if transposed {
            let &[height, width] = row else { bail!("{name}: expected a matrix per head, found {:?}", record.shape) };
            ensure!(*dtype == DType::Bf16, "{name}: expected BF16, found {dtype:?}");
            convert = Convert::Transpose([height, width]);
        }
        sources.push(Source { name, part, stride, rows: 0..rows });
    }
    let whole = sources.iter().map(Source::bytes).sum::<usize>() * convert.growth();
    if bytes != whole {
        ensure!(bytes * card.gpus == whole && !region.ends_with(INDEX_W_IKW) && sources.iter().all(|s| s.rows.len() % card.gpus == 0),
            "{region}: {bytes} bytes on card {} of {}, and {whole} in the package", card.gpu, card.gpus);
        ensure!(Card::split(card.gpus, region.strip_suffix(".weight").unwrap_or(region)) != Some(CoreSplit::Input),
            "{region}: only an encoded matrix can be split by its inputs, and this package stores it in 16 bits");
        for source in &mut sources {
            let share = source.rows.len() / card.gpus;
            source.rows = card.gpu * share..(card.gpu + 1) * share;
        }
    }
    Ok(Fill::Stored { sources, convert })
}

/// `1 / theta^(2k / dim)` in FP32, as the official model computes it on the host.
fn inv_freq(cfg: &Ling33Config) -> Vec<u8> {
    let mut out = vec![0; cfg.qk_rope_dim / 2 * 4];
    write_inv_freq(cfg.rope_theta, cfg.qk_rope_dim, 0, &mut out);
    out
}

pub(super) fn write_inv_freq(theta: f64, dim: usize, first: usize, out: &mut [u8]) {
    for (pair, out) in out.chunks_exact_mut(4).enumerate() {
        let power = theta.powf((2 * (first + pair)) as f64 / dim as f64) as f32;
        out.copy_from_slice(&(1.0 / power).to_le_bytes());
    }
}

/// The stored tensors in file order, each cut to the card's rows.
fn stored(fills: &BTreeMap<String, Fill>) -> Vec<ExactTensorStaging> {
    let mut out = fills.values().filter_map(|fill| match fill { Fill::Stored { sources, .. } => Some(sources), _ => None }).flatten()
        .map(|source| {
            let mut part = source.part.clone();
            part.byte_offset += (source.rows.start * source.stride) as u64;
            part.byte_length = source.bytes() as u64;
            ExactTensorStaging { record_name: source.name.clone(), layer: -1, role: String::new(), dtype: DType::Bf16,
                shape: vec![source.rows.len(), source.stride / 2], part }
        }).collect::<Vec<_>>();
    out.sort_by(|a, b| (&a.part.shard, a.part.byte_offset).cmp(&(&b.part.shard, b.part.byte_offset)));
    out
}

/// Puts stored tensors in their regions.
struct Regions<'s> {
    /// By tensor: its region, where it starts there in stored bytes, and what becomes of it.
    places: BTreeMap<&'s str, (&'s str, usize, Convert)>,
    sink: &'s mut dyn Fitq2ArenaSink,
    scratch: Vec<u8>,
}

impl<'s> Regions<'s> {
    fn new(fills: &'s BTreeMap<String, Fill>, sink: &'s mut dyn Fitq2ArenaSink) -> Self {
        let mut places = BTreeMap::new();
        for (region, fill) in fills {
            let Fill::Stored { sources, convert } = fill else { continue };
            let mut at = 0;
            for source in sources {
                places.insert(source.name.as_str(), (region.as_str(), at, *convert));
                at += source.bytes();
            }
        }
        Self { places, sink, scratch: vec![0; scratch_bytes(fills)] }
    }
}

impl Fitq2ArenaSink for Regions<'_> {
    fn write_view(&mut self, tensor: &str, offset: usize, bytes: &[u8]) -> Result<()> {
        let &(region, at, convert) = self.places.get(tensor).with_context(|| format!("{tensor} belongs to no region"))?;
        if convert == Convert::Copy { return self.sink.write_view(region, at + offset, bytes); }
        if let Convert::Transpose([rows, columns]) = convert {
            ensure!(offset % (rows * columns * 2) == 0 && bytes.len() % (rows * columns * 2) == 0, "{tensor}: a read ends inside a head");
        }
        let out = &mut self.scratch[..bytes.len() * convert.growth()];
        convert.apply(bytes, out);
        self.sink.write_view(region, (at + offset) * convert.growth(), out)
    }

    fn zero_view(&mut self, tensor: &str, _: usize, _: usize) -> Result<()> { bail!("{tensor}: a stored tensor has no padding") }
}

/// Bytes of the buffer for converted tensors. The ring passes on at most one chunk at a time.
fn scratch_bytes(fills: &BTreeMap<String, Fill>) -> usize {
    fills.values().filter_map(|fill| match fill {
        Fill::Stored { sources, convert } if *convert != Convert::Copy =>
            sources.iter().map(|source| source.bytes().min(EXACT_STREAM_CHUNK_BYTES) * convert.growth()).max(),
        _ => None,
    }).max().unwrap_or(0)
}

/// Host memory of [`stage`]: its three steps run one after the other.
pub fn mount_host_bytes(card: &Card) -> Result<u64> {
    let (manifest, fills) = (manifest(card.view)?, fills(card)?);
    let mut most = exact_batch_peak_transient_bytes(&stored(&fills))? + scratch_bytes(&fills) as u64;
    if !card.staging.is_empty() { most = most.max(dense_batch_peak_transient_bytes(card.staging)?); }
    for name in fills.iter().filter(|(_, fill)| **fill == Fill::Rows).map(|(name, _)| name) {
        let record = &manifest.records[name];
        most = most.max(Bf16Rows::host_bytes(&record.kind, [record.shape[0], record.shape[1]])? as u64);
    }
    Ok(most)
}

/// Reads a card's weights through the mount into `sink`, with at most `admitted` bytes of host memory.
pub fn stage(card: &Card, admitted: u64, sink: &mut dyn Fitq2ArenaSink) -> Result<()> {
    let needed = mount_host_bytes(card)?;
    ensure!(needed <= admitted, "Ling-3.3 card {}: loading takes {needed} bytes of host memory, {admitted} are admitted", card.gpu);
    let fills = fills(card)?;
    let mut ring = Fitq2Stager::new(card.view.snapshot());
    ring.exact_tensors(&stored(&fills), &mut Regions::new(&fills, sink))?;
    ring.dense_projections(card.staging, sink)?;
    drop(ring);
    for (region, fill) in &fills {
        match fill {
            Fill::Stored { .. } => {}
            Fill::Rows => stage_bf16_rows(&Bf16Rows::open(card.view.snapshot(), manifest(card.view)?, region)?, region, sink)?,
            Fill::InvFreq => sink.write_view(region, 0, &inv_freq(card.cfg))?,
        }
    }
    Ok(())
}

/// The loaded weights of one card.
pub struct Weights<'a> {
    cfg: Ling33Config,
    exact: BTreeMap<String, Allocation<'a>>,
    encoded: BTreeMap<String, CoreWeights<'a>>,
    embedding: Option<TokenEmbedding<'a>>,
}

pub use crate::shared::dense_trellis::projections::Loaded;

impl<'a> Weights<'a> {
    /// Through the mount, with at most `admitted` bytes of host memory ([`mount_host_bytes`]).
    pub fn load(device: Device<'a>, card: &Card, arena: &DeviceWeightArena<'a>, admitted: u64) -> Result<Self> {
        ensure!(arena.layout().views() == card.arena.views(), "Ling-3.3's weight arena differs from the plan");
        let mut sink = DeviceWeightArenaSink::new(device, arena)?;
        stage(card, admitted, &mut sink)?;
        // Refuses a region that is not covered completely.
        let exact = sink.into_allocations()?;
        let (manifest, snapshot) = (manifest(card.view)?, card.view.snapshot());
        Self::bind(card, exact, |table| {
            let record = manifest.records.get(EMBEDDING).context("the package has no embedding")?;
            if decoded(record) { return TokenEmbedding::resident(Bf16Rows::open(snapshot, manifest, EMBEDDING)?, table); }
            let part = PhysicalPart::from_record(record, "data")?;
            TokenEmbedding::resident_shard(EmbedSource { path: snapshot.join(part.shard), offset: part.byte_offset, vocab: card.cfg.vocab,
                hidden: card.cfg.hidden, snapshot: Some(snapshot.to_owned()), tensor_name: part.tensor_name }, table)
        })
    }

    pub(super) fn bind(card: &Card, mut exact: BTreeMap<String, Allocation<'a>>,
        embedding: impl FnOnce(Allocation<'a>) -> Result<TokenEmbedding<'a>>) -> Result<Self> {
        let encoded = take_dense_weights(card.staging, &mut exact)?;
        let embedding = exact.remove(EMBEDDING).map(embedding).transpose()?;
        Ok(Self { cfg: card.cfg.clone(), exact, encoded, embedding })
    }

    /// Identity and extent of the one allocation behind all of them.
    pub fn backing(&self) -> Result<crate::shared::memory::device::WeightArenaBacking<'_>> {
        self.exact.values().find_map(Allocation::weight_backing).context("Ling-3.3's weights are in no arena")
    }

    pub fn embedding(&self) -> Result<&TokenEmbedding<'a>> { self.embedding.as_ref().context("this card has no Ling-3.3 embedding") }

    /// An unencoded region.
    pub fn buffer(&self, name: &str) -> Result<Buffer> {
        Ok(self.exact.get(name).with_context(|| format!("this card has no Ling-3.3 weight {name}"))?.buffer)
    }

    pub fn weight(&self, weight: Weight) -> Result<Buffer> { self.buffer(&region(&self.cfg, weight)) }

    pub fn matrix(&self, layer: usize, which: Matrix) -> Result<Loaded<'_, 'a>> { self.named(&matrix(&self.cfg, layer, which)) }

    pub fn head(&self) -> Result<Loaded<'_, 'a>> { self.named(HEAD) }

    fn named(&self, name: &str) -> Result<Loaded<'_, 'a>> {
        match self.encoded.get(name.strip_suffix(".weight").unwrap_or(name)) {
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
pub(crate) mod tests;
