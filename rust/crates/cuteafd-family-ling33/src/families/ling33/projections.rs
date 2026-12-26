//! Runs a matrix of the launch list in the form the package stores it.
use super::{layers::{Matrix, Op, Schedule}, owners::Owner, weights::{matrix, Loaded, Weights}};
use crate::shared::{dense_trellis::{codebook, retain_partial, retain_partial_live, CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    memory::{device::{Allocation, Device}, Tag}, prefix::view};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, TrellisDType, TrellisRoute, FITQ_A8_DECODE_MAX_ROWS}, DecodeStepHeaderDeviceRef as Header, draft_projection::DraftProjections, programs::Programs, Bf16F32Add, CuteafdDeviceBuffer as Buffer,
    F32Bf16Narrow};
use cuteafd_loader_ling33::families::ling33::{dense::{DenseCard, DensePrecision}, Ling33Attention, Ling33Config};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use std::{collections::{BTreeMap, BTreeSet}, ffi::c_void};

/// The rows of a decode step that count, as the card has them: of the whole step, and of its rows from 64 on. A step runs in a
/// row bucket, and everything it launches gets the bucket's rows and these. A prefill unit has none; all its rows count.
#[derive(Debug, Clone, Copy)]
pub struct Live {
    pub all: Header,
    pub rest: Header,
}

/// Inputs and outputs of a matrix on one of `gpus` GPUs. A KDA layer's heads and an MLP's inner width are shared out
/// between two; an MLA layer is whole on its own.
pub fn matrix_shape(cfg: &Ling33Config, layer: usize, matrix: Matrix, gpus: usize) -> [usize; 2] {
    let kda = cfg.kda_width() / gpus;
    let inner = if cfg.is_moe(layer) { cfg.shared_intermediate } else { cfg.dense_intermediate } / gpus;
    let mla = cfg.attention[layer] == Ling33Attention::SparseMla;
    match matrix {
        Matrix::Q | Matrix::K | Matrix::V | Matrix::Decay | Matrix::OutGate => [cfg.hidden, kda],
        Matrix::Beta => [cfg.hidden, cfg.heads / gpus],
        Matrix::QA => [cfg.hidden, cfg.q_lora_rank],
        Matrix::KvA => [cfg.hidden, cfg.kv_lora_rank + cfg.qk_rope_dim],
        Matrix::QB => [cfg.q_lora_rank, cfg.heads * (cfg.qk_nope_dim + cfg.qk_rope_dim)],
        Matrix::HeadGate => [cfg.hidden, cfg.heads],
        Matrix::O if mla => [cfg.heads * cfg.v_head_dim, cfg.hidden],
        Matrix::O => [kda, cfg.hidden],
        Matrix::Gate | Matrix::Up => [cfg.hidden, inner],
        Matrix::Down => [inner, cfg.hidden],
    }
}

/// Inputs, outputs, 2 if the inputs are split between two GPUs, width and codebook.
type Key = (usize, usize, usize, usize, String);

fn key([k, n]: [usize; 2], weights: &CoreWeights<'_>) -> Key {
    let side = match weights.side { TrellisSide::Output => 1, TrellisSide::Input => 2 };
    (k, n, side, weights.width(), codebook(weights).to_owned())
}

pub struct Projections<'a> {
    bf16: DraftProjections<'a>,
    encoded: BTreeMap<Key, Projection<'a>>,
    /// Shared by all encoded matrices: they run one after the other on one stream.
    scratch: Option<ProjectionScratch<'a>>,
    /// INT8 decode of several matrices over one input in one launch: by layer and first matrix, with the outputs side by
    /// side.
    stacked: BTreeMap<(usize, Matrix), A8StackKey>,
    stacks: BTreeMap<A8StackKey, A8Stack<'a>>,
    joined: Option<Allocation<'a>>,
    precision: DensePrecision,
    /// Two GPUs: rounds a half for the other one, and adds both in FP32.
    halves: Option<(F32Bf16Narrow<'a>, Bf16F32Add<'a>)>,
}

impl<'a> Projections<'a> {
    /// `rows` is the larger of the decode rows and a prefill unit, `buckets` the rows that decode steps run with. The programs are
    /// loaded on `device`.
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, cfg: &Ling33Config, schedule: &Schedule, weights: &Weights<'a>,
        gpus: usize, card: &DenseCard, precision: DensePrecision, rows: usize, buckets: &[usize]) -> Result<Self> {
        let twins = |what: &str, missing: Vec<String>| { ensure!(missing.is_empty(), "Ling-3.3 cannot decode {what}; missing: {}", missing.join(", ")); Ok(()) };
        let mut exact = BTreeSet::new();
        let mut encoded = BTreeMap::new();
        let used = schedule.ops.iter().flat_map(|op| match *op {
            Op::Project { layer, matrix, .. } | Op::ProjectHalf { layer, matrix, .. } => vec![(layer, matrix)],
            Op::ProjectStack { layer, ref matrices, .. } => matrices.iter().map(|&matrix| (layer, matrix)).collect(),
            _ => Vec::new(),
        }).collect::<BTreeSet<_>>();
        for (layer, matrix) in used {
            let [k, n] = matrix_shape(cfg, layer, matrix, gpus);
            let weights = match weights.matrix(layer, matrix)? {
                Loaded::Bf16(_) => { exact.insert((k, n)); continue; }
                Loaded::Encoded(weights) => weights,
            };
            ensure!(weights.shape == [n, k], "layer {layer} {matrix:?} has {:?} instead of {:?}", weights.shape, [n, k]);
            let key = key([k, n], weights);
            if encoded.contains_key(&key) { continue; }
            let projection = device.run(|| {
                let mut projection = Projection::load_geometry_bits_base_only(programs, k, n, key.2, key.3, &key.4, rows, TrellisDType::Bf16)?;
                if precision.prefill.dense() { projection.program.bind_a8(programs)?; }
                if precision.decode.dense() {
                    projection.bind_a8_decode(programs)?;
                    let route = if key.2 == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
                    twins("this matrix", projection.bind_a8_decode_live(programs, route, buckets, true))?;
                }
                Ok(projection)
            }).with_context(|| format!("Ling-3.3 matrix {matrix:?} of layer {layer}"))?;
            encoded.insert(key, projection);
        }
        let bf16 = device.run(|| {
            let mut bf16 = DraftProjections::load_base_only(programs, &Vec::from_iter(exact), rows)?;
            twins("its BF16 matrices", bf16.bind_live(programs))?;
            Ok(bf16)
        })?;
        let scratch = card.scratch.as_ref().map(|layout| ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows }
            .allocate_packed(device, Tag::workspace("ling33/dense"))).transpose()?;
        ensure!(scratch.is_some() || encoded.is_empty(), "Ling-3.3's plan has no scratch for its encoded matrices");
        let stacked = schedule.ops.iter().filter_map(|op| {
            let Op::ProjectStack { layer, matrices, .. } = op else { return None };
            Some(((*layer, matrices[0]), card.stacks.get(matrix(cfg, *layer, matrices[0]).trim_end_matches(".weight"))?.clone()))
        }).collect::<BTreeMap<_, _>>();
        let mut stacks = BTreeMap::new();
        for key in stacked.values() {
            if stacks.contains_key(key) { continue; }
            let decode = card.scratch.as_ref().context("Ling-3.3's plan has no scratch for its stacked matrices")?.rows.min(FITQ_A8_DECODE_MAX_ROWS);
            stacks.insert(key.clone(), device.run(|| {
                let mut stack = A8Stack::load(programs, key.clone(), decode)?;
                twins("several matrices in one launch", stack.bind_live(programs, &buckets.iter().map(|&rows| rows.min(decode)).collect::<Vec<_>>()))?;
                Ok(stack)
            }).context("Ling-3.3's matrices in one launch")?);
        }
        let joined = (!stacks.is_empty()).then(|| Allocation::new(device, card.joined_bytes, Tag::workspace("ling33/joined"))).transpose()?;
        let halves = (gpus == 2).then(|| device.run(|| Ok((device.library.f32_bf16_narrow()?, device.library.bf16_f32_add()?)))).transpose()?;
        Ok(Self { bf16, encoded, scratch, stacked, stacks, joined, precision, halves })
    }

    /// What it has allocated on GPU `gpu`.
    pub fn owners(&self, gpu: usize) -> Vec<Owner> {
        let scratch = self.scratch.iter().flat_map(|scratch| scratch._owners.values()).map(|owner| (format!("ling33.dense.{gpu}.scratch"), owner));
        scratch.chain(self.joined.iter().map(|owner| (format!("ling33.dense.{gpu}.joined"), owner)))
            .map(|(id, owner)| Owner::device(id, owner.raw_buffer())).collect()
    }

    /// Fills what the launches keep between their steps. Nothing of it outlives a matrix but the address of the rotated rows,
    /// which is written once, when the scratch is made.
    #[cfg(test)]
    pub(super) fn poison(&self, device: Device<'_>, value: u8) -> Result<()> {
        let scratch = self.scratch.iter().flat_map(|scratch| &scratch.buffers).filter(|(name, _)| **name != "table").map(|(_, buffer)| *buffer);
        scratch.chain(self.joined.iter().map(|owner| owner.buffer)).try_for_each(|buffer| super::engine::poison(device, buffer, value))
    }

    /// The named parts of the scratch.
    #[cfg(test)]
    pub(super) fn scratch_parts(&self) -> BTreeMap<&'static str, Buffer> { self.scratch.iter().flat_map(|scratch| scratch.buffers.clone()).collect() }

    /// Products of the same input with several matrices of `layer`, all of `shape`: in one launch if the build has one for
    /// decode.
    ///
    /// # Safety
    /// As for [`Self::launch`], for every output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_stack(&self, weights: &Weights<'a>, shape: [usize; 2], layer: usize, matrices: &[Matrix], live: Option<Live>,
        rows: usize, input: Buffer, outputs: &[Buffer], stream: *mut c_void) -> Result<()> {
        ensure!(!matrices.is_empty() && matrices.len() == outputs.len(), "layer {layer}: {} outputs of {matrices:?}", outputs.len());
        let stack = self.stacked.get(&(layer, matrices[0])).and_then(|key| self.stacks.get(key));
        let (Some(stack), Some(joined), Some(counts)) = (stack, &self.joined, live) else {
            // SAFETY: the caller's contract.
            return matrices.iter().zip(outputs).try_for_each(|(&matrix, &output)| unsafe {
                self.launch(weights, shape, layer, matrix, live, rows, input, None, output, stream)
            });
        };
        let members = matrices.len();
        let mut parts = Vec::new();
        for &matrix in matrices {
            let Loaded::Encoded(weight) = weights.matrix(layer, matrix)? else { bail!("layer {layer} {matrix:?}: only encoded matrices are stacked") };
            parts.push(weight);
        }
        let (payloads, svhs) = (parts.iter().map(|weight| weight.payload.buffer).collect::<Vec<_>>(), parts.iter().map(|weight| weight.svh.buffer).collect::<Vec<_>>());
        let scratch = self.scratch.as_ref().context("no scratch")?;
        let of = |name: &str| scratch.buffers.get(name).copied().with_context(|| format!("the scratch has no {name}"));
        let (from, width) = (shape[0] * 2, shape[1] * 2);
        // The programs take 64 rows at a time.
        for start in (0..rows).step_by(FITQ_A8_DECODE_MAX_ROWS) {
            let count = FITQ_A8_DECODE_MAX_ROWS.min(rows - start);
            let counts = if start == 0 { counts.all } else { counts.rest };
            stack.launch_live(count, A8StackBuffers { input: view(input, start * from, count * from)?, suh: parts[0].suh.buffer, payloads: &payloads,
                svhs: &svhs, scratch: of("a8_decode")?, accumulator: of("accumulator")?,
                output: view(joined.buffer, start * members * width, count * members * width)? }, Some(counts), stream)?;
        }
        for (n, &output) in outputs.iter().enumerate() {
            let source = view(joined.buffer, n * width, (rows - 1) * members * width + width)?;
            // SAFETY: two buffers of this device with `rows` rows, ordered on the stream that wrote the source.
            unsafe { joined.device.library.copy_device_rows_async(view(output, 0, rows * width)?, source, width, rows, width, members * width, stream)?; }
        }
        Ok(())
    }

    fn of(&self, shape: [usize; 2], weight: &CoreWeights<'_>) -> Result<(&Projection<'a>, &ProjectionScratch<'a>)> {
        let found = self.encoded.get(&key(shape, weight)).with_context(|| format!("no program for a matrix of {shape:?}"))?;
        Ok((found, self.scratch.as_ref().context("no scratch")?))
    }

    /// The count for the programs of an encoded matrix. Decode in 16 bits has no such programs: it calculates the whole bucket,
    /// of whose other rows nothing is stored or read.
    fn counted(&self, live: Option<Live>) -> Option<Header> { live.filter(|_| self.precision.decode.dense()).map(|live| live.all) }

    /// The product before its output transform, into `sum` (FP32).
    #[allow(clippy::too_many_arguments)]
    fn core(&self, weight: &CoreWeights<'_>, shape: [usize; 2], live: Option<Live>, rows: usize, input: Buffer, sum: Buffer,
        stream: *mut c_void) -> Result<()> {
        let (projection, scratch) = self.of(shape, weight)?;
        let input = Buffer { bytes: rows * shape[0] * 2, ..input };
        match (live, self.counted(live)) {
            (None, _) if self.precision.prefill.dense() => projection.core_a8_into(rows, input, weight, scratch, sum, stream),
            (_, Some(count)) => projection.core_a8_decode_into_live(rows, input, weight, scratch, sum, Some(count), stream),
            _ => projection.core_into(rows, input, weight, scratch, sum, stream),
        }
    }

    /// This GPU's half of a matrix split by its inputs, in BF16 and before the output transform, for [`Self::join`].
    /// `sum` takes the FP32 rows that it is rounded from.
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn half(&self, weights: &Weights<'a>, shape: [usize; 2], layer: usize, matrix: Matrix, live: Option<Live>,
        rows: usize, input: Buffer, sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let Loaded::Encoded(weight) = weights.matrix(layer, matrix)? else { bail!("layer {layer} {matrix:?}: two GPUs only share it encoded") };
        let count = rows * shape[1];
        ensure!(input.bytes >= rows * shape[0] * 2 && output.bytes >= count * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        self.core(weight, shape, live, rows, input, sum, stream)?;
        let (narrow, _) = self.halves.as_ref().context("a half on one GPU")?;
        let (from, to) = (Buffer { bytes: count * 4, ..sum }, Buffer { bytes: count * 2, ..output });
        match live {
            // SAFETY: the caller's contract; the count lies on the same device.
            Some(live) => unsafe { retain_partial_live(narrow, from, to, rows, shape[1], live.all.live_rows_ptr(), stream) },
            None => retain_partial(narrow, from, to, count, stream),
        }
    }

    /// `output` from the [`Self::half`]s of GPU 0 and GPU 1, which are added up in `sum` (FP32).
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn join(&self, weights: &Weights<'a>, shape: [usize; 2], layer: usize, matrix: Matrix, rows: usize, halves: [Buffer; 2],
        sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let Loaded::Encoded(weight) = weights.matrix(layer, matrix)? else { bail!("layer {layer} {matrix:?}: two GPUs only share it encoded") };
        let count = rows * shape[1];
        let of = |buffer: Buffer, bytes: usize| { ensure!(buffer.bytes >= bytes, "layer {layer} {matrix:?}: {rows} rows do not fit"); Ok(Buffer { bytes, ..buffer }) };
        let (_, add) = self.halves.as_ref().context("a half on one GPU")?;
        self.of(shape, weight)?.0.reduced(add, rows, of(halves[0], count * 2)?, of(halves[1], count * 2)?, of(sum, count * 4)?, weight,
            of(output, count * 2)?, stream)
    }

    /// `output = input * matrix`, both BF16 rows without gaps. On two GPUs `sum` is for a matrix split by its inputs, whose
    /// output is then this GPU's part.
    ///
    /// # Safety
    /// The buffers and the weights live on the device of `stream` until it has passed this launch, and nothing else
    /// uses `output` or the shared scratch meanwhile.
    pub unsafe fn launch(&self, weights: &Weights<'a>, shape: [usize; 2], layer: usize, matrix: Matrix, live: Option<Live>,
        rows: usize, input: Buffer, sum: Option<Buffer>, output: Buffer, stream: *mut c_void) -> Result<()> {
        let [k, n] = shape;
        ensure!(input.bytes >= rows * k * 2 && output.bytes >= rows * n * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        let output = Buffer { bytes: rows * n * 2, ..output };
        match weights.matrix(layer, matrix)? {
            // SAFETY: the caller's contract; the extents were checked.
            Loaded::Bf16(weight) => unsafe {
                let count = live.map_or(std::ptr::null(), |live| live.all.live_rows_ptr());
                Ok(self.bf16.launch_live(input.ptr, weight.ptr, output, rows, k, n, count, stream)?)
            },
            Loaded::Encoded(weight) => {
                let (projection, scratch) = self.of(shape, weight).with_context(|| format!("layer {layer} {matrix:?}"))?;
                if weight.side == TrellisSide::Input {
                    // A GPU's part of the shared expert, complete in itself.
                    let sum = sum.context("a split matrix on one GPU")?;
                    self.core(weight, shape, live, rows, input, sum, stream)?;
                    return Ok(projection.program.output_live(rows, sum, weight.svh.buffer, output, self.counted(live), stream)?);
                }
                let input = Buffer { bytes: rows * k * 2, ..input };
                match (live, self.counted(live)) {
                    (None, _) if self.precision.prefill.dense() => projection.local_a8(rows, input, weight, scratch, output, stream),
                    (None, _) => projection.local_prefill(rows, input, weight, scratch, output, stream),
                    (_, Some(count)) => projection.local_a8_decode_live(rows, input, weight, scratch, output, Some(count), stream),
                    (_, None) => projection.local(rows, input, weight, scratch, output, stream),
                }
            }
        }
    }
}
