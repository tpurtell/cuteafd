//! Runs the matrices of a family's launch list in the form its package stores them: encoded or BF16, one at a time or
//! several over one input, whole or as a GPU's half. The family names its matrices and says which ones its list uses.
use super::{codebook, retain_partial, retain_partial_live, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::{memory::{device::{Allocation, Device}, Tag}, prefix::view};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, TrellisDType, TrellisRoute, FITQ_A8_DECODE_MAX_ROWS}, DecodeStepHeaderDeviceRef as Header, draft_projection::DraftProjections, programs::Programs, Bf16F32Add, CuteafdDeviceBuffer as Buffer,
    F32Bf16Narrow};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{formats::trellis_core::ProjectionScratchLayout, plan::fitq_prefill::Policy};
use std::{collections::{BTreeMap, BTreeSet}, ffi::c_void, fmt::Debug};

/// A matrix as the card holds it.
pub enum Loaded<'w, 'a> {
    Encoded(&'w CoreWeights<'a>),
    Bf16(Buffer),
}

/// The loaded weights of one card, by the family's own names for its matrices.
pub trait Matrices<'a> {
    type Matrix: Copy + Ord + Debug;

    fn matrix(&self, layer: usize, matrix: Self::Matrix) -> Result<Loaded<'_, 'a>>;
}

/// What a family's launch list and plan say about the matrices of one card.
pub struct Plan<'p, M> {
    /// The family, as errors call it.
    pub family: &'static str,
    /// Its matrices that run in one launch, as errors call them.
    pub stacked: &'static str,
    pub scratch_tag: Tag,
    pub joined_tag: Tag,
    /// Every matrix that the list projects, with its inputs and outputs on this card.
    pub matrices: BTreeMap<(usize, M), [usize; 2]>,
    /// The launches of several matrices over one input that INT8 decode has a program for, by layer and first matrix.
    pub stacks: BTreeMap<(usize, M), A8StackKey>,
    /// Scratch that all encoded matrices share.
    pub scratch: Option<&'p ProjectionScratchLayout>,
    /// The outputs of the widest such launch, side by side.
    pub joined_bytes: usize,
    pub prefill: Policy,
    pub decode: Policy,
    pub gpus: usize,
    /// The larger of the decode rows and a prefill unit.
    pub rows: usize,
    /// The rows that decode steps run with.
    pub buckets: &'p [usize],
    /// BF16 `(k, n)` shapes (such as TP2 input-split `down_proj` / `o_proj` in a standalone family
    /// build) whose `_live` twin is preferred when exported but optional when absent; the base
    /// ordered-K16 program then computes the full bucket safely.
    pub optional_bf16_live: BTreeSet<(usize, usize)>,
}

/// The rows of a decode step that count, as the card has them: of the whole step, and of its rows from 64 on. A step runs in a
/// row bucket, and everything it launches gets the bucket's rows and these. A prefill unit has none; all its rows count.
#[derive(Debug, Clone, Copy)]
pub struct Live {
    pub all: Header,
    pub rest: Header,
}

/// Inputs, outputs, 2 if the inputs are split between two GPUs, width and codebook.
type Key = (usize, usize, usize, usize, String);

fn key([k, n]: [usize; 2], weights: &CoreWeights<'_>) -> Key {
    let side = match weights.side { TrellisSide::Output => 1, TrellisSide::Input => 2 };
    (k, n, side, weights.width(), codebook(weights).to_owned())
}

/// Refuses a launch that lacks programs for the row buckets of its decode steps.
fn twins(family: &str, what: &str, missing: Vec<String>) -> Result<()> {
    ensure!(missing.is_empty(), "{family} cannot decode {what}; missing: {}", missing.join(", "));
    Ok(())
}

/// The programs of one encoded matrix of `k` inputs and `n` outputs, as a launch runs it: in 16 bits, in INT8 for the passes of
/// `[prefill, decode]` that ask for it, and for every row bucket of a decode step. `side` is 2 if two GPUs share its inputs.
/// The programs are loaded on the current device.
#[allow(clippy::too_many_arguments)]
pub fn bind_encoded<'a>(programs: &'a Programs<'a>, family: &str, [k, n]: [usize; 2], side: usize, width: usize, book: &str, rows: usize,
    [prefill, decode]: [Policy; 2], buckets: &[usize]) -> Result<Projection<'a>> {
    let mut projection = Projection::load_geometry_bits_base_only(programs, k, n, side, width, book, rows, TrellisDType::Bf16)?;
    if prefill.dense() { projection.program.bind_a8(programs)?; }
    if decode.dense() {
        projection.bind_a8_decode(programs)?;
        let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
        twins(family, "this matrix", projection.bind_a8_decode_live(programs, route, buckets, true))?;
    }
    Ok(projection)
}

pub struct Projections<'a, M> {
    bf16: DraftProjections<'a>,
    encoded: BTreeMap<Key, Projection<'a>>,
    /// Shared by all encoded matrices: they run one after the other on one stream.
    scratch: Option<ProjectionScratch<'a>>,
    /// INT8 decode of several matrices over one input in one launch: by layer and first matrix, with the outputs side by
    /// side.
    stacked: BTreeMap<(usize, M), A8StackKey>,
    stacks: BTreeMap<A8StackKey, A8Stack<'a>>,
    joined: Option<Allocation<'a>>,
    prefill: Policy,
    decode: Policy,
    /// Two GPUs: rounds a half for the other one, and adds both in FP32.
    halves: Option<(F32Bf16Narrow<'a>, Bf16F32Add<'a>)>,
}

impl<'a, M: Copy + Ord + Debug> Projections<'a, M> {
    /// The programs are loaded on `device`.
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, weights: &impl Matrices<'a, Matrix = M>, plan: Plan<'_, M>) -> Result<Self> {
        let Plan { family, stacked: several, scratch_tag, joined_tag, matrices, stacks: stacked, scratch: layout, joined_bytes, prefill, decode, gpus,
            rows, buckets, optional_bf16_live } = plan;
        let twins = |what: &str, missing: Vec<String>| twins(family, what, missing);
        let mut exact = BTreeSet::new();
        let mut encoded = BTreeMap::new();
        for ((layer, matrix), [k, n]) in matrices {
            let weights = match weights.matrix(layer, matrix)? {
                Loaded::Bf16(_) => { exact.insert((k, n)); continue; }
                Loaded::Encoded(weights) => weights,
            };
            ensure!(weights.shape == [n, k], "layer {layer} {matrix:?} has {:?} instead of {:?}", weights.shape, [n, k]);
            let key = key([k, n], weights);
            if encoded.contains_key(&key) { continue; }
            let projection = device.run(|| bind_encoded(programs, family, [k, n], key.2, key.3, &key.4, rows, [prefill, decode], buckets))
                .with_context(|| format!("{family} matrix {matrix:?} of layer {layer}"))?;
            encoded.insert(key, projection);
        }
        let bf16 = device.run(|| {
            let mut bf16 = DraftProjections::load_base_only(programs, &Vec::from_iter(exact), rows)?;
            let optional_names: BTreeSet<String> = optional_bf16_live.iter()
                .map(|&(k, n)| cuteafd_ffi::live_program_name(&cuteafd_ffi::draft_projection::ProjectionOutput::Bf16.program_name(k, n)))
                .collect();
            // Never ignore malformed or unloadable twins (`"{name} (...)"`); only plain absent optional twins.
            let missing: Vec<String> = bf16.bind_live(programs).into_iter()
                .filter(|issue| !optional_names.contains(issue))
                .collect();
            twins("its BF16 matrices", missing)?;
            Ok(bf16)
        })?;
        let scratch = layout.map(|layout| ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows }.allocate_packed(device, scratch_tag))
            .transpose()?;
        ensure!(scratch.is_some() || encoded.is_empty(), "{family}'s plan has no scratch for its encoded matrices");
        let mut stacks = BTreeMap::new();
        for key in stacked.values() {
            if stacks.contains_key(key) { continue; }
            let decode = layout.with_context(|| format!("{family}'s plan has no scratch for its stacked matrices"))?.rows.min(FITQ_A8_DECODE_MAX_ROWS);
            stacks.insert(key.clone(), device.run(|| {
                let mut stack = A8Stack::load(programs, key.clone(), decode)?;
                twins(&format!("{several} in one launch"), stack.bind_live(programs, &buckets.iter().map(|&rows| rows.min(decode)).collect::<Vec<_>>()))?;
                Ok(stack)
            }).with_context(|| format!("{family}'s {several} in one launch"))?);
        }
        let joined = (!stacks.is_empty()).then(|| Allocation::new(device, joined_bytes, joined_tag)).transpose()?;
        let halves = (gpus == 2).then(|| device.run(|| Ok((device.library.f32_bf16_narrow()?, device.library.bf16_f32_add()?)))).transpose()?;
        Ok(Self { bf16, encoded, scratch, stacked, stacks, joined, prefill, decode, halves })
    }

    /// Rows up to which a 16-bit prefill gives a row the same bits whatever the rows of its unit: the smallest `exact_row_cap`
    /// of the encoded matrices' programs, which pick their tiles by the rows of a launch above it. `None` with INT8
    /// prefill, which rounds by the rows of a launch at every size.
    pub fn exact_prefill_rows(&self) -> Option<usize> {
        (!self.prefill.dense()).then(|| self.encoded.values().map(|projection| projection.program.exact_row_cap()).min().unwrap_or(usize::MAX))
    }

    /// What it has allocated: the `scratch` of the encoded matrices and the `joined` outputs.
    pub fn allocated(&self) -> impl Iterator<Item = (&'static str, Buffer)> + '_ {
        let scratch = self.scratch.iter().flat_map(|scratch| scratch._owners.values()).map(|owner| ("scratch", owner.raw_buffer()));
        scratch.chain(self.joined.iter().map(|owner| ("joined", owner.raw_buffer())))
    }

    /// The named parts of the scratch.
    pub fn scratch_parts(&self) -> BTreeMap<&'static str, Buffer> { self.scratch.iter().flat_map(|scratch| scratch.buffers.clone()).collect() }

    /// The outputs of a launch of several matrices, before they are copied apart.
    pub fn joined(&self) -> Option<Buffer> { self.joined.as_ref().map(|owner| owner.buffer) }

    /// Products of the same input with several matrices of `layer`, all of `shape`: in one launch if the build has one for
    /// decode.
    ///
    /// # Safety
    /// As for [`Self::launch`], for every output.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_stack(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrices: &[M], live: Option<Live>,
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
    fn counted(&self, live: Option<Live>) -> Option<Header> { live.filter(|_| self.decode.dense()).map(|live| live.all) }

    /// The product before its output transform, into `sum` (FP32).
    #[allow(clippy::too_many_arguments)]
    fn core(&self, weight: &CoreWeights<'_>, shape: [usize; 2], live: Option<Live>, rows: usize, input: Buffer, sum: Buffer,
        stream: *mut c_void) -> Result<()> {
        let (projection, scratch) = self.of(shape, weight)?;
        let input = Buffer { bytes: rows * shape[0] * 2, ..input };
        match (live, self.counted(live)) {
            (None, _) if self.prefill.dense() => projection.core_a8_into(rows, input, weight, scratch, sum, stream),
            (_, Some(count)) => projection.core_a8_decode_into_live(rows, input, weight, scratch, sum, Some(count), stream),
            _ => projection.core_into(rows, input, weight, scratch, sum, stream),
        }
    }

    /// This GPU's half of a matrix split by its inputs, in BF16 (before the output transform when encoded),
    /// for [`Self::join`]. `sum` takes the FP32 rows that an encoded matrix is rounded from.
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn half(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrix: M, live: Option<Live>,
        rows: usize, input: Buffer, sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let count = rows * shape[1];
        ensure!(input.bytes >= rows * shape[0] * 2 && output.bytes >= count * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        match weights.matrix(layer, matrix)? {
            Loaded::Bf16(weight) => {
                let output = Buffer { bytes: count * 2, ..output };
                let live_ptr = live
                    .filter(|_| self.bf16.has_live_shape(shape[0], shape[1]))
                    .map_or(std::ptr::null(), |live| live.all.live_rows_ptr());
                // SAFETY: the caller's contract; the extents were checked.
                Ok(unsafe { self.bf16.launch_live(input.ptr, weight.ptr, output, rows, shape[0], shape[1], live_ptr, stream)? })
            }
            Loaded::Encoded(weight) => {
                self.core(weight, shape, live, rows, input, sum, stream)?;
                let (narrow, _) = self.halves.as_ref().context("a half on one GPU")?;
                let (from, to) = (Buffer { bytes: count * 4, ..sum }, Buffer { bytes: count * 2, ..output });
                match live {
                    // SAFETY: the caller's contract; the count lies on the same device.
                    Some(live) => unsafe { retain_partial_live(narrow, from, to, rows, shape[1], live.all.live_rows_ptr(), stream) },
                    None => retain_partial(narrow, from, to, count, stream),
                }
            }
        }
    }

    /// `output` from the [`Self::half`]s of GPU 0 and GPU 1, which are added up in `sum` (FP32).
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn join(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrix: M, rows: usize, halves: [Buffer; 2],
        sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let count = rows * shape[1];
        let of = |buffer: Buffer, bytes: usize| { ensure!(buffer.bytes >= bytes, "layer {layer} {matrix:?}: {rows} rows do not fit"); Ok(Buffer { bytes, ..buffer }) };
        let (narrow, add) = self.halves.as_ref().context("a half on one GPU")?;
        let (a, b, sum, out) = (of(halves[0], count * 2)?, of(halves[1], count * 2)?, of(sum, count * 4)?, of(output, count * 2)?);
        match weights.matrix(layer, matrix)? {
            Loaded::Bf16(_) => {
                // SAFETY: halves and sum live on stream's device; extents were checked above.
                unsafe { add.launch(a, b, sum, count, stream)?; }
                retain_partial(narrow, sum, out, count, stream)
            }
            Loaded::Encoded(weight) => self.of(shape, weight)?.0.reduced(add, rows, a, b, sum, weight, out, stream),
        }
    }

    /// `output = input * matrix`, both BF16 rows without gaps. On two GPUs `sum` is for a matrix split by its inputs, whose
    /// output is then this GPU's part.
    ///
    /// # Safety
    /// The buffers and the weights live on the device of `stream` until it has passed this launch, and nothing else
    /// uses `output` or the shared scratch meanwhile.
    pub unsafe fn launch(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrix: M, live: Option<Live>,
        rows: usize, input: Buffer, sum: Option<Buffer>, output: Buffer, stream: *mut c_void) -> Result<()> {
        let [k, n] = shape;
        ensure!(input.bytes >= rows * k * 2 && output.bytes >= rows * n * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        let output = Buffer { bytes: rows * n * 2, ..output };
        match weights.matrix(layer, matrix)? {
            // SAFETY: the caller's contract; the extents were checked.
            Loaded::Bf16(weight) => unsafe {
                let count = live
                    .filter(|_| self.bf16.has_live_shape(k, n))
                    .map_or(std::ptr::null(), |live| live.all.live_rows_ptr());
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
                    (None, _) if self.prefill.dense() => projection.local_a8(rows, input, weight, scratch, output, stream),
                    (None, _) => projection.local_prefill(rows, input, weight, scratch, output, stream),
                    (_, Some(count)) => projection.local_a8_decode_live(rows, input, weight, scratch, output, Some(count), stream),
                    (_, None) => projection.local(rows, input, weight, scratch, output, stream),
                }
            }
        }
    }
}
