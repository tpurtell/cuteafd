//! Runs the matrices of a family's launch list in the form its checkpoint stores them: encoded, FP8 or BF16, one at a time or
//! several over one input, whole or as a GPU's half. The family names its matrices and says which ones its list uses.
use super::{codebook, retain_partial, retain_partial_live, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::shared::{
    experts::rtx::combine::{ExchangeDtype, FusedCombine},
    fitq2_staging::Plain8Rot64Weights,
    memory::{device::{Allocation, Device}, Tag},
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{
    dense_trellis::{A8Stack, A8StackBuffers, A8StackKey, TrellisDType, TrellisRoute, FITQ_A8_DECODE_MAX_ROWS},
    draft_projection::{DraftProjections, ProjectionOutput, ProjectionSchedule},
    fitq2_plain8::{Fitq2Plain8Phase, Fitq2Plain8Rot64Program, Fitq2Plain8Rot64Spec},
    native_attention::Fp8Projections,
    programs::Programs,
    Bf16F32Add, CuteafdDeviceBuffer as Buffer, DecodeStepHeaderDeviceRef as Header, F32Bf16Narrow,
};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{formats::trellis_core::ProjectionScratchLayout, plan::fitq_prefill::Policy};
use std::{collections::{BTreeMap, BTreeSet}, ffi::c_void, fmt::Debug};

/// A matrix as the card holds it.
pub enum Loaded<'w, 'a> {
    Encoded(&'w CoreWeights<'a>),
    Plain8Rot64(&'w Plain8Rot64Weights<'a>),
    Bf16(Buffer),
    Fp8(Fp8Matrix),
}

/// An E4M3 matrix and its FP32 block scales. A GPU that has only some of the inputs gets its part of the sum in FP32.
#[derive(Debug, Clone, Copy)]
pub struct Fp8Matrix {
    pub weight: Buffer,
    pub scales: Buffer,
    pub output: ProjectionOutput,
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
    /// Bytes of the scratch that all FP8 matrices share. 0 without one.
    pub fp8_scratch: usize,
    /// Bytes of the scratch that native `#1405` `plain8` `rot_out=64` matrices share. 0 without one.
    pub plain8_rot64_scratch: usize,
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

/// The programs of the FP8 matrices, for whole products and for a GPU's part of one.
struct Fp8<'a> {
    /// One program for every prefill unit: its rows do not depend on how many others there are.
    prefill: [Fp8Projections<'a>; 2],
    decode: [Fp8Projections<'a>; 2],
    scratch: Allocation<'a>,
    /// Two GPUs: adds both parts in FP32 and rounds the sum once.
    sum: Option<FusedCombine<'a>>,
}

const FP8_PREFILL_ROWS: usize = 4096;
const FP8_OUTPUTS: [ProjectionOutput; 2] = [ProjectionOutput::Bf16, ProjectionOutput::F32];

impl<'a> Fp8<'a> {
    fn load(device: Device<'a>, programs: &'a Programs<'a>, family: &str, shapes: &[BTreeSet<(usize, usize)>; 2], scratch: usize, tag: Tag,
        rows: usize, buckets: &[usize], gpus: usize) -> Result<Self> {
        ensure!(rows <= FP8_PREFILL_ROWS, "{family} runs units of {rows} rows, and its FP8 programs take {FP8_PREFILL_ROWS}");
        let decode_rows = buckets.iter().copied().max().with_context(|| format!("{family} has no decode rows"))?;
        let shapes = shapes.each_ref().map(|shapes| Vec::from_iter(shapes.iter().copied()));
        let load = |n: usize| -> Result<_> {
            let (shapes, output) = (&shapes[n], FP8_OUTPUTS[n]);
            let prefill = Fp8Projections::load_scheduled_base_only(programs, shapes, FP8_PREFILL_ROWS, output, ProjectionSchedule::Static)?;
            let mut decode = Fp8Projections::load_decode_base_only(programs, shapes, decode_rows, output)?;
            twins(family, "its FP8 matrices", decode.bind_live(programs))?;
            for &(k, n) in shapes {
                let needed = prefill.scratch_bytes(k, n)?.max(decode.scratch_bytes(k, n)?);
                ensure!(needed <= scratch, "{family}'s plan has {scratch} bytes of scratch for an FP8 matrix that takes {needed}");
            }
            Ok((prefill, decode))
        };
        let ((whole, whole_decode), (part, part_decode)) = device.run(|| Ok((load(0)?, load(1)?)))?;
        ensure!(gpus == 2 || shapes[1].is_empty(), "{family} has parts of FP8 matrices on one GPU");
        Ok(Self { prefill: [whole, part], decode: [whole_decode, part_decode], scratch: Allocation::new(device, scratch, tag)?,
            sum: (gpus == 2).then(|| device.run(|| FusedCombine::new(device.library, ExchangeDtype::F32))).transpose()? })
    }

    /// # Safety
    /// As for [`Projections::launch`]; `output` has the type of `matrix.output`.
    unsafe fn launch(&self, matrix: &Fp8Matrix, [k, n]: [usize; 2], live: Option<Live>, rows: usize, input: Buffer, output: Buffer,
        stream: *mut c_void) -> Result<()> {
        let which = usize::from(matrix.output == ProjectionOutput::F32);
        // SAFETY: the caller's contract; the programs check the extents.
        unsafe {
            match live {
                None => self.prefill[which].launch(input.ptr, matrix.weight.ptr, matrix.scales.ptr, output, self.scratch.buffer, rows, k, n, stream)?,
                Some(live) => self.decode[which].launch_live(input.ptr, matrix.weight.ptr, matrix.scales.ptr, output, self.scratch.buffer, rows, k, n,
                    live.all.live_rows_ptr(), stream)?,
            }
        }
        Ok(())
    }
}

/// Bound `#1405` native packed `plain8` (`rot_in=128, rot_out=64`) decode/prefill programs
/// and their shared scratch allocation.
struct Plain8Rot64Runner<'a> {
    programs: BTreeMap<(usize, usize), Plain8Rot64Shape<'a>>,
    scratch: Allocation<'a>,
}

struct Plain8Rot64Shape<'a> {
    decode: Fitq2Plain8Rot64Program<'a>,
    decode_live: Fitq2Plain8Rot64Program<'a>,
    prefill: Fitq2Plain8Rot64Program<'a>,
}

impl<'a> Plain8Rot64Runner<'a> {
    #[allow(clippy::too_many_arguments)]
    fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        family: &str,
        shapes: &BTreeSet<(usize, usize)>,
        scratch_bytes: usize,
        tag: Tag,
        prefill: Policy,
        rows: usize,
        buckets: &[usize],
    ) -> Result<Self> {
        let decode_rows = buckets
            .iter()
            .copied()
            .max()
            .with_context(|| format!("{family} has no decode rows"))?;
        let prefill_precision = if prefill.dense() { "a8" } else { "a16" };
        let mut bound = BTreeMap::new();
        for &(k, n) in shapes {
            let decode_spec = Fitq2Plain8Rot64Spec {
                k,
                n,
                phase: Fitq2Plain8Phase::Decode,
                precision: "a16",
                output_dtype: "bf16",
                prerotated: false,
                live_rows: false,
                min_rows: decode_rows,
            };
            let decode_live_spec = Fitq2Plain8Rot64Spec { live_rows: true, ..decode_spec };
            let prefill_spec = Fitq2Plain8Rot64Spec {
                k,
                n,
                phase: Fitq2Plain8Phase::Prefill,
                precision: prefill_precision,
                output_dtype: "bf16",
                prerotated: false,
                live_rows: false,
                min_rows: rows,
            };
            let (decode, decode_live, prefill_prog) = device.run(|| {
                Ok((
                    Fitq2Plain8Rot64Program::load(programs, decode_spec)?,
                    Fitq2Plain8Rot64Program::load(programs, decode_live_spec)?,
                    Fitq2Plain8Rot64Program::load(programs, prefill_spec)?,
                ))
            })?;
            let needed = decode
                .scratch_bytes()
                .max(decode_live.scratch_bytes())
                .max(prefill_prog.scratch_bytes());
            ensure!(
                needed <= scratch_bytes,
                "{family}'s plan has {scratch_bytes} bytes of plain8_rot64 scratch for K{k} N{n} that takes {needed}"
            );
            bound.insert(
                (k, n),
                Plain8Rot64Shape {
                    decode,
                    decode_live,
                    prefill: prefill_prog,
                },
            );
        }
        Ok(Self {
            programs: bound,
            scratch: Allocation::new(device, scratch_bytes, tag)?,
        })
    }

    /// # Safety
    /// Same safety contract as [`Projections::launch`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch(
        &self,
        weight: &Plain8Rot64Weights<'_>,
        [k, n]: [usize; 2],
        live: Option<Live>,
        rows: usize,
        input: Buffer,
        output: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let shape = self
            .programs
            .get(&(k, n))
            .with_context(|| format!("no plain8_rot64 program for K{k} N{n}"))?;
        let (prog, live_ptr) = match live {
            Some(live) => (&shape.decode_live, Some(live.all.live_rows_ptr() as *mut c_void)),
            None if rows <= shape.decode.max_rows() && rows <= shape.decode.exact_row_cap() => {
                (&shape.decode, None)
            }
            None => (&shape.prefill, None),
        };
        // SAFETY: caller's contract; `Fitq2Plain8Rot64Program::launch` validates buffer extents and device id.
        unsafe {
            prog.launch(
                Buffer { bytes: rows * k * 2, ..input },
                weight.payload.buffer,
                Some(weight.suh.buffer),
                weight.svh.buffer,
                self.scratch.buffer,
                output,
                live_ptr,
                rows,
                stream,
            )
        }
    }
}

pub struct Projections<'a, M> {
    bf16: DraftProjections<'a>,
    fp8: Option<Fp8<'a>>,
    plain8_rot64: Option<Plain8Rot64Runner<'a>>,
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
        let Plan { family, stacked: several, scratch_tag, joined_tag, matrices, stacks: stacked, scratch: layout, fp8_scratch, plain8_rot64_scratch, joined_bytes, prefill, decode, gpus,
            rows, buckets, optional_bf16_live } = plan;
        let twins = |what: &str, missing: Vec<String>| twins(family, what, missing);
        let (mut exact, mut fp8, mut plain8_shapes) = (BTreeSet::new(), [BTreeSet::new(), BTreeSet::new()], BTreeSet::new());
        let mut encoded = BTreeMap::new();
        for ((layer, matrix), [k, n]) in matrices {
            let weights = match weights.matrix(layer, matrix)? {
                Loaded::Bf16(_) => { exact.insert((k, n)); continue; }
                Loaded::Fp8(found) => { fp8[usize::from(found.output == ProjectionOutput::F32)].insert((k, n)); continue; }
                Loaded::Plain8Rot64(found) => {
                    ensure!(found.shape == [n, k], "layer {layer} {matrix:?} has plain8_rot64 {:?} instead of {:?}", found.shape, [n, k]);
                    plain8_shapes.insert((k, n));
                    continue;
                }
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
        let fp8 = (!fp8.iter().all(BTreeSet::is_empty)).then(|| Fp8::load(device, programs, family, &fp8, fp8_scratch, scratch_tag, rows, buckets, gpus)
            .with_context(|| format!("{family}'s FP8 matrices"))).transpose()?;
        let plain8_rot64 = (!plain8_shapes.is_empty())
            .then(|| {
                Plain8Rot64Runner::load(
                    device,
                    programs,
                    family,
                    &plain8_shapes,
                    plain8_rot64_scratch,
                    scratch_tag,
                    prefill,
                    rows,
                    buckets,
                )
                .with_context(|| format!("{family}'s plain8 rot_out=64 matrices"))
            })
            .transpose()?;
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
        Ok(Self { bf16, fp8, plain8_rot64, encoded, scratch, stacked, stacks, joined, prefill, decode, halves })
    }

    /// Rows up to which a 16-bit prefill gives a row the same bits whatever the rows of its unit: the smallest `exact_row_cap`
    /// of the encoded matrices' programs and any `plain8_rot64` decode->prefill switch boundary, which pick their tiles by the
    /// rows of a launch above it. The FP8 programs have the same tiles for a whole unit. `None` with INT8 prefill, which rounds
    /// by the rows of a launch at every size.
    pub fn exact_prefill_rows(&self) -> Option<usize> {
        exact_prefill_row_cap(
            self.prefill.dense(),
            self.encoded.values().map(|projection| projection.program.exact_row_cap()),
            self.plain8_rot64.iter().flat_map(|runner| {
                runner
                    .programs
                    .values()
                    .map(|shape| shape.decode.max_rows().min(shape.decode.exact_row_cap()))
            }),
        )
    }

    /// What it has allocated: the `scratch` of the encoded matrices, the `fp8_scratch`,
    /// `plain8_rot64_scratch`, and the `joined` outputs.
    pub fn allocated(&self) -> impl Iterator<Item = (&'static str, Buffer)> + '_ {
        let fp8 = self.fp8.iter().map(|fp8| ("fp8_scratch", fp8.scratch.raw_buffer()));
        let plain8 = self.plain8_rot64.iter().map(|p| ("plain8_rot64_scratch", p.scratch.raw_buffer()));
        let scratch = self.scratch.iter().flat_map(|scratch| scratch._owners.values()).map(|owner| ("scratch", owner.raw_buffer()));
        scratch.chain(fp8).chain(plain8).chain(self.joined.iter().map(|owner| ("joined", owner.raw_buffer())))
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

    /// Keep the encoded core's FP32 accumulator until the peer has read it.
    ///
    /// # Safety
    /// As for [`Self::half`]. The accumulator remains live through the exchange.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encoded_partial(&self, weight: &CoreWeights<'_>, shape: [usize; 2], live: Option<Live>, rows: usize,
        input: Buffer, sum: Buffer, stream: *mut c_void) -> Result<()> {
        check_input_split(weight.side, weight.shape, shape)?;
        let input = view(input, 0, rows * shape[0] * 2)?;
        let sum = view(sum, 0, rows * shape[1] * 4)?;
        self.core(weight, shape, live, rows, input, sum, stream)
    }

    /// Apply the encoded output transform once, after adding both FP32 partials in rank order.
    ///
    /// # Safety
    /// As for [`Self::join`]. The sum must be disjoint from both partials, `output` and `weight.svh`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn join_encoded_partials(&self, add: &cuteafd_ffi::F32Add<'_>, weight: &CoreWeights<'_>, shape: [usize; 2],
        rows: usize, parts: [Buffer; 2], sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        check_input_split(weight.side, weight.shape, shape)?;
        let count = rows * shape[1];
        let sum = view(sum, 0, count * 4)?;
        let output = view(output, 0, count * 2)?;
        let program = &self.of(shape, weight)?.0.program;
        program.preflight_output_live(rows, sum, weight.svh.buffer, output, None)?;
        Ok(program.reduce_f32_output(add, rows, parts[0], parts[1], sum, weight.svh.buffer, output, stream)?)
    }

    /// This GPU's half of a matrix split by its inputs, for [`Self::join`]. An encoded matrix gives BF16 in `output`, before the
    /// output transform and rounded from the FP32 rows in `sum`. A BF16 matrix gives BF16 in `output` and leaves `sum` alone. An
    /// FP8 matrix gives the FP32 rows themselves, which have to stay in `sum` until the join. [`Self::half_of`] says where they are.
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn half(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrix: M, live: Option<Live>,
        rows: usize, input: Buffer, sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let count = rows * shape[1];
        ensure!(input.bytes >= rows * shape[0] * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        let written = |bytes: usize| { ensure!(output.bytes >= bytes, "layer {layer} {matrix:?}: {rows} rows do not fit"); Ok(Buffer { bytes, ..output }) };
        match weights.matrix(layer, matrix)? {
            Loaded::Fp8(part) => {
                ensure!(part.output == ProjectionOutput::F32 && sum.bytes >= count * 4, "layer {layer} {matrix:?}: {rows} rows do not fit, or it is whole");
                // SAFETY: the caller's contract; the extents were checked.
                unsafe { self.fp8()?.launch(&part, shape, live, rows, input, Buffer { bytes: count * 4, ..sum }, stream) }
            }
            Loaded::Bf16(weight) => {
                let output = written(count * 2)?;
                let live_ptr = live
                    .filter(|_| self.bf16.has_live_shape(shape[0], shape[1]))
                    .map_or(std::ptr::null(), |live| live.all.live_rows_ptr());
                // SAFETY: the caller's contract; the extents were checked.
                Ok(unsafe { self.bf16.launch_live(input.ptr, weight.ptr, output, rows, shape[0], shape[1], live_ptr, stream)? })
            }
            Loaded::Plain8Rot64(_) => bail!("layer {layer} {matrix:?}: plain8_rot64 matrices cannot be input-split"),
            Loaded::Encoded(weight) => {
                let to = written(count * 2)?;
                self.core(weight, shape, live, rows, input, sum, stream)?;
                let (narrow, _) = self.halves.as_ref().context("a half on one GPU")?;
                let from = Buffer { bytes: count * 4, ..sum };
                match live {
                    // SAFETY: the caller's contract; the count lies on the same device.
                    Some(live) => unsafe { retain_partial_live(narrow, from, to, rows, shape[1], live.all.live_rows_ptr(), stream) },
                    None => retain_partial(narrow, from, to, count, stream),
                }
            }
        }
    }

    fn fp8(&self) -> Result<&Fp8<'a>> { self.fp8.as_ref().context("no programs for an FP8 matrix") }

    /// Where [`Self::half`] has left what the other GPU needs, and the bytes of a value: `half` was its `output`.
    pub fn half_of(&self, weights: &impl Matrices<'a, Matrix = M>, layer: usize, matrix: M, sum: Buffer, half: Buffer) -> Result<(Buffer, usize)> {
        Ok(match weights.matrix(layer, matrix)? {
            Loaded::Encoded(_) | Loaded::Bf16(_) => (half, 2),
            Loaded::Fp8(_) => (sum, 4),
            Loaded::Plain8Rot64(_) => bail!("layer {layer} {matrix:?}: plain8_rot64 matrices cannot be input-split"),
        })
    }

    /// `output` from the [`Self::half`]s of GPU 0 and GPU 1, which are added up in FP32 and rounded once. Those of an encoded or
    /// BF16 matrix need `sum` for it; it can hold one of an FP8 matrix's halves.
    ///
    /// # Safety
    /// As for [`Self::launch`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn join(&self, weights: &impl Matrices<'a, Matrix = M>, shape: [usize; 2], layer: usize, matrix: M, rows: usize, halves: [Buffer; 2],
        sum: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let count = rows * shape[1];
        let of = |buffer: Buffer, bytes: usize| { ensure!(buffer.bytes >= bytes, "layer {layer} {matrix:?}: {rows} rows do not fit"); Ok(Buffer { bytes, ..buffer }) };
        match weights.matrix(layer, matrix)? {
            Loaded::Fp8(_) => {
                let (parts, to) = ([of(halves[0], count * 4)?, of(halves[1], count * 4)?], of(output, count * 2)?);
                let add = self.fp8()?.sum.as_ref().context("a half on one GPU")?;
                // SAFETY: the caller's contract; the output is another buffer than the halves.
                unsafe { add.sum(parts[0].ptr, parts[1].ptr, to.ptr.cast(), rows, shape[1], stream) }
            }
            Loaded::Bf16(_) => {
                let (narrow, add) = self.halves.as_ref().context("a half on one GPU")?;
                let (a, b, sum, out) = (of(halves[0], count * 2)?, of(halves[1], count * 2)?, of(sum, count * 4)?, of(output, count * 2)?);
                // SAFETY: halves and sum live on stream's device; extents were checked above.
                unsafe { add.launch(a, b, sum, count, stream)?; }
                retain_partial(narrow, sum, out, count, stream)
            }
            Loaded::Plain8Rot64(_) => bail!("layer {layer} {matrix:?}: plain8_rot64 matrices cannot be input-split"),
            Loaded::Encoded(weight) => {
                let (_, add) = self.halves.as_ref().context("a half on one GPU")?;
                self.of(shape, weight)?.0.reduced(add, rows, of(halves[0], count * 2)?, of(halves[1], count * 2)?, of(sum, count * 4)?, weight,
                    of(output, count * 2)?, stream)
            }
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
            Loaded::Fp8(matrix) if matrix.output == ProjectionOutput::F32 => {
                // A GPU's part of the shared expert, rounded as the part of an encoded one is.
                let count = rows * n;
                let sum = sum.filter(|sum| sum.bytes >= count * 4).context("no FP32 rows for a split matrix")?;
                let sum = Buffer { bytes: count * 4, ..sum };
                // SAFETY: the caller's contract; the extents were checked.
                unsafe { self.fp8()?.launch(&matrix, shape, live, rows, input, sum, stream)?; }
                let (narrow, _) = self.halves.as_ref().context("a split matrix on one GPU")?;
                match live {
                    // SAFETY: the count lies on the same device.
                    Some(live) => unsafe { retain_partial_live(narrow, sum, output, rows, n, live.all.live_rows_ptr(), stream) },
                    None => retain_partial(narrow, sum, output, count, stream),
                }
            }
            // SAFETY: the caller's contract; the extents were checked.
            Loaded::Fp8(matrix) => unsafe { self.fp8()?.launch(&matrix, shape, live, rows, input, output, stream) },
            // SAFETY: the caller's contract; `Plain8Rot64Runner::launch` checks buffer extents and device id.
            Loaded::Plain8Rot64(weight) => unsafe {
                self.plain8_rot64
                    .as_ref()
                    .context("no programs for a plain8 rot_out=64 matrix")?
                    .launch(weight, shape, live, rows, input, output, stream)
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

fn check_input_split(side: TrellisSide, stored: [usize; 2], [k, n]: [usize; 2]) -> Result<()> {
    ensure!(side == TrellisSide::Input && stored == [n, k],
        "encoded partial requires an input split of shape [{n}, {k}], got {side:?} {stored:?}");
    Ok(())
}

fn exact_prefill_row_cap(
    prefill_dense: bool,
    encoded_caps: impl IntoIterator<Item = usize>,
    plain8_decode_caps: impl IntoIterator<Item = usize>,
) -> Option<usize> {
    (!prefill_dense).then(|| {
        encoded_caps
            .into_iter()
            .chain(plain8_decode_caps)
            .min()
            .unwrap_or(usize::MAX)
    })
}

#[cfg(test)]
mod tests {
    use super::{check_input_split, exact_prefill_row_cap, TrellisSide};

    #[test]
    fn exact_prefill_row_cap_includes_plain8_rot64_decode_switch() {
        assert_eq!(exact_prefill_row_cap(true, [256], [128]), None);
        assert_eq!(exact_prefill_row_cap(false, [256, 512], [128]), Some(128));
        assert_eq!(exact_prefill_row_cap(false, [64, 256], [128]), Some(64));
        assert_eq!(exact_prefill_row_cap(false, [], [128]), Some(128));
        assert_eq!(exact_prefill_row_cap(false, [], []), Some(usize::MAX));
    }

    #[test]
    fn encoded_partials_require_the_local_input_split() {
        let shape = [8192, 6144];
        assert!(check_input_split(TrellisSide::Input, [6144, 8192], shape).is_ok());
        assert!(check_input_split(TrellisSide::Output, [6144, 8192], shape).is_err());
        assert!(check_input_split(TrellisSide::Input, [6144, 16384], shape).is_err());
        assert!(check_input_split(TrellisSide::Input, [3072, 8192], shape).is_err());
    }
}
