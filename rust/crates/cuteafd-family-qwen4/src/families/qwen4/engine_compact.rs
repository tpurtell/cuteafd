//! The MC split core of a Qwen4 MoE engine: the compact (K8/K6 trellis) views (#610) and
//! fp8-compact (#613, the original BF16 keep-list converted at load to block FP8).
//!
//! A split layer runs its keep-list projections through the shared dense trellis programs
//! (compact) or the shared native block-FP8 W8A16 programs (fp8-compact) and everything
//! between them through the compact-core stage programs:
//!
//! - GDN: trellis `in_proj_qkv` and `in_proj_z` -> `qwen4moe_gdn_projected_{cap}` (the b|a
//!   projection, conv, recurrence and gated norm over BF16 `w_ba`) -> trellis `out_proj`
//!   into `delta`.
//! - Attention: trellis `q`/`k`/`v`/`index_qk` -> `qwen4moe_attn_pack` into the step scratch
//!   prefix `attn_post_c` reads; after the unchanged post, index and sparse reader,
//!   `qwen4moe_attn_gate` -> trellis `o_proj` into `delta`.
//! - Shared expert: trellis `gate`/`up` -> `qwen4moe_shared_act` (SwiGLU and the BF16 gate
//!   logit) -> trellis `down` -> `qwen4moe_shared_gate` into `shared`.
//! - LM head: the trellis or block-FP8 head (F32 logits) in spans of its admitted rows.
//!
//! fp8-compact binds, per `(K, N)`, the canonical GEMV stage of the decode width for the
//! decode slot and its own capacity stage for the prefill slot: like FITQ A8, the program is
//! chosen by the phase, never by the row count, so decode and verify rows stay bitwise one
//! route. Every native FP8 program reads one 256-byte scratch plane (`fp8`).
//!
//! Each rank holds one [`Projection`] per `(K, N, codebook, bits)` of its layers, and a decode
//! and a prefill slot of projection scratch and named stage planes, each exactly the extents
//! `QwenMoe` admitted (checked before allocation). Every projection is whole (side 1).
//! EXL3_PREFILL=int8 binds each FITQ projection's fused A8 program, run by the prefill slot
//! only: the route depends on the phase, never on the row count. Compact views run exact-row
//! decode graphs; bucketed live graphs are not qualified for them.
//!
//! EXL3_DECODE=int8 runs the attention's four input projections, and the shared expert's gate and
//! up, each as one launch over the matrices' own weights ([`A8_STACKS`]) where they have one code. Its rows lie as `attn_post_c` and the SwiGLU read them, so no pack follows.
use super::*;
use crate::shared::dense_trellis::{codebook, CoreHead, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::families::qwen4::weights::SplitWeights;
use cuteafd_ffi::{dense_trellis::{A8Stack, A8StackBuffers, DispatchStep, InputStep, TrellisDType}, draft_projection::ProjectionOutput,
    native_attention::Fp8Projections, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_qwen4::{families::qwen4::core_admission::fp8_scratch, families::qwen4::core_admission::CoreCharges, families::qwen4::core_admission::CoreStageLayout, families::qwen4::core_admission::CoreWeight};
use crate::shared::dense_trellis::mul1_prefill::{self, Mul1Prefill, Mul1PrefillScratch};
use cuteafd_loader_placement::formats::mul1_prefill::{Dense, OwnerLayout, Output, Precision};
use cuteafd_loader_placement::plan::fitq_prefill::{CorePrecision, Policy};
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_qwen4::families::qwen4::core_admission::{a8_stack_key, A8_JOINED_ACT, A8_STACKS};
use std::collections::BTreeMap;

/// `(K, N, codebook, bits per weight)` of a whole trellis projection.
type Key = (usize, usize, &'static str, usize);

fn key(w: &CoreWeights<'_>) -> Key {
    (w.shape[1], w.shape[0], codebook(w), w.width())
}

fn row_count(rows: Scalar) -> Result<usize> {
    match rows {
        Scalar::I32(n) if n > 0 => Ok(n as usize),
        _ => anyhow::bail!("Qwen4 MoE compact core needs a positive I32 row count"),
    }
}

/// Per-rank row extents of a split core, matching [`CoreCharges::from_package`]:
/// decode slots hold `decode_rows`, prefill slots hold one prefill unit
/// (`prefill_unit_rows`, never the multi-wave span `prefill_rows`), and dense
/// trellis body programs bind for `prefill_unit_rows.max(decode_rows)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CompactRowSizing {
    decode_rows: usize,
    prefill_rows: usize,
    body_rows: usize,
}

impl CompactRowSizing {
    fn from_engine(
        prefill_rows: usize,
        prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
        decode_rows: usize,
    ) -> Self {
        let prefill_rows = prefill_unit_rows_for(prefill_rows, prefill_shape);
        Self { decode_rows, prefill_rows, body_rows: prefill_rows.max(decode_rows) }
    }

    fn slot_rows(self, index: usize) -> usize {
        if index == 0 { self.decode_rows } else { self.prefill_rows }
    }
}

/// One phase's (decode `[0]`, prefill `[1]`) projection scratch and stage planes on a rank. A prefill slot whose
/// matrices run the shared MUL1 prefill programs holds their owner instead of the exact chain's scratch.
struct Slot<'a> {
    projection: Option<ProjectionScratch<'a>>,
    mul1: Option<Mul1Prefill<'a>>,
    stages: BTreeMap<&'static str, Allocation<'a>>,
    rows: usize,
}

impl<'a> Slot<'a> {
    fn projection(&self) -> Result<&ProjectionScratch<'a>> {
        self.projection.as_ref().or_else(|| self.mul1.as_ref()?.chain()).context("this compact slot runs the MUL1 prefill programs, not the exact chain")
    }
    fn stage(&self, name: &str) -> Result<*mut c_void> {
        Ok(self.stages.get(name).with_context(|| format!("compact stage plane {name} not admitted"))?.buffer.ptr)
    }
}

/// A rank's bound projection programs.
enum Backend<'a> {
    /// One dense trellis [`Projection`] per `(K, N, codebook, bits)`.
    Trellis(BTreeMap<Key, Projection<'a>>),
    /// The native block-FP8 programs of every `(K, N)`: the decode slot's (`[0]`, the GEMV
    /// stage of the decode width) and the prefill slot's (`[1]`).
    Fp8([Fp8Projections<'a>; 2]),
}

/// The input step whose rows a slot's scratch holds: its class and input program.
type Held<'p> = (usize, &'p str);

struct Rank<'a> {
    backend: Backend<'a>,
    /// Per resident sign vector (its device address), the class of equal stored signs. Matrices of one class that read
    /// the same rows and run the same input program share one rotation ([`Held`]).
    ingress: BTreeMap<usize, usize>,
    /// The stacked INT8 decode launches of the decode slot.
    stacks: Vec<A8Stack<'a>>,
    slots: [Slot<'a>; 2],
}

impl<'a> Rank<'a> {
    /// The one launch that serves these matrices of a layer in the decode slot: they have one code, and the slot decodes
    /// in INT8. Otherwise they run one by one. For a stack, admission (`check_stack_signs`) and the load made sure that the signs are equal.
    fn stack(&self, matrices: &[&CoreWeights<'_>]) -> Option<&A8Stack<'a>> {
        let key = a8_stack_key(&matrices.iter().map(|w| key(w)).collect::<Vec<_>>())?;
        self.stacks.iter().find(|stack| *stack.key() == key)
    }
}

/// The LM head of a split core: the trellis head through its own admitted scratch, or the
/// block-FP8 head's F32 GEMV programs and a scratch plane per head user.
enum Head<'a> {
    Trellis { target: CoreHead<'a>, draft: Option<CoreHead<'a>> },
    Fp8 { programs: Fp8Projections<'a>, target: ProjectionScratch<'a>, draft: Option<ProjectionScratch<'a>>,
        device: Device<'a> },
}

pub(super) struct CompactCore<'a> {
    ranks: Vec<Rank<'a>>,
    /// A converted draft runs block FP8 alongside a trellis backbone.
    mtp_fp8: Option<[Fp8Projections<'a>; 2]>,
    /// The target's LM head and the rows one head launch covers.
    head: Head<'a>,
    head_rows: usize,
}

/// The matrices of one layer that read the same rows, in launch order ([`Qwen4Engine::compact_linears`]).
const SAME_INPUT: [&[&str]; 3] = [&["qkv", "z"], &["q", "k", "v", "index_qk"], &["shared.gate", "shared.up"]];

/// The class of every sign vector `(address, stored signs)`: one per distinct signs. The input program is not part of it,
/// because it depends on the step ([`cuteafd_ffi::dense_trellis::DenseTrellisDispatch::input_program`]).
fn input_classes(inputs: impl IntoIterator<Item = (usize, Vec<u8>)>) -> BTreeMap<usize, usize> {
    let mut classes = BTreeMap::new();
    inputs.into_iter().map(|(address, signs)| {
        let next = classes.len();
        (address, *classes.entry(signs).or_insert(next))
    }).collect()
}

/// Whether a launch reads the input rows the slot's scratch holds: its own step is the held one, and its program may
/// follow another matrix's input step ([`cuteafd_ffi::dense_trellis::DenseTrellisDispatch::reuses_input`]).
fn reuses_held(step: Option<Held<'_>>, held: Option<Held<'_>>, reuses_input: bool) -> bool {
    reuses_input && step.is_some() && step == held
}

/// How many launches of a group skip their input step: those whose step is the launch's before them. `None` is a
/// fused launch, which leaves no rotated rows behind.
fn reused_rotations<T: PartialEq>(steps: &[Option<T>]) -> usize {
    steps.windows(2).filter(|pair| pair[0].is_some() && pair[0] == pair[1]).count()
}

/// The trellis input rotations of one launch, for its start-up line.
#[derive(Debug, Default, PartialEq, Eq)]
struct InputRotations {
    /// Core matrices, LM head included.
    core_matrices: usize,
    /// Core matrices that reuse the rotated rows of the one before them in a one-row decode step.
    reused: usize,
    /// Groups of matrices that a decode step runs as one INT8 launch. Their matrices are not among the reused.
    stacked: usize,
}

impl InputRotations {
    fn sharing(&self) -> &'static str { if self.reused > 0 { "on" } else { "off" } }
}

impl<'a> Qwen4Engine<'a> {
    /// One line per launch with trellis weights: core matrices and whether they share a rotation.
    pub fn log_input_rotations(&self) {
        let (mut core_matrices, mut reused, mut stacked) = (0, 0, 0);
        for (index, layer) in self.weights.layers.iter().enumerate() {
            core_matrices += layer.trellis_projections().count();
            let Some(rank) = self.compact.as_ref().and_then(|c| c.ranks.get(self.state_map.layers[index].owner)) else { continue };
            let Backend::Trellis(projections) = &rank.backend else { continue };
            let step = |name: &&str| -> Option<Held<'_>> {
                let (_, weights) = layer.trellis_projections().find(|(n, _)| n == name)?;
                let projection = projections.get(&key(weights)).filter(|p| p.local_rotates_first(1, false, DispatchStep::Decode))?;
                Some((*rank.ingress.get(&(weights.suh.buffer.ptr as usize))?, projection.program.input_program(DispatchStep::Decode)))
            };
            let one = A8_STACKS.iter().filter(|group| Self::layer_stack(rank, layer, group).is_some())
                .map(|group| group[0].0).collect::<Vec<_>>();
            stacked += one.len();
            for group in SAME_INPUT.iter().filter(|group| !one.contains(&group[0])) {
                reused += reused_rotations(&group.iter().map(step).collect::<Vec<_>>());
            }
        }
        if let Qwen4Head::Trellis(_) = &self.weights.head { core_matrices += 1; }
        if core_matrices == 0 { return; }
        let r = InputRotations { core_matrices, reused, stacked };
        tracing::info!(core_matrices = r.core_matrices, shared_rotation = r.sharing(), reused_per_decode_step = r.reused, int8_decode_stacks = r.stacked,
            "Qwen4 trellis input rotations");
    }

    /// Binds the admitted split core: loads `programs` (the dense trellis or native FP8
    /// programs charged as each rank's pending code), then each rank's projections and exactly
    /// the admitted scratch and stage planes. A fused-core engine requires `charges` to be `None`.
    pub fn bind_compact_core(&mut self, charges: Option<CoreCharges>, programs: &[String],
        draft_programs: &[String], prefill: CorePrecision) -> Result<()> {
        ensure!(self.compact.is_none(), "Qwen4 MoE compact core bound twice");
        let compact = self.weights.layers.iter().any(Qwen4Layer::compact);
        ensure!(compact == charges.is_some() && compact == self.weights.head.split()
            && self.weights.layers.iter().all(|layer| layer.compact() == compact),
            "Qwen4 MoE split weights, head and admission disagree");
        let Some(charges) = charges else { return Ok(()) };
        let fp8 = charges.fp8();
        ensure!(fp8 == matches!(self.weights.head, Qwen4Head::BlockFp8 { .. })
            && self.weights.layers.iter().all(|layer| layer.fp8_split() == fp8),
            "Qwen4 MoE split representation differs from its admission");
        ensure!(charges.ranks.len() == self.gdn_banks.len(), "Qwen4 MoE compact admitted rank count");
        ensure!(charges.programs.iter().all(|name| programs.contains(name) || draft_programs.contains(name)),
            "Qwen4 MoE compact programs differ from the loaded-code charge");
        ensure!(!self.bucketed,
            "Qwen4 MoE compact views run exact-row decode graphs");
        let mut ranks = Vec::with_capacity(self.gdn_banks.len());
        for rank in 0..self.gdn_banks.len() {
            let bank = &self.gdn_banks[rank];
            let (device, bank_programs) = (bank.device, bank.programs);
            let (loaded, _) = device.run(|| bank_programs.load_matching(|name| programs.iter().any(|n| n == name)))?;
            tracing::info!(rank, loaded, "Qwen4 MoE compact trellis programs loaded");
            let layers = self.weights.layers.iter().enumerate()
                .filter(|(index, _)| self.state_map.layers[*index].owner == rank).map(|(_, layer)| layer).collect::<Vec<_>>();
            ranks.push(device.run(|| self.compact_rank(rank, device, bank_programs, &layers, &charges, prefill))?);
        }
        let device = self.gdn_banks[0].device;
        let stream = self.gdn_banks[0].stream;
        let target = charges.ranks[0].target_head.as_ref().context("Qwen4 MoE split head scratch not admitted")?;
        let head = match &self.weights.head {
            Qwen4Head::Trellis(weights) => Head::Trellis {
                target: CoreHead::new(self.gdn_banks[0].programs, weights, target.rows, device, stream, target,
                    Tag::workspace("qwen4moe/compact-target-head"))?,
                draft: charges.draft_head.as_ref().map(|layout| CoreHead::new(self.gdn_banks[0].programs, weights,
                    layout.rows, device, stream, layout, Tag::drafter_workspace("qwen4moe/compact-draft-head")))
                    .transpose()?,
            },
            Qwen4Head::BlockFp8 { .. } => {
                let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
                let head_programs = device.run(|| Ok(Fp8Projections::load_decode_base_only(self.gdn_banks[0].programs,
                    &[(h, vocab)], target.rows, ProjectionOutput::F32)?))?;
                ensure!(head_programs.scratch_bytes(h, vocab)? == cuteafd_loader_qwen4::families::qwen4::core_admission::FP8_SCRATCH_BYTES
                    && *target == fp8_scratch(target.rows), "Qwen4 MoE block-FP8 head scratch differs from admission");
                let scratch = |layout: &cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout, tag| -> Result<_> {
                    ensure!(*layout == fp8_scratch(target.rows), "Qwen4 MoE block-FP8 head scratch differs from admission");
                    // One native FP8 plane (no trellis pointer table): the packed form.
                    ProjectionLayout { rows: layout.rows, extents: layout.extents.clone() }.allocate_packed(device, tag)
                };
                Head::Fp8 { programs: head_programs,
                    target: scratch(target, Tag::workspace("qwen4moe/fp8-compact-target-head"))?,
                    draft: charges.draft_head.as_ref().map(|layout|
                        scratch(layout, Tag::drafter_workspace("qwen4moe/fp8-compact-draft-head"))).transpose()?,
                    device }
            }
            _ => unreachable!("checked above: a split view's head is trellis or block FP8"),
        };
        let mtp_fp8 = if let Some(mtp) = self.weights.mtp.as_ref().filter(|m| m.layer.fp8_split()) {
            let mut shapes = mtp.split_projections().map(|(_, w)| match w {
                SplitWeights::Fp8 { shape: [n, k], .. } => Ok((*k, *n)),
                _ => anyhow::bail!("MTP block FP8 projection missing"),
            }).collect::<Result<Vec<_>>>()?;
            shapes.sort_unstable();
            shapes.dedup();
            let sizing = self.compact_row_sizing();
            let bound = device.run(|| bind_fp8(self.gdn_banks[0].programs, &shapes, sizing, draft_programs))?;
            // Full attention never uses the GDN z plane. The draft borrows its
            // first 256 bytes on the same stream, once per phase.
            for slot in &ranks[0].slots {
                ensure!(slot.stages["z"].buffer.bytes >= cuteafd_loader_qwen4::families::qwen4::core_admission::FP8_SCRATCH_BYTES,
                    "MTP block FP8 scratch exceeds GDN stage");
            }
            Some(bound)
        } else { None };
        self.compact = Some(CompactCore { ranks, mtp_fp8, head, head_rows: target.rows });
        Ok(())
    }

    fn compact_row_sizing(&self) -> CompactRowSizing {
        CompactRowSizing::from_engine(self.prefill_rows, self.prefill_shape, self.decode_rows)
    }

    fn compact_rank(&self, rank: usize, device: Device<'a>, programs: &'a Programs<'a>, layers: &[&Qwen4Layer<'a>],
        charges: &CoreCharges, prefill: CorePrecision) -> Result<Rank<'a>> {
        let fitq_prefill = prefill.fitq;
        let admitted = &charges.ranks[rank];
        if charges.fp8() {
            return self.fp8_rank(rank, device, programs, layers, charges);
        }
        let sizing = self.compact_row_sizing();
        let mut projections = BTreeMap::new();
        let matrices = || layers.iter().flat_map(|layer| layer.trellis_projections().map(|(_, w)| w))
            .chain(self.weights.mtp.iter().filter(|_| rank == 0).flat_map(|m| m.split_projections())
                .filter_map(|(_, w)| match w { SplitWeights::Trellis(w) => Some(w), _ => None }));
        for weights in matrices() {
            let k = key(weights);
            if projections.contains_key(&k) { continue; }
            let mut projection = Projection::load_geometry_bits(programs, k.0, k.1, 1, k.3, k.2, sizing.body_rows,
                TrellisDType::Bf16)?;
            if fitq_prefill.dense() && weights.codebook.is_fitq() {
                projection.program.bind_a8(programs)
                    .with_context(|| format!("int8 prefill for {k:?}; EXL3_PREFILL=exact keeps A16 prefill"))?;
            }
            if prefill.fitq_decode == Policy::Int8 && weights.codebook.is_fitq() {
                projection.program.bind_a8_decode(programs, sizing.decode_rows)
                    .with_context(|| format!("int8 decode for {k:?}; EXL3_DECODE=exact keeps 16-bit decode"))?;
            }
            projections.insert(k, projection);
        }
        let mut admitted_body = admitted.body.iter().map(|w| match w {
            CoreWeight::Trellis(w) => Ok((w.shape[1], w.shape[0], w.codebook.native_name(w.bits), w.width())),
            CoreWeight::Fp8(w) => anyhow::bail!("{}: block FP8 in a trellis rank", w.stem),
        }).collect::<Result<Vec<_>>>()?;
        admitted_body.sort_unstable();
        admitted_body.dedup();
        ensure!(admitted_body == projections.keys().copied().collect::<Vec<_>>(),
            "Qwen4 MoE rank {rank} compact projections differ from admission");
        ensure!(admitted.a8_stacks.is_empty() || prefill.fitq_decode == Policy::Int8,
            "Qwen4 MoE rank {rank} admitted INT8 decode stacks for a 16-bit decode");
        let stacks = admitted.a8_stacks.iter().map(|key| A8Stack::load(programs, key.clone(), sizing.decode_rows)
            .with_context(|| format!("stacked int8 decode for {key:?}"))).collect::<Result<Vec<_>>>()?;
        let slot = |index: usize| -> Result<Slot<'a>> {
            let rows = sizing.slot_rows(index);
            // A MUL1 prefill slot runs the matrices some unit routes on its owner; at 16 bits the exact chain serves every
            // matrix in the other units, under INT8 none.
            let owner = admitted.projections[index].mul1();
            let routes = |&(k, n, _, bits): &Key| owner.is_some_and(|owner|
                Dense::new(k, n, bits, 1, Output::Bf16).is_ok_and(|matrix| matrix.routes(owner.precision, rows)));
            let chain = owner.is_none_or(|owner| owner.precision == Precision::A16);
            let mut actual: Option<ProjectionScratchLayout> = None;
            for (&(k, n, book, bits), projection) in projections.iter().filter(|_| chain) {
                let program = &projection.program;
                // Each slot carries the scratch of its own phase's INT8 programs.
                let int8 = if index == 0 { program.a8_decode_scratch_bytes() } else { program.a8_scratch_bytes() };
                let next = match int8 {
                    Some(bytes) => ProjectionScratchLayout::new_with_fused(k, n, rows, program.has_fused())?.with_a8(bytes)?,
                    None => ProjectionScratchLayout::for_exact_core(k, n, rows, program.has_fused(), book, bits)?,
                };
                match &mut actual { Some(actual) => actual.merge(&next)?, None => actual = Some(next) }
            }
            for stack in stacks.iter().filter(|_| index == 0) {
                actual.as_mut().context("stacked INT8 decode without the exact chain")?
                    .cover_a8_stack(stack.key().output(), stack.scratch_bytes())?;
            }
            ensure!(actual.is_some() || owner.is_some(), "Qwen4 MoE compact rank without projections");
            ensure!(admitted.projections[index].chain() == actual.as_ref(),
                "Qwen4 MoE rank {rank} loaded/admitted compact projection scratch differs");
            let mul1 = owner.map(|owner| self.compact_mul1(rank, device, programs, rows,
                projections.keys().filter(|key| routes(key)), owner, actual.as_ref())).transpose()?;
            self.compact_slot_alloc(rank, device, admitted, index, rows, actual, mul1)
        };
        // Compared as stored, never assumed: packages with input scales keep one input step per matrix.
        let library = device.library;
        library.cuda_device_synchronize()?;
        let mut inputs = Vec::new();
        for weights in matrices() {
            let mut signs = vec![0u8; weights.suh.buffer.bytes];
            library.copy_d2h_quiescent(&mut signs, weights.suh.buffer)?;
            inputs.push((weights.suh.buffer.ptr as usize, signs));
        }
        let ingress = input_classes(inputs);
        let built = Rank { slots: [slot(0)?, slot(1)?], backend: Backend::Trellis(projections), ingress, stacks };
        for layer in layers.iter().copied().chain(self.weights.mtp.iter().filter(|_| rank == 0).map(|m| &m.layer)) {
            for (_, matrices) in A8_STACKS.iter().filter_map(|group| Self::layer_stack(&built, layer, group)) {
                let classes = matrices.iter().map(|w| built.ingress.get(&(w.suh.buffer.ptr as usize))).collect::<Vec<_>>();
                ensure!(classes[0].is_some() && classes.windows(2).all(|pair| pair[0] == pair[1]),
                    "Qwen4 MoE stacked INT8 decode: matrices of one sign_in record were loaded with different signs");
            }
        }
        Ok(built)
    }

    /// fp8-compact: every `(K, N)` of the rank's layers bound at the decode slot's GEMV stage
    /// and the prefill slot's capacity stage, over exactly the admitted 256-byte scratch plane.
    fn fp8_rank(&self, rank: usize, device: Device<'a>, programs: &'a Programs<'a>, layers: &[&Qwen4Layer<'a>],
        charges: &CoreCharges) -> Result<Rank<'a>> {
        let admitted = &charges.ranks[rank];
        let sizing = self.compact_row_sizing();
        let mut shapes = layers.iter().flat_map(|layer| layer.split_projections()).map(|(name, w)| match w {
            SplitWeights::Fp8 { shape: [n, k], .. } => Ok((*k, *n)),
            SplitWeights::Trellis(_) => anyhow::bail!("{name}: trellis in an fp8-compact rank"),
        }).collect::<Result<Vec<_>>>()?;
        shapes.sort_unstable();
        shapes.dedup();
        let mut admitted_shapes = admitted.body.iter().map(|w| match w {
            CoreWeight::Fp8(w) => Ok((w.shape[1], w.shape[0])),
            CoreWeight::Trellis(w) => anyhow::bail!("{}: trellis in an fp8-compact rank", w.stem),
        }).collect::<Result<Vec<_>>>()?;
        admitted_shapes.sort_unstable();
        admitted_shapes.dedup();
        ensure!(shapes == admitted_shapes, "Qwen4 MoE rank {rank} fp8-compact projections differ from admission");
        let bound = bind_fp8(programs, &shapes, sizing, &charges.programs)?;
        let slot = |index: usize| -> Result<Slot<'a>> {
            let rows = sizing.slot_rows(index);
            let projection = fp8_scratch(rows);
            ensure!(admitted.projections[index].chain() == Some(&projection),
                "Qwen4 MoE rank {rank} loaded/admitted fp8-compact projection scratch differs");
            self.compact_slot_alloc(rank, device, admitted, index, rows, Some(projection), None)
        };
        Ok(Rank { slots: [slot(0)?, slot(1)?], backend: Backend::Fp8(bound), ingress: BTreeMap::new(), stacks: Vec::new() })
    }

    /// A prefill slot's shared MUL1 prefill owner: the one its routed matrices, this GPU's SM count and the admitted
    /// activations make must be the admitted one, byte for byte; then its scratch and counters.
    fn compact_mul1<'k>(&self, rank: usize, device: Device<'a>, programs: &'a Programs<'a>, rows: usize,
        keys: impl Iterator<Item = &'k Key>, owner: &OwnerLayout, chain: Option<&ProjectionScratchLayout>) -> Result<Mul1Prefill<'a>> {
        let matrices = keys.map(|&(k, n, book, bits)| {
            ensure!(book == Exl3Codebook::Mul1.native_name(bits),
                "Qwen4 MoE rank {rank}: a {book} K{k} N{n} projection in a MUL1 prefill slot");
            Dense::new(k, n, bits, 1, Output::Bf16)
        }).collect::<Result<Vec<_>>>()?;
        let actual = OwnerLayout::new(matrices, rows, device.run(|| device.library.sm_count())?, owner.precision)?;
        ensure!(actual == *owner, "Qwen4 MoE rank {rank} loaded/admitted MUL1 prefill owner differs: {actual:?} vs {owner:?}");
        let scratch = Mul1PrefillScratch::allocate(device, &actual, chain, Tag::workspace("qwen4moe/compact-mul1-prefill"))?;
        Mul1Prefill::new(programs, scratch)
    }

    /// One phase's stage planes, exactly the admitted ones.
    fn compact_stages(&self, rank: usize, device: Device<'a>,
        admitted: &cuteafd_loader_qwen4::families::qwen4::core_admission::CoreRankLayout, index: usize, rows: usize)
        -> Result<BTreeMap<&'static str, Allocation<'a>>> {
        let stages = CoreStageLayout::new(&self.cfg, rows)?;
        ensure!(stages == admitted.stages[index], "Qwen4 MoE rank {rank} loaded/admitted compact stage planes differ");
        let tag = Tag::workspace(if index == 0 { "qwen4moe/compact-decode-stages" } else { "qwen4moe/compact-prefill-stages" });
        stages.extents.iter().map(|(&name, &bytes)| Ok((name, Allocation::new(device, bytes, tag.clone())?))).collect()
    }

    /// One phase's slot: exactly the admitted projection scratch, MUL1 prefill owner and stage planes.
    #[allow(clippy::too_many_arguments)]
    fn compact_slot_alloc(&self, rank: usize, device: Device<'a>,
        admitted: &cuteafd_loader_qwen4::families::qwen4::core_admission::CoreRankLayout, index: usize, rows: usize,
        projection: Option<ProjectionScratchLayout>, mul1: Option<Mul1Prefill<'a>>) -> Result<Slot<'a>> {
        let projection = projection.filter(|_| mul1.is_none()).map(|projection| {
            let fp8 = projection.extents.contains_key("fp8");
            let projection = ProjectionLayout { rows: projection.rows, extents: projection.extents };
            let tag = Tag::workspace("qwen4moe/compact-projection");
            // fp8-compact's one 256-byte plane has no trellis pointer table: the packed form.
            if fp8 { projection.allocate_packed(device, tag) } else { projection.allocate(device, tag) }
        }).transpose()?;
        let stages = self.compact_stages(rank, device, admitted, index, rows)?;
        Ok(Slot { projection, mul1, stages, rows })
    }

    fn compact_core(&self) -> Result<&CompactCore<'a>> {
        self.compact.as_ref().context("Qwen4 MoE compact core not bound")
    }

    /// The executing rank's projections and the workspace phase's slot.
    fn compact_slot(&self, w: &Workspace<'_>) -> Result<(&Rank<'a>, &Slot<'a>)> {
        let rank = self.compact_core()?.ranks.get(self.active_owner.get()).context("Qwen4 MoE compact rank")?;
        let slot = &rank.slots[usize::from(!w.decode)];
        ensure!(w.rows <= slot.rows, "Qwen4 MoE {}-row workspace exceeds its {}-row compact slot", w.rows, slot.rows);
        Ok((rank, slot))
    }

    fn buffer(&self, ptr: *mut c_void, bytes: usize) -> Buffer {
        Buffer { ptr, bytes, device_id: self.gdn_banks[self.active_owner.get()].device.id, flags: 0 }
    }

    /// [`Self::compact_linear`] of every `(name, output)` on one `input`. Where consecutive launches have the same input
    /// step (equal signs and program), it runs once and the later matrices read its rows.
    fn compact_linears(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, matrices: &[(&str, *mut c_void)],
        input: *mut c_void, rows: usize) -> Result<()> {
        let mut held = None;
        for &(name, output) in matrices {
            held = self.compact_linear_after(w, layer, name, input, output, rows, held)?;
        }
        Ok(())
    }

    /// The one launch of a group of [`A8_STACKS`] in `layer`, and its matrices in row order.
    fn layer_stack<'r, 'l, 'w>(rank: &'r Rank<'a>, layer: &'l Qwen4Layer<'w>, group: &[(&str, &str)])
        -> Option<(&'r A8Stack<'a>, Vec<&'l CoreWeights<'w>>)> {
        let matrices = group.iter().map(|(name, _)| layer.trellis_projections().find(|(n, _)| n == name).map(|(_, w)| w))
            .collect::<Option<Vec<_>>>()?;
        Some((rank.stack(&matrices)?, matrices))
    }

    /// The BF16 rows of every matrix of `group`, side by side in `output`, by one stacked INT8 decode launch. `false`:
    /// this slot or these matrices have none, and nothing was launched.
    fn compact_stacked(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, group: &[(&str, &str)], input: *mut c_void,
        output: Buffer, rows: usize) -> Result<bool> {
        if !w.decode { return Ok(false); }
        let (rank, slot) = self.compact_slot(w)?;
        let Some((stack, matrices)) = Self::layer_stack(rank, layer, group) else { return Ok(false) };
        ensure!(self.live_rows_ptr.get().is_null(), "Qwen4 MoE compact projections run exact-row graphs only");
        let planes = &slot.projection()?.buffers;
        let plane = |name: &str| planes.get(name).copied().with_context(|| format!("stacked INT8 decode without {name}"));
        let (payloads, svhs): (Vec<_>, Vec<_>) = matrices.iter().map(|m| (m.payload.buffer, m.svh.buffer)).unzip();
        stack.launch(rows, A8StackBuffers { input: self.buffer(input, rows * stack.key().input() * 2),
            suh: matrices[0].suh.buffer, payloads: &payloads, svhs: &svhs, scratch: plane("a8")?,
            accumulator: plane("accumulator")?, output }, self.execution_stream())
            .with_context(|| format!("stacked INT8 decode of {} at {rows} rows", group[0].0))?;
        Ok(true)
    }

    /// `output = input @ W^T` through `layer`'s split projection `name` (BF16 rows).
    fn compact_linear(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, name: &str, input: *mut c_void,
        output: *mut c_void, rows: usize) -> Result<()> {
        self.compact_linear_after(w, layer, name, input, output, rows, None).map(|_| ())
    }

    /// `held`: the input step whose rows of this same `input` the slot's scratch holds. Returns the one it holds
    /// afterwards: none after a launch that rotates inside its core, or in INT8 prefill.
    #[allow(clippy::too_many_arguments)]
    fn compact_linear_after(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, name: &str, input: *mut c_void,
        output: *mut c_void, rows: usize, held: Option<Held<'_>>) -> Result<Option<Held<'_>>> {
        self.split_linear_after(w, layer.split(name)?, name, input, output, rows, held)
    }

    #[allow(clippy::too_many_arguments)]
    fn split_linear_after(&self, w: &Workspace<'_>, weight: &SplitWeights<'_>, name: &str, input: *mut c_void,
        output: *mut c_void, rows: usize, held: Option<Held<'_>>) -> Result<Option<Held<'_>>> {
        ensure!(self.live_rows_ptr.get().is_null(), "Qwen4 MoE compact projections run exact-row graphs only");
        let (rank, slot) = self.compact_slot(w)?;
        let weights = match (weight, &rank.backend) {
            (SplitWeights::Trellis(weights), Backend::Trellis(_)) => weights,
            // fp8-compact: the slot's phase picks the bound program (decode GEMV or prefill stage).
            (SplitWeights::Fp8 { values, scales, shape: [n, k] }, backend) => {
                let (n, k) = (*n, *k);
                let (programs, scratch) = match backend {
                    Backend::Fp8(programs) => (programs, *slot.projection()?.buffers.get("fp8").context("fp8-compact projection scratch")?),
                    Backend::Trellis(_) => {
                        ensure!(self.active_owner.get() == 0, "block FP8 MTP outside rank zero");
                        (self.compact_core()?.mtp_fp8.as_ref().context("MTP FP8 not bound")?, slot.stages["z"].buffer)
                    }
                };
                let program = fp8_phase_program(programs, w.decode);
                // SAFETY: `input` holds `rows` BF16 rows of K, `output` `rows` BF16 rows of N, both
                // device planes of this rank's step; the weights and the slot scratch outlive the step.
                return unsafe { program.launch(input, values.buffer.ptr, scales.buffer.ptr,
                    self.buffer(output, rows * n * 2), scratch, rows, k, n, self.execution_stream()) }
                    .map(|()| None)
                    .with_context(|| format!("fp8-compact {name} K{k} N{n} at {rows} rows"));
            }
            _ => anyhow::bail!("{name}: the split projection differs from the rank's bound backend"),
        };
        let Backend::Trellis(projections) = &rank.backend else { unreachable!("matched above") };
        let projection = projections.get(&key(weights)).with_context(|| format!("trellis {name} not bound"))?;
        let [n, k] = weights.shape;
        let (input, output) = (self.buffer(input, rows * k * 2), self.buffer(output, rows * n * 2));
        // The shared MUL1 prefill programs, in the prefill slot, for the units that route ([`Dense::routes`]). They rotate
        // for themselves and leave no rows behind for the next matrix.
        let routed = slot.mul1.as_ref().filter(|_| !w.decode)
            .and_then(|mul1| mul1_prefill::matrix(weights, Output::Bf16).filter(|&matrix| mul1.runs(matrix, rows)).map(|matrix| (mul1, matrix)));
        if let Some((mul1, matrix)) = routed {
            // SAFETY: `input` holds `rows` BF16 rows of K and `output` `rows` BF16 rows of N on this rank's device for
            // the step; the weights and the slot outlive it, and the slot's matrices run on this one stream.
            unsafe { mul1.launch(matrix, rows, input, weights, output, self.execution_stream())? };
            return Ok(None);
        }
        let dispatch = if w.decode { DispatchStep::Decode } else { DispatchStep::Prefill };
        // FITQ A8 prefill: chosen by phase (the prefill slot), never by row count.
        let a8 = !w.decode && projection.has_a8();
        let program = Some(projection.program.input_program(dispatch))
            .filter(|_| !a8 && projection.local_rotates_first(rows, false, dispatch));
        let step = rank.ingress.get(&(weights.suh.buffer.ptr as usize)).copied().zip(program);
        let reuse = reuses_held(step, held, projection.program.reuses_input(dispatch));
        if a8 {
            projection.local_a8(rows, input, weights, slot.projection()?, output, self.execution_stream())?;
        } else {
            let input_step = if reuse { InputStep::Reuse } else { InputStep::Rotate };
            projection.local_from(rows, input, weights, slot.projection()?, input_step, dispatch, output, None, self.execution_stream())?;
        }
        Ok(step)
    }

    /// Hidden rows are contiguous [tokens, HC, H]. Each FC launch fits
    /// the existing exact-row slot and selects its program by phase.
    pub(super) fn compact_feedback(&self, w: &Workspace<'_>, pair: &[SplitWeights<'_>; 2],
        input: [*mut c_void; 2], output: [*mut c_void; 2], tokens: usize) -> Result<()> {
        let (_, slot) = self.compact_slot(w)?;
        feedback_spans(tokens, slot.rows, self.cfg.hidden, |i, offset, rows| {
            self.split_linear_after(w, &pair[i], ["fc_hidden", "fc_embed"][i], input[i].wrapping_byte_add(offset),
                output[i].wrapping_byte_add(offset), rows, None).map(|_| ())
        })
    }

    /// One compact GDN layer; leaves its out-projection in `delta`.
    pub(super) fn compact_gdn(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, rows: Scalar,
        cap: &str, spec: bool) -> Result<()> {
        let n = row_count(rows)?;
        let h = self.cfg.hidden;
        let (_, slot) = self.compact_slot(w)?;
        let (qkv, z, values) = (slot.stage("qkv")?, slot.stage("z")?, slot.stage("values")?);
        let x = w.live(&w.x, h * 2);
        self.compact_linears(w, layer, &[("qkv", qkv), ("z", z)], x, n)?;
        let [conv, state, replay] = self.gdn_pools(index)?;
        let mut pointers = vec![("x", x), ("qkv", qkv), ("z", z), ("w_ba", layer.ptr("w_ba")?),
            ("conv_w", layer.ptr("conv_w")?), ("a_log", layer.ptr("a_log")?), ("dt_bias", layer.ptr("dt_bias")?),
            ("norm_w", layer.ptr("norm_w")?), ("conv_state", conv), ("state", state),
            ("slots", w.row_table(&w.slots, 4)), ("seq_first", w.first_table()), ("out", values)];
        let decode = Self::is_decode_cap(cap);
        if decode { pointers.push(("replay", replay)); }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        let name = format!("{}gdn_projected_{cap}", prefix(self.cfg.architecture));
        if decode {
            self.run(&name, &pointers, &[rows, Scalar::I32(i32::from(spec))])?;
        } else {
            ensure!(!spec, "speculative steps take the decode programs");
            self.run(&name, &pointers, &[rows])?;
        }
        self.compact_linear(w, layer, "out", values, w.live(&w.delta, h * 2), n)
    }

    /// A compact attention layer's `q | k | v | index_qk` rows packed into the step scratch
    /// prefix, where `attn_post_c` reads the fused projection's output.
    pub(super) fn compact_attention_input(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        ensure!(w.scratch.buffer.bytes >= n * self.cfg.attn_in_width() * 2,
            "Qwen4 MoE step scratch below the packed attention projection");
        let (_, slot) = self.compact_slot(w)?;
        let x = w.live(&w.x, self.cfg.hidden * 2);
        if self.compact_stacked(w, layer, A8_STACKS[0], x, w.scratch.buffer, n)? { return Ok(()); }
        let planes = [("q", slot.stage("qkv")?), ("k", slot.stage("k")?), ("v", slot.stage("v")?),
            ("index_qk", slot.stage("index_qk")?)];
        self.compact_linears(w, layer, &planes, x, n)?;
        let mut pointers = planes.to_vec();
        pointers.push(("proj", w.scratch.buffer.ptr));
        self.run(&format!("{}attn_pack", prefix(self.cfg.architecture)), &pointers, &[rows])
    }

    /// The gated attention rows through the trellis `o_proj` into `delta`.
    pub(super) fn compact_attention_output(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        let (_, slot) = self.compact_slot(w)?;
        let values = slot.stage("values")?;
        self.run(&format!("{}attn_gate", prefix(self.cfg.architecture)), &[("attn", w.attn.buffer.ptr),
            ("gate", w.gate.buffer.ptr), ("out", values)], &[rows])?;
        self.compact_linear(w, layer, "o", values, w.live(&w.delta, self.cfg.hidden * 2), n)
    }

    /// The shared expert and its sigmoid gate into `shared`.
    pub(super) fn compact_shared(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        let h = self.cfg.hidden;
        let (_, slot) = self.compact_slot(w)?;
        let (gate, up, hidden) = (slot.stage("gate")?, slot.stage("up")?, slot.stage("hidden")?);
        let (down, logit) = (slot.stage("down")?, slot.stage("logit")?);
        let x = w.live(&w.x, h * 2);
        let namespace = prefix(self.cfg.architecture);
        let w_gate = layer.ptr("shared.w_gate")?;
        if self.compact_stacked(w, layer, A8_STACKS[1], x, w.scratch.buffer, n)? {
            self.run(A8_JOINED_ACT, &[("x", x), ("gate_up", w.scratch.buffer.ptr), ("w_gate", w_gate),
                ("hidden", hidden), ("logit", logit)], &[rows])?;
        } else {
            self.compact_linears(w, layer, &[("shared.gate", gate), ("shared.up", up)], x, n)?;
            self.run(&format!("{namespace}shared_act"), &[("x", x), ("gate", gate), ("up", up),
                ("w_gate", w_gate), ("hidden", hidden), ("logit", logit), ("scratch", w.scratch.buffer.ptr)], &[rows])?;
        }
        self.compact_linear(w, layer, "shared.down", hidden, down, n)?;
        self.run(&format!("{namespace}shared_gate"), &[("logit", logit), ("down", down),
            ("out", w.live(&w.shared, h * 2))], &[rows])
    }

    /// F32 logits of `rows` head inputs at `x` through the split head (trellis or block FP8),
    /// in spans of its admitted rows, into the workspace's logits rows from `w.logit_offset`.
    pub(super) fn compact_logits(&self, w: &Workspace<'_>, x: *mut c_void, rows: usize) -> Result<()> {
        let core = self.compact_core()?;
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        // The target head's own scratch is admitted for `head_rows` (the decode width; not prefill:
        // one F32 vocabulary row is ~1 MB), separate from the drafter's head scratch; the program
        // is validated for the widest of the two. Any row count runs as spans of at most that many.
        let output = Self::region(&w.logits, w.logit_offset.get() * vocab * 4, rows * vocab * 4);
        head_spans_into(x.cast(), output.ptr.cast(), rows, core.head_rows, h, vocab, |input, logits, n|
            self.split_head_launch(self.buffer(input, n * h * 2), self.buffer(logits, n * vocab * 4), n,
                self.execution_stream()))
    }

    /// One target head launch of at most `head_rows` rows through its admitted scratch.
    fn split_head_launch(&self, input: Buffer, output: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        let core = self.compact_core()?;
        match (&core.head, &self.weights.head) {
            (Head::Trellis { target, .. }, Qwen4Head::Trellis(weights)) => target.launch(weights, input, output, rows, stream),
            (Head::Fp8 { programs, target, device, .. }, Qwen4Head::BlockFp8 { values, scales }) =>
                self.fp8_head_launch(programs, target, *device, [values, scales], input, output, rows, stream),
            _ => anyhow::bail!("Qwen4 MoE split head differs from its bound programs"),
        }
    }

    /// F32 logits of at most `head_rows` BF16 rows through the block-FP8 head over `scratch`.
    #[allow(clippy::too_many_arguments)]
    fn fp8_head_launch(&self, programs: &Fp8Projections<'_>, scratch: &ProjectionScratch<'_>, device: Device<'_>,
        [values, scales]: [&Allocation<'_>; 2], input: Buffer, output: Buffer, rows: usize, stream: *mut c_void)
        -> Result<()> {
        let core = self.compact_core()?;
        ensure!((1..=core.head_rows).contains(&rows), "Qwen4 MoE block-FP8 head launch of {rows} rows exceeds {}",
            core.head_rows);
        let scratch = *scratch.buffers.get("fp8").context("block-FP8 head scratch")?;
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        // SAFETY: `input` holds `rows` BF16 head inputs and `output` `rows` F32 vocabulary rows on
        // the head's device; the head weights and the scratch outlive the queued launch.
        device.run(|| Ok(unsafe { programs.launch(input.ptr, values.buffer.ptr, scales.buffer.ptr, output, scratch,
            rows, h, vocab, stream) }?))
    }

    /// The external drafter's view of the split head through its own admitted scratch: the
    /// trellis head at its block rows, the block-FP8 head in spans of the head's rows.
    pub fn compact_draft_head(&self) -> Result<crate::shared::speculation::dflash::TargetHead<'_>> {
        let core = self.compact_core()?;
        match (&core.head, &self.weights.head) {
            (Head::Trellis { draft, .. }, Qwen4Head::Trellis(weights)) =>
                Ok(draft.as_ref().context("Qwen4 MoE trellis draft head scratch not admitted")?.target(weights)),
            (Head::Fp8 { programs, draft, device, .. }, Qwen4Head::BlockFp8 { values, scales }) => {
                let scratch = draft.as_ref().context("Qwen4 MoE block-FP8 draft head scratch not admitted")?;
                let (h, vocab, device) = (self.cfg.hidden, self.cfg.vocab_size, *device);
                Ok(crate::shared::speculation::dflash::TargetHead::Launch(Box::new(move |input, logits, rows, stream| {
                    let buffer = |ptr: *mut c_void, bytes| Buffer { ptr, bytes, device_id: device.id, flags: 0 };
                    head_spans_into(input.cast(), logits.cast(), rows, core.head_rows, h, vocab, |input, logits, n|
                        self.fp8_head_launch(programs, scratch, device, [values, scales], buffer(input, n * h * 2),
                            buffer(logits, n * vocab * 4), n, stream))
                })))
            }
            _ => anyhow::bail!("Qwen4 MoE head is not a split view's head"),
        }
    }
}

/// (projection index, BF16 byte offset, rows) for each feedback launch.
fn feedback_spans(tokens: usize, capacity: usize, hidden: usize,
    mut launch: impl FnMut(usize, usize, usize) -> Result<()>) -> Result<()> {
    ensure!(tokens > 0 && tokens <= capacity, "MTP feedback rows exceed projection capacity");
    for (index, rows) in [tokens * HC, tokens].into_iter().enumerate() {
        for span in crate::shared::probe::head_spans(rows, capacity)? {
            launch(index, span.start * hidden * 2, span.len())?;
        }
    }
    Ok(())
}

fn bind_fp8<'a>(programs: &'a Programs<'a>, shapes: &[(usize, usize)], sizing: CompactRowSizing,
    admitted: &[String]) -> Result<[Fp8Projections<'a>; 2]> {
    let decode = Fp8Projections::load_decode_base_only(programs, shapes, sizing.decode_rows, ProjectionOutput::Bf16)?;
    let prefill = Fp8Projections::load_base_only(programs, shapes, sizing.prefill_rows, ProjectionOutput::Bf16)?;
    let loaded = decode.program_names().chain(prefill.program_names()).map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    ensure!(loaded.iter().all(|name| admitted.contains(name)),
        "Qwen4 MoE binds native FP8 programs outside its admitted charge");
    for &(k, n) in shapes {
        ensure!(decode.scratch_bytes(k, n)? <= cuteafd_loader_qwen4::families::qwen4::core_admission::FP8_SCRATCH_BYTES
            && prefill.scratch_bytes(k, n)? <= cuteafd_loader_qwen4::families::qwen4::core_admission::FP8_SCRATCH_BYTES,
            "Qwen4 MoE native FP8 K{k} N{n} scratch exceeds its admitted plane");
    }
    Ok([decode, prefill])
}

/// fp8-compact's projection for a step: the decode slot's GEMV stage for decode and verify (so a
/// verify row is bitwise the decode row), the prefill slot's stage for prefill; never the row count.
fn fp8_phase_program<T>(programs: &[T; 2], decode: bool) -> &T {
    &programs[usize::from(!decode)]
}

/// One head launch per span of at most `head_rows` rows, in row order: the span's BF16 inputs
/// (`hidden` wide) from `input` and its F32 vocabulary rows into `output`, both at the span's
/// first row. Target logits and the drafter's blocks both walk their rows through this.
fn head_spans_into(input: *const u8, output: *mut u8, rows: usize, head_rows: usize, hidden: usize, vocab: usize,
    mut launch: impl FnMut(*mut c_void, *mut c_void, usize) -> Result<()>) -> Result<()> {
    for span in compact_head_spans(rows, head_rows)? {
        launch(input.wrapping_add(span.start * hidden * 2).cast_mut().cast(),
            output.wrapping_add(span.start * vocab * 4).cast(), span.len())?;
    }
    Ok(())
}

/// Contiguous spans covering `rows` logits rows, none wider than the admitted head capacity.
fn compact_head_spans(rows: usize, head_rows: usize) -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    crate::shared::probe::head_spans(rows, head_rows)
}

#[cfg(test)]
#[path = "fitq2_int8_decode_qualification.rs"]
mod fitq2_int8_decode_qualification;

#[cfg(test)]
mod tests {
    #[test]
    fn mtp_feedback_spans_preserve_stream_order_and_phase_capacity() -> anyhow::Result<()> {
        for capacity in [32, 64, 128, 4096] {
            for tokens in [1, capacity / 4, capacity / 4 + 1, capacity - 1, capacity] {
                let mut seen = [0, 0];
                super::feedback_spans(tokens, capacity, 2048, |index, offset, rows| {
                    assert!((1..=capacity).contains(&rows));
                    assert_eq!(offset, seen[index] * 2048 * 2);
                    if index == 1 { assert_eq!(seen[0], tokens * 4); }
                    seen[index] += rows;
                    Ok(())
                })?;
                assert_eq!(seen, [tokens * 4, tokens]);
            }
        }
        assert!(super::feedback_spans(65, 64, 2048, |_, _, _| panic!()).is_err());
        Ok(())
    }

    /// The start-up line's numbers (#843): Qwen4's 30 GDN and 10 attention layers with a shared expert each.
    #[test]
    fn input_rotation_line_counts_reuse() {
        use super::{reused_rotations, InputRotations, SAME_INPUT};
        // Equal neighbours reuse; another class or a fused launch between them does not.
        for (classes, expected) in [(vec![Some(0), Some(0)], 1), (vec![Some(0); 4], 3), (vec![Some(0), Some(1), Some(0)], 0),
            (vec![Some(0), None, Some(0)], 0), (vec![None, None], 0), (vec![Some(2)], 0), (vec![], 0)] {
            assert_eq!(reused_rotations(&classes), expected, "{classes:?}");
        }
        let reuse = |class: Option<usize>| -> usize {
            let per = SAME_INPUT.map(|group| reused_rotations(&vec![class; group.len()]));
            30 * per[0] + 10 * per[1] + 40 * per[2]
        };
        // A FITQ core whose neighbours share signs skips 100 input steps per decode step; an all-fused core none.
        assert_eq!(reuse(Some(0)), 100);
        let shared = InputRotations { core_matrices: 261, reused: reuse(Some(0)), stacked: 0 };
        assert_eq!(shared.sharing(), "on");
        assert_eq!(InputRotations { core_matrices: 261, reused: reuse(None), stacked: 0 }.sharing(), "off");
        // The groups are the ones the engine launches together, and every launch logs the line once.
        let source = include_str!("engine_compact.rs").split("mod tests {").next().unwrap();
        for launch in [r#"&[("qkv", qkv), ("z", z)]"#, r#"[("q", slot.stage("qkv")?), ("k", slot.stage("k")?), ("v", slot.stage("v")?),"#,
            r#"("index_qk", slot.stage("index_qk")?)]"#, r#"&[("shared.gate", gate), ("shared.up", up)]"#] {
            assert!(source.contains(launch), "{launch}");
        }
        let startup = include_str!("mod.rs");
        assert_eq!(startup.matches(".log_input_rotations(").count(), startup.matches(".bind_compact_core(").count());
    }

    /// Matrices share an input step only when their stored signs are equal byte for byte and the step runs one program.
    #[test]
    fn only_equal_signs_and_programs_share_an_input_step() {
        use super::{input_classes, reused_rotations, reuses_held};
        let signs = vec![0x3cu8; 4096];
        let mut one_flipped = signs.clone();
        one_flipped[4095] ^= 0x80;
        let classes = input_classes([(1, signs.clone()), (2, signs), (3, one_flipped)]);
        assert_eq!([1, 2, 3].map(|address| classes[&address]), [0, 0, 1]);
        let step = |address: usize, program| Some((classes[&address], program));
        let held = step(1, "int8");
        // Only the program the step runs counts: matrices may differ in their other step.
        assert!(reuses_held(step(2, "int8"), held, true));
        assert!(!reuses_held(step(3, "int8"), held, true), "one sign differs: it runs its own input step");
        assert!(!reuses_held(step(2, "16-bit"), held, true), "another input program");
        assert!(!reuses_held(step(2, "int8 of another codebook"), held, true), "another input program");
        assert!(!reuses_held(step(2, "int8"), held, false), "the counters' owner");
        assert!(!reuses_held(step(2, "int8"), None, true) && !reuses_held(None, None, true), "nothing held");
        // The start-up line counts the same steps.
        assert_eq!(reused_rotations(&[held, step(2, "int8"), step(2, "16-bit"), step(2, "16-bit"), step(3, "16-bit")]), 2);
        // The names compared are the running step's, not the 16-bit policy's.
        let source = include_str!("engine_compact.rs").split("mod tests {").next().unwrap();
        assert!(source.contains("projection.program.input_program(dispatch)") && !source.contains("policy().native_input"));
    }

    #[test]
    fn trellis_head_spans_never_exceed_the_admitted_head_rows() {
        // Prefill logits (up to the 4096-row prefill capacity) and verify rows above the 64-row
        // decode head: every span fits the head's scratch, and the spans cover each row once.
        for (rows, cap) in [(1, 64), (64, 64), (65, 64), (127, 64), (4096, 64), (4096, 128), (3, 1)] {
            let spans: Vec<_> = super::compact_head_spans(rows, cap).unwrap().collect();
            assert!(spans.iter().all(|s| !s.is_empty() && s.len() <= cap), "{rows} rows, capacity {cap}");
            assert_eq!(spans.first().unwrap().start, 0);
            assert_eq!(spans.last().unwrap().end, rows);
            assert!(spans.windows(2).all(|p| p[0].end == p[1].start));
        }
        assert!(super::compact_head_spans(4, 0).is_err(), "a zero-row head capacity is refused");
        let source = include_str!("engine_compact.rs");
        let logits = source.split("fn compact_logits(").nth(1).unwrap().split("fn compact_draft_head(").next().unwrap();
        assert!(logits.contains("head_spans_into(x.cast(), output.ptr.cast(), rows, core.head_rows,"),
            "trellis logits launch only spans bounded by the admitted head rows");
    }

    /// A stand-in head kernel over host memory: F32 logit `j` of a row is a function of that
    /// row's own BF16 inputs, so a span written to the wrong rows or read from the wrong inputs shows.
    fn host_head(hidden: usize, vocab: usize, head_rows: usize, launches: &mut Vec<usize>)
        -> impl FnMut(*mut std::ffi::c_void, *mut std::ffi::c_void, usize) -> anyhow::Result<()> + '_ {
        move |input, output, n| {
            assert!((1..=head_rows).contains(&n), "a launch never exceeds the head rows");
            launches.push(n);
            // SAFETY: the caller passes `n` rows of `hidden` BF16 inputs and `vocab` F32 outputs.
            let (x, y) = unsafe { (std::slice::from_raw_parts(input.cast::<u16>(), n * hidden),
                std::slice::from_raw_parts_mut(output.cast::<f32>(), n * vocab)) };
            for row in 0..n {
                for j in 0..vocab { y[row * vocab + j] = f32::from(x[row * hidden + j % hidden]) * 1000.0 + j as f32; }
            }
            Ok(())
        }
    }

    #[test]
    fn split_head_spans_write_each_row_in_order_at_its_own_offset() -> anyhow::Result<()> {
        // Target logits (at a logits offset) and DFlash2 drafter blocks run the same span walk:
        // full head-row spans plus a short tail, every output row from its own input row.
        let (hidden, vocab, head_rows) = (8, 24, 4);
        for (rows, offset) in [(2 * head_rows + 3, 3usize), (head_rows, 0), (1, 5), (3 * head_rows, 1)] {
            let input = (0..rows * hidden).map(|i| (i / hidden * 7 + i % hidden + 1) as u16).collect::<Vec<_>>();
            let mut logits = vec![f32::NAN; (offset + rows + 2) * vocab];
            let mut launches = Vec::new();
            super::head_spans_into(input.as_ptr().cast(), logits[offset * vocab..].as_mut_ptr().cast(), rows,
                head_rows, hidden, vocab, host_head(hidden, vocab, head_rows, &mut launches))?;
            let mut expected = vec![head_rows; rows / head_rows];
            if rows % head_rows != 0 { expected.push(rows % head_rows); }
            assert_eq!(launches, expected, "{rows} rows: full spans then the tail");
            for (row, values) in logits.chunks(vocab).enumerate() {
                if row < offset || row >= offset + rows {
                    assert!(values.iter().all(|v| v.is_nan()), "{rows} rows: row {row} outside the target is untouched");
                    continue;
                }
                let source = row - offset;
                for (j, v) in values.iter().enumerate() {
                    assert_eq!(*v, f32::from(input[source * hidden + j % hidden]) * 1000.0 + j as f32,
                        "{rows} rows: logits row {source} logit {j}");
                }
            }
        }
        assert!(super::head_spans_into(std::ptr::null(), std::ptr::null_mut(), 4, 0, 8, 24, |_, _, _| Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn fp8_compact_decode_and_verify_rows_take_one_program() {
        // The decode slot's GEMV stage and the prefill slot's stage round differently (a stand-in
        // for their different reductions). Decode of one row and a verify block of many rows take
        // the decode stage, so the shared row's output is identical; prefill takes its own stage.
        let decode_stage = |x: f32| (x * 3.0).floor();
        let prefill_stage = |x: f32| (x * 3.0).ceil();
        let programs: [&dyn Fn(f32) -> f32; 2] = [&decode_stage, &prefill_stage];
        let run = |decode: bool, rows: &[f32]| rows.iter().map(|&x| super::fp8_phase_program(&programs, decode)(x))
            .collect::<Vec<_>>();
        let row = 0.4_f32;
        let decoded = run(true, &[row]);
        let verified = run(true, &[row, 0.1, 0.7, 0.2, 0.9, 0.3, 0.5, 0.8]);
        assert_eq!(decoded[0].to_bits(), verified[0].to_bits(), "verify reproduces the decode row bitwise");
        assert_ne!(run(false, &[row])[0], decoded[0], "prefill binds the other stage");
        // The row count never changes the route: one row and 4096 rows in each phase agree.
        assert_eq!(run(false, &vec![row; 4096])[4095], run(false, &[row])[0]);
        assert_eq!(run(true, &vec![row; 128])[127], decoded[0]);
    }

    #[test]
    fn fitq_a8_is_prefill_phase_only_and_projections_run_exact_rows() {
        let source = include_str!("engine_compact.rs");
        let linear = source.split("fn compact_linear(").nth(1).unwrap().split("fn compact_gdn(").next().unwrap();
        assert!(linear.contains("let a8 = !w.decode && projection.has_a8();"), "A8 is chosen by the prefill phase");
        assert!(!linear.contains("rows <") && !linear.contains("rows >"), "the route never reads the row count");
        assert!(linear.contains("live_rows_ptr.get().is_null()"), "compact projections refuse live graphs");
        let rank = source.split("fn compact_rank(").nth(1).unwrap().split("fn compact_core(").next().unwrap();
        assert!(rank.contains("fitq_prefill.dense() && weights.codebook.is_fitq()"));
        assert!(rank.contains("prefill.fitq_decode == Policy::Int8 && weights.codebook.is_fitq()")
            && rank.contains("bind_a8_decode(programs, sizing.decode_rows)"), "INT8 decode covers the whole decode slot");
        assert!(rank.contains("admitted.projections[index].chain() == actual.as_ref()"),
            "every chain slot is the admitted extent before it allocates");
        let mul1 = source.split("fn compact_mul1<").nth(1).unwrap().split("fn compact_slot_alloc(").next().unwrap();
        assert!(mul1.contains("ensure!(actual == *owner") && mul1.contains("== admitted.stages[index]"),
            "every MUL1 prefill owner and stage plane is the admitted one before it allocates");
    }

    #[test]
    fn multi_wave_compact_and_fp8_sizing_uses_unit_rows_matching_admission() -> anyhow::Result<()> {
        use cuteafd_ffi::{
            dense_trellis::{validate_package_geometry_bits, TrellisDType},
            draft_projection::ProjectionOutput,
            native_attention::validate_package_geometry,
        };
        use cuteafd_loader_qwen4::{families::qwen4::core_admission::fp8_scratch, families::qwen4::core_admission::CoreCharges, families::qwen4::core_admission::CoreStageLayout, families::qwen4::core_admission::SlotScratch, families::qwen4::core_admission::SplitCore, families::qwen4::Qwen4Config};
        use cuteafd_loader_placement::plan::fitq_prefill::{CorePrecision, Policy};
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::ProjectionScratchLayout};
        use cuteafd_loader_placement::{plan::testing::qwen4_moe_compact_programs, plan::testing::qwen4_moe_fp8_programs};
        use cuteafd_loader_placement::serving_capacity::PrefillShape;
        use std::collections::BTreeMap;

        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let cfg = Qwen4Config::from_moe_hf(&hf)?;

        // Multi-wave Spark prefill: span_rows = 8256, unit_rows = 2752, waves = 3, decode_rows = 64.
        let shape = PrefillShape { unit_rows: 2752, waves: 3 };
        let sizing = super::CompactRowSizing::from_engine(8256, Some(shape), 64);
        assert_eq!(sizing.decode_rows, 64);
        assert_eq!(sizing.prefill_rows, 2752);
        assert_eq!(sizing.body_rows, 2752);
        assert_eq!((sizing.slot_rows(0), sizing.slot_rows(1)), (64, 2752));

        // 1. Dense-trellis compact_rank parity against CoreCharges::from_package at unit_rows = 2752.
        let trellis_proj = |stem: &str, n: usize, k: usize| -> CoreProjection {
            CoreProjection {
                stem: stem.to_owned(),
                bits: 8,
                codebook: Exl3Codebook::FitqF32,
                shape: [n, k],
                stored_outputs: n,
                split: CoreSplit::Whole,
                source_bytes: (n * k) as u64,
            }
        };
        let trellis_core = BTreeMap::from([
            (
                "model.language_model.layers.0.linear_attn.in_proj_qkv".to_owned(),
                trellis_proj("model.language_model.layers.0.linear_attn.in_proj_qkv", 8192, 2048),
            ),
            ("lm_head".to_owned(), trellis_proj("lm_head", cfg.vocab_size, 2048)),
        ]);
        let trellis_manifest = qwen4_moe_compact_programs(&trellis_core);
        let trellis_charges = CoreCharges::from_package(
            &cfg,
            SplitCore::Trellis(&trellis_core),
            &[0],
            1,
            64,
            2752,
            None,
            CorePrecision::EXACT,
            &[188],
            &trellis_manifest,
        )?;
        let book = Exl3Codebook::FitqF32.native_name(8);
        assert!(validate_package_geometry_bits(
            &trellis_manifest, 2048, 8192, 1, 8, book, sizing.body_rows, TrellisDType::Bf16
        ).is_ok());
        let span_err = format!(
            "{:#}",
            validate_package_geometry_bits(
                &trellis_manifest, 2048, 8192, 1, 8, book, 8256, TrellisDType::Bf16
            ).unwrap_err()
        );
        assert!(span_err.contains("row-policy live rows"), "span rows (8256) must be rejected: {span_err}");
        for index in 0..2 {
            let rows = sizing.slot_rows(index);
            assert_eq!(CoreStageLayout::new(&cfg, rows)?, trellis_charges.ranks[0].stages[index]);
            assert_eq!(
                SlotScratch::Chain(ProjectionScratchLayout::for_exact_core(2048, 8192, rows, false, book, 8)?),
                trellis_charges.ranks[0].projections[index],
            );
        }
        assert!(CoreStageLayout::new(&cfg, 8256).is_err(), "span rows (8256) exceed the 4096-row compact stage ceiling");

        // 2. Native block-FP8 fp8_rank parity against CoreCharges::from_package at unit_rows = 2752.
        let fp8_core = BTreeMap::from([
            ("model.language_model.layers.0.linear_attn.in_proj_qkv".to_owned(), [8192, 2048]),
            ("lm_head".to_owned(), [cfg.vocab_size, 2048]),
        ]);
        let fp8_manifest = qwen4_moe_fp8_programs(&fp8_core, false);
        let fp8_charges = CoreCharges::from_package(
            &cfg,
            SplitCore::Fp8(&fp8_core),
            &[0],
            1,
            64,
            2752,
            None,
            CorePrecision::EXACT,
            &[188],
            &fp8_manifest,
        )?;
        assert!(validate_package_geometry(&fp8_manifest, 2048, 8192, sizing.prefill_rows, ProjectionOutput::Bf16).is_ok());
        assert!(validate_package_geometry(&fp8_manifest, 2048, 8192, 8256, ProjectionOutput::Bf16).is_err());
        for index in 0..2 {
            let rows = sizing.slot_rows(index);
            assert_eq!(CoreStageLayout::new(&cfg, rows)?, fp8_charges.ranks[0].stages[index]);
            assert_eq!(SlotScratch::Chain(fp8_scratch(rows)), fp8_charges.ranks[0].projections[index]);
        }

        // Narrow unit prefill where unit_rows < decode_rows: body_rows still honors max(unit_rows, decode_rows),
        // while the prefill slot keeps unit_rows to match CoreCharges::from_package.
        let narrow = super::CompactRowSizing::from_engine(64, Some(PrefillShape { unit_rows: 32, waves: 2 }), 64);
        assert_eq!((narrow.decode_rows, narrow.prefill_rows, narrow.body_rows), (64, 32, 64));
        assert_eq!((narrow.slot_rows(0), narrow.slot_rows(1)), (64, 32));

        // Monolithic / no prefill_shape fallback uses prefill_rows directly.
        let mono = super::CompactRowSizing::from_engine(4096, None, 64);
        assert_eq!((mono.decode_rows, mono.prefill_rows, mono.body_rows), (64, 4096, 4096));
        assert_eq!((mono.slot_rows(0), mono.slot_rows(1)), (64, 4096));
        Ok(())
    }

    #[test]
    fn compact_and_fp8_ranks_bind_prefill_unit_rows_never_span_rows() {
        let source = include_str!("engine_compact.rs");
        let prod = source.split("#[cfg(test)]").next().unwrap();
        let compact_rank = prod.split("fn compact_rank(").nth(1).unwrap().split("fn fp8_rank(").next().unwrap();
        let fp8_rank = prod.split("fn fp8_rank(").nth(1).unwrap().split("fn compact_slot_alloc(").next().unwrap();
        for (name, body) in [("compact_rank", compact_rank), ("fp8_rank", fp8_rank)] {
            assert!(!body.contains("self.prefill_rows"),
                "{name} must size against prefill_unit_rows(), never multi-wave span self.prefill_rows");
            assert!(body.contains("let sizing = self.compact_row_sizing();"),
                "{name} must derive row extents from compact_row_sizing()");
            assert!(body.contains("let rows = sizing.slot_rows(index);"),
                "{name} must size slots via sizing.slot_rows(index)");
        }
        assert!(compact_rank.contains("sizing.body_rows"),
            "compact_rank must bind dense trellis projections at sizing.body_rows");
        assert!(fp8_rank.contains("bind_fp8(programs, &shapes, sizing,") &&
            prod.contains("Fp8Projections::load_base_only(programs, shapes, sizing.prefill_rows,"),
            "fp8_rank must bind native FP8 prefill projections at sizing.prefill_rows");
    }
}
