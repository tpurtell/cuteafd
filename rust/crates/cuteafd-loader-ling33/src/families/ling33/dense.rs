//! The dense weights of one card, and what running its encoded and BF16 matrices takes.
//!
//! Both the memory planner and the engine call [`DenseCore::resolve`], so every weight region
//! priced by placement is the exact region T7 fills and T8a binds:
//! - `<stem>.trellis`, `.suh`, `.svh` (`DenseProjectionStaging::arena_regions()`)
//! - `<attention>.conv_w`: FP32 `[3 * W, 4]` (`q/k/v_conv1d` joined and widened from BF16, `W = 8192 / gpus`)
//! - `<attention>.indexer.w_ikw`: BF16 `[288, 4096]` (`wk[128] | weights_proj[32] | wk_gate[128]`)
//! - `<attention>.w_kc_t`: BF16 `[64, 512, 128]` (load-transposed `w_kc`)
//! - `<attention>.w_vc_t`: BF16 `[64, 128, 512]` (load-transposed `w_vc`)
//! - `inv_freq`: FP32 `[32]` once per card (M-RoPE theta `20_000_000`)
//! - `<matrix>` and `<matrix>_scale_inv`: an FP8 matrix and its block scales, as the vendor's checkpoint or a package
//!   (KDA `f_proj` and `g_proj`) stores them
//! - Decoded BF16 matrices (`word_embeddings`, `lm_head` without `rot_out`, `kv_a_proj_with_mqa`):
//!   `2 * rows * cols` on device, plus peak [`Bf16Rows::host_bytes`] tracked in `decoded_host_bytes`.
use super::{
    cache::{mla_owner, MlaOwners},
    catalog::{self, core_split, scale_name, Catalog, Format, Operand, Role, Stored, Tensor, FP8_BLOCK},
    programs::Twins,
    step::StepShape,
    Ling33Attention,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::dense_trellis::{
    package_a8_stack, package_a8_stack_live, validate_fitq_abi, validate_package_a8,
    validate_package_a8_decode_live_striped, validate_package_a8_decode_striped,
    validate_package_geometry_bits, A8StackKey, TrellisDType, FITQ_A8_DECODE_MAX_ROWS,
};
use cuteafd_ffi::program_index::ProgramIndex;
use cuteafd_ffi::draft_projection::{validate_package_geometry as validate_bf16_geometry, ProjectionOutput};
use cuteafd_ffi::native_attention::{
    validate_decode_package_geometry as validate_fp8_decode,
    validate_static_prefill_package_geometry as validate_fp8_prefill,
};
use cuteafd_ffi::fitq2_plain8::{
    program_name as plain8_rot64_program_name, validate_manifest_entry as validate_plain8_rot64,
    Fitq2Plain8Phase, Fitq2Plain8Rot64Spec,
};
use cuteafd_ffi::live_program_name;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::formats::fitq2::{
    dense_codes_hint, exact_batch_peak_transient_bytes, plain8_rot64_peak_transient_bytes,
    DenseProgramKey, DenseProjectionStaging, ExactTensorStaging, Plain8Rot64Staging,
    EXACT_STREAM_CHUNK_BYTES,
};
use cuteafd_loader_placement::formats::trellis_core::{CoreSplit, ProjectionScratchLayout};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::plan::{
    fitq_decode::NoInt8,
    fitq_prefill::{self, Policy},
};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use serde_json::Value;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

/// Arena region suffixes for T2's load-time packed/transposed operands (filled by T7, bound by T8a).
pub const CONV_W: &str = "conv_w";
pub const INDEX_W_IKW: &str = "w_ikw";
pub const W_KC_T: &str = "w_kc_t";
pub const W_VC_T: &str = "w_vc_t";
pub const INV_FREQ: &str = "inv_freq";

/// What the encoded dense matrices run in, prefill and decode. The LM head always runs in 16 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DensePrecision {
    pub prefill: Policy,
    pub decode: Policy,
}

/// Resolved FITQ 2.0 dense programs, shared scratch, and 2-way INT8 decode stacks
/// for one card's [`DenseProjectionStaging`] list (usable directly without a full [`Catalog`]).
#[derive(Debug, Clone)]
pub struct StagedDensePrograms {
    /// Shared scratch for all encoded dense matrices of the layers.
    pub scratch: Option<ProjectionScratchLayout>,
    /// Scratch for an encoded `Kind::Linear` LM head (`None` when absent or decoded BF16).
    pub head_scratch: Option<ProjectionScratchLayout>,
    /// INT8 decode of Q+K or gate+up, keyed by the first matrix's stem.
    pub stacks: BTreeMap<String, A8StackKey>,
    /// Pairs whose stack program was absent in this build and fell back
    /// to individual INT8 decode programs (surfaced in `PlanReport::notes` and startup logs; never silent).
    pub unstacked_pairs: Vec<String>,
    /// Joined output buffer bytes for the widest INT8 decode stack on this card.
    pub joined_bytes: usize,
    /// Every dense FITQ program bound for these staged matrices.
    pub programs: BTreeSet<String>,
}

#[derive(Debug, Clone)]
pub struct DenseCard {
    /// Everything the card holds except routed experts and the vision tower.
    pub arena: WeightArenaLayout,
    /// FP8 matrices, cut to this card.
    pub fp8: Vec<Fp8Matrix>,
    /// Bytes of the scratch that the FP8 programs share, 0 without FP8 matrices.
    pub fp8_scratch: usize,
    /// Encoded dense matrices staged on this card (`plan_dense_staging`).
    pub staging: Vec<DenseProjectionStaging>,
    /// Native `#1405` `plain8` (`rot_in=128, rot_out=64`) dense matrices (`kv_a_proj_with_mqa`) staged packed on this card.
    pub plain8_rot64: Vec<Plain8Rot64Staging>,
    /// Shared scratch bytes for native `#1405` `plain8` `rot_out=64` decode/prefill programs (`0` when absent).
    pub plain8_rot64_scratch: usize,
    /// Shared scratch for all encoded dense matrices of the layers.
    pub scratch: Option<ProjectionScratchLayout>,
    /// Scratch for an encoded `Kind::Linear` LM head (card 0 only; `None` when head is BF16/decoded).
    pub head_scratch: Option<ProjectionScratchLayout>,
    /// INT8 decode of Q+K or gate+up, keyed by the first matrix's stem.
    pub stacks: BTreeMap<String, A8StackKey>,
    /// Pairs whose stack program was absent in this build and fell back
    /// to individual INT8 decode programs (surfaced in `PlanReport::notes` and startup logs; never silent).
    pub unstacked_pairs: Vec<String>,
    /// Joined output buffer bytes for the widest INT8 decode stack on this card.
    pub joined_bytes: usize,
    /// Peak host staging bytes for [`Bf16Rows`] decoding across this card's decoded matrices.
    pub decoded_host_bytes: usize,
    /// Exact mounted host bytes for this card's `Stored::Exact` tensors (`exact_batch_peak_transient_bytes`
    /// plus T7's BF16->FP32 widen / transpose conversion buffer, up to 4 MiB).
    pub exact_mount_host_bytes: u64,
}

/// An FP8 matrix as one card holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp8Matrix {
    /// Its tensor, which is also its arena region. The scales are in [`scale_name`].
    pub name: String,
    /// Rows and columns as stored.
    pub global: [usize; 2],
    /// Rows and columns that the card holds, whole scale blocks unless they end the matrix.
    pub rows: std::ops::Range<usize>,
    pub columns: std::ops::Range<usize>,
}

impl Fp8Matrix {
    fn new(name: &str, shape: &[usize], split: CoreSplit, gpu: usize, gpus: usize) -> Result<Self> {
        let &[n, k] = shape else { bail!("{name}: an FP8 matrix has two sides, not {shape:?}") };
        let part = |side: usize| {
            let part = side / gpus;
            ensure!(
                side % gpus == 0 && (gpus == 1 || part % FP8_BLOCK == 0),
                "{name}: {gpus} cards cannot share {side} rows or columns in whole blocks of {FP8_BLOCK}"
            );
            Ok(gpu * part..(gpu + 1) * part)
        };
        let (rows, columns) = match split {
            _ if gpus == 1 => (0..n, 0..k),
            CoreSplit::Whole => (0..n, 0..k),
            CoreSplit::Output => (part(n)?, 0..k),
            CoreSplit::Input => (0..n, part(k)?),
        };
        Ok(Self { name: name.into(), global: [n, k], rows, columns })
    }

    /// `[N, K]` of the program that runs it.
    pub fn shape(&self) -> [usize; 2] {
        [self.rows.len(), self.columns.len()]
    }

    /// `[rows, columns]` of scales.
    pub fn scales(&self) -> [usize; 2] {
        self.shape().map(|side| side.div_ceil(FP8_BLOCK))
    }

    /// Each card's part of a product stays in FP32 until the cards have added them up.
    pub fn output(&self) -> ProjectionOutput {
        if self.columns.len() == self.global[1] {
            ProjectionOutput::Bf16
        } else {
            ProjectionOutput::F32
        }
    }

    /// The matrix and its scales as reads of whole stored rows: the tensor, its type and shape, the rows, and whether the
    /// card holds all columns of them.
    pub fn reads(&self) -> [(String, DType, [usize; 2], std::ops::Range<usize>, bool); 2] {
        let whole = self.columns.len() == self.global[1];
        let scales = self.global.map(|side| side.div_ceil(FP8_BLOCK));
        let blocks = self.rows.start / FP8_BLOCK..self.rows.end.div_ceil(FP8_BLOCK);
        [
            (self.name.clone(), DType::F8E4M3, self.global, self.rows.clone(), whole),
            (scale_name(&self.name), DType::F32, scales, blocks, whole),
        ]
    }

    fn regions(&self) -> [(String, usize); 2] {
        let ([n, k], [rows, columns]) = (self.shape(), self.scales());
        [(self.name.clone(), n * k), (scale_name(&self.name), rows * columns * 4)]
    }

    /// Every program that runs it, and their scratch. One prefill program covers every unit, and decode runs its own so
    /// that a row gets the same result in every step.
    fn programs(&self, programs: &Value, shape: &StepShape, twins: Twins) -> Result<(Vec<String>, usize)> {
        let ([n, k], output) = (self.shape(), self.output());
        let (prefill, wide) = validate_fp8_prefill(programs, k, n, shape.most_rows(), output)?;
        let (decode, narrow) = validate_fp8_decode(programs, k, n, shape.decode_rows, output)?;
        Ok((vec![prefill, twins.live_twin(programs, &decode)?, decode], wide.max(narrow)))
    }
}

#[derive(Debug, Clone)]
pub struct DenseCore {
    pub cards: Vec<DenseCard>,
    /// Every dense FITQ and BF16 GEMM program bound across all cards.
    pub programs: BTreeSet<String>,
}

fn is_head(stem: &str) -> bool {
    Some(stem) == catalog::HEAD.strip_suffix(".weight")
}

/// Whether `gpu` of `gpus` owns `role` under Ling-3.3's layout (TP2 splits KDA heads & FFNs,
/// has each whole Sparse MLA layer on the card that `owners` names, and keeps `word_embeddings`, `model.norm`, and `lm_head` on GPU 0).
fn card_owns_role(catalog: &Catalog, role: Role, gpu: usize, gpus: usize, owners: MlaOwners) -> bool {
    match role {
        Role::Embedding | Role::FinalNorm | Role::Head => gpu == 0,
        Role::Layer { layer, operand } => match catalog.cfg.attention[layer] {
            Ling33Attention::SparseMla if is_mla_attention_operand(operand) => {
                mla_owner(&catalog.cfg, layer, gpus, owners) == Some(gpu)
            }
            _ => true,
        },
        Role::Expert { .. } | Role::Vision => false,
    }
}

const fn is_mla_attention_operand(op: Operand) -> bool {
    matches!(
        op,
        Operand::QA
            | Operand::QANorm
            | Operand::QB
            | Operand::KvA
            | Operand::KvANorm
            | Operand::O
            | Operand::WKc
            | Operand::WVc
            | Operand::HeadGate
            | Operand::IndexQ
            | Operand::IndexK
            | Operand::IndexKGate
            | Operand::IndexApe
            | Operand::IndexKNorm
            | Operand::IndexKNormBias
            | Operand::IndexWeights
    )
}

/// Local shape held by `gpu` of `gpus` for an exact or decoded tensor, or `None` if `gpu` does not own it.
fn exact_share(catalog: &Catalog, name: &str, tensor: &Tensor, gpu: usize, gpus: usize, owners: MlaOwners) -> Result<Option<Vec<usize>>> {
    if !card_owns_role(catalog, tensor.role, gpu, gpus, owners) {
        return Ok(None);
    }
    let mut shape = tensor.shape.clone();
    if gpus == 1 {
        return Ok(Some(shape));
    }
    match share(catalog, name, tensor)? {
        CoreSplit::Whole => Ok(Some(shape)),
        CoreSplit::Output => {
            ensure!(!shape.is_empty() && shape[0] % gpus == 0, "{name}: {gpus} cards cannot output-split {shape:?}");
            shape[0] /= gpus;
            Ok(Some(shape))
        }
        CoreSplit::Input => {
            ensure!(shape.len() == 2 && shape[1] % gpus == 0, "{name}: {gpus} cards cannot input-split {shape:?}");
            shape[1] /= gpus;
            Ok(Some(shape))
        }
    }
}

/// How two cards share a dense tensor, whatever it is stored in.
fn share(catalog: &Catalog, name: &str, tensor: &Tensor) -> Result<CoreSplit> {
    Ok(match tensor.role {
        Role::Embedding | Role::FinalNorm | Role::Head => CoreSplit::Whole,
        Role::Layer { layer, operand } => match (catalog.cfg.attention[layer], operand) {
            // KDA head-split along the leading output axis on TP2 (32 heads / 4096 channels per card).
            (
                Ling33Attention::Kda,
                Operand::Q
                | Operand::K
                | Operand::V
                | Operand::F
                | Operand::G
                | Operand::B
                | Operand::QConv
                | Operand::KConv
                | Operand::VConv
                | Operand::ALog
                | Operand::DtBias,
            ) => CoreSplit::Output,
            (Ling33Attention::Kda, Operand::O) => CoreSplit::Input,
            // Dense / shared FFN TP2 split.
            (_, Operand::Gate | Operand::Up) => CoreSplit::Output,
            (_, Operand::Down) => CoreSplit::Input,
            // Whole MLA owner, replicated norms (`input_layernorm`, `post_attention_layernorm`, `o_norm`), and router.
            _ => CoreSplit::Whole,
        },
        Role::Expert { .. } | Role::Vision => bail!("{name} is not a dense weight"),
    })
}

/// Every non-expert, non-vision tensor of the catalog.
fn dense_tensors(catalog: &Catalog) -> impl Iterator<Item = (&String, &Tensor)> {
    catalog
        .tensors
        .iter()
        .filter(|(_, tensor)| !matches!(tensor.role, Role::Expert { .. } | Role::Vision))
}

#[derive(Debug, Clone)]
enum LayerResolveErr {
    NoInt8(String),
    Fatal(String),
}

/// Validate FITQ programs for one dense matrix shape (honoring `FITQ_A8_DECODE_MAX_ROWS = 64`:
/// `65..=128` rows run as two 64-row striped INT8 decode launches; NEVER requires `m128` INT8 decode).
fn layer_programs(
    programs: &ProgramIndex<'_>,
    key: DenseProgramKey,
    shape: &StepShape,
    precision: DensePrecision,
    twins: Twins,
) -> std::result::Result<(ProjectionScratchLayout, Vec<String>), LayerResolveErr> {
    let fatal = |err: anyhow::Error| LayerResolveErr::Fatal(format!("{err:#}"));
    let (k, n, side, width, book) = key;
    let rows = shape.most_rows();
    let mut names = validate_package_geometry_bits(programs, k, n, side, width, book, rows, TrellisDType::Bf16)
        .map_err(|e| fatal(e.into()))?;
    let fused = names.len() == 4;
    let prefill = precision
        .prefill
        .dense()
        .then(|| {
            validate_package_a8(programs, k, n, side, width, book, rows)
                .map_err(|e| fatal(e.into()))?
                .ok_or_else(|| {
                    LayerResolveErr::Fatal(format!(
                        "no INT8 prefill program; {}=core:exact prefills the dense core in 16 bits",
                        fitq_prefill::KEY
                    ))
                })
        })
        .transpose()?;
    let decode = precision
        .decode
        .dense()
        .then(|| {
            validate_package_a8_decode_striped(programs, k, n, side, width, book, shape.decode_rows)
                .map_err(|e| fatal(e.into()))?
                .ok_or_else(|| {
                    LayerResolveErr::NoInt8(format!(
                        "this build has no INT8 dense decode program for {book} K{k} N{n} s{side}"
                    ))
                })
        })
        .transpose()?;
    let layout = match (&prefill, &decode) {
        (Some(prefill), Some(decode)) => ProjectionScratchLayout::for_a8_prefill_a8_decode(
            k,
            n,
            shape.decode_rows,
            rows,
            fused,
            book,
            width,
            prefill.scratch,
            decode.scratch,
        )
        .map_err(fatal)?,
        (Some(prefill), None) => ProjectionScratchLayout::for_a8_prefill_exact_decode(
            k,
            n,
            shape.decode_rows,
            rows,
            fused,
            book,
            width,
            prefill.scratch,
        )
        .map_err(fatal)?,
        (None, decode) => {
            let exact = ProjectionScratchLayout::for_exact_core(k, n, rows, fused, book, width).map_err(fatal)?;
            match decode {
                Some(decode) => exact.with_a8_decode(decode.scratch).map_err(fatal)?,
                None => exact,
            }
        }
    };
    if let Some(decode) = &decode {
        names.push(twins.live_twin(programs, &names[2]).map_err(|e| LayerResolveErr::NoInt8(format!("{e:#}")))?);
        let live_names = match twins {
            Twins::Listed => validate_package_a8_decode_live_striped(
                programs,
                k,
                n,
                side,
                width,
                book,
                shape.decode_rows,
            )
            .map_err(|e| fatal(e.into()))?
            .ok_or_else(|| {
                LayerResolveErr::NoInt8(format!(
                    "this build has no live INT8 dense decode program for {book} K{k} N{n} s{side}"
                ))
            })?
            .programs,
            Twins::Planned => decode.programs.iter().map(|n| live_program_name(n)).collect(),
        };
        names.extend(live_names);
    }
    for bundle in prefill.into_iter().chain(decode) {
        names.extend(bundle.programs);
    }
    Ok((layout, names))
}

/// Each pair reads one input with the first matrix's signs. BF16 members are absent from staging.
const PAIRS: [(&str, &str); 2] = [("q_proj", "k_proj"), ("gate_proj", "up_proj")];

fn stacks(staging: &[DenseProjectionStaging]) -> Result<BTreeMap<A8StackKey, Vec<&str>>> {
    let by_stem: BTreeMap<&str, &DenseProjectionStaging> =
        staging.iter().map(|s| (s.stem.as_str(), s)).collect();
    let mut out = BTreeMap::<_, Vec<_>>::new();
    for (&stem, first) in &by_stem {
        let Some((prefix, name)) = stem.rsplit_once('.') else { continue };
        for (left, right) in PAIRS {
            if name != left { continue; }
            let Some(second) = by_stem.get(format!("{prefix}.{right}").as_str()) else { continue };
            if first.side != TrellisSide::Output || second.side != TrellisSide::Output
                || first.local_shape != second.local_shape || first.input_range != second.input_range
                || first.marker != second.marker || first.sign_in_record != second.sign_in_record
            {
                continue;
            }
            let (k, n, _, width, book) = first.program_key();
            let stack = A8StackKey::new(k, vec![n, n], width, book)
                .with_context(|| format!("{stem}: invalid {left}+{right} stack"))?;
            out.entry(stack).or_default().push(stem);
        }
    }
    Ok(out)
}

struct CardStagingResolved {
    scratch: Option<ProjectionScratchLayout>,
    head_scratch: Option<ProjectionScratchLayout>,
    stacks: BTreeMap<String, A8StackKey>,
    unstacked_pairs: Vec<String>,
    joined_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn resolve_card_staging_into(
    gpu: usize,
    staging: &[DenseProjectionStaging],
    programs: &ProgramIndex<'_>,
    shape: &StepShape,
    precision: DensePrecision,
    twins: Twins,
    found: &mut BTreeMap<DenseProgramKey, std::result::Result<ProjectionScratchLayout, LayerResolveErr>>,
    bound: &mut BTreeSet<String>,
    refused_fatal: &mut BTreeMap<String, String>,
    refused_no_int8: &mut BTreeMap<String, String>,
) -> Result<CardStagingResolved> {
    let (mut scratch, mut head_scratch) = (None::<ProjectionScratchLayout>, None);
    for matrix in staging {
        let key = matrix.program_key();
        if is_head(&matrix.stem) {
            let rows = shape.logit_rows();
            match validate_package_geometry_bits(
                programs,
                key.0,
                key.1,
                key.2,
                key.3,
                key.4,
                rows,
                TrellisDType::F32,
            ) {
                Ok(names) => {
                    head_scratch = Some(ProjectionScratchLayout::for_exact_core(
                        key.0,
                        key.1,
                        rows,
                        names.len() == 4,
                        key.4,
                        key.3,
                    )?);
                    bound.extend(names);
                }
                Err(error) => {
                    refused_fatal.insert(
                        matrix.record_name.clone(),
                        format!("({} K{} N{}): {:#}", key.4, key.0, key.1, anyhow::Error::from(error)),
                    );
                }
            }
            continue;
        }
        let layout = match found.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(match layer_programs(programs, key, shape, precision, twins) {
                Ok((layout, names)) => {
                    bound.extend(names);
                    Ok(layout)
                }
                Err(err) => Err(err),
            }),
        };
        match (&mut scratch, layout) {
            (_, Err(LayerResolveErr::Fatal(error))) => {
                refused_fatal.insert(
                    matrix.record_name.clone(),
                    format!("({} K{} N{}): {error}", key.4, key.0, key.1),
                );
            }
            (_, Err(LayerResolveErr::NoInt8(error))) => {
                refused_no_int8.insert(
                    matrix.record_name.clone(),
                    format!("({} K{} N{}): {error}", key.4, key.0, key.1),
                );
            }
            (Some(scratch), Ok(layout)) => scratch.merge(layout)?,
            (scratch @ None, Ok(layout)) => *scratch = Some(layout.clone()),
        }
    }

    let (mut stacked, mut unstacked_pairs, mut joined_bytes) = (BTreeMap::new(), Vec::new(), 0usize);
    if let Some(scratch) = scratch.as_mut().filter(|_| precision.decode.dense()) {
        let decode_rows = shape.decode_rows.min(FITQ_A8_DECODE_MAX_ROWS);
        for (stack, stems) in stacks(staging)? {
            let bundle = package_a8_stack(programs, &stack, decode_rows)?;
            let named = bundle
                .as_ref()
                .map(|b| b.programs.each_ref().map(|n| live_program_name(n)));
            let live = match twins {
                Twins::Listed => package_a8_stack_live(programs, &stack, decode_rows)?
                    .map(|live| live.programs),
                Twins::Planned => named,
            };
            if let (Some(bundle), Some(live)) = (bundle, live) {
                scratch.cover_a8_decode_stack(decode_rows, stack.output(), bundle.scratch)?;
                joined_bytes = joined_bytes.max(shape.decode_rows * stack.output() * 2);
                bound.extend(bundle.programs.into_iter().chain(live));
                stacked.extend(stems.into_iter().map(|stem| (stem.to_owned(), stack.clone())));
            } else {
                let pairs = PAIRS.iter().filter_map(|(left, right)| {
                    let count = stems.iter().filter(|stem| stem.ends_with(left)).count();
                    (count > 0).then(|| format!("{count} {left}+{right}"))
                }).collect::<Vec<_>>().join(", ");
                let note = format!(
                    "card {gpu}: {} K{} N{:?} ({pairs} pair(s)) fell back to individual INT8 decode programs",
                    stack.codebook(),
                    stack.input(),
                    stack.widths()
                );
                cuteafd_loader_plan::plan::fitq2::log_dense_stack_fallback(
                    crate::plan::ID,
                    gpu,
                    &note,
                );
                unstacked_pairs.push(note);
            }
        }
    }

    Ok(CardStagingResolved {
        scratch,
        head_scratch,
        stacks: stacked,
        unstacked_pairs,
        joined_bytes,
    })
}

fn check_dense_refusals(
    programs: &Value,
    markers: impl IntoIterator<Item = usize>,
    refused_fatal: &BTreeMap<String, String>,
    refused_no_int8: &BTreeMap<String, String>,
) -> Result<()> {
    if let Some((tensor, reason)) = refused_fatal.first_key_value() {
        let more = if refused_fatal.len() > 1 {
            format!(", and {} more tensors", refused_fatal.len() - 1)
        } else {
            String::new()
        };
        let hint = dense_codes_hint(&programs["families"]["dense_trellis_k6"], markers)
            .map_or(String::new(), |hint| format!(". {hint}"));
        return Err(anyhow!(
            "the installed programs cannot run Ling-3.3-flash's dense weights: {tensor} {reason}{more}{hint}"
        ));
    }
    if let Some((tensor, reason)) = refused_no_int8.first_key_value() {
        let more = if refused_no_int8.len() > 1 {
            format!(", and {} more tensors", refused_no_int8.len() - 1)
        } else {
            String::new()
        };
        return Err(NoInt8(format!("Ling-3.3-flash dense matrix {tensor} {reason}{more}")).into());
    }
    Ok(())
}

impl DenseCard {
    /// Bytes per value of the halves that two cards exchange: FP32 if an FP8 matrix is split by its inputs, BF16 otherwise.
    pub fn half_bytes(&self) -> usize {
        if self.fp8.iter().any(|matrix| matrix.output() == ProjectionOutput::F32) { 4 } else { 2 }
    }

    /// Resolve FITQ 2.0 encoded dense scratch, 2-way INT8 decode stacks, and bound
    /// program names directly from one card's staging list (without requiring a full [`Catalog`]).
    pub fn resolve_staging(
        staging: &[DenseProjectionStaging],
        programs: &Value,
        shape: &StepShape,
        precision: DensePrecision,
        twins: Twins,
    ) -> Result<StagedDensePrograms> {
        let programs = &ProgramIndex::new(programs);
        validate_fitq_abi(programs).context("the installed programs run no FITQ 2.0 dense matrix")?;
        let mut found = BTreeMap::new();
        let mut bound = BTreeSet::new();
        let mut refused_fatal = BTreeMap::new();
        let mut refused_no_int8 = BTreeMap::new();
        let resolved = resolve_card_staging_into(
            shape.gpu,
            staging,
            programs,
            shape,
            precision,
            twins,
            &mut found,
            &mut bound,
            &mut refused_fatal,
            &mut refused_no_int8,
        )?;
        check_dense_refusals(
            programs,
            staging.iter().map(|m| m.marker as usize),
            &refused_fatal,
            &refused_no_int8,
        )?;
        Ok(StagedDensePrograms {
            scratch: resolved.scratch,
            head_scratch: resolved.head_scratch,
            stacks: resolved.stacks,
            unstacked_pairs: resolved.unstacked_pairs,
            joined_bytes: resolved.joined_bytes,
            programs: bound,
        })
    }
}

impl DenseCore {
    pub fn resolve(
        catalog: &Catalog,
        view: &CheckpointView,
        programs: &Value,
        shape: &StepShape,
        precision: DensePrecision,
    ) -> Result<Self> {
        Self::resolve_with(catalog, view, programs, shape, precision, Twins::Listed)
    }

    pub fn resolve_with(
        catalog: &Catalog,
        view: &CheckpointView,
        programs: &Value,
        shape: &StepShape,
        precision: DensePrecision,
        twins: Twins,
    ) -> Result<Self> {
        let gpus = shape.gpus;
        let programs = &ProgramIndex::new(programs);
        if catalog.format == Format::Fitq2 {
            validate_fitq_abi(programs).context("the installed programs run no FITQ 2.0 dense matrix")?;
        }
        let mut out = Self { cards: Vec::new(), programs: BTreeSet::new() };
        let mut found = BTreeMap::<DenseProgramKey, std::result::Result<ProjectionScratchLayout, LayerResolveErr>>::new();
        let mut refused_fatal = BTreeMap::<String, String>::new();
        let mut refused_no_int8 = BTreeMap::<String, String>::new();

        for gpu in 0..gpus {
            let mut staging = match catalog.format {
                Format::Fitq2 => catalog.dense_staging(view, gpu, gpus, AttentionPlacement::Layers)?,
                Format::Fp8 => Vec::new(),
            };
            // Keep only matrices owned by `gpu` (card 0 owns `lm_head`; MLA layers live only on their owner card).
            staging.retain(|matrix| {
                let role = catalog.get(&matrix.record_name).map(|t| t.role).ok();
                role.is_some_and(|r| card_owns_role(catalog, r, gpu, gpus, shape.owners))
            });

            let CardStagingResolved {
                scratch,
                head_scratch,
                stacks: stacked,
                unstacked_pairs,
                joined_bytes,
            } = resolve_card_staging_into(
                gpu,
                &staging,
                programs,
                shape,
                precision,
                twins,
                &mut found,
                &mut out.programs,
                &mut refused_fatal,
                &mut refused_no_int8,
            )?;

            let plain8_rot64 = catalog.plain8_rot64_staging(view, |name| {
                catalog
                    .get(name)
                    .map(|t| t.role)
                    .ok()
                    .is_some_and(|r| card_owns_role(catalog, r, gpu, gpus, shape.owners))
            })?;
            let mut plain8_rot64_scratch = 0usize;
            let prefill_plain8_precision = if precision.prefill.dense() { "a8" } else { "a16" };
            let mut plain8_shapes = BTreeSet::<(usize, usize)>::new();
            for matrix in &plain8_rot64 {
                let [n, k] = matrix.shape;
                if !plain8_shapes.insert((k, n)) {
                    continue;
                }
                let decode_spec = Fitq2Plain8Rot64Spec {
                    k,
                    n,
                    phase: Fitq2Plain8Phase::Decode,
                    precision: "a16",
                    output_dtype: "bf16",
                    prerotated: false,
                    live_rows: false,
                    min_rows: shape.decode_rows,
                };
                let decode_live_spec = Fitq2Plain8Rot64Spec { live_rows: true, ..decode_spec };
                let prefill_spec = Fitq2Plain8Rot64Spec {
                    k,
                    n,
                    phase: Fitq2Plain8Phase::Prefill,
                    precision: prefill_plain8_precision,
                    output_dtype: "bf16",
                    prerotated: false,
                    live_rows: false,
                    min_rows: shape.most_rows(),
                };
                match (
                    validate_plain8_rot64(programs, decode_spec),
                    validate_plain8_rot64(programs, prefill_spec),
                ) {
                    (Ok((dec_name, _, dec_scratch)), Ok((pre_name, _, pre_scratch))) => {
                        let live_res = match twins {
                            Twins::Listed => validate_plain8_rot64(programs, decode_live_spec)
                                .map(|(name, _, scratch)| (name, scratch)),
                            Twins::Planned => Ok((plain8_rot64_program_name(decode_live_spec), dec_scratch)),
                        };
                        match live_res {
                            Ok((live_name, live_scratch)) => {
                                out.programs.insert(dec_name);
                                out.programs.insert(live_name);
                                out.programs.insert(pre_name);
                                plain8_rot64_scratch = plain8_rot64_scratch
                                    .max(dec_scratch)
                                    .max(live_scratch)
                                    .max(pre_scratch);
                            }
                            Err(error) => {
                                refused_fatal.insert(
                                    matrix.record_name.clone(),
                                    format!("(plain8_rot64 live K{k} N{n}): {error:#}"),
                                );
                            }
                        }
                    }
                    (Err(error), _) | (_, Err(error)) => {
                        refused_fatal.insert(
                            matrix.record_name.clone(),
                            format!("(plain8_rot64 K{k} N{n}): {error:#}"),
                        );
                    }
                }
            }

            let mut regions: Vec<(String, usize)> = staging
                .iter()
                .flat_map(DenseProjectionStaging::arena_regions)
                .chain(plain8_rot64.iter().flat_map(Plain8Rot64Staging::arena_regions))
                .collect();
            let mut decoded_names = Vec::new();
            let mut exact_staging = Vec::new();
            let mut convert_scratch = 0usize;
            let (mut fp8, mut fp8_scratch) = (Vec::new(), 0usize);
            let check_bf16 = |bound: &mut BTreeSet<String>, refused: &mut BTreeMap<String, String>, name: &str, [n, k]: [usize; 2]| match validate_bf16_geometry(
                programs,
                k,
                n,
                shape.most_rows(),
            )
            .map_err(anyhow::Error::from)
            .and_then(|program| Ok([twins.live_twin(programs, &program)?, program]))
            {
                Ok(programs) => bound.extend(programs),
                Err(error) => {
                    refused.insert(name.to_owned(), format!("(BF16 K{k} N{n}): {error:#}"));
                }
            };

            for (name, tensor) in dense_tensors(catalog) {
                if tensor.stored == Stored::Fp8 && card_owns_role(catalog, tensor.role, gpu, gpus, shape.owners) {
                    let matrix = Fp8Matrix::new(name, &tensor.shape, share(catalog, name, tensor)?, gpu, gpus)?;
                    match matrix.programs(programs, shape, twins) {
                        Ok((names, scratch)) => {
                            out.programs.extend(names);
                            fp8_scratch = fp8_scratch.max(scratch);
                        }
                        Err(error) => {
                            let [n, k] = matrix.shape();
                            refused_fatal.insert(name.clone(), format!("(FP8 K{k} N{n}): {error:#}"));
                        }
                    }
                    // The rows are read as stored. A card that holds some of the columns picks them out of every read.
                    for (tensor, dtype, global, rows, whole) in matrix.reads() {
                        let row = global[1] * if dtype == DType::F32 { 4 } else { 1 };
                        let mut part = catalog.part(view, &tensor)?;
                        part.byte_offset += (rows.start * row) as u64;
                        part.byte_length = (rows.len() * row) as u64;
                        if !whole {
                            convert_scratch = convert_scratch.max((rows.len() * row).min(EXACT_STREAM_CHUNK_BYTES));
                        }
                        exact_staging.push(ExactTensorStaging {
                            record_name: tensor,
                            layer: -1,
                            role: String::new(),
                            dtype,
                            shape: vec![rows.len(), global[1]],
                            part,
                        });
                    }
                    regions.extend(matrix.regions());
                    fp8.push(matrix);
                }
                let Some(dtype) = tensor.stored.device_dtype() else {
                    continue;
                };
                let Some(share) = exact_share(catalog, name, tensor, gpu, gpus, shape.owners)? else {
                    continue;
                };
                let element = if dtype == DType::F32 { 4 } else { 2 };
                let bytes = share.iter().product::<usize>() * element;
                if tensor.stored.is_decoded() {
                    decoded_names.push(name.as_str());
                } else {
                    // Charge mounted exact-tensor staging lanes + BF16->FP32 widen / transpose buffer
                    // matching T7 `weights::mount_host_bytes` byte-for-byte.
                    let mut part = catalog.part(view, name)?;
                    let row_stride = tensor.shape[1..].iter().product::<usize>() * element;
                    let start_row = if share[0] == tensor.shape[0] { 0 } else { gpu * share[0] };
                    part.byte_offset += (start_row * row_stride) as u64;
                    part.byte_length = bytes as u64;
                    exact_staging.push(ExactTensorStaging {
                        record_name: name.clone(),
                        layer: -1,
                        role: String::new(),
                        dtype: dtype.clone(),
                        shape: share.clone(),
                        part,
                    });
                    let convert_growth = match tensor.role {
                        Role::Layer { operand: Operand::QConv | Operand::KConv | Operand::VConv, .. } => 2,
                        Role::Layer { operand: Operand::WKc | Operand::WVc, .. } => 1,
                        _ => 0,
                    };
                    if convert_growth > 0 {
                        convert_scratch =
                            convert_scratch.max(bytes.min(EXACT_STREAM_CHUNK_BYTES) * convert_growth);
                    }
                }

                match tensor.role {
                    Role::Embedding | Role::FinalNorm | Role::Head => {
                        regions.push((name.clone(), bytes));
                    }
                    // KDA conv1d: q|k|v joined and widened from BF16 to FP32 `[3 * W, 4]` under `<attention>.conv_w`.
                    Role::Layer { operand: Operand::KConv | Operand::VConv, .. } => continue,
                    Role::Layer { layer, operand: Operand::QConv } => {
                        let k_conv = catalog.layer(layer, Operand::KConv)?;
                        let v_conv = catalog.layer(layer, Operand::VConv)?;
                        ensure!(
                            k_conv.shape == tensor.shape && v_conv.shape == tensor.shape,
                            "layer {layer}: KDA q/k/v conv1d shapes disagree"
                        );
                        let channels = share[0]; // 8192 / gpus
                        let kernel = share[2]; // 4
                        let prefix = name
                            .strip_suffix("q_conv1d.weight")
                            .with_context(|| format!("{name} is not a KDA q_conv1d weight"))?;
                        regions.push((format!("{prefix}{CONV_W}"), 3 * channels * kernel * 4));
                    }
                    // Pre-absorbed MLA `w_kc` / `w_vc`: load-transposed once to `<attention>.w_kc_t` / `.w_vc_t`.
                    Role::Layer { operand: Operand::WKc, .. } => {
                        let prefix = name
                            .strip_suffix("w_kc")
                            .with_context(|| format!("{name} is not w_kc"))?;
                        regions.push((format!("{prefix}{W_KC_T}"), bytes));
                    }
                    Role::Layer { operand: Operand::WVc, .. } => {
                        let prefix = name
                            .strip_suffix("w_vc")
                            .with_context(|| format!("{name} is not w_vc"))?;
                        regions.push((format!("{prefix}{W_VC_T}"), bytes));
                    }
                    // CSA indexer `wk[128] | weights_proj[32] | wk_gate[128]` packed into `<indexer>.w_ikw` BF16 `[288, 4096]`.
                    Role::Layer { operand: Operand::IndexWeights | Operand::IndexKGate, .. } => continue,
                    Role::Layer { layer, operand: Operand::IndexK } => {
                        let weights = catalog.layer(layer, Operand::IndexWeights)?;
                        let gate = catalog.layer(layer, Operand::IndexKGate)?;
                        ensure!(
                            weights.shape[1] == share[1] && gate.shape[1] == share[1],
                            "layer {layer}: CSA indexer wk / weights_proj / wk_gate input dims disagree"
                        );
                        let joined = [share[0] + weights.shape[0] + gate.shape[0], share[1]];
                        check_bf16(&mut out.programs, &mut refused_fatal, name, joined);
                        let prefix = name
                            .strip_suffix("wk.weight")
                            .with_context(|| format!("{name} is not indexer wk.weight"))?;
                        regions.push((format!("{prefix}{INDEX_W_IKW}"), joined[0] * joined[1] * 2));
                    }
                    // BF16 linear projections that run through `draft_bf16_k{K}_n{N}`.
                    Role::Layer {
                        operand:
                            Operand::F
                            | Operand::G
                            | Operand::B
                            | Operand::KvA
                            | Operand::HeadGate
                            | Operand::IndexQ,
                        ..
                    } => {
                        check_bf16(&mut out.programs, &mut refused_fatal, name, [share[0], share[1]]);
                        regions.push((name.clone(), bytes));
                    }
                    // Dense core projections left in BF16.
                    Role::Layer { .. }
                        if core_split(
                            name.strip_suffix(".weight").unwrap_or(name),
                            AttentionPlacement::Layers,
                        )
                        .is_some() =>
                    {
                        check_bf16(&mut out.programs, &mut refused_fatal, name, [share[0], share[1]]);
                        regions.push((name.clone(), bytes));
                    }
                    // Norms, router (`mlp.gate.weight` + `expert_bias`), `A_log`, `dt_bias`, `o_norm`, `wk_gate_ape`.
                    _ => {
                        regions.push((name.clone(), bytes));
                    }
                }
            }

            // M-RoPE inverse frequencies (`FP32 [32]`, theta = 2e7), once per card.
            regions.push((INV_FREQ.into(), (catalog.cfg.qk_rope_dim / 2) * 4));

            let decoded_host_bytes = catalog.decoded_host_bytes(view, decoded_names)?;
            exact_staging.sort_by(|a, b| (&a.part.shard, a.part.byte_offset).cmp(&(&b.part.shard, b.part.byte_offset)));
            let exact_mount_host_bytes = exact_batch_peak_transient_bytes(&exact_staging)?
                .checked_add(convert_scratch as u64)
                .context("Ling-3.3-flash exact mount staging overflow")?
                .max(plain8_rot64_peak_transient_bytes(&plain8_rot64));
            out.cards.push(DenseCard {
                arena: WeightArenaLayout::new(format!("ling33.weights.{gpu}"), regions)?,
                fp8,
                fp8_scratch,
                staging,
                plain8_rot64,
                plain8_rot64_scratch,
                scratch,
                head_scratch,
                stacks: stacked,
                unstacked_pairs,
                joined_bytes,
                decoded_host_bytes,
                exact_mount_host_bytes,
            });
        }

        check_dense_refusals(
            programs,
            out.cards
                .iter()
                .flat_map(|card| card.staging.iter().map(|m| m.marker as usize)),
            &refused_fatal,
            &refused_no_int8,
        )?;
        Ok(out)
    }
}
