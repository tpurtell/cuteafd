//! The dense weights of one card, and what running its encoded matrices takes.
//!
//! The memory plan and the engine both call [`DenseCore::resolve`], so what is priced is what runs, and a missing
//! program is refused by tensor before any weight is loaded.
use super::{catalog::{self, core_split, Operand, Role}, programs::Twins, step::StepShape, Catalog, Tensor};
use anyhow::{anyhow, bail, ensure, Context, Result};
use cuteafd_ffi::draft_projection::validate_package_geometry as validate_bf16_geometry;
use cuteafd_ffi::fitq2_plain8::{
    program_name as plain8_rot64_program_name, validate_manifest_entry as validate_plain8_rot64,
    Fitq2Plain8Phase, Fitq2Plain8Rot64Spec,
};
use cuteafd_ffi::{live_program_name, program_index::{ProgramIndex, ProgramManifest}, dense_trellis::{package_a8_stack, package_a8_stack_live, validate_fitq_abi, validate_package_a8,
    validate_package_a8_decode_live_striped, validate_package_a8_decode_striped, validate_package_geometry_bits, A8StackKey, TrellisDType, FITQ_A8_DECODE_MAX_ROWS}};
use cuteafd_loader_io::formats::fitq2::Bf16Rows;
use cuteafd_loader_placement::formats::fitq2::{dense_codes_hint, DenseProgramKey, DenseProjectionStaging, Plain8Rot64Staging};
use cuteafd_loader_placement::formats::trellis_core::{CoreSplit, ProjectionScratchLayout};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::{self, Policy}};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use serde_json::Value;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

/// What the encoded matrices run in, prefill and decode. The LM head always runs in 16 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DensePrecision {
    pub prefill: Policy,
    pub decode: Policy,
}

#[derive(Debug, Clone)]
pub struct DenseCard {
    /// Everything the card holds but the experts: encoded matrices as they are stored, all others by tensor name.
    pub arena: WeightArenaLayout,
    /// Where the encoded matrices are read from.
    pub staging: Vec<DenseProjectionStaging>,
    /// Native `#1405` `plain8` (`rot_in=128, rot_out=64`) dense matrices (`kv_a_proj_with_mqa`) staged packed on this card.
    pub plain8_rot64: Vec<Plain8Rot64Staging>,
    /// Shared scratch bytes for native `#1405` `plain8` `rot_out=64` decode/prefill programs (`0` when absent).
    pub plain8_rot64_scratch: usize,
    /// Scratch that all encoded matrices of the layers share.
    pub scratch: Option<ProjectionScratchLayout>,
    /// Scratch of the encoded LM head. Card 0 only.
    pub head_scratch: Option<ProjectionScratchLayout>,
    /// The gates, by the names of their matrices, that INT8 decode runs in one launch with `up`.
    pub stacks: BTreeMap<String, A8StackKey>,
    /// `gate` and `up` of such a launch, side by side.
    pub joined_bytes: usize,
    /// Peak host staging bytes required by [`Bf16Rows`] to decode this card's decoded dense matrices
    /// (`embed_tokens`, input-rotated `lm_head`, or decoded `kv_a`) from a mounted snapshot.
    pub decoded_host_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct DenseCore {
    pub cards: Vec<DenseCard>,
    /// Every program of the dense matrices.
    pub programs: BTreeSet<String>,
}

impl DenseCard {
    /// Width of the largest partial in either alternating TP2 receive slot.
    pub fn partial_bytes(&self) -> usize {
        if self.staging.iter().any(|part| part.stem.ends_with(".self_attn.o_proj")) { 4 } else { 2 }
    }
}

/// The indexer's key projection and head weights lie one behind the other, as one matrix of 128 + 32 outputs. This is
/// the name of its region in the indexer.
pub const INDEX_KW: &str = "kw";

/// The halves of `kv_b`, which a card holds apart: `<kv_b's name>.w_uk` rotates into the query, `.w_uv` makes the values.
pub const KV_B: [&str; 2] = ["w_uk", "w_uv"];

/// The rows and columns of an unencoded tensor that card `gpu` holds, or `None` if it holds nothing of it. Two cards
/// split a tensor as they split its encoded form, and `kv_b` by its outputs, like `q_b`.
pub(super) fn exact_share(name: &str, tensor: &Tensor, gpu: usize, gpus: usize) -> Result<Option<Vec<usize>>> {
    let mut shape = tensor.shape.clone();
    let split = match tensor.role {
        Role::Embedding | Role::FinalNorm | Role::Head => return Ok((gpu == 0).then_some(shape)),
        Role::LoopGate { .. } | Role::LoopGateBias { .. } => CoreSplit::Whole,
        Role::Layer { operand: Operand::KvB, .. } => CoreSplit::Output,
        Role::Layer { .. } => core_split(name.strip_suffix(".weight").unwrap_or(name), AttentionPlacement::Context)
            .unwrap_or(CoreSplit::Whole),
        Role::Expert { .. } | Role::Vision => bail!("{name} is no dense weight"),
    };
    let axis = match split { CoreSplit::Whole => return Ok(Some(shape)), CoreSplit::Output => 0, CoreSplit::Input => 1 };
    ensure!(shape.len() == 2 && shape[axis] % gpus == 0, "{name}: {gpus} cards cannot share {shape:?}");
    shape[axis] /= gpus;
    Ok(Some(shape))
}

/// The dense tensors that the model runs: no experts, no vision tower and no built-in drafter.
fn dense(catalog: &Catalog) -> impl Iterator<Item = (&String, &Tensor)> {
    let layers = catalog.cfg.layers;
    catalog.tensors.iter().filter(move |(_, tensor)| match tensor.role {
        Role::Expert { .. } | Role::Vision => false,
        Role::Layer { layer, .. } => layer < layers,
        _ => true,
    })
}

fn is_head(stem: &str) -> bool { Some(stem) == catalog::HEAD.strip_suffix(".weight") }

/// The scratch of one matrix of the layers in a slot that both prefill units and decode steps use.
fn layer_programs(programs: &ProgramIndex<'_>, key: DenseProgramKey, shape: &StepShape, precision: DensePrecision, twins: Twins)
    -> Result<(ProjectionScratchLayout, Vec<String>)> {
    let (k, n, side, width, book) = key;
    let rows = shape.most_rows();
    let mut names = validate_package_geometry_bits(programs, k, n, side, width, book, rows, TrellisDType::Bf16)?;
    let fused = names.len() == 4;
    let prefill = precision.prefill.dense().then(|| validate_package_a8(programs, k, n, side, width, book, rows)?
        .with_context(|| format!("no INT8 prefill program; {}=core:exact prefills the dense core in 16 bits", fitq_prefill::KEY))).transpose()?;
    let decode = precision.decode.dense().then(||
        validate_package_a8_decode_striped(programs, k, n, side, width, book, shape.decode_rows)?
            .with_context(|| format!("no INT8 decode program; {}=core:exact,rtx:int8 decodes the dense core in 16 bits", fitq_decode::KEY))).transpose()?;
    let layout = match (&prefill, &decode) {
        (Some(prefill), Some(decode)) => ProjectionScratchLayout::for_a8_prefill_a8_decode(k, n, shape.decode_rows, rows,
            fused, book, width, prefill.scratch, decode.scratch)?,
        (Some(prefill), None) => ProjectionScratchLayout::for_a8_prefill_exact_decode(k, n, shape.decode_rows, rows,
            fused, book, width, prefill.scratch)?,
        (None, decode) => {
            let exact = ProjectionScratchLayout::for_exact_core(k, n, rows, fused, book, width)?;
            match decode { Some(decode) => exact.with_a8_decode(decode.scratch)?, None => exact }
        }
    };
    if let Some(decode) = &decode {
        // The output step is the third of the plain chain.
        names.push(twins.live_twin(programs, &names[2])?);
        names.extend(match twins {
            // This also checks that they take the scratch of the plain ones.
            Twins::Listed => validate_package_a8_decode_live_striped(programs, k, n, side, width, book, shape.decode_rows)?
                .context("no INT8 decode program for a row bucket")?.programs,
            Twins::Planned => decode.programs.iter().map(|name| live_program_name(name)).collect(),
        });
    }
    for bundle in prefill.into_iter().chain(decode) { names.extend(bundle.programs); }
    Ok((layout, names))
}

/// Pairs of `gate` and `up` in one code, which INT8 decode runs in one launch.
fn stacks(staging: &[DenseProjectionStaging]) -> Result<BTreeMap<String, A8StackKey>> {
    let by_stem: BTreeMap<&str, &DenseProjectionStaging> = staging.iter().map(|s| (s.stem.as_str(), s)).collect();
    let mut out = BTreeMap::new();
    for (stem, gate) in &by_stem {
        let Some(up) = stem.strip_suffix("gate_proj").and_then(|prefix| by_stem.get(format!("{prefix}up_proj").as_str())) else { continue };
        if gate.marker != up.marker || gate.sign_in_record != up.sign_in_record { continue; }
        let (k, n, _, width, book) = gate.program_key();
        out.insert(stem.to_string(), A8StackKey::new(k, vec![n, up.local_shape[0]], width, book).with_context(|| format!("{stem}: invalid stack"))?);
    }
    Ok(out)
}

impl DenseCore {
    /// `programs` is the installed `PROGRAMS.json`, `shape` that of any card of the launch.
    pub fn resolve(catalog: &Catalog, view: &CheckpointView, programs: &Value, shape: &StepShape, precision: DensePrecision)
        -> Result<Self> {
        Self::resolve_with(catalog, view, programs, shape, precision, Twins::Listed)
    }

    /// The programs are those of a server, whichever `twins` says.
    pub fn resolve_with(catalog: &Catalog, view: &CheckpointView, programs: &Value, shape: &StepShape, precision: DensePrecision,
        twins: Twins) -> Result<Self> {
        let gpus = shape.gpus;
        let programs = &ProgramIndex::new(programs);
        validate_fitq_abi(programs).context("the installed programs run no FITQ 2.0 dense matrix")?;
        let mut out = Self { cards: Vec::new(), programs: BTreeSet::new() };
        let mut found = BTreeMap::<DenseProgramKey, Result<ProjectionScratchLayout, String>>::new();
        // By tensor, however many cards share it.
        let mut refused = BTreeMap::<String, String>::new();
        for gpu in 0..gpus {
            let mut staging = catalog.dense_staging(view, gpu, gpus, AttentionPlacement::Context)?;
            staging.retain(|matrix| gpu == 0 || !is_head(&matrix.stem));
            let (mut scratch, mut head_scratch) = (None::<ProjectionScratchLayout>, None);
            for matrix in &staging {
                let key = matrix.program_key();
                let mut refuse = |error: &str| {
                    refused.insert(matrix.record_name.clone(), format!("({} K{} N{}): {error}", key.4, key.0, key.1));
                };
                if is_head(&matrix.stem) {
                    let rows = shape.logit_rows();
                    match validate_package_geometry_bits(programs, key.0, key.1, key.2, key.3, key.4, rows, TrellisDType::F32) {
                        Ok(names) => {
                            head_scratch = Some(ProjectionScratchLayout::for_exact_core(key.0, key.1, rows, names.len() == 4, key.4, key.3)?);
                            out.programs.extend(names);
                        }
                        Err(error) => refuse(&format!("{:#}", anyhow::Error::from(error))),
                    }
                    continue;
                }
                let layout = match found.entry(key) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(match layer_programs(programs, key, shape, precision, twins) {
                        Ok((layout, names)) => { out.programs.extend(names); Ok(layout) }
                        Err(error) => Err(format!("{error:#}")),
                    }),
                };
                match (&mut scratch, layout) {
                    (_, Err(error)) => refuse(error),
                    (Some(scratch), Ok(layout)) => scratch.merge(layout)?,
                    (scratch @ None, Ok(layout)) => *scratch = Some(layout.clone()),
                }
            }
            let (mut stacked, mut joined_bytes) = (BTreeMap::new(), 0);
            if let Some(scratch) = scratch.as_mut().filter(|_| precision.decode.dense()) {
                let stacks = stacks(&staging)?;
                for stack in stacks.values().collect::<BTreeSet<_>>() {
                    let rows = shape.decode_rows.min(FITQ_A8_DECODE_MAX_ROWS);
                    // Without them the two matrices could only run one after the other, and nobody would notice.
                    let bundle = package_a8_stack(programs, stack, rows)?;
                    let named = bundle.as_ref().map(|bundle| bundle.programs.each_ref().map(|name| live_program_name(name)));
                    let live = match twins {
                        Twins::Listed => package_a8_stack_live(programs, stack, rows).with_context(|| format!("gate_proj and up_proj in one launch: \
                            this build lacks {:?}", named.iter().flatten().filter(|live| !programs.lists(live)).collect::<Vec<_>>()))?
                            .map(|live| live.programs),
                        Twins::Planned => named,
                    };
                    let (Some(bundle), Some(live)) = (bundle, live) else {
                        for (stem, _) in stacks.iter().filter(|(_, key)| *key == stack) {
                            refused.insert(format!("{stem} and up_proj"), format!("({} K{} N{:?}): no INT8 decode program for both in one \
                                launch; {}=core:exact,rtx:int8 decodes the dense core in 16 bits", stack.codebook(), stack.input(), stack.widths(), fitq_decode::KEY));
                        }
                        continue;
                    };
                    scratch.cover_a8_decode_stack(rows, stack.output(), bundle.scratch)?;
                    joined_bytes = joined_bytes.max(shape.decode_rows * stack.output() * 2);
                    out.programs.extend(bundle.programs.into_iter().chain(live));
                    stacked.extend(stacks.iter().filter(|(_, key)| *key == stack).map(|(stem, key)| (stem.clone(), key.clone())));
                }
            }
            let manifest = view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?;
            let trunk_layers = catalog.cfg.layers;
            let plain8_rot64 = catalog.plain8_rot64_staging(view, |name| {
                catalog.get(name).map(|t| t.role).ok().is_some_and(|r| {
                    matches!(r, Role::Layer { layer, .. } if layer < trunk_layers)
                })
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
                                refused.insert(
                                    matrix.record_name.clone(),
                                    format!("(plain8_rot64 live K{k} N{n}): {error:#}"),
                                );
                            }
                        }
                    }
                    (Err(error), _) | (_, Err(error)) => {
                        refused.insert(
                            matrix.record_name.clone(),
                            format!("(plain8_rot64 K{k} N{n}): {error:#}"),
                        );
                    }
                }
            }
            let mut decoded_host_bytes = 0usize;
            let mut regions: Vec<(String, usize)> = staging
                .iter()
                .flat_map(DenseProjectionStaging::arena_regions)
                .chain(plain8_rot64.iter().flat_map(Plain8Rot64Staging::arena_regions))
                .collect();
            for (name, tensor) in dense(catalog) {
                let Some(dtype) = tensor.stored.device_dtype() else { continue };
                let Some(share) = exact_share(name, tensor, gpu, gpus)? else { continue };
                if tensor.stored.is_decoded() {
                    let record = manifest.records.get(name)
                        .with_context(|| format!("missing FITQ 2.0 record {name}"))?;
                    let &[rows, cols] = share.as_slice() else {
                        bail!("{name}: decoded tensor is not a 2D matrix ({share:?})");
                    };
                    decoded_host_bytes = decoded_host_bytes.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])?);
                }
                let element = if dtype == cuteafd_core::DType::F32 { 4 } else { 2 };
                let bytes = share.iter().product::<usize>() * element;
                let mut bf16 = |[n, k]: [usize; 2], optional_live: bool| {
                    match validate_bf16_geometry(programs, k, n, shape.most_rows()) {
                        Ok(program) => {
                            let live = live_program_name(&program);
                            if twins == Twins::Planned || programs.lists(&live) {
                                out.programs.insert(live);
                            } else if !optional_live {
                                refused.insert(name.clone(), format!("(BF16 K{k} N{n}): no program {live}"));
                                return;
                            }
                            out.programs.insert(program);
                        }
                        Err(error) => { refused.insert(name.clone(), format!("(BF16 K{k} N{n}): {error:#}")); }
                    }
                };
                match tensor.role {
                    // The library multiplies it row by row, without a program of the manifest.
                    Role::Head => {}
                    Role::Layer { operand: Operand::KvB, .. } => {
                        let cfg = &catalog.cfg;
                        let head = cfg.qk_nope_head_dim + cfg.v_head_dim;
                        for (half, dim) in [(KV_B[0], cfg.qk_nope_head_dim), (KV_B[1], cfg.v_head_dim)] {
                            regions.push((format!("{name}.{half}"), bytes / head * dim));
                        }
                        continue;
                    }
                    // When `wk` is exact BF16, `wk` stands for both parts of the joined `[160, 6144]` matrix.
                    // When `wk` is natively FITQ-encoded, `weights_proj` stays standalone BF16 `[32, 6144]`.
                    Role::Layer { layer, operand: Operand::IndexWeights } => {
                        if catalog.layer(layer, Operand::IndexK)?.stored.device_dtype().is_some() {
                            continue;
                        }
                        bf16([share[0], share[1]], false);
                    }
                    Role::Layer { layer, operand: Operand::IndexK } => {
                        let weights = catalog.layer(layer, Operand::IndexWeights)?;
                        ensure!(weights.stored == tensor.stored && weights.shape[1] == share[1],
                            "layer {layer}: the indexer's key projection and head weights do not join");
                        let joined = [share[0] + weights.shape[0], share[1]];
                        bf16(joined, false);
                        let prefix = name.strip_suffix("wk.weight").with_context(|| format!("{name} is not the indexer's key projection"))?;
                        regions.push((format!("{prefix}{INDEX_KW}"), joined[0] * joined[1] * element));
                        continue;
                    }
                    Role::Layer { operand: Operand::KvA | Operand::IndexQ, .. } => bf16([share[0], share[1]], false),
                    _ => if let Some(split) = core_split(name.strip_suffix(".weight").unwrap_or(name), AttentionPlacement::Context) {
                        bf16([share[0], share[1]], gpus == 2 && split == CoreSplit::Input);
                    }
                }
                regions.push((name.clone(), bytes));
            }
            // The angles of every position, which the rows of a step are looked up in.
            regions.push(("cos_sin".into(), shape.context * catalog.cfg.qk_rope_head_dim * 4));
            out.cards.push(DenseCard {
                arena: WeightArenaLayout::new(format!("glm54.weights.{gpu}"), regions)?,
                staging, plain8_rot64, plain8_rot64_scratch, scratch, head_scratch, stacks: stacked, joined_bytes, decoded_host_bytes,
            });
        }
        if let Some((tensor, reason)) = refused.first_key_value() {
            let more = if refused.len() > 1 { format!(", and {} more tensors", refused.len() - 1) } else { String::new() };
            let markers = out.cards.iter().flat_map(|card| card.staging.iter().map(|matrix| matrix.marker as usize));
            let hint = dense_codes_hint(&programs["families"]["dense_trellis_k6"], markers).map_or(String::new(), |hint| format!(". {hint}"));
            return Err(anyhow!("the installed programs cannot run GLM-5.4's dense weights: {tensor} {reason}{more}{hint}"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
