//! What the encoded dense matrices of a package need on the cards: programs, scratch and load-time buffers.
//!
//! The memory plan and the engine both call [`DensePrograms::resolve`], so what is priced is what runs, and a
//! missing program is refused by tensor before any weight is loaded.
use cuteafd_ffi::program_index::ProgramIndex;
use cuteafd_ffi::dense_trellis::{package_a8_stack, validate_fitq_abi, validate_package_a8, validate_package_a8_decode_striped,
    validate_package_geometry_bits, A8StackKey, TrellisDType, FITQ_A8_DECODE_MAX_ROWS};
use anyhow::anyhow;
use cuteafd_loader_io::formats::exl3_storage::core_width;
use cuteafd_loader_placement::formats::fitq2::{dense_codes_hint, dense_staging_arena_layout};
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_loader_placement::plan::{fitq_programs::Int8Programs, fitq_prefill::{self, Policy}};

use super::*;

/// The most rows one prefill unit and one decode or verify step have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseRows {
    pub prefill: usize,
    pub decode: usize,
}

impl DenseRows {
    pub fn most(self) -> usize {
        self.prefill.max(self.decode)
    }
}

/// What the core runs its activations in, by phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseModes {
    pub prefill: Policy,
    pub decode: Policy,
}

/// The matrices that INT8 decode runs in one launch: they read the same rows and lie side by side.
const PAIRS: [[&str; 2]; 2] = [["mlp.gate_proj", "mlp.up_proj"], ["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"]];

/// Two matrices of one card that INT8 decode runs in one launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DensePair {
    pub stems: [String; 2],
    pub key: A8StackKey,
}

/// One card's part.
#[derive(Debug, Clone)]
pub struct DenseCard {
    pub staging: DenseRank,
    /// The scratch the matrices that stay encoded share. `None`: the card has none.
    pub scratch: Option<ProjectionScratchLayout>,
    /// The most card memory that decoding one matrix takes ([`decode_buffers`]), free again after loading.
    pub load_bytes: usize,
    /// The part of `load_bytes` beside the matrix's records, for the matrix that needs the most of it.
    pub decode_bytes: usize,
    /// None unless the core decodes in INT8.
    pub pairs: Vec<DensePair>,
}

#[derive(Debug, Clone)]
pub struct DensePrograms {
    /// [`Catalog::core`], for `weight_layout::target_arenas`.
    pub core: BTreeMap<String, CoreProjection>,
    /// The vocabulary matrices the host decodes to BF16 rows ([`Role::HostRows`]).
    pub host_rows: BTreeSet<String>,
    pub cards: Vec<DenseCard>,
    pub rows: DenseRows,
    pub modes: DenseModes,
    /// Every program the cards load.
    pub programs: BTreeSet<String>,
}

/// What selects a program: width, codebook, inputs, outputs and whether two cards split the inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramKey {
    /// Not the storage marker: `fq6` is stored as 1046 and its programs have width 6.
    pub width: usize,
    pub codebook: &'static str,
    pub input: usize,
    pub output: usize,
    /// 1, or 2 for split inputs.
    pub side: usize,
}

impl ProgramKey {
    pub fn new(staging: &DenseProjectionStaging) -> Self {
        let (marker, [output, input]) = (staging.marker as usize, staging.local_shape);
        Self {
            width: core_width(marker),
            codebook: Exl3Codebook::FitqF32.native_name(marker),
            input,
            output,
            side: if staging.side == TrellisSide::Input { 2 } else { 1 },
        }
    }

    /// The scratch of one matrix that stays encoded, from facts of its programs: whether it has a fused decode
    /// program, and the scratch of the INT8 programs it prefills and decodes with. At 16 bits the core keeps a partial
    /// sum of every row it runs, so with INT8 prefill only decode rows need one.
    pub fn scratch(&self, rows: DenseRows, fused: bool, a8: Option<usize>, a8_decode: Option<usize>) -> Result<ProjectionScratchLayout> {
        let Self { width, codebook, input, output, .. } = *self;
        match (a8, a8_decode) {
            (Some(prefill), Some(decode)) => ProjectionScratchLayout::for_a8_prefill_a8_decode(input, output, rows.decode,
                rows.most(), fused, codebook, width, prefill, decode),
            (Some(prefill), None) => ProjectionScratchLayout::for_a8_prefill_exact_decode(input, output, rows.decode,
                rows.most(), fused, codebook, width, prefill),
            (None, decode) => {
                let exact = ProjectionScratchLayout::for_exact_core(input, output, rows.most(), fused, codebook, width)?;
                match decode { Some(bytes) => exact.with_a8_decode(bytes), None => Ok(exact) }
            }
        }
    }

    /// The scratch of decoding the matrix once: one launch of an identity matrix, never the fused decode program.
    pub fn decode_scratch(&self) -> Result<ProjectionScratchLayout> {
        ProjectionScratchLayout::for_exact_core(self.input, self.output, self.input, false, self.codebook, self.width)
    }
}

impl std::fmt::Display for ProgramKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} K{} N{}{}", self.codebook, self.input, self.output, if self.side == 2 { ", split inputs" } else { "" })
    }
}

impl DenseCard {
    /// The records of all matrices the card decodes, and the arena they arrive in together from a push group. `None`: the
    /// card decodes none.
    pub fn pushed_records(&self) -> Result<Option<(WeightArenaLayout, Vec<DenseProjectionStaging>)>> {
        let sources: Vec<_> = self.staging.decoded.iter().map(|matrix| matrix.source.clone()).collect();
        if sources.is_empty() { return Ok(None); }
        Ok(Some((dense_staging_arena_layout("hy4_flash/decoded", &sources)?, sources)))
    }

    /// What `load_bytes` is for a mounted package: the card holds the records of all its matrices while it decodes them
    /// one after the other.
    pub fn pushed_load_bytes(&self) -> Result<usize> {
        let records = self.pushed_records()?.map_or(0, |(arena, _)| arena.bytes());
        records.checked_add(self.decode_bytes).context("Hy4-flash decode buffers overflow")
    }
}

/// The card buffers of decoding one matrix, besides its scratch: its records, the identity and the transposed result.
pub fn decode_buffers(source: &DenseProjectionStaging) -> [usize; 5] {
    let [n, k] = source.local_shape;
    [source.payload_bytes, source.input_signs_bytes, source.output_signs_bytes, 2 * k * k, 2 * n * k]
}

impl DensePrograms {
    /// `programs` is the installed `PROGRAMS.json`, `modes` those of `weight_layout::target_arenas`.
    pub fn resolve(catalog: &Catalog, manifest: &Manifest, programs: &serde_json::Value, modes: &[LayerMode],
        gpus: usize, rows: DenseRows, runs: DenseModes) -> Result<Self> {
        ensure!(rows.prefill > 0 && rows.decode > 0, "Hy4-flash needs prefill and decode rows");
        let programs = &ProgramIndex::new(programs);
        validate_fitq_abi(programs).context("the installed programs run no FITQ 2.0 dense matrix")?;
        let mut names = BTreeSet::new();
        // The scratch of each program that was found; a refusal names the first tensor that needs one that was not.
        let mut found = BTreeMap::<(ProgramKey, bool), Option<ProjectionScratchLayout>>::new();
        let mut refusals = Vec::new();
        // INT8 decode programs this launch needs: those that were found, and those the build does not list at all.
        let mut int8 = Int8Programs::default();
        let mut absent = 0;
        let mut refused_pairs = BTreeSet::new();
        let mut cards = Vec::new();
        for gpu in 0..gpus {
            let staging = catalog.dense_rank(manifest, modes, gpus, gpu)?;
            let matrices = staging.native.iter().map(|source| (source, false))
                .chain(staging.decoded.iter().map(|matrix| (&matrix.source, true)));
            let (mut scratch, mut load_bytes, mut decode_bytes) = (None::<ProjectionScratchLayout>, 0, 0);
            for (source, decoded) in matrices {
                let key = ProgramKey::new(source);
                let layout = match found.entry((key, decoded)) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let result = if decoded { decode_program(&key, programs) } else {
                            core_programs(&key, programs, rows, runs)
                        };
                        entry.insert(match result {
                            Ok((layout, used)) => {
                                if !decoded && runs.decode.dense() { int8.found(); }
                                names.extend(used);
                                Some(layout)
                            }
                            Err(error) => {
                                absent += usize::from(error.is::<NoInt8Program>());
                                refusals.push(Refusal { tensor: source.record_name.clone(), reason: format!("{error:#}") });
                                None
                            }
                        })
                    }
                };
                let Some(layout) = layout else { continue };
                if decoded {
                    let [payload, input_signs, output_signs, work @ ..] = decode_buffers(source);
                    let work = work.iter().sum::<usize>() + layout.packed_bytes()?;
                    decode_bytes = decode_bytes.max(work);
                    load_bytes = load_bytes.max(payload + input_signs + output_signs + work);
                } else if let Some(scratch) = &mut scratch {
                    scratch.merge(layout)?;
                } else {
                    scratch = Some(layout.clone());
                }
            }
            let pairs = if runs.decode.dense() { pairs(&staging) } else { Vec::new() };
            for DensePair { stems: [stem, _], key } in &pairs {
                let bundle = package_a8_stack(programs, key, rows.decode.min(FITQ_A8_DECODE_MAX_ROWS));
                let listed = !matches!(bundle, Ok(None));
                let error = match bundle {
                    Ok(Some(bundle)) => {
                        int8.found();
                        if refusals.is_empty() {
                            let scratch = scratch.as_mut().context("a pair of matrices without scratch")?;
                            scratch.cover_joined_a8_decode_stack(rows.decode, key.output(), bundle.scratch)?;
                            names.extend(bundle.programs);
                        }
                        continue;
                    }
                    Ok(None) => anyhow!("it is not in the package"),
                    Err(error) => error.into(),
                };
                // The same pair of every layer is refused once.
                if refused_pairs.insert(key.clone()) {
                    absent += usize::from(!listed);
                    refusals.push(Refusal { tensor: format!("{stem}.weight"), reason: format!(
                        "no usable INT8 decode program for {} K{} N{:?} in one launch: {error:#}", key.codebook(), key.input(), key.widths()) });
                }
            }
            cards.push(DenseCard { staging, scratch, load_bytes, decode_bytes, pairs });
        }
        refuse(&refusals, "cannot run on the installed programs").map_err(|error| {
            let markers = catalog.core.values().chain(catalog.decoded.values()).map(|matrix| matrix.bits);
            match dense_codes_hint(&programs["families"]["dense_trellis_k6"], markers) {
                Some(hint) => anyhow!("{error}. {hint}"),
                None if absent == refusals.len() || (absent > 0 && int8.has_any()) =>
                    int8.decode_refusal("hy4f", error.to_string()),
                None => error,
            }
        })?;
        let host_rows = catalog.roles.iter().filter(|(_, role)| **role == Role::HostRows)
            .map(|(name, _)| name.clone()).collect();
        Ok(Self { core: catalog.core.clone(), host_rows, cards, rows, modes: runs, programs: names })
    }
}

/// The installed programs have none for INT8 decode of a shape and code that they run at 16 bits.
#[derive(Debug, thiserror::Error)]
#[error("no INT8 decode program for {0}")]
struct NoInt8Program(ProgramKey);

/// The [`PAIRS`] of a card with one code and one record of input signs. The others run one after the other.
fn pairs(staging: &DenseRank) -> Vec<DensePair> {
    let by_stem: BTreeMap<_, _> = staging.native.iter().map(|source| (source.stem.as_str(), source)).collect();
    staging.native.iter().filter_map(|first| {
        let (prefix, up) = PAIRS.iter().find_map(|[gate, up]| Some((first.stem.strip_suffix(gate)?, up)))?;
        let second = by_stem.get(format!("{prefix}{up}").as_str())?;
        let (one, two) = (ProgramKey::new(first), ProgramKey::new(second));
        if one != two || one.side != 1 || first.sign_in_record != second.sign_in_record { return None; }
        let key = A8StackKey::new(one.input, vec![one.output, two.output], one.width, one.codebook)?;
        Some(DensePair { stems: [first.stem.clone(), second.stem.clone()], key })
    }).collect()
}

/// A matrix that stays encoded: the 16-bit programs of its steps and, for INT8 prefill and decode, its INT8 programs.
fn core_programs(key: &ProgramKey, programs: &ProgramIndex<'_>, rows: DenseRows, runs: DenseModes)
    -> Result<(ProjectionScratchLayout, Vec<String>)> {
    let ProgramKey { width, codebook, input, output, side } = *key;
    let mut names = validate_package_geometry_bits(programs, input, output, side, width, codebook, rows.most(),
        TrellisDType::Bf16).with_context(|| format!("no usable program for {key}"))?;
    // The three programs of the 16-bit chain, then the fused decode program if there is one.
    let fused = names.len() == 4;
    let mut a8 = None;
    if runs.prefill.dense() {
        let bundle = validate_package_a8(programs, input, output, side, width, codebook, rows.most())
            .with_context(|| format!("no usable INT8 prefill program for {key}"))?
            .with_context(|| format!("no INT8 prefill program for {key}; {}=exact prefills at 16 bits", fitq_prefill::KEY))?;
        names.extend(bundle.programs);
        a8 = Some(bundle.scratch);
    }
    let mut a8_decode = None;
    if runs.decode.dense() {
        let bundle = validate_package_a8_decode_striped(programs, input, output, side, width, codebook, rows.decode)
            .with_context(|| format!("no usable INT8 decode program for {key}"))?
            .ok_or(NoInt8Program(*key))?;
        names.extend(bundle.programs);
        a8_decode = Some(bundle.scratch);
    }
    Ok((key.scratch(rows, fused, a8, a8_decode)?, names))
}

/// A matrix decoded while loading: its 16-bit programs, for one row per input.
fn decode_program(key: &ProgramKey, programs: &ProgramIndex<'_>) -> Result<(ProjectionScratchLayout, Vec<String>)> {
    let ProgramKey { width, codebook, input, output, side } = *key;
    let names = validate_package_geometry_bits(programs, input, output, side, width, codebook, input, TrellisDType::Bf16)
        .with_context(|| format!("no usable program for {key}"))?;
    Ok((key.decode_scratch()?, names))
}

#[cfg(test)]
mod tests;
