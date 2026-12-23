//! What the encoded dense matrices of a package need on the cards: programs, scratch and load-time buffers.
//!
//! The memory plan and the engine both call [`DensePrograms::resolve`], so what is priced is what runs, and a
//! missing program is refused by tensor before any weight is loaded.
use cuteafd_ffi::dense_trellis::{validate_fitq_abi, validate_package_a8, validate_package_geometry_bits, TrellisDType};
use anyhow::anyhow;
use cuteafd_loader_io::formats::exl3_storage::core_width;
use cuteafd_loader_placement::formats::fitq2::dense_codes_option;
use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
use cuteafd_loader_placement::plan::fitq_prefill::{self, Policy};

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

/// One card's part.
#[derive(Debug, Clone)]
pub struct DenseCard {
    pub staging: DenseRank,
    /// The scratch the matrices that stay encoded share. `None`: the card has none.
    pub scratch: Option<ProjectionScratchLayout>,
    /// The most card memory that decoding one matrix takes ([`decode_buffers`]), free again after loading.
    pub load_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct DensePrograms {
    /// [`Catalog::core`], for `weight_layout::target_arenas`.
    pub core: BTreeMap<String, CoreProjection>,
    /// The vocabulary matrices the host decodes to BF16 rows ([`Role::HostRows`]).
    pub host_rows: BTreeSet<String>,
    pub cards: Vec<DenseCard>,
    pub rows: DenseRows,
    /// What the core prefills with. Decode always runs at 16 bits.
    pub prefill: Policy,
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
    /// program, and the scratch of the INT8 program it prefills with. At 16 bits the core keeps a partial sum of
    /// every row it runs, so with INT8 prefill only decode rows need one.
    pub fn scratch(&self, rows: DenseRows, fused: bool, a8: Option<usize>) -> Result<ProjectionScratchLayout> {
        let Self { width, codebook, input, output, .. } = *self;
        match a8 {
            Some(bytes) => ProjectionScratchLayout::for_a8_prefill_exact_decode(input, output, rows.decode, rows.most(),
                fused, codebook, width, bytes),
            None => ProjectionScratchLayout::for_exact_core(input, output, rows.most(), fused, codebook, width),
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

/// The card buffers of decoding one matrix, besides its scratch: its records, the identity and the transposed result.
pub fn decode_buffers(source: &DenseProjectionStaging) -> [usize; 5] {
    let [n, k] = source.local_shape;
    [source.payload_bytes, source.input_signs_bytes, source.output_signs_bytes, 2 * k * k, 2 * n * k]
}

impl DensePrograms {
    /// `programs` is the installed `PROGRAMS.json`, `modes` those of `weight_layout::target_arenas`.
    pub fn resolve(catalog: &Catalog, manifest: &Manifest, programs: &serde_json::Value, modes: &[LayerMode],
        gpus: usize, rows: DenseRows, prefill: Policy) -> Result<Self> {
        ensure!(rows.prefill > 0 && rows.decode > 0, "Hy4-flash needs prefill and decode rows");
        validate_fitq_abi(programs).context("the installed programs run no FITQ 2.0 dense matrix")?;
        let mut names = BTreeSet::new();
        // The scratch of each program that was found; a refusal names the first tensor that needs one that was not.
        let mut found = BTreeMap::<(ProgramKey, bool), Option<ProjectionScratchLayout>>::new();
        let mut refusals = Vec::new();
        let mut cards = Vec::new();
        for gpu in 0..gpus {
            let staging = catalog.dense_rank(manifest, modes, gpus, gpu)?;
            let matrices = staging.native.iter().map(|source| (source, false))
                .chain(staging.decoded.iter().map(|matrix| (&matrix.source, true)));
            let (mut scratch, mut load_bytes) = (None::<ProjectionScratchLayout>, 0);
            for (source, decoded) in matrices {
                let key = ProgramKey::new(source);
                let layout = match found.entry((key, decoded)) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let result = if decoded { decode_program(&key, programs) } else {
                            core_programs(&key, programs, rows, prefill)
                        };
                        entry.insert(match result {
                            Ok((layout, used)) => {
                                names.extend(used);
                                Some(layout)
                            }
                            Err(error) => {
                                refusals.push(Refusal { tensor: source.record_name.clone(), reason: format!("{error:#}") });
                                None
                            }
                        })
                    }
                };
                let Some(layout) = layout else { continue };
                if decoded {
                    let bytes = decode_buffers(source).iter().sum::<usize>() + layout.packed_bytes()?;
                    load_bytes = load_bytes.max(bytes);
                } else if let Some(scratch) = &mut scratch {
                    scratch.merge(layout)?;
                } else {
                    scratch = Some(layout.clone());
                }
            }
            cards.push(DenseCard { staging, scratch, load_bytes });
        }
        // A default build has no programs for some codes: then the error names the option that adds them.
        let lacks = |key: &ProgramKey| !programs["families"]["dense_trellis_k6"]["row_policies"].as_array()
            .is_some_and(|policies| policies.iter().any(|policy| policy["codebook"] == key.codebook));
        let option = found.iter().any(|((key, _), layout)| layout.is_none() && lacks(key))
            .then(|| dense_codes_option(catalog.core.values().chain(catalog.decoded.values()).map(|matrix| matrix.bits))).flatten();
        refuse(&refusals, "cannot run on the installed programs").map_err(|error| match &option {
            Some(option) => anyhow!("{error}. A build with {option} has the programs of these codes"),
            None => error,
        })?;
        let host_rows = catalog.roles.iter().filter(|(_, role)| **role == Role::HostRows)
            .map(|(name, _)| name.clone()).collect();
        Ok(Self { core: catalog.core.clone(), host_rows, cards, rows, prefill, programs: names })
    }
}

/// A matrix that stays encoded: the 16-bit programs of its steps and, for INT8 prefill, its INT8 program.
fn core_programs(key: &ProgramKey, programs: &serde_json::Value, rows: DenseRows, prefill: Policy)
    -> Result<(ProjectionScratchLayout, Vec<String>)> {
    let ProgramKey { width, codebook, input, output, side } = *key;
    let mut names = validate_package_geometry_bits(programs, input, output, side, width, codebook, rows.most(),
        TrellisDType::Bf16).with_context(|| format!("no usable program for {key}"))?;
    // The three programs of the 16-bit chain, then the fused decode program if there is one.
    let fused = names.len() == 4;
    let mut a8 = None;
    if prefill.dense() {
        let bundle = validate_package_a8(programs, input, output, side, width, codebook, rows.most())
            .with_context(|| format!("no usable INT8 prefill program for {key}"))?
            .with_context(|| format!("no INT8 prefill program for {key}; {}=exact prefills at 16 bits", fitq_prefill::KEY))?;
        names.extend(bundle.programs);
        a8 = Some(bundle.scratch);
    }
    Ok((key.scratch(rows, fused, a8)?, names))
}

/// A matrix decoded while loading: its 16-bit programs, for one row per input.
fn decode_program(key: &ProgramKey, programs: &serde_json::Value) -> Result<(ProjectionScratchLayout, Vec<String>)> {
    let ProgramKey { width, codebook, input, output, side } = *key;
    let names = validate_package_geometry_bits(programs, input, output, side, width, codebook, input, TrellisDType::Bf16)
        .with_context(|| format!("no usable program for {key}"))?;
    Ok((key.decode_scratch()?, names))
}

#[cfg(test)]
mod tests;
