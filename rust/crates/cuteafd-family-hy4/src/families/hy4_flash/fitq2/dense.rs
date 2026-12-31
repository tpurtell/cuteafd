//! The dense part of a FITQ 2.0 package on the cards: the encoded core, `kv_b` and the Engram projections decoded to
//! BF16 while loading, and the vocabulary decoded on the host. The plain tensors load as for every other checkpoint.
use super::super::native::{decode_to_bf16, DecodedOrder, Hy4NativeCore, Hy4NativeLinear, Int8Decode, HY4_FLASH_NATIVE_TAGS};
use crate::shared::{
    dense_trellis::{a8_pairs::Stacks, CoreWeights, Projection},
    fitq2_staging::{stage_dense_in_combined_arena, stage_dense_projections_to_device_arena, upload_bf16_rows},
    memory::{device::Device, weight_arena::DeviceWeightArena},
    prefix::view,
    token_io::TokenEmbedding,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{dense_trellis::TrellisDType, programs::Programs};
use cuteafd_loader_hy4::{
    families::hy4_flash::{
        fitq2::{
            dense::{DenseCard, DenseModes, DensePair, DensePrograms, DenseRows, ProgramKey},
            launch::dense_programs,
            Catalog, DecodedMatrix, EMBEDDING,
        },
        Hy4FlashConfig,
    },
    placement::families::hy4_flash::layer_modes,
};
use cuteafd_loader_io::{formats::fitq2::{Bf16Rows, Manifest}, Exl3Codebook};
use cuteafd_loader_placement::{
    formats::{fitq2::dense_staging_arena_layout, trellis_core::ProjectionScratchLayout},
    placement::AttentionPlacement,
    plan::{checkpoint::{Checkpoint, CheckpointView}, fitq_decode, fitq_prefill::{Mode, Request}},
    serving_capacity::decode_graph_buckets::BucketsMode,
};
use std::{collections::{BTreeMap, BTreeSet}, ops::Range, path::Path};

/// The programs of the dense part for this launch, from the installed `PROGRAMS.json`. `None` for a checkpoint that
/// is no FITQ 2.0 package. Call it before any weight is loaded.
pub(in crate::families::hy4_flash) fn resolve(
    checkpoint: &Checkpoint,
    programs: &Path,
    gpus: usize,
    rows: DenseRows,
    prefill: Request,
    decode: fitq_decode::Request,
    buckets: BucketsMode,
) -> Result<Option<DensePrograms>> {
    let Some((view, manifest)) = checkpoint.view.as_ref().and_then(|view| Some((view, view.fitq2()?))) else {
        decode.check_checkpoint(&checkpoint.snapshot, "hy4_flash", None)?;
        return Ok(None);
    };
    let prefill = prefill.for_a8_block(manifest.a8)?;
    prefill.check_checkpoint(&checkpoint.snapshot, "hy4_flash", Some(Exl3Codebook::FitqF32))?;
    ensure!(decode.routed != Mode::Int8, "{}={decode} asks for int8 decode of the experts, and this command runs only the dense \
        part of a FITQ 2.0 package; core:int8 asks for that", fitq_decode::KEY);
    let catalog = Catalog::open(view)?;
    let bytes = std::fs::read(programs).with_context(|| format!("reading {}", programs.display()))?;
    let programs = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", programs.display()))?;
    // The engine splits every layer over two cards, whatever the attention placement.
    let modes = layer_modes(&catalog.cfg, gpus, AttentionPlacement::Heads);
    let (dense, resolved) = dense_programs(checkpoint, decode, buckets, rows, |decode| DensePrograms::resolve(&catalog, manifest,
        &programs, &modes, gpus, rows, DenseModes { prefill: prefill.fitq_core(), decode }))?;
    resolved.log(decode);
    Ok(Some(dense))
}

/// Where the encoded matrices of a package come from. They fill their arena views after the plain tensors.
pub(in crate::families::hy4_flash) struct DenseSource<'c> {
    snapshot: &'c Path,
    manifest: &'c Manifest,
    cfg: &'c Hy4FlashConfig,
    pub(in crate::families::hy4_flash) dense: &'c DensePrograms,
}

impl<'c> DenseSource<'c> {
    /// `None` for a checkpoint that is no FITQ 2.0 package.
    pub(in crate::families::hy4_flash) fn of(checkpoint: &'c Checkpoint, cfg: &'c Hy4FlashConfig, dense: Option<&'c DensePrograms>, gpus: usize,
        max_rows: usize, decode_rows: usize) -> Result<Option<Self>> {
        let manifest = checkpoint.view.as_ref().and_then(|view| view.fitq2());
        let (manifest, dense) = match (manifest, dense) {
            (None, None) => return Ok(None),
            (Some(manifest), Some(dense)) => (manifest, dense),
            (Some(_), None) => bail!("the programs of a FITQ 2.0 package must be resolved before its weights are loaded"),
            (None, Some(_)) => bail!("resolved FITQ 2.0 programs for a checkpoint that is no FITQ 2.0 package"),
        };
        ensure!(dense.cards.len() == gpus && dense.rows.most() == max_rows && dense.rows.decode == decode_rows,
            "FITQ 2.0 programs were resolved for {} cards and {:?}, not for {gpus} cards, {max_rows} rows and {decode_rows} decode rows",
            dense.cards.len(), dense.rows);
        Ok(Some(Self { snapshot: &checkpoint.snapshot, manifest, cfg, dense }))
    }

    /// The part of its arena view that [`Self::finish`] decodes `tensor` to.
    pub(in crate::families::hy4_flash) fn decoded(&self, rank: usize, tensor: &str) -> Option<Range<usize>> {
        let matrix = self.dense.cards[rank].staging.decoded.iter().find(|matrix| matrix.source.record_name == tensor)?;
        let [n, k] = matrix.source.local_shape;
        Some(matrix.offset..matrix.offset + n * k * 2)
    }

    /// Stage the core, decode `kv_b` and the Engram projections on the card and the vocabulary on the host. `loaded` is
    /// the embedding of a package that stores it as BF16, which the plain loader has filled. It is returned as it is.
    /// `pushed` is this card's part of [`Self::push`] if the target arena was pushed too. It is freed here.
    pub(in crate::families::hy4_flash) fn finish<'a>(&self, device: Device<'a>, rank: usize, arena: &DeviceWeightArena<'a>, programs: &'a Programs<'a>,
        loaded: Option<TokenEmbedding<'a>>, pushed: Option<PushedRecords<'a>>)
        -> Result<(Hy4NativeCore<'a>, Option<TokenEmbedding<'a>>)> {
        let card = &self.dense.cards[rank];
        let staged = if pushed.is_some() {
            adopted(arena, &card.staging.native)?
        } else {
            stage_dense_in_combined_arena(device, self.snapshot, arena, &card.staging.native)?.0
        };
        let core = load_core(device, programs, staged, card, self.dense.rows, self.dense.modes)?;
        let delivered = pushed.is_some();
        for matrix in &card.staging.decoded {
            self.decode(device, arena, programs, matrix, pushed.as_ref())
                .with_context(|| format!("decoding {} to BF16", matrix.source.record_name))?;
        }
        drop(pushed);
        let mut embedding = loaded;
        for name in &self.dense.host_rows {
            // The second card has no embedding.
            let Some(bytes) = arena.layout().view(name).map(|view| view.bytes()) else { continue };
            if delivered && name != EMBEDDING { continue; }
            let rows = Bf16Rows::open(self.snapshot, self.manifest, name)?;
            let target = arena.view(name, bytes)?;
            if name == EMBEDDING {
                embedding = Some(if delivered { TokenEmbedding::resident(rows, target)? } else { TokenEmbedding::decoded(rows, target)? });
            } else {
                // Two cards have half of the head's outputs each. The catalog admits 120832 outputs only, whose halves
                // are whole blocks of 128, as the arena splits them.
                let share = rows.shape()[0] / self.dense.cards.len();
                upload_bf16_rows(device, &rows, rank * share..(rank + 1) * share, target.buffer)?;
            }
        }
        ensure!(embedding.is_some() || arena.layout().view(EMBEDDING).is_none(),
            "card {rank}: {EMBEDDING} was neither loaded as BF16 nor decoded");
        Ok((core, embedding))
    }

    /// The records of the matrices that the cards decode, in one push group: what [`Self::finish`] takes for each card.
    pub(in crate::families::hy4_flash) fn push<'a>(&self, view: &CheckpointView, devices: &[Device<'a>]) -> Result<Vec<PushedRecords<'a>>> {
        self.push_from(view, devices, None)
    }

    fn push_from<'a>(&self, view: &CheckpointView, devices: &[Device<'a>], socket: Option<String>) -> Result<Vec<PushedRecords<'a>>> {
        let mut arenas = super::push::decoded(devices, view, self.dense, socket)?.into_iter();
        Ok(devices.iter().map(|_| PushedRecords(arenas.next())).collect())
    }

    /// Decode one matrix to its place in the arena. Its scratch is freed on return, and so are its records unless they were
    /// pushed with the others.
    fn decode<'a>(&self, device: Device<'a>, arena: &DeviceWeightArena<'a>, programs: &Programs<'_>, matrix: &DecodedMatrix, pushed: Option<&PushedRecords<'a>>)
        -> Result<()> {
        let source = &matrix.source;
        let [n, k] = source.local_shape;
        let order = if source.stem.ends_with(".self_attn.kv_b_proj") {
            DecodedOrder::Absorbed { nope: self.cfg.qk_nope_dim, v_dim: self.cfg.v_head_dim }
        } else {
            DecodedOrder::Rows
        };
        let bytes = arena.layout().view(&matrix.view).with_context(|| format!("no arena view {}", matrix.view))?.bytes();
        let target = arena.view(&matrix.view, bytes)?;
        decode_into(self.snapshot, device, programs, source, order, view(target.buffer, matrix.offset, n * k * 2)?, pushed)
    }
}

/// Shared by target and DFly2.1 absorbed MLA. Only the final UK/UV layout survives loading.
pub(in crate::families::hy4_flash) fn decode_into<'a>(
    snapshot: &Path, device: Device<'a>, programs: &Programs<'_>,
    source: &cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging,
    order: DecodedOrder, target: cuteafd_ffi::CuteafdDeviceBuffer, pushed: Option<&PushedRecords<'a>>,
) -> Result<()> {
    let plans = std::slice::from_ref(source);
    let records;
    let weights = if let Some(pushed) = pushed {
        adopted(pushed.0.as_ref().context("missing pushed Hy4 projections")?, plans)?
    } else {
        let layout = dense_staging_arena_layout("hy4_flash/decoded", plans)?;
        records = DeviceWeightArena::new(device, layout, ArenaTag::weights(HY4_FLASH_NATIVE_TAGS.transient_kv_b))?;
        stage_dense_projections_to_device_arena(device, snapshot, &records, plans)?.0
    };
    decode_to_bf16(device, programs, &weights[&source.stem], &ProgramKey::new(source).decode_scratch()?, order,
        HY4_FLASH_NATIVE_TAGS, target)
}

/// One card's part of [`DenseSource::push`]; empty if the package stores the matrices in plain numbers.
pub(in crate::families::hy4_flash) struct PushedRecords<'a>(Option<DeviceWeightArena<'a>>);

fn adopted<'a>(arena: &DeviceWeightArena<'a>, plans: &[cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging])
    -> Result<BTreeMap<String, CoreWeights<'a>>> {
    let mut views = plans.iter().flat_map(|p| p.arena_regions()).map(|(name, bytes)| {
        let allocation = arena.view(&name, bytes)?;
        Ok((name, allocation))
    }).collect::<Result<_>>()?;
    crate::shared::fitq2_staging::take_dense_weights(plans, &mut views)
}

/// The core of a FITQ 2.0 package, from its staged weights. Each matrix loads the programs of its own code.
/// Together they must need exactly the scratch `card` was resolved with. INT8 decode programs load only for a core that
/// decodes in INT8.
fn load_core<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    mut weights: BTreeMap<String, CoreWeights<'a>>,
    card: &DenseCard,
    rows: DenseRows,
    runs: DenseModes,
) -> Result<Hy4NativeCore<'a>> {
    let mut linears = BTreeMap::new();
    let mut scratch = None::<ProjectionScratchLayout>;
    for source in &card.staging.native {
        let stem = &source.stem;
        let weights = weights.remove(stem).with_context(|| format!("{stem}: not staged"))?;
        let key = ProgramKey::new(source);
        let projection = device.run(|| {
            let mut projection = Projection::load_geometry_bits(programs, key.input, key.output, key.side,
                key.width, key.codebook, rows.most(), TrellisDType::Bf16)?;
            if runs.prefill.dense() {
                projection.program.bind_a8(programs)?;
            }
            if runs.decode.dense() {
                projection.bind_a8_decode(programs)?;
            }
            Ok(projection)
        }).with_context(|| format!("{stem}: loading the programs of {key}"))?;
        let one = key.scratch(rows, projection.program.has_fused(), projection.program.a8_scratch_bytes(),
            projection.program.a8_decode_scratch_bytes())?;
        match &mut scratch {
            Some(all) => all.merge(&one)?,
            None => scratch = Some(one),
        }
        linears.insert(stem.clone(), Hy4NativeLinear::Trellis { weights, projection });
    }
    ensure!(weights.is_empty(), "staged matrices without a place: {:?}", weights.keys());
    let int8_decode = if runs.decode.dense() { Some(bind_int8_decode(device, programs, card, rows, &linears)?) } else { None };
    if let (Some(int8), Some(scratch)) = (&int8_decode, &mut scratch) { int8.pairs.cover(rows.decode, scratch)?; }
    ensure!(scratch == card.scratch, "the loaded FITQ 2.0 programs need other scratch than was resolved: {scratch:?}, not {:?}",
        card.scratch);
    Ok(Hy4NativeCore { linears, fitq2_scratch: scratch, int8_decode })
}

/// Bind the pairs `card` was resolved with, and find the matrices that can take the INT8 rows of the one launched before.
fn bind_int8_decode<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    card: &DenseCard,
    rows: DenseRows,
    linears: &BTreeMap<String, Hy4NativeLinear<'a>>,
) -> Result<Int8Decode<'a>> {
    let trellis = |stem: &str| match linears.get(stem) {
        Some(Hy4NativeLinear::Trellis { weights, projection }) => Ok((weights, projection)),
        _ => bail!("{stem}: not loaded"),
    };
    let mut pairs = Stacks::default();
    for DensePair { stems, key } in &card.pairs {
        let [(gate, _), (up, _)] = [trellis(&stems[0])?, trellis(&stems[1])?];
        device.run(|| pairs.bind_pair(programs, rows.decode, key.clone(), [gate, up]))
            .with_context(|| format!("{}: loading the programs of {key:?}", stems[0]))?;
    }
    let sources: BTreeMap<_, _> = card.staging.native.iter().map(|source| (source.stem.as_str(), source)).collect();
    let mut shares = BTreeSet::new();
    for (stem, source) in &sources {
        // The matrix launched right before, on the same rows.
        let before = [("shared_experts.gate_proj", "routed_expert_down_proj"), ("up_proj", "gate_proj")].into_iter()
            .find_map(|(end, before)| Some(format!("{}{before}", stem.strip_suffix(end)?)))
            .and_then(|before| sources.get(before.as_str()));
        let Some(before) = before else { continue };
        let ((_, one), (_, two)) = (trellis(&before.stem)?, trellis(stem)?);
        // The INT8 rows depend on the input, its signs and the kernels' row capacity, not on the matrix's code.
        if before.sign_in_record == source.sign_in_record && before.local_shape[1] == source.local_shape[1]
            && one.program.a8_decode_max_rows() == two.program.a8_decode_max_rows()
            && one.program.policy().side == 1 && two.program.policy().side == 1 {
            shares.insert((*stem).to_owned());
        }
    }
    Ok(Int8Decode { pairs, shares })
}

#[cfg(test)]
mod tests;
