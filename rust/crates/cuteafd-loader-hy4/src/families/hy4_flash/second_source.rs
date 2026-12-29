//! Where a Hy4-flash FITQ 2.0 package has its FP8 Engram tables from.
//!
//! A model trained on BF16 rows (`engram_fp8_embedding` false) reads the package's own BF16 tables and takes no
//! second checkpoint. For one trained on FP8 rows the engine runs FP8 Engram tables only, while a FITQ 2.0 package
//! has its tables in BF16. One that also stores them in FP8 (`engram_fp8` in its `cuteafd.json`) needs nothing else.
//! For any other, the FP8 Engram tables—and, if the package's vision tower is neither plain BF16 nor native packed
//! FITQ 2.0 `fq6`, an unencoded vision tower—come from the checkpoint `ENGRAM_MODEL_ID` and `ENGRAM_MODEL_REVISION`
//! name, by default our EXL3 package. [`with_source`] checks that checkpoint and puts its shards into the view, with
//! the small `lookup_table`s that belong to the tables. Another model of the family can have tables of the same size
//! with the same hashes, so both must name the same original checkpoint, and the first FP8 rows must be the
//! package's own BF16 rows, encoded. What they stand in for leaves the view, so nothing reads or charges its data
//! (the FITQ 2.0 reader still checks every shard header).
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::launch_settings::{HY4_FLASH_ENGRAM, HY4_FLASH_ENGRAM_REVISION};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::fitq2::{validate_fq6_vision_geometry, FITQ2_FQ6_MARKER, Kind};
use cuteafd_loader_io::media::vision_contracts::hy4_flash::VisionContract;
use cuteafd_loader_io::SafetensorsTensorMetadata;
use cuteafd_loader_placement::plan::checkpoint::companion::{source_label, without_engram_source};
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, Companion, CoreView, EngramFp8Origin, EngramSource};
use cuteafd_loader_placement::placement::planner::{Budget, Device};
use cuteafd_loader_plan::plan::MediaMode;

use super::engram::{f32_to_bf16_rne, table_name, EngramRows, ENGRAM_EMBED_WIDTH, ENGRAM_FP8_ROW_BYTES};
use super::engram_remote::hy4_flash_engram_sources;
use cuteafd_loader_placement::push_load::builder::EngramLayerSource;
use super::Hy4FlashConfig;

const PURPOSE: &str = "Hy4-flash FP8 Engram tables and vision tower (ENGRAM_MODEL_ID, ENGRAM_MODEL_REVISION)";
pub static SOURCE: EngramSource =
    EngramSource { purpose: PURPOSE, model: HY4_FLASH_ENGRAM, revision: HY4_FLASH_ENGRAM_REVISION };

/// Why a deployment has no images: neither checkpoint has a tower the engine runs.
pub const NO_TOWER: &str = "this deployment has no image input: the checkpoint's vision tower is encoded and no \
    second checkpoint (ENGRAM_MODEL_ID) supplies an unencoded one";

pub const SPARK_ENGRAM_UNSUPPORTED: &str = "ENGRAM_PLACEMENT=spark is unsupported for a Hy4-flash FITQ 2.0 checkpoint: \
    its Engram tables come from a second checkpoint that only the coordinator opens; use ENGRAM_PLACEMENT=local";

pub const SPARK_ENGRAM_BF16_UNSUPPORTED: &str = "ENGRAM_PLACEMENT=spark is unsupported for BF16 Engram tables \
    (engram_fp8_embedding is false); use ENGRAM_PLACEMENT=local";

/// Where the vision tower of a view comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tower {
    /// The checkpoint itself, or it has no vision at all.
    Checkpoint,
    /// The second checkpoint ([`tower_snapshot`]).
    Source,
    /// The checkpoint's own is encoded and no second checkpoint supplies one.
    Missing,
}

fn table(name: &str) -> bool {
    name.starts_with("model.layers.") && name.ends_with(".engram_layer.multi_head_embedding.embedding.weight")
}

fn lookup_table(name: &str) -> bool {
    name.starts_with("model.layers.") && name.ends_with(".engram_layer.lookup_table")
}

pub fn is_hy4_flash(view: &CheckpointView) -> Result<bool> {
    Ok(view.config()?["model_type"] == "hy_v4_flash")
}

/// Whether `view` is a FITQ 2.0 package that needs FP8 tables but has none, and whose second checkpoint is still to
/// be selected.
pub fn needs_source(view: &CheckpointView) -> Result<bool> {
    Ok(view.fitq2().is_some() && view.companion().is_none() && view.engram_fp8().is_none() && is_hy4_flash(view)?
        && fp8_rows(view)?)
}

fn fp8_rows(view: &CheckpointView) -> Result<bool> {
    Ok(Hy4FlashConfig::from_hf(&view.config()?)?.engram_table_rows() == EngramRows::Fp8)
}

/// The checkpoint `view`'s vision tower comes from.
pub fn tower(view: &CheckpointView) -> Result<Tower> {
    if view.companion().is_some_and(|source| source.tensors().keys().any(|name| VisionContract::is_tensor(name))) {
        return Ok(Tower::Source);
    }
    let Some(manifest) = view.fitq2() else { return Ok(Tower::Checkpoint) };
    let config = view.config()?;
    if !is_hy4_flash(view)? || !config["vision_config"].is_object() { return Ok(Tower::Checkpoint); }
    let expected = VisionContract::from_config(&config)?.tensor_shapes();
    let own_count = manifest.records.iter()
        .filter(|(name, record)| VisionContract::is_tensor(name) && record.kind != Kind::Signs)
        .count();
    if own_count != expected.len() {
        return Ok(Tower::Missing);
    }
    let runnable = |(name, shape): &(String, Vec<usize>)| -> bool {
        let Some(record) = manifest.records.get(name) else {
            return false;
        };
        if record.shape != *shape {
            return false;
        }
        match &record.kind {
            // Plain BF16 tensor (either under its own name or FITQ 2.0 manifest `data` part).
            Kind::Exact => {
                let Some(expected_bytes) = shape.iter().try_fold(2u64, |acc, &d| acc.checked_mul(d as u64)) else {
                    return false;
                };
                record.parts.get("data").is_some_and(|part| {
                    part.dtype == DType::Bf16 && part.shape == *shape && part.byte_length == expected_bytes
                })
            }
            // Native packed FITQ 2.0 `fq6` vision GEMM (#1619): stays quantized in the single vision arena.
            Kind::NativeVisionFq6 { marker, rot_in, sign_in } => {
                let &[rows, cols] = shape.as_slice() else {
                    return false;
                };
                *marker == FITQ2_FQ6_MARKER
                    && VisionContract::expected_native_fq6_rot_in(name) == Some(*rot_in)
                    && validate_fq6_vision_geometry(cols, rows, *rot_in).is_ok()
                    && manifest.records.get(sign_in).is_some_and(|signs| {
                        signs.kind == Kind::Signs && signs.shape == [cols]
                    })
            }
            _ => false,
        }
    };
    Ok(if expected.iter().all(runnable) { Tower::Checkpoint } else { Tower::Missing })
}

/// The snapshot whose files hold `view`'s vision tower.
pub fn tower_snapshot(view: &CheckpointView) -> Result<&Path> {
    Ok(match (tower(view)?, view.companion()) {
        (Tower::Source, Some(source)) => source.snapshot(),
        _ => view.snapshot(),
    })
}

/// The vision placement `view` can serve. Without a tower `auto` serves text and gives the reason; an explicit
/// placement is refused.
pub fn vision_mode(view: &CheckpointView, requested: MediaMode) -> Result<(MediaMode, Option<&'static str>)> {
    if requested == MediaMode::Off { return Ok((requested, None)); }
    match tower(view)? {
        Tower::Checkpoint => Ok((requested, None)),
        Tower::Source => {
            ensure!(!matches!(requested, MediaMode::Spark(_)), "VISION=spark: the vision tower comes from the ENGRAM_MODEL_ID \
                checkpoint, which only the coordinator opens; use VISION=auto or VISION=rtx");
            Ok((requested, None))
        }
        Tower::Missing => {
            ensure!(requested == MediaMode::Auto, "VISION: {NO_TOWER}; use VISION=auto or off for text only");
            Ok((MediaMode::Off, Some(NO_TOWER)))
        }
    }
}

/// The memory budgets `view`'s tower may be placed in. Workers open the served checkpoint only, so a tower of the
/// second one stays with the coordinator.
pub fn vision_budgets(view: &CheckpointView, mut budgets: Vec<Budget>) -> Result<Vec<Budget>> {
    if tower(view)? == Tower::Source {
        budgets.retain(|budget| !budget.locations.iter().any(|location| matches!(location.device, Device::Spark(_))));
    }
    Ok(budgets)
}

/// The view with its second checkpoint. `explicit` is the snapshot the launcher resolved; without one a FITQ 2.0
/// package takes the pinned checkpoint of its own hub cache. A package that reads tables of its own, or any other
/// checkpoint, takes none. `vision` is the
/// policy the operator asked for: with `off` the second checkpoint's tower is neither taken nor checked.
pub fn with_source(view: CheckpointView, explicit: Option<&Path>, vision: MediaMode) -> Result<CheckpointView> {
    if !needs_source(&view)? { return with_own_tables(without_engram_source(view, explicit)?); }
    let config = view.config()?;
    let cfg = Hy4FlashConfig::from_hf(&config)?;
    let snapshot = SOURCE.select(view.snapshot(), explicit)?;
    let source = CheckpointView::select(&snapshot, CoreView::Original)
        .with_context(|| format!("{PURPOSE}: reading {}", snapshot.display()))?;
    let unfit = || format!("{PURPOSE}: {} does not fit {}", source_label(&snapshot), view.snapshot().display());
    check_geometry(&cfg, &source).with_context(unfit)?;
    // An encoded tower leaves the view either way.
    let encoded_tower = tower(&view)? == Tower::Missing;
    let wants_tower = encoded_tower && vision != MediaMode::Off;
    let (origin, engram) = EngramFp8Origin::of_mc(&snapshot)?.with_context(|| format!("{PURPOSE}: {} has no FP8 Engram tables \
        (engram-fp8-layer-*-part-*.safetensors declared in cuteafd-mc.json)", source_label(&snapshot)))?;
    check_origin(&view, &origin).with_context(unfit)?;
    let companion = Companion::open_with_engram_fp8(&snapshot, PURPOSE, Arc::new(engram.clone()),
        |name| lookup_table(name) || wants_tower && VisionContract::is_tensor(name))?;
    let checked = || -> Result<()> {
        let tables = hy4_flash_engram_sources(&snapshot, &cfg, &engram)?;
        check_lookup_tables(&view, &source, &cfg)?;
        check_table_rows(&view, &tables, &cfg)?;
        if companion.tensors().keys().any(|name| VisionContract::is_tensor(name)) { check_tower(&config, &source)?; }
        Ok(())
    };
    checked().with_context(unfit)?;
    view.with_companion(companion, |name| table(name) || lookup_table(name) || encoded_tower && VisionContract::is_tensor(name))
}

/// Of a FITQ 2.0 package's own tables only those the model reads stay in the view: FP8 ones stand in for the BF16 ones.
fn with_own_tables(view: CheckpointView) -> Result<CheckpointView> {
    if view.fitq2().is_none() || !view.replaced().is_empty() || !is_hy4_flash(&view)? { return Ok(view); }
    // An encoded tower leaves the view as a whole.
    let encoded_tower = tower(&view)? == Tower::Missing;
    let encoded = |name: &str| encoded_tower && VisionContract::is_tensor(name);
    let cfg = Hy4FlashConfig::from_hf(&view.config()?)?;
    if cfg.engram_table_rows() == EngramRows::Bf16 { return view.without(encoded); }
    let Some(engram) = view.engram_fp8() else { return Ok(view) };
    let tables = hy4_flash_engram_sources(view.snapshot(), &cfg, engram)?;
    check_table_rows(&view, &tables, &cfg).with_context(|| format!("FP8 Engram tables of {}", view.snapshot().display()))?;
    view.without(|name| table(name) || encoded(name))
}

/// A table row means the same n-gram in both checkpoints only when both hash alike.
fn check_geometry(cfg: &Hy4FlashConfig, source: &CheckpointView) -> Result<()> {
    let config = source.config()?;
    ensure!(config["model_type"] == "hy_v4_flash", "it is not a Hy4-flash checkpoint (model_type {})", config["model_type"]);
    let other = Hy4FlashConfig::from_hf(&config)?;
    ensure!(cfg.engram_layers == other.engram_layers, "its Engram layers are {:?}, not {:?}", other.engram_layers, cfg.engram_layers);
    let shape = |c: &Hy4FlashConfig| (c.engram_max_ngram_size, c.engram_n_embed_per_ngram, c.engram_n_head_per_ngram,
        c.engram_pad_id, c.engram_seed, c.engram_lookup_table_size, c.masked_engram_tokens());
    ensure!(cfg.engram_vocab_sizes == other.engram_vocab_sizes && shape(cfg) == shape(&other),
        "its Engram geometry is another model's: {:?} instead of {:?}, or other rows per head", shape(&other), shape(cfg));
    Ok(())
}

/// The tables must be made from the checkpoint the package was encoded from. A package without `cuteafd.json` names
/// none; then [`check_table_rows`] alone decides.
fn check_origin(view: &CheckpointView, tables: &EngramFp8Origin) -> Result<()> {
    let Some(addendum) = view.fitq2().and_then(|manifest| manifest.addendum.as_ref()) else { return Ok(()) };
    let own = EngramFp8Origin::of_fitq(addendum)?;
    ensure!(own == *tables, "its Engram tables were made from {}@{}, but the package from {}@{}; name this model's FP8 tables in \
        ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION", tables.repo, tables.revision, own.repo, own.revision);
    Ok(())
}

/// The tables' token ids: the package's `lookup_table`s must be the source's.
fn check_lookup_tables(view: &CheckpointView, source: &CheckpointView, cfg: &Hy4FlashConfig) -> Result<()> {
    let names = cfg.engram_layers.iter().map(|layer| format!("model.layers.{layer}.engram_layer.lookup_table")).collect::<Vec<_>>();
    let theirs = Checkpoint::open_view_for_spark_role(source, "Engram source", |name| names.iter().any(|n| n == name))?;
    let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
    for name in &names {
        let own = manifest.records.get(name).filter(|record| record.kind == Kind::Exact)
            .with_context(|| format!("the FITQ 2.0 package has no plain {name}"))?;
        let part = own.parts.values().next().with_context(|| format!("{name} has no data"))?;
        let other = theirs.tensors.iter().find(|tensor| &tensor.meta.name == name).with_context(|| format!("it lacks {name}"))?;
        ensure!(read(&view.snapshot().join(&own.shard), part)? == read(&source.snapshot().join(&other.shard), &other.meta)?,
            "{name} differs, so its tables belong to another model");
    }
    Ok(())
}

/// The first rows of each table, enough to tell two trainings of one table apart: Hy4-flash's and Hy4.1-flash's
/// differ in at least 56 of the 1,024 scales.
const COMPARED_ROWS: u64 = 1024;

/// The FP8 rows must be the package's own BF16 rows, encoded. A package without them gives no way to tell.
fn check_table_rows(view: &CheckpointView, tables: &[EngramLayerSource], cfg: &Hy4FlashConfig) -> Result<()> {
    let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
    ensure!(tables.len() == cfg.engram_layers.len(), "it has {} Engram tables, not {}", tables.len(), cfg.engram_layers.len());
    for (layer, source) in cfg.engram_layers.iter().zip(tables) {
        let name = table_name(*layer);
        let own = manifest.records.get(&name).filter(|record| record.kind == Kind::Exact)
            .and_then(|record| Some((&record.shard, record.parts.values().next()?)))
            .with_context(|| format!("the FITQ 2.0 package has no BF16 {name}, so nothing shows whether these FP8 tables are \
                its own model's"))?;
        let EngramLayerSource::SinglePlane { parts, .. } = source else { bail!("layer {layer}: unexpected Engram table layout") };
        let rows = parts.iter().map(|part| part.rows).sum::<u64>().min(COMPARED_ROWS);
        ensure!(rows > 0, "layer {layer} has no Engram rows");
        let bytes = rows as usize * ENGRAM_EMBED_WIDTH * 2;
        ensure!(own.1.dtype == DType::Bf16 && own.1.byte_length >= bytes as u64, "{name} is {:?} {:?}", own.1.dtype, own.1.shape);
        let read = |path: &Path, offset: u64, bytes: usize| -> Result<Vec<u8>> {
            let mut out = vec![0; bytes];
            File::open(path)?.read_exact_at(&mut out, offset).with_context(|| format!("reading {}", path.display()))?;
            Ok(out)
        };
        let ours = read(&view.snapshot().join(own.0), own.1.byte_offset, bytes)?;
        // The parts hold the rows in order.
        let mut theirs = Vec::with_capacity(rows as usize * ENGRAM_FP8_ROW_BYTES);
        for part in parts {
            let take = part.rows.min(rows - (theirs.len() / ENGRAM_FP8_ROW_BYTES) as u64);
            theirs.extend(read(&part.path, part.offset, take as usize * ENGRAM_FP8_ROW_BYTES)?);
        }
        let other = different_scales(&ours, &theirs);
        ensure!(other == 0, "{other} of the first {rows} rows of Engram layer {layer} differ from the package's own, so these \
            tables belong to another model");
    }
    Ok(())
}

/// How many FP8 rows have another scale than the encoder gives the BF16 row: `max |x| / 448`, rounded to BF16.
fn different_scales(bf16: &[u8], fp8: &[u8]) -> usize {
    let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let least = widen(f32_to_bf16_rne(1e-12));
    bf16.chunks_exact(ENGRAM_EMBED_WIDTH * 2).zip(fp8.chunks_exact(ENGRAM_FP8_ROW_BYTES)).filter(|(row, packed)| {
        let peak = row.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]]) & 0x7fff).max().unwrap_or(0);
        let scale = widen(f32_to_bf16_rne(widen(peak).max(least) / 448.0));
        scale.to_le_bytes() != packed[ENGRAM_EMBED_WIDTH..]
    }).count()
}

fn read(path: &Path, meta: &SafetensorsTensorMetadata) -> Result<Vec<u8>> {
    ensure!(meta.dtype == DType::I32 && meta.shape.iter().product::<usize>() as u64 * 4 == meta.byte_length
        && meta.byte_length <= 1 << 24, "{} is {:?} {:?}", meta.name, meta.dtype, meta.shape);
    let mut bytes = vec![0; meta.byte_length as usize];
    File::open(path)?.read_exact_at(&mut bytes, meta.byte_offset).with_context(|| format!("reading {}", meta.name))?;
    Ok(bytes)
}

/// The tower must be the one the package's own `vision_config` describes, complete and in BF16.
fn check_tower(config: &serde_json::Value, source: &CheckpointView) -> Result<()> {
    let contract = VisionContract::from_config(config)?;
    ensure!(VisionContract::from_config(&source.config()?)? == contract, "its vision tower is another model's");
    let tower = Checkpoint::open_view_for_spark_role(source, "vision tower", VisionContract::is_tensor)?;
    contract.pack(tower.tensors.iter().map(|tensor| &tensor.meta))?;
    Ok(())
}

/// The Sparks' table memory takes FP8 rows only.
pub(super) fn require_fp8_for_spark(cfg: &Hy4FlashConfig) -> Result<()> {
    ensure!(cfg.engram_table_rows() == EngramRows::Fp8, SPARK_ENGRAM_BF16_UNSUPPORTED);
    Ok(())
}

/// Workers open the served checkpoint only, so tables of a second one stay with the coordinator.
pub(super) fn require_spark_readable(checkpoint: &Checkpoint, cfg: &Hy4FlashConfig) -> Result<()> {
    require_fp8_for_spark(cfg)?;
    if checkpoint.view.as_ref().and_then(|view| view.companion()).is_some_and(|source| source.engram_fp8().is_some()) {
        bail!(SPARK_ENGRAM_UNSUPPORTED);
    }
    Ok(())
}

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_fixture;
#[cfg(test)]
mod tests;
