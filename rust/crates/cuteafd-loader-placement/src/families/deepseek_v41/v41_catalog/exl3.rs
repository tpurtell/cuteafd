//! DeepSeek V4.1 checkpoints quantized to EXL3 throughout: routed and shared experts, attention,
//! indexer, drafter and head. Their inventory is the official one with those matrices stored as
//! EXL3 modules; they carry no Engram tables, which come from a companion checkpoint.
use super::*;
use crate::formats::trellis_core::{read_projections, CoreContract, CoreProjection, CoreSplit, CoreWeightLayout};
use crate::plan::checkpoint::{companion::hub_source, Checkpoint, CheckpointTensor, CheckpointView, Companion, CoreView};

pub const FAMILY: &str = "deepseek_v41";
const TABLES: &str = "Engram tables (ENGRAM_MODEL_ID, ENGRAM_MODEL_REVISION)";
/// `attn.wo_a` is eight independent groups; EXL3 stores each as its own module.
const GROUPED: &str = ".attn.wo_a";
const GROUPS: usize = 8;

pub const SPARK_ENGRAM_UNSUPPORTED: &str = "ENGRAM_PLACEMENT=spark is unsupported for an EXL3 checkpoint: its Engram \
    tables come from a companion checkpoint that only the coordinator opens; use ENGRAM_PLACEMENT=local";

/// The checkpoint's names that differ from the official ones.
const RENAMED: [(&str, &str); 2] = [
    ("mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.embed.weight"),
    ("mtp.2.markov_head.markov_w2.weight", "mtp.2.markov_head.head.weight"),
];

/// Whether `config` is a V4.1 checkpoint quantized to EXL3.
pub fn is_v41_exl3(config: &serde_json::Value) -> bool {
    config["quantization_config"]["quant_method"] == "exl3"
        && crate::plan::checkpoint::header_policy::detect_family_id(config) == Some(FAMILY)
}

/// The official name of a tensor this inventory stores under another one.
pub fn official_name(name: &str) -> &str {
    RENAMED.iter().find(|(stored, _)| *stored == name).map_or(name, |(_, official)| official)
}

/// A stored tensor no serving path reads: the compressor's learned position table, which the
/// official checkpoint does not publish either.
pub fn unused_tensor(name: &str) -> bool { name.starts_with("layers.") && name.ends_with(".attn.compressor.ape") }

/// Drafter routers publish one bias; the official drafter's image-token bias is optional here.
fn optional_tensor(name: &str) -> bool { name.starts_with("mtp.") && name.ends_with(".ffn.gate.bias_vl") }

fn routed(name: &str) -> bool { name.contains(".ffn.experts.") }

fn engram_layers(config: &serde_json::Value) -> Vec<usize> {
    config["text_config"]["engram_layer_ids"].as_array().into_iter().flatten()
        .filter_map(|layer| layer.as_u64().map(|layer| layer as usize)).collect()
}

fn engram_tensor(layers: &[usize], name: &str, part: &str) -> bool {
    layers.iter().any(|layer| name.strip_prefix(&format!("layers.{layer}.engram.")).is_some_and(|rest| rest.starts_with(part)))
}

/// Whether `view` is an EXL3 checkpoint whose Engram source is still to be selected.
pub fn needs_engram_source(view: &CheckpointView) -> Result<bool> {
    Ok(is_v41_exl3(&view.config()?) && view.companion().is_none())
}

/// An EXL3 checkpoint's own Engram tables have no loader: every one so far takes them from another checkpoint.
fn refuse_own_tables(view: &CheckpointView) -> Result<()> {
    let layers = engram_layers(&view.config()?);
    let own = view.weight_map().and_then(|map| map.keys().find(|name| engram_tensor(&layers, name, "embed.")));
    ensure!(own.is_none(), "{}: an EXL3 checkpoint with its own Engram tables is unsupported ({})",
        view.snapshot().display(), own.map_or("", String::as_str));
    Ok(())
}

/// Select `view`'s Engram source. `explicit` is the snapshot the launcher resolved; without one an EXL3
/// checkpoint takes the pinned official checkpoint of its own hub cache. Any other checkpoint takes none.
pub fn with_engram_source(view: CheckpointView, explicit: Option<&Path>) -> Result<CheckpointView> {
    if !needs_engram_source(&view)? {
        ensure!(explicit.is_none(), "{} takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION",
            view.snapshot().display());
        return Ok(view);
    }
    refuse_own_tables(&view)?;
    let layers = engram_layers(&view.config()?);
    let snapshot = match explicit {
        Some(snapshot) => snapshot.to_path_buf(),
        None => default_engram_snapshot(view.snapshot())?,
    };
    let companion = Companion::open(&snapshot, TABLES,
        |name| engram_tensor(&layers, name, "embed.") || engram_tensor(&layers, name, "wkv."))?;
    view.with_companion(companion, |name| engram_tensor(&layers, name, "wkv."))
}

/// One stored tensor, read by position.
struct Stored { file: File, offset: u64, meta: SafetensorsTensorMetadata }
impl Stored {
    fn open(path: &Path, name: &str, dtype: DType) -> Result<Self> {
        let meta = cuteafd_loader_io::read_safetensors_metadata(path)?.into_iter().find(|meta| meta.name == name)
            .with_context(|| format!("{} lacks {name}", path.display()))?;
        let width = if dtype == DType::F16 { 2 } else { 1 };
        let bytes = meta.shape.iter().try_fold(width, |bytes: usize, &side| bytes.checked_mul(side));
        ensure!(meta.dtype == dtype && meta.shape.len() == 2 && bytes == Some(meta.byte_length as usize),
            "{name} in {} is {:?} {:?} in {} bytes", path.display(), meta.dtype, meta.shape, meta.byte_length);
        Ok(Self { file: File::open(path)?, offset: meta.byte_offset, meta })
    }
    fn read(&self, start: usize, bytes: usize) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let mut out = vec![0; bytes];
        self.file.read_exact_at(&mut out, self.offset + start as u64).with_context(|| format!("reading {}", self.meta.name))?;
        Ok(out)
    }
}

/// E4M3 without infinities; its one NaN code per sign is refused.
fn e4m3(code: u8) -> Option<f64> {
    let (exponent, fraction) = (i32::from(code >> 3 & 15), f64::from(code & 7));
    if code & 0x7f == 0x7f { return None; }
    let magnitude = if exponent == 0 { fraction / 8.0 * 2f64.powi(-6) } else { (1.0 + fraction / 8.0) * 2f64.powi(exponent - 7) };
    Some(if code & 0x80 == 0 { magnitude } else { -magnitude })
}

fn f16(bits: u16) -> Option<f64> {
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    if exponent == 31 { return None; }
    let magnitude = if exponent == 0 { fraction * 2f64.powi(-24) } else { (1.0 + fraction / 1024.0) * 2f64.powi(exponent - 15) };
    Some(if bits & 0x8000 == 0 { magnitude } else { -magnitude })
}

/// Whether `stored` is `value` rounded to F16, subnormals flushed or not.
fn rounds_to(value: f64, stored: f64) -> bool {
    (value - stored).abs() <= (value.abs() * 2f64.powi(-11)).max(2f64.powi(-25))
        || stored == 0.0 && value.abs() < 2f64.powi(-14)
}

/// The quantization stores its Engram projections in F16 and this build runs the source's FP8 ones: both must be
/// the same matrix. Reads both, about 0.9 GB.
pub fn check_engram_projections(view: &CheckpointView) -> Result<()> {
    use rayon::prelude::*;
    const BLOCK: usize = 32;
    let Some(companion) = view.companion() else { return Ok(()) };
    for (name, shard) in view.replaced() {
        let scale = format!("{}.scale", name.strip_suffix(".weight").with_context(|| format!("{name} is not a projection"))?);
        let source = |name: &str, dtype| Stored::open(Path::new(companion.tensors().get(name)
            .with_context(|| format!("{} lacks {name}", companion.label()))?), name, dtype);
        let (own, weight, scale) = (Stored::open(&view.snapshot().join(shard), name, DType::F16)?,
            source(name, DType::F8E4M3)?, source(&scale, DType::F8E8M0)?);
        let [rows, columns] = weight.meta.shape[..] else { unreachable!("opened as a matrix") };
        ensure!(own.meta.shape == weight.meta.shape && rows % BLOCK == 0 && columns % BLOCK == 0
            && scale.meta.shape == [rows / BLOCK, columns / BLOCK], "{name}: shapes {:?}, {:?} and {:?} differ from one projection",
            own.meta.shape, weight.meta.shape, scale.meta.shape);
        let blocks = columns / BLOCK;
        (0..rows / BLOCK).into_par_iter().try_for_each(|block| -> Result<()> {
            let own = own.read(block * BLOCK * columns * 2, BLOCK * columns * 2)?;
            let weight = weight.read(block * BLOCK * columns, BLOCK * columns)?;
            let scales = scale.read(block * blocks, blocks)?.into_iter().map(|code|
                (code != 255).then(|| 2f64.powi(i32::from(code) - 127))).collect::<Vec<_>>();
            for (index, (stored, &code)) in own.chunks_exact(2).zip(&weight).enumerate() {
                let value = e4m3(code).zip(scales[index % columns / BLOCK]).map(|(value, scale)| value * scale);
                let stored = f16(u16::from_le_bytes([stored[0], stored[1]]));
                ensure!(value.zip(stored).is_some_and(|(value, stored)| rounds_to(value, stored)),
                    "{TABLES}: {name}[{}, {}] is {stored:?} in {} but {value:?} in {}; this checkpoint was not quantized with that \
                    source", block * BLOCK + index / columns, index % columns, view.snapshot().display(), companion.label());
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn default_engram_snapshot(checkpoint: &Path) -> Result<PathBuf> {
    // A hub snapshot is HF_HOME/hub/models--ORG--NAME/snapshots/REVISION.
    let home = hub_source(checkpoint).and_then(|_| checkpoint.ancestors().nth(4)).map(Path::to_path_buf);
    resolve_engram_snapshot(None, None, home.as_deref())
}

/// The downloaded snapshot `ENGRAM_MODEL_ID` and `ENGRAM_MODEL_REVISION` name. The pinned revision
/// belongs to the default model only; another model without a revision takes its `main`.
pub fn resolve_engram_snapshot(model: Option<&str>, revision: Option<&str>, hf_home: Option<&Path>) -> Result<PathBuf> {
    use cuteafd_core::launch_settings::{V41_ENGRAM, V41_ENGRAM_REVISION};
    let model = model.unwrap_or(V41_ENGRAM);
    let revision = revision.or((model == V41_ENGRAM).then_some(V41_ENGRAM_REVISION));
    cuteafd_loader_io::resolve_snapshot_at_revision(model, hf_home, revision)
        .and_then(|found| found.snapshot_path.context("no such snapshot"))
        .with_context(|| format!("{TABLES}: {model}{} is not downloaded; run `nest hf download {model}{}`",
            revision.map_or(String::new(), |r| format!("@{r}")), revision.map_or(String::new(), |r| format!(" --revision {r}"))))
}

/// The V4.1 configuration of an EXL3 checkpoint: the official contract it declares it was
/// quantized from, with the table storage of its Engram source.
fn exl3_config(config: &serde_json::Value, companion: Option<&Companion>) -> Result<OfficialV41Config> {
    let mut official = config.clone();
    let original = official["quantization_config"]["original_quantization_config"].take();
    ensure!(original.is_object(), "V4.1 EXL3 needs quantization_config.original_quantization_config, the official \
        checkpoint's own quantization");
    official["quantization_config"] = original;
    let own = OfficialV41Config::from_json(&serde_json::to_vec(&official)?)?;
    match companion {
        Some(companion) => {
            let source = read_official_v41_config(companion.snapshot())
                .with_context(|| format!("{TABLES}: {} is not an official V4.1 checkpoint", companion.label()))?;
            Ok(own.with_engram_of(&source))
        }
        None => Ok(own),
    }
}

/// Open any V4.1 checkpoint for a coordinator, with the Engram source `engram` (see
/// [`with_engram_source`]).
pub fn open_v41_catalog(snapshot: &Path, engram: Option<&Path>) -> Result<OfficialV41Catalog> {
    let view = with_engram_source(CheckpointView::select(snapshot, CoreView::Original)?, engram)?;
    if !is_v41_exl3(&view.config()?) { return read_official_v41_role_catalog(snapshot, "full catalog", |_| true); }
    read_v41_exl3_catalog(&Checkpoint::open_view_for_role(&view, "full catalog", |_| true)?)
}

pub(super) fn open_spark_catalog(snapshot: &Path, role: &str) -> Result<OfficialV41Catalog> {
    let view = CheckpointView::select(snapshot, CoreView::Original)?;
    // The checkpoint's module map also lists the drafter's experts, so their headers are read and checked too.
    let checkpoint = Checkpoint::open_view_for_spark_role(&view, role, routed)?;
    let config = exl3_config(&checkpoint.config, None)?;
    let manifest = admit_routed_tiers(&view, &config, &checkpoint, true)?;
    let tensors = checkpoint.tensors.into_iter().filter(|tensor| tensor.meta.name.starts_with("layers."))
        .map(|tensor| V41Tensor { shard: tensor.shard, metadata: tensor.meta, placement: V41TensorPlacement::BackboneExl3 })
        .collect();
    Ok(catalog(view, config, tensors, manifest, BTreeMap::new()))
}

/// A role that reads only tensors an EXL3 checkpoint stores as the official one does, such as the vision tower:
/// opens just their shards and needs no Engram source. A role that needs a quantized matrix is refused.
pub(super) fn open_native_role(snapshot: &Path, role: &str, needed: impl Fn(&str) -> bool) -> Result<OfficialV41Catalog> {
    let view = CheckpointView::select(snapshot, CoreView::Original)?;
    let checkpoint = Checkpoint::open_view_for_spark_role(&view, role, |name| needed(official_name(name)))?;
    ensure!(checkpoint.missing_shards.is_empty(), "{role} needs readable shards: {:?}", checkpoint.missing_shards);
    let config = exl3_config(&checkpoint.config, None)?;
    let mut expected = expected_tensors()?;
    expected.retain(|name, _| needed(name));
    let mut tensors = Vec::with_capacity(expected.len());
    for CheckpointTensor { shard, meta } in &checkpoint.tensors {
        let Some(spec) = expected.remove(official_name(&meta.name)) else { continue };
        validate_tensor(meta, &stored_as(&spec, meta))?;
        let metadata = SafetensorsTensorMetadata { name: official_name(&meta.name).to_owned(), ..meta.clone() };
        tensors.push(V41Tensor { shard: shard.clone(), placement: v41_tensor_placement(&metadata.name), metadata });
    }
    ensure!(expected.is_empty(), "{role}: this EXL3 checkpoint does not store {} as the official one does",
        expected.keys().take(8).map(String::as_str).collect::<Vec<_>>().join(", "));
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog { snapshot: view.snapshot().to_path_buf(), source: CatalogSource::Selected(view),
        reader: Default::default(), exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed, experts: v41_routed_shape(&config), config: Some(config),
        tensors, exl3: None, exl3_core: Default::default(), nvfp4: None, fp8: None })
}

/// The one place that admits routed-expert storage: codebook, widths and the package tiers of the
/// target and of the drafter.
fn admit_routed_tiers(view: &CheckpointView, config: &OfficialV41Config, checkpoint: &Checkpoint, spark: bool)
    -> Result<crate::V41Exl3Manifest> {
    use crate::families::deepseek_v41::v41_exl3::{read_deepseek_v4_exl3_manifest_view_checked,
        read_deepseek_v4_exl3_spark_manifest_view_checked};
    let headers = checkpoint.tensors.iter().map(|tensor| &tensor.meta);
    let shape = RoutedExpertShape { draft_stages: 0, draft_experts: 0, ..v41_routed_shape(config) };
    if spark { read_deepseek_v4_exl3_spark_manifest_view_checked(view, shape, headers, &[], None) }
    else { read_deepseek_v4_exl3_manifest_view_checked(view, shape, headers, &[], None) }
}

/// The official matrices EXL3 stores as modules: stem -> `[outputs, inputs]`.
fn module_shapes(expected: &BTreeMap<String, ExpectedTensor>) -> BTreeMap<String, Vec<usize>> {
    let mut modules = BTreeMap::new();
    for (name, tensor) in expected {
        let Some(stem) = name.strip_suffix(".weight") else { continue };
        if routed(name) || name.contains(".engram.") || tensor.dtype != DType::F8E4M3 && stem != "head" { continue; }
        if stem.ends_with(GROUPED) {
            // The official matrix stacks the groups' outputs over each group's own inputs.
            for group in 0..GROUPS {
                modules.insert(format!("{stem}.slice.{group}"), vec![tensor.shape[0] / GROUPS, tensor.shape[1]]);
            }
        } else {
            modules.insert(stem.to_owned(), tensor.shape.clone());
        }
    }
    modules
}

/// How two RTX split a core module: the shared experts run in halves, every other module whole on
/// its layer's GPU.
fn module_contract(stem: &str) -> CoreContract {
    let split = if !stem.contains(".ffn.shared_experts.") { CoreSplit::Whole }
        else if stem.ends_with(".w2") { CoreSplit::Input } else { CoreSplit::Output };
    CoreContract { family: "DeepSeek V4.1", widths: &[3, 4, 5, 6, 8], split, padded_outputs: false,
        view_varying: false }
}

/// What the loader converts F16 tensor `name` to: router biases to F32, matrices to BF16. Nothing converts the
/// vision tower, the hyper-connections or any other tensor.
fn f16_runs_as(name: &str) -> Option<DType> {
    if name.ends_with(".ffn.gate.bias") || name.ends_with(".ffn.gate.bias_vl") { Some(DType::F32) }
    else if name.ends_with(".weight") && !name.starts_with("vision.") && !name.starts_with("aligner.") { Some(DType::Bf16) }
    else { None }
}

/// Auxiliary matrices and router biases may be stored in F16; they run in the official dtype.
fn stored_as(official: &ExpectedTensor, actual: &SafetensorsTensorMetadata) -> ExpectedTensor {
    let mut spec = official.clone();
    if actual.dtype == DType::F16 && f16_runs_as(&actual.name).as_ref() == Some(&official.dtype) {
        spec.bytes = spec.bytes / if official.dtype == DType::F32 { 2 } else { 1 };
        spec.dtype = DType::F16;
    }
    spec
}

/// The dtype a stored tensor is resident in: F16 router biases run in F32 and F16 matrices in BF16,
/// as the official checkpoint stores them. An EXL3 module's own vectors stay F16.
pub fn resident_dtype(tensor: &SafetensorsTensorMetadata) -> DType {
    match &tensor.dtype {
        DType::F16 => f16_runs_as(&tensor.name).unwrap_or(DType::F16),
        stored => stored.clone(),
    }
}

/// Resident bytes of one tensor outside the EXL3 modules.
pub fn resident_bytes(tensor: &SafetensorsTensorMetadata) -> u64 {
    tensor.byte_length * if tensor.dtype == DType::F16 && resident_dtype(tensor) == DType::F32 { 2 } else { 1 }
}

/// The modules that store matrix `stem`: itself, or the groups of a grouped projection. None when
/// the checkpoint stores it natively.
pub fn core_modules<'a>(core: &'a BTreeMap<String, CoreProjection>, stem: &str) -> Vec<&'a CoreProjection> {
    core.get(stem).into_iter().chain((0..GROUPS).filter_map(|group| core.get(&format!("{stem}.slice.{group}")))).collect()
}

/// Final device layout of one module on `rank` of `ranks`. Only a half is input-sharded: programs of a
/// whole module are exported for the output side.
pub fn core_layout(projection: &CoreProjection, rank: usize, ranks: usize) -> Result<CoreWeightLayout> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let side = if ranks == 2 && projection.split == CoreSplit::Input { TrellisSide::Input } else { TrellisSide::Output };
    if projection.stem == "head" && ranks == 2 { CoreWeightLayout::output_shard(projection, rank) }
    else { CoreWeightLayout::new(projection, side, rank, ranks) }
}

/// The coordinator's catalog of an opened EXL3 checkpoint: every stored tensor is a routed
/// projection, an EXL3 core module, an official tensor, or named as unused.
pub fn read_v41_exl3_catalog(checkpoint: &Checkpoint) -> Result<OfficialV41Catalog> {
    let view = checkpoint.view.as_ref().context("a V4.1 EXL3 catalog needs a selected checkpoint view")?;
    if view.companion().is_none() { refuse_own_tables(view)?; }
    let companion = view.companion().with_context(|| format!("{TABLES}: this checkpoint stores none and no source was selected"))?;
    ensure!(checkpoint.missing_shards.is_empty(), "V4.1 EXL3 catalog needs readable shards: {:?}", checkpoint.missing_shards);
    let config = exl3_config(&checkpoint.config, Some(companion))?;
    let mut expected = expected_tensors()?;
    if config.strided_engram() { strided_engram_tensors(&mut expected, &config)?; }
    let shapes = module_shapes(&expected);
    let core = read_projections(checkpoint, &shapes, |name| !routed(name), |stem| shapes.contains_key(stem).then(|| module_contract(stem)))?;
    for (stem, shape) in &shapes {
        ensure!(core.contains_key(stem), "missing EXL3 module {stem} {shape:?}");
    }
    let mut expected: BTreeMap<String, ExpectedTensor> = expected.into_iter().filter(|(name, _)| {
        let stem = name.strip_suffix(".weight").or_else(|| name.strip_suffix(".scale")).unwrap_or(name);
        !routed(name) && !shapes.contains_key(stem) && !stem.ends_with(GROUPED)
    }).collect();
    let manifest = admit_routed_tiers(view, &config, checkpoint, false)?;
    ensure!(manifest.experts.draft_stages == config.text().num_nextn_predict_layers
        && manifest.experts.draft_experts == config.text().dspark_n_routed_experts,
        "EXL3 drafter stores {} stages of {} routed experts, the configuration {} of {}", manifest.experts.draft_stages,
        manifest.experts.draft_experts, config.text().num_nextn_predict_layers, config.text().dspark_n_routed_experts);
    let mut tensors = Vec::with_capacity(checkpoint.tensors.len());
    for CheckpointTensor { shard, meta } in &checkpoint.tensors {
        let (stem, _) = crate::plan::format::split_stem(&meta.name);
        let mut metadata = meta.clone();
        let placement = if let Some(projection) = manifest.projections.get(stem) {
            projection.validate_tensor(meta)?;
            if meta.name.starts_with("mtp.") { V41TensorPlacement::CoordinatorRtx } else { V41TensorPlacement::BackboneExl3 }
        } else if core.contains_key(stem) {
            V41TensorPlacement::CoordinatorRtx
        } else if unused_tensor(&meta.name) {
            continue;
        } else {
            metadata.name = official_name(&meta.name).to_owned();
            let spec = expected.remove(&metadata.name)
                .with_context(|| format!("unexpected checkpoint tensor {}", meta.name))?;
            validate_tensor(meta, &stored_as(&spec, meta))?;
            v41_tensor_placement(&metadata.name)
        };
        tensors.push(V41Tensor { shard: shard.clone(), metadata, placement });
    }
    expected.retain(|name, _| !optional_tensor(name));
    ensure!(expected.is_empty(), "checkpoint lacks {} official tensors: {}", expected.len(),
        expected.keys().take(8).map(String::as_str).collect::<Vec<_>>().join(", "));
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(catalog(view.clone(), config, tensors, manifest, core))
}

fn catalog(view: CheckpointView, config: OfficialV41Config, tensors: Vec<V41Tensor>, manifest: crate::V41Exl3Manifest,
    core: BTreeMap<String, CoreProjection>) -> OfficialV41Catalog {
    OfficialV41Catalog { snapshot: view.snapshot().to_path_buf(), source: CatalogSource::Selected(view),
        reader: Default::default(), exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed, experts: manifest.experts, config: Some(config),
        tensors, exl3: Some(manifest), exl3_core: core, nvfp4: None, fp8: None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::testing::{write_safetensors, write_v41_engram_source, write_v41_exl3_hub, v41_exl3_shard, v41_exl3_tensors, Tensor,
        V41_EXL3_MAX, V41_EXL3_MIN};

    /// Replace one shard of a fixture by `edit`ed tensors and index the result.
    fn edit_shard(snapshot: &Path, shard: &str, quant: crate::plan::testing::V41Exl3Quant, edit: impl Fn(&mut Vec<Tensor>)) {
        let index = snapshot.join("model.safetensors.index.json");
        let mut value: serde_json::Value = serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
        let map = value["weight_map"].as_object_mut().unwrap();
        let mut tensors = v41_exl3_tensors(quant).into_iter().filter(|(name, ..)| v41_exl3_shard(name) == shard).collect::<Vec<_>>();
        map.retain(|_, at| at != shard);
        edit(&mut tensors);
        for (name, ..) in &tensors { map.insert(name.clone(), shard.into()); }
        std::fs::remove_file(&index).unwrap();
        std::fs::write(&index, serde_json::to_vec(&value).unwrap()).unwrap();
        std::fs::remove_file(snapshot.join(shard)).unwrap();
        write_safetensors(&snapshot.join(shard), &tensors);
    }
    const REST: &str = "model-00041-of-00041.safetensors";

    #[test]
    fn full_exl3_inventory_takes_tables_from_the_pinned_source() {
        for (quant, tiers) in [(V41_EXL3_MIN, [25, 3]), (V41_EXL3_MAX, [25, 3])] {
            let home = tempfile::tempdir().unwrap();
            let snapshot = write_v41_exl3_hub(home.path(), quant);
            let catalog = read_official_v41_catalog(&snapshot).unwrap();
            let manifest = catalog.exl3().unwrap();
            assert_eq!(manifest.decoder_tiers(), tiers);
            assert_eq!(manifest.draft_decoder_tiers(), [3, 4]);
            assert_eq!((manifest.experts.draft_stages, manifest.experts.draft_experts), (3, 128));
            // 40 layers of wq_a, wq_b, wkv, wo_b, 8 x wo_a and 3 shared; 3 such drafter stages; 8
            // index heads; main_proj; the head.
            assert_eq!(catalog.exl3_core().len(), 43 * 15 + 8 + 2);
            assert_eq!(catalog.exl3_core()["head"].width(), 6);
            assert_eq!(catalog.exl3_core()["layers.3.attn.wo_a.slice.7"].shape, [1024, 4096]);
            assert_eq!(catalog.engram_row_bytes().unwrap(), 264);
            let companion = catalog.selected_view().unwrap().companion().unwrap();
            assert_eq!(companion.id(), Some(cuteafd_core::launch_settings::V41_ENGRAM));
            assert_eq!(companion.revision(), Some(cuteafd_core::launch_settings::V41_ENGRAM_REVISION));
            assert_eq!(companion.tensors().len(), 8);
            // Tables and their projection come from the source, the routing weights from the quant.
            for (name, from_source) in [("layers.1.engram.embed.weight", true), ("layers.14.engram.wkv.weight", true),
                ("layers.14.engram.wkv.scale", true), ("layers.1.engram.q_weight", false)] {
                let tensor = catalog.tensor(name).unwrap();
                assert_eq!(snapshot.join(&tensor.shard).starts_with(companion.snapshot()), from_source, "{name}");
            }
            assert_eq!(catalog.tensor("layers.1.engram.wkv.weight").unwrap().metadata.dtype, DType::F8E4M3);
            assert_eq!(catalog.tensor("mtp.2.markov_head.embed.weight").unwrap().metadata.dtype, DType::Bf16);
            assert_eq!(catalog.tensor("mtp.2.markov_head.head.weight").unwrap().metadata.dtype, DType::F16);
            assert!(catalog.tensor("mtp.0.ffn.gate.bias_vl").is_err());
            assert!(catalog.tensor("layers.2.attn.compressor.ape").is_err());
            let mut target = read_official_v41_catalog(&snapshot).unwrap();
            target.retain_non_draft(|name| !name.starts_with("mtp.")).unwrap();
            assert_eq!(target.exl3_core().len(), 40 * 15 + 8 + 1);
            let target = target.exl3().unwrap();
            assert_eq!((target.decoder_tiers(), &target.draft_decoder_tiers), (&tiers[..], &None));
            assert_eq!((target.experts.draft_stages, target.experts.draft_experts), (0, 0));
            // A worker reads its experts without the tables or the other shards.
            let spark = read_official_v41_spark_catalog(&snapshot, 0, 2).unwrap();
            assert_eq!(spark.tensors().len(), 40 * 384 * 3 * 4);
            assert_eq!(spark.exl3().unwrap().decoder_tiers(), tiers);
            assert!(read_official_v41_engram_catalog(&snapshot).unwrap_err().to_string().contains("ENGRAM_PLACEMENT=spark"));
        }
    }

    #[test]
    fn full_exl3_inventory_names_what_it_refuses() {
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        let error = || format!("{:#}", read_official_v41_catalog(&snapshot).unwrap_err());
        type Edit = fn(&mut Vec<Tensor>);
        let cases: [(Edit, &str); 10] = [
            (|t| t.push(("vision.surprise.weight".into(), "BF16", vec![4])), "unexpected checkpoint tensor vision.surprise.weight"),
            (|t| t.retain(|(name, ..)| name != "norm.weight"), "lacks 1 official tensors: norm.weight"),
            (|t| t.retain(|(name, ..)| !name.starts_with("head.")), "missing EXL3 module head"),
            (|t| t.iter_mut().find(|(name, ..)| name == "norm.weight").unwrap().1 = "F32", "norm.weight dtype mismatch"),
            (|t| t.iter_mut().find(|(name, ..)| name == "mtp.1.ffn.gate.bias").unwrap().2 = vec![127], "mtp.1.ffn.gate.bias shape mismatch"),
            (|t| t.retain(|(name, ..)| name != "mtp.0.ffn.gate.bias"), "lacks 1 official tensors: mtp.0.ffn.gate.bias"),
            (|t| t.push(("mtp.0.ffn.gate.bias_vl".into(), "F32", vec![128])), ""),
            // Nothing converts these from F16.
            (|t| t.iter_mut().find(|(name, ..)| name == "mtp.0.hc_attn_base").unwrap().1 = "F16", "mtp.0.hc_attn_base dtype mismatch"),
            (|t| t.iter_mut().find(|(name, ..)| name == "mtp.0.attn.attn_sink").unwrap().1 = "F16", "mtp.0.attn.attn_sink dtype mismatch"),
            (|t| t.iter_mut().find(|(name, ..)| name == "aligner.w1.weight").unwrap().1 = "F16", "aligner.w1.weight dtype mismatch"),
        ];
        for (edit, expected) in cases {
            edit_shard(&snapshot, REST, V41_EXL3_MAX, edit);
            if expected.is_empty() { read_official_v41_catalog(&snapshot).unwrap(); }
            else { assert!(error().contains(expected), "{expected}: {}", error()); }
        }
        edit_shard(&snapshot, REST, V41_EXL3_MAX, |_| ());
        // The target's image-token router bias is not optional.
        edit_shard(&snapshot, "model-00008-of-00041.safetensors", V41_EXL3_MAX, |t| t.retain(|(name, ..)| !name.ends_with(".bias_vl")));
        assert!(error().contains("layers.7.ffn.gate.bias_vl"), "{}", error());
        // It may be stored in F16, and then takes twice its stored bytes.
        edit_shard(&snapshot, "model-00008-of-00041.safetensors", V41_EXL3_MAX, |t| for tensor in t.iter_mut() {
            if tensor.0.ends_with(".gate.bias_vl") { tensor.1 = "F16"; }
        });
        let catalog = read_official_v41_catalog(&snapshot).unwrap();
        let bias = &catalog.tensor("layers.7.ffn.gate.bias_vl").unwrap().metadata;
        assert_eq!((&bias.dtype, resident_dtype(bias), bias.byte_length, resident_bytes(bias)), (&DType::F16, DType::F32, 768, 1536));
    }

    #[test]
    fn engram_projections_must_be_the_quantized_ones() {
        use std::os::unix::fs::FileExt;
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        let view = with_engram_source(CheckpointView::select(&snapshot, CoreView::Original).unwrap(), None).unwrap();
        assert_eq!(view.replaced().keys().collect::<Vec<_>>(), ["layers.1.engram.wkv.weight", "layers.14.engram.wkv.weight"]);
        let name = "layers.14.engram.wkv.weight";
        let source = |name: &str| Path::new(&view.companion().unwrap().tensors()[name]).to_path_buf();
        let write = |path: &Path, name: &str, at: u64, bytes: &[u8]| {
            let meta = cuteafd_loader_io::read_safetensors_metadata(path).unwrap().into_iter().find(|meta| meta.name == name).unwrap();
            std::fs::OpenOptions::new().write(true).open(path).unwrap().write_all_at(bytes, meta.byte_offset + at).unwrap();
        };
        check_engram_projections(&view).unwrap();
        // Row 33, column 70 lies in scale block (1, 2): -1.125 x 2^2.
        let at = 33 * 6144 + 70;
        write(&source(name), name, at, &[0xb9]);
        write(&source("layers.14.engram.wkv.scale"), "layers.14.engram.wkv.scale", 192 + 2, &[129]);
        let error = check_engram_projections(&view).unwrap_err().to_string();
        assert!(error.contains("layers.14.engram.wkv.weight[33, 70] is Some(0.0)") && error.contains("Some(-4.5)"), "{error}");
        let own = snapshot.join(&view.replaced()[name]);
        write(&own, name, at * 2, &0xc480u16.to_le_bytes());
        check_engram_projections(&view).unwrap();
        // One F16 step beside it is another value.
        write(&own, name, at * 2, &0xc481u16.to_le_bytes());
        assert!(check_engram_projections(&view).is_err());
        // A header that gives the matrix fewer bytes than its shape needs is refused before it is read.
        write(&own, name, at * 2, &0xc480u16.to_le_bytes());
        let mut header = vec![0; 8];
        let file = std::fs::OpenOptions::new().read(true).write(true).open(&own).unwrap();
        file.read_exact_at(&mut header, 0).unwrap();
        header = vec![0; u64::from_le_bytes(header.try_into().unwrap()) as usize];
        file.read_exact_at(&mut header, 8).unwrap();
        let mut entries: serde_json::Value = serde_json::from_slice(&header).unwrap();
        let end = entries[name]["data_offsets"][1].as_u64().unwrap();
        entries[name]["data_offsets"][1] = (end - 2).into();
        let mut short = serde_json::to_vec(&entries).unwrap();
        assert!(short.len() <= header.len());
        short.resize(header.len(), b' ');
        file.write_all_at(&short, 8).unwrap();
        let error = check_engram_projections(&view).unwrap_err().to_string();
        assert!(error.contains(name) && error.contains("bytes"), "{error}");
        assert!(rounds_to(2f64.powi(-15), 0.0) && !rounds_to(2f64.powi(-14), 0.0) && e4m3(0x7f).is_none() && f16(0x7c00).is_none());
    }

    /// The published checkpoints against the pinned source.
    #[test]
    #[ignore = "requires V4.1 EXL3 CUTEAFD_SNAPSHOT in a hub cache with its Engram source"]
    fn published_engram_projections_match_their_source() {
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_SNAPSHOT").unwrap());
        let view = with_engram_source(CheckpointView::select(&snapshot, CoreView::Original).unwrap(), None).unwrap();
        assert_eq!(view.replaced().len(), 2);
        check_engram_projections(&view).unwrap();
    }

    #[test]
    fn exl3_checkpoints_with_their_own_tables_are_refused_wherever_they_open() {
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        edit_shard(&snapshot, REST, V41_EXL3_MAX, |t| t.push(("layers.1.engram.embed.weight".into(), "F8_E4M3", vec![4, 256])));
        let view = CheckpointView::select(&snapshot, CoreView::Original).unwrap();
        let checkpoint = Checkpoint::open_view_for_role(&view, "full catalog", |_| true).unwrap();
        for error in [with_engram_source(view, None).unwrap_err(), read_v41_exl3_catalog(&checkpoint).unwrap_err()] {
            assert!(error.to_string().contains("its own Engram tables is unsupported (layers.1.engram.embed.weight)"), "{error:#}");
        }
    }

    #[test]
    fn engram_sources_separate_fingerprints_and_fail_by_name() {
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        let plain = CheckpointView::select(&snapshot, CoreView::Original).unwrap();
        let view = |engram: Option<&Path>| with_engram_source(plain.clone(), engram);
        let pinned = view(None).unwrap();
        let source = pinned.companion().unwrap().snapshot().to_path_buf();
        assert_eq!(view(Some(&source)).unwrap().fingerprint(), pinned.fingerprint(), "one source, one identity");
        let other = home.path().join("hub/models--someone--engram/snapshots/rev");
        write_v41_engram_source(&other);
        let other_view = view(Some(&other)).unwrap();
        let prints = [plain.fingerprint(), pinned.fingerprint(), other_view.fingerprint()];
        assert!(prints[0] != prints[1] && prints[1] != prints[2] && prints[0] != prints[2]);
        assert_ne!(pinned.companion().unwrap().digest(), other_view.companion().unwrap().digest());
        // Same repository and revision, other bytes.
        let shard = other.join("model-00048-of-00048.safetensors");
        std::fs::OpenOptions::new().append(true).open(&shard).unwrap().set_len(shard.metadata().unwrap().len() + 1).unwrap();
        assert_ne!(view(Some(&other)).unwrap().companion().unwrap().digest(), other_view.companion().unwrap().digest());

        std::fs::remove_file(source.join("model-00047-of-00048.safetensors")).unwrap();
        std::fs::remove_file(source.join("model-00048-of-00048.safetensors")).unwrap();
        let error = format!("{:#}", view(None).unwrap_err());
        assert!(error.contains("deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f477ea07125394e8be834696f6f9b13cfe lacks \
            model-00047-of-00048.safetensors and model-00048-of-00048.safetensors"), "{error}");
        std::fs::remove_dir_all(&source).unwrap();
        let error = format!("{:#}", view(None).unwrap_err());
        assert!(error.contains("ENGRAM_MODEL_ID") && error.contains("nest hf download"), "{error}");
    }

    #[test]
    fn official_checkpoints_take_no_engram_source() {
        let dir = tempfile::tempdir().unwrap();
        crate::plan::testing::write_v41_snapshot(dir.path());
        let plain = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let view = with_engram_source(plain.clone(), None).unwrap();
        assert!(view.companion().is_none());
        assert_eq!(view.fingerprint(), plain.fingerprint());
        let error = with_engram_source(plain, Some(dir.path())).unwrap_err().to_string();
        assert!(error.contains("takes no separate Engram tables"), "{error}");
    }
}
