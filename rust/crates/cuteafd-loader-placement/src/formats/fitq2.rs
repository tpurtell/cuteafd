//! FITQ 2.0 planning and executable staging descriptors by logical record.
//! Stored signs are bitsets. Each device projection owns native 16-bit F16 sign
//! vectors (`0x3c00`/`0xbc00`), plus FP32 row scales.
use super::{
    fitq2_jobs::{dense_units, exact_units, routed_units, staging_bytes},
    trellis_core::{CoreContract, CoreProjection, CoreSplit, CoreWeightLayout},
};
use crate::{
    plan::checkpoint::CheckpointView,
    push_load::builder::{Builder, Destination, Fitq2RoutedSigns},
    serving_capacity::WeightArenaLayout,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{tp_units::LayerShard, DType};
use cuteafd_loader_io::{
    formats::{
        dense_trellis::TrellisSide,
        exl3_contract::{mtp, routed},
        exl3_storage::{
            core_width, fitq_dense_code, fitq_fixed_factor, fitq_srow_header_bytes, tile_bytes,
            trellis_width, FITQ_Q4K6,
        },
        fitq2::{
            check_n64_major_geometry, check_slice, fitq2_marker_tile_bytes,
            slots::code_kind, tile_word_transform, Kind, Manifest, RaggedExpertShard,
            RaggedLayerSummary, Record, TileWordTransform,
            RAGGED_MAX_BLOCKS, RAGGED_MAX_OFFSET,
        },
    },
    Exl3Codebook, SafetensorsTensorMetadata,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::PathBuf,
};

mod binding;

pub use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;

/// Package selection and physical requests retained from admission through mount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RtxWorkspace {
    pub rows: usize,
    pub policy: crate::plan::fitq_decode::RoutedPrograms,
    pub requests: [usize; 2],
}

pub fn layers(view: &CheckpointView) -> Result<usize> {
    let cfg = view.config()?;
    let text = cfg.get("text_config").unwrap_or(&cfg);
    usize::try_from(
        text["num_hidden_layers"]
            .as_u64()
            .or_else(|| text["n_layers"].as_u64())
            .context("missing FITQ backbone layer count")?,
    )
    .context("invalid layer count")
}

/// Only active backbone matrices reach a family contract. Stored MTP tensors
/// remain addressable in the physical inventory and consume no model arena.
pub(super) fn core(
    view: &CheckpointView,
    manifest: &Manifest,
    expected: &BTreeMap<String, Vec<usize>>,
    select: impl Fn(&str) -> bool,
    contract: impl Fn(&str) -> Option<CoreContract>,
) -> Result<BTreeMap<String, CoreProjection>> {
    let count = layers(view)?;
    let mut result = BTreeMap::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { marker, .. } = &r.kind else {
            continue;
        };
        if mtp(name, count) || routed(name) || !select(name) {
            continue;
        }
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let c = contract(stem)
            .with_context(|| format!("{stem}: native keep-list forbids core quantization"))?;
        let shape = expected
            .get(&format!("{stem}.weight"))
            .or_else(|| expected.get(stem))
            .context("unknown FITQ core projection")?;
        ensure!(
            shape == &r.shape,
            "{name}: expected {shape:?}, found {:?}",
            r.shape
        );
        let bits = *marker as usize;
        ensure!(
            fitq_dense_code(bits),
            "{name}: unsupported FITQ core code"
        );
        c.validate_width(stem, core_width(bits))?;
        let projection = CoreProjection {
            stem: stem.to_owned(),
            bits,
            codebook: Exl3Codebook::FitqF32,
            shape: [r.shape[0], r.shape[1]],
            stored_outputs: r.shape[0],
            split: c.split,
            source_bytes: r.parts.values().map(|p| p.byte_length).sum(),
        };
        projection.resident_bytes(1)?;
        ensure!(
            result.insert(stem.to_owned(), projection).is_none(),
            "duplicate FITQ core {stem}"
        );
    }
    Ok(result)
}

fn add(total: &mut u64, n: u64) -> Result<()> {
    *total = total.checked_add(n).context("FITQ byte count overflow")?;
    Ok(())
}

/// FITQ 2.0 stored payload for one routed layer.
#[derive(Debug, Default, Eq, PartialEq)]
pub struct Layer {
    /// Code ids ordered by tile size, never the integer marker value.
    pub codes: Vec<usize>,
    /// Total stored bytes per marker, including all companions.
    pub bytes_by_code: BTreeMap<usize, u64>,
    pub trellis: u64,
    pub signs: u64,
    pub row_scales: u64,
    pub stored_bytes: u64,
}

fn charge(
    layer: &mut Layer,
    code: usize,
    field: &str,
    part: &SafetensorsTensorMetadata,
) -> Result<()> {
    let bytes = part.byte_length;
    let target = match field {
        "streams" => &mut layer.trellis,
        "s_row" => &mut layer.row_scales,
        "bits" | "out_signs" => &mut layer.signs,
        _ => anyhow::bail!("unexpected routed part {field}"),
    };
    add(target, bytes)?;
    add(layer.bytes_by_code.entry(code).or_default(), bytes)?;
    add(&mut layer.stored_bytes, bytes)
}

/// Live matrix data on a participating device, before arena alignment and
/// decoder-specific tables. The staged sign vectors are 16-bit values.
/// Sharing the disk bitset or activation transform does not alias the weight
/// layout's input-vector slots.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct MatrixBytes {
    pub tiles: u64,
    pub row_scales: u64,
    pub input_signs: u64,
    pub output_signs: u64,
}

impl MatrixBytes {
    fn accumulate(&mut self, local: &Self) -> Result<()> {
        add(&mut self.tiles, local.tiles)?;
        add(&mut self.row_scales, local.row_scales)?;
        add(&mut self.input_signs, local.input_signs)?;
        add(&mut self.output_signs, local.output_signs)
    }

    pub fn total(&self) -> Result<u64> {
        let mut sum = 0u64;
        add(&mut sum, self.tiles)?;
        add(&mut sum, self.row_scales)?;
        add(&mut sum, self.input_signs)?;
        add(&mut sum, self.output_signs)?;
        Ok(sum)
    }
}

/// Routed expert tile storage order in the resident device arena.
///
/// Both layouts occupy the exact same byte count (zero resident growth, no file-format change).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertTileOrder {
    /// FITQ 2.0 disk order `[K/16, N/16, W]`.
    #[default]
    InputMajor,
    /// Loader-restaged N64-major order `[N/64, K/16, 4, W]` (`#1060` / `DESIGN-lowbit.md`).
    /// Requires `local_n % 64 == 0` (fails closed, never pads).
    N64Major,
}

/// Per-tile load transform applied to a dense FITQ 2.0 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseTileTransform {
    /// Planar `[C][F]` words unchanged (`fq0p5`..`fq3p5`, `fq4p5`, `fq5`, `fq5p5`).
    Planar,
    /// Whole-word `FITQ2_FQ4_STAGED_ORDER` reorder (`fq4`, marker 4, `#1056`).
    Fq4StagedOrder,
    /// Whole-word `FITQ2_FQ6_STAGED_ORDER` interleave (`fq6`, marker 1046).
    Fq6StagedOrder,
    /// Row-major `u8 [N, K]` -> `#1056` MC n-order lane-order 16x16 tiles (`plain8`, marker 8).
    Plain8LaneOrder,
}

impl DenseTileTransform {
    pub fn from_marker(marker: u32) -> Result<Self> {
        let bits = marker as usize;
        ensure!(
            fitq_dense_code(bits),
            "unsupported dense FITQ 2.0 code marker {marker}"
        );
        Ok(match bits {
            8 => Self::Plain8LaneOrder,
            4 => Self::Fq4StagedOrder,
            FITQ_Q4K6 => Self::Fq6StagedOrder,
            _ => Self::Planar,
        })
    }
}

/// Per-tile word transform applied at load time to a routed FITQ 2.0 tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutedWordTransform {
    /// Planar `[C][F]` words verbatim (all sub-2-bit low codes `20050..20175`,
    /// `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4p5`, `fq5`, `fq5p5`).
    Planar,
    /// Whole-word `FITQ2_FQ4_STAGED_ORDER` reorder (`fq4`, marker 4, `#1056`).
    Fq4StagedOrder,
    /// Whole-word `FITQ2_FQ6_STAGED_ORDER` interleave (`fq6`, marker 1046).
    Fq6StagedOrder,
}

impl RoutedWordTransform {
    pub fn from_marker(marker: u32) -> Result<Self> {
        let t = tile_word_transform(marker)
            .with_context(|| format!("unsupported routed FITQ 2.0 marker {marker}"))?;
        Ok(match t {
            TileWordTransform::Planar => Self::Planar,
            TileWordTransform::Fq4StagedOrder => Self::Fq4StagedOrder,
            TileWordTransform::Fq6StagedOrder => Self::Fq6StagedOrder,
        })
    }

    pub const fn to_io(self) -> TileWordTransform {
        match self {
            Self::Planar => TileWordTransform::Planar,
            Self::Fq4StagedOrder => TileWordTransform::Fq4StagedOrder,
            Self::Fq6StagedOrder => TileWordTransform::Fq6StagedOrder,
        }
    }
}

/// How a routed EXL3 residency is laid out for its native programs.
///
/// - `Paired`: the two-tier programs of MCG and MUL1. Descriptors and rotation tables are strided `E x T`.
/// - `NativeSlots`: a full-menu MCG or MUL1 program. Each layer binds its own 1..=4 codes in
///   menu order while retaining the ordinary EXL3 descriptor and rotation stride `E x T`.
/// - `Slots`: the slot ABI, which every FITQ 2.0 layer binds (#1053, #1477). Tiers are the rank's own distinct
///   codes (1..=4, ascending tile bytes, every slot resident), descriptors `3 x E` and one `E`-row set of rotation
///   tables (`total_experts = E`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fitq2RoutedAbi {
    #[default]
    Paired,
    Slots,
    NativeSlots,
}

impl Fitq2RoutedAbi {
    pub fn is_paired(&self) -> bool {
        *self == Self::Paired
    }
}

/// The slot ABI's tiers of one layer: its distinct codes in ascending tile bytes (no empty sibling).
pub fn fitq2_slot_tiers(codes: &BTreeSet<usize>) -> Result<Vec<usize>> {
    use cuteafd_loader_io::formats::fitq2::slots::{ladder_index, SLOT_COUNT};
    ensure!(
        (1..=SLOT_COUNT).contains(&codes.len()),
        "FITQ 2.0 slot layers hold 1 to {SLOT_COUNT} distinct codes (got {codes:?})"
    );
    let mut ordered = codes
        .iter()
        .map(|&code| {
            let width = u32::try_from(code).ok().and_then(fitq2_marker_tile_bytes);
            match (ladder_index(code), width) {
                (Some(_), Some(width)) => Ok((width, code)),
                _ => bail!("unsupported FITQ 2.0 routed code marker {code}"),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ordered.sort_unstable();
    Ok(ordered.into_iter().map(|(_, code)| code).collect())
}

/// The routed codes of every backbone (non-MTP) routed layer, by layer prefix.
pub fn fitq2_layer_codes(view: &CheckpointView) -> Result<BTreeMap<String, BTreeSet<usize>>> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let count = layers(view)?;
    let mut codes = BTreeMap::<String, BTreeSet<usize>>::new();
    for (name, record) in &manifest.records {
        let Kind::Linear { marker, .. } = &record.kind else {
            continue;
        };
        if mtp(name, count) || !routed(name) {
            continue;
        }
        let (prefix, _) = name
            .split_once(".experts.")
            .with_context(|| format!("{name}: missing .experts. separator"))?;
        codes.entry(prefix.to_owned()).or_default().insert(*marker as usize);
    }
    Ok(codes)
}

/// The slot programs of a checkpoint's backbone layers (`gated`: the experts' activation).
pub fn fitq2_routed_programs(view: &CheckpointView, gated: bool) -> Result<SlotPrograms> {
    fitq2_routed_programs_of(&fitq2_layer_codes(view)?, gated)
}

/// The slot programs of these layers (name, routed codes): every layer holds 1..=4 codes, and one slot class
/// serves all of them. A code no slot kernel decodes (`plain8`) is refused by name, never mapped.
pub fn fitq2_routed_programs_of(codes: &BTreeMap<String, BTreeSet<usize>>, gated: bool) -> Result<SlotPrograms> {
    let mut all = BTreeSet::new();
    for (layer, codes) in codes {
        fitq2_slot_tiers(codes).with_context(|| layer.clone())?;
        all.extend(codes.iter().copied());
    }
    ensure!(!all.is_empty(), "FITQ 2.0 checkpoint has no routed codes");
    SlotPrograms::for_codes(all, gated).context("no FITQ 2.0 slot class holds every routed code")
}

/// Canonical Option-C `fitq2_routed_layout` manifest tag for `tile_order`.
pub const fn routed_layout_name(tile_order: ExpertTileOrder) -> &'static str {
    match tile_order {
        ExpertTileOrder::InputMajor => "option_c_input_major",
        ExpertTileOrder::N64Major => "option_c_n64_major",
    }
}

/// The exporter's record of a FITQ 2.0 slot-class binary (`v41_exl3.json` `fitq2_slots`, #1053),
/// parsed and checked the same way by placement and the runtime.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fitq2SlotsRecord {
    pub abi_version: u32,
    pub slot_count: usize,
    pub slot_class: String,
    /// The program's own menu of the class, in its kernel's order. The manifest's `bits` are the
    /// class's package menu, the same for every program of a package.
    pub menu: Vec<usize>,
    pub fitq_code_menu: u32,
    pub tile_order: ExpertTileOrder,
    /// The routed path the program serves (`SLOT_DISPATCH_PATHS`).
    pub path: String,
    /// Which of the two 16-bit decodes it is (`c6` or `generic`); no other path names one.
    #[serde(default)]
    pub kernel: Option<String>,
}

/// A checked slot-class binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotExport {
    /// The program's class, which is its package's: the export's `bits` name it.
    pub class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    pub kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel,
    pub tile_order: ExpertTileOrder,
}

impl Fitq2SlotsRecord {
    /// The `fitq2_slots` record of an export manifest, if it names one (absent or null: a two-tier program of
    /// another codebook).
    pub fn of(manifest: &serde_json::Value) -> Result<Option<Self>> {
        match manifest.get("fitq2_slots") {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(record) => Ok(Some(serde::Deserialize::deserialize(record)
                .context("invalid FITQ 2.0 fitq2_slots export record")?)),
        }
    }

    /// The checked slot export of a manifest, if it names one.
    pub fn export_of(manifest: &serde_json::Value) -> Result<Option<SlotExport>> {
        let Some(record) = Self::of(manifest)? else { return Ok(None) };
        let bits = manifest.get("bits").cloned().map(serde_json::from_value::<Vec<usize>>).transpose()
            .context("invalid FITQ 2.0 export bits")?.unwrap_or_default();
        let version = manifest.get("native_info_version").and_then(serde_json::Value::as_u64)
            .map(u32::try_from).transpose().context("invalid native_info_version")?;
        let text = |key: &str| manifest.get(key).and_then(serde_json::Value::as_str);
        record.export(&bits, version, text("activations"), text("fitq2_routed_layout")).map(Some)
    }

    /// The record's class and kernel, checked against this engine's slot ABI and against the export's own
    /// `bits`, `native_info_version`, `activations` and `fitq2_routed_layout`: the `bits` are the class's
    /// package menu, the menu is the kernel's, the activations are the path's, and the Option-C layout is
    /// the tile order's.
    pub fn export(&self, bits: &[usize], native_info_version: Option<u32>, activations: Option<&str>,
        routed_layout: Option<&str>) -> Result<SlotExport> {
        use cuteafd_loader_io::formats::fitq2::slots::{code_menu_mask, SlotClass, SlotKernel, SLOT_ABI_VERSION, SLOT_COUNT};
        let class = SlotClass::from_name(&self.slot_class)?;
        let kernel = SlotKernel::from_record(&self.path, self.kernel.as_deref())?;
        ensure!(self.abi_version == SLOT_ABI_VERSION && self.slot_count == SLOT_COUNT
            && native_info_version == Some(cuteafd_ffi::SLOT_NATIVE_INFO_VERSION),
            "FITQ 2.0 slot export ABI {} with {} slots and native_info_version {native_info_version:?} differs from \
             this engine's ABI {SLOT_ABI_VERSION} with {SLOT_COUNT} slots (version {})", self.abi_version,
            self.slot_count, cuteafd_ffi::SLOT_NATIVE_INFO_VERSION);
        ensure!(kernel.serves(class), "FITQ 2.0 slot class {} has no {kernel:?} program", class.name());
        if class.menu() != bits || self.menu != kernel.menu(class) || self.fitq_code_menu != kernel.menu_mask(class)
            || !code_menu_mask(&self.menu).is_ok_and(|mask| mask == self.fitq_code_menu)
        {
            bail!("FITQ 2.0 slot class {} {} export menu {:?} (bits {bits:?}, mask {:#x}) differs from this engine's class \
                menu {:?} (bits {:?}, mask {:#x})", class.name(), self.path, self.menu, self.fitq_code_menu,
                kernel.menu(class), class.menu(), kernel.menu_mask(class));
        }
        ensure!(if kernel.a8() { activations == Some("a8") } else { matches!(activations, None | Some("a16")) },
            "FITQ 2.0 slot export of path {:?} has activations {activations:?}", self.path);
        ensure!(routed_layout == Some(routed_layout_name(self.tile_order)),
            "FITQ 2.0 slot export tile order {:?} differs from its routed layout {routed_layout:?}", self.tile_order);
        Ok(SlotExport { class, kernel, tile_order: self.tile_order })
    }
}

/// The routed tiers of one layer on one rank, given the codes of the rank's own experts: those codes in ascending
/// tile bytes, all of the package's class.
pub fn slot_layer_tiers(slots: SlotPrograms, local_codes: &BTreeSet<usize>) -> Result<Vec<usize>> {
    let tiers = fitq2_slot_tiers(local_codes)?;
    ensure!(tiers.iter().all(|code| slots.class.codes().contains(code)),
        "FITQ 2.0 routed codes {tiers:?} leave the slot class {} menu", slots.class.name());
    Ok(tiers)
}

/// Check one routed export of a slot package (`v41_exl3.json`) against the runtime's record, menu and tile-order
/// rules ([`Fitq2SlotsRecord::export`]), and that its class is this package's. Which program a capacity runs is
/// [`RoutedPrograms::check_export`](crate::plan::fitq_decode::RoutedPrograms::check_export)'s to check.
pub fn check_slot_export(slots: SlotPrograms, manifest: &serde_json::Value) -> Result<SlotExport> {
    let class = slots.class;
    let found = Fitq2SlotsRecord::export_of(manifest)?.with_context(|| format!(
        "FITQ 2.0 slot class {} package export lacks its fitq2_slots record", class.name()))?;
    ensure!(found.class == class, "FITQ 2.0 slot export is class {}, but this checkpoint's codes need the class {} \
        package", found.class.name(), class.name());
    Ok(found)
}

/// Exact physical byte range of one manifest part inside its shard file.
/// Loaders read strictly by `PhysicalPart`, never by HF tensor suffix.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PhysicalPart {
    pub shard: String,
    pub tensor_name: String,
    pub byte_offset: u64,
    pub byte_length: u64,
}

impl PhysicalPart {
    pub fn from_record(record: &Record, field: &str) -> Result<Self> {
        let meta = record
            .parts
            .get(field)
            .with_context(|| format!("FITQ 2.0 record missing part {field:?}"))?;
        Ok(Self {
            shard: record.shard.clone(),
            tensor_name: meta.name.clone(),
            byte_offset: meta.byte_offset,
            byte_length: meta.byte_length,
        })
    }
}

fn serialize_trellis_side<S: serde::Serializer>(
    side: &TrellisSide,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_str(match side {
        TrellisSide::Output => "output",
        TrellisSide::Input => "input",
    })
}

/// Authoritative staged-weight layout descriptor for one dense FITQ 2.0 projection on one rank.
///
/// Shared by placement admission and daemon staging so every resident byte matches
/// [`CoreWeightLayout`] and [`WeightArenaLayout`] exactly (`other_bytes == 0`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DenseProjectionStaging {
    pub record_name: String,
    pub stem: String,
    pub marker: u32,
    pub tile_transform: DenseTileTransform,
    #[serde(serialize_with = "serialize_trellis_side")]
    pub side: TrellisSide,
    pub rank: usize,
    pub ranks: usize,
    pub global_shape: [usize; 2],
    pub local_shape: [usize; 2],
    pub input_range: Range<usize>,
    pub output_bands: Vec<Range<usize>>,
    pub sign_in_record: String,
    pub weights_part: PhysicalPart,
    pub s_row_part: PhysicalPart,
    pub out_signs_part: PhysicalPart,
    pub in_signs_part: PhysicalPart,
    pub tile_bytes: usize,
    pub tiles_bytes: usize,
    pub row_scales_bytes: usize,
    pub payload_bytes: usize,
    pub input_signs_bytes: usize,
    pub output_signs_bytes: usize,
    pub resident_bytes: usize,
    /// Host bytes of the staging ring when this projection is loaded alone; not resident. For a batch use
    /// [`dense_batch_peak_transient_bytes`].
    pub transient_staging_bytes: usize,
}

/// (K, N, sharded side, core width, native codebook) for one card.
pub type DenseProgramKey = (usize, usize, usize, usize, &'static str);

impl DenseProjectionStaging {
    pub fn program_key(&self) -> DenseProgramKey {
        let [n, k] = self.local_shape;
        let marker = self.marker as usize;
        let side = match self.side {
            TrellisSide::Output => 1,
            TrellisSide::Input => 2,
        };
        (k, n, side, core_width(marker), Exl3Codebook::FitqF32.native_name(marker))
    }

    pub fn arena_regions(&self) -> Vec<(String, usize)> {
        vec![
            (format!("{}.trellis", self.stem), self.payload_bytes),
            (format!("{}.suh", self.stem), self.input_signs_bytes),
            (format!("{}.svh", self.stem), self.output_signs_bytes),
        ]
    }

    pub fn matrix_bytes(&self) -> MatrixBytes {
        MatrixBytes {
            tiles: self.tiles_bytes as u64,
            row_scales: self.row_scales_bytes as u64,
            input_signs: self.input_signs_bytes as u64,
            output_signs: self.output_signs_bytes as u64,
        }
    }

    pub fn core_weight_layout(&self) -> CoreWeightLayout {
        CoreWeightLayout {
            stem: self.stem.clone(),
            side: self.side,
            rank: self.rank,
            ranks: self.ranks,
            shape: self.local_shape,
            bytes: self.resident_bytes,
            bits: self.marker as usize,
            codebook: Exl3Codebook::FitqF32,
        }
    }

    pub fn validate_against_core_layout(&self, layout: &CoreWeightLayout) -> Result<()> {
        ensure!(
            layout.stem == self.stem
                && layout.side == self.side
                && layout.rank == self.rank
                && layout.ranks == self.ranks
                && layout.shape == self.local_shape
                && layout.bits == self.marker as usize
                && layout.codebook == Exl3Codebook::FitqF32
                && layout.bytes == self.resident_bytes
                && layout.payload_bytes()? == self.payload_bytes,
            "{}: FITQ 2.0 dense staging descriptor differs from CoreWeightLayout",
            self.stem
        );
        Ok(())
    }
}

/// Which build option adds the programs of the dense codes in `markers`, if the build whose `dense_trellis_k6` family
/// record is `family` has none in one of them. The option names every code of `markers` a default build lacks.
pub fn dense_codes_hint(family: &serde_json::Value, markers: impl IntoIterator<Item = usize>) -> Option<String> {
    let codes = markers.into_iter().filter(|code| fitq_dense_code(*code) && !matches!(*code, 8 | FITQ_Q4K6))
        .collect::<BTreeSet<_>>();
    let built = |code: usize| family["row_policies"].as_array().is_some_and(|policies| policies.iter()
        .any(|policy| policy["codebook"] == Exl3Codebook::FitqF32.native_name(code)));
    if codes.iter().all(|&code| built(code)) { return None; }
    let mut names = codes.into_iter().filter_map(code_kind).collect::<Vec<_>>();
    names.sort_unstable();
    Some(format!("A build with CUTEAFD_FITQ_DENSE_CODES=\"{}\" has the programs of these codes", names.join(";")))
}

/// Build the exact staged-weight descriptor for one FITQ 2.0 dense linear record.
pub fn plan_dense_projection(
    manifest: &Manifest,
    record_name: &str,
    side: TrellisSide,
    rank: usize,
    ranks: usize,
    output_bands: Option<Vec<Range<usize>>>,
) -> Result<DenseProjectionStaging> {
    ensure!(
        matches!(ranks, 1 | 2) && rank < ranks,
        "FITQ 2.0 dense staging supports TP1 or TP2 (rank {rank}, world {ranks})"
    );
    let record = manifest
        .records
        .get(record_name)
        .with_context(|| format!("missing FITQ 2.0 dense record {record_name}"))?;
    let Kind::Linear { marker, sign_in } = &record.kind else {
        bail!("{record_name}: expected FITQ 2.0 linear record");
    };
    let [n, k] = record.shape.as_slice() else {
        bail!("{record_name}: invalid dense matrix shape {:?}", record.shape);
    };
    let (n, k) = (*n, *k);
    check_slice(n, k)?;
    let tile_transform = DenseTileTransform::from_marker(*marker)?;
    let (input_range, bands) = match (side, output_bands) {
        (TrellisSide::Output, Some(bands)) => {
            ensure!(!bands.is_empty(), "{record_name}: empty output bands");
            ensure!(
                bands
                    .iter()
                    .all(|b| !b.is_empty() && b.end <= n && b.start % 128 == 0 && b.end % 128 == 0)
                    && bands.windows(2).all(|w| w[0].end <= w[1].start),
                "{record_name}: invalid H128 output bands {bands:?}"
            );
            (0..k, bands)
        }
        (TrellisSide::Input, Some(_)) => {
            bail!("{record_name}: explicit output bands require TrellisSide::Output");
        }
        (TrellisSide::Output, None) => {
            ensure!(n % ranks == 0, "{record_name}: N={n} cannot split TP{ranks}");
            let local_n = n / ranks;
            (0..k, vec![rank * local_n..(rank + 1) * local_n])
        }
        (TrellisSide::Input, None) => {
            ensure!(k % ranks == 0, "{record_name}: K={k} cannot split TP{ranks}");
            let local_k = k / ranks;
            (rank * local_k..(rank + 1) * local_k, vec![0..n])
        }
    };
    let local_n: usize = bands.iter().map(|b| b.len()).sum();
    let local_k = input_range.len();
    check_slice(local_n, local_k)?;

    let weights_field = match tile_transform {
        DenseTileTransform::Plain8LaneOrder => "u8",
        DenseTileTransform::Planar
        | DenseTileTransform::Fq4StagedOrder
        | DenseTileTransform::Fq6StagedOrder => "streams",
    };
    let weights_part = PhysicalPart::from_record(record, weights_field)?;
    let s_row_part = PhysicalPart::from_record(record, "s_row")?;
    let out_signs_part = PhysicalPart::from_record(record, "out_signs")?;
    let sign_record = manifest
        .records
        .get(sign_in)
        .with_context(|| format!("{record_name}: missing sign_in record {sign_in}"))?;
    let in_signs_part = PhysicalPart::from_record(sign_record, "bits")?;

    let tbytes = tile_bytes(*marker as usize);
    let tiles_bytes = (local_k / 16)
        .checked_mul(local_n / 16)
        .and_then(|t| t.checked_mul(tbytes))
        .context("FITQ 2.0 dense tiles extent overflow")?;
    let row_scales_bytes = local_n
        .checked_mul(4)
        .context("FITQ 2.0 dense s_row extent overflow")?;
    let payload_bytes = tiles_bytes
        .checked_add(row_scales_bytes)
        .context("FITQ 2.0 dense payload extent overflow")?;
    let input_signs_bytes = local_k
        .checked_mul(2)
        .context("FITQ 2.0 dense suh extent overflow")?;
    let output_signs_bytes = local_n
        .checked_mul(2)
        .context("FITQ 2.0 dense svh extent overflow")?;
    let resident_bytes = payload_bytes
        .checked_add(input_signs_bytes)
        .and_then(|v| v.checked_add(output_signs_bytes))
        .context("FITQ 2.0 dense resident extent overflow")?;

    let stem = record_name
        .strip_suffix(".weight")
        .unwrap_or(record_name)
        .to_owned();
    let mut plan = DenseProjectionStaging {
        record_name: record_name.to_owned(),
        stem,
        marker: *marker,
        tile_transform,
        side,
        rank,
        ranks,
        global_shape: [n, k],
        local_shape: [local_n, local_k],
        input_range,
        output_bands: bands,
        sign_in_record: sign_in.clone(),
        weights_part,
        s_row_part,
        out_signs_part,
        in_signs_part,
        tile_bytes: tbytes,
        tiles_bytes,
        row_scales_bytes,
        payload_bytes,
        input_signs_bytes,
        output_signs_bytes,
        resident_bytes,
        transient_staging_bytes: 0,
    };
    plan.transient_staging_bytes = usize::try_from(dense_batch_peak_transient_bytes(
        std::slice::from_ref(&plan),
    )?)
    .context("FITQ 2.0 dense transient staging overflow")?;
    Ok(plan)
}

/// Plan staged dense FITQ 2.0 descriptors for every active core projection on `rank` of `ranks`. `widths` are the
/// program widths (`core_width`) the family runs; a matrix in another code is refused by name.
pub fn plan_dense_staging(
    view: &CheckpointView,
    expected: &BTreeMap<String, Vec<usize>>,
    widths: &'static [usize],
    rank: usize,
    ranks: usize,
    split: impl Fn(&str) -> Option<CoreSplit>,
) -> Result<Vec<DenseProjectionStaging>> {
    ensure!(
        matches!(ranks, 1 | 2) && rank < ranks,
        "FITQ 2.0 dense staging supports TP1 or TP2"
    );
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let projections = core(
        view,
        manifest,
        expected,
        |_| true,
        |stem| {
            split(stem).map(|split| CoreContract {
                family: "FITQ 2.0",
                widths,
                split,
                padded_outputs: false,
                view_varying: false,
            })
        },
    )?;
    let mut staged = Vec::with_capacity(projections.len());
    for (stem, p) in projections {
        let record_name = if manifest.records.contains_key(&format!("{stem}.weight")) {
            format!("{stem}.weight")
        } else {
            stem.clone()
        };
        let (eff_rank, eff_ranks, side) = match p.split {
            CoreSplit::Whole => (0, 1, TrellisSide::Output),
            CoreSplit::Output => (rank, ranks, TrellisSide::Output),
            CoreSplit::Input => (rank, ranks, TrellisSide::Input),
        };
        let plan = plan_dense_projection(manifest, &record_name, side, eff_rank, eff_ranks, None)
            .with_context(|| stem.clone())?;
        let core_layout = CoreWeightLayout::new(&p, side, eff_rank, eff_ranks)?;
        plan.validate_against_core_layout(&core_layout)?;
        staged.push(plan);
    }
    Ok(staged)
}

/// Exact single-arena layout covering every view of `projections`.
pub fn dense_staging_arena_layout(
    id: impl Into<String>,
    projections: &[DenseProjectionStaging],
) -> Result<WeightArenaLayout> {
    let regions = projections
        .iter()
        .flat_map(DenseProjectionStaging::arena_regions)
        .collect::<Vec<_>>();
    WeightArenaLayout::new(id, regions)
}

/// Authoritative staged-weight layout descriptor for one native `#1405` `plain8` (`rot_in=128, rot_out=64`)
/// dense projection (such as `kv_a_proj_with_mqa`) held whole on one coordinator card.
///
/// Stored in its native N64-major packed representation (`[N/64, K/16, 4, 256]` u8 tiles followed by
/// trailing FP32 `s_row[N]` in `<stem>.trellis`, plus F16 `suh[K]` in `<stem>.suh` and F16 `svh[N]`
/// in `<stem>.svh`). Never expands a persistent dense BF16 weight cache.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Plain8Rot64Staging {
    pub record_name: String,
    pub stem: String,
    pub shape: [usize; 2],
    pub sign_in_record: String,
    pub u8_part: PhysicalPart,
    pub s_row_part: PhysicalPart,
    pub out_signs_part: PhysicalPart,
    pub in_signs_part: PhysicalPart,
    pub tiles_bytes: usize,
    pub row_scales_bytes: usize,
    pub payload_bytes: usize,
    pub input_signs_bytes: usize,
    pub output_signs_bytes: usize,
    pub resident_bytes: usize,
    /// Bounded 64-row streaming staging host bytes (`2 * 64 * K` bytes for read + retile strip).
    pub transient_staging_bytes: usize,
}

impl Plain8Rot64Staging {
    pub fn arena_regions(&self) -> Vec<(String, usize)> {
        vec![
            (format!("{}.trellis", self.stem), self.payload_bytes),
            (format!("{}.suh", self.stem), self.input_signs_bytes),
            (format!("{}.svh", self.stem), self.output_signs_bytes),
        ]
    }

    pub fn matrix_bytes(&self) -> MatrixBytes {
        MatrixBytes {
            tiles: self.tiles_bytes as u64,
            row_scales: self.row_scales_bytes as u64,
            input_signs: self.input_signs_bytes as u64,
            output_signs: self.output_signs_bytes as u64,
        }
    }
}

/// Plan native `#1405` `plain8` (`rot_in=128, rot_out=64`) staging descriptors for every active
/// backbone [`Kind::Plain8Rot64`] record accepted by `select`.
pub fn plan_plain8_rot64_staging(
    view: &CheckpointView,
    select: impl Fn(&str) -> bool,
) -> Result<Vec<Plain8Rot64Staging>> {
    use cuteafd_loader_io::formats::fitq2::{
        plain8_rot64_payload_bytes, plain8_rot64_suh_bytes, plain8_rot64_svh_bytes,
        plain8_rot64_tiles_bytes, validate_plain8_rot64_geometry,
    };
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let count = layers(view)?;
    let mut staged = Vec::new();
    for (name, record) in &manifest.records {
        let Kind::Plain8Rot64 { sign_in } = &record.kind else {
            continue;
        };
        if mtp(name, count) || routed(name) || !select(name) {
            continue;
        }
        let &[n, k] = record.shape.as_slice() else {
            bail!("{name}: invalid plain8 rot_out=64 shape {:?}", record.shape);
        };
        validate_plain8_rot64_geometry(k, n).with_context(|| name.clone())?;
        let u8_part = PhysicalPart::from_record(record, "u8")?;
        let s_row_part = PhysicalPart::from_record(record, "s_row")?;
        let out_signs_part = PhysicalPart::from_record(record, "out_signs")?;
        let sign_record = manifest
            .records
            .get(sign_in)
            .with_context(|| format!("{name}: missing sign_in record {sign_in}"))?;
        let in_signs_part = PhysicalPart::from_record(sign_record, "bits")?;
        let tiles_bytes = plain8_rot64_tiles_bytes(k, n)?;
        let row_scales_bytes = n.checked_mul(4).context("plain8 rot64 s_row overflow")?;
        let payload_bytes = plain8_rot64_payload_bytes(k, n)?;
        let input_signs_bytes = plain8_rot64_suh_bytes(k)?;
        let output_signs_bytes = plain8_rot64_svh_bytes(n)?;
        ensure!(
            u8_part.byte_length == tiles_bytes as u64
                && s_row_part.byte_length == row_scales_bytes as u64,
            "{name}: plain8 rot64 physical parts disagree with geometry [{n}, {k}]"
        );
        let resident_bytes = payload_bytes
            .checked_add(input_signs_bytes)
            .and_then(|v| v.checked_add(output_signs_bytes))
            .context("plain8 rot64 resident bytes overflow")?;
        // Streaming 64-row strips: one input strip + one retiled output strip (64 * K each),
        // or the F16 sign/scale staging vector when wider.
        let strip_bytes = 64usize
            .checked_mul(k)
            .and_then(|b| b.checked_mul(2))
            .context("plain8 rot64 strip staging overflow")?;
        let transient_staging_bytes = strip_bytes
            .max(row_scales_bytes)
            .max(input_signs_bytes)
            .max(output_signs_bytes);
        let stem = name.strip_suffix(".weight").unwrap_or(name).to_owned();
        staged.push(Plain8Rot64Staging {
            record_name: name.clone(),
            stem,
            shape: [n, k],
            sign_in_record: sign_in.clone(),
            u8_part,
            s_row_part,
            out_signs_part,
            in_signs_part,
            tiles_bytes,
            row_scales_bytes,
            payload_bytes,
            input_signs_bytes,
            output_signs_bytes,
            resident_bytes,
            transient_staging_bytes,
        });
    }
    Ok(staged)
}

/// Peak transient host staging bytes across sequentially staged [`Plain8Rot64Staging`] matrices.
pub fn plain8_rot64_peak_transient_bytes(staging: &[Plain8Rot64Staging]) -> u64 {
    staging
        .iter()
        .map(|s| s.transient_staging_bytes as u64)
        .max()
        .unwrap_or(0)
}

/// Logical projection role inside a routed MoE expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutedProjectionKind {
    Gate,
    Up,
    Down,
}

impl RoutedProjectionKind {
    pub const fn slot(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }

    pub const fn is_down(self) -> bool {
        matches!(self, Self::Down)
    }
}

/// Naming convention of one ungated NemoChonk routed expert layer (`w1`/`w2` legacy vs stock `fitq`
/// `gate_up`/`down` or `up`/`down`, with or without `.weight` suffix).
#[derive(Clone, Copy)]
pub enum NemoChonkRoutedPair {
    LegacyW1W2,
    GateUpDownBare,
    GateUpDownWeight,
    UpDownBare,
    UpDownWeight,
}

impl NemoChonkRoutedPair {
    pub fn detect(manifest: &Manifest, layer_prefix: &str) -> Result<Self> {
        let candidates = [
            (Self::LegacyW1W2, "w1.weight"),
            (Self::GateUpDownBare, "gate_up"),
            (Self::GateUpDownWeight, "gate_up.weight"),
            (Self::UpDownBare, "up"),
            (Self::UpDownWeight, "up.weight"),
        ];
        for (style, fc1_suffix) in candidates {
            if manifest
                .records
                .contains_key(&format!("{layer_prefix}.experts.0.{fc1_suffix}"))
            {
                return Ok(style);
            }
        }
        bail!(
            "NemoChonk FITQ 2.0 checkpoint lacks routed expert 0 under {layer_prefix}.experts.0.* \
             (expected w1.weight, gate_up, gate_up.weight, up, or up.weight)"
        )
    }

    pub const fn names(self) -> (&'static str, &'static str) {
        match self {
            Self::LegacyW1W2 => ("w1.weight", "w2.weight"),
            Self::GateUpDownBare => ("gate_up", "down"),
            Self::GateUpDownWeight => ("gate_up.weight", "down.weight"),
            Self::UpDownBare => ("up", "down"),
            Self::UpDownWeight => ("up.weight", "down.weight"),
        }
    }
}

/// Exact source-to-arena staging descriptor for one routed expert projection on one rank.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RoutedProjectionSource {
    pub record_name: String,
    pub expert: usize,
    pub kind: RoutedProjectionKind,
    pub tier_index: usize,
    pub tier_slot: usize,
    pub marker: u32,
    pub word_transform: RoutedWordTransform,
    pub tile_order: ExpertTileOrder,
    pub tile_bytes: usize,
    pub global_shape: [usize; 2],
    pub local_shape: [usize; 2],
    pub k_tile_range: Range<usize>,
    pub n_tile_range: Range<usize>,
    pub s_row_range: Range<usize>,
    pub in_sign_range: Range<usize>,
    pub out_sign_range: Range<usize>,
    pub sign_in_record: String,
    pub weights_part: PhysicalPart,
    pub s_row_part: PhysicalPart,
    pub out_signs_part: PhysicalPart,
    pub in_signs_part: PhysicalPart,
    pub tiles_bytes: usize,
    pub row_scales_bytes: usize,
    pub input_signs_bytes: usize,
    pub output_signs_bytes: usize,
    pub tiles_buffer: String,
    pub tiles_offset: usize,
    pub srow_buffer: String,
    pub srow_offset: usize,
    pub in_signs_destinations: Vec<(String, usize)>,
    pub out_signs_destinations: Vec<(String, usize)>,
}

/// TP1 cache slots reserve whole groups of four H128 blocks. Only the true width
/// goes in the map. The last class never needs more than the layer maximum.
pub fn compact_slot_blocks(blocks: usize, max_blocks: usize) -> Result<usize> {
    ensure!((1..=RAGGED_MAX_BLOCKS).contains(&max_blocks) && (1..=max_blocks).contains(&blocks),
        "invalid compact slot width {blocks} of {max_blocks} blocks");
    Ok(blocks.next_multiple_of(4).min(max_blocks))
}

impl RoutedProjectionSource {
    /// Unread tiles and FC1 scale rows between a projection and the next compact cache slot.
    pub fn compact_slot_slack(&self, max_blocks: usize) -> Result<(usize, usize)> {
        let axis = usize::from(self.kind.is_down());
        let width = self.local_shape[axis];
        ensure!(width % 128 == 0, "{}: unaligned compact slot width", self.record_name);
        let blocks = width / 128;
        let gap = compact_slot_blocks(blocks, max_blocks)? - blocks;
        let tiles = (gap * 8).checked_mul(self.local_shape[1 - axis] / 16)
            .and_then(|n| n.checked_mul(self.tile_bytes)).context("compact slot gap overflow")?;
        Ok((tiles, if self.kind.is_down() { 0 } else { gap * 128 * 4 }))
    }

    /// Source payload of this rank, excluding any rows/columns synthesized at load.
    /// Signs use the same split as the tiles, even when the rotation table has a fixed stride.
    pub fn routed_payload_bytes(&self) -> Result<(usize, usize)> {
        let (k, n) = (&self.k_tile_range, &self.n_tile_range);
        let [rows, cols] = self.local_shape;
        ensure!(
            self.tile_bytes > 0
                && k.start <= k.end && n.start <= n.end
                && k.end <= self.global_shape[1] / 16 && n.end <= self.global_shape[0] / 16
                && self.in_sign_range == (k.start * 16..k.end * 16)
                && self.out_sign_range == (n.start * 16..n.end * 16)
                && self.s_row_range == self.out_sign_range
                && cols % 16 == 0 && rows % 16 == 0
                && k.len() <= cols / 16 && n.len() <= rows / 16
                && (if self.kind.is_down() { n.len() == rows / 16 } else { k.len() == cols / 16 })
                && (cols / 16).checked_mul(rows / 16).and_then(|v| v.checked_mul(self.tile_bytes)) == Some(self.tiles_bytes)
                && rows.checked_mul(4) == Some(self.row_scales_bytes)
                && (self.tiles_bytes == 0 || (!k.is_empty() && !n.is_empty())),
            "{}: invalid FITQ routed payload extent", self.record_name
        );
        Ok((k.len() * n.len() * self.tile_bytes, self.s_row_range.len() * 4))
    }

    /// True iff this projection reads fewer real source rows/columns than its resident
    /// `local_shape` and appends MUST 2 trailing zero-fill blocks (`ZeroFilledFull`).
    pub fn has_trailing_zero_fill(&self) -> bool {
        self.k_tile_range.len() < self.local_shape[1] / 16
            || self.n_tile_range.len() < self.local_shape[0] / 16
            || self.s_row_range.len() < self.local_shape[0]
            || self.in_sign_range.len() < self.local_shape[1]
            || self.out_sign_range.len() < self.local_shape[0]
    }
}

/// Per-tier resident layout inside one routed FITQ 2.0 layer.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RoutedTierStaging {
    pub tier_index: usize,
    pub marker: u32,
    pub tile_bytes: usize,
    pub word_transform: RoutedWordTransform,
    pub tile_order: ExpertTileOrder,
    pub srow_header_bytes: usize,
    pub srow_fixed_factor_bits: Option<u32>,
    pub gate_count: usize,
    pub up_count: usize,
    pub down_count: usize,
    pub w13_logical_bytes: usize,
    pub w13_arena_bytes: usize,
    pub w2_logical_bytes: usize,
    pub w2_arena_bytes: usize,
    pub w13_srow_logical_bytes: usize,
    pub w13_srow_arena_bytes: usize,
    pub w2_srow_logical_bytes: usize,
    pub w2_srow_arena_bytes: usize,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Authoritative resident arena layout and streaming recipe for one routed FITQ 2.0 MoE layer.
///
/// Buffer names and descriptor tables match `V41Exl3Residency` / `Exl3Execution` directly so
/// families bind staged FITQ 2.0 layers with zero format adapters and zero `"other"` bytes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RoutedLayerStaging {
    pub layer_prefix: String,
    /// True when planned for an SM121 Spark worker rank, false when planned for an SM120 RTX rank.
    pub spark: bool,
    pub world: usize,
    pub rank: usize,
    /// Number of expert-parallel groups (`1` for pure TP; e.g. `2` for `EP2 x TP2` on 4 Sparks).
    /// Runtime metadata only (`#[serde(skip)]` preserves byte-identical legacy paired plan hashes).
    #[serde(skip)]
    pub ep_groups: usize,
    /// Expert-parallel group index (`0..ep_groups`; global expert ownership follows
    /// `cuteafd_core::tp_units::fitq_expert_group`: contiguous halves for `ep == 2`,
    /// interleaved `expert % ep` for `ep >= 3`).
    /// Runtime metadata only (`#[serde(skip)]` preserves byte-identical legacy paired plan hashes).
    #[serde(skip)]
    pub ep_rank: usize,
    /// Total global routed experts across all EP groups (`>= experts`).
    /// Runtime metadata only (`#[serde(skip)]` preserves byte-identical legacy paired plan hashes).
    #[serde(skip)]
    pub total_experts: usize,
    pub experts: usize,
    pub hidden: usize,
    pub global_intermediate: usize,
    pub local_intermediate: usize,
    pub intermediate_start: usize,
    pub gated: bool,
    pub tile_order: ExpertTileOrder,
    pub tiers: Vec<RoutedTierStaging>,
    pub descriptor_map: Vec<i32>,
    pub global_to_combined: Vec<i32>,
    pub dummy_scales: Vec<i32>,
    pub unit_scales: Vec<i32>,
    /// Per-expert ragged block offset + count map (`int32[3 * experts]`: row 0 gate, row 1 up,
    /// row 2 down; word = `(offset << 12) | n_blocks`, gate row all `0` when ungated) when this
    /// layer uses compact ragged storage (`< RAGGED_FILLED_THRESHOLD_PCT`% kept width, `#1537`).
    /// `None` for uniform and `ZeroFilledFull` (`>= 95%`) layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ragged_map: Option<Vec<i32>>,
    /// Per-expert tier index for FC1 (`u8[E]`) and FC2 (`u8[E]`). Cold experts on partial layers hold `u8::MAX`.
    pub expert_fc1_tiers: Vec<u8>,
    pub expert_fc2_tiers: Vec<u8>,
    pub projections: Vec<RoutedProjectionSource>,
    pub arena_regions: Vec<(String, usize)>,
    pub matrix_bytes: MatrixBytes,
    pub replicated_rotation_bytes: u64,
    /// Step 2 (#1520): cold-expert rotation rows in expert-indexed rotation tables on partial-residency
    /// slot layers (`0` for all complete v10 layers). Zero, except `fills_input_sign_row_0`.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub cold_rotation_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub compact_slot_slack_bytes: u64,
    pub srow_header_bytes: u64,
    pub empty_tier_guard_bytes: u64,
    pub descriptor_bytes: u64,
    pub arena_alignment_bytes: u64,
    pub arena_bytes: u64,
    /// Host bytes of the staging ring while this layer is loaded; not resident.
    pub transient_expert_staging_bytes: u64,
    /// Step 2 (#1520): strictly sorted resident expert indices when this slot-ABI layer holds a
    /// strict subset of experts (possibly empty on a capped Spark). `None` for complete layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_experts: Option<Vec<usize>>,
    /// Set exactly when `resident_experts` is: facts needed for prefill and online swaps.
    #[serde(skip)]
    pub layer_wide: Option<LayerWideFacts>,
}

/// Facts over every expert of a layer of which a rank holds a part (#1645). Any of them may become resident
/// later, so FITQ WS A8 cannot take these from the resident tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerWideFacts {
    pub snapshot: PathBuf,
    /// Every expert's FC1 names one `sign_in` record, so one input-sign row serves all routes.
    pub one_input_sign: bool,
    /// Code marker and FP32 row scales of every expert's FC2, in expert order.
    pub fc2_scales: Vec<(u32, PhysicalPart)>,
    /// Logical H128 counts for every compact expert, including cold ones whose map words are zero.
    /// Full-width slots (including zero-filled layers) use uniform DMA and need no counts.
    pub compact_blocks: Option<Vec<usize>>,
    /// Whether this start admitted split prefill for the layer: the card computes its resident experts, the Sparks the
    /// rest. False unless the family's admission sets it; read it through `runs_ws_a8_prefill`.
    pub split_prefill: bool,
}

/// FITQ splits the intermediate axis in whole H128 rotation blocks. Anchor the
/// contiguous split at layer zero so the same ranks own the extra blocks in
/// every layer, matching V4.1's rank widths and source offsets.
/// LayerShard requires at least one H128 block per rank. Ragged experts with
/// zero blocks on any rank need separate binding and storage handling.
pub fn routed_shard(intermediate: usize, world: usize, rank: usize)
    -> Result<LayerShard, cuteafd_core::tp_units::UnitMapError> {
    LayerShard::new(intermediate, 128, 0, world, rank)
}

impl RoutedLayerStaging {
    /// True iff this layer stages compact per-expert ragged storage with `ragged_map` (`#1537`).
    pub fn is_ragged(&self) -> bool {
        self.ragged_map.is_some()
    }

    /// True iff this layer stages a strict subset of experts (`#1520` partial residency).
    pub fn is_partial_residency(&self) -> bool {
        self.resident_experts.is_some()
    }

    /// Whether the card may run FITQ WS A8 prefill on this layer: a complete layer always, a partial one only where
    /// this start admitted split prefill (#1645). The launch guard and priming follow it, through the mounted weights;
    /// a package without such a layer never runs its WS A8 programs.
    pub fn runs_ws_a8_prefill(&self) -> bool {
        !self.is_partial_residency() || self.layer_wide.as_ref().is_some_and(|facts| facts.split_prefill)
    }

    /// One-SUH programs read row 0 of `gate_suh` / `up_suh` for every route. True iff expert 0 is not resident
    /// and the first resident expert's input signs, which are the layer's, are staged there as well.
    pub fn fills_input_sign_row_0(&self) -> bool {
        self.resident_experts.as_ref().and_then(|selected| selected.first()).is_some_and(|&e| e != 0)
            && self.layer_wide.as_ref().is_some_and(|facts| facts.one_input_sign)
    }

    /// Number of resident experts staged in this layer (`experts` for complete layers).
    pub fn resident_count(&self) -> usize {
        self.resident_experts.as_ref().map_or(self.experts, Vec::len)
    }

    /// Exact `ceil(experts / 64)`-word residency bitset (bit `e` is 1 iff expert `e` is resident).
    pub fn resident_bitset(&self) -> Vec<u64> {
        let mut words = vec![0u64; cuteafd_core::expert_cache::resident_bitset_words(self.experts)];
        match &self.resident_experts {
            Some(selected) => {
                for &e in selected {
                    if e < self.experts {
                        words[e / 64] |= 1u64 << (e % 64);
                    }
                }
            }
            None => {
                for e in 0..self.experts {
                    words[e / 64] |= 1u64 << (e % 64);
                }
            }
        }
        words
    }

    pub fn arena_layout(&self, id: impl Into<String>) -> Result<WeightArenaLayout> {
        let layout = WeightArenaLayout::new(id, self.arena_regions.clone())?;
        ensure!(
            layout.bytes() as u64 == self.arena_bytes
                && layout.padding_bytes() as u64 == self.arena_alignment_bytes,
            "{}: routed FITQ 2.0 arena layout differs from planned accounting",
            self.layer_prefix
        );
        Ok(layout)
    }

    pub fn verify_accounting(&self) -> Result<()> {
        let shard = routed_shard(self.global_intermediate, self.world, self.rank)?;
        ensure!(
            self.intermediate_start == shard.first && self.local_intermediate == shard.width,
            "{}: invalid FITQ 2.0 routed geometry for rank {}/{}: expected {:?}, got start {} width {}",
            self.layer_prefix, self.rank, self.world, shard.source_range(),
            self.intermediate_start, self.local_intermediate
        );
        if let Some(map) = &self.ragged_map {
            let expected_words = 3usize
                .checked_mul(self.experts)
                .context("FITQ 2.0 ragged_map word count overflow")?;
            let expected_bytes = expected_words
                .checked_mul(4)
                .context("FITQ 2.0 ragged_map byte count overflow")?;
            ensure!(
                map.len() == expected_words
                    && self
                        .arena_regions
                        .iter()
                        .any(|(name, bytes)| name == "ragged_map" && *bytes == expected_bytes),
                "{}: ragged_map length ({} words) disagrees with arena_regions or 3*E ({expected_words})",
                self.layer_prefix,
                map.len()
            );
        } else {
            ensure!(
                !self.arena_regions.iter().any(|(name, _)| name == "ragged_map"),
                "{}: uniform/filled FITQ 2.0 layer may not declare a ragged_map arena region",
                self.layer_prefix
            );
        }
        let payload = self
            .matrix_bytes
            .total()?
            .checked_add(self.replicated_rotation_bytes)
            .and_then(|v| v.checked_add(self.cold_rotation_bytes))
            .and_then(|v| v.checked_add(self.compact_slot_slack_bytes))
            .and_then(|v| v.checked_add(self.srow_header_bytes))
            .and_then(|v| v.checked_add(self.empty_tier_guard_bytes))
            .and_then(|v| v.checked_add(self.descriptor_bytes))
            .context("FITQ 2.0 routed accounting overflow")?;
        let regions_sum = self.arena_regions.iter().try_fold(0u64, |acc, (_, len)| {
            acc.checked_add(*len as u64)
                .context("FITQ 2.0 routed regions sum overflow")
        })?;
        ensure!(
            payload == regions_sum,
            "{}: routed accounting payload ({payload}) != arena regions ({regions_sum})",
            self.layer_prefix
        );
        ensure!(
            payload
                .checked_add(self.arena_alignment_bytes)
                .is_some_and(|total| total == self.arena_bytes),
            "{}: routed total arena bytes mismatch",
            self.layer_prefix
        );
        Ok(())
    }
}

/// The most bytes of a tensor that is staged as stored which one read takes.
pub const EXACT_STREAM_CHUNK_BYTES: usize = 4 << 20;

/// Host bytes of the staging ring while it loads a batch of dense projections, or any part of the batch.
pub fn dense_batch_peak_transient_bytes(dense: &[DenseProjectionStaging]) -> Result<u64> {
    staging_bytes(&dense_units(dense)?)
}

/// Host bytes of the staging ring while it loads the projections of one routed layer.
pub fn routed_projections_peak_transient_bytes(projections: &[RoutedProjectionSource]) -> Result<u64> {
    staging_bytes(&routed_units(projections)?)
}

/// Host bytes of the staging ring while it loads exact tensors, or any part of them.
pub fn exact_batch_peak_transient_bytes(exact: &[ExactTensorStaging]) -> Result<u64> {
    staging_bytes(&exact_units(exact)?)
}

/// Active non-quantized (`Kind::Exact` or `Kind::BlockFloat`) tensor staged zero-copy into device/host storage.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ExactTensorStaging {
    pub record_name: String,
    pub layer: i64,
    pub role: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub part: PhysicalPart,
}

/// Plan zero-copy staging descriptors for every active `Kind::Exact` and `Kind::BlockFloat` record in the checkpoint. The
/// scales of the latter are records of their own.
pub fn plan_exact_staging(view: &CheckpointView) -> Result<Vec<ExactTensorStaging>> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let count = layers(view)?;
    let mut out = Vec::new();
    for (name, r) in &manifest.records {
        if !matches!(r.kind, Kind::Exact | Kind::BlockFloat { .. }) || mtp(name, count) {
            continue;
        }
        let meta = r
            .parts
            .get("data")
            .with_context(|| format!("{name}: missing exact data part"))?;
        out.push(ExactTensorStaging {
            record_name: name.clone(),
            layer: r.layer,
            role: r.role.clone(),
            dtype: meta.dtype.clone(),
            shape: r.shape.clone(),
            part: PhysicalPart::from_record(r, "data")?,
        });
    }
    Ok(out)
}

/// Plan the exact executable resident layout for one routed FITQ 2.0 MoE layer on `(rank, world)`.
pub fn plan_routed_layer_staging(
    view: &CheckpointView,
    layer_prefix: &str,
    world: usize,
    rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    plan_routed_layer_staging_ep(
        view,
        layer_prefix,
        world,
        rank,
        1,
        0,
        spark,
        a8,
        tile_order,
    )
}

/// Plan the exact executable resident layout for one routed FITQ 2.0 MoE layer on an
/// `EP × TP` partition (`routed_tp = world`, `tp_rank = rank`, `ep_groups`, `ep_rank`).
#[allow(clippy::too_many_arguments)]
pub fn plan_routed_layer_staging_ep(
    view: &CheckpointView,
    layer_prefix: &str,
    world: usize,
    rank: usize,
    ep_groups: usize,
    ep_rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    plan_routed_layer_staging_inner(
        view,
        layer_prefix,
        world,
        rank,
        ep_groups,
        ep_rank,
        spark,
        a8,
        tile_order,
        None,
    )
}

/// Spark loading plan. Keep the plans private so a capped rank cannot be
/// serialized, turned into an execution assignment, or mixed with another rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkPoolLayout {
    snapshot: PathBuf,
    arena: WeightArenaLayout,
    layers: BTreeMap<usize, SparkPoolLayer>,
}

impl SparkPoolLayout {
    pub fn snapshot(&self) -> &std::path::Path { &self.snapshot }
    pub fn arena(&self) -> &WeightArenaLayout { &self.arena }
    pub fn layers(&self) -> &BTreeMap<usize, SparkPoolLayer> { &self.layers }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkPoolLayer(RoutedLayerStaging);

impl SparkPoolLayer {
    /// Report only resident projection slots, including zero counts for empty tiers.
    pub fn spark_slice(&self, layer: usize) -> Result<cuteafd_core::SparkSlice> {
        let width = u32::try_from(self.0.local_intermediate)?;
        Ok(cuteafd_core::SparkSlice {
            unit_map: None,
            layer: u32::try_from(layer)?,
            first: u32::try_from(self.0.intermediate_start)?,
            width,
            stored_width: width,
            tiers: self.tiers().iter().map(|tier| tier.marker).collect(),
            projection_counts: self.tiers().iter().map(|tier| Ok([
                u32::try_from(tier.gate_count)?,
                u32::try_from(tier.up_count)?,
                u32::try_from(tier.down_count)?,
            ])).collect::<Result<_>>()?,
        })
    }

    /// Check the private staging plan against the sealed rank before trusting offsets.
    pub fn validate_rank(&self, geometry: cuteafd_core::ExpertGeometry, world: usize, rank: usize,
        order: ExpertTileOrder) -> Result<()> {
        let layer = &self.0;
        ensure!(layer.spark && !layer.gated && layer.rank == rank && layer.world == world && layer.tile_order == order
            && layer.experts == geometry.experts as usize && layer.hidden == geometry.hidden as usize
            && layer.global_intermediate == geometry.intermediate as usize,
            "{}: Spark pool rank geometry mismatch", layer.layer_prefix);
        Ok(())
    }

    pub fn mount(&self) -> RoutedMount<'_> { self.0.mount() }
    pub fn tiers(&self) -> &[RoutedTierStaging] { &self.0.tiers }
    pub fn descriptor_map(&self) -> &[i32] { &self.0.descriptor_map }
    pub fn ragged_map(&self) -> Option<&[i32]> { self.0.ragged_map.as_deref() }
    pub fn resident(&self) -> Vec<u64> { self.0.resident_bitset() }
    pub fn is_ragged(&self) -> bool { self.0.is_ragged() }
}

/// Read-only access to the staged views. This cannot expose or serialize the underlying plan.
#[derive(Clone, Copy)]
pub struct RoutedMount<'a>(&'a RoutedLayerStaging);

impl RoutedLayerStaging {
    pub fn mount(&self) -> RoutedMount<'_> { RoutedMount(self) }
}

impl<'a> RoutedMount<'a> {
    pub fn prefix(self) -> &'a str { &self.0.layer_prefix }
    pub fn staging_bytes(self) -> u64 { self.0.transient_expert_staging_bytes }

    pub fn projections(self) -> &'a [RoutedProjectionSource] { &self.0.projections }
    pub fn tiers(self) -> &'a [RoutedTierStaging] { &self.0.tiers }
    pub fn is_ragged(self) -> bool { self.0.is_ragged() }
    pub fn compact_blocks(self) -> Option<usize> {
        (self.0.is_partial_residency() && self.is_ragged()).then_some(self.0.local_intermediate / 128)
    }
    pub fn initial_words(self, emit: impl FnMut(&str, &[i32]) -> Result<()>) -> Result<()> {
        super::fitq2_jobs::routed_initial_words(self.0, emit)
    }

    /// Initialize layer-local views and return only the surviving experts' reads.
    pub fn units(self, sink: &mut dyn super::fitq2_jobs::Fitq2ArenaSink)
        -> Result<Vec<super::fitq2_jobs::StagingUnit<'a>>>
    {
        super::fitq2_jobs::routed_mount_units(self.0, sink)
    }
}

/// The receiver can plan and initialize a whole rank without gaining access
/// to executable layer plans. Pool sources stay tied to the admitted snapshot.
pub struct RoutedPushSource<'a> {
    layers: std::borrow::Cow<'a, [&'a RoutedLayerStaging]>,
    pool: Option<&'a SparkPoolLayout>,
}

impl<'a> RoutedPushSource<'a> {
    pub fn new(layers: &'a [&'a RoutedLayerStaging]) -> Self {
        Self { layers: std::borrow::Cow::Borrowed(layers), pool: None }
    }

    pub fn pool(pool: &'a SparkPoolLayout) -> Self {
        Self {
            layers: std::borrow::Cow::Owned(pool.layers.values().map(|l| &l.0).collect()),
            pool: Some(pool),
        }
    }

    pub fn layers(&self) -> impl Iterator<Item = RoutedMount<'a>> + '_ {
        self.layers.iter().copied().map(RoutedLayerStaging::mount)
    }

    pub fn layout(&self) -> Result<WeightArenaLayout> {
        match self.pool {
            Some(pool) => Ok(pool.arena.clone()),
            None => rank_arena_layout(0, "fitq2", &self.layers),
        }
    }

    pub fn signs(&self, dest: Destination) -> Result<Fitq2RoutedSigns<'a>> {
        Fitq2RoutedSigns::plan(&self.layers, dest)
    }

    pub fn append_matrices(
        &self,
        builder: &mut Builder,
        snapshot: &std::path::Path,
        dest: Destination,
    ) -> Result<()> {
        ensure!(self.pool.is_none_or(|pool| pool.snapshot() == snapshot), "Spark pool snapshot changed");
        builder.fitq2_routed_matrices(snapshot, &self.layers, dest)
    }
}

/// Preserve full expert-indexed rotations and metadata, packing just the
/// surviving tile and scale slots. Only capped ranks may have empty tiers
/// or no remaining residents. The ordinary Spark path still requires full layers.
pub fn spark_pool_layout(
    view: &CheckpointView,
    world: usize,
    rank: usize,
    tile_order: ExpertTileOrder,
    experts: usize,
    layers: &[usize],
    card_only: &BTreeSet<(usize, usize)>,
) -> Result<SparkPoolLayout> {
    ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world) && rank < world
        && (1..=1024).contains(&experts)
        && layers.windows(2).all(|w| w[0] < w[1])
        && card_only.iter().all(|&(id, e)| e < experts && layers.binary_search(&id).is_ok()),
        "invalid Spark pool membership");
    let mut plans = Vec::with_capacity(layers.len());
    for &id in layers {
        let keep: Vec<_> = (0..experts).filter(|&e| !card_only.contains(&(id, e))).collect();
        let plan = plan_routed_layer_staging_inner(
            view, &format!("layers.{id}"), world, rank, 1, 0, true, false, tile_order,
            (keep.len() != experts).then_some(keep.as_slice()),
        )?;
        let split = cuteafd_core::tp_units::fitq_spark_split(world, plan.global_intermediate)?;
        ensure!(split.ep == 1 && !plan.gated && plan.experts == experts && plan.resident_count() == keep.len(),
            "Spark pool layer {id} requires ungated EP1 geometry");
        plans.push(plan);
    }
    let refs: Vec<_> = plans.iter().collect();
    let accounting = resident_accounting(&[], &[], &refs)?;
    let arena = rank_arena_layout(0, "spark-fitq2", &refs)?;
    ensure!(accounting.other_bytes == 0 && accounting.total_resident_bytes
        .checked_sub(accounting.routed_arena_alignment_bytes) == Some(arena.payload_bytes() as u64),
        "Spark pool named payload mismatch");
    // Check signs at rank offsets, including empty layers with no sign records.
    Fitq2RoutedSigns::plan(&refs, Destination {
        rank: u32::try_from(rank)?, offset: 0, bytes: arena.bytes() as u64,
    })?;
    for plan in &plans {
        for p in &plan.projections {
            for (name, offset, bytes) in [
                (&p.tiles_buffer, p.tiles_offset, p.tiles_bytes),
                (&p.srow_buffer, p.srow_offset, p.row_scales_bytes),
            ] {
                let region = arena.view(&format!("{}.{name}", plan.layer_prefix))
                    .context("missing Spark pool region")?;
                ensure!(offset.checked_add(bytes).is_some_and(|end| end <= region.bytes()),
                    "{}: Spark pool projection exceeds {name}", p.record_name);
            }
        }
    }
    let layers = layers.iter().copied().zip(plans.into_iter().map(SparkPoolLayer)).collect();
    Ok(SparkPoolLayout { snapshot: view.snapshot().to_owned(), arena, layers })
}

/// Plan the exact executable resident layout for a deterministic subset of experts
/// (`resident_experts`, strictly sorted unique indices in `0..E`, non-empty, no more than its
/// [`local_slot_cap`](cuteafd_core::expert_cache::local_slot_cap))
/// in one FITQ 2.0 slot-ABI routed layer on a coordinator rank (`#1520` Step 2).
///
/// When `resident_experts` covers all `0..E` experts (`len == E <= 512`), this produces
/// a complete slot-ABI layer (`resident_experts: None`, `skip_spark_wave == true`).
/// When `0 < len < E`, cold experts receive `-1` in `descriptor_map`, only resident
/// experts' weight tiles and row scales are staged, and expert-indexed rotations keep
/// all `E` rows (unchanged `b12x` `SLOT_ABI_VERSION = 1`).
#[allow(clippy::too_many_arguments)]
pub fn plan_partial_routed_layer_staging(
    view: &CheckpointView,
    layer_prefix: &str,
    world: usize,
    rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
    resident_experts: &[usize],
) -> Result<RoutedLayerStaging> {
    ensure!(
        !spark,
        "{layer_prefix}: partial-residency FITQ 2.0 staging is coordinator-only (Sparks hold complete layers)"
    );
    ensure!(
        !resident_experts.is_empty(),
        "{layer_prefix}: partial-residency FITQ 2.0 staging requires at least one resident expert"
    );
    ensure!(
        resident_experts.windows(2).all(|w| w[0] < w[1]),
        "{layer_prefix}: partial-residency resident_experts must be strictly sorted and unique"
    );
    let plan = plan_routed_layer_staging_inner(
        view,
        layer_prefix,
        world,
        rank,
        1,
        0,
        false,
        a8,
        tile_order,
        Some(resident_experts),
    )?;
    let cap = cuteafd_core::expert_cache::local_slot_cap(plan.experts);
    ensure!(
        resident_experts.len() <= cap,
        "{layer_prefix}: the card caches at most {cap} of {} FITQ 2.0 experts, got {}",
        plan.experts,
        resident_experts.len()
    );
    Ok(plan)
}

/// Materialize FITQ 2.0 slot-ABI staging plans (full or partial) for every `S`-cached
/// remote layer in `fill_plan`, ordered by ascending `layer_id` (`#1520` Step 2).
pub fn plan_fitq2_static_startup_fill(
    view: &CheckpointView,
    fill_plan: &cuteafd_core::expert_cache::StartupFillPlan,
    layer_prefixes: &BTreeMap<usize, String>,
    world: usize,
    rank: usize,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<Vec<(usize, RoutedLayerStaging)>> {
    let mut staged = Vec::new();
    for layer in &fill_plan.layers {
        if layer.pinned_whole || layer.resident_count == 0 {
            continue;
        }
        let prefix = layer_prefixes
            .get(&layer.layer_id)
            .with_context(|| format!("missing FITQ 2.0 layer prefix for layer {}", layer.layer_id))?;
        let plan = plan_partial_routed_layer_staging(
            view,
            prefix,
            world,
            rank,
            false,
            a8,
            tile_order,
            &layer.resident_experts,
        )?;
        ensure!(
            plan.resident_count() == layer.resident_count
                && plan.resident_bitset() == layer.resident_bitset
                && plan.is_partial_residency() == layer.is_partial(),
            "{prefix}: staged FITQ 2.0 residency disagrees with StartupFillPlan for layer {}",
            layer.layer_id
        );
        staged.push((layer.layer_id, plan));
    }
    let staged_bytes = staged.iter().try_fold(0u64, |total, (_, plan)| {
        total
            .checked_add(plan.arena_bytes)
            .context("FITQ 2.0 static startup fill arena overflow")
    })?;
    let charged_bytes = fill_plan
        .ledger
        .cache_arena_bytes
        .checked_add(fill_plan.ledger.rotations_bytes)
        .context("FITQ 2.0 static startup fill ledger overflow")?;
    ensure!(
        staged_bytes <= charged_bytes,
        "FITQ 2.0 static startup fill stages {staged_bytes} bytes but the ledger charges {charged_bytes}"
    );
    Ok(staged)
}

/// Classified FC1 projection source(s) for one FITQ 2.0 routed MoE expert.
pub(crate) enum RoutedFc1Source<'a> {
    Split {
        gate: (&'a str, &'a Record),
        up: (&'a str, &'a Record),
    },
    Fused((&'a str, &'a Record)),
    UngatedUp((&'a str, &'a Record)),
}

impl<'a> RoutedFc1Source<'a> {
    pub(crate) const fn is_gated(&self) -> bool {
        !matches!(self, Self::UngatedUp(_))
    }

    pub(crate) const fn primary_record(&self) -> &'a Record {
        match self {
            Self::Fused((_, r)) | Self::UngatedUp((_, r)) | Self::Split { up: (_, r), .. } => r,
        }
    }
}

/// Shared shape-based FC1 classifier for FITQ 2.0 routed experts (used by both
/// `plan_routed_layer_staging_inner` and `placement::expert_cache::fitq2_startup_layer_specs`).
///
/// Classifies a lone `gate_up` / `gate_up_proj` record by comparing its row count against the
/// companion `down` K dimension (`[expert_intermediate, hidden]` -> `UngatedUp`,
/// `[2 * expert_intermediate, hidden]` -> `Fused`, else fail closed), validates `Split` shapes /
/// code markers / input signs, and checks consistency with the family's gatedness when recognized.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_routed_fc1<'a>(
    layer_prefix: &str,
    expert: usize,
    hidden: usize,
    expert_intermediate: usize,
    fused: Option<(&'a str, &'a Record)>,
    gate: Option<(&'a str, &'a Record)>,
    gate_is_w1: bool,
    up: Option<(&'a str, &'a Record)>,
    family_gated: Option<bool>,
) -> Result<RoutedFc1Source<'a>> {
    let fc1 = match (fused, gate, up) {
        (Some((name, r)), None, None) => {
            let fused_n = expert_intermediate
                .checked_mul(2)
                .with_context(|| format!("{name}: fused FC1 dimension overflow"))?;
            if r.shape == [expert_intermediate, hidden] {
                RoutedFc1Source::UngatedUp((name, r))
            } else if r.shape == [fused_n, hidden] {
                RoutedFc1Source::Fused((name, r))
            } else {
                bail!(
                    "{name}: expected ungated [{expert_intermediate}, {hidden}] or fused [{fused_n}, {hidden}], got {:?}",
                    r.shape
                );
            }
        }
        (None, Some(gate), Some(up)) => RoutedFc1Source::Split { gate, up },
        (None, None, Some(up)) => RoutedFc1Source::UngatedUp(up),
        (None, Some(w1), None) if gate_is_w1 => RoutedFc1Source::UngatedUp(w1),
        _ => bail!("{layer_prefix}.experts.{expert}: invalid FC1 projection combination"),
    };
    let gated = fc1.is_gated();
    if let Some(want_gated) = family_gated {
        ensure!(
            gated == want_gated,
            "{layer_prefix}.experts.{expert}: projection gated={gated} disagrees with family contract (gated={want_gated})"
        );
    }
    match &fc1 {
        RoutedFc1Source::Fused((name, r)) => {
            let fused_n = expert_intermediate
                .checked_mul(2)
                .with_context(|| format!("{name}: fused FC1 dimension overflow"))?;
            ensure!(
                r.shape == [fused_n, hidden],
                "{name}: expected fused shape [{fused_n}, {hidden}], got {:?}",
                r.shape
            );
        }
        RoutedFc1Source::Split { gate, up } => {
            ensure!(
                gate.1.shape == [expert_intermediate, hidden]
                    && up.1.shape == [expert_intermediate, hidden],
                "{}: expected FC1 shape [{expert_intermediate}, {hidden}]",
                gate.0
            );
            let Kind::Linear {
                marker: gm,
                sign_in: gs,
            } = &gate.1.kind
            else {
                unreachable!()
            };
            let Kind::Linear {
                marker: um,
                sign_in: us,
            } = &up.1.kind
            else {
                unreachable!()
            };
            ensure!(
                gm == um && gs == us,
                "{}: gate and up require matching codes and input signs",
                up.0
            );
        }
        RoutedFc1Source::UngatedUp((name, r)) => {
            ensure!(
                r.shape == [expert_intermediate, hidden],
                "{name}: expected up shape [{expert_intermediate}, {hidden}], got {:?}",
                r.shape
            );
        }
    }
    Ok(fc1)
}

#[allow(clippy::too_many_arguments)]
fn plan_routed_layer_staging_inner(
    view: &CheckpointView,
    layer_prefix: &str,
    world: usize,
    rank: usize,
    ep_groups: usize,
    ep_rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
    resident_subset: Option<&[usize]>,
) -> Result<RoutedLayerStaging> {
    ensure!(
        world > 0 && rank < world,
        "invalid FITQ 2.0 routed rank {rank} for world {world}"
    );
    ensure!(
        ep_groups > 0 && ep_rank < ep_groups,
        "invalid FITQ 2.0 routed EP rank {ep_rank} for ep_groups {ep_groups}"
    );
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    if a8 {
        manifest.a8.require_a8()?;
    }
    let count = layers(view)?;
    let prefix_with_sep = format!("{layer_prefix}.experts.");
    let allow_mtp = mtp(&prefix_with_sep, count);

    // Collect every active routed record belonging to `layer_prefix`, indexed by expert id.
    type Fc1Source<'a> = RoutedFc1Source<'a>;
    struct ExpertRaw<'a> {
        gate: Option<(&'a str, &'a Record)>,
        gate_is_w1: bool,
        up: Option<(&'a str, &'a Record)>,
        fused: Option<(&'a str, &'a Record)>,
        down: Option<(&'a str, &'a Record)>,
    }
    let mut by_expert = BTreeMap::<usize, ExpertRaw<'_>>::new();

    // The records are sorted by name, so a layer's own lie together.
    for (name, r) in manifest.records.range(prefix_with_sep.clone()..).take_while(|(name, _)| name.starts_with(&prefix_with_sep)) {
        if !matches!(r.kind, Kind::Linear { .. }) || (!allow_mtp && mtp(name, count)) || !routed(name) {
            continue;
        }
        let tail = &name[prefix_with_sep.len()..];
        let (exp_str, proj_raw) = tail
            .split_once('.')
            .with_context(|| format!("{name}: missing expert projection suffix"))?;
        let expert: usize = exp_str
            .parse()
            .with_context(|| format!("{name}: invalid expert index {exp_str:?}"))?;
        let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
        ensure!(
            r.parts.contains_key("streams"),
            "{name}: routed FITQ 2.0 requires packed streams"
        );
        let entry = by_expert.entry(expert).or_insert(ExpertRaw {
            gate: None,
            gate_is_w1: false,
            up: None,
            fused: None,
            down: None,
        });
        match proj {
            "gate_proj" | "gate" => {
                ensure!(entry.gate.replace((name.as_str(), r)).is_none(), "{name}: duplicate gate");
                entry.gate_is_w1 = false;
            }
            "w1" => {
                ensure!(entry.gate.replace((name.as_str(), r)).is_none(), "{name}: duplicate gate");
                entry.gate_is_w1 = true;
            }
            "up_proj" | "up" | "w3" => {
                ensure!(entry.up.replace((name.as_str(), r)).is_none(), "{name}: duplicate up");
            }
            "gate_up_proj" | "gate_up" => {
                ensure!(entry.fused.replace((name.as_str(), r)).is_none(), "{name}: duplicate gate_up");
            }
            "down_proj" | "down" | "w2" => {
                ensure!(entry.down.replace((name.as_str(), r)).is_none(), "{name}: duplicate down");
            }
            _ => bail!("{name}: unknown routed projection {proj:?}"),
        }
    }

    ensure!(
        !by_expert.is_empty(),
        "no active FITQ 2.0 routed experts found for layer {layer_prefix}"
    );
    let total_experts = by_expert.len();
    ensure!(
        (1..=1024).contains(&total_experts) && by_expert.keys().copied().eq(0..total_experts),
        "{layer_prefix}: routed experts must be contiguous 0..{total_experts}"
    );
    let experts = cuteafd_core::tp_units::fitq_ep_group_size(total_experts, ep_groups, ep_rank)
        .map_err(|_| {
            anyhow::anyhow!(
                "{layer_prefix}: invalid FITQ 2.0 EP group {ep_rank}/{ep_groups} for {total_experts} routed experts"
            )
        })?;
    let compiled_experts =
        cuteafd_core::tp_units::fitq_ep_compiled_experts(total_experts, ep_groups).map_err(
            |_| {
                anyhow::anyhow!(
                    "{layer_prefix}: invalid FITQ 2.0 EP group count {ep_groups} for {total_experts} routed experts"
                )
            },
        )?;
    ensure!(
        (experts <= 512) == (compiled_experts <= 512),
        "{layer_prefix}: FITQ 2.0 EP group {ep_rank}/{ep_groups} descriptor bit width mismatch (real={experts}, compiled={compiled_experts})"
    );

    let partial_set: Option<BTreeSet<usize>> = match resident_subset {
        Some(selected) => {
            ensure!(
                ep_groups == 1,
                "{layer_prefix}: partial residency requires EP1"
            );
            ensure!(
                selected.iter().all(|&e| e < experts),
                "{layer_prefix}: partial-residency expert index out of range 0..{experts}"
            );
            if selected.len() == experts {
                None
            } else {
                Some(selected.iter().copied().collect())
            }
        }
        None => None,
    };
    let is_partial = partial_set.is_some();
    let ragged_layer = manifest.ragged_layer(layer_prefix);
    let use_ragged = ragged_layer.is_some_and(RaggedLayerSummary::uses_ragged_storage);
    if let Some(summary) = ragged_layer {
        ensure!(
            summary.blocks.len() == total_experts,
            "{layer_prefix}: ragged summary blocks len {} != {total_experts} experts",
            summary.blocks.len()
        );
    }
    ensure!(!(spark && is_partial && use_ragged), "{layer_prefix}: compact Spark slots must remain complete");
    if use_ragged {
        ensure!(
            !is_partial || world == 1,
            "{layer_prefix}: compact FITQ 2.0 cache slots require TP1"
        );
        ensure!(
            spark || tile_order == ExpertTileOrder::InputMajor,
            "{layer_prefix}: ragged FITQ 2.0 RTX staging requires InputMajor tile order (got {tile_order:?})"
        );
    }
    let family_gated = crate::plan::checkpoint::header_policy::detect_header_family(&view.config()?)
        .map(crate::plan::checkpoint::header_policy::HeaderFamily::routed_experts_are_gated);

    let mut local_codes = BTreeSet::<usize>::new();
    let mut parsed_experts = Vec::with_capacity(
        partial_set.as_ref().map_or(experts, BTreeSet::len),
    );
    let mut expected_gated: Option<bool> = None;
    let mut expected_hidden: Option<usize> = None;
    let mut expected_uniform_intermediate: Option<usize> = None;
    let mut input_signs = BTreeSet::<&str>::new();
    let mut fc2_scales = Vec::new();

    for (expert, raw) in by_expert {
        let down = raw
            .down
            .with_context(|| format!("{layer_prefix}.experts.{expert}: missing down projection"))?;
        let [down_n, down_k] = down.1.shape.as_slice() else {
            bail!("{}: invalid down shape", down.0);
        };
        let (hidden, expert_intermediate) = (*down_n, *down_k);
        if let Some(summary) = ragged_layer {
            let n_e = summary.expert_blocks(expert).with_context(|| {
                format!("{layer_prefix}.experts.{expert}: missing ragged block count")
            })?;
            ensure!(
                expert_intermediate == n_e * 128,
                "{}: ragged down K={expert_intermediate} differs from summary 128*n_e={}",
                down.0,
                n_e * 128
            );
        }
        let fc1 = classify_routed_fc1(
            layer_prefix,
            expert,
            hidden,
            expert_intermediate,
            raw.fused,
            raw.gate,
            raw.gate_is_w1,
            raw.up,
            family_gated,
        )?;
        if is_partial {
            let (Kind::Linear { sign_in, .. }, Kind::Linear { marker, .. }) =
                (&fc1.primary_record().kind, &down.1.kind)
            else {
                unreachable!()
            };
            input_signs.insert(sign_in);
            fc2_scales.push((*marker, PhysicalPart::from_record(down.1, "s_row")?));
        }
        let gated = fc1.is_gated();
        if let Some(prev) = expected_gated {
            ensure!(
                prev == gated,
                "{layer_prefix}.experts.{expert}: mixed gated and ungated experts in layer"
            );
        } else {
            expected_gated = Some(gated);
        }
        if let Some(h) = expected_hidden {
            ensure!(
                h == hidden,
                "{layer_prefix}.experts.{expert}: inconsistent expert hidden dim {hidden} (expected {h})"
            );
        } else {
            expected_hidden = Some(hidden);
        }
        if ragged_layer.is_none() {
            if let Some(prev_i) = expected_uniform_intermediate {
                ensure!(
                    prev_i == expert_intermediate,
                    "{layer_prefix}.experts.{expert}: inconsistent expert dimensions"
                );
            } else {
                expected_uniform_intermediate = Some(expert_intermediate);
            }
        }
        let slot = cuteafd_core::tp_units::fitq_expert_group(expert, total_experts, ep_groups)
            .map_err(|_| {
                anyhow::anyhow!(
                    "{layer_prefix}.experts.{expert}: invalid FITQ 2.0 EP assignment for {total_experts} experts / {ep_groups} groups"
                )
            })?;
        if slot.ep_rank == ep_rank {
            let local_expert = slot.local;
            let include = partial_set
                .as_ref()
                .map_or(true, |set| set.contains(&local_expert));
            // The Spark program keeps its complete tier order even if a cap
            // empties a plane. Only the coordinator compiles a narrower bank.
            if include || spark {
                // Gate and up share their code (checked above).
                let fc1_record = match &fc1 {
                    Fc1Source::Fused((_, r))
                    | Fc1Source::UngatedUp((_, r))
                    | Fc1Source::Split { up: (_, r), .. } => *r,
                };
                for record in [fc1_record, down.1] {
                    if let Kind::Linear { marker, .. } = record.kind {
                        local_codes.insert(marker as usize);
                    }
                }
            }
            if include {
                parsed_experts.push((local_expert, expert, expert_intermediate, fc1, down));
            }
        }
    }
    // A slot layer binds only the codes this rank's experts use, so every resident slot holds at least one
    // projection. Descriptors and rotation tables are one E-row set.
    let tiers_markers = fitq2_slot_tiers(&local_codes)?;

    let gated = expected_gated.unwrap();
    ensure!(!(is_partial && use_ragged && gated), "{layer_prefix}: compact FITQ cache slots require ungated experts");
    let hidden = expected_hidden.unwrap();
    let global_intermediate = match ragged_layer {
        Some(summary) => {
            let full = summary.full_intermediate();
            ensure!(
                full % world == 0,
                "{layer_prefix}: intermediate {full} does not divide world {world}"
            );
            full
        }
        None => expected_uniform_intermediate.unwrap(),
    };
    let LayerShard { first: intermediate_start, width: local_intermediate } =
        routed_shard(global_intermediate, world, rank).with_context(|| layer_prefix.to_owned())?;
    check_slice(local_intermediate, hidden)?;
    check_slice(hidden, local_intermediate)?;

    let kinds_len = if gated { 3 } else { 2 };
    let descriptor_bits = if experts <= 512 { 9 } else { 10 };
    let mut descriptor_map = vec![-1i32; 3 * experts];
    let mut counts = vec![[0usize; 3]; tiers_markers.len()];
    let mut locals = vec![[0usize; 3]; experts];
    let mut tier_blocks = vec![[0usize; 3]; tiers_markers.len()];
    let mut block_offsets = vec![[0usize; 3]; experts];
    let mut expert_shards: Vec<Option<RaggedExpertShard>> = vec![None; experts];
    let init_tier = if is_partial { u8::MAX } else { 0u8 };
    let mut expert_fc1_tiers = vec![init_tier; experts];
    let mut expert_fc2_tiers = vec![init_tier; experts];

    // Pass 1: assign per-tier local slot indices, descriptor words, and (for ragged layers)
    // per-rank block counts and prefix-sum offsets in ascending slot-local order.
    let marker_of = |r: &Record| -> u32 {
        match r.kind {
            Kind::Linear { marker, .. } => marker,
            _ => unreachable!(),
        }
    };
    let tier_of = |marker: u32| -> Result<usize> {
        tiers_markers
            .iter()
            .position(|&t| t == marker as usize)
            .with_context(|| format!("{layer_prefix}: code marker {marker} absent from the layer's slots"))
    };

    let local_max_blocks = local_intermediate / 128;
    for (expert, global_expert, _expert_inter, fc1, down) in &parsed_experts {
        let fc1_marker = match fc1 {
            Fc1Source::Fused((_, r)) | Fc1Source::UngatedUp((_, r)) => marker_of(r),
            Fc1Source::Split { up: (_, r), .. } => marker_of(r),
        };
        let fc2_marker = marker_of(down.1);
        let fc1_tier = tier_of(fc1_marker)?;
        let fc2_tier = tier_of(fc2_marker)?;
        expert_fc1_tiers[*expert] = fc1_tier as u8;
        expert_fc2_tiers[*expert] = fc2_tier as u8;

        let local_blocks = if let Some(summary) = ragged_layer {
            let n_e = summary.expert_blocks(*global_expert).with_context(|| {
                format!("{layer_prefix}.experts.{global_expert}: missing ragged block count")
            })?;
            let shard = RaggedExpertShard::for_expert(n_e, *global_expert, world, rank)?;
            if !use_ragged {
                ensure!(
                    n_e >= world && shard.count_blocks > 0,
                    "{layer_prefix}.experts.{global_expert}: ragged expert has only {n_e} block(s) across world={world}, \
                     giving rank {rank} 0 blocks (zero-block rank slices are not supported in ZeroFilledFull mode)"
                );
            }
            ensure!(
                shard.count_blocks <= local_max_blocks && shard.count_blocks <= RAGGED_MAX_BLOCKS,
                "{layer_prefix}.experts.{global_expert}: ragged rank {rank} slice {} blocks exceeds max {local_max_blocks}",
                shard.count_blocks
            );
            expert_shards[*expert] = Some(shard);
            shard.count_blocks
        } else {
            local_max_blocks
        };

        let assign = |kind: RoutedProjectionKind,
                      tier: usize,
                      counts: &mut [[usize; 3]],
                      locals: &mut [[usize; 3]],
                      tier_blocks: &mut [[usize; 3]],
                      block_offsets: &mut [[usize; 3]],
                      descriptor_map: &mut [i32]|
         -> Result<()> {
            let slot = kind.slot();
            let local = counts[tier][slot];
            ensure!(
                local < (1 << descriptor_bits),
                "{layer_prefix}: expert descriptor slot overflow"
            );
            locals[*expert][slot] = local;
            block_offsets[*expert][slot] = tier_blocks[tier][slot];
            tier_blocks[tier][slot] = tier_blocks[tier][slot]
                .checked_add(if use_ragged && is_partial {
                    compact_slot_blocks(local_blocks, local_max_blocks)?
                } else {
                    local_blocks
                })
                .context("FITQ 2.0 ragged tier block total overflow")?;
            descriptor_map[slot * experts + *expert] = ((tier << descriptor_bits) | local) as i32;
            counts[tier][slot] += 1;
            Ok(())
        };
        if gated {
            assign(
                RoutedProjectionKind::Gate,
                fc1_tier,
                &mut counts,
                &mut locals,
                &mut tier_blocks,
                &mut block_offsets,
                &mut descriptor_map,
            )?;
        }
        assign(
            RoutedProjectionKind::Up,
            fc1_tier,
            &mut counts,
            &mut locals,
            &mut tier_blocks,
            &mut block_offsets,
            &mut descriptor_map,
        )?;
        assign(
            RoutedProjectionKind::Down,
            fc2_tier,
            &mut counts,
            &mut locals,
            &mut tier_blocks,
            &mut block_offsets,
            &mut descriptor_map,
        )?;
    }

    // Build `ragged_map` (`int32[3 * E]`, word = `(offset << 12) | n_blocks`, `KERNEL-DESIGN.md` §2)
    // matching PR 2 `validate_ragged_map` byte-for-byte.
    let ragged_map = if use_ragged {
        let mut map = vec![0i32; 3 * experts];
        for (expert, ..) in &parsed_experts {
            let e = *expert;
            let n_b = expert_shards[e]
                .expect("ragged layer assigns a shard to every resident expert")
                .count_blocks;
            let fc1_tier = expert_fc1_tiers[e] as usize;
            if gated {
                let gate_off = block_offsets[e][0];
                ensure!(
                    gate_off <= RAGGED_MAX_OFFSET,
                    "{layer_prefix}: ragged_map gate offset {gate_off} exceeds {RAGGED_MAX_OFFSET}"
                );
                map[e] = ((gate_off << 12) | n_b) as i32;
            }
            let up_base = if gated { tier_blocks[fc1_tier][0] } else { 0 };
            let up_off = up_base
                .checked_add(block_offsets[e][1])
                .context("FITQ 2.0 ragged_map up offset overflow")?;
            ensure!(
                up_off <= RAGGED_MAX_OFFSET,
                "{layer_prefix}: ragged_map up offset {up_off} exceeds {RAGGED_MAX_OFFSET}"
            );
            map[experts + e] = ((up_off << 12) | n_b) as i32;
            let down_off = block_offsets[e][2];
            ensure!(
                down_off <= RAGGED_MAX_OFFSET,
                "{layer_prefix}: ragged_map down offset {down_off} exceeds {RAGGED_MAX_OFFSET}"
            );
            map[2 * experts + e] = ((down_off << 12) | n_b) as i32;
        }
        Some(map)
    } else {
        None
    };

    // Validate N64-major geometry for every tier before computing buffer extents (never pad!).
    for &marker_bits in &tiers_markers {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        if tile_order == ExpertTileOrder::N64Major {
            check_n64_major_geometry(local_intermediate, hidden, tbytes)?;
            check_n64_major_geometry(hidden, local_intermediate, tbytes)?;
        }
    }

    // Build exact per-tier descriptors and ordered arena buffer list (matching V41Exl3Residency).
    let mut tiers = Vec::with_capacity(tiers_markers.len());
    let mut arena_regions = Vec::<(String, usize)>::new();
    let mut srow_header_bytes = 0u64;
    let mut empty_tier_guard_bytes = 0u64;

    for (tier_idx, &marker_bits) in tiers_markers.iter().enumerate() {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        let gate_count = counts[tier_idx][0];
        let up_count = counts[tier_idx][1];
        let down_count = counts[tier_idx][2];
        let (w13_logical, w2_logical, w13_rows_bytes) = if use_ragged {
            let block_bytes = (hidden / 16)
                .checked_mul(8)
                .and_then(|tiles| tiles.checked_mul(tbytes))
                .context("FITQ 2.0 ragged block byte extent overflow")?;
            let w13_blocks = tier_blocks[tier_idx][0] + tier_blocks[tier_idx][1];
            let w2_blocks = tier_blocks[tier_idx][2];
            (
                w13_blocks
                    .checked_mul(block_bytes)
                    .context("FITQ 2.0 ragged w13 byte extent overflow")?,
                w2_blocks
                    .checked_mul(block_bytes)
                    .context("FITQ 2.0 ragged w2 byte extent overflow")?,
                w13_blocks
                    .checked_mul(128 * 4)
                    .context("FITQ 2.0 ragged w13_srow byte extent overflow")?,
            )
        } else {
            let one = (hidden / 16) * (local_intermediate / 16) * tbytes;
            (
                (gate_count + up_count) * one,
                down_count * one,
                (gate_count + up_count) * local_intermediate * 4,
            )
        };
        let w13_arena = w13_logical.max(16);
        let w2_arena = w2_logical.max(16);
        if w13_logical == 0 {
            add(&mut empty_tier_guard_bytes, 16)?;
        }
        if w2_logical == 0 {
            add(&mut empty_tier_guard_bytes, 16)?;
        }
        arena_regions.push((format!("tier{tier_idx}_w13"), w13_arena));
        arena_regions.push((format!("tier{tier_idx}_w2"), w2_arena));

        let header = fitq_srow_header_bytes(marker_bits);
        let fixed_factor = if header > 0 {
            Some(fitq_fixed_factor(marker_bits).with_context(|| {
                format!("{layer_prefix}: FITQ tier {marker_bits} lacks canonical unit factor")
            })?)
        } else {
            None
        };
        let w2_rows_bytes = down_count * hidden * 4;
        let srow_arena = |rows_bytes: usize, guard_acc: &mut u64, hdr_acc: &mut u64| -> Result<(usize, usize)> {
            add(hdr_acc, header as u64)?;
            let logical = header + rows_bytes;
            let arena = if rows_bytes == 0 {
                add(guard_acc, 16)?;
                header + 16
            } else {
                logical
            };
            Ok((logical, arena))
        };
        let (w13_srow_logical, w13_srow_arena) =
            srow_arena(w13_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;
        let (w2_srow_logical, w2_srow_arena) =
            srow_arena(w2_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;

        tiers.push(RoutedTierStaging {
            tier_index: tier_idx,
            marker: marker_bits as u32,
            tile_bytes: tbytes,
            word_transform: RoutedWordTransform::from_marker(marker_bits as u32)?,
            tile_order,
            srow_header_bytes: header,
            srow_fixed_factor_bits: fixed_factor,
            gate_count,
            up_count,
            down_count,
            w13_logical_bytes: w13_logical,
            w13_arena_bytes: w13_arena,
            w2_logical_bytes: w2_logical,
            w2_arena_bytes: w2_arena,
            w13_srow_logical_bytes: w13_srow_logical,
            w13_srow_arena_bytes: w13_srow_arena,
            w2_srow_logical_bytes: w2_srow_logical,
            w2_srow_arena_bytes: w2_srow_arena,
        });
    }

    // Rotation sign buffers (F16 +-1.0): one copy per tier on the legacy path, one in the slot ABI.
    let gate_suh_bytes = if gated { experts * hidden * 2 } else { 0 };
    let up_suh_bytes = experts * hidden * 2;
    let down_svh_bytes = experts * hidden * 2;
    let inter_rot_bytes = experts * local_intermediate * kinds_len * 2;
    if gated {
        arena_regions.push(("gate_suh".into(), gate_suh_bytes));
    }
    arena_regions.push(("up_suh".into(), up_suh_bytes));
    arena_regions.push(("down_svh".into(), down_svh_bytes));
    arena_regions.push(("intermediate_rotations".into(), inter_rot_bytes));

    // Descriptor & scale metadata tables.
    // Short EP groups (`experts + 1 == compiled_experts`) keep a `compiled_experts`-entry
    // `global_to_combined` map with `-1` in the unused slot so `route_pack`'s compiled byte-extent
    // guard passes while `descriptor_map`, rotations, and `unit_scales` stay sized to `experts`.
    let mut global_to_combined: Vec<i32> = (0..experts as i32).collect();
    if experts < compiled_experts {
        debug_assert_eq!(experts + 1, compiled_experts);
        global_to_combined.resize(compiled_experts, -1);
    }
    let dummy_scales = vec![0i32];
    let unit_scales = vec![0x3f80_0000u32 as i32; experts];
    let descriptor_map_bytes = descriptor_map.len() * 4;
    let g2c_bytes = global_to_combined.len() * 4;
    let dummy_bytes = dummy_scales.len() * 4;
    let unit_bytes = unit_scales.len() * 4;
    let ragged_map_bytes = ragged_map.as_ref().map_or(0, |m| m.len() * 4);
    arena_regions.push(("descriptor_map".into(), descriptor_map_bytes));
    arena_regions.push(("global_to_combined".into(), g2c_bytes));
    arena_regions.push(("dummy_scales".into(), dummy_bytes));
    arena_regions.push(("unit_scales".into(), unit_bytes));
    if ragged_map_bytes > 0 {
        arena_regions.push(("ragged_map".into(), ragged_map_bytes));
    }
    let descriptor_bytes =
        (descriptor_map_bytes + g2c_bytes + dummy_bytes + unit_bytes + ragged_map_bytes) as u64;

    // Row-scale tables follow descriptor tables (matching V41Exl3Residency order).
    for tier in &tiers {
        arena_regions.push((format!("tier{}_w13_srow", tier.tier_index), tier.w13_srow_arena_bytes));
        arena_regions.push((format!("tier{}_w2_srow", tier.tier_index), tier.w2_srow_arena_bytes));
    }

    // Pass 2: build per-projection streaming source -> arena destination descriptors.
    let mut projections = Vec::with_capacity(parsed_experts.len() * kinds_len);
    let mut matrix_bytes = MatrixBytes::default();

    let mut push_proj = |expert: usize,
                         kind: RoutedProjectionKind,
                         slot_idx: usize,
                         record_name: &str,
                         record: &Record,
                         real_n_offset: usize,
                         real_n_len: usize,
                         real_k_offset: usize,
                         real_k_len: usize,
                         local_n: usize,
                         local_k: usize|
     -> Result<()> {
        let Kind::Linear { marker, sign_in } = &record.kind else {
            unreachable!()
        };
        let min_len = if use_ragged { 0 } else { 1 };
        ensure!(
            real_n_len >= min_len
                && real_k_len >= min_len
                && real_n_len <= local_n
                && real_k_len <= local_k
                && real_n_offset % 16 == 0
                && real_n_len % 16 == 0
                && real_k_offset % 16 == 0
                && real_k_len % 16 == 0
                && real_n_offset + real_n_len <= record.shape[0]
                && real_k_offset + real_k_len <= record.shape[1],
            "{record_name}: invalid routed source slice n={real_n_offset}..+{} k={real_k_offset}..+{} for local [{local_n}, {local_k}] and disk {:?}",
            real_n_len,
            real_k_len,
            record.shape
        );
        let tier_index = tier_of(*marker)?;
        let tier = &tiers[tier_index];
        let proj_slot = kind.slot();
        let tier_slot = locals[expert][proj_slot]
            + if kind == RoutedProjectionKind::Up {
                counts[tier_index][0]
            } else {
                0
            };
        let tiles_bytes = (local_k / 16) * (local_n / 16) * tier.tile_bytes;
        let row_scales_bytes = local_n * 4;
        // On ragged layers, `intermediate_rotations` retains fixed `local_intermediate` (`I_max/TP`)
        // stride per expert with unread tails zeroed (`KERNEL-DESIGN.md` §2/§3c).
        let (input_signs_bytes, output_signs_bytes) = if use_ragged {
            if kind.is_down() {
                (local_intermediate * 2, hidden * 2)
            } else {
                (hidden * 2, local_intermediate * 2)
            }
        } else {
            (local_k * 2, local_n * 2)
        };

        let sign_record = manifest
            .records
            .get(sign_in)
            .with_context(|| format!("{record_name}: missing sign_in {sign_in}"))?;

        let (tiles_buffer, srow_buffer) = if kind.is_down() {
            (format!("tier{tier_index}_w2"), format!("tier{tier_index}_w2_srow"))
        } else {
            (format!("tier{tier_index}_w13"), format!("tier{tier_index}_w13_srow"))
        };
        let (tiles_offset, srow_offset) = if use_ragged {
            let block_bytes = (hidden / 16) * 8 * tier.tile_bytes;
            let block_off = block_offsets[expert][proj_slot]
                + if kind == RoutedProjectionKind::Up && gated {
                    tier_blocks[tier_index][0]
                } else {
                    0
                };
            let s_off = if kind.is_down() {
                tier.srow_header_bytes + locals[expert][2] * hidden * 4
            } else {
                tier.srow_header_bytes + block_off * 128 * 4
            };
            (block_off * block_bytes, s_off)
        } else {
            (
                tier_slot * tiles_bytes,
                tier.srow_header_bytes + tier_slot * row_scales_bytes,
            )
        };

        let make_rot_dests = |is_hidden: bool, buf_name: &str, bytes: usize| -> Vec<(String, usize)> {
            let off = if is_hidden { expert * bytes } else { (expert * kinds_len + slot_idx) * bytes };
            vec![(buf_name.to_owned(), off)]
        };

        let (in_signs_destinations, out_signs_destinations) = match kind {
            RoutedProjectionKind::Gate => (
                make_rot_dests(true, "gate_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Up => (
                make_rot_dests(true, "up_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Down => (
                make_rot_dests(false, "intermediate_rotations", input_signs_bytes),
                make_rot_dests(true, "down_svh", output_signs_bytes),
            ),
        };

        matrix_bytes.accumulate(&MatrixBytes {
            tiles: tiles_bytes as u64,
            row_scales: row_scales_bytes as u64,
            input_signs: input_signs_bytes as u64,
            output_signs: output_signs_bytes as u64,
        })?;

        projections.push(RoutedProjectionSource {
            record_name: record_name.to_owned(),
            expert,
            kind,
            tier_index,
            tier_slot,
            marker: *marker,
            word_transform: tier.word_transform,
            tile_order,
            tile_bytes: tier.tile_bytes,
            global_shape: [record.shape[0], record.shape[1]],
            local_shape: [local_n, local_k],
            k_tile_range: real_k_offset / 16..(real_k_offset + real_k_len) / 16,
            n_tile_range: real_n_offset / 16..(real_n_offset + real_n_len) / 16,
            s_row_range: real_n_offset..real_n_offset + real_n_len,
            in_sign_range: real_k_offset..real_k_offset + real_k_len,
            out_sign_range: real_n_offset..real_n_offset + real_n_len,
            sign_in_record: sign_in.clone(),
            weights_part: PhysicalPart::from_record(record, "streams")?,
            s_row_part: PhysicalPart::from_record(record, "s_row")?,
            out_signs_part: PhysicalPart::from_record(record, "out_signs")?,
            in_signs_part: PhysicalPart::from_record(sign_record, "bits")?,
            tiles_bytes,
            row_scales_bytes,
            input_signs_bytes,
            output_signs_bytes,
            tiles_buffer,
            tiles_offset,
            srow_buffer,
            srow_offset,
            in_signs_destinations,
            out_signs_destinations,
        });
        Ok(())
    };

    for (expert, _global_expert, expert_intermediate, fc1, down) in parsed_experts {
        // MUST 1 (FORMAT-3b.md §4): for ragged layers, split each expert's real blocks across
        // TP ranks FIRST using its original `global_expert` index. Layers keeping >=95% stay
        // `ZeroFilledFull` (`local_inter = local_intermediate`); layers <95% pack compactly
        // (`local_inter = real_inter_len`) with prefix-sum offsets and `ragged_map`.
        let (real_inter_start, real_inter_len) = match expert_shards[expert] {
            Some(shard) => (shard.start_neurons(), shard.count_neurons()),
            None => (intermediate_start, local_intermediate),
        };
        let proj_local_inter = if use_ragged {
            real_inter_len
        } else {
            local_intermediate
        };
        match fc1 {
            Fc1Source::Fused((name, r)) => {
                // Fused gate_up stores gate in rows [0..I_e] and up in rows [I_e..2*I_e].
                push_proj(
                    expert,
                    RoutedProjectionKind::Gate,
                    0,
                    name,
                    r,
                    real_inter_start,
                    real_inter_len,
                    0,
                    hidden,
                    proj_local_inter,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    1,
                    name,
                    r,
                    expert_intermediate + real_inter_start,
                    real_inter_len,
                    0,
                    hidden,
                    proj_local_inter,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    hidden,
                    real_inter_start,
                    real_inter_len,
                    hidden,
                    proj_local_inter,
                )?;
            }
            Fc1Source::Split { gate, up } => {
                push_proj(
                    expert,
                    RoutedProjectionKind::Gate,
                    0,
                    gate.0,
                    gate.1,
                    real_inter_start,
                    real_inter_len,
                    0,
                    hidden,
                    proj_local_inter,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    1,
                    up.0,
                    up.1,
                    real_inter_start,
                    real_inter_len,
                    0,
                    hidden,
                    proj_local_inter,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    hidden,
                    real_inter_start,
                    real_inter_len,
                    hidden,
                    proj_local_inter,
                )?;
            }
            Fc1Source::UngatedUp((name, r)) => {
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    0,
                    name,
                    r,
                    real_inter_start,
                    real_inter_len,
                    0,
                    hidden,
                    proj_local_inter,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    1,
                    down.0,
                    down.1,
                    0,
                    hidden,
                    real_inter_start,
                    real_inter_len,
                    hidden,
                    proj_local_inter,
                )?;
            }
        }
    }

    let transient_expert_staging_bytes = routed_projections_peak_transient_bytes(&projections)?;

    let total_rotation_arena_bytes =
        (gate_suh_bytes + up_suh_bytes + down_svh_bytes + inter_rot_bytes) as u64;
    let unique_rotation_bytes = matrix_bytes
        .input_signs
        .checked_add(matrix_bytes.output_signs)
        .context("FITQ 2.0 unique rotation overflow")?;
    let extra_rotation_bytes = total_rotation_arena_bytes
        .checked_sub(unique_rotation_bytes)
        .context("FITQ 2.0 rotation accounting underflow")?;
    let (replicated_rotation_bytes, cold_rotation_bytes) = if is_partial {
        (0, extra_rotation_bytes)
    } else {
        (extra_rotation_bytes, 0)
    };
    let mut compact_slot_slack_bytes = 0;
    if is_partial && use_ragged {
        for p in &projections {
            let (tiles, scales) = p.compact_slot_slack(local_max_blocks)?;
            add(&mut compact_slot_slack_bytes, tiles as u64)?;
            add(&mut compact_slot_slack_bytes, scales as u64)?;
        }
    }
    let resident_experts = partial_set.map(|set| set.into_iter().collect());
    let layer_wide = is_partial.then(|| LayerWideFacts {
        snapshot: view.snapshot().to_owned(),
        one_input_sign: input_signs.len() == 1,
        fc2_scales,
        compact_blocks: ragged_layer.filter(|r| r.uses_ragged_storage()).map(|r| r.blocks.clone()),
        split_prefill: false,
    });

    let arena = WeightArenaLayout::new(format!("fitq2/{layer_prefix}"), arena_regions.clone())?;
    let arena_bytes = arena.bytes() as u64;
    let arena_alignment_bytes = arena.padding_bytes() as u64;

    let mut plan = RoutedLayerStaging {
        layer_prefix: layer_prefix.to_owned(),
        spark,
        world,
        rank,
        ep_groups,
        ep_rank,
        total_experts,
        experts,
        hidden,
        global_intermediate,
        local_intermediate,
        intermediate_start,
        gated,
        tile_order,
        tiers,
        descriptor_map,
        global_to_combined,
        dummy_scales,
        unit_scales,
        ragged_map,
        expert_fc1_tiers,
        expert_fc2_tiers,
        projections,
        arena_regions,
        matrix_bytes,
        replicated_rotation_bytes,
        cold_rotation_bytes,
        compact_slot_slack_bytes,
        srow_header_bytes,
        empty_tier_guard_bytes,
        descriptor_bytes,
        arena_alignment_bytes,
        arena_bytes,
        transient_expert_staging_bytes,
        resident_experts,
        layer_wide,
    };
    if plan.fills_input_sign_row_0() {
        let first = plan.projections[0].expert;
        for p in plan.projections.iter_mut().filter(|p| p.expert == first && !p.kind.is_down()) {
            let table = p.in_signs_destinations[0].0.clone();
            p.in_signs_destinations.push((table, 0));
        }
    }
    plan.verify_accounting()?;
    Ok(plan)
}

/// Plan executable routed staging descriptors for every active routed MoE layer in the checkpoint.
pub fn plan_routed_staging(
    view: &CheckpointView,
    world: usize,
    rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<BTreeMap<String, RoutedLayerStaging>> {
    plan_routed_staging_ep(view, world, rank, 1, 0, spark, a8, tile_order)
}

/// Plan executable routed staging descriptors for every active routed MoE layer in the checkpoint
/// on an `EP × TP` partition (`routed_tp = world`, `tp_rank = rank`, `ep_groups`, `ep_rank`).
#[allow(clippy::too_many_arguments)]
pub fn plan_routed_staging_ep(
    view: &CheckpointView,
    world: usize,
    rank: usize,
    ep_groups: usize,
    ep_rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<BTreeMap<String, RoutedLayerStaging>> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let count = layers(view)?;
    let mut layer_prefixes = BTreeSet::<String>::new();
    for (name, r) in &manifest.records {
        if !matches!(r.kind, Kind::Linear { .. }) || mtp(name, count) || !routed(name) {
            continue;
        }
        let (layer_prefix, _) = name
            .split_once(".experts.")
            .with_context(|| format!("{name}: missing .experts. separator"))?;
        layer_prefixes.insert(layer_prefix.to_owned());
    }
    let mut out = BTreeMap::new();
    for layer_prefix in layer_prefixes {
        let staged = plan_routed_layer_staging_ep(
            view,
            &layer_prefix,
            world,
            rank,
            ep_groups,
            ep_rank,
            spark,
            a8,
            tile_order,
        )?;
        out.insert(layer_prefix, staged);
    }
    Ok(out)
}

fn parse_fitq2_projection_global_expert(
    layer_prefix: &str,
    expected_prefix: &str,
    record_name: &str,
) -> Result<usize> {
    let tail = record_name.strip_prefix(expected_prefix).with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} does not belong to layer prefix {layer_prefix}"
        )
    })?;
    let (exp_str, _) = tail.split_once('.').with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} lacks expert suffix"
        )
    })?;
    exp_str.parse().with_context(|| {
        format!(
            "{layer_prefix}: FITQ 2.0 projection record {record_name} has invalid global expert index {exp_str:?}"
        )
    })
}

/// Extract and validate the set of global expert IDs referenced by `plan.projections` and
/// their strict local-to-global identity mapping:
/// - contiguous (`step == 1`, `proj.expert == global - start`) for `ep == 1` and `ep == 2`
/// - interleaved (`step >= 3`, `start < step`, `global == start + proj.expert * step`) for `ep >= 3`.
pub fn fitq2_plan_global_experts(plan: &RoutedLayerStaging) -> Result<BTreeSet<usize>> {
    ensure!(
        plan.experts > 0,
        "{}: FITQ 2.0 plan must own at least one routed expert",
        plan.layer_prefix
    );
    let expected_prefix = format!("{}.experts.", plan.layer_prefix);
    let kinds_len = if plan.gated { 3 } else { 2 };
    let expected_resident = if let Some(ref selected) = plan.resident_experts {
        ensure!(
            !plan.spark,
            "{}: a partial-residency FITQ 2.0 plan is a coordinator's",
            plan.layer_prefix
        );
        ensure!(
            !selected.is_empty()
                && selected.len() < plan.experts
                && selected.len() <= cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER
                && selected.windows(2).all(|w| w[0] < w[1])
                && selected.iter().all(|&e| e < plan.experts),
            "{}: invalid partial-residency resident_experts list",
            plan.layer_prefix
        );
        selected.len()
    } else {
        plan.experts
    };
    let expected_projections = expected_resident
        .checked_mul(kinds_len)
        .context("FITQ 2.0 projection count overflow")?;
    ensure!(
        plan.projections.len() == expected_projections,
        "{}: FITQ 2.0 plan has {} projections, expected {expected_projections}",
        plan.layer_prefix,
        plan.projections.len()
    );
    let mut global_experts = BTreeSet::new();
    let mut seen_roles = BTreeSet::new();
    let mut pairs = Vec::with_capacity(plan.projections.len());
    for proj in &plan.projections {
        ensure!(
            proj.expert < plan.experts,
            "{}: FITQ 2.0 projection {} local expert {} >= {}",
            plan.layer_prefix,
            proj.record_name,
            proj.expert,
            plan.experts
        );
        ensure!(
            plan.gated || proj.kind != RoutedProjectionKind::Gate,
            "{}: ungated FITQ 2.0 projection {} cannot declare Gate role",
            plan.layer_prefix,
            proj.record_name
        );
        ensure!(
            seen_roles.insert((proj.expert, proj.kind)),
            "{}: duplicate FITQ 2.0 projection ({}, {:?})",
            plan.layer_prefix,
            proj.expert,
            proj.kind
        );
        let global_expert = parse_fitq2_projection_global_expert(
            &plan.layer_prefix,
            &expected_prefix,
            &proj.record_name,
        )?;
        global_experts.insert(global_expert);
        pairs.push((global_expert, proj.expert, proj.record_name.as_str()));
    }
    if let Some(ref selected) = plan.resident_experts {
        let expected_set: BTreeSet<usize> = selected.iter().copied().collect();
        ensure!(
            global_experts == expected_set,
            "{}: partial-residency FITQ 2.0 global experts {:?} differ from resident_experts {:?}",
            plan.layer_prefix,
            global_experts,
            expected_set
        );
        for (global_expert, local_expert, record_name) in pairs {
            ensure!(
                local_expert == global_expert,
                "{}: partial-residency FITQ 2.0 projection {record_name} local expert {local_expert} != global {global_expert}",
                plan.layer_prefix
            );
        }
        return Ok(global_experts);
    }
    ensure!(
        global_experts.len() == plan.experts,
        "{}: FITQ 2.0 plan references {} distinct global experts, expected {}",
        plan.layer_prefix,
        global_experts.len(),
        plan.experts
    );
    let mut iter = global_experts.iter().copied();
    let start = iter
        .next()
        .context("FITQ 2.0 plan has empty global expert set")?;
    let step = match iter.next() {
        Some(second) => {
            let step = second
                .checked_sub(start)
                .filter(|&s| s >= 1)
                .context("FITQ 2.0 global expert step overflow")?;
            ensure!(
                step == 1 || (step >= 3 && start < step),
                "{}: FITQ 2.0 expert group must be contiguous (ep<=2, step=1) or interleaved (ep>=3, start<step); got start={start}, step={step}",
                plan.layer_prefix
            );
            for (offset, global) in iter.enumerate() {
                let local = offset + 2;
                let expected = start
                    .checked_add(local.checked_mul(step).context("FITQ 2.0 global expert overflow")?)
                    .context("FITQ 2.0 global expert overflow")?;
                ensure!(
                    global == expected,
                    "{}: FITQ 2.0 plan global experts must form progression {start} + k*{step} (expected {expected}, got {global})",
                    plan.layer_prefix
                );
            }
            step
        }
        None => 1,
    };
    for (global_expert, local_expert, record_name) in pairs {
        let expected_global = start
            .checked_add(
                local_expert
                    .checked_mul(step)
                    .context("FITQ 2.0 global expert overflow")?,
            )
            .context("FITQ 2.0 global expert overflow")?;
        ensure!(
            global_expert == expected_global,
            "{}: FITQ 2.0 projection {record_name} local expert {local_expert} disagrees with \
             EP identity index (global={global_expert}, expected={expected_global}, start={start}, step={step})",
            plan.layer_prefix
        );
    }
    Ok(global_experts)
}

/// Verify that `plan` holds the exact EP expert group defined by
/// `cuteafd_core::tp_units::fitq_expert_group` (contiguous halves for `ep == 2`, interleaved
/// `e % ep == ep_rank` for `ep >= 3`) with strict local-to-global indexing and complete coverage
/// of every expert in that group.
pub fn verify_fitq2_ep_expert_block(
    plan: &RoutedLayerStaging,
    ep_rank: usize,
    ep_groups: usize,
    total_experts: usize,
) -> Result<BTreeSet<usize>> {
    ensure!(
        ep_groups > 0 && ep_rank < ep_groups,
        "{}: invalid FITQ 2.0 EP rank {ep_rank} for ep_groups {ep_groups}",
        plan.layer_prefix
    );
    let expected_len = cuteafd_core::tp_units::fitq_ep_group_size(total_experts, ep_groups, ep_rank)
        .map_err(|_| {
            anyhow::anyhow!(
                "{}: invalid FITQ 2.0 EP group {ep_rank}/{ep_groups} for total_experts {total_experts}",
                plan.layer_prefix
            )
        })?;
    let compiled_experts =
        cuteafd_core::tp_units::fitq_ep_compiled_experts(total_experts, ep_groups).map_err(|_| {
            anyhow::anyhow!(
                "{}: invalid FITQ 2.0 EP group count {ep_groups} for total_experts {total_experts}",
                plan.layer_prefix
            )
        })?;
    ensure!(
        plan.experts == expected_len,
        "{}: FITQ 2.0 plan experts {} differs from EP{ep_groups} group {ep_rank} size {expected_len} (total {total_experts})",
        plan.layer_prefix,
        plan.experts
    );
    ensure!(
        plan.global_to_combined.len() == compiled_experts
            && plan.global_to_combined[..expected_len]
                .iter()
                .copied()
                .eq(0..expected_len as i32)
            && plan.global_to_combined[expected_len..]
                .iter()
                .all(|&v| v == -1),
        "{}: FITQ 2.0 plan global_to_combined disagrees with EP{ep_groups} group {ep_rank} (real={expected_len}, compiled={compiled_experts})",
        plan.layer_prefix
    );
    if let Some(ref selected) = plan.resident_experts {
        ensure!(
            ep_groups == 1 && ep_rank == 0,
            "{}: partial-residency FITQ 2.0 plan requires single EP group (got rank {ep_rank}/{ep_groups})",
            plan.layer_prefix
        );
        let expected_set: BTreeSet<usize> = selected.iter().copied().collect();
        ensure!(
            !expected_set.is_empty()
                && expected_set.len() == selected.len()
                && expected_set.iter().all(|&e| e < total_experts),
            "{}: partial-residency FITQ 2.0 resident_experts {:?} invalid for total_experts {total_experts}",
            plan.layer_prefix,
            selected
        );
        let expected_projections = expected_set
            .len()
            .checked_mul(if plan.gated { 3 } else { 2 })
            .context("FITQ 2.0 partial projection count overflow")?;
        ensure!(
            plan.projections.len() == expected_projections,
            "{}: partial-residency FITQ 2.0 plan has {} projections, expected {expected_projections}",
            plan.layer_prefix,
            plan.projections.len()
        );
        let expected_prefix = format!("{}.experts.", plan.layer_prefix);
        let mut seen_globals = BTreeSet::new();
        let mut seen_roles = BTreeSet::new();
        for proj in &plan.projections {
            let global = parse_fitq2_projection_global_expert(
                &plan.layer_prefix,
                &expected_prefix,
                &proj.record_name,
            )?;
            ensure!(
                expected_set.contains(&global) && proj.expert == global,
                "{}: partial-residency FITQ 2.0 projection {} global={global} local={} outside resident_experts",
                plan.layer_prefix,
                proj.record_name,
                proj.expert
            );
            ensure!(
                plan.gated || proj.kind != RoutedProjectionKind::Gate,
                "{}: ungated FITQ 2.0 projection {} cannot declare Gate role",
                plan.layer_prefix,
                proj.record_name
            );
            ensure!(
                seen_roles.insert((proj.expert, proj.kind)),
                "{}: duplicate partial-residency FITQ 2.0 projection ({}, {:?})",
                plan.layer_prefix,
                proj.expert,
                proj.kind
            );
            seen_globals.insert(global);
        }
        ensure!(
            seen_globals == expected_set,
            "{}: partial-residency FITQ 2.0 projections cover {:?}, expected {:?}",
            plan.layer_prefix,
            seen_globals,
            expected_set
        );
        return Ok(seen_globals);
    }
    let expected_projections = expected_len
        .checked_mul(if plan.gated { 3 } else { 2 })
        .context("FITQ 2.0 projection count overflow")?;
    ensure!(
        plan.projections.len() == expected_projections,
        "{}: FITQ 2.0 plan has {} projections, expected {expected_projections}",
        plan.layer_prefix,
        plan.projections.len()
    );
    let expected_prefix = format!("{}.experts.", plan.layer_prefix);
    let mut seen_globals = BTreeSet::new();
    let mut seen_roles = BTreeSet::new();
    for proj in &plan.projections {
        let global = parse_fitq2_projection_global_expert(
            &plan.layer_prefix,
            &expected_prefix,
            &proj.record_name,
        )?;
        let slot = cuteafd_core::tp_units::fitq_expert_group(global, total_experts, ep_groups)
            .map_err(|_| {
                anyhow::anyhow!(
                    "{}: FITQ 2.0 projection {} global expert {global} outside 0..{total_experts}",
                    plan.layer_prefix,
                    proj.record_name
                )
            })?;
        ensure!(
            slot.ep_rank == ep_rank,
            "{}: FITQ 2.0 projection {} global expert {global} belongs to EP group {}, not EP group {ep_rank} (ep_groups={ep_groups})",
            plan.layer_prefix,
            proj.record_name,
            slot.ep_rank
        );
        ensure!(
            proj.expert == slot.local,
            "{}: FITQ 2.0 projection {} local expert {} disagrees with EP group {ep_rank} \
             identity index {} (global={global}, ep_groups={ep_groups})",
            plan.layer_prefix,
            proj.record_name,
            proj.expert,
            slot.local
        );
        ensure!(
            plan.gated || proj.kind != RoutedProjectionKind::Gate,
            "{}: ungated FITQ 2.0 projection {} cannot declare Gate role",
            plan.layer_prefix,
            proj.record_name
        );
        ensure!(
            seen_roles.insert((proj.expert, proj.kind)),
            "{}: duplicate FITQ 2.0 projection ({}, {:?}) in EP group {ep_rank}/{ep_groups}",
            plan.layer_prefix,
            proj.expert,
            proj.kind
        );
        seen_globals.insert(global);
    }
    ensure!(
        seen_globals.len() == expected_len,
        "{}: FITQ 2.0 EP group {ep_rank}/{ep_groups} covers {} of {expected_len} experts",
        plan.layer_prefix,
        seen_globals.len()
    );
    Ok(seen_globals)
}

/// Qualified `(layer_prefix.buffer_name, bytes)` region list for one rank-wide FITQ 2.0 arena.
pub fn rank_arena_regions<'a>(
    plans: impl IntoIterator<Item = &'a RoutedLayerStaging>,
) -> Vec<(String, usize)> {
    plans
        .into_iter()
        .flat_map(|p| {
            p.arena_regions
                .iter()
                .map(move |(name, bytes)| (format!("{}.{name}", p.layer_prefix), *bytes))
        })
        .collect()
}

/// Exact single rank-wide [`WeightArenaLayout`] covering every plane of `plans`
/// (256B aligned per view, zero duplicate names, zero `"other"` bytes).
pub fn rank_arena_layout(
    device: i32,
    format: &str,
    plans: &[&RoutedLayerStaging],
) -> Result<WeightArenaLayout> {
    ensure!(
        !plans.is_empty(),
        "FITQ 2.0 rank arena layout requires at least one layer"
    );
    let first = plans[0];
    for plan in plans {
        plan.verify_accounting()?;
        ensure!(
            plan.spark == first.spark
                && plan.world == first.world
                && plan.rank == first.rank
                && plan.tile_order == first.tile_order,
            "{}: FITQ 2.0 rank layers must share spark/world/rank/tile_order ({}/{}/{}/{:?} vs {}/{}/{}/{:?})",
            plan.layer_prefix,
            plan.spark,
            plan.world,
            plan.rank,
            plan.tile_order,
            first.spark,
            first.world,
            first.rank,
            first.tile_order
        );
    }
    let regions = rank_arena_regions(plans.iter().copied());
    let id = crate::serving_capacity::expert_weight_arena_id(format, device, &regions)?;
    WeightArenaLayout::new(id, regions)
}

/// Exact resident weight accounting for an executable native FITQ 2.0 plan.
///
/// Every byte has one named owner; `other_bytes` is strictly `0`.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ResidentAccounting {
    pub exact_bytes: u64,
    pub dense_matrix_bytes: MatrixBytes,
    pub dense_arena_alignment_bytes: u64,
    pub routed_matrix_bytes: MatrixBytes,
    pub routed_replicated_rotation_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub routed_cold_rotation_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub routed_compact_slot_slack_bytes: u64,
    pub routed_srow_header_bytes: u64,
    pub routed_empty_tier_guard_bytes: u64,
    pub routed_descriptor_bytes: u64,
    pub routed_arena_alignment_bytes: u64,
    /// Strictly zero: no unattributed resident bytes are allowed.
    pub other_bytes: u64,
    pub total_resident_bytes: u64,
    /// Staged-order peak transient host staging bytes across exact, dense, and routed passes
    /// (excluded from resident). Under allocator-exact `Vec` heap capacities, runtime
    /// `peak_transient_bytes` stays `<=` this staged-order bound.
    pub peak_transient_staging_bytes: u64,
}

impl ResidentAccounting {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.other_bytes == 0,
            "FITQ 2.0 resident accounting forbids unattributed other_bytes (got {})",
            self.other_bytes
        );
        let mut expected = 0u64;
        add(&mut expected, self.exact_bytes)?;
        add(&mut expected, self.dense_matrix_bytes.total()?)?;
        add(&mut expected, self.dense_arena_alignment_bytes)?;
        add(&mut expected, self.routed_matrix_bytes.total()?)?;
        add(&mut expected, self.routed_replicated_rotation_bytes)?;
        add(&mut expected, self.routed_cold_rotation_bytes)?;
        add(&mut expected, self.routed_compact_slot_slack_bytes)?;
        add(&mut expected, self.routed_srow_header_bytes)?;
        add(&mut expected, self.routed_empty_tier_guard_bytes)?;
        add(&mut expected, self.routed_descriptor_bytes)?;
        add(&mut expected, self.routed_arena_alignment_bytes)?;
        ensure!(
            expected == self.total_resident_bytes,
            "FITQ 2.0 total_resident_bytes ({}) != sum of named components ({expected})",
            self.total_resident_bytes
        );
        Ok(())
    }

    /// Keep both sets of weights resident, loading the second only after the
    /// first has released its staging buffers. Each arena has its own padding.
    pub fn with_sequential_load(mut self, next: &Self) -> Result<Self> {
        self.validate()?;
        next.validate()?;
        add(&mut self.exact_bytes, next.exact_bytes)?;
        self.dense_matrix_bytes.accumulate(&next.dense_matrix_bytes)?;
        add(&mut self.dense_arena_alignment_bytes, next.dense_arena_alignment_bytes)?;
        self.routed_matrix_bytes.accumulate(&next.routed_matrix_bytes)?;
        add(&mut self.routed_replicated_rotation_bytes, next.routed_replicated_rotation_bytes)?;
        add(&mut self.routed_cold_rotation_bytes, next.routed_cold_rotation_bytes)?;
        add(&mut self.routed_compact_slot_slack_bytes, next.routed_compact_slot_slack_bytes)?;
        add(&mut self.routed_srow_header_bytes, next.routed_srow_header_bytes)?;
        add(&mut self.routed_empty_tier_guard_bytes, next.routed_empty_tier_guard_bytes)?;
        add(&mut self.routed_descriptor_bytes, next.routed_descriptor_bytes)?;
        add(&mut self.routed_arena_alignment_bytes, next.routed_arena_alignment_bytes)?;
        add(&mut self.total_resident_bytes, next.total_resident_bytes)?;
        self.peak_transient_staging_bytes = self.peak_transient_staging_bytes.max(next.peak_transient_staging_bytes);
        self.validate()?;
        Ok(self)
    }

    /// Replace `exact_bytes` with the exact preplanned GPU-resident exact arena byte extent
    /// (for families whose exact GPU coordinator arena differs from raw manifest disk bytes due to
    /// F32 widening, 256-byte arena alignment, or off-GPU host-mapped records) and recompute
    /// `total_resident_bytes`.
    pub fn set_resident_exact_bytes(&mut self, exact_bytes: u64) -> Result<()> {
        let non_exact = self
            .total_resident_bytes
            .checked_sub(self.exact_bytes)
            .context("FITQ 2.0 resident accounting exact_bytes exceeds total_resident_bytes")?;
        self.exact_bytes = exact_bytes;
        self.total_resident_bytes = non_exact
            .checked_add(exact_bytes)
            .context("FITQ 2.0 resident accounting total_resident_bytes overflow")?;
        self.validate()
    }
}

/// Compute exact named resident byte accounting (`other_bytes == 0`) from staged descriptors.
pub fn resident_accounting(
    exact: &[ExactTensorStaging],
    dense: &[DenseProjectionStaging],
    routed: &[&RoutedLayerStaging],
) -> Result<ResidentAccounting> {
    let mut acc = ResidentAccounting::default();
    for t in exact {
        add(&mut acc.exact_bytes, t.part.byte_length)?;
    }
    acc.peak_transient_staging_bytes = exact_batch_peak_transient_bytes(exact)?;
    if !dense.is_empty() {
        let layout = dense_staging_arena_layout("fitq2/dense", dense)?;
        for d in dense {
            acc.dense_matrix_bytes.accumulate(&d.matrix_bytes())?;
        }
        acc.peak_transient_staging_bytes = acc
            .peak_transient_staging_bytes
            .max(dense_batch_peak_transient_bytes(dense)?);
        acc.dense_arena_alignment_bytes = layout.padding_bytes() as u64;
        ensure!(
            layout.payload_bytes() as u64 == acc.dense_matrix_bytes.total()?,
            "dense arena payload disagrees with matrix sum"
        );
    }
    for layer in routed {
        layer.verify_accounting()?;
        acc.routed_matrix_bytes.accumulate(&layer.matrix_bytes)?;
        add(
            &mut acc.routed_replicated_rotation_bytes,
            layer.replicated_rotation_bytes,
        )?;
        add(
            &mut acc.routed_cold_rotation_bytes,
            layer.cold_rotation_bytes,
        )?;
        add(&mut acc.routed_compact_slot_slack_bytes, layer.compact_slot_slack_bytes)?;
        add(&mut acc.routed_srow_header_bytes, layer.srow_header_bytes)?;
        add(
            &mut acc.routed_empty_tier_guard_bytes,
            layer.empty_tier_guard_bytes,
        )?;
        add(&mut acc.routed_descriptor_bytes, layer.descriptor_bytes)?;
        add(
            &mut acc.routed_arena_alignment_bytes,
            layer.arena_alignment_bytes,
        )?;
        acc.peak_transient_staging_bytes = acc
            .peak_transient_staging_bytes
            .max(layer.transient_expert_staging_bytes);
    }
    let mut total = 0u64;
    add(&mut total, acc.exact_bytes)?;
    add(&mut total, acc.dense_matrix_bytes.total()?)?;
    add(&mut total, acc.dense_arena_alignment_bytes)?;
    add(&mut total, acc.routed_matrix_bytes.total()?)?;
    add(&mut total, acc.routed_replicated_rotation_bytes)?;
    add(&mut total, acc.routed_cold_rotation_bytes)?;
    add(&mut total, acc.routed_compact_slot_slack_bytes)?;
    add(&mut total, acc.routed_srow_header_bytes)?;
    add(&mut total, acc.routed_empty_tier_guard_bytes)?;
    add(&mut total, acc.routed_descriptor_bytes)?;
    add(&mut total, acc.routed_arena_alignment_bytes)?;
    acc.other_bytes = 0;
    acc.total_resident_bytes = total;
    acc.validate()?;
    Ok(acc)
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DenseSlice {
    /// One for matrices that stay whole. The placement solver assigns owners.
    pub tp: usize,
    pub shape: [usize; 2],
    pub bytes: MatrixBytes,
}

/// Use the same per-family geometry and loader layout as a staged projection.
/// No layout is inferred from a physical part name. `widths` as for [`plan_dense_staging`].
pub fn dense_slices(
    view: &CheckpointView,
    ranks: usize,
    expected: &BTreeMap<String, Vec<usize>>,
    widths: &'static [usize],
    split: impl Fn(&str) -> Option<CoreSplit>,
) -> Result<BTreeMap<String, DenseSlice>> {
    let manifest = view.fitq2().context("missing FITQ manifest")?;
    let projections = core(
        view,
        manifest,
        expected,
        |_| true,
        |stem| {
            split(stem).map(|split| CoreContract {
                family: "FITQ 2.0",
                widths,
                split,
                padded_outputs: false,
                view_varying: false,
            })
        },
    )?;
    projections
        .into_iter()
        .map(|(stem, p)| {
            let slice = dense_slice(&p, ranks).with_context(|| stem.clone())?;
            Ok((stem, slice))
        })
        .collect()
}

/// What one participating device holds of `projection` when `ranks` devices split it.
pub fn dense_slice(projection: &CoreProjection, ranks: usize) -> Result<DenseSlice> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let (tp, side) = match projection.split {
        CoreSplit::Whole => (1, TrellisSide::Output),
        CoreSplit::Output => (ranks, TrellisSide::Output),
        CoreSplit::Input => (ranks, TrellisSide::Input),
    };
    let layout = CoreWeightLayout::new(projection, side, 0, tp)?;
    let [payload, input_signs, output_signs] = layout.allocation_extents();
    let row_scales = layout.codebook.row_scale_bytes(layout.shape[0]) as u64;
    let bytes = MatrixBytes { tiles: payload - row_scales, row_scales, input_signs, output_signs };
    Ok(DenseSlice { tp, shape: layout.shape, bytes })
}

/// Derive FC1 halves (`1` ungated vs `2` fused gated) for a routed projection record by
/// comparing `gate_up` / `gate_up_proj` rows against its companion `down` K dimension, and
/// verifying against the family's gatedness when recognized.
pub fn routed_record_halves(
    manifest: &Manifest,
    layer: &str,
    expert: &str,
    projection: &str,
    shape: &[usize],
    family_gated: Option<bool>,
) -> Result<usize> {
    if !matches!(projection, "gate_up_proj" | "gate_up") {
        return Ok(1);
    }
    let [n, _k] = shape else {
        bail!("expected 2D routed matrix for {layer}.experts.{expert}.{projection}");
    };
    let down = [
        "down",
        "down.weight",
        "down_proj",
        "down_proj.weight",
        "w2",
        "w2.weight",
    ]
    .into_iter()
    .find_map(|suffix| manifest.records.get(&format!("{layer}.experts.{expert}.{suffix}")));
    let halves = match down {
        Some(down_rec) => {
            let [_, down_k] = down_rec.shape.as_slice() else {
                bail!("invalid down shape for {layer}.experts.{expert}");
            };
            ensure!(*down_k > 0, "zero down K for {layer}.experts.{expert}");
            if *n == *down_k {
                1usize
            } else if *n == down_k.saturating_mul(2) {
                2usize
            } else {
                bail!(
                    "{layer}.experts.{expert}.{projection}: N={n} matches neither ungated {down_k} nor fused gated {}",
                    down_k.saturating_mul(2)
                );
            }
        }
        None => {
            bail!(
                "{layer}.experts.{expert}.{projection}: missing companion down projection (down / down_proj / w2)"
            );
        }
    };
    if let Some(gated) = family_gated {
        let want = if gated { 2 } else { 1 };
        ensure!(
            halves == want,
            "{layer}.experts.{expert}.{projection}: halves={halves} disagrees with family contract (gated={gated}, expected {want})"
        );
    }
    Ok(halves)
}

/// Resident per-rank [`MatrixBytes`] of one routed FITQ 2.0 record (`ZeroFilledFull` on ragged
/// layers at >=95% fill), shared by `routed_slices` (`formats/fitq2.rs`) and EP pricing (`plan/fitq2.rs`).
#[allow(clippy::too_many_arguments)]
pub fn local_routed_slice(
    manifest: &Manifest,
    layer: &str,
    expert: &str,
    projection: &str,
    record: &Record,
    world: usize,
    rank: Option<usize>,
    family_gated: Option<bool>,
) -> Result<MatrixBytes> {
    ensure!(world != 0, "zero FITQ expert world");
    let [n, k] = record.shape.as_slice() else {
        anyhow::bail!("expected routed matrix")
    };
    let down = match projection {
        "down_proj" | "down" | "w2" => true,
        "gate_proj" | "up_proj" | "gate_up_proj" | "gate" | "up" | "gate_up" | "w1" | "w3" => false,
        _ => anyhow::bail!("unknown routed projection {projection}"),
    };
    let halves = routed_record_halves(manifest, layer, expert, projection, &record.shape, family_gated)?;
    let count = |extent: usize, bytes: u64| {
        (extent as u64)
            .checked_mul(halves as u64)
            .and_then(|v| v.checked_mul(bytes))
            .context("FITQ local vector bytes overflow")
    };
    if let Some(summary) = manifest.ragged_layer(layer) {
        let exp_idx: usize = expert
            .parse()
            .with_context(|| format!("{layer}.experts.{expert}.{projection}: invalid expert index"))?;
        let n_e = summary.expert_blocks(exp_idx).with_context(|| {
            format!("{layer}.experts.{expert}.{projection}: missing ragged summary block count")
        })?;
        let full_inter = summary.full_intermediate();
        ensure!(
            full_inter % world == 0,
            "{layer}: ragged full_intermediate {full_inter} does not divide world {world}"
        );
        let local_inter = full_inter / world;
        let hidden = if down { *n } else { *k };
        let Kind::Linear { marker, .. } = record.kind else {
            bail!("expected FITQ Linear record for {layer}.experts.{expert}.{projection}");
        };
        let tbytes = fitq2_marker_tile_bytes(marker)
            .with_context(|| format!("unknown FITQ routed marker {marker}"))? as u64;
        if summary.uses_ragged_storage() {
            // Compact ragged (<95%): rank-asymmetric across TP ranks; fixed `local_inter`
            // stride in `intermediate_rotations`, compact tiles & FC1 row scales, full down scales.
            ensure!(
                rank.is_some() || world == 1,
                "{layer}: ragged routed split requires rank-specific accounting"
            );
            let shard = RaggedExpertShard::for_expert(n_e, exp_idx, world, rank.unwrap_or(0))?;
            let real_inter = shard.count_neurons();
            ensure!(
                real_inter <= local_inter && hidden > 0 && hidden % 128 == 0,
                "{layer}.experts.{expert}.{projection}: invalid ragged slice width {real_inter} / hidden {hidden}"
            );
            let tiles = ((hidden / 16) as u64)
                .checked_mul((real_inter / 16) as u64)
                .and_then(|t| t.checked_mul(tbytes))
                .and_then(|t| t.checked_mul(halves as u64))
                .context("FITQ ragged local tile bytes overflow")?;
            return Ok(MatrixBytes {
                tiles,
                row_scales: if down { count(hidden, 4)? } else { count(real_inter, 4)? },
                input_signs: if down { count(local_inter, 2)? } else { count(hidden, 2)? },
                output_signs: if down { count(hidden, 2)? } else { count(local_inter, 2)? },
            });
        }
        ensure!(
            n_e >= world,
            "{layer}.experts.{expert}.{projection}: ragged expert has only {n_e} block(s) across world={world}, \
             giving a rank 0 blocks (zero-block rank slices are not supported in ZeroFilledFull mode)"
        );
        let (rows, columns) = if down {
            (hidden, local_inter)
        } else {
            (local_inter, hidden)
        };
        check_slice(rows, columns)?;
        let tiles = ((rows / 16) as u64)
            .checked_mul((columns / 16) as u64)
            .and_then(|t| t.checked_mul(tbytes))
            .and_then(|t| t.checked_mul(halves as u64))
            .context("FITQ ragged local tile bytes overflow")?;
        return Ok(MatrixBytes {
            tiles,
            row_scales: count(rows, 4)?,
            input_signs: count(columns, 2)?,
            output_signs: count(rows, 2)?,
        });
    }
    // A fused FC1 becomes two separately sliced projection slots, each with
    // the full input vector. FC2 splits K, keeping every output row scale.
    ensure!(n % halves == 0, "invalid fused routed N extent");
    let intermediate = if down { *k } else { n / halves };
    let shard = routed_shard(intermediate, world, rank.unwrap_or(0))?;
    // A rank-independent inventory must never price a narrow rank as a wide one.
    ensure!(
        rank.is_some() || intermediate / 128 % world == 0,
        "uneven routed split requires rank-specific accounting"
    );
    let (rows, columns) = if down { (*n, shard.width) } else { (shard.width, *k) };
    check_slice(rows, columns)?;
    let matrix = record
        .parts
        .get("streams")
        .context("routed FITQ requires packed streams")?;
    Ok(MatrixBytes {
        // Every H128 block contributes the same number of whole tiles,
        // including both FC1 halves in a fused record.
        tiles: {
            let blocks = (intermediate / 128) as u64;
            ensure!(matrix.byte_length % blocks == 0, "uneven FITQ tile blocks");
            matrix.byte_length / blocks * (shard.width / 128) as u64
        },
        row_scales: count(rows, 4)?,
        input_signs: count(columns, 2)?,
        output_signs: count(rows, 2)?,
    })
}

/// Validate per-layer programs and count the actual stored bytes. No marker
/// tensors exist. Count a shared signs record once, even across layer groups.
pub fn routed_plan(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
) -> Result<BTreeMap<String, Layer>> {
    visit(view, world, spark, a8, |_, _, _| Ok(()))
}

/// Active expert slices shared by all ranks. For uneven worlds use [`routed_rank_slices`].
pub fn routed_slices(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
) -> Result<(BTreeMap<String, Layer>, BTreeMap<String, MatrixBytes>)> {
    let mut slices = BTreeMap::new();
    let layers = inspect(view, world, None, spark, a8, |_, _, _| Ok(()), &mut slices)?;
    Ok((layers, slices))
}

/// Exact active expert matrix bytes per layer on one participating rank.
pub fn routed_rank_slices(
    view: &CheckpointView,
    world: usize,
    rank: usize,
    spark: bool,
    a8: bool,
) -> Result<(BTreeMap<String, Layer>, BTreeMap<String, MatrixBytes>)> {
    ensure!(rank < world, "invalid FITQ 2.0 routed rank {rank}/{world}");
    let mut slices = BTreeMap::new();
    let layers = inspect(view, world, Some(rank), spark, a8, |_, _, _| Ok(()), &mut slices)?;
    Ok((layers, slices))
}

fn visit(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
    visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
) -> Result<BTreeMap<String, Layer>> {
    inspect(view, world, None, spark, a8, visit, &mut BTreeMap::new())
}

fn inspect(
    view: &CheckpointView,
    world: usize,
    rank: Option<usize>,
    _spark: bool,
    a8: bool,
    mut visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
    slices: &mut BTreeMap<String, MatrixBytes>,
) -> Result<BTreeMap<String, Layer>> {
    let manifest = view.fitq2().context("expected FITQ 2.0 view")?;
    if a8 {
        manifest.a8.require_a8()?;
    }
    let count = layers(view)?;
    let family_gated = crate::plan::checkpoint::header_policy::detect_header_family(&view.config()?)
        .map(crate::plan::checkpoint::header_policy::HeaderFamily::routed_experts_are_gated);
    let mut result = BTreeMap::<String, Layer>::new();
    let mut seen = BTreeSet::new();
    let mut fc1 = BTreeMap::new();
    let mut members = Vec::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { marker, sign_in } = &r.kind else {
            continue;
        };
        if mtp(name, count) {
            continue;
        }
        let key = *marker as usize;
        if !routed(name) {
            ensure!(
                fitq_dense_code(key),
                "{name}: unsupported FITQ core code"
            );
            continue;
        }
        let (layer, tail) = name
            .split_once(".experts.")
            .context("missing FITQ expert layer")?;
        let (expert, proj) = tail.split_once('.').context("missing FITQ projection")?;
        let proj = proj.strip_suffix(".weight").unwrap_or(proj);
        let slice = local_routed_slice(manifest, layer, expert, proj, r, world, rank, family_gated)
            .with_context(|| name.clone())?;
        slices
            .entry(layer.to_owned())
            .or_default()
            .accumulate(&slice)?;
        if !matches!(proj, "down_proj" | "down" | "w2") {
            let value = (key, sign_in);
            ensure!(
                *fc1.entry((layer, expert)).or_insert(value) == value,
                "{name}: gate and up require matching codes and input signs"
            );
        }
        let entry = result.entry(layer.to_owned()).or_default();
        if !entry.codes.contains(&key) {
            entry.codes.push(key);
        }
        let signs = seen.insert(sign_in).then(|| &manifest.records[sign_in]);
        for record in std::iter::once(r).chain(signs) {
            for (field, part) in &record.parts {
                charge(entry, key, field, part)?;
                members.push((record.shard.as_str(), part, key));
            }
        }
    }
    for layer in result.values_mut() {
        layer.codes.sort_by_key(|k| trellis_width(*k));
    }
    // The slot programs run any codes of their class together.
    if !result.is_empty() {
        let codes = result.iter().map(|(layer, found)| (layer.clone(), found.codes.iter().copied().collect())).collect();
        fitq2_routed_programs_of(&codes, true)?;
    }
    members.sort_unstable_by_key(|(shard, p, _)| (*shard, p.byte_offset));
    for (shard, part, code) in members {
        visit(shard, part, code)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::trellis_core::{read_projections, CoreSplit, CoreWeightLayout};
    use crate::plan::checkpoint::{Checkpoint, CoreView};
    use cuteafd_loader_io::formats::{
        dense_trellis::TrellisSide,
        fitq2::{fixture::generate, MANIFEST},
    };
    use serde_json::Value;
    use std::fs;

    #[test]
    fn fitq2_mtp_sequential_load_sums_residency_and_reuses_staging() -> Result<()> {
        let first = ResidentAccounting {
            exact_bytes: 12, total_resident_bytes: 12, peak_transient_staging_bytes: 32, ..Default::default()
        };
        let next = ResidentAccounting {
            routed_descriptor_bytes: 24, total_resident_bytes: 24, peak_transient_staging_bytes: 16, ..Default::default()
        };
        let combined = first.clone().with_sequential_load(&next)?;
        assert_eq!(combined, next.clone().with_sequential_load(&first)?);
        assert_eq!((combined.total_resident_bytes, combined.other_bytes), (36, 0));
        assert_eq!(combined.peak_transient_staging_bytes, 32);
        let full = ResidentAccounting {
            exact_bytes: u64::MAX, total_resident_bytes: u64::MAX, ..Default::default()
        };
        assert!(full.clone().with_sequential_load(&first).is_err()); // named component overflow
        assert!(full.with_sequential_load(&next).is_err()); // total overflow
        let invalid = ResidentAccounting { other_bytes: 1, ..next.clone() };
        assert!(first.clone().with_sequential_load(&invalid).is_err());
        let stale = ResidentAccounting { total_resident_bytes: 0, ..first };
        assert!(stale.with_sequential_load(&next).is_err());
        Ok(())
    }

    #[test]
    fn view_and_dense_planner_match_allocations() -> Result<()> {
        for split in [false, true] {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let root = generate(d, split);
            let view = CheckpointView::select(d, CoreView::Original)?;
            assert!(!view.is_mc());
            let checkpoint = Checkpoint::open_view(&view)?;
            assert_eq!(checkpoint.tensors.len(), 8);
            assert_eq!(
                checkpoint.header("a").unwrap().byte_offset,
                root["meta"]["shards"][0]["data_offset"].as_u64().unwrap()
            );
            let expected = BTreeMap::from([
                ("model.layers.0.q_proj.weight".into(), vec![128, 256]),
                ("model.layers.0.k_proj.weight".into(), vec![128, 256]),
            ]);
            let core = read_projections(
                &checkpoint,
                &expected,
                |_| true,
                |_| {
                    Some(CoreContract {
                        family: "fitq2",
                        widths: &[6, 8],
                        split: CoreSplit::Input,
                        padded_outputs: false,
                        view_varying: false,
                    })
                },
            )?;
            assert_eq!(core.len(), 2);
            let slices = dense_slices(&view, 2, &expected, &[6, 8], |_| Some(CoreSplit::Input))?;
            for p in core.values() {
                for ranks in [1, 2] {
                    let layout = CoreWeightLayout::new(p, TrellisSide::Input, 0, ranks)?;
                    let payload = if p.bits == 8 { 32768 } else { 24576 };
                    assert_eq!(
                        layout.bytes,
                        payload / ranks + 4 * 128 + 2 * (128 + 256 / ranks)
                    );
                    if ranks == 2 {
                        let slice = &slices[&p.stem];
                        assert_eq!(slice.shape, layout.shape);
                        let b = &slice.bytes;
                        assert_eq!(
                            layout.allocation_extents(),
                            [b.tiles + b.row_scales, b.input_signs, b.output_signs]
                        );
                        assert_eq!(
                            (b.input_signs, b.output_signs, b.row_scales),
                            (256, 256, 512)
                        );
                    }
                    assert_eq!(layout.bytes as u64, p.resident_bytes(ranks)?);
                    assert_eq!(
                        layout.bytes as u64,
                        layout.allocation_extents().into_iter().sum::<u64>()
                    );
                }
                assert!(CoreWeightLayout::new(p, TrellisSide::Output, 0, 2).is_err());
            }
            for mode in [
                CoreView::K6Compact,
                CoreView::K8Compact,
                CoreView::Fp8Compact,
            ] {
                assert!(CheckpointView::select(d, mode)
                    .unwrap_err()
                    .to_string()
                    .contains("one quantized core"));
            }
        }
        Ok(())
    }

    fn rename(root: &mut Value, from: &str, to: &str) {
        let obj = root["tensors"].as_object_mut().unwrap();
        let value = obj.remove(from).unwrap();
        obj.insert(to.into(), value);
    }

    #[test]
    fn fused_fc1_slices_each_half_and_expands_shared_input_per_slot() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec};
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let linears = vec![
            FixtureLinearSpec {
                record_name: "model.layers.0.mlp.experts.0.gate_up.weight".into(),
                layer: 0,
                role: "proj".into(),
                shape: [512, 256],
                code: "fq6".into(),
                sign_in: "L0.in".into(),
                shard: 0,
            },
            FixtureLinearSpec {
                record_name: "model.layers.0.mlp.experts.0.down.weight".into(),
                layer: 0,
                role: "proj".into(),
                shape: [256, 256],
                code: "fq6".into(),
                sign_in: "L0.e0.d".into(),
                shard: 0,
            },
        ];
        generate_custom_checkpoint(
            d,
            1,
            1,
            Some(Some(128)),
            &[("L0.in", 256, 0, 0), ("L0.e0.d", 256, 0, 0)],
            &linears,
            &[("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)],
        );
        let view = CheckpointView::select(d, CoreView::Original)?;
        let manifest = view.fitq2().context("missing FITQ manifest")?;
        let layer = "model.layers.0.mlp";
        let gate_up_rec = &manifest.records["model.layers.0.mlp.experts.0.gate_up.weight"];
        let gate_up_slice =
            local_routed_slice(manifest, layer, "0", "gate_up", gate_up_rec, 2, None, None)?;
        assert_eq!(
            gate_up_slice,
            MatrixBytes {
                tiles: 2 * 128 * 256 * 6 / 8,
                row_scales: 2 * 128 * 4,
                input_signs: 2 * 256 * 2,
                output_signs: 2 * 128 * 2,
            }
        );
        let (storage, slices) = routed_slices(&view, 2, false, false)?;
        assert_eq!(storage[layer].signs, (32 + 64) + (32 + 32));
        assert_eq!(
            slices[layer],
            MatrixBytes {
                tiles: 2 * 128 * 256 * 6 / 8 + 256 * 128 * 6 / 8,
                row_scales: 2 * 128 * 4 + 256 * 4,
                input_signs: 2 * 256 * 2 + 128 * 2,
                output_signs: 2 * 128 * 2 + 256 * 2,
            }
        );
        // Four equal slices of the fused rows would fit H128, but each
        // independently sliced half would only have 64 rows.
        assert!(local_routed_slice(manifest, layer, "0", "gate_up", gate_up_rec, 4, None, None).is_err());
        assert!(routed_slices(&view, 4, true, false).is_err());
        Ok(())
    }

    #[test]
    fn routed_preflight_ignores_mtp_and_visits_physical_ranges_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let mut root = generate(d, true);
        rename(
            &mut root,
            "model.layers.0.q_proj.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
        );
        rename(
            &mut root,
            "model.layers.0.k_proj.weight",
            "mtp.layers.0.mlp.experts.0.up_proj.weight",
        );
        root["meta"]["a8_block_size"] = Value::Null;
        fs::write(d.join(MANIFEST), serde_json::to_vec(&root)?)?;
        let view = CheckpointView::select(d, CoreView::Original)?;
        assert!(routed_plan(&view, 1, false, true).is_err());
        assert!(routed_plan(&view, 3, true, false).is_err());
        let checkpoint = Checkpoint::inventory_view(&view)?;
        assert_eq!(
            crate::formats::exl3_classify::classify_routed_exl3_codebook(
                &checkpoint,
                "qwen4moe",
                routed
            )?,
            Some(Exl3Codebook::FitqF32)
        );
        let plan = routed_plan(&view, 2, true, false)?;
        assert_eq!(plan.len(), 1);
        let layer = &plan["model.layers.0.mlp"];
        assert_eq!(layer.codes, [1046]);
        assert_eq!(layer.stored_bytes, 24576 + 512 + 16 + 32);
        assert_eq!(layer.stored_bytes, layer.trellis + layer.signs + layer.row_scales);
        let mut visited = Vec::new();
        let plan2 = visit(&view, 1, false, false, |_, p, _| {
            visited.push(p.name.clone());
            Ok(())
        })?;
        assert_eq!(visited, ["a", "b", "c", "g"]);
        assert_eq!(plan, plan2);
        Ok(())
    }

    #[test]
    fn dense_and_routed_staging_descriptors_reconcile_with_zero_other_bytes() -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{fitq_fixed_factor, FITQ_FQ2, FITQ_FQ3, FITQ_Q_SROW_HEADER_BYTES},
            fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec},
        };

        for shards in [1usize, 2] {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let s1 = usize::from(shards == 2);
            // Rich checkpoint with dense fq6 + plain8 + fq4, mixed-tier routed fq4 + fq6 (2 experts),
            // an ungated Q-code layer (fq2 + fq3), a fused gate_up layer, and an exact norm tensor.
            let signs = [
                ("L0.in.attn", 256usize, 0i64, 0usize),
                ("L0.in.mlp", 256, 0, 0),
                ("L0.in.e0.down", 256, 0, 0),
                ("L0.in.e1.down", 256, 0, s1),
                ("L1.in.mlp", 256, 1, s1),
                ("L1.in.e0.down", 256, 1, s1),
                ("L1.in.e1.down", 256, 1, 0),
                ("L2.in.mlp", 256, 2, 0),
                ("L2.in.e0.down", 256, 2, s1),
            ];
            let lin = |record_name: &str,
                       layer: i64,
                       role: &str,
                       shape: [usize; 2],
                       code: &str,
                       sign_in: &str,
                       shard: usize| FixtureLinearSpec {
                record_name: record_name.into(),
                layer,
                role: role.into(),
                shape,
                code: code.into(),
                sign_in: sign_in.into(),
                shard,
            };
            let linears = vec![
                // Dense projections (sharing L0.in.attn)
                lin("model.layers.0.self_attn.q_proj.weight", 0, "q_proj", [256, 256], "fq6", "L0.in.attn", 0),
                lin("model.layers.0.self_attn.k_proj.weight", 0, "k_proj", [128, 256], "plain8", "L0.in.attn", s1),
                lin("model.layers.0.self_attn.v_proj.weight", 0, "v_proj", [256, 256], "fq4", "L0.in.attn", 0),
                // Layer 0 routed: gated mixed-tier fq4 (expert 0) + fq6 (expert 1)
                lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [256, 256], "fq4", "L0.in.mlp", 0),
                lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [256, 256], "fq4", "L0.in.mlp", 0),
                lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 256], "fq4", "L0.in.e0.down", s1),
                lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [256, 256], "fq6", "L0.in.mlp", s1),
                lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [256, 256], "fq6", "L0.in.mlp", s1),
                lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 256], "fq6", "L0.in.e1.down", 0),
                // Layer 1 routed: ungated Q-code pair fq2 (expert 0) + fq3 (expert 1)
                lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, "up", [256, 256], "fq2", "L1.in.mlp", 0),
                lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [256, 256], "fq2", "L1.in.e0.down", s1),
                lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, "up", [256, 256], "fq3", "L1.in.mlp", s1),
                lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, "down", [256, 256], "fq3", "L1.in.e1.down", 0),
                // Layer 2 routed: fused gate_up + down (all fq6)
                lin("model.layers.2.mlp.experts.0.gate_up_proj.weight", 2, "gate_up", [512, 256], "fq6", "L2.in.mlp", 0),
                lin("model.layers.2.mlp.experts.0.down_proj.weight", 2, "down", [256, 256], "fq6", "L2.in.e0.down", s1),
            ];
            let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", s1)];
            generate_custom_checkpoint(d, shards, 3, Some(Some(128)), &signs, &linears, &exacts);

            let view = CheckpointView::select(d, CoreView::Original)?;
            let expected = BTreeMap::from([
                ("model.layers.0.self_attn.q_proj.weight".into(), vec![256, 256]),
                ("model.layers.0.self_attn.k_proj.weight".into(), vec![128, 256]),
                ("model.layers.0.self_attn.v_proj.weight".into(), vec![256, 256]),
            ]);
            let dense = plan_dense_staging(&view, &expected, &[4, 6, 8], 0, 2, |stem| {
                Some(if stem.ends_with("k_proj") {
                    CoreSplit::Input
                } else {
                    CoreSplit::Output
                })
            })?;
            assert_eq!(dense.len(), 3);
            let key = |suffix: &str| dense.iter().find(|p| p.stem.ends_with(suffix)).unwrap().program_key();
            assert_eq!(key("q_proj"), (256, 128, 1, 6, "fitq_q4k6"));
            assert_eq!(key("k_proj"), (128, 128, 2, 8, "fitq_plain8"));
            assert_eq!(
                dense
                    .iter()
                    .find(|p| p.stem.ends_with("q_proj"))
                    .unwrap()
                    .tile_transform,
                DenseTileTransform::Fq6StagedOrder
            );
            assert_eq!(
                dense
                    .iter()
                    .find(|p| p.stem.ends_with("k_proj"))
                    .unwrap()
                    .tile_transform,
                DenseTileTransform::Plain8LaneOrder
            );
            assert_eq!(
                dense
                    .iter()
                    .find(|p| p.stem.ends_with("v_proj"))
                    .unwrap()
                    .tile_transform,
                DenseTileTransform::Fq4StagedOrder
            );
            let dense_arena = dense_staging_arena_layout("test/fitq2-dense", &dense)?;
            assert_eq!(
                dense_arena.payload_bytes(),
                dense.iter().map(|p| p.resident_bytes).sum::<usize>()
            );

            // Routed plans in both InputMajor and N64Major must have IDENTICAL resident bytes.
            let routed_im =
                plan_routed_staging(&view, 2, 1, false, true, ExpertTileOrder::InputMajor)?;
            let routed_n64 =
                plan_routed_staging(&view, 2, 1, false, true, ExpertTileOrder::N64Major)?;
            assert_eq!(routed_im.len(), 3);
            for (prefix, im) in &routed_im {
                let n64 = &routed_n64[prefix];
                assert_eq!(im.arena_bytes, n64.arena_bytes, "{prefix} N64-major changed resident bytes");
                assert_eq!(im.matrix_bytes, n64.matrix_bytes);
                im.arena_layout(format!("im/{prefix}"))?;
                n64.arena_layout(format!("n64/{prefix}"))?;
            }

            // Mixed-tier layer 0 (fq4 + fq6): tier 0 uses Fq4StagedOrder (#1056) and tier 1 uses Fq6StagedOrder.
            let l0 = &routed_n64["model.layers.0.mlp"];
            assert!(l0.gated);
            assert_eq!(l0.tiers.len(), 2);
            assert_eq!(l0.tiers[0].marker, 4);
            assert_eq!(l0.tiers[0].word_transform, RoutedWordTransform::Fq4StagedOrder);
            assert_eq!(l0.tiers[1].marker, FITQ_Q4K6 as u32);
            assert_eq!(l0.tiers[1].word_transform, RoutedWordTransform::Fq6StagedOrder);
            assert_eq!(l0.expert_fc1_tiers, vec![0, 1]);
            assert_eq!(l0.expert_fc2_tiers, vec![0, 1]);

            // Ungated Q-code layer 1 (fq2 + fq3): no gate_suh, exact 16-byte headers + fixed factors, planar.
            let l1 = &routed_n64["model.layers.1.mlp"];
            assert!(!l1.gated);
            assert!(!l1.arena_regions.iter().any(|(name, _)| name == "gate_suh"));
            assert_eq!(l1.tiers[0].marker, FITQ_FQ2 as u32);
            assert_eq!(l1.tiers[0].word_transform, RoutedWordTransform::Planar);
            assert_eq!(l1.tiers[0].srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
            assert_eq!(l1.tiers[0].srow_fixed_factor_bits, fitq_fixed_factor(FITQ_FQ2));
            assert_eq!(l1.tiers[1].marker, FITQ_FQ3 as u32);
            assert_eq!(l1.tiers[1].word_transform, RoutedWordTransform::Planar);
            assert_eq!(l1.tiers[1].srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
            assert_eq!(l1.tiers[1].srow_fixed_factor_bits, fitq_fixed_factor(FITQ_FQ3));

            // Fused layer 2 (all fq6): gate/up split into independent ranges on rank 1 of TP2.
            let l2 = &routed_n64["model.layers.2.mlp"];
            assert!(l2.gated);
            assert_eq!(l2.local_intermediate, 128);
            assert_eq!(l2.intermediate_start, 128);
            let gate = l2.projections.iter().find(|p| p.kind == RoutedProjectionKind::Gate).unwrap();
            let up = l2.projections.iter().find(|p| p.kind == RoutedProjectionKind::Up).unwrap();
            assert_eq!(gate.s_row_range, 128..256);
            assert_eq!(up.s_row_range, 384..512);
            assert_eq!(gate.word_transform, RoutedWordTransform::Fq6StagedOrder);
            assert_eq!(up.word_transform, RoutedWordTransform::Fq6StagedOrder);

            // Exact resident accounting: other_bytes == 0, tamper fails closed.
            let exact = plan_exact_staging(&view)?;
            assert_eq!(exact.len(), 1);
            let routed_refs: Vec<&RoutedLayerStaging> = routed_n64.values().collect();
            let mut accounting = resident_accounting(&exact, &dense, &routed_refs)?;
            assert_eq!(accounting.other_bytes, 0);
            assert_eq!(accounting.exact_bytes, 512);
            accounting.validate()?;
            accounting.other_bytes = 1;
            assert!(accounting.validate().is_err());
            accounting.other_bytes = 0;
            accounting.total_resident_bytes += 1;
            assert!(accounting.validate().is_err());
        }
        Ok(())
    }

    /// #1053: three and four codes per layer plan in ascending tile bytes (run 2's
    /// fq1p25 + fq1p75 + fq2; the design's T4 and T5 sets); five codes, plain8 and unknown markers refuse.
    #[test]
    fn three_and_four_code_layers_order_by_tile_bytes() -> Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{
            FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5,
            FITQ_Q4K6,
        };
        let tiers = |codes: &[usize]| fitq2_slot_tiers(&codes.iter().copied().collect());
        assert_eq!(tiers(&[FITQ_FQ2, FITQ_FQ1P75, FITQ_FQ1P25])?, [FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]);
        assert_eq!(tiers(&[4, FITQ_FQ2, FITQ_FQ0P75])?, [FITQ_FQ0P75, FITQ_FQ2, 4]);
        assert_eq!(tiers(&[FITQ_FQ3, FITQ_FQ2, FITQ_FQ1P25, FITQ_FQ0P5])?,
            [FITQ_FQ0P5, FITQ_FQ1P25, FITQ_FQ2, FITQ_FQ3]);
        // Marker order is not tile order: fq2p5 (10325, 80 B) sorts before fq3p5 (10235, 112 B).
        assert_eq!(tiers(&[FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_FQ2])?, [FITQ_FQ2, FITQ_Q3K2P5, FITQ_Q2K3P5]);
        assert_eq!(tiers(&[FITQ_FQ1P75, FITQ_FQ3, FITQ_Q4K6])?, [FITQ_FQ1P75, FITQ_FQ3, FITQ_Q4K6]);
        assert!(tiers(&[FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1P25, FITQ_FQ2, FITQ_FQ3]).is_err());
        assert!(tiers(&[FITQ_FQ1P25, FITQ_FQ2, 8]).is_err());
        assert!(tiers(&[FITQ_FQ1P25, FITQ_FQ2, 20_200]).is_err());
        assert!(tiers(&[]).is_err());
        Ok(())
    }

    #[test]
    fn ungated_w1_general_spark_pairs_and_explicit_mtp_routed_staging_work_and_gate_only_refuses()
    -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q_SROW_HEADER_BYTES},
            fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec},
        };

        let lin = |record_name: &str, layer: i64, shape: [usize; 2], code: &str, sign_in: &str| {
            FixtureLinearSpec {
                record_name: record_name.into(),
                layer,
                role: "proj".into(),
                shape,
                code: code.into(),
                sign_in: sign_in.into(),
                shard: 0,
            }
        };

        // 1. Ungated `w1`+`w2` backbone + explicit `mtp_layers.0` with `fq2p5+fq3p5` on Spark world=2.
        {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let signs = [
                ("L0.in.experts", 128usize, 0i64, 0usize),
                ("L0.in.e0.w2", 256, 0, 0),
                ("L0.in.e1.w2", 256, 0, 0),
                ("mtp.in.experts", 128, 1, 0),
                ("mtp.in.e0.w2", 256, 1, 0),
                ("mtp.in.e1.w2", 256, 1, 0),
            ];
            let linears = vec![
                // Backbone ungated w1/w2 with fq2p5 (e0) + fq3p5 (e1)
                lin("layers.0.experts.0.w1.weight", 0, [256, 128], "fq2p5", "L0.in.experts"),
                lin("layers.0.experts.0.w2.weight", 0, [128, 256], "fq2p5", "L0.in.e0.w2"),
                lin("layers.0.experts.1.w1.weight", 0, [256, 128], "fq3p5", "L0.in.experts"),
                lin("layers.0.experts.1.w2.weight", 0, [128, 256], "fq3p5", "L0.in.e1.w2"),
                // Explicit MTP ungated w1/w2 with fq2p5 + fq3p5
                lin("mtp_layers.0.experts.0.w1.weight", 1, [256, 128], "fq2p5", "mtp.in.experts"),
                lin("mtp_layers.0.experts.0.w2.weight", 1, [128, 256], "fq2p5", "mtp.in.e0.w2"),
                lin("mtp_layers.0.experts.1.w1.weight", 1, [256, 128], "fq3p5", "mtp.in.experts"),
                lin("mtp_layers.0.experts.1.w2.weight", 1, [128, 256], "fq3p5", "mtp.in.e1.w2"),
            ];
            generate_custom_checkpoint(d, 1, 1, Some(None), &signs, &linears, &[]);
            let view = CheckpointView::select(d, CoreView::Original)?;

            // General pair `fq2p5+fq3p5` works on Spark world=2 for `routed_slices` & `plan_routed_staging`,
            // while A8 remains refused because `a8_block_size` is `null` (`WholeToken`).
            assert!(routed_slices(&view, 2, true, true).is_err());
            let (spark_layers, spark_slices) = routed_slices(&view, 2, true, false)?;
            assert_eq!(spark_layers.len(), 1);
            assert!(spark_layers.contains_key("layers.0"));
            assert!(!spark_layers.contains_key("mtp_layers.0"));
            assert_eq!(spark_layers["layers.0"].codes, vec![FITQ_Q3K2P5, FITQ_Q2K3P5]);

            let staged =
                plan_routed_staging(&view, 2, 1, true, false, ExpertTileOrder::InputMajor)?;
            assert_eq!(staged.len(), 1);
            let l0 = &staged["layers.0"];
            assert!(l0.spark);
            assert!(!l0.gated);
            assert!(!l0.arena_regions.iter().any(|(n, _)| n == "gate_suh"));
            assert_eq!(l0.tiers.len(), 2);
            assert_eq!(l0.tiers[0].marker, FITQ_Q3K2P5 as u32);
            assert_eq!(l0.tiers[0].srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
            assert_eq!(l0.tiers[1].marker, FITQ_Q2K3P5 as u32);
            assert_eq!(l0.tiers[1].srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
            assert_eq!(l0.matrix_bytes, spark_slices["layers.0"]);
            l0.verify_accounting()?;

            // EP2 x TP2 partitions the 2 experts across 2 EP groups, each with the code of its own expert.
            let ep0 = plan_routed_layer_staging_ep(
                &view,
                "layers.0",
                2,
                1,
                2,
                0,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let ep1 = plan_routed_layer_staging_ep(
                &view,
                "layers.0",
                2,
                1,
                2,
                1,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            assert!(ep0.spark && ep1.spark);
            assert_eq!((ep0.experts, ep1.experts), (1, 1));
            let markers = |plan: &RoutedLayerStaging| plan.tiers.iter().map(|t| t.marker as usize).collect::<Vec<_>>();
            assert_eq!((markers(&ep0), markers(&ep1)), (vec![FITQ_Q3K2P5], vec![FITQ_Q2K3P5]));
            assert!(ep0.projections.iter().all(|p| p.record_name.contains(".experts.0.")));
            assert!(ep1.projections.iter().all(|p| p.record_name.contains(".experts.1.")));
            ep0.verify_accounting()?;
            ep1.verify_accounting()?;
            assert!(plan_routed_layer_staging_ep(&view, "layers.0", 2, 1, 3, 0, true, false, ExpertTileOrder::InputMajor).is_err());
            assert!(plan_routed_layer_staging_ep(&view, "layers.0", 2, 1, 2, 2, true, false, ExpertTileOrder::InputMajor).is_err());

            // Explicit MTP `layer_prefix = "mtp_layers.0"` succeeds while `plan_routed_staging` skipped it.
            let mtp = plan_routed_layer_staging(
                &view,
                "mtp_layers.0",
                1,
                0,
                false,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            assert!(!mtp.spark);
            assert!(!mtp.gated);
            assert_eq!(mtp.experts, 2);
            assert_eq!(mtp.local_intermediate, 256);
            mtp.verify_accounting()?;
        }

        // 2. Broken gated `{gate_proj, down_proj}` (missing `up_proj`) MUST STILL fail closed!
        {
            let dir = tempfile::tempdir()?;
            let d = dir.path();
            let signs = [
                ("L0.in.mlp", 128usize, 0i64, 0usize),
                ("L0.in.e0.down", 256, 0, 0),
            ];
            let linears = vec![
                lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, [256, 128], "fq4", "L0.in.mlp"),
                lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, [128, 256], "fq4", "L0.in.e0.down"),
            ];
            generate_custom_checkpoint(d, 1, 1, Some(Some(128)), &signs, &linears, &[]);
            let view = CheckpointView::select(d, CoreView::Original)?;
            let err = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)
                .expect_err("broken gate_proj-only layer must fail closed");
            assert!(
                err.to_string().contains("invalid FC1 projection combination"),
                "unexpected error: {err:#}"
            );
        }
        Ok(())
    }

    /// A layer stages its own experts, also beside a layer whose name begins alike.
    #[test]
    fn a_layer_stages_its_own_records() -> Result<()> {
        use crate::formats::fitq2_writer_fixture::write_routed_code_fixture;
        let dir = tempfile::tempdir()?;
        let mut layers: Vec<&[(&str, &str)]> = vec![&[("fq3p5", "fq3p5"); 2]; 11];
        layers[0] = &[("fq2p5", "fq3p5"); 2];
        layers[10] = &[("fq3p5", "fq3p5"); 3];
        write_routed_code_fixture(dir.path(), 256, 256, &layers)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for (layer, experts) in [(1, 2), (10, 3)] {
            let plan = plan_routed_layer_staging(&view, &format!("model.layers.{layer}.mlp"), 1, 0, false, false,
                ExpertTileOrder::InputMajor)?;
            assert_eq!(plan.experts, experts);
            assert!(plan.projections.iter().all(|p| p.record_name.starts_with(&format!("model.layers.{layer}.mlp."))));
        }
        Ok(())
    }

    /// The inventory takes what the slot programs run: any two codes of a class in one layer, alone or beside a
    /// layer with other codes.
    #[test]
    fn inventory_takes_a_two_code_layer_of_a_slot_package() -> Result<()> {
        use crate::formats::fitq2_writer_fixture::write_routed_code_fixture;
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q3K5P5};
        let layers = |layers: &[&[(&str, &str)]]| -> Result<BTreeMap<String, Layer>> {
            let dir = tempfile::tempdir()?;
            write_routed_code_fixture(dir.path(), 256, 256, layers)?;
            routed_plan(&CheckpointView::select(dir.path(), CoreView::Original)?, 1, false, false)
        };
        let two: &[(&str, &str)] = &[("fq2", "fq6"), ("fq6", "fq2")];
        assert_eq!(layers(&[two])?["model.layers.0.mlp"].codes, [FITQ_FQ2, FITQ_Q4K6]);
        let plan = layers(&[&[("fq2", "fq3"), ("fq4", "fq6")], two])?;
        assert_eq!(plan["model.layers.0.mlp"].codes, [FITQ_FQ2, FITQ_FQ3, 4, FITQ_Q4K6]);
        assert_eq!(plan["model.layers.1.mlp"].codes, [FITQ_FQ2, FITQ_Q4K6]);
        // The slot programs run the layer beside one with only fq5p5 too.
        let plan = layers(&[two, &[("fq5p5", "fq5p5"); 2]])?;
        assert_eq!(plan["model.layers.1.mlp"].codes, [FITQ_Q3K5P5]);
        // No slot program runs a layer with five codes, so nothing runs the two-code layer beside it.
        let five: &[(&str, &str)] = &[("fq2", "fq3"), ("fq4", "fq5"), ("fq6", "fq2")];
        let error = format!("{:#}", layers(&[two, five]).map(drop).unwrap_err());
        assert!(error.contains("slot layers hold 1 to 4 distinct codes"), "{error}");
        Ok(())
    }

    /// #1053 (a3): a malformed slot checkpoint is refused by name, never a panic.
    #[test]
    fn slot_staging_refuses_an_expert_without_a_down_projection() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec};
        let broken = tempfile::tempdir()?;
        let lin = |name: String, shape: [usize; 2], code: &str, sign: &str| FixtureLinearSpec {
            record_name: name, layer: 0, role: "proj".into(), shape, code: code.into(), sign_in: sign.into(), shard: 0 };
        let mut linears = Vec::new();
        for (expert, code) in [(0, "fq1"), (1, "fq2"), (2, "fq3")] {
            let prefix = format!("model.layers.0.mlp.experts.{expert}");
            for projection in ["gate_proj", "up_proj"] {
                linears.push(lin(format!("{prefix}.{projection}.weight"), [256, 256], code, "L0.in"));
            }
            if expert < 2 {
                linears.push(lin(format!("{prefix}.down_proj.weight"), [256, 256], code, &format!("L0.e{expert}.d")));
            }
        }
        generate_custom_checkpoint(broken.path(), 1, 1, Some(Some(128)),
            &[("L0.in", 256, 0, 0), ("L0.e0.d", 256, 0, 0), ("L0.e1.d", 256, 0, 0)], &linears,
            &[("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)]);
        let view = CheckpointView::select(broken.path(), CoreView::Original)?;
        let error = format!("{:#}", plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)
            .unwrap_err());
        assert!(error.contains("experts.2") && error.contains("down"), "{error}");
        Ok(())
    }

    #[test]
    fn interleaved_uneven_ep_groups_stage_and_verify_real_experts_only() -> Result<()> {
        use crate::formats::fitq2_writer_fixture::write_routed_code_fixture;
        // 7 experts across EP5: group sizes [2, 2, 1, 1, 1], compiled_experts = 2.
        // Group 0: {0, 5}, Group 1: {1, 6}, Group 2: {2}, Group 3: {3}, Group 4: {4}.
        let dir = tempfile::tempdir()?;
        let codes: &[(&str, &str)] = &[
            ("fq4", "fq4"),
            ("fq3", "fq3"),
            ("fq4", "fq3"),
            ("fq2", "fq2"),
            ("fq3", "fq4"),
            ("fq4", "fq4"),
            ("fq2", "fq3"),
        ];
        write_routed_code_fixture(dir.path(), 256, 256, &[codes])?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;

        let full = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let mut all_globals = BTreeSet::new();
        let mut sum_matrix = MatrixBytes::default();
        for ep_rank in 0..5usize {
            let plan = plan_routed_layer_staging_ep(
                &view,
                "model.layers.0.mlp",
                1,
                0,
                5,
                ep_rank,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let expected_size = if ep_rank < 2 { 2 } else { 1 };
            assert_eq!(plan.experts, expected_size);
            assert_eq!(plan.descriptor_map.len(), 3 * expected_size);
            assert_eq!(plan.unit_scales.len(), expected_size);
            if expected_size == 2 {
                assert_eq!(plan.global_to_combined, vec![0, 1]);
            } else {
                // Short group keeps compiled_experts=2 entries with trailing -1 for route_pack.
                assert_eq!(plan.global_to_combined, vec![0, -1]);
            }
            plan.verify_accounting()?;
            let globals = verify_fitq2_ep_expert_block(&plan, ep_rank, 5, 7)?;
            assert_eq!(fitq2_plan_global_experts(&plan)?, globals);
            for (local, &g) in globals.iter().enumerate() {
                assert_eq!(g, ep_rank + local * 5);
                assert!(all_globals.insert(g));
            }
            // Wrong EP rank must fail closed.
            assert!(verify_fitq2_ep_expert_block(&plan, (ep_rank + 1) % 5, 5, 7).is_err());
            // Tampering trailing -1 on a short group must fail closed.
            if expected_size == 1 {
                let mut bad = plan.clone();
                bad.global_to_combined[1] = 0;
                assert!(verify_fitq2_ep_expert_block(&bad, ep_rank, 5, 7).is_err());
            }
            sum_matrix.tiles += plan.matrix_bytes.tiles;
            sum_matrix.row_scales += plan.matrix_bytes.row_scales;
            sum_matrix.input_signs += plan.matrix_bytes.input_signs;
            sum_matrix.output_signs += plan.matrix_bytes.output_signs;
        }
        assert_eq!(all_globals, (0..7).collect());
        assert_eq!(sum_matrix, full.matrix_bytes);

        // EP == 2 stays contiguous halves (even and odd E: 7 experts -> [0..4) and [4..7), compiled=4).
        let ep2_0 = plan_routed_layer_staging_ep(
            &view, "model.layers.0.mlp", 1, 0, 2, 0, true, false, ExpertTileOrder::InputMajor,
        )?;
        let ep2_1 = plan_routed_layer_staging_ep(
            &view, "model.layers.0.mlp", 1, 0, 2, 1, true, false, ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(ep2_0.experts, 4);
        assert_eq!(ep2_1.experts, 3);
        assert_eq!(ep2_0.global_to_combined, vec![0, 1, 2, 3]);
        assert_eq!(ep2_1.global_to_combined, vec![0, 1, 2, -1]);
        assert_eq!(fitq2_plan_global_experts(&ep2_0)?, BTreeSet::from([0usize, 1, 2, 3]));
        assert_eq!(fitq2_plan_global_experts(&ep2_1)?, BTreeSet::from([4usize, 5, 6]));
        assert_eq!(verify_fitq2_ep_expert_block(&ep2_0, 0, 2, 7)?, BTreeSet::from([0usize, 1, 2, 3]));
        assert_eq!(verify_fitq2_ep_expert_block(&ep2_1, 1, 2, 7)?, BTreeSet::from([4usize, 5, 6]));
        // Reject synthetic interleaved step=2 plans (EP2 must stay contiguous).
        let mut bogus_step2 = ep2_1.clone();
        for proj in &mut bogus_step2.projections {
            let new_global = proj.expert * 2;
            let suffix = proj.record_name.rsplit_once('.').unwrap().1;
            proj.record_name = format!("model.layers.0.mlp.experts.{new_global}.{suffix}");
        }
        assert!(fitq2_plan_global_experts(&bogus_step2).is_err());
        Ok(())
    }

    /// Claude `#53738` (1): `routed_record_halves` must fail closed when a `gate_up` /
    /// `gate_up_proj` record lacks its companion `down` / `down_proj` / `w2` record.
    #[test]
    fn routed_record_halves_refuses_missing_companion_down_projection() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec};
        let broken = tempfile::tempdir()?;
        let linears = vec![FixtureLinearSpec {
            record_name: "model.layers.0.mlp.experts.0.gate_up_proj.weight".into(),
            layer: 0,
            role: "proj".into(),
            shape: [256, 256],
            code: "fq4".into(),
            sign_in: "L0.in".into(),
            shard: 0,
        }];
        generate_custom_checkpoint(
            broken.path(),
            1,
            1,
            Some(Some(128)),
            &[("L0.in", 256, 0, 0)],
            &linears,
            &[("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)],
        );
        let view = CheckpointView::select(broken.path(), CoreView::Original)?;
        let manifest = view.fitq2().context("missing FITQ manifest")?;
        for family_gated in [None, Some(false), Some(true)] {
            let err = format!(
                "{:#}",
                routed_record_halves(
                    manifest,
                    "model.layers.0.mlp",
                    "0",
                    "gate_up_proj",
                    &[256, 256],
                    family_gated,
                )
                .unwrap_err()
            );
            assert!(
                err.contains("missing companion down projection"),
                "family_gated={family_gated:?}: expected missing companion down error, got: {err}"
            );
        }
        Ok(())
    }
}
