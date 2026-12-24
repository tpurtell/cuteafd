//! FITQ 2.0 planning and executable staging descriptors by logical record.
//! Stored signs are bitsets. Each device projection owns native 16-bit F16 sign
//! vectors (`0x3c00`/`0xbc00`), plus FP32 row scales.
use super::trellis_core::{CoreContract, CoreProjection, CoreSplit, CoreWeightLayout};
use crate::{
    families::deepseek_v41::v41_exl3::fitq_decoder_pair,
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::{
    formats::{
        dense_trellis::TrellisSide,
        exl3_contract::{mtp, routed},
        exl3_storage::{
            core_width, fitq_dense_code, fitq_fixed_factor, fitq_srow_header_bytes, tile_bytes,
            trellis_width, FITQ_Q4K6,
        },
        fitq2::{
            check_n64_major_geometry, check_slice, fitq2_marker_tile_bytes, is_low_fitq2_marker,
            is_packed_fitq2_marker, slots::code_kind, tile_word_transform, Kind, Manifest, Record,
            TileWordTransform,
        },
    },
    Exl3Codebook, SafetensorsTensorMetadata,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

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
    /// Planar `[C][F]` words unchanged (`fq4p5`, `fq5`, `fq5p5`).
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

/// Most distinct FITQ 2.0 codes one routed layer may plan (the slot ABI's four slots, #1053).
pub const FITQ2_MAX_ROUTED_TIERS: usize = 4;

/// Resolve the ordered routed decoder tiers for one layer's set of FITQ 2.0 markers.
///
/// - One or two standard `fq2..fq6` codes keep the exported `fitq_decoder_pair` rules (including
///   1-bit-apart spacing and the canonical empty sibling of a flat layer).
/// - One or two codes including a sub-2-bit low code (`20050..20175`, `#1051`/`#1052`) lift the
///   1-bit-apart restriction and order ascending by tile bytes; a single low code is the canonical
///   flat form `[x, x]`.
/// - Three or four codes (#1053) extend the same ascending tile-byte order. They plan and price,
///   but no routed kernel decodes them yet: the EXL3 executor refuses such layers at bind.
pub fn fitq2_routed_tiers(codes: &BTreeSet<usize>) -> Result<Vec<usize>> {
    ensure!(
        !codes.is_empty() && codes.len() <= FITQ2_MAX_ROUTED_TIERS,
        "FITQ 2.0 routed layers support 1 to {FITQ2_MAX_ROUTED_TIERS} distinct codes (got {codes:?})"
    );
    let has_low = codes
        .iter()
        .any(|&c| u32::try_from(c).is_ok_and(is_low_fitq2_marker));
    if codes.len() <= 2 && !has_low {
        return Ok(fitq_decoder_pair(codes, Exl3Codebook::FitqF32)?.to_vec());
    }
    let mut ordered = Vec::with_capacity(codes.len());
    for &c in codes {
        let marker = u32::try_from(c).context("FITQ 2.0 routed code overflow")?;
        ensure!(
            is_packed_fitq2_marker(marker),
            "unsupported FITQ 2.0 routed code marker {marker}"
        );
        let width = fitq2_marker_tile_bytes(marker)
            .with_context(|| format!("missing tile width for FITQ 2.0 marker {marker}"))?;
        ordered.push((width, c));
    }
    ordered.sort_unstable();
    Ok(match ordered.as_slice() {
        [(_, only)] => vec![*only, *only],
        _ => ordered.into_iter().map(|(_, code)| code).collect(),
    })
}

/// How one routed FITQ 2.0 layer is laid out for its native programs (#1053, DESIGN-1053 1.4).
///
/// - `Paired`: today's exported pair and flat programs. Tiers are the legacy resolver's pair (a flat
///   layer keeps its empty sibling), descriptors and rotation tables are strided `E x T`; byte-identical
///   to every arena before #1053.
/// - `Slots`: the general kernel's slot ABI. Tiers are the rank's own distinct codes (1..=4, ascending
///   tile bytes, every slot resident), descriptors `3 x E` and one `E`-row set of rotation tables
///   (`total_experts = E`, D10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fitq2RoutedAbi {
    #[default]
    Paired,
    Slots,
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

/// The exported pair whose program decodes all of `codes`, if there is one.
fn exported_pair(codes: &BTreeSet<usize>) -> Option<[usize; 2]> {
    let tiers = fitq2_routed_tiers(codes).ok()?;
    cuteafd_ffi::FITQ_ROUTED_PAIRS.iter().copied().find(|pair| pair.as_slice() == tiers.as_slice())
}

/// The routed ABI a checkpoint's backbone layers bind (DESIGN-1053 1.4), the one rule of every
/// family: `Paired` when one exported pair decodes all their codes together (each layer then stages
/// that pair, also when it holds only one of its codes); otherwise `Slots` (3+ codes, or codes no
/// pair program decodes, such as the low pairs), whose codes must all lie in one slot class.
pub fn fitq2_routed_abi(view: &CheckpointView) -> Result<Fitq2RoutedAbi> {
    routed_abi_of(&fitq2_layer_codes(view)?)
}

fn routed_abi_of(codes: &BTreeMap<String, BTreeSet<usize>>) -> Result<Fitq2RoutedAbi> {
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    if codes.is_empty() {
        return Ok(Fitq2RoutedAbi::Paired);
    }
    let all = codes.values().flatten().copied().collect::<BTreeSet<_>>();
    if exported_pair(&all).is_some() {
        return Ok(Fitq2RoutedAbi::Paired);
    }
    for (prefix, layer) in codes {
        fitq2_slot_tiers(layer).with_context(|| prefix.clone())?;
    }
    SlotClass::for_codes(all)
        .context("FITQ 2.0 checkpoint needs the slot ABI, but no slot class holds all its routed codes")?;
    Ok(Fitq2RoutedAbi::Slots)
}

/// The routed programs of a checkpoint staged by the shared planner ([`plan_routed_staging_abi`],
/// NemoChonk): the family's exported pair (`pair`) when [`fitq2_routed_abi`] keeps the paired
/// layout, otherwise the slot programs of its layers' codes (`gated`: the experts' activation).
pub fn fitq2_shared_routed_programs(
    view: &CheckpointView,
    gated: bool,
    pair: impl FnOnce() -> Result<Vec<usize>>,
) -> Result<Fitq2RoutedPrograms> {
    fitq2_routed_programs_of(&fitq2_layer_codes(view)?, gated, pair)
}

/// [`fitq2_shared_routed_programs`] for the routed codes of each layer.
pub fn fitq2_routed_programs_of(
    codes: &BTreeMap<String, BTreeSet<usize>>,
    gated: bool,
    pair: impl FnOnce() -> Result<Vec<usize>>,
) -> Result<Fitq2RoutedPrograms> {
    match routed_abi_of(codes)? {
        Fitq2RoutedAbi::Paired => {
            let tiers = pair()?;
            let pair = <[usize; 2]>::try_from(tiers.as_slice())
                .map_err(|_| anyhow::anyhow!("FITQ 2.0 decoder tiers {tiers:?} are not one pair"))?;
            Ok(Fitq2RoutedPrograms::Paired(pair))
        }
        Fitq2RoutedAbi::Slots => {
            Fitq2RoutedPrograms::slots(codes.iter().map(|(prefix, codes)| (prefix.clone(), codes)), gated)
        }
    }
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
    /// The class of the package it lies in, which its `bits` name.
    pub package: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    /// The program's own class. In class H packages of GLM Flash and Hy4-flash the INT8 decode is class X's
    /// (`SlotClass::holds`).
    pub class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    pub kernel: cuteafd_loader_io::formats::fitq2::slots::SlotKernel,
    pub tile_order: ExpertTileOrder,
}

impl Fitq2SlotsRecord {
    /// The `fitq2_slots` record of an export manifest, if it names one (absent or null: a paired
    /// or flat program).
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
    /// `bits`, `native_info_version`, `activations` and `fitq2_routed_layout`: the `bits` are the menu of a
    /// package that may hold the program, the menu is the kernel's, the activations are the path's, and the Option-C layout is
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
        let package = SlotClass::ALL.into_iter().find(|package| package.menu() == bits && package.holds(kernel, class));
        let Some(package) = package.filter(|_| self.menu == kernel.menu(class)
            && self.fitq_code_menu == kernel.menu_mask(class) && code_menu_mask(&self.menu).is_ok_and(|mask| mask == self.fitq_code_menu))
        else {
            bail!("FITQ 2.0 slot class {} {} export menu {:?} (bits {bits:?}, mask {:#x}) differs from this engine's class \
                menu {:?} (bits {:?}, mask {:#x})", class.name(), self.path, self.menu, self.fitq_code_menu,
                kernel.menu(class), class.menu(), kernel.menu_mask(class));
        };
        ensure!(if kernel.a8() { activations == Some("a8") } else { matches!(activations, None | Some("a16")) },
            "FITQ 2.0 slot export of path {:?} has activations {activations:?}", self.path);
        ensure!(routed_layout == Some(routed_layout_name(self.tile_order)),
            "FITQ 2.0 slot export tile order {:?} differs from its routed layout {routed_layout:?}", self.tile_order);
        Ok(SlotExport { package, class, kernel, tile_order: self.tile_order })
    }
}

/// The routed programs a FITQ 2.0 checkpoint's backbone layers bind (#1053 (a4)), and so the
/// routed package a serving family loads.
///
/// - `Paired`: one exported pair (or the flat form with its empty sibling) serves every layer on
///   the legacy paired layout, byte-identical to before #1053.
/// - `Slots`: the slot-class binaries of the general kernel, the smallest width class serving
///   every routed code. Each layer stages its own 1..=4 codes (DESIGN-1053 1.4(i)).
///
/// [`Self::bits`] is what the package's exports record as `bits` (the pair, or the class's package
/// menu), and so what names the package (`exl3-<family>-k<tags>-fitq`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fitq2RoutedPrograms {
    Paired([usize; 2]),
    Slots(cuteafd_loader_io::formats::fitq2::slots::SlotPrograms),
}

impl Fitq2RoutedPrograms {
    /// `Paired(pair)` when the family resolved one exported pair for the checkpoint, otherwise
    /// the slot programs of its layers' code sets. When neither serves, the error names both.
    pub fn resolve<'a>(
        pair: Result<[usize; 2]>,
        layers: impl IntoIterator<Item = (String, &'a BTreeSet<usize>)>,
        gated: bool,
    ) -> Result<Self> {
        let pair_error = match pair {
            Ok(pair) => return Ok(Self::Paired(pair)),
            Err(error) => error,
        };
        Self::slots(layers, gated).map_err(|slot_error| {
            anyhow::anyhow!(
                "no exported pair program decodes this FITQ 2.0 checkpoint ({pair_error:#}), and the slot ABI \
                 cannot serve it either: {slot_error:#}"
            )
        })
    }

    /// The slot programs of these layers (name, routed codes): every layer holds 1..=4 codes, and
    /// one slot class serves all of them. A code no slot kernel decodes (`plain8`) is refused by
    /// name, never mapped. The caller checks its family with [`Self::for_family`].
    pub fn slots<'a>(layers: impl IntoIterator<Item = (String, &'a BTreeSet<usize>)>, gated: bool) -> Result<Self> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;
        let mut all = BTreeSet::new();
        for (layer, codes) in layers {
            fitq2_slot_tiers(codes).with_context(|| layer.clone())?;
            all.extend(codes.iter().copied());
        }
        ensure!(!all.is_empty(), "FITQ 2.0 checkpoint has no routed codes");
        let slots = SlotPrograms::for_codes(all.iter().copied(), gated)
            .context("no FITQ 2.0 slot class holds every routed code")?;
        Ok(Self::Slots(slots))
    }

    /// These programs, if the family has packages of their slot class
    /// (`SlotClass::check_family`). Whether a pair is exported is the family's own check.
    pub fn for_family(self, family: &str) -> Result<Self> {
        if let Self::Slots(slots) = self {
            slots.class.check_family(family)?;
        }
        Ok(self)
    }

    pub fn abi(self) -> Fitq2RoutedAbi {
        match self {
            Self::Paired(_) => Fitq2RoutedAbi::Paired,
            Self::Slots(_) => Fitq2RoutedAbi::Slots,
        }
    }

    pub fn pair(self) -> Option<[usize; 2]> {
        match self {
            Self::Paired(pair) => Some(pair),
            Self::Slots(_) => None,
        }
    }

    /// The `bits` every routed export of the package records, which also name the package.
    pub fn bits(&self) -> &[usize] {
        match self {
            Self::Paired(pair) => pair,
            Self::Slots(slots) => slots.class.menu(),
        }
    }

    /// The programs an RTX lane runs over this package, by row count.
    pub fn rtx(self, prefill: crate::plan::fitq_prefill::Policy, decode: crate::plan::fitq_prefill::Policy)
        -> crate::plan::fitq_decode::RoutedPrograms {
        let c6_decode = matches!(self, Self::Slots(slots) if slots.c6_decode);
        crate::plan::fitq_decode::RoutedPrograms { prefill, decode, c6_decode }
    }

    /// The routed tiers of one layer on one rank, given the codes of the rank's own experts: the
    /// pair on the paired layout, the rank's own codes in ascending tile bytes in the slot ABI.
    pub fn layer_tiers(&self, local_codes: &BTreeSet<usize>) -> Result<Vec<usize>> {
        match self {
            Self::Paired(pair) => {
                for code in local_codes {
                    ensure!(pair.contains(code), "FITQ 2.0 routed code {code} is absent from pair {pair:?}");
                }
                Ok(pair.to_vec())
            }
            Self::Slots(slots) => {
                let tiers = fitq2_slot_tiers(local_codes)?;
                ensure!(tiers.iter().all(|code| slots.class.codes().contains(code)),
                    "FITQ 2.0 routed codes {tiers:?} leave the slot class {} menu", slots.class.name());
                Ok(tiers)
            }
        }
    }

    /// Check one routed export of a slot package (`v41_exl3.json`) against the runtime's record,
    /// menu and tile-order rules ([`Fitq2SlotsRecord::export`]), and that its class is this
    /// package's. Which program a capacity runs is [`RoutedPrograms::check_export`]'s
    /// (crate::plan::fitq_decode) to check. `None` for a paired package, whose exports are checked
    /// by their `bits`.
    pub fn check_slot_export(&self, manifest: &serde_json::Value) -> Result<Option<SlotExport>> {
        let Self::Slots(slots) = self else {
            ensure!(Fitq2SlotsRecord::of(manifest)?.is_none(),
                "a FITQ 2.0 slot-class export cannot serve a checkpoint planned on the paired layout");
            return Ok(None);
        };
        let class = slots.class;
        let found = Fitq2SlotsRecord::export_of(manifest)?.with_context(|| format!(
            "FITQ 2.0 slot class {} package export lacks its fitq2_slots record (a paired or flat program \
             cannot bind slot layers)", class.name()))?;
        ensure!(found.package == class, "FITQ 2.0 slot export is class {}, but this checkpoint's codes need the class {} \
            package", found.package.name(), class.name());
        Ok(Some(found))
    }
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
    /// Staged-order peak transient host staging bytes when streaming this projection alone
    /// (monotonic scratch watermarks + `sign_in` evicted before tile scratch; not resident).
    /// Under allocator-exact `Vec` heap capacities (`reserve_exact` on cleared scratch buffers
    /// and exact-sized `vec![0u8; 2 * k]` sign vectors), runtime `peak_transient_bytes` stays
    /// `<=` this staged-order bound. For a multi-projection batch sharing `sign_in` records,
    /// use [`dense_batch_peak_transient_bytes`].
    pub transient_staging_bytes: usize,
}

impl DenseProjectionStaging {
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

/// Authoritative resident arena layout and streaming recipe for one routed FITQ 2.0 MoE layer.
///
/// Buffer names and descriptor tables match `V41Exl3Residency` / `Exl3Execution` directly so
/// families bind staged FITQ 2.0 layers with zero format adapters and zero `"other"` bytes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RoutedLayerStaging {
    pub layer_prefix: String,
    /// True when planned for an SM121 Spark worker rank, false when planned for an SM120 RTX rank.
    pub spark: bool,
    /// The routed ABI this layout binds (`Paired` serializes as before #1053).
    #[serde(skip_serializing_if = "Fitq2RoutedAbi::is_paired")]
    pub abi: Fitq2RoutedAbi,
    pub world: usize,
    pub rank: usize,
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
    /// Per-expert tier index for FC1 (`u8[E]`) and FC2 (`u8[E]`).
    pub expert_fc1_tiers: Vec<u8>,
    pub expert_fc2_tiers: Vec<u8>,
    pub projections: Vec<RoutedProjectionSource>,
    pub arena_regions: Vec<(String, usize)>,
    pub matrix_bytes: MatrixBytes,
    pub replicated_rotation_bytes: u64,
    pub srow_header_bytes: u64,
    pub empty_tier_guard_bytes: u64,
    pub descriptor_bytes: u64,
    pub arena_alignment_bytes: u64,
    pub arena_bytes: u64,
    /// Staged-order peak transient host staging bytes across this routed layer's projection
    /// sequence (monotonic scratch watermarks + `SignUnpackCache` insertion and post-last-use
    /// eviction in `stage_routed_layer` order; not resident). Under allocator-exact `Vec` heap
    /// capacities, runtime `peak_transient_bytes` stays `<=` this staged-order bound.
    pub transient_expert_staging_bytes: u64,
}

impl RoutedLayerStaging {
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
        let payload = self
            .matrix_bytes
            .total()?
            .checked_add(self.replicated_rotation_bytes)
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

/// Canonical maximum single chunk size when streaming zero-copy `Kind::Exact` tensors.
///
/// Shared between planner transient accounting ([`resident_accounting`]) and the
/// runtime streaming loader (`cuteafd_daemon_shared::shared::fitq2_staging`).
pub const EXACT_STREAM_CHUNK_BYTES: usize = 4 << 20;

/// Simulates monotonic `(read_buf, work_buf)` scratch watermarks alongside `SignUnpackCache`
/// insertion and immediate post-last-use eviction in the exact execution order of
/// `cuteafd_daemon_shared::shared::fitq2_staging::{stage_dense_projections, stage_routed_layer}`.
///
/// Under allocator-exact `Vec` heap capacities (`reserve_exact` on cleared scratch buffers and
/// exact-sized `vec![0u8; 2 * k]` sign buffers), runtime `peak_transient_bytes` stays `<=` this
/// staged-order bound (and matches it whenever `Vec::capacity()` equals requested lengths).
#[derive(Default)]
struct StagingPeakSimulator<'a> {
    remaining_signs: BTreeMap<&'a str, usize>,
    live_signs: BTreeMap<&'a str, usize>,
    read_cap: usize,
    work_cap: usize,
    live_sign_bytes: usize,
    peak_bytes: usize,
}

impl<'a> StagingPeakSimulator<'a> {
    fn new(sign_keys: impl IntoIterator<Item = &'a str>) -> Self {
        let mut remaining_signs = BTreeMap::<&'a str, usize>::new();
        for key in sign_keys {
            *remaining_signs.entry(key).or_default() += 1;
        }
        Self {
            remaining_signs,
            ..Self::default()
        }
    }

    fn record_live(&mut self) -> Result<()> {
        let live = self
            .read_cap
            .checked_add(self.work_cap)
            .and_then(|v| v.checked_add(self.live_sign_bytes))
            .context("FITQ 2.0 transient staging peak overflow")?;
        self.peak_bytes = self.peak_bytes.max(live);
        Ok(())
    }

    fn request_buffers(&mut self, read_len: usize, work_len: usize) -> Result<()> {
        self.read_cap = self.read_cap.max(read_len);
        self.work_cap = self.work_cap.max(work_len);
        self.record_live()
    }

    fn use_and_maybe_evict_sign(
        &mut self,
        sign_key: &'a str,
        global_k: usize,
        in_bits_len: usize,
    ) -> Result<()> {
        let entry_bytes = global_k
            .checked_mul(2)
            .context("FITQ 2.0 sign cache extent overflow")?;
        if let Some(&existing) = self.live_signs.get(sign_key) {
            ensure!(
                existing == entry_bytes,
                "FITQ 2.0 sign record {sign_key} extent mismatch ({existing} vs {entry_bytes})"
            );
        } else {
            self.request_buffers(in_bits_len, 0)?;
            self.live_signs.insert(sign_key, entry_bytes);
            self.live_sign_bytes = self
                .live_sign_bytes
                .checked_add(entry_bytes)
                .context("FITQ 2.0 live sign cache bytes overflow")?;
        }
        self.record_live()?;
        let rem = self
            .remaining_signs
            .get_mut(sign_key)
            .with_context(|| format!("FITQ 2.0 missing precomputed sign count for {sign_key}"))?;
        *rem -= 1;
        if *rem == 0 {
            if let Some(removed) = self.live_signs.remove(sign_key) {
                self.live_sign_bytes -= removed;
            }
            self.record_live()?;
        }
        Ok(())
    }

    fn finish(self) -> Result<u64> {
        ensure!(
            self.live_signs.is_empty() && self.live_sign_bytes == 0,
            "FITQ 2.0 transient simulator ended with unreleased sign cache entries"
        );
        Ok(self.peak_bytes as u64)
    }
}

fn dense_tile_scratch_extents(
    tile_transform: DenseTileTransform,
    side: TrellisSide,
    local_k: usize,
    tile_bytes: usize,
) -> Result<(usize, usize)> {
    match tile_transform {
        DenseTileTransform::Plain8LaneOrder => match side {
            // One N128 strip (`128 * local_k`) assembled from 16-row reads (`16 * local_k`).
            TrellisSide::Output => Ok((
                16usize
                    .checked_mul(local_k)
                    .context("FITQ 2.0 plain8 read strip overflow")?,
                128usize
                    .checked_mul(local_k)
                    .context("FITQ 2.0 plain8 work strip overflow")?,
            )),
            // One (K128, N128) block (`128 * 128`) + 16-row x 128-col read strip (`2048`).
            TrellisSide::Input => Ok((16 * 128, 64 * 256)),
        },
        DenseTileTransform::Planar
        | DenseTileTransform::Fq4StagedOrder
        | DenseTileTransform::Fq6StagedOrder => {
            let eight_tiles = 8usize
                .checked_mul(tile_bytes)
                .context("FITQ 2.0 packed read strip overflow")?;
            let work_tiles = match side {
                TrellisSide::Output => eight_tiles,
                TrellisSide::Input => 64usize
                    .checked_mul(tile_bytes)
                    .context("FITQ 2.0 packed work block overflow")?,
            };
            Ok((eight_tiles, work_tiles))
        }
    }
}

/// Staged-order peak transient host staging bytes across a batch of dense projections
/// executed in slice order by `stage_dense_projections`.
///
/// Faithfully simulates monotonic `(read_buf, work_buf)` scratch watermarks alongside
/// `SignUnpackCache` insertion and immediate post-last-use eviction in the exact order
/// `stage_dense_projections` runs (`suh` + last-use evict -> `svh` -> tile blocks ->
/// per-band `s_row`). Under allocator-exact `Vec` heap capacities, runtime
/// `peak_transient_bytes` stays `<=` this staged-order bound.
pub fn dense_batch_peak_transient_bytes(dense: &[DenseProjectionStaging]) -> Result<u64> {
    if dense.is_empty() {
        return Ok(0);
    }
    let mut sim = StagingPeakSimulator::new(dense.iter().map(|d| d.sign_in_record.as_str()));
    for d in dense {
        let in_bits = usize::try_from(d.in_signs_part.byte_length)
            .context("FITQ 2.0 dense in_signs extent overflow")?;
        let out_bits = usize::try_from(d.out_signs_part.byte_length)
            .context("FITQ 2.0 dense out_signs extent overflow")?;
        // Step 1: input signs (`suh`), evicted immediately after last planned use.
        sim.use_and_maybe_evict_sign(&d.sign_in_record, d.global_shape[1], in_bits)?;
        // Step 2: output signs (`svh`).
        sim.request_buffers(out_bits, d.output_signs_bytes)?;
        // Step 3: weight tiles (per output band).
        if !d.output_bands.is_empty() {
            let (tile_read, tile_work) = dense_tile_scratch_extents(
                d.tile_transform,
                d.side,
                d.local_shape[1],
                d.tile_bytes,
            )?;
            sim.request_buffers(tile_read, tile_work)?;
        }
        // Step 4: tail FP32 `s_row` streamed per output band.
        for band in &d.output_bands {
            let band_bytes = band
                .len()
                .checked_mul(4)
                .context("FITQ 2.0 dense s_row band extent overflow")?;
            sim.request_buffers(band_bytes, 0)?;
        }
    }
    sim.finish()
}

/// Staged-order peak transient host staging bytes across routed expert projections
/// executed in slice order by `stage_routed_layer`.
///
/// Faithfully simulates monotonic `(read_buf, work_buf)` scratch watermarks alongside
/// `SignUnpackCache` insertion and immediate post-last-use eviction in the exact order
/// `stage_routed_layer` runs (weight tiles -> `s_row` -> `sign_in` + last-use evict ->
/// `out_signs`). Under allocator-exact `Vec` heap capacities, runtime
/// `peak_transient_bytes` stays `<=` this staged-order bound.
pub fn routed_projections_peak_transient_bytes(
    projections: &[RoutedProjectionSource],
) -> Result<u64> {
    if projections.is_empty() {
        return Ok(0);
    }
    let mut sim = StagingPeakSimulator::new(projections.iter().map(|p| p.sign_in_record.as_str()));
    for proj in projections {
        let row_bytes = proj
            .n_tile_range
            .len()
            .checked_mul(proj.tile_bytes)
            .context("FITQ 2.0 routed tile row extent overflow")?;
        let in_bits = usize::try_from(proj.in_signs_part.byte_length)
            .context("FITQ 2.0 routed in_signs extent overflow")?;
        let out_bits = usize::try_from(proj.out_signs_part.byte_length)
            .context("FITQ 2.0 routed out_signs extent overflow")?;
        // 3a. Weight tiles (one k16 row read + one expert projection work buffer).
        sim.request_buffers(row_bytes, proj.tiles_bytes)?;
        // 3b. FP32 row scales (`s_row`).
        sim.request_buffers(proj.row_scales_bytes, 0)?;
        // 3c. Input signs (`sign_in`), evicted immediately after last planned use.
        sim.use_and_maybe_evict_sign(&proj.sign_in_record, proj.global_shape[1], in_bits)?;
        // 3d. Output signs (`out_signs`).
        sim.request_buffers(out_bits, proj.output_signs_bytes)?;
    }
    sim.finish()
}

/// Active non-quantized (`Kind::Exact`) tensor staged zero-copy into device/host storage.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ExactTensorStaging {
    pub record_name: String,
    pub layer: i64,
    pub role: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub part: PhysicalPart,
}

/// Plan zero-copy staging descriptors for every active `Kind::Exact` record in the checkpoint.
pub fn plan_exact_staging(view: &CheckpointView) -> Result<Vec<ExactTensorStaging>> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let count = layers(view)?;
    let mut out = Vec::new();
    for (name, r) in &manifest.records {
        if r.kind != Kind::Exact || mtp(name, count) {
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
    plan_routed_layer_staging_abi(
        view,
        layer_prefix,
        world,
        rank,
        ep_groups,
        ep_rank,
        spark,
        a8,
        tile_order,
        Fitq2RoutedAbi::Paired,
    )
}

/// [`plan_routed_layer_staging_ep`] for a routed ABI ([`fitq2_routed_abi`]).
#[allow(clippy::too_many_arguments)]
pub fn plan_routed_layer_staging_abi(
    view: &CheckpointView,
    layer_prefix: &str,
    world: usize,
    rank: usize,
    ep_groups: usize,
    ep_rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
    abi: Fitq2RoutedAbi,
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
    enum Fc1Source<'a> {
        Split {
            gate: (&'a str, &'a Record),
            up: (&'a str, &'a Record),
        },
        Fused((&'a str, &'a Record)),
        UngatedUp((&'a str, &'a Record)),
    }
    struct ExpertRaw<'a> {
        gate: Option<(&'a str, &'a Record)>,
        gate_is_w1: bool,
        up: Option<(&'a str, &'a Record)>,
        fused: Option<(&'a str, &'a Record)>,
        down: Option<(&'a str, &'a Record)>,
    }
    let mut by_expert = BTreeMap::<usize, ExpertRaw<'_>>::new();
    let mut codes_seen = BTreeSet::<usize>::new();
    let mut backbone_codes = BTreeSet::<usize>::new();

    for (name, r) in &manifest.records {
        let Kind::Linear { marker, .. } = &r.kind else {
            continue;
        };
        if (!allow_mtp && mtp(name, count)) || !routed(name) {
            continue;
        }
        if !allow_mtp {
            backbone_codes.insert(*marker as usize);
        }
        let Some(tail) = name.strip_prefix(&prefix_with_sep) else {
            continue;
        };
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
        codes_seen.insert(*marker as usize);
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
    ensure!(
        total_experts % ep_groups == 0,
        "{layer_prefix}: routed experts {total_experts} does not divide ep_groups {ep_groups}"
    );
    let experts = total_experts / ep_groups;
    let expert_start = ep_rank * experts;
    let expert_end = expert_start + experts;

    let mut local_codes = BTreeSet::<usize>::new();
    let mut parsed_experts = Vec::with_capacity(experts);
    let mut expected_gated: Option<bool> = None;
    let mut expected_dims: Option<(usize, usize)> = None;

    for (expert, raw) in by_expert {
        let down = raw
            .down
            .with_context(|| format!("{layer_prefix}.experts.{expert}: missing down projection"))?;
        let fc1 = match (raw.fused, raw.gate, raw.up) {
            (Some(fused), None, None) => Fc1Source::Fused(fused),
            (None, Some(gate), Some(up)) => Fc1Source::Split { gate, up },
            (None, None, Some(up)) => Fc1Source::UngatedUp(up),
            (None, Some(w1), None) if raw.gate_is_w1 => Fc1Source::UngatedUp(w1),
            _ => bail!(
                "{layer_prefix}.experts.{expert}: invalid FC1 projection combination"
            ),
        };
        let gated = !matches!(fc1, Fc1Source::UngatedUp(_));
        if let Some(prev) = expected_gated {
            ensure!(
                prev == gated,
                "{layer_prefix}.experts.{expert}: mixed gated and ungated experts in layer"
            );
        } else {
            expected_gated = Some(gated);
        }
        let [down_n, down_k] = down.1.shape.as_slice() else {
            bail!("{}: invalid down shape", down.0);
        };
        let (hidden, global_intermediate) = (*down_n, *down_k);
        match &fc1 {
            Fc1Source::Fused((name, r)) => {
                ensure!(
                    r.shape == [global_intermediate * 2, hidden],
                    "{name}: expected fused shape [{}, {hidden}], got {:?}",
                    global_intermediate * 2,
                    r.shape
                );
            }
            Fc1Source::Split { gate, up } => {
                ensure!(
                    gate.1.shape == [global_intermediate, hidden]
                        && up.1.shape == [global_intermediate, hidden],
                    "{}: expected FC1 shape [{global_intermediate}, {hidden}]",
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
            Fc1Source::UngatedUp((name, r)) => {
                ensure!(
                    r.shape == [global_intermediate, hidden],
                    "{name}: expected up shape [{global_intermediate}, {hidden}], got {:?}",
                    r.shape
                );
            }
        }
        if let Some(dims) = expected_dims {
            ensure!(
                dims == (hidden, global_intermediate),
                "{layer_prefix}.experts.{expert}: inconsistent expert dimensions"
            );
        } else {
            expected_dims = Some((hidden, global_intermediate));
        }
        if (expert_start..expert_end).contains(&expert) {
            // Gate and up share their code (checked above).
            let fc1_record = match &fc1 {
                Fc1Source::Fused((_, r)) | Fc1Source::UngatedUp((_, r)) | Fc1Source::Split { up: (_, r), .. } => *r,
            };
            for record in [fc1_record, down.1] {
                if let Kind::Linear { marker, .. } = record.kind {
                    local_codes.insert(marker as usize);
                }
            }
            parsed_experts.push((expert - expert_start, fc1, down));
        }
    }
    // Paired backbone layers stage the checkpoint's one pair on every EP rank, or their own pair in a
    // checkpoint that has no common one; a slot layer binds only the codes this rank's experts use, so
    // every resident slot holds at least one projection.
    let tiers_markers = match abi {
        Fitq2RoutedAbi::Paired => match exported_pair(&backbone_codes) {
            Some(pair) => pair.to_vec(),
            None => fitq2_routed_tiers(&codes_seen)?,
        },
        Fitq2RoutedAbi::Slots => fitq2_slot_tiers(&local_codes)?,
    };
    // Descriptor and rotation copies: E x T on the legacy path, one E-row set in the slot ABI.
    let copies = match abi {
        Fitq2RoutedAbi::Paired => tiers_markers.len(),
        Fitq2RoutedAbi::Slots => 1,
    };

    let gated = expected_gated.unwrap();
    let (hidden, global_intermediate) = expected_dims.unwrap();
    ensure!(
        global_intermediate % world == 0,
        "{layer_prefix}: intermediate {global_intermediate} does not divide world {world}"
    );
    let local_intermediate = global_intermediate / world;
    let intermediate_start = rank * local_intermediate;
    check_slice(local_intermediate, hidden)?;
    check_slice(hidden, local_intermediate)?;

    let kinds_len = if gated { 3 } else { 2 };
    let stride = experts * copies;
    let descriptor_bits = if experts <= 512 { 9 } else { 10 };
    let mut descriptor_map = vec![-1i32; 3 * stride];
    let mut counts = vec![[0usize; 3]; tiers_markers.len()];
    let mut locals = vec![[0usize; 3]; experts];
    let mut expert_fc1_tiers = vec![0u8; experts];
    let mut expert_fc2_tiers = vec![0u8; experts];

    // Pass 1: assign per-tier local slot indices and descriptor words.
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
            .with_context(|| format!("{layer_prefix}: code marker {marker} absent from pair"))
    };

    for (expert, fc1, down) in &parsed_experts {
        let fc1_marker = match fc1 {
            Fc1Source::Fused((_, r)) | Fc1Source::UngatedUp((_, r)) => marker_of(r),
            Fc1Source::Split { up: (_, r), .. } => marker_of(r),
        };
        let fc2_marker = marker_of(down.1);
        let fc1_tier = tier_of(fc1_marker)?;
        let fc2_tier = tier_of(fc2_marker)?;
        expert_fc1_tiers[*expert] = fc1_tier as u8;
        expert_fc2_tiers[*expert] = fc2_tier as u8;

        let assign = |kind: RoutedProjectionKind,
                      tier: usize,
                      counts: &mut [[usize; 3]],
                      locals: &mut [[usize; 3]],
                      descriptor_map: &mut [i32]|
         -> Result<()> {
            let slot = kind.slot();
            let local = counts[tier][slot];
            ensure!(
                local < (1 << descriptor_bits),
                "{layer_prefix}: expert descriptor slot overflow"
            );
            locals[*expert][slot] = local;
            descriptor_map[slot * stride + *expert] = ((tier << descriptor_bits) | local) as i32;
            counts[tier][slot] += 1;
            Ok(())
        };
        if gated {
            assign(
                RoutedProjectionKind::Gate,
                fc1_tier,
                &mut counts,
                &mut locals,
                &mut descriptor_map,
            )?;
        }
        assign(
            RoutedProjectionKind::Up,
            fc1_tier,
            &mut counts,
            &mut locals,
            &mut descriptor_map,
        )?;
        assign(
            RoutedProjectionKind::Down,
            fc2_tier,
            &mut counts,
            &mut locals,
            &mut descriptor_map,
        )?;
    }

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
        let one = (hidden / 16) * (local_intermediate / 16) * tbytes;
        let gate_count = counts[tier_idx][0];
        let up_count = counts[tier_idx][1];
        let down_count = counts[tier_idx][2];
        let w13_logical = (gate_count + up_count) * one;
        let w2_logical = down_count * one;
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
        let w13_rows_bytes = (gate_count + up_count) * local_intermediate * 4;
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
    let gate_suh_bytes = if gated { stride * hidden * 2 } else { 0 };
    let up_suh_bytes = stride * hidden * 2;
    let down_svh_bytes = stride * hidden * 2;
    let inter_rot_bytes = stride * local_intermediate * kinds_len * 2;
    if gated {
        arena_regions.push(("gate_suh".into(), gate_suh_bytes));
    }
    arena_regions.push(("up_suh".into(), up_suh_bytes));
    arena_regions.push(("down_svh".into(), down_svh_bytes));
    arena_regions.push(("intermediate_rotations".into(), inter_rot_bytes));

    // Descriptor & scale metadata tables.
    let global_to_combined: Vec<i32> = (0..experts as i32).collect();
    let dummy_scales = vec![0i32];
    let unit_scales = vec![0x3f80_0000u32 as i32; experts];
    let descriptor_map_bytes = descriptor_map.len() * 4;
    let g2c_bytes = global_to_combined.len() * 4;
    let dummy_bytes = dummy_scales.len() * 4;
    let unit_bytes = unit_scales.len() * 4;
    arena_regions.push(("descriptor_map".into(), descriptor_map_bytes));
    arena_regions.push(("global_to_combined".into(), g2c_bytes));
    arena_regions.push(("dummy_scales".into(), dummy_bytes));
    arena_regions.push(("unit_scales".into(), unit_bytes));
    let descriptor_bytes = (descriptor_map_bytes + g2c_bytes + dummy_bytes + unit_bytes) as u64;

    // Row-scale tables follow descriptor tables (matching V41Exl3Residency order).
    for tier in &tiers {
        arena_regions.push((format!("tier{}_w13_srow", tier.tier_index), tier.w13_srow_arena_bytes));
        arena_regions.push((format!("tier{}_w2_srow", tier.tier_index), tier.w2_srow_arena_bytes));
    }

    // Pass 2: build per-projection streaming source -> arena destination descriptors.
    let mut projections = Vec::with_capacity(experts * kinds_len);
    let mut matrix_bytes = MatrixBytes::default();

    let mut push_proj = |expert: usize,
                         kind: RoutedProjectionKind,
                         slot_idx: usize,
                         record_name: &str,
                         record: &Record,
                         n_offset: usize,
                         k_offset: usize,
                         local_n: usize,
                         local_k: usize|
     -> Result<()> {
        let Kind::Linear { marker, sign_in } = &record.kind else {
            unreachable!()
        };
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
        let input_signs_bytes = local_k * 2;
        let output_signs_bytes = local_n * 2;

        let sign_record = manifest
            .records
            .get(sign_in)
            .with_context(|| format!("{record_name}: missing sign_in {sign_in}"))?;

        let (tiles_buffer, srow_buffer) = if kind.is_down() {
            (format!("tier{tier_index}_w2"), format!("tier{tier_index}_w2_srow"))
        } else {
            (format!("tier{tier_index}_w13"), format!("tier{tier_index}_w13_srow"))
        };
        let tiles_offset = tier_slot * tiles_bytes;
        let srow_offset = tier.srow_header_bytes + tier_slot * row_scales_bytes;

        let make_rot_dests = |is_hidden: bool, buf_name: &str, bytes: usize| -> Vec<(String, usize)> {
            (0..copies)
                .map(|copy| {
                    let global = copy * experts + expert;
                    let off = if is_hidden {
                        global * bytes
                    } else {
                        (global * kinds_len + slot_idx) * bytes
                    };
                    (buf_name.to_owned(), off)
                })
                .collect()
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
            k_tile_range: k_offset / 16..(k_offset + local_k) / 16,
            n_tile_range: n_offset / 16..(n_offset + local_n) / 16,
            s_row_range: n_offset..n_offset + local_n,
            in_sign_range: k_offset..k_offset + local_k,
            out_sign_range: n_offset..n_offset + local_n,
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

    for (expert, fc1, down) in parsed_experts {
        match fc1 {
            Fc1Source::Fused((name, r)) => {
                // Fused gate_up stores gate in rows [0..I] and up in rows [I..2I].
                push_proj(
                    expert,
                    RoutedProjectionKind::Gate,
                    0,
                    name,
                    r,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    1,
                    name,
                    r,
                    global_intermediate + intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
            Fc1Source::Split { gate, up } => {
                push_proj(
                    expert,
                    RoutedProjectionKind::Gate,
                    0,
                    gate.0,
                    gate.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    1,
                    up.0,
                    up.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
            Fc1Source::UngatedUp((name, r)) => {
                push_proj(
                    expert,
                    RoutedProjectionKind::Up,
                    0,
                    name,
                    r,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    expert,
                    RoutedProjectionKind::Down,
                    1,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
        }
    }

    // Staged-order peak transient staging simulating monotonic scratch watermarks plus
    // `SignUnpackCache` insertion and post-last-use eviction in `stage_routed_layer` order.
    let transient_expert_staging_bytes = routed_projections_peak_transient_bytes(&projections)?;

    let total_rotation_arena_bytes =
        (gate_suh_bytes + up_suh_bytes + down_svh_bytes + inter_rot_bytes) as u64;
    let unique_rotation_bytes = matrix_bytes
        .input_signs
        .checked_add(matrix_bytes.output_signs)
        .context("FITQ 2.0 unique rotation overflow")?;
    let replicated_rotation_bytes = total_rotation_arena_bytes
        .checked_sub(unique_rotation_bytes)
        .context("FITQ 2.0 replicated rotation underflow")?;

    let arena = WeightArenaLayout::new(format!("fitq2/{layer_prefix}"), arena_regions.clone())?;
    let arena_bytes = arena.bytes() as u64;
    let arena_alignment_bytes = arena.padding_bytes() as u64;

    let plan = RoutedLayerStaging {
        layer_prefix: layer_prefix.to_owned(),
        spark,
        abi,
        world,
        rank,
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
        expert_fc1_tiers,
        expert_fc2_tiers,
        projections,
        arena_regions,
        matrix_bytes,
        replicated_rotation_bytes,
        srow_header_bytes,
        empty_tier_guard_bytes,
        descriptor_bytes,
        arena_alignment_bytes,
        arena_bytes,
        transient_expert_staging_bytes,
    };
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
    plan_routed_staging_abi(view, world, rank, spark, a8, tile_order, Fitq2RoutedAbi::Paired)
}

/// [`plan_routed_staging`] for a routed ABI ([`fitq2_routed_abi`]).
pub fn plan_routed_staging_abi(
    view: &CheckpointView,
    world: usize,
    rank: usize,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
    abi: Fitq2RoutedAbi,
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
        let staged = plan_routed_layer_staging_abi(
            view,
            &layer_prefix,
            world,
            rank,
            1,
            0,
            spark,
            a8,
            tile_order,
            abi,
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

/// Extract and validate the contiguous set of global expert IDs referenced by
/// `plan.projections` and their strict local-to-global identity mapping
/// (`proj.expert == global - block_start`).
pub fn fitq2_plan_global_experts(plan: &RoutedLayerStaging) -> Result<BTreeSet<usize>> {
    ensure!(
        plan.experts > 0,
        "{}: FITQ 2.0 plan must own at least one routed expert",
        plan.layer_prefix
    );
    let expected_prefix = format!("{}.experts.", plan.layer_prefix);
    let expected_projections = plan
        .experts
        .checked_mul(if plan.gated { 3 } else { 2 })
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
    ensure!(
        global_experts.len() == plan.experts,
        "{}: FITQ 2.0 plan references {} distinct global experts, expected {}",
        plan.layer_prefix,
        global_experts.len(),
        plan.experts
    );
    let start = *global_experts
        .first()
        .context("FITQ 2.0 plan has empty global expert set")?;
    let expected_last = start
        .checked_add(plan.experts - 1)
        .context("FITQ 2.0 global expert block overflow")?;
    ensure!(
        global_experts.last() == Some(&expected_last),
        "{}: FITQ 2.0 plan global experts must form contiguous block {start}..{}",
        plan.layer_prefix,
        expected_last + 1
    );
    for (global_expert, local_expert, record_name) in pairs {
        let expected_local = global_expert - start;
        ensure!(
            local_expert == expected_local,
            "{}: FITQ 2.0 projection {record_name} local expert {local_expert} disagrees with \
             contiguous identity index {expected_local} (global={global_expert}, block_start={start})",
            plan.layer_prefix
        );
    }
    Ok(global_experts)
}

/// Verify that `plan` holds the exact contiguous EP expert block
/// `ep_rank * (total_experts / ep_groups) .. (ep_rank + 1) * (total_experts / ep_groups)`
/// with strict identity local-to-global indexing (`proj.expert == global - expected_start`)
/// for every projection and complete coverage of every expert in that block.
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
    ensure!(
        total_experts > 0 && total_experts % ep_groups == 0,
        "{}: FITQ 2.0 ep_groups {ep_groups} must evenly divide total_experts {total_experts}",
        plan.layer_prefix
    );
    let block_len = total_experts / ep_groups;
    ensure!(
        plan.experts == block_len,
        "{}: FITQ 2.0 plan experts {} differs from EP{ep_groups} block size {block_len} (total {total_experts})",
        plan.layer_prefix,
        plan.experts
    );
    let expected_start = ep_rank
        .checked_mul(block_len)
        .context("FITQ 2.0 EP expert block start overflow")?;
    let expected_end = expected_start
        .checked_add(block_len)
        .context("FITQ 2.0 EP expert block end overflow")?;
    let expected_projections = block_len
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
        ensure!(
            global >= expected_start && global < expected_end,
            "{}: FITQ 2.0 projection {} global expert {global} outside EP group {ep_rank} block {expected_start}..{expected_end}",
            plan.layer_prefix,
            proj.record_name
        );
        let expected_local = global - expected_start;
        ensure!(
            proj.expert == expected_local,
            "{}: FITQ 2.0 projection {} local expert {} disagrees with contiguous EP group {ep_rank} \
             identity index {expected_local} (global={global}, block={expected_start}..{expected_end})",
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
            "{}: duplicate FITQ 2.0 projection ({}, {:?}) in EP group {ep_rank} block {expected_start}..{expected_end}",
            plan.layer_prefix,
            proj.expert,
            proj.kind
        );
        seen_globals.insert(global);
    }
    ensure!(
        seen_globals.len() == block_len
            && seen_globals.first() == Some(&expected_start)
            && seen_globals.last() == Some(&(expected_end - 1)),
        "{}: FITQ 2.0 EP group {ep_rank} covers {} of {block_len} experts in {expected_start}..{expected_end}",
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
        acc.peak_transient_staging_bytes = acc
            .peak_transient_staging_bytes
            .max(t.part.byte_length.min(EXACT_STREAM_CHUNK_BYTES as u64));
    }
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

fn local(record: &Record, projection: &str, world: usize) -> Result<MatrixBytes> {
    ensure!(world != 0, "zero FITQ expert world");
    let [n, k] = record.shape.as_slice() else {
        anyhow::bail!("expected routed matrix")
    };
    let down = match projection {
        "down_proj" | "down" | "w2" => true,
        "gate_proj" | "up_proj" | "gate_up_proj" | "gate" | "up" | "gate_up" | "w1" | "w3" => false,
        _ => anyhow::bail!("unknown routed projection {projection}"),
    };
    // A fused FC1 becomes two separately sliced projection slots, each with
    // the full input vector. FC2 splits K, keeping every output row scale.
    let halves = if matches!(projection, "gate_up_proj" | "gate_up") {
        2
    } else {
        1
    };
    let divisor = world.checked_mul(halves).context("invalid FITQ world")?;
    let (rows, columns) = if down {
        ensure!(k % world == 0, "uneven routed K split");
        (*n, k / world)
    } else {
        ensure!(n % divisor == 0, "uneven routed N split");
        (n / divisor, *k)
    };
    check_slice(rows, columns)?;
    let matrix = record
        .parts
        .get("streams")
        .context("routed FITQ requires packed streams")?;
    let count = |extent: usize, bytes: u64| {
        (extent as u64)
            .checked_mul(halves as u64)
            .and_then(|v| v.checked_mul(bytes))
            .context("FITQ local vector bytes overflow")
    };
    Ok(MatrixBytes {
        tiles: matrix.byte_length / world as u64,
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

/// Active expert slices per layer on each participating rank. The reader
/// rejects uneven worlds, so the extents are identical on every rank.
pub fn routed_slices(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
) -> Result<(BTreeMap<String, Layer>, BTreeMap<String, MatrixBytes>)> {
    let mut slices = BTreeMap::new();
    let layers = inspect(view, world, spark, a8, |_, _, _| Ok(()), &mut slices)?;
    Ok((layers, slices))
}

fn visit(
    view: &CheckpointView,
    world: usize,
    spark: bool,
    a8: bool,
    visit: impl FnMut(&str, &SafetensorsTensorMetadata, usize) -> Result<()>,
) -> Result<BTreeMap<String, Layer>> {
    inspect(view, world, spark, a8, visit, &mut BTreeMap::new())
}

fn inspect(
    view: &CheckpointView,
    world: usize,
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
        let slice = local(r, proj, world).with_context(|| name.clone())?;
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
    if let Some(error) = result.values().find_map(|layer| fitq2_routed_tiers(&layer.codes.iter().copied().collect()).err()) {
        // No pair program runs one of the layers. The slot programs run any codes of their class together.
        if !matches!(fitq2_routed_abi(view), Ok(Fitq2RoutedAbi::Slots)) { return Err(error); }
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
        exl3_storage::FITQ_SPLIT_TIERS,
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
        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let mut root = cuteafd_loader_io::formats::fitq2::fixture::generate_fused(d);
        rename(
            &mut root,
            "model.layers.0.q_proj.weight",
            "model.layers.0.mlp.experts.0.gate_up.weight",
        );
        fs::write(d.join(MANIFEST), serde_json::to_vec(&root)?)?;
        let view = CheckpointView::select(d, CoreView::Original)?;
        let (storage, slices) = routed_slices(&view, 2, false, false)?;
        let layer = "model.layers.0.mlp";
        assert_eq!(storage[layer].signs, 32 + 64);
        assert_eq!(
            slices[layer],
            MatrixBytes {
                tiles: 2 * 128 * 256 * 6 / 8,
                row_scales: 2 * 128 * 4,
                input_signs: 2 * 256 * 2,
                output_signs: 2 * 128 * 2
            }
        );
        // Four equal slices of the fused rows would fit H128, but each
        // independently sliced half would only have 64 rows.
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
            crate::plan::experts_core::checkpoint_fitq_pair(&checkpoint)?,
            Some(FITQ_SPLIT_TIERS)
        );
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

    #[test]
    fn low_code_routed_pairs_lift_one_bit_rule_while_standard_pairs_stay_strict() -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q3K2P5, FITQ_Q4K6},
            fitq2::{
                FITQ2_FQ0P5_MARKER, FITQ2_FQ0P75_MARKER, FITQ2_FQ1P25_MARKER, FITQ2_FQ1P5_MARKER,
                FITQ2_FQ1P75_MARKER, FITQ2_FQ1_MARKER,
            },
        };
        // All 8 fixed duel pairs from DESIGN-lowbit.md §6 plus low+fq6.
        for (lo, hi) in [
            (FITQ2_FQ0P5_MARKER as usize, FITQ_FQ2),
            (FITQ2_FQ0P75_MARKER as usize, FITQ_FQ3),
            (FITQ2_FQ1_MARKER as usize, FITQ_Q3K2P5),
            (FITQ2_FQ1P25_MARKER as usize, FITQ_FQ3),
            (FITQ2_FQ1P5_MARKER as usize, FITQ_FQ2),
            (FITQ2_FQ1P75_MARKER as usize, FITQ_FQ2),
            (FITQ2_FQ1P75_MARKER as usize, FITQ_Q3K2P5),
            (FITQ2_FQ1P5_MARKER as usize, 4),
            (FITQ2_FQ0P5_MARKER as usize, FITQ_Q4K6),
        ] {
            let set = BTreeSet::from([hi, lo]);
            assert_eq!(fitq2_routed_tiers(&set)?, [lo, hi]);
            assert_eq!(
                RoutedWordTransform::from_marker(lo as u32)?,
                RoutedWordTransform::Planar
            );
        }
        // Single low code resolves to the canonical flat form.
        assert_eq!(
            fitq2_routed_tiers(&BTreeSet::from([FITQ2_FQ1P25_MARKER as usize]))?,
            [FITQ2_FQ1P25_MARKER as usize, FITQ2_FQ1P25_MARKER as usize]
        );
        // Unsupported non-low wide gap (fq2 + fq4) still refuses; standard pairs and flats keep
        // their exported decoder pair exactly.
        assert!(fitq2_routed_tiers(&BTreeSet::from([FITQ_FQ2, 4])).is_err());
        assert_eq!(fitq2_routed_tiers(&BTreeSet::from([FITQ_FQ3, FITQ_FQ2]))?, [FITQ_FQ2, FITQ_FQ3]);
        assert_eq!(fitq2_routed_tiers(&BTreeSet::from([FITQ_FQ2]))?, [FITQ_FQ2, FITQ_FQ3]);
        assert_eq!(fitq2_routed_tiers(&BTreeSet::from([FITQ_Q4K6, 4]))?, [4, FITQ_Q4K6]);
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
        let tiers = |codes: &[usize]| fitq2_routed_tiers(&codes.iter().copied().collect());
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
    fn exact_only_resident_accounting_tracks_bounded_stream_chunk_peak() -> Result<()> {
        let make_exact = |name: &str, bytes: u64| ExactTensorStaging {
            record_name: name.to_owned(),
            layer: -1,
            role: "norm".to_owned(),
            dtype: DType::Bf16,
            shape: vec![(bytes / 2) as usize],
            part: PhysicalPart {
                shard: "model.safetensors".to_owned(),
                tensor_name: name.to_owned(),
                byte_offset: 0,
                byte_length: bytes,
            },
        };

        // 1. Small exact-only plan: peak transient equals largest exact tensor (never 0!).
        let small = [
            make_exact("model.norm.weight", 512),
            make_exact("model.embed_scale", 4096),
        ];
        let small_acc = resident_accounting(&small, &[], &[])?;
        assert_eq!(small_acc.exact_bytes, 512 + 4096);
        assert_eq!(small_acc.total_resident_bytes, 512 + 4096);
        assert_eq!(small_acc.other_bytes, 0);
        assert_eq!(small_acc.peak_transient_staging_bytes, 4096);

        // 2. Large exact-only plan exceeding `EXACT_STREAM_CHUNK_BYTES`: capped at canonical 4 MiB.
        let large_bytes = EXACT_STREAM_CHUNK_BYTES as u64 + 8192;
        let large = [
            make_exact("model.norm.weight", 512),
            make_exact("model.embed_tokens.weight", large_bytes),
        ];
        let large_acc = resident_accounting(&large, &[], &[])?;
        assert_eq!(large_acc.exact_bytes, 512 + large_bytes);
        assert_eq!(large_acc.total_resident_bytes, 512 + large_bytes);
        assert_eq!(large_acc.other_bytes, 0);
        assert_eq!(
            large_acc.peak_transient_staging_bytes,
            EXACT_STREAM_CHUNK_BYTES as u64
        );
        Ok(())
    }

    #[test]
    fn staged_order_transient_peak_simulates_eviction_before_tiles_and_batch_order() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{
            generate_custom_checkpoint, FixtureLinearSpec,
        };

        let dir = tempfile::tempdir()?;
        let d = dir.path();
        let signs = [
            ("s.large_k", 1024usize, 0i64, 0usize),
            ("s.shared", 256, 0, 0),
            ("s.routed_mlp", 128, 1, 0),
            ("s.routed_e0_down", 256, 1, 0),
            ("s.routed_e1_down", 256, 1, 0),
        ];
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
        let linears = vec![
            // Single-projection case A (sign-unpack dominated): fq4 [128, 1024]
            // Step 1: in_bits (128) + sign_in (2048) = 2176 -> evict sign_in ->
            // Step 3: tile_read (1024) + tile_work (1024) = 2048 (never 2048 + 2048 = 4096!).
            lin("model.layers.0.self_attn.solo_fq4.weight", 0, [128, 1024], "fq4", "s.large_k"),
            // Shared-sign pair: plain8 [128, 256] (read=4096, work=32768) + fq4 [128, 256] (read=1024, work=1024).
            lin("model.layers.0.self_attn.p8.weight", 0, [128, 256], "plain8", "s.shared"),
            lin("model.layers.0.self_attn.q4.weight", 0, [128, 256], "fq4", "s.shared"),
            // Mixed-tier routed layer: e0=fq4, e1=fq6 (hidden=128, intermediate=256).
            // `s.routed_mlp` (256B) is evicted at `e1.up` BEFORE `e1.down` allocates `s.routed_e1_down` (512B),
            // so `e1`'s larger fq6 scratch (3072 + 24576) never coexists with BOTH sign records (256 + 512 = 768)!
            lin("model.layers.1.mlp.experts.0.gate_proj.weight", 1, [256, 128], "fq4", "s.routed_mlp"),
            lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, [256, 128], "fq4", "s.routed_mlp"),
            lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, [128, 256], "fq4", "s.routed_e0_down"),
            lin("model.layers.1.mlp.experts.1.gate_proj.weight", 1, [256, 128], "fq6", "s.routed_mlp"),
            lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, [256, 128], "fq6", "s.routed_mlp"),
            lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, [128, 256], "fq6", "s.routed_e1_down"),
        ];
        generate_custom_checkpoint(d, 1, 2, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(d, CoreView::Original)?;
        let manifest = view.fitq2().unwrap();

        let solo_fq4 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.solo_fq4.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;
        assert_eq!(solo_fq4.transient_staging_bytes, 128 + 2048);
        assert_eq!(
            dense_batch_peak_transient_bytes(std::slice::from_ref(&solo_fq4))?,
            128 + 2048
        );
        assert_eq!(
            resident_accounting(&[], std::slice::from_ref(&solo_fq4), &[])?
                .peak_transient_staging_bytes,
            128 + 2048
        );

        let p8 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.p8.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;
        let q4 = plan_dense_projection(
            manifest,
            "model.layers.0.self_attn.q4.weight",
            TrellisSide::Output,
            0,
            1,
            None,
        )?;
        // Single plain8 projection evicts `s.shared` (512B) before allocating 4096 + 32768 tiles.
        assert_eq!(p8.transient_staging_bytes, 4096 + 32768);
        assert_eq!(
            dense_batch_peak_transient_bytes(std::slice::from_ref(&p8))?,
            4096 + 32768
        );
        assert_eq!(
            resident_accounting(&[], std::slice::from_ref(&p8), &[])?
                .peak_transient_staging_bytes,
            4096 + 32768
        );

        // Shared-sign order sensitivity:
        // - [p8, q4]: `s.shared` (512B) stays live across p8's 4096 + 32768 tiles -> 37376.
        // - [q4, p8]: `s.shared` is evicted at p8 step 1 BEFORE p8 allocates 4096 + 32768 tiles -> 36864.
        let p8_first = [p8.clone(), q4.clone()];
        let q4_first = [q4, p8];
        assert_eq!(
            dense_batch_peak_transient_bytes(&p8_first)?,
            4096 + 32768 + 512
        );
        assert_eq!(
            resident_accounting(&[], &p8_first, &[])?.peak_transient_staging_bytes,
            4096 + 32768 + 512
        );
        assert_eq!(dense_batch_peak_transient_bytes(&q4_first)?, 4096 + 32768);
        assert_eq!(
            resident_accounting(&[], &q4_first, &[])?.peak_transient_staging_bytes,
            4096 + 32768
        );

        // Mixed-tier routed layer: e0=fq4 (max row 2048, tiles 16384), e1=fq6 (max row 3072, tiles 24576).
        // `e1.down` runs after `s.routed_mlp` (256B) was evicted at `e1.up`, so peak is
        // `3072 + 24576 + 512 = 28160` (NOT `3072 + 24576 + 256 + 512 = 28416`!).
        let routed = plan_routed_staging(&view, 1, 0, false, true, ExpertTileOrder::InputMajor)?;
        let l1 = &routed["model.layers.1.mlp"];
        assert_eq!(l1.transient_expert_staging_bytes, 3072 + 24576 + 512);
        assert_eq!(
            resident_accounting(&[], &[], &[l1])?.peak_transient_staging_bytes,
            3072 + 24576 + 512
        );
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

            // EP2 x TP2 partitions the 2 experts across 2 EP groups while keeping the layer's canonical pair.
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
            assert_eq!((ep0.tiers[0].marker, ep0.tiers[1].marker), (FITQ_Q3K2P5 as u32, FITQ_Q2K3P5 as u32));
            assert_eq!((ep1.tiers[0].marker, ep1.tiers[1].marker), (FITQ_Q3K2P5 as u32, FITQ_Q2K3P5 as u32));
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

    /// The legacy paired layout's plans, exactly as serialized before #1053 (a3): pair, flat
    /// (empty sibling) and EP-split layers at TP1/TP2. The digest was taken from origin/dev
    /// 1b4d88fe3b's planner; any change to a paired arena, descriptor, rotation copy or staging
    /// recipe changes it.
    fn legacy_paired_plan_digest() -> Result<String> {
        use cuteafd_loader_io::formats::fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec};
        use sha2::{Digest, Sha256};
        let layers: [&[(&str, &str)]; 3] = [
            &[("fq2", "fq3"), ("fq3", "fq3"), ("fq3", "fq2"), ("fq2", "fq2")],
            &[("fq3", "fq3"); 4],
            &[("fq4", "fq6"), ("fq6", "fq6"), ("fq4", "fq4"), ("fq6", "fq4")],
        ];
        let dir = tempfile::tempdir()?;
        let mut signs = Vec::<(String, usize, i64)>::new();
        let mut linears = Vec::new();
        for (layer, experts) in layers.iter().enumerate() {
            let mlp = format!("L{layer}.in.mlp");
            signs.push((mlp.clone(), 256, layer as i64));
            for (expert, &(fc1, fc2)) in experts.iter().enumerate() {
                let prefix = format!("model.layers.{layer}.mlp.experts.{expert}");
                let down = format!("L{layer}.in.e{expert}.down");
                signs.push((down.clone(), 256, layer as i64));
                for (projection, shape, code, sign) in [("gate_proj", [256, 256], fc1, &mlp), ("up_proj", [256, 256], fc1, &mlp),
                    ("down_proj", [256, 256], fc2, &down)] {
                    linears.push(FixtureLinearSpec { record_name: format!("{prefix}.{projection}.weight"),
                        layer: layer as i64, role: "proj".into(), shape, code: code.into(), sign_in: sign.clone(),
                        shard: 0 });
                }
            }
        }
        let signs = signs.iter().map(|(name, n, layer)| (name.as_str(), *n, *layer, 0)).collect::<Vec<_>>();
        let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir.path(), 1, 3, Some(Some(128)), &signs, &linears, &exacts);
        let view = CheckpointView::select(dir.path(), crate::plan::checkpoint::CoreView::Original)?;
        let mut digest = Sha256::new();
        for world in [1, 2] {
            for rank in 0..world {
                for tile_order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
                    let plans = plan_routed_staging(&view, world, rank, false, false, tile_order)?;
                    digest.update(serde_json::to_vec(&plans)?);
                    let refs = plans.values().collect::<Vec<_>>();
                    digest.update(serde_json::to_vec(&resident_accounting(&[], &[], &refs)?)?);
                }
            }
        }
        for ep_rank in 0..2 {
            let plan = plan_routed_layer_staging_ep(&view, "model.layers.2.mlp", 1, 0, 2, ep_rank, true, false,
                ExpertTileOrder::InputMajor)?;
            digest.update(serde_json::to_vec(&plan)?);
        }
        Ok(format!("{:x}", digest.finalize()))
    }

    #[test]
    fn legacy_paired_plans_stay_byte_identical() -> Result<()> {
        assert_eq!(legacy_paired_plan_digest()?, "e3a06981850b882226f19855fe70e6beb0097b0eceeffc7c4ff195267b72ca16");
        Ok(())
    }

    /// #1053: a checkpoint takes the slot ABI only when no exported pair decodes all its layers' codes
    /// together, and a paired layer with one of the pair's codes stages the checkpoint's pair.
    #[test]
    fn routed_abi_is_paired_unless_one_exported_pair_cannot_serve_every_layer() -> Result<()> {
        use crate::formats::fitq2_writer_fixture::write_routed_code_fixture;
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q2K3P5, FITQ_Q3K2P5};
        let abi = |layers: &[&[(&str, &str)]]| -> Result<Fitq2RoutedAbi> {
            let dir = tempfile::tempdir()?;
            write_routed_code_fixture(dir.path(), 256, 256, layers)?;
            fitq2_routed_abi(&CheckpointView::select(dir.path(), CoreView::Original)?)
        };
        // fq2 + fq3 and a flat fq3 layer resolve to the one exported pair [2020, 2030].
        assert_eq!(abi(&[&[("fq2", "fq3"), ("fq3", "fq2")], &[("fq3", "fq3"); 2]])?, Fitq2RoutedAbi::Paired);
        assert_eq!(abi(&[&[("fq4", "fq6"), ("fq6", "fq4")]])?, Fitq2RoutedAbi::Paired);
        // A flat fq3p5 layer alone takes [fq3p5, fq4]; beside fq2p5 it stages the checkpoint's pair.
        assert_eq!(abi(&[&[("fq2p5", "fq3p5"); 2], &[("fq3p5", "fq3p5"); 2]])?, Fitq2RoutedAbi::Paired);
        let dir = tempfile::tempdir()?;
        write_routed_code_fixture(dir.path(), 256, 256, &[&[("fq2p5", "fq3p5"); 2], &[("fq3p5", "fq3p5"); 2]])?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let plans = plan_routed_staging(&view, 1, 0, false, false, ExpertTileOrder::InputMajor)?;
        assert_eq!(plans.len(), 2);
        for plan in plans.values() {
            assert_eq!(plan.tiers.iter().map(|t| t.marker as usize).collect::<Vec<_>>(), [FITQ_Q3K2P5, FITQ_Q2K3P5]);
        }
        // Two layers on different exported pairs, a low pair, three codes: slots.
        assert_eq!(abi(&[&[("fq2", "fq3"); 2], &[("fq4", "fq6"); 2]])?, Fitq2RoutedAbi::Slots);
        assert_eq!(abi(&[&[("fq0p5", "fq1"), ("fq1", "fq0p5")]])?, Fitq2RoutedAbi::Slots);
        assert_eq!(abi(&[&[("fq1", "fq2"), ("fq3", "fq3")]])?, Fitq2RoutedAbi::Slots);
        // fq5 and fq5p5 have slot bodies at 16 bits, and fq5p5 has no other program, so alone it takes slots too.
        assert_eq!(abi(&[&[("fq2", "fq3"); 2], &[("fq4", "fq5"); 2]])?, Fitq2RoutedAbi::Slots);
        assert_eq!(abi(&[&[("fq2", "fq3"); 2], &[("fq4", "fq5p5"); 2]])?, Fitq2RoutedAbi::Slots);
        assert_eq!(abi(&[&[("fq5p5", "fq5p5"); 2]])?, Fitq2RoutedAbi::Slots);
        Ok(())
    }

    /// The inventory takes what the slot programs run: a layer with exactly two codes that no pair program decodes
    /// together, beside a layer with three. The same two codes alone still need a pair program.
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
        assert!(fitq2_routed_tiers(&BTreeSet::from([FITQ_FQ2, FITQ_Q4K6])).is_err());
        let plan = layers(&[&[("fq2", "fq3"), ("fq4", "fq6")], two])?;
        assert_eq!(plan["model.layers.0.mlp"].codes, [FITQ_FQ2, FITQ_FQ3, 4, FITQ_Q4K6]);
        assert_eq!(plan["model.layers.1.mlp"].codes, [FITQ_FQ2, FITQ_Q4K6]);
        // The slot programs run the layer beside one with only fq5p5 too.
        let plan = layers(&[two, &[("fq5p5", "fq5p5"); 2]])?;
        assert_eq!(plan["model.layers.1.mlp"].codes, [FITQ_Q3K5P5]);
        // No slot program runs a layer with five codes, so nothing runs the two-code layer beside it.
        let five: &[(&str, &str)] = &[("fq2", "fq3"), ("fq4", "fq5"), ("fq6", "fq2")];
        let error = format!("{:#}", layers(&[two, five]).map(drop).unwrap_err());
        assert!(error.contains("decoder pair"), "{error}");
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
        let error = format!("{:#}", plan_routed_staging_abi(&view, 1, 0, false, false, ExpertTileOrder::InputMajor,
            Fitq2RoutedAbi::Slots).unwrap_err());
        assert!(error.contains("experts.2") && error.contains("down"), "{error}");
        Ok(())
    }
}
