//! What a FITQ 2.0 package of Hy4-flash holds, checked record by record.
//!
//! [`Catalog::read`] gives every record of the manifest exactly one [`Role`] and refuses a package that lacks a
//! tensor, holds an unknown one, or disagrees with `config.json`. What is well-formed but has no program here
//! is a [`Refusal`]: [`Catalog::open`] turns those into an error, `cuteafd plan` lists them.
//!
//! The memory plan, the dense engine and the experts all take their records from here:
//! [`Catalog::core`] goes into `weight_layout::target_arenas`, [`Catalog::dense_rank`] says what one card
//! stages, and [`Catalog::routed_layer`] what one rank holds of a layer's experts. [`routed::RoutedBank`] finds the
//! installed programs that run them.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_io::formats::exl3_storage::{fitq_dense_code, Exl3Codebook};
use cuteafd_loader_io::formats::fitq2::{
    slots::{SlotPrograms, SLOT_COUNT},
    validate_fq6_vision_geometry, FITQ2_FQ6_MARKER, Kind, Manifest, Record,
};
use cuteafd_loader_io::media::vision_contracts::hy4_flash::VisionContract;
use cuteafd_loader_placement::formats::fitq2::{
    dense_slice, plan_dense_projection, plan_routed_layer_staging_ep,
    DenseProjectionStaging, DenseSlice, ExpertTileOrder, RoutedLayerStaging, fitq2_routed_programs_of,
};
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout};
use cuteafd_loader_placement::placement::LayerMode;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;

use cuteafd_loader_plan::plan::{fitq2::{self, code_name}, spec::Component, ComponentPlan};

use super::weight_layout::{core_contract, core_split, HEAD_STEM, HEAD_WEIGHT};
use super::{draft, Hy4DflyConfig, Hy4FlashConfig};
use crate::plan::families::hy4_flash::{classify, target_contracts, Storage};

pub const EMBEDDING: &str = "model.embed_tokens.weight";

/// What the engine does with one record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// A vocabulary matrix the host decodes to BF16 rows (`fitq2::Bf16Rows`).
    HostRows,
    /// A dense matrix that stays encoded: its trellis program reads the arena.
    Core,
    /// A dense matrix the card decodes to BF16 once, while loading ([`Catalog::decoded`]).
    Decoded,
    /// A target tensor stored unencoded.
    Exact,
    Expert { layer: usize, expert: usize, projection: ExpertProjection },
    /// A drafter tensor, BF16 or DFly2.1 fq6.
    Drafter,
    /// A BF16 Engram table. The engine runs FP8 tables only and never reads this one.
    EngramTable,
    /// The vision tower: exact BF16 and native packed FITQ 2.0 `fq6` matrices (#1619).
    Vision,
    /// Input signs, shared by the matrices that link to them.
    Signs,
    /// Stored, and read by nothing.
    Unused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertProjection {
    /// `gate` and `up` in one matrix, gate first.
    GateUp,
    Gate,
    Up,
    Down,
}

/// A record the engine has no program for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub tensor: String,
    pub reason: String,
}

/// The codes of one layer's experts, by expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertCodes {
    pub gate_up: Vec<usize>,
    pub down: Vec<usize>,
}

impl ExpertCodes {
    pub fn codes(&self) -> BTreeSet<usize> {
        self.gate_up.iter().chain(&self.down).copied().collect()
    }
}

/// One matrix the card decodes to BF16 while loading, and the arena view it goes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedMatrix {
    pub source: DenseProjectionStaging,
    /// The view of `weight_layout::target_arenas`. `kv_b_proj` fills its view in the absorbed order (W_UK, then
    /// W_UV), any other matrix row by row.
    pub view: String,
    pub offset: usize,
}

/// The encoded dense matrices of one card.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DenseRank {
    /// They stay encoded, in the views `{stem}.trellis`, `{stem}.suh` and `{stem}.svh`.
    pub native: Vec<DenseProjectionStaging>,
    pub decoded: Vec<DecodedMatrix>,
}

/// One rank of the cards or Sparks that hold a layer's experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRank {
    pub rank: usize,
    pub world: usize,
    pub spark: bool,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub cfg: Hy4FlashConfig,
    /// Every record of the manifest.
    pub roles: BTreeMap<String, Role>,
    /// The [`Role::Core`] matrices by stem, as `weight_layout::target_arenas` takes them.
    pub core: BTreeMap<String, CoreProjection>,
    /// The [`Role::Decoded`] matrices by stem. The arena holds them in BF16.
    pub decoded: BTreeMap<String, CoreProjection>,
    pub experts: BTreeMap<usize, ExpertCodes>,
    /// The routed programs of all layers; `None` when a routed code has none.
    pub routed: Option<SlotPrograms>,
    pub refusals: Vec<Refusal>,
}

/// A target tensor as `config.json` describes it.
struct Expected {
    stem: String,
    layer: i64,
    shape: Vec<usize>,
    storage: Storage,
}

fn expected_target(cfg: &Hy4FlashConfig) -> Result<BTreeMap<String, Expected>> {
    let mut out = BTreeMap::new();
    for (stem, contract) in target_contracts(cfg)? {
        let layer = contract.role.layer.map_or(-1, |layer| layer as i64);
        for companion in &contract.companions {
            // Every companion is a bias: one value per output.
            let shape = contract.shape[..1].to_vec();
            out.insert(format!("{stem}.{companion}"),
                Expected { stem: stem.clone(), layer, shape, storage: contract.storage });
        }
        let name = if contract.bare { stem.clone() } else { format!("{stem}.weight") };
        out.insert(name, Expected { stem, layer, shape: contract.shape, storage: contract.storage });
    }
    Ok(out)
}

/// The arena view and byte offset a [`Role::Decoded`] matrix is decoded to; `None` for any other matrix.
fn decoded_view(cfg: &Hy4FlashConfig, stem: &str) -> Option<(String, usize)> {
    if stem.ends_with(".self_attn.kv_b_proj") || stem.ends_with(".engram_layer.value_proj") {
        return Some((format!("{stem}.weight"), 0));
    }
    let (layer, index) = stem.split_once(".engram_layer.key_projs.")?;
    let index: usize = index.parse().ok()?;
    Some((format!("{layer}.engram_layer.key_projs.packed.weight"),
        index * cfg.hidden * cfg.engram_concat_width() * 2))
}

/// Whether FITQ programs run the dense matrix `stem`. Its stored outputs must be whole rotation blocks.
fn runs_encoded(stem: &str) -> bool {
    stem != HEAD_STEM && !stem.ends_with(".self_attn.kv_b_proj")
        && core_contract(stem).is_some_and(|contract| !contract.padded_outputs)
}

fn projection(stem: &str, record: &Record, marker: u32) -> Result<CoreProjection> {
    let &[n, k] = record.shape.as_slice() else { bail!("{stem}: expected a matrix") };
    let projection = CoreProjection {
        stem: stem.to_owned(),
        bits: marker as usize,
        codebook: Exl3Codebook::FitqF32,
        shape: [n, k],
        stored_outputs: n,
        split: core_split(stem),
        source_bytes: record.parts.values().map(|part| part.byte_length).sum(),
    };
    for ranks in [1, 2] { dense_slice(&projection, ranks).with_context(|| stem.to_owned())?; }
    Ok(projection)
}

/// An unencoded tensor, stored under its own name: the loaders find those by name.
fn check_exact(name: &str, record: &Record, dtype: DType, shape: &[usize]) -> Result<()> {
    let part = record.parts.get("data").with_context(|| format!("{name}: no data"))?;
    ensure!(part.dtype == dtype && record.shape == shape,
        "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}", part.dtype, record.shape);
    ensure!(part.name == name, "{name}: stored under another name, {}", part.name);
    Ok(())
}

/// `model.layers.{layer}.mlp.experts.{expert}.{projection}`, with or without `.weight`.
fn expert_role(name: &str) -> Option<Role> {
    let (layer, rest) = name.strip_prefix("model.layers.")?.split_once(".mlp.experts.")?;
    let (expert, projection) = rest.split_once('.')?;
    let projection = match projection.strip_suffix(".weight").unwrap_or(projection) {
        "gate_up" | "gate_up_proj" => ExpertProjection::GateUp,
        "gate" | "gate_proj" => ExpertProjection::Gate,
        "up" | "up_proj" => ExpertProjection::Up,
        "down" | "down_proj" => ExpertProjection::Down,
        _ => return None,
    };
    Some(Role::Expert { layer: layer.parse().ok()?, expert: expert.parse().ok()?, projection })
}

/// The marker of every projection found so far, by expert.
#[derive(Default)]
struct LayerExperts(BTreeMap<(usize, ExpertProjection), usize>);

impl LayerExperts {
    fn codes(&self, layer: usize, experts: usize) -> Result<ExpertCodes> {
        use ExpertProjection::*;
        let mut codes = ExpertCodes { gate_up: Vec::with_capacity(experts), down: Vec::with_capacity(experts) };
        for expert in 0..experts {
            let name = || format!("model.layers.{layer}.mlp.experts.{expert}");
            let get = |projection| self.0.get(&(expert, projection)).copied();
            codes.gate_up.push(match (get(GateUp), get(Gate), get(Up)) {
                (Some(code), None, None) => code,
                (None, Some(gate), Some(up)) => {
                    ensure!(gate == up, "{}: gate and up have different codes", name());
                    gate
                }
                (None, None, None) => bail!("the package lacks {}.gate_up", name()),
                _ => bail!("{}: gate and up must be one matrix or one each", name()),
            });
            codes.down.push(get(Down).with_context(|| format!("the package lacks {}.down", name()))?);
        }
        Ok(codes)
    }
}

impl Catalog {
    /// The catalog of a package every part of which has programs.
    pub fn open(view: &CheckpointView) -> Result<Self> {
        let catalog = Self::read(view)?;
        catalog.require_programs()?;
        Ok(catalog)
    }

    pub fn read(view: &CheckpointView) -> Result<Self> {
        let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
        // A second checkpoint can supply the Engram tables and the vision tower.
        Self::from_manifest(&view.config()?, manifest, |name| {
            view.companion().is_some_and(|companion| companion.tensors().contains_key(name))
        }, view.engram_fp8().is_some())
    }

    /// `supplied` names the tensors another checkpoint provides, `fp8_tables` whether FP8 Engram tables are
    /// there; the package may lack those tensors.
    fn from_manifest(config: &serde_json::Value, manifest: &Manifest, supplied: impl Fn(&str) -> bool,
        fp8_tables: bool) -> Result<Self> {
        let cfg = Hy4FlashConfig::from_hf(config)?;
        cfg.release_geometry()?;
        let target = expected_target(&cfg)?;
        let dfly = Hy4DflyConfig::from_hf(config, &cfg)?;
        let drafter = dfly.as_ref().map(|dfly| draft::tensor_shapes(&cfg, dfly))
            .unwrap_or_default();
        let vision: BTreeMap<_, _> = if config["vision_config"].is_object() {
            VisionContract::from_config(config)?.tensor_shapes().into_iter().collect()
        } else {
            BTreeMap::new()
        };
        let mut catalog = Self { cfg, roles: BTreeMap::new(), core: BTreeMap::new(), decoded: BTreeMap::new(),
            experts: BTreeMap::new(), routed: None, refusals: Vec::new() };
        let mut experts = BTreeMap::<usize, LayerExperts>::new();
        for (name, record) in &manifest.records {
            // Signs of an encoded tower are `Kind::Unused`, so go by what the record holds.
            let of_the_model = target.contains_key(name) || drafter.contains_key(name) || vision.contains_key(name)
                || name.starts_with(draft::CONFIDENCE_HEAD) || expert_role(name).is_some();
            ensure!(!(of_the_model && record.parts.contains_key("bits")), "{name}: holds input signs, not the tensor");
            let role = if record.kind == Kind::Signs {
                Role::Signs
            } else if name.starts_with(draft::CONFIDENCE_HEAD) {
                Role::Unused
            } else if let Some(expected) = target.get(name) {
                catalog.target_role(name, record, expected)?
            } else if let Some(shape) = drafter.get(name) {
                if record.kind == Kind::Exact {
                    check_exact(name, record, DType::Bf16, shape)?;
                } else if let Err(reason) = draft::check_fq6(dfly.as_ref().context("missing DFly config")?, name, shape, record) {
                    catalog.refuse(name, reason.to_string());
                }
                Role::Drafter
            } else if let Some(shape) = vision.get(name) {
                ensure!(&record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
                match &record.kind {
                    Kind::Exact => {
                        let part = record.parts.get("data").with_context(|| format!("{name}: no data"))?;
                        ensure!(part.dtype == DType::Bf16, "{name}: expected Bf16 {shape:?}, found {:?}", part.dtype);
                    }
                    Kind::NativeVisionFq6 { marker, rot_in, sign_in } => {
                        let expected_rot = VisionContract::expected_native_fq6_rot_in(name)
                            .with_context(|| format!("{name}: not an eligible Hy4-flash native fq6 vision GEMM"))?;
                        ensure!(*marker == FITQ2_FQ6_MARKER,
                            "{name}: unsupported native vision code marker {marker} (expected fq6)");
                        ensure!(*rot_in == expected_rot,
                            "{name}: native fq6 vision rotation mismatch (expected rot_in={expected_rot}, got rot_in={rot_in})");
                        let &[rows, cols] = shape.as_slice() else {
                            bail!("{name}: native fq6 vision tensor is not 2D");
                        };
                        validate_fq6_vision_geometry(cols, rows, *rot_in)?;
                        let signs = manifest.records.get(sign_in)
                            .with_context(|| format!("{name}: missing vision signs {sign_in}"))?;
                        ensure!(signs.kind == Kind::Signs && signs.shape == [cols],
                            "{name}: invalid vision input signs {sign_in}");
                    }
                    Kind::Unused => {}
                    other => catalog.refuse(name, format!(
                        "unsupported Hy4-flash vision encoding {other:?}; vision matrices must be BF16 or native FITQ fq6 (rot_out=1)"
                    )),
                }
                Role::Vision
            } else if record.kind == Kind::Unused {
                Role::Unused
            } else if let Some(role) = expert_role(name) {
                catalog.expert(name, record, role, &mut experts)?;
                role
            } else {
                bail!("{name} is not a tensor of Hy4-flash");
            };
            catalog.roles.insert(name.clone(), role);
        }
        for (name, expected) in &target {
            let elsewhere = supplied(name)
                || fp8_tables && catalog.cfg.engram_fp8_embedding && expected.storage == Storage::MappedEngram;
            ensure!(catalog.roles.contains_key(name) || elsewhere, "the package lacks {name}");
        }
        for name in drafter.keys() {
            ensure!(catalog.roles.contains_key(name), "the package lacks {name}");
        }
        // The tower is here as a whole or not at all: then it comes from the second checkpoint, or images are off.
        if vision.keys().any(|name| catalog.roles.contains_key(name)) {
            for name in vision.keys() {
                ensure!(catalog.roles.contains_key(name), "the package lacks {name}");
            }
        }
        for layer in catalog.cfg.routed_layers() {
            let codes = experts.remove(&layer).unwrap_or_default().codes(layer, catalog.cfg.experts)?;
            catalog.experts.insert(layer, codes);
        }
        catalog.resolve_routed(manifest)?;
        Ok(catalog)
    }

    fn refuse(&mut self, tensor: &str, reason: impl Into<String>) {
        self.refusals.push(Refusal { tensor: tensor.to_owned(), reason: reason.into() });
    }

    fn target_role(&mut self, name: &str, record: &Record, expected: &Expected) -> Result<Role> {
        ensure!(record.shape == expected.shape, "{name}: expected {:?}, found {:?}", expected.shape, record.shape);
        ensure!(record.layer == expected.layer, "{name}: the manifest gives layer {}", record.layer);
        let marker = match &record.kind {
            Kind::Exact => {
                let (dtype, role) = match expected.storage {
                    Storage::Bf16 => (DType::Bf16, Role::Exact),
                    Storage::F32 => (DType::F32, Role::Exact),
                    Storage::I32 => (DType::I32, Role::Exact),
                    Storage::MappedEngram => (DType::Bf16, Role::EngramTable),
                };
                check_exact(name, record, dtype, &expected.shape)?;
                return Ok(role);
            }
            Kind::Int8Row if name == EMBEDDING => return Ok(Role::HostRows),
            Kind::InputRotated { .. } if name == HEAD_WEIGHT => return Ok(Role::HostRows),
            Kind::Linear { marker, .. } => *marker,
            kind => bail!("{name}: cannot be stored as {kind:?}"),
        };
        let stem = &expected.stem;
        let decoded = decoded_view(&self.cfg, stem).is_some();
        ensure!(expected.storage == Storage::Bf16, "{name}: must be stored unencoded");
        if !decoded && !runs_encoded(stem) {
            self.refuse(name, "no FITQ program runs this matrix; it must be BF16");
        } else if !fitq_dense_code(marker as usize) {
            self.refuse(name, format!("no program runs a dense matrix in {} (only fq0p5 to fq6 and plain8)", code_name(marker)));
        } else {
            let owner = if decoded { &mut self.decoded } else { &mut self.core };
            owner.insert(stem.clone(), projection(stem, record, marker)?);
        }
        Ok(if decoded { Role::Decoded } else { Role::Core })
    }

    fn expert(&self, name: &str, record: &Record, role: Role, found: &mut BTreeMap<usize, LayerExperts>) -> Result<()> {
        let Role::Expert { layer, expert, projection } = role else { unreachable!() };
        let (cfg, latent, inner) = (&self.cfg, self.cfg.routed_expert_hidden, self.cfg.moe_intermediate);
        ensure!(cfg.dense_layer.get(layer) == Some(&false), "{name}: layer {layer} has no routed experts");
        ensure!(expert < cfg.experts, "{name}: the model has {} experts", cfg.experts);
        ensure!(record.layer == layer as i64, "{name}: the manifest gives layer {}", record.layer);
        let Kind::Linear { marker, .. } = record.kind else { bail!("{name}: an expert must be packed") };
        ensure!(record.parts.contains_key("streams"), "{name}: an expert must be packed");
        let shape = match projection {
            ExpertProjection::GateUp => [2 * inner, latent],
            ExpertProjection::Gate | ExpertProjection::Up => [inner, latent],
            ExpertProjection::Down => [latent, inner],
        };
        ensure!(record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
        ensure!(found.entry(layer).or_default().0.insert((expert, projection), marker as usize).is_none(),
            "{name}: this expert has the matrix twice");
        Ok(())
    }

    /// The slot programs. A code or a layer that they don't run is refused by the first tensor that needs it.
    fn resolve_routed(&mut self, manifest: &Manifest) -> Result<()> {
        let layers: BTreeMap<_, _> = self.experts.iter()
            .map(|(layer, experts)| (format!("model.layers.{layer}.mlp"), experts.codes())).collect();
        let all: BTreeSet<usize> = layers.values().flatten().copied().collect();
        let error = match fitq2_routed_programs_of(&layers, true) {
            Ok(programs) => {
                self.routed = Some(programs);
                return Ok(());
            }
            Err(error) => error,
        };
        let before = self.refusals.len();
        for &code in all.iter().filter(|&&code| SlotPrograms::for_codes([code], true).is_err()) {
            let mut holders = self.roles.iter().filter(|(_, role)| matches!(role, Role::Expert { .. }))
                .map(|(name, _)| name)
                .filter(|name| matches!(manifest.records[*name].kind, Kind::Linear { marker, .. } if marker as usize == code));
            let first = holders.next().context("a routed code without a tensor")?.clone();
            let reason = format!("no routed program decodes {} ({} matrices use it)", code_name(code as u32),
                1 + holders.count());
            self.refuse(&first, reason);
        }
        for (layer, codes) in layers.iter().filter(|(_, codes)| codes.len() > SLOT_COUNT) {
            self.refuse(&format!("{layer}.experts"),
                format!("{} codes in one layer; the routed programs take {SLOT_COUNT}", codes.len()));
        }
        ensure!(self.refusals.len() > before, error);
        Ok(())
    }

    /// Refuse the package by name if any part of it has no program.
    pub fn require_programs(&self) -> Result<()> {
        refuse(&self.refusals, "cannot run")
    }

    /// The package by component, for `cuteafd plan`.
    pub fn components(&self, manifest: &Manifest) -> Result<Vec<ComponentPlan>> {
        let component = |name: &str| classify(self.cfg.layers, name).map(|role| role.component)
            .with_context(|| format!("{name}: belongs to no part of Hy4-flash"));
        // A refusal of a whole layer names its experts, not a record.
        let refused = self.refusals.iter().map(|refusal| Ok(fitq2::Refused {
            component: if self.roles.contains_key(&refusal.tensor) { component(&refusal.tensor)? } else { Component::RoutedExpert },
            tensor: &refusal.tensor,
            reason: &refusal.reason,
        })).collect::<Result<Vec<_>>>()?;
        fitq2::components(manifest, |name, record| match self.roles[name] {
            // The signs of unused matrices are unused records of their own, under any name.
            Role::Unused if record.kind == Kind::Unused => Ok(Component::Vision),
            _ => component(name),
        }, |component| component == Component::MappedTable && self.cfg.engram_fp8_embedding, refused)
    }

    /// What one card stages of the encoded dense matrices, for the same `modes` as
    /// `weight_layout::target_arenas`.
    pub fn dense_rank(&self, manifest: &Manifest, modes: &[LayerMode], gpus: usize, gpu: usize) -> Result<DenseRank> {
        ensure!(matches!(gpus, 1 | 2) && gpu < gpus, "Hy4-flash runs on 1 or 2 cards, not on card {gpu} of {gpus}");
        ensure!(modes.len() == self.cfg.layers, "Hy4-flash layer modes length mismatch");
        let stage = |projection: &CoreProjection| -> Result<Option<DenseProjectionStaging>> {
            let stem = &projection.stem;
            let layer: usize = stem.strip_prefix("model.layers.").and_then(|rest| rest.split('.').next()?.parse().ok())
                .with_context(|| format!("{stem}: not in a layer"))?;
            let (rank, ranks) = match modes[layer] {
                LayerMode::Whole { gpu: owner, .. } if usize::from(owner) == gpu => (0, 1),
                LayerMode::Whole { .. } => return Ok(None),
                LayerMode::HeadSplit | LayerMode::ContextSplit => {
                    ensure!(gpus == 2, "{stem}: a split layer needs two cards");
                    (gpu, 2)
                }
            };
            // A whole matrix counts as an output split, as in `target_arenas`.
            let (side, rank, ranks) = match projection.split {
                CoreSplit::Input if ranks == 2 => (TrellisSide::Input, rank, ranks),
                CoreSplit::Output if ranks == 2 => (TrellisSide::Output, rank, ranks),
                _ => (TrellisSide::Output, 0, 1),
            };
            let staging = plan_dense_projection(manifest, &format!("{stem}.weight"), side, rank, ranks, None)?;
            staging.validate_against_core_layout(&CoreWeightLayout::new(projection, side, rank, ranks)?)?;
            Ok(Some(staging))
        };
        let mut out = DenseRank::default();
        for projection in self.core.values() { out.native.extend(stage(projection)?); }
        for (stem, projection) in &self.decoded {
            let Some(source) = stage(projection)? else { continue };
            let (view, offset) = decoded_view(&self.cfg, stem).with_context(|| format!("{stem}: no arena view"))?;
            out.decoded.push(DecodedMatrix { source, view, offset });
        }
        Ok(out)
    }

    /// What one card holds of each matrix that stays encoded; `ranks` is 1 when every layer has one owner.
    pub fn dense_slices(&self, ranks: usize) -> Result<BTreeMap<String, DenseSlice>> {
        self.core.iter().map(|(stem, projection)| Ok((stem.clone(), dense_slice(projection, ranks)?))).collect()
    }

    /// The routed programs, or the reason there are none.
    pub fn routed_programs(&self) -> Result<SlotPrograms> {
        self.require_programs()?;
        self.routed.context("no routed programs")
    }

    /// The experts of `layer` on one rank: the records, their tiers and the arena.
    pub fn routed_layer(&self, view: &CheckpointView, layer: usize, at: ExpertRank, a8: bool,
        tile_order: ExpertTileOrder) -> Result<RoutedLayerStaging> {
        ensure!(self.experts.contains_key(&layer), "Hy4-flash layer {layer} has no routed experts");
        let (routed_tp, tp_rank, ep_groups, ep_rank) = if at.spark {
            let split = cuteafd_core::tp_units::fitq_spark_split(at.world, self.cfg.moe_intermediate)
                .map_err(|_| anyhow::anyhow!("invalid Hy4-flash FITQ 2.0 Spark world {}", at.world))?;
            let (ep_rank, tp_rank) = split
                .rank_coords(at.rank)
                .map_err(|_| anyhow::anyhow!("invalid Hy4-flash FITQ 2.0 Spark rank {}/{}", at.rank, at.world))?;
            (split.tp, tp_rank, split.ep, ep_rank)
        } else {
            (at.world, at.rank, 1, 0)
        };
        plan_routed_layer_staging_ep(view, &format!("model.layers.{layer}.mlp"), routed_tp, tp_rank, ep_groups, ep_rank,
            at.spark, a8, tile_order)
    }
}

/// An error that names the first refused tensors, if any.
fn refuse(refusals: &[Refusal], why: &str) -> Result<()> {
    const SHOWN: usize = 8;
    if refusals.is_empty() { return Ok(()); }
    let shown = refusals.iter().take(SHOWN).map(|refusal| format!("{}: {}", refusal.tensor, refusal.reason))
        .collect::<Vec<_>>().join("; ");
    let more = refusals.len().saturating_sub(SHOWN);
    bail!("this Hy4-flash FITQ 2.0 package {why}: {shown}{}", if more > 0 { format!("; and {more} more") } else { String::new() })
}

pub mod dense;
pub mod launch;
pub mod routed;

#[cfg(any(test, feature = "test-support"))]
pub mod fixture;
#[cfg(test)]
mod tests;
