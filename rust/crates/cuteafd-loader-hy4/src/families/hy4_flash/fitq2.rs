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
use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q4K6};
use cuteafd_loader_io::formats::fitq2::{slots::{code_kind, SlotPrograms, SLOT_COUNT}, Kind, Manifest, Record};
use cuteafd_loader_io::media::vision_contracts::hy4_flash::VisionContract;
use cuteafd_loader_placement::formats::fitq2::{
    dense_slice, fitq2_routed_programs_of, fitq2_routed_tiers, plan_dense_projection, plan_routed_layer_staging_abi,
    DenseProjectionStaging, DenseSlice, ExpertTileOrder, Fitq2RoutedPrograms, RoutedLayerStaging,
};
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout};
use cuteafd_loader_placement::placement::LayerMode;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;

use cuteafd_loader_plan::plan::{spec::Component, ComponentPlan, Owner, Rejection, Status};

use super::weight_layout::{core_contract, core_split, HEAD_STEM, HEAD_WEIGHT};
use super::{draft, Hy4DflyConfig, Hy4FlashConfig};
use crate::plan::families::hy4_flash::{classify, target_contracts, Storage};

pub const EMBEDDING: &str = "model.embed_tokens.weight";

/// The codes a dense matrix can have: those with exported programs.
const CORE_CODES: [u32; 2] = [FITQ_Q4K6 as u32, 8];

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
    /// A drafter tensor, BF16.
    Drafter,
    /// A BF16 Engram table. The engine runs FP8 tables only and never reads this one.
    EngramTable,
    /// The vision tower. Its encoded matrices are never read.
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
    pub routed: Option<Fitq2RoutedPrograms>,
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

pub fn code_name(marker: u32) -> String {
    match marker {
        8 => "plain8".into(),
        _ => code_kind(marker as usize).map_or_else(|| format!("code {marker}"), str::to_owned),
    }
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
        let drafter = Hy4DflyConfig::from_hf(config, &cfg)?.map(|dfly| draft::tensor_shapes(&cfg, &dfly))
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
                } else {
                    catalog.refuse(name, "an encoded drafter has no programs; it must be BF16");
                }
                Role::Drafter
            } else if let Some(shape) = vision.get(name) {
                ensure!(&record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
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
            let elsewhere = supplied(name) || fp8_tables && expected.storage == Storage::MappedEngram;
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
        } else if !CORE_CODES.contains(&marker) {
            self.refuse(name, format!("no program runs a dense matrix in {} (only fq6 and plain8)", code_name(marker)));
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

    /// One pair program for all layers if there is one, otherwise the slot programs. A code or a layer that
    /// neither runs is refused by the first tensor that needs it.
    fn resolve_routed(&mut self, manifest: &Manifest) -> Result<()> {
        let layers: BTreeMap<_, _> = self.experts.iter()
            .map(|(layer, experts)| (format!("model.layers.{layer}.mlp"), experts.codes())).collect();
        let all: BTreeSet<usize> = layers.values().flatten().copied().collect();
        let error = match fitq2_routed_programs_of(&layers, true, || fitq2_routed_tiers(&all)) {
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
        const SHOWN: usize = 3;
        let component = |name: &str| classify(self.cfg.layers, name).map(|role| role.component)
            .with_context(|| format!("{name}: belongs to no part of Hy4-flash"));
        let mut out = BTreeMap::<Component, ComponentPlan>::new();
        let mut signs = BTreeSet::new();
        for (name, record) in &manifest.records {
            let (Kind::Exact | Kind::Linear { .. } | Kind::InputRotated { .. } | Kind::Int8Row | Kind::Unused) = record.kind
                else { continue };
            // The signs of unused matrices are unused records of their own, under any name.
            let component = match self.roles[name] {
                Role::Unused if record.kind == Kind::Unused => Component::Vision,
                _ => component(name)?,
            };
            let plan = out.entry(component).or_insert_with(|| ComponentPlan {
                component,
                owner: match component {
                    Component::MappedTable => Owner::HostMapped,
                    Component::RoutedExpert => Owner::SparkSliced,
                    _ => Owner::Rtx,
                },
                tensors: 0, bytes: 0, formats: BTreeMap::new(), rejected: 0, rejections: Vec::new(),
                status: if component == Component::MappedTable { Status::Unused } else { Status::Planned },
            });
            let mut add = |record: &Record| {
                plan.tensors += record.parts.len();
                plan.bytes += record.parts.values().map(|part| part.byte_length).sum::<u64>();
            };
            add(record);
            let format = match &record.kind {
                Kind::Linear { marker, sign_in } | Kind::InputRotated { marker, sign_in } => {
                    if signs.insert(sign_in) { add(&manifest.records[sign_in]); }
                    format!("FITQ {}", code_name(*marker))
                }
                Kind::Int8Row => "int8row".into(),
                Kind::Unused => {
                    plan.status = Status::Unused;
                    "FITQ (not used)".into()
                }
                Kind::Exact | Kind::Signs => format!("{:?}", record.parts["data"].dtype).to_uppercase(),
            };
            *plan.formats.entry(format).or_default() += 1;
        }
        for refusal in &self.refusals {
            // A refusal of a whole layer names its experts, not a record.
            let part = if self.roles.contains_key(&refusal.tensor) { component(&refusal.tensor)? } else { Component::RoutedExpert };
            let plan = out.get_mut(&part).context("a refused tensor without a component")?;
            plan.status = Status::MissingKernel;
            plan.rejected += 1;
            if plan.rejections.len() < SHOWN {
                plan.rejections.push(Rejection { tensor: refusal.tensor.clone(), reason: refusal.reason.clone() });
            }
        }
        Ok(out.into_values().collect())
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
    pub fn routed_programs(&self) -> Result<Fitq2RoutedPrograms> {
        self.require_programs()?;
        self.routed.context("no routed programs")
    }

    /// The experts of `layer` on one rank: the records, their tiers and the arena.
    pub fn routed_layer(&self, view: &CheckpointView, layer: usize, at: ExpertRank, a8: bool,
        tile_order: ExpertTileOrder) -> Result<RoutedLayerStaging> {
        ensure!(self.experts.contains_key(&layer), "Hy4-flash layer {layer} has no routed experts");
        plan_routed_layer_staging_abi(view, &format!("model.layers.{layer}.mlp"), at.world, at.rank, 1, 0, at.spark,
            a8, tile_order, self.routed_programs()?.abi())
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
