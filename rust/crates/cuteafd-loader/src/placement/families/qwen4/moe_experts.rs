//! Native dynamic K128/F32 expert storage and its contribution to shared placement.
//! The fixed-width generic FP8 backend cannot mount this unit-major package.
use crate::families::qwen4::{
    config::{Qwen4Architecture, Qwen4Config},
    moe_fp8::Qwen4MoeFp8,
};
use crate::formats::fp8_experts::{Fp8MatrixSlice, Fp8Projection};
use crate::placement::planner::{
    weight_arena_components, Activation, Allocation, ByteCurve, Component, Contract, Device, Domain, Lifetime,
    Location, Phase, Refusal,
};
use crate::serving_capacity::WeightArenaLayout;
use cuteafd_core::memory_layout::MemoryKind;
use cuteafd_core::tp_units::{layer_rule, RankUnits, UnitMapError, UnitRule};
use std::ops::Range;

pub mod programs;
pub mod mount;

pub const PACKAGE: &str = "qwen4moe:fp8";
const GEOMETRY: cuteafd_core::ExpertGeometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
const HIDDEN: usize = GEOMETRY.hidden as usize;
const UNIT: usize = 128;
const EXPERTS: usize = GEOMETRY.experts as usize;
const UNITS: usize = GEOMETRY.intermediate as usize / UNIT;

#[derive(Debug, thiserror::Error)]
pub enum ArenaError {
    #[error(transparent)]
    Units(#[from] UnitMapError),
    #[error("qwen4moe:fp8 requires the official H2048/I512 routed geometry")]
    Geometry,
    #[error("expert range {0:?} is outside the target backbone")]
    Range(Range<usize>),
    #[error("packing native expert arena: {0}")]
    Packing(#[source] anyhow::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertHome {
    Rtx { world: usize, rank: usize },
    Spark { world: usize, rank: usize },
}

impl ExpertHome {
    fn rank(self) -> Result<(usize, usize), UnitMapError> {
        let (world, rank, maximum) = match self {
            Self::Rtx { world, rank } => (world, rank, 2),
            Self::Spark { world, rank } => (world, rank, 8),
        };
        if !(1..=maximum).contains(&world) {
            return Err(UnitMapError::Geometry);
        }
        if rank >= world {
            return Err(UnitMapError::Index);
        }
        Ok((world, rank))
    }
}

#[derive(Debug, Clone)]
enum ExpertSet {
    Target(Range<usize>),
    Mtp,
}

#[derive(Debug, Clone)]
pub struct LayerUnits {
    map: RankUnits,
    /// Ordered by global expert ID. Present experts each own the program's u consecutive packed slots.
    first_unit: [i16; EXPERTS],
    program: &'static str,
}

impl LayerUnits {
    pub fn map(&self) -> &RankUnits {
        &self.map
    }
    pub fn first_unit(&self) -> &[i16; EXPERTS] {
        &self.first_unit
    }
    pub fn program(&self) -> &'static str {
        self.program
    }

    /// The Spark admission slice of this rank's layer: the unit map seals which source
    /// units it holds, and the width is the intermediate each present expert stores.
    pub fn spark_slice(&self) -> Result<cuteafd_core::SparkSlice, UnitMapError> {
        let present = self.map.experts.iter().find(|units| !units.is_empty()).ok_or(UnitMapError::Geometry)?;
        let width = u32::try_from(present.len() * UNIT).map_err(|_| UnitMapError::Geometry)?;
        Ok(cuteafd_core::SparkSlice {
            unit_map: Some(self.map.fingerprint()),
            layer: u32::try_from(self.map.layer).map_err(|_| UnitMapError::Geometry)?,
            first: 0,
            width,
            stored_width: width,
            tiers: vec![],
            projection_counts: vec![],
        })
    }

    fn new(home: ExpertHome, layer: usize) -> Result<Self, UnitMapError> {
        let (world, rank) = home.rank()?;
        let rule = if world > UNITS { UnitRule::Rotated } else { layer_rule(UNITS, world) };
        let map = RankUnits::new(rule, EXPERTS, UNITS * UNIT, UNIT, layer, world, rank)?;
        let mut first_unit = [-1; EXPERTS];
        let mut offset = 0usize;
        let units_per_present = map.experts.iter().find(|units| !units.is_empty()).ok_or(UnitMapError::Geometry)?.len();
        for (first, units) in first_unit.iter_mut().zip(&map.experts) {
            if !units.is_empty() {
                if units.len() != units_per_present {
                    return Err(UnitMapError::Geometry);
                }
                *first = i16::try_from(offset).map_err(|_| UnitMapError::Geometry)?;
                offset += units.len();
            }
        }
        let program = match units_per_present {
            1 => "qwen4moe_w8a8_h2048_i512_u1",
            2 => "qwen4moe_w8a8_h2048_i512_u2",
            4 => "qwen4moe_w8a8_h2048_i512_u4",
            _ => return Err(UnitMapError::Geometry),
        };
        Ok(Self { map, first_unit, program })
    }

    /// Dense destination slot and source matrix windows for E4M3 weights and F32 scales.
    /// Down projection columns are gathered across all source rows before the next unit.
    pub fn projection_units(
        &self,
        expert: usize,
        projection: Fp8Projection,
    ) -> Result<impl Iterator<Item = (usize, [Fp8MatrixSlice; 2])> + '_, UnitMapError> {
        let units = self.map.experts.get(expert).ok_or(UnitMapError::Index)?;
        let first = self.first_unit[expert];
        Ok(units.iter().enumerate().map(move |(i, &unit)| {
            let slice = |scale| {
                let (block, element) = if scale { (UNIT, size_of::<f32>()) } else { (1, 1) };
                let (source_offset, source_pitch, width, rows) = match projection {
                    Fp8Projection::Gate | Fp8Projection::Up => {
                        let pitch = HIDDEN / block * element;
                        (unit * (UNIT / block) * pitch, pitch, pitch, UNIT / block)
                    }
                    Fp8Projection::Down => {
                        let width = UNIT / block * element;
                        (unit * width, UNITS * width, width, HIDDEN / block)
                    }
                };
                Fp8MatrixSlice {
                    source_offset,
                    source_pitch,
                    destination_pitch: width,
                    width,
                    rows,
                    destination_bytes: width * rows,
                }
            };
            (first as usize + i, [slice(false), slice(true)])
        }))
    }
}

/// Exactly one backing per physical rank and independently retired expert set.
#[derive(Debug, Clone)]
pub struct ExpertArena {
    geometry: cuteafd_core::ExpertGeometry,
    pub layout: WeightArenaLayout,
    pub layers: Vec<LayerUnits>,
    location: Location,
    kind: MemoryKind,
    lifetime: Lifetime,
}

impl Qwen4MoeFp8 {
    /// Build the independently retired expert sets actually assigned to the physical rank.
    /// An empty target range is a valid zero-onboarding decision.
    pub fn expert_arenas(
        &self,
        home: ExpertHome,
        target: Range<usize>,
        mtp: bool,
    ) -> Result<Vec<ExpertArena>, ArenaError> {
        ExpertArena::assigned(&self.geometry, home, target, mtp)
    }

    /// Build the coordinator RTX expert sets for `rank` of `rtx_world` GPUs:
    /// target layers use `ExpertHome::Rtx { world: rtx_world, rank }`, while
    /// native layer-40 MTP stays Whole on rank 0 (`ExpertHome::Rtx { world: 1, rank: 0 }`)
    /// on both 1-RTX and 2-RTX and never appears on rank 1.
    pub fn coordinator_expert_arenas(
        &self,
        rtx_world: usize,
        rank: usize,
        target: Range<usize>,
        mtp: bool,
    ) -> Result<Vec<ExpertArena>, ArenaError> {
        ExpertArena::coordinator_assigned(&self.geometry, rtx_world, rank, target, mtp)
    }
}

impl ExpertArena {
    pub fn geometry(&self) -> cuteafd_core::ExpertGeometry { self.geometry }
    pub fn is_spark(&self) -> bool { matches!(self.location.device, Device::Spark(_)) }
    pub fn is_mtp(&self) -> bool { self.kind == MemoryKind::DrafterWeights }
    pub fn lifetime(&self) -> Lifetime { self.lifetime }
    pub fn location(&self) -> Location { self.location }
    pub fn layer_ids(&self) -> Vec<usize> { self.layers.iter().map(|layer| layer.map().layer).collect() }
    pub fn unit_map_fingerprints(&self) -> Vec<String> {
        self.layers.iter().map(|layer| layer.map().fingerprint()).collect()
    }

    /// The independently retired coordinator sets for RTX `rank` of `rtx_world`:
    /// target prefix uses `world = rtx_world`; native MTP is always Whole on rank 0
    /// (`world = 1, rank = 0`, `qwen4moe:fp8.mtp.rtx.tp1.rank0`, `u4`, 1024 units)
    /// and never exists on rank 1.
    pub fn coordinator_assigned(
        geometry: &Qwen4Config,
        rtx_world: usize,
        rank: usize,
        target: Range<usize>,
        mtp: bool,
    ) -> Result<Vec<Self>, ArenaError> {
        let target_home = ExpertHome::Rtx { world: rtx_world, rank };
        target_home.rank()?;
        if target.start > target.end || target.end > geometry.layers {
            return Err(ArenaError::Range(target));
        }
        let mut arenas = Vec::new();
        if !target.is_empty() {
            arenas.push(Self::build(geometry, target_home, ExpertSet::Target(target))?);
        }
        if mtp && rank == 0 {
            arenas.push(Self::build(geometry, ExpertHome::Rtx { world: 1, rank: 0 }, ExpertSet::Mtp)?);
        }
        Ok(arenas)
    }

    /// The independently retired sets of one physical rank, from the model geometry alone.
    pub fn assigned(
        geometry: &Qwen4Config,
        home: ExpertHome,
        target: Range<usize>,
        mtp: bool,
    ) -> Result<Vec<Self>, ArenaError> {
        home.rank()?;
        if target.start > target.end || target.end > geometry.layers {
            return Err(ArenaError::Range(target));
        }
        let mut arenas = Vec::new();
        if !target.is_empty() {
            arenas.push(Self::build(geometry, home, ExpertSet::Target(target))?);
        }
        if mtp {
            arenas.push(Self::build(geometry, home, ExpertSet::Mtp)?);
        }
        Ok(arenas)
    }

    fn build(geometry: &Qwen4Config, home: ExpertHome, set: ExpertSet) -> Result<Self, ArenaError> {
        let dim = |value: usize| u32::try_from(value).map_err(|_| ArenaError::Geometry);
        let routed = cuteafd_core::ExpertGeometry {
            hidden: dim(geometry.hidden)?,
            experts: dim(geometry.experts)?,
            topk: dim(geometry.topk)?,
            intermediate: dim(geometry.moe_intermediate)?,
            layers: dim(geometry.layers)?,
            activation: GEOMETRY.activation,
        };
        if geometry.architecture != Qwen4Architecture::Moe || routed != GEOMETRY || geometry.mtp_layers != 1 {
            return Err(ArenaError::Geometry);
        }
        let (world, rank) = home.rank()?;
        let (selection, scope, kind, lifetime) = match set {
            ExpertSet::Target(layers) => (layers, "target", MemoryKind::Experts, Lifetime::RESIDENT),
            ExpertSet::Mtp => (
                geometry.layers..geometry.layers + geometry.mtp_layers,
                "mtp",
                MemoryKind::DrafterWeights,
                Lifetime { first: Phase::DraftLoad, last: Phase::Growth },
            ),
        };
        let (device, location) = match home {
            ExpertHome::Rtx { .. } => ("rtx", Location::coordinator(rank as u8)),
            ExpertHome::Spark { .. } => {
                ("spark", Location { device: Device::Spark(rank as u8), domain: Domain::Managed })
            }
        };
        let mut regions = Vec::new();
        let mut layers = Vec::new();
        for layer in selection {
            let units = LayerUnits::new(home, layer)?;
            let count = units.map.resident_units();
            regions.push((format!("{layer}.first_unit"), geometry.experts * size_of::<i16>()));
            for projection in ["gate", "up", "down"] {
                regions.push((format!("{layer}.{projection}"), count * UNIT * geometry.hidden));
                regions.push((format!("{layer}.{projection}_scale"), count * (geometry.hidden / UNIT) * size_of::<f32>()));
            }
            layers.push(units);
        }
        let layout = WeightArenaLayout::new(format!("{PACKAGE}.{scope}.{device}.tp{world}.rank{rank}"), regions)
            .map_err(ArenaError::Packing)?;
        Ok(Self { geometry: routed, layout, layers, location, kind, lifetime })
    }

    /// Extend the caller's prepared recipe before solve_prepared using the same backing
    /// consumed by the loader. Choice activation lets the shared solver own onboarding.
    pub fn add_to_contract(&self, contract: &mut Contract, activation: Activation) -> Result<(), Refusal> {
        let maximum = contract.maximum_pages;
        let mut components = match self.location.device {
            Device::Coordinator(_) => {
                weight_arena_components(&self.layout, self.location, self.lifetime, maximum, self.kind)?
            }
            Device::Spark(_) => {
                let bytes = self.layout.bytes() as u64;
                let owner = Allocation::buffer(
                    self.layout.id(),
                    self.location,
                    bytes,
                    self.lifetime,
                    self.kind.category(),
                    "weight arena",
                );
                vec![Component::allocation(owner, ByteCurve::fixed(bytes, maximum), false, maximum)]
            }
            Device::Host => return Err(Refusal::InvalidFact("expert arena requires RTX or Spark".into())),
        };
        for component in &mut components {
            component.activation = activation.clone();
        }
        contract.components.extend(components);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::planner::{
        solve_prepared, Baseline, Budget, Context, Operation, PhaseOrder, Pin, Recipe, Request,
    };
    use sha2::{Digest, Sha256};
    use std::fmt::Write;

    fn geometry() -> anyhow::Result<Qwen4Config> {
        Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)
    }

    #[test]
    fn arena_validates_the_wire_and_native_shape_before_packing() -> anyhow::Result<()> {
        let mut cfg = geometry()?;
        let home = ExpertHome::Rtx { world: 1, rank: 0 };
        assert_eq!(ExpertArena::assigned(&cfg, home, 0..1, false)?[0].geometry(), GEOMETRY);
        cfg.topk += 1;
        assert!(matches!(ExpertArena::assigned(&cfg, home, 0..1, false), Err(ArenaError::Geometry)));
        cfg.topk = GEOMETRY.topk as usize;
        cfg.hidden = usize::MAX;
        assert!(matches!(ExpertArena::assigned(&cfg, home, 0..1, false), Err(ArenaError::Geometry)));
        Ok(())
    }

    #[test]
    fn package_offsets_and_native_source_map_match_all_1476_rank_layers() -> anyhow::Result<()> {
        let mut proof = String::new();
        for world in 1..=8 {
            let mut totals = vec![0; world];
            for layer in 0..41 {
                let mut owners = [[None; UNITS]; EXPERTS];
                for (rank, total) in totals.iter_mut().enumerate() {
                    let layer_map = LayerUnits::new(ExpertHome::Spark { world, rank }, layer)?;
                    let mut compact = 0;
                    for (expert, units) in layer_map.map.experts.iter().enumerate() {
                        assert_eq!(layer_map.first_unit[expert], if units.is_empty() { -1 } else { compact as i16 });
                        if !units.is_empty() {
                            assert_eq!(layer_map.program, format!("qwen4moe_w8a8_h2048_i512_u{}", units.len()));
                        }
                        for &unit in units {
                            assert!(owners[expert][unit].replace(rank).is_none());
                        }
                        compact += units.len();
                    }
                    *total += compact;
                    writeln!(proof, "rank {world} {layer} {rank} {compact} {}", layer_map.map.fingerprint())?;
                }
                assert!(owners.iter().flatten().all(Option::is_some));
            }
            writeln!(proof, "total {world} {totals:?}")?;
            assert!(crate::plan::experts::spark_serving_recipe(PACKAGE, 512, world).is_err());
        }
        // Independent pre-RFC production RankUnits census, item #267, 2026-12-04.
        assert_eq!(
            format!("{:x}", Sha256::digest(proof)),
            "bd159347b87ce92c919fb0d068f55e8eb012b23943c09f300bacd67a49bdbafd"
        );
        assert!(LayerUnits::new(ExpertHome::Spark { world: 9, rank: 0 }, 0).is_err());
        assert!(LayerUnits::new(ExpertHome::Rtx { world: 3, rank: 0 }, 0).is_err());
        Ok(())
    }

    #[test]
    fn spark_slices_seal_each_rank_map_at_the_present_expert_width() -> anyhow::Result<()> {
        for world in 1..=8 {
            for rank in 0..world {
                let layer = LayerUnits::new(ExpertHome::Spark { world, rank }, 0)?;
                let slice = layer.spark_slice()?;
                let units: u32 = layer.program.rsplit_once("_u").unwrap().1.parse()?;
                assert_eq!((slice.layer, slice.first, slice.width, slice.stored_width), (0, 0, units * 128, units * 128));
                assert_eq!(slice.unit_map.as_deref(), Some(layer.map.fingerprint().as_str()));
                if world == 1 { assert_eq!(slice.width, 512); }
                if world >= 4 { assert_eq!(slice.width, 128); }
            }
        }
        let other = LayerUnits::new(ExpertHome::Spark { world: 5, rank: 0 }, 1)?.spark_slice()?;
        assert_ne!(other.unit_map, LayerUnits::new(ExpertHome::Spark { world: 5, rank: 0 }, 0)?.spark_slice()?.unit_map);
        Ok(())
    }

    #[test]
    fn source_windows_pack_native_planes_with_rank_local_stride() -> anyhow::Result<()> {
        let cfg = geometry()?;
        for world in 1..=8 {
            let mut expert_bytes = 0;
            for rank in 0..world {
                let arena = ExpertArena::build(&cfg, ExpertHome::Spark { world, rank }, ExpertSet::Mtp)?;
                let map = &arena.layers[0];
                assert_eq!(map.map.layer, 40);
                assert_eq!(arena.layout.view("40.first_unit").unwrap().bytes(), 512);
                assert!(arena.layout.views().values().all(|view| view.offset() % WeightArenaLayout::ALIGNMENT == 0));
                assert!(arena.layout.padding_bytes() < 7 * WeightArenaLayout::ALIGNMENT);
                let mut source_bytes = 0;
                for projection in Fp8Projection::ALL {
                    let name = match projection {
                        Fp8Projection::Gate => "gate",
                        Fp8Projection::Up => "up",
                        Fp8Projection::Down => "down",
                    };
                    let weight = arena.layout.view(&format!("40.{name}")).unwrap();
                    let scale = arena.layout.view(&format!("40.{name}_scale")).unwrap();
                    let mut slots = 0;
                    for (expert, units) in map.map.experts.iter().enumerate() {
                        for (&unit, (slot, [w, s])) in units.iter().zip(map.projection_units(expert, projection)?) {
                            assert_eq!(slot, slots);
                            assert_eq!(w.destination_bytes, 128 * 2048);
                            assert_eq!(s.destination_bytes, 16 * 4);
                            if projection == Fp8Projection::Down {
                                assert_eq!(
                                    (w.source_offset, w.source_pitch, w.width, w.rows),
                                    (128 * unit, 512, 128, 2048)
                                );
                                assert_eq!((s.source_offset, s.source_pitch, s.width, s.rows), (4 * unit, 16, 4, 16));
                            } else {
                                assert_eq!(
                                    (w.source_offset, w.source_pitch, w.width, w.rows),
                                    (128 * 2048 * unit, 2048, 2048, 128)
                                );
                                assert_eq!((s.source_offset, s.source_pitch, s.width, s.rows), (64 * unit, 64, 64, 1));
                            }
                            slots += 1;
                        }
                    }
                    assert_eq!((weight.bytes(), scale.bytes()), (slots * 128 * 2048, slots * 16 * 4));
                    source_bytes += weight.bytes() + scale.bytes();
                }
                assert_eq!(arena.layout.bytes(), source_bytes + 512 + arena.layout.padding_bytes());
                expert_bytes += source_bytes;
            }
            assert_eq!(expert_bytes, 805_502_976);
        }
        Ok(())
    }

    #[test]
    fn zero_and_balanced_rtx_ownership_select_independent_backings() -> anyhow::Result<()> {
        let cfg = geometry()?;
        for world in [1, 2] {
            let mut total = 0;
            for rank in 0..world {
                let home = ExpertHome::Rtx { world, rank };
                assert!(ExpertArena::assigned(&cfg, home, 0..0, false)?.is_empty());
                let mtp_only = ExpertArena::assigned(&cfg, home, 0..0, true)?;
                assert_eq!(mtp_only.len(), 1);
                assert_eq!(mtp_only[0].kind, MemoryKind::DrafterWeights);
                let all = ExpertArena::assigned(&cfg, home, 0..40, true)?;
                assert_eq!(all.len(), 2);
                assert_eq!(all[1].layout, mtp_only[0].layout);
                assert_eq!(all[0].location, Location::coordinator(rank as u8));
                assert_eq!(all[0].kind, MemoryKind::Experts);
                total += all[0].layout.payload_bytes() - 40 * 512;
            }
            assert_eq!(total, 32_220_119_040);
        }
        Ok(())
    }

    #[test]
    fn shared_solver_admits_both_backings_at_exact_spark_budget() -> anyhow::Result<()> {
        let cfg = geometry()?;
        let home = ExpertHome::Spark { world: 5, rank: 0 };
        let target = ExpertArena::build(&cfg, home, ExpertSet::Target(1..3))?;
        let mtp = ExpertArena::build(&cfg, home, ExpertSet::Mtp)?;
        struct Experts<'a>(&'a ExpertArena, &'a ExpertArena);
        impl Recipe for Experts<'_> {
            fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
                let mut contract = Contract {
                    phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                    spark_reply_formats: None,
                    resident_weight_limit: None,
                    page_rows: 64,
                    pool_page_multiple: 1,
                    maximum_pages: 1,
                    gpus: 1,
                    variables: vec![
                        crate::placement::planner::Variable::Prefill(vec![crate::placement::planner::PrefillShape {
                            rows: 64,
                            waves: 1,
                        }]),
                        crate::placement::planner::Variable::Lanes(vec![1]),
                    ],
                    requires: vec![],
                    components: vec![],
                };
                for arena in [self.0, self.1] {
                    arena.add_to_contract(&mut contract, Activation::always())?;
                }
                Ok(contract)
            }
        }
        let request = Request {
            context: Context::pinned(64),
            pool: Pin::Exact(64),
            onboard: Pin::Auto,
            prefill: Pin::Auto,
            operation: Operation::Serving,
            resident_weight_limit: None,
            spark_reply_formats: Default::default(),
        };
        let pool = crate::placement::prepare_pool(crate::plan::testing::pool_facts(
            &[1 << 30],
            request.context,
            Some(64),
            64,
            &[64],
        ))?;
        let budget = |id: &str, location, bytes| Budget {
            id: id.into(),
            locations: vec![location],
            physical_bytes: bytes,
            logical_bytes: bytes,
            headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "fixed budget".into(), assumed: false },
        };
        let available = (target.layout.bytes() + mtp.layout.bytes()) as u64;
        let solve = |limit| {
            solve_prepared(
                request.clone(),
                vec![budget("rtx", Location::coordinator(0), 1 << 30), budget("spark", target.location, limit)],
                &Experts(&target, &mtp),
                &pool,
            )
        };
        let admitted = solve(available)?;
        assert_eq!(admitted.facts.allocations.len(), 2);
        assert_eq!(admitted.facts.allocations.iter().map(|a| a.bytes).sum::<u64>(), available);
        assert!(solve(available - 1).is_err());
        Ok(())
    }
}
