//! RTX Ling FP8 routed experts across the 63/64 activation boundary (one-RTX
//! whole TP1 layers or two-RTX TP2 halves): every owned layer resident in one
//! packed arena, one package per class bank (once0 below the boundary, post10
//! from it) selected per absolute layer through the rank's bank table, one
//! scratch sized for the larger package and one BF16 output. Every launch is
//! the explicit 64-row FP8 brick (`LingFixed64::FP8_CAPACITY`) with the live
//! rows as its argument, so the arithmetic never depends on the batch; callers
//! split wider batches.
use super::native::RankCompletion;
use super::{resident_index, ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard};
use crate::shared::experts::{fp8::{self, Fp8Layer}, ling_banks::{self, Fp8Bank, LingBankStore}};
use crate::shared::memory::{device::{Allocation, Device, DeviceOwner, Event}, receipts::Inventory,
    weight_arena::DeviceWeightArena, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_geometry::LingFixed64;
use cuteafd_ffi::fp8_moe::{fp8_slot_scratch_bytes, Fp8MoeInfo, Fp8MoeMetadata, Fp8MoeModule, FP8_MOE_POINTERS};
use cuteafd_loader_ling3::{families::ling3::routed::{LingBankKey, LingRoutedFormat, LingRoutedRole}, plan::experts::ling::LingRankBanks};
use cuteafd_loader_placement::{formats::fp8_experts::Fp8ExpertTensors, formats::fp8_experts::Slicing, serving_capacity::fp8moe_tp2_workspace, serving_capacity::WeightArenaLayout};
use std::ffi::c_void;

/// The one physical FP8 brick every Ling launch selects.
pub const ROWS: usize = LingFixed64::FP8_CAPACITY;

#[derive(Debug, thiserror::Error)]
pub enum LingWholeError {
    #[error("Ling FP8 whole owner launches 1..={ROWS} rows, not {0}; split independent rows before dispatch")]
    Rows(usize),
    #[error("Ling FP8 whole owner reads BF16 rows")]
    Input,
    #[error("Ling RTX FP8 owner holds TP{world} rank {rank} layers; layer {layer} is bound to {detail}")]
    Binding { layer: usize, world: usize, rank: usize, detail: String },
    #[error("Ling FP8 bank {bank} serves no owned layer or a layer names a missing bank")]
    UnusedBank { bank: usize },
    #[error("Ling FP8 package lacks the explicit {ROWS}-row BF16-input brick: {0}")]
    Brick(String),
}

/// Static owner plan; no CUDA allocation.
#[derive(Debug, Clone)]
pub struct LingWholePlan {
    pub layers: Vec<usize>,
    /// Bank index of each resident layer.
    pub banks: Vec<usize>,
    pub arena: WeightArenaLayout,
    pub scratch_bytes: usize,
    pub output_bytes: usize,
    pub workspace_bytes: usize,
    pub weight_read_bytes: usize,
}

/// Owned layers and the bank each selects for RTX TP`world` rank `rank` (`world` 1 or 2).
pub fn bindings_for(banks: &LingRankBanks, world: usize, rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    ensure!(matches!(world, 1 | 2) && rank < world,
        "Ling RTX FP8 owner requires TP1 or TP2 and rank < world, got TP{world} rank {rank}");
    let mut layers = Vec::new();
    let mut selected = Vec::new();
    for (layer, binding) in banks.layers() {
        let (slice, key) = (binding.slice, binding.key);
        let width = slice.class.expert_geometry().intermediate as usize / world;
        let first = rank * width;
        ensure!(slice.layer == layer && (slice.world, slice.rank, slice.first, slice.width)
                == (world, rank, first, width)
            && (key.role(), key.format(), key.world(), key.width(), key.class())
                == (LingRoutedRole::Rtx, LingRoutedFormat::Fp8, world, slice.width, slice.class)
            && banks.required().get(binding.bank_index) == Some(&key),
            LingWholeError::Binding { layer, world, rank, detail: format!("{binding:?}") });
        layers.push(layer);
        selected.push(binding.bank_index);
    }
    ensure!(!layers.is_empty(), "Ling RTX FP8 owner has no routed layers");
    Ok((layers, selected))
}

/// Owned layers and the bank each selects for a one-RTX whole TP1 owner.
pub fn bindings(banks: &LingRankBanks) -> Result<(Vec<usize>, Vec<usize>)> {
    bindings_for(banks, 1, 0)
}

/// Check every bank's package against its layers and the explicit brick for TP`world` rank `rank`,
/// and size the shared owners: one arena for all layers, the larger package scratch once, one BF16 output.
#[allow(clippy::too_many_arguments)]
pub fn plan_for(device: i32, tensors: &Fp8ExpertTensors, layers: &[usize], banks: &[usize],
    packages: &[(&Fp8MoeInfo, Vec<(usize, usize)>)], world: usize, rank: usize, slicing: Slicing) -> Result<LingWholePlan> {
    ensure!(matches!(world, 1 | 2) && rank < world, "Ling RTX FP8 owner requires TP1 or TP2");
    ensure!(!layers.is_empty() && layers.windows(2).all(|pair| pair[0] < pair[1]) && banks.len() == layers.len(),
        "Ling RTX layers must be sorted, unique and each bound to one bank");
    if let Some(bank) = (0..packages.len()).find(|bank| !banks.contains(bank))
        .or_else(|| banks.iter().copied().find(|&bank| bank >= packages.len())) {
        anyhow::bail!(LingWholeError::UnusedBank { bank });
    }
    let mut scratch = 0;
    for (bank, (info, layout)) in packages.iter().enumerate() {
        let members = layers.iter().zip(banks).filter(|&(_, &b)| b == bank).map(|(&layer, _)| layer)
            .collect::<Vec<_>>();
        ensure!(!info.wire_input && !info.nvfp4_input && info.validate_launch_capacity(ROWS, 1).is_ok(),
            LingWholeError::Brick(format!("{info:?}")));
        fp8::validate_checkpoint_contract(info, tensors, &members, world, rank, slicing)
            .with_context(|| format!("Ling FP8 bank {bank}"))?;
        scratch = scratch.max(fp8_slot_scratch_bytes(layout.iter().copied(), ROWS)?);
    }
    let hidden = packages.first().context("Ling RTX FP8 owner has no packages")?.0.hidden;
    let (scratch_bytes, output_bytes, workspace_bytes) = fp8moe_tp2_workspace(scratch, hidden, ROWS)?;
    let arena = crate::shared::experts::weight_layout::layout(device, "fp8",
        cuteafd_loader_placement::serving_capacity::fp8_expert_regions(tensors, layers, world, rank, slicing)?)?;
    let weight_read_bytes = layers.iter().map(|&layer| tensors.for_layer_metadata(layer)?
        .weight_read_bytes_with(world, rank, slicing)).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0);
    Ok(LingWholePlan { layers: layers.to_vec(), banks: banks.to_vec(), arena, scratch_bytes, output_bytes,
        workspace_bytes, weight_read_bytes })
}

/// One-RTX whole TP1 wrapper around [`plan_for`].
pub fn plan(device: i32, tensors: &Fp8ExpertTensors, layers: &[usize], banks: &[usize],
    packages: &[(&Fp8MoeInfo, Vec<(usize, usize)>)], slicing: Slicing) -> Result<LingWholePlan> {
    plan_for(device, tensors, layers, banks, packages, 1, 0, slicing)
}

/// The owner's native code, mounted before the startup memory sample so that the sample holds
/// it, and the layers it runs.
pub struct LingWholeCode<'a> {
    world: usize,
    rank: usize,
    directory: Option<std::path::PathBuf>,
    keys: Vec<LingBankKey>,
    layers: Vec<usize>,
    banks: Vec<usize>,
    metadata: Vec<Fp8MoeMetadata>,
    modules: DeviceOwner<'a, Vec<Fp8MoeModule>>,
}

impl<'a> LingWholeCode<'a> {
    /// Load one-RTX whole TP1 banks from the authenticated role kit.
    ///
    /// # Safety
    /// As [`Fp8Bank::open`]: the kit is bound to trusted release provenance.
    pub unsafe fn load(device: Device<'a>, store: &LingBankStore, banks: &LingRankBanks) -> Result<Self> {
        // SAFETY: forwarded trusted-kit contract.
        unsafe { Self::load_rank(device, store, banks, 1, 0) }
    }

    /// Load TP`world` rank `rank` (`world` 1 or 2) RTX FP8 class banks from the authenticated kit.
    ///
    /// # Safety
    /// As [`Fp8Bank::open`]: the kit is bound to trusted release provenance.
    pub unsafe fn load_rank(device: Device<'a>, store: &LingBankStore, banks: &LingRankBanks,
        world: usize, rank: usize) -> Result<Self> {
        let (layers, selected) = bindings_for(banks, world, rank)?;
        let kit = banks.required().iter().map(|&key| store.fp8(key)).collect::<Result<Vec<_>>>()?;
        // SAFETY: forwarded trusted-kit contract; opening creates no CUDA state.
        let packages = kit.iter().map(|bank| unsafe { Fp8Bank::open(bank) }).collect::<Result<Vec<_>>>()?;
        ling_banks::verify_fp8_banks(banks.required(),
            &packages.iter().map(|package| &package.metadata().info).collect::<Vec<_>>(), LingRoutedRole::Rtx)?;
        let directory = kit.first().map(|bank| bank.directory().to_path_buf());
        Self::mount_rank(device, world, rank, directory, banks.required().to_vec(), layers, selected, packages)
    }

    /// Narrow preloaded bank modules to the exact `banks` resolved by placement,
    /// failing closed if any required bank was not loaded during pre-weight inventory.
    pub fn rebind(self, banks: &LingRankBanks) -> Result<Self> {
        let (layers, selected) = bindings_for(banks, self.world, self.rank)?;
        let Self { world, rank, directory, keys, metadata, modules, .. } = self;
        let device = modules.device;
        let mut available: Vec<Option<(LingBankKey, Fp8MoeMetadata, Fp8MoeModule)>> = keys
            .into_iter()
            .zip(metadata)
            .zip(modules.into_inner())
            .map(|((k, m), module)| Some((k, m, module)))
            .collect();
        let mut kept_keys = Vec::with_capacity(banks.required().len());
        let mut kept_meta = Vec::with_capacity(banks.required().len());
        let mut kept_mods = Vec::with_capacity(banks.required().len());
        for &need in banks.required() {
            let entry = available
                .iter_mut()
                .find(|slot| slot.as_ref().is_some_and(|(k, _, _)| *k == need))
                .and_then(Option::take)
                .with_context(|| format!("Ling RTX FP8 bank {need:?} was not preloaded before weight inventory"))?;
            kept_keys.push(entry.0);
            kept_meta.push(entry.1);
            kept_mods.push(entry.2);
        }
        device.run(|| {
            drop(available);
            Ok(())
        })?;
        let modules = device.own(|| Ok(kept_mods))?;
        Ok(Self { world, rank, directory, keys: kept_keys, layers, banks: selected, metadata: kept_meta, modules })
    }

    #[cfg(test)]
    fn mount(device: Device<'a>, layers: Vec<usize>, banks: Vec<usize>, packages: Vec<Fp8Bank>) -> Result<Self> {
        Self::mount_rank(device, 1, 0, None, Vec::new(), layers, banks, packages)
    }

    #[allow(clippy::too_many_arguments)]
    fn mount_rank(device: Device<'a>, world: usize, rank: usize, directory: Option<std::path::PathBuf>,
        keys: Vec<LingBankKey>, layers: Vec<usize>, banks: Vec<usize>, packages: Vec<Fp8Bank>) -> Result<Self> {
        let metadata = packages.iter().map(|package| package.metadata().clone()).collect();
        let modules = device.own(|| packages.into_iter().map(|package| {
            // SAFETY: trusted bank code on this current device; the owner drains before drop.
            unsafe { package.module() }
        }).collect::<Result<Vec<_>>>())?;
        Ok(Self { world, rank, directory, keys, layers, banks, metadata, modules })
    }
}

/// Exclusive to one serialized stream. Completion drains before any module,
/// weight view, scratch or output retires.
pub struct LingWhole<'a> {
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    world: usize,
    rank: usize,
    layers: Vec<usize>,
    banks: Vec<usize>,
    workspace_bytes: usize,
    weight_read_bytes: usize,
    modules: DeviceOwner<'a, Vec<Fp8MoeModule>>,
    weights: DeviceOwner<'a, Vec<Fp8Layer<'a>>>,
    scratch: Allocation<'a>,
    output: Allocation<'a>,
}

impl<'a> LingWhole<'a> {
    /// Check every owned layer against its package, then mount the weights and workspace.
    pub fn load(code: LingWholeCode<'a>, tensors: &Fp8ExpertTensors, budget: usize) -> Result<Self> {
        let tensors = tensors.for_coordinator();
        let slicing = match &code.directory {
            Some(dir) if code.world > 1 => fp8::exact_layout(dir, &tensors, code.world, code.rank).1,
            _ => Slicing::Padded,
        };
        Self::bind(code, &tensors, slicing, budget)
    }

    fn bind(code: LingWholeCode<'a>, tensors: &Fp8ExpertTensors, slicing: Slicing, budget: usize) -> Result<Self> {
        let LingWholeCode { world, rank, directory: _, keys: _, layers, banks, metadata, modules } = code;
        let device = modules.device;
        let infos = metadata.iter().map(|package| (&package.info, package.scratch_layout().collect())).collect::<Vec<_>>();
        let plan = plan_for(device.id, tensors, &layers, &banks, &infos, world, rank, slicing)?;
        crate::shared::experts::weight_layout::admit(&plan.arena, 0, plan.workspace_bytes, budget)?;
        let completion = RankCompletion::new(Event::new(device)?);
        let weights = device.own(|| {
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("experts/weights");
            let arena = DeviceWeightArena::new(device, plan.arena.clone(),
                cuteafd_core::memory_layout::ArenaTag::experts("experts/rtx-onboard"))?;
            crate::shared::experts::load_in_rank_order(&plan.layers, rank, |_, layer| {
                Fp8Layer::load_into(device.library, &tensors.for_layer(layer)?, layer, world, rank, slicing, &arena)
            })
        })?;
        ensure!(weights.iter().map(Fp8Layer::resident_bytes).sum::<usize>() == plan.arena.payload_bytes(),
            "Ling RTX FP8 resident weights disagree with the admitted arena");
        let scratch = Allocation::new(device, plan.scratch_bytes, Tag::workspace("experts/workspace/native_scratch"))?;
        let output = Allocation::new(device, plan.output_bytes, Tag::workspace("experts/whole-output"))?;
        Ok(Self { completion, device, world, rank, layers: plan.layers, banks: plan.banks, workspace_bytes: plan.workspace_bytes,
            weight_read_bytes: plan.weight_read_bytes, modules, weights, scratch, output })
    }

    /// The bank index `layer` selects.
    #[cfg(test)]
    pub fn bank(&self, layer: usize) -> Result<usize> {
        Ok(self.banks[resident_index(&self.layers, layer)?])
    }

    /// Refusals checked before anything is enqueued.
    fn admit(&self, layer: usize, rows: usize, input: ExpertInput) -> Result<()> {
        ensure!((1..=ROWS).contains(&rows), LingWholeError::Rows(rows));
        ensure!(matches!(input, ExpertInput::Bf16(_)), LingWholeError::Input);
        resident_index(&self.layers, layer).map(|_| ())
    }

    /// # Safety
    /// The trait's enqueue contract.
    unsafe fn run(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void) -> Result<()> {
        ensure!((1..=ROWS).contains(&rows), LingWholeError::Rows(rows));
        let ExpertInput::Bf16(input) = input else { anyhow::bail!(LingWholeError::Input) };
        let index = resident_index(&self.layers, layer)?;
        let module = &self.modules[self.banks[index]];
        let [w1, s1, w3, s3, w2, s2] = self.weights[index].pointers();
        let pointers: [*mut c_void; FP8_MOE_POINTERS] =
            [input, routes.ids, routes.weights, w1, s1, w3, s3, w2, s2, self.output.buffer.ptr, self.scratch.buffer.ptr];
        self.device.run(|| {
            // SAFETY: scratch holds the selected package's 64-row brick; the caller
            // retains input/routes and serializes output reuse through completion.
            unsafe { module.launch_capacity(&pointers, ROWS, rows, stream) }
        })
    }
}

impl RtxExpertLayer for LingWhole<'_> {
    fn allocation_receipts(&self, inventory: &mut Inventory<'_>, name: &str) -> Result<()> {
        for layer in self.weights.iter() {
            layer.allocation_receipts(inventory, &format!("{name}.weight.{}", layer.layer))?;
        }
        self.scratch.inventory(inventory, &format!("{name}.scratch"))?;
        self.output.inventory(inventory, &format!("{name}.output"))
    }
    fn shard(&self) -> RtxShard {
        if self.world == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: self.rank as u8 } }
    }
    fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
    fn uses_fp8_input(&self) -> bool { false }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.device.id }
    fn workspace_bytes(&self) -> usize { self.workspace_bytes }
    fn decode_chunk_rows(&self) -> usize { ROWS }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    /// Every class package installs the same brick grouping; a difference is refused.
    fn group_rows(&self, rows: usize) -> Result<usize> {
        let groups = self.modules.iter().map(|module| Ok(module.weight_read_group_for_capacity(ROWS, rows)?.0))
            .collect::<Result<Vec<_>>>()?;
        ensure!(groups.windows(2).all(|pair| pair[0] == pair[1]), "Ling FP8 class banks group routes differently");
        groups.first().copied().context("Ling whole owner has no packages")
    }
    fn weight_read_bytes(&self) -> Result<usize> { Ok(self.weight_read_bytes) }

    fn prime_rows(&self) -> usize { ROWS }
    /// Initialize each class package once at its brick, on one of its own layers.
    unsafe fn prime(&mut self, input: ExpertInput, routes: Routes, stream: *mut c_void) -> Result<()> {
        for bank in 0..self.modules.len() {
            let layer = self.layers[self.banks.iter().position(|&b| b == bank).context("unused Ling FP8 bank")?];
            // SAFETY: caller initializes ROWS input/routes on a stream without peer waits.
            unsafe { self.enqueue(layer, ROWS, input, routes, stream, &mut || {})?; }
            self.device.run(|| {
                // SAFETY: startup stream is retained and has no pending peer waits.
                unsafe { self.device.library.cuda_stream_synchronize(stream) }
            })?;
        }
        Ok(())
    }

    unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        // A refused launch enqueues nothing: abort, but record no completion.
        if let Err(error) = self.admit(layer, rows, input) {
            abort();
            return Err(error);
        }
        // SAFETY: forwards the trait's retained rank-local operand contract.
        let result = unsafe { self.run(layer, rows, input, routes, stream) };
        self.completion.finish(result, stream, abort)
    }
}

#[cfg(test)]
mod hw_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::ling_banks::tests::all_layers;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_ling3::families::ling3::routed::LingRoutedClass;

    #[test]
    fn ling_rank_table_selects_once0_through_63_and_post10_from_64() -> Result<()> {
        let banks = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1);
        let (layers, selected) = bindings(&banks)?;
        assert_eq!(layers, (4..=71).collect::<Vec<_>>());
        let class = |layer: usize| banks.required()[selected[layers.binary_search(&layer).unwrap()]].class();
        for layer in [4, 62, 63] { assert_eq!(class(layer), LingRoutedClass::Once0, "{layer}"); }
        for layer in [64, 65, 71] { assert_eq!(class(layer), LingRoutedClass::Post10, "{layer}"); }
        assert!(layers.binary_search(&72).is_err(), "MTP has its own owner");
        // A TP2 half (width 640) is never a whole-layer bank, but binds cleanly via bindings_for(2, rank).
        let tp2_r0 = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 2);
        let error = bindings(&tp2_r0).unwrap_err();
        assert!(matches!(error.downcast_ref(), Some(LingWholeError::Binding { .. })), "{error:#}");
        let (tp2_layers, tp2_selected) = bindings_for(&tp2_r0, 2, 0)?;
        assert_eq!(tp2_layers, layers);
        assert_eq!(tp2_selected, selected);
        // Rank mismatch on TP2 fails closed.
        assert!(bindings_for(&tp2_r0, 2, 1).is_err());
        // Neither another role nor another format binds here.
        assert!(bindings(&all_layers(LingRoutedRole::Spark, LingRoutedFormat::Fp8, 1)).is_err());
        assert!(bindings(&all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Exl3K45Mul1, 1)).is_err());
        Ok(())
    }

    /// Two fake class packages over one mixed fixture checkpoint: layer 1 FP8,
    /// layer 2 BF16, each package serving exactly its own layer.
    struct Packages { owner: Fixture, library: cuteafd_ffi::NativeLibrary, _second: (Fixture, cuteafd_ffi::NativeLibrary),
        directories: Vec<std::path::PathBuf>, metadata: Vec<Fp8MoeMetadata> }

    fn packages() -> Result<Packages> {
        let words = |format: u32, scratch_capacities: [u32; 2]| [7 | format << 8 | 1 << 16 | 1 << 24, 128, 1024, 64,
            2, 1024, 1, 1, 0, 2, scratch_capacities[0], scratch_capacities[1], 0, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0];
        let owner = Fixture::build_for_tests()?;
        let library = owner.load()?;
        owner.immediate_copies(&library)?;
        owner.strict_device_free(&library, true)?;
        let second = Fixture::build_for_tests()?;
        let second_library = second.load()?;
        let mut directories = Vec::new();
        for (fixture, handle, format, scratch) in [(&owner, &library, 1, [256u64, 4096]),
            (&second, &second_library, 5, [512, 8192])] {
            std::fs::hard_link(fixture.module_path(), fixture.directory().join("libcuteafd_fp8moe.so"))?;
            fixture.configure_fp8(handle, &words(format, [1, ROWS as u32]), &[scratch[0], scratch[1], 0, 0, 0, 0, 0, 0])?;
            directories.push(fixture.directory().to_path_buf());
        }
        // SAFETY: the fixture DSOs implement the static package ABI.
        let metadata = directories.iter().map(|directory| Ok(unsafe { Fp8Bank::directory(directory) }?.metadata().clone()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Packages { owner, library, _second: (second, second_library), directories, metadata })
    }

    impl Packages {
        /// Fresh bank images (each bind consumes them).
        fn banks(&self) -> Result<Vec<Fp8Bank>> {
            // SAFETY: the fixture DSOs implement the static package ABI.
            self.directories.iter().map(|directory| unsafe { Fp8Bank::directory(directory) }).collect()
        }
    }

    #[test]
    fn dual_package_owner_charges_one_arena_one_scratch_one_output_and_refuses_wide_launches() -> Result<()> {
        let fixture = packages()?;
        let root = tempfile::tempdir()?;
        let catalog = crate::shared::memory::push_fp8::tests::fixture(root.path(),
            cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Fp8Block128, false)?;
        let tensors = catalog.fp8().unwrap().for_coordinator();
        let device = Device { library: &fixture.library, id: 1 };
        let slicing = Slicing::Padded;
        let before = fixture.owner.events()?.matches('D').count();
        // Each package serves only its own layer format; swapped banks allocate nothing.
        for banks in [vec![1, 0], vec![0, 0]] {
            let code = LingWholeCode::mount(device, vec![1, 2], banks, fixture.banks()?)?;
            assert!(LingWhole::bind(code, &tensors, slicing, 1 << 30).is_err());
        }
        assert_eq!(fixture.owner.events()?.matches('D').count(), before);
        let layouts = fixture.metadata.iter().map(|m| m.scratch_layout().collect::<Vec<_>>()).collect::<Vec<_>>();
        let infos = || fixture.metadata.iter().map(|m| m.info.clone()).collect::<Vec<_>>();
        // A package without the explicit 64-row brick, a wire-input package, a bank with no layer.
        let (mut ladder, mut wire) = (infos(), infos());
        ladder[1].capacities = vec![1, 128];
        wire[0].wire_input = true;
        for (infos, banks, unused) in [(&ladder, [0, 1], false), (&wire, [0, 1], false), (&infos(), [0, 0], true)] {
            let packages = infos.iter().zip(&layouts).map(|(info, layout)| (info, layout.clone())).collect::<Vec<_>>();
            let error = plan(1, &tensors, &[1, 2], &banks, &packages, slicing).unwrap_err();
            assert_eq!(matches!(error.downcast_ref(), Some(LingWholeError::UnusedBank { .. })), unused, "{error:#}");
        }
        let code = LingWholeCode::mount(device, vec![1, 2], vec![0, 1], fixture.banks()?)?;
        let mut whole = LingWhole::bind(code, &tensors, slicing, 1 << 30)?;
        assert_eq!(fixture.owner.events()?.matches('D').count() - before, 3, "arena, scratch and output once each");
        assert_eq!((whole.bank(1)?, whole.bank(2)?), (0, 1));
        assert!(whole.bank(0).is_err());
        assert_eq!(whole.decode_chunk_rows(), ROWS);
        assert_eq!(whole.scratch.buffer.bytes, 8192, "larger package scratch, counted once");
        assert_eq!(whole.output.buffer.bytes, ROWS * 128 * 2);
        assert_eq!(whole.workspace_bytes(), 8192 + ROWS * 128 * 2);
        let plan = plan(1, &tensors, &[1, 2], &[0, 1], &fixture.metadata.iter()
            .map(|m| (&m.info, m.scratch_layout().collect())).collect::<Vec<_>>(), slicing)?;
        let mut inventory = Inventory::new(cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[1])?,
            "fixture", cuteafd_loader_placement::placement::planner::Lifetime::TARGET,
            cuteafd_core::memory_layout::Category::Experts, "Ling whole fixture");
        whole.allocation_receipts(&mut inventory, "ling")?;
        crate::shared::experts::weight_layout::assert_receipts(&inventory.receipts, &[plan.arena])?;
        for name in ["ling.scratch", "ling.output"] {
            assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.id.ends_with(name)).count(), 1, "{name}");
        }
        // Refused before any enqueue: rows outside the brick, FP8 wire rows, a gap layer.
        let null = std::ptr::null_mut();
        let routes = Routes { ids: null, weights: null };
        let after = fixture.owner.events()?;
        for (layer, rows, input) in [(1, ROWS + 1, ExpertInput::Bf16(null)), (2, 0, ExpertInput::Bf16(null)),
            (1, 1, ExpertInput::Fp8K32(null))] {
            // SAFETY: every case is refused before a launch reads any operand.
            let error = unsafe { whole.enqueue(layer, rows, input, routes, null, &mut || {}) }.unwrap_err();
            assert!(error.downcast_ref::<LingWholeError>().is_some(), "{error:#}");
        }
        assert_eq!(fixture.owner.events()?, after, "refusals enqueue nothing");
        drop(whole);
        assert_eq!(fixture.owner.device_free_mismatch(&fixture.library)?.0, 0);
        Ok(())
    }

    #[test]
    fn rebind_narrows_preloaded_banks_and_rejects_unloaded_bank() -> Result<()> {
        let fixture = packages()?;
        let device = Device { library: &fixture.library, id: 1 };
        let full = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1);
        let cfg = crate::shared::experts::ling_banks::tests::official();
        let routed = cfg.routed_layers();
        let prefix = cuteafd_loader_ling3::plan::experts::ling::ling_bank_recipe(
            &cfg,
            LingRoutedFormat::Fp8,
            cuteafd_loader_ling3::plan::experts::ling::LingHome { world: 1, layers: &routed[..12] },
            cuteafd_loader_ling3::plan::experts::ling::LingHome { world: 4, layers: &routed[12..] },
        )?;
        let prefix_banks = &prefix.ranks(LingRoutedRole::Rtx)[0];
        // Preloading both classes [once0, post10] and rebinding to a 12-layer prefix drops post10 cleanly.
        let code = LingWholeCode::mount_rank(
            device, 1, 0, None, full.required().to_vec(), (4..=71).collect(),
            (4..=71).map(|l| usize::from(l >= 64)).collect(), fixture.banks()?,
        )?;
        let narrowed = code.rebind(prefix_banks)?;
        assert_eq!(narrowed.keys, prefix_banks.required());
        assert_eq!(narrowed.layers, routed[..12]);
        assert_eq!(narrowed.modules.len(), 1);
        // Rebinding a narrowed [once0]-only preload back to [once0, post10] fails closed.
        assert!(narrowed.rebind(&full).is_err());
        Ok(())
    }
}
