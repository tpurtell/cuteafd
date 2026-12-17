//! RTX Ling EXL3 K4 MUL1 routed experts across the 63/64 activation boundary
//! (one-RTX whole TP1 layers w1280 or two-RTX TP2 halves w640): every owned
//! layer resident in one packed arena, one fixed m80 BF16-input decode export
//! per class bank (`once0-v1` below layer 64, `post10-v1` from layer 64)
//! selected per absolute layer through the rank's bank table, one shared EXL3
//! workspace and one BF16 output.
use super::native::RankCompletion;
use super::{resident_index, ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard};
use crate::shared::experts::{
    exl3::{
        execution::{Exl3Epilogue, Exl3Execution, Exl3InputFormat, Exl3Modules, Exl3Workspace},
        worker::Exl3Worker,
        Exl3Weights,
    },
    layer::ExpertLayer,
    ling_banks::{self, LingBankStore},
};
use crate::shared::memory::{
    device::{Allocation, Device, DeviceOwner, Event},
    receipts::Inventory,
    weight_arena::DeviceWeightArena,
    Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_geometry::LingFixed64;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_ling3::{
    families::ling3::routed::{LingBankKey, LingRoutedFormat, LingRoutedRole},
    plan::experts::ling::LingRankBanks,
};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{ffi::c_void, rc::Rc};

/// The one physical EXL3 brick every Ling RTX launch selects.
pub const ROWS: usize = LingFixed64::EXL3_CAPACITY;

#[derive(Debug, thiserror::Error)]
pub enum LingExl3Error {
    #[error("Ling EXL3 RTX owner launches 1..={ROWS} rows, not {0}; split independent rows before dispatch")]
    Rows(usize),
    #[error("Ling EXL3 RTX owner reads BF16 rows")]
    Input,
    #[error("Ling RTX EXL3 owner holds TP{world} rank {rank} layers; layer {layer} is bound to {detail}")]
    Binding { layer: usize, world: usize, rank: usize, detail: String },
    #[error("Ling EXL3 bank {bank} serves no owned layer or a layer names a missing bank")]
    UnusedBank { bank: usize },
}

/// Owned layers and the bank each selects for RTX TP`world` rank `rank` (`world` 1 or 2).
pub fn bindings_for(banks: &LingRankBanks, world: usize, rank: usize) -> Result<(Vec<usize>, Vec<usize>)> {
    ensure!(
        matches!(world, 1 | 2) && rank < world,
        "Ling RTX EXL3 owner requires TP1 or TP2 and rank < world, got TP{world} rank {rank}"
    );
    let mut layers = Vec::new();
    let mut selected = Vec::new();
    for (layer, binding) in banks.layers() {
        let (slice, key) = (binding.slice, binding.key);
        let width = slice.class.expert_geometry().intermediate as usize / world;
        let first = rank * width;
        ensure!(
            slice.layer == layer
                && (slice.world, slice.rank, slice.first, slice.width) == (world, rank, first, width)
                && (key.role(), key.format(), key.world(), key.width(), key.class())
                    == (LingRoutedRole::Rtx, LingRoutedFormat::Exl3K45Mul1, world, slice.width, slice.class)
                && banks.required().get(binding.bank_index) == Some(&key),
            LingExl3Error::Binding { layer, world, rank, detail: format!("{binding:?}") }
        );
        layers.push(layer);
        selected.push(binding.bank_index);
    }
    ensure!(!layers.is_empty(), "Ling RTX EXL3 owner has no routed layers");
    Ok((layers, selected))
}

/// Group resident layer indices (`0..layers.len()`) by bank index and verify every required bank is used.
pub fn bank_members(bank_count: usize, selected: &[usize]) -> Result<Vec<Vec<usize>>> {
    let mut groups = vec![Vec::new(); bank_count];
    for (index, &bank) in selected.iter().enumerate() {
        let group = groups.get_mut(bank).ok_or(LingExl3Error::UnusedBank { bank })?;
        group.push(index);
    }
    if let Some(bank) = groups.iter().position(Vec::is_empty) {
        anyhow::bail!(LingExl3Error::UnusedBank { bank });
    }
    Ok(groups)
}

/// The EXL3 RTX owner's native code, mounted inside pre-weight inventory so its
/// CUDA module footprint is measured before placement resolves the final layer set.
pub struct LingExl3Code<'a> {
    world: usize,
    rank: usize,
    keys: Vec<LingBankKey>,
    layers: Vec<usize>,
    banks: Vec<usize>,
    manifests: Vec<serde_json::Value>,
    modules: DeviceOwner<'a, Vec<Exl3Modules<'a>>>,
}

impl<'a> LingExl3Code<'a> {
    /// Load TP`world` rank `rank` (`world` 1 or 2) RTX EXL3 K4 MUL1 class banks
    /// from the authenticated role kit, checked against the bank table and geometry
    /// before any weight or workspace allocation.
    ///
    /// # Safety
    /// As [`Exl3Modules::load_sealed`]: the kit is bound to trusted release provenance.
    pub unsafe fn load_rank(
        device: Device<'a>,
        store: &LingBankStore,
        banks: &LingRankBanks,
        world: usize,
        rank: usize,
    ) -> Result<Self> {
        let (layers, selected) = bindings_for(banks, world, rank)?;
        let exports = banks.required().iter().map(|&key| store.exl3(key)).collect::<Result<Vec<_>>>()?;
        let geometry = cuteafd_core::expert_geometry();
        for export in &exports {
            let bank = export.geometry();
            ensure!(
                (bank.hidden, bank.experts, bank.topk) == (geometry.hidden, geometry.experts, geometry.topk),
                "Ling RTX EXL3 bank {:?} geometry {bank:?} differs from process expert geometry {geometry:?}",
                export.key()
            );
        }
        let manifests = exports.iter().map(|export| ling_banks::exl3_manifest(export)).collect::<Result<Vec<_>>>()?;
        let bound = manifests
            .iter()
            .map(|manifest| ling_banks::exl3_bank_key_for_role(manifest, LingRoutedRole::Rtx, world, ROWS))
            .collect::<Result<Vec<_>>>()?;
        banks.verify_bound(&bound)?;
        let modules = device.own(|| {
            exports
                .iter()
                .map(|export| {
                    // SAFETY: authenticated kit bank on the current device; owner drains before drop.
                    unsafe { Exl3Modules::load_sealed(device.library, *export, Exl3InputFormat::Bf16) }
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Self {
            world,
            rank,
            keys: banks.required().to_vec(),
            layers,
            banks: selected,
            manifests,
            modules,
        })
    }

    /// Narrow preloaded bank modules to the exact `banks` resolved by placement,
    /// failing closed if any required bank was not loaded during pre-weight inventory.
    pub fn rebind(self, banks: &LingRankBanks) -> Result<Self> {
        let (layers, selected) = bindings_for(banks, self.world, self.rank)?;
        let Self { world, rank, keys, manifests, modules, .. } = self;
        let device = modules.device;
        let mut available: Vec<Option<(LingBankKey, serde_json::Value, Exl3Modules<'a>)>> = keys
            .into_iter()
            .zip(manifests)
            .zip(modules.into_inner())
            .map(|((k, m), module)| Some((k, m, module)))
            .collect();
        let mut kept_keys = Vec::with_capacity(banks.required().len());
        let mut kept_manifests = Vec::with_capacity(banks.required().len());
        let mut kept_mods = Vec::with_capacity(banks.required().len());
        for &need in banks.required() {
            let entry = available
                .iter_mut()
                .find(|slot| slot.as_ref().is_some_and(|(k, _, _)| *k == need))
                .and_then(Option::take)
                .with_context(|| format!("Ling RTX EXL3 bank {need:?} was not preloaded before weight inventory"))?;
            kept_keys.push(entry.0);
            kept_manifests.push(entry.1);
            kept_mods.push(entry.2);
        }
        device.run(|| {
            drop(available);
            Ok(())
        })?;
        let modules = device.own(|| Ok(kept_mods))?;
        Ok(Self {
            world,
            rank,
            keys: kept_keys,
            layers,
            banks: selected,
            manifests: kept_manifests,
            modules,
        })
    }
}

/// Exclusive to one serialized stream. Completion drains before any execution,
/// shared workspace, weight arena or output retires.
pub struct LingExl3<'a> {
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    world: usize,
    rank: usize,
    layers: Vec<usize>,
    /// Per resident layer index: `(bank_index, local_member_index_within_bank)`.
    route: Vec<(usize, usize)>,
    hidden: usize,
    topk: usize,
    workspace_bytes: usize,
    weight_read_bytes: usize,
    executions: DeviceOwner<'a, Vec<Exl3Execution<'a>>>,
    weights: DeviceOwner<'a, Rc<Vec<Exl3Weights<'a>>>>,
    output: Allocation<'a>,
}

impl<'a> LingExl3<'a> {
    /// Mount weights, shared workspace and output for preloaded [`LingExl3Code`].
    pub fn load(code: LingExl3Code<'a>, catalog: &OfficialV41Catalog, budget: usize) -> Result<Self> {
        let LingExl3Code { world, rank, keys: _, layers, banks: selected, manifests, modules } = code;
        let device = modules.device;
        let groups = bank_members(manifests.len(), &selected)?;
        let geometry = cuteafd_core::expert_geometry();
        let shared_manifest = Exl3Worker::bank_workspace(&manifests)?;
        let hidden = geometry.hidden as usize;
        let topk = geometry.topk as usize;
        let scratch_bytes = Exl3Workspace::plan_banks(
            std::slice::from_ref(&shared_manifest),
            &manifests,
            Exl3InputFormat::Bf16,
            Exl3Epilogue::Sum,
        )?;
        let output_bytes = ROWS.checked_mul(hidden * 2).context("Ling EXL3 output size overflow")?;
        let workspace_bytes = scratch_bytes.checked_add(output_bytes).context("Ling EXL3 workspace size overflow")?;

        let selections: Vec<ExpertLayer> = layers
            .iter()
            .map(|&layer| ExpertLayer::BackboneExl3Tp { layer, rank, world })
            .collect();
        let arena_layout = crate::shared::experts::weight_layout::layout(
            device.id,
            "exl3",
            crate::shared::experts::exl3::regions(catalog, selections.iter().copied())?,
        )?;
        let staging = selections
            .iter()
            .map(|&selection| Exl3Weights::plan(catalog, selection))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .map(|plan| plan.device_staging_bytes)
            .max()
            .unwrap_or(0);
        crate::shared::experts::weight_layout::admit(&arena_layout, staging, workspace_bytes, budget)?;

        let completion = RankCompletion::new(Event::new(device)?);
        let mut remaining = budget.saturating_sub(workspace_bytes);
        let weights = device.own(|| {
            let _memory_scope = cuteafd_ffi::memory_ledger::scope("experts/weights");
            let arena = DeviceWeightArena::new(
                device,
                arena_layout.clone(),
                cuteafd_core::memory_layout::ArenaTag::experts("experts/rtx-onboard"),
            )?;
            let mut loaded = Vec::with_capacity(selections.len());
            for selection in &selections {
                let weight = Exl3Weights::load_into(device.library, catalog, *selection, remaining, &arena)?;
                remaining = remaining.saturating_sub(weight.resident_bytes());
                loaded.push(weight);
            }
            Ok(Rc::new(loaded))
        })?;
        let weight_read_bytes = weights
            .iter()
            .map(|weight| weight.resident_bytes() / geometry.experts as usize)
            .max()
            .unwrap_or(0);
        let executions = device.own(|| {
            let workspace = Exl3Workspace::with_manifests(
                device.library,
                std::slice::from_ref(&shared_manifest),
                Exl3InputFormat::Bf16,
                Exl3Epilogue::Sum,
            )?;
            let mut bound_execs = Vec::with_capacity(groups.len());
            for (module, members) in modules.into_inner().into_iter().zip(groups.iter()) {
                // SAFETY: this owner serializes every bank execution sharing `workspace`.
                let execution = unsafe {
                    Exl3Execution::with_bank(
                        device.library,
                        Rc::clone(&*weights),
                        members.clone(),
                        Rc::new(module),
                        workspace.clone(),
                    )?
                };
                ensure!(
                    execution.capacity() == ROWS && execution.output_element_bytes() == 2,
                    "Ling RTX EXL3 bank is not the fixed m{ROWS} BF16-output decode export"
                );
                bound_execs.push(execution);
            }
            Ok(bound_execs)
        })?;
        let output = Allocation::new(device, output_bytes, Tag::workspace("experts/exl3-rtx-output"))?;
        let mut route = vec![(0usize, 0usize); layers.len()];
        for (bank_index, members) in groups.iter().enumerate() {
            for (local_index, &resident_idx) in members.iter().enumerate() {
                route[resident_idx] = (bank_index, local_index);
            }
        }
        Ok(Self {
            completion,
            device,
            world,
            rank,
            layers,
            route,
            hidden,
            topk,
            workspace_bytes,
            weight_read_bytes,
            executions,
            weights,
            output,
        })
    }

    fn admit(&self, layer: usize, rows: usize, input: ExpertInput) -> Result<usize> {
        ensure!((1..=ROWS).contains(&rows), LingExl3Error::Rows(rows));
        ensure!(matches!(input, ExpertInput::Bf16(_)), LingExl3Error::Input);
        resident_index(&self.layers, layer)
    }

    /// # Safety
    /// The trait's enqueue contract.
    unsafe fn run(
        &mut self,
        index: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        stream: *mut c_void,
    ) -> Result<()> {
        let ExpertInput::Bf16(input_ptr) = input else { anyhow::bail!(LingExl3Error::Input) };
        let (bank_index, local_layer) = self.route[index];
        let inputs = [
            CuteafdDeviceBuffer { ptr: input_ptr, bytes: rows * self.hidden * 2, device_id: self.device.id, flags: 0 },
            CuteafdDeviceBuffer { ptr: routes.ids, bytes: rows * self.topk * 4, device_id: self.device.id, flags: 0 },
            CuteafdDeviceBuffer { ptr: routes.weights, bytes: rows * self.topk * 4, device_id: self.device.id, flags: 0 },
        ];
        let output = self.output.buffer;
        let execution = &mut self.executions[bank_index];
        self.device.run(|| {
            // SAFETY: caller retains input/routes and serializes output reuse through completion.
            unsafe { execution.launch_layer_into(local_layer, inputs, rows, stream, output)?; }
            Ok(())
        })
    }
}

impl RtxExpertLayer for LingExl3<'_> {
    fn allocation_receipts(&self, inventory: &mut Inventory<'_>, name: &str) -> Result<()> {
        for (index, weight) in self.weights.iter().enumerate() {
            weight.allocation_receipts(inventory, &format!("{name}.weight.{}", self.layers[index]))?;
        }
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
    fn group_rows(&self, _rows: usize) -> Result<usize> { Ok(1) }
    fn weight_read_bytes(&self) -> Result<usize> { Ok(self.weight_read_bytes) }

    unsafe fn prime(&mut self, input: ExpertInput, routes: Routes, stream: *mut c_void) -> Result<()> {
        for bank in 0..self.executions.len() {
            let index = self.route.iter().position(|&(b, _)| b == bank).context("unused Ling EXL3 bank")?;
            let layer = self.layers[index];
            // SAFETY: caller initializes ROWS input/routes on a stream without peer waits.
            unsafe { self.enqueue(layer, ROWS, input, routes, stream, &mut || {})?; }
            self.device.run(|| {
                // SAFETY: startup stream is retained and has no pending peer waits.
                unsafe { self.device.library.cuda_stream_synchronize(stream) }
            })?;
        }
        Ok(())
    }

    unsafe fn enqueue(
        &mut self,
        layer: usize,
        rows: usize,
        input: ExpertInput,
        routes: Routes,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<()> {
        let index = match self.admit(layer, rows, input) {
            Ok(index) => index,
            Err(error) => {
                abort();
                return Err(error);
            }
        };
        // SAFETY: forwards the trait's retained rank-local operand contract.
        let result = unsafe { self.run(index, rows, input, routes, stream) };
        self.completion.finish(result, stream, abort)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::ling_banks::tests::{all_layers, official};
    use cuteafd_loader_ling3::{
        families::ling3::routed::LingRoutedClass,
        plan::experts::ling::{ling_bank_recipe, LingHome},
    };

    #[test]
    fn ling_exl3_rtx_bindings_cover_tp1_and_tp2_and_refuse_mismatches() -> Result<()> {
        for world in [1usize, 2] {
            let cfg = official();
            let routed = cfg.routed_layers();
            let prefix = &routed[..12];
            let suffix = &routed[12..];
            let recipe = ling_bank_recipe(
                &cfg,
                LingRoutedFormat::Exl3K45Mul1,
                LingHome { world, layers: prefix },
                LingHome { world: 4, layers: suffix },
            )?;
            for rank in 0..world {
                let banks = &recipe.ranks(LingRoutedRole::Rtx)[rank];
                let (layers, selected) = bindings_for(banks, world, rank)?;
                assert_eq!(layers, prefix);
                let groups = bank_members(banks.required().len(), &selected)?;
                assert_eq!(groups, vec![(0..prefix.len()).collect::<Vec<_>>()]);
                assert_eq!(banks.required()[0].class(), LingRoutedClass::Once0);
                assert_eq!(banks.required()[0].width(), 1280 / world);
                // Wrong rank or world fails closed.
                assert!(bindings_for(banks, world, 1 - rank).is_err());
                assert!(bindings_for(banks, 3 - world, 0).is_err());
            }
        }
        // Full 68-layer onboarding covers both once0 (4..64) and post10 (64..72).
        for world in [1usize, 2] {
            let banks = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Exl3K45Mul1, world);
            let (layers, selected) = bindings_for(&banks, world, 0)?;
            assert_eq!(layers, (4..=71).collect::<Vec<_>>());
            let groups = bank_members(banks.required().len(), &selected)?;
            assert_eq!(groups.len(), 2);
            assert_eq!(groups[0].len(), 60);
            assert_eq!(groups[1].len(), 8);
        }
        // Neither Spark role nor FP8 format binds here.
        assert!(bindings_for(&all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 1), 1, 0).is_err());
        assert!(bindings_for(&all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1), 1, 0).is_err());
        assert!(bank_members(2, &[0, 0]).is_err());
        Ok(())
    }

    #[test]
    fn ling_exl3_rtx_manifest_key_validates_role_width_and_class() -> Result<()> {
        for (world, width) in [(1usize, 1280usize), (2, 640)] {
            for (activation, limit, expected_class) in [
                ("silu", None, LingRoutedClass::Once0),
                ("silu_post_clamp", Some(10.0), LingRoutedClass::Post10),
            ] {
                let mut manifest = serde_json::json!({
                    "hidden": 4096,
                    "intermediate": width,
                    "experts": 512,
                    "top_k": 8,
                    "capacity": ROWS,
                    "decode_capacity": true,
                    "input_format": "bf16",
                    "output_dtype": "bf16",
                    "activation": activation,
                });
                if let Some(l) = limit {
                    manifest["swiglu_limit"] = serde_json::json!(l);
                }
                let key = ling_banks::exl3_bank_key_for_role(&manifest, LingRoutedRole::Rtx, world, ROWS)?;
                assert_eq!((key.role(), key.format(), key.world(), key.width(), key.class()),
                    (LingRoutedRole::Rtx, LingRoutedFormat::Exl3K45Mul1, world, width, expected_class));
            }
        }
        Ok(())
    }

    #[test]
    fn sm120_m80_manifest_workspace_matches_rtx_exl3_workspace_formula() -> Result<()> {
        let cfg = official();
        for width in [1280usize, 640] {
            let routes = ROWS * 8;
            let slots = ROWS.next_power_of_two() * 8 + 512 * 7;
            let blocks = slots.div_ceil(8);
            let sm120_scratch = (188 * 4 * 8 * 256) * 2 * 4;
            let manifest = serde_json::json!({
                "capacity": ROWS,
                "hidden": 4096,
                "intermediate": width,
                "trellis_lut": {"bytes": 4096},
                "buffers": {
                    "rotation_gate": {"bytes": routes * 4096 * 2, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "rotation_up": {"bytes": routes * 4096 * 2, "allocation": "rotation_up", "dtype": "torch.float16", "zero_on_create": false},
                    "fc1": {"bytes": routes * 2 * width * 2, "allocation": "fc1", "dtype": "torch.float16", "zero_on_create": false},
                    "activated": {"bytes": routes * width * 2, "allocation": "activated", "dtype": "torch.float16", "zero_on_create": false},
                    "fc2": {"bytes": routes * 4096 * 2, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "output": {"bytes": ROWS * 4096 * 2, "allocation": "output", "dtype": "torch.bfloat16", "zero_on_create": false},
                    "packed_route_indices": {"bytes": slots * 4, "allocation": "packed_route_indices", "dtype": "torch.int32", "zero_on_create": false},
                    "block_expert_ids": {"bytes": blocks * 4, "allocation": "block_expert_ids", "dtype": "torch.int32", "zero_on_create": false},
                    "packed_route_count": {"bytes": 4, "allocation": "packed_route_count", "dtype": "torch.int32", "zero_on_create": false},
                    "expert_offsets": {"bytes": 513 * 4, "allocation": "expert_offsets", "dtype": "torch.int32", "zero_on_create": false},
                    "expert_counts": {"bytes": 512 * 4, "allocation": "expert_counts", "dtype": "torch.int32", "zero_on_create": false},
                    "fc1_scratch": {"bytes": sm120_scratch, "allocation": "fc1_scratch", "dtype": "torch.float32", "zero_on_create": false},
                    "fc2_scratch": {"bytes": sm120_scratch, "allocation": "fc2_scratch", "dtype": "torch.float32", "zero_on_create": false},
                    "workspace": {"bytes": (188 * 4 + 2) * 4, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true},
                }
            });
            for bank_count in [1usize, 2] {
                let manifests = vec![manifest.clone(); bank_count];
                let shared = Exl3Worker::bank_workspace(&manifests)?;
                let scratch = Exl3Workspace::plan_banks(
                    std::slice::from_ref(&shared),
                    &manifests,
                    Exl3InputFormat::Bf16,
                    Exl3Epilogue::Sum,
                )?;
                let total = (scratch + ROWS * 4096 * 2) as u64;
                let planned = cuteafd_loader_ling3::families::ling3::workspace::rtx_exl3_workspace(
                    &cfg, width as u64, bank_count,
                );
                assert_eq!(total, planned, "width={width} banks={bank_count}");
            }
        }
        Ok(())
    }
}
