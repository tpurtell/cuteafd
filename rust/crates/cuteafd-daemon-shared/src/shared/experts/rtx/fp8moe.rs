//! Geometry-generic FP8/MXFP4/NVFP4 RTX TP2, with BF16 input and rank partials.
use super::native::RankCompletion;
use super::{ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard};
use crate::shared::experts::fp8::{exact_layout, Fp8Weights, Fp8Layer};
use crate::shared::memory::device::{Allocation, Device, DeviceOwner, Event};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::fp8_moe::{Fp8MoeInfo, Fp8MoeMetadata, Fp8MoeWeights};
use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8ExpertTensors, formats::fp8_experts::Slicing};
use std::{ffi::c_void, path::{Path, PathBuf}};
use crate::shared::memory::Tag;

#[derive(Debug, Clone)]
pub struct Fp8MoeTp2Plan {
    pub directory: PathBuf,
    pub slicing: Slicing,
    pub resident_layer_bytes: usize,
    /// Uploads use host staging only; no temporary device allocation.
    pub staging_bytes: usize,
    pub scratch_bytes: usize,
    pub output_bytes: usize,
    pub workspace_bytes: usize,
}

fn validate_info(info: &Fp8MoeInfo, tensors: &Fp8ExpertTensors, layers: &[usize], rank: usize, slicing: Slicing,
    max_rows: usize) -> Result<()> {
    ensure!(rank < 2 && max_rows > 0, "invalid FP8 MoE TP2 rank/capacity");
    ensure!(!info.wire_input || info.weights == Fp8MoeWeights::Mxfp8,
        "FP8 MoE TP2 package requires BF16 or native MXFP8 input");
    super::super::fp8::validate_checkpoint_contract(info, tensors, layers, 2, rank, slicing)?;
    ensure!(info.capacity_for(max_rows).is_some(), "FP8 MoE TP2 package has no capacity for {max_rows} rows");
    Ok(())
}

fn validate_layers(layers: &[usize], shape: &cuteafd_loader_io::RoutedExpertShape, rank: usize) -> Result<()> {
    ensure!(rank < 2 && !layers.is_empty() && layers.windows(2).all(|ids| ids[0] < ids[1])
        && layers.iter().all(|&id| (shape.first_layer..shape.layers).contains(&id)),
        "invalid FP8 MoE TP2 rank {rank} or ordered backbone inventory {layers:?}");
    Ok(())
}

fn validate_installed(layers: &[usize], installed: impl Iterator<Item = usize>) -> Result<()> {
    ensure!(installed.eq(layers.iter().copied()),
        "FP8 MoE TP2 installed inventory differs from admitted {layers:?}");
    Ok(())
}

fn admit_rank(
    device_id: i32,
    tensors: &Fp8ExpertTensors,
    layers: &[usize],
    rank: usize,
    plan: &Fp8MoeTp2Plan,
    budget: usize,
    check_arena: bool,
) -> Result<usize> {
    let resident = plan.resident_layer_bytes.checked_mul(layers.len())
        .context("FP8 MoE TP2 resident size overflow")?;
    ensure!(
        resident.checked_add(plan.workspace_bytes).context("FP8 MoE TP2 allocation size overflow")? <= budget,
        "FP8 MoE TP2 rank {rank} needs {resident} resident + {} workspace bytes; budget {budget}",
        plan.workspace_bytes
    );
    if check_arena {
        let layout = crate::shared::experts::weight_layout::layout(
            device_id,
            "fp8",
            cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
                tensors,
                layers,
                2,
                rank,
                plan.slicing,
            )?,
        )?;
        crate::shared::experts::weight_layout::admit(&layout, 0, plan.workspace_bytes, budget)?;
    }
    Ok(resident)
}

fn admit_pair(
    device_ids: [i32; 2],
    tensors: &Fp8ExpertTensors,
    layers: &[usize],
    plans: &[Fp8MoeTp2Plan; 2],
    budgets: [usize; 2],
) -> Result<[usize; 2]> {
    Ok([
        admit_rank(device_ids[0], tensors, layers, 0, &plans[0], budgets[0], true)?,
        admit_rank(device_ids[1], tensors, layers, 1, &plans[1], budgets[1], true)?,
    ])
}

fn admit_pair_then_load_modules<M, F>(
    device_ids: [i32; 2],
    tensors: &Fp8ExpertTensors,
    layers: &[usize],
    plans: &[Fp8MoeTp2Plan; 2],
    budgets: [usize; 2],
    mut load_module: F,
) -> Result<([usize; 2], [Option<M>; 2])>
where
    F: FnMut(usize, &Fp8MoeTp2Plan) -> Result<Option<M>>,
{
    let residents = admit_pair(device_ids, tensors, layers, plans, budgets)?;
    let modules = [load_module(0, &plans[0])?, load_module(1, &plans[1])?];
    Ok((residents, modules))
}

use cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace as workspace;

/// One serialized rank stream shares the package scratch and BF16 output.
/// Graph owners must be destroyed before this owner, as with NativeTp2.
pub struct Fp8MoeTp2<'a> {
    completion: RankCompletion<Event<'a>>,
    device: Device<'a>,
    rank: u8,
    layers: Vec<usize>,
    max_rows: usize,
    workspace_bytes: usize,
    experts: DeviceOwner<'a, Fp8Weights<'a>>,
    scratch: Allocation<'a>,
    output: Allocation<'a>,
}

impl<'a> Fp8MoeTp2<'a> {
    pub fn packed_row_cap(&self, rows: usize) -> Result<usize> {
        self.experts.packed_row_cap(!self.experts.wire_input(), rows)
    }

    /// Static package ABI only: no CUDA initialization or device allocation.
    /// The directory is the padded tp2 layout; exact_layout selects its sibling.
    pub fn plan(tensors: &Fp8ExpertTensors, directory: &Path, layers: &[usize], rank: usize,
        max_rows: usize) -> Result<Fp8MoeTp2Plan> {
        validate_layers(layers, tensors.shape(), rank)?;
        let coordinator = tensors.for_coordinator().for_layer_metadata(layers[0])?;
        let tensors = &coordinator;
        let (directory, slicing) = exact_layout(directory, tensors, 2, rank);
        // SAFETY: the engine selects a trusted, generated package; the read
        // calls only its static geometry and scratch ABI, not CUDA creation.
        let metadata = unsafe { Fp8MoeMetadata::read(&directory) }?;
        validate_info(&metadata.info, tensors, layers, rank, slicing, max_rows)?;
        let resident_layer_bytes = Fp8Layer::bytes_for(tensors, 2, rank, slicing)?;
        let (scratch_bytes, output_bytes, workspace_bytes) =
            workspace(metadata.scratch_for(max_rows)?, tensors.shape().hidden, max_rows)?;
        Ok(Fp8MoeTp2Plan { directory, slicing, resident_layer_bytes, staging_bytes: 0,
            scratch_bytes, output_bytes, workspace_bytes })
    }

    pub fn load(device: Device<'a>, tensors: &Fp8ExpertTensors, directory: &Path,
        layers: Vec<usize>, rank: usize, max_rows: usize, budget: usize) -> Result<Self> {
        Self::bind_rank(device, tensors, directory, layers, rank, max_rows, budget, None, None)
    }

    /// Committed rank payloads use the same package, workspace and output admission as mount loading.
    pub fn pushed_pair(devices: [Device<'a>; 2], tensors: &Fp8ExpertTensors, directory: &Path,
        layers: Vec<usize>, max_rows: usize, budgets: [usize; 2], pushed: [Vec<Fp8Layer<'a>>; 2]) -> Result<[Self; 2]> {
        Self::pushed_pair_policy(devices,tensors,directory,layers,max_rows,budgets,pushed,None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pushed_pair_policy(devices:[Device<'a>;2],tensors:&Fp8ExpertTensors,directory:&Path,
        layers:Vec<usize>,max_rows:usize,budgets:[usize;2],pushed:[Vec<Fp8Layer<'a>>;2],
        policy:Option<&cuteafd_loader_plan::plan::fp8_prefill::Policy>) -> Result<[Self;2]> {
        ensure!(devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library),
            "invalid pushed FP8 MoE TP2 device pair");
        validate_layers(&layers, tensors.shape(), 0)?;
        for rank in 0..2 {
            let plan = Self::plan(tensors, directory, &layers, rank, max_rows)?;
            let required = plan.resident_layer_bytes.checked_mul(layers.len())
                .and_then(|bytes| bytes.checked_add(plan.workspace_bytes)).context("FP8 TP2 admission overflow")?;
            ensure!(required <= budgets[rank], "pushed FP8 TP2 rank {rank} exceeds admitted budget");
        }
        let [left, right] = pushed;
        Ok([Self::bind_rank(devices[0], tensors, directory, layers.clone(), 0, max_rows, budgets[0], Some(left), policy)?,
            Self::bind_rank(devices[1], tensors, directory, layers, 1, max_rows, budgets[1], Some(right), policy)?])
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_rank(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layers: Vec<usize>,
        rank: usize,
        max_rows: usize,
        budget: usize,
        pushed: Option<Vec<Fp8Layer<'a>>>,
        policy: Option<&cuteafd_loader_plan::plan::fp8_prefill::Policy>,
    ) -> Result<Self> {
        validate_layers(&layers, tensors.shape(), rank)?;
        let coordinator = tensors.for_coordinator().for_layer_metadata(layers[0])?;
        let plan = Self::plan(&coordinator, directory, &layers, rank, max_rows)?;
        let resident = admit_rank(device.id, &coordinator, &layers, rank, &plan, budget, pushed.is_none())?;
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/TP2 FP8 expert layer halves");
        let modules = policy
            .map(|policy| device.run(|| crate::shared::experts::fp8::Fp8Modules::load(&plan.directory, None, policy)))
            .transpose()?;
        Self::bind_admitted_rank(device, &coordinator, &plan, resident, layers, rank, max_rows, budget, pushed, modules)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_admitted_rank(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        plan: &Fp8MoeTp2Plan,
        resident: usize,
        layers: Vec<usize>,
        rank: usize,
        max_rows: usize,
        budget: usize,
        pushed: Option<Vec<Fp8Layer<'a>>>,
        modules: Option<crate::shared::experts::fp8::Fp8Modules>,
    ) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/TP2 FP8 expert layer halves");
        let completion = RankCompletion::new(Event::new(device)?);
        let experts = device.own(|| match pushed {
            Some(pushed) => Fp8Weights::from_pushed_with_modules(
                device.library, tensors, &plan.directory, &layers,
                2, rank, max_rows, budget - plan.output_bytes, pushed, modules,
            ),
            None => Fp8Weights::load_with_modules(
                device.library, tensors, &plan.directory, None, &layers,
                2, rank, max_rows, budget - plan.output_bytes, modules,
            ),
        })?;
        validate_installed(&layers, experts.layers.iter().map(|layer| layer.layer))?;
        ensure!(
            experts.resident_bytes() == resident && experts.slot_scratch_bytes(max_rows)? == plan.scratch_bytes,
            "FP8 MoE TP2 static allocation plan disagrees with runtime"
        );
        let scratch = {
            let _scope = cuteafd_ffi::memory_ledger::scope("experts/workspace/native_scratch");
            Allocation::new(device, plan.scratch_bytes, Tag::workspace("experts/fp8moe-scratch"))?
        };
        let output = Allocation::new(device, plan.output_bytes, Tag::workspace("experts/fp8moe-output"))?;
        Ok(Self {
            completion,
            device,
            rank: rank as u8,
            layers,
            max_rows,
            workspace_bytes: plan.workspace_bytes,
            experts,
            scratch,
            output,
        })
    }

    fn plan_pair(
        devices: [Device<'a>; 2],
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layers: &[usize],
        max_rows: usize,
    ) -> Result<(Fp8ExpertTensors, [Fp8MoeTp2Plan; 2])> {
        ensure!(
            devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library),
            "invalid FP8 MoE TP2 device pair"
        );
        validate_layers(layers, tensors.shape(), 0)?;
        let coordinator = tensors.for_coordinator().for_layer_metadata(layers[0])?;
        let plans = [
            Self::plan(&coordinator, directory, layers, 0, max_rows)?,
            Self::plan(&coordinator, directory, layers, 1, max_rows)?,
        ];
        Ok((coordinator, plans))
    }

    /// Both halves are admitted before either allocates; P4's shared pinned
    /// banks read each source projection once for both rank windows.
    pub fn load_pair(
        devices: [Device<'a>; 2],
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
    ) -> Result<[Self; 2]> {
        Self::load_pair_policy(devices, tensors, directory, layers, max_rows, budgets, None)
    }

    pub fn load_pair_policy(
        devices: [Device<'a>; 2],
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        policy: Option<&cuteafd_loader_plan::plan::fp8_prefill::Policy>,
    ) -> Result<[Self; 2]> {
        let started = std::time::Instant::now();
        let (coordinator, plans) = Self::plan_pair(devices, tensors, directory, &layers, max_rows)?;
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/TP2 FP8 expert layer halves");
        let (residents, modules) = admit_pair_then_load_modules(
            [devices[0].id, devices[1].id],
            &coordinator,
            &layers,
            &plans,
            budgets,
            |rank, plan| {
                policy
                    .map(|policy| {
                        devices[rank].run(|| {
                            crate::shared::experts::fp8::Fp8Modules::load(&plan.directory, None, policy)
                        })
                    })
                    .transpose()
            },
        )?;
        Self::bind_admitted_pair(devices, &coordinator, &plans, residents, layers, max_rows, budgets, modules, started)
    }

    pub fn load_pair_with_modules(
        devices: [Device<'a>; 2],
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        modules: [Option<crate::shared::experts::fp8::Fp8Modules>; 2],
    ) -> Result<[Self; 2]> {
        let started = std::time::Instant::now();
        let (coordinator, plans) = Self::plan_pair(devices, tensors, directory, &layers, max_rows)?;
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/TP2 FP8 expert layer halves");
        let residents = admit_pair([devices[0].id, devices[1].id], &coordinator, &layers, &plans, budgets)?;
        Self::bind_admitted_pair(devices, &coordinator, &plans, residents, layers, max_rows, budgets, modules, started)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_admitted_pair(
        devices: [Device<'a>; 2],
        tensors: &Fp8ExpertTensors,
        plans: &[Fp8MoeTp2Plan; 2],
        residents: [usize; 2],
        layers: Vec<usize>,
        max_rows: usize,
        budgets: [usize; 2],
        modules: [Option<crate::shared::experts::fp8::Fp8Modules>; 2],
        started: std::time::Instant,
    ) -> Result<[Self; 2]> {
        if std::env::var("CUTEAFD_TP2_SHARED_READ").as_deref() == Ok("0") {
            let [mod0, mod1] = modules;
            let ranks = [
                Self::bind_admitted_rank(
                    devices[0], tensors, &plans[0], residents[0], layers.clone(), 0, max_rows, budgets[0], None, mod0,
                )?,
                Self::bind_admitted_rank(
                    devices[1], tensors, &plans[1], residents[1], layers, 1, max_rows, budgets[1], None, mod1,
                )?,
            ];
            Self::log_pair_load(&ranks, started.elapsed().as_secs_f64());
            return Ok(ranks);
        }
        let completions = [
            RankCompletion::new(Event::new(devices[0])?),
            RankCompletion::new(Event::new(devices[1])?),
        ];
        let experts = Fp8Weights::load_pair_with_modules(
            devices,
            tensors,
            [&plans[0].directory, &plans[1].directory],
            plans.each_ref().map(|p| p.slicing),
            &layers,
            max_rows,
            [budgets[0] - plans[0].output_bytes, budgets[1] - plans[1].output_bytes],
            modules,
        )?;
        let make = |rank: usize, completion, experts: DeviceOwner<'a, Fp8Weights<'a>>| -> Result<Self> {
            validate_installed(&layers, experts.layers.iter().map(|layer| layer.layer))?;
            ensure!(
                experts.resident_bytes() == residents[rank]
                    && experts.slot_scratch_bytes(max_rows)? == plans[rank].scratch_bytes,
                "FP8 MoE TP2 static pair allocation plan disagrees with runtime"
            );
            let scratch = {
                let _scope = cuteafd_ffi::memory_ledger::scope("experts/workspace/native_scratch");
                Allocation::new(devices[rank], plans[rank].scratch_bytes, Tag::workspace("experts/fp8moe-scratch"))?
            };
            let output = Allocation::new(devices[rank], plans[rank].output_bytes, Tag::workspace("experts/fp8moe-output"))?;
            Ok(Self {
                completion,
                device: devices[rank],
                rank: rank as u8,
                layers: layers.clone(),
                max_rows,
                workspace_bytes: plans[rank].workspace_bytes,
                experts,
                scratch,
                output,
            })
        };
        let [left_completion, right_completion] = completions;
        let [left, right] = experts;
        let ranks = [make(0, left_completion, left)?, make(1, right_completion, right)?];
        Self::log_pair_load(&ranks, started.elapsed().as_secs_f64());
        Ok(ranks)
    }

    fn log_pair_load(ranks: &[Self; 2], elapsed_seconds: f64) {
        for rank in ranks {
            tracing::info!(rank = rank.rank, device = rank.device.id, layers = rank.layers.len(),
                resident_bytes = rank.resident_bytes(), workspace_bytes = rank.workspace_bytes,
                elapsed_seconds, "FP8 TP2 rank load complete");
        }
    }

    pub fn resident_bytes(&self) -> usize {
        self.experts.resident_bytes()
    }

    pub fn weight_read_bytes(&self) -> usize { self.experts.weight_read_bytes() }

    pub fn weight_read_group(&self, rows: usize)
        -> Result<(usize, cuteafd_transport::worker_selection::ExpertTrafficContract)> {
        self.experts.weight_read_group(rows, !self.experts.wire_input())
    }

    /// Force first-use CUDA loading of each serving capacity before any device
    /// peer-wait is queued. Uses the caller's already admitted startup buffers.
    ///
    /// # Safety
    /// As enqueue, but input/routes must contain max_rows valid rows and the
    /// stream must have no pending peer waits. Startup outputs are discarded.
    pub unsafe fn prime(&mut self, input: ExpertInput, routes: Routes, stream: *mut c_void) -> Result<()> {
        let top = self.experts.module.info().capacity_for(self.max_rows)
            .context("FP8 TP2 priming capacity disappeared")?;
        let capacities: Vec<_> = self.experts.module.info().capacities.iter().copied()
            .filter(|&capacity| capacity <= top).collect();
        for capacity in capacities {
            // SAFETY: caller supplies retained rows/routes for every startup bucket;
            // startup streams carry no peer waits, so a failed launch has nothing to abort.
            unsafe { self.enqueue(self.layers[0], capacity.min(self.max_rows), input, routes, stream, &mut || {})?; }
            self.device.run(|| {
                // SAFETY: this rank owns the startup stream, with no peer waits.
                unsafe { self.device.library.cuda_stream_synchronize(stream) }
            })?;
        }
        Ok(())
    }
}

impl RtxExpertLayer for Fp8MoeTp2<'_> {
    fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str) -> Result<()> {
        for weight in &self.experts.layers {
            weight.allocation_receipts(inventory, &format!("{name}.weight.{}", weight.layer))?;
        }
        inventory.device(&format!("{name}.scratch"), self.scratch.buffer)?;
        inventory.device(&format!("{name}.output"), self.output.buffer)
    }

    fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
    fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
    fn uses_fp8_input(&self) -> bool { self.experts.wire_input() }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.device.id }
    fn workspace_bytes(&self) -> usize { self.workspace_bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    fn group_rows(&self, rows: usize) -> Result<usize> { Ok(self.weight_read_group(rows)?.0) }
    fn weight_read_bytes(&self) -> Result<usize> { Ok(Fp8MoeTp2::weight_read_bytes(self)) }

    fn prime_rows(&self) -> usize { self.max_rows }
    unsafe fn prime(&mut self, input: ExpertInput, routes: Routes, stream: *mut c_void) -> Result<()> {
        // SAFETY: the trait's startup buffer/stream contract is the inherent method's.
        unsafe { Fp8MoeTp2::prime(self, input, routes, stream) }
    }

    unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        stream: *mut c_void, abort: &mut dyn FnMut()) -> Result<()> {
        let result = (|| {
            ensure!(self.layers.contains(&layer) && (1..=self.max_rows).contains(&rows),
                "FP8 MoE TP2 layer/row range exceeded");
            let input = match (self.experts.wire_input(), input) {
                (true, ExpertInput::Fp8K32(input)) | (false, ExpertInput::Bf16(input)) => input,
                _ => bail!("FP8 MoE TP2 input differs from admitted native package"),
            };
            let index = self.experts.index_of(layer)?;
            self.device.run(|| {
                // SAFETY: caller retains rank-local input, routes and stream through
                // completion, and serializes reuse of this owner's scratch/output.
                unsafe { self.experts.run_with(&self.experts.module, self.scratch.buffer, index, rows, input, routes.ids, routes.weights, self.output(), stream) }
            })
        })();
        self.completion.finish(result, stream, abort)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_fp8_push_ignores_unselected_bf16_expert_layer() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::t, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let mut weights = Vec::new();
        for layer in 0..2 {
            for expert in 0..8 {
                for (projection, n, k) in [("gate", 256, 4096), ("up", 256, 4096), ("down", 4096, 256)] {
                    let name = format!("model.layers.{layer}.mlp.experts.{expert}.{projection}_proj");
                    weights.extend(if layer == 0 { fp8(&name, n, k, None) }
                        else { vec![t(format!("{name}.weight"), "BF16", &[n, k])] });
                }
            }
        }
        write_snapshot(root.path(), &serde_json::json!({}), &weights, None);
        let tensors = Fp8ExpertTensors::read(root.path(), cuteafd_loader_io::RoutedExpertShape {
            layers: 2, first_layer: 0, experts: 8, topk: 8, hidden: 4096, intermediate: 256,
            draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluClamp10 })?;
        let info = Fp8MoeInfo { hidden: 4096, intermediate: 256, slice: 128, experts: 8, topk: 8,
            tp: 2, wire_input: false, nvfp4_input: false, swiglu_limit: 10.0, swiglu_alpha: 1.0, swiglu_beta: 0.0,
            activation: cuteafd_ffi::fp8_moe::Fp8MoeActivation::SiluBf16Product,
            projection: cuteafd_ffi::fp8_moe::Fp8MoeProjection::Bf16,
            capacities: vec![1, 16], scale_convention: cuteafd_ffi::fp8_moe::Fp8MoeScaleConvention::Multiplier, weights: Fp8MoeWeights::Fp8 };
        validate_info(&info, &tensors, &[0], 0, Slicing::Blocks(128), 16)?;
        let error = validate_info(&info, &tensors, &[1], 0, Slicing::Blocks(128), 16).unwrap_err();
        assert!(error.to_string().contains("layer 1") && error.to_string().contains("Bf16"), "{error:#}");
        let mut bf16 = info.clone();
        bf16.weights = Fp8MoeWeights::Bf16;
        validate_info(&bf16, &tensors, &[1], 0, Slicing::Blocks(128), 16)?;
        for selected in [vec![(0, Slicing::Blocks(128))], vec![(0, Slicing::Blocks(128)), (1, Slicing::Blocks(128))]] {
            crate::shared::memory::push_fp8::RankPlan::from_tensors(&tensors, &selected, 2, 0, usize::MAX)?;
        }
        Ok(())
    }

    #[test]
    fn native_push_refuses_unadmitted_single_expert_plane_padding() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let mut weights = Vec::new();
        for (projection, n, k) in [("gate", 256, 4096), ("up", 256, 4096), ("down", 4096, 256)] {
            weights.extend(fp8(&format!("model.layers.0.mlp.experts.0.{projection}_proj"), n, k, None));
        }
        write_snapshot(root.path(), &serde_json::json!({}), &weights, None);
        let tensors = Fp8ExpertTensors::read(root.path(), cuteafd_loader_io::RoutedExpertShape {
            layers: 1, first_layer: 0, experts: 1, topk: 1, hidden: 4096, intermediate: 256,
            draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped })?;
        assert_eq!(tensors.scale_region_bytes_with(cuteafd_loader_placement::formats::fp8_experts::Fp8Projection::Gate,
            2, 0, Slicing::Blocks(128))?, 128);
        let error = crate::shared::memory::push_fp8::RankPlan::from_tensors(&tensors,
            &[(0, Slicing::Blocks(128))], 2, 0, usize::MAX).err().expect("unaligned scale plane must be refused");
        assert!(error.to_string().contains("native push plane alignment exceeds mount admission"), "{error:#}");
        Ok(())
    }

    #[test]
    fn sparse_backbone_inventory_preserves_ids_and_rejects_gaps() -> Result<()> {
        let shape = cuteafd_loader_io::RoutedExpertShape { layers: 18, first_layer: 3,
            experts: 1, topk: 1, hidden: 256, intermediate: 256, draft_stages: 1, draft_experts: 1,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        let layers = [3, 13, 15];
        for rank in 0..2 {
            validate_layers(&layers, &shape, rank)?;
            for invalid in [&[][..], &[3, 3], &[13, 3], &[2], &[18]] {
                assert!(validate_layers(invalid, &shape, rank).is_err());
            }
            validate_installed(&layers, layers.into_iter())?;
            for installed in [&[3, 13][..], &[3, 13, 14, 15], &[3, 15, 13], &[3, 13, 15, 18]] {
                assert!(validate_installed(&layers, installed.iter().copied()).is_err());
            }
        }
        assert!(validate_layers(&layers, &shape, 2).is_err());
        assert_eq!(super::super::resident_index(&layers, 13)?, 1);
        assert!(super::super::resident_index(&layers, 14).is_err());
        Ok(())
    }

    #[test]
    fn package_contract_is_geometry_generic_and_rejects_wire_or_wrong_rank() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::mxfp4, plan::testing::nvfp4, plan::testing::write_snapshot};
        use cuteafd_loader_io::RoutedExpertShape;
        for (format, hidden, intermediate, topk) in [
            (ExpertFormat::Fp8Block128, 4096, 2048, 8),
            (ExpertFormat::Mxfp4, 4096, 1280, 8),
            (ExpertFormat::Mxfp4, 7168, 2048, 10),
            (ExpertFormat::Nvfp4, 2560, 640, 8),
            (ExpertFormat::Mxfp8, 4608, 2304, 8),
        ] {
            let root = tempfile::tempdir()?;
            let mut weights = Vec::new();
            for (projection, n, k) in [("gate", intermediate, hidden), ("up", intermediate, hidden),
                ("down", hidden, intermediate)] {
                let name = format!("model.layers.0.mlp.experts.0.{projection}_proj");
                weights.extend(match format {
                    ExpertFormat::Fp8Block128 => fp8(&name, n, k, None),
                    ExpertFormat::Mxfp4 => mxfp4(&name, n, k),
                    ExpertFormat::Mxfp8 => cuteafd_loader_placement::plan::testing::mxfp8(&name, n, k),
                    ExpertFormat::Bf16 => vec![cuteafd_loader_placement::plan::testing::t(format!("{name}.weight"), "BF16", &[n,k])],
                    ExpertFormat::Nvfp4 => nvfp4(&name, n, k),
                });
            }
            write_snapshot(root.path(), &serde_json::json!({}), &weights, None);
            let tensors = Fp8ExpertTensors::read(root.path(), RoutedExpertShape { layers: 1, first_layer: 0,
                experts: 1, topk, hidden, intermediate, draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped })?;
            for rank in 0..2 {
                let mut info = Fp8MoeInfo { hidden, intermediate, slice: tensors.rank_width(2, rank, Slicing::Blocks(128))?,
                    experts: 1, topk, tp: 2, wire_input: format == ExpertFormat::Mxfp8, nvfp4_input: false,
                    swiglu_limit: tensors.shape().geometry()?.swiglu_limit().unwrap_or(0.0), swiglu_alpha: 1.0, swiglu_beta: 0.0, activation: cuteafd_ffi::fp8_moe::Fp8MoeActivation::SiluBf16Product, projection: cuteafd_ffi::fp8_moe::Fp8MoeProjection::Bf16, capacities: vec![1, 16, 4096],
                    scale_convention: cuteafd_ffi::fp8_moe::Fp8MoeScaleConvention::Multiplier, weights: match format { ExpertFormat::Fp8Block128 => Fp8MoeWeights::Fp8,
                        ExpertFormat::Mxfp4 => Fp8MoeWeights::Mxfp4,
                        ExpertFormat::Mxfp8 => Fp8MoeWeights::Mxfp8,
                        ExpertFormat::Bf16 => Fp8MoeWeights::Bf16,
                        ExpertFormat::Nvfp4 => Fp8MoeWeights::Nvfp4 } };
                validate_info(&info, &tensors, &[0], rank, Slicing::Blocks(128), 4096)?;
                assert!(validate_info(&info, &tensors, &[0], 2, Slicing::Blocks(128), 16).is_err());
                assert!(validate_info(&info, &tensors, &[0], rank, Slicing::Blocks(128), 4097).is_err());
                info.wire_input = true;
                assert_eq!(validate_info(&info, &tensors, &[0], rank, Slicing::Blocks(128), 16).is_ok(),
                    format == ExpertFormat::Mxfp8);
                info.wire_input = false;
                info.tp = 1;
                assert!(validate_info(&info, &tensors, &[0], rank, Slicing::Blocks(128), 16).is_err());
                info.tp = 2;
                info.slice += 128;
                assert!(validate_info(&info, &tensors, &[0], rank, Slicing::Blocks(128), 16).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn planner_inventory_matches_runtime_retained_form_scratch() -> Result<()> {
        use cuteafd_loader_placement::placement::inventory::fp8moe_scratch_bytes;
        // Measured SM188/170 exports: W8A8 is larger at 1024, auto at 4096.
        let retained = [(1024, 163_779_584), (4096, 734_346_240)];
        let capacities: Vec<_> = retained.iter().map(|&(capacity, scratch)|
            serde_json::json!({"capacity": capacity, "scratch_bytes": scratch})).collect();
        let manifest = serde_json::json!({"layouts": {"tp2": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": capacities}}});
        for (rows, abi_scratch) in retained {
            let scratch = fp8moe_scratch_bytes(&manifest, "tp2", rows as u64)?
                .context("planner retained-form scratch inventory")?;
            let (_, output, runtime) = workspace(abi_scratch, 4096, rows)?;
            let planned = scratch + output as u64;
            assert_eq!(planned, runtime as u64);
            if rows == 1024 {
                assert_eq!(planned, 172_168_192);
                assert_eq!(abi_scratch - 117_510_144, 46_269_440);
            }
        }
        // Admission uses the smallest sufficient bucket, not the request rows.
        assert_eq!(fp8moe_scratch_bytes(&manifest, "tp2", 1023).unwrap(), Some(163_779_584));
        assert_eq!(fp8moe_scratch_bytes(&manifest, "tp2", 1025).unwrap(), Some(734_346_240));
        assert_eq!(fp8moe_scratch_bytes(&manifest, "tp2", 4097).unwrap(), None);
        Ok(())
    }

    #[test]
    fn workspace_includes_one_bf16_partial_and_package_scratch() {
        assert_eq!(workspace(1024, 4096, 16).unwrap(), (1024, 131072, 132096));
        assert_eq!(workspace(0, 7168, 1).unwrap(), (256, 14336, 14592));
        assert!(workspace(usize::MAX, 4096, 16).is_err());
        assert!(workspace(1, usize::MAX, 16).is_err());
        assert!(workspace(1, 4096, 0).is_err());
    }

    #[test]
    fn pair_admission_rejects_under_budget_before_loading_any_policy_module() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let mut weights = Vec::new();
        for (projection, n, k) in [("gate", 256, 4096), ("up", 256, 4096), ("down", 4096, 256)] {
            weights.extend(fp8(&format!("model.layers.0.mlp.experts.0.{projection}_proj"), n, k, None));
        }
        write_snapshot(root.path(), &serde_json::json!({}), &weights, None);
        let tensors = Fp8ExpertTensors::read(root.path(), cuteafd_loader_io::RoutedExpertShape {
            layers: 1, first_layer: 0, experts: 1, topk: 1, hidden: 4096, intermediate: 256,
            draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped })?;
        let layers = [0usize];
        let slicing = Slicing::Blocks(128);
        let (scratch_bytes, output_bytes, workspace_bytes) = workspace(1024, 4096, 16)?;
        let plans = [0usize, 1].map(|rank| {
            let resident_layer_bytes = Fp8Layer::bytes_for(&tensors, 2, rank, slicing).unwrap();
            Fp8MoeTp2Plan {
                directory: root.path().join(format!("tp2-r{rank}")),
                slicing,
                resident_layer_bytes,
                staging_bytes: 0,
                scratch_bytes,
                output_bytes,
                workspace_bytes,
            }
        });
        let arena_bytes = [0usize, 1].map(|rank| {
            crate::shared::experts::weight_layout::layout(
                rank as i32,
                "fp8",
                cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&tensors, &layers, 2, rank, slicing).unwrap(),
            )
            .unwrap()
            .bytes()
        });
        let exact_budgets = [
            arena_bytes[0] + plans[0].workspace_bytes,
            arena_bytes[1] + plans[1].workspace_bytes,
        ];
        // Prove arena alignment padding is strictly positive so both raw-resident and arena checks are exercised.
        assert!(arena_bytes[0] > plans[0].resident_layer_bytes);

        // 1. Rank 0 under budget -> rejected before calling module loader on either rank.
        let mut loaded = Vec::new();
        let err = admit_pair_then_load_modules([0, 1], &tensors, &layers, &plans,
            [exact_budgets[0] - 1, exact_budgets[1]],
            |rank, _| -> Result<Option<usize>> {
                loaded.push(rank);
                bail!("module load must not run on rejected pair");
            },
        ).unwrap_err();
        assert!(loaded.is_empty(), "module loader must not be invoked when rank 0 fails admission");
        assert!(!err.to_string().contains("module load"), "expected budget rejection, got: {err:#}");

        // 2. Rank 0 fits, rank 1 under budget -> rejected BEFORE rank 0 loads a policy module.
        let mut loaded = Vec::new();
        let err = admit_pair_then_load_modules([0, 1], &tensors, &layers, &plans,
            [exact_budgets[0], exact_budgets[1] - 1],
            |rank, _| -> Result<Option<usize>> {
                loaded.push(rank);
                bail!("module load must not run on rejected pair");
            },
        ).unwrap_err();
        assert!(loaded.is_empty(), "module loader must not be invoked on rank 0 when rank 1 fails admission");
        assert!(!err.to_string().contains("module load"), "expected budget rejection, got: {err:#}");

        // 3. Raw resident + workspace too small on rank 1 -> rejected with FP8 MoE TP2 budget error before module load.
        let mut loaded = Vec::new();
        let err = admit_pair_then_load_modules([0, 1], &tensors, &layers, &plans,
            [exact_budgets[0], plans[1].resident_layer_bytes + plans[1].workspace_bytes - 1],
            |rank, _| -> Result<Option<usize>> {
                loaded.push(rank);
                bail!("module load must not run on rejected pair");
            },
        ).unwrap_err();
        assert!(loaded.is_empty());
        assert!(err.to_string().contains("FP8 MoE TP2 rank 1 needs"), "{err:#}");

        // 4. Both ranks fit -> admits both and loads policy modules in rank order.
        let mut loaded = Vec::new();
        let (residents, modules) = admit_pair_then_load_modules([0, 1], &tensors, &layers, &plans,
            exact_budgets,
            |rank, plan| -> Result<Option<PathBuf>> {
                loaded.push(rank);
                Ok(Some(plan.directory.clone()))
            },
        )?;
        assert_eq!(loaded, vec![0, 1]);
        assert_eq!(residents, [plans[0].resident_layer_bytes, plans[1].resident_layer_bytes]);
        assert_eq!(modules, [Some(plans[0].directory.clone()), Some(plans[1].directory.clone())]);
        Ok(())
    }
}
