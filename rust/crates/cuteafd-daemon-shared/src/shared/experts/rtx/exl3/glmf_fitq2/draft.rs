//! A whole NextN stage backed by the already populated draft arena.
use super::super::{Exl3Tp2, Exl3Tp2Weights, LanePackage, RtxShard, validate_layers};
use crate::shared::{
    experts::exl3::{
        Exl3Weights,
        execution::{Exl3Execution, Exl3Prefill, Exl3RowPolicy, Exl3WorkspaceAlign},
        glmf_fitq2::draft_views,
    },
    fitq2_staging::StagingStats,
    memory::{device::Device, weight_arena::DeviceWeightArena},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, expert_geometry};
use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::SlotPrograms};
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi, Fitq2RoutedPrograms, RoutedLayerStaging},
    placement::rtx_onboard::routed_capacity_manifest,
    plan::{
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill::Policy,
    },
};
use std::{path::Path, rc::Rc};

pub struct DraftBank<'a> {
    block: cuteafd_loader_io::formats::fitq2::A8Block,
    device: Device<'a>,
    layer: usize,
    hidden: usize,
    bank: Rc<Vec<Exl3Weights<'a>>>,
    pub stats: StagingStats,
}

impl<'a> DraftBank<'a> {
    /// # Safety
    /// The caller must have staged this exact NextN plan into the immutable
    /// arena and verified complete initialization before publishing any views.
    /// The activation block must come from the same draft manifest as the plan.
    pub unsafe fn mounted(
        plan: &RoutedLayerStaging,
        block: cuteafd_loader_io::formats::fitq2::A8Block,
        arena: &DeviceWeightArena<'a>,
        stats: StagingStats,
    ) -> Result<Self> {
        let (layer, weights) = draft_views(plan, arena)?;
        Ok(Self {
            block,
            device: arena.allocation().device,
            layer,
            hidden: plan.hidden,
            bank: Rc::new(vec![weights]),
            stats,
        })
    }

    pub fn device(&self) -> Device<'a> {
        self.device
    }

    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn tiers(&self) -> &[usize] {
        &self.bank[0].layout.tiers
    }
    pub fn abi(&self) -> Fitq2RoutedAbi {
        self.bank[0].layout.fitq2_abi
    }
    pub fn buffer(&self, name: &str) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        self.bank[0].buffer(name)
    }

    /// The dense input and routed experts share the draft package's activation contract.
    pub fn decode(&self, request: fitq_decode::Request) -> Result<fitq_decode::Decode> {
        Ok(request.for_a8_block(self.block)?.opt_in())
    }

    fn routed_programs(&self, package: &Path, decode: Policy) -> Result<RoutedPrograms> {
        match self.abi() {
            Fitq2RoutedAbi::Paired => {
                let routed = fitq_decode::Decode { core: Policy::Exact, routed: decode };
                routed.check_tiers(self.tiers())?;
                Ok(RoutedPrograms {
                    prefill: Policy::Exact,
                    decode,
                    c6_decode: false,
                })
            }
            // Which codes a slot package decodes in INT8 is for its installed programs to say (`requests_for`).
            Fitq2RoutedAbi::Slots => {
                let mut slots = SlotPrograms::for_codes(self.tiers().iter().copied(), true)
                    .context("GLM Flash NextN slot draft codes")?;
                // A narrow draft can share the target's wider slot package. Class X
                // has no C6 exports even when every draft code has a C6 body.
                if decode == Policy::Exact && slots.c6_decode {
                    use cuteafd_loader_io::formats::fitq2::slots::SlotKernel;
                    use cuteafd_loader_placement::formats::fitq2::Fitq2SlotsRecord;
                    let meta = routed_capacity_manifest(package, Exl3Codebook::FitqF32, 1, Policy::Exact)?;
                    let installed = Fitq2SlotsRecord::export_of(&meta)?.context("missing NextN slot record")?;
                    slots.c6_decode = SlotKernel::C6Decode.serves(installed.package);
                }
                Ok(Fitq2RoutedPrograms::Slots(slots).rtx(Policy::Exact, decode))
            }
        }
    }

    /// Decode only. Compare every package with the draft's actual tier order
    /// and headers, independently of the target's routed contract.
    pub fn requests(&self, package: &Path, rows: usize) -> Result<[usize; 2]> {
        self.requests_for(package, rows, Policy::Exact)
    }

    /// Decode only, selecting either 16-bit (`Policy::Exact`) or INT8 (`Policy::Int8`)
    /// routed decode exports.
    pub fn requests_for(&self, package: &Path, rows: usize, decode: Policy) -> Result<[usize; 2]> {
        let geometry = ExpertGeometry::GLM5_FLASH;
        if decode == Policy::Int8 {
            self.block.require_a8()?;
        }
        let layout = &self.bank[0].layout;
        let order = ExpertTileOrder::InputMajor;
        let max_rows = if decode == Policy::Int8 {
            fitq_decode::STRIPED_MAX_ROWS
        } else {
            Exl3Prefill::DECODE_ROWS as usize
        };
        ensure!(
            self.layer == geometry.layers as usize
                && self.hidden == geometry.hidden as usize
                && layout.experts == geometry.experts as usize
                && layout.intermediate == geometry.intermediate as usize
                && self.bank[0].fitq2_tile_order() == Some(order)
                && (1..=max_rows).contains(&rows),
            "expected native whole GLM Flash NextN decode geometry"
        );
        let programs = self.routed_programs(package, decode)?;
        let selection = super::super::fitq2::selection(programs);
        let row_policy = Exl3RowPolicy::for_geometry(geometry);
        for capacity in programs.capacities(row_policy, rows)? {
            let meta =
                routed_capacity_manifest(package, Exl3Codebook::FitqF32, capacity, programs)?;
            Exl3Execution::validate_fitq2_manifest(
                &meta,
                geometry,
                capacity,
                1,
                1,
                order,
                [12, 0],
            )?;
            ensure!(
                meta["output_dtype"] == "fp32",
                "expected FP32 NextN token sums"
            );
            programs.check_codes(capacity, &meta, self.tiers().iter().copied())?;
            Exl3Execution::validate_planned_residency(
                &package.join(programs.export(capacity)),
                layout,
                geometry,
            )
            .with_context(|| {
                format!("GLM Flash NextN {} needs tiers {:?}", programs.export(capacity), self.tiers())
            })?;
        }
        Exl3Tp2::allocation_sizes_for_selection_aligned(
            package,
            self.hidden,
            rows,
            row_policy,
            selection,
            Exl3Tp2::input_format_for(geometry),
            Exl3Prefill::A16,
            Exl3WorkspaceAlign::for_rtx_geometry(geometry),
        )
    }

    /// Bind a separately admitted lane without any additional weight charge.
    pub fn execution(
        &self,
        package: &Path,
        rows: usize,
        admitted: [usize; 2],
    ) -> Result<Exl3Tp2<'a>> {
        self.execution_for(package, rows, admitted, Policy::Exact)
    }

    /// Bind a separately admitted lane for the requested routed decode precision.
    pub fn execution_for(
        &self,
        package: &Path,
        rows: usize,
        admitted: [usize; 2],
        decode: Policy,
    ) -> Result<Exl3Tp2<'a>> {
        let geometry = ExpertGeometry::GLM5_FLASH;
        ensure!(
            geometry == expert_geometry(),
            "expected native GLM Flash process geometry"
        );
        ensure!(
            self.requests_for(package, rows, decode)? == admitted,
            "NextN expert workspace changed after admission"
        );
        let programs = self.routed_programs(package, decode)?;
        let selection = super::super::fitq2::selection(programs);
        crate::shared::experts::rtx::native::register_stage_inventory(&["glmf"], 1)?;
        validate_layers(&[self.layer], 0)?;
        Exl3Tp2Weights {
            device: self.device,
            rank: 0,
            shard: RtxShard::Whole,
            layers: vec![self.layer],
            geometry,
            row_policy: Exl3RowPolicy::for_geometry(geometry),
            selection,
            packages: LanePackage::only(geometry, package, self.bank.len()),
            prefill: Exl3Prefill::A16,
            max_rows: rows,
            workspace_bytes: admitted[0]
                .checked_add(admitted[1])
                .context("NextN workspace overflow")?,
            weights: Rc::new(self.device.own(|| Ok(self.bank.clone()))?),
        }
        .execution()
    }
}
