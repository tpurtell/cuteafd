//! Routed targets share V4.1's recorded dense group. Remote Engram stays
//! with SparkAdmission, which drives its own pass after the weight group.
use super::super::{v41_experts, v41_trellis_core};
#[cfg(test)]
use super::super::{v41_backbone_cache::CachePlacement, v41_tensors, weight_layout};
use crate::shared::experts::exl3::execution::Exl3Modules;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, Exl3RowPolicy};
use cuteafd_loader_placement::{
    OfficialV41Catalog, V41Exl3Layer, formats::fitq2::ExpertTileOrder,
    plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms},
};
use cuteafd_loader_plan::plan::fitq_bank::RoutedLayout;

use crate::shared::{
    experts::rtx::{
        RtxShard,
        exl3::{Exl3Tp2Weights, fitq2::{CardExperts, RtxRoutedPreflight, fitq2_rtx_workspace_bytes}},
        push::{CoordinatorExperts, PushPolicy, PushedExperts},
    },
    memory::{device::Device, push_fitq2::{RoutedPush, RtxSet}},
};

const GEOMETRY: ExpertGeometry = ExpertGeometry::DEEPSEEK_V41;
const ORDER: ExpertTileOrder = ExpertTileOrder::InputMajor;

type Lane<'a> = Vec<Exl3Modules<'a>>;

/// One retained bank per execution owner. TP2 shares prefill storage across
/// slots, while a single card has one execution per slot.
#[derive(Default)]
pub(super) struct Modules<'a> {
    prefill: Option<Vec<Lane<'a>>>,
    decode: Option<Vec<Lane<'a>>>,
}

impl<'a> Modules<'a> {
    pub(super) fn preload(
        device: Device<'a>, programs: Option<&cuteafd_ffi::programs::Programs<'_>>, catalog: &OfficialV41Catalog,
        args: &crate::cli::NativeServeArgs, preweight: &super::admission::Preweight, rows: u32, slots: usize,
    ) -> Result<Self> {
        use crate::shared::experts::rtx::exl3::fitq2::preload_fitq2_modules;
        use cuteafd_ffi::dense_trellis::TrellisDType;
        use cuteafd_loader_deepseek::serving_capacity::v41_routes::DECODE_ROWS;
        if catalog.fitq2().is_none() { return Ok(Self::default()); }
        let programs = programs.context("missing V4.1 FITQ dense programs")?;
        let ranks = preweight.target_layout.ranks.len();
        let rank = if ranks == 1 { 0 } else { usize::try_from(device.id)? };
        let decode = args.resolved_decode_rows() as usize;
        let capacity = (rows as usize).max(decode.min(DECODE_ROWS));
        for weight in preweight.target_layout.fitq2_core(catalog.exl3_core(), Some(rank))? {
            let (limit, dtype) = if weight.stem == "head" { (capacity.min(DECODE_ROWS), TrellisDType::F32) }
                else { (capacity, TrellisDType::Bf16) };
            v41_trellis_core::bind_projection(programs, &weight, limit, dtype,
                preweight.decode.prefill_workspace(&weight)?, preweight.decode.workspace(&weight)?)?;
        }
        if args.rtx_expert_layers == super::admission::LocalLayers::Count(0) {
            if !args.expert_swap_boundary.is_enabled() {
                return Ok(Self::default());
            }
            // Under `EXPERT_SWAP_BOUNDARY=static|on` with `P == 0`, prefill stays 100% Spark
            // while GPU 0's single decode lane still runs hot local experts at `decode` width.
            // Preload decode modules here inside `PreWeight` so `inventory` captures them once.
            let package = v41_experts::exl3_package(device.library.artifact_root(), catalog, ranks)?;
            let routed = v41_experts::routed_programs(args, catalog)?;
            let decode_modules = (0..usize::from(args.resolved_decode_lanes()))
                .map(|_| {
                    preload_fitq2_modules(
                        device, GEOMETRY, &package, ranks, decode, routed, ORDER,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            return Ok(Self {
                prefill: None,
                decode: Some(decode_modules),
            });
        }
        let package = v41_experts::exl3_package(device.library.artifact_root(), catalog, ranks)?;
        let routed = v41_experts::routed_programs(args, catalog)?;
        let load = |count: usize, capacity| (0..count).map(|_| preload_fitq2_modules(
            device, GEOMETRY, &package, ranks, capacity, routed, ORDER,
        )).collect::<Result<Vec<_>>>();
        Ok(Self {
            prefill: Some(load(if ranks == 1 { slots } else { 1 }, rows as usize)?),
            decode: Some(load(usize::from(args.resolved_decode_lanes()), decode)?),
        })
    }
    pub(super) fn prefill(&mut self) -> Result<Option<Lane<'a>>> {
        self.prefill.as_mut().map(|bank| bank.pop().context("missing V4.1 FITQ prefill modules")).transpose()
    }
    pub(super) fn decode(&mut self) -> Result<Option<Lane<'a>>> {
        self.decode.as_mut().map(|bank| bank.pop().context("missing V4.1 FITQ decode modules")).transpose()
    }
    /// Release preloaded banks no longer needed after admission (e.g. preloaded decode modules
    /// when `EXPERT_SWAP_BOUNDARY` falls back with `RTX_EXPERT_LAYERS=0`, or prefill modules when
    /// `onboard_layers == 0`).
    pub(super) fn retain_admitted(&mut self, keep_prefill: bool, keep_decode: bool) {
        if !keep_prefill {
            self.prefill = None;
        }
        if !keep_decode {
            self.decode = None;
        }
    }
    #[cfg(test)]
    pub(super) fn has_prefill(&self) -> bool {
        self.prefill.is_some()
    }
    #[cfg(test)]
    pub(super) fn has_decode(&self) -> bool {
        self.decode.is_some()
    }
}

pub(super) struct Cards<'a, const N: usize> {
    view: &'a CheckpointView,
    cards: [CardExperts; N],
    devices: [i32; N],
    rows: usize,
    delivery: PushPolicy,
    routed: RoutedPrograms,
}

impl<'a, const N: usize> Cards<'a, N> {
    /// The solver charges every lane separately. Only immutable arenas
    /// count against these weight budgets, including on a mounted load.
    pub(super) fn check(
        catalog: &'a OfficialV41Catalog, package: &Path, devices: [i32; N],
        layers: usize, rows: u32, budgets: [usize; N], routed: RoutedPrograms,
    ) -> Result<Self> {
        ensure!(matches!(N, 1 | 2) && (1..=GEOMETRY.layers as usize).contains(&layers),
            "invalid V4.1 FITQ RTX ownership");
        let view = catalog.selected_view().context("missing V4.1 FITQ view")?;
        let slots = catalog.fitq2().context("missing V4.1 FITQ slots")?;
        let rows = rows as usize;
        let layout = RoutedLayout {
            geometry: GEOMETRY, width: slots.rank_width(N, 0, false)?, experts: GEOMETRY.experts as usize,
            routed: slots.routed_programs()?, spark: false,
        };
        let caps = routed.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        layout.input_major_manifests(package, &caps, routed)?;
        let workspace = fitq2_rtx_workspace_bytes(GEOMETRY, package, N, rows, routed, ORDER)?;
        let mut cards = Vec::with_capacity(N);
        for rank in 0..N {
            let layers = (0..layers).map(|layer|
                Ok((layer, catalog.fitq2_routed_layer(layer, N, rank, false)?))
            ).collect::<Result<Vec<_>>>()?;
            let budget = budgets[rank].checked_add(workspace).context("V4.1 FITQ RTX budget overflow")?;
            let check = RtxRoutedPreflight::check(view, GEOMETRY, [rank, N], devices[rank], package.to_owned(),
                rows, routed, ORDER, &layers, budget)?;
            ensure!(check.arena_bytes <= budgets[rank], "V4.1 FITQ rank {rank} exceeds its arena budget");
            cards.push(CardExperts { layers, check });
        }
        Ok(Self { view, cards: cards.try_into().map_err(|_| anyhow::anyhow!("V4.1 FITQ card count"))?,
            devices, rows, routed, delivery: PushPolicy::for_snapshot(view.snapshot())? })
    }

    /// Preflight unified FITQ 2.0 partial/online expert cache arenas across `N in {1, 2}`
    /// coordinator GPUs covering whole-pinned `0..P` plus partial-cached remote layers
    /// (`cache.card_rtx_layers(rank)`). Both mount loading (`load(..., None)`) and SparkNest
    /// push (`pushed()` + `load(..., Some(pushed))`) reuse this exact `Cards<N>`.
    pub(super) fn check_partial_multi(
        catalog: &'a OfficialV41Catalog,
        package: &Path,
        devices: [i32; N],
        cache: &cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission,
        routed: RoutedPrograms,
    ) -> Result<Self> {
        ensure!(
            matches!(N, 1 | 2) && cache.rtx_world() == N,
            "V4.1 FITQ partial cache check requires rtx_world {N} (got {})",
            cache.rtx_world()
        );
        let view = catalog.selected_view().context("missing V4.1 FITQ view")?;
        let slots = catalog.fitq2().context("missing V4.1 FITQ slots")?;
        let rows = cache.workspace_rows;
        let layout = RoutedLayout {
            geometry: GEOMETRY,
            width: slots.rank_width(N, 0, false)?,
            experts: GEOMETRY.experts as usize,
            routed: slots.routed_programs()?,
            spark: false,
        };
        let caps = routed.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), rows)?;
        layout.input_major_manifests(package, &caps, routed)?;
        let workspace = fitq2_rtx_workspace_bytes(GEOMETRY, package, N, rows, routed, ORDER)?;
        let mut cards = Vec::with_capacity(N);
        for rank in 0..N {
            let layers = cache.card_rtx_layers(rank)?;
            ensure!(
                !layers.is_empty(),
                "V4.1 FITQ partial cache check rank {rank} requires nonempty rtx_layers"
            );
            let arena_budget = cache.card_arena_layout(rank)?.bytes();
            let budget = arena_budget
                .checked_add(workspace)
                .context("V4.1 FITQ partial RTX budget overflow")?;
            let check = RtxRoutedPreflight::check(
                view,
                GEOMETRY,
                [rank, N],
                devices[rank],
                package.to_owned(),
                rows,
                routed,
                ORDER,
                layers,
                budget,
            )?;
            ensure!(
                check.arena_bytes <= arena_budget,
                "V4.1 FITQ partial arena rank {rank} ({}) exceeds admitted budget {}",
                check.arena_bytes,
                arena_budget
            );
            cards.push(CardExperts {
                layers: layers.to_vec(),
                check,
            });
        }
        Ok(Self {
            view,
            cards: cards
                .try_into()
                .map_err(|_| anyhow::anyhow!("V4.1 FITQ partial card count"))?,
            devices,
            rows,
            routed,
            delivery: PushPolicy::for_snapshot(view.snapshot())?,
        })
    }

    pub(super) fn pushed(&self) -> Result<CoordinatorExperts> {
        ensure!(self.delivery == PushPolicy::Required, "mounted V4.1 experts cannot join a push");
        let sets = self.cards.iter().map(|card| {
            let plans: Vec<_> = card.layers.iter().map(|(_, plan)| plan).collect();
            let push = RoutedPush::new(&plans, 0)?;
            RtxSet::new(self.view.snapshot(), plans.iter().map(|plan| (*plan).clone()).collect(),
                card.check.arena_bytes, push.tail_bytes(), push.pinned_bytes())
        }).collect::<Result<Vec<_>>>()?;
        Ok(CoordinatorExperts::Fitq2(sets.into_boxed_slice()))
    }

    pub(super) fn load<'d>(self, devices: [Device<'d>; N], pushed: Option<[PushedExperts<'d>; N]>)
        -> Result<[Exl3Tp2Weights<'d>; N]> {
        ensure!(devices.map(|device| device.id) == self.devices, "V4.1 FITQ RTX devices changed");
        ensure!(pushed.is_some() == (self.delivery == PushPolicy::Required),
            "V4.1 FITQ expert delivery differs from the selected namespace");
        let owners = pushed.map(|ranks| ranks.map(Some)).unwrap_or_else(|| std::array::from_fn(|_| None));
        let mut loaded = Vec::with_capacity(N);
        for (rank, (card, owner)) in self.cards.into_iter().zip(owners).enumerate() {
            card.verify_mount(rank, self.rows, self.routed)?;
            let CardExperts { check, layers } = card;
            let weights = match owner {
                Some(PushedExperts::Fitq2(arena)) => Exl3Tp2Weights::adopt_fitq2(
                    devices[rank], GEOMETRY, self.view, &check, &layers, arena)?,
                Some(_) => anyhow::bail!("expected committed V4.1 FITQ rank {rank}"),
                None => {
                    let shard = if N == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
                    let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
                    Exl3Tp2Weights::load_fitq2(devices[rank], GEOMETRY, self.view, check.package()?,
                        shard, plans, check.workspace, check.required_budget_bytes)?
                }
            };
            loaded.push(weights);
        }
        loaded.try_into().map_err(|_| anyhow::anyhow!("V4.1 FITQ delivered card count"))
    }
}

impl Cards<'_, 1> {
    pub(super) fn whole_bytes(&self) -> usize { self.cards[0].check.arena_bytes }

    /// Preflight a unified single-card FITQ 2.0 partial/online expert cache arena covering
    /// whole-pinned `0..P` plus partial-cached remote layers (`cache.rtx_layers`).
    pub(super) fn check_partial<'a>(
        catalog: &'a OfficialV41Catalog,
        package: &Path,
        device: i32,
        cache: &cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission,
        routed: RoutedPrograms,
    ) -> Result<Cards<'a, 1>> {
        Cards::<1>::check_partial_multi(catalog, package, [device], cache, routed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;

    #[test]
    fn v41_slot_bank_covers_both_rtx_widths_and_rejects_the_other_rank_layout() -> Result<()> {
        for class in SlotClass::ALL {
            for tp in [1, 2] {
                let root = tempfile::tempdir()?;
                write_slot_programs(root.path(), GEOMETRY, tp, class, ORDER, Policy::Exact.into(), false, 256)?;
                let workspace = fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, 256, Policy::Exact, ORDER)?;
                assert!(workspace > 256 * GEOMETRY.hidden as usize * 4);
                assert!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, 256, Policy::Int8, ORDER).is_err());
                write_slot_programs(root.path(), GEOMETRY, tp, class, ORDER, Policy::Int8.into(), false, 256)?;
                assert!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, 256, Policy::Int8, ORDER)? > 0);
                assert_eq!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, 256, Policy::Exact, ORDER)?, workspace);
                let programs = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false };
                assert!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, 64, programs, ORDER).is_err());
                write_slot_programs(root.path(), GEOMETRY, tp, class, ORDER, programs, false, 256)?;
                for rows in [1, 16, 17, 64, 65, 128, 256] {
                    assert!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), tp, rows, programs, ORDER)? > 0);
                }
                assert!(fitq2_rtx_workspace_bytes(GEOMETRY, root.path(), 3 - tp, 256, Policy::Exact, ORDER).is_err());
            }
        }
        Ok(())
    }

    fn check_prefix<const N: usize>(catalog: &OfficialV41Catalog, class: SlotClass, devices: [i32; N], policy: Policy) -> Result<()> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cost;
        let root = tempfile::tempdir()?;
        let package = v41_experts::routed_package(root.path(), catalog, N)?.context("V4.1 FITQ package")?;
        write_slot_programs(&package, GEOMETRY, N, class, ORDER, policy.into(), false, 256)?;
        let mut budgets = [0; N];
        for (rank, budget) in budgets.iter_mut().enumerate() {
            for layer in 0..2 {
                let cost = expert_cost(catalog, layer, N, rank, 0)?;
                assert_eq!(cost.staging, 0);
                *budget += usize::try_from(cost.resident)?;
            }
        }
        if policy == Policy::Exact {
            for (programs, export, hint) in [
                (Policy::Int8.into(), "m256-a8", "EXL3_PREFILL=exact"),
                (RoutedPrograms { prefill: Policy::Exact, decode: Policy::Int8, c6_decode: false },
                    "m1-a8-decode", "EXL3_DECODE=exact"),
            ] {
                let error = Cards::check(catalog, &package, devices, 2, 256, budgets, programs)
                    .err().context("accepted missing routed INT8 program")?;
                let path = package.join(export).join("v41_exl3.json");
                let reason = error.to_string();
                assert!(reason.contains(&format!("missing RTX A8 program key {}", path.display()))
                    && reason.contains(hint), "{error:#}");
            }
        }
        let cards = Cards::check(catalog, &package, devices, 2, 256, budgets, policy.into())?;
        for (rank, card) in cards.cards.iter().enumerate() {
            card.verify_mount(rank, 256, policy.into())?;
            assert_eq!(card.check.arena_bytes, budgets[rank]);
            assert_eq!(card.check.layer_ids, [0, 1]);
            for (id, layer) in &card.layers {
                assert_eq!(layer.layer_prefix, format!("layers.{id}.ffn"));
                assert_eq!(layer.local_intermediate, 2304 / N);
                assert_eq!(layer.intermediate_start, rank * (2304 / N));
                assert!(!layer.spark);
            }
        }
        match PushPolicy::for_snapshot(catalog.snapshot())? {
            PushPolicy::Required => {
                let CoordinatorExperts::Fitq2(sets) = cards.pushed()? else { anyhow::bail!("expected RTX FITQ owners") };
                assert_eq!(sets.len(), N);
            }
            PushPolicy::Mount => assert!(cards.pushed().is_err()),
        }
        budgets[N - 1] -= 1;
        let error = Cards::check(catalog, &package, devices, 2, 256, budgets, policy.into()).err()
            .context("accepted short V4.1 expert budget")?;
        assert!(format!("{error:#}").contains("exceeds admitted budget"), "{error:#}");
        Ok(())
    }

    fn check_owners(catalog: &OfficialV41Catalog, class: SlotClass, ranks: usize,
        library: &cuteafd_ffi::NativeLibrary, dense_package: Option<&serde_json::Value>) -> Result<()> {
        use crate::families::deepseek_v41::{graph_policy::server_rows_for_test,
            v41_core_matrix::{CoreScratch, CoreSpec, Step, owner_rows, fitq_decode, set_fitq_decode}};
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::{FitqDecode, NativePrograms};
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::core_layout;
        use cuteafd_loader_placement::plan::fitq_decode::Request as Decode;
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        use v41_experts::{local::LocalExpertWave, tp2_ffn::Storage};

        let map = (ranks == 2).then(CachePlacement::encoder_decoder);
        let layout = weight_layout::target_layout(catalog, map, false, v41_tensors::head_mode(catalog), false, false)?;
        for rank in 0..ranks {
            let active = layout.fitq2_core(catalog.exl3_core(), Some(rank))?;
            assert!(active.iter().all(|weight| !weight.stem.starts_with("mtp.")));
            assert_eq!(active.iter().any(|weight| weight.stem.ends_with(".indexer.wk")), rank == 0);
            assert!(active.iter().any(|weight| weight.stem.contains(".attn.wo_a.slice.") && weight.shape == [1024, 4096]));
            let shared = active.iter().filter(|weight| weight.stem.contains(".ffn.shared_experts.")).collect::<Vec<_>>();
            assert!(shared.iter().any(|weight| weight.shape == [2304 / ranks, 5120]));
            assert!(shared.iter().any(|weight| weight.shape == [5120, 2304 / ranks]));
            assert!(shared.iter().all(|weight| weight.rank == rank && weight.ranks == ranks));
        }
        let root = tempfile::tempdir()?;
        let package = v41_experts::exl3_package(root.path(), catalog, ranks)?;
        write_slot_programs(&package, GEOMETRY, ranks, class, ORDER, Policy::Exact.into(), false, 256)?;
        std::fs::write(root.path().join("V41_FP8_AOT.json"), "{}")?;
        std::fs::write(root.path().join("PROGRAMS.json"), "{}")?;
        let native = root.path().join("libcuteafd.so");
        write_slot_programs(&package, GEOMETRY, ranks, class, ORDER, Policy::Int8.into(), false, 256)?;
        let routed_only = "core:exact,rtx:int8".parse::<Request>().map_err(anyhow::Error::msg)?;
        let int8 = "rtx:int8".parse::<Decode>().map_err(anyhow::Error::msg)?;
        let routed = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };
        write_slot_programs(&package, GEOMETRY, ranks, class, ORDER, routed, false, 256)?;
        struct Restore(FitqDecode);
        impl Drop for Restore {
            fn drop(&mut self) { set_fitq_decode(std::mem::take(&mut self.0)); }
        }
        let _restore = Restore(fitq_decode());
        let mut cases = vec![
            (256u32, 256u32, 1usize, 64u32, 1u8, Request::Exact, Decode::EXACT),
            (512, 192, 2, 65, 2, Request::Exact, Decode::EXACT),
            (512, 192, 2, 64, 2, routed_only, Decode::EXACT),
            (512, 192, 2, 64, 2, routed_only, int8),
            (512, 192, 2, 65, 2, Request::Exact, int8),
        ];
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::{dense_precision, launch_prefill};
        let prefill_package: Option<serde_json::Value> = std::env::var_os("CUTEAFD_V41_PREFILL_PROGRAMS")
            .map(|path| -> Result<_> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) }).transpose()?;
        if dense_package.is_some() && prefill_package.is_some() {
            cases.push((512, 192, 2, 64, 2, Request::Auto, Decode::AUTO));
            cases.push((512, 192, 2, 64, 2, "core:int8,rtx:int8".parse().map_err(anyhow::Error::msg)?, Decode::INT8));
        }
        if dense_package.is_some() {
            cases.extend([
                (512, 192, 2, 64, 1, Request::Exact, Decode::CORE_INT8),
                (512, 192, 2, 128, 2, Request::Exact, Decode::CORE_INT8),
                (512, 192, 2, 65, 2, routed_only, Decode::INT8),
            ]);
        }
        for (reserve, unit, slots, decode, lanes, request, decode_request) in cases {
            let request = launch_prefill(catalog, request, decode, 0)?;
            let dense = FitqDecode::resolve(catalog, decode_request, dense_package.unwrap_or(&serde_json::Value::Null),
                &layout, decode as usize)?.with_prefill(dense_precision(request),
                    prefill_package.as_ref().unwrap_or(&serde_json::Value::Null), &layout, catalog, unit as usize)?;
            set_fitq_decode(dense.clone());
            let programs = RoutedPrograms { prefill: request.v41_fitq2_routed(), decode: decode_request.v41_fitq2().routed, c6_decode: false };
            let _server = server_rows_for_test(decode);
            let plan = NativePrograms::new(&serde_json::Value::Null, 188)?
                .with_core(catalog.exl3_core(), false, decode.into())?
                .with_fitq_decode(dense.clone())
                .target(decode.into(), lanes, reserve.into(), unit.into(), ranks, slots, 1,
                    v41_tensors::head_mode(catalog), false)?;
            for (group, step, rows) in [("prefill slots lane", Step::Prefill, unit), ("lane 0 backbone", Step::Decode, decode)] {
                let demands = plan.iter().filter(|d| d.group == group).collect::<Vec<_>>();
                assert_eq!(demands.len(), ranks);
                for demand in demands {
                    let layer = usize::from(demand.gpu) * 20;
                    let scratch = |stems: [&str; 2]| -> Result<u64> {
                        let specs = stems.into_iter().map(|stem| {
                            let module = &catalog.exl3_core()[&format!("layers.{layer}.{stem}")];
                            core_layout(module, 0, 1).map(CoreSpec::Fitq2)
                        }).collect::<Result<Vec<_>>>()?;
                        Ok(CoreScratch::device_bytes_for(library, &specs, owner_rows(rows as usize, step))? as u64)
                    };
                    assert_eq!(demand.requests[2], scratch(["attn.wq_a", "attn.wq_b"])?);
                    let output = scratch(["attn.wo_a.slice.0", "attn.wo_b"])?;
                    // Two HC owners and seven query allocations precede the output
                    // scratch and three grouped wo_a staging buffers.
                    assert_eq!(demand.requests[9..13].iter().sum::<u64>(), output);
                    if ranks == 1 {
                        let shared = scratch(["ffn.shared_experts.w1", "ffn.shared_experts.w2"])?;
                        assert!(demand.requests.contains(&shared));
                    }
                }
            }
            let (slot, lane) = if ranks == 1 {
                let whole = |rows| LocalExpertWave::exl3_device_bytes(&package, rows, programs);
                (slots * whole(unit)?, whole(decode)?)
            } else {
                let half = |reserve, rows, step| Storage::exl3_storage_bytes(
                    library, catalog, &package, reserve, rows, step, programs,
                );
                (half(reserve, unit, Step::Prefill)?, half(decode, decode, Step::Decode)?)
            };
            let bytes = (slot + usize::from(lanes) * lane) as u64;
            let requests = super::super::admission::verify_expert_charges(catalog, &native, 188, ranks,
                unit, slots, reserve.into(), decode, lanes, request, dense, bytes)?;
            assert_eq!(requests.into_iter().sum::<u64>(), bytes);
        }
        Ok(())
    }

    /// Check both the solver handoff and its exact per-rank peak without
    /// loading payloads. Fixture memory deliberately fits an all-local prefix
    /// so neither Spark capacity nor host selection chooses the test boundary.
    #[test]
    #[ignore = "requires both V4.1 FITQ snapshots and a V4.1 FITQ PROGRAMS.json"]
    fn real_v41_fitq2_dense_decode_inventory_and_scratch() -> Result<()> {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::FitqDecode;
        use cuteafd_loader_deepseek::serving_capacity::v41_routes::Step;
        use cuteafd_loader_placement::{read_official_v41_catalog, plan::fitq_decode::Request};
        let path = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").context("PROGRAMS.json")?;
        let package: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        for (key, class) in [("CUTEAFD_V41_FITQ2_260_SNAPSHOT", SlotClass::M),
            ("CUTEAFD_V41_FITQ2_325_SNAPSHOT", SlotClass::X)] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            let catalog = read_official_v41_catalog(&snapshot)?;
            for ranks in [1, 2] {
                let map = (ranks == 2).then(CachePlacement::encoder_decoder);
                let layout = weight_layout::target_layout(&catalog, map, false, v41_tensors::head_mode(&catalog), false, false)?;
                let resolve = |request, manifest: &serde_json::Value|
                    FitqDecode::resolve(&catalog, request, manifest, &layout, 128);
                check_owners(&catalog, class, ranks, &library, Some(&package))?;
                let plan = resolve(Request::AUTO, &package)?;
                use cuteafd_loader_deepseek::serving_capacity::v41_routes::Precision;
                let prefill: Option<serde_json::Value> = std::env::var_os("CUTEAFD_V41_PREFILL_PROGRAMS")
                    .map(|path| -> Result<_> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) }).transpose()?;
                let mut absent = prefill.as_ref().unwrap_or(&package).clone();
                absent["programs"].as_array_mut().context("programs")?.retain(|entry|
                    !entry["name"].as_str().is_some_and(|name| name.ends_with("_a8")));
                let exact = plan.clone().with_prefill(Precision::A16, &absent, &layout, &catalog, 4096)?;
                let error = plan.clone().with_prefill(Precision::A8, &absent, &layout, &catalog, 4096)
                    .err().context("accepted missing INT8 prefill programs")?;
                let reason = error.to_string();
                for required in ["5120x1280", "1280x32768", "EXL3_PREFILL=exact"] {
                    assert!(reason.contains(required), "{error:#}");
                }
                if let Some(prefill) = prefill {
                    assert!(reason.contains("missing native program dense_trellis_k6_trellis_v41_fitq_q_a_")
                        && reason.contains("_a8)"), "{error:#}");
                    let both = plan.clone().with_prefill(Precision::A8, &prefill, &layout, &catalog, 4096)?;
                    for weight in layout.fitq2_core(catalog.exl3_core(), None)? {
                        let scratch = both.merged_scratch(&[&weight], 4096, Step::Prefill)?;
                        assert_eq!(scratch.extents.get("a8").copied(), both.prefill_workspace(&weight)?);
                        assert_eq!(scratch.extents.contains_key("a8"), weight.stem != "head");
                        assert!(!both.merged_scratch(&[&weight], 64, Step::Decode)?.extents.contains_key("a8"));
                    }
                }
                for weight in layout.fitq2_core(catalog.exl3_core(), None)? {
                    assert!(exact.prefill_workspace(&weight)?.is_none());
                    let scratch = plan.merged_scratch(&[&weight], 128, Step::Decode)?;
                    assert_eq!(scratch.extents.contains_key("a8_decode"), weight.stem != "head");
                    assert!(!plan.merged_scratch(&[&weight], 64, Step::Prefill)?.extents.contains_key("a8_decode"));
                }
                let mut broken = package.clone();
                broken["programs"].as_array_mut().context("programs")?.retain(|entry|
                    !entry["name"].as_str().is_some_and(|name| name.contains("a8_decode")));
                assert!(resolve(Request::AUTO, &broken).err().context("auto accepted missing decode programs")?
                    .to_string().contains("EXL3_DECODE=exact"));
                {
                    let exact = resolve(Request::EXACT, &broken)?;
                    for weight in layout.fitq2_core(catalog.exl3_core(), None)? {
                        assert!(exact.workspace(&weight)?.is_none());
                    }
                }
                let error = resolve(Request::CORE_INT8, &broken).err().context("accepted missing INT8 programs")?;
                let reason = error.to_string();
                for required in ["V4.1 FITQ INT8 decode programs", "5120x1280", "1280x32768", "EXL3_DECODE=exact"] {
                    assert!(reason.contains(required), "{error:#}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both mounted V4.1 FITQ snapshots and the combined RTX export"]
    fn real_v41_fitq2_target_deployment() -> Result<()> {
        use cuteafd_loader_plan::plan::{self, ExpertPlacement, MediaMode, PlanInput, PlanOptions,
            layout::LayoutOptions, spec::DraftOwnership, testing::SimulatedHost};
        use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::drafter::{first_difference, is_draft_tensor},
            serving_capacity::spark_memory};
        let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").context("PROGRAMS.json")?);
        let host = SimulatedHost::raptor();
        let drafter = std::path::PathBuf::from(std::env::var_os("CUTEAFD_V41_DRAFTER_SNAPSHOT").context("the official V4.1 snapshot")?);
        let official = PlanInput::open_with_families(&drafter, cuteafd_loader_deepseek::FAMILIES)?;
        for key in ["CUTEAFD_V41_FITQ2_260_SNAPSHOT", "CUTEAFD_V41_FITQ2_325_SNAPSHOT"] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            // Two builds, one per package, do as well as the combined export.
            let manifest = std::env::var_os(format!("{key}_PROGRAMS")).map_or_else(|| manifest.clone(), std::path::PathBuf::from);
            // The engine's catalog: the target without draft tensors, and the drafter the package was quantized with.
            let drafter_path = drafter.to_str().context("path")?;
            let serve = |extra: &[&str]| super::super::open_catalog(&super::super::exl3_start_tests::serve_args(&snapshot, extra)?);
            let catalog = serve(&["--dspark", "--drafter-snapshot", drafter_path])?;
            assert_eq!(catalog.external_drafter().context("drafter")?.tensors().len(), 2401);
            assert!(!catalog.has_tensor_matching(is_draft_tensor), "the package's BF16 copy is still in the target");
            let plain = serve(&[])?;
            assert!(plain.external_drafter().is_none() && plain.has_tensor_matching(is_draft_tensor));
            assert_eq!(first_difference(&plain, catalog.draft())?, None);
            let input = PlanInput::open_with_families(&snapshot, cuteafd_loader_deepseek::FAMILIES)?;
            let mut options = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(4),
                vision: MediaMode::Off, audio: MediaMode::Off,
                draft_ownership: Some(DraftOwnership::None),
                layout: Some(LayoutOptions {
                    workspace_manifest: Some(manifest.clone()), physical_sms: Some(188),
                    native_mtp_layers: 0, context_tokens: 32768, prefill_rows: 2048,
                    spark_rank_parts: spark_memory::serving_parts_for(4),
                    spark_rank_bytes: spark_memory::serving_bytes_for(4),
                    ..host.layout()
                }),
                ..Default::default()
            };
            let report = input.plan(&options)?;
            ensure!(report.executable(), "{key}: {}", plan::render(&report));
            ensure!(plan::render(&report).contains("native FITQ executable"));
            // The drafter: 7.9 GB of the official checkpoint, not the package's 28.5 GB in BF16, and verify rows for it.
            use cuteafd_core::memory_layout::Category;
            for cards in [1, 2] {
                let plan = |input: &PlanInput, bundled: bool, drafter: Option<std::path::PathBuf>, tp2| -> Result<_> {
                    let mut options = options.clone();
                    let layout = options.layout.as_mut().context("layout")?;
                    layout.rtx_bytes.truncate(1);
                    layout.rtx_bytes.resize(cards, host.layout().rtx_bytes[0]);
                    layout.native_mtp_layers = if bundled || drafter.is_some() { 3 } else { 0 };
                    if bundled { options.draft_ownership = Some(DraftOwnership::BundledDspark); }
                    let layout = options.layout.as_mut().context("layout")?;
                    (layout.v41_drafter_snapshot, layout.tp2_dspark_experts) = (drafter, tp2);
                    let report = input.plan(&options)?;
                    ensure!(report.executable(), "{key} on {cards} cards: {}", plan::render(&report));
                    let drafter = report.memory_layout.as_ref().context("layout")?.devices.iter().flat_map(|device| &device.items)
                        .filter(|item| item.category == Category::Drafter).map(|item| item.bytes).sum::<u64>();
                    Ok((drafter, report.decode_rows, report.memory_layout.as_ref().map(|layout| layout.notes.join("\n")).unwrap_or_default()))
                };
                let (off, on) = (plan(&input, false, None, false)?, plan(&input, false, Some(drafter.clone()), false)?);
                assert_eq!((off.0, off.1), (0, 64));
                assert!((7 << 30..14 << 30).contains(&on.0), "{key}, {cards} cards: the drafter is charged {} B", on.0);
                assert!(on.2.contains("dSpark drafter: "), "{}", on.2);
                println!("{key} {cards} cards: drafter {} B, {} verify rows", on.0, on.1);
                assert_eq!(on.0, plan(&official, true, None, false)?.0, "the official target's own drafter costs the same");
                if cards == 2 {
                    let halves = plan(&input, false, Some(drafter.clone()), true)?;
                    println!("{key} 2 cards, split experts: drafter {} B", halves.0);
                    assert_eq!(halves.0, plan(&official, true, None, true)?.0);
                }
            }
            options.layout.as_mut().unwrap().workspace_manifest = Some(snapshot.join("missing/PROGRAMS.json"));
            let refused = input.plan(&options)?;
            ensure!(!refused.wip_launchable(), "{key}: accepted missing programs");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both V4.1 FITQ snapshots, headers only"]
    fn real_v41_fitq2_solver_and_active_aot() -> Result<()> {
        use super::super::{admission, exl3_start_tests};
        use clap::Parser;
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_inventory;
        use cuteafd_loader_placement::{read_official_v41_catalog, plan::fitq_prefill::Request};
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
        let card = 256usize << 30;
        for gpu in [0, 1] { fixture.configure_memory(&library, gpu, card)?; }
        let root = library.artifact_root();
        let native = root.join("libcuteafd_native.so");
        let manifest = root.join("PROGRAMS.json");
        std::fs::write(root.join("V41_FP8_AOT.json"), "{}")?;
        for (key, class) in [("CUTEAFD_V41_FITQ2_260_SNAPSHOT", SlotClass::M),
            ("CUTEAFD_V41_FITQ2_325_SNAPSHOT", SlotClass::X)] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            let catalog = read_official_v41_catalog(&snapshot)?;
            let (full, _) = exl3_start_tests::programs(&catalog)?;
            for ranks in [1usize, 2] {
                let crate::cli::Commands::ServeNative(mut args) = crate::cli::Cli::try_parse_from([
                    "cuteafd", "serve-native", "--snapshot", snapshot.to_str().context("snapshot")?,
                    "--native-lib", native.to_str().context("library")?, "--embedding-placement", "host",
                    "--rtx-gpus", &ranks.to_string(), "--rtx-expert-layers", "all", "--exl3-prefill", "exact",
                    "--prefill-batch-tokens", "2048", "--prefill-waves", "1", "--prefill-reserve-rows", "2048",
                    "--max-context-tokens", "32768", "--pool-tokens", "131072",
                ])?.command else { anyhow::bail!("serve-native") };
                let catalog = super::super::open_catalog(&args)?;
                assert!(catalog.fitq2().is_some());
                let package = v41_experts::exl3_package(root, &catalog, ranks)?;
                write_slot_programs(&package, GEOMETRY, ranks, class, ORDER, Policy::Exact.into(), false, 2048)?;
                let mut active = full.clone();
                let remove_up = |manifest: &mut serde_json::Value, n: usize| {
                    let entries = manifest["programs"].as_array_mut().unwrap();
                    let before = entries.len();
                    entries.retain(|entry| entry["geometry"]["input_features"] != 5120
                        || entry["geometry"]["output_features"] != n);
                    assert!(entries.len() < before);
                };
                remove_up(&mut active, 2304 / (3 - ranks));
                std::fs::write(&manifest, serde_json::to_vec(&active)?)?;
                // An exact-only package must fail before entering the measured
                // preload window, naming every missing active INT8 shape.
                use cuteafd_loader_placement::plan::fitq_decode::Request as Decode;
                args.fitq_decode = Decode::CORE_INT8;
                let error = admission::prepare_preweight(&library, &catalog, &args)
                    .err().context("accepted exact-only package for core:int8")?;
                let reason = error.to_string();
                for required in ["5120x1280", "1280x32768", "EXL3_DECODE=exact"] {
                    assert!(reason.contains(required), "{error:#}");
                }
                args.fitq_decode = Decode::EXACT;
                let (costs, requests) = expert_inventory(&catalog, &manifest, 2048, ranks, 188, 1, 2048,
                    args.resolved_decode_rows().into(), args.resolved_decode_lanes(), Request::Exact, Default::default())?;
                assert_eq!(costs, admission::expert_demands(&library, &catalog, 2048, ranks)?);
                let solve = || crate::shared::memory::budget::with_resident_weight_limit(
                    cuteafd_loader_placement::placement::ResidentWeights(card as u64),
                    || admission::admit_startup(&library, &catalog, &args, &vec![650 << 20; ranks],
                        admission::prepare_preweight(&library, &catalog, &args)?));
                let placement = solve().with_context(|| format!("{key} TP{ranks}"))?.placement;
                assert_eq!(placement.onboard_layers, 40);
                for rank in 0..ranks {
                    let peak = if ranks == 1 { placement.expert_ranges[0].peak_bytes }
                        else { placement.tp2.context("missing TP2 experts")?.peak_bytes[rank] };
                    let resident = costs.iter().map(|cost| {
                        let bytes = if ranks == 1 { cost.whole } else { cost.half[rank] };
                        assert_eq!(bytes.staging, 0);
                        bytes.resident
                    }).sum::<u64>();
                    assert_eq!(peak, resident + requests.iter().sum::<u64>());
                }
                remove_up(&mut active, 2304 / ranks);
                std::fs::write(&manifest, serde_json::to_vec(&active)?)?;
                let err = solve().err().context("accepted missing active shared FFN program")?;
                let error = format!("{err:#}");
                assert!(error.contains(&format!("5120x{}", 2304 / ranks)) && error.contains("missing native program"), "{error}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both V4.1 FITQ snapshots, headers only"]
    fn real_v41_fitq2_active_core_and_lane_owners() -> Result<()> {
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::read_official_v41_catalog;
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        for (key, class) in [("CUTEAFD_V41_FITQ2_260_SNAPSHOT", SlotClass::M),
            ("CUTEAFD_V41_FITQ2_325_SNAPSHOT", SlotClass::X)] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            let catalog = read_official_v41_catalog(&snapshot)?;
            for ranks in [1, 2] { check_owners(&catalog, class, ranks, &library, None)?; }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both V4.1 FITQ snapshots, headers only"]
    fn real_v41_fitq2_rtx_prefix_arena_and_delivery() -> Result<()> {
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::read_official_v41_catalog;
        for (key, class) in [("CUTEAFD_V41_FITQ2_260_SNAPSHOT", SlotClass::M),
            ("CUTEAFD_V41_FITQ2_325_SNAPSHOT", SlotClass::X)] {
            let snapshot = std::path::PathBuf::from(std::env::var_os(key).context(key)?);
            let catalog = read_official_v41_catalog(&snapshot)?;
            assert!(v41_experts::routed_format(&catalog).is_exl3());
            for policy in [Policy::Exact, Policy::Int8] {
                check_prefix(&catalog, class, [0], policy)?;
                check_prefix(&catalog, class, [0, 1], policy)?;
            }
        }
        Ok(())
    }
}
