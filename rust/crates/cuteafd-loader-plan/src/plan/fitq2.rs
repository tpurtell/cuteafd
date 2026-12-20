//! Native FITQ 2.0 inventory and executable staging planner seam.
//! Physical part names are opaque and cannot be classified as HF module suffixes.
//! Families stay fail-closed (inventory-only) until they explicitly opt into
//! executable native FITQ 2.0 staging via [`super::family::Family::fitq2_executable_plan`].
use super::{Family, Hint, PlanInput, PlanOptions, PlanReport, RuntimeStatus};
use anyhow::{ensure, Context};
use cuteafd_core::memory_layout::MemoryLayout;
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    fitq2::Kind,
};
pub use cuteafd_loader_placement::formats::fitq2::{
    DenseProjectionStaging, ExpertTileOrder, ResidentAccounting, RoutedLayerStaging,
};
use cuteafd_loader_placement::{
    formats::fitq2::{routed_slices, DenseSlice, MatrixBytes},
    placement::AttentionPlacement,
    plan::{checkpoint::CheckpointView, fitq_prefill::Request},
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const UNAVAILABLE_HINT: &str = "Native FITQ 2.0 weight staging is unavailable in this build";

/// Layout on one participating device for each dense projection.
pub type DenseSlices = BTreeMap<String, DenseSlice>;

/// Stored tensor bytes, excluding file headers and alignment pads. Input
/// bitsets can be shared across routed and dense groups, so count them in
/// their own bucket. The routed code list is ordered by effective width.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Inventory {
    pub exact_bytes: u64,
    pub dense_bytes: u64,
    pub routed_bytes: u64,
    pub input_sign_bytes: u64,
    pub inactive_bytes: u64,
    pub stored_bytes: u64,
    pub routed_tp: usize,
    pub routed_per_rank: BTreeMap<String, MatrixBytes>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_slices: Option<DenseSlices>,
    pub routed_codes: BTreeMap<String, Vec<usize>>,
    /// Routed expert tile storage order once a family opts into executable native staging.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_tile_order: Option<ExpertTileOrder>,
    /// Exact resident weight accounting (`other_bytes == 0`) for an executable native plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident_accounting: Option<ResidentAccounting>,
}

/// Inputs supplied to [`super::family::Family::fitq2_executable_plan`].
pub struct Fitq2PlanContext<'a> {
    pub input: &'a PlanInput,
    pub view: &'a CheckpointView,
    pub options: &'a PlanOptions,
    pub inventory: &'a Inventory,
    pub rtx_gpus: usize,
    pub attention_placement: AttentionPlacement,
}

/// Executable native FITQ 2.0 staging and memory admission plan returned by an opting-in family.
#[derive(Clone, Debug)]
pub struct ExecutablePlan {
    pub runtime: RuntimeStatus,
    pub accounting: ResidentAccounting,
    pub expert_tile_order: ExpertTileOrder,
    pub memory_layout: Option<MemoryLayout>,
    pub placement_supported: bool,
    pub fits: bool,
    pub hints: Vec<Hint>,
}

fn inventory(
    view: &CheckpointView,
    options: &PlanOptions,
    family: Option<&dyn Family>,
) -> anyhow::Result<Inventory> {
    let manifest = view.fitq2().context("missing native FITQ inventory")?;
    let sparks = options.placement.spark_ranks();
    let prefill = options
        .layout
        .as_ref()
        .map_or(options.fitq_prefill, |layout| layout.fitq_prefill);
    // Auto can use A16 if the checkpoint requests another A8 block.
    let rtx = options
        .layout
        .as_ref()
        .map_or(1, |layout| layout.rtx_bytes.len());
    ensure!(
        matches!(rtx, 1 | 2),
        "FITQ expects one or two local RTX devices"
    );
    let routed_world = if sparks == 0 { rtx } else { sparks };
    let routed_tp = family.map_or(routed_world, |family| family.fitq2_routed_tp(sparks, rtx));
    ensure!(
        routed_tp > 0,
        "invalid FITQ routed_tp 0 for sparks={sparks}, rtx={rtx}: must be positive"
    );
    ensure!(
        routed_tp <= routed_world,
        "invalid FITQ routed_tp {routed_tp} for sparks={sparks}, rtx={rtx}: \
         exceeds routed world {routed_world}"
    );
    ensure!(
        routed_world % routed_tp == 0,
        "invalid FITQ routed_tp {routed_tp} for sparks={sparks}, rtx={rtx}: \
         must divide routed world {routed_world}"
    );
    let (routed_layers, routed_per_rank) =
        routed_slices(view, routed_tp, sparks != 0, prefill == Request::Int8)?;
    let count = cuteafd_loader_placement::formats::fitq2::layers(view)?;
    let mut inventory = Inventory {
        routed_tp,
        routed_per_rank,
        routed_codes: routed_layers
            .into_iter()
            .map(|(name, layer)| (name, layer.codes))
            .collect(),
        ..Default::default()
    };
    let active_signs = manifest
        .records
        .iter()
        .filter_map(|(name, r)| match &r.kind {
            Kind::Linear { sign_in, .. } if !mtp(name, count) => Some(sign_in),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    for (name, r) in &manifest.records {
        let bucket = match r.kind {
            Kind::Signs if active_signs.contains(name) => &mut inventory.input_sign_bytes,
            Kind::Signs => &mut inventory.inactive_bytes,
            _ if mtp(name, count) => &mut inventory.inactive_bytes,
            Kind::Exact => &mut inventory.exact_bytes,
            Kind::Linear { .. } if routed(name) => &mut inventory.routed_bytes,
            Kind::Linear { .. } => &mut inventory.dense_bytes,
        };
        for part in r.parts.values() {
            inventory.stored_bytes = inventory
                .stored_bytes
                .checked_add(part.byte_length)
                .context("FITQ stored bytes overflow")?;
            *bucket += part.byte_length;
        }
    }
    ensure!(
        inventory.stored_bytes > inventory.inactive_bytes,
        "no active FITQ tensors"
    );
    Ok(inventory)
}

pub(super) fn inspect(
    report: &mut PlanReport,
    view: &CheckpointView,
    options: &PlanOptions,
    family: Option<&dyn Family>,
) -> anyhow::Result<()> {
    report.quantization = Some("FITQ 2.0".into());
    report.runtime = Some(RuntimeStatus::Planned);
    report.placement_supported = false;
    report.fits = false;
    report.fitq2 = Some(inventory(view, options, family)?);
    report.hints.push(Hint {
        what: UNAVAILABLE_HINT.into(),
        how: "Serving requires native dense and routed loaders. Matrix slices exclude arena alignment, decoder tables and workspaces.".into(),
    });
    Ok(())
}

pub(super) fn apply_executable(
    report: &mut PlanReport,
    executable: ExecutablePlan,
) -> anyhow::Result<()> {
    executable.accounting.validate()?;
    if executable.fits {
        let layout = executable.memory_layout.as_ref().context(
            "FITQ 2.0 executable plan claims fits=true without a solved memory_layout",
        )?;
        ensure!(
            !layout.devices.is_empty(),
            "FITQ 2.0 executable plan claims fits=true with an empty memory_layout"
        );
        ensure!(
            layout
                .devices
                .iter()
                .all(|device| device.used_bytes() <= device.capacity_bytes),
            "FITQ 2.0 executable plan claims fits=true while exceeding device capacity"
        );
    }
    report.hints.retain(|h| h.what != UNAVAILABLE_HINT);
    report.runtime = Some(executable.runtime);
    report.placement_supported = executable.placement_supported;
    report.fits = executable.fits;
    report.memory_layout = executable.memory_layout;
    report.hints.extend(executable.hints);
    let inventory = report
        .fitq2
        .as_mut()
        .context("missing FITQ 2.0 inventory on executable apply")?;
    inventory.expert_tile_order = Some(executable.expert_tile_order);
    inventory.resident_accounting = Some(executable.accounting);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{
        family::{ConfigError, Family, FamilyModel},
        spec::{Component, ModelSpec, TensorRole},
        PlanOptions,
    };
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
    use cuteafd_loader_io::formats::fitq2::fixture::{
        generate_custom_checkpoint, FixtureLinearSpec,
    };
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{
                plan_dense_staging, plan_exact_staging, plan_routed_staging, resident_accounting,
            },
            trellis_core::CoreSplit,
        },
        plan::checkpoint::Checkpoint,
    };

    #[derive(Clone, Copy)]
    enum LayoutMode {
        Solved,
        Missing,
        EmptyDevices,
        OverCapacity,
    }

    struct TestFitq2Family {
        opt_in: bool,
        tamper_other_bytes: bool,
        layout_mode: LayoutMode,
        tile_order: ExpertTileOrder,
    }

    impl Family for TestFitq2Family {
        fn id(&self) -> &'static str {
            "qwen4_moe"
        }
        fn detect(&self, checkpoint: &Checkpoint) -> bool {
            checkpoint.model_type() == Some("qwen4_moe")
        }
        fn runtime(&self) -> RuntimeStatus {
            if self.opt_in {
                RuntimeStatus::Serving
            } else {
                RuntimeStatus::Planned
            }
        }
        fn open(&self, _checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            Err(ConfigError("test family only".into()))
        }
        fn classify(&self, _spec: &ModelSpec, _name: &str) -> Option<TensorRole> {
            None
        }
        fn component_hint(&self, _component: Component) -> Option<Hint> {
            None
        }
        fn fitq2_executable_plan(
            &self,
            ctx: &Fitq2PlanContext<'_>,
        ) -> anyhow::Result<Option<ExecutablePlan>> {
            if !self.opt_in {
                return Ok(None);
            }
            let expected = BTreeMap::from([(
                "model.layers.0.self_attn.q_proj.weight".to_owned(),
                vec![256usize, 256],
            )]);
            let dense = plan_dense_staging(ctx.view, &expected, 0, ctx.rtx_gpus, |_| {
                Some(CoreSplit::Whole)
            })?;
            let routed = plan_routed_staging(
                ctx.view,
                ctx.inventory.routed_tp,
                0,
                ctx.options.placement.spark_ranks() != 0,
                false,
                self.tile_order,
            )?;
            let exact = plan_exact_staging(ctx.view)?;
            let routed_refs: Vec<&RoutedLayerStaging> = routed.values().collect();
            let mut accounting = resident_accounting(&exact, &dense, &routed_refs)?;
            if self.tamper_other_bytes {
                accounting.other_bytes = 64;
            }
            let dense_resident = accounting.exact_bytes
                + accounting.dense_matrix_bytes.total()?
                + accounting.dense_arena_alignment_bytes;
            let routed_resident = accounting.total_resident_bytes - dense_resident;
            let memory_layout = match self.layout_mode {
                LayoutMode::Missing => None,
                LayoutMode::EmptyDevices => Some(MemoryLayout {
                    devices: Vec::new(),
                    pool_tokens: 0,
                    waste: Vec::new(),
                    notes: Vec::new(),
                }),
                LayoutMode::Solved | LayoutMode::OverCapacity => {
                    let cap = if matches!(self.layout_mode, LayoutMode::OverCapacity) {
                        dense_resident.saturating_sub(1)
                    } else {
                        1 << 30
                    };
                    let mut devices = vec![DeviceLayout {
                        kind: DeviceKind::Rtx,
                        index: 0,
                        capacity_bytes: cap,
                        worker_budget_bytes: 0,
                        items: vec![Item::new(
                            Category::Weights,
                            "fitq2_core",
                            "fitq2",
                            dense_resident,
                            Basis::Exact,
                        )],
                        kv_tokens: 0,
                    }];
                    let sparks = ctx.options.placement.spark_ranks();
                    if sparks == 0 {
                        devices[0].items.push(Item::new(
                            Category::Experts,
                            "fitq2_routed",
                            "fitq2",
                            routed_resident,
                            Basis::Exact,
                        ));
                    } else {
                        let spark_cap = ctx.options.spark_budget_bytes.unwrap_or(1 << 30);
                        for rank in 0..sparks {
                            devices.push(DeviceLayout {
                                kind: DeviceKind::Spark,
                                index: rank as u32,
                                capacity_bytes: spark_cap,
                                worker_budget_bytes: spark_cap,
                                items: vec![Item::new(
                                    Category::Experts,
                                    "fitq2_routed",
                                    "fitq2",
                                    routed_resident,
                                    Basis::Exact,
                                )],
                                kv_tokens: 0,
                            });
                        }
                    }
                    Some(MemoryLayout {
                        devices,
                        pool_tokens: 0,
                        waste: Vec::new(),
                        notes: Vec::new(),
                    })
                }
            };
            Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Serving,
                accounting,
                expert_tile_order: self.tile_order,
                memory_layout,
                placement_supported: true,
                fits: true,
                hints: Vec::new(),
            }))
        }
    }

    fn write_fixture_with_intermediate(dir: &std::path::Path, moe_intermediate: usize) {
        let signs = [
            ("L0.in.attn", 256usize, 0i64, 0usize),
            ("L0.in.mlp", 256, 0, 0),
            ("L0.in.e0.down", moe_intermediate, 0, 0),
        ];
        let lin = |record_name: &str, shape: [usize; 2], code: &str, sign_in: &str| {
            FixtureLinearSpec {
                record_name: record_name.into(),
                layer: 0,
                role: "proj".into(),
                shape,
                code: code.into(),
                sign_in: sign_in.into(),
                shard: 0,
            }
        };
        let linears = vec![
            lin("model.layers.0.self_attn.q_proj.weight", [256, 256], "fq6", "L0.in.attn"),
            lin(
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                [moe_intermediate, 256],
                "fq6",
                "L0.in.mlp",
            ),
            lin(
                "model.layers.0.mlp.experts.0.up_proj.weight",
                [moe_intermediate, 256],
                "fq6",
                "L0.in.mlp",
            ),
            lin(
                "model.layers.0.mlp.experts.0.down_proj.weight",
                [256, moe_intermediate],
                "fq6",
                "L0.in.e0.down",
            ),
        ];
        let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir, 1, 1, Some(Some(128)), &signs, &linears, &exacts);
    }

    fn write_fixture(dir: &std::path::Path) {
        write_fixture_with_intermediate(dir, 256);
    }

    struct RoutedTpOverrideFamily {
        inner: TestFitq2Family,
        routed_tp: fn(usize, usize) -> usize,
    }

    impl Family for RoutedTpOverrideFamily {
        fn id(&self) -> &'static str {
            self.inner.id()
        }
        fn detect(&self, checkpoint: &Checkpoint) -> bool {
            self.inner.detect(checkpoint)
        }
        fn runtime(&self) -> RuntimeStatus {
            self.inner.runtime()
        }
        fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            self.inner.open(checkpoint)
        }
        fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
            self.inner.classify(spec, name)
        }
        fn component_hint(&self, component: Component) -> Option<Hint> {
            self.inner.component_hint(component)
        }
        fn fitq2_routed_tp(&self, sparks: usize, rtx: usize) -> usize {
            (self.routed_tp)(sparks, rtx)
        }
        fn fitq2_executable_plan(
            &self,
            ctx: &Fitq2PlanContext<'_>,
        ) -> anyhow::Result<Option<ExecutablePlan>> {
            self.inner.fitq2_executable_plan(ctx)
        }
    }

    #[test]
    fn default_family_stays_fail_closed_and_opt_in_family_enables_executable_plan()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture(dir.path());
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. Default non-opting-in family: inventory-only fail-closed.
        static CLOSED: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static CLOSED_REG: [&dyn Family; 1] = [&CLOSED];
        let input = PlanInput::open_with_families(dir.path(), &CLOSED_REG)?;
        let report = input.plan_spark_count(&options, 2, Some(0))?;
        assert!(!report.fits && !report.placement_supported);
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(report.hints.iter().any(|h| h.what == UNAVAILABLE_HINT));
        let inv = report.fitq2.as_ref().unwrap();
        assert!(inv.resident_accounting.is_none());
        assert!(inv.expert_tile_order.is_none());
        assert!(crate::plan::render(&report).contains("native FITQ inventory only"));

        // 2. Opting-in family with N64Major + solved memory_layout: executable plan with other_bytes == 0.
        static OPEN: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::N64Major,
        };
        static OPEN_REG: [&dyn Family; 1] = [&OPEN];
        let input = PlanInput::open_with_families(dir.path(), &OPEN_REG)?;
        let report = input.plan_spark_count(&options, 2, Some(0))?;
        assert!(report.fits && report.placement_supported);
        assert!(report.memory_layout.is_some());
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert!(!report.hints.iter().any(|h| h.what == UNAVAILABLE_HINT));
        let inv = report.fitq2.as_ref().unwrap();
        assert_eq!(inv.expert_tile_order, Some(ExpertTileOrder::N64Major));
        let acc = inv.resident_accounting.as_ref().unwrap();
        assert_eq!(acc.other_bytes, 0);
        assert!(acc.total_resident_bytes > 0);
        assert!(crate::plan::render(&report).contains("native FITQ executable"));

        // 3. Opting-in family with nonzero other_bytes fails closed!
        static BAD: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: true,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static BAD_REG: [&dyn Family; 1] = [&BAD];
        let input = PlanInput::open_with_families(dir.path(), &BAD_REG)?;
        assert!(input
            .plan_spark_count(&options, 2, Some(0))
            .unwrap_err()
            .to_string()
            .contains("other_bytes"));
        Ok(())
    }

    #[test]
    fn executable_plan_rejects_fits_true_without_solved_memory_layout() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture(dir.path());
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. fits=true with memory_layout=None MUST fail closed so launchable() cannot authorize.
        static NO_LAYOUT: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Missing,
            tile_order: ExpertTileOrder::N64Major,
        };
        static NO_LAYOUT_REG: [&dyn Family; 1] = [&NO_LAYOUT];
        let input = PlanInput::open_with_families(dir.path(), &NO_LAYOUT_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("without a solved memory_layout"),
            "unexpected error: {err:#}"
        );

        // 2. fits=true with an empty devices list MUST fail closed.
        static EMPTY_LAYOUT: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::EmptyDevices,
            tile_order: ExpertTileOrder::N64Major,
        };
        static EMPTY_LAYOUT_REG: [&dyn Family; 1] = [&EMPTY_LAYOUT];
        let input = PlanInput::open_with_families(dir.path(), &EMPTY_LAYOUT_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("empty memory_layout"),
            "unexpected error: {err:#}"
        );

        // 3. fits=true exceeding device capacity MUST fail closed.
        static OVER_CAP: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::OverCapacity,
            tile_order: ExpertTileOrder::N64Major,
        };
        static OVER_CAP_REG: [&dyn Family; 1] = [&OVER_CAP];
        let input = PlanInput::open_with_families(dir.path(), &OVER_CAP_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("exceeding device capacity"),
            "unexpected error: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn default_fitq2_routed_tp_preserves_existing_behavior() -> anyhow::Result<()> {
        static DEFAULT: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        assert_eq!(DEFAULT.fitq2_routed_tp(0, 1), 1);
        assert_eq!(DEFAULT.fitq2_routed_tp(0, 2), 2);
        assert_eq!(DEFAULT.fitq2_routed_tp(1, 1), 1);
        assert_eq!(DEFAULT.fitq2_routed_tp(2, 2), 2);
        assert_eq!(DEFAULT.fitq2_routed_tp(4, 2), 4);
        assert_eq!(DEFAULT.fitq2_routed_tp(8, 2), 8);

        let dir = tempfile::tempdir()?;
        write_fixture_with_intermediate(dir.path(), 512);
        static DEFAULT_REG: [&dyn Family; 1] = [&DEFAULT];
        let input = PlanInput::open_with_families(dir.path(), &DEFAULT_REG)?;
        let view = input.checkpoint().view.as_ref().expect("FITQ 2.0 view");

        let mut layout_2rtx = crate::plan::testing::SimulatedHost::raptor().layout();
        layout_2rtx.fitq_prefill = Request::Exact;
        let mut layout_1rtx = layout_2rtx.clone();
        layout_1rtx.rtx_bytes.truncate(1);

        for (sparks, layout, expected_tp) in [
            (0usize, layout_1rtx, 1usize),
            (0, layout_2rtx.clone(), 2),
            (4, layout_2rtx, 4),
        ] {
            let options = PlanOptions {
                placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
                spark_budget_bytes: Some(1 << 30),
                inventory_host_memory: Some((16 << 30, 8 << 30)),
                layout: Some(layout),
                ..Default::default()
            };
            let mut none_report = crate::plan::empty_report(&input, &options)?;
            inspect(&mut none_report, view, &options, None)?;
            assert_eq!(none_report.fitq2.as_ref().unwrap().routed_tp, expected_tp);

            let planned = input.plan(&options)?;
            assert_eq!(planned.fitq2.as_ref().unwrap().routed_tp, expected_tp);
        }
        Ok(())
    }

    #[test]
    fn custom_fitq2_routed_tp_override_unblocks_ep2_tp4_on_8_sparks() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture_with_intermediate(dir.path(), 512);

        let mut layout = crate::plan::testing::SimulatedHost::raptor().layout();
        layout.fitq_prefill = Request::Exact;
        let options_8 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 8 },
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout.clone()),
            ..Default::default()
        };
        let options_4 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 4 },
            ..options_8.clone()
        };

        // 1. Default Family (`routed_tp = 8`, `width = 512 / 8 = 64`) refuses cleanly on check_slice.
        static DEFAULT_OPEN: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::N64Major,
        };
        static DEFAULT_OPEN_REG: [&dyn Family; 1] = [&DEFAULT_OPEN];
        let default_input = PlanInput::open_with_families(dir.path(), &DEFAULT_OPEN_REG)?;
        let view = default_input
            .checkpoint()
            .view
            .as_ref()
            .expect("FITQ 2.0 view");

        let mut direct_default = crate::plan::empty_report(&default_input, &options_8)?;
        let direct_err = inspect(&mut direct_default, view, &options_8, Some(&DEFAULT_OPEN))
            .expect_err("default routed_tp=8 on moe_intermediate=512 must fail check_slice");
        let direct_msg = format!("{direct_err:#}");
        assert!(
            direct_msg.contains("64") && direct_msg.contains("positive multiple of 128"),
            "unexpected check_slice error: {direct_msg}"
        );
        let plan_err = default_input
            .plan(&options_8)
            .expect_err("plan with default routed_tp=8 must fail check_slice");
        let plan_msg = format!("{plan_err:#}");
        assert!(
            plan_msg.contains("64") && plan_msg.contains("positive multiple of 128"),
            "unexpected plan error: {plan_msg}"
        );
        assert!(default_input
            .plan_spark_count(&options_8, 8, Some(8))
            .is_err());

        // Reference TP4 slice on 4 Sparks (width = 128) to compare against 8-Spark EP2xTP4.
        let baseline_tp4 = default_input.plan(&options_4)?;
        let tp4_inv = baseline_tp4.fitq2.as_ref().unwrap();
        assert_eq!(tp4_inv.routed_tp, 4);

        // 2. Custom Family overriding `fitq2_routed_tp(8, 2) -> 4` passes inspect and full plan.
        fn ep2_tp4(sparks: usize, rtx: usize) -> usize {
            match sparks {
                0 => rtx,
                8 => 4,
                n => n,
            }
        }
        static EP2_TP4: RoutedTpOverrideFamily = RoutedTpOverrideFamily {
            inner: TestFitq2Family {
                opt_in: true,
                tamper_other_bytes: false,
                layout_mode: LayoutMode::Solved,
                tile_order: ExpertTileOrder::N64Major,
            },
            routed_tp: ep2_tp4,
        };
        static EP2_TP4_REG: [&dyn Family; 1] = [&EP2_TP4];
        assert_eq!(EP2_TP4.fitq2_routed_tp(8, 2), 4);
        assert_eq!(EP2_TP4.fitq2_routed_tp(4, 2), 4);
        assert_eq!(EP2_TP4.fitq2_routed_tp(0, 2), 2);

        let override_input = PlanInput::open_with_families(dir.path(), &EP2_TP4_REG)?;
        let override_view = override_input
            .checkpoint()
            .view
            .as_ref()
            .expect("FITQ 2.0 view");

        let mut direct_override = crate::plan::empty_report(&override_input, &options_8)?;
        inspect(&mut direct_override, override_view, &options_8, Some(&EP2_TP4))?;
        let direct_inv = direct_override.fitq2.as_ref().unwrap();
        assert_eq!(direct_inv.routed_tp, 4);
        assert_eq!(direct_inv.routed_per_rank, tp4_inv.routed_per_rank);

        let planned = override_input.plan(&options_8)?;
        assert!(planned.fits && planned.placement_supported);
        assert_eq!(planned.runtime, Some(RuntimeStatus::Serving));
        let inv = planned.fitq2.as_ref().unwrap();
        assert_eq!(inv.routed_tp, 4);
        assert_eq!(inv.routed_per_rank, tp4_inv.routed_per_rank);
        assert_eq!(inv.resident_accounting.as_ref().unwrap().other_bytes, 0);
        let spark_devices = planned
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Spark)
            .count();
        assert_eq!(spark_devices, 8);

        let spark_count_planned = override_input.plan_spark_count(&options_8, 8, Some(8))?;
        assert!(spark_count_planned.fits && spark_count_planned.placement_supported);
        assert_eq!(spark_count_planned.fitq2.as_ref().unwrap().routed_tp, 4);
        Ok(())
    }

    #[test]
    fn invalid_fitq2_routed_tp_overrides_fail_closed() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture_with_intermediate(dir.path(), 512);

        let mut layout_2rtx = crate::plan::testing::SimulatedHost::raptor().layout();
        layout_2rtx.fitq_prefill = Request::Exact;
        let mut layout_1rtx = layout_2rtx.clone();
        layout_1rtx.rtx_bytes.truncate(1);

        let make_options = |sparks: usize, layout: crate::plan::layout::LayoutOptions| PlanOptions {
            placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout),
            ..Default::default()
        };

        fn ret_zero(_: usize, _: usize) -> usize { 0 }
        fn ret_three(_: usize, _: usize) -> usize { 3 }
        fn ret_sixteen(_: usize, _: usize) -> usize { 16 }
        fn ret_two(_: usize, _: usize) -> usize { 2 }
        fn ret_four(_: usize, _: usize) -> usize { 4 }
        fn ret_one(_: usize, _: usize) -> usize { 1 }

        const BASE_INNER: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static ZERO: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_zero };
        static NON_DIVISOR: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_three };
        static TOO_LARGE_SPARK: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_sixteen };
        static TOO_LARGE_RTX1: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_two };
        static TOO_LARGE_RTX2: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_four };
        static LOCAL_EP2_TP1: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_one };

        static ZERO_REG: [&dyn Family; 1] = [&ZERO];
        static NON_DIVISOR_REG: [&dyn Family; 1] = [&NON_DIVISOR];
        static TOO_LARGE_SPARK_REG: [&dyn Family; 1] = [&TOO_LARGE_SPARK];
        static TOO_LARGE_RTX1_REG: [&dyn Family; 1] = [&TOO_LARGE_RTX1];
        static TOO_LARGE_RTX2_REG: [&dyn Family; 1] = [&TOO_LARGE_RTX2];
        static LOCAL_EP2_TP1_REG: [&dyn Family; 1] = [&LOCAL_EP2_TP1];

        let cases: &[(&'static [&'static dyn Family], usize, crate::plan::layout::LayoutOptions, &str)] = &[
            (&ZERO_REG, 8, layout_2rtx.clone(), "must be positive"),
            (&ZERO_REG, 0, layout_2rtx.clone(), "must be positive"),
            (&NON_DIVISOR_REG, 8, layout_2rtx.clone(), "must divide routed world 8"),
            (&TOO_LARGE_SPARK_REG, 8, layout_2rtx.clone(), "exceeds routed world 8"),
            (&TOO_LARGE_RTX1_REG, 0, layout_1rtx, "exceeds routed world 1"),
            (&TOO_LARGE_RTX2_REG, 0, layout_2rtx.clone(), "exceeds routed world 2"),
        ];
        for (reg, sparks, layout, expected_substr) in cases {
            let input = PlanInput::open_with_families(dir.path(), reg)?;
            let view = input.checkpoint().view.as_ref().expect("FITQ 2.0 view");
            let options = make_options(*sparks, layout.clone());

            let mut report = crate::plan::empty_report(&input, &options)?;
            let err = inspect(&mut report, view, &options, Some(reg[0]))
                .expect_err("invalid routed_tp override must fail inspect");
            assert!(
                err.to_string().contains(expected_substr),
                "sparks={sparks}: expected `{expected_substr}` in `{err:#}`"
            );

            let plan_err = input
                .plan(&options)
                .expect_err("invalid routed_tp override must fail plan");
            assert!(
                plan_err.to_string().contains(expected_substr),
                "sparks={sparks}: expected `{expected_substr}` in `{plan_err:#}`"
            );
        }

        // Valid divisor on local 2xRTX (`sparks=0, rtx=2, routed_tp=1` -> EP2xTP1) succeeds cleanly.
        let local_input = PlanInput::open_with_families(dir.path(), &LOCAL_EP2_TP1_REG)?;
        let local_report = local_input.plan(&make_options(0, layout_2rtx))?;
        assert_eq!(local_report.fitq2.as_ref().unwrap().routed_tp, 1);
        Ok(())
    }
}
