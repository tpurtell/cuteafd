//! Native FITQ 2.0 inventory and executable staging planner seam.
//! Physical part names are opaque and cannot be classified as HF module suffixes.
//! Families stay fail-closed (inventory-only) until they explicitly opt into
//! executable native FITQ 2.0 staging via [`super::family::Family::fitq2_executable_plan`].
use super::{Hint, PlanInput, PlanOptions, PlanReport, RuntimeStatus};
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

fn inventory(view: &CheckpointView, options: &PlanOptions) -> anyhow::Result<Inventory> {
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
    let routed_tp = if sparks == 0 { rtx } else { sparks };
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
) -> anyhow::Result<()> {
    report.quantization = Some("FITQ 2.0".into());
    report.runtime = Some(RuntimeStatus::Planned);
    report.placement_supported = false;
    report.fits = false;
    report.fitq2 = Some(inventory(view, options)?);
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
    if let Some(layout) = &executable.memory_layout {
        ensure!(
            !executable.fits
                || layout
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

    struct TestFitq2Family {
        opt_in: bool,
        tamper_other_bytes: bool,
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
            Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Serving,
                accounting,
                expert_tile_order: self.tile_order,
                memory_layout: None,
                placement_supported: true,
                fits: true,
                hints: Vec::new(),
            }))
        }
    }

    fn write_fixture(dir: &std::path::Path) {
        let signs = [
            ("L0.in.attn", 256usize, 0i64, 0usize),
            ("L0.in.mlp", 256, 0, 0),
            ("L0.in.e0.down", 256, 0, 0),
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
            lin("model.layers.0.mlp.experts.0.gate_proj.weight", [256, 256], "fq6", "L0.in.mlp"),
            lin("model.layers.0.mlp.experts.0.up_proj.weight", [256, 256], "fq6", "L0.in.mlp"),
            lin("model.layers.0.mlp.experts.0.down_proj.weight", [256, 256], "fq6", "L0.in.e0.down"),
        ];
        let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir, 1, 1, Some(Some(128)), &signs, &linears, &exacts);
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

        // 2. Opting-in family with N64Major: executable plan with exact other_bytes == 0.
        static OPEN: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            tile_order: ExpertTileOrder::N64Major,
        };
        static OPEN_REG: [&dyn Family; 1] = [&OPEN];
        let input = PlanInput::open_with_families(dir.path(), &OPEN_REG)?;
        let report = input.plan_spark_count(&options, 2, Some(0))?;
        assert!(report.fits && report.placement_supported);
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
}
