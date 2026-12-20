//! Native FITQ inventory for the planner. Physical part names are opaque and
//! cannot be classified as HF module suffixes. Device allocation and serving
//! admission must wait for the native family staging paths.
use super::{Hint, PlanOptions, PlanReport, RuntimeStatus};
use anyhow::{ensure, Context};
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    fitq2::Kind,
};
use cuteafd_loader_placement::{
    formats::fitq2::{routed_slices, DenseSlice, MatrixBytes},
    plan::{checkpoint::CheckpointView, fitq_prefill::Request},
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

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
        what: "Native FITQ 2.0 weight staging is unavailable in this build".into(),
        how: "Serving requires native dense and routed loaders. Matrix slices exclude arena alignment, decoder tables and workspaces.".into(),
    });
    Ok(())
}
