//! Mount a placed native dense shard independently of serving qualification.
use super::head::GlmfHead;
use crate::shared::experts::rtx::exl3::glmf_fitq2::draft::DraftBank;
pub(crate) mod decode;
pub mod mtp;
mod routed;
pub mod push;
pub mod runtime;
use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{
        DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2SourceReader, StagingStats, stage_bf16_rows,
        stage_dense_projections, stage_exact_tensors, stage_routed_layer, take_dense_weights,
    },
    memory::{
        DeviceAllocation,
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{
    DenseRank, HEAD, Split, layer_leaf, routed_programs, spark_executions, spark_workspace, split_experts,
};
pub use routed::load_routed;
use std::collections::BTreeMap;

use cuteafd_loader_glm5_flash::placement::families::glm5_flash::{
    GlmfInputs,
    admission::{
        AdmittedGlmf, ProcessOwners,
        fitq2::{Rtx, admit_rtx, check_decode_codes},
    },
};
use cuteafd_loader_placement::plan::{
    checkpoint::CheckpointView,
    fitq_decode::RoutedPrograms,
    fitq_prefill::Policy,
};

/// Resolve the same local package, TP width and row capacities as the RTX mount.
/// This CPU-only entry point does not change launch selection.
pub fn admit_local<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    devices: &[i32],
    package: &std::path::Path,
    policy: impl Into<RoutedPrograms>,
    process: ProcessOwners,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>)> {
    let rtx = local_rtx(view, &input, devices, package, policy.into())?;
    admit_rtx(view, input, sms, rtx, process)
}

fn local_rtx<'a>(
    view: &CheckpointView,
    input: &GlmfInputs<'_>,
    devices: &'a [i32],
    package: &std::path::Path,
    policy: RoutedPrograms,
) -> Result<Rtx<'a>> {
    validate_geometry(input)?;
    let (requests, int8_codes) = rtx_requests(view, input, package, policy)?;
    Ok(Rtx { devices, policy, requests, int8_codes })
}

fn validate_geometry(input: &GlmfInputs<'_>) -> Result<()> {
    crate::shared::experts::service::glmf_fitq2::validate_geometry(input.cfg)
}

/// The scratch and output of the installed programs, and the expert codes their INT8 decode was checked for.
fn rtx_requests(
    view: &CheckpointView,
    input: &GlmfInputs<'_>,
    package: &std::path::Path,
    policy: RoutedPrograms,
) -> Result<(Vec<(String, usize)>, Vec<usize>)> {
    let rows = cuteafd_loader_glm5_flash::serving_capacity::glmf_expert_rows(
        input.prefill_rows,
        input.decode_rows,
    );
    rtx_requests_for_rows(view, input, package, policy, usize::try_from(rows)?)
}

fn rtx_requests_for_rows(
    view: &CheckpointView,
    input: &GlmfInputs<'_>,
    package: &std::path::Path,
    policy: RoutedPrograms,
    rows_usize: usize,
) -> Result<(Vec<(String, usize)>, Vec<usize>)> {
    use cuteafd_core::{Exl3RowPolicy, ExpertGeometry};
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::{
        formats::fitq2::Fitq2RoutedPrograms, placement::rtx_onboard::routed_capacity_manifest,
        plan::fitq_prefill::Policy,
    };
    let programs = routed_programs(view)?;
    if programs.is_some_and(|programs| programs.abi().is_paired()) {
        check_decode_codes(view, policy.decode, &[])?;
    }
    let routed_policy = programs.map_or(policy, |p| p.rtx(policy.prefill, policy.decode));
    let owners = routed::requests(package, input.gpus.len(), rows_usize, routed_policy)?.owners;
    let mut int8_codes = Vec::new();
    if let Some(programs) = programs {
        let row_policy = Exl3RowPolicy::for_geometry(ExpertGeometry::GLM5_FLASH);
        let codes: std::collections::BTreeSet<_> = cuteafd_loader_placement::formats::fitq2::fitq2_layer_codes(view)?
            .into_values()
            .flatten()
            .collect();
        for capacity in routed_policy.capacities(row_policy, rows_usize)? {
            let meta =
                routed_capacity_manifest(package, Exl3Codebook::FitqF32, capacity, routed_policy)?;
            let export = routed_policy.export(capacity);
            programs
                .check_slot_export(&meta)
                .with_context(|| format!("GLM Flash FITQ 2.0 routed export {export}"))?;
            routed_policy.check_codes(capacity, &meta, codes.iter().copied())?;
            if let Fitq2RoutedPrograms::Paired(pair) = programs {
                ensure!(
                    meta["bits"] == serde_json::json!(pair),
                    "GLM Flash paired FITQ 2.0 checkpoint requires paired {pair:?} export at {export}"
                );
            }
        }
        if policy.decode == Policy::Int8 {
            int8_codes.extend(codes);
        }
    }
    Ok((owners, int8_codes))
}

/// Validate one explicit RTX prefix plus Spark TP suffix. Supply an RTX package
/// exactly when the prefix is nonempty. No handshakes or device allocations.
pub fn admit_split<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    devices: &[i32],
    rtx_package: Option<&std::path::Path>,
    spark_packages: &[&std::path::Path],
    policy: impl Into<RoutedPrograms>,
    process: ProcessOwners,
) -> Result<(
    AdmittedGlmf,
    Vec<DenseRank<'a>>,
    crate::shared::placement::SparkAdmission,
)> {
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::pinned_prefix;
    let policy = policy.into();
    validate_geometry(&input)?;
    let count = pinned_prefix(&input)?;
    let split = split_experts(view, &input, Some(spark_packages), policy)?;
    let (target, plans, worker) = solve_split(
        view,
        input,
        sms,
        devices,
        rtx_package,
        SparkBank::Installed(spark_packages),
        split,
        policy,
        process,
        None,
        count > 0,
    )?;
    Ok((
        target,
        plans,
        worker.context("missing pinned Spark admission")?,
    ))
}

/// Choose the local prefix and Spark TP suffix with the common pool-first
/// solver. A fully local winner has no worker admission or endpoint owners.
pub fn admit_auto<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    devices: &[i32],
    rtx_package: &std::path::Path,
    spark_packages: &[&std::path::Path],
    policy: impl Into<RoutedPrograms>,
    process: ProcessOwners,
) -> Result<(
    AdmittedGlmf,
    Vec<DenseRank<'a>>,
    Option<crate::shared::placement::SparkAdmission>,
)> {
    let policy = policy.into();
    validate_geometry(&input)?;
    ensure!(
        input.onboard == cuteafd_loader_placement::placement::Onboard::Auto
            && input.spark_ranks > 0,
        "automatic FITQ split requires Auto and Spark ranks"
    );
    let split = split_experts(view, &input, Some(spark_packages), policy)?;
    solve_split(
        view,
        input,
        sms,
        devices,
        Some(rtx_package),
        SparkBank::Installed(spark_packages),
        split,
        policy,
        process,
        None,
        true,
    )
}

#[derive(Clone, Copy)]
enum SparkBank<'a> {
    Installed(&'a [&'a std::path::Path]),
    /// This build holds no layouts of the Sparks.
    Remote,
}

fn solve_split<'a>(
    view: &'a CheckpointView,
    mut input: GlmfInputs<'_>,
    sms: usize,
    devices: &[i32],
    rtx_package: Option<&std::path::Path>,
    bank: SparkBank<'_>,
    split: Split,
    policy: RoutedPrograms,
    process: ProcessOwners,
    push: Option<&push::group::Price<'_>>,
    needs_rtx: bool,
) -> Result<(
    AdmittedGlmf,
    Vec<DenseRank<'a>>,
    Option<crate::shared::placement::SparkAdmission>,
)> {
    use crate::shared::placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission};
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::{
        admit_rtx_push, admit_workers_with_decode_rtx,
    };
    use cuteafd_transport::worker_selection::ModelAdmission;
    if let SparkBank::Installed(packages) = bank {
        ensure!(packages.len() == input.spark_ranks, "missing per-rank FITQ Spark package");
    }
    let programs = policy.for_sparks();
    if let Split::Cards(why) = split {
        input.spark_ranks = 0;
        let package = rtx_package.context("missing RTX package")?;
        let admitted = match push {
            Some(price) => local_rtx(view, &input, devices, package, policy)
                .and_then(|rtx| admit_rtx_push(view, input, sms, rtx, process, price)),
            None => admit_local(view, input, sms, devices, package, policy, process),
        };
        let (admitted, plans) = match why {
            Some(why) => {
                let admitted = admitted.with_context(|| why.clone())?;
                tracing::warn!("{why}");
                admitted
            }
            None => admitted?,
        };
        return Ok((admitted, plans, None));
    }
    let (requests, int8_codes, decode_rtx) = if !needs_rtx {
        ensure!(
            rtx_package.is_none(),
            "unexpected RTX package without local expert layers"
        );
        // The Sparks hold every layer, and their programs answer for the codes.
        let codes = cuteafd_loader_placement::formats::fitq2::fitq2_layer_codes(view)?;
        (Vec::new(), codes.into_values().flatten().collect(), None)
    } else {
        let package = rtx_package.context("missing RTX package")?;
        let (requests, int8_codes) = rtx_requests(view, &input, package, policy)?;
        let decode_rtx = if input.expert_swap_boundary.is_enabled() {
            let decode_rows = usize::try_from(input.decode_rows)?;
            let (d_requests, d_int8_codes) =
                rtx_requests_for_rows(view, &input, package, policy, decode_rows)?;
            Some(Rtx {
                devices,
                requests: d_requests,
                int8_codes: d_int8_codes,
                policy,
            })
        } else {
            None
        };
        (requests, int8_codes, decode_rtx)
    };
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let executions = spark_executions(&input, programs)?;
    let model = |link: cuteafd_loader_placement::placement::SparkEndpointOwners| {
        ModelAdmission::new(vec![link.endpoint], link.rings, executions.clone())
    };
    // A coordinator-only build has no SM121 manifests. Price the same
    // exporter recipe for each TP rank and check the worker's actual owners
    // against that bound in the shared handshake.
    let recipe = match bank {
        SparkBank::Installed(_) => None,
        SparkBank::Remote => {
            let routed = routed_programs(view)?.context("missing FITQ routed programs")?;
            Some(spark_workspace(routed, input.spark_ranks, &executions, programs)?)
        }
    };
    admit_workers_with_decode_rtx(
        view,
        input,
        sms,
        Rtx {
            devices,
            requests,
            int8_codes,
            policy,
        },
        decode_rtx,
        process,
        push.map(|price| price as _),
        |link| {
            let model = model(link)?;
            if let Some(bytes) = recipe { return Ok(vec![bytes; link.ranks]); }
            let SparkBank::Installed(spark_packages) = bank else { unreachable!("a remote bank is priced by the recipe") };
            spark_packages
                .iter()
                .enumerate()
                .map(|(rank, package)| {
                    SparkAdmission::fitq2_tp_workspace(
                        &model,
                        geometry,
                        link.ranks,
                        rank,
                        package,
                        programs,
                        cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                    )
                })
                .collect()
        },
        |working, link, ranks, caps| {
            let model = model(link)?;
            let admission = match bank {
                SparkBank::Installed(spark_packages) => {
                    let inputs = ranks.iter().enumerate().map(|(rank, plans)| {
                        Ok(Fitq2SparkRankInput {
                            plans, package: spark_packages[rank], device_budget: usize::try_from(caps[rank])?,
                        })
                    }).collect::<Result<Vec<_>>>()?;
                    SparkAdmission::plan_fitq2(
                        view, geometry, working, link.ranks, model, programs, &inputs,
                    )?
                }
                SparkBank::Remote => {
                    let workspace_bound = recipe.context("missing Spark workspace bound")?;
                    let inputs = ranks.iter().enumerate().map(|(rank, plans)| {
                        Ok(Fitq2RemoteSparkRankInput {
                            plans, workspace_bound, device_budget: usize::try_from(caps[rank])?,
                        })
                    }).collect::<Result<Vec<_>>>()?;
                    SparkAdmission::plan_fitq2_remote_workers(
                        view, geometry, working, link.ranks, model, programs, &inputs,
                    )?
                }
            };
            let (layers, assignments) = admission.admitted();
            ensure!(layers == working.spark_layers, "invalid FITQ Spark layers");
            let owners = admission
                .execution_owners()
                .context("missing FITQ Spark execution owners")?
                .to_vec();
            let assignments = assignments.to_vec();
            Ok((admission, assignments, owners))
        },
    )
}

/// Keys inside each layer match GlmfLayer::core. The exact map holds raw checkpoint
/// views, matrices decoded to BF16 and any prepared attention views under their native arena keys.
pub struct DenseWeights<'a> {
    staged_embedding: Option<crate::shared::fitq2_staging::StagedView<'a>>,
    pub mtp_routed: Option<DraftBank<'a>>,
    pub head: Option<GlmfHead<'a>>,
    pub layers: BTreeMap<usize, BTreeMap<String, CoreWeights<'a>>>,
    pub exact: BTreeMap<String, Allocation<'a>>,
    pub stats: StagingStats,
}

/// Coordinator weights and local execution lanes. A selected Spark suffix
/// still needs its worker handshake before the engine can run.
pub struct TargetMount<'a> {
    pub admitted: AdmittedGlmf,
    pub routed: Vec<crate::shared::experts::rtx::exl3::Exl3Tp2<'a>>,
    pub target: Vec<DenseWeights<'a>>,
    pub workers: Option<crate::shared::placement::SparkAdmission>,
}

/// Mount only the winning target placement. Auto can select either endpoint
/// of the split, including zero RTX lanes even when an RTX package was supplied.
pub fn load_target<'a>(
    view: &CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    devices: &[Device<'a>],
    rtx_package: Option<&std::path::Path>,
    spark_packages: &[&std::path::Path],
    policy: impl Into<RoutedPrograms>,
    process: ProcessOwners,
) -> Result<TargetMount<'a>> {
    use cuteafd_loader_placement::placement::Onboard;
    let ordinals = devices.iter().map(|d| d.id).collect::<Vec<_>>();
    let package = || rtx_package.context("missing RTX package");
    let (admitted, plans, workers) = if input.spark_ranks == 0 {
        ensure!(
            spark_packages.is_empty(),
            "unexpected Spark packages for local FITQ target"
        );
        let (admitted, plans) =
            admit_local(view, input, sms, &ordinals, package()?, policy, process)?;
        (admitted, plans, None)
    } else if input.onboard == Onboard::Auto {
        admit_auto(
            view,
            input,
            sms,
            &ordinals,
            package()?,
            spark_packages,
            policy,
            process,
        )?
    } else {
        let (admitted, plans, workers) = admit_split(
            view,
            input,
            sms,
            &ordinals,
            rtx_package,
            spark_packages,
            policy,
            process,
        )?;
        (admitted, plans, Some(workers))
    };
    let has_rtx = !admitted.working.rtx_layers.is_empty()
        || admitted
            .static_expert_cache
            .as_ref()
            .is_some_and(|c| !c.rtx_layers.is_empty());
    ensure!(
        workers.is_some() == !admitted.working.spark_layers.is_empty()
            && admitted.fitq2_workspace.is_some() == has_rtx,
        "inconsistent FITQ execution owners"
    );
    let (routed, target) = mount_selected(view, &admitted, devices, rtx_package, &plans)?;
    Ok(TargetMount { admitted, routed, target, workers })
}

fn mount_selected<'a>(
    view: &CheckpointView,
    admitted: &AdmittedGlmf,
    devices: &[Device<'a>],
    package: Option<&std::path::Path>,
    plans: &[DenseRank<'_>],
) -> Result<(Vec<crate::shared::experts::rtx::exl3::Exl3Tp2<'a>>, Vec<DenseWeights<'a>>)> {
    let has_rtx = !admitted.working.rtx_layers.is_empty()
        || admitted
            .static_expert_cache
            .as_ref()
            .is_some_and(|c| !c.rtx_layers.is_empty());
    let routed = if !has_rtx {
        Vec::new()
    } else {
        load_routed(view, admitted, devices, package.context("missing RTX package")?)?
    };
    Ok((routed, mount_target(devices, plans)?))
}

fn mount_target<'a>(
    devices: &[Device<'a>],
    plans: &[DenseRank<'_>],
) -> Result<Vec<DenseWeights<'a>>> {
    use cuteafd_core::memory_layout::ArenaTag;
    ensure!(
        !devices.is_empty() && devices.len() == plans.len(),
        "missing target rank"
    );
    let mut target = Vec::with_capacity(devices.len());
    for (&device, plan) in devices.iter().zip(plans) {
        let arena = DeviceWeightArena::new(
            device,
            plan.layout().clone(),
            ArenaTag::weights("glmf/target"),
        )?;
        target.push(load_dense(plan, device, &arena)?);
    }
    Ok(target)
}

/// Weight-only mount. The target lanes retain their execution workspace. The
/// native MTP bank has no executor, KV or execution scratch in this path.
pub struct LocalMtpMount<'a> {
    pub admitted: AdmittedGlmf,
    pub routed: Vec<crate::shared::experts::rtx::exl3::Exl3Tp2<'a>>,
    pub target: Vec<DenseWeights<'a>>,
    pub draft: DenseWeights<'a>,
}

/// Keep the admission and mount together so neither the draft plan nor its
/// allocation can escape ahead of the target readers.
pub fn load_local_with_mtp<'a>(
    view: &CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    devices: &[Device<'a>],
    package: &std::path::Path,
    policy: impl Into<RoutedPrograms>,
    process: ProcessOwners,
) -> Result<LocalMtpMount<'a>> {
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::admit_rtx_with_mtp;
    let ordinals = devices.iter().map(|d| d.id).collect::<Vec<_>>();
    let rtx = local_rtx(view, &input, &ordinals, package, policy.into())?;
    let (admitted, plans, draft) = admit_rtx_with_mtp(view, input, sms, rtx, process)?;
    ensure!(
        admitted.solved.decisions.draft_home == Some(0),
        "expected local MTP on rank zero"
    );
    let routed = load_routed(view, &admitted, devices, package)?;
    let (target, draft) = mount_dense_with_mtp(devices, &plans, &draft)?;
    Ok(LocalMtpMount {
        admitted,
        routed,
        target,
        draft,
    })
}

pub(super) fn mount_nextn<'a>(device: Device<'a>, view: &CheckpointView) -> Result<DenseWeights<'a>> {
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    let draft = DenseRank::mtp(view, ExpertTileOrder::InputMajor)?;
    mount_draft(device, &draft)
}

fn mount_dense_with_mtp<'a>(
    devices: &[Device<'a>],
    plans: &[DenseRank<'_>],
    draft: &DenseRank<'_>,
) -> Result<(Vec<DenseWeights<'a>>, DenseWeights<'a>)> {
    let target = mount_target(devices, plans)?;
    // Only Rc-backed views escape load_dense. The last reader and its pinned
    // MLA window have gone away before the DraftLoad allocation.
    Ok((target, mount_draft(devices[0], draft)?))
}

fn mount_draft<'a>(device: Device<'a>, draft: &DenseRank<'_>) -> Result<DenseWeights<'a>> {
    use cuteafd_core::memory_layout::ArenaTag;
    let arena = DeviceWeightArena::new(
        device,
        draft.layout().clone(),
        ArenaTag::drafter_weights("glmf/draft"),
    )?;
    load_dense(draft, device, &arena)
}

fn load_dense<'a>(
    plan: &DenseRank<'_>,
    device: Device<'a>,
    arena: &DeviceWeightArena<'a>,
) -> Result<DenseWeights<'a>> {
    ensure!(
        arena.layout() == plan.layout(),
        "GLM Flash FITQ dense arena differs from admission"
    );
    let mut sink = DeviceWeightArenaSink::new(device, arena)?;
    let mut stats = stage(plan, &mut sink)?;
    let dense = crate::shared::experts::rtx::dense::DenseLoad::mount(device.library);
    for a in plan.absorptions() {
        let part = &a.source.part;
        let source = crate::shared::experts::rtx::dense::Rect {
            name: a.source.record_name.clone(),
            path: plan.snapshot().join(&part.shard),
            base: part.byte_offset,
            rows: a.rows.clone(),
            row_bytes: a.latent * 2,
            cols: 0..a.latent * 2,
        };
        sink.transform_pair(&a.uk, &a.uv, |uk, uv| {
            crate::shared::speculation::weights::absorb_into(
                &dense,
                source,
                a.heads,
                a.nope,
                a.value,
                a.latent,
                uk,
                uv,
                std::ptr::null_mut(),
            )
        })?;
        stats.peak_transient_bytes = stats.peak_transient_bytes.max(a.pinned);
    }
    // Release the pinned MLA reader before the routed staging budget takes over.
    drop(dense);
    let routed = plan
        .mtp_routed()
        .map(|r| stage_routed_layer(plan.snapshot(), r, &mut sink))
        .transpose()?;
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::EMBEDDING;
    let staged_embedding = plan.layout().view(EMBEDDING).map(|view| {
        let exact = plan.exact().iter().any(|t| t.record_name == EMBEDDING
            && t.dtype == cuteafd_core::DType::Bf16 && t.part.byte_length == view.bytes() as u64);
        let decoded = plan.decoded().iter().any(|d| d.record_name == EMBEDDING && d.bytes() == view.bytes());
        ensure!(exact != decoded, "FITQ embedding must have exactly one BF16 landing");
        sink.staged_view(arena, EMBEDDING)
    }).transpose()?;
    let mut exact = sink.into_allocations()?;
    let mtp_routed = if let Some((r, staged)) = plan.mtp_routed().zip(routed) {
        ensure!(
            staged.peak_transient_bytes as u64 <= r.transient_expert_staging_bytes,
            "MTP routed staging exceeded planned peak ({} > {} bytes)",
            staged.peak_transient_bytes,
            r.transient_expert_staging_bytes
        );
        stats = combined_stats(stats, staged);
        for (name, _) in &r.arena_regions {
            exact
                .remove(name)
                .with_context(|| format!("missing MTP routed buffer {name}"))?;
        }
        // SAFETY: DenseRank::mtp checked every absolute NextN record. This
        // exact plan was staged above and into_allocations verified coverage.
        Some(unsafe { DraftBank::mounted(r, plan.a8_block(), arena, staged)? })
    } else {
        None
    };
    bind_dense(plan, exact, staged_embedding, mtp_routed, stats)
}

fn bind_dense<'a>(
    plan: &DenseRank<'_>,
    mut exact: BTreeMap<String, Allocation<'a>>,
    staged_embedding: Option<crate::shared::fitq2_staging::StagedView<'a>>,
    mtp_routed: Option<DraftBank<'a>>,
    stats: StagingStats,
) -> Result<DenseWeights<'a>> {
    let weights = take_dense_weights(plan.projections(), &mut exact)?;
    ensure!(
        exact.len() == plan.exact().len() + plan.decoded().len() + plan.packed().len()
            + 2 * plan.absorptions().len()
            && plan
                .absorptions()
                .iter()
                .all(|a| exact.contains_key(&a.uk.0) && exact.contains_key(&a.uv.0))
            && plan
                .exact()
                .iter()
                .all(|t| exact.contains_key(&t.record_name))
            && plan
                .decoded()
                .iter()
                .all(|d| exact.contains_key(&d.record_name))
            && plan.packed().iter().all(|v| exact.contains_key(&v.name)),
        "GLM Flash FITQ exact views differ from plan"
    );
    let (head, layers) = bind(plan, weights, stats)?;
    // BF16 in the package, or decoded to it. An encoded head is not among the exact views.
    let head = match exact.remove(HEAD) {
        Some(rows) => Some(GlmfHead::Bf16(DeviceAllocation::from_allocation(rows))),
        None => head.map(GlmfHead::K6),
    };
    Ok(DenseWeights {
        staged_embedding,
        mtp_routed,
        head,
        layers,
        exact,
        stats,
    })
}

// Each pass drops its staging buffers before the next pass.
fn combined_stats(first: StagingStats, second: StagingStats) -> StagingStats {
    StagingStats {
        peak_transient_bytes: first.peak_transient_bytes.max(second.peak_transient_bytes),
    }
}

fn stage(plan: &DenseRank<'_>, sink: &mut dyn Fitq2ArenaSink) -> Result<StagingStats> {
    let mut peak = stage_exact_tensors(plan.snapshot(), plan.exact(), sink)?;
    for matrix in plan.decoded() {
        stage_bf16_rows(&plan.open_rows(matrix)?, &matrix.record_name, sink)?;
        peak = peak.max(matrix.host);
    }
    let mut reader = Fitq2SourceReader::new(plan.snapshot());
    for view in plan.packed() {
        let mut dst = 0;
        for part in &view.parts {
            let mut scratch = vec![0; part.scratch()];
            peak = peak.max(scratch.capacity());
            let source = &part.source.part;
            let bytes = if let Some(heads) = part.heads {
                reader.read_exact_at(source, 0, &mut scratch)?;
                cuteafd_loader_placement::kda::validate_a_log(&scratch, heads)?;
                &scratch[part.offset..part.offset + part.bytes]
            } else if part.widen {
                let (raw, out) = scratch.split_at_mut(part.bytes / 2);
                reader.read_exact_at(source, part.offset as u64, raw)?;
                for (src, dst) in raw.chunks_exact(2).zip(out.chunks_exact_mut(4)) {
                    dst[2..].copy_from_slice(src);
                }
                &*out
            } else {
                reader.read_exact_at(source, part.offset as u64, &mut scratch)?;
                &scratch[..]
            };
            sink.write_view(&view.name, dst, bytes)?;
            dst += bytes.len();
        }
    }
    let mut stats = stage_dense_projections(plan.snapshot(), plan.projections(), sink)?;
    stats.peak_transient_bytes = stats.peak_transient_bytes.max(peak);
    Ok(stats)
}

type Layers<T> = BTreeMap<usize, BTreeMap<String, T>>;

fn bind<T>(
    plan: &DenseRank<'_>,
    mut weights: BTreeMap<String, T>,
    stats: StagingStats,
) -> Result<(Option<T>, Layers<T>)> {
    ensure!(
        stats.peak_transient_bytes as u64 <= plan.peak_transient_bytes(),
        "GLM Flash FITQ dense scratch exceeded its planned peak"
    );
    ensure!(
        weights
            .keys()
            .map(String::as_str)
            .eq(plan.projections().iter().map(|p| p.stem.as_str())),
        "GLM Flash FITQ dense weights differ from planned stems"
    );
    let head = weights.remove("lm_head");
    let mut layers = Layers::new();
    for (stem, weight) in weights {
        let (layer, leaf) = layer_leaf(&stem).context("invalid GLM Flash FITQ projection")?;
        layers.entry(layer).or_default().insert(leaf.into(), weight);
    }
    Ok((head, layers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::fitq2_staging::HostArenaSink;
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::generate_dense_checkpoint;
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};

    #[test]
    fn glmf_fitq2_mtp_mount() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::generate_mtp_checkpoint;
        use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, plan_routed_staging};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let order = ExpertTileOrder::InputMajor;
        generate_dense_checkpoint(dir.path())?;
        let baseline = CheckpointView::select(dir.path(), CoreView::Original)?;
        let target = DenseRank::prepared(&baseline, 0, 1, None, 0)?.unwrap();
        assert!(DenseRank::mtp(&baseline, order).is_err());
        for code in [
            "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
            "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "plain8", "fq6", "bf16",
        ] {
            generate_mtp_checkpoint(dir.path(), code)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let backbone = DenseRank::prepared(&view, 0, 1, None, 0)?.unwrap();
            assert_eq!(target.layout(), backbone.layout());
            assert!(backbone.mtp_routed().is_none());
            assert_eq!(
                plan_routed_staging(&view, 1, 0, false, false, order)?.len(),
                2
            );
            let plan = DenseRank::mtp(&view, order)?;
            let bank = plan.mtp_routed().unwrap();
            assert_eq!(bank.projections.len(), 6);
            assert_eq!(bank.tiers.len(), 2);
            let (mounted, weights) = mount_dense_with_mtp(&[device], &[backbone], &plan)?;
            assert!(mounted[0].head.is_some());
            assert!(weights.head.is_none());
            assert_eq!(weights.layers.len(), 1);
            let cfg = super::super::GlmNextConfig::from_hf(&view.config()?)?;
            mtp::check_mounted_input(&weights, &mounted[0], &cfg)?;
            let mut reference = HostArenaSink::new(plan.layout().clone());
            let mut dense = stage(&plan, &mut reference)?;
            let check = |name: &str, buf: cuteafd_ffi::CuteafdDeviceBuffer| -> Result<()> {
                let mut got = vec![0; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                assert_eq!(got, reference.view_bytes(name)?);
                Ok(())
            };
            let stem = "model.language_model.layers.2.eh_proj";
            if code == "bf16" {
                let name = format!("{stem}.weight");
                assert_eq!(weights.layers[&2].len(), 7);
                let buf = weights.exact[&name].buffer;
                assert_eq!(buf.bytes, 256 * 512 * 2);
                check(&name, buf)?;
                let programs = library.programs()?;
                // The memory fixture has no AOT projection. Reject the absent
                // program at load time, before the first draft step.
                let err = mtp::InputProjection::load(&weights, &mounted[0], &cfg, &programs, 3, Default::default())
                    .err()
                    .expect("missing BF16 program accepted");
                assert!(
                    matches!(
                        err.downcast_ref::<cuteafd_ffi::draft_projection::ProjectionError>(),
                        Some(cuteafd_ffi::draft_projection::ProjectionError::Shape {
                            k: 512,
                            n: 256,
                            ..
                        })
                    ),
                    "{err:#}"
                );
            } else {
                assert_eq!(weights.layers[&2].len(), 8);
                let eh = &weights.layers[&2]["eh_proj"];
                assert_eq!(eh.shape, [256, 512]);
                check(&format!("{stem}.trellis"), eh.payload.buffer)?;
                check(&format!("{stem}.suh"), eh.suh.buffer)?;
                check(&format!("{stem}.svh"), eh.svh.buffer)?;
            }
            assert!(
                weights
                    .exact
                    .contains_key("model.language_model.layers.2.w_uk")
            );
            assert!(
                weights
                    .exact
                    .contains_key("model.language_model.layers.2.shared_head.norm.weight")
            );
            let routed = weights.mtp_routed.unwrap();
            let mut host = HostArenaSink::new(bank.arena_layout("reference")?);
            let bank_stats = stage_routed_layer(view.snapshot(), bank, &mut host)?;
            host.verify_complete()?;
            assert_eq!(bank_stats, routed.stats);
            assert_eq!(routed.layer(), cfg.layers);
            assert_eq!(
                routed.tiers(),
                cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K2P5_Q2K3P5_TIERS
            );
            // This generated checkpoint exercises real mounted views, but
            // its miniature dimensions must never reach a native launch.
            assert!(
                routed
                    .requests(dir.path(), 1)
                    .unwrap_err()
                    .to_string()
                    .contains("geometry")
            );
            dense.peak_transient_bytes =
                dense.peak_transient_bytes.max(plan.absorptions()[0].pinned);
            assert_ne!(dense.peak_transient_bytes, bank_stats.peak_transient_bytes);
            let peak = dense
                .peak_transient_bytes
                .max(bank_stats.peak_transient_bytes);
            assert_eq!(weights.stats.peak_transient_bytes, peak);
            assert!(peak as u64 <= plan.peak_transient_bytes());
            // Exercise both orders so a larger second pass must raise the measured peak.
            assert_eq!(combined_stats(bank_stats, dense), weights.stats);
            // Reconstruct the arena base from an MLA view. The routed
            // executor must use the exact admitted offsets in that same arena.
            let uk = "model.language_model.layers.2.w_uk";
            let base =
                weights.exact[uk].buffer.ptr as usize - plan.layout().view(uk).unwrap().offset();
            drop(weights.layers);
            drop(weights.exact);
            for (name, bytes) in &bank.arena_regions {
                let buf = routed.buffer(name)?;
                assert_eq!(
                    buf.ptr as usize,
                    base + plan.layout().view(name).unwrap().offset()
                );
                assert_eq!(buf.bytes, *bytes);
                let mut got = vec![0; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                assert_eq!(got, host.view_bytes(name)?);
            }
        }
        Ok(())
    }

    /// Both cards' views of a package with an `int8row` embedding are those of the package with the same rows in BF16.
    #[test]
    fn glmf_fitq2_int8row_embedding_mounts_as_bf16() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{
            EMBEDDING, generate_fixture_with_codes, store_embedding,
        };
        use cuteafd_loader_io::formats::fitq2::{DECODE_ROWS, DECODE_THREADS};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 1 << 30)?;
        }
        fixture.immediate_copies(&library)?;
        // More rows than all threads decode at once, and a short last batch for any number of threads.
        const VOCAB: usize = DECODE_THREADS * DECODE_ROWS + 1152;
        let dirs = [tempfile::tempdir_in(fixture.directory())?, tempfile::tempdir_in(fixture.directory())?];
        let mut rows = Vec::new();
        for (dir, int8row) in dirs.iter().zip([false, true]) {
            generate_fixture_with_codes(dir.path(), 256, VOCAB, 0, None, &[&["fq2", "fq3"], &["fq2", "fq3"]], &[])?;
            rows = store_embedding(dir.path(), int8row);
        }
        assert_eq!(rows.len(), VOCAB * 512);
        let views = [CheckpointView::select(dirs[0].path(), CoreView::Original)?,
            CheckpointView::select(dirs[1].path(), CoreView::Original)?];
        for view in &views {
            let headers = cuteafd_loader_placement::plan::Checkpoint::open_view(view)?;
            let cfg = super::super::GlmNextConfig::from_hf(&headers.config)?;
            let bytes = cuteafd_loader_glm5_flash::families::glm5_flash::resident::embedding_bytes(&headers, &cfg)?;
            assert_eq!(bytes, rows.len() as u64);
        }
        for ranks in 1..=2 {
            for home in 0..ranks {
                for rank in 0..ranks {
                    let device = Device { library: &library, id: rank as i32 };
                    let mount = |view| -> Result<BTreeMap<String, Vec<u8>>> {
                        let plan = DenseRank::prepared(view, rank, ranks, None, home)?.unwrap();
                        let arena = DeviceWeightArena::new(device, plan.layout().clone(), crate::shared::memory::TEST_ARENA)?;
                        let mut mounted = load_dense(&plan, device, &arena)?;
                        assert!(mounted.stats.peak_transient_bytes as u64 <= plan.peak_transient_bytes());
                        assert_eq!(mounted.staged_embedding.is_some(), rank == home);
                        if let Some(staged) = mounted.staged_embedding.take() {
                            let table = crate::shared::token_io::TokenEmbedding::mounted_fitq2(view, [VOCAB, 256], staged)?;
                            table.validate_residency(device.id, rows.len() as u64)?;
                            for token in [0, 1023, 1024, VOCAB - 1] {
                                let expected = &rows[token * 512..(token + 1) * 512];
                                assert_eq!(table.host_rows(&[token as u32])?, expected);
                                assert_eq!(table.checkpoint_rows(&[token as u32])?, expected);
                            }
                        }
                        mounted.exact.iter().map(|(name, view)| {
                            let mut bytes = vec![0; view.buffer.bytes];
                            library.copy_d2h_quiescent(&mut bytes, view.buffer)?;
                            Ok((name.clone(), bytes))
                        }).collect()
                    };
                    let [bf16, int8] = [mount(&views[0])?, mount(&views[1])?];
                    assert!(bf16 == int8, "{ranks} cards, card {rank}, embedding on {home}");
                    assert!(int8.get(EMBEDDING) == (rank == home).then_some(&rows));
                }
            }
        }
        Ok(())
    }

    /// The first card gets a head without output rotation as the BF16 head it stands for, and the other card none.
    #[test]
    fn glmf_fitq2_head_without_output_rotation_mounts_as_bf16() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::store_head;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 1 << 30)?;
        }
        fixture.immediate_copies(&library)?;
        for encoded in [false, true] {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            generate_dense_checkpoint(dir.path())?;
            let rows = store_head(dir.path(), encoded);
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
                let device = Device { library: &library, id: rank as i32 };
                let plan = DenseRank::prepared(&view, rank, ranks, None, 0)?.unwrap();
                let arena = DeviceWeightArena::new(device, plan.layout().clone(), crate::shared::memory::TEST_ARENA)?;
                let mounted = load_dense(&plan, device, &arena)?;
                assert!(!mounted.exact.contains_key(HEAD));
                match &mounted.head {
                    Some(GlmfHead::Bf16(head)) if rank == 0 => {
                        let mut got = vec![0; head.buffer.bytes];
                        library.copy_d2h_quiescent(&mut got, head.buffer)?;
                        assert!(got == rows, "encoded {encoded}, {ranks} cards");
                    }
                    head => assert!(head.is_none() && rank == 1, "encoded {encoded}, card {rank} of {ranks}"),
                }
            }
        }
        Ok(())
    }

    /// The vision tower stays in the package: both cards get the bytes of a package without one.
    #[test]
    fn glmf_fitq2_does_not_mount_the_tower() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::add_tower;
        let dirs = [tempfile::tempdir()?, tempfile::tempdir()?];
        for dir in &dirs {
            generate_dense_checkpoint(dir.path())?;
        }
        add_tower(dirs[1].path());
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let staged = |dir: &tempfile::TempDir| -> Result<BTreeMap<String, Vec<u8>>> {
                let view = CheckpointView::select(dir.path(), CoreView::Original)?;
                let plan = DenseRank::prepared(&view, rank, ranks, None, 0)?.unwrap();
                let mut sink = HostArenaSink::new(plan.layout().clone());
                stage(&plan, &mut sink)?;
                plan.layout().views().keys().map(|name| Ok((name.clone(), sink.view_bytes(name)?.to_vec()))).collect()
            };
            assert!(staged(&dirs[0])? == staged(&dirs[1])?, "card {rank} of {ranks}");
        }
        Ok(())
    }

    /// Each card gets the BF16 `fn` matrices as FP32, and the operands that are FP32 already unchanged.
    #[test]
    fn glmf_fitq2_bf16_operands_mount_as_fp32() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::add_fp32_operands;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 1 << 30)?;
        }
        fixture.immediate_copies(&library)?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        generate_dense_checkpoint(dir.path())?;
        let added = add_fp32_operands(dir.path(), "BF16");
        assert_eq!(added.len(), 14);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            let device = Device { library: &library, id: rank as i32 };
            let plan = DenseRank::prepared(&view, rank, ranks, None, 0)?.unwrap();
            let arena = DeviceWeightArena::new(device, plan.layout().clone(), crate::shared::memory::TEST_ARENA)?;
            let mounted = load_dense(&plan, device, &arena)?;
            for (name, stored) in &added {
                let want: Vec<u8> = if name.ends_with("_fn") {
                    stored.chunks_exact(2).flat_map(|b| [0, 0, b[0], b[1]]).collect()
                } else {
                    stored.clone()
                };
                let mut got = vec![0; mounted.exact[name].buffer.bytes];
                library.copy_d2h_quiescent(&mut got, mounted.exact[name].buffer)?;
                assert!(got == want, "{name}, card {rank} of {ranks}");
            }
        }
        Ok(())
    }

    #[test]
    fn glmf_fitq2_dense_mount() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        generate_dense_checkpoint(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert!(DenseRank::new(&view, 1, 2, Some(&[0, 2])).is_err());
        for (rank, ranks, owners) in [
            (0, 1, None),
            (0, 2, Some([0, 1])),
            (1, 2, Some([0, 1])),
            (1, 2, None),
        ] {
            let plan = DenseRank::with_embedding(
                &view,
                rank,
                ranks,
                owners.as_ref().map(|o| o.as_slice()),
                ranks - 1,
            )?
            .unwrap();
            let mut sink = HostArenaSink::new(plan.layout().clone());
            let stats = stage(&plan, &mut sink)?;
            let has = |name: &str| {
                plan.layout()
                    .view(&format!("model.language_model.{name}"))
                    .is_some()
            };
            assert_eq!(has("norm.weight"), rank == 0);
            assert_eq!(has("embed_tokens.weight"), rank == ranks - 1);
            assert!(has("layers.0.self_attn.dt_bias") && has("layers.1.input_layernorm.weight"));
            assert_eq!(
                has("layers.1.self_attn.q_a_layernorm.weight"),
                owners.is_none() || rank == 1
            );
            for t in plan.exact() {
                use std::os::unix::fs::FileExt;
                let mut bytes = vec![0; t.part.byte_length as usize];
                std::fs::File::open(dir.path().join(&t.part.shard))?
                    .read_exact_at(&mut bytes, t.part.byte_offset)?;
                assert_eq!(sink.view_bytes(&t.record_name)?, bytes);
            }
            assert!(stats.peak_transient_bytes as u64 <= plan.peak_transient_bytes());
            sink.verify_complete()?;
            let prepared = DenseRank::prepared(
                &view,
                rank,
                ranks,
                owners.as_ref().map(|o| o.as_slice()),
                ranks - 1,
            )?
            .unwrap();
            let arena = DeviceWeightArena::new(
                device,
                prepared.layout().clone(),
                crate::shared::memory::TEST_ARENA,
            )?;
            let mounted = load_dense(&prepared, device, &arena)?;
            let get = |name: &str| -> Result<Vec<u8>> {
                let buf = mounted.exact[name].buffer;
                let mut got = vec![0; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                Ok(got)
            };
            assert!(mounted.stats.peak_transient_bytes as u64 <= prepared.peak_transient_bytes());
            let local = owners.is_none() || rank == 1;
            assert_eq!(
                prepared.exact().len() + 11 + if local { 10 } else { 0 },
                plan.exact().len()
            );
            assert_eq!(prepared.packed().len(), 6 + if local { 7 } else { 0 });
            assert_eq!(prepared.absorptions().len(), usize::from(local));
            let mla = "model.language_model.layers.1";
            if local {
                let raw = |leaf: &str| sink.view_bytes(&format!("{mla}.self_attn.{leaf}"));
                for (key, leaf) in [
                    ("q_a_norm", "q_a_layernorm.weight"),
                    ("kv_a_norm", "kv_a_layernorm.weight"),
                    ("w_iq", "indexer.wq_b.weight"),
                    ("k_norm_w", "indexer.k_norm.weight"),
                    ("k_norm_b", "indexer.k_norm.bias"),
                    ("ape", "indexer.index_kpool_compress_ape"),
                ] {
                    assert_eq!(get(&format!("{mla}.{key}"))?, raw(leaf)?);
                }
                assert_eq!(
                    get(&format!("{mla}.w_ik"))?,
                    [
                        raw("indexer.wk.weight")?,
                        raw("indexer.weights_proj.weight")?,
                        raw("indexer.index_kpool_compress_gate")?
                    ]
                    .concat()
                );
                let kv = raw("kv_b_proj.weight")?;
                let (start, heads) = if owners.is_some() || ranks == 1 {
                    (0, 2)
                } else {
                    (rank, 1)
                };
                let mut uk = Vec::new();
                let mut uv = Vec::new();
                for head in kv.chunks_exact(256 * 256 * 2).skip(start).take(heads) {
                    for col in 0..256 {
                        for row in 0..128 {
                            let at = (row * 256 + col) * 2;
                            uk.extend_from_slice(&head[at..at + 2]);
                        }
                    }
                    uv.extend_from_slice(&head[128 * 256 * 2..]);
                }
                assert_eq!(get(&format!("{mla}.w_uk"))?, uk);
                assert_eq!(get(&format!("{mla}.w_uv"))?, uv);
            }
            assert!(
                !mounted
                    .exact
                    .keys()
                    .any(|k| k.starts_with(&format!("{mla}.self_attn.")))
            );
            let prefix = "model.language_model.layers.0";
            for (name, leaves) in [
                (
                    "w_aux",
                    &["f_a_proj.weight", "g_a_proj.weight", "b_proj.weight"][..],
                ),
                ("w_fg", &["f_b_proj.weight", "g_b_proj.weight"]),
                (
                    "conv_w",
                    &["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"],
                ),
                ("a_log", &["A_log"]),
                ("dt_bias", &["dt_bias"]),
                ("o_norm", &["o_norm.weight"]),
            ] {
                let mut expected = vec![];
                for leaf in leaves {
                    let key = format!("{prefix}.self_attn.{leaf}");
                    assert!(prepared.layout().view(&key).is_none());
                    let raw = sink.view_bytes(&key)?;
                    let local = if matches!(
                        *leaf,
                        "f_a_proj.weight" | "g_a_proj.weight" | "o_norm.weight"
                    ) {
                        raw
                    } else {
                        &raw[rank * raw.len() / ranks..(rank + 1) * raw.len() / ranks]
                    };
                    if name == "conv_w" {
                        for word in local.chunks_exact(2) {
                            expected.extend([0, 0, word[0], word[1]]);
                        }
                    } else {
                        expected.extend_from_slice(local);
                    }
                }
                assert_eq!(get(&format!("{prefix}.{name}"))?, expected);
            }
            let mut views = BTreeMap::new();
            for p in plan.projections() {
                for (name, bytes) in p.arena_regions() {
                    assert_eq!(sink.view_bytes(&name)?.len(), bytes);
                    assert_eq!(plan.layout().view(&name).unwrap().offset() % 256, 0);
                }
                views.insert(p.stem.clone(), p);
            }
            let (head, layers) = bind(&plan, views, stats)?;
            assert_eq!(head.is_some(), rank == 0);
            let kda = &layers[&0];
            assert_eq!(kda["self_attn.q_proj"].local_shape, [2048 / ranks, 256]);
            let out = kda["self_attn.o_proj"];
            assert_eq!(
                out.input_range,
                rank * 2048 / ranks..(rank + 1) * 2048 / ranks
            );
            assert_eq!(out.side == TrellisSide::Input, ranks == 2);
            assert_eq!(layers.contains_key(&1), owners.is_none() || rank == 1);
            if let Some(mla) = layers.get(&1) {
                assert_eq!(
                    mla["self_attn.q_b_proj"].ranks,
                    if owners.is_some() { 1 } else { ranks }
                );
            }
        }
        Ok(())
    }

    /// CPU test for GLM Flash FITQ 2.0 slot-ABI MTP draft mounting and `DraftBank::requests`
    /// (repo generators `generate_fixture_with_codes` & `generate_sparse_checkpoint`, no
    /// synthetic `np.zeros`; end-to-end serving and live GPU verification are tracked in `#1133`).
    #[test]
    fn glmf_fitq2_mtp_slot_mount_and_draft_bank() -> Result<()> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::{
            write_rtx_package, write_rtx_slot_package,
        };
        use cuteafd_core::ExpertGeometry;
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::generate_fixture_with_codes;
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2, FITQ_FQ_TIERS},
            fitq2::{
                fixture::{FixtureLinearSpec, generate_sparse_checkpoint},
                slots::{SLOT_SENTINEL_BYTES, SlotClass},
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::{
                ExpertTileOrder, Fitq2RoutedAbi, plan_routed_layer_staging_abi,
                plan_routed_staging_abi,
            },
            serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout},
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 8 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let order = ExpertTileOrder::InputMajor;

        // 1. Miniature generated checkpoint: 3-code slot backbone + 3-code slot MTP (`fq1p25/fq1p75/fq2`).
        {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            generate_fixture_with_codes(
                dir.path(),
                256,
                256,
                0,
                Some("fq6"),
                &[&["fq1p25", "fq1p75", "fq2"], &["fq2"]],
                &["fq1p25", "fq1p75", "fq2"],
            )?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let cfg = super::super::GlmNextConfig::from_hf(&view.config()?)?;
            let backbone = DenseRank::prepared(&view, 0, 1, None, 0)?.unwrap();
            assert_eq!(
                plan_routed_staging_abi(&view, 1, 0, false, false, order, Fitq2RoutedAbi::Slots)?
                    .len(),
                2
            );
            let plan = DenseRank::mtp(&view, order)?;
            let bank = plan.mtp_routed().unwrap();
            assert_eq!(bank.abi, Fitq2RoutedAbi::Slots);
            assert_eq!(bank.tiers.len(), 3);
            let (_, weights) = mount_dense_with_mtp(&[device], &[backbone], &plan)?;
            let routed = weights.mtp_routed.unwrap();
            assert_eq!(routed.abi(), Fitq2RoutedAbi::Slots);
            assert_eq!(routed.layer(), cfg.layers);
            assert_eq!(routed.tiers(), &[FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]);
            let mut host = HostArenaSink::new(bank.arena_layout("mtp-slot-ref")?);
            let bank_stats = stage_routed_layer(view.snapshot(), bank, &mut host)?;
            host.verify_complete()?;
            assert_eq!(bank_stats, routed.stats);
            for (name, bytes) in &bank.arena_regions {
                let buf = routed.buffer(name)?;
                assert_eq!(buf.bytes, *bytes);
                let mut got = vec![0; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                assert_eq!(got, host.view_bytes(name)?);
            }
            assert!(
                routed
                    .requests(dir.path(), 1)
                    .unwrap_err()
                    .to_string()
                    .contains("geometry")
            );
        }

        // 2. Native GLM Flash geometry (H=4096, I=2048, E=288, layer 45) `DraftBank::requests`:
        //    Class L C6-eligible vs Class M non-C6 + exact SparkInfer `f59acd76fc8f` workspace
        //    bytes (including `slot_sentinel`) + fail-closed checks.
        fixture.extent_only(&library)?;
        let geometry = ExpertGeometry::GLM5_FLASH;
        let mount_native_mtp = |codes: &[&str], abi| -> Result<(tempfile::TempDir, DraftBank<'_>)> {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let mut linears = Vec::with_capacity(288 * 3);
            for expert in 0..288 {
                let code = codes[expert % codes.len()];
                for (leaf, shape, sign) in [
                    ("gate_proj", [2048, 4096], "hidden"),
                    ("up_proj", [2048, 4096], "hidden"),
                    ("down_proj", [4096, 2048], "intermediate"),
                ] {
                    linears.push(FixtureLinearSpec {
                        record_name: format!(
                            "model.language_model.layers.45.mlp.experts.{expert}.{leaf}.weight"
                        ),
                        layer: 45,
                        role: "proj".into(),
                        shape,
                        code: code.into(),
                        sign_in: sign.into(),
                        shard: 0,
                    });
                }
            }
            generate_sparse_checkpoint(
                dir.path(),
                1,
                46,
                Some(Some(128)),
                &[("hidden", 4096, 45, 0), ("intermediate", 2048, 45, 0)],
                &linears,
                &[],
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let plan = plan_routed_layer_staging_abi(
                &view,
                "model.language_model.layers.45.mlp",
                1,
                0,
                1,
                0,
                false,
                false,
                order,
                abi,
            )?;
            let layout = plan.arena_layout("glmf/mtp/slot")?;
            let arena = DeviceWeightArena::new(
                device,
                layout,
                cuteafd_core::memory_layout::ArenaTag::drafter_weights("glmf/draft"),
            )?;
            let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
            let stats = stage_routed_layer(view.snapshot(), &plan, &mut sink)?;
            let _ = sink.into_allocations()?;
            // SAFETY: `plan` was just staged completely into `arena` and verified by `into_allocations`.
            let bank = unsafe { DraftBank::mounted(&plan, view.fitq2().unwrap().a8, &arena, stats)? };
            Ok((dir, bank))
        };

        let pkg_l = tempfile::tempdir()?;
        let pkg_l_no_c6 = tempfile::tempdir()?;
        let pkg_m = tempfile::tempdir()?;
        let pkg_paired = tempfile::tempdir()?;
        write_rtx_slot_package(
            pkg_l.path(),
            geometry,
            1,
            SlotClass::L,
            order,
            [12, 0],
            "fp32",
            &[1, 80, 128],
            true,
            false,
        )?;
        write_rtx_slot_package(
            pkg_l_no_c6.path(),
            geometry,
            1,
            SlotClass::L,
            order,
            [12, 0],
            "fp32",
            &[1, 80, 128],
            false,
            false,
        )?;
        write_rtx_slot_package(
            pkg_m.path(),
            geometry,
            1,
            SlotClass::M,
            order,
            [12, 0],
            "fp32",
            &[1, 80, 128],
            false,
            false,
        )?;
        write_rtx_package(
            pkg_paired.path(),
            geometry,
            1,
            FITQ_FQ_TIERS,
            order,
            [12, 0],
            "fp32",
            false,
        )?;

        // Paired NextN routes use the requested decode ladder, independently
        // of the target and of any A8 prefill exports.
        let (_dir, paired) = mount_native_mtp(&["fq2", "fq3"], Fitq2RoutedAbi::Paired)?;
        let exact = paired.requests(pkg_paired.path(), 64)?;
        assert!(paired.requests_for(pkg_paired.path(), 64, Policy::Int8).is_err());
        crate::shared::experts::rtx::exl3::fitq2::fixture::write_rtx_decode(pkg_paired.path())?;
        let int8 = paired.requests_for(pkg_paired.path(), 64, Policy::Int8)?;
        assert_eq!(int8[1], exact[1]);
        assert!(int8[0] < exact[0]); // m64 instead of m80
        assert_eq!(paired.requests(pkg_paired.path(), 64)?, exact);
        drop(paired);

        let (_dir_l, bank_l) = mount_native_mtp(&["fq1p25", "fq1p75", "fq2"], Fitq2RoutedAbi::Slots)?;
        assert_eq!(bank_l.abi(), Fitq2RoutedAbi::Slots);
        let [scratch_l, out_l] = bank_l.requests(pkg_l.path(), 80)?;
        assert_eq!(out_l, 80 * 4096 * 4);
        let manifests_l = ["m1-c6", "m80-c6"].map(|name| {
            serde_json::from_slice(&std::fs::read(pkg_l.path().join(name).join("v41_exl3.json")).unwrap())
                .unwrap()
        });
        let layout_l = Exl3WorkspaceLayout::from_manifests(&manifests_l, true, Exl3Epilogue::Sum)?;
        assert_eq!(
            layout_l
                .owners
                .iter()
                .filter(|o| o.name.ends_with(".slot_sentinel") && o.bytes == SLOT_SENTINEL_BYTES as u64)
                .count(),
            2
        );
        let expected_scratch_l: usize = layout_l.owners.iter().map(|o| o.bytes as usize).sum();
        assert_eq!(scratch_l, expected_scratch_l);
        // Missing `m80-c6` and paired package both fail closed.
        assert!(bank_l.requests(pkg_l_no_c6.path(), 80).is_err());
        assert!(bank_l.requests(pkg_paired.path(), 80).is_err());

        let (_dir_m, bank_m) = mount_native_mtp(&["fq1p25", "fq2p5", "fq3"], Fitq2RoutedAbi::Slots)?;
        assert_eq!(bank_m.abi(), Fitq2RoutedAbi::Slots);
        let [scratch_m, out_m] = bank_m.requests(pkg_m.path(), 80)?;
        assert_eq!(out_m, 80 * 4096 * 4);
        let manifests_m = ["m1", "m80"].map(|name| {
            serde_json::from_slice(&std::fs::read(pkg_m.path().join(name).join("v41_exl3.json")).unwrap())
                .unwrap()
        });
        let layout_m = Exl3WorkspaceLayout::from_manifests(&manifests_m, true, Exl3Epilogue::Sum)?;
        let expected_scratch_m: usize = layout_m.owners.iter().map(|o| o.bytes as usize).sum();
        assert_eq!(scratch_m, expected_scratch_m);
        // Wrong slot class (L for M) and paired package both fail closed.
        assert!(bank_m.requests(pkg_l.path(), 80).is_err());
        assert!(bank_m.requests(pkg_paired.path(), 80).is_err());

        // 3. INT8 decode asks the installed programs for the codes: class X's program has fq5 and fq5p5, class H's
        //    refuses them by name, and 16 bits runs either way (#1193). fq6 and fq4 are the drafters of the published
        //    4bpw-auto and 4bpw-cal-v5 packages, whose class H menu comes from the target's experts.
        use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode;
        use cuteafd_loader_placement::plan::fitq_decode::NoInt8;
        let package = |class, program| -> Result<tempfile::TempDir> {
            let dir = tempfile::tempdir()?;
            write_rtx_slot_package(dir.path(), geometry, 1, class, order, [12, 0], "fp32", &[1, 80, 128, 256], true, false)?;
            write_slot_a8_decode(dir.path(), geometry, 1, [class, program], order, false)?;
            Ok(dir)
        };
        let (h, h_with_x, x) = (package(SlotClass::H, SlotClass::H)?, package(SlotClass::H, SlotClass::X)?,
            package(SlotClass::X, SlotClass::X)?);
        for (codes, runs, refuses) in [
            (&["fq6"][..], vec![&h, &h_with_x, &x], vec![]),
            (&["fq4"], vec![&h, &h_with_x, &x], vec![]),
            (&["fq4", "fq4p5", "fq5"], vec![&h_with_x, &x], vec![(&h, "fq5")]),
            (&["fq4", "fq5", "fq5p5"], vec![&x], vec![]),
        ] {
            let (_dir, bank) = mount_native_mtp(codes, Fitq2RoutedAbi::Slots)?;
            assert_eq!(bank.abi(), Fitq2RoutedAbi::Slots);
            for package in runs {
                for rows in [1, 16, 64, 128] {
                    let [_, out] = bank.requests_for(package.path(), rows, Policy::Int8).with_context(|| format!("{codes:?}"))?;
                    assert_eq!(out, rows * 4096 * 4, "{codes:?}");
                }
                bank.requests(package.path(), 80).with_context(|| format!("{codes:?} in 16 bits"))?;
            }
            for (package, code) in refuses {
                let error = bank.requests_for(package.path(), 64, Policy::Int8).unwrap_err();
                let NoInt8(why) = error.downcast_ref().context("auto needs a NoInt8 to fall back to 16 bits")?;
                assert!(why.contains("slot class H") && why.contains(code), "{why}");
                bank.requests(package.path(), 80)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod admission_tests;
