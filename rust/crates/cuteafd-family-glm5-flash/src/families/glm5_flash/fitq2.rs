//! Mount a placed native dense shard independently of serving qualification.
use super::head::GlmfHead;
pub(crate) mod decode;
mod routed;
pub mod push;
pub mod runtime;
use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{
        DeviceWeightArenaSink, Fitq2ArenaSink, Fitq2SourceReader, StagingStats, stage_bf16_rows,
        stage_dense_projections, stage_exact_tensors, take_dense_weights,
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
        fitq2::{Rtx, admit_rtx},
    },
};
use cuteafd_loader_placement::plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms};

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
        formats::fitq2::check_slot_export, placement::rtx_onboard::routed_capacity_manifest,
        plan::fitq_prefill::Policy,
    };
    let programs = routed_programs(view)?;
    let routed_policy = programs.map_or(policy, |p| RoutedPrograms { c6_decode: p.c6_decode, ..policy });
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
            check_slot_export(programs, &meta)
                .with_context(|| format!("GLM Flash FITQ 2.0 routed export {export}"))?;
            routed_policy.check_codes(capacity, &meta, codes.iter().copied())?;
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
        let decode_rtx = if input.expert_swap_boundary.is_static() {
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
    drop(dense);
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::EMBEDDING;
    let staged_embedding = plan.layout().view(EMBEDDING).map(|view| {
        let exact = plan.exact().iter().any(|t| t.record_name == EMBEDDING
            && t.dtype == cuteafd_core::DType::Bf16 && t.part.byte_length == view.bytes() as u64);
        let decoded = plan.decoded().iter().any(|d| d.record_name == EMBEDDING && d.bytes() == view.bytes());
        ensure!(exact != decoded, "FITQ embedding must have exactly one BF16 landing");
        sink.staged_view(arena, EMBEDDING)
    }).transpose()?;
    let exact = sink.into_allocations()?;
    bind_dense(plan, exact, staged_embedding, stats)
}

fn bind_dense<'a>(
    plan: &DenseRank<'_>,
    mut exact: BTreeMap<String, Allocation<'a>>,
    staged_embedding: Option<crate::shared::fitq2_staging::StagedView<'a>>,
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
        head,
        layers,
        exact,
        stats,
    })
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
}

#[cfg(test)]
mod admission_tests;
