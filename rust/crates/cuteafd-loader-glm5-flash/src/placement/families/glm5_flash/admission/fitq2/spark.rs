//! Exact Spark TP suffixes for the shared onboarding solver.
use super::*;
use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
use cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging;

#[derive(Clone)]
pub(super) struct Rank {
    rank: usize,
    resident: u64,
    io: SparkIoBytes,
    workspace: SparkWorkspaceBytes,
    /// Host memory of the load: the mounted reader's, or the push receiver's.
    staging: u64,
    /// `#1518` Spark-side export ring arena + registration overhead (nonzero only in `EXPERT_SWAP_BOUNDARY=on`).
    expert_export_arena: u64,
    expert_export_reg: u64,
    pushed: bool,
}

impl Rank {
    pub(super) fn add(&self, contract: &mut p::Contract, activation: &p::Activation) {
        let rank = self.rank;
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let maximum = contract.maximum_pages;
        let resident = p::Lifetime::RESIDENT;
        let serve = p::Lifetime::TARGET;
        let load = p::Lifetime {
            first: p::Phase::Load,
            last: p::Phase::Load,
        };
        let io = self.io;
        let bytes = self.resident;
        let backing = format!("glmf.fitq2.spark.{rank}.arena");
        let curve = p::ByteCurve::fixed(bytes, maximum);
        let weight = p::ResidentWeight {
            id: backing.clone(),
            location,
            weights: ResidentWeights(bytes),
        };
        let mut component = p::Component::resident_weight(weight, curve.clone());
        component.activation = activation.clone();
        contract.components.push(component);
        contract.components.push(p::Component {
            activation: activation.clone(),
            bytes: curve,
            kind: p::ComponentKind::DriverPageTables {
                model: p::DriverPageTableModel::Sm121Arena,
                location,
                lifetime: resident,
                backing,
            },
        });
        // Forecast from physical capacity. The configured reserve replaces the
        // calibrated process owner. The arena page tables above are independent.
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        let reserve = policy
            .spark_reserve
            .unwrap_or(cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
        if reserve > 0 {
            contract.components.push(p::Component {
                activation: activation.clone(),
                bytes: p::ByteCurve::fixed(reserve, maximum),
                kind: p::ComponentKind::Allowance(p::Allowance {
                    location,
                    lifetime: resident,
                    bytes: reserve,
                    assumed: policy.spark_reserve.is_none(),
                    // The plan recognizes the reserve by this name and does not add it again.
                    source: cuteafd_core::memory_layout::spark_runtime_reserve_group().into(),
                }),
            });
        }
        // Intake is inside the execution owners. Only the serial reader is load-only.
        for (key, bytes, lifetime, category, group) in [
            (
                "arena",
                bytes,
                resident,
                Category::Experts,
                "FITQ Spark expert arena",
            ),
            (
                "reader",
                self.staging,
                load,
                Category::Staging,
                if self.pushed { "FITQ Spark push receiver" } else { "FITQ Spark expert reader" },
            ),
            (
                "execution",
                self.workspace.device_bytes,
                serve,
                Category::Workspace,
                "FITQ Spark execution and intake",
            ),
            (
                "routes",
                self.workspace.pinned_bytes,
                serve,
                Category::Staging,
                "FITQ Spark pinned routes",
            ),
            (
                "exchange",
                io.host_exchange,
                serve,
                Category::Transport,
                "Spark host exchange",
            ),
            (
                "indices",
                io.row_indices,
                serve,
                Category::Transport,
                "Spark row indices",
            ),
            (
                "rings",
                io.mapped_rings,
                serve,
                Category::Transport,
                "Spark mapped rings",
            ),
            (
                "endpoint",
                io.endpoint_staging,
                serve,
                Category::Transport,
                "Spark endpoint staging",
            ),
            (
                "expert_export",
                self.expert_export_arena,
                serve,
                Category::Experts,
                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_EXPERT_EXPORT,
            ),
            (
                "expert_export_reg",
                self.expert_export_reg,
                serve,
                Category::Transport,
                cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
            ),
        ] {
            if bytes == 0 {
                continue;
            }
            let owner = p::Allocation::buffer(
                format!("glmf.fitq2.spark.{rank}.{key}"),
                location,
                bytes,
                lifetime,
                category,
                group,
            );
            let mut component = p::Component::allocation(
                owner,
                p::ByteCurve::fixed(bytes, maximum),
                false,
                maximum,
            );
            component.activation = activation.clone();
            contract.components.push(component);
        }
    }
}

/// Validate the split before either package is opened. A fully local target
/// uses the separate RTX admission path.
pub fn pinned_prefix(input: &GlmfInputs<'_>) -> Result<usize> {
    let Onboard::Layers(count) = input.onboard else {
        anyhow::bail!("FITQ split requires a pinned RTX prefix");
    };
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&input.spark_ranks),
        "invalid FITQ Spark world"
    );
    let dense = input
        .cfg
        .dense
        .get(..input.layers)
        .context("invalid FITQ layer inventory")?;
    ensure!(
        count < dense.iter().filter(|&&d| !d).count(),
        "missing FITQ Spark suffix"
    );
    Ok(count)
}

/// Prepare every candidate from one set of staged layers per worker, then bind
/// only the solver's selected suffix against actual package and device budgets.
pub fn admit_workers<'a, T>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
    bind: impl FnOnce(
        &GlmfWorkingSet,
        SparkEndpointOwners,
        &[Vec<RoutedLayerStaging>],
        &[u64],
    ) -> Result<(T, Vec<SparkAssignment>, Vec<SparkWorkspaceBytes>)>,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>, Option<T>)> {
    admit_workers_with_decode_rtx(view, input, sms, rtx, None, process, push, quote, bind)
}

/// Like [`admit_workers`], supplying an optional decode-sized `decode_rtx` workspace (`rows = decode_rows`)
/// used when `EXPERT_SWAP_BOUNDARY=static` resolves `P == 0` (so RTX only runs decode/verify partial
/// layers and prefill stays 100% unmasked on Sparks).
#[allow(clippy::too_many_arguments)]
pub fn admit_workers_with_decode_rtx<'a, T>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    decode_rtx: Option<Rtx<'_>>,
    process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
    bind: impl FnOnce(
        &GlmfWorkingSet,
        SparkEndpointOwners,
        &[Vec<RoutedLayerStaging>],
        &[u64],
    ) -> Result<(T, Vec<SparkAssignment>, Vec<SparkWorkspaceBytes>)>,
) -> Result<(AdmittedGlmf, Vec<DenseRank<'a>>, Option<T>)> {
    let Solved { admitted, plans, candidates, ranks, endpoints, owners, caps } =
        solve(view, input, sms, rtx, decode_rtx, process, push, quote)?;
    if admitted.working.spark_layers.is_empty() {
        return Ok((admitted, plans, None));
    }
    let world = owners.len();
    let expected = &candidates[&admitted.working.rtx_layers.len()];
    let (selection, assignments, actual) = bind(&admitted.working, endpoints, &ranks, &caps)?;
    ensure!(
        expected.len() == world && assignments.len() == world && actual == owners,
        "FITQ Spark workspace changed after placement"
    );
    for (rank, assignment) in expected.iter().zip(assignments) {
        ensure!(
            assignment.rank as usize == rank.rank
                && assignment.resident_bytes == rank.resident
                && assignment.io == rank.io
                && assignment.slices.len() == admitted.working.spark_layers.len(),
            "FITQ Spark assignment mismatch"
        );
    }
    Ok((admitted, plans, Some(selection)))
}

/// The same placement for a plan, which has no workers to bind.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_workers(
    view: &CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    decode_rtx: Option<Rtx<'_>>,
    process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
) -> Result<AdmittedGlmf> {
    Ok(solve(view, input, sms, rtx, decode_rtx, process, push, quote)?.admitted)
}

/// The solved split. `ranks` holds each Spark's staged layers of the selected suffix.
struct Solved<'a> {
    admitted: AdmittedGlmf,
    plans: Vec<DenseRank<'a>>,
    candidates: Rc<BTreeMap<usize, Vec<Rank>>>,
    ranks: Vec<Vec<RoutedLayerStaging>>,
    endpoints: SparkEndpointOwners,
    owners: Vec<SparkWorkspaceBytes>,
    caps: Vec<u64>,
}

#[allow(clippy::too_many_arguments)]
fn solve<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    decode_rtx: Option<Rtx<'_>>,
    mut process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
) -> Result<Solved<'a>> {
    let cache_mode = input.expert_swap_boundary.is_enabled();
    let online_mode = input.expert_swap_boundary.is_online();
    if cache_mode {
        ensure!(
            input.gpus.len() == 1,
            "EXPERT_SWAP_BOUNDARY={} currently supports 1 coordinator GPU with Sparks (got {} GPUs)",
            input.expert_swap_boundary,
            input.gpus.len()
        );
    }
    let first = match input.onboard {
        Onboard::Auto => 0,
        Onboard::Layers(_) => pinned_prefix(&input)?,
    };
    let world = input.spark_ranks;
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&world)
            && process.spark_rank_caps.len() >= world
            && process.links.is_empty()
            && process.spark_candidates.is_empty(),
        "invalid FITQ Spark owners"
    );
    let working = GlmfWorkingSet::candidate(&input, first)?;
    ensure!(
        !working.spark_layers.is_empty(),
        "missing FITQ Spark suffix"
    );
    process.spark_link_with_masks(&input, false, cache_mode)?;
    let endpoints = process
        .links
        .first()
        .context("missing FITQ Spark link")?
        .geometry()
        .endpoints;
    let owners = quote(endpoints)?;
    ensure!(
        owners.len() == world,
        "incomplete FITQ Spark workspace inventory"
    );
    let caps = process.spark_rank_caps[..world].to_vec();
    let programs = routed_programs(view)?.context("missing FITQ Spark routed layers")?;
    let (spark_export_arena, spark_export_reg) = if online_mode {
        let arena = cuteafd_core::expert_cache::EXPERT_EXPORT_RING_ARENA_BYTES;
        let reg = cuteafd_core::remote_arena::registration_overhead_bytes_for_backing(
            arena,
            0,
            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
        )
        .map_err(|e| anyhow::anyhow!("Spark expert-export registration overhead: {e}"))?;
        (arena, reg)
    } else {
        (0, 0)
    };
    let split = if online_mode {
        crate::plan::families::glm5_flash::fitq2::ensure_online_swap_world(
            world,
            input.cfg.moe_intermediate,
        )?
    } else {
        cuteafd_core::tp_units::fitq_spark_split(world, input.cfg.moe_intermediate)
            .map_err(|_| anyhow::anyhow!("invalid GLM Flash FITQ Spark world {world}"))?
    };
    let (_, inventory) = routed_slices(view, split.tp, true, rtx.policy.staging_policy().routed())?;
    let n = working.spark_layers.len();
    let mut candidates = BTreeMap::new();
    if input.onboard == Onboard::Auto {
        candidates.insert(first + n, Vec::new()); // No worker owners if every layer lands on RTX.
    }
    let mut ranks = Vec::new();
    for (rank, &workspace) in owners.iter().enumerate() {
        let (ep_rank, tp_rank) = split
            .rank_coords(rank)
            .map_err(|_| anyhow::anyhow!("invalid GLM Flash FITQ Spark rank {rank}/{world}"))?;
        let mut routed = cuteafd_loader_placement::formats::fitq2::plan_routed_staging_ep(
            view,
            split.tp,
            tp_rank,
            split.ep,
            ep_rank,
            true,
            rtx.policy.staging_policy().routed(),
            ExpertTileOrder::InputMajor,
        )?;
        let layers = routed_layers(input.cfg, &routed, &inventory, programs, split.ep, ep_rank)?
            .context("missing FITQ Spark inventory")?;
        let layers = layers.get(first..).context("invalid FITQ Spark suffix")?;
        ensure!(layers.len() == n, "invalid FITQ Spark layer inventory");
        let io = working.rank_endpoints_io(
            rank,
            endpoints.geometry,
            &[endpoints.endpoint],
            endpoints.rings,
        )?;
        io.validate_workspace(workspace)?;
        let layout = routed_arena(layers, input.cfg.experts, true, world, rank, 0)?;
        let mut staging = push.map(|price| price.spark(layers)).transpose()?.unwrap_or(0);
        for (at, layer) in layers.iter().enumerate().rev() {
            if push.is_none() { staging = staging.max(layer.transient_expert_staging_bytes); }
            if input.onboard != Onboard::Auto && at != 0 {
                continue;
            }
            // Every layer starts on the same 256-byte boundary, so removing a
            // prefix shifts all remaining views by the first retained offset.
            let (name, _) = layer
                .arena_regions
                .first()
                .context("empty FITQ Spark layer")?;
            let offset = layout
                .view(&format!("{}.{name}", layer.layer_prefix))
                .context("missing FITQ Spark arena view")?
                .offset();
            let resident = u64::try_from(
                layout
                    .bytes()
                    .checked_sub(offset)
                    .context("invalid FITQ Spark offset")?,
            )?;
            candidates.entry(first + at).or_default().push(Rank {
                rank,
                resident,
                io,
                workspace,
                staging,
                expert_export_arena: spark_export_arena,
                expert_export_reg: spark_export_reg,
                pushed: push.is_some(),
            });
        }
        let names = layers
            .iter()
            .map(|l| l.layer_prefix.clone())
            .collect::<Vec<_>>();
        ranks.push(
            names
                .into_iter()
                .map(|name| {
                    routed
                        .remove(&name)
                        .with_context(|| format!("missing staged FITQ Spark layer {name}"))
                })
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let candidates = Rc::new(candidates);
    if cache_mode {
        return solve_static_partial(
            view,
            input,
            sms,
            rtx,
            decode_rtx,
            process,
            push,
            candidates,
            ranks,
            working,
            endpoints,
            owners,
            caps,
            first,
            programs,
            spark_export_arena,
            spark_export_reg,
        );
    }
    let (admitted, plans) = admit_target(view, input, sms, rtx, process, candidates.clone(), push)?;
    let count = admitted.working.rtx_layers.len();
    let expected = candidates
        .get(&count)
        .context("missing solved FITQ Spark split")?;
    if admitted.working.spark_layers.is_empty() {
        ensure!(expected.is_empty(), "unexpected idle Spark owners");
        ranks.clear();
        return Ok(Solved { admitted, plans, candidates, ranks, endpoints, owners, caps });
    }
    let start = count.checked_sub(first).context("invalid FITQ prefix")?;
    ensure!(
        working.spark_layers.get(start..) == Some(admitted.working.spark_layers.as_slice()),
        "invalid solved FITQ Spark suffix"
    );
    for layers in &mut ranks {
        layers.drain(..start);
    }
    Ok(Solved { admitted, plans, candidates, ranks, endpoints, owners, caps })
}

/// Exact FITQ 2.0 per-expert Spark share size in bytes for one rank (`spark_world` ranks).
fn fitq2_spark_share_bytes_for_codes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    use cuteafd_loader_io::formats::fitq2::fitq2_marker_tile_bytes;
    ensure!(
        spark_world > 0 && global_intermediate % spark_world == 0,
        "FITQ 2.0 intermediate {global_intermediate} does not divide spark_world {spark_world}"
    );
    let local_i = global_intermediate / spark_world;
    let fc1_tbytes = fitq2_marker_tile_bytes(fc1_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC1 marker {fc1_marker}"))?;
    let fc2_tbytes = fitq2_marker_tile_bytes(fc2_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC2 marker {fc2_marker}"))?;
    let tiles_per_proj = (hidden / 16)
        .checked_mul(local_i / 16)
        .context("FITQ 2.0 tiles_per_proj overflow")?;
    let fc1_tiles = tiles_per_proj
        .checked_mul(fc1_tbytes)
        .context("FITQ 2.0 fc1_tiles overflow")?;
    let fc2_tiles = tiles_per_proj
        .checked_mul(fc2_tbytes)
        .context("FITQ 2.0 fc2_tiles overflow")?;
    let fc1_srow = local_i * 4;
    let fc2_srow = hidden * 4;
    let suh_svh = hidden * 2;
    let kinds_len = if gated { 3usize } else { 2usize };
    let inter_rot = kinds_len * local_i * 2;
    let mut total = 0usize;
    if gated {
        total += fc1_tiles + fc1_srow + suh_svh;
    }
    total += fc1_tiles + fc2_tiles + fc1_srow + fc2_srow + 2 * suh_svh + inter_rot;
    Ok(total as u64)
}

#[allow(clippy::too_many_arguments)]
fn solve_static_partial<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    decode_rtx: Option<Rtx<'_>>,
    process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    candidates: Rc<BTreeMap<usize, Vec<Rank>>>,
    mut ranks: Vec<Vec<RoutedLayerStaging>>,
    working: GlmfWorkingSet,
    endpoints: SparkEndpointOwners,
    owners: Vec<SparkWorkspaceBytes>,
    caps: Vec<u64>,
    first: usize,
    programs: cuteafd_loader_placement::formats::fitq2::SlotPrograms,
    spark_export_arena: u64,
    spark_export_reg: u64,
) -> Result<Solved<'a>> {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, StartupFillBudget, DEFAULT_ONLINE_K_STAGE, DEFAULT_PULL_STAGING_SLOTS,
        V1_MAX_LOCAL_SLOTS_PER_LAYER, lane_meta_table_bytes, online_pull_area_logical_bytes,
        online_pull_area_raw_bytes, online_pull_words_bytes, resident_bitset_words,
    };

    let boundary = input.expert_swap_boundary;
    let online_mode = boundary.is_online();
    ensure!(
        !online_mode || !input.speculation,
        "EXPERT_SWAP_BOUNDARY=on refuses speculative drafting (input.speculation=true) until \
         Step 4 residency-independent combine preserves strict bitwise spec == decode invariance; \
         use EXPERT_SWAP_BOUNDARY=static with a drafter"
    );
    let routed_ids: Vec<usize> = (0..input.layers)
        .filter(|&layer| !input.cfg.dense[layer])
        .collect();
    let world = owners.len();

    // Pass 1: reference discovery solve under `Off` to lock the exact target KV pool (`pool_tokens*`)
    // and capture the reference whole-layer onboarding arena bytes for matched A/B audit.
    let mut discovery_input = input.clone();
    discovery_input.expert_swap_boundary = ExpertSwapBoundary::Off;
    let discovery_rtx = if input.onboard == Onboard::Layers(0) {
        Rtx {
            requests: Vec::new(),
            ..rtx.clone()
        }
    } else {
        rtx.clone()
    };
    let (pass1, pass1_plans) = admit_target(
        view,
        discovery_input,
        sms,
        discovery_rtx,
        process.clone(),
        candidates.clone(),
        push,
    )?;
    let target_pool_tokens = pass1.placement.pool_tokens;
    let ref_off_onboard_layers = pass1.working.rtx_layers.len();
    let ref_off_arena_bytes: u64 = pass1
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| {
            a.location == p::Location::coordinator(0)
                && a.category == Category::Experts
                && a.view.is_none()
        })
        .map(|a| a.bytes)
        .sum();

    if pass1.working.spark_layers.is_empty() {
        ranks.clear();
        return Ok(Solved {
            admitted: pass1,
            plans: pass1_plans,
            candidates,
            ranks,
            endpoints,
            owners,
            caps,
        });
    }

    // Choose pinned whole layers `P`: `P_min` under Auto (smallest `p` fitting Spark caps; 0 on 2x128G Sparks),
    // or exact user pin under `Onboard::Layers(p)`.
    let pinned_p = match input.onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => {
            let reserve = cuteafd_core::memory_policy::MemoryPolicy::current()
                .spark_reserve
                .unwrap_or(cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
            let spark_fits = |p: usize| -> bool {
                candidates.get(&p).is_some_and(|ranks_c| {
                    ranks_c.len() == world
                        && ranks_c.iter().enumerate().all(|(idx, r)| {
                            let need = r
                                .resident
                                .saturating_add(r.staging)
                                .saturating_add(r.workspace.total().unwrap_or(u64::MAX))
                                .saturating_add(r.io.host_exchange)
                                .saturating_add(r.io.row_indices)
                                .saturating_add(r.io.mapped_rings)
                                .saturating_add(r.io.endpoint_staging)
                                .saturating_add(r.expert_export_arena)
                                .saturating_add(r.expert_export_reg)
                                .saturating_add(reserve);
                            need <= caps[idx]
                        })
                })
            };
            (0..routed_ids.len())
                .find(|&p| spark_fits(p))
                .unwrap_or(pass1.working.rtx_layers.len())
        }
    };
    ensure!(
        pinned_p < routed_ids.len(),
        "EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer"
    );

    // When `P == 0`, RTX executes ONLY decode/verify partial layers (prefill stays 100% unmasked on Sparks),
    // so we bind the decode-sized RTX workspace (`decode_rows`) instead of full prefill workspace.
    let (active_rtx, workspace_rows) = if pinned_p == 0 {
        (
            decode_rtx.unwrap_or(rtx),
            usize::try_from(input.decode_rows)?,
        )
    } else {
        (
            rtx,
            usize::try_from(crate::serving_capacity::glmf_expert_rows(
                input.prefill_rows,
                input.decode_rows,
            ))?,
        )
    };

    let remote_count = routed_ids.len() - pinned_p;
    let bitset_stride_bytes = resident_bitset_words(input.cfg.experts)
        .checked_mul(8)
        .context("static expert bitset stride overflow")?;
    let bitset_bytes = ((remote_count
        .checked_mul(bitset_stride_bytes)
        .context("static expert bitset table overflow")?) as u64)
        .max(256);
    let split_rtx_ids_bytes = ((usize::try_from(input.decode_rows)?
        .checked_mul(input.cfg.topk)
        .and_then(|v| v.checked_mul(4))
        .context("static split rtx_ids overflow")?) as u64)
        .max(256);
    let split_cold_masks_bytes = ((usize::try_from(input.decode_rows)?
        .checked_mul(4)
        .context("static split cold_masks overflow")?) as u64)
        .max(256);
    let split_hot_shared_bytes = ((usize::try_from(input.decode_rows)?
        .checked_mul(input.cfg.hidden)
        .and_then(|v| v.checked_mul(2))
        .context("static split hot_shared overflow")?) as u64)
        .max(256);

    // Precompute exact online `#1518` pull staging + host metadata staging sizes when `boundary == On`.
    let online_plan_meta = if online_mode {
        let split = crate::plan::families::glm5_flash::fitq2::ensure_online_swap_world(
            world,
            input.cfg.moe_intermediate,
        )?;
        let codes_by_layer = cuteafd_loader_placement::formats::fitq2::fitq2_layer_codes(view)?;
        let mut max_expert_pull_bytes = 0u64;
        for codes in codes_by_layer.values() {
            for &fc1 in codes {
                for &fc2 in codes {
                    let share = fitq2_spark_share_bytes_for_codes(
                        input.cfg.hidden,
                        input.cfg.moe_intermediate,
                        split.tp,
                        true,
                        fc1 as u32,
                        fc2 as u32,
                    )?;
                    let total = share
                        .checked_mul(split.tp as u64)
                        .context("online expert pull bytes overflow")?;
                    max_expert_pull_bytes = max_expert_pull_bytes.max(total);
                }
            }
        }
        ensure!(
            max_expert_pull_bytes > 0,
            "EXPERT_SWAP_BOUNDARY=on requires nonzero FITQ 2.0 routed expert pull bytes"
        );
        let staging_slots = DEFAULT_PULL_STAGING_SLOTS;
        let (pull_slot_stride_bytes, pull_area_logical_bytes) =
            online_pull_area_logical_bytes(max_expert_pull_bytes, staging_slots)?;
        let pull_area_raw_bytes = online_pull_area_raw_bytes(
            pull_area_logical_bytes,
            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
        )?;
        let per_layer_meta = lane_meta_table_bytes(input.cfg.experts)
            .context("online lane_meta_table_bytes overflow")?;
        let lane_meta_frame_bytes = per_layer_meta
            .checked_mul(remote_count as u64)
            .context("online lane_meta_frame_bytes overflow")?
            .max(256);
        let lane_meta_stage_bytes = lane_meta_frame_bytes
            .checked_mul(cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING as u64)
            .context("online lane_meta_stage_bytes overflow")?;
        let pull_words_bytes = online_pull_words_bytes(world)?;
        Some((
            staging_slots,
            max_expert_pull_bytes,
            pull_slot_stride_bytes,
            pull_area_logical_bytes,
            pull_area_raw_bytes,
            lane_meta_stage_bytes,
            pull_words_bytes,
        ))
    } else {
        None
    };

    let split = StaticSplitOwners {
        bitset_bytes,
        split_rtx_ids_bytes,
        split_cold_masks_bytes,
        split_hot_shared_bytes,
        online: online_plan_meta.map(
            |(_, _, _, _, pull_area_raw_bytes, lane_meta_stage_bytes, pull_words_bytes)| {
                OnlinePullOwners {
                    pull_area_raw_bytes,
                    lane_meta_stage_bytes,
                    pull_words_bytes,
                }
            },
        ),
    };

    // Plan whole-pinned prefix `0..pinned_p` once if `pinned_p > 0`.
    let whole_staged: Vec<(usize, RoutedLayerStaging)> = if pinned_p > 0 {
        let (_, rtx_inventory) = routed_slices(view, 1, false, active_rtx.policy.staging_policy().routed())?;
        let mut rtx_routed = plan_routed_staging(
            view,
            1,
            0,
            false,
            active_rtx.policy.staging_policy().routed(),
            ExpertTileOrder::InputMajor,
        )?;
        let whole_refs = routed_layers(input.cfg, &rtx_routed, &rtx_inventory, programs, 1, 0)?
            .context("missing GLM Flash FITQ whole RTX layers")?;
        let names: Vec<String> = whole_refs[..pinned_p]
            .iter()
            .map(|l| l.layer_prefix.clone())
            .collect();
        routed_ids[..pinned_p]
            .iter()
            .copied()
            .zip(names)
            .map(|(id, name)| {
                let staged = rtx_routed
                    .remove(&name)
                    .with_context(|| format!("missing whole RTX layer {name}"))?;
                Ok((id, staged))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    // Pass 1b: exact zero-partial dry-run at `(pinned_p, target_pool_tokens)` to measure true GPU 0 slack
    // across all phases (after backbone, drafter, KV pool, graphs, RTX workspace, and split buffers).
    let whole_refs: Vec<&RoutedLayerStaging> = whole_staged.iter().map(|(_, l)| l).collect();
    let dry_arena = if whole_refs.is_empty() {
        None
    } else {
        Some(routed_arena(&whole_refs, input.cfg.experts, false, 1, 0, active_rtx.devices[0])?)
    };
    let dry_staging = whole_refs
        .iter()
        .map(|l| l.transient_expert_staging_bytes)
        .max()
        .unwrap_or(0);
    let dry_receiver = if whole_refs.is_empty() {
        push.map(|_| RoutedReceiver::default())
    } else {
        push.map(|price| price.routed(&whole_refs)).transpose()?
    };
    let mut dry_input = input.clone();
    dry_input.onboard = Onboard::Layers(pinned_p);
    // Always lock the zero-partial dry-run to `off`'s reference KV pool so explicit
    // `RTX_EXPERT_LAYERS=N` (where `ref_off_onboard_layers == pinned_p`) and
    // `ref_off_onboard_layers == 0` expose actual leftover VRAM to the partial expert
    // cache instead of swallowing slack into an expanded pool.
    dry_input.requested_pool = Some(target_pool_tokens);

    let (admitted, plans) = match admit_target_with_static(
        view,
        dry_input,
        sms,
        active_rtx.clone(),
        process.clone(),
        candidates.clone(),
        push,
        Some(StaticExpertOverride {
            arena_layout: dry_arena,
            staging: dry_staging,
            receiver: dry_receiver,
            split,
            workspace_rows,
        }),
    ) {
        Err(dry_err) if is_capacity_shortfall(&dry_err) => {
            tracing::warn!(
                pinned_layers = pinned_p,
                ref_off_onboard_layers,
                pool_tokens = target_pool_tokens,
                error = %dry_err,
                "GLM Flash EXPERT_SWAP_BOUNDARY=static could not fit static split buffers at off's KV pool; falling back to whole-layer off placement with static_expert_cache=None"
            );
            (pass1, pass1_plans)
        }
        Err(dry_err) => {
            return Err(dry_err)
                .context("GLM Flash EXPERT_SWAP_BOUNDARY=static dry-run admission failed");
        }
        Ok((dry_admitted, _)) => {
            let target_pool_tokens = dry_admitted.placement.pool_tokens;

            let mut slack = dry_admitted
                .solved
                .phases
                .iter()
                .filter(|pb| pb.budget == "rtx0")
                .map(|pb| pb.available.saturating_sub(pb.owned.saturating_add(pb.opaque)))
                .min()
                .unwrap_or(0);
            if let Some(limit) = input.resident_weight_limit {
                let current_rw: u64 = dry_admitted
                    .solved
                    .facts
                    .resident_weights
                    .iter()
                    .filter(|rw| rw.location == p::Location::coordinator(0))
                    .map(|rw| rw.weights.0)
                    .sum();
                slack = slack.min(limit.0.saturating_sub(current_rw));
            }
            // Account for ~0.5% SM120 arena page-table + 2 MiB granule overhead on the unified arena.
            let mut cache_budget = slack.saturating_mul(995) / 1000;
            if let Some(cap_bytes) = input.expert_static_budget_bytes {
                cache_budget = cache_budget.min(cap_bytes);
            }

            // Pass 2: converge balanced partial static startup fill + exact unified arena admission (`other_bytes == 0`).
            let mut final_attempt: Option<(AdmittedGlmf, Vec<DenseRank<'a>>)> = None;
            let mut last_error: Option<anyhow::Error> = None;
            for attempt in 0..6 {
                if cache_budget == 0 {
                    break;
                }
                let fill_budget = StartupFillBudget {
                    boundary,
                    cache_bytes: cache_budget,
                    per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
                    arena_alignment_bytes: 256,
                    exec_workspace_bytes: 0,
                    decode_lanes: 1,
                    split_work_bytes: 0,
                };
                let (plan, partial_staged, layer_specs) = plan_balanced_startup_fill_with_specs(
                    view,
                    &routed_ids,
                    pinned_p,
                    &fill_budget,
                    1,
                    0,
                    active_rtx.policy.staging_policy().routed(),
                    ExpertTileOrder::InputMajor,
                    input.expert_static_ranking.as_deref(),
                )?;
                if partial_staged.is_empty() {
                    break;
                }
                let partial_layer_ids: Vec<usize> = partial_staged.iter().map(|(id, _)| *id).collect();
                // Complete (`resident_experts.is_none()`) layers run 100% locally (`skip_spark = true`)
                // and must NEVER be entered into online swap tables; only genuine partial-residency
                // layers (`resident_experts.is_some()`) are swappable! If every remote layer filled
                // completely (`swappable_layer_ids.is_empty()`), drop online pull/export owners so
                // an all-complete start runs cleanly as fixed static residency with `other_bytes == 0`.
                let swappable_layer_ids: Vec<usize> = partial_staged
                    .iter()
                    .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
                    .collect();
                let attempt_online_active = online_mode && !swappable_layer_ids.is_empty();
                let mut attempt_split = split;
                if !attempt_online_active {
                    attempt_split.online = None;
                }
                let attempt_candidates = if online_mode && !attempt_online_active {
                    let mut stripped = (*candidates).clone();
                    for ranks_c in stripped.values_mut() {
                        for r in ranks_c {
                            r.expert_export_arena = 0;
                            r.expert_export_reg = 0;
                        }
                    }
                    Rc::new(stripped)
                } else {
                    candidates.clone()
                };
                let mut all_rtx_layers = whole_staged.clone();
                all_rtx_layers.extend(partial_staged);
                all_rtx_layers.sort_by_key(|(id, _)| *id);
                let all_refs: Vec<&RoutedLayerStaging> = all_rtx_layers.iter().map(|(_, l)| l).collect();
                let arena_layout =
                    routed_arena(&all_refs, input.cfg.experts, false, 1, 0, active_rtx.devices[0])?;
                let staging = all_refs
                    .iter()
                    .map(|l| l.transient_expert_staging_bytes)
                    .max()
                    .unwrap_or(0);
                let receiver = push.map(|price| price.routed(&all_refs)).transpose()?;

                let mut pass2_input = input.clone();
                pass2_input.onboard = Onboard::Layers(pinned_p);
                pass2_input.requested_pool = Some(target_pool_tokens);
                match admit_target_with_static(
                    view,
                    pass2_input,
                    sms,
                    active_rtx.clone(),
                    process.clone(),
                    attempt_candidates,
                    push,
                    Some(StaticExpertOverride {
                        arena_layout: Some(arena_layout.clone()),
                        staging,
                        receiver,
                        split: attempt_split,
                        workspace_rows,
                    }),
                ) {
                    Ok((mut admitted, plans)) if admitted.placement.pool_tokens == target_pool_tokens => {
                        let online = if attempt_online_active {
                            online_plan_meta.map(
                                |(
                                    staging_slots,
                                    max_expert_pull_bytes,
                                    pull_slot_stride_bytes,
                                    pull_area_logical_bytes,
                                    pull_area_raw_bytes,
                                    lane_meta_stage_bytes,
                                    pull_words_bytes,
                                )| {
                                    use cuteafd_core::expert_cache::PlanarProjectionKind;
                                    let mut expert_codes = BTreeMap::new();
                                    for spec in &layer_specs {
                                        if swappable_layer_ids.binary_search(&spec.layer_id).is_err() {
                                            continue;
                                        }
                                        let codes: Vec<(u32, u32)> = spec
                                            .experts
                                            .iter()
                                            .map(|exp| {
                                                let fc1 = exp
                                                    .projections
                                                    .iter()
                                                    .find(|p| p.projection == PlanarProjectionKind::Up)
                                                    .map(|p| p.code_marker)
                                                    .unwrap_or(0);
                                                let fc2 = exp
                                                    .projections
                                                    .iter()
                                                    .find(|p| p.projection == PlanarProjectionKind::Down)
                                                    .map(|p| p.code_marker)
                                                    .unwrap_or(0);
                                                (fc1, fc2)
                                            })
                                            .collect();
                                        expert_codes.insert(spec.layer_id, codes);
                                    }
                                    OnlineExpertCacheAdmission {
                                        spark_world: world,
                                        k_stage: DEFAULT_ONLINE_K_STAGE,
                                        staging_slots,
                                        max_expert_pull_bytes,
                                        pull_slot_stride_bytes,
                                        pull_area_logical_bytes,
                                        pull_area_raw_bytes,
                                        lane_meta_stage_bytes,
                                        pull_words_bytes,
                                        spark_export_arena_bytes: spark_export_arena,
                                        spark_export_reg_bytes: spark_export_reg,
                                        expert_codes,
                                    }
                                },
                            )
                        } else {
                            None
                        };
                        tracing::info!(
                            %boundary,
                            pinned_layers = pinned_p,
                            partial_layers = partial_layer_ids.len(),
                            cached_experts = plan.cached_expert_count,
                            arena_bytes = arena_layout.bytes(),
                            online = online.is_some(),
                            ref_off_onboard_layers,
                            ref_off_arena_bytes,
                            pool_tokens = admitted.placement.pool_tokens,
                            attempt,
                            "GLM Flash EXPERT_SWAP_BOUNDARY admitted unified RTX partial expert arena"
                        );
                        admitted.static_expert_cache = Some(StaticExpertCacheAdmission {
                            plan,
                            rtx_layers: all_rtx_layers,
                            partial_layer_ids,
                            arena_layout,
                            bitset_stride_bytes,
                            bitset_bytes,
                            split_rtx_ids_bytes,
                            split_cold_masks_bytes,
                            split_hot_shared_bytes,
                            online,
                            reference_off_onboard_layers: ref_off_onboard_layers,
                            reference_off_arena_bytes: ref_off_arena_bytes,
                        });
                        final_attempt = Some((admitted, plans));
                        break;
                    }
                    Ok((admitted, _)) => {
                        last_error = Some(anyhow::anyhow!(
                            "static expert cache pass2 pool_tokens {} < target {}",
                            admitted.placement.pool_tokens,
                            target_pool_tokens
                        ));
                        cache_budget = cache_budget.saturating_mul(97) / 100;
                    }
                    Err(err) if is_capacity_shortfall(&err) => {
                        last_error = Some(err);
                        cache_budget = cache_budget.saturating_mul(96) / 100;
                    }
                    Err(err) => {
                        return Err(err).context(
                            "GLM Flash EXPERT_SWAP_BOUNDARY=static pass-2 admission failed",
                        );
                    }
                }
            }

            match final_attempt {
                Some(pair) => pair,
                None => {
                    if let Some(err) = last_error {
                        return Err(err).context("GLM Flash EXPERT_SWAP_BOUNDARY=static admission failed to converge");
                    }
                    // Zero partial experts fit in leftover VRAM: fall back explicitly with warning
                    // so a static A/B can never silently compare `off` against `off`.
                    tracing::warn!(
                        pinned_layers = pinned_p,
                        slack_bytes = slack,
                        cache_budget_bytes = cache_budget,
                        ref_off_onboard_layers,
                        pool_tokens = target_pool_tokens,
                        "GLM Flash EXPERT_SWAP_BOUNDARY=static could not fit any partial experts in leftover card VRAM; falling back to whole-layer off placement with static_expert_cache=None"
                    );
                    (pass1, pass1_plans)
                }
            }
        }
    };

    let count = admitted.working.rtx_layers.len();
    let expected = candidates
        .get(&count)
        .context("missing solved FITQ Spark split")?;
    if admitted.working.spark_layers.is_empty() {
        ensure!(expected.is_empty(), "unexpected idle Spark owners");
        ranks.clear();
        return Ok(Solved { admitted, plans, candidates, ranks, endpoints, owners, caps });
    }
    let start = count.checked_sub(first).context("invalid FITQ prefix")?;
    ensure!(
        working.spark_layers.get(start..) == Some(admitted.working.spark_layers.as_slice()),
        "invalid solved FITQ Spark suffix"
    );
    for layers in &mut ranks {
        layers.drain(..start);
    }
    Ok(Solved { admitted, plans, candidates, ranks, endpoints, owners, caps })
}

/// Returns `true` strictly for typed planner memory/capacity shortfalls
/// (`Refusal::{Capacity, PoolExceedsMemoryBound, FullContextShortfall, ResidentWeightLimit}`).
/// All non-capacity errors (geometry/owner `ensure!` violations, arithmetic/config/plan faults,
/// invalid facts/pins) return `false` so static admission propagates them fail-closed.
fn is_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<p::Refusal>()
            .is_some_and(cuteafd_loader_placement::placement::fitq2_admission::lacks_memory)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_capacity_shortfall_matches_only_typed_memory_refusals() {
        let capacity_cases = [
            p::Refusal::Capacity {
                budget: "rtx0".into(),
                phase: p::Phase::Warmup,
                required: 100,
                available: 90,
                owners: vec![],
            },
            p::Refusal::PoolExceedsMemoryBound {
                requested: 131_072,
                bound: 65_536,
            },
            p::Refusal::FullContextShortfall {
                context: 32_768,
                requirement: p::ContextRequirement::DefaultKvMin,
                tokens: 16_384,
                limiting: Box::new(p::Refusal::Capacity {
                    budget: "rtx0".into(),
                    phase: p::Phase::Ready,
                    required: 100,
                    available: 90,
                    owners: vec![],
                }),
            },
            p::Refusal::ResidentWeightLimit {
                gpu: 0,
                required: 100,
                limit: 90,
            },
        ];
        for refusal in capacity_cases {
            let direct = anyhow::Error::new(refusal.clone());
            assert!(
                is_capacity_shortfall(&direct),
                "expected direct capacity refusal to match: {refusal:?}"
            );
            let wrapped = anyhow::Error::new(refusal.clone()).context("outer admission context");
            assert!(
                is_capacity_shortfall(&wrapped),
                "expected wrapped capacity refusal to match: {refusal:?}"
            );
        }

        let non_capacity_refusals = [
            p::Refusal::InvalidFact("empty cudaMalloc request".into()),
            p::Refusal::InvalidPin("bad pin"),
            p::Refusal::MisalignedPool {
                tokens: 100,
                page_rows: 256,
            },
            p::Refusal::PoolBelowContext {
                tokens: 1024,
                context: 4096,
            },
            p::Refusal::PinConflict,
            p::Refusal::Unsupported,
            p::Refusal::MissingExecutor {
                family: "glm5_flash",
                executor: "test",
                issue: 1520,
            },
            p::Refusal::Unqualified {
                family: "glm5_flash",
                reason: "test",
            },
            p::Refusal::MissingExport {
                export: "kernel".into(),
                geometry: "sm120".into(),
                context: 4096,
                detail: "missing".into(),
            },
            p::Refusal::Overflow("FITQ workspace"),
            p::Refusal::Reconciliation(vec![]),
        ];
        for refusal in non_capacity_refusals {
            let err = anyhow::Error::new(refusal.clone()).context("outer");
            assert!(
                !is_capacity_shortfall(&err),
                "non-capacity refusal must NOT trigger fallback: {refusal:?}"
            );
        }

        // Untyped errors (including a spoofed capacity string) and non-Refusal errors must fail closed.
        let spoofed = anyhow::anyhow!(
            "memory budget 'rtx0' during decode warm-up needs 100 bytes, has 90 bytes available"
        );
        assert!(!is_capacity_shortfall(&spoofed));
        let geometry = anyhow::anyhow!("invalid GLM Flash FITQ target geometry");
        assert!(!is_capacity_shortfall(&geometry));
        let placement_err = anyhow::Error::new(PlacementError::AttentionPlacement {
            family: "glm5_flash",
            mode: AttentionPlacement::Layers,
            reason: "requires two GPUs",
        });
        assert!(!is_capacity_shortfall(&placement_err));
    }
}
