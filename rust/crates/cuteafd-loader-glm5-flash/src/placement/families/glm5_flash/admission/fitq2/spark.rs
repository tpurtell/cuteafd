//! Exact Spark TP suffixes for the shared onboarding solver.
use super::*;
use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
use cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging;

pub(super) struct Rank {
    rank: usize,
    resident: u64,
    io: SparkIoBytes,
    workspace: SparkWorkspaceBytes,
    /// Host memory of the load: the mounted reader's, or the push receiver's.
    staging: u64,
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
    let Solved { admitted, plans, candidates, ranks, endpoints, owners, caps } = solve(view, input, sms, rtx, process, push, quote)?;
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
pub(crate) fn plan_workers(
    view: &CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
) -> Result<AdmittedGlmf> {
    Ok(solve(view, input, sms, rtx, process, push, quote)?.admitted)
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

fn solve<'a>(
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    rtx: Rtx<'_>,
    mut process: ProcessOwners,
    push: Option<&dyn PushPricing>,
    quote: impl FnOnce(SparkEndpointOwners) -> Result<Vec<SparkWorkspaceBytes>>,
) -> Result<Solved<'a>> {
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
    process.spark_link(&input, false)?;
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
    let (_, inventory) = routed_slices(view, world, true, rtx.policy.staging_policy().routed())?;
    let n = working.spark_layers.len();
    let mut candidates = BTreeMap::new();
    if input.onboard == Onboard::Auto {
        candidates.insert(first + n, Vec::new()); // No worker owners if every layer lands on RTX.
    }
    let mut ranks = Vec::new();
    for (rank, &workspace) in owners.iter().enumerate() {
        let mut routed = plan_routed_staging_abi(
            view,
            world,
            rank,
            true,
            rtx.policy.staging_policy().routed(),
            ExpertTileOrder::InputMajor,
            programs.abi(),
        )?;
        let layers = routed_layers(input.cfg, &routed, &inventory, programs)?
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
