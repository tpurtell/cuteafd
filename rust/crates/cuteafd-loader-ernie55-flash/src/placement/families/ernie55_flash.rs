//! ERNIE supplies exact native owners; the shared planner selects the routed prefix and pool.
use crate::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::fit, families::ernie55_flash::fit::FitRequest, families::ernie55_flash::fit::PreparedFit, families::ernie55_flash::fit::TargetSpark};
use cuteafd_loader_placement::{placement::AttentionPlacement, placement::FfnMode, placement::LayerMode, placement::Onboard, placement::PoolFacts, placement::PoolMemory, placement::ResidentWeights, placement::planner::*, placement::prepare_pool};
use anyhow::{Context as _, Result, ensure};
use cuteafd_core::memory_layout::{Category, DeviceLayout, Item, ItemLifetime};
use std::collections::BTreeMap;

pub struct Admitted {
    pub solved: ResolvedPlan,
    pub onboarded: usize,
    pub spark_devices: Vec<DeviceLayout>,
    pub link: (u64, u64),
}

struct NativeContract(Contract);
impl Recipe for NativeContract {
    fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
        Ok(self.0.clone())
    }
}

fn modes(cfg: &Ernie55FlashConfig, source: &FitRequest) -> Vec<LayerMode> {
    let gpus = source.gpu_bytes.len();
    (0..cfg.layers)
        .map(|layer| match (gpus, cfg.mla_owner(layer, gpus), source.attention) {
            (1, _, _) => LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
            (_, Some(_), AttentionPlacement::Context) => LayerMode::ContextSplit,
            (_, Some(rank), _) => LayerMode::Whole { gpu: rank as u8, ffn: FfnMode::Split },
            _ => LayerMode::HeadSplit,
        })
        .collect()
}

fn link_cost(spark: Option<&TargetSpark>) -> Result<(u64, u64)> {
    let Some(spark) = spark else {
        return Ok((0, 0));
    };
    let link = spark.link()?;
    let logical = *link
        .envelope()
        .get(&Location::coordinator(0))
        .context("missing ERNIE SparkLink coordinator envelope")?;
    let mut physical = 0;
    for candidate in link.candidates() {
        let requests = fit::link_backings(candidate).into_iter().flat_map(|owner| owner.requests);
        let mut bytes = 0u64;
        for request in requests {
            bytes =
                bytes.checked_add(sm120_request_backing(request)?).context("ERNIE physical link overflow")?;
        }
        physical = physical.max(bytes);
    }
    Ok((logical, physical.checked_sub(logical).context("ERNIE physical link envelope")?))
}

#[test]
fn ernie_spark_link_refuses_ring_overrides() -> Result<()> {
    const CHILD: &str = "CUTEAFD_ERNIE_RING_TEST_CASE";
    const DEPTH: &str = "CUTEAFD_VERBS_HOST_RING_DEPTH";
    const SLOT: &str = "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES";
    let Ok(case) = std::env::var(CHILD) else {
        for (case, depth, slot) in [("blank", " ", ""), (DEPTH, "3", ""), (SLOT, "", "12582913")] {
            let status = std::process::Command::new(std::env::current_exe()?)
                .arg("ernie_spark_link_refuses_ring_overrides")
                .env(CHILD, case).env(DEPTH, depth).env(SLOT, slot).status()?;
            assert!(status.success(), "{case}");
        }
        return Ok(());
    };
    assert_eq!(link_cost(None)?, (0, 0));
    let spark = TargetSpark {
        working: cuteafd_loader_placement::placement::SparkWorkingSet {
            spark_ranks: 2, prefill_lanes: 2, ..Default::default()
        },
        executions: cuteafd_loader_plan::plan::spark_executions::admit_family(
            "ernie55_flash", &[1, 16, 80, 4096], Some(64), 4096, 2)?,
    };
    if case == "blank" {
        assert!(link_cost(Some(&spark))?.0 > 0);
        assert_eq!(spark.link()?.geometry().endpoints.rings,
            cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS);
    } else {
        let error = link_cost(Some(&spark)).unwrap_err().to_string();
        assert!(error.contains(&case) && error.contains("unsupported for ERNIE"), "{error}");
    }
    Ok(())
}

/// The retained host quota grows in whole chunks and stops at its host ceiling.
fn mapping_curve(
    rank: usize,
    source: &FitRequest,
    prepared: &PreparedFit,
    rows: u64,
    maximum: u64,
) -> Result<Option<ByteCurve>> {
    if source.host_quota.is_none() { return Ok(None); }
    Ok(Some(step_curve(maximum, |pages| source.host_mapping_bytes(
        prepared.host_geometry, source.pool.context.served(pages * rows), rank))?))
}

fn step_curve(maximum: u64, bytes: impl Fn(u64) -> Result<u64>) -> Result<ByteCurve> {
    let mut pieces = Vec::new();
    let mut first = 1;
    let final_cost = bytes(maximum)?;
    while first <= maximum {
        let cost = bytes(first)?;
        let mut last = maximum;
        if final_cost != cost {
            let mut low = first;
            while low < last {
                let middle = low + (last - low).div_ceil(2);
                if bytes(middle)? == cost {
                    low = middle;
                } else {
                    last = middle - 1;
                }
            }
        }
        pieces.push(BytePiece {
            first,
            last,
            bytes_at_first: cost,
            bytes_per_page: 0,
            granularity: 1,
            backings: 1,
        });
        first = last + 1;
    }
    Ok(ByteCurve(pieces))
}

fn allocation(
    location: Location,
    id: &str,
    category: Category,
    group: &str,
    curve: ByteCurve,
    maximum: u64,
) -> Result<Component> {
    let template = Allocation::buffer(id, location, curve.at(1)?, Lifetime::RESIDENT, category, group);
    let mut owner = Component::allocation(template, curve.clone(), false, maximum);
    owner.byte_extent(curve)?;
    Ok(owner)
}

fn physical(location: Location, group: &str, bytes: ByteCurve, lifetime: Lifetime) -> Result<Component> {
    let allowance =
        Allowance { location, source: group.into(), assumed: false, bytes: bytes.at(1)?, lifetime };
    Ok(Component {
        activation: Activation::always(),
        bytes,
        kind: ComponentKind::PhysicalAllowance(allowance),
    })
}

fn item_owner(location: Location, item: &Item, id: &str, maximum: u64) -> Result<Component> {
    let curve = ByteCurve::fixed(item.bytes, maximum);
    let lifetime = if item.lifetime == ItemLifetime::PostReadyReserve {
        Lifetime { first: Phase::Growth, last: Phase::Growth }
    } else {
        Lifetime::RESIDENT
    };
    if matches!(item.category, Category::Runtime | Category::Reserved) || lifetime != Lifetime::RESIDENT {
        return physical(location, &item.group, curve, lifetime);
    }
    allocation(location, id, item.category, &item.group, curve, maximum)
}

fn weight(location: Location, id: String, bytes: u64, maximum: u64) -> Component {
    Component::resident_weight(
        ResidentWeight { id, weights: ResidentWeights(bytes), location },
        ByteCurve::fixed(bytes, maximum),
    )
}

pub fn admit(
    cfg: &Ernie55FlashConfig,
    input: &cuteafd_loader_plan::plan::PlanInput,
    source: &FitRequest,
    prepared: &PreparedFit,
) -> Result<Admitted> {
    let gpus = source.gpu_bytes.len();
    let sparks = source.spark_bytes.len();
    let rows = prepared.kv[0].pool_unit_tokens();
    let memory = prepared
        .kv
        .iter()
        .zip(&source.gpu_bytes)
        .map(|(kv, &available_bytes)| PoolMemory { available_bytes, bytes_per_unit: kv.pool_bytes(rows) })
        .collect();
    let policy = prepare_pool(PoolFacts { memory, unit_rows: rows, ..source.pool.clone() })?;
    let maximum = (policy.ceiling() / rows).max(1);
    let prefill = PrefillShape { rows: source.stage_rows as u64, waves: source.prefill_waves };
    let request = Request {
        context: source.pool.context,
        pool: policy.requested().map_or(Pin::Auto, Pin::Exact),
        onboard: match source.onboard {
            Onboard::Auto => Pin::Auto,
            Onboard::Layers(n) => Pin::Exact(n as u64),
        },
        prefill: Pin::Exact(prefill),
        operation: if source.device_sampling.is_some() { Operation::Serving } else { Operation::Scoring },
        resident_weight_limit: Some(source.resident_weight_limit),
        spark_reply_formats: Default::default(),
    };
    let routed = &prepared.routed;
    ensure!(
        prepared.resident.is_empty()
            || prepared.resident.len() == routed.len()
                && prepared.resident.iter().all(|layer| layer.len() == gpus
                    && layer.iter().all(|bytes| bytes.is_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES))),
        "ERNIE routed arenas must provide one aligned native region per layer and coordinator"
    );
    let counts: Vec<usize> = if sparks == 0 {
        vec![routed.len()]
    } else if prepared.resident.is_empty() {
        vec![0]
    } else {
        (0..routed.len()).collect()
    };
    let mut contract = Contract {
        phase_order: PhaseOrder::TARGET_THEN_DRAFT,
        resident_weight_limit: request.resident_weight_limit,
        spark_reply_formats: None,
        page_rows: rows,
        maximum_pages: maximum,
        pool_page_multiple: 1,
        gpus,
        variables: vec![
            Variable::Onboard {
                layers: routed.clone(),
                destination: (0..gpus as u8).collect(),
                counts: counts.clone(),
            },
            Variable::AttentionProfiles {
                layers: (0..cfg.layers).collect(),
                values: vec![modes(cfg, source)],
            },
            Variable::Prefill(vec![prefill]),
            Variable::Lanes(vec![1]),
        ],
        requires: Vec::new(),
        components: Vec::new(),
    };
    if sparks > 0 {
        contract.variables.push(Variable::ExpertHome {
            layers: routed.clone(),
            rank_sets: vec![(0..sparks as u8).collect()],
        });
    }
    let mut budgets = Vec::new();
    let fixed = |bytes| ByteCurve::fixed(bytes, maximum);
    let link = link_cost(prepared.spark.as_ref())?;
    for rank in 0..gpus {
        let device = &prepared.devices[rank];
        let location = Location::coordinator(rank as u8);
        let baseline = if let Some(samples) = &source.preweight {
            Baseline::Sampled {
                phase: Phase::Load,
                free: samples[rank].free,
                source: "ERNIE pre-weight CUDA sample".into(),
            }
        } else {
            Baseline::Forecast {
                occupied: 0,
                assumed: false,
                source: "context and program owners charged separately".into(),
            }
        };
        budgets.push(Budget {
            id: device.name(),
            locations: vec![location],
            physical_bytes: source
                .preweight
                .as_ref()
                .map_or(device.capacity_bytes, |samples| samples[rank].total),
            logical_bytes: device.capacity_bytes,
            headroom: source.reserve.iter().map(|item| item.bytes).sum(),
            baseline,
        });
        let mut fixed_weights = ResidentWeights(0);
        // Without a remote suffix all fixed requests are known before solving.
        // Feed the shared pool physical lists for split owners, including the
        // small TP2 control words hidden behind large receive planes.
        let mut split = BTreeMap::<&str, Vec<u64>>::new();
        let mut independent = 0;
        if sparks == 0 {
            for owner in &prepared.physical_backings[rank] {
                let name = match owner.backing.as_str() {
                    "target TP2 receive planes" | "target TP2 control" => "target TP2 peer exchange",
                    name if owner.requests.len() > 1 => name,
                    _ => continue,
                };
                split.entry(name).or_default().extend(&owner.requests);
            }
            independent = independent_backing_slack(split.values().flatten().copied())?;
        }
        for item in &device.items {
            if source.reserve.contains(item)
                || source.preweight.is_some()
                    && matches!(
                        item.group.as_str(),
                        "pre-weight context and existing residency" | "pre-weight program modules"
                    )
            {
                continue;
            }
            let id = format!("ernie.gpu{rank}.{}", item.group);
            if sparks == 0 && item.group == ALLOCATION_GRANULARITY_GROUP {
                // The split receipts below already own their independent tails.
                let rest = item.bytes.checked_sub(independent).context("ERNIE split backing slack")?;
                if rest != 0 {
                    contract.components.push(physical(location, &item.group, fixed(rest), Lifetime::RESIDENT)?);
                }
                continue;
            }
            if let Some(requests) = split.remove(item.group.as_str()) {
                if let Some(tail) = request_list_tail(&id, location, Lifetime::RESIDENT, requests, maximum)? {
                    contract.components.push(tail);
                }
            }
            contract.components.push(item_owner(location, item, &id, maximum)?);
            if matches!(item.group.as_str(), "embedding" | "target core" | "dSpark weight arena") {
                fixed_weights = fixed_weights.checked_add(ResidentWeights(item.bytes))?;
                contract.components.push(weight(location, id, item.bytes, maximum));
            }
        }
        ensure!(split.is_empty(), "ERNIE missing split request owners: {:?}", split.keys());
        let draft_bytes = prepared.draft_ranks.get(rank).map_or(0, |draft| draft.arena.bytes() as u64);
        ensure!(
            Some(fixed_weights.0)
                == (prepared.target_ranks[rank].static_weights as u64).checked_add(draft_bytes),
            "ERNIE static target and draft rank {rank} differ from their resident-weight owners"
        );
        if rank == 0 && sparks > 0 {
            contract.components.push(allocation(
                location,
                "ernie.spark.link",
                Category::Transport,
                "target SparkLink",
                fixed(link.0),
                maximum,
            )?);
            contract.components.push(physical(
                location,
                "SparkLink independent backing slack",
                fixed(link.1),
                Lifetime::RESIDENT,
            )?);
        }
        let kv = &prepared.kv[rank];
        for (name, stride) in [
            ("MLA-DSA records", kv.mla_bytes(rows)),
            ("DSA indexer keys", kv.indexer_bytes(rows)),
            ("HCA compressed pages", kv.hca_bytes(rows)),
        ] {
            if stride == 0 {
                continue;
            }
            contract.components.push(allocation(
                location,
                &format!("ernie.gpu{rank}.{name}"),
                Category::Kv,
                name,
                ByteCurve::linear_rounded(stride, stride, maximum, SM120_ALLOCATION_GRANULARITY_BYTES),
                maximum,
            )?);
        }
        if let Some(curve) = mapping_curve(rank, source, prepared, rows, maximum)? {
            contract.components.push(physical(
                location,
                "retained host mapping page tables",
                curve,
                Lifetime::RESIDENT,
            )?);
        }
        for (option, &count) in counts.iter().enumerate().filter(|(_, count)| **count > 0) {
            let bytes = prepared.resident[..count].iter().try_fold(0u64, |sum, layer| {
                sum.checked_add(layer[rank]).context("ERNIE packed expert arena overflow")
            })?;
            let id = format!("ernie.gpu{rank}.experts.{count}");
            let mut owner =
                allocation(location, &id, Category::Experts, "routed expert arena", fixed(bytes), maximum)?;
            owner.activation = Activation::choice(0, option);
            let mut resident = weight(location, id, bytes, maximum);
            resident.activation = owner.activation.clone();
            contract.components.extend([owner, resident]);
        }
        let nonempty = Activation {
            clauses: counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(option, _)| vec![Choice { variable: 0, option }])
                .collect(),
        };
        for (name, bytes) in &prepared.expert_workspace {
            let mut owner = allocation(
                location,
                &format!("ernie.gpu{rank}.exl3.{name}"),
                Category::Workspace,
                name,
                fixed(sm120_request_backing(*bytes)?),
                maximum,
            )?;
            owner.activation = nonempty.clone();
            contract.components.push(owner);
        }
    }
    if sparks == 0 {
        contract.add_small_request_pool();
    }
    let mut workers =
        spark_suffixes(input, source, prepared.spark.as_ref(), routed, &counts, &mut contract, &mut budgets)?;
    if let Some(available) = source.host_mapping.host_capacity {
        let quota = source.host_quota.context("missing staged host quota")?;
        let payload = step_curve(maximum, |pages| quota.payload(prepared.host_geometry,
            source.pool.context.served(pages * rows)))?;
        contract.components.push(physical(Location::PINNED, "retained prefix host slabs", payload, Lifetime::RESIDENT)?);
        budgets.push(Budget {
            id: "retained prefix host slabs".into(), locations: vec![Location::PINNED],
            physical_bytes: available, logical_bytes: available, headroom: 0,
            baseline: Baseline::Sampled { free: available, phase: Phase::Load,
                source: "host headroom after retained and future pinned owners".into() },
        });
    }
    // The measured pre-weight census rows are left out of the contract above;
    // the sample they describe becomes one named owner per rank here.
    cuteafd_loader_placement::placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "ERNIE")?;
    let solved = solve_prepared(request, budgets, &NativeContract(contract), &policy)?;
    let local = &solved.decisions.onboard_layers[0];
    let onboarded = local.len();
    ensure!(
        routed.starts_with(local) && solved.decisions.onboard_layers.iter().all(|layers| layers == local),
        "ERNIE shared planner returned incompatible local expert homes"
    );
    let spark_devices = if sparks == 0 {
        Vec::new()
    } else {
        workers.remove(&onboarded).context("ERNIE missing admitted Spark suffix")?
    };
    Ok(Admitted { solved, onboarded, spark_devices, link })
}

/// Price every executable remote suffix before the common solver picks a prefix;
/// an undersized Spark can force additional local layers or refuse the layout.
fn spark_suffixes(
    input: &cuteafd_loader_plan::plan::PlanInput,
    source: &FitRequest,
    spark: Option<&TargetSpark>,
    routed: &[usize],
    counts: &[usize],
    contract: &mut Contract,
    budgets: &mut Vec<Budget>,
) -> Result<BTreeMap<usize, Vec<DeviceLayout>>> {
    let sparks = source.spark_bytes.len();
    let maximum = contract.maximum_pages;
    let mut workers = BTreeMap::new();
    if let Some(base) = spark {
        let catalog = input.expert_catalog()?;
        let regions = routed
            .iter()
            .map(|&layer| catalog.exl3_spark_arena_bytes(layer, sparks))
            .collect::<Result<Vec<_>>>()?;
        let mut shared = BTreeMap::<(usize, usize, String, u64), (Item, Activation)>::new();
        for (option, &count) in counts.iter().enumerate() {
            let mut spark = base.clone();
            spark.working.rtx_layers = routed[..count].to_vec();
            spark.working.spark_layers = routed[count..].to_vec();
            let devices = fit::spark_devices(source, &spark, &regions[count..])?;
            for (rank, device) in devices.iter().enumerate() {
                for (index, item) in device.items.iter().enumerate() {
                    if item.group == "SPARK_RESERVE" {
                        continue;
                    }
                    shared
                        .entry((rank, index, item.group.clone(), item.bytes))
                        .or_insert_with(|| (item.clone(), Activation::default()))
                        .1
                        .clauses
                        .push(vec![Choice { variable: 0, option }]);
                }
            }
            workers.insert(count, devices);
        }
        for (rank, &capacity) in source.spark_bytes.iter().enumerate() {
            let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
            budgets.push(Budget {
                id: format!("spark{rank}"),
                locations: vec![location],
                physical_bytes: capacity,
                logical_bytes: capacity,
                headroom: 0,
                baseline: Baseline::Forecast {
                    occupied: 0,
                    source: "worker budget before its packed arena".into(),
                    assumed: false,
                },
            });
        }
        for ((rank, index, group, bytes), (item, activation)) in shared {
            let location = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
            let mut owner =
                item_owner(location, &item, &format!("ernie.spark{rank}.{index}.{group}.{bytes}"), maximum)?;
            owner.activation = activation;
            contract.components.push(owner);
        }
    }
    Ok(workers)
}
