//! The same physical owners feed offline forecasts and measured startup budgets.
use super::{Config, Family, KvLayout, WeightLayout, ID, MUSE_GLIMMER};
use crate::families::muse_glimmer::{weights, PAGE_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::{
        Basis, Category, DeviceKind, DeviceLayout, HostLayout, Item, MemoryKind, MemoryLayout,
    },
    prefix::HostCacheGeometry,
};
use cuteafd_loader_io::media::muse_vision;
use cuteafd_loader_placement::{
    formats::trellis_core::ProjectionScratchLayout,
    placement::{self, graph_reserve, planner as p, FfnMode, LayerMode},
    plan::checkpoint::Checkpoint,
    serving_capacity::decode_graph_buckets::BucketsMode,
    shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES},
};
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    layout::{self, LayoutOptions},
    ExpertPlacement, MediaMode, PlanInput, PlanReport, SolvedPhaseLedger,
};

pub struct Admission {
    pub plan: p::ResolvedPlan,
    pub graph_policies: Vec<graph_reserve::Resolved>,
    pub kv: KvLayout,
    pub slots: u64,
    pub marks: u64,
    pub host_prefix: Option<(u64, u64)>,
    pub encoder: EncoderPlacement,
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

pub fn solve(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    vision: MediaMode,
    budgets: Vec<p::Budget>,
) -> Result<Admission> {
    let cfg = Config::parse(&source.config)?;
    weights::validate(source, &cfg)?;
    let world = opts.rtx_bytes.len();
    ensure!(
        matches!(world, 1 | 2) && budgets.len() == world + 1 && (world == 1 || opts.head_split),
        "Glimmer requires TP1 or balanced head-split TP2 and a host budget"
    );
    ensure!(
        opts.decode_lanes == 1 && !opts.host_embedding && opts.drafter_bytes == 0,
        "Glimmer needs one local lane and a device embedding without an external drafter"
    );
    ensure!(
        opts.context_tokens <= cfg.max_position_embeddings as u64,
        "requested context exceeds Glimmer checkpoint"
    );
    let context = if opts.context_tokens == 0 {
        p::Context::automatic(cfg.max_position_embeddings as u64)
    } else {
        p::Context::pinned(opts.context_tokens)
    };
    let slots = opts.resolved_concurrency(ID);
    cuteafd_core::concurrency::validate(ID, slots)?;
    ensure!(
        opts.state_slots.is_none_or(|n| n == slots) && opts.prefix_slots.is_none(),
        "Glimmer state slots follow concurrency and positional marks follow the prefix budget"
    );
    let rows = u64::from(opts.decode_rows);
    ensure!(
        slots <= rows,
        "Glimmer needs at least one decode row per active sequence"
    );
    let kv = KvLayout::new(&cfg, world, opts.glimmer_kv, rows)?;
    let rank_geometry = &kv.geometry.ranks[0];
    let page = rank_geometry.persistent_unit_bytes;
    let host = HostCacheGeometry {
        unit_rows: PAGE_ROWS,
        page_bytes: page * world as u64,
        mark_bytes: rank_geometry.retained_mark_bytes * world as u64,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let entries = opts.prefix_entries(ID);
    let enabled = entries > 0 && opts.host_cache_bytes != Some(0);
    let marks = cuteafd_core::prefix::mark_slots_with_host(
        slots,
        entries,
        host.mark_bytes,
        opts.mimo_prefix_mark_bytes,
        enabled,
    );
    let host_prefix = if enabled {
        let chunk = host.chunk_bytes();
        let quota = host
            .resolve(
                opts.host_cache_bytes,
                context.maximum,
                slots,
                budgets[world].physical_bytes,
                chunk,
            )
            .context("Glimmer host prefix overflow")?;
        ensure!(quota > 0, "Glimmer host prefix quota resolved to zero");
        Some((quota, chunk.min(quota)))
    } else {
        None
    };
    let mut pool_facts =
        placement::PoolFacts::new(context, opts.pool_tokens.filter(|n| *n > 0), PAGE_ROWS);
    pool_facts.encoding_limit = Some(u32::MAX as u64);
    pool_facts.target = opts.target_pool_tokens;
    for (i, b) in budgets[..world].iter().enumerate() {
        ensure!(
            b.locations == [p::Location::coordinator(i as u8)],
            "misplaced Glimmer budget for rank {i}"
        );
        pool_facts.memory.push(placement::PoolMemory {
            available_bytes: b.available()?,
            bytes_per_unit: page,
        });
    }
    let pool = placement::prepare_pool(pool_facts)?;
    let maximum = pool.maximum_tokens() / PAGE_ROWS;
    let prefill = p::PrefillShape {
        rows: prefill_rows,
        waves: 1,
    };
    let request = p::Request {
        context,
        pool: opts
            .pool_tokens
            .filter(|n| *n > 0)
            .map_or(p::Pin::Auto, p::Pin::Exact),
        onboard: p::Pin::Auto,
        prefill: p::Pin::Exact(prefill),
        operation: p::Operation::Serving,
        resident_weight_limit: Some(placement::ResidentWeights(opts.weight_budget_bytes)),
        spark_reply_formats: Default::default(),
    };
    let (quota_bytes, chunk_bytes) = host_prefix.unwrap_or_default();
    let mut allocations = p::serving::ServingOwners {
        selector: p::serving::SelectorOwners {
            location: p::Location::coordinator(0),
            capacity: rows as usize,
            vocab: cfg.vocab_size,
            device_sampling: true,
        },
        prefix: p::serving::HostPrefixOwners {
            quota_bytes,
            chunk_bytes,
        },
    }
    .allocations()?;
    let mut encoder = EncoderPlacement {
        kind: EncoderKind::Off,
        weights: 0,
        scratch: 0,
        replicas: vec![],
        reason: "VISION=off".into(),
        shortfall: 0,
    };
    ensure!(
        matches!(
            vision,
            MediaMode::Auto | MediaMode::Off | MediaMode::Rtx(None | Some(0))
        ) && (vision == MediaMode::Off || opts.vision_replicas == 1),
        "Glimmer bundles a single RTX0 tower"
    );
    let mut components = Vec::new();
    let mut graph_policies = Vec::with_capacity(world);
    let mut allowances = Vec::new();
    // The eager first forward always runs the BF16 vocabulary head, even
    // with FITQ projections or graphs off. All linear calls share one serving
    // thread and stream per device. The bundled tower uses native kernels.
    let warmup = p::Lifetime {
        first: p::Phase::Warmup,
        last: p::Phase::Growth,
    };
    let mut blas = Vec::new();
    let mut mount = MountLoad::default();
    let mut transient = 0;
    let life = p::Lifetime::RESIDENT;
    for rank in 0..world {
        let gpu = p::Location::coordinator(rank as u8);
        blas.push(p::serving::BlasOwners {
            name: format!("Glimmer rank {rank} linear"),
            process: "coordinator".into(),
            thread: "glimmer/blas/serve".into(),
            location: gpu,
            gemm: true,
            lt: false,
            lifetime: warmup,
            activation: p::Activation::always(),
        });
        // linear.cu kLinearBlasWorkspace is a separate tracked cudaMalloc.
        allocations.push(p::Allocation::buffer(
            format!("glimmer.r{rank}.blas"),
            gpu,
            4 << 20,
            warmup,
            Category::Workspace,
            "shared/blas/linear",
        ));
        let weights = WeightLayout::new(source, &cfg, rank, world)?;
        components.extend(p::weight_arena_components(
            &weights.arena,
            gpu,
            life,
            maximum,
            MemoryKind::Weights,
        )?);
        transient = transient.max(weights.peak_staging_bytes()?);
        for span in weights
            .vision_slices
            .values()
            .filter(|_| vision != MediaMode::Off)
        {
            mount.merge(MountLoad::read(ReadBatch::new(
                span.rows.len(),
                span.stride,
                span.columns.len(),
                STEP_BYTES,
            )?));
        }
        let mut add = |name: &str, bytes: u64, category, group| {
            if bytes > 0 {
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.r{rank}.{name}"),
                    gpu,
                    bytes,
                    life,
                    category,
                    group,
                ));
            }
        };
        if rank == 0 && vision != MediaMode::Off {
            // Native vision creates the full/window AOT entries after PreWeight.
            // SM120 stage 1 and repeat, first ledger before GEMM (#1073):
            // 676,618,912 untracked - 2,122,400 tails - 672,399,360 baseline.
            const VISION_MODULE_BYTES: u64 = 2 << 20;
            components.push(p::Component {
                activation: p::Activation::always(),
                bytes: p::ByteCurve::fixed(VISION_MODULE_BYTES, maximum),
                kind: p::ComponentKind::PhysicalAllowance(p::Allowance {
                    location: gpu,
                    bytes: VISION_MODULE_BYTES,
                    lifetime: life,
                    source: "Glimmer vision AOT modules".into(),
                    assumed: false,
                }),
            });
            let tower = weights.vision.as_ref().context("missing Glimmer tower")?;
            encoder = EncoderPlacement {
                kind: EncoderKind::Rtx { gpu: 0 },
                weights: tower.bytes() as u64,
                scratch: muse_vision::scratch_bytes_for(&source.config, muse_vision::MAX_TOKENS)
                    .map_err(anyhow::Error::msg)?,
                replicas: vec![],
                reason: "Bundled vision on the local coordinator".into(),
                shortfall: 0,
            };
            components.extend(p::weight_arena_components(
                tower,
                gpu,
                life,
                maximum,
                MemoryKind::Weights,
            )?);
            add(
                "vision",
                encoder.scratch,
                Category::Workspace,
                "vision scratch",
            );
        }
        add("full", page, Category::Kv, "paged KV");
        let staged = kv.open_page.map_or(0, |s| s.bytes() as u64);
        add(
            "open",
            slots * staged,
            Category::Kv,
            cuteafd_core::KV_BMS_STAGING_OWNER,
        );
        add(
            "signs",
            kv.signs.total_bytes() as u64,
            Category::Tables,
            cuteafd_core::RHT128_SIGN_TABLES_OWNER,
        );
        add(
            "rings",
            slots * (rank_geometry.active_state_per_sequence_bytes - staged),
            Category::Kv,
            "sliding append rings",
        );
        add(
            "marks",
            marks
                .checked_mul(rank_geometry.retained_mark_bytes)
                .context("mark bytes overflow")?,
            Category::Prefix,
            "device prefix marks",
        );
        // Prefill consumes one append step at a time in the same lane scratch.
        let h = cfg.hidden_size as u64;
        let ffn = 2 * cfg.intermediate_size;
        let qkv = (3 * cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim;
        add(
            "lane",
            2 * rows * (3 * h + (ffn.max(qkv) / world) as u64),
            Category::Workspace,
            "target lane",
        );
        add(
            "metadata",
            24 * rows,
            Category::Workspace,
            "row descriptors",
        );
        add(
            "pages",
            4 * slots * context.maximum.div_ceil(PAGE_ROWS),
            Category::Workspace,
            "full KV page table",
        );
        if rank == 0 {
            add(
                "logits",
                4 * rows * cfg.vocab_size as u64,
                Category::Workspace,
                "target vocabulary",
            );
        }
        if world == 2 {
            add(
                "local-logits",
                2 * rows * cfg.vocab_size as u64,
                Category::Workspace,
                "rank vocabulary",
            );
            add("reduce", 2 * h * rows, Category::Workspace, "TP2 reduction");
        }
        if !weights.dense.is_empty() {
            let mut scratch: Option<ProjectionScratchLayout> = None;
            for [n, k] in weights
                .dense
                .iter()
                .map(|d| d.local_shape)
                .collect::<std::collections::BTreeSet<_>>()
            {
                let layout = ProjectionScratchLayout::for_exact_core(
                    k,
                    n,
                    rows as usize,
                    false,
                    "fitq_q4k6",
                    6,
                )?;
                if let Some(s) = &mut scratch {
                    s.merge(&layout)?
                } else {
                    scratch = Some(layout)
                }
            }
            for (name, bytes) in scratch.unwrap().storage()?.owners {
                add(
                    &format!("trellis.{name}"),
                    bytes as u64,
                    Category::Workspace,
                    "FITQ projection",
                );
            }
        }
        // Rank::new reserves a pinned upload per stable destination before
        // serving. Media shares the dead normalization plane on the GPU.
        for (name, bytes) in [
            ("metadata", 24 * rows),
            ("pages", 4 * slots * context.maximum.div_ceil(PAGE_ROWS)),
            ("media", 2 * rows * h),
        ] {
            allocations.push(p::Allocation::buffer(
                format!("glimmer.r{rank}.upload.{name}"),
                p::Location::PINNED,
                bytes,
                life,
                Category::Staging,
                "ordered text uploads",
            ));
        }
        let policy = if !opts.decode_graphs {
            graph_reserve::disabled(rank)
        } else {
            ensure!(
                opts.decode_graph_buckets != BucketsMode::On,
                "Glimmer uses a single masked row width and has no bucketed graph twins"
            );
            if world == 1 {
                // SM120 BF16 D64 census (2026-12-21, #1073): one 888-node
                // whole graph, zero visible driver growth through 46 replays.
                // The shared tail covers the bank's one-chunk bootstrap.
                graph_reserve::current(rank, false, 0, graph_reserve::GRAPH_CHUNK)?
            } else {
                // Provisional TP2 envelope until segmented captures are measured.
                let count = 2 * cfg.num_hidden_layers as u64 + 1;
                let arch = placement::ArchContext::coordinator(opts.rtx_bytes[rank], None);
                graph_reserve::current_envelope_bytes(rank, count * arch.graph_executable_bytes)?
            }
        };
        if policy.bytes > 0 {
            allowances.push(p::Allowance {
                location: gpu,
                bytes: policy.bytes,
                lifetime: p::Lifetime {
                    first: p::Phase::Warmup,
                    last: p::Phase::Growth,
                },
                source: graph_reserve::source(&format!("glimmer.graphs.{rank}")),
                assumed: world == 2 && !policy.is_user_total(),
            });
        }
        graph_policies.push(policy);
    }
    allocations.extend(mount.allocations("glimmer.mount"));
    if transient > 0 {
        allocations.push(p::Allocation::buffer(
            "glimmer.text-staging",
            p::Location::HOST,
            transient,
            p::Lifetime {
                first: p::Phase::Load,
                last: p::Phase::Load,
            },
            Category::Staging,
            "text weight staging",
        ));
    }
    let mut contract = p::Contract::fixed(
        PAGE_ROWS,
        maximum,
        world,
        p::Facts {
            phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
            allocations,
            resident_weights: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![],
            allowances,
            driver_page_tables: vec![],
            allocation_granularity: vec![],
        },
    );
    contract.components.extend(components);
    contract
        .components
        .extend(p::serving::blas_occupancy(p::serving::blas_components(
            "sm_120",
            &blas,
            maximum,
            contract.phase_order,
        )?));
    let mode = if world == 1 {
        LayerMode::Whole {
            gpu: 0,
            ffn: FfnMode::Owner,
        }
    } else {
        LayerMode::HeadSplit
    };
    contract.variables = vec![
        p::Variable::AttentionProfiles {
            layers: (0..cfg.num_hidden_layers).collect(),
            values: vec![vec![mode; cfg.num_hidden_layers]],
        },
        p::Variable::Prefill(vec![prefill]),
        p::Variable::Lanes(vec![1]),
    ];
    for rank in 0..world {
        contract.set_byte_extent(
            &format!("glimmer.r{rank}.full"),
            p::ByteCurve::linear_rounded(
                page,
                page,
                maximum,
                p::SM120_ALLOCATION_GRANULARITY_BYTES,
            ),
        )?;
    }
    p::fixed_request_tails(
        &mut contract.components,
        maximum,
        &["weight arena", "paged KV"],
    )?;
    let pooled = p::pooled_small_request_selections(
        &contract.components,
        &contract.variables,
        p::PhaseOrder::TARGET_THEN_DRAFT,
        maximum,
    )?;
    contract.components.extend(pooled);
    let plan = placement::sampled_baseline::solve_prepared(
        request,
        budgets,
        &Prepared(contract),
        &pool,
        ID,
    )?;
    Ok(Admission {
        plan,
        graph_policies,
        kv,
        slots,
        marks,
        host_prefix,
        encoder,
    })
}

pub(super) fn layout(
    input: &PlanInput,
    report: &mut PlanReport,
    opts: &mut LayoutOptions,
    requested: ExpertPlacement,
) -> Result<MemoryLayout> {
    ensure!(
        requested.spark_ranks() == 0,
        "Glimmer has no routed experts"
    );
    let rows =
        layout::resolve_prefill(input, report, opts, 0, MUSE_GLIMMER.prefill_limits())?.unit_rows;
    let (total, free) = layout::recipe_host_memory(opts)?;
    let host_headroom = placement::reserve::host(total, placement::reserve::DEFAULT_HOST_FLOOR);
    let mut budgets = Vec::new();
    // BF16 TP1 PreWeight, SM120 driver 13.2, stage 1 (#1073):
    // 672,399,360 B used minus 586,416,128 B context. Forecast only for
    // other views/topologies. Live admission samples the actual modules.
    const MODULE_BYTES: u64 = 85_983_232;
    let context = cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES;
    for (rank, &capacity) in opts.rtx_bytes.iter().enumerate() {
        budgets.push(p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: capacity,
            logical_bytes: capacity,
            headroom: placement::reserve::gpu(ID),
            baseline: p::Baseline::Forecast {
                occupied: context + MODULE_BYTES,
                source: "SM120 context and modules".into(),
                assumed: true,
            },
        });
    }
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: host_headroom,
        baseline: p::Baseline::Sampled {
            free,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    let admitted = solve(input.checkpoint(), opts, rows, report.vision, budgets)?;
    let plan = admitted.plan;
    let mut devices = Vec::new();
    for rank in 0..opts.rtx_bytes.len() {
        let mut items = plan.items(p::Location::coordinator(rank as u8))?;
        items.push(Item::new(
            Category::Runtime,
            "CUDA context",
            "sm_120",
            context,
            Basis::Calibrated,
        ));
        items.push(Item::new(
            Category::Runtime,
            "CUDA modules",
            "sm_120",
            MODULE_BYTES,
            Basis::Estimated,
        ));
        items.extend(placement::reserve::gpu_item(ID));
        devices.push(DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: opts.rtx_bytes[rank],
            worker_budget_bytes: 0,
            kv_tokens: plan.pool_tokens,
            items,
        });
    }
    let quota = admitted.host_prefix.map_or(0, |(n, _)| n);
    let mut host_items = plan.items(p::Location::HOST)?;
    host_items.extend(plan.items(p::Location::PINNED)?);
    host_items.retain(|i| i.category != Category::Prefix);
    report.host_budget_bytes = quota;
    report.host_ledger = Some(
        HostLayout::new(total, free, host_headroom, quota, host_items)
            .context("Glimmer host budget overflow")?,
    );
    report.phase_ledger = Some(SolvedPhaseLedger::from(&plan));
    report.encoder = Some(admitted.encoder);
    report.max_image_tokens = Some(muse_vision::MAX_TOKENS as usize);
    let extent = format!(
        "Glimmer {} token context, {} active rings and {} prefix marks.",
        plan.served_context(),
        admitted.slots,
        admitted.marks,
    );
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: vec![],
        notes: vec![extent, "Offline SM120 module and graph forecasts require reconciliation against startup measurements.".into()],
    })
}
