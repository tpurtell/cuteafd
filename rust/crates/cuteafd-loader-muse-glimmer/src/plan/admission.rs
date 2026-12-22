//! The same physical owners feed offline forecasts and measured startup budgets.
use super::{drafter::{self, GlimmerDrafter}, Config, Family, KvLayout, WeightLayout, ID, MUSE_GLIMMER};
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
    formats::{fitq2::DenseProjectionStaging, trellis_core::ProjectionScratchLayout},
    placement::{self, graph_reserve, planner as p, FfnMode, LayerMode},
    plan::{checkpoint::Checkpoint, fitq_prefill},
    serving_capacity::decode_graph_buckets::BucketsMode,
    shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES},
};
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    layout::{self, LayoutOptions},
    ExpertPlacement, MediaMode, PlanInput, PlanReport, SolvedPhaseLedger,
};

/// Compiled row capacity of exported `trellis_glimmer_*_fitq_q4k6_a8` kernels.
pub const FITQ_A8_COMPILED_ROWS: usize = 4096;

pub struct Admission {
    pub plan: p::ResolvedPlan,
    pub graph_policies: Vec<graph_reserve::Resolved>,
    pub fitq_prefill: fitq_prefill::Policy,
    pub dense_scratch: Vec<Option<ProjectionScratchLayout>>,
    pub drafter: Option<GlimmerDrafter>,
    pub kv: KvLayout,
    pub slots: u64,
    pub marks: u64,
    pub host_prefix: Option<(u64, u64)>,
    pub media_cache_bytes: u64,
    pub encoder: EncoderPlacement,
}

/// Resolve Muse-Glimmer's per-rank decode-graph reserve policy, shared by `cuteafd plan`,
/// live startup admission, and the graph-reserve envelope coverage tests.
pub fn graph_policy(
    world: usize,
    rank: usize,
    num_layers: usize,
    rtx_bytes: u64,
    decode_graphs: bool,
    decode_graph_buckets: BucketsMode,
) -> Result<graph_reserve::Resolved> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    ensure!(
        decode_graph_buckets != BucketsMode::On,
        "Glimmer uses a single masked row width and has no bucketed graph twins"
    );
    if world == 1 {
        // SM120 BF16 D64 census (2026-12-21, #1073): one 888-node
        // whole graph, zero visible driver growth through 46 replays.
        // The shared tail covers the bank's one-chunk bootstrap.
        Ok(graph_reserve::current(
            rank,
            false,
            0,
            graph_reserve::GRAPH_CHUNK,
        )?)
    } else if world == 2 {
        // Provisional TP2 envelope until segmented captures are measured.
        let count = 2 * num_layers as u64 + 1;
        let arch = placement::ArchContext::coordinator(rtx_bytes, None);
        Ok(graph_reserve::current_envelope_bytes(
            rank,
            count * arch.graph_executable_bytes,
        )?)
    } else {
        Ok(graph_reserve::current_envelope(
            graph_reserve::GraphFamily::MuseGlimmer,
            world,
            rank,
        )?)
    }
}

/// Resolve Muse-Glimmer's dense FITQ2-K6 prefill policy from `EXL3_PREFILL`.
/// On FITQ2-K6 checkpoints, `auto` (and explicit `int8` / `core:int8`) resolves to
/// `Policy::Int8` (fused H128+INT8 prefill while decode and verify remain exact A16);
/// explicit `exact` (or `core:exact`) stays on exact A16. BF16 checkpoints stay on
/// `Policy::Exact` under `auto` and `exact` and refuse `int8` / `core:int8`.
/// Launches with `DECODE_ROWS > 128` stay on `Policy::Exact` under `auto` and refuse
/// explicit `int8` / `core:int8` via [`fitq_prefill::Request::for_decode_rows`].
pub fn fitq_prefill_policy(
    source: &Checkpoint,
    request: fitq_prefill::Request,
    decode_rows: u32,
) -> Result<fitq_prefill::Policy> {
    let codebook = fitq_prefill::declared_codebook(&source.config);
    request.check_checkpoint(&source.snapshot, ID, codebook)?;
    let request = request.for_decode_rows(decode_rows)?;
    let is_fitq = source.view.as_ref().is_some_and(|v| v.fitq2().is_some());
    if !is_fitq {
        ensure!(
            request.core() != fitq_prefill::Request::Int8,
            "EXL3_PREFILL={request} requires a Muse-Glimmer FITQ2-K6 checkpoint; \
             leave EXL3_PREFILL at auto or set it to exact"
        );
        return Ok(fitq_prefill::Policy::Exact);
    }
    Ok(request.fitq_core())
}

/// Exact FITQ2-K6 dense projection scratch layout for one rank under `policy`.
/// When `manifest` is supplied, validates `fitq_srow_bytes == 4`, all required exact
/// `fitq_q4k6` programs (including `k_order == "fitq2"`), and (under `Policy::Int8`) all
/// required `a8_program` entries.
///
/// Under `Policy::Int8`, prefill runs fused A8 (`a8` + `accumulator` at `capacity`) while
/// decode/verify/prewarm stay on the exact A16 chain (`rotated` + `partial` at `decode_width`).
pub fn dense_scratch_layout(
    dense: &[DenseProjectionStaging],
    decode_width: usize,
    capacity: usize,
    policy: fitq_prefill::Policy,
    manifest: Option<&serde_json::Value>,
) -> Result<Option<ProjectionScratchLayout>> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    if dense.is_empty() {
        return Ok(None);
    }
    ensure!(
        (1..=capacity).contains(&decode_width) && capacity <= 4096,
        "invalid Muse-Glimmer FITQ scratch row geometry (decode_width={decode_width}, capacity={capacity})"
    );
    if let Some(manifest) = manifest {
        cuteafd_ffi::dense_trellis::validate_fitq_srow(manifest, 4)?;
    }
    let mut geometries = std::collections::BTreeSet::new();
    for d in dense {
        let [n, k] = d.local_shape;
        let side = if d.side == TrellisSide::Input { 2 } else { 1 };
        geometries.insert((k, n, side));
    }
    let mut scratch: Option<ProjectionScratchLayout> = None;
    for (k, n, side) in geometries {
        if let Some(manifest) = manifest {
            let output_dtype = if side == 2 {
                cuteafd_ffi::dense_trellis::TrellisDType::F32
            } else {
                cuteafd_ffi::dense_trellis::TrellisDType::Bf16
            };
            cuteafd_ffi::dense_trellis::validate_package_geometry_bits(
                manifest,
                k,
                n,
                side,
                6,
                "fitq_q4k6",
                capacity,
                output_dtype,
            )
            .with_context(|| {
                format!(
                    "Muse-Glimmer FITQ2-K6: no installed dense trellis program \
                     (fitq_q4k6 K{k} N{n} side {side})"
                )
            })?;
        }
        let layout = if policy.dense() {
            let a8_bytes = if let Some(manifest) = manifest {
                let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(
                    manifest,
                    k,
                    n,
                    side,
                    6,
                    "fitq_q4k6",
                    capacity,
                )?
                .with_context(|| {
                    format!(
                        "int8 prefill: the package has no FITQ A8 prefill program for \
                         Muse-Glimmer (fitq_q4k6 K{k} N{n} side {side}); use placement inputs \
                         exported with the A8 ABI or set EXL3_PREFILL=exact"
                    )
                })?;
                bundle.scratch
            } else {
                cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(
                    FITQ_A8_COMPILED_ROWS.max(capacity),
                    k,
                )?
            };
            ProjectionScratchLayout::for_a8_prefill_exact_decode(
                k,
                n,
                decode_width,
                capacity,
                false,
                "fitq_q4k6",
                6,
                a8_bytes,
            )?
        } else {
            ProjectionScratchLayout::for_exact_core(k, n, capacity, false, "fitq_q4k6", 6)?
        };
        if let Some(s) = &mut scratch {
            s.merge(&layout)?;
        } else {
            scratch = Some(layout);
        }
    }
    Ok(scratch)
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

/// Resolve the logical coordinator rank before measuring its CUDA modules.
/// Both unpinned modes keep Glimmer's existing primary-device default.
pub fn vision_owner(mode: MediaMode, replicas: usize, world: usize) -> Result<Option<usize>> {
    let gpu = match mode {
        MediaMode::Off => return Ok(None),
        MediaMode::Auto | MediaMode::Rtx(None) => 0,
        MediaMode::Rtx(Some(gpu)) => gpu,
        _ => anyhow::bail!("Glimmer needs a local RTX vision tower"),
    };
    ensure!(replicas == 1, "Glimmer uses one vision tower");
    ensure!(
        gpu < world,
        "Glimmer vision RTX rank {gpu} outside TP{world}"
    );
    Ok(Some(gpu))
}

pub fn solve(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    vision: MediaMode,
    budgets: Vec<p::Budget>,
) -> Result<Admission> {
    let sms: Vec<u64> = (0..opts.rtx_bytes.len())
        .map(|rank| u64::from(opts.coordinator_sms(rank)))
        .collect();
    solve_with_sms(source, opts, prefill_rows, vision, budgets, &sms)
}

pub fn solve_with_sms(
    source: &Checkpoint,
    opts: &mut LayoutOptions,
    prefill_rows: u64,
    vision: MediaMode,
    budgets: Vec<p::Budget>,
    sms: &[u64],
) -> Result<Admission> {
    let cfg = Config::parse(&source.config)?;
    weights::validate(source, &cfg)?;
    let world = opts.rtx_bytes.len();
    ensure!(
        matches!(world, 1 | 2) && budgets.len() == world + 1 && (world == 1 || opts.head_split),
        "Glimmer requires TP1 or balanced head-split TP2 and a host budget"
    );
    ensure!(
        sms.len() == world,
        "Glimmer SM count list ({}) must match coordinator world ({world})",
        sms.len()
    );
    ensure!(
        opts.decode_lanes == 1 && !opts.host_embedding,
        "Glimmer needs one local lane and a device embedding"
    );
    ensure!(
        opts.drafter_bytes == 0,
        "Glimmer drafter admission derives exact physical owners from the drafter snapshot, not --drafter-gib"
    );
    ensure!(
        !opts.tp2_dflash || (world == 2 && opts.glimmer_drafter_snapshot.is_some()),
        "Glimmer TP2 DFlash requires 2x RTX TP2 and a DFlash-2 drafter snapshot"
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
    ensure!(
        (1..=4096).contains(&prefill_rows),
        "invalid Glimmer prefill span"
    );
    let rows = u64::from(opts.decode_rows);
    let capacity = rows.max(prefill_rows);
    ensure!(
        slots <= rows,
        "Glimmer needs at least one decode row per active sequence"
    );
    let fitq_prefill = fitq_prefill_policy(source, opts.fitq_prefill, opts.decode_rows)?;
    let needs_manifest = source.view.as_ref().is_some_and(|v| v.fitq2().is_some())
        || opts.glimmer_drafter_snapshot.is_some();
    let manifest_json = if needs_manifest {
        opts.workspace_manifest
            .as_deref()
            .map(|path| -> Result<serde_json::Value> {
                let bytes = std::fs::read(path).with_context(|| {
                    format!("read Glimmer workspace manifest {}", path.display())
                })?;
                serde_json::from_slice(&bytes).with_context(|| {
                    format!("parse Glimmer workspace manifest {}", path.display())
                })
            })
            .transpose()?
    } else {
        None
    };
    let drafter = match opts.glimmer_drafter_snapshot.as_deref() {
        Some(snapshot) => {
            let draft_kv = opts.windowed_draft_format();
            cuteafd_core::require_p3c_kv_serving(ID, &Default::default(), Some(draft_kv.label()))?;
            let draft_sequences = opts
                .draft_sequences
                .map_or(drafter::DEFAULT_DRAFT_SEQUENCES, |n| n as usize)
                .min(slots as usize)
                .max(1);
            let admitted = GlimmerDrafter::inspect(
                &cfg,
                snapshot,
                slots as usize,
                draft_sequences,
                sms,
                draft_kv,
                opts.tp2_dflash,
            )?;
            if let Some(manifest) = manifest_json.as_ref() {
                admitted.validate_manifest(manifest)?;
            }
            Some(admitted)
        }
        None => None,
    };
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
    let owner = vision_owner(vision, opts.vision_replicas, world)?;
    let media_cache_bytes = if owner.is_some() {
        opts.media_cache_bytes
            .unwrap_or((8u64 << 30).min(budgets[world].physical_bytes / 20))
    } else {
        0
    };
    if media_cache_bytes > 0 {
        allocations.push(p::Allocation::buffer(
            "glimmer.host.media",
            p::Location::HOST,
            media_cache_bytes,
            p::Lifetime {
                first: p::Phase::Warmup,
                last: p::Phase::Growth,
            },
            Category::Embedding,
            "media/embedding-cache",
        ));
    }
    let mut components = Vec::new();
    let mut graph_policies = Vec::with_capacity(world);
    let mut dense_scratch = Vec::with_capacity(world);
    let mut allowances = Vec::new();
    let mut mount = MountLoad::default();
    let mut transient = 0;
    let life = p::Lifetime::RESIDENT;
    for rank in 0..world {
        let gpu = p::Location::coordinator(rank as u8);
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
        if let Some(index) = owner.filter(|_| rank == 0) {
            let tower = weights.vision.as_ref().context("missing Glimmer tower")?;
            // The checkpoint lists the independent, unsharded tower once.
            // Its physical owner is independent of the text shard carrying that metadata.
            let location = p::Location::coordinator(index as u8);
            encoder = EncoderPlacement {
                kind: EncoderKind::Rtx { gpu: index },
                weights: tower.bytes() as u64,
                scratch: muse_vision::scratch_bytes_for(&source.config, muse_vision::MAX_TOKENS)
                    .map_err(anyhow::Error::msg)?,
                replicas: vec![],
                reason: "Bundled vision on the local coordinator".into(),
                shortfall: 0,
            };
            components.extend(p::weight_arena_components(
                tower,
                location,
                life,
                maximum,
                MemoryKind::Weights,
            )?);
            allocations.push(p::Allocation::buffer(
                format!("glimmer.r{index}.vision"),
                location,
                encoder.scratch,
                life,
                Category::Workspace,
                "vision scratch",
            ));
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
        // Only the append ring and vocabulary head stay decode-sized.
        let h = cfg.hidden_size as u64;
        let ffn = 2 * cfg.intermediate_size;
        let qkv = (3 * cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim;
        add(
            "lane",
            2 * capacity * (3 * h + (ffn.max(qkv) / world) as u64),
            Category::Workspace,
            "target lane",
        );
        add(
            "metadata",
            24 * capacity,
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
                (2 * rows * cfg.vocab_size as u64).max(4 * capacity * h),
                Category::Workspace,
                "rank vocabulary and TP2 sum",
            );
            add(
                "reduce",
                2 * h * capacity,
                Category::Workspace,
                "TP2 reduction",
            );
        }
        let scratch = dense_scratch_layout(
            &weights.dense,
            rows as usize,
            capacity as usize,
            fitq_prefill,
            manifest_json.as_ref(),
        )?;
        if let Some(layout) = &scratch {
            for (name, bytes) in layout.storage()?.owners {
                add(
                    &format!("trellis.{name}"),
                    bytes as u64,
                    Category::Workspace,
                    "FITQ projection",
                );
            }
        }
        dense_scratch.push(scratch);
        // Rank::new reserves a pinned upload per stable destination before
        // serving. Media shares the dead normalization plane on the GPU.
        for (name, bytes) in [
            ("metadata", 24 * capacity),
            ("pages", 4 * slots * context.maximum.div_ceil(PAGE_ROWS)),
            ("media", 2 * capacity * h),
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
        let policy = graph_policy(
            world,
            rank,
            cfg.num_hidden_layers,
            opts.rtx_bytes[rank],
            opts.decode_graphs,
            opts.decode_graph_buckets,
        )?;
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
    if let Some(drafter) = &drafter {
        let draft_life = p::Lifetime {
            first: p::Phase::DraftLoad,
            last: p::Phase::Growth,
        };
        for rank in 0..drafter.draft_ranks() {
            let gpu = p::Location::coordinator(rank as u8);
            let arena = drafter.arena(rank, rank as u8)?;
            components.extend(p::weight_arena_components(
                &arena,
                gpu,
                draft_life,
                maximum,
                MemoryKind::DrafterWeights,
            )?);
            let layout = &drafter.ranks[rank];
            let prefix = format!("glimmer.drafter.r{rank}");
            let weight_ids: std::collections::BTreeSet<String> = layout
                .weight_owners()
                .map(|owner| format!("{prefix}.{}", owner.id))
                .collect();
            for owner in layout
                .allocations(&prefix, gpu)
                .into_iter()
                .filter(|owner| !weight_ids.contains(&owner.id))
            {
                allocations.push(owner);
            }
        }
        if let Some(peer) = &drafter.peer_exchange {
            for rank in 0..2 {
                let gpu = p::Location::coordinator(rank as u8);
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.drafter.r{rank}.peer.recv.0"),
                    gpu,
                    peer.receive_bytes as u64,
                    draft_life,
                    Category::Transport,
                    "Glimmer TP2 draft peer exchange",
                ));
                allocations.push(p::Allocation::buffer(
                    format!("glimmer.drafter.r{rank}.peer.control"),
                    gpu,
                    peer.control_bytes as u64,
                    draft_life,
                    Category::Transport,
                    "Glimmer TP2 draft peer exchange",
                ));
                if peer.progress_bytes > 0 {
                    allocations.push(p::Allocation::buffer(
                        format!("glimmer.drafter.r{rank}.peer.progress"),
                        gpu,
                        peer.progress_bytes as u64,
                        draft_life,
                        Category::Transport,
                        "Glimmer TP2 draft peer exchange",
                    ));
                }
            }
        }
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
        fitq_prefill,
        dense_scratch,
        drafter,
        kv,
        slots,
        marks,
        host_prefix,
        media_cache_bytes,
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
    // Offline BF16 TP1 forecast from SM120 stage 1 (#1073), excluding
    // context and allocation tails. Live PreWeight samples all selected
    // programs together, including the full/windowed tower on the selected rank.
    let owner = vision_owner(report.vision, opts.vision_replicas, opts.rtx_bytes.len())?;
    let modules = |rank| {
        if owner == Some(rank) {
            88_080_384
        } else {
            85_983_232
        }
    };
    let context = cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES;
    for (rank, &capacity) in opts.rtx_bytes.iter().enumerate() {
        budgets.push(p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: capacity,
            logical_bytes: capacity,
            headroom: placement::reserve::gpu(ID),
            baseline: p::Baseline::Forecast {
                occupied: context + modules(rank),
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
            modules(rank),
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
    let mut notes = vec![
        extent,
        "Offline SM120 module and graph forecasts require reconciliation against startup measurements.".into(),
    ];
    if let Some(drafter) = &admitted.drafter {
        notes.push(format!(
            "Glimmer DFlash-2 drafter: {:?}, TP{}, block {}, {} draft sequences, {} KV ring.",
            drafter.representation,
            drafter.draft_ranks(),
            drafter.block,
            drafter.sequences,
            drafter.kv_cache.label(),
        ));
    }
    Ok(MemoryLayout {
        devices,
        pool_tokens: plan.pool_tokens,
        waste: vec![],
        notes,
    })
}
