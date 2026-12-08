//! LFM3 physical owners for the shared contract planner: one target
//! allocation recipe for offline planning and RTX startup.
use crate::{
    families::lfm3::{cache::KvFormats, reduce_receive_sizes, workspace, Config, ModelWeights},
    placement::{self, planner as p, FfnMode, LayerMode},
    plan::Checkpoint,
    serving_capacity::PeerStorageLayout,
    shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};
const SINGLE_RTX: LayerMode = LayerMode::Whole {
    gpu: 0,
    ffn: FfnMode::Owner,
};

pub const EXECUTOR: placement::ExecutorModes = placement::ExecutorModes {
    family: "lfm3",
    modes: &[SINGLE_RTX, LayerMode::HeadSplit],
    draft_experts: &[],
    hops: false,
    attention: placement::AttentionPlacement::Heads,
};

pub struct Settings<'a> {
    pub formats: KvFormats,
    pub context: p::Context,
    pub pool: Option<u64>,
    pub target: Option<u64>,
    pub slots: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub mark_slots: usize,
    pub device_sampling: bool,
    pub peer_diagnostics: bool,
    pub weight_limit: placement::ResidentWeights,
    pub host_prefix: Option<(u64, u64)>,
    pub graphs: &'a [placement::graph_reserve::Resolved],
}
struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

/// One rank's paged full-attention KV charge over `1..=maximum` pages: the
/// request, rounded to its own 2 MiB SM120 block once it no longer shares one.
fn full_kv_curve(page_bytes: u64, maximum: u64) -> Result<p::ByteCurve> {
    let first_large = p::first_independent_pages(page_bytes, 0)?;
    let mut pieces = vec![];
    if first_large > 1 {
        pieces.push(p::BytePiece {
            first: 1,
            last: (first_large - 1).min(maximum),
            bytes_at_first: page_bytes,
            bytes_per_page: page_bytes,
            granularity: 1,
            backings: 1,
        });
    }
    if first_large <= maximum {
        pieces.push(p::BytePiece {
            first: first_large,
            last: maximum,
            bytes_at_first: first_large * page_bytes,
            bytes_per_page: page_bytes,
            granularity: p::SM120_ALLOCATION_GRANULARITY_BYTES,
            backings: 1,
        });
    }
    Ok(p::ByteCurve(pieces))
}

/// The paged KV backing a rank allocates for `pages` admitted pages: exactly
/// the bytes admission charges `lfm3.r{rank}.full`, its 2 MiB tail included.
pub fn full_kv_backing(page_bytes: usize, pages: usize) -> Result<usize> {
    let pages = u64::try_from(pages)?;
    let bytes = full_kv_curve(u64::try_from(page_bytes)?, pages)?.at(pages)?;
    Ok(usize::try_from(bytes)?)
}

pub fn solve(
    checkpoint: &Checkpoint,
    s: Settings<'_>,
    mut budgets: Vec<p::Budget>,
    scratch: usize,
) -> Result<p::ResolvedPlan> {
    let world = s.graphs.len();
    let cfg = Config::parse(checkpoint)?;
    let weights = ModelWeights::open(&cfg, checkpoint)?;
    let context = usize::try_from(s.context.maximum)?;
    ensure!(
        matches!(world, 1 | 2)
            && budgets.len() == world + 1
            && context <= cfg.max_position_embeddings
            && s.slots > 0
            && s.head_rows >= s.slots
            && s.rows >= s.head_rows,
        "invalid LFM3 serving extent"
    );
    let geometry = cfg.cache_geometry(s.formats, world, s.rows as u64)?;
    let record = &geometry.ranks[0];
    let page_bytes = usize::try_from(record.persistent_unit_bytes)?;
    let mark_bytes = usize::try_from(record.retained_mark_bytes)?;
    let active = usize::try_from(record.active_state_per_sequence_bytes)?
        .checked_mul(s.slots)
        .context("active state size overflow")?;
    let mut pf = placement::PoolFacts::new(s.context, s.pool.filter(|&n| n > 0), 64);
    pf.encoding_limit = Some(u32::MAX as u64);
    pf.target = s.target;
    for (rank, gpu) in budgets[..world].iter().enumerate() {
        ensure!(
            gpu.locations == [p::Location::coordinator(rank as u8)],
            "LFM3 misplaced rank budget"
        );
        pf.memory.push(placement::PoolMemory {
            available_bytes: gpu.available()?,
            bytes_per_unit: page_bytes as u64,
        });
    }
    let pool = placement::prepare_pool(pf)?;
    let maximum = pool.maximum_tokens() / 64;
    let prefill = p::PrefillShape {
        rows: s.rows as u64,
        waves: 1,
    };
    let req = p::Request {
        context: s.context,
        pool: s
            .pool
            .filter(|&n| n > 0)
            .map_or(p::Pin::Auto, p::Pin::Exact),
        onboard: p::Pin::Auto,
        prefill: p::Pin::Exact(prefill),
        operation: p::Operation::Serving,
        resident_weight_limit: Some(s.weight_limit),
        spark_reply_formats: Default::default(),
    };
    // All physical arenas exist by the time the final rank's target is mounted.
    let life = p::Lifetime::RESIDENT;
    let select = p::serving::SelectorOwners {
        location: p::Location::coordinator(0),
        capacity: s.head_rows,
        vocab: cfg.vocab_size,
        device_sampling: s.device_sampling,
    };
    let mut allocs = select.allocations("selector", p::serving::ServingOwners::LIFETIME)?;
    if let Some((quota, chunk)) = s.host_prefix {
        allocs.extend(
            p::serving::HostPrefixOwners {
                quota_bytes: quota,
                chunk_bytes: chunk,
            }
            .allocations("lfm3.host-prefix", p::serving::ServingOwners::LIFETIME)?,
        );
    }
    let mut arenas = Vec::new();
    let mut mount = MountLoad::default();
    for rank in 0..world {
        let gpu = p::Location::coordinator(rank as u8);
        let native = weights.rank_weights(checkpoint, rank, world)?;
        for span in native.slices.values().flatten() {
            mount.merge(MountLoad::read(ReadBatch::new(
                span.rows.len(),
                span.stride,
                span.columns.len(),
                STEP_BYTES,
            )?));
        }
        arenas.extend(p::weight_arena_components(
            &native.arena,
            gpu,
            life,
            maximum,
            MemoryKind::Weights,
        )?);
        let add = |as_list: &mut Vec<_>, name: &str, where_, bytes: usize, category, group| {
            if bytes > 0 {
                as_list.push(p::Allocation::buffer(
                    format!("lfm3.r{rank}.{name}"),
                    where_,
                    bytes as u64,
                    life,
                    category,
                    group,
                ));
            }
        };
        let work = workspace::workspace_layout(
            rank,
            world,
            s.rows,
            context,
            s.head_rows,
            s.formats,
            scratch,
        )?;
        allocs.push(p::Allocation::buffer(
            work.id(),
            gpu,
            work.bytes() as u64,
            life,
            Category::Workspace,
            "target workspace",
        ));
        for name in workspace::ORDERED_UPLOADS {
            add(
                &mut allocs,
                &format!("upload.{name}"),
                p::Location::PINNED,
                work.view(name).context("missing upload view")?.bytes(),
                Category::Staging,
                "ordered H2D",
            );
        }
        add(
            &mut allocs,
            "full",
            gpu,
            page_bytes,
            Category::Kv,
            "paged KV",
        );
        add(
            &mut allocs,
            "active",
            gpu,
            active,
            Category::Kv,
            "convolution and SWA",
        );
        add(
            &mut allocs,
            "marks",
            gpu,
            mark_bytes
                .checked_mul(s.mark_slots)
                .context("mark extent overflow")?,
            Category::Prefix,
            "device prefix marks",
        );
        if world == 2 {
            // Every alternating receive slot is its own allocation of the widest extent.
            let sizes = reduce_receive_sizes(s.rows);
            let peer = PeerStorageLayout::new(sizes.len(), sizes[0], s.peer_diagnostics)?;
            for (name, bytes) in [
                ("recv", peer.receive_bytes * sizes.len()),
                ("control", peer.control_bytes),
                ("progress", peer.progress_bytes),
                ("abort", 256),
            ] {
                add(
                    &mut allocs,
                    &format!("peer.{name}"),
                    gpu,
                    bytes,
                    Category::Transport,
                    "shared peer exchange",
                );
            }
        }
        if rank == 0 {
            add(
                &mut allocs,
                "f32-logits",
                gpu,
                s.head_rows * cfg.vocab_size * 4,
                Category::Workspace,
                "target vocabulary",
            );
            if world == 2 {
                add(
                    &mut allocs,
                    "gathered-logits",
                    gpu,
                    crate::families::lfm3::gathered_logit_bytes(s.head_rows, cfg.vocab_size)
                        .context("gathered logit extent overflow")?,
                    Category::Workspace,
                    "target vocabulary",
                );
            }
        }
    }
    allocs.extend(mount.allocations("lfm3.mount"));
    // Scoring downloads only one streamed vocabulary tile at a time.
    let scoring = cuteafd_core::memory_layout::host_logits_bytes(
        s.head_rows as u64,
        s.head_rows as u64,
        cfg.vocab_size as u64,
    )
    .context("LFM3 host scoring extent overflow")?;
    // DeviceLogits::download creates an ordinary Vec only when a probe or host
    // selector requests logits. Charge its peak through the served phases.
    let score_host = p::Allocation::buffer(
        "lfm3.scoring-host",
        p::Location::HOST,
        scoring,
        p::serving::ServingOwners::LIFETIME,
        Category::Workspace,
        "streamed host scoring logits",
    );
    let mut contract = p::Contract::fixed(
        64,
        maximum,
        world,
        p::Facts {
            phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
            allocations: allocs,
            resident_weights: vec![],
            deferred: vec![score_host],
            sequential: vec![],
            reservations: vec![],
            allowances: s
                .graphs
                .iter()
                .enumerate()
                .filter(|(_, v)| v.bytes > 0)
                .map(|(i, v)| p::Allowance {
                    location: p::Location::coordinator(i as u8),
                    bytes: v.bytes,
                    lifetime: p::Lifetime {
                        first: p::Phase::Warmup,
                        last: p::Phase::Growth,
                    },
                    source: placement::graph_reserve::source(&format!("lfm3.graphs.{i}")),
                    assumed: false,
                })
                .collect(),
            driver_page_tables: vec![],
            allocation_granularity: vec![],
        },
    );
    contract.components.extend(arenas);
    let mode = if world == 2 {
        LayerMode::HeadSplit
    } else {
        SINGLE_RTX
    };
    contract.variables = vec![
        p::Variable::AttentionProfiles {
            layers: (0..cfg.layer_types.len()).collect(),
            values: vec![vec![mode; cfg.layer_types.len()]],
        },
        p::Variable::Prefill(vec![prefill]),
        p::Variable::Lanes(vec![1]),
    ];
    let curve = full_kv_curve(page_bytes as u64, maximum)?;
    for rank in 0..world {
        contract.set_byte_extent(&format!("lfm3.r{rank}.full"), curve.clone())?;
    }
    p::fixed_request_tails(
        &mut contract.components,
        maximum,
        &["weight arena", "paged KV"],
    )?;
    // The pool ceiling above already excludes each live pre-weight sample; the
    // solver charges those bytes once, as one named owner per rank.
    placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "LFM3")?;
    let plan = p::solve_prepared(req, budgets, &Prepared(contract), &pool)?;
    Ok(plan)
}
