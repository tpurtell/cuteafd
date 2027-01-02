//! LFM3 physical owners for the shared contract planner: one target
//! allocation recipe for offline planning and RTX startup.
use cuteafd_loader_placement::{placement, placement::planner as p, placement::FfnMode, placement::LayerMode, plan::Checkpoint, shared::dense_read::MountLoad, shared::dense_read::ReadBatch, shared::dense_read::STEP_BYTES};
use crate::{families::lfm3::cache::KvFormats, families::lfm3::reduce_receive_sizes, families::lfm3::workspace, families::lfm3::Config, families::lfm3::ModelWeights};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};
const SINGLE_RTX: LayerMode = LayerMode::Whole {
    gpu: 0,
    ffn: FfnMode::Owner,
};

pub use cuteafd_loader_placement::placement::executor_modes::LFM3 as EXECUTOR;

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
    /// Exact planned `#1623` `KV_TIER` host-vault sizing when `KV_TIER != off`.
    pub kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    pub graphs: &'a [placement::graph_reserve::Resolved],
    /// The DFlash2 drafter on the one card, or none: the target alone. Its `mark_rings` are part of every mark.
    pub drafter: Option<&'a crate::families::lfm3::draft::Drafter>,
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
    budgets: Vec<p::Budget>,
    scratch: usize,
) -> Result<p::ResolvedPlan> {
    let bms_decode_rows = s.formats.full.bms_layout().is_some().then_some(s.head_rows);
    solve_inner(checkpoint, s, budgets, scratch, bms_decode_rows)
}

/// Private eager candidate admission, not selectable from the public
/// planner. Charge the same rank-local owner recipe used by the actual
/// candidate cache/runner, with the page curve at the solver's chosen extent.
pub fn solve_bms_candidate(
    checkpoint: &Checkpoint,
    s: Settings<'_>,
    budgets: Vec<p::Budget>,
    scratch: usize,
    decode_rows: usize,
) -> Result<p::ResolvedPlan> {
    ensure!(s.graphs.iter().all(|g| g.bytes == 0),
        "LFM3 BMS candidate supports no graph storage");
    solve_inner(checkpoint, s, budgets, scratch, Some(decode_rows))
}

/// The decode head covers every slot and shares the prefill workspace.
pub fn validate_rows(slots: usize, decode: usize, prefill: usize) -> Result<()> {
    ensure!(decode >= slots, "LFM3 decode rows ({decode}) are fewer than slots ({slots})");
    ensure!(prefill >= decode, "LFM3 prefill rows ({prefill}) are fewer than decode rows ({decode})");
    Ok(())
}

fn solve_inner(
    checkpoint: &Checkpoint,
    s: Settings<'_>,
    mut budgets: Vec<p::Budget>,
    scratch: usize,
    bms_decode_rows: Option<usize>,
) -> Result<p::ResolvedPlan> {
    use crate::{families::lfm3::bms_admission::CandidateAdmission, families::lfm3::bms_admission::RequestShape};
    let world = s.graphs.len();
    let cfg = Config::parse(checkpoint)?;
    let weights = ModelWeights::open(&cfg, checkpoint)?;
    let context = usize::try_from(s.context.maximum)?;
    ensure!(
        matches!(world, 1 | 2)
            && budgets.len() == world + 1
            && context <= cfg.max_position_embeddings
            && s.slots > 0,
        "invalid LFM3 serving extent"
    );
    validate_rows(s.slots, s.head_rows, s.rows)?;
    let candidate = bms_decode_rows.map(|decode_rows| CandidateAdmission::new(
        &cfg, s.formats, world,
        RequestShape {
            slots: s.slots, pages: 1, mark_slots: s.mark_slots, rows: s.rows,
            head_rows: s.head_rows, context, decode_rows, prefill_waves: 1,
        }, scratch,
    )).transpose()?;
    let (page_bytes, mark_bytes, active) = if let Some(c) = &candidate {
        if let Some((quota, chunk)) = s.host_prefix {
            ensure!(chunk == c.host_geometry.chunk_bytes().min(quota),
                "LFM3 BMS host-prefix chunk differs from candidate page and mark geometry");
        }
        (c.ranks[0].full.page_bytes, c.ranks[0].mark_bytes, c.ranks[0].active)
    } else {
        let geometry = cfg.cache_geometry(s.formats, world, s.rows as u64)?;
        let record = &geometry.ranks[0];
        (usize::try_from(record.persistent_unit_bytes)?,
         usize::try_from(record.retained_mark_bytes)? + s.drafter.map_or(0, |drafter| drafter.mark_rings),
         usize::try_from(record.active_state_per_sequence_bytes)?
            .checked_mul(s.slots).context("active state size overflow")?)
    };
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
    if let Some(plan) = s.kv_tier_host {
        allocs.extend(p::serving::kv_tier_host_allocations(
            &plan,
            "lfm3.host-prefix",
            p::serving::ServingOwners::LIFETIME,
        )?);
    } else if let Some((quota, chunk)) = s.host_prefix {
        allocs.extend(
            p::serving::HostPrefixOwners {
                quota_bytes: quota,
                chunk_bytes: chunk,
            }
            .allocations("lfm3.host-prefix", p::serving::ServingOwners::LIFETIME)?,
        );
    }
    let mut components = Vec::new();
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
        components.extend(p::weight_arena_components(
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
        if let Some(c) = &candidate {
            allocs.extend(c.ranks[rank].owners.iter().map(|o| o.after.clone()));
        } else {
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
        }
        if world == 2 {
            components.extend(p::serving::abortable_peer_components(
                &format!("lfm3.r{rank}.peer"),
                "shared peer exchange",
                gpu,
                life,
                &reduce_receive_sizes(s.rows),
                s.peer_diagnostics,
                maximum,
            )?);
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
    if let Some(drafter) = s.drafter {
        use crate::families::lfm3::draft;
        ensure!(world == 1, "{}", draft::ONE_CARD);
        let gpu = p::Location::coordinator(0);
        let charge = cuteafd_loader_plan::placement::gqa_draft::GqaDraftCharge::new("lfm3.draft", draft::ARENA.into(), gpu,
            &drafter.snapshot, &drafter.config, drafter.representation, &drafter.layout, &drafter.weights)?;
        components.extend(charge.components(world, maximum)?);
        let eager = std::env::var("CUDA_MODULE_LOADING").is_ok_and(|mode| mode.eq_ignore_ascii_case("eager"));
        components.extend(draft_blas(maximum, eager));
        // A speculative step records its rows' gated inputs here until the accepted ones are committed.
        allocs.push(p::Allocation::buffer("lfm3.r0.conv-replay", gpu, draft::conv_replay_bytes(&cfg, s.head_rows) as u64,
            life, Category::Workspace, "convolution replay of a speculative step"));
        let table = draft::conv_commit_bytes(s.slots) as u64;
        allocs.push(p::Allocation::buffer("lfm3.r0.conv-commit", gpu, table, life, Category::Workspace,
            "rows a step's sequences keep"));
        allocs.push(p::Allocation::buffer("lfm3.r0.upload.conv-commit", p::Location::PINNED, table, life, Category::Staging,
            "ordered H2D"));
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
    contract.components.extend(components);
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
    // Sub-MiB requests (device sampler planes, selector output, TP2 peer
    // words) share SM120 driver blocks: one rounding per GPU and phase.
    let pooled = p::pooled_small_request_selections(
        &contract.components,
        &contract.variables,
        p::PhaseOrder::TARGET_THEN_DRAFT,
        maximum,
    )?;
    contract.components.extend(pooled);
    // The pool ceiling above already excludes each live pre-weight sample; the
    // solver charges those bytes once, as one named owner per rank.
    placement::sampled_baseline::charge_once(&mut budgets, &mut contract, "LFM3")?;
    let plan = p::solve_prepared(req, budgets, &Prepared(contract), &pool)?;
    Ok(plan)
}

fn draft_blas(maximum: u64, eager: bool) -> Vec<p::Component> {
    use p::serving::{CUBLAS_HANDLE_OWNER, SM120_BLAS_HANDLE_BYTES, SM120_BLAS_INIT_BYTES, SM120_EAGER_BLAS_EXTRA_BYTES};
    // The CuTe target never opens cuBLAS. DFlash2 borrows its tied BF16
    // embedding, but prepares a GEMM handle beside GqaDraftCharge's scratch.
    // SM120 driver 13.2 (#440): creating that handle after the selected
    // modules added exactly 64 MiB in LAZY, including initialization.
    let mut components = Vec::new();
    let mut charge = |bytes, source| {
        components.push(p::Component {
            activation: p::Activation::always(),
            bytes: p::ByteCurve::fixed(bytes, maximum),
            kind: p::ComponentKind::PhysicalAllowance(p::Allowance {
                location: p::Location::coordinator(0),
                bytes,
                lifetime: p::Lifetime { first: p::Phase::DraftLoad, last: p::Phase::Growth },
                source,
                assumed: false,
            }),
        });
    };
    charge(SM120_BLAS_HANDLE_BYTES, format!("{CUBLAS_HANDLE_OWNER}: lfm3/blas/serve"));
    if eager {
        // Eager loading also brings library modules and first-use kernels
        // into the process. Use the shared SM120 initialization forecast.
        charge(SM120_BLAS_INIT_BYTES + SM120_EAGER_BLAS_EXTRA_BYTES,
            "BLAS device initialization (CUDA_MODULE_LOADING=EAGER)".into());
    }
    components
}

#[test]
fn draft_blas_begins_at_draft_load_and_counts_eager_modules_once() {
    use p::serving::{SM120_BLAS_HANDLE_BYTES, SM120_BLAS_INIT_BYTES, SM120_EAGER_BLAS_EXTRA_BYTES};
    let order = p::PhaseOrder::TARGET_THEN_DRAFT;
    for eager in [false, true] {
        let owners = draft_blas(1, eager);
        for &phase in order.phases() {
            let mut bytes = 0;
            for owner in &owners {
                let p::ComponentKind::PhysicalAllowance(a) = &owner.kind else { panic!("unexpected BLAS owner") };
                if a.lifetime.contains(phase, order) {
                    bytes += a.bytes;
                }
            }
            let expected = if order.at_or_before(p::Phase::DraftLoad, phase) {
                SM120_BLAS_HANDLE_BYTES + if eager { SM120_BLAS_INIT_BYTES + SM120_EAGER_BLAS_EXTRA_BYTES } else { 0 }
            } else { 0 };
            assert_eq!(bytes, expected, "{phase}, eager={eager}");
        }
    }
}
