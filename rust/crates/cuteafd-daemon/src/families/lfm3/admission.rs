//! RTX-only serving admission from the same weight, KV, and workspace layouts as the executor.
use super::{
    engine::Capacity,
    storage::CacheLayout,
    workspace::{Workspace, ORDERED_UPLOADS},
};
use crate::shared::{
    prefix::{budget::HostMemory, PrefixArgs},
    token_io::SelectPlacement,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, ReuseRule};
use cuteafd_loader::{
    families::lfm3::{cache::KvFormats, Config, ModelWeights},
    placement::{self, planner as p, FfnMode, LayerMode},
    plan::Checkpoint,
    serving_capacity::{peer_wait_diagnostics, PeerStorageLayout},
    shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES},
};

pub struct Settings<'p> {
    pub formats: KvFormats,
    pub context: p::Context,
    pub pool: Option<u64>,
    pub slots: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub prefix: &'p PrefixArgs,
    pub selector: SelectPlacement,
    pub graphs: &'p [placement::graph_reserve::Resolved],
}

pub struct Admitted {
    pub capacity: Capacity,
    pub served_context: usize,
    pub host: Option<cuteafd_hostcache::config::Config>,
    pub plan: p::ResolvedPlan,
}

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

/// Each rank sample follows loading its selected native modules and precedes the
/// first model allocation. Offline callers supply independent, fixed witnesses.
pub fn solve(
    checkpoint: &Checkpoint,
    s: Settings<'_>,
    samples: &[(u64, u64)], // free, physical total in logical rank order
    logical: Option<u64>,
    host: HostMemory,
    scratch: usize,
) -> Result<Admitted> {
    let world = samples.len();
    ensure!(
        s.graphs.len() == world,
        "LFM3 graph policies must cover every rank"
    );
    let cfg = Config::parse(checkpoint)?;
    let weights = ModelWeights::open(&cfg, checkpoint)?;
    let context = usize::try_from(s.context.maximum)?;
    ensure!(
        matches!(world, 1 | 2)
            && context <= cfg.max_position_embeddings
            && s.slots > 0
            && s.head_rows >= s.slots
            && s.head_rows <= s.rows,
        "invalid LFM3 serving extent"
    );
    let layout = CacheLayout::new(&cfg, s.formats, world, s.rows, 1, s.slots)?;
    let mark_bytes = layout.mark_bytes * world;
    let mark_slots = s.prefix.mark_rule(s.slots).slots(mark_bytes);
    let family = FamilyLayout {
        page_rows: 64,
        pages: context.div_ceil(64),
        page_bytes: layout.page_bytes * world,
        mark_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: Default::default(),
    };
    let host_prefix = s
        .prefix
        .resolve_host_config_with(family, context, s.slots, || Ok(host))?;
    let mut budgets = Vec::new();
    let mut pf = placement::PoolFacts::new(s.context, s.pool.filter(|&n| n > 0), 64);
    pf.encoding_limit = Some(u32::MAX as u64);
    for (rank, &(free, total)) in samples.iter().enumerate() {
        let budget = p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: total,
            logical_bytes: logical.unwrap_or(total).min(total),
            headroom: placement::reserve::gpu("lfm3"),
            baseline: p::Baseline::Sampled {
                free,
                phase: p::Phase::Load,
                source: "CUDA after selected LFM3 modules, before arenas".into(),
            },
        };
        pf.memory.push(placement::PoolMemory {
            available_bytes: budget.available()?,
            bytes_per_unit: layout.page_bytes as u64,
        });
        budgets.push(budget);
    }
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: host.total,
        logical_bytes: host.total,
        headroom: s.prefix.host_cache_headroom_bytes.max(host.total / 10),
        baseline: p::Baseline::Sampled {
            free: host.available,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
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
        resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()),
        spark_reply_formats: Default::default(),
    };
    // All physical arenas exist by the time the final rank's target is mounted.
    let life = p::Lifetime::RESIDENT;
    let select = p::serving::SelectorOwners {
        location: p::Location::coordinator(0),
        capacity: s.head_rows,
        vocab: cfg.vocab_size,
        device_sampling: s.selector == SelectPlacement::Device,
    };
    let mut allocs = select.allocations("selector", p::serving::ServingOwners::LIFETIME)?;
    if let Some(h) = &host_prefix {
        allocs.extend(
            p::serving::HostPrefixOwners {
                quota_bytes: h.bytes,
                chunk_bytes: h.chunk_bytes,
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
        let work = Workspace::layout(
            "lfm3.workspace",
            world,
            s.rows,
            context,
            s.head_rows,
            s.formats,
            scratch,
        )?;
        add(
            &mut allocs,
            "workspace",
            gpu,
            work.bytes(),
            Category::Workspace,
            "target workspace",
        );
        for name in ORDERED_UPLOADS {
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
            layout.page_bytes,
            Category::Kv,
            "paged KV",
        );
        add(
            &mut allocs,
            "active",
            gpu,
            layout.active,
            Category::Kv,
            "convolution and SWA",
        );
        add(
            &mut allocs,
            "marks",
            gpu,
            layout
                .mark_bytes
                .checked_mul(mark_slots)
                .context("mark extent overflow")?,
            Category::Prefix,
            "device prefix marks",
        );
        if world == 2 {
            let peer = PeerStorageLayout::new(1, s.rows * 4096, peer_wait_diagnostics())?;
            for (name, bytes) in [
                ("recv", peer.receive_bytes),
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
                    s.head_rows * cfg.vocab_size * 2,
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
        LayerMode::Whole {
            gpu: 0,
            ffn: FfnMode::Owner,
        }
    };
    contract.variables = vec![
        p::Variable::AttentionProfiles {
            layers: (0..cfg.layer_types.len()).collect(),
            values: vec![vec![mode; cfg.layer_types.len()]],
        },
        p::Variable::Prefill(vec![prefill]),
        p::Variable::Lanes(vec![1]),
    ];
    let unit = layout.page_bytes as u64;
    let first_large = p::first_independent_pages(unit, 0)?;
    let mut pieces = vec![];
    if first_large > 1 {
        pieces.push(p::BytePiece {
            first: 1,
            last: (first_large - 1).min(maximum),
            bytes_at_first: unit,
            bytes_per_page: unit,
            granularity: 1,
            backings: 1,
        });
    }
    if first_large <= maximum {
        pieces.push(p::BytePiece {
            first: first_large,
            last: maximum,
            bytes_at_first: first_large * unit,
            bytes_per_page: unit,
            granularity: p::SM120_ALLOCATION_GRANULARITY_BYTES,
            backings: 1,
        });
    }
    for rank in 0..world {
        contract.set_byte_extent(&format!("lfm3.r{rank}.full"), p::ByteCurve(pieces.clone()))?;
    }
    p::fixed_request_tails(
        &mut contract.components,
        maximum,
        &["weight arena", "paged KV"],
    )?;
    let plan = p::solve_prepared(req, budgets, &Prepared(contract), &pool)?;
    let pages = usize::try_from(plan.pool_tokens / 64)?;
    let served_context = usize::try_from(plan.served_context())?;
    let host = host_prefix
        .map(|c| s.prefix.host_config_for(family, served_context, c.bytes))
        .transpose()?;
    Ok(Admitted {
        capacity: Capacity {
            pages,
            sequences: s.slots,
            marks: mark_slots,
            rows: s.rows,
            head_rows: s.head_rows,
            context,
        },
        served_context,
        host,
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        prefix: PrefixArgs,
    }

    #[test]
    #[ignore = "requires the pinned physical LFM3 headers and CPU AOT program manifest"]
    fn pinned_pool_has_one_owner_per_rank_and_refuses_underfunded_peer() -> Result<()> {
        let snapshot = std::env::var_os("LFM3_TEST_SNAPSHOT").context("LFM3_TEST_SNAPSHOT")?;
        let c = Checkpoint::open(std::path::Path::new(&snapshot))?;
        let path = std::env::var_os("LFM3_TEST_PROGRAMS").context("LFM3_TEST_PROGRAMS")?;
        let native = super::super::programs::manifest(std::path::Path::new(&path))?;
        let mut prefix = Cli::try_parse_from([
            "lfm3",
            "--host-cache-bytes",
            "0",
            "--prefix-cache-entries",
            "4",
        ])?
        .prefix;
        prefix.resolve_entries(4);
        let host = HostMemory {
            total: 128 << 30,
            available: 96 << 30,
        };
        for world in [1, 2] {
            let prefix_name = format!("lfm3_tp{world}_");
            let scratch = native["programs"]
                .as_array()
                .context("missing programs")?
                .iter()
                .filter(|e| {
                    e["name"]
                        .as_str()
                        .is_some_and(|s| s.starts_with(&prefix_name))
                })
                .filter_map(|e| e["scratch_bytes_at_capacity"]["scratch"].as_u64())
                .max()
                .context("missing native scratch")? as usize;
            let policy = (0..world)
                .map(placement::graph_reserve::disabled)
                .collect::<Vec<_>>();
            let settings = || Settings {
                formats: KvFormats::default(),
                context: p::Context::pinned(8192),
                pool: Some(32768),
                slots: 4,
                rows: 256,
                head_rows: 64,
                prefix: &prefix,
                selector: SelectPlacement::Device,
                graphs: &policy,
            };
            let mut gpu = vec![(30 << 30, 32 << 30); world];
            let a = solve(&c, settings(), &gpu, None, host, scratch)?;
            assert_eq!(
                (a.capacity.pages, a.capacity.sequences, a.served_context),
                (512, 4, 8192)
            );
            assert!(a.host.is_none());
            let tile = a
                .plan
                .facts
                .deferred
                .iter()
                .find(|v| v.id == "lfm3.scoring-host")
                .expect("deferred host logits tile");
            assert_eq!(
                (tile.bytes, tile.location, tile.category),
                (64 * 128000 * 4, p::Location::HOST, Category::Workspace)
            );
            assert!(a.plan.facts.reservations.is_empty());
            for rank in 0..world {
                let loc = p::Location::coordinator(rank as u8);
                let named = |id: &str| {
                    a.plan
                        .facts
                        .allocations
                        .iter()
                        .filter(|o| o.id == id && o.location == loc)
                        .count()
                };
                for id in [
                    format!("lfm3/target/rtx{rank}"),
                    format!("lfm3.r{rank}.full"),
                    format!("lfm3.r{rank}.active"),
                    format!("lfm3.r{rank}.marks"),
                ] {
                    assert_eq!(named(&id), 1, "{id}");
                }
            }
            gpu[world - 1].0 = 256 << 20;
            assert!(solve(&c, settings(), &gpu, None, host, scratch).is_err());
        }
        Ok(())
    }
}
