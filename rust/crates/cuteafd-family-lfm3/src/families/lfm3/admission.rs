//! RTX-only serving admission from the same weight, KV, and workspace layouts as the executor.
use super::{engine::Capacity, storage::CacheLayout};
use crate::shared::{
    prefix::{budget::HostMemory, PrefixArgs},
    token_io::SelectPlacement,
};
use anyhow::{ensure, Result};
#[cfg(test)]
use cuteafd_core::memory_layout::Category;
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, ReuseRule};
use cuteafd_loader_lfm3::{families::lfm3::cache::KvFormats, families::lfm3::Config, placement::families::lfm3 as shared};
use cuteafd_loader_placement::{placement, placement::planner as p, plan::Checkpoint, serving_capacity::peer_wait_diagnostics};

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
    /// The DFlash2 drafter on the one card, or none: the target alone.
    pub drafter: Option<&'p cuteafd_loader_lfm3::families::lfm3::draft::Drafter>,
}

pub struct Admitted {
    pub capacity: Capacity,
    pub served_context: usize,
    pub host: Option<cuteafd_hostcache::config::Config>,
    pub planned_kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    pub plan: p::ResolvedPlan,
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
    let context = usize::try_from(s.context.maximum)?;
    ensure!(
        matches!(world, 1 | 2)
            && context <= cfg.max_position_embeddings
            && s.slots > 0,
        "invalid LFM3 serving extent"
    );
    shared::validate_rows(s.slots, s.head_rows, s.rows)?;
    let layout = CacheLayout::new(&cfg, s.formats, world, s.rows, 1, s.slots)?;
    let mark_rings = s.drafter.map_or(0, |drafter| drafter.mark_rings);
    let mark_bytes = layout.mark_bytes * world + mark_rings;
    let family = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(layout.bms.is_some(), true),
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
    let kv_tier_mode = s.prefix.kv_tier.into_mode();
    if kv_tier_mode.is_enabled() {
        ensure!(
            !kv_tier_mode.uses_spark(),
            "LFM3 KV_TIER={} is not supported (LFM3 is RTX-only with 0 Spark peers; use KV_TIER=host-ddr5 or KV_TIER=off; #1521)",
            kv_tier_mode.label()
        );
        ensure!(
            s.prefix.prefix_cache_entries > 0,
            "LFM3 KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
            kv_tier_mode.label()
        );
        ensure!(
            host_prefix.is_some(),
            "LFM3 KV_TIER={} requires positive HOST_CACHE_BYTES for Host DDR5 KV pages and vaulted positional marks (#1521)",
            kv_tier_mode.label()
        );
    }
    let mark_slots = s.prefix.mark_rule_with_host(s.slots, host_prefix.is_some()).slots(mark_bytes);
    if kv_tier_mode.is_enabled() {
        ensure!(
            mark_slots > 0,
            "LFM3 KV_TIER={} requires at least 1 device mark slot (got 0; #1521)",
            kv_tier_mode.label()
        );
    }
    let kv_tier_plan_mode = s.prefix.kv_tier.into_plan_mode();
    let planned_kv_tier_host = if kv_tier_plan_mode.is_enabled() {
        let host_geom = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: 64,
            page_bytes: u64::try_from(family.page_bytes)?,
            mark_bytes: u64::try_from(family.mark_bytes)?,
            draft_bytes: 0,
            draft_page_bytes: 0,
        };
        let raw_quota = host_prefix.as_ref().map_or(0, |c| c.bytes);
        let explicit_host_budget = matches!(
            s.prefix.host_cache_bytes,
            crate::shared::prefix::HostBudget::Bytes(_)
        );
        let entries = s
            .prefix
            .mark_rule_with_host(s.slots, host_prefix.is_some())
            .entries as u64;
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                kv_tier_plan_mode,
                raw_quota,
                explicit_host_budget,
                0,
                host_geom,
                entries,
                Some(s.prefix.prefix_cache_min_tokens as u64),
            )?,
        )
    } else {
        None
    };
    let mut budgets = Vec::new();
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
        budgets.push(budget);
    }
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: host.total,
        logical_bytes: host.total,
        headroom: cuteafd_loader_placement::placement::reserve::host(host.total, s.prefix.host_cache_headroom_bytes),
        baseline: p::Baseline::Sampled {
            free: host.available,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    let plan = shared::solve(
        checkpoint,
        shared::Settings {
            context: s.context,
            formats: s.formats,
            pool: s.pool,
            target: None,
            slots: s.slots,
            rows: s.rows,
            head_rows: s.head_rows,
            mark_slots,
            device_sampling: s.selector == SelectPlacement::Device,
            peer_diagnostics: peer_wait_diagnostics(),
            weight_limit: crate::shared::memory::budget::resident_weight_limit(),
            host_prefix: host_prefix.as_ref().map(|c| (c.bytes, c.chunk_bytes)),
            kv_tier_host: planned_kv_tier_host,
            graphs: s.graphs,
            drafter: s.drafter,
        },
        budgets,
        scratch,
    )?;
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
            mark_rings,
            rows: s.rows,
            head_rows: s.head_rows,
            context,
        },
        served_context,
        host,
        planned_kv_tier_host,
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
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
                drafter: None,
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

#[cfg(test)]
mod parity {
    use super::*;
    use anyhow::Context;
    use clap::Parser;
    use cuteafd_loader::plan::testing::BudgetedPlanInput;
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::ExpertPlacement, plan::PlanOptions};
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        prefix: PrefixArgs,
    }

    #[test]
    #[ignore = "requires the pinned actual LFM3 checkpoint and private SM120 program manifest"]
    fn offline_layout_and_startup_resolve_identical_phase_owners() -> Result<()> {
        let snapshot = std::path::PathBuf::from(
            std::env::var_os("LFM3_TEST_SNAPSHOT").context("LFM3_TEST_SNAPSHOT")?,
        );
        let path = std::path::PathBuf::from(
            std::env::var_os("LFM3_TEST_PROGRAMS").context("LFM3_TEST_PROGRAMS")?,
        );
        let input = BudgetedPlanInput::open(&snapshot)?;
        let programs = super::super::programs::manifest(&path)?;
        for (world, full, swa, host_cache, heads) in [
            (1, "bf16", "fp8", 0u64, 4),
            (1, "bf16", "fp8", 0, 64),
            (2, "i8:i4", "i8", 1u64 << 30, 33),
            (2, "i8:i4", "i8", 1u64 << 30, 64),
        ] {
            let formats = KvFormats::resolve(Some(full.parse()?), Some(swa.parse()?))?;
            let super::super::programs::Inventory {
                rows,
                scratch_bytes: scratch,
                ..
            } = super::super::programs::inventory(&programs, world, formats)?;
            let host = HostMemory {
                total: 128 << 30,
                available: 96 << 30,
            };
            let opts = PlanOptions {
                placement: ExpertPlacement::Local,
                lfm3_kv: formats,
                decode_rows: Some(heads as u32),
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![32 << 30; world],
                    host_memory: Some((host.total, host.available)),
                    host_cache_bytes: Some(host_cache),
                    concurrency: 4,
                    mimo_prefix_entries: 4,
                    pool_tokens: Some(32768),
                    context_tokens: 8192,
                    workspace_manifest: Some(path.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let report = input.plan(&opts)?;
            let layout = report
                .memory_layout
                .as_ref()
                .context("LFM3 offline layout missing")?;
            ensure!(
                layout.devices.len() == world,
                "offline geometry rejected: {:?}",
                report.hints
            );
            let predicted = report
                .phase_ledger
                .as_ref()
                .context("LFM3 missing planned phase ledger")?;
            let gpu = predicted.budgets[..world]
                .iter()
                .map(|budget| match &budget.baseline {
                    p::Baseline::Forecast { occupied, .. } => {
                        Ok((budget.physical_bytes - occupied, budget.physical_bytes))
                    }
                    _ => anyhow::bail!("offline LFM3 device baseline was sampled"),
                })
                .collect::<Result<Vec<_>>>()?;
            let mut prefix = Cli::try_parse_from([
                "lfm3",
                "--prefix-cache-entries",
                "4",
                "--host-cache-bytes",
                &host_cache.to_string(),
            ])?
            .prefix;
            prefix.resolve_entries(4);
            let policy = super::super::graphs::reserve(world, true)?;
            let live = solve(
                input.checkpoint(),
                Settings {
                    context: p::Context::pinned(8192),
                    pool: Some(32768),
                    formats,
                    slots: 4,
                    rows,
                    head_rows: heads,
                    prefix: &prefix,
                    selector: SelectPlacement::Device,
                    graphs: &policy,
                    drafter: None,
                },
                &gpu,
                None,
                host,
                scratch,
            )?;
            // Offline forecasts deduct context and modules from the budget.
            // Startup moves the same occupancy into one resident allowance.
            let mut expected = predicted.phases.clone();
            for (rank, &(free, total)) in gpu.iter().enumerate() {
                let location = p::Location::coordinator(rank as u8);
                assert!(cuteafd_loader_placement::placement::sampled_baseline::charged_once(
                    &live.plan, location, total, free,
                ));
                let budget = &predicted.budgets[rank];
                for phase in expected.iter_mut().filter(|row| row.budget == budget.id) {
                    phase.available += total - free;
                    phase.opaque += total - free;
                }
            }
            assert_eq!(expected, live.plan.phases);
            assert_eq!(predicted.served_context_tokens, live.served_context as u64);
            assert_eq!(layout.pool_tokens, live.plan.pool_tokens);
            assert_eq!(
                report.host_budget_bytes,
                live.host.as_ref().map_or(0, |c| c.bytes)
            );
        }
        Ok(())
    }

    /// `#1623` R2 Finding 2: verifies LFM3 live admission honors CLI `--prefix-cache-min-tokens 8192`
    /// in `planned_kv_tier_host` and admitted `host.prefix.*` pinned bytes/chunks.
    #[test]
    fn lfm3_admission_finalizes_cli_min_tokens_8192_in_host_prefix_owners() -> anyhow::Result<()> {
        use clap::Parser;
        use cuteafd_core::prefix::KvTierPlanMode;
        use cuteafd_loader_lfm3::families::lfm3::{cache::KvFormats, testing};
        use cuteafd_loader_placement::placement::planner as p;
        use crate::shared::prefix::PrefixArgs;

        #[derive(Parser)]
        struct Cli { #[command(flatten)] prefix: PrefixArgs }

        let checkpoint = testing::synthetic_checkpoint();
        let formats = KvFormats::default();
        let (rows, heads) = (64usize, 64usize);
        let scratch = 16usize << 20;
        let policy = super::super::graphs::reserve(1, true)?;
        let gpu = vec![(28u64 << 30, 32u64 << 30)];
        let host = HostMemory { total: 128u64 << 30, available: 96u64 << 30 };

        let run = |min_tokens: &str| -> anyhow::Result<Admitted> {
            let mut prefix = Cli::try_parse_from([
                "lfm3",
                "--kv-tier", "host-ddr5",
                "--host-cache-bytes", "8GiB",
                "--prefix-cache-entries", "64",
                "--prefix-cache-min-tokens", min_tokens,
            ])?
            .prefix;
            prefix.resolve_entries(4);
            solve(
                &checkpoint,
                Settings {
                    context: p::Context::pinned(8192),
                    pool: Some(32768),
                    formats,
                    slots: 4,
                    rows,
                    head_rows: heads,
                    prefix: &prefix,
                    selector: SelectPlacement::Device,
                    graphs: &policy,
                    drafter: None,
                },
                &gpu,
                None,
                host,
                scratch,
            )
        };

        let adm_64 = run("64")?;
        let adm_8192 = run("8192")?;
        let plan_64 = adm_64.planned_kv_tier_host.expect("min_tokens=64 plan");
        let plan_8192 = adm_8192.planned_kv_tier_host.expect("min_tokens=8192 plan");
        assert_eq!(plan_8192.mode, KvTierPlanMode::HostDdr5);
        assert!(
            plan_8192.effective_tokens_per_mark > plan_64.effective_tokens_per_mark,
            "LFM3 min_tokens=8192 must raise effective_tokens_per_mark ({} vs {})",
            plan_8192.effective_tokens_per_mark,
            plan_64.effective_tokens_per_mark
        );
        assert!(
            plan_8192.mark_slots() < plan_64.mark_slots(),
            "LFM3 min_tokens=8192 must shrink mark slots ({} vs {})",
            plan_8192.mark_slots(),
            plan_64.mark_slots()
        );
        let mut chunks_8192: Vec<u64> = adm_8192
            .plan
            .facts
            .allocations
            .iter()
            .filter(|a| {
                a.view.is_none()
                    && a.location == p::Location::PINNED
                    && a.id.starts_with("lfm3.host-prefix.")
            })
            .map(|a| a.bytes)
            .collect();
        chunks_8192.sort_unstable();
        let mut expected_8192 = plan_8192.pinned_chunk_sizes();
        expected_8192.sort_unstable();
        assert_eq!(chunks_8192, expected_8192);
        assert_eq!(chunks_8192.iter().sum::<u64>(), plan_8192.total_pinned_bytes);
        Ok(())
    }
}
