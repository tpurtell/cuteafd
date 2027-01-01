//! The memory of expert paging on two RTX beside a large KV pool (#1756): the pool is what was asked for, and the experts get the
//! rest of both cards. `expert_paging_tp2_tests` checks that the parts of a start take what is charged for them here.
use super::{admission, expert_paging_tests::full_synthetic_v41_fitq2};
use crate::{
    cli::{Cli, Commands, EngramPlacementArg},
    families::deepseek_v41::{v41_backbone_cache::CachePlacement, v41_tensors, weight_layout},
    shared::prefix::HostCachePlacementArg,
};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_core::{
    expert_cache::ExpertSwapBoundary,
    memory_policy::MemoryPolicy,
    remote_arena::{EngramPlacementMode, HostCachePlacementMode},
};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::{self as v41_placement, owners};
use cuteafd_loader_placement::{
    placement::{ArchContext, OnboardSetting},
    plan::{fitq_decode, fitq_prefill},
};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, ExpertPlacement, MediaMode, PlanInput, PlanOptions, PlanReport, ScalePreloadSetting};

/// The memory of a card in the tests, in GiB: an RTX PRO 6000, and what other owners may leave of one.
const CARD: usize = 96;
const PART: usize = 56;
const HOST: (u64, u64) = (180 << 30, 160 << 30);
const SPARK: u64 = 120 << 30;
const SPARKS: usize = 4;
const PREFILL: u32 = 2048;
const ROWS: u32 = 64;
const REQUESTS: u32 = 16;
const KEPT: u32 = 4;

/// What `cuteafd plan` says, and what the server admits, for `static` on two cards; `None` leaves the pool to them.
fn admit(card: usize, layers: admission::LocalLayers, pool: Option<u64>) -> Result<(PlanReport, Result<admission::Admitted>)> {
    let (full, card) = (full_synthetic_v41_fitq2(), card << 30);
    let catalog = cuteafd_loader_placement::read_official_v41_catalog(&full.snap)?;
    let layout = weight_layout::target_layout(&catalog, Some(CachePlacement::encoder_decoder()), true, v41_tensors::head_mode(&catalog), false, false)?;
    let json = |path: &std::path::Path| -> Result<serde_json::Value> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) };
    let programs = json(&full.manifest)?;
    let (exact, decode) = (fitq_prefill::Request::Exact, fitq_decode::Request::EXACT);
    let prefill = v41_placement::launch_prefill(&catalog, exact, ROWS, SPARKS)?;
    let dense = v41_placement::dense_precision(prefill);
    let decode_plan = owners::FitqDecode::resolve(&catalog, decode, &programs, &layout, ROWS as usize)?
        .with_prefill(dense, &programs, &layout, &catalog, PREFILL as usize)?;
    let fp8 = json(&full.share.join("V41_FP8_AOT.json"))?;
    let native = owners::NativePrograms::new(&fp8, 188)?
        .with_core(catalog.exl3_core(), false, u64::from(ROWS))?.with_prefill_precision(dense).with_fitq_decode(decode_plan.clone());
    let prefill_rows = u64::from(PREFILL);
    let target = native.target(u64::from(ROWS), 1, prefill_rows, prefill_rows, 2, 1, u64::from(REQUESTS), v41_tensors::head_mode(&catalog), false)?;
    let transport = owners::transports(u64::from(ROWS), 1, prefill_rows, SPARKS, 1, cuteafd_core::SparkReplyFormat::Bf16)?;
    let marks = cuteafd_core::prefix::mark_slots_with_host(u64::from(REQUESTS), u64::from(KEPT), v41_placement::resident::prefix_mark_bytes(false),
        LayoutOptions::default().mimo_prefix_mark_bytes, true);
    let target = owners::TargetOwners::new(owners::target_arena_demands(&layout), target, 2, transport, marks)?;
    let (experts, workspace) = v41_placement::expert_inventory(&catalog, &full.manifest, prefill_rows, 2, 188, 1, prefill_rows, u64::from(ROWS), 1, prefill, decode_plan)?;

    let options = PlanOptions {
        vision: MediaMode::Auto, audio: MediaMode::Off, decode_lanes: Some(1), fitq_prefill: exact, fitq_decode: decode,
        placement: ExpertPlacement::from_spark_ranks(SPARKS), spark_budget_bytes: Some(SPARK), coordinator_gpu_budget_bytes: card as u64,
        inventory_host_memory: Some(HOST),
        layout: Some(LayoutOptions {
            host_memory: Some(HOST), rtx_bytes: vec![card as u64; 2], spark_allocation_budget_bytes: Some(SPARK),
            host_cache_placement: HostCachePlacementMode::Local, engram_placement: EngramPlacementMode::Local,
            fitq_prefill: exact, fitq_decode: decode,
            onboard: Some(match layers {
                admission::LocalLayers::Auto => OnboardSetting::Auto,
                admission::LocalLayers::All => OnboardSetting::All,
                admission::LocalLayers::Count(count) => OnboardSetting::Layers(count),
            }),
            prefill_rows, prefill_unit_rows: Some(prefill_rows), prefill_waves: 1, prefill_lanes: 1, prefill_reserve_rows: Some(prefill_rows),
            decode_lanes: 1, decode_rows: ROWS, context_tokens: 32_768, pool_tokens: pool, concurrency: u64::from(REQUESTS),
            mimo_prefix_entries: u64::from(KEPT), expert_usage: false, native_mtp_layers: 0, physical_sms: Some(188),
            workspace_manifest: Some(full.manifest.clone()), expert_swap_boundary: ExpertSwapBoundary::Static,
            ..Default::default()
        }),
        ..Default::default()
    };
    let library = full.share.join("libcuteafd_native.so");
    let peers = (1..=SPARKS).map(|rank| format!("10.55.0.{rank}:19441")).collect::<Vec<_>>().join(",");
    let [prefill, rows, requests, kept] = [PREFILL, ROWS, REQUESTS, KEPT].map(|value| value.to_string());
    let mut words = vec!["cuteafd", "serve-native", "--snapshot", full.snap.to_str().context("path")?, "--native-lib", library.to_str().context("path")?,
        "--peers", &peers, "--rtx-gpus", "2", "--prefill-batch-tokens", &prefill, "--prefill-waves", "1", "--prefill-reserve-rows", &prefill,
        "--decode-lanes", "1", "--decode-rows", &rows, "--concurrency", &requests, "--max-context-tokens", "32768",
        "--prefix-cache-entries", &kept, "--expert-swap-boundary", "static"];
    let tokens = pool.map(|pool| pool.to_string());
    if let Some(tokens) = &tokens { words.extend(["--pool-tokens", tokens]); }
    let Commands::ServeNative(mut args) = Cli::try_parse_from(words)?.command else { anyhow::bail!("not serve-native") };
    args.rtx_expert_layers = layers;
    args.vision_peers = Some("10.55.0.3:19541".into());
    (args.fitq_prefill, args.fitq_decode) = (exact, decode);
    args.prefix.host_cache_placement = HostCachePlacementArg::Local;
    args.engram_placement = EngramPlacementArg::Local;
    args.mapped_scale_preload_gib = ScalePreloadSetting::Auto;
    args.expert_usage = false;

    let policy = MemoryPolicy { spark_cap: Some(SPARK), ..Default::default() };
    let plan = policy.scoped(|| PlanInput::open_with_families(&full.snap, cuteafd_loader_deepseek::FAMILIES)?.plan(&options))?;
    let used = ArchContext::coordinator(card as u64, None).context_bytes + v41_placement::admission::MODULE_BYTES;
    let server = policy.scoped(|| admission::resolve_with_owners_for_host_with_catalog_policy(&args, &[(card - used as usize, card); 2], experts, workspace,
        &[0, 0], 0, &target.fixed, &layout.ranks, &[], None, &[used, used], HOST, admission::SparkEngramCommitSelection::Policy, Some(&catalog)));
    Ok((plan, server))
}

/// On each card the arena that is loaded is the one that is charged, all that is charged fits, and plan and server charge the same.
fn same_bytes(size: usize, plan: &PlanReport, server: &admission::Admitted, what: &str) -> Result<()> {
    let planned = plan.solver_placement.as_ref().context("no placement")?;
    let cache = server.partial_expert_cache.as_ref().context("no experts on the cards")?;
    for card in 0..2 {
        let arena = format!("v41.experts.partial.{card}");
        let charged = server.solved.facts.allocations.iter().filter(|part| part.id == arena).map(|part| part.bytes).sum::<u64>();
        assert_eq!(charged, cache.card_arena_layout(card)?.bytes() as u64, "{what}: the experts of GPU {card}");
        let all = server.placement.items[card].iter().map(|item| item.bytes).sum::<u64>();
        assert!(all <= (size as u64) << 30, "{what}: {all} B on GPU {card}");
        assert_eq!(planned.items[card].iter().map(|item| item.bytes).sum::<u64>(), all, "{what}: plan and server on GPU {card}");
    }
    Ok(())
}

#[test]
fn experts_get_what_a_large_pool_leaves_and_never_take_from_it() -> Result<()> {
    use admission::LocalLayers::{Auto, Count};
    // Beside smaller pools, whole cards hold all layers.
    for (size, layers, pools) in [(CARD, Auto, [1 << 25, 3 << 24]), (PART, Count(0), [1 << 18, 1 << 22]), (PART, Count(3), [1 << 20, 1 << 25])] {
        let mut before = usize::MAX;
        for pool in pools {
            let what = format!("{size} GiB, {layers:?} layers, {pool} tokens");
            let (plan, server) = admit(size, layers, Some(pool))?;
            let server = server.with_context(|| what.clone())?;
            assert!(plan.fits && plan.placement_supported, "{what}: {:?}", plan.hints);
            let planned = plan.solver_placement.as_ref().context("no placement")?;
            assert_eq!((planned.pool_tokens, server.placement.pool_tokens), (pool, pool), "{what}: the pool");
            let cache = server.partial_expert_cache.as_ref().with_context(|| format!("{what}: {:?}", server.partial_cache_fallback))?;
            let cached = cache.plan.cached_expert_count;
            assert!(0 < cached && cached < before, "{what}: {cached} experts on the cards, {before} beside a smaller pool");
            before = cached;
            assert_eq!(server.placement.onboard_layers, if let Count(count) = layers { count } else { 0 }, "{what}");
            same_bytes(size, &plan, &server, &what)?;
        }
    }
    Ok(())
}

#[test]
fn a_pool_that_does_not_fit_is_refused_and_not_cut() -> Result<()> {
    let (plan, server) = admit(PART, admission::LocalLayers::Count(0), Some(1 << 27))?;
    assert!(!plan.fits);
    let refused = format!("{:#}", server.err().context("the server cut the pool")?);
    assert!(refused.contains("requested pool 134217728 tokens exceeds"), "{refused}");
    Ok(())
}

/// 44 GiB are tight: a pool chosen without regard for the experts would leave them no room without whole layers.
#[test]
fn a_pool_of_the_planners_choice_leaves_room_for_experts() -> Result<()> {
    for layers in [admission::LocalLayers::Auto, admission::LocalLayers::Count(0)] {
        let (plan, server) = admit(44, layers, None)?;
        let server = server.with_context(|| format!("{layers:?}"))?;
        assert!(plan.fits && plan.placement_supported, "{layers:?}: {:?}", plan.hints);
        assert_eq!(plan.solver_placement.as_ref().context("no placement")?.pool_tokens, server.placement.pool_tokens, "{layers:?}");
        assert!(server.partial_expert_cache.as_ref().is_some_and(|cache| cache.plan.cached_expert_count > 0), "{layers:?}: {:?}", server.partial_cache_fallback);
        same_bytes(44, &plan, &server, &format!("{layers:?}"))?;
    }
    Ok(())
}
