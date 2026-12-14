use anyhow::Result;
use clap::Parser;
use crate::families::qwen3_5::serve::*;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    serve: ServeArgs,
}

    #[test]
    fn explicit_plan_and_serve_host_quotas_have_identical_recipe_owners() -> Result<()> {
        use cuteafd_loader::placement::{families::qwen3_5::{self, DenseFacts, NativeBuffers, NativeWeights},
            planner::{self, Operation, Pin, PrefillShape, Request}};
        use cuteafd_loader::families::{qwen::{GdnGeometry, GdnOutputGate, HybridAttention}, qwen3_5::Qwen35Config};
        let cfg = Qwen35Config { hidden: 4096, intermediate: 12288, vocab: 64,
            attention: vec![HybridAttention::Gdn, HybridAttention::Full], heads: 16, kv_heads: 4, head_dim: 256,
            gdn: GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
                conv_kernel: 4, output_gate: GdnOutputGate::Silu }, rope_dim: 64, rope_theta: 10000000.,
            rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false };
        let buffers = NativeBuffers::new(&cfg, 1024, 4, 2)?;
        let weights = NativeWeights { layers: vec![256; 2], norm: 256, head: 256, embedding: 256 };
        let target_arena = cuteafd_loader::serving_capacity::WeightArenaLayout::new("qwen3_5/target/gpu0",
            [("target".into(), 5 * 256)])?;
        // A fixed host inventory: the unit test never samples live memory. Full-context draft
        // pages (a native MTP's records and hidden sidecar) take their own slab in both paths.
        let memory = crate::shared::prefix::budget::HostMemory { total: 128 << 30, available: 120 << 30 };
        let mtp = qwen3_5::DrafterBytes { pools: vec![64 * 4096, 4096 * 2], ..Default::default() };
        for (value, context, drafter) in ["auto", "0", "1GiB"].into_iter()
            .flat_map(|value| ["auto", "131072"].map(|context| (value, context)))
            .flat_map(|(value, context)| [None, Some(&mtp)].map(|drafter| (value, context, drafter))) {
            let geometry = qwen3_5::host_prefix_geometry(&cfg, 4096, buffers.mark_bytes as u64, drafter);
            assert_eq!(geometry.draft_page_bytes, drafter.map_or(0, |_| 64 * 4096 + 8192));
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/model", "--host-cache-bytes", value])?;
            let crate::cli::Commands::Plan(plan) = cli.command else { unreachable!() };
            let serve = Cli::try_parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib.so",
                "--host-cache-bytes", value, "--max-context-tokens", context])?.serve;
            assert_eq!(plan.host_cache_bytes, serve.prefix.host_cache_bytes);
            let live = serve.prefix.resolve_host_config_with(cuteafd_engine::prefix::FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: 64, pages: 4096, page_bytes: geometry.page_bytes as usize,
                mark_bytes: buffers.mark_bytes, draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
                mark_store: Default::default(), page_owners: Default::default(),
                draft_page_bytes: geometry.draft_page_bytes as usize }, cfg.max_context, 4, || Ok(memory))?;
            let quota = if value == "0" { 0 } else { geometry.resolve(
                if value == "auto" { None } else { Some(plan.host_cache_bytes.explicit_bytes()) },
                cfg.max_context as u64, 4, memory.total, geometry.chunk_bytes()).unwrap() };
            if value == "auto" { assert!(quota < 32 << 30, "below the cap the quota follows every slab"); }
            let owner = planner::serving::HostPrefixOwners { quota_bytes: quota,
                chunk_bytes: geometry.chunk_bytes().min(quota) };
            assert_eq!(live.as_ref().map_or(0, |c| c.bytes), owner.quota_bytes);
            assert_eq!(live.as_ref().map_or(0, |c| c.chunk_bytes), owner.chunk_bytes);
            let requested_context = planner::Context::resolve(cfg.max_context as u64, serve.max_context);
            assert_eq!(requested_context.pin, if context == "auto" { Pin::Auto } else { Pin::Exact(131072) });
            let admitted = qwen3_5::admit(Request { context: requested_context,
                pool: Pin::Exact(cfg.max_context as u64), onboard: Pin::Auto,
                prefill: Pin::Exact(PrefillShape { rows: 4096, waves: 1 }), operation: Operation::Serving,
                resident_weight_limit: None, spark_reply_formats: Default::default() },
                qwen3_5::forecast_budgets(cuteafd_loader::placement::ArchContext::for_device("sm_120", 96 << 30),
                    96 << 30, 0, cuteafd_loader::plan::testing::SimulatedHost::raptor().host_ram)?,
                DenseFacts { target_pool: None, graph_variant: "fixture".into(), graphs_enabled: true, cfg: &cfg, weights: &weights, target_arena: &target_arena, buffers: &buffers, slots: 4,
                    record_bytes: 4096, drafter: None,
                    blas_head: cuteafd_loader::placement::planner::serving::BlasHead::TensorLt, serving: None, host_prefix: owner, verify_check: false })?;
            assert_eq!(admitted.request.context, requested_context);
            assert_eq!(admitted.served_context(), if context == "auto" { cfg.max_context as u64 } else { 131072 });
            let pinned: u64 = admitted.facts.allocations.iter().filter(|a| a.id.starts_with("host.prefix."))
                .map(|a| a.bytes).sum();
            assert_eq!(pinned, if quota == 0 { 0 } else { quota / owner.chunk_bytes * owner.chunk_bytes });
        }
        Ok(())
    }
