use crate::shared::prefix::*;
use anyhow::Result;
use clap::Parser;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    prefix: PrefixArgs,
}

    #[test]
    fn every_media_cache_capability_matches_admitted_plan_and_runtime() -> Result<()> {
        use cuteafd_loader::plan::{family_registry, testing};
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::layout::LayoutOptions, plan::ExpertPlacement, plan::Family, plan::MediaMode, plan::PlanOptions};
        use anyhow::Context;
        use serde_json::json;
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "0"]).prefix;
        let memory = budget::HostMemory { total: 256 << 30, available: 256 << 30 };
        let mut covered = std::collections::BTreeSet::new();
        for adapter in family_registry::registry().iter().filter(|family| family.media_cache_headroom()) {
            let dir = tempfile::tempdir()?;
            let mut options = LayoutOptions { host_memory: Some((memory.total, memory.available)),
                host_cache_bytes: Some(0), pool_tokens: Some(32768), target_pool_tokens: Some(32768),
                ..Default::default() };
            let mut placement = ExpertPlacement::Local;
            match adapter.id() {
                "mimo_v2" => {
                    // An explicit pool below the selected context is a typed refusal.
                    options.context_tokens = 32768;
                    let mut config = testing::mimo_flash_config();
                    config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
                        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
                        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
                    let mut tensors = testing::mimo_flash_tensors();
                    tensors.push(testing::t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
                    testing::write_snapshot(dir.path(), &config, &tensors, None);
                    let package = dir.path().join("mimo-experts.json");
                    std::fs::write(&package, serde_json::to_vec(&json!({"layouts":{"tp1":{
                        "input":"bf16", "tp":1, "hidden":4096, "experts":256,
                        "top_k":8, "intermediate":2048, "slice":2048, "weights":"fp8",
                        "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"capacities":[{"capacity":4096,"scratch_bytes":671_354_880}]
                    }}}))?)?;
                    options.mimo_expert_manifest = Some(package);
                }
                "qwen4" => {
                    let mut config = testing::qwen4_config(1);
                    config["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
                        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
                        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
                        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
                    let tensors = [testing::t("model.visual.patch_embed.proj.weight", "BF16", &[1152,3,2,16,16]),
                        testing::t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
                        testing::t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
                        testing::t("model.visual.blocks.0.norm1.bias", "BF16", &[1152])];
                    testing::write_snapshot(dir.path(), &config, &tensors, None);
                }
                "qwen4_moe" => {
                    let kit_dir = dir.path().join("kit");
                    options.workspace_manifest = Some(testing::write_qwen4_moe_fixture(dir.path(), &kit_dir, false)?);
                    options.context_tokens = 32768;
                    options.prefill_rows = 128;
                    options.native_mtp_layers = 0;
                }
                "glm5_flash" => {
                    let mut config = testing::glm5_flash_config(2);
                    config["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
                        "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
                        "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
                        "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
                    let mut tensors = testing::glm5_flash_tensors(&config);
                    tensors.extend(testing::glm5_flash_vision_tensors());
                    testing::write_snapshot(dir.path(), &config, &tensors, Some(4));
                    options.workspace_manifest = Some(testing::write_glm5_flash_workspaces(dir.path()));
                    options.drafter_bytes = 256 << 20;
                    options.context_tokens = 32768;
                }
                "glm54" => {
                    let inputs = testing::write_glm54_planner_inputs(dir.path(), |_| "fq4");
                    options.workspace_manifest = Some(inputs.programs);
                    options.glm5_drafter_snapshot = Some(inputs.drafter);
                    options.context_tokens = 32768;
                    placement = ExpertPlacement::from_spark_ranks(4);
                }
                "ling33" => {
                    let programs = testing::write_ling33_planner_inputs(
                        dir.path(),
                        testing::ling33_dense_code_4bpw,
                        testing::ling33_expert_code_4bpw,
                    );
                    options.workspace_manifest = Some(programs);
                    options.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES];
                    options.context_tokens = 32768;
                    placement = ExpertPlacement::from_spark_ranks(2);
                }
                "muse_spark" => {
                    // This fixture pins a 32K diagnostic pool; the shared
                    // contract correctly refuses a larger compiled context.
                    options.context_tokens = 32768;
                    testing::write_muse_vision_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
                    let path = testing::write_muse_exl3_capacities(&dir.path().join("image"));
                    let programs = crate::families::muse_spark::programs::required(2)?.into_iter()
                        .map(|(name, _)| name)
                        .chain([crate::families::muse_spark::programs::ROPE_TABLES.to_string()])
                        .map(|name| json!({"name":name,"capacity_rows":4096})).collect::<Vec<_>>();
                    std::fs::write(&path, serde_json::to_vec(&json!({"schema":1,"programs":programs}))?)?;
                    options.workspace_manifest = Some(path);
                    options.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2];
                    options.head_split = true;
                    placement = ExpertPlacement::from_spark_ranks(6);
                }
                "muse_glimmer" => {
                    testing::write_muse_glimmer_fixture(dir.path())?;
                    options.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES];
                    options.context_tokens = 32768;
                    options.prefill_rows = 4096;
                }
                id => panic!("add an admitted media fixture for capability-enabled family {id}"),
            }
            let input = testing::BudgetedPlanInput::open(dir.path())?;
            assert_eq!(family_registry::detect(input.checkpoint()).unwrap().id(), adapter.id());
            // Every capable family still reconciles a nonzero cache with
            // actual admission. Exercise the automatic and disabled cases
            // on representative families instead of multiplying full plans.
            let mut cases = vec![(Some(123_456_789), MediaMode::Rtx(Some(0)))];
            if matches!(adapter.id(), "qwen4" | "muse_glimmer") {
                cases.push((None, MediaMode::Rtx(Some(0))));
                cases.push((None, MediaMode::Off));
            }
            for (quota, vision) in cases {
                options.media_cache_bytes = quota;
                let report = input.plan(&PlanOptions { placement, vision, audio: MediaMode::Off,
                    layout: Some(options.clone()), ..Default::default() })?;
                let admitted = report.encoder.as_ref().context("admitted encoder record")?;
                assert_eq!(admitted.kind != EncoderKind::Off, vision != MediaMode::Off,
                    "{}: {:?}", adapter.id(), report.hints);
                let runtime = if admitted.kind == EncoderKind::Off { 0 } else {
                    let (_, bytes) = prefix.media_headroom(quota, memory)?;
                    assert_eq!(cuteafd_engine::media::EmbeddingCache::new(bytes).capacity(), bytes);
                    bytes as u64
                };
                let planned = if matches!(adapter.id(), "glm5_flash" | "glm54" | "ling33" | "muse_glimmer" | "qwen4_moe") {
                    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
                    let ledger = report.phase_ledger.as_ref().context("joint physical ledger")?;
                    let host = ledger.budgets.iter().find(|budget| budget.locations.contains(&Location::HOST))
                        .context("physical host budget")?;
                    let owned = |phase| ledger.phases.iter().find(|row|
                        row.budget == host.id && row.phase == phase).unwrap().owned;
                    let zero = input.plan(&PlanOptions { placement, vision, audio: MediaMode::Off,
                        layout: Some(LayoutOptions { media_cache_bytes: Some(0), ..options.clone() }),
                        ..Default::default() })?;
                    let zero_ledger = zero.phase_ledger.as_ref().context("zero-cache physical ledger")?;
                    let zero_owned = |phase| zero_ledger.phases.iter().find(|row|
                        row.budget == host.id && row.phase == phase).unwrap().owned;
                    if matches!(adapter.id(), "glm5_flash" | "muse_glimmer") {
                        assert_eq!(owned(Phase::PostTargetKv), zero_owned(Phase::PostTargetKv),
                            "media cache must not exist before Warmup");
                        for phase in [Phase::Warmup, Phase::Ready, Phase::Growth] {
                            assert_eq!(owned(phase) - zero_owned(phase), runtime);
                        }
                        if adapter.id() == "muse_glimmer" {
                            let host_items = report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                                .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>();
                            assert_eq!(host_items, runtime, "muse_glimmer host_ledger and phase_ledger must agree");
                        }
                    } else {
                        // `QwenEncoders::extend`, `StillEncoder` (GLM-5.4), and `Ling33Vision` price the cache at
                        // `Lifetime::TARGET` (`PostTargetKv..Growth`), absent at `Phase::Load` and identical in `host_ledger`.
                        assert_eq!(owned(Phase::Load), zero_owned(Phase::Load),
                            "media cache must not exist during Load");
                        for phase in [Phase::PostTargetKv, Phase::Warmup, Phase::Ready, Phase::Growth] {
                            assert_eq!(owned(phase) - zero_owned(phase), runtime);
                        }
                        let host_items = report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                            .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>();
                        assert_eq!(host_items, runtime, "{} host_ledger and phase_ledger must agree", adapter.id());
                    }
                    owned(Phase::Ready) - zero_owned(Phase::Ready)
                } else {
                    report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                        .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>()
                };
                assert_eq!(planned, runtime, "{}: vision={vision:?}, quota={quota:?}", adapter.id());
            }
            covered.insert(adapter.id());
        }
        assert_eq!(covered, std::collections::BTreeSet::from(["glm5_flash", "glm54", "ling33", "mimo_v2", "muse_glimmer", "muse_spark", "qwen4", "qwen4_moe"]));
        assert!(!cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41.media_cache_headroom());
        Ok(())
    }

    /// Item #1256: `cuteafd plan` (`HostCacheGeometry::resolve` + family admission) and server
    /// startup (`PrefixArgs::resolve_host_config_with` / `host_config_for` / family startup) must
    /// produce the exact same refusal and minimum byte size for every slab geometry, while keeping
    /// `0` as disabled and accepting the reported minimum.
    #[test]
    fn plan_and_serve_agree_on_minimum_host_cache_across_family_geometries_and_startup_paths() -> Result<()> {
        use cuteafd_core::prefix::{format_host_cache_bytes, HostCacheGeometry, OpenPageRows, ReuseRule};
        use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};

        const MIB: u64 = 1 << 20;
        let memory = budget::HostMemory { total: 256 << 30, available: 200 << 30 };
        let small_memory = budget::HostMemory { total: 1 << 30, available: 900 << 20 };
        let cli_auto = Cli::parse_from(["serve"]);

        // 1. Shared geometry-to-serve parity across every slab-class combination that families produce.
        let geometries = [
            // Pages-only (e.g. GLM-5 without drafter / BMS): mark class still reserves 1 chunk -> 512 MiB.
            ("pages-only", HostCacheGeometry { unit_rows: 64, page_bytes: 3_452_160, mark_bytes: 0, draft_bytes: 0, draft_page_bytes: 0 }, 512 * MIB),
            // Pages + small marks (e.g. GLM-5.4 / DeepSeek V4.1 / MiMo / Qwen4 / MiniMax / Hy4 / LFM3 / NemoChonk no-MTP): 512 MiB.
            ("pages+marks", HostCacheGeometry { unit_rows: 512, page_bytes: 455_680, mark_bytes: 3_500_000, draft_bytes: 0, draft_page_bytes: 0 }, 512 * MIB),
            // Large mark > chunk/2 (e.g. Muse Spark / 2xRTX Qwen4): 1 page chunk + 2 mark chunks = 768 MiB.
            ("pages+large-marks", HostCacheGeometry { unit_rows: 64, page_bytes: 2 * MIB, mark_bytes: 180 * MIB, draft_bytes: 0, draft_page_bytes: 0 }, 768 * MIB),
            // Oversized mark > 256 MiB: chunk grows to mark_bytes -> 1 page + 2 mark chunks = 900 MiB.
            ("pages+oversized-mark", HostCacheGeometry { unit_rows: 64, page_bytes: 2 * MIB, mark_bytes: 300 * MIB, draft_bytes: 0, draft_page_bytes: 0 }, 900 * MIB),
            // Pages + marks + draft rings (e.g. ERNIE 5.5 Flash with dSpark): 3 chunks = 768 MiB.
            ("pages+marks+draft-rings", HostCacheGeometry { unit_rows: 256, page_bytes: 2 * MIB, mark_bytes: 4 * MIB, draft_bytes: 8 * MIB, draft_page_bytes: 0 }, 768 * MIB),
            // Pages + marks + draft pages (e.g. Inkling2 / Kimi / Ling3 / NemoChonk / Ergo / Qwen3.5 MTP): 3 chunks = 768 MiB.
            ("pages+marks+draft-pages", HostCacheGeometry { unit_rows: 64, page_bytes: 2 * MIB, mark_bytes: 4 * MIB, draft_bytes: 0, draft_page_bytes: 1 * MIB }, 768 * MIB),
            // All 4 slab classes active: 4 chunks = 1024 MiB.
            ("four-classes", HostCacheGeometry { unit_rows: 256, page_bytes: 2 * MIB, mark_bytes: 4 * MIB, draft_bytes: 8 * MIB, draft_page_bytes: 1 * MIB }, 1024 * MIB),
        ];
        for (name, geom, expected_min) in geometries {
            let chunk = geom.chunk_bytes();
            assert_eq!(geom.min_bytes(chunk), Some(expected_min), "{name}");
            let layout = FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: geom.unit_rows as usize,
                pages: 4096,
                page_bytes: geom.page_bytes as usize,
                mark_bytes: geom.mark_bytes as usize,
                draft_bytes: geom.draft_bytes as usize,
                draft_page_bytes: geom.draft_page_bytes as usize,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
            };

            // 0 = off in both plan and serve.
            assert_eq!(geom.resolve(Some(0), 32768, 4, memory.total, chunk).unwrap(), 0, "{name}");
            let cli0 = Cli::parse_from(["serve", "--host-cache-bytes", "0"]);
            assert!(cli0.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory))?.is_none(), "{name}");

            // Every undersized value fails identically in plan (`resolve`) and serve (`resolve_host_config_with`, `host_config_for`, `host_config_for_placement`).
            for bad in [1u64, 1024, 1 * MIB, expected_min - MIB, expected_min - 1] {
                let plan_err = geom.resolve(Some(bad), 32768, 4, memory.total, chunk).unwrap_err().to_string();
                let cli_bad = Cli::parse_from(["serve", "--host-cache-bytes", &bad.to_string()]);
                let serve_resolve_err = format!("{:#}", cli_bad.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory)).unwrap_err());
                let serve_for_err = format!("{:#}", cli_bad.prefix.host_config_for(layout, 32768, bad).unwrap_err());
                let serve_spark_err = format!("{:#}", cli_bad.prefix.host_config_for_placement(layout, 32768, bad, true).unwrap_err());
                assert_eq!(serve_resolve_err, plan_err, "{name} bad={bad}: serve resolve vs plan");
                assert_eq!(serve_for_err, plan_err, "{name} bad={bad}: serve host_config_for vs plan");
                assert_eq!(serve_spark_err, plan_err, "{name} bad={bad}: serve spark host_config_for vs plan");
                assert!(
                    plan_err.contains(&format_host_cache_bytes(bad))
                        && plan_err.contains(&format!("HOST_CACHE_BYTES to at least {}", format_host_cache_bytes(expected_min)))
                        && plan_err.contains("or to 0 to turn it off"),
                    "{name} bad={bad}: {plan_err}"
                );
            }

            // Exact reported minimum succeeds identically in plan and serve.
            assert_eq!(geom.resolve(Some(expected_min), 32768, 4, memory.total, chunk).unwrap(), expected_min, "{name}");
            let cli_min = Cli::parse_from(["serve", "--host-cache-bytes", &expected_min.to_string()]);
            let cfg_resolve = cli_min.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory))?.expect("enabled");
            let cfg_for = cli_min.prefix.host_config_for(layout, 32768, expected_min)?;
            assert_eq!((cfg_resolve.bytes, cfg_resolve.chunk_bytes), (expected_min, chunk), "{name}");
            assert_eq!((cfg_for.bytes, cfg_for.chunk_bytes), (expected_min, chunk), "{name}");

            // Auto on a 1 GiB host (25% cap = 256 MiB < min) disables the host tier cleanly in both plan and serve,
            // and retains full device-budgeted marks (matching HOST_CACHE_BYTES=0) rather than 2 host-staging slots.
            assert_eq!(geom.resolve(None, 32768, 4, small_memory.total, chunk).unwrap(), 0, "{name}: small-host auto plan");
            assert!(!geom.host_tier_active(None, small_memory.total, chunk), "{name}: small-host auto active");
            assert!(
                cli_auto.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(small_memory))?.is_none(),
                "{name}: small-host auto serve"
            );
            assert_eq!(
                cli_auto.prefix.mark_rule_for_host(4, geom, small_memory.total),
                cli0.prefix.mark_rule(4),
                "{name}: small-host auto mark rule must match HOST_CACHE_BYTES=0"
            );
            // Auto on a normal host agrees on a positive usable quota in both plan and serve.
            let auto_plan = geom.resolve(None, 32768, 4, memory.total, chunk).unwrap();
            assert!(auto_plan >= expected_min, "{name}: auto_plan={auto_plan} < {expected_min}");
            assert!(geom.host_tier_active(None, memory.total, chunk), "{name}: normal-host auto active");
            let auto_serve = cli_auto.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory))?.expect("auto enabled");
            assert_eq!(auto_serve.bytes, auto_plan, "{name}: normal-host auto plan vs serve");
            assert_eq!(
                cli_auto.prefix.mark_rule_for_host(4, geom, memory.total).host,
                true,
                "{name}: normal-host auto mark rule enables host staging"
            );
        }

        // 2. Real family startup-vs-plan parity checks for distinct admission implementations.
        // 2a. DeepSeek V4.1 (`resolve_v41_host_cache_quota` shared by plan & serve vs `host_config_for_placement`).
        {
            let ratios: Vec<u64> = (0..40)
                .map(|l| if l < 2 { 0 } else if l < 20 { 2 } else { 1 })
                .collect();
            let v41_cfg = serde_json::json!({
                "model_type": "deepseek_v41",
                "vocab_size": 129280,
                "num_hidden_layers": 40,
                "hidden_size": 5120,
                "num_attention_heads": 64,
                "head_dim": 512,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "sliding_window": 128,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "compress_ratios": ratios,
                "index_head_dim": 128,
                "index_n_heads": 32,
                "v_head_dim": 128,
                "qk_nope_head_dim": 128,
            });
            let chunk = 256 * MIB;
            let err_plan = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::resolve_v41_host_cache_quota(
                &v41_cfg, 1, true, Some(511 * MIB), true, 32768, 4, memory.total, chunk,
            ).unwrap_err();
            let v41_layout = crate::families::deepseek_v41::v41_native_serve::prefix::layout(64, true);
            let cli511 = Cli::parse_from(["serve", "--host-cache-bytes", "511MiB"]);
            let err_serve = cli511.prefix.host_config_for_placement(v41_layout, 32768, 511 * MIB, true).unwrap_err();
            assert!(format!("{err_plan:#}").contains("HOST_CACHE_BYTES to at least 512 MiB"), "{err_plan:#}");
            assert!(format!("{err_serve:#}").contains("HOST_CACHE_BYTES to at least 512 MiB"), "{err_serve:#}");
            assert_eq!(
                cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::resolve_v41_host_cache_quota(
                    &v41_cfg, 1, true, Some(512 * MIB), true, 32768, 4, memory.total, chunk,
                )?,
                512 * MIB
            );
            assert_eq!(cli511.prefix.host_config_for_placement(v41_layout, 32768, 512 * MIB, true)?.bytes, 512 * MIB);
            // Auto on a 1 GiB host cleanly disables the host tier in both plan and serve.
            assert_eq!(
                cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::resolve_v41_host_cache_quota(
                    &v41_cfg, 1, true, None, true, 32768, 4, small_memory.total, chunk,
                )?,
                0
            );
            assert!(cli_auto.prefix.resolve_host_config_with(v41_layout, 32768, 4, || Ok(small_memory))?.is_none());
        }

        // 2b. NemoChonk (`prefix_budget` shared by plan & serve vs `host_config_for`, 512 MiB target-only / 768 MiB with MTP).
        {
            use cuteafd_loader_nemochonk::families::nemochonk::cache::{prefix_budget, PrefixRequest};
            for (draft_page_bytes, min_mib) in [(0u64, 512u64), (1 * MIB, 768u64)] {
                let geom = HostCacheGeometry { unit_rows: 64, page_bytes: 2 * MIB, mark_bytes: 4 * MIB, draft_bytes: 0, draft_page_bytes };
                let layout = FamilyLayout {
                    open_page: OpenPageRows::NoBmsPages, page_rows: 64, pages: 1024,
                    page_bytes: geom.page_bytes as usize, mark_bytes: geom.mark_bytes as usize,
                    draft_bytes: 0, draft_page_bytes: draft_page_bytes as usize,
                    rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
                };
                let bad = (min_mib - 1) * MIB;
                let plan_err = prefix_budget(geom, memory.total, PrefixRequest {
                    entries: 8, slots: 4, context: 32768, mark_budget: 2 << 30,
                    host_bytes: Some(bad), placement: cuteafd_core::remote_arena::HostCachePlacementMode::Local,
                    kv_tier: Default::default(),
                }).unwrap_err();
                let cli = Cli::parse_from(["serve", "--host-cache-bytes", &bad.to_string()]);
                let serve_err = cli.prefix.host_config_for(layout, 32768, bad).unwrap_err();
                let needle = format!("HOST_CACHE_BYTES to at least {min_mib} MiB");
                assert!(format!("{plan_err:#}").contains(&needle), "{plan_err:#}");
                assert!(format!("{serve_err:#}").contains(&needle), "{serve_err:#}");
                let ok_budget = prefix_budget(geom, memory.total, PrefixRequest {
                    entries: 8, slots: 4, context: 32768, mark_budget: 2 << 30,
                    host_bytes: Some(min_mib * MIB), placement: cuteafd_core::remote_arena::HostCachePlacementMode::Local,
                    kv_tier: Default::default(),
                })?;
                assert_eq!(ok_budget.host_prefix, Some((min_mib * MIB, 256 * MIB)));
                assert_eq!(cli.prefix.host_config_for(layout, 32768, min_mib * MIB)?.bytes, min_mib * MIB);
                // Auto on a 1 GiB host disables the host tier and restores host-off device mark slots.
                let small_auto = prefix_budget(geom, small_memory.total, PrefixRequest {
                    entries: 8, slots: 4, context: 32768, mark_budget: 2 << 30,
                    host_bytes: None, placement: cuteafd_core::remote_arena::HostCachePlacementMode::Local,
                    kv_tier: Default::default(),
                })?;
                let host_off = prefix_budget(geom, small_memory.total, PrefixRequest {
                    entries: 8, slots: 4, context: 32768, mark_budget: 2 << 30,
                    host_bytes: Some(0), placement: cuteafd_core::remote_arena::HostCachePlacementMode::Local,
                    kv_tier: Default::default(),
                })?;
                assert_eq!(small_auto, host_off);
                assert!(cli_auto.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(small_memory))?.is_none());
            }
        }

        // 2c. ERNIE 5.5 Flash (`TargetCacheGeometry::validate_host_quota` vs `PrefixArgs::host_config_for`, 512 MiB / 768 MiB).
        {
            use cuteafd_loader_ernie55_flash::families::ernie55_flash::{execution::TargetCacheGeometry, kv::KvFormats, Ernie55FlashConfig};
            let cfg = Ernie55FlashConfig::from_hf(&cuteafd_loader_ernie55_flash::families::ernie55_flash::tests::published())?;
            for (dspark, min_mib) in [(false, 512u64), (true, 768u64)] {
                let geom = TargetCacheGeometry::host_geometry(&cfg, 1, dspark, KvFormats::DEFAULT)?;
                let layout = FamilyLayout {
                    open_page: OpenPageRows::NoBmsPages, page_rows: geom.unit_rows as usize, pages: 1024,
                    page_bytes: geom.page_bytes as usize, mark_bytes: geom.mark_bytes as usize,
                    draft_bytes: geom.draft_bytes as usize, draft_page_bytes: 0,
                    rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
                };
                let bad = (min_mib - 1) * MIB;
                let plan_err = TargetCacheGeometry::validate_host_quota(geom, bad, geom.unit_rows).unwrap_err();
                let cli = Cli::parse_from(["serve", "--host-cache-bytes", &bad.to_string()]);
                let serve_err = cli.prefix.host_config_for(layout, 32768, bad).unwrap_err();
                assert_eq!(format!("{plan_err:#}"), format!("{serve_err:#}"));
                assert!(format!("{plan_err:#}").contains(&format!("HOST_CACHE_BYTES to at least {min_mib} MiB")));
                TargetCacheGeometry::validate_host_quota(geom, min_mib * MIB, geom.unit_rows)?;
                assert_eq!(cli.prefix.host_config_for(layout, 32768, min_mib * MIB)?.bytes, min_mib * MIB);
                // Auto on a 1 GiB host disables the host tier cleanly in both plan and serve.
                let small_quota = cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::HostQuota {
                    explicit: None, host_total: small_memory.total, concurrency: 4,
                };
                assert_eq!(small_quota.payload(geom, 32768)?, 0);
                assert_eq!(small_quota.mapping_bytes(geom, 32768)?, 0);
                assert!(cli_auto.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(small_memory))?.is_none());
            }
        }

        // 2d. Muse Spark (`HostInput::quotas` vs `PrefixArgs::resolve_host_config_with`, 768 MiB due to large marks).
        {
            use cuteafd_loader_muse_spark::families::muse_spark::{cache::{MuseCacheLayout, DEFAULT_KV}, MuseSparkConfig};
            use cuteafd_loader_muse_spark::placement::families::muse_spark::{host_geometry, HostInput};
            let cfg = MuseSparkConfig::from_hf(&cuteafd_loader_plan::plan::testing::muse_spark_config())?;
            let cache = MuseCacheLayout::with_formats(&cfg, 1, DEFAULT_KV, DEFAULT_KV)?;
            let geom = host_geometry(&cfg, &cache, 16)?;
            let min = geom.min_bytes(geom.chunk_bytes()).expect("muse min");
            assert_eq!(min, 768 * MIB);
            let layout = FamilyLayout {
                open_page: OpenPageRows::NoBmsPages, page_rows: geom.unit_rows as usize, pages: 1024,
                page_bytes: geom.page_bytes as usize, mark_bytes: geom.mark_bytes as usize,
                draft_bytes: 0, draft_page_bytes: 0,
                rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
            };
            let bad = min - MIB;
            let input = HostInput {
                total: memory.total, available: memory.available,
                reserve: cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR,
                prefix_bytes: Some(bad), prefix_entries: 8, media_bytes: Some(0), device_sampling: true,
            };
            let plan_err = input.quotas(&cfg, 32768, 16).unwrap_err().to_string();
            let cli = Cli::parse_from(["serve", "--host-cache-bytes", &bad.to_string()]);
            let serve_err = format!("{:#}", cli.prefix.resolve_host_config_with(layout, 32768, 16, || Ok(memory)).unwrap_err());
            assert!(plan_err.contains("HOST_CACHE_BYTES to at least 768 MiB"), "{plan_err}");
            assert!(serve_err.contains("HOST_CACHE_BYTES to at least 768 MiB"), "{serve_err}");
            let ok_input = HostInput { prefix_bytes: Some(min), ..input };
            assert_eq!(ok_input.quotas(&cfg, 32768, 16)?.prefix_bytes, min);
            let cli_min = Cli::parse_from(["serve", "--host-cache-bytes", &min.to_string()]);
            assert_eq!(cli_min.prefix.resolve_host_config_with(layout, 32768, 16, || Ok(memory))?.unwrap().bytes, min);
            // Auto on a 1 GiB host disables cleanly in both plan and serve AND retains full device-budgeted mark slots.
            let small_input = HostInput { total: small_memory.total, available: small_memory.available, prefix_bytes: None, ..input };
            let small_admitted = small_input.quotas(&cfg, 32768, 16)?;
            assert_eq!((small_admitted.prefix_bytes, small_admitted.prefix_chunk), (0, 0));
            assert!(cli_auto.prefix.resolve_host_config_with(layout, 32768, 16, || Ok(small_memory))?.is_none());
            let cli_off = Cli::parse_from(["serve", "--host-cache-bytes", "0"]);
            let expected_off_slots = cli_off.prefix.mark_rule(16).slots(layout.mark_bytes);
            assert!(expected_off_slots > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
            assert_eq!(
                cli_auto.prefix.mark_rule_for_host(16, geom, small_memory.total).slots(layout.mark_bytes),
                expected_off_slots
            );
            assert_eq!(
                cli_auto.prefix.mark_rule_with_host(16, small_admitted.prefix_bytes > 0).slots(layout.mark_bytes),
                expected_off_slots
            );
        }

        // 2e. Qwen4 (`qwen4::host::prefix_quota` vs `PrefixArgs::resolve_host_config_with`).
        {
            use cuteafd_loader_qwen4::{families::qwen4::Qwen4Config, placement::families::qwen4::host};
            let cfg = Qwen4Config::from_hf(&cuteafd_loader::plan::testing::qwen4_config(4))?;
            let geom = host::prefix_geometry(&cfg, cfg.layers, false, cuteafd_core::GqaRowServingLayout::Fp8)?;
            let min = geom.min_bytes(geom.chunk_bytes()).expect("qwen4 min");
            let layout = FamilyLayout {
                open_page: OpenPageRows::NoBmsPages, page_rows: geom.unit_rows as usize, pages: 1024,
                page_bytes: geom.page_bytes as usize, mark_bytes: geom.mark_bytes as usize,
                draft_bytes: 0, draft_page_bytes: 0,
                rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
            };
            let bad = min - MIB;
            let plan_err = host::prefix_quota(geom, Some(bad), 32768, 4, memory.total).unwrap_err().to_string();
            let cli = Cli::parse_from(["serve", "--host-cache-bytes", &bad.to_string()]);
            let serve_err = format!("{:#}", cli.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory)).unwrap_err());
            let needle = format!("HOST_CACHE_BYTES to at least {}", format_host_cache_bytes(min));
            assert!(plan_err.contains(&needle), "{plan_err}");
            assert!(serve_err.contains(&needle), "{serve_err}");
            assert_eq!(host::prefix_quota(geom, Some(min), 32768, 4, memory.total)?.0, min);
            let cli_min = Cli::parse_from(["serve", "--host-cache-bytes", &min.to_string()]);
            assert_eq!(cli_min.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(memory))?.unwrap().bytes, min);
            // Auto on a 1 GiB host disables cleanly in both plan and serve AND retains device-budgeted marks.
            let small_qwen = host::prefix_quota(geom, None, 32768, 4, small_memory.total)?;
            assert_eq!(small_qwen, (0, 0));
            assert!(cli_auto.prefix.resolve_host_config_with(layout, 32768, 4, || Ok(small_memory))?.is_none());
            let cli_off = Cli::parse_from(["serve", "--host-cache-bytes", "0"]);
            assert_eq!(
                cli_auto.prefix.mark_rule_for_host(4, geom, small_memory.total).slots(layout.mark_bytes),
                cli_off.prefix.mark_rule(4).slots(layout.mark_bytes)
            );
        }

        Ok(())
    }
