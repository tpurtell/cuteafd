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
                "glm54" => {
                    use cuteafd_loader_glm54::families::glm54::{testing as package, Catalog};
                    package::write_experts(dir.path(), |_| "fq3");
                    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(),
                        cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
                    let catalog = Catalog::open(&view)?;
                    let programs = dir.path().join("programs");
                    std::fs::create_dir(&programs)?;
                    options.workspace_manifest = Some(package::install(&programs, &catalog.cfg, catalog.routed_programs(&view)?, |_| 1 << 20));
                    options.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES];
                    options.context_tokens = 32768;
                    options.glm5_drafter_disabled = true;
                    placement = ExpertPlacement::from_spark_ranks(2);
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
                let planned = if matches!(adapter.id(), "glm5_flash" | "muse_glimmer" | "qwen4_moe") {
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
                        // `QwenEncoders::extend` prices `qwen.encoder.*.media` at `Lifetime::TARGET`
                        // (`PostTargetKv..Growth`), absent at `Phase::Load` and identical in `host_ledger`.
                        assert_eq!(owned(Phase::Load), zero_owned(Phase::Load),
                            "media cache must not exist during Load");
                        for phase in [Phase::PostTargetKv, Phase::Warmup, Phase::Ready, Phase::Growth] {
                            assert_eq!(owned(phase) - zero_owned(phase), runtime);
                        }
                        let host_items = report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                            .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>();
                        assert_eq!(host_items, runtime, "qwen4_moe host_ledger and phase_ledger must agree");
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
        assert_eq!(covered, std::collections::BTreeSet::from(["glm54", "glm5_flash", "mimo_v2", "muse_glimmer", "muse_spark", "qwen4", "qwen4_moe"]));
        assert!(!cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41.media_cache_headroom());
        Ok(())
    }
