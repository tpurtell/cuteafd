use anyhow::{Context, Result};
use clap::Parser;
use crate::families::kimi_k3::{admission::*, device::{LaneLayout, NativeScratch}};
use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config;
use cuteafd_loader_placement::placement::*;

fn test_unit(rows: usize, waves: usize, unit: Option<usize>) -> usize {
    cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(rows, waves, unit).unwrap().unit_rows as usize
}

fn inputs(cfg: &KimiK3Config) -> Inputs<'_, 2> {
    use cuteafd_core::memory_layout::{Basis, Category};
    Inputs {
        device_sampling: true,
        vision: None, skip_routed_experts: false, expert_usage: false, cfg,
        resident_weight_limit: ResidentWeights::DEFAULT_LIMIT, core: Default::default(),
        cache_format: cuteafd_core::MlaKvLayout::Bf16,
        gpus: [GpuBudget { capacity_bytes: 96 << 30, reserve_bytes: 2 << 30,
            baseline: Baseline::Measured { free_bytes: 96 << 30 } }; 2],
        devices: [0, 1], peer_access: true, spark_ranks: 6,
        attention: Some(AttentionPlacement::Layers), context: None,
        serving_context: cuteafd_loader_placement::placement::planner::Context::pinned(1 << 20),
        requested_pool: None, state_slots: 2, prefix_marks: 2, rows: 4096, lanes: 2, waves: 2, unit_rows: None,
        lane_layouts: vec![std::array::from_fn(|_| LaneLayout::for_ranks(
            &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap(), 4096, 2048, 1_048_576,
            NativeScratch { kda: 1024, mla: [512, 0, 1024] }, 2).unwrap()); 2],
        fixed: (0..2).map(|rank| Demand::new(rank as u8, Category::Workspace, "native engine buffers", 1 << 20, Basis::Exact)).collect(),
        startup: vec![], pool_bounded: vec![], rtx: None, pmul_host: Vec::new(),
        spark_budget: Some(SparkBudgetInventory {
            load_owners: Vec::new(), rank_budgets: Vec::new(),
            layers: cfg.dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer)).collect(),
            resident: vec![vec![0; cfg.dense.iter().filter(|dense| !**dense).count()]; 6],
            overhead: vec![cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0).unwrap(); 6],
            budget: 112 << 30,
        }),
        draft: None, verify_rows: 0, prefix: None,
    }
}

    #[test]
    fn plan_command_and_live_admission_enforce_the_same_resident_weight_cap() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        let snapshot = tempfile::tempdir()?;
        testing::write_kimi_snapshot(snapshot.path(), true);
        let package = tempfile::tempdir()?;
        let manifest_path = testing::write_kimi_installed_inventory(package.path(), false);
        let manifest = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let config = serde_json::from_slice(&std::fs::read(snapshot.path().join("config.json"))?)?;
        let cfg = KimiK3Config::from_hf(&config)?;
        let globals = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::GlobalLayout::pair(&cfg)?;
        let layers = (0..cfg.layers).map(|layer|
            cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::LayerLayout::pair(&cfg, layer, LayerMode::HeadSplit))
            .collect::<Result<Vec<_>>>()?;
        let arena = cuteafd_loader_kimi_k3::families::kimi_k3::weight_layout::coordinator_arena(0,
            &globals[0], &layers.iter().map(|pair| &pair[0]).collect::<Vec<_>>())?;
        let expected = arena.bytes() as u64;
        for (gib, accepted) in [(80u64, true), (1, false)] {
            let cli = crate::cli::Cli::try_parse_from([
                "cuteafd".into(), "plan".into(), snapshot.path().as_os_str().to_owned(),
                "--layout".into(), "--rtx".into(), "2".into(), "--spark-ranks".into(), "6".into(),
                "--spark-memory-cap".into(), "256GiB".into(),
                "--workspace-manifest".into(), manifest_path.as_os_str().to_owned(),
                "--coordinator-weight-budget-gib".into(), gib.to_string().into(),
                "--attention-placement".into(), "heads".into(), "--rtx-expert-layers".into(), "0".into(),
                "--max-context-tokens".into(), "262144".into(), "--pool-tokens".into(), "262144".into(),
                "--concurrency".into(), "2".into(), "--prefix-slots".into(), "0".into(),
                "--host-cache-bytes".into(), "0".into(), "--prefill-rows".into(), "2048".into(),
                "--prefill-waves".into(), "2".into(), "--mla-kv-cache".into(), "bf16".into(),
                "--speculator".into(), "off".into(), "--vision".into(), "off".into(),
                "--audio".into(), "off".into(), "--require-ready".into(),
            ])?;
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan command") };
            args.coordinator_weight_budget_gib = Some(cli.coordinator_weight_budget_gib.context("global cap")?);
            args.vision = cli.vision.unwrap_or(args.vision);
            args.audio = cli.audio.unwrap_or(args.audio);
            args.memory = cli.memory;
            let planned = crate::commands::plan::run_plan(args);
            let mut i = inputs(&cfg);
            i.resident_weight_limit = ResidentWeights(gib << 30);
            i.attention = Some(AttentionPlacement::Heads);
            i.requested_pool = Some(262144);
            i.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(262144);
            i.prefix_marks = 0;
            i.lanes = 1;
            i.lane_layouts = vec![std::array::from_fn(|_| LaneLayout::new(&cfg, i.rows,
                test_unit(i.rows, i.waves, i.unit_rows), 262144,
                NativeScratch::from_manifest(&manifest).unwrap()).unwrap())];
            let admitted = admit(i);
            if accepted {
                planned?;
                assert_eq!(admitted?.placement.pool_tokens, 262144);
            } else {
                let live_error = admitted.err().context("live admission must refuse the cap")?;
                let typed = live_error.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>()
                    .context("typed live refusal")?;
                assert_eq!(*typed, cuteafd_loader_placement::placement::planner::Refusal::ResidentWeightLimit {
                    gpu: 0, required: expected, limit: gib << 30 });
                let plan_error = planned.expect_err("plan command must refuse the same cap");
                assert!(plan_error.to_string().contains(&typed.to_string()), "{plan_error:#}; {live_error:#}");
            }
        }
        Ok(())
    }
