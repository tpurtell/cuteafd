use super::*;
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use cuteafd_loader_plan::{plan::testing, plan::PlanInput};
use cuteafd_core::memory_layout::MemoryLayout;
#[cfg(test)]
use cuteafd_loader_plan::plan::PlanOptions;
#[cfg(test)]
use cuteafd_core::memory_layout::DeviceKind;

const REVISION: &str = "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423";
const VIEWS: [CoreView; 4] = [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact];

/// The published MC snapshot under `CUTEAFD_DEPLOYMENT_TEST_HF_HOME` (read only).
fn snapshot() -> std::path::PathBuf {
    let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required");
    let snap = std::path::PathBuf::from(home)
        .join("hub/models--wrldsuksgo2mars--ERNIE-5.5-Flash-Preview-EXL3-K4-MC/snapshots").join(REVISION);
    assert!(snap.is_dir(), "missing {}", snap.display());
    snap
}

/// Offline synthetic ERNIE 5.5 Flash snapshot and manifest for the boot-concurrency plan matrix.
pub fn concurrency_matrix_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    use crate::{families::ernie55_flash::execution, families::ernie55_flash::programs, families::ernie55_flash::projections::WeightPlan, families::ernie55_flash::weights, families::ernie55_flash::weights::Storage, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_plan::{plan::testing::t, plan::testing::write_snapshot, plan::testing::Tensor};
    use cuteafd_core::{ExpertGeometry, Exl3RowPolicy};
    use cuteafd_ffi::draft_projection::ProjectionOutput;

    let config = crate::families::ernie55_flash::tests::published();
    let cfg = Ernie55FlashConfig::from_hf(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut source_hash_input = Vec::new();
    source_hash_input.extend_from_slice(include_bytes!("tests.rs"));
    source_hash_input.extend_from_slice(include_bytes!("../../../families/ernie55_flash/weights.rs"));
    source_hash_input.extend_from_slice(&serde_json::to_vec(&config).unwrap());
    testing::snapshot_with_source(dir.path(), "ernie55f-concurrency-matrix-v1", &source_hash_input, |dest| {
        let contract = weights::contract(&cfg);
        let mut tensors: Vec<Tensor> = Vec::with_capacity(
            contract.len() + (cfg.routed_layers().len() + cfg.dspark_stages()) * cfg.experts * 3 * 4,
        );
        for (name, entry) in &contract {
            let dtype = match entry.storage { Storage::Bf16 => "BF16", Storage::F32 => "F32" };
            tensors.push(t(name.clone(), dtype, &entry.shape));
        }
        let mut add_experts = |prefix: String| {
            for expert in 0..cfg.experts {
                for (proj, n, k) in [
                    ("w1", cfg.moe_intermediate, cfg.latent),
                    ("w2", cfg.latent, cfg.moe_intermediate),
                    ("w3", cfg.moe_intermediate, cfg.latent),
                ] {
                    let stem = format!("{prefix}.block_sparse_moe.experts.{expert}.{proj}");
                    tensors.push(t(format!("{stem}.trellis"), "I16", &[k / 16, n / 16, 16 * 4]));
                    tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
                    tensors.push(t(format!("{stem}.svh"), "F16", &[n]));
                    tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
                }
            }
        };
        for layer in cfg.routed_layers() {
            add_experts(format!("model.layers.{layer}"));
        }
        for stage in 0..cfg.dspark_stages() {
            add_experts(format!("model.mtp.{stage}"));
        }
        write_snapshot(dest, &config, &tensors, None);
    });

    let lock: serde_json::Value = serde_json::from_str(include_str!("../../../../../../../third_party/sparkinfer.lock.json")).unwrap();
    let ptrs = |names: &[&str]| names.iter().map(|&n| serde_json::json!({"name": n})).collect::<Vec<_>>();
    let scalars = |kinds: &[u8]| kinds.iter().map(|&k| serde_json::json!({
        "type": match k { b'i' => "int32", b'l' => "int64", b'f' => "float32", _ => unreachable!() }
    })).collect::<Vec<_>>();

    let mut manifest_programs = Vec::new();
    for contract in programs::TARGET_CONTRACTS {
        let cap: u64 = if contract.name == "ernie55f_phase_target" { 1_048_576 } else { 4096 };
        let scratch = if contract.scratch_per_row > 0 {
            serde_json::json!({"scratch": contract.scratch_per_row * cap})
        } else { serde_json::json!({}) };
        manifest_programs.push(serde_json::json!({
            "name": contract.name,
            "pointers": ptrs(contract.pointers),
            "scalars": scalars(contract.scalars),
            "scratch_bytes_at_capacity": scratch,
            "capacity_rows": cap,
            "geometry": serde_json::from_str::<serde_json::Value>(contract.geometry).unwrap(),
        }));
    }
    let mla_stride = cfg.mla_kv_lora_rank + cfg.mla_qk_rope_dim;
    for mla in programs::mla_contracts(KvFormats::DEFAULT.mla, mla_stride).into_iter()
        .chain([programs::hca_query_contract(1).unwrap(), programs::hca_query_contract(2).unwrap()])
    {
        let cap: u64 = if mla.name == "ernie55_mla_phase" { 1_048_576 } else { 4096 };
        let sk: &[u8] = if mla.name == "ernie55_index_select" { b"iii" } else { b"i" };
        let mut geometry = mla.geometry;
        let scratch = if mla.name == "ernie55_index_select" {
            geometry["max_rows"] = serde_json::json!(cap);
            geometry["max_context"] = serde_json::json!(1_048_576);
            let mut map = serde_json::Map::new();
            for (name, per_row) in execution::SELECTOR_SCRATCH {
                map.insert(name.into(), serde_json::json!(per_row as u64 * cap));
            }
            serde_json::Value::Object(map)
        } else if mla.name.starts_with("ernie55_mla_attention_") {
            serde_json::json!({"scratch": execution::MLA_ATTENTION_SCRATCH_PER_ROW as u64 * cap})
        } else { serde_json::json!({}) };
        manifest_programs.push(serde_json::json!({
            "name": mla.name,
            "pointers": ptrs(mla.pointers),
            "scalars": scalars(sk),
            "scratch_bytes_at_capacity": scratch,
            "capacity_rows": cap,
            "geometry": geometry,
        }));
    }
    let cp = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
    let mut bf16_geometries = std::collections::BTreeSet::new();
    for ranks in [1usize, 2] {
        for rank in 0..ranks {
            let plan = WeightPlan::target(&cfg, &cp, rank, ranks, AttentionPlacement::Layers).unwrap();
            for linear in plan.linears.values() {
                let [n, k] = linear.shape;
                bf16_geometries.insert((k, n, linear.partial));
            }
        }
    }
    for (k, n, partial) in bf16_geometries {
        let output = if partial { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
        manifest_programs.push(serde_json::json!({
            "name": output.program_name(k, n),
            "pointers": ptrs(&["x", "w", "out"]),
            "scalars": scalars(b"i"),
            "scratch_bytes_at_capacity": {},
            "capacity_rows": 4096,
            "geometry": {
                "width": k,
                "outputs": n,
                "output_dtype": output.torch_dtype(),
                "reduction": "ordered_k16",
                "tiles_by_rows": [[16, 1, 4, 16, 64, 6]],
            },
        }));
    }
    let manifest = dir.path().join("share/PROGRAMS.json");
    std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
    std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({
        "sparkinfer_revision": lock["revision"],
        "capability": [12, 0],
        "programs": manifest_programs,
    })).unwrap()).unwrap();

    for (tp, intermediate) in [(1usize, cfg.moe_intermediate), (2, cfg.moe_intermediate / 2)] {
        let root = dir.path().join(format!("lib/exl3/exl3-ernie55f-k45-mul1/rtx-tp{tp}"));
        for capacity in Exl3RowPolicy::for_geometry(ExpertGeometry::ERNIE55_FLASH).capacities(4096).unwrap() {
            let path = root.join(format!("m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
                "capacity": capacity, "hidden": cfg.latent, "experts": cfg.experts,
                "intermediate": intermediate, "top_k": cfg.topk,
                "bits": [4, 5], "codebook": "mul1", "activation": "situ",
                "output_dtype": "fp32", "input_format": "bf16",
                "trellis_lut": {"bytes": 4096}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity as u64 * 64, "zero_on_create": false}
                }
            })).unwrap()).unwrap();
        }
    }
    (dir, manifest)
}

#[test]
fn ernie55_flash_cache_geometry_matches_kv_admission() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_placement::{serving_capacity::CacheOptions, serving_capacity::KvPlacement};

    let (dir, _manifest) = concurrency_matrix_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = Model::open(input.checkpoint()).unwrap();

    let report = input.plan(&PlanOptions::default()).unwrap();
    let cache = report.cache_requirements.as_ref().expect("ERNIE cache requirements");
    assert_eq!(cache.checkpoint_max_context_tokens, Some(1_048_576));
    assert_eq!(cache.target_only_layouts.len(), 2);
    assert!(cache.unavailable_layouts.is_empty());

    let one = &cache.target_only_layouts[0];
    assert_eq!(one.logical_unit_rows, 256);
    assert_eq!(one.placement, KvPlacement::SingleDevice);
    assert_eq!(one.ranks.len(), 1);
    assert_eq!(one.ranks[0].persistent_unit_bytes, 6 * 804 * 256 + 37 * 1_728);

    let two = &cache.target_only_layouts[1];
    assert_eq!(two.logical_unit_rows, 256);
    assert_eq!(two.placement, KvPlacement::PartitionedLayers);
    assert_eq!(two.ranks.len(), 2);
    assert_eq!(two.ranks[0].persistent_unit_bytes, 3 * 804 * 256 + 37 * 1_728);
    assert_eq!(two.ranks[1].persistent_unit_bytes, 3 * 804 * 256 + 37 * 1_728);

    let ctx = model.cache_geometry(CacheOptions {
        coordinator_ranks: 2,
        attention_placement: Some(AttentionPlacement::Context),
        ..Default::default()
    }).unwrap().unwrap();
    assert_eq!(ctx.logical_unit_rows, 512);
    assert_eq!(ctx.placement, KvPlacement::PartitionedContext);
    assert_eq!(ctx.ranks[0].persistent_unit_bytes, 6 * 804 * 256 + 2 * 37 * 1_728);
    assert_eq!(ctx.ranks[1].persistent_unit_bytes, 6 * 804 * 256 + 2 * 37 * 1_728);

    assert!(model.cache_geometry(CacheOptions {
        coordinator_ranks: 2,
        attention_placement: Some(AttentionPlacement::Heads),
        ..Default::default()
    }).is_err());
    assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 3, ..Default::default() }).is_err());
    assert!(model.cache_geometry(CacheOptions { native_mtp_layers: 1, ..Default::default() }).is_err());
}

#[test]
#[ignore = "reads the published ERNIE MC checkpoint headers and native program manifest"]
fn installed_ernie55_shared_resident_cap_and_pool_target() -> Result<()> {
    shared_resident_cap_and_pool_target(cuteafd_loader_placement::placement::AttentionPlacement::Layers)
}

#[test]
#[ignore = "requires the published ERNIE MC headers and a native program manifest with Context exports"]
fn installed_ernie55_shared_context_resident_cap_and_pool_target() -> Result<()> {
    shared_resident_cap_and_pool_target(cuteafd_loader_placement::placement::AttentionPlacement::Context)
}

/// Derive the per-rank ceiling from the packed weight arenas startup would allocate
/// for this prefix. Scratch, KV, graph reserves and CUDA rounding are separate owners.
fn shared_resident_cap_and_pool_target(attention: cuteafd_loader_placement::placement::AttentionPlacement) -> Result<()> {
    use crate::families::ernie55_flash::projections::WeightPlan;
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::OnboardSetting, placement::PlacementError};

    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
        .expect("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS is required"));
    for view in VIEWS {
        let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), view)?, crate::FAMILIES)?;
        let checkpoint = input.checkpoint();
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        let routed = cfg.routed_layers();
        let catalog = input.expert_catalog()?.exl3().expect("published K4 expert catalog");
        let layouts: &[_] = match attention {
            AttentionPlacement::Layers => &[(1, 4, 0, 1, 5), (2, 4, 1, 16, 5), (2, 0, 2, 16, routed.len())],
            AttentionPlacement::Context => &[(2, 0, 2, 16, routed.len())],
            AttentionPlacement::Heads => unreachable!("ERNIE has no heads executor"),
        };
        for &(gpus, sparks, draft_world, concurrency, local) in layouts {
            let mut weights = Vec::with_capacity(gpus);
            for rank in 0..gpus {
                let mut bytes = WeightPlan::target(&cfg, checkpoint, rank, gpus, attention)?.arena.bytes() as u64;
                if rank < draft_world {
                    bytes += WeightPlan::draft_with_outer(&cfg, checkpoint, rank, draft_world, catalog,
                        draft_world < gpus)?.arena.bytes() as u64;
                }
                weights.push(bytes);
            }
            for &layer in &routed[..local] {
                let packed = catalog.resident_arena_bytes_all_ranks(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, false)?;
                for (used, added) in weights.iter_mut().zip(packed) { *used += added; }
            }
            let limit = *weights.iter().max().unwrap();
            let mut options = testing::SimCluster::rtx_pro(gpus, sparks).host_gib(256, 256)
                .concurrency(concurrency).manifest(&manifest).plan_options();
            options.attention_placement = Some(attention);
            options.draft_ownership = Some(if draft_world > 0 { DraftOwnership::BundledDspark } else { DraftOwnership::None });
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = if draft_world > 0 { cfg.dspark_stages() } else { 0 };
            layout.tp2_dflash = draft_world == 2;
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            let plan = |cap, onboard| {
                let mut options = options.clone();
                options.coordinator_budget_bytes = cap;
                options.layout.as_mut().unwrap().onboard = Some(onboard);
                input.plan(&options)
            };
            let pinned = plan(limit, OnboardSetting::Layers(local))?;
            assert!(pinned.fits && pinned.placement_supported, "{view} {gpus}/{sparks}: {:?}", pinned.hints);
            assert_eq!(pinned.onboard_layers, Some(local));
            assert_eq!(pinned.attention_placement, attention);
            let memory = pinned.memory_layout.as_ref().unwrap();
            device_fit(memory);
            assert!(memory.pool_tokens >= 2 << 20, "{view} {gpus}/{sparks}: {} tokens", memory.pool_tokens);
            assert_eq!(pinned.spark_expert_layers(), routed[local..].iter().map(|&l| l as u32).collect::<Vec<_>>());
            assert!(memory.devices[..gpus].iter().zip(&weights).all(|(device, &charged)| device.used_bytes() > charged));

            let low = plan(limit - 1, OnboardSetting::Layers(local))?;
            assert!(!low.fits && !low.placement_supported, "{view} {gpus}/{sparks}: admitted below the pinned ceiling");
            assert!(weights.iter().enumerate().any(|(rank, &required)| {
                let reason = PlacementError::ResidentWeightLimit { gpu: rank as u8, required, limit: limit - 1 }.to_string();
                required == limit && low.hints.iter().any(|hint| hint.what.contains(&reason))
            }), "{view} {gpus}/{sparks}: {:?}", low.hints);

            let auto = plan(limit - 1, OnboardSetting::Auto)?;
            if sparks == 0 {
                assert!(!auto.fits && !auto.placement_supported, "all routed weights require an RTX owner");
            } else {
                assert!(auto.fits && auto.placement_supported, "{view} {gpus}/{sparks}: {:?}", auto.hints);
                assert!(auto.onboard_layers.unwrap() < local);
                let memory = auto.memory_layout.as_ref().unwrap();
                device_fit(memory);
                assert!(memory.pool_tokens >= 2 << 20);
            }
            eprintln!("{view} {gpus} RTX/{sparks} Sparks {attention} C{concurrency} draft TP{draft_world}: \
                {local} local layers, {weights:?} resident bytes, {} pool tokens, auto at cap-1 {:?}",
                memory.pool_tokens, auto.onboard_layers);
        }
    }
    Ok(())
}

#[test]
fn ernie55_flash_family_descriptor() {
    let family = crate::FAMILIES.iter().copied().find(|f| f.id() == "ernie55_flash")
        .expect("ernie55_flash is registered");
    assert_eq!(family.runtime(), RuntimeStatus::Serving);
    assert!(matches!(family.decode_lanes(), cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One { .. }));
    assert_eq!(family.decode_rows().max_for_gpus(1), WIDE_DECODE_ROWS);
    assert_eq!(family.decode_rows().max_for_gpus(2), WIDE_DECODE_ROWS);
    assert_eq!(family.decode_rows().native_draft_block, 7);
    assert!(family.optional(Component::Speculator) && family.optional(Component::SpeculatorExpert));
    assert!(!family.optional(Component::RoutedExpert) && !family.optional(Component::Attention));
    assert!(family.eager_expert_header("model.layers.1.block_sparse_moe.experts.0.w1.trellis"));
    assert!(!family.eager_expert_header("model.layers.1.block_sparse_moe.experts.1.w1.trellis"));
    assert_eq!(DraftOwnership::selected("ernie55_flash", "dspark"), DraftOwnership::BundledDspark);
    // Detection is config-only and unique across the registry.
    let checkpoint = Checkpoint { view: None, snapshot: "/model".into(),
        config: crate::families::ernie55_flash::tests::published(), quantize_config: None,
        weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
    assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(&checkpoint)).map(|f| f.id()), Some("ernie55_flash"));
    assert_eq!(crate::FAMILIES.iter().filter(|f| f.detect(&checkpoint)).count(), 1);
}

#[test]
fn tensor_roles_follow_the_reference_contract() {
    let cfg = Ernie55FlashConfig::from_hf(&crate::families::ernie55_flash::tests::published()).unwrap();
    let contract = weights::contract(&cfg);
    // kv_b_proj, embeddings, the head, routers, indexers and mHC never convert in fp8-compact.
    for name in ["model.layers.7.self_attn.kv_b_proj.weight", "lm_head.weight", "model.embed_tokens.weight",
        "model.layers.1.block_sparse_moe.gate.weight", "model.layers.7.self_attn.core_attention.indexer.wq_b.weight",
        "model.layers.1.mlp_hyper_connection.mapping_proj.weight", "model.mtp.markov_head.markov_w1.weight"] {
        assert!(contract.contains_key(name), "{name}");
        assert!(!weights::fp8_role(name).supported, "{name}");
        assert!(weights::core_contract(cuteafd_loader_placement::plan::format::split_stem(name).0).is_none(), "{name}");
    }
    for name in ["model.layers.1.self_attn.linear_q_up_proj.weight", "model.layers.1.self_attn.linear_o_group_proj",
        "model.layers.7.self_attn.kv_a_proj_with_mqa.weight", "model.layers.1.block_sparse_moe.shared_experts.w2.weight"] {
        assert!(weights::fp8_role(name).supported, "{name}");
    }
    // The dSpark drafter core stays native in fp8-compact: never derived, refused if named.
    for name in ["model.mtp.feature_projection.weight", "model.mtp.2.block_sparse_moe.shared_experts.w2.weight",
        "model.mtp.0.self_attn.linear_o_group_proj"] {
        assert!(ERNIE55_FLASH.fp8_native_tensor(&serde_json::Value::Null, name), "{name}");
        assert!(!weights::fp8_role(name).supported, "{name}");
    }
    for stem in ["model.mtp.feature_projection", "model.mtp.0.self_attn.linear_o_group_proj.groups.7"] {
        assert!(weights::core_contract(stem).is_some(), "{stem} is compact-view core");
    }
    assert!(!ERNIE55_FLASH.fp8_native_tensor(&serde_json::Value::Null, "model.layers.1.self_attn.linear_q_up_proj.weight"));
    assert_eq!(weights::fp8_role("model.layers.7.self_attn.kv_a_proj_with_mqa.weight").stored_shape([576, 4096]).unwrap(), [640, 4096]);
    use weights::Share;
    assert_eq!(weights::share(&cfg, "model.layers.14.self_attn.kv_b_proj.weight", 2), Share::Owner(1));
    assert_eq!(weights::share(&cfg, "model.layers.7.self_attn.core_attention.indexer.wk.weight", 2), Share::Owner(0));
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_kv_proj.weight", 2), Share::Replicated);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_q_up_proj.weight", 2), Share::Split);
    // Compact o-groups are whole projections, four per GPU; the native matrix halves by group.
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_o_group_proj.groups.3.trellis", 2), Share::Owner(0));
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_o_group_proj.groups.4.svh", 2), Share::Owner(1));
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_o_group_proj", 2), Share::Split);
    // EXL3 vectors: an output split keeps suh whole, an input split keeps svh whole.
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_q_up_proj.trellis", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_q_up_proj.suh", 2), Share::Replicated);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.linear_q_up_proj.svh", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.o_proj.suh", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.layers.1.self_attn.o_proj.svh", 2), Share::Replicated);
    assert_eq!(weights::share(&cfg, "model.layers.7.self_attn.core_attention.indexer.linear_gate.weight", 2), Share::Optional);
    assert_eq!(weights::share(&cfg, "model.embed_tokens.weight", 2), Share::Split);
    assert_eq!(weights::core_split("model.embed_tokens"), cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input);
    assert_eq!(weights::share(&cfg, "lm_head.weight", 2), Share::Split);
    assert_eq!(weights::share(&cfg, "model.mtp.markov_head.markov_w1.weight", 2), Share::Replicated);
    assert_eq!(weights::share(&cfg, "model.mtp.markov_head.markov_w2.weight", 2), Share::Split);
    for leaf in ["vha_postmix_U", "vha_postmix_V", "core_attention.attn_sink"] {
        assert_eq!(weights::share(&cfg, &format!("model.mtp.0.self_attn.{leaf}"), 2), Share::Split);
    }
    assert_eq!(weights::share(&cfg, "lm_head.weight", 1), Share::Owner(0));
}

fn plan_view(view: CoreView, rtx: usize, sparks: usize) -> cuteafd_loader_plan::plan::PlanReport {
    plan_view_onboard(view, rtx, sparks, None)
}

fn plan_view_onboard(view: CoreView, rtx: usize, sparks: usize, onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>)
    -> cuteafd_loader_plan::plan::PlanReport {
    let selected = CheckpointView::select(&snapshot(), view).unwrap();
    let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected).unwrap(), crate::FAMILIES);
    let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    options.coordinator_budget_bytes = layout.rtx_bytes[0];
    layout.tp2_dflash = rtx == 2;
    layout.workspace_manifest = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
    layout.host_cache_bytes = Some(0);
    layout.decode_graphs = false;
    layout.onboard = onboard;
    input.plan(&options).unwrap()
}

fn gib(bytes: u64) -> f64 { bytes as f64 / (1u64 << 30) as f64 }

/// Every device fits its capacity; returns per-device used GiB.
fn device_fit(layout: &MemoryLayout) -> Vec<(String, f64)> {
    layout.devices.iter().map(|device| {
        assert!(device.used_bytes() <= device.capacity_bytes, "{} over capacity: {:?}", device.name(), device.items);
        (device.name(), gib(device.used_bytes()))
    }).collect()
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_views_classify_every_tensor() {
    for view in VIEWS {
        let selected = CheckpointView::select(&snapshot(), view).unwrap();
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
        let checkpoint = input.checkpoint();
        let model = Model::open(checkpoint).unwrap();
        // kv_b_proj is native BF16 in every view and never converted.
        for layer in model.cfg.mla_layers() {
            let name = format!("model.layers.{layer}.self_attn.kv_b_proj.weight");
            assert_eq!(checkpoint.header(&name).unwrap().dtype, cuteafd_core::DType::Bf16, "{view} {name}");
            assert!(!checkpoint.converts_to_fp8(&name), "{view} {name}");
        }
        let core_bits: std::collections::BTreeSet<_> = model.core.values().map(|p| p.bits).collect();
        match view {
            CoreView::K8Compact => assert_eq!(core_bits, [8].into()),
            CoreView::K6Compact => assert_eq!(core_bits, [6].into()),
            _ => assert!(model.core.is_empty()),
        }
        // The MC manifest's 3,412 compact core members are 853 EXL3 projections
        // (o-groups split 8 ways); the original lists 573 native matrices.
        if view.compact() { assert_eq!(model.core.len(), 853, "{view}"); }
        // fp8-compact converts the target's 539 original core matrices; the 34
        // dSpark drafter core matrices stay at checkpoint precision.
        let converted = checkpoint.view.as_ref().unwrap().fp8_tensors().iter()
            .filter(|name| checkpoint.converts_to_fp8(name)).count();
        assert_eq!(converted, if view == CoreView::Fp8Compact { 539 } else { 0 }, "{view}");
        let drafter = ["model.mtp.feature_projection.weight", "model.mtp.0.self_attn.linear_q_up_proj.weight",
            "model.mtp.1.self_attn.linear_o_group_proj", "model.mtp.2.block_sparse_moe.shared_experts.w2.weight"];
        for name in drafter {
            assert!(!checkpoint.converts_to_fp8(name), "{view} {name}");
            let stem = cuteafd_loader_placement::plan::format::split_stem(name).0;
            if view.compact() {
                // The stored compact views keep their own drafter trellis core.
                let bits = if view == CoreView::K8Compact { 8 } else { 6 };
                let exl3 = stem.strip_suffix(".linear_o_group_proj")
                    .map_or_else(|| stem.to_owned(), |a| format!("{a}.linear_o_group_proj.groups.0"));
                assert_eq!(model.core.get(&exl3).map(|p| p.bits), Some(bits), "{view} {name}");
            } else {
                // original and fp8-compact read the same native BF16 drafter tensor.
                assert_eq!(checkpoint.header(name).unwrap().dtype, cuteafd_core::DType::Bf16, "{view} {name}");
            }
        }
        if view.compact() {
            assert_eq!(model.core.keys().filter(|stem| stem.starts_with("model.mtp.")).count(), 55, "{view}");
        }
        let target = "model.layers.1.self_attn.linear_q_up_proj.weight";
        assert_eq!(checkpoint.converts_to_fp8(target), view == CoreView::Fp8Compact, "{view}");
        assert_eq!(model.expert_bits, 4);
        assert_eq!(model.experts.target.len(), 42);
        assert_eq!(model.experts.draft.len(), 3);
        assert_eq!(model.experts.target_bytes() + 42 * 512 * 3 * 4, 135_820_210_176, "{view}");

        let report = input.plan(&PlanOptions::default()).unwrap();
        assert_eq!(report.family.as_deref(), Some("ernie55_flash"));
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert!(report.config_error.is_none(), "{view}: {:?}", report.config_error);
        assert!(report.unclassified.is_empty(), "{view}: {:?}", report.unclassified);
        for component in &report.components {
            assert_eq!(component.rejected, 0, "{view} {:?}: {:?}", component.component, component.rejections);
        }
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_two_rtx_zero_sparks_fit_each_view() {
    let mut shortfalls = Vec::new();
    for view in VIEWS {
        let report = plan_view(view, 2, 0);
        let layout = report.memory_layout.as_ref().unwrap();
        assert!(!layout.devices.is_empty(), "{view}: {:?}", report.hints);
        let used = device_fit(layout);
        eprintln!("ernie55 2x RTX + 0 Sparks {view}: pool {} tokens, {used:?}", layout.pool_tokens);
        assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
        assert_eq!(report.onboard_layers, Some(42));
        assert!(report.spark_expert_layers().is_empty());
        assert_eq!(report.spark_expert_world(), 0);
        let opts = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 2, ..Default::default() };
        assert!(cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &opts).unwrap().spark_roles.is_empty());
        for rank in &layout.devices {
            assert!(rank.items.iter().any(|i| i.group == "target EXL3 output" && i.bytes > 0));
            assert!(rank.items.iter().any(|i| i.group.starts_with("target EXL3 shared.")));
            assert!(!rank.items.iter().any(|i| i.group.ends_with(".wire")));
        }
        // RFC v2.1 §4: every view, original included, holds at least the 2M-token pool.
        if layout.pool_tokens < 2 << 20 { shortfalls.push((view, layout.pool_tokens)); }
        assert!(report.fits && report.placement_supported);
    }
    assert!(shortfalls.is_empty(), "2M pool shortfalls: {shortfalls:?}");
}

#[test]
#[ignore = "reads the installed ERNIE MC headers and SM120 program manifest"]
fn installed_ernie55_context_admission() -> Result<()> {
    use crate::families::ernie55_flash::KvFormats;
    use cuteafd_loader_placement::placement::AttentionPlacement;
    for view in VIEWS {
        let selected = CheckpointView::select(&snapshot(), view)?;
        let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected)?, crate::FAMILIES);
        let mut options = testing::SimCluster::rtx_pro(2, 0).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
        layout.host_cache_bytes = Some(32 << 30);
        layout.decode_graphs = true;
        layout.native_mtp_layers = 3;
        layout.tp2_dflash = true;
        let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
        for mode in [AttentionPlacement::Layers, AttentionPlacement::Context] {
            options.attention_placement = Some(mode);
            let report = input.plan(&options)?;
            let memory = report.memory_layout.as_ref().unwrap();
            assert!(report.fits && report.placement_supported, "{view} {mode}: {:?}", report.hints);
            assert_eq!(report.attention_placement, mode);
            assert_eq!(report.onboard_layers, Some(42));
            assert!(memory.pool_tokens >= 2 << 20, "{view} {mode}: {}", memory.pool_tokens);
            if mode == AttentionPlacement::Context { assert_eq!(memory.pool_tokens % 512, 0); }
            let used = device_fit(memory);
            eprintln!("ERNIE {view} TP2 {mode}: {} tokens, {used:?}", memory.pool_tokens);
            let amount = |rank: usize, group: &str| memory.devices[rank].items.iter()
                .find(|item| item.group == group).unwrap().bytes;
            let record = KvFormats::DEFAULT.mla.record_bytes() as u64;
            assert_eq!(amount(0, "MLA-DSA records") + amount(1, "MLA-DSA records"), 6 * memory.pool_tokens * record);
            assert_eq!(amount(0, "DSA indexer keys") + amount(1, "DSA indexer keys"), 6 * memory.pool_tokens * 132);
            assert_eq!(amount(0, "HCA compressed pages"), amount(1, "HCA compressed pages"));
            for (rank, device) in memory.devices.iter().enumerate() {
                let weights = crate::families::ernie55_flash::projections::WeightPlan::target(
                    &cfg, input.checkpoint(), rank, 2, mode)?;
                for layer in cfg.mla_layers() {
                    let name = format!("model.layers.{layer}.self_attn.core_attention.softmax_offset");
                    let local = cfg.mla_owner(layer, 2) == Some(rank);
                    assert_eq!(weights.arena.view(&name).map(|v| v.bytes()), local.then_some(128));
                    assert_eq!(weights.arena.view(&format!("{name}.f32")).map(|v| v.bytes()),
                        (local && mode == AttentionPlacement::Context).then_some(256));
                }
                assert_eq!(device.items.iter().filter(|i| i.group == cuteafd_loader_placement::placement::inventory::GRAPH_GROWTH).count(), 1);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_one_rtx_one_to_eight_sparks_fit() {
    for sparks in 1..=8 {
        let report = plan_view(CoreView::K8Compact, 1, sparks);
        let layout = report.memory_layout.as_ref().unwrap();
        assert!(!layout.devices.is_empty(), "{sparks} Sparks: {:?}", report.hints);
        let used = device_fit(layout);
        eprintln!("ernie55 1x RTX + {sparks} Sparks k8: pool {}, onboarded {:?}, {used:?}",
            layout.pool_tokens, report.onboard_layers);
        assert!(layout.pool_tokens >= 2 << 20);
        assert!(report.placement_supported, "{sparks} Spark serving support");
        let ranks = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).count();
        assert_eq!(ranks, sparks);
        let onboarded = report.onboard_layers.unwrap();
        assert!(onboarded > 0 && onboarded < 42, "{onboarded}");
        // The Spark ranks hold exactly the slices of every layer the RTX does not.
        let selected = CheckpointView::select(&snapshot(), CoreView::K8Compact).unwrap();
        let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
        let catalog = input.expert_catalog().unwrap();
        let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config).unwrap();
        let routed = cfg.routed_layers();
        let remote = routed[onboarded..].iter().map(|&layer| layer as u32).collect::<Vec<_>>();
        assert_eq!(report.spark_expert_layers(), remote);
        assert_eq!(report.spark_expert_world(), sparks);
        let opts = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 1, ..Default::default() };
        let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &opts).unwrap();
        assert_eq!(deployment.spark_roles.len(), sparks);
        assert!(deployment.spark_roles.iter().all(|role| role.experts && role.layers == remote));
        let working = cuteafd_loader_placement::placement::SparkWorkingSet { spark_ranks: sparks,
            rtx_layers: routed[..onboarded].to_vec(), spark_layers: routed[onboarded..].to_vec(),
            prefill_lanes: report.prefill_waves.unwrap() };
        assert_eq!((report.prefill_unit_rows, report.prefill_waves), (Some(2752), Some(3)));
        for device in layout.devices.iter().filter(|device| device.kind == DeviceKind::Spark) {
            let rank = device.index as usize;
            let assigned = cuteafd_loader_placement::placement::SparkAssignment::resident_from_catalog(catalog, &working,
                rank, cuteafd_loader_placement::placement::SparkResidentLayout::Exl3 { world: sparks, rank }).unwrap();
            let experts: Vec<_> = device.items.iter().filter(|item|
                item.category == cuteafd_core::memory_layout::Category::Experts).collect();
            assert_eq!(experts.len(), 1);
            assert_eq!(experts[0].bytes, assigned.resident_bytes, "TP{sparks} rank {rank}");
            assert!(device.items.iter().any(|item| item.group == "rdma rings" && item.bytes > 0));
        }
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_spark_only_experts_need_two_sparks() {
    // RTX_EXPERT_LAYERS=0: every routed layer on the Sparks (Spark-scaling cards).
    let zero = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let one = plan_view_onboard(CoreView::K8Compact, 1, 1, zero);
    assert!(!one.fits, "126.49 GiB of routed experts cannot fit one Spark");
    assert!(one.hints.iter().any(|hint| hint.what.contains("memory budget 'spark0'")
        && hint.what.contains("bytes available")), "{:?}", one.hints);
    for sparks in 2..=8 {
        let report = plan_view_onboard(CoreView::K8Compact, 1, sparks, zero);
        let used = device_fit(report.memory_layout.as_ref().unwrap());
        eprintln!("ernie55 1x RTX + {sparks} Sparks k8, RTX_EXPERT_LAYERS=0: {used:?}");
        assert_eq!(report.onboard_layers, Some(0));
    }
}

#[test]
#[ignore = "reads installed selected checkpoint headers and the measured RTX expert package"]
fn installed_ernie55_two_rtx_with_sparks_has_one_lead_link_and_balanced_local_halves() {
    for sparks in [2, 4, 6, 8] {
        for onboard in [0, 7] {
            let report = plan_view_onboard(CoreView::K8Compact, 2, sparks,
                Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(onboard)));
            let layout = report.memory_layout.as_ref().unwrap();
            assert!(report.fits && report.placement_supported, "{sparks} {onboard}: {:?}", report.hints);
            device_fit(layout);
            assert_eq!(report.onboard_layers, Some(onboard));
            assert_eq!(report.spark_expert_layers(), (1+onboard as u32..43).collect::<Vec<_>>());
            assert_eq!(report.spark_expert_world(), sparks);
            let rtx: Vec<_> = layout.devices.iter().filter(|d| d.kind == DeviceKind::Rtx).collect();
            assert!(rtx[0].items.iter().any(|item| item.group == "target SparkLink"));
            assert!(!rtx[1].items.iter().any(|item| item.group == "target SparkLink"));
            let bytes = |d: &cuteafd_core::memory_layout::DeviceLayout| d.items.iter()
                .filter(|item| item.group.starts_with("routed experts (")).map(|item| item.bytes).sum::<u64>();
            assert_eq!(bytes(rtx[0]), bytes(rtx[1]));
            assert_eq!(bytes(rtx[0]) > 0, onboard > 0);
        }
    }
    let resident = plan_view_onboard(CoreView::K8Compact, 2, 4,
        Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(42)));
    assert!(!resident.fits || !resident.placement_supported, "all-local TP2 with requested Sparks must refuse");
    assert!(format!("{:?}", resident.hints).contains("SPARK_COUNT=0"));
}

/// The published manifest's original core minus the dSpark drafter: what fp8-compact converts.
fn manifest_fp8_core() -> std::collections::BTreeSet<String> {
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot().join("cuteafd-mc.json")).unwrap()).unwrap();
    let original = manifest["variants"].as_array().unwrap().iter().find(|v| v["name"] == "original").unwrap();
    original["core_tensors"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_owned())
        .filter(|name| !name.starts_with("model.mtp.")).collect()
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_role_inventories_open_every_view() {
    use cuteafd_loader_plan::{plan::files::required_tensors_with_families, plan::files::ReadRole};
    let expected = manifest_fp8_core();
    assert_eq!(expected.len(), 539);
    for view in VIEWS {
        let selected = CheckpointView::select(&snapshot(), view).unwrap();
        let derived: std::collections::BTreeSet<String> = selected.fp8_tensors().iter().cloned().collect();
        assert_eq!(derived, if view == CoreView::Fp8Compact { expected.clone() } else { Default::default() }, "{view}");
        // A role-only inventory carries every conversion header (classification only, no payload).
        let inventory = Checkpoint::inventory_view(&selected).unwrap();
        for name in &derived {
            assert!(inventory.header(name).is_some(), "{view}: {name} header missing from the role inventory");
            assert!(!inventory.tensors.iter().any(|t| &t.meta.name == name), "{view}: {name} became payload");
        }
        if view == CoreView::Fp8Compact {
            // The conversions the attention/MLP name selection never matched: 37 bare
            // o-group matrices and 84 latent projections.
            let groups = derived.iter().filter(|n| n.ends_with(".self_attn.linear_o_group_proj")).count();
            let latent = derived.iter().filter(|n| n.ends_with("_latent_proj.weight")).count();
            assert_eq!((groups, latent), (37, 84));
        }
        for role in [ReadRole::Coordinator { local_experts: true, speculator: true },
            ReadRole::Coordinator { local_experts: false, speculator: false },
            ReadRole::Spark { rank: 0, world: 2 }, ReadRole::Drafter] {
            let names = required_tensors_with_families(crate::FAMILIES, &inventory, role).unwrap_or_else(|e| panic!("{view} {role:?}: {e:#}"));
            let draft = names.iter().any(|n| n.starts_with("model.mtp."));
            assert_eq!(draft, matches!(role, ReadRole::Drafter | ReadRole::Coordinator { speculator: true, .. }), "{view} {role:?}");
        }
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_tp2_core_residency_matches_trellis_split_arithmetic() {
    use crate::families::ernie55_flash::fit::tensor_charges;
    use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
    for view in [CoreView::K8Compact, CoreView::K6Compact] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot(), view).unwrap()).unwrap();
        let model = Model::open(&checkpoint).unwrap();
        let header = |name: &str| checkpoint.header(name).unwrap_or_else(|| panic!("{name}")).byte_length;
        for (stem, projection) in &model.core {
            let mut ranks = [0u64; 2];
            for member in ["trellis", "suh", "svh"] {
                let name = format!("{stem}.{member}");
                for (rank, bytes) in tensor_charges(&model.cfg, &checkpoint, &name, header(&name), 2).unwrap().into_iter().enumerate() {
                    ranks[rank] += bytes;
                }
            }
            let whole = projection.resident_bytes(1).unwrap();
            match weights::share(&model.cfg, &format!("{stem}.trellis"), 2) {
                // MLA-DSA layers and compact o-groups: whole on one GPU.
                weights::Share::Owner(gpu) => assert_eq!(ranks[gpu], whole, "{view} {stem}"),
                weights::Share::Replicated => assert_eq!(ranks, [whole; 2], "{view} {stem}"),
                share => {
                    // The shared trellis arithmetic: halved payload and split-axis vector, other vector whole.
                    assert!(matches!(projection.split, CoreSplit::Output | CoreSplit::Input), "{view} {stem} {share:?}");
                    assert_eq!(ranks, [projection.resident_bytes(2).unwrap(); 2], "{view} {stem}");
                }
            }
            assert_eq!(ranks.iter().filter(|&&b| b == 0).count(),
                usize::from(matches!(weights::share(&model.cfg, &format!("{stem}.trellis"), 2), weights::Share::Owner(_))), "{view} {stem}");
        }
        if view == CoreView::K8Compact {
            // Review #28's q_up: trellis/2 + whole suh + svh/2.
            let stem = "model.layers.1.self_attn.linear_q_up_proj";
            let per_rank: u64 = ["trellis", "suh", "svh"].iter().map(|m| {
                let name = format!("{stem}.{m}");
                tensor_charges(&model.cfg, &checkpoint, &name, header(&name), 2).unwrap()[0]
            }).sum();
            assert_eq!(per_rank, 16_777_216 + 2_048 + 32_768);
        }
    }
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_onboarding_reserves_a_pinned_pool() {
    let selected = CheckpointView::select(&snapshot(), CoreView::K8Compact).unwrap();
    let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected).unwrap(), crate::FAMILIES);
    let plan = |pool: Option<u64>| {
        let mut options = testing::SimCluster::rtx_pro(1, 2).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = false;
        layout.pool_tokens = pool;
        let report = input.plan(&options).unwrap();
        let layout = report.memory_layout.clone().unwrap();
        assert!(!layout.devices.is_empty(), "{pool:?}: {:?}", report.hints);
        device_fit(&layout);
        (layout.pool_tokens, report.onboard_layers.unwrap())
    };
    let (auto_pool, auto_layers) = plan(None);
    // Above and below the 2M target: onboarding moves with the pin, the pool is exact.
    let (above, above_layers) = plan(Some(4 << 20));
    let (below, below_layers) = plan(Some(1 << 20));
    assert_eq!((above, below), (4 << 20, 1 << 20));
    assert!(above_layers < auto_layers && auto_layers <= below_layers, "{above_layers} {auto_layers} {below_layers}");
    assert!(auto_pool >= 2 << 20);
    eprintln!("ernie55 1x RTX + 2 Sparks pinned pools: auto {auto_pool}/{auto_layers}, 4M/{above_layers}, 1M/{below_layers}");
}

#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_refuses_unplanned_layouts() {
    for (rtx, sparks, needle) in [(1, 0, "one RTX cannot hold")] {
        let report = plan_view(CoreView::K8Compact, rtx, sparks);
        assert!(report.memory_layout.as_ref().unwrap().devices.is_empty());
        assert!(report.hints.iter().any(|h| h.what.contains(needle)), "{rtx}x{sparks}: {:?}", report.hints);
    }
    let mut options = testing::SimCluster::rtx_pro(2, 0).plan_options();
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads);
    let input = testing::BudgetedPlanInput::open_with_families(&snapshot(), crate::FAMILIES).unwrap();
    let report = input.plan(&options).unwrap();
    assert!(report.hints.iter().any(|h| h.what.contains("attention placement heads")), "{:?}", report.hints);
}

#[test]
#[ignore = "requires the installed ERNIE MC snapshot (headers only)"]
fn installed_ernie55_catalog_selects_native_exl3_owners() -> Result<()> {
    for core in VIEWS {
        let view = CheckpointView::select(&snapshot(), core)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, crate::FAMILIES)?;
        assert_eq!(catalog.routed_experts().geometry()?, cuteafd_core::ExpertGeometry::ERNIE55_FLASH, "{core:?}");
        let manifest = catalog.exl3().expect("native EXL3 catalog");
        assert_eq!(manifest.package_name("ernie55f"), "exl3-ernie55f-k45-mul1");
        assert_eq!((manifest.experts.draft_stages, manifest.experts.draft_experts), (3, 512));
        for stage in 0..3 {
            let key = cuteafd_loader_placement::V41Exl3Layer::Dspark(stage);
            let pair = manifest.resident_arena_bytes_all_ranks(key, 2, false)?;
            assert_eq!(pair.len(), 2);
            assert!(pair[0] > 0 && pair[0] == pair[1]);
            for leaf in ["w1", "w3", "w2"] {
                let projection = &manifest.projections[&format!("model.mtp.{stage}.block_sparse_moe.experts.511.{leaf}")];
                assert_eq!(projection.bits, 4);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reads installed selected checkpoint headers and the measured RTX expert package"]
fn installed_ernie55_draft_arena_and_workspace_owners() -> Result<()> {
    use crate::families::ernie55_flash::projections::WeightPlan;
    for view in VIEWS {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot(), view)?)?;
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        let input = testing::BudgetedPlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
        let exl3 = input.expert_catalog()?.exl3().ok_or_else(|| anyhow::anyhow!("missing draft EXL3"))?;
        for (ranks, sparks) in [(1, 2), (2, 0)] {
            let mut options = testing::SimCluster::rtx_pro(ranks, sparks).host_gib(256, 256).plan_options();
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = 3;
            layout.tp2_dflash = ranks == 2;
            layout.workspace_manifest = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            if ranks == 1 { layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)); }
            let report = input.plan(&options)?;
            let solved = report.memory_layout.as_ref().ok_or_else(|| anyhow::anyhow!("draft layout"))?;
            assert_eq!(report.onboard_layers, Some(if ranks == 1 { 0 } else { cfg.routed_layers().len() }),
                "{view} TP{ranks} placement: {:?}", solved.notes);
            for rank in 0..ranks {
                let plan = WeightPlan::draft(&cfg, input.checkpoint(), rank, ranks, exl3)?;
                let lookup = plan.markov_lookup_source.as_ref().unwrap();
                assert_eq!(lookup.rows, 0..256);
                assert_eq!(lookup.cols, 0..201216 * 2);
                assert_eq!(plan.arena.view("model.mtp.markov_head.lookup").unwrap().bytes(), lookup.bytes());
                assert_eq!(plan.tensors["model.mtp.markov_head.markov_w2.weight"].rows,
                    rank * cfg.vocab / ranks..(rank + 1) * cfg.vocab / ranks);
                assert_eq!(plan.mhc_scales.len(), 6);
                let mut expert_end = 0;
                for stage in 0..3 {
                    let region = plan.arena.view(&format!("expert.{stage}")).unwrap();
                    assert_eq!(region.offset(), expert_end);
                    assert_eq!(region.bytes() as u64,
                        exl3.resident_arena_bytes(cuteafd_loader_placement::V41Exl3Layer::Dspark(stage), ranks, rank, false)?);
                    expert_end += region.bytes();
                }
                let items = &solved.devices[rank].items;
                let draft_rows = crate::families::ernie55_flash::fit::DRAFT_EXPERT_ROWS;
                let stages = crate::families::ernie55_flash::fit::draft_stage_arena(&cfg, rank, ranks)?;
                assert_eq!(stages.view("query").unwrap().bytes(), draft_rows * 64 / ranks * 512 * 2);
                assert_eq!(stages.view("ffn_gate").unwrap().bytes(), draft_rows * plan.linears["model.mtp.0.block_sparse_moe.shared_experts.w1"].shape[0] * 2);
                assert_eq!(stages.view("latent_partial").is_some(), ranks == 2);
                assert_eq!(items.iter().find(|i| i.group == "dSpark stage workspace").unwrap().bytes, stages.bytes() as u64);
                let head = crate::families::ernie55_flash::fit::proposal_arena(rank, ranks)?;
                assert_eq!(head.view("logits").unwrap().bytes(), draft_rows * 201216 / ranks * 4);
                assert_eq!(head.view("confidence").is_some(), rank == 0);
                assert_eq!(head.view("peer_choices").is_some(), ranks == 2 && rank == 0);
                assert_eq!(items.iter().find(|i| i.group == "dSpark proposal head").unwrap().bytes, head.bytes() as u64);
                let arena = items.iter().find(|i| i.group == "dSpark weight arena").unwrap().bytes;
                assert_eq!(arena, plan.arena.bytes() as u64);
                let workspace = items.iter().filter(|i| i.group.starts_with("dSpark EXL3 ")).map(|i| i.bytes).sum::<u64>();
                assert!(workspace > 0);
                assert_eq!(items.iter().any(|i| i.group == "dSpark projection scratch"), view.compact());
                eprintln!("{view} TP{ranks} rank {rank}: draft arena {arena} expert regions {expert_end} expert workspace {workspace}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reads installed selected checkpoint headers only"]
fn installed_target_projection_arenas_follow_all_four_views() -> Result<()> {
    use crate::{families::ernie55_flash::projections::WeightPlan, families::ernie55_flash::projections::LinearStorage};
    for view in VIEWS {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot(), view)?)?;
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        for ranks in [1,2] {
            for rank in 0..ranks {
                let plan = WeightPlan::target(&cfg,&checkpoint,rank,ranks,cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
                let groups = (0..8).filter(|g| g*ranks/8 == rank).collect::<Vec<_>>();
                for g in 0..8 {
                    let stem = format!("model.layers.0.self_attn.linear_o_group_proj.groups.{g}");
                    assert_eq!(plan.linears.contains_key(&stem),groups.contains(&g));
                    if let Some(p) = plan.linears.get(&stem) {
                        assert_eq!(p.shape,[1024,4096]); assert!(!p.partial);
                        if let LinearStorage::Bf16(t) = &p.storage { assert_eq!(t.rows,g*1024..(g+1)*1024); }
                    }
                }
                for layer in cfg.mla_layers() {
                    let stem = format!("model.layers.{layer}.self_attn.kv_a_proj_with_mqa");
                    assert_eq!(plan.linears.contains_key(&stem), cfg.mla_owner(layer,ranks)==Some(rank));
                    if let Some(p) = plan.linears.get(&stem) {
                        assert_eq!(p.logical_outputs,576);
                        assert_eq!(p.shape,[if view == CoreView::Original {576} else {640},4096]);
                        assert!(!p.partial);
                        let kvb=format!("model.layers.{layer}.self_attn.kv_b_proj");
                        assert!(plan.absorbed.contains_key(&kvb));
                        assert_eq!(plan.arena.view(&format!("{kvb}.uk")).unwrap().bytes(),64*512*192*2);
                        assert_eq!(plan.arena.view(&format!("{kvb}.uv")).unwrap().bytes(),64*256*512*2);
                    }
                }
                let p = &plan.linears["model.layers.0.self_attn.o_proj"];
                assert_eq!(p.shape,[4096,8192/ranks]); assert_eq!(p.partial,ranks==2);
                assert_eq!(plan.tensors["model.layers.0.self_attn.vha_postmix_U"].bytes(),64/ranks*16*2);
                assert_eq!(plan.tensors["model.layers.0.self_attn.core_attention.attn_sink"].bytes(),64/ranks*4);
                assert!(plan.linears.keys().chain(plan.tensors.keys()).all(|s| !s.starts_with("model.mtp.")));
                assert!(plan.arena.views().values().all(|v| v.offset()%256==0));
                assert_eq!(plan.mhc_scales.len(), 86);
                let scales=&plan.mhc_scales["model.layers.0.self_attention_hyper_connection.scale"];
                assert!(scales.iter().zip(["alpha_pre","alpha_post","alpha_res"]).all(|(t,s)| t.source.ends_with(s)&&t.bytes()==4));
                let charges=crate::families::ernie55_flash::fit::coordinator_weights(&cfg,&checkpoint,ranks,4096,cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
                assert_eq!(charges[rank].target+charges[rank].embedding,plan.arena.bytes() as u64);
                let embedding = &plan.tensors["model.embed_tokens.weight"];
                let columns = cfg.hidden * 2 / ranks;
                assert_eq!(embedding.rows, 0..cfg.vocab);
                assert_eq!(embedding.cols, rank * columns..(rank + 1) * columns);
                if view.compact() {
                    if let Ok(path)=std::env::var("CUTEAFD_ERNIE_E2_MANIFEST") {
                        let manifest:serde_json::Value=serde_json::from_slice(&std::fs::read(path)?)?;
                        let mut tested=std::collections::BTreeSet::new();
                        for linear in plan.linears.values() {
                            let LinearStorage::Trellis(w)=&linear.storage else {continue};
                            let [n,k]=linear.shape;
                            let side=if linear.partial {2}else{1};
                            if tested.insert((k,n,side,w.bits)) {
                                cuteafd_ffi::dense_trellis::validate_package_geometry_bits(&manifest,k,n,side,w.bits,"mul1",4096,
                                    cuteafd_ffi::dense_trellis::TrellisDType::Bf16)?;
                            }
                        }
                        assert!(!tested.is_empty());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reads installed ERNIE checkpoint headers and matching union AOT manifest only"]
fn installed_ernie55_union_active_programs_match_rank_view_and_format() {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::programs::active_programs, families::ernie55_flash::projections::WeightPlan};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use crate::families::ernie55_flash::KvFormats;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    for view in VIEWS {
        let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), view).unwrap(), crate::FAMILIES).unwrap();
        let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config).unwrap();
        for (rtx, sparks) in [(1,2), (2,0)] {
            let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
            let layout = options.layout.as_mut().unwrap();
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            layout.native_mtp_layers = cfg.dspark_stages();
            layout.tp2_dflash = rtx == 2;
            let prefill = prefill_shape(sparks, fit::serving_prefill_limits(true, sparks), PrefillOverrides::default()).unwrap();
            let mut request = fit::eager_request_from_layout(&cfg, view, layout, sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers).unwrap();
            let selected = active_programs(&cfg, &input, &request, Some(&manifest)).unwrap();
            assert_eq!(selected.ranks.len(), rtx);
            assert!(selected.manifest["programs"].as_array().unwrap().len() > selected.ranks[0].names.len());
            if view == CoreView::K8Compact && rtx == 1 {
                use crate::families::ernie55_flash::kv::mla_program_names;
                use cuteafd_core::PhysicalKvLayout;
                use std::collections::BTreeSet;
                let stride = WeightPlan::target(&cfg, input.checkpoint(), 0, rtx, request.attention).unwrap().mla_stride().unwrap();
                let defaults: BTreeSet<_> = mla_program_names(request.formats.mla, stride).into();
                let original: BTreeSet<_> = selected.ranks[0].names.iter().cloned().collect();
                for &format in cuteafd_core::MlaKvLayout::ALL {
                    let mut alternate = request.clone();
                    alternate.formats.mla = format;
                    let chosen = active_programs(&cfg, &input, &alternate, Some(&manifest)).unwrap();
                    let new: BTreeSet<_> = mla_program_names(format, stride).into();
                    let expected: BTreeSet<_> = original.difference(&defaults).cloned().chain(new).collect();
                    assert_eq!(chosen.ranks[0].names.iter().cloned().collect::<BTreeSet<_>>(), expected, "{format}");
                }
                // A selected malformed ABI fails during CPU admission, not
                // only after the engine has loaded its code and weights.
                let mut malformed = (*selected.manifest).clone();
                malformed["programs"].as_array_mut().unwrap().iter_mut()
                    .find(|entry| entry["name"] == "ernie55f_mhc_head").unwrap()["geometry"]["hidden"] = 0.into();
                let mut file = tempfile::NamedTempFile::new().unwrap();
                serde_json::to_writer(file.as_file_mut(), &malformed).unwrap();
                let error = active_programs(&cfg, &input, &request, Some(file.path())).err().unwrap();
                assert!(error.to_string().contains("ernie55f_mhc_head"), "{error:#}");
            }
            if matches!(view, CoreView::Original | CoreView::Fp8Compact) && rtx == 2 {
                // Original and FP8 compact retain the BF16 three-tap FC.
                // A stale 128-row export must fail CPU admission for the
                // actual wide draft intake, rather than later in Ready.
                assert_eq!(request.stage_rows, fit::TP2_DRAFT_UNIT_ROWS);
                let mut stale = (*selected.manifest).clone();
                let entry = stale["programs"].as_array_mut().unwrap().iter_mut()
                    .find(|entry| entry["name"] == "draft_bf16_k12288_n4096").unwrap();
                assert_eq!(entry["capacity_rows"], fit::MAX_UNIT_ROWS);
                entry["capacity_rows"] = fit::DRAFT_TAP_ROWS.into();
                let mut file = tempfile::NamedTempFile::new().unwrap();
                serde_json::to_writer(file.as_file_mut(), &stale).unwrap();
                let error = active_programs(&cfg, &input, &request, Some(file.path())).err().unwrap();
                assert!(format!("{error:#}").contains("startup requires 2048 rows, exported max_rows=128"), "{error:#}");
            }
            request.drafter = false;
            let target = active_programs(&cfg, &input, &request, Some(&manifest)).unwrap();
            for (rank, set) in selected.ranks.iter().enumerate() {
                let names = &set.names;
                let has = |name: &str| names.iter().any(|n| n == name);
                let heads = 64 / rtx;
                assert!(has(&format!("ernie55f_hca{heads}")));
                assert!(!has(&format!("ernie55f_hca{}", 96-heads)));
                let plan = WeightPlan::target(&cfg, input.checkpoint(), rank, rtx, request.attention).unwrap();
                for name in crate::families::ernie55_flash::kv::mla_program_names(request.formats.mla, plan.mla_stride().unwrap()) {
                    assert!(has(&name), "{view}, {rtx}/{rank}, missing {name}");
                }
                assert!(target.ranks[rank].names.iter().all(|n| has(n)));
                assert!(names.len() > target.ranks[rank].names.len(), "{view}, {rtx}/{rank}: draft selection must add projections");
                assert!(!names.iter().any(|n| n.starts_with("glm") || n.starts_with("qwen")));
                assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
                eprintln!("{view} {rtx}/{rank} {} programs (target {}), estimated module bytes {}", names.len(), target.ranks[rank].names.len(), set.module_bytes());
            }
        }
    }
}

/// Wider single intake units with the bundled dSpark (one pinned wave):
/// every candidate fits min and max through the shared planner fit, charges
/// taps for the whole unit, and a device sized for the 128-row unit refuses
/// the wider ones.
#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_wide_dspark_units_fit_and_refuse() -> Result<()> {
    use cuteafd_loader_placement::placement::OnboardSetting;
    let selected = CheckpointView::select(&snapshot(), CoreView::K8Compact)?;
    let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected)?, crate::FAMILIES);
    let plan = |rtx: usize, sparks: usize, rows: u64, cap: Option<u64>, pinned: Option<(u64, usize)>| {
        let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = false;
        layout.native_mtp_layers = 3;
        layout.prefill_rows = rows;
        layout.prefill_lanes = 1;
        if let Some(cap) = cap { layout.rtx_bytes = vec![cap; rtx]; }
        if let Some((pool, layers)) = pinned {
            layout.pool_tokens = Some(pool);
            layout.onboard = Some(OnboardSetting::Layers(layers));
        }
        input.plan(&options).unwrap()
    };
    let item = |layout: &MemoryLayout, rank: usize, group: &str| layout.devices[rank].items.iter()
        .filter(|i| i.group == group).map(|i| i.bytes).sum::<u64>();
    for (rtx, sparks) in [(1, 2), (2, 0)] {
        let mut narrow = None;
        for rows in [128u64, 512, 1024, 2048, 2752, 4096] {
            let report = plan(rtx, sparks, rows, None, None);
            let layout = report.memory_layout.as_ref().unwrap();
            assert!(!layout.devices.is_empty() && report.fits && report.placement_supported,
                "{rtx}x{sparks} {rows}: {:?}", report.hints);
            assert_eq!((report.prefill_unit_rows, report.prefill_waves), (Some(rows), Some(1)));
            let used = device_fit(layout);
            for rank in 0..rtx {
                assert_eq!(item(layout, rank, "dSpark tap and KV staging"),
                    crate::families::ernie55_flash::fit::draft_context_arena(rank, rows as usize, 1, 16)?.bytes() as u64);
            }
            eprintln!("ernie55 {rtx}x RTX + {sparks} Sparks k8 dSpark unit {rows}: pool {} onboarded {:?} taps {} swa {} {used:?}",
                layout.pool_tokens, report.onboard_layers, item(layout, 0, "dSpark tap and KV staging"),
                item(layout, 0, "HCA SWA unit staging"));
            narrow.get_or_insert((layout.pool_tokens, report.onboard_layers.unwrap()));
        }
        // Fixed pool and layers: the cap that holds the 128-row unit refuses 4096.
        let (pool, layers) = narrow.unwrap();
        let fixed = plan(rtx, sparks, 128, None, Some((pool, layers)));
        let fixed_layout = fixed.memory_layout.as_ref().unwrap();
        let cap = fixed_layout.devices.iter().filter(|d| d.kind == DeviceKind::Rtx)
            .map(|d| d.used_bytes()).max().unwrap() + (64 << 20);
        let fits = plan(rtx, sparks, 128, Some(cap), Some((pool, layers)));
        assert!(fits.fits && !fits.memory_layout.as_ref().unwrap().devices.is_empty(), "{:?}", fits.hints);
        let wide = plan(rtx, sparks, 4096, Some(cap), Some((pool, layers)));
        assert!(!wide.fits || wide.memory_layout.as_ref().unwrap().devices.is_empty(),
            "{rtx}x{sparks}: 4096-row unit fit a 128-row cap");
        eprintln!("ernie55 {rtx}x{sparks} refused 4096 at {cap} B: {:?}", wide.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
    }
    Ok(())
}

/// Min on the shared prefill contract: three waves of the reserve unit with
/// or without the drafter. The planner's layout equals the solve of the
/// request the serve path builds, and every per-wave owner in it equals the
/// physical layout startup allocates: ordinary slots, tap slots, ordered H2D
/// staging, SparkLink return slots and Spark worker executions. Prints the
/// coordinator ledger beside the one-wave shapes. Max keeps one unit.
#[test]
#[ignore = "reads the installed wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC snapshot via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
fn installed_ernie55_min_three_waves_planner_equals_startup_owners() -> Result<()> {
    use crate::{families::ernie55_flash::execution, families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let selected = CheckpointView::select(&snapshot(), CoreView::K8Compact)?;
    let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected)?, crate::FAMILIES);
    // The allocating startup solves from its own opened view of the same checkpoint.
    let startup = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(startup.checkpoint())?;
    let manifest: Option<std::path::PathBuf> = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
    let group = |device: &cuteafd_core::memory_layout::DeviceLayout, name: &str|
        device.items.iter().filter(|i| i.group == name).map(|i| i.bytes).sum::<u64>();
    // (rtx, sparks, drafter, pinned shape, expected shape)
    let arms: [(usize, usize, bool, Option<(u64, u64)>, (u64, u64)); 11] = [
        (1, 2, true, Some((128, 1)), (128, 1)), (1, 2, true, Some((2752, 1)), (2752, 1)),
        (1, 2, true, None, (2752, 3)), (1, 2, false, None, (2752, 3)),
        (1, 2, true, Some((128, 3)), (128, 3)), (1, 2, true, Some((2048, 4)), (2048, 4)),
        (2, 0, true, None, (2048, 1)), (2, 0, false, None, (4096, 1)),
        (1, 4, true, None, (2752, 3)), (2, 4, true, None, (2752, 3)),
        (2, 4, true, Some((128, 1)), (128, 1)),
    ];
    for (rtx, sparks, drafter, pinned, expected) in arms {
        let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = manifest.clone();
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = false;
        layout.native_mtp_layers = if drafter { 3 } else { 0 };
        layout.tp2_dflash = drafter && rtx == 2 && !(sparks == 4 && pinned.is_some());
        if rtx == 2 && sparks > 0 { layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(12)); }
        // Fixed budgets and serving settings, so the planner and the request agree by construction only.
        layout.rtx_bytes = vec![101_375_541_248; rtx];
        layout.spark_bytes = 0;
        layout.spark_rank_bytes = vec![123_651_461_120; sparks];
        layout.concurrency = 16;
        layout.mimo_prefix_entries = 20;
        layout.mimo_prefix_mark_bytes = 2 << 30;
        if let Some((rows, waves)) = pinned {
            layout.prefill_rows = rows;
            layout.prefill_lanes = waves;
        }
        // The serve path: the launch flags through the shared shape rule.
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(drafter, sparks), PrefillOverrides {
            unit_rows: pinned.map(|p| p.0), waves: pinned.map(|p| p.1), ..Default::default() })?;
        assert_eq!((prefill.unit_rows, prefill.waves), expected, "{rtx}x{sparks} drafter={drafter} {pinned:?}");
        let report = input.plan(&options)?;
        let planned = report.memory_layout.as_ref().unwrap();
        assert!(!planned.devices.is_empty() && report.fits && report.placement_supported,
            "{rtx}x{sparks} drafter={drafter} {pinned:?}: {:?}", report.hints);
        assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
            (Some(prefill.unit_rows), Some(prefill.waves), Some(prefill.span_rows)));
        let request = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, options.layout.as_ref().unwrap(),
            sparks, report.decode_rows, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
        assert_eq!((request.prefill_waves, request.stage_rows as u64), (prefill.waves, prefill.unit_rows.max(u64::from(report.decode_rows))));
        let solved = fit::solve(&cfg, &startup, &inventory, &request, manifest.as_deref()).map_err(anyhow::Error::msg)?;
        // Planner == startup solve, every device and item.
        assert_eq!(serde_json::to_value(&planned.devices)?, serde_json::to_value(&solved.devices)?);
        assert_eq!((planned.pool_tokens, report.onboard_layers), (solved.pool_tokens, Some(solved.onboarded)));
        assert!(solved.pool_tokens >= 2 << 20, "{rtx}x{sparks} {expected:?}: pool {}", solved.pool_tokens);
        device_fit(planned);
        let (rows, waves) = (request.stage_rows, prefill.waves as usize);
        for (rank, target) in solved.target_ranks.iter().enumerate() {
            let device = &solved.devices[rank];
            let work = target.workspace;
            // Ordinary slots: one physical unit layout per wave, nothing else replicated.
            assert_eq!((work.ordinary_slots, work.ordinary), (waves, execution::ordinary_unit_layout(rows, rtx)?.bytes()));
            assert_eq!(group(device, "target ordinary units"), (work.ordinary * waves) as u64);
            assert_eq!(group(device, "target section workspace"), work.attention as u64);
            assert_eq!(solved.target_pinned[rank], execution::ordered_h2d_pinned_bytes(rows, target.context,
                fit::coordinator_weights(&cfg, startup.checkpoint(), rtx, rows, request.attention)?[rank].mla_stride, rtx, waves, target.cache.slots, false, None)?);
            if let Some(draft) = solved.draft_ranks.get(rank) {
                assert_eq!((draft.tap_rows, draft.tap_slots), (rows.max(fit::DRAFT_TAP_ROWS), waves));
                assert_eq!(draft.context, fit::draft_context_arena(rank, draft.tap_rows, waves, draft.state_slots)?);
                assert_eq!(group(device, "dSpark tap and KV staging"), draft.context.bytes() as u64);
            } else {
                assert_eq!(group(device, "dSpark tap and KV staging"), 0);
            }
        }
        match &solved.spark {
            Some(spark) => {
                // Spark admission and exchange slot counts follow the same waves.
                assert_eq!(spark.working.prefill_lanes, prefill.waves);
                assert_eq!(usize::from(spark.executions.prefill.buffered_units), waves);
                let link = spark.link()?;
                let geometry = link.geometry();
                assert_eq!((geometry.intake.waves, geometry.intake.rows), (waves, u64::from(spark.executions.capacity())));
                assert!(spark.executions.capacity() as usize >= rows);
                assert_eq!(group(&solved.devices[0], "target SparkLink"),
                    *link.envelope().get(&cuteafd_loader_placement::placement::planner::Location::coordinator(0)).unwrap());
            }
            None => assert_eq!((sparks, waves), (0, 1)),
        }
        let rtx0 = &solved.devices[0];
        eprintln!("ernie55 ledger {rtx}x RTX + {sparks} Sparks k8 dspark={drafter} unit {rows} x {waves}: pool {} onboarded {} \
            rtx0 used {} ordinary {} section {} taps {} swa-stage {} link {} target-exl3 {} spark0 used {}",
            solved.pool_tokens, solved.onboarded, rtx0.used_bytes(), group(rtx0, "target ordinary units"),
            group(rtx0, "target section workspace"), group(rtx0, "dSpark tap and KV staging"),
            group(rtx0, "HCA SWA unit staging"), group(rtx0, "target SparkLink"),
            rtx0.items.iter().filter(|i| i.group.starts_with("target EXL3 ")).map(|i| i.bytes).sum::<u64>(),
            solved.devices.iter().find(|d| d.kind == DeviceKind::Spark).map_or(0, |d| d.used_bytes()));
    }
    // Refusals: no second unit without Sparks, no fourth 2752-row wave, no fifth wave.
    for (rtx, sparks, rows, waves) in [(2, 0, 0, 2), (1, 2, 2752, 4), (1, 2, 4096, 3), (1, 2, 64, 5)] {
        let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = manifest.clone();
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = false;
        layout.native_mtp_layers = 3;
        layout.prefill_rows = rows;
        layout.prefill_lanes = waves;
        let report = input.plan(&options)?;
        assert!(!report.fits || !report.placement_supported
            || report.memory_layout.as_ref().is_none_or(|layout| layout.devices.is_empty()),
            "{rtx}x{sparks} {rows}x{waves} was planned");
    }
    Ok(())
}

#[test]
#[ignore = "requires the installed ERNIE MC snapshot and native manifest, headers only"]
fn installed_ernie55_whole_lead_dspark_has_full_outer_and_two_rollback_owners() -> anyhow::Result<()> {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats, families::ernie55_flash::projections::WeightPlan};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), CoreView::K8Compact)?, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    let catalog = input.expert_catalog()?.exl3().unwrap();
    let outer = WeightPlan::draft_with_outer(&cfg, input.checkpoint(), 0, 1, catalog, true)?;
    let shared = WeightPlan::draft(&cfg, input.checkpoint(), 0, 1, catalog)?;
    for name in ["model.embed_tokens.weight", "lm_head.weight"] {
        assert_eq!(outer.tensors[name].bytes(), cfg.vocab * cfg.hidden * 2);
        assert!(shared.tensors.get(name).is_none());
        assert_eq!(outer.arena.view(name).unwrap().bytes(), cfg.vocab * cfg.hidden * 2);
    }
    let mut options = testing::SimCluster::rtx_pro(2, 4).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.native_mtp_layers = cfg.dspark_stages();
    layout.tp2_dflash = false;
    layout.host_cache_bytes = Some(0);
    layout.decode_graphs = false;
    layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(12));
    layout.workspace_manifest = Some(manifest.clone());
    let prefill = prefill_shape(4, fit::serving_prefill_limits(true, 4), PrefillOverrides::default())?;
    let request = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, 4, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let solved = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
    assert_eq!(solved.draft_ranks.len(), 1);
    assert!(solved.draft_ranks[0].whole_outer);
    assert_eq!(solved.draft_ranks[0].arena, outer.arena);
    assert_eq!(solved.deferred_ranks.len(), 2);
    assert_eq!(solved.target_ranks[0].cache.kv.dspark_stages, 3);
    assert_eq!(solved.target_ranks[1].cache.kv.dspark_stages, 0);
    assert!(solved.devices[1].items.iter().any(|item| item.group == "deferred HCA verify"));
    assert!(!solved.devices[1].items.iter().any(|item| item.category == cuteafd_core::memory_layout::Category::Drafter));
    assert!(solved.devices.iter().all(|d| d.used_bytes() <= d.capacity_bytes));

    // This layout can bind different TP packages for target and draft.
    let persistent = |tp| -> Result<bool> {
        let root = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(
            input.expert_catalog()?, Some(&manifest), tp)?;
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("m1/v41_exl3.json"))?)?;
        Ok(m["mul1_routed_decode"] == true)
    };
    let mut remote = request.clone();
    remote.onboard = cuteafd_loader_placement::placement::Onboard::Layers(0);
    let remote = fit::solve(&cfg, &input, &inventory, &remote, Some(&manifest)).map_err(anyhow::Error::msg)?;
    for fit in [&solved, &remote] {
        let warns = |owner: &str| fit.decode_warnings.iter().any(|w| w.cell.contains(owner));
        assert_eq!(warns("owner=target tp=2"), fit.onboarded > 0 && persistent(2)?);
        assert_eq!(warns("owner=dspark tp=1"), persistent(1)?);
    }
    Ok(())
}

#[test]
#[ignore = "reads the installed ERNIE MC checkpoint and native manifest"]
fn installed_ernie55_staged_host_headroom_constrains_auto_context() -> Result<()> {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), CoreView::K8Compact)?, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    let mut options = testing::SimCluster::rtx_pro(2, 0).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![96 << 30; 2];
    layout.host_cache_bytes = None;
    layout.concurrency = 1;
    layout.native_mtp_layers = 3;
    layout.tp2_dflash = true;
    layout.decode_graphs = false;
    let prefill = prefill_shape(0, fit::serving_prefill_limits(true, 0), PrefillOverrides::default())?;
    let mut request = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, 0, 1, prefill,
        KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
    request.host_mapping = fit::HostMapping::for_staging();
    cuteafd_core::memory_policy::MemoryPolicy { kv_min: Some(256), ..Default::default() }.scoped(|| -> Result<()> {
        let solve = |r: &fit::FitRequest| fit::solve(&cfg, &input, &inventory, r, Some(&manifest)).map_err(anyhow::Error::msg);
        let initial = solve(&request)?;
        let budget = initial.host_cache_bytes - initial.host_geometry.chunk_bytes();
        request.host_mapping.limit_host_payload(budget)?;
        let bounded = solve(&request)?;
        assert!(bounded.served_context < initial.served_context && bounded.host_cache_bytes <= budget);
        assert!(bounded.measured_host_mapping.is_none());
        request.pool.context = cuteafd_loader_placement::placement::planner::Context::pinned(initial.served_context);
        assert!(solve(&request).is_err(), "an explicit context must pay for its full host payload");
        eprintln!("retained host headroom {budget} B: context {} -> {}, payload {} -> {}",
            initial.served_context, bounded.served_context, initial.host_cache_bytes, bounded.host_cache_bytes);
        Ok(())
    })
}

#[test]
#[ignore = "reads the installed ERNIE MC checkpoint and native manifest; replays measured startup preweight"]
fn installed_ernie55_four_spark_exact_physical_fit() -> Result<()> {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), CoreView::K8Compact)?, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    let mut options = testing::SimCluster::rtx_pro(1, 4).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![101_970_345_984];
    layout.spark_rank_bytes = vec![123_651_461_120; 4];
    layout.host_memory = Some((197_356_040_192, 155_091_763_200));
    // The measured stock C16 launch used a fixed 64-slot physical bank and
    // resolved a 32 GiB host quota. Retain those physical inputs for this
    // replay; C16's new state-bank fit is a separate unmeasured layout.
    layout.host_cache_bytes = Some(32 << 30);
    layout.native_mtp_layers = 3;
    layout.decode_graphs = false;
    layout.concurrency = 64;
    layout.workspace_manifest = Some(manifest.clone());
    let prefill = prefill_shape(4, fit::serving_prefill_limits(true, 4), PrefillOverrides::default())?;
    let request = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, 4, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?
        .record_preweight(vec![fit::Preweight { total: 101_970_345_984, free: 101_970_345_984 - 687_079_424,
            modules: 92_274_688 }])?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let solved = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
    let rtx = &solved.devices[0];
    assert_eq!(solved.host_cache_bytes, 32 << 30);
    let owner = |group: &str| rtx.items.iter().filter(|item| item.group == group).collect::<Vec<_>>();
    let mapping = owner("retained host mapping page tables");
    assert_eq!(mapping.len(), 1);
    assert_eq!(mapping[0].bytes, 64 << 20);
    let tail = owner(cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP);
    assert_eq!(tail.len(), 1);
    assert!(tail[0].bytes > 0);
    assert!(solved.pool_tokens >= 2 << 20);
    // A different prefix can fit a different pool. Hold the admitted owners
    // fixed and ask the shared planner for the very next physical unit.
    let mut next = request.clone();
    next.onboard = cuteafd_loader_placement::placement::Onboard::Layers(solved.onboarded);
    next.pool.requested = Some(solved.pool_tokens + solved.target_ranks[0].cache.kv.pool_unit_tokens());
    assert!(fit::solve(&cfg, &input, &inventory, &next, Some(&manifest)).is_err());
    // A logical cap below the sampled physical total must still count the
    // actual CUDA occupancy, host mapping, native workspaces and backing tails.
    // Pin both decisions, remove only policy headroom, and cross by one byte.
    cuteafd_core::memory_policy::MemoryPolicy { gpu_reserve: Some(0), ..Default::default() }.scoped(|| -> Result<()> {
        let mut exact = request.clone();
        exact.pool.requested = Some(solved.pool_tokens);
        exact.onboard = cuteafd_loader_placement::placement::Onboard::Layers(solved.onboarded);
        let headroom = exact.reserve.iter().map(|item| item.bytes).sum::<u64>();
        exact.reserve = cuteafd_loader_placement::placement::reserve::gpu_item("ernie55_flash");
        exact.gpu_bytes[0] = rtx.used_bytes() - headroom;
        assert!(exact.gpu_bytes[0] < exact.preweight.as_ref().unwrap()[0].total);
        let at = fit::solve(&cfg, &input, &inventory, &exact, Some(&manifest)).map_err(anyhow::Error::msg)?;
        assert_eq!(at.devices[0].used_bytes(), exact.gpu_bytes[0]);
        exact.gpu_bytes[0] -= 1;
        assert!(fit::solve(&cfg, &input, &inventory, &exact, Some(&manifest)).is_err());
        Ok(())
    })?;
    assert!(rtx.used_bytes() <= rtx.capacity_bytes);
    eprintln!("ERNIE physical fit: pool {} onboard={} map={} granularity={} used={} cap={}",
        solved.pool_tokens, solved.onboarded, mapping[0].bytes, tail[0].bytes, rtx.used_bytes(), rtx.capacity_bytes);
    layout.concurrency = 16;
    layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(solved.onboarded));
    let sized = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, 4, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?
        .record_preweight(request.preweight.clone().unwrap())?;
    let sized_fit = fit::solve(&cfg, &input, &inventory, &sized, Some(&manifest)).map_err(anyhow::Error::msg)?;
    assert_eq!(sized_fit.target_ranks[0].cache.slots, 16);
    assert_eq!(sized_fit.host_cache_bytes, solved.host_cache_bytes);
    assert!(sized_fit.pool_tokens >= solved.pool_tokens);
    assert!(sized_fit.devices[0].used_bytes() <= sized_fit.devices[0].capacity_bytes);
    eprintln!("ERNIE sized-bank modeled fit: pool {} onboard={} used={} (not live)",
        sized_fit.pool_tokens, sized_fit.onboarded, sized_fit.devices[0].used_bytes());
    Ok(())
}

/// Real checkpoint headers, fixed pool/onboarding/rows and the same allocating
/// fit; measure logical owner extents, not CUDA physical consumption.
#[test]
#[ignore = "reads installed ERNIE K8 headers and native program manifest"]
fn installed_ernie55_sized_state_slot_owner_matrix() -> Result<()> {
    use crate::{families::ernie55_flash::execution, families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_placement::placement::OnboardSetting;
    let selected = CheckpointView::select(&snapshot(), CoreView::K8Compact)?;
    let input = PlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    let group = |device: &cuteafd_core::memory_layout::DeviceLayout, name: &str|
        device.items.iter().filter(|i| i.group == name).map(|i| i.bytes).sum::<u64>();
    for (rtx, sparks, draft_world, layers) in [(1,4,1,12), (2,0,2,42), (2,4,1,12), (2,4,0,12)] {
        let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = Some(manifest.clone());
        layout.native_mtp_layers = if draft_world > 0 { 3 } else { 0 };
        layout.tp2_dflash = draft_world == 2;
        layout.decode_graphs = false;
        layout.onboard = Some(OnboardSetting::Layers(layers));
        layout.pool_tokens = Some(2 << 20);
        layout.context_tokens = 32768;
        layout.prefill_rows = 128;
        layout.prefill_lanes = 1;
        layout.mimo_prefix_entries = 20;
        layout.mimo_prefix_mark_bytes = 2 << 30;
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(draft_world > 0, sparks),
            PrefillOverrides { unit_rows: Some(128), waves: Some(1), ..Default::default() })?;
        for host in [0, 4 << 30] {
            layout.host_cache_bytes = Some(host);
            let mut baseline = None;
            for c in [64, 32, 17, 16, 4, 1] {
                layout.concurrency = c;
                let request = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout,
                    sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
                let capacity = cuteafd_core::serving_capacity::CapacityPolicy {
                    concurrency: u32::try_from(c)?, ..Default::default()
                };
                assert_eq!(request.state_slots as u32, capacity.state_slots()?);
                let mut mismatched = layout.clone();
                mismatched.state_slots = Some(if c == 64 { 1 } else { 64 });
                assert!(fit::eager_request_from_layout(&cfg, CoreView::K8Compact, &mismatched,
                    sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers).is_err());
                assert_eq!(request.draft_world(), draft_world);
                assert_eq!((request.decode_rows, request.stage_rows, request.prefill_waves), (64, 128, 1));
                let solved = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
                assert_eq!(solved.draft_ranks.len(), draft_world);
                assert_eq!(solved.deferred_ranks.len(), if draft_world > 0 { rtx } else { 0 });
                assert_eq!((solved.pool_tokens, solved.onboarded), (2 << 20, layers));
                for (rank, target) in solved.target_ranks.iter().enumerate() {
                    let cache = target.cache;
                    let device = &solved.devices[rank];
                    assert_eq!(cache.slots, c as usize);
                    assert_eq!(cache.marks, request.prefix_mark_slots);
                    if host > 0 { assert_eq!(cache.marks, 2); }
                    let k = cache.kv;
                    assert_eq!(group(device, "HCA SWA-128 rings"), c*k.swa_ring_bytes());
                    assert_eq!(group(device, "HCA compressor pending planes"), c*k.pending_bytes());
                    assert_eq!(group(device, "dSpark context rings"), c*k.dspark_ring_bytes());
                    assert_eq!(group(device, "exact prefix marks"), cache.snapshot_bytes());
                    let stride = fit::coordinator_weights(&cfg, input.checkpoint(), rtx, 128, request.attention)?[rank].mla_stride;
                    let section = execution::SectionLayout::new(128, target.context, stride, rtx, c as usize)?;
                    let old_section = execution::SectionLayout::new(128, target.context, stride, rtx, 64)?;
                    assert_eq!(target.workspace.attention, section.backing.bytes());
                    let page_delta = old_section.backing.bytes() - section.backing.bytes();
                    assert_eq!(page_delta, (64-c as usize)*target.context.div_ceil(256)*4);
                    assert_eq!(solved.target_pinned[rank], execution::ordered_h2d_pinned_bytes(
                        128, target.context, stride, rtx, 1, c as usize, false, None)?);
                    assert_eq!(target.workspace.ordinary_slots, 1);
                    if let Some(draft) = solved.draft_ranks.get(rank) {
                        assert_eq!(draft.state_slots, c as usize);
                        assert_eq!(draft.tap_slots, 1);
                        assert_eq!(draft.rings.bytes() as u64, c*k.dspark_ring_bytes());
                        assert_eq!(draft.write_descriptor_pinned, c as usize*24);
                        assert_eq!(draft.context.view("write_descriptors").unwrap().bytes(), c as usize*24);
                        assert_eq!(draft.context, fit::draft_context_arena(rank, 128, 1, c as usize)?);
                        assert_eq!(draft.whole_outer, rtx == 2 && draft_world == 1);
                    }
                    let state = c*k.slot_bytes();
                    let page = section.backing.view("pages").unwrap().bytes() as u64;
                    let desc = solved.draft_ranks.get(rank).map_or(0, |d| d.context.bytes() as u64);
                    let current = (state, page, desc, target.workspace.ordinary, cache.marks);
                    if let Some(old) = baseline.as_ref().map(|v: &Vec<_>| v[rank]) {
                        let (old_state, old_page, old_desc, old_ordinary, _old_marks) = old;
                        assert_eq!(old_state-state, (64-c)*k.slot_bytes());
                        assert_eq!(old_page-page, page_delta as u64);
                        assert_eq!(old_ordinary, current.3);
                        if let Some(draft) = solved.draft_ranks.get(rank) {
                            let old_context = fit::draft_context_arena(rank, 128, 1, 64)?;
                            assert_eq!(old_desc-desc, (old_context.bytes()-draft.context.bytes()) as u64);
                        }
                    }
                    eprintln!("slots={c} RTX={rtx} Sparks={sparks} draft_world={draft_world} host={host} rank={rank} state={state} pages={page} draft_context={desc} marks={} ordinary={} total={}",
                        cache.marks, current.3, device.used_bytes());
                }
                if c == 64 {
                    baseline = Some(solved.target_ranks.iter().enumerate().map(|(rank, target)| {
                        let stride = fit::coordinator_weights(&cfg, input.checkpoint(), rtx, 128, request.attention).unwrap()[rank].mla_stride;
                        let section = execution::SectionLayout::new(128, target.context, stride, rtx, 64).unwrap();
                        (64*target.cache.kv.slot_bytes(), section.backing.view("pages").unwrap().bytes() as u64,
                            solved.draft_ranks.get(rank).map_or(0, |d| d.context.bytes() as u64), target.workspace.ordinary, target.cache.marks)
                    }).collect::<Vec<_>>());
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "reads the installed ERNIE MC headers and SM120 program manifest"]
fn installed_ernie55_local_shared_request_pool() -> Result<()> {
    use crate::families::ernie55_flash::{fit, KvFormats};
    use cuteafd_loader_placement::{placement::planner::{SM120_SHARED_REQUEST_BYTES, SUB_MIB_POOL_GROUP},
        serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides}};
    // K8 TP2 Ready ledger, two state marks and both dSpark ranks resident (#794).
    let view = CoreView::K8Compact;
    let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), view)?, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").unwrap());
    let mut options = testing::SimCluster::rtx_pro(2, 0).host_gib(256, 256).plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.workspace_manifest = Some(manifest.clone());
    layout.native_mtp_layers = 3;
    layout.tp2_dflash = true;
    layout.pool_tokens = Some(2 << 20);
    layout.host_cache_bytes = Some(32 << 30);
    layout.concurrency = 16;
    layout.prefix_slots = Some(2);
    let prefill = prefill_shape(0, fit::serving_prefill_limits(true, 0),
        PrefillOverrides { unit_rows: Some(2048), ..Default::default() })?;
    let request = fit::eager_request_from_layout(&cfg, view, layout, 0, 64, prefill, KvFormats::DEFAULT,
        cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
    let solved = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
    for (gpu, (requested, tail)) in [(3_426_624, 767_680), (2_694_720, 1_499_584)].into_iter().enumerate() {
        let small: u64 = solved.physical_backings[gpu].iter().flat_map(|owner| &owner.requests)
            .filter(|&&bytes| bytes <= SM120_SHARED_REQUEST_BYTES).sum();
        assert_eq!(small, requested, "GPU {gpu}");
        let name = format!("{SUB_MIB_POOL_GROUP}/gpu{gpu}");
        let charges: Vec<_> = solved.devices[gpu].items.iter().filter(|item| item.group == name)
            .map(|item| item.bytes).collect();
        assert_eq!(charges, [tail], "GPU {gpu}");
    }
    Ok(())
}

#[test]
#[ignore = "reads the installed ERNIE MC headers; replays the header context and module forecast as a pre-weight sample"]
fn installed_ernie55_pre_weight_sample_is_one_owner_per_rank() -> Result<()> {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Lifetime, placement::planner::Location};
    use cuteafd_loader_placement::placement::sampled_baseline;
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    let input = PlanInput::open_view_with_families(&CheckpointView::select(&snapshot(), CoreView::K8Compact)?, crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest: Option<std::path::PathBuf> = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").map(Into::into);
    for (rtx, sparks) in [(2usize, 0usize), (1, 2)] {
        let mut options = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.workspace_manifest = manifest.clone();
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = false;
        layout.native_mtp_layers = 0;
        layout.rtx_bytes = vec![101_375_541_248; rtx];
        layout.spark_bytes = 0;
        layout.spark_rank_bytes = vec![123_651_461_120; sparks];
        layout.concurrency = 16;
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(false, sparks), PrefillOverrides::default())?;
        let header = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, sparks, layout.decode_rows,
            prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
        let solve = |request: &fit::FitRequest| fit::solve(&cfg, &input, &inventory, request, manifest.as_deref())
            .map_err(anyhow::Error::msg);
        let planned = solve(&header)?;
        let samples = planned.devices.iter().filter(|device| device.kind == DeviceKind::Rtx).map(|device| {
            let group = |name: &str| device.items.iter().filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>();
            let (context, modules) = (group("CUDA context"), group("selected program modules"));
            assert!(context > 0 && modules > 0);
            fit::Preweight { total: device.capacity_bytes, free: device.capacity_bytes - context - modules, modules }
        }).collect::<Vec<_>>();
        assert_eq!(samples.len(), rtx);
        let request = header.clone().record_preweight(samples.clone())?;
        let prepared = fit::prepare_fit(&cfg, &input, &inventory, &request, manifest.as_deref())?;
        let admitted = crate::placement::families::ernie55_flash::admit(&cfg, &input, &request, &prepared)?;
        let owners = admitted.solved.facts.allowances.iter()
            .filter(|owner| sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
        assert_eq!(owners.len(), rtx, "{rtx}x{sparks}: {owners:?}");
        for (rank, sample) in samples.iter().enumerate() {
            let owner = owners.iter().filter(|owner| owner.location == Location::coordinator(rank as u8)).collect::<Vec<_>>();
            assert_eq!(owner.len(), 1, "{rtx}x{sparks} rank {rank}");
            assert_eq!((owner[0].bytes, owner[0].lifetime, owner[0].assumed),
                (sample.total - sample.free, Lifetime::RESIDENT, false));
            assert!(matches!(admitted.solved.budgets[rank].baseline, Baseline::Forecast { occupied: 0, assumed: false, .. }));
        }
        // fit::solve also proves each rank's planner charge equals its census, which names the sample once.
        let measured = solve(&request)?;
        assert_eq!((measured.pool_tokens, measured.onboarded, measured.served_context),
            (planned.pool_tokens, planned.onboarded, planned.served_context), "{rtx}x{sparks}");
        assert_eq!(measured.devices.iter().map(|device| device.used_bytes()).collect::<Vec<_>>(),
            planned.devices.iter().map(|device| device.used_bytes()).collect::<Vec<_>>(), "{rtx}x{sparks}");
    }
    Ok(())
}

#[test]
fn ernie55_flash_wide_decode_128_refuses_narrow_manifest_in_planner_and_active_programs() -> Result<()> {
    use crate::{families::ernie55_flash::execution, families::ernie55_flash::fit, families::ernie55_flash::programs, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};

    let (dir, narrow_manifest) = concurrency_matrix_snapshot();
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;

    let ptrs = |names: &[&str]| names.iter().map(|&n| serde_json::json!({"name": n})).collect::<Vec<_>>();
    let scalars = |kinds: &[u8]| kinds.iter().map(|&k| serde_json::json!({
        "type": match k { b'i' => "int32", b'l' => "int64", b'f' => "float32", _ => unreachable!() }
    })).collect::<Vec<_>>();
    let mut wide_doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&narrow_manifest)?)?;
    {
        let entries = wide_doc["programs"].as_array_mut().unwrap();
        for contract in programs::WIDE_TARGET_CONTRACTS {
            let cap = 128u64;
            let scratch = if contract.scratch_per_row > 0 {
                serde_json::json!({"scratch": contract.scratch_per_row * cap})
            } else {
                serde_json::json!({})
            };
            entries.push(serde_json::json!({
                "name": contract.name,
                "pointers": ptrs(contract.pointers),
                "scalars": scalars(contract.scalars),
                "scratch_bytes_at_capacity": scratch,
                "capacity_rows": cap,
                "geometry": serde_json::from_str::<serde_json::Value>(contract.geometry)?,
            }));
        }
        for mla in programs::wide_mla_contracts(KvFormats::DEFAULT.mla)
            .into_iter()
            .chain(programs::context_contracts(KvFormats::DEFAULT.mla))
            .chain(programs::wide_context_contracts(KvFormats::DEFAULT.mla))
        {
            let base = mla.name.strip_suffix("_m128").unwrap_or(mla.name.as_str());
            let cap: u64 = if mla.name.ends_with("_m128") {
                128
            } else if mla.name.starts_with("ernie55_context_")
                && !matches!(mla.name.as_str(), "ernie55_context_scatter" | "ernie55_context_gather")
            {
                64
            } else {
                4096
            };
            let sk: &[u8] = match base {
                "ernie55_context_score" => b"iiiii",
                "ernie55_context_fold" => b"iiii",
                "ernie55_context_scatter" | "ernie55_context_gather" => b"ii",
                "ernie55_index_select" => b"iii",
                _ => b"i",
            };
            let mut geometry = mla.geometry;
            let scratch = if base == "ernie55_index_select" {
                geometry["max_rows"] = serde_json::json!(cap);
                geometry["max_context"] = serde_json::json!(1_048_576);
                let mut map = serde_json::Map::new();
                for (name, per_row) in execution::SELECTOR_SCRATCH {
                    map.insert(name.into(), serde_json::json!(per_row as u64 * cap));
                }
                serde_json::Value::Object(map)
            } else if base.starts_with("ernie55_mla_attention_") || base.starts_with("ernie55_context_partial_") {
                serde_json::json!({"scratch": execution::MLA_ATTENTION_SCRATCH_PER_ROW as u64 * cap})
            } else {
                serde_json::json!({})
            };
            entries.push(serde_json::json!({
                "name": mla.name,
                "pointers": ptrs(mla.pointers),
                "scalars": scalars(sk),
                "scratch_bytes_at_capacity": scratch,
                "capacity_rows": cap,
                "geometry": geometry,
            }));
        }
    }
    let wide_manifest = dir.path().join("share/PROGRAMS-wide.json");
    std::fs::write(&wide_manifest, serde_json::to_vec(&wide_doc)?)?;

    for (rtx, sparks, attention, expected_missing) in [
        (1usize, 4usize, AttentionPlacement::Layers, "ernie55f_hca64_m128"),
        (2, 0, AttentionPlacement::Layers, "ernie55f_hca32_m128"),
        (2, 0, AttentionPlacement::Context, "ernie55f_hca32_m128"),
    ] {
        let make_req = |decode_rows: u32, manifest_path: &std::path::Path| -> Result<fit::FitRequest> {
            let mut opts = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
            let layout = opts.layout.as_mut().unwrap();
            layout.workspace_manifest = Some(manifest_path.to_path_buf());
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            layout.native_mtp_layers = 0;
            layout.decode_rows = decode_rows;
            layout.concurrency = 16;
            let prefill = prefill_shape(sparks, fit::serving_prefill_limits(false, sparks), PrefillOverrides::default())?;
            fit::eager_request_from_layout(
                &cfg,
                CoreView::Original,
                layout,
                sparks,
                decode_rows,
                prefill,
                KvFormats::DEFAULT,
                attention,
            )
        };

        // 1. Narrow (m64-only) manifest accepted at decode_rows=64 (Layers) and refused at decode_rows=128
        // identically by active_programs (serve startup) and fit::solve (planner).
        if attention == AttentionPlacement::Layers {
            let req64 = make_req(64, &narrow_manifest)?;
            programs::active_programs(&cfg, &input, &req64, Some(&narrow_manifest))?;
            fit::solve(&cfg, &input, &inventory, &req64, Some(&narrow_manifest)).map_err(anyhow::Error::msg)?;
        }

        let req128_narrow = make_req(128, &narrow_manifest)?;
        let active_err = programs::active_programs(&cfg, &input, &req128_narrow, Some(&narrow_manifest))
            .err()
            .expect("narrow manifest must fail closed in active_programs at decode_rows=128");
        assert!(format!("{active_err:#}").contains(expected_missing), "{active_err:#}");
        let fit_err = fit::solve(&cfg, &input, &inventory, &req128_narrow, Some(&narrow_manifest))
            .err()
            .expect("narrow manifest must fail closed in fit::solve at decode_rows=128");
        assert!(fit_err.contains(expected_missing), "{fit_err}");

        // 2. Complete wide manifest admitted at decode_rows=128 by both active_programs and fit::solve.
        let req128_wide = make_req(128, &wide_manifest)?;
        let active = programs::active_programs(&cfg, &input, &req128_wide, Some(&wide_manifest))?;
        assert!(active.ranks[0].names.iter().any(|n| n == expected_missing));
        assert!(active.ranks[0].names.iter().any(|n| n == "ernie55_index_select_m128"));
        assert!(active.ranks[0].names.iter().any(|n| n == &format!("ernie55_mla_attention_{}_m128", KvFormats::DEFAULT.mla.program_tag())));
        if attention == AttentionPlacement::Context {
            assert!(active.ranks[0].names.iter().any(|n| n == &format!("ernie55_context_partial_{}_m128", KvFormats::DEFAULT.mla.program_tag())));
        }
        fit::solve(&cfg, &input, &inventory, &req128_wide, Some(&wide_manifest)).map_err(anyhow::Error::msg)?;

        // 3. Dropping each required wide symbol individually fails closed.
        let mut required = vec![
            expected_missing.to_string(),
            "ernie55_index_select_m128".to_string(),
            format!("ernie55_mla_attention_{}_m128", KvFormats::DEFAULT.mla.program_tag()),
        ];
        if attention == AttentionPlacement::Context {
            required.push("ernie55_context_score_m128".to_string());
            required.push("ernie55_context_fold_m128".to_string());
            required.push(format!("ernie55_context_partial_{}_m128", KvFormats::DEFAULT.mla.program_tag()));
        }
        for sym in required {
            let mut stripped = wide_doc.clone();
            stripped["programs"]
                .as_array_mut()
                .unwrap()
                .retain(|e| e["name"].as_str() != Some(sym.as_str()));
            let stripped_path = dir.path().join(format!("share/PROGRAMS-no-{sym}.json"));
            std::fs::write(&stripped_path, serde_json::to_vec(&stripped)?)?;
            let req = make_req(128, &stripped_path)?;
            let err = programs::active_programs(&cfg, &input, &req, Some(&stripped_path))
                .err()
                .expect(&format!("dropping {sym} must fail closed for rtx={rtx} {attention:?}"));
            assert!(format!("{err:#}").contains(&sym), "expected {sym} in {err:#}");
        }
    }
    Ok(())
}

/// Regression for #801 Review #2864 B1: when ERNIE serve caps retained host
/// slabs via `host_mapping.limit_host_payload`, the pinned `PhysicalAllowance`
/// `"retained prefix host slabs"` must NOT trigger an automatic `Sm120Portable`
/// `DriverPageTables` row on top of `"retained host mapping page tables"`, and
/// non-override plans must stay byte-for-byte identical to the uncapped plan.
#[test]
fn ernie55_retained_prefix_host_slabs_are_not_double_charged_for_page_tables() -> Result<()> {
    use crate::{families::ernie55_flash::fit, families::ernie55_flash::KvFormats};
    use cuteafd_loader_placement::{placement::planner::Location, placement::AttentionPlacement};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};

    let (dir, manifest) = concurrency_matrix_snapshot();
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;

    for (rtx, sparks) in [(1usize, 2usize), (2, 0)] {
        let mut opts = testing::SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = opts.layout.as_mut().unwrap();
        layout.workspace_manifest = Some(manifest.clone());
        layout.host_cache_bytes = Some(4 << 30);
        layout.decode_graphs = false;
        layout.native_mtp_layers = 0;
        layout.decode_rows = 64;
        layout.concurrency = 16;
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(false, sparks), PrefillOverrides::default())?;
        let unconstrained = fit::eager_request_from_layout(
            &cfg, CoreView::Original, layout, sparks, 64, prefill, KvFormats::DEFAULT, AttentionPlacement::Layers,
        )?;
        let mut constrained = unconstrained.clone();
        constrained.host_mapping = fit::HostMapping::for_staging();
        // Above the 4 GiB host quota so the pinned PhysicalAllowance branch fires
        // without reducing the host payload, proving zero extra GPU page-table charge.
        constrained.host_mapping.limit_host_payload(16 << 30)?;

        let prepared = fit::prepare_fit(&cfg, &input, &inventory, &constrained, Some(&manifest))?;
        let admitted = crate::placement::families::ernie55_flash::admit(&cfg, &input, &constrained, &prepared)?;
        assert!(admitted.solved.facts.allowances.iter().any(|a|
            a.location == Location::PINNED && a.source == "retained prefix host slabs" && a.bytes > 0),
            "{rtx}x{sparks}: expected pinned PhysicalAllowance for retained prefix host slabs");
        assert!(!admitted.solved.facts.driver_page_tables.iter().any(|m|
            m.backing == "retained prefix host slabs"),
            "{rtx}x{sparks}: retained prefix host slabs must not generate a duplicate DriverPageTables row");
        for gpu in 0..rtx {
            let mappings: Vec<_> = admitted.solved.facts.allowances.iter()
                .filter(|a| a.location == Location::coordinator(gpu as u8)
                    && a.source == "retained host mapping page tables")
                .collect();
            assert_eq!(mappings.len(), 1, "{rtx}x{sparks} gpu{gpu}: expected single retained host mapping charge");
            assert!(mappings[0].bytes > 0);
        }

        // Non-override fit::solve reconciles planner vs executor exact byte totals and matches uncapped byte-for-byte.
        let fit_unconstrained = fit::solve(&cfg, &input, &inventory, &unconstrained, Some(&manifest))
            .map_err(anyhow::Error::msg)?;
        let fit_constrained = fit::solve(&cfg, &input, &inventory, &constrained, Some(&manifest))
            .map_err(anyhow::Error::msg)?;
        assert_eq!(fit_constrained.pool_tokens, fit_unconstrained.pool_tokens, "{rtx}x{sparks}");
        assert_eq!(fit_constrained.onboarded, fit_unconstrained.onboarded, "{rtx}x{sparks}");
        assert_eq!(
            fit_constrained.devices.iter().map(|d| d.used_bytes()).collect::<Vec<_>>(),
            fit_unconstrained.devices.iter().map(|d| d.used_bytes()).collect::<Vec<_>>(),
            "{rtx}x{sparks}: non-override GPU totals must remain unchanged"
        );
    }
    Ok(())
}

#[test]
fn installed_ernie55_mul1_prefill_target_only() -> anyhow::Result<()> {
    use crate::families::ernie55_flash::projections::{TargetPrefill, WeightPlan};
    use cuteafd_loader_placement::formats::mul1_prefill::{COUNTERS, Precision, ROUTE_MIN_ROWS, SCRATCH};
    use cuteafd_loader_placement::placement::AttentionPlacement;

    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?,
    )?;
    let mut missing = manifest.clone();
    missing["programs"] = serde_json::json!([]);
    let rows = ROUTE_MIN_ROWS;
    let decode = 128;
    for view in [CoreView::K8Compact, CoreView::K6Compact] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot(), view)?)?;
        let cfg = Model::open(&checkpoint)?.cfg;
        let target = |ranks| WeightPlan::target(&cfg, &checkpoint, 0, ranks, AttentionPlacement::Layers);
        let plan = target(1)?;
        let config = TargetPrefill { sms: 188, precision: Precision::A8 };
        assert!(target(2)?.prefill_layout(config, rows).is_err());
        let a8 = plan.prefill_layout(config, rows)?;
        let a16 = plan.prefill_layout(TargetPrefill { precision: Precision::A16, ..config }, rows)?;
        assert_eq!(a8.chain_rows(decode), decode);
        assert_eq!(a16.chain_rows(decode), rows);
        assert_eq!(a8.receipts()?.map(|(name, _)| name), [SCRATCH, COUNTERS]);
        assert!(plan.projection_scratch(a8.chain_rows(decode))?.unwrap().packed_bytes()?
            < plan.projection_scratch(a16.chain_rows(decode))?.unwrap().packed_bytes()?);
        for &matrix in &a8.owner().matrices {
            assert!(a8.owner().runs(matrix, 1));
            assert!(!a16.owner().runs(matrix, 1));
            assert_eq!(a16.owner().runs(matrix, rows), matrix.n >= matrix.k);
        }
        for route in [&a8, &a16] {
            assert!(!route.program_names(&manifest)?.is_empty());
            assert!(!plan.selected_projection_programs_for_rows(&manifest, route.chain_rows(decode), decode)?.is_empty());
        }
        assert!(a8.program_names(&missing).is_err());
    }
    Ok(())
}

#[test]
fn ernie55_flash_persistent_decode_follows_admitted_programs() -> Result<()> {
    use crate::families::ernie55_flash::{fit, KvFormats};
    use cuteafd_loader_placement::{placement::AttentionPlacement, serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides}};

    let (dir, manifest) = concurrency_matrix_snapshot();
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let mut opts = testing::SimCluster::rtx_pro(2, 0).host_gib(256, 256).plan_options();
    let layout = opts.layout.as_mut().unwrap();
    layout.workspace_manifest = Some(manifest.clone());
    layout.host_cache_bytes = Some(0);
    layout.decode_graphs = false;
    layout.native_mtp_layers = 0;
    let prefill = prefill_shape(0, fit::serving_prefill_limits(false, 0), PrefillOverrides::default())?;
    let request = fit::eager_request_from_layout(&cfg, CoreView::Original, layout, 0, 64, prefill,
        KvFormats::DEFAULT, AttentionPlacement::Layers)?;
    let solve = || fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg);
    let ordinary = solve()?;
    assert!(ordinary.decode_warnings.is_empty());

    let mark = |capacity: u32| -> Result<()> {
        let path = dir.path().join(format!("lib/exl3/exl3-ernie55f-k45-mul1/rtx-tp2/m{capacity}/v41_exl3.json"));
        let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        m["mul1_routed_decode"] = true.into();
        m["decode_capacity"] = (capacity <= 128).into();
        std::fs::write(path, serde_json::to_vec(&m)?)?;
        Ok(())
    };
    mark(1)?;
    assert!(solve().unwrap_err().to_string().contains("inconsistent persistent MUL1 decode"));
    for capacity in [16, 80, 128] { mark(capacity)?; }
    let selected = solve()?;
    assert_eq!(selected.devices, ordinary.devices);
    let [warning] = selected.decode_warnings.as_slice() else { panic!("expected one target warning") };
    assert!(warning.cell.contains("owner=target tp=2"));
    assert!(selected.notes.contains(&warning.format()));
    mark(256)?;
    assert!(solve().unwrap_err().to_string().contains("inconsistent persistent MUL1 decode"));
    Ok(())
}
