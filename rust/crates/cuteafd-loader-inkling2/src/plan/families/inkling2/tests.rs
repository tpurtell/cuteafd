use super::*;
use cuteafd_loader_plan::{plan, plan::testing, plan::PlanOptions};

/// Pool facts from the family's real per-rank page geometry.
fn pool_facts(cfg: &crate::families::inkling2::Inkling2Config,
    modes: &[cuteafd_loader_placement::placement::LayerMode], page_rows: u64, cards: &[u64],
    context: impl Into<cuteafd_loader_placement::placement::planner::Context>, requested: Option<u64>)
    -> cuteafd_loader_placement::placement::PoolFacts {
    let units = crate::families::inkling2::admission::pool_memory(cfg,
        cuteafd_core::GqaRowServingLayout::Bf16, modes, page_rows, cards)
        .iter().map(|memory| memory.bytes_per_unit).collect::<Vec<_>>();
    cuteafd_loader_plan::plan::testing::pool_facts(cards, context, requested, page_rows, &units)
}

/// Which routed-expert storage the fixture writes.
#[derive(Clone, Copy, PartialEq)]
enum Fixture { Mxfp8, Mixed, Exl3 }

/// A four-layer release-shaped snapshot (layers 0..3 local, layer 3 global so
/// both attention kinds, both conv kinds and a three-vector residual query
/// appear). Expert storage follows `fixture` per layer, as the three target
/// checkpoints store them.
fn fixture(kind: Fixture) -> (tempfile::TempDir, serde_json::Value, Vec<testing::Tensor>) {
    fixture_with_experts(kind, 4, 2)
}
fn fixture_with_experts(kind: Fixture, experts: usize, topk: usize) -> (tempfile::TempDir, serde_json::Value, Vec<testing::Tensor>) {
    fixture_with_geometry(kind,experts,topk,false)
}
fn fixture_with_geometry(kind: Fixture, experts: usize, topk: usize, full:bool) -> (tempfile::TempDir, serde_json::Value, Vec<testing::Tensor>) {
    let dir = tempfile::tempdir().unwrap();
    let mut small = crate::families::inkling2::config::tests::release_config();
    if !full {
        small["text_config"]["num_hidden_layers"] = 4.into();
        small["text_config"]["local_layer_ids"] = serde_json::json!([0, 1, 2]);
        small["text_config"]["n_layers_per_attn_res_block"] = 2.into();
        small["mtp_config"]["target_layer_ids"] = serde_json::json!([1,4]);
    }
    small["text_config"]["n_routed_experts"] = experts.into();
    small["text_config"]["num_experts_per_tok"] = topk.into();
    let c = Inkling2Config::from_hf(&small).unwrap();
    let (h, d, v, e, i, k) = (c.hidden, c.head_dim, c.vocab_size, c.experts, c.intermediate, c.sconv_kernel);
    let mut tensors = Vec::new();
    let mut plain = |name: String, dtype: &'static str, shape: Vec<usize>| tensors.push((name, dtype, shape));
    plain(format!("{TEXT}embed.weight"), "BF16", vec![v, h]);
    plain(format!("{TEXT}unembed.weight"), "BF16", vec![v, h]);
    plain(format!("{TEXT}embed_norm.weight"), "BF16", vec![h]);
    plain(format!("{TEXT}norm.weight"), "BF16", vec![h]);
    plain(format!("{TEXT}attn_res.output_query"), "F32", vec![h]);
    for layer in 0..c.layers {
        let local = c.local[layer];
        let p = format!("{TEXT}layers.{layer}.");
        for (name, n, kk) in [("wq_du", c.heads * d, h), ("wr_du", c.heads * c.d_rel, h), ("wk_dv", c.kv_heads * d, h),
            ("wv_dv", c.kv_heads * d, h), ("gate_attn", c.heads * d, h), ("attn_sink_proj", c.heads, h), ("wo_ud", h, c.heads * d)] {
            plain(format!("{p}attn.{name}.weight"), "BF16", vec![n, kk]);
        }
        plain(format!("{p}attn.q_l2_clip.scale"), "BF16", vec![c.heads, d]);
        plain(format!("{p}attn.rel_l2_clip.scale"), "BF16", vec![c.heads, c.d_rel]);
        plain(format!("{p}attn.rel_logits_proj.proj"), "BF16", vec![c.d_rel, if local { c.window } else { c.rel_extent }]);
        for name in ["k", "v"] {
            if local { plain(format!("{p}attn.{name}_sconv.weight"), "BF16", vec![c.kv_heads * d, 1, k]); }
            else {
                plain(format!("{p}attn.{name}_sconv.static_w"), "BF16", vec![k, c.kv_heads * d]);
                plain(format!("{p}attn.{name}_sconv.weight_proj"), "BF16", vec![c.kv_heads * k, h]);
            }
        }
        for name in ["attn_sconv", "mlp_sconv"] { plain(format!("{p}{name}.weight"), "BF16", vec![h, 1, k]); }
        let norms: &[&str] = if local { &["attn_norm"] } else { &["q_input_norm", "k_input_norm", "v_input_norm"] };
        for norm in norms.iter().chain(["mlp_norm"].iter()) { plain(format!("{p}{norm}.weight"), "BF16", vec![h]); }
        plain(format!("{p}mlp.gate.weight"), "BF16", vec![e, h]);
        plain(format!("{p}mlp.gate.bias"), "F32", vec![e]);
        plain(format!("{TEXT}attn_res.mlp_queries.{layer}"), "F32", vec![h]);
        if layer > 0 { plain(format!("{TEXT}attn_res.attn_queries.{}", layer - 1), "F32", if local { vec![h] } else { vec![3, h] }); }
        let storage = match kind {
            Fixture::Mxfp8 => ExpertStorage::Mxfp8,
            Fixture::Mixed => if layer < 3 { ExpertStorage::Nvfp4 } else { ExpertStorage::Mxfp8 },
            Fixture::Exl3 => ExpertStorage::Exl3 { bits: 4 },
        };
        match storage {
            ExpertStorage::Mxfp8 => {
                plain(format!("{p}mlp.experts.w13_weight"), "F8_E4M3", vec![e, 2 * i, h]);
                plain(format!("{p}mlp.experts.w13_weight_scale"), "U8", vec![e, 2 * i, h / 32]);
                plain(format!("{p}mlp.experts.w2_weight"), "F8_E4M3", vec![e, h, i]);
                plain(format!("{p}mlp.experts.w2_weight_scale"), "U8", vec![e, h, i / 32]);
            }
            ExpertStorage::Nvfp4 => {
                for (proj, n, kk) in [("w13", 2 * i, h), ("w2", h, i)] {
                    plain(format!("{p}mlp.experts.{proj}_weight"), "U8", vec![e, n, kk / 2]);
                    plain(format!("{p}mlp.experts.{proj}_weight_scale"), "F8_E4M3", vec![e, n, kk / 16]);
                    plain(format!("{p}mlp.experts.{proj}_weight_amax"), "F32", vec![e]);
                    plain(format!("{p}mlp.experts.{proj}_weight_outer_scale_denominator"), "F32", vec![1]);
                }
            }
            ExpertStorage::Exl3 { bits } => {
                for expert in 0..e {
                    for (proj, n, kk) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
                        for (name, dtype, shape) in testing::exl3(&format!("{p}mlp.experts.{expert}.{proj}"), n, kk, bits) {
                            plain(name, dtype, shape);
                        }
                    }
                }
            }
        }
    }
    if kind == Fixture::Exl3 {
        small["quantization_config"] = testing::exl3_compact(4);
    }
    let vision = cuteafd_loader_io::media::perception_vision::PerceptionGeometry::from_config(&small).unwrap();
    tensors.extend(vision.tensor_shapes().into_iter().map(|(name, shape)| testing::t(name, "BF16", &shape)));
    testing::write_snapshot(dir.path(), &small, &tensors, None);
    // The fixtures carry the checkpoint's quantization metadata beside the
    // headers, as the release does; the loader cross-checks and never requires it.
    std::fs::write(dir.path().join("hf_quant_config.json"),
        serde_json::to_vec(&crate::families::inkling2::config::tests::release_quant_config()).unwrap()).unwrap();
    (dir, small, tensors)
}

#[test]
fn layout_reuses_one_immutable_catalog_across_candidates() -> anyhow::Result<()> {
    let (dir, _, _) = fixture_with_experts(Fixture::Exl3, 384, 8);
    let input = plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let catalog = input.expert_catalog()? as *const cuteafd_loader_placement::OfficialV41Catalog;
    for entry in std::fs::read_dir(dir.path())? {
        let path = entry?.path();
        if path.extension().is_some_and(|extension| extension == "safetensors") {
            std::fs::remove_file(path)?;
        }
    }
    for ranks in [3, 4, 3] {
        let report = input.plan(&PlanOptions { placement: plan::ExpertPlacement::from_spark_ranks(ranks),
            vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
            layout: Some(plan::layout::LayoutOptions::default()), ..Default::default() })?;
        assert!(report.memory_layout.as_ref().is_some_and(|layout| !layout.devices.is_empty()), "{:?}", report.hints);
        assert!(!report.hints.iter().any(|hint| hint.what.contains("catalog refused")), "{:?}", report.hints);
        assert_eq!(catalog, input.expert_catalog()? as *const cuteafd_loader_placement::OfficialV41Catalog);
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert!(report.executable(), "{:?}", report.hints);
    }
    Ok(())
}

#[test]
fn serving_pair_selects_heads_and_refuses_unimplemented_attention() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let (dir, _, _) = fixture_with_experts(Fixture::Mxfp8, 384, 8);
    for requested in [None, Some(AttentionPlacement::Heads), Some(AttentionPlacement::Context), Some(AttentionPlacement::Layers)] {
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions {
            placement: plan::ExpertPlacement::from_spark_ranks(4),
            attention_placement: requested,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
            vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
            layout: Some(plan::layout::LayoutOptions { rtx_bytes: vec![96 << 30; 2], ..Default::default() }),
            ..Default::default()
        }, crate::FAMILIES).unwrap();
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        if matches!(requested, None | Some(AttentionPlacement::Heads)) {
            assert!(report.executable(), "{:?}", report.hints);
            assert_eq!(report.attention_placement, AttentionPlacement::Heads);
        } else {
            assert!(!report.executable());
            assert!(report.hints.iter().any(|hint| hint.what.contains("only implements heads")), "{:?}", report.hints);
        }
    }
}

#[test]
fn inkling_placed_prefix_mark_budget_keeps_replica_independent_slots() -> anyhow::Result<()> {
    use anyhow::Context;
    use crate::families::inkling2::execution::CacheLayout;
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_core::{GqaRowServingLayout as Kv, memory_layout::Category};
    let (dir, config, _) = fixture_with_experts(Fixture::Mxfp8, 384, 8);
    let cfg = Inkling2Config::from_hf(&config)?;
    let mark = CacheLayout::with_formats(&cfg, 5, 1, Kv::Bf16, Kv::Bf16, 1)?.sequence_bytes as u64;
    let budget = 12 * mark;
    let half = CacheLayout::with_formats(&cfg, 5, 1, Kv::Bf16, Kv::Bf16, 2)?.sequence_bytes as u64;
    assert!(2 * half > mark, "split marks replicate hidden-stream FIR lags");
    assert!(cuteafd_core::prefix::mark_slots_for(5, 20, 2 * half, budget) < 12);
    for (ranks, bytes) in [(1, mark), (2, half)] {
        for (entries, slots) in [(0, 0), (20, 12)] {
            let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions {
                placement: plan::ExpertPlacement::from_spark_ranks(4),
                attention_placement: Some(AttentionPlacement::Heads),
                draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
                vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
                layout: Some(plan::layout::LayoutOptions {
                    host_memory: Some(testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![96 << 30; ranks], concurrency: 5,
                    inkling_kv: Kv::Bf16, inkling_swa_kv: Kv::Bf16,
                    mimo_prefix_entries: entries, mimo_prefix_mark_bytes: budget,
                    host_cache_bytes: Some(0), ..Default::default()
                }), ..Default::default()
            }, crate::FAMILIES)?;
            assert!(report.executable(), "{:?}", report.hints);
            let memory = report.memory_layout.as_ref().context("missing admitted Inkling layout")?;
            for device in memory.devices.iter().take(ranks) {
                let physical = device.items.iter().filter(|item| item.category == Category::Prefix)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(physical, slots * bytes, "rank count {ranks}, entries {entries}");
            }
        }
    }
    Ok(())
}

#[test]
fn inkling_mxfp8_inventory_is_serving_without_checkpoint_allowlist() {
    let (dir, _, _) = fixture(Fixture::Mxfp8);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions {
        placement: plan::ExpertPlacement::from_spark_ranks(3), ..Default::default() }, crate::FAMILIES).unwrap();
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert_eq!(report.family.as_deref(), Some("inkling2"));
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    assert!(report.components.iter().all(|c| c.rejected == 0), "{:?}", report.components);
    assert!(report.executable(), "{:?}", report.hints);
    let spec = report.spec.unwrap();
    assert_eq!(spec.moe_layers(), 4);
    assert!(matches!(spec.layers[0].attention, AttentionKind::SlidingGqa { window: 1024, sinks: true, .. }));
    assert!(matches!(spec.layers[3].attention, AttentionKind::Gqa { heads: 48, kv_heads: 8, head_dim: 128 }));
    assert!(spec.notes.iter().any(|note| note.contains("MXFP8 W8A8 layers 0..=3")), "{:?}", spec.notes);
    let experts = report.experts.expect("routed expert contract");
    assert_eq!(experts.package, "inkling2:mxfp8");
    assert!(experts.spark_worlds.contains(&3) && experts.spark_worlds.contains(&6),
        "registered native width-class recipes cover TP3/TP6: {:?}", experts.spark_worlds);
}

#[test]
fn mixed_four_rank_assignment_uses_each_layers_native_unit() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{placement::SparkAssignment, placement::SparkResidentLayout, placement::SparkWorkingSet};
    use cuteafd_loader_placement::formats::fp8_experts::Slicing;
    let (dir, _, _) = fixture_with_experts(Fixture::Mixed, 384, 8);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
    let working = SparkWorkingSet { spark_layers: (0..4).collect(), spark_ranks: 4,
        prefill_lanes: 1, ..Default::default() };
    for unit in [16, 32, 64] {
        for rank in 0..4 {
            let assignment = SparkAssignment::resident_from_catalog(&catalog, &working, rank,
                SparkResidentLayout::Fp8 { world: 4, rank, slicing: Slicing::Blocks(unit) })?;
            assert_eq!(assignment.slices.len(), 4);
            for slice in assignment.slices {
                assert_eq!((slice.first, slice.width, slice.stored_width), ((rank * 576) as u32, 576, 576));
            }
        }
    }
    Ok(())
}

#[test]
fn mixed_native_checkpoint_reads_each_layers_storage_from_its_headers() {
    let (dir, _, _) = fixture(Fixture::Mixed);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    assert_eq!((0..4).map(|layer| expert_storage(&checkpoint, layer).unwrap()).collect::<Vec<_>>(),
        [ExpertStorage::Nvfp4, ExpertStorage::Nvfp4, ExpertStorage::Nvfp4, ExpertStorage::Mxfp8]);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    assert!(report.components.iter().all(|c| c.rejected == 0), "{:?}", report.components);
    let spec = report.spec.unwrap();
    assert!(spec.notes.iter().any(|note| note.contains("native NVFP4 W4A4 (per-token amax, fouroversix) layers 0..=2")
        && note.contains("MXFP8 W8A8 layers 3..=3")), "{:?}", spec.notes);
    // Two packages, one contract: the plan names both and keeps the common worlds.
    let contract = report.experts.unwrap();
    assert_eq!(contract.package, "inkling2:mxfp8 + inkling2:nvfp4a4");
    assert!(contract.spark_worlds.contains(&6), "compatible K32/K16 ownership must remain admitted");
    assert!(!contract.spark_worlds.contains(&5), "unequal mixed row ranges must remain refused");
    let cfg = Inkling2Config::from_hf(&checkpoint.config).unwrap();
    let experts = crate::families::inkling2::experts::layer_experts(&checkpoint, &cfg).unwrap();
    // NVFP4 holds half the codes plus twice the scales of MXFP8; both halves cover the whole.
    assert!(experts[0].whole < experts[3].whole, "{:?} vs {:?}", experts[0], experts[3]);
    for layer in &experts {
        assert!(layer.half[0] + layer.half[1] >= layer.whole - 2 * 4 * 2, "{layer:?}");
        assert!(layer.half[0] >= layer.half[1], "{layer:?}");
    }
    assert_eq!(experts[3].whole, 4 * (2 * 2304 * 4608 + 4608 * 2304) + 4 * (2 * 2304 * 144 + 4608 * 72));
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
    let tensors = catalog.fp8().unwrap();
    let groups = tensors.homogeneous_layers(&[0, 1, 2, 3]).unwrap();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].1, [0, 1, 2]);
    assert!(groups[0].0.dynamic_nvfp4());
    assert_eq!(groups[1].1, [3]);
    assert_eq!(groups[1].0.format(), cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp8);
    use cuteafd_loader_placement::formats::fp8_experts::Slicing;
    for (layer, expert) in experts.iter().enumerate() {
        let tensors = tensors.for_layer_metadata(layer).unwrap().for_coordinator();
        for world in [1, 2] {
            for rank in 0..world {
                let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&tensors, &[layer], world,
                    rank, Slicing::Blocks(128)).unwrap();
                let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("native-fixture", regions).unwrap();
                assert_eq!(arena.bytes() as u64, if world == 1 { expert.whole } else { expert.half[rank] });
            }
        }
    }
}

#[test]
fn exl3_checkpoint_accepts_per_expert_k4_modules_split_by_row_parity() {
    let (dir, _, _) = fixture(Fixture::Exl3);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    assert!(report.components.iter().all(|c| c.rejected == 0), "{:?}", report.components);
    assert_eq!(report.experts.unwrap().package, "inkling2:exl3-k45");
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(expert_storage(&checkpoint, 0).unwrap(), ExpertStorage::Exl3 { bits: 4 });
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
    assert_eq!(catalog.exl3().unwrap().decoder_tiers(), &[4, 5]);
}

#[test]
fn installed_exl3_onboarding_keeps_descriptor_arenas_and_each_workspace_request() -> anyhow::Result<()> {
    use crate::families::inkling2::admission::local_package;
    use crate::placement::families::inkling2::LocalPackage;
    let (dir, _, _) = fixture_with_experts(Fixture::Exl3, 384, 8);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
    let install = tempfile::tempdir()?;
    let share = install.path().join("share");
    std::fs::create_dir_all(&share)?;
    let manifest = share.join("PROGRAMS.json");
    for tp in [1, 2] {
        let root = install.path().join(format!("lib/exl3/exl3-inkling2-k45/rtx-tp{tp}/m1"));
        std::fs::create_dir_all(&root)?;
        std::fs::write(root.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "capacity": 1, "hidden": 4608, "intermediate":2304/tp, "experts":384,
            "input_format":"e4m3_k32", "trellis_lut":{"bytes":1234},
            "buffers":{"scratch":{"bytes":2345678,"allocation":"scratch","dtype":"f32","zero_on_create":false},
                "state":{"bytes":64,"allocation":"state","dtype":"i32","zero_on_create":true}}
        }))?)?;
        let package = local_package(&catalog, Some(&manifest), tp, 1);
        let LocalPackage::Installed { backings } = package
            else { anyhow::bail!("EXL3 installed requests missing: {package:?}") };
        for (count, groups) in backings.iter().enumerate().skip(1) {
            assert_eq!(groups.len(), tp);
            for backing in groups {
                let runtime_regions = (0..count).map(|layer| {
                    let resident = catalog.exl3().unwrap().residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), tp, backing.gpu)?;
                    let name = if tp == 1 { format!("BackboneFull {{ layer: {layer} }}.0") }
                        else { format!("BackboneTp2 {{ layer: {layer}, rank: {} }}.0", backing.gpu) };
                    Ok((name, resident.device_arena_layout()?.1))
                }).collect::<anyhow::Result<Vec<_>>>()?;
                let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", backing.gpu as i32, &runtime_regions)?;
                assert_eq!(backing.arena, cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, runtime_regions)?);
                let expected = cuteafd_loader_placement::placement::rtx_onboard::expert_workspace_requests(&catalog, Some(&manifest), 1, tp, "inkling2")?;
                assert_eq!(backing.workspace.iter().map(|(_, bytes)| *bytes).collect::<Vec<_>>(), expected);
                assert_eq!(backing.workspace.last().unwrap(), &("output".into(), 4608*4));
            }
        }
    }
    Ok(())
}

#[test]
fn installed_local_native_owners_use_shared_workspace_requests_once() -> anyhow::Result<()> {
    use crate::families::inkling2::admission::local_package;
    use crate::placement::families::inkling2::LocalPackage;
    let (dir, _, _) = fixture(Fixture::Mixed);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
    let install = tempfile::tempdir()?;
    let share = install.path().join("share");
    std::fs::create_dir_all(&share)?;
    let manifest = share.join("PROGRAMS.json");
    let rows = 80u64;
    assert!(matches!(local_package(&catalog, Some(&manifest), 2, rows), LocalPackage::Missing(_)));
    for (name, weights, input, scratch) in [("fp8-inkling2-nvfp4a4", "nvfp4", "bf16", 12345u64),
        ("fp8-inkling2-mxfp8", "mxfp8", "wire", 23456)] {
        let root = install.path().join("lib/fp8").join(name);
        std::fs::create_dir_all(root.join("tp2"))?;
        std::fs::write(root.join("manifest.json"), serde_json::to_vec(&serde_json::json!({
            "layouts":{"tp2":{"abi_version":7,"weights":weights,"input":input,
                "activation":"situ","projection":"bf16","swiglu_alpha":1.0,"swiglu_beta":0.0,
                "swiglu_limit":0.0,"capacities":[{"capacity":80,"scratch_bytes":scratch}]}}}))?)?;
    }
    let LocalPackage::Installed { backings } = local_package(&catalog, Some(&manifest), 2, rows)
        else { anyhow::bail!("complete native package owners were not admitted") };
    let output = rows * catalog.routed_experts().hidden as u64 * 2;
    assert_eq!(backings.len(), 5);
    assert!(backings[0].is_empty());
    assert_eq!(backings[1].len(), 2, "one homogeneous group per physical rank");
    assert_eq!(backings[4].len(), 4, "mixed formats retain two independently retired backends per rank");
    // Resolve each prefix independently like the old local-package path.
    // Include intermediate candidates to cover a truncated homogeneous group.
    let tensors = catalog.fp8().unwrap();
    for (count, backings) in backings.iter().enumerate().skip(1) {
        let layers = (0..count).collect::<Vec<_>>();
        let expected = tensors.homogeneous_layers(&layers)?;
        assert_eq!(backings.len(), 2 * expected.len());
        for ((view, layers), pair) in expected.into_iter().zip(backings.chunks_exact(2)) {
            for (rank, backing) in pair.iter().enumerate() {
                assert_eq!(backing.gpu, rank);
                assert_eq!(backing.layers, layers);
                let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&view.for_coordinator(),
                    &layers, 2, rank, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128))?;
                let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("fp8", rank as i32, &regions)?;
                assert_eq!(backing.arena, cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions)?);
            }
        }
    }
    for gpu in 0..2 {
        let workspace = backings[4].iter().filter(|backing| backing.gpu == gpu)
            .flat_map(|backing| &backing.workspace).map(|(_, bytes)| bytes).sum::<u64>();
        assert_eq!(workspace, 12345 + 23456 + 2*output);
        for backing in backings[4].iter().filter(|backing| backing.gpu == gpu) {
            let tensors = catalog.fp8().unwrap().for_coordinator().for_layer_metadata(backing.layers[0])?;
            let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&tensors, &backing.layers, 2, gpu,
                cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128))?;
            let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("fp8", gpu as i32, &regions)?;
            let runtime = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions)?;
            assert_eq!(backing.arena, runtime, "planner backing must be the shared runtime arena");
            assert_eq!(backing.workspace[1], ("output".into(), output));
        }
    }
    // Each native group is independently retained; no TP2 output from the
    // shared request list is charged again beside each backend's output.
    assert!(matches!(local_package(&catalog, Some(&manifest), 2, 81), LocalPackage::Missing(_)));
    Ok(())
}

#[test]
fn exl3_spark_charges_count_intake_once() -> anyhow::Result<()> {
    use crate::families::inkling2::{admission::spark_charges, experts::layer_experts};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
    use cuteafd_loader_placement::placement::{planner::PrefillShape, SparkWorkingSet};

    let (dir, config, _) = fixture_with_experts(Fixture::Exl3, 384, 8);
    let cfg = Inkling2Config::from_hf(&config)?;
    let experts = layer_experts(&Checkpoint::open(dir.path())?, &cfg)?;
    let catalog = plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
    let layers = (0..cfg.layers).collect::<Vec<_>>();
    let shape = PrefillShape { rows: 2752, waves: 3 };
    let endpoint = SparkEndpoint { capacity: 2752, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None };
    // SM121 K4/K5, decode 64. TP4 and TP6 are first-request ledgers.
    // TP5 compact uses singleton scratch from the manifests, without a merged wave.
    for (world, device, pinned) in [(4, 637_550_252, 664_576), (6, 568_934_060, 664_576), (5, 391_258_792, 532_480)] {
        let charges = spark_charges(&catalog, &experts, &layers, world, shape, endpoint.ingress)?;
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: layers.clone(), spark_ranks: world, prefill_lanes: 1 };
        let rings = plan::layout::spark_rings_for_ranks(world)?;
        for rank in 0..world {
            let io = working.rank_endpoints_io(rank, ExpertGeometry::INKLING2, &[endpoint], rings)?;
            assert_eq!(io.intake, 38_616_064);
            let expected = device + pinned + io.host_exchange + io.row_indices + io.mapped_rings + io.endpoint_staging;
            for active in &charges[..layers.len()] {
                assert_eq!(active[rank].owners, expected, "TP{world} rank {rank}");
            }
            assert_eq!(charges[layers.len()][rank].owners, 0);
        }
    }
    Ok(())
}

#[test]
fn spark_charges_match_shared_group_arenas_and_typed_owner_census() -> anyhow::Result<()> {
    use crate::{families::inkling2::admission::spark_charges, families::inkling2::experts::layer_experts};
    use cuteafd_loader_placement::{placement::SparkAssignment, placement::SparkResidentLayout, placement::SparkWorkingSet};
    use crate::{placement::families::inkling2 as shared, placement::families::inkling2::SparkCharge};
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
    for kind in [Fixture::Mxfp8, Fixture::Mixed] {
        let (dir, config, _) = fixture(kind);
        let checkpoint = Checkpoint::open(dir.path())?;
        let cfg = Inkling2Config::from_hf(&config)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
        let layers = (0..cfg.layers).collect::<Vec<_>>();
        let experts = layer_experts(&checkpoint, &cfg)?;
        for world in [3, 6] {
            let shape = PrefillShape { rows: 256, waves: 3 };
            let ingress = if kind == Fixture::Mxfp8 { cuteafd_core::SparkIngress::Fp8K32 }
                else if kind == Fixture::Mixed { cuteafd_core::SparkIngress::Native }
                else { cuteafd_core::SparkIngress::Bf16 };
            let charges = spark_charges(&catalog, &experts, &layers, world, shape, ingress)?;
            assert_eq!(charges.len(), layers.len()+1);
            assert!(charges.last().unwrap().iter().all(|charge| *charge == SparkCharge { experts:0,owners:0,runtime:0 }));
            let executions = shared::spark_executions(shape, kind == Fixture::Exl3)?;
            for count in [0, 1, layers.len() - 1] {
            for rank in 0..world {
                let working = SparkWorkingSet { rtx_layers:layers[..count].to_vec(), spark_layers:layers[count..].to_vec(),
                    spark_ranks:world,prefill_lanes:shared::LANES };
                let expected = if let Some(tensors) = catalog.fp8() {
                    let regions = tensors.homogeneous_layers(&working.spark_layers)?.into_iter().map(|(view,layers)| {
                        let format = if view.dynamic_nvfp4() {"nvfp4a4"} else {"mxfp8"};
                        let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe(&format!("inkling2:{format}"),cfg.intermediate,world)?;
                        cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&view,&layers,world,rank,recipe.slicing)
                    }).collect::<anyhow::Result<Vec<_>>>()?.into_iter().flatten();
                    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("worker-fixture",regions)?.bytes() as u64
                } else {
                    SparkAssignment::resident_from_catalog(&catalog,&working,rank,SparkResidentLayout::Exl3{world,rank})?.resident_bytes
                };
                assert_eq!(charges[count][rank].experts,expected);
                let owners = executions.workspace_bytes(|extent| cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(
                    &catalog,"inkling2",&working,rank,extent))?.unwrap().total().unwrap();
                let endpoint = cuteafd_core::SparkEndpoint { ring_depth:None,capacity:shape.rows as u32,
                    ingress,partial_reply_bytes:None };
                let io = working.rank_endpoints_io(rank,cuteafd_core::ExpertGeometry::INKLING2,&[endpoint],rings)?;
                assert_eq!(charges[count][rank].owners, owners+io.intake+io.host_exchange+io.row_indices
                    +io.mapped_rings+io.endpoint_staging);
            }
            }
        }
    }
    Ok(())
}

#[test]
fn installed_native_measured_five_sparks_fit_with_exact_ledgers() -> anyhow::Result<()> {
    use std::path::PathBuf;
    use cuteafd_loader_plan::{plan::ExpertPlacement, plan::MediaMode, plan::layout::LayoutOptions};
    let home = PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required"));
    let snapshot = cuteafd_loader_io::model_cache_dir(&home, "thinkingmachines/Inkling-2-Small-MXFP8")
        .join("snapshots/3febc62259ee92ea36e2fb6e8303371c4eb3922c");
    let manifest = PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
        .expect("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS is required"));
    anyhow::ensure!(snapshot.is_dir() && manifest.is_file(), "installed Inkling inputs missing");
    let input = testing::BudgetedPlanInput::open_with_families(&snapshot, crate::FAMILIES)?;
    let options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(6),
        vision: MediaMode::Off, audio: MediaMode::Off,
        layout: Some(LayoutOptions { workspace_manifest: Some(manifest), inkling_kv: cuteafd_core::GqaRowServingLayout::Bf16, ..Default::default() }),
        ..Default::default() };
    let report = input.plan(&options)?;
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.fits && report.placement_supported && report.native_serving_admitted, "{:?}", report.hints);
    assert!(report.wip_launchable() && report.executable());
    // The default KV max is unbounded: the pool grows past the 2M target
    // into the memory the admitted layout leaves.
    let pool = report.memory_layout.as_ref().unwrap().pool_tokens;
    assert!(pool >= 2_097_152, "pool {pool} grew into the memory bound");
    let mut default_options = options.clone();
    default_options.layout.as_mut().unwrap().inkling_kv = crate::families::inkling2::DEFAULT_KV;
    assert_eq!(default_options.layout.as_ref().unwrap().inkling_kv,
        cuteafd_core::GqaRowServingLayout::I8);
    let compact = input.plan(&default_options)?;
    assert!(compact.fits && compact.placement_supported && compact.native_serving_admitted, "{:?}", compact.hints);
    let compact_pool = compact.memory_layout.as_ref().unwrap().pool_tokens;
    assert!(compact_pool >= 2_097_152, "compact pool {compact_pool} grew into the memory bound");
    println!("Inkling native 1RTX+6S pool {pool}->{compact_pool}: BF16->I8 onboard {:?}->{:?}",
        report.onboard_layers, compact.onboard_layers);
    assert!(compact.onboard_layers > report.onboard_layers, "freed global KV must admit more native expert layers");
    let five = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(5), ..default_options.clone() })?;
    assert!(five.fits && five.placement_supported && five.native_serving_admitted, "{:?}", five.hints);
    for device in five.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark) {
        assert_eq!(device.capacity_bytes, cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes()[device.index as usize]);
        assert!(device.used_bytes() <= device.capacity_bytes);
        println!("Inkling native default I8 five-Spark rank {}: used={} capacity={} headroom={}",
            device.index, device.used_bytes(), device.capacity_bytes, device.capacity_bytes - device.used_bytes());
    }
    let refused = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(4), ..default_options })?;
    println!("Inkling native default I8 four-Spark fit={} supported={}: {:?}",
        refused.fits, refused.placement_supported, refused.hints);
    assert!(!refused.fits && !refused.placement_supported);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("joint admission refused")), "{:?}", refused.hints);
    Ok(())
}

#[test]
fn serving_header_inventory_preserves_remote_native_expert_scales() -> anyhow::Result<()> {
    use crate::families::inkling2::experts::layer_experts;
    let (directory, config, _) = fixture(Fixture::Mxfp8);
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(directory.path(),
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let cfg = Inkling2Config::from_hf(&config)?;
    let coordinator = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(crate::FAMILIES, &view, false, false)?;
    assert!(layer_experts(&coordinator, &cfg).is_err());
    let inventory = Checkpoint::open_view(&view)?;
    let experts = layer_experts(&inventory, &cfg)?;
    assert_eq!(experts.len(), cfg.layers);
    assert!(experts.iter().all(|layer| layer.source > 0 && layer.whole > 0));
    Ok(())
}

#[test]
fn bundled_recurrent_census_uses_shared_shapes_and_rejects_native_drift() -> anyhow::Result<()> {
    use crate::{families::inkling2::recurrent_draft::source_shapes, families::inkling2::recurrent_draft::RecurrentBlockConfig};
    use cuteafd_loader_plan::plan::spec::DraftOwnership;
    let (dir, config, mut tensors) = fixture(Fixture::Mxfp8);
    for (name, shape) in source_shapes(&RecurrentBlockConfig::from_hf(&config)?)? {
        tensors.push(testing::t(format!("mtp.{name}"), "BF16", &shape));
    }
    let options = PlanOptions { draft_ownership: Some(DraftOwnership::BundledDspark), ..Default::default() };
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES)?;
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    let draft = report.components.iter().find(|c| c.component == Component::Speculator).unwrap();
    assert!(draft.tensors > 70 && draft.rejected == 0, "{draft:?}");
    let norm = tensors.iter_mut().find(|t| t.0 == "mtp.norm.weight").unwrap();
    norm.1 = "F32";
    let drift = tempfile::tempdir()?;
    testing::write_snapshot(drift.path(), &config, &tensors, None);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(drift.path(), &options, crate::FAMILIES)?;
    let draft = report.components.iter().find(|c| c.component == Component::Speculator).unwrap();
    assert_eq!(draft.rejected, 1, "{draft:?}");
    assert!(draft.rejections[0].tensor.contains("mtp.norm"));
    Ok(())
}

#[test]
fn structural_open_names_missing_tensors_and_accepts_reports_drift_per_tensor() {
    let (dir, small, tensors) = fixture(Fixture::Mxfp8);
    // A missing conv tensor is a typed open error naming it.
    let pruned = tensors.iter().filter(|t| !t.0.ends_with("layers.1.attn_sconv.weight")).cloned().collect::<Vec<_>>();
    let dir2 = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir2.path(), &small, &pruned, None);
    let error = match Model::open(&Checkpoint::open(dir2.path()).unwrap()) {
        Ok(_) => panic!("open accepted a checkpoint missing layers.1.attn_sconv.weight"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("layers.1.attn_sconv.weight"), "{error}");
    // A drifted dtype is an `accepts` rejection, not an open failure.
    let drifted = tensors.iter().map(|t| if t.0.ends_with("layers.2.mlp.gate.weight") { (t.0.clone(), "F32", t.2.clone()) } else { t.clone() })
        .collect::<Vec<_>>();
    let dir3 = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir3.path(), &small, &drifted, None);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir3.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    let router = report.components.iter().find(|c| c.component == Component::Router).unwrap();
    assert_eq!(router.rejected, 1, "{router:?}");
    assert!(router.rejections[0].tensor.ends_with("layers.2.mlp.gate"), "{:?}", router.rejections);
    // An unknown tensor is a named census rejection.
    let mut extra = tensors.clone();
    extra.push((format!("{TEXT}layers.0.attn.extra.weight"), "BF16", vec![8]));
    let dir4 = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir4.path(), &small, &extra, None);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir4.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    let attention = report.components.iter().find(|c| c.component == Component::Attention).unwrap();
    assert!(attention.rejections.iter().any(|r| r.tensor.contains("attn.extra") && r.reason.contains("outside the Inkling 2 tensor contract")),
        "{:?}", attention.rejections);
    drop(dir);
}

#[test]
fn compact_core_headers_preserve_native_keeps_and_plan_exact_trellis_arenas() -> anyhow::Result<()> {
    use crate::families::inkling2::weight_layout::CoordinatorWeights;
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use crate::placement::families::inkling2::layer_modes;
    let (_native, config, tensors) = fixture(Fixture::Exl3);
    for bits in [6, 8] {
        let dir = tempfile::tempdir()?;
        let mut compact = Vec::new();
        for (name, dtype, shape) in &tensors {
            let selected = name == "model.llm.unembed.weight"
                || (name.contains(".attn.") && name.ends_with(".weight") && shape.len() == 2
                    && shape.iter().all(|width| width % 128 == 0));
            if selected {
                let outputs = if name == "model.llm.unembed.weight" { shape[0].next_multiple_of(128) } else { shape[0] };
                compact.extend(testing::exl3(name.strip_suffix(".weight").unwrap(), outputs, shape[1], bits));
            } else { compact.push((name.clone(), *dtype, shape.clone())); }
        }
        testing::write_snapshot(dir.path(), &config, &compact, None);
        let checkpoint = Checkpoint::open(dir.path())?;
        let cfg = Inkling2Config::from_hf(&config)?;
        let model = Model::open(&checkpoint)?;
        assert_eq!(model.core.len(), 4 * 6 + 1);
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES)?;
        assert!(report.config_error.is_none(), "{:?}", report.config_error);
        assert!(report.components.iter().all(|component| component.rejected == 0), "{:?}", report.components);
        for (ranks, attention) in [(1, AttentionPlacement::Heads), (2, AttentionPlacement::Heads),
            (2, AttentionPlacement::Layers)] {
            let modes = layer_modes(&cfg, ranks, attention);
            let layouts = CoordinatorWeights::plan(&checkpoint, &cfg, ranks, &modes)?;
            for layout in layouts {
                assert!(!layout.core.is_empty());
                for (stem, core) in &layout.core {
                    assert_eq!(core.bits, bits);
                    assert!(!checkpoint.contains_tensor(&format!("{stem}.weight")));
                    let prefix = if core.ranks == 2 { format!("{stem}#rank{}", core.rank) } else { stem.clone() };
                    for (name, bytes) in core.arena_tensors(&prefix)? {
                        assert_eq!(layout.arena.view(&name).unwrap().bytes(), bytes);
                    }
                }
                layout.mount_load(&checkpoint)?;
                assert!(layout.arena.views().keys().all(|name| !name.ends_with(".mcg")));
            }
        }
    }
    Ok(())
}

#[test]
fn planner_reaches_compact_program_validation_on_tp2() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    let (_, config, tensors) = fixture(Fixture::Exl3);
    let dir = tempfile::tempdir()?;
    let head = tensors.iter().find(|(name, _, _)| name == "model.llm.unembed.weight").unwrap();
    testing::write_mc_snapshot_with_mtp(dir.path(), &config, &tensors,
        &std::collections::BTreeMap::from([(head.0.clone(), head.2.clone())]), &Default::default());
    for mode in [CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let selected = CheckpointView::select(dir.path(), mode)?;
        let input = testing::BudgetedPlanInput::from_checkpoint_with_families(Checkpoint::open_view(&selected)?, crate::FAMILIES);
        let report = input.plan(&PlanOptions {
            placement: plan::ExpertPlacement::from_spark_ranks(6),
            vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
            layout: Some(plan::layout::LayoutOptions { rtx_bytes: vec![96 << 30; 2], ..Default::default() }),
            ..Default::default()
        })?;
        assert!(!report.executable() && !report.wip_launchable(), "{mode}: {:?}", report.hints);
        assert!(report.hints.iter().any(|hint| hint.what.contains("Inkling compact core requires PROGRAMS.json")),
            "{mode}: {:?}", report.hints);
    }
    Ok(())
}

#[test]
fn installed_inkling_mc_views_have_native_target_and_draft_programs() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{placement::AttentionPlacement, plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use crate::{families::inkling2::draft::DraftLayout, families::inkling2::weight_layout::CoordinatorWeights, families::inkling2::weight_layout::HEAD, placement::families::inkling2::layer_modes};
    let home = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?);
    let snapshot = cuteafd_loader_io::model_cache_dir(&home, "wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC")
        .join("snapshots/6caa0ba08eb564ddc88b98df06ac73e853cc559e");
    let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let exports: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
    for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
        let view = CheckpointView::select(&snapshot, mode)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let cfg = Inkling2Config::from_hf(&checkpoint.config)?;
        let target = CoordinatorWeights::plan(&checkpoint, &cfg, 1,
            &layer_modes(&cfg, 1, AttentionPlacement::Heads))?.remove(0);
        // #650: an export with the section twins buckets every view but `k8`, whose fused
        // trellis projections have none; the planner and startup both keep that one exact-row.
        for gpus in [1, 2] {
            use crate::families::inkling2::live_twins;
            let targets = CoordinatorWeights::plan(&checkpoint, &cfg, gpus, &layer_modes(&cfg, gpus, AttentionPlacement::Heads))?;
            let record = cuteafd_core::GqaRowServingLayout::I8;
            let names = live_twins::section_programs(record, record, gpus, 64)?;
            let listed = |name: &str| serde_json::Value::as_array(&exports["programs"]).unwrap().iter().any(|p| p["name"] == name);
            if !names.iter().all(|name| listed(&cuteafd_ffi::live_program_name(name))) { continue; }
            let proof = live_twins::proof(Some(&exports), record, record, 64, &targets);
            if mode == CoreView::K8Compact {
                assert!(!proof.missing.is_empty() && proof.missing.iter().all(|gap| gap.contains("_k8_fused")), "{gpus}: {proof:?}");
            } else {
                assert!(proof.holds(64) && proof.holds(17), "{mode:?}/{gpus}: {proof:?}");
            }
        }
        let drafts = DraftLayout::new(&view, 1, 16, 8, 262144, 2_097_152, 2048, 3, 188,
            cuteafd_core::GqaPlaneKvLayout::Fp8, Some(&exports))?;
        let draft = &drafts.weights[0];
        let compact = mode != CoreView::Original;
        assert_eq!(target.stored_head(), compact.then_some(201088));
        assert_eq!(target.arena.view(&format!("{HEAD}.weight")).is_none(), compact);
        assert!(target.arena.view("model.llm.embed.weight").is_some());
        assert!(target.arena.views().keys().all(|name| !name.starts_with("mtp.") && !name.starts_with("model.visual.")));
        assert!(draft.arena.view("derived.fold_weight").is_some());
        assert!(draft.arena.view(&format!("{HEAD}.weight")).is_none());
        match mode {
            CoreView::Original => assert!(target.core.is_empty() && target.fp8.is_empty() && draft.core.is_empty() && draft.fp8.is_empty()),
            CoreView::K6Compact | CoreView::K8Compact => {
                let bits = if mode == CoreView::K6Compact { 6 } else { 8 };
                assert_eq!((target.core.len(), draft.core.len()), (289,45));
                assert!(target.core.values().chain(draft.core.values()).all(|p| p.bits == bits
                    && p.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output));
                assert!(!target.trellis_programs(&exports, 2048, 64)?.is_empty());
            }
            CoreView::Fp8Compact => {
                assert_eq!((target.fp8.len(), draft.fp8.len()), (289,45));
                assert!(target.fp8_scratch(&exports, 2048, 64)? > 0);
            }
        }
        let input = testing::BudgetedPlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
        let report = input.plan(&PlanOptions { placement: plan::ExpertPlacement::from_spark_ranks(4),
            vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
            layout: Some(plan::layout::LayoutOptions { workspace_manifest: Some(manifest.clone()),
                inkling_dspark: true, ..Default::default() }), ..Default::default() })?;
        assert!(report.fits && report.wip_launchable(), "{mode}: {:?}", report.hints);
    }
    Ok(())
}

fn installed_inkling_mc_tp2(mode: cuteafd_loader_placement::plan::checkpoint::CoreView) -> anyhow::Result<()> {
    use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit};
    use cuteafd_loader_placement::{placement::AttentionPlacement, plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use crate::{families::inkling2::admission::SelectedWeights, families::inkling2::draft::DraftLayout, families::inkling2::weight_layout::HEAD};
    let home = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?);
    let snapshot = cuteafd_loader_io::model_cache_dir(&home, "wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC")
        .join("snapshots/6caa0ba08eb564ddc88b98df06ac73e853cc559e");
    let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let exports = serde_json::from_slice(&std::fs::read(&manifest)?)?;
    let view = CheckpointView::select(&snapshot, mode)?;
    let checkpoint = Checkpoint::open_view(&view)?;
    let cfg = Inkling2Config::from_hf(&checkpoint.config)?;
    let weights = SelectedWeights::new(&checkpoint, &cfg, 2, AttentionPlacement::Heads, true)?;
    let draft = DraftLayout::new(&view, 2, 16, 8, 262144, 2_097_152, 2048, 3, 188,
        cuteafd_core::GqaPlaneKvLayout::Fp8, Some(&exports))?;
    let target_o = "model.llm.layers.0.attn.wo_ud";
    let draft_o = "mtp.layers.0.self_attn.o_proj.weight";
    let draft_down = "mtp.layers.0.mlp.down_proj.weight";
    for (rank, (target, drafter)) in weights.targets.iter().zip(&draft.weights).enumerate() {
        assert_eq!(target.stored_head(), Some([100608, 100480][rank]));
        assert_eq!(drafter.arena.view("derived.fold_weight").is_some(), rank == 0);
        assert!(drafter.arena.view(&format!("{HEAD}.weight")).is_none());
        let programs = weights.compact_programs(&exports, rank, 2048, 64)?;
        assert!(programs.iter().any(|name| name.contains("padded_transpose_f32")) == (rank == 0));
        let partial = draft.runtime[rank].buffers.iter().find(|(name, _)| name == "step.partial_f32");
        if mode == CoreView::Fp8Compact {
            assert_eq!((target.fp8[target_o].split, target.fp8[target_o].shape), (CoreSplit::Input, [4608, 3072]));
            for (name, k) in [(draft_o, 3072), (draft_down, 9216)] {
                assert_eq!((drafter.fp8[name].split, drafter.fp8[name].shape), (CoreSplit::Input, [4608, k]));
            }
            assert!(partial.is_none());
        } else {
            let bits = if mode == CoreView::K8Compact { 8 } else { 6 };
            let check = |core: &cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout, k| {
                assert_eq!((core.side, core.shape, core.bits, core.rank, core.ranks),
                    (TrellisSide::Input, [4608, k], bits, rank, 2));
            };
            check(&target.core[target_o], 3072);
            check(&drafter.core[draft_o], 3072);
            check(&drafter.core[draft_down], 9216);
            assert_eq!(partial.map(|(_, bytes)| *bytes), Some(8 * 8 * 4608 * 4));
        }
    }
    let input = testing::BudgetedPlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
    let report = input.plan(&PlanOptions { placement: plan::ExpertPlacement::from_spark_ranks(6),
        vision: plan::MediaMode::Off, audio: plan::MediaMode::Off,
        layout: Some(plan::layout::LayoutOptions { rtx_bytes: vec![96 << 30; 2], workspace_manifest: Some(manifest),
            inkling_dspark: true, ..Default::default() }), ..Default::default() })?;
    assert!(report.fits && report.executable() && report.wip_launchable(), "{mode}: {:?}", report.hints);
    Ok(())
}

#[test]
fn installed_inkling_mc_tp2_k8_compact() -> anyhow::Result<()> {
    installed_inkling_mc_tp2(cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact)
}

#[test]
fn installed_inkling_mc_tp2_k6_compact() -> anyhow::Result<()> {
    installed_inkling_mc_tp2(cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact)
}

#[test]
fn installed_inkling_mc_tp2_fp8_compact() -> anyhow::Result<()> {
    installed_inkling_mc_tp2(cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact)
}

#[test]
fn shared_recipe_charges_every_owner_once_on_one_and_two_rtx() {
    use crate::{families::inkling2::experts::layer_experts, families::inkling2::weight_layout::CoordinatorWeights};
    use crate::{placement::families::inkling2 as shared, placement::families::inkling2::InklingInputs, placement::families::inkling2::LocalPackage, placement::families::inkling2::SparkCharge};
    use cuteafd_loader_placement::{placement::planner::Context, placement::planner::Location, placement::planner::PrefillShape, placement::planner::ComponentKind, placement::planner::Recipe, placement::planner::serving};
    let (dir, small, _) = fixture(Fixture::Mxfp8);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = Inkling2Config::from_hf(&small).unwrap();
    let routed = (0..cfg.layers).collect::<Vec<_>>();
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::LayerMode};
    for (gpus, placement) in [(1usize, AttentionPlacement::Heads), (2, AttentionPlacement::Heads),
        (2, AttentionPlacement::Context), (2, AttentionPlacement::Layers)] {
        let modes = shared::layer_modes(&cfg, gpus, placement);
        let owners = modes.iter().map(|mode| match mode { LayerMode::Whole { gpu, .. } => Some(*gpu), _ => None }).collect::<Vec<_>>();
        let targets = CoordinatorWeights::plan(&checkpoint, &cfg, gpus, &modes).unwrap();
        let experts = layer_experts(&checkpoint, &cfg).unwrap();
        let ranks = 2;
        let prefill = PrefillShape { rows: 1024, waves: 3 };
        let charge = |count: usize| (0..ranks).map(|_| if count == routed.len() {
            SparkCharge { experts: 0, owners: 0, runtime: 0 } } else {
            SparkCharge { experts: ((routed.len() - count) as u64) << 30, owners: 1 << 30, runtime: 1 << 30 } }).collect();
        let budgets = (0..gpus).map(|gpu| shared::planned_budget(gpu as u8, 96 << 30, 96 << 30, 1 << 30))
            .chain((0..ranks).map(|rank| shared::spark_budget(rank as u8, 100 << 30)))
            .chain([cuteafd_loader_placement::placement::shared_helpers::host_budget(512 << 30, 480 << 30)]).collect();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
        let local = LocalPackage::Installed { backings: (0..=routed.len()).map(|count| {
            if count == 0 { return vec![]; }
            (0..gpus).map(|gpu| {
                let layers = routed[..count].to_vec();
                let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(&catalog.fp8().unwrap().for_coordinator(),
                    &layers, gpus, gpu, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128)).unwrap();
                let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("fp8", gpu as i32, &regions).unwrap();
                shared::LocalBacking { gpu, layers, arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions).unwrap(),
                    workspace: vec![("scratch".into(), (64 << 20) - 1024*4608*2), ("output".into(), 1024*4608*2)],
                    tp2_rows: None }
            }).collect()
        }).collect() };
        let inputs = InklingInputs { cfg: cfg.clone(), kv_format: cuteafd_core::GqaRowServingLayout::Bf16, swa_format: cuteafd_core::GqaRowServingLayout::Bf16, gpus, spark_ranks: ranks, context: Context::automatic(1 << 20),
            pool: cuteafd_loader_placement::placement::prepare_pool(pool_facts(&cfg, &modes, shared::PAGE_ROWS,
            &vec![96 << 30; gpus], Context::automatic(1 << 20), None)).unwrap(), prefill, decode_rows: shared::DECODE_ROWS, sequences: 16, prefix_entries: 8, prefix_mark_budget: 2 << 30, prefix_mark_bytes: 0, prefix_mark_slots: crate::families::inkling2::draft::prefix_mark_slots(16, 8,
                (0..cfg.layers).map(|layer| shared::SequenceState::new(&cfg,cfg.local[layer]).unwrap())
                    .map(|state|state.ring_bytes+state.lag_bytes).sum(), 0, 2 << 30, false).unwrap(), targets: targets.clone(), target_fp8_scratch: vec![0; gpus], placement, modes: modes.clone(),
            routed: routed.clone(), experts,
            local,
            spark: (0..=routed.len()).map(charge).collect(),
            links: shared::spark_link((gpus - 1) as u8, ranks, prefill, Default::default(), cuteafd_core::SparkIngress::Fp8K32).unwrap(),
            spark_reply_formats: Default::default(), drafter: None, vision: None, budgets,
            code: vec![64 << 20; gpus], graph_reserve: vec![500 << 20; gpus], head: serving::BlasHead::Gemm,
            host_prefix: serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 }, device_sampling: true,
            expert_usage: None, resident_weight_limit: None,
            mount: targets.iter().map(|t| t.mount_load(&checkpoint).unwrap()).collect(),
            push_required: false };
        let request = shared::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Auto, prefill,
            cuteafd_loader_placement::placement::planner::Operation::Serving, None, Default::default());
        let contract = inputs.prepare(&request).unwrap();
        assert_eq!(contract.components.iter().filter(|component| matches!(&component.kind,
            ComponentKind::Allocation { template, .. } if template.group == "residual hop control")).count(),
            if gpus == 2 && placement == AttentionPlacement::Layers { 2 } else { 0 });

        // Every allocation id is unique within one activation class.
        let mut seen = std::collections::BTreeSet::new();
        for component in &contract.components {
            if let ComponentKind::Allocation { template, .. } = &component.kind {
                assert!(seen.insert((template.id.clone(), format!("{:?}", component.activation))), "{} twice", template.id);
            }
        }
        // Each prefix uses shared runtime weight arenas plus independent
        // scratch/output requests. No aggregate expert CUDA allocation exists.
        assert!(!contract.components.iter().any(|component| matches!(&component.kind,
            ComponentKind::Allocation { template, .. } if template.id.starts_with("inkling2.experts."))));
        let LocalPackage::Installed { backings } = &inputs.local else { unreachable!() };
        for (count, groups) in backings.iter().enumerate().skip(1).take(routed.len()-1) {
            for (group, backing) in groups.iter().enumerate() {
                let arena = contract.components.iter().find(|component| matches!(&component.kind,
                    ComponentKind::Allocation { template, .. } if template.id == backing.arena.id())
                    && component.activation == cuteafd_loader_placement::placement::planner::Activation::choice(cfg.layers + 2, count)).unwrap();
                assert_eq!(arena.bytes.at(1).unwrap(), backing.arena.bytes() as u64);
                for (name, bytes) in &backing.workspace {
                    let id = format!("inkling2.expert_workspace.{}.{}.{}.{}", backing.gpu, count, group, name);
                    let component = contract.components.iter().find(|component| matches!(&component.kind,
                        ComponentKind::Allocation { template, .. } if template.id == id)).unwrap();
                    assert_eq!(component.bytes.at(1).unwrap(), *bytes, "{id}");
                }
            }
        }
        let all_local = shared::request(inputs.context, None, cuteafd_loader_placement::placement::Onboard::Layers(routed.len()), prefill,
            cuteafd_loader_placement::placement::planner::Operation::Serving, None, Default::default());
        assert!(inputs.admit(all_local).is_err(), "a linked-world recipe must refuse the all-local prefix");
        assert!(contract.requires.iter().any(|required|
            required.when == cuteafd_loader_placement::placement::planner::Choice { variable: cfg.layers + 2, option: routed.len() }
                && required.any_of.is_empty()), "the full local prefix is explicitly impossible");
        // The planner inventories the exact allocator recipe, per owner, not
        // a BF16 approximation of the native FP32 forward planes.
        for gpu in 0..gpus {
            for (prefix, rows) in std::iter::once((format!("inkling2.decode.{gpu}"), 64usize))
                .chain((0..prefill.waves).map(|slot| (format!("inkling2.unit.{gpu}.{slot}"), prefill.rows as usize))) {
                let parts = if gpus == 2 && placement == AttentionPlacement::Heads { 2 } else { 1 };
                use crate::families::inkling2::execution::UnitLayout;
                let expected = if prefix.starts_with("inkling2.decode.") {
                    UnitLayout::serving_decode(&cfg, 1 << 20, inputs.kv_format, inputs.sequences as usize, parts)
                } else {
                    UnitLayout::serving_head_parts(&cfg, rows, 1 << 20, inputs.kv_format, inputs.sequences as usize, parts)
                }.unwrap();
                let actual = contract.components.iter().filter_map(|component| match &component.kind {
                    ComponentKind::Allocation { template, .. } if template.location == Location::coordinator(gpu as u8) => template.id.strip_prefix(&format!("{prefix}."))
                        .filter(|name| *name != "uploads")
                        .map(|name| (name.to_owned(), component.bytes.at(1).unwrap() as usize)),
                    _ => None,
                }).collect::<std::collections::BTreeMap<_, _>>();
                assert_eq!(actual, expected.buffers, "{prefix}");
                let upload = contract.components.iter().find(|component| matches!(&component.kind,
                    ComponentKind::Allocation { template, .. } if template.id == format!("{prefix}.uploads"))).unwrap();
                assert_eq!(upload.bytes.at(1).unwrap(), expected.upload_shape(&cfg, 16.min(rows)).unwrap().capacity_bytes().unwrap() as u64);
            }
        }
        if gpus == 1 {
            let cache = crate::families::inkling2::execution::CacheLayout::new(&cfg, 16, 3).unwrap();
            let owner = |id: &str| contract.components.iter().find(|component| matches!(&component.kind,
                ComponentKind::Allocation { template, .. } if template.id == id)).unwrap();
            assert_eq!(owner("inkling2.cache.0.active").bytes.at(1).unwrap(), cache.active_bytes().unwrap() as u64);
            assert_eq!(owner("inkling2.cache.0.conv").bytes.at(1).unwrap(), cache.conv.bytes().unwrap() as u64);
            let slots = cuteafd_core::prefix::mark_slots_with_host(16, 8, cache.sequence_bytes as u64, 2 << 30, false);
            assert_eq!(owner("inkling2.cache.0.marks").bytes.at(1).unwrap(), cache.retained_bytes(slots as usize).unwrap() as u64);
            for &layer in &cache.global_layers {
                assert_eq!(owner(&format!("inkling2.kv.{layer}.0.records")).bytes.at(3).unwrap(), cache.layer_page_bytes().unwrap() as u64);
            }
        }
        // One target arena backing per rank.
        for gpu in 0..gpus {
            let arenas = contract.components.iter().filter(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. }
                if template.group == "weight arena" && template.id == targets[gpu].arena.id()
                    && template.location == Location::coordinator(gpu as u8))).count();
            assert_eq!(arenas, 1, "rtx{gpu}");
            let execution = targets[gpu].execution_arena().unwrap();
            for &layer in &targets[gpu].layers {
                assert_eq!(execution.view(&format!("{TEXT}layers.{layer}.attn.rel_logits_proj.padded")).unwrap().bytes(),
                    1024*64*2);
            }
            let backing = contract.components.iter().find(|component| matches!(&component.kind,
                ComponentKind::Allocation { template, .. } if template.group == "weight arena"
                    && template.id == targets[gpu].arena.id()
                    && template.location == Location::coordinator(gpu as u8))).unwrap();
            assert_eq!(backing.bytes.at(1).unwrap(), execution.bytes() as u64);
        }
        // KV pages exist for the global layer only: on its owner under `layers`, on both ranks under a split.
        for (layer, owner) in owners.iter().enumerate() {
            let homes = contract.components.iter().filter_map(|c| match &c.kind {
                ComponentKind::Allocation { template, .. } if template.id.starts_with(&format!("inkling2.kv.{layer}.")) =>
                    Some(template.location), _ => None }).collect::<std::collections::BTreeSet<_>>();
            if cfg.local[layer] { assert!(homes.is_empty(), "layer {layer} is sliding-window"); }
            else if let Some(owner) = owner { assert_eq!(homes, [Location::coordinator(*owner)].into(), "layer {layer}"); }
            else { assert_eq!(homes.len(), 2, "layer {layer} split over the pair: {homes:?}"); }
        }
        if placement == AttentionPlacement::Context && gpus == 2 {
            assert_eq!(contract.page_rows, 2 * shared::PAGE_ROWS, "context parity doubles the page");
            assert!(contract.components.iter().any(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. }
                if template.id.starts_with("inkling2.context.0."))), "context exchange owners");
        }
        // The per-sequence ring/lag marks exist on every rank that owns a layer.
        for gpu in 0..gpus {
            assert!(contract.components.iter().any(|c| matches!(&c.kind, ComponentKind::Allocation { template, .. }
                if template.id == format!("inkling2.cache.{gpu}.active"))), "rtx{gpu} marks");
        }
        let small = cuteafd_loader_placement::placement::prepare_pool(pool_facts(&inputs.cfg, &inputs.modes,
            inputs.page_rows(), &vec![32 << 30; gpus], inputs.context, None)).unwrap();
        assert_eq!(small.target(), 2 << 20);
        let admitted = inputs.admit(request.clone()).unwrap();
        assert_eq!(admitted.solved.pool_policy, Some(inputs.pool));
        // The same pre-weight bytes as a live sample: one named owner per rank, the same plan.
        let (budgets, samples) = cuteafd_loader_placement::placement::sampled_baseline::testing::sampled(&inputs.budgets);
        assert_eq!(samples.len(), gpus);
        let measured = InklingInputs { budgets, ..inputs.clone() }.admit(request.clone()).unwrap();
        cuteafd_loader_placement::placement::sampled_baseline::testing::assert_charged_once(&admitted.solved, &measured.solved, &samples);
        // #671: the public startup check reads the converted plan. The measured budget is no
        // longer `Sampled` (dev's check required it and refused every public Small launch), and
        // `charged_once` accepts exactly the sampled occupancy on every rank.
        for &(location, occupied) in &samples {
            let budget = measured.solved.budgets.iter().find(|b| b.locations.contains(&location)).unwrap();
            assert!(!matches!(budget.baseline, cuteafd_loader_placement::placement::planner::Baseline::Sampled { .. }), "{location:?}");
            let physical = budget.physical_bytes;
            assert!(cuteafd_loader_placement::placement::sampled_baseline::charged_once(&measured.solved, location, physical, physical - occupied));
            assert!(!cuteafd_loader_placement::placement::sampled_baseline::charged_once(&measured.solved, location, physical, physical - occupied + 1));
            assert!(!cuteafd_loader_placement::placement::sampled_baseline::charged_once(&admitted.solved, location, physical, physical - occupied),
                "a forecast plan has no sampled owner");
        }
        assert_eq!(measured.onboard, admitted.onboard);
        cuteafd_loader_placement::placement::sampled_baseline::testing::assert_ledger_gains_owner(&admitted.placement.items, &measured.placement.items, &samples);
        use cuteafd_core::memory_policy::MemoryPolicy;
        let grow = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() };
        let grown = grow.scoped(|| {
            let mut growing = inputs.clone();
            growing.pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts(&inputs.cfg, &inputs.modes,
                inputs.page_rows(), &vec![96 << 30; gpus], inputs.context, None)).unwrap();
            growing.admit(request.clone()).unwrap()
        });
        assert_eq!(grown.onboard, admitted.onboard, "growth must preserve Inkling onboarding");
        // The unbounded default already grows into the declared memory bound;
        // an explicit max can only cap that growth lower.
        assert!(admitted.solved.pool_tokens > inputs.pool.target(),
            "{placement:?} on {gpus} GPUs: {} grew into the memory bound", admitted.solved.pool_tokens);
        assert!(grown.solved.pool_tokens <= admitted.solved.pool_tokens,
            "{placement:?} on {gpus} GPUs: {} -> {}", admitted.solved.pool_tokens, grown.solved.pool_tokens);
        let explicit = grow.scoped(|| {
            let mut pinned = inputs.clone();
            pinned.pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(inputs.context, Some(admitted.solved.pool_tokens), inputs.page_rows())).unwrap();
            let mut exact = request.clone();
            exact.pool = cuteafd_loader_placement::placement::planner::Pin::Exact(admitted.solved.pool_tokens);
            pinned.admit(exact).unwrap()
        });
        assert_eq!(explicit.solved.pool_tokens, admitted.solved.pool_tokens);
        let mut fp8_inputs = inputs.clone();
        fp8_inputs.kv_format = cuteafd_core::GqaRowServingLayout::Fp8;
        let fp8_contract = fp8_inputs.prepare(&request).unwrap();
        for component in &contract.components {
            let ComponentKind::Allocation { template, .. } = &component.kind else { continue };
            if !template.id.starts_with("inkling2.kv.") { continue; }
            let fp8 = fp8_contract.components.iter().find(|candidate| matches!(&candidate.kind,
                ComponentKind::Allocation { template: other, .. } if other.id == template.id)).unwrap();
            let bf16_bytes = component.bytes.at(2048).unwrap();
            let fp8_bytes = fp8.bytes.at(2048).unwrap();
            // Admission includes exactly one measured allocation tail, so
            // compare each record-format payload through the allocator recipe.
            let mode = if placement == AttentionPlacement::Context && gpus == 2 { 2 } else { 1 };
            let heads = if gpus == 2 && placement != AttentionPlacement::Layers { cfg.kv_heads/2 } else { cfg.kv_heads };
            let tokens = 2048*64*mode;
            assert_eq!(bf16_bytes, cuteafd_loader_placement::placement::planner::sm120_request_backing(
                (tokens*4*heads*cfg.head_dim) as u64).unwrap());
            assert_eq!(fp8_bytes, cuteafd_loader_placement::placement::planner::sm120_request_backing(
                (tokens*(2*heads*cfg.head_dim+8*heads)) as u64).unwrap());
        }
        let fp8_admitted = fp8_inputs.admit(request).unwrap();
        assert!(fp8_admitted.solved.pool_tokens >= admitted.solved.pool_tokens);
        assert!(fp8_admitted.onboard >= admitted.onboard);
        assert!(admitted.solved.pool_tokens >= 1 << 20, "{placement:?} on {gpus} GPUs: {}", admitted.solved.pool_tokens);
        assert!(admitted.placement.layers.iter().all(|l| shared::INKLING2.runs(l.mode)));
        assert_eq!(admitted.placement.attention_placement, if gpus == 2 { placement } else { AttentionPlacement::Heads });
        if gpus == 2 {
            for layer in 0..cfg.layers {
                let stem = format!("{TEXT}layers.{layer}.mlp_norm.weight");
                let homes = targets.iter().filter(|t| t.arena.view(&stem).is_some()).map(|t| t.rank).collect::<Vec<_>>();
                match owners[layer] {
                    Some(owner) => assert_eq!(homes, [usize::from(owner)], "layer {layer}"),
                    None => assert_eq!(homes, [0, 1], "split layer {layer} replicates its norms"),
                }
                if owners[layer].is_none() {
                    // Half the heads' projections per rank, named per rank.
                    let q = format!("{TEXT}layers.{layer}.attn.wq_du.weight");
                    assert!(targets[0].arena.view(&format!("{q}#rank0")).is_some() && targets[1].arena.view(&format!("{q}#rank1")).is_some());
                    assert_eq!(targets[0].arena.view(&format!("{q}#rank0")).unwrap().bytes(), 6144 * 4608 * 2 / 2);
                }
            }
            assert!(admitted.placement.tp2.is_none_or(|t| t.peak_bytes[0] >= t.peak_bytes[1]));
            assert_eq!(admitted.placement.peer_row_bytes > 0, placement == AttentionPlacement::Context);
        }
    }
}

#[test]
fn head_split_native_sources_select_disjoint_rows_and_columns() -> anyhow::Result<()> {
    use crate::{families::inkling2::weight_layout::CoordinatorWeights, families::inkling2::weight_layout::NativeSource};
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use crate::placement::families::inkling2::layer_modes;
    let (dir, config, _) = fixture(Fixture::Exl3);
    let checkpoint = Checkpoint::open(dir.path())?;
    let cfg = Inkling2Config::from_hf(&config)?;
    let targets = CoordinatorWeights::plan(&checkpoint, &cfg, 2, &layer_modes(&cfg, 2, AttentionPlacement::Heads))?;
    for (name, rows, row_bytes, column_split) in [
        ("model.llm.layers.0.attn.wq_du.weight", 6144, 4608 * 2, false),
        ("model.llm.layers.0.attn.wo_ud.weight", 4608, 6144 * 2, true),
        ("model.llm.layers.3.attn.k_sconv.static_w", 4, 1024 * 2, true),
        ("model.llm.layers.0.attn.v_sconv.weight", 1024, 4 * 2, false),
        ("model.llm.layers.3.attn.v_sconv.weight_proj", 32, 4608 * 2, false),
    ] {
        for (rank, target) in targets.iter().enumerate() {
            let view = format!("{name}#rank{rank}");
            let source = NativeSource::new(&checkpoint, &view, rank)?;
            assert_eq!(source.name, name);
            assert_eq!(source.row_bytes, row_bytes);
            let half = if column_split { row_bytes } else { rows } / 2;
            let expected = rank * half..(rank + 1) * half;
            if column_split {
                assert_eq!(source.rows, 0..rows);
                assert_eq!(source.columns, expected);
            } else {
                assert_eq!(source.rows, expected);
                assert_eq!(source.columns, 0..row_bytes);
            }
            assert_eq!(target.arena.view(&view).unwrap().bytes(), rows * row_bytes / 2);
            assert!(NativeSource::new(&checkpoint, &view, 1 - rank).is_err());
        }
    }
    let vocab = cfg.vocab_size;
    for (rank, target) in targets.iter().enumerate() {
        let view = format!("model.llm.unembed.weight#rank{rank}");
        let source = NativeSource::new(&checkpoint, &view, rank)?;
        assert_eq!(source.rows, if rank == 0 { 0..100608 } else { 100608..vocab });
        assert_eq!(target.arena.view(&view).unwrap().bytes(), source.rows.len() * cfg.hidden * 2);
        assert!(target.arena.view("model.llm.unembed.weight").is_none());
    }
    assert!(targets[0].mount_load(&checkpoint)?.full_row_cache > 0);
    Ok(())
}

#[test]
fn eager_expert_headers_classify_inventory_and_roles_without_payload_ownership() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    for kind in [Fixture::Mxfp8, Fixture::Mixed, Fixture::Exl3] {
        let (dir, _, _) = fixture(kind);
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let inventory = Checkpoint::inventory_view(&view).unwrap();
        assert!(inventory.tensors.is_empty(), "classification evidence must not own payload");
        assert_eq!(inventory.shard_bytes, 0);
        for layer in 0..4 {
            let expected = match kind { Fixture::Mxfp8 => ExpertStorage::Mxfp8,
                Fixture::Mixed if layer < 3 => ExpertStorage::Nvfp4,
                Fixture::Mixed => ExpertStorage::Mxfp8, Fixture::Exl3 => ExpertStorage::Exl3 { bits: 4 } };
            assert_eq!(expert_storage(&inventory, layer).unwrap(), expected);
        }
        for local in [false, true] {
            let role = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(crate::FAMILIES, &view, local, false).unwrap();
            assert!(role.tensors.iter().all(|tensor| local || !tensor.meta.name.contains(".mlp.experts.")));
            assert_eq!(expert_storage(&role, 0).unwrap(), expert_storage(&inventory, 0).unwrap());
        }
    }
    for name in ["model.llm.layers.0.mlp.experts.w13_weight", "model.llm.layers.1.mlp.experts.w2_weight",
        "model.llm.layers.2.mlp.experts.0.gate_proj.trellis", "model.llm.layers.2.mlp.experts.0.up_proj.trellis",
        "model.llm.layers.2.mlp.experts.0.down_proj.trellis"] {
        assert!(INKLING2.eager_expert_header(name));
    }
    for name in ["mtp.model.llm.layers.0.mlp.experts.w13_weight", "model.llm.layers.bad.mlp.experts.w13_weight",
        "model.llm.layers.0.mlp.experts.1.gate_proj.trellis", "model.llm.layers.0.mlp.experts.w13_weight_scale"] {
        assert!(!INKLING2.eager_expert_header(name));
    }
}

fn check_small_bms_request_owners(solved: &crate::families::inkling2::bms_plan::SolvedSmall) -> anyhow::Result<()> {
    use crate::families::inkling2::bms_plan;
    use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::Receipt};
    let gpus = solved.inputs().gpus;
    let devices = &[1, 0][..gpus];
    assert_eq!(solved.request_ranks(devices, devices)?, (0, (gpus == 2).then_some(1)));
    assert!(solved.request_ranks(devices, &[0]).is_err());
    if gpus == 2 {
        assert!(solved.request_ranks(devices, &[0, 1]).is_err());
        assert!(solved.request_ranks(&[1, 1], &[1, 1]).is_err());
        let mut bad = solved.solved().clone();
        let peer = solved.candidate().ranks[1].seal_upload_id();
        bad.facts.allocations.retain(|a| a.id != peer);
        assert!(bms_plan::request_ranks(solved.inputs(), &bad, solved.candidate(), devices, devices).is_err());
    }

    // Generate the exact raw requests from the solved owner inventory.
    // Physical page curves add their driver tail separately.
    let mut address = 0x1000;
    let mut receipts = solved.candidate().ranks.iter().flat_map(|rank| &rank.owners).map(|owner| {
        let mut allocation = owner.after.clone();
        allocation.id = format!("retained.{}", allocation.id);
        let receipt = Receipt { allocation, address };
        address += owner.after.bytes + 16;
        receipt
    }).collect::<Vec<_>>();
    let plan = solved.solved();
    let contract = solved.request_contract(plan, &receipts)?;
    for rank in &solved.candidate().ranks {
        let id = rank.seal_upload_id();
        assert!(contract.components.iter().any(|c| matches!(&c.kind,
            ComponentKind::Allocation { template, .. } if template.id == id)));
    }
    let mirror = solved.candidate().ranks[gpus - 1].seal_upload_id();
    let index = receipts.iter().position(|r| r.allocation.id == format!("retained.{mirror}")).unwrap();
    let upload = receipts.remove(index);
    assert!(solved.request_contract(plan, &receipts).is_err());
    receipts.extend([upload.clone(), upload]);
    assert!(solved.request_contract(plan, &receipts).is_err());
    Ok(())
}

#[test]
fn inkling_bms_private_full_solver_small_tp1_tp2() -> anyhow::Result<()> {
    use crate::{families::inkling2::admission, families::inkling2::admission::Coordinator, families::inkling2::admission::FactsRequest, families::inkling2::admission::SelectedWeights, families::inkling2::bms_plan};
    use crate::placement::families::inkling2 as shared;
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::Onboard, placement::ResidentWeights};
    use cuteafd_loader_placement::{placement::planner::Operation, placement::planner::PrefillShape, placement::planner::Recipe, placement::planner::ComponentKind, placement::planner::Location};
    use cuteafd_core::GqaRowServingLayout as L;
    let (dir,config,_)=fixture_with_geometry(Fixture::Mxfp8,384,8,true);
    use crate::{families::inkling2::recurrent_draft::source_shapes, families::inkling2::recurrent_draft::RecurrentBlockConfig};
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_core::GqaPlaneKvLayout as Draft;
    let cfg=Inkling2Config::from_hf(&config)?;
    let draft = source_shapes(&RecurrentBlockConfig::from_hf(&config)?)?.into_iter()
        .map(|(name, shape)| testing::t(name, "BF16", &shape)).collect::<Vec<_>>();
    testing::write_safetensors(&dir.path().join("mtp.safetensors"), &draft);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let checkpoint=Checkpoint::open_view(&view)?;
    let catalog=cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES)?;
    let manifest=bms_plan::test_manifest()?;
    let revision=bms_plan::pinned_revision()?;
    let shape=PrefillShape {rows:256,waves:1};
    for gpus in [1,2] {
        for global in [L::I4m,L::I8I4m] {
            let request=FactsRequest {
                vision:plan::MediaMode::Off,vision_replicas:1,media_cache_bytes:None,
                checkpoint:&checkpoint,catalog:&catalog,cfg:&cfg,kv_format:global,swa_format:L::I8,drafter:None,
                manifest_path:None,manifest:Some(manifest.clone()),
                coordinator:Coordinator::Measured {samples:vec![(96<<30,96<<30,95<<30);gpus],loaded_code:vec![0;gpus]},
                attention:AttentionPlacement::Heads,spark_ranks:2,spark_bytes:1<<40,
                prefill:shape,decode_graphs:false,decode_graph_buckets:false,decode_rows:64,context_tokens:4096,pool_tokens:Some(8192),target_pool_tokens:None,
                sequences:4,host:(512<<30,480<<30),host_cache_bytes:Some(512<<20),prefix_entries:8,prefix_mark_budget:2<<30,
                replies:cuteafd_core::spark_reply::SparkReplyFormats::default(),
                head:cuteafd_loader_plan::plan::layout::LayoutOptions::default().bf16_target_head,expert_usage:false,
                resident_weight_limit:ResidentWeights(u64::MAX),
            };
            let weights=||SelectedWeights::new(&checkpoint,&cfg,gpus,AttentionPlacement::Heads,false);
            assert!(admission::gather_with_weights(&request,weights()?).is_err());
            let prepared=admission::gather_bms_with_weights(&request,weights()?,&revision)?;
            let layout = bms_plan::guard(global, false, Some(Draft::Fp8), request.vision)?;
            assert!(bms_plan::guard(global, true, Some(Draft::Fp8), request.vision).is_err());
            assert!(bms_plan::guard(global, false, Some(Draft::I8), request.vision).is_err());
            let eager_request = FactsRequest {
                drafter: Some(crate::families::inkling2::draft::Selection { kv_cache: Draft::Fp8, sms: 188 }),
                host_cache_bytes: Some(0), ..request
            };
            let eager_weights = SelectedWeights::new(&checkpoint, &cfg, gpus, AttentionPlacement::Heads, true)?;
            let eager = admission::gather_bms_with_weights(&eager_request, eager_weights, &revision)?;
            let mut inputs = eager.inputs().clone();
            let req = shared::request(inputs.context, Some(8192), Onboard::Layers(0), shape, Operation::Serving,
                inputs.resident_weight_limit, eager_request.replies);
            check_small_bms_request_owners(&eager.admit(req)?)?;
            inputs.drafter.as_mut().unwrap().layout.runtime[gpus - 1].kv_cache = Draft::I8;
            assert!(bms_plan::PreparedSmall::new(inputs.clone(), layout).is_err());
            inputs.drafter.as_mut().unwrap().layout.runtime.pop();
            assert!(bms_plan::PreparedSmall::new(inputs, layout).is_err());
            let c=prepared.prototype();
            let geom=cuteafd_core::prefix::HostCacheGeometry {unit_rows:64,page_bytes:c.host_page_bytes,
                mark_bytes:c.host_mark_bytes,draft_bytes:0,draft_page_bytes:0};
            let expected=geom.resolve(request.host_cache_bytes,4096,4,512<<30,geom.chunk_bytes()).unwrap();
            assert_eq!(prepared.inputs().host_prefix.quota_bytes,expected);
            assert_eq!(prepared.inputs().host_prefix.chunk_bytes,geom.chunk_bytes().min(expected.max(1)));
            assert_eq!(prepared.inputs().prefix_mark_slots,crate::families::inkling2::draft::prefix_mark_slots(
                4,8,c.mark_budget_bytes,0,2<<30,true)?);
            let req=shared::request(prepared.inputs().context,Some(8192),Onboard::Layers(0),shape,Operation::Serving,
                prepared.inputs().resident_weight_limit,request.replies);
            let contract=prepared.prepare(&req)?;
            for rank in &c.ranks {
                let page=rank.bms.geometry.page.stride() as u64;
                let name=format!("inkling2.kv.5.{}.records",rank.rank);
                let component=contract.components.iter().find(|component|matches!(&component.kind,
                    ComponentKind::Allocation {template,..} if template.id==name)).unwrap();
                assert_eq!(component.bytes.at(97)?,cuteafd_loader_placement::placement::planner::sm120_request_backing(97*page)?);
                let mirror=rank.bms_owner_ids()[2].clone()+".upload";
                assert_eq!(contract.components.iter().filter(|c|matches!(&c.kind,ComponentKind::DriverPageTables {backing,..}
                    if backing==&mirror)).count(),gpus);
            }
            let solved=prepared.admit(req)?;
            check_small_bms_request_owners(&solved)?;
            let mut bad=solved.solved().clone();
            bad.facts.allocations.iter_mut().find(|a|a.id=="inkling2.kv.5.0.records").unwrap().bytes -= 1;
            assert!(solved.candidate().validate_solved(&bad).is_err());
            assert_eq!(solved.solved().pool_tokens,8192);
            for rank in 0..gpus {
                let location=Location::coordinator(rank as u8);
                assert_eq!(solved.solved().facts.allowances.iter().filter(|a|a.location==location
                    && cuteafd_loader_placement::placement::sampled_baseline::is_source(&a.source)).map(|a|a.bytes).sum::<u64>(),1<<30);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUTEAFD_DEPLOYMENT_TEST_HF_HOME and CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"]
fn installed_small_bms_commit_oracle_admits_eager_rank_owners() -> anyhow::Result<()> {
    use crate::{families::inkling2::admission, families::inkling2::admission::Coordinator, families::inkling2::admission::FactsRequest, families::inkling2::admission::SelectedWeights, families::inkling2::bms_plan, families::inkling2::draft};
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::CoordinatorCard, placement::Onboard, placement::ResidentWeights, placement::inventory::PRO_TOTAL_BYTES, placement::planner::Operation, placement::planner::PrefillShape};
    use crate::placement::families::inkling2 as shared;
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_core::{GqaPlaneKvLayout as Draft, GqaRowServingLayout as Layout};
    let home = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?);
    let snapshot = cuteafd_loader_io::model_cache_dir(&home, "wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC")
        .join("snapshots/6caa0ba08eb564ddc88b98df06ac73e853cc559e");
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let checkpoint = Checkpoint::open_view(&view)?;
    let cfg = Inkling2Config::from_hf(&checkpoint.config)?;
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, crate::FAMILIES)?;
    let path = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?);
    let manifest = std::sync::Arc::new(serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path)?)?);
    let pin = bms_plan::pinned_revision()?;
    let prefill = PrefillShape { rows: 64, waves: 1 };
    for gpus in [1, 2] {
        for kv_format in [Layout::I4m, Layout::I8I4m] {
            let facts = FactsRequest {
                vision: plan::MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
                checkpoint: &checkpoint, catalog: &catalog, cfg: &cfg, kv_format, swa_format: Layout::I8,
                drafter: Some(draft::Selection { kv_cache: Draft::Fp8, sms: 188 }),
                manifest_path: Some(&path), manifest: Some(manifest.clone()),
                coordinator: Coordinator::Planned { cards: vec![CoordinatorCard::planned(PRO_TOTAL_BYTES, Some(188)); gpus] },
                attention: AttentionPlacement::Heads, spark_ranks: 4, spark_bytes: 121 << 30,
                prefill, decode_graphs: false, decode_graph_buckets: false, decode_rows: 64, context_tokens: 0, pool_tokens: Some(65536),
                target_pool_tokens: None, sequences: 4, host: (512 << 30, 480 << 30),
                host_cache_bytes: Some(0), prefix_entries: 8, prefix_mark_budget: 2 << 30,
                replies: Default::default(), head: plan::layout::LayoutOptions::default().bf16_target_head,
                expert_usage: false, resident_weight_limit: ResidentWeights(u64::MAX),
            };
            let weights = || SelectedWeights::new(&checkpoint, &cfg, gpus, AttentionPlacement::Heads, true);
            assert!(admission::gather_with_weights(&facts, weights()?).is_err());
            assert!(bms_plan::guard(kv_format, true, Some(Draft::Fp8), facts.vision).is_err());
            assert!(bms_plan::guard(kv_format, false, Some(Draft::I8), facts.vision).is_err());
            let prepared = admission::gather_bms_with_weights(&facts, weights()?, &pin)?;
            let inputs = prepared.inputs();
            assert!(inputs.graph_reserve.iter().all(|bytes| *bytes == 0));
            assert_eq!(inputs.drafter.as_ref().unwrap().layout.runtime.len(), gpus);
            assert!(inputs.prefix_mark_slots > 0);
            let request = shared::request(inputs.context, facts.pool_tokens, Onboard::Layers(12), prefill,
                Operation::Serving, inputs.resident_weight_limit, facts.replies);
            let solved = prepared.admit(request)?;
            check_small_bms_request_owners(&solved)?;
            println!("Small {kv_format:?} TP{gpus} eager verified ranks, marks={}, pool={}",
                solved.inputs().prefix_mark_slots, solved.solved().pool_tokens);
        }
    }
    Ok(())
}

#[test]
fn inkling2_plan_and_gather_refuse_undersized_host_cache_and_accept_zero_and_minimum() -> anyhow::Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let (dir, config, _) = fixture_with_experts(Fixture::Mxfp8, 384, 8);
    let draft = crate::families::inkling2::recurrent_draft::source_shapes(
        &crate::families::inkling2::recurrent_draft::RecurrentBlockConfig::from_hf(&config)?,
    )?
    .into_iter()
    .map(|(name, shape)| testing::t(name, "BF16", &shape))
    .collect::<Vec<_>>();
    testing::write_safetensors(&dir.path().join("mtp.safetensors"), &draft);
    let run = |host_cache_bytes, draft_ownership: cuteafd_loader_plan::plan::spec::DraftOwnership| {
        cuteafd_loader_plan::plan::testing::plan_with_families(
            dir.path(),
            &PlanOptions {
                placement: plan::ExpertPlacement::from_spark_ranks(4),
                attention_placement: Some(AttentionPlacement::Heads),
                draft_ownership: Some(draft_ownership),
                vision: plan::MediaMode::Off,
                audio: plan::MediaMode::Off,
                layout: Some(plan::layout::LayoutOptions {
                    host_memory: Some(testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![96 << 30],
                    mimo_prefix_entries: 8,
                    inkling_dspark: draft_ownership == cuteafd_loader_plan::plan::spec::DraftOwnership::BundledDspark,
                    host_cache_bytes,
                    ..Default::default()
                }),
                ..Default::default()
            },
            crate::FAMILIES,
        )
    };
    for (draft_ownership, min_mib) in [
        (cuteafd_loader_plan::plan::spec::DraftOwnership::None, 512u64),
        (cuteafd_loader_plan::plan::spec::DraftOwnership::BundledDspark, 768u64),
    ] {
        let min_bytes = min_mib << 20;
        let off = run(Some(0), draft_ownership)?;
        assert!(off.fits && off.placement_supported, "{draft_ownership:?} off: {:?}", off.hints);
        for (bad, size_text) in [(1u64, "1 B".to_string()), (min_bytes - (1 << 20), format!("{} MiB", min_mib - 1))] {
            let msg = match run(Some(bad), draft_ownership) {
                Err(err) => format!("{err:#}"),
                Ok(report) => {
                    assert!(!report.fits || !report.placement_supported, "inkling2 {draft_ownership:?} must refuse {bad}");
                    report.hints.iter().map(|h| format!("{}: {}", h.what, h.how)).collect::<Vec<_>>().join(" | ")
                }
            };
            assert!(
                msg.contains(&size_text)
                    && msg.contains(&format!("HOST_CACHE_BYTES to at least {min_mib} MiB"))
                    && msg.contains("or to 0 to turn it off"),
                "inkling2 {draft_ownership:?} bad={bad}: {msg}"
            );
        }
        let at_min = run(Some(min_bytes), draft_ownership)?;
        assert!(at_min.fits && at_min.placement_supported, "{draft_ownership:?} min: {:?}", at_min.hints);
        // Auto on a 1 GiB host cleanly disables the host tier instead of failing as undersized.
        let small_auto = cuteafd_loader_plan::plan::testing::plan_with_families(
            dir.path(),
            &PlanOptions {
                placement: plan::ExpertPlacement::from_spark_ranks(4),
                attention_placement: Some(AttentionPlacement::Heads),
                draft_ownership: Some(draft_ownership),
                vision: plan::MediaMode::Off,
                audio: plan::MediaMode::Off,
                layout: Some(plan::layout::LayoutOptions {
                    host_memory: Some((1 << 30, 900 << 20)),
                    rtx_bytes: vec![96 << 30],
                    mimo_prefix_entries: 8,
                    inkling_dspark: draft_ownership == cuteafd_loader_plan::plan::spec::DraftOwnership::BundledDspark,
                    host_cache_bytes: None,
                    ..Default::default()
                }),
                ..Default::default()
            },
            crate::FAMILIES,
        );
        match small_auto {
            Ok(report) => {
                assert_eq!(report.host_budget_bytes, 0);
                assert!(
                    report.hints.iter().all(|h| !h.what.contains("can store nothing") && !h.what.contains("resolves to zero")),
                    "{draft_ownership:?} small auto: {:?}",
                    report.hints
                );
            }
            Err(err) => {
                let msg = format!("{err:#}");
                assert!(
                    !msg.contains("can store nothing") && !msg.contains("resolves to zero"),
                    "{draft_ownership:?} small auto err: {msg}"
                );
            }
        }
    }
    Ok(())
}
