use super::*;

fn check_arenas(inventory: &WeightInventory) -> Result<()> {
    let arenas = inventory.coordinator_arenas()?;
    let components = inventory.components(1)?;
    assert_eq!(arenas.len(), inventory.ranks);
    for (rank, arena) in arenas.iter().enumerate() {
        let owners = inventory.owners.iter().filter(|owner|
            owner.allocation.location == Location::coordinator(rank as u8)
                && !owner.allocation.id.contains(".shared.layer.")).collect::<Vec<_>>();
        assert_eq!(arena.views().len(), owners.len());
        let mut regions = arena.views().values().copied().collect::<Vec<_>>();
        regions.sort_by_key(|view| view.offset());
        let mut end = 0;
        for view in regions {
            assert_eq!(view.offset() % 256, 0);
            assert!(view.offset() >= end);
            end = view.offset() + view.bytes();
        }
        assert_eq!(end, arena.bytes());
        let roots = components.iter().filter_map(|component| match &component.kind {
            ComponentKind::Allocation { template, .. } if template.location == Location::coordinator(rank as u8)
                && template.view.is_none() => Some(template), _ => None,
        }).collect::<Vec<_>>();
        assert_eq!(roots.len(), 1, "no legacy payload allocations beside target root");
        assert_eq!((roots[0].id.as_str(), roots[0].bytes), (arena.id(), arena.bytes() as u64));
        let tails = components.iter().filter_map(|component| match &component.kind {
            ComponentKind::AllocationGranularity(owner) if owner.location == Location::coordinator(rank as u8)
                => Some(owner), _ => None,
        }).collect::<Vec<_>>();
        assert_eq!(tails.len(), 1);
        assert_eq!(tails[0].backings.len(), 1);
        assert_eq!(tails[0].backings[0].backing, arena.id());
        assert_eq!(tails[0].backings[0].requests, [arena.bytes() as u64]);
        for owner in owners {
            assert_eq!(arena.view(&owner.allocation.id).unwrap().bytes() as u64, owner.allocation.bytes);
            assert_eq!(owner.allocation.lifetime, Lifetime::RESIDENT);
            let alias = components.iter().find_map(|component| match &component.kind {
                ComponentKind::Allocation { template, .. } if template.id == owner.allocation.id => Some(template), _ => None,
            }).unwrap();
            assert_eq!(alias.view.as_ref().unwrap().backing, arena.id());
        }
        let weights = components.iter().filter_map(|component| match &component.kind {
            ComponentKind::ResidentWeight(owner) if owner.id == arena.id() => Some(owner.weights.0), _ => None,
        }).sum::<u64>();
        assert_eq!(weights, arena.payload_bytes() as u64);
    }
    for owner in inventory.owners.iter().filter(|owner| owner.allocation.location == Location::PINNED) {
        let allocation = components.iter().find_map(|component| match &component.kind {
            ComponentKind::Allocation { template, .. } if template.id == owner.allocation.id => Some(template), _ => None,
        }).unwrap();
        assert_eq!(allocation, &owner.allocation);
    }
    Ok(())
}

#[test]
fn coordinator_arenas_preserve_selected_rank_operands_and_exclude_transients() -> Result<()> {
    let (config, tensors) = testing::glm5_compact_weights();
    let (core_config, core_tensors) = core_checkpoint(256, true);
    for (config, tensors) in [(&config, &tensors), (&core_config, &core_tensors)] {
        for ranks in [1, 2] {
            for owners in [None, Some([1u8, 0].as_slice())] {
                if ranks == 1 && owners.is_some() { continue; }
                for bf16 in [false, true] {
                    for home in [EmbeddingHome::Device(0), EmbeddingHome::HostPinned] {
                        check_arenas(&ordinary(config, tensors, ranks, owners, bf16, home))?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn rotary_inventory_rejects_invalid_and_overflowing_geometry_before_mutation() -> Result<()> {
    let (config, tensors) = testing::glm5_compact_weights();
    for ranks in [1, 2] {
        let mut inventory = ordinary(&config, &tensors, ranks, None, false, EmbeddingHome::Device(0));
        let before = inventory.owners.len();
        for (context, dim) in [(0, 64), (64, 0), (64, 63), (u64::MAX, 64), (u64::MAX / 8 + 1, 2)] {
            assert!(inventory.add_rotary(context, dim).is_err());
            assert_eq!(inventory.owners.len(), before);
        }
        assert_eq!(inventory.add_rotary(64, 64)?, 64 * 64 * 4);
        assert_eq!(inventory.owners.len(), before + ranks);
        assert_eq!(inventory.add_rotary(64, 64)?, 64 * 64 * 4);
        assert_eq!(inventory.owners.len(), before + ranks);
        assert!(inventory.add_rotary(65, 64).is_err());
        check_arenas(&inventory)?;
    }
    Ok(())
}

#[test]
fn native_attention_mount_separates_native_and_converted_read_owners() -> Result<()> {
    use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
    use cuteafd_loader_placement::{formats::native_attention::NativeLayout, shared::dense_read::MountLoad, shared::dense_read::STEP_BYTES};
    let mut layout = NativeLayout { stem: "o_proj".into(), shape: [6144, 8192],
        fp8: false, rank: 0, ranks: 2, split: CoreSplit::Input };
    let bf16 = native_attention_mount(&layout, [6144, 16384], false)?;
    assert_eq!(bf16, MountLoad { pinned_source: STEP_BYTES as u64,
        full_row_cache: (2 * STEP_BYTES) as u64, pinned_tables: 0, ..Default::default() });
    layout.fp8 = true;
    let fp8 = native_attention_mount(&layout, [6144, 16384], false)?;
    assert_eq!(fp8, bf16);
    let converted = native_attention_mount(&layout, [6144, 16384], true)?;
    assert!(converted.pinned_source <= STEP_BYTES as u64);
    assert_eq!(converted.full_row_cache, 2 * converted.pinned_source);
    assert!(converted.pinned_tables > 0);
    let inventory = WeightInventory { ranks: 2, owners: vec![], core_loading: Default::default(),
        dense_mount: converted };
    let components = inventory.loading_components(1)?;
    assert_eq!(components.len(), 3);
    for owner in converted.allocations("glm.load.dense_mount") {
        assert!(owner.id.starts_with("glm.load.dense_mount."));
        assert_eq!(owner.lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
    }
    Ok(())
}
use crate::{plan::testing, plan::testing::Tensor, plan::testing::exl3, plan::testing::t, plan::testing::write_snapshot};

fn ordinary(
    config: &serde_json::Value,
    tensors: &[Tensor],
    ranks: usize,
    owners: Option<&[u8]>,
    bf16: bool,
    embedding: EmbeddingHome,
) -> WeightInventory {
    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), config, tensors, None);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    WeightInventory::from_checkpoint(&checkpoint, ranks, 2, owners, bf16, false, embedding).unwrap()
}

fn core_checkpoint(vocab: usize, core_head: bool) -> (serde_json::Value, Vec<Tensor>) {
    let (mut config, tensors) = testing::glm5_compact_weights();
    config["vocab_size"] = serde_json::json!(vocab);
    let cfg = GlmDsaConfig::from_hf(&config).unwrap();
    let tensors = tensors.into_iter().filter(|t| !t.0.ends_with("_scale_inv"))
        .flat_map(|(name, dtype, mut shape)| {
            if ["lm_head.weight", "model.embed_tokens.weight"].contains(&name.as_str()) {
                shape[0] = vocab;
            }
            let stem = name.strip_suffix(".weight").filter(|stem|
                crate::families::glm5::core::split(&cfg, stem).is_some()
                    && (core_head || *stem != "lm_head"));
            if let Some(stem) = stem {
                let n = if stem.ends_with("kv_a_proj_with_mqa") { shape[0].next_multiple_of(128) }
                    else { shape[0] };
                exl3(stem, n, shape[1], 6)
            } else {
                vec![(name, if dtype == "F8_E4M3" { "BF16" } else { dtype }, shape)]
            }
        }).collect();
    (config, tensors)
}


#[test]
fn bf16_target_keeps_attention_indexer_dense_and_shared_owners_native() -> Result<()> {
    let (config, tensors) = testing::glm5_compact_weights();
    let tensors = tensors.into_iter().filter(|tensor| !tensor.0.ends_with("_scale_inv"))
        .map(|(name, dtype, shape)| (name, if dtype == "F8_E4M3" { "BF16" } else { dtype }, shape))
        .collect::<Vec<_>>();
    for ranks in [1, 2] {
        let inventory = ordinary(&config, &tensors, ranks, None, true, EmbeddingHome::Device(0));
        assert!(inventory.owners.iter().all(|owner| !owner.format.contains("fp8")));
        for group in ["attention", "indexer", "dense", "shared_expert"] {
            assert!(inventory.owners.iter().any(|owner| owner.group == group && owner.format == "bf16"), "{group}");
        }
        check_arenas(&inventory)?;
    }
    Ok(())
}

fn bytes(inventory: &WeightInventory, suffix: &str) -> u64 {
    inventory
        .owners
        .iter()
        .find(|owner| owner.allocation.id.ends_with(suffix))
        .unwrap_or_else(|| panic!("missing {suffix}"))
        .allocation
        .bytes
}

#[test]
fn checkpoint_owners_match_loader_floors_splits_and_pinned_embedding() {
    let (config, tensors) = testing::glm5_compact_weights();
    let inventory = ordinary(&config, &tensors, 2, None, false, EmbeddingHome::HostPinned);
    assert_eq!(
        bytes(&inventory, "gpu.0.layer.0.operand.w_q_b_fp8"),
        128 * 256
    );
    assert_eq!(bytes(&inventory, "gpu.0.layer.0.operand.w_q_b_scale"), 256);
    assert_eq!(bytes(&inventory, "gpu.0.layer.1.operand.gate.bias"), 256);
    assert_eq!(
        bytes(&inventory, "gpu.0.layer.0.operand.w_qkv_a_kscale"),
        (256 + 192) * 2 * 4
    );
    let embedding = inventory
        .owners
        .iter()
        .find(|o| o.allocation.id == "glm.weights.embedding")
        .unwrap();
    assert_eq!(embedding.allocation.location, Location::PINNED);
    assert_eq!(embedding.allocation.bytes, 64 * 256 * 2);
    let groups = inventory.resident_groups().unwrap();
    assert_eq!(
        groups.iter().flatten().map(|g| g.2).sum::<u64>(),
        inventory
            .owners
            .iter()
            .filter(|o| o.allocation.location != Location::PINNED)
            .map(|o| o.allocation.bytes)
            .sum::<u64>()
    );
    assert!(inventory.components(0).is_err());
    let components = inventory.components(16).unwrap();
    check_arenas(&inventory).unwrap();
    let resources: Vec<_> = components.iter().filter_map(|component| {
        if let ComponentKind::ResidentWeight(owner) = &component.kind { Some(owner) } else { None }
    }).collect();
    assert_eq!(resources.len(), inventory.ranks + 1);
    for location in [Location::PINNED, Location::coordinator(0), Location::coordinator(1)] {
        let payload = inventory.owners.iter().filter(|owner| owner.allocation.location == location)
            .map(|owner| owner.allocation.bytes).sum::<u64>();
        let resources = resources.iter().filter(|owner| owner.location == location).collect::<Vec<_>>();
        assert_eq!(resources.len(), 1);
        assert_eq!(resources[0].weights.0, payload);
    }

    // Scalar FP8 projections request exact small grids; native block KV-B stays block FP8.
    let converted: Vec<_> = tensors
        .iter()
        .flat_map(|(name, dtype, shape)| {
            let scalar = !name.contains(".indexer.") && !name.contains(".kv_b_proj.");
            if name.ends_with("_scale_inv") && scalar {
                return vec![];
            }
            let mut out = vec![(name.clone(), *dtype, shape.clone())];
            if *dtype == "F8_E4M3" && scalar {
                out.push(t(format!("{name}_scale"), "F32", &[]));
                out.push(t(
                    format!("{}input_scale", name.strip_suffix("weight").unwrap()),
                    "F32",
                    &[],
                ));
            }
            out
        })
        .collect();
    let modelopt = ordinary(
        &config,
        &converted,
        2,
        None,
        false,
        EmbeddingHome::Device(0),
    );
    assert_eq!(bytes(&modelopt, "gpu.0.layer.0.operand.w_q_b_scale"), 8);
    assert_eq!(bytes(&modelopt, "gpu.0.layer.0.operand.w_o_scale"), 256);
    for rank in 0..2 {
        for name in ["w_gate_up_tscale", "w_down_tscale"] {
            assert_eq!(
                bytes(&modelopt, &format!("gpu.{rank}.layer.0.operand.{name}")),
                256
            );
        }
    }

    let owned = ordinary(
        &config,
        &tensors,
        2,
        Some(&[1, 0]),
        false,
        EmbeddingHome::Device(0),
    );
    assert!(!owned.owners.iter().any(|o| {
        o.allocation
            .id
            .starts_with("glm.weights.gpu.0.layer.0.operand.w_q")
    }));
    assert_eq!(bytes(&owned, "gpu.1.layer.0.operand.w_q_b_fp8"), 256 * 256);
    for rank in 0..2 {
        assert_eq!(
            bytes(&owned, &format!("gpu.{rank}.layer.0.operand.w_gate_up_fp8")),
            512 * 256
        );
    }
}

#[test]
fn bf16_and_k6_owners_keep_distinct_payload_and_vector_requests() {
    let (config, tensors) = testing::glm5_compact_weights();
    let bf16: Vec<_> = tensors
        .into_iter()
        .filter(|t| !t.0.ends_with("_scale_inv"))
        .map(|(name, dtype, shape)| (name, if dtype == "F8_E4M3" { "BF16" } else { dtype }, shape))
        .collect();
    let inventory = ordinary(&config, &bf16, 2, None, true, EmbeddingHome::Device(0));
    assert_eq!(
        bytes(&inventory, "gpu.0.layer.0.operand.w_q_b"),
        128 * 256 * 2
    );
    assert_eq!(
        bytes(&inventory, "gpu.1.layer.1.operand.w_down"),
        256 * 128 * 2
    );
    assert!(
        !inventory
            .owners
            .iter()
            .any(|o| o.allocation.id.ends_with("w_qkv_a_kscale"))
    );

    let (config, core) = core_checkpoint(256, true);
    let inventory = ordinary(
        &config,
        &core,
        2,
        Some(&[0, 1]),
        false,
        EmbeddingHome::Device(0),
    );
    assert_eq!(
        bytes(&inventory, "gpu.0.layer.0.core.kv_a.payload"),
        256 * 256 * 6 / 8
    );
    assert_eq!(bytes(&inventory, "gpu.0.layer.0.core.q_b.suh"), 512);
    assert_eq!(bytes(&inventory, "gpu.1.layer.0.core.down.suh"), 512);
    assert_eq!(bytes(&inventory, "gpu.0.core.head.svh"), 512);
    assert!(
        !inventory
            .owners
            .iter()
            .any(|o| o.allocation.id.contains(".operand.w_gate_up"))
    );
}

#[test]
fn core_load_payload_peak_adds_full_source_to_one_local_pack_not_ranks_or_layers() {
    let (config, tensors) = core_checkpoint(256, true);
    for ranks in [1, 2] {
        let choices: Vec<_> = if ranks == 1 { vec![None] }
            else { vec![None, Some([0, 1]), Some([1, 0])] };
        for owners in choices {
            let inventory = ordinary(&config, &tensors, ranks,
                owners.as_ref().map(|o| o.as_slice()), false, EmbeddingHome::Device(0));
            // Dense gate/up/down dominate this compact checkpoint. The marker is
            // read on host; vectors are duplicated only on the unsplit dimension.
            let source = 512 * 256 * 6 / 8 + (512 + 256) * 2 + 4;
            let packed = 512 * 256 * 6 / 8 / ranks + (512 / ranks + 256) * 2;
            assert_eq!(inventory.core_loading.heap_payload_bytes, (source + packed) as u64);
            assert_eq!(inventory.core_loading.sync_upload_bytes,
                (512 * 256 * 6 / 8 / ranks) as u64);
            let components = inventory.loading_components(16).unwrap();
            assert_eq!(components.len(), 2);
            let ComponentKind::Allowance(allowance) = &components[1].kind else { panic!("heap is not exact") };
            assert_eq!(allowance.location, Location::HOST);
            assert_eq!(allowance.lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
            assert!(allowance.assumed && allowance.source.contains("unmeasured"));
            assert_eq!(allowance.bytes, (source + packed) as u64);
            assert_eq!(components[1].bytes.at(16).unwrap(), allowance.bytes);
        }
    }
    let (config, tensors) = testing::glm5_compact_weights();
    let plain = ordinary(&config, &tensors, 2, None, false, EmbeddingHome::Device(0));
    assert_eq!(plain.core_loading, CoreLoading::default());
    assert_eq!(plain.dense_mount.pinned_source, 1 << 20);
    assert_eq!(plain.loading_components(16).unwrap().len(), 1);
    assert!(plain.loading_components(0).is_err());
}

#[test]
fn unsplit_k6_head_can_set_both_heap_and_single_upload_maxima() {
    let (config, tensors) = core_checkpoint(2048, true);
    for ranks in [1, 2] {
        let inventory = ordinary(&config, &tensors, ranks, None, false, EmbeddingHome::HostPinned);
        let packed = 2048 * 256 * 6 / 8 + (2048 + 256) * 2;
        assert_eq!(inventory.core_loading.heap_payload_bytes, packed * 2 + 4);
        assert_eq!(inventory.core_loading.sync_upload_bytes, 2048 * 256 * 6 / 8);
        assert_eq!(inventory.loading_components(8).unwrap().len(), 2);
    }
    let (config, tensors) = core_checkpoint(2048, false);
    let body = ordinary(&config, &tensors, 2, None, false, EmbeddingHome::Device(0));
    assert_eq!(body.core_loading.sync_upload_bytes, 512 * 256 * 6 / 8 / 2);
    assert!(body.core_loading.heap_payload_bytes < (2048 * 256 * 6 / 8) * 2);
}

#[test]
fn kv_b_and_rows_admit_one_pinned_mount_owner() {
    use cuteafd_loader_placement::{shared::dense_read::PINNED_FLOOR_BYTES, shared::dense_read::STEP_BYTES};
    let (config, tensors) = testing::glm5_compact_weights();
    for (ranks, owners) in [(1, None), (2, None), (2, Some([0, 1])), (2, Some([1, 0]))] {
        for bf16 in [false, true] {
            let tensors = if bf16 { tensors.iter().filter(|t| !t.0.ends_with("_scale_inv"))
                .map(|(name, dtype, shape)| (name.clone(), if *dtype == "F8_E4M3" { "BF16" } else { *dtype }, shape.clone()))
                .collect() } else { tensors.clone() };
            let inventory = ordinary(&config, &tensors, ranks,
                owners.as_ref().map(|owners| owners.as_slice()), bf16, EmbeddingHome::HostPinned);
            assert_eq!(inventory.dense_mount.pinned_source, PINNED_FLOOR_BYTES as u64);
            let owners = inventory.dense_mount.allocations("glm.load.dense_mount");
            assert_eq!(owners.len(), 1);
            assert_eq!(owners[0].location, Location::PINNED);
            assert_eq!(owners[0].lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
            assert_eq!(inventory.loading_components(16).unwrap().len(), 1);
        }
    }
    assert_eq!(kv_b_window(448 * 512 * 2, 0).unwrap(), STEP_BYTES / (448 * 512 * 2));
    assert!(kv_b_window(STEP_BYTES, 4).is_err());
    assert!(kv_b_window(0, 0).is_err());
    let cols: usize = 6144;
    let window = dequant_window(cols).unwrap();
    let extent = |rows: usize| rows * cols + rows.div_ceil(128) * cols.div_ceil(128) * 4;
    assert_eq!(window % 128, 0);
    assert!(extent(window) <= STEP_BYTES && extent(window + 128) > STEP_BYTES);
}

#[test]
fn fused_glm_groups_diagnose_mixed_storage_before_loading() -> Result<()> {
    let (config, tensors) = testing::glm5_compact_weights();
    for (tensor, group, program) in [
        ("model.layers.0.self_attn.kv_b_proj.weight", "attention", "glm_producer"),
        ("model.layers.0.mlp.down_proj.weight", "FFN", "glm_ffn_i"),
    ] {
        let mut tensors = tensors.clone();
        tensors.retain(|t| t.0 != format!("{tensor}_scale_inv"));
        tensors.iter_mut().find(|t| t.0 == tensor).unwrap().1 = "BF16";
        let root = tempfile::tempdir()?;
        write_snapshot(root.path(), &config, &tensors, None);
        let checkpoint = Checkpoint::open(root.path())?;
        let error = WeightInventory::from_checkpoint(&checkpoint, 2, 2, None,
            true, false, EmbeddingHome::Device(0)).unwrap_err().to_string();
        assert!(error.contains(tensor) && error.contains(group) && error.contains(program), "{error}");
    }
    Ok(())
}

#[test]
fn bf16_kv_b_loading_refuses_bad_geometry() {
    let (config, mut tensors) = core_checkpoint(256, true);
    tensors.iter_mut().find(|t| t.0 == "model.layers.0.self_attn.kv_b_proj.weight")
        .unwrap().2[0] -= 1;
    let root = tempfile::tempdir().unwrap();
    write_snapshot(root.path(), &config, &tensors, None);
    let checkpoint = Checkpoint::open(root.path()).unwrap();
    assert!(WeightInventory::from_checkpoint(&checkpoint, 2, 2, None,
        false, false, EmbeddingHome::Device(0)).is_err());
}

#[test]
fn row_reader_refuses_bad_members_and_scales() {
    let (config, tensors) = testing::glm5_compact_weights();
    let root = tempfile::tempdir().unwrap();
    write_snapshot(root.path(), &config, &tensors, None);
    let checkpoint = Checkpoint::open(root.path()).unwrap();
    let source = "model.layers.0.self_attn.indexer.wk.weight";
    let names = [source.to_owned(), "model.layers.0.self_attn.indexer.weights_proj.weight".into()];
    for bad in 0..10 {
        let mut tensors = checkpoint.tensors.clone();
        let name = match bad {
            0..=2 | 8..=9 => source,
            7 => names[1].as_str(),
            _ => "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
        };
        let meta = &mut tensors.iter_mut().find(|t| t.meta.name == name).unwrap().meta;
        match bad {
            0 => meta.dtype = DType::F32,
            1 => meta.shape.pop().map(|_| ()).unwrap(),
            2 => meta.byte_length -= 1,
            3 => meta.dtype = DType::Bf16,
            4 => meta.shape[0] += 1,
            5 => meta.byte_length -= 1,
            6 => tensors.retain(|t| t.meta.name != name),
            7 => { meta.shape[1] /= 2; meta.byte_length /= 2; }
            8 => { meta.dtype = DType::Bf16; meta.shape = vec![usize::MAX, 2]; }
            // Each member fits, but the coexisting raw-source sum overflows.
            9 => {
                let rows = u64::MAX / (256 * 2);
                meta.dtype = DType::Bf16;
                meta.shape = vec![rows as usize, 256];
                meta.byte_length = rows * 256 * 2;
            }
            _ => unreachable!(),
        }
        let headers = Headers(tensors.iter().map(|t| (t.meta.name.as_str(), &t.meta)).collect());
        assert!(row_mount(&headers, &names).is_err(), "mutation {bad}");
    }
    let headers = Headers(checkpoint.tensors.iter().map(|t| (t.meta.name.as_str(), &t.meta)).collect());
    assert!(row_mount(&headers, &[]).is_err());
    assert!(row_mount(&headers, &[names[0].clone(), "missing".into()]).is_err());
}

#[test]
fn core_load_payload_overflow_refuses_before_updating_maxima() {
    use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
    let layout = CoreWeightLayout { stem: "projection".into(), side: TrellisSide::Output,
        rank: 0, ranks: 1, shape: [128, 128], bytes: 128 * 128 * 6 / 8 + 512,
        bits: 6, codebook: Exl3Codebook::Mcg };
    let mut loading = CoreLoading::default();
    assert!(loading.include(u64::MAX, &layout).is_err());
    assert_eq!(loading, CoreLoading::default());
    let bad = CoreWeightLayout { bytes: layout.bytes - 1, ..layout };
    assert!(loading.include(1, &bad).is_err());
    assert_eq!(loading, CoreLoading::default());
}

#[test]
fn checkpoint_owners_refuse_missing_sources_and_invalid_block_splits() {
    let (config, tensors) = testing::glm5_compact_weights();
    let dir = tempfile::tempdir().unwrap();
    let check = |tensors: &[Tensor], ranks, owners: Option<&[u8]>, home| {
        write_snapshot(dir.path(), &config, tensors, None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        WeightInventory::from_checkpoint(&checkpoint, ranks, 2, owners, false, false, home)
    };
    assert!(check(&tensors, 0, None, EmbeddingHome::Device(0)).is_err());
    assert!(check(&tensors, 2, Some(&[0]), EmbeddingHome::Device(0)).is_err());
    assert!(check(&tensors, 2, None, EmbeddingHome::Device(2)).is_err());
    let missing: Vec<_> = tensors
        .iter()
        .filter(|t| t.0 != "model.layers.0.self_attn.q_b_proj.weight_scale_inv")
        .cloned()
        .collect();
    assert!(check(&missing, 2, None, EmbeddingHome::Device(0)).is_err());
    let mut broken = tensors.clone();
    broken
        .iter_mut()
        .find(|t| t.0 == "model.layers.0.self_attn.q_b_proj.weight")
        .unwrap()
        .2[0] = 128;
    assert!(check(&broken, 2, None, EmbeddingHome::Device(0)).is_err());
    broken = tensors.clone();
    broken
        .iter_mut()
        .find(|t| t.0 == "model.layers.0.self_attn.q_b_proj.weight_scale_inv")
        .unwrap()
        .1 = "BF16";
    assert!(check(&broken, 2, None, EmbeddingHome::Device(0)).is_err());
    assert!(product(&[u64::MAX, 2]).is_err());
    assert!(sum([u64::MAX, 1]).is_err());
    let mut inventory = check(&tensors, 2, None, EmbeddingHome::Device(0)).unwrap();
    inventory.add_peer_routers(&[1]).unwrap();
    assert_eq!(bytes(&inventory, "gpu.1.layer.1.operand.gate.bias"), 256);
    let arena = inventory.coordinator_arenas().unwrap().remove(1);
    let id = "glm.weights.gpu.1.layer.1.operand.gate.bias";
    let offset = arena.view(id).unwrap().offset() as u64;
    let components = inventory.components(1).unwrap();
    assert!(components.iter().any(|component| matches!(&component.kind,
        ComponentKind::Allocation { template, .. } if template.id == id
            && template.view.as_ref().is_some_and(|view| view.backing == arena.id() && view.offset == offset))));
    assert_eq!(components.iter().filter(|component| matches!(&component.kind,
        ComponentKind::AllocationGranularity(tail) if tail.location == Location::coordinator(1))).count(), 1);
    assert!(inventory.add_peer_routers(&[1]).is_err());
    assert!(inventory.add_peer_routers(&[0]).is_err());
}
