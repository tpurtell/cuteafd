use super::*;
use crate::shared::fitq2_staging::HostArenaSink;
use cuteafd_loader_glm54::families::glm54::{launch::LaunchRequest, testing, Purpose};
use cuteafd_loader_io::formats::fitq2::fixture::patterned_bytes;
use cuteafd_loader_placement::formats::fitq2::DenseTileTransform::{
    Fq6StagedOrder, Plain8LaneOrder,
};
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill};
use rustix::fs::{setxattr, XattrFlags};
use std::{os::unix::fs::FileExt, path::Path};

#[test]
fn pushed_group_matches_mounted() -> Result<()> {
    let model = tempfile::tempdir()?;
    let installed = tempfile::tempdir()?;
    // Keep every layer and operand but shrink the matrices for the CPU fixture.
    let cfg = GlmLoopConfig {
        hidden: 512,
        heads: 4,
        q_lora_rank: 256,
        kv_lora_rank: 256,
        index_heads: 16,
        dense_intermediate: 512,
        moe_intermediate: 512,
        experts: 16,
        ..testing::small()
    };
    let root = model.path();
    testing::write_group(&cfg, root, cfg.first_moe_layer);
    let view = CheckpointView::select(root, CoreView::Original)?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(root.join("model.safetensors"))?;
    // write_group leaves exact tensors, embedding codes and the head sparse.
    for (name, record) in &view.fitq2().unwrap().records {
        for (field, part) in &record.parts {
            if field == "data" || field == "u8" || name == catalog::HEAD {
                let dtype = match part.dtype {
                    cuteafd_core::DType::F32 => "F32",
                    cuteafd_core::DType::Bf16 => "BF16",
                    _ => "U8",
                };
                let data = patterned_bytes(part.byte_offset, dtype, part.byte_length as usize);
                file.write_all_at(&data, part.byte_offset)?;
            }
        }
    }
    setxattr(
        root,
        "user.sparknest.cluster",
        br#"{"me":"test"}"#,
        XattrFlags::empty(),
    )?;
    setxattr(
        root.join("model.safetensors"),
        "user.sparknest.hosts",
        br#"["test"]"#,
        XattrFlags::empty(),
    )?;
    let view = CheckpointView::select(root, CoreView::Original)?;
    let catalog = testing::open(cfg, &view)?;
    let programs = testing::install(
        installed.path(),
        &catalog.cfg,
        catalog.routed_programs(&view)?,
        |_| 1 << 20,
    );
    check::<1>(&view, &catalog, &programs)?;
    check::<2>(&view, &catalog, &programs)
}

fn check<const N: usize>(view: &CheckpointView, catalog: &Catalog, programs: &Path) -> Result<()> {
    // Exercise a nonzero RoPE initializer offset and a short last block.
    let context = (1 << 16) + 128;
    let launch = Launch::open(
        view,
        catalog.clone().into(),
        &LaunchRequest {
            purpose: Purpose::Plan,
            programs,
            sms: &[188; N],
            sparks: 2,
            decode_rows: 64,
            prefill_rows: 256,
            waves: 1,
            context,
            sequences: 4,
            prefill: fitq_prefill::Request::Auto,
            decode: fitq_decode::Request::AUTO,
        },
    )?;
    let group = Group::<N>::new(&launch)?;
    let budgets = group.demand()?.map(|d| d.staging.bytes().unwrap());
    let mut layers = Vec::new();
    for rank in 0..N {
        for transform in [Fq6StagedOrder, Plain8LaneOrder] {
            assert!(
                launch.dense.cards[rank]
                    .staging
                    .iter()
                    .any(|p| p.tile_transform == transform),
                "missing {transform:?} on rank {rank}/{N}"
            );
        }
        let mut staged = launch
            .bank
            .card_layers(view, rank, &[catalog.cfg.first_moe_layer])?;
        layers.push(staged.remove(0).1);
    }
    push_fitq2_dense::check_group_landing(
        view,
        group.layouts(),
        group.contract(&|view, rank, staging| group.selection(view, rank, staging)),
        budgets,
        &layers.try_into().unwrap(),
        |rank| {
            let card = &launch.dense.cards[rank];
            let mut sink = HostArenaSink::new(card.arena.clone());
            let plan = fills(catalog, view, card, rank, N)?;
            stage(view, &catalog.cfg, &plan, context, &mut sink)?;
            stage_dense_projections(view.snapshot(), &card.staging, &mut sink)?;
            stage_plain8_rot64(view.snapshot(), &card.plain8_rot64, &mut sink)?;
            Ok(sink)
        },
    )
}

/// Stock `fitq v2.0.1` mount-vs-push parity on BOTH TP1 and TP2 with:
/// - `--head fq6` (`lm_head.weight` `Kind::InputRotated` `rot_in=128, rot_out=1`)
/// - Decoded trunk `kv_a_proj_with_mqa` (`Kind::Decoded` `rot_in=128, rot_out=64`)
/// - `--protect auto` BF16 `shared_experts.{gate,up,down}_proj`, dense `mlp.down_proj`, and `self_attn.o_proj`
///   (verifying TP2 column-split along K matches bit-for-bit between mount and push!).
#[test]
fn stock_fitq2_pushed_group_matches_mounted_with_bf16_tp2_down_and_fq6_head() -> Result<()> {
    let model = tempfile::tempdir()?;
    let installed = tempfile::tempdir()?;
    let cfg = GlmLoopConfig {
        hidden: 512,
        heads: 4,
        q_lora_rank: 256,
        kv_lora_rank: 256,
        index_heads: 16,
        dense_intermediate: 512,
        moe_intermediate: 512,
        experts: 16,
        ..testing::small()
    };
    let root = model.path();
    let keep = |name: &str| {
        name.ends_with(".self_attn.q_a_proj.weight")
            || (name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") && !name.contains(".layers.0."))
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
            || name.ends_with(".layers.0.mlp.down_proj.weight")
            || name.ends_with(".layers.1.self_attn.o_proj.weight")
            || name.ends_with(".layers.0.self_attn.indexer.wk.weight")
            || name.ends_with(".layers.0.self_attn.indexer.wq_b.weight")
    };
    testing::write_stock_fitq2_with(&cfg, root, keep, |_| "fq6", testing::expert_code, true, true, |_| {});
    let view = CheckpointView::select(root, CoreView::Original)?;
    let file = std::fs::OpenOptions::new().write(true).open(root.join("model.safetensors"))?;
    for (name, record) in &view.fitq2().unwrap().records {
        // Leave already-filled decoded fq6 records (lm_head, L0 kv_a, vision) & their signs intact;
        // populate exact BF16/F32 tensors, int8row embedding codes, and non-decoded encoded records.
        if name == catalog::HEAD
            || name.starts_with("HEAD.in.")
            || name.starts_with(catalog::VISION)
            || name.starts_with("VISION.in.")
            || name.ends_with(".layers.0.self_attn.kv_a_proj_with_mqa.weight")
            || name == "L0.in.core.k512"
        {
            continue;
        }
        for (field, part) in &record.parts {
            if field == "data" || field == "u8" || field == "streams" || field == "s_row" || field == "out_signs" || field == "bits" {
                let dtype = match part.dtype {
                    cuteafd_core::DType::F32 => "F32",
                    cuteafd_core::DType::Bf16 => "BF16",
                    _ => "U8",
                };
                let data = patterned_bytes(part.byte_offset, dtype, part.byte_length as usize);
                file.write_all_at(&data, part.byte_offset)?;
            }
        }
    }
    setxattr(root, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(root.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let view = CheckpointView::select(root, CoreView::Original)?;
    let catalog = testing::open(cfg, &view)?;
    let programs = testing::install(
        installed.path(),
        &catalog.cfg,
        catalog.routed_programs(&view)?,
        |_| 1 << 20,
    );
    check_stock::<1>(&view, &catalog, &programs)?;
    check_stock::<2>(&view, &catalog, &programs)
}

fn check_stock<const N: usize>(view: &CheckpointView, catalog: &Catalog, programs: &Path) -> Result<()> {
    let context = (1 << 16) + 128;
    let launch = Launch::open(
        view,
        catalog.clone().into(),
        &LaunchRequest {
            purpose: Purpose::Plan,
            programs,
            sms: &[188; N],
            sparks: 2,
            decode_rows: 64,
            prefill_rows: 256,
            waves: 1,
            context,
            sequences: 4,
            prefill: fitq_prefill::Request::Auto,
            decode: fitq_decode::Request::AUTO,
        },
    )?;
    let group = Group::<N>::new(&launch)?;
    let budgets = group.demand()?.map(|d| d.staging.bytes().unwrap());
    let mut layers = Vec::new();
    for rank in 0..N {
        let mut staged = launch.bank.card_layers(view, rank, &[catalog.cfg.first_moe_layer])?;
        layers.push(staged.remove(0).1);
    }
    push_fitq2_dense::check_group_landing(
        view,
        group.layouts(),
        group.contract(&|view, rank, staging| group.selection(view, rank, staging)),
        budgets,
        &layers.try_into().unwrap(),
        |rank| {
            let card = &launch.dense.cards[rank];
            let mut sink = HostArenaSink::new(card.arena.clone());
            let plan = fills(catalog, view, card, rank, N)?;
            stage(view, &catalog.cfg, &plan, context, &mut sink)?;
            stage_dense_projections(view.snapshot(), &card.staging, &mut sink)?;
            stage_plain8_rot64(view.snapshot(), &card.plain8_rot64, &mut sink)?;
            Ok(sink)
        },
    )
}

#[test]
fn pushed_native_non128_stock_package_matches_mounted() -> Result<()> {
    use cuteafd_ffi::fitq2_plain8::{
        program_name, scratch_bytes, Fitq2Plain8Phase as Phase, Fitq2Plain8Rot64Spec as Spec,
    };

    let model = tempfile::tempdir()?;
    let installed = tempfile::tempdir()?;
    let cfg = GlmLoopConfig {
        hidden: 512,
        heads: 4,
        q_lora_rank: 256,
        kv_lora_rank: 256,
        index_heads: 16,
        dense_intermediate: 512,
        moe_intermediate: 512,
        experts: 16,
        ..testing::small()
    };
    let root = model.path();
    let keep = |name: &str| {
        name.ends_with(".self_attn.q_a_proj.weight")
            || name.ends_with(".self_attn.kv_b_proj.weight")
            || name.contains(".mlp.shared_experts.")
            || name.ends_with(".layers.0.mlp.down_proj.weight")
            || name.ends_with(".layers.1.self_attn.o_proj.weight")
            || name.ends_with(".layers.0.self_attn.indexer.wk.weight")
            || name.ends_with(".layers.0.self_attn.indexer.wq_b.weight")
    };
    testing::write_stock_fitq2_with(
        &cfg,
        root,
        keep,
        |name| if name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") { "plain8" } else { "fq6" },
        testing::expert_code,
        true,
        true,
        |_| {},
    );
    let view = CheckpointView::select_with_native_non128(root, CoreView::Original, true)?;
    let file = std::fs::OpenOptions::new().write(true).open(root.join("model.safetensors"))?;
    for (name, record) in &view.fitq2().unwrap().records {
        if name == catalog::HEAD
            || name.starts_with("HEAD.in.")
            || name.starts_with(catalog::VISION)
            || name.starts_with("VISION.in.")
        {
            continue;
        }
        for (field, part) in &record.parts {
            if matches!(field.as_str(), "data" | "u8" | "streams" | "s_row" | "out_signs" | "bits") {
                let dtype = match part.dtype {
                    cuteafd_core::DType::F32 => "F32",
                    cuteafd_core::DType::Bf16 => "BF16",
                    _ => "U8",
                };
                let data = patterned_bytes(part.byte_offset, dtype, part.byte_length as usize);
                file.write_all_at(&data, part.byte_offset)?;
            }
        }
    }
    setxattr(root, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(root.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let view = CheckpointView::select_with_native_non128(root, CoreView::Original, true)?;
    let catalog = testing::open(cfg, &view)?;
    ensure!(catalog.has_native_non128(), "expected native plain8_rot64 kv_a in GLM-5.4 stock package");
    let programs = testing::install(
        installed.path(),
        &catalog.cfg,
        catalog.routed_programs(&view)?,
        |_| 1 << 20,
    );
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&programs)?)?;
    let (k, n) = (catalog.cfg.hidden, catalog.cfg.kv_lora_rank + catalog.cfg.qk_rope_head_dim);
    let arr = manifest["programs"].as_array_mut().unwrap();
    for (phase, precision, live_rows, max_rows) in [
        (Phase::Decode, "a16", false, 128usize),
        (Phase::Decode, "a16", true, 128),
        (Phase::Prefill, "a8", false, 2048),
        (Phase::Prefill, "a16", false, 2048),
    ] {
        let spec = Spec {
            k,
            n,
            phase,
            min_rows: max_rows,
            precision,
            output_dtype: "bf16",
            prerotated: false,
            live_rows,
        };
        let mut ptrs = vec!["x", "payload", "suh", "svh", "scratch", "output"];
        if live_rows {
            ptrs.push("live_rows_ptr");
        }
        let scratch = scratch_bytes(max_rows, k, n, phase, precision, false)?;
        let mut geom = serde_json::json!({
            "abi_version": 1,
            "kind": "plain8",
            "rot_in": 128,
            "rot_out": 64,
            "phase": phase.as_str(),
            "precision": precision,
            "input_features": k,
            "output_features": n,
            "max_rows": max_rows,
            "output_dtype": "bf16",
            "prerotated": false,
            "exact_row_cap": max_rows,
        });
        if live_rows {
            geom["live_rows"] = serde_json::json!(true);
        }
        arr.push(serde_json::json!({
            "name": program_name(spec),
            "capacity_rows": max_rows,
            "geometry": geom,
            "pointers": ptrs.into_iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
            "scalars": [serde_json::json!({"type": "int32"}), serde_json::json!({"type": "int32"})],
            "scratch_bytes_at_capacity": {"scratch": scratch},
        }));
    }
    std::fs::write(&programs, serde_json::to_vec(&manifest)?)?;
    check_stock::<1>(&view, &catalog, &programs)?;
    check_stock::<2>(&view, &catalog, &programs)
}
