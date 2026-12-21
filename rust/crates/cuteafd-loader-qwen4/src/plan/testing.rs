//! Family-specific test fixtures for `cuteafd-loader-qwen4`.
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
pub use cuteafd_loader_plan::plan::testing::*;

/// Qwen's coordinator headers for `layers` target layers (and one native MTP
/// layer with `mtp`): the HF source tensors the serve-qwen4 loader reads, at
/// their real shapes, so a fixture's plan charges the loader's own arena
/// layouts (`weight_layout::coordinator_arenas`) and its resident inventory.
pub fn qwen4_coordinator(config: &Value, mtp: bool) -> Vec<Tensor> {
    use crate::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
    let cfg = Qwen4Config::from_hf(config).unwrap();
    let h = cfg.hidden;
    // The stream width hyper-connections mix over, and their low rank.
    let (stream, rank) = (cfg.hc_width(), cfg.hc_lowrank);
    let lm = "model.language_model";
    let mut out = vec![t(format!("{lm}.embed_tokens.weight"), "BF16", &[cfg.vocab_size, h]),
        t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
    // A hyper-connection site, at the installed checkpoint's shapes: norm over
    // the stream, low-rank down (row-joined with the block injection), up.
    let hyper = |out: &mut Vec<Tensor>, p: &str, inject: bool| {
        out.extend([t(format!("{p}.hc_norm.weight"), "BF16", &[stream]),
            t(format!("{p}.input_mix_weight_down.weight"), "BF16", &[rank, stream]),
            t(format!("{p}.input_mix_weight_up.weight"), "BF16", &[stream, rank])]);
        if inject { out.push(t(format!("{p}.block_inject_weight.weight"), "BF16", &[cfg.hc_count, stream])); }
    };
    let layer = |out: &mut Vec<Tensor>, p: String, attention: Qwen4Attention, ple: bool| {
        hyper(out, &format!("{p}.attn_hyper_connection"), true);
        hyper(out, &format!("{p}.mlp_hyper_connection"), true);
        match attention {
            Qwen4Attention::Gdn => {
                let a = format!("{p}.linear_attn");
                // [q; k; v] conv channels, then z, b and a: rows sum to layer_projections' w_in.
                out.extend([t(format!("{a}.in_proj_qkv.weight"), "BF16", &[cfg.gdn_conv_width(), h]),
                    t(format!("{a}.in_proj_z.weight"), "BF16", &[cfg.gdn_value_width(), h]),
                    t(format!("{a}.in_proj_b.weight"), "BF16", &[cfg.gdn_value_heads, h]),
                    t(format!("{a}.in_proj_a.weight"), "BF16", &[cfg.gdn_value_heads, h]),
                    t(format!("{a}.out_proj.weight"), "BF16", &[h, cfg.gdn_value_width()]),
                    t(format!("{a}.conv1d.weight"), "BF16", &[cfg.gdn_conv_width(), 1, cfg.conv_kernel]),
                    t(format!("{a}.A_log"), "BF16", &[cfg.gdn_value_heads]),
                    t(format!("{a}.dt_bias"), "BF16", &[cfg.gdn_value_heads]),
                    t(format!("{a}.norm.weight"), "BF16", &[cfg.gdn_head_dim])]);
            }
            Qwen4Attention::Full => {
                let a = format!("{p}.self_attn");
                let (hd, ihd) = (cfg.head_dim, cfg.index_head_dim);
                // Gated q, k, v and the indexer q/k: rows sum to layer_projections' w_in.
                out.extend([t(format!("{a}.q_proj.weight"), "BF16", &[2 * cfg.heads * hd, h]),
                    t(format!("{a}.k_proj.weight"), "BF16", &[cfg.kv_heads * hd, h]),
                    t(format!("{a}.v_proj.weight"), "BF16", &[cfg.kv_heads * hd, h]),
                    t(format!("{a}.indexer.index_qk_proj.weight"), "BF16", &[(cfg.index_heads + 1) * ihd, h]),
                    t(format!("{a}.o_proj.weight"), "BF16", &[h, cfg.heads * hd]),
                    t(format!("{a}.q_norm.weight"), "BF16", &[hd]),
                    t(format!("{a}.k_norm.weight"), "BF16", &[hd]),
                    t(format!("{a}.indexer.q_layernorm.weight"), "BF16", &[ihd]),
                    t(format!("{a}.indexer.k_layernorm.weight"), "BF16", &[ihd])]);
            }
        }
        let s = cfg.shared_intermediate;
        out.extend([t(format!("{p}.mlp.gate.weight"), "BF16", &[cfg.experts, h]),
            t(format!("{p}.mlp.shared_expert.gate_proj.weight"), "BF16", &[s, h]),
            t(format!("{p}.mlp.shared_expert.up_proj.weight"), "BF16", &[s, h]),
            t(format!("{p}.mlp.shared_expert_gate.weight"), "BF16", &[1, h]),
            t(format!("{p}.mlp.shared_expert.down_proj.weight"), "BF16", &[h, s])]);
        if ple {
            // Installed shapes: key/norms/conv over the stream, value over hidden;
            // key and value share columns, as their row concatenation requires.
            let e = format!("{p}.ple");
            out.extend([t(format!("{e}.key_proj.weight"), "BF16", &[stream, h]),
                t(format!("{e}.value_proj.weight"), "BF16", &[h, h]),
                t(format!("{e}.norm_key.weight"), "BF16", &[stream]),
                t(format!("{e}.norm_query.weight"), "BF16", &[stream]),
                t(format!("{e}.norm_conv.weight"), "BF16", &[stream]),
                t(format!("{e}.conv1d.weight"), "BF16", &[stream, 1, cfg.conv_kernel])]);
        }
    };
    hyper(&mut out, &format!("{lm}.hyper_connection_mixer"), false);
    for l in 0..cfg.layers {
        layer(&mut out, format!("{lm}.layers.{l}"), cfg.attention[l], cfg.ple_layers.contains(&l));
    }
    if mtp {
        layer(&mut out, "mtp.layers.0".into(), Qwen4Attention::Full, false);
        hyper(&mut out, "mtp.hyper_connection_mixer", false);
        out.extend([t("mtp.pre_fc_norm_hidden.weight", "BF16", &[cfg.hc_width()]),
            t("mtp.pre_fc_norm_embedding.weight", "BF16", &[h]),
            t("mtp.fc_hidden.weight", "BF16", &[h, h]),
            t("mtp.fc_embedding.weight", "BF16", &[h, h])]);
    }
    out
}


/// Write a header-complete Qwen4-35B-A3B-FP8 snapshot (with bundled 2048-width vision tower)
/// and sealed union `ProgramKit` sidecar beside `PROGRAMS.json`, returning the manifest path.
#[cfg(any(test, feature = "test-support"))]
pub fn write_qwen4_moe_fixture(
    snapshot_dir: &Path,
    kit_dir: &Path,
    attach_spark: bool,
) -> anyhow::Result<std::path::PathBuf> {
    use crate::{placement::families::qwen4::moe_plan::fixture::build_union_program_kit, placement::families::qwen4::moe_plan::fixture::synthetic_qwen4_moe_checkpoint};
    use cuteafd_core::DType;
    let ckpt = synthetic_qwen4_moe_checkpoint()?;
    let tensors: Vec<_> = ckpt
        .tensors
        .iter()
        .map(|entry| {
            let dtype = match &entry.meta.dtype {
                DType::Bf16 => "BF16",
                DType::F32 => "F32",
                DType::F8E4M3 => "F8_E4M3",
                DType::I64 => "I64",
                other => panic!("unexpected Qwen4 MoE dtype {other:?}"),
            };
            t(entry.meta.name.clone(), dtype, &entry.meta.shape)
        })
        .collect();
    write_snapshot(snapshot_dir, &ckpt.config, &tensors, None);
    fs::create_dir_all(kit_dir)?;
    let (manifest_path, _lib_path) = build_union_program_kit(kit_dir, attach_spark)?;
    Ok(manifest_path)
}





// Both the local inventory and the shared MC view writer determine the cached
// headers. In particular, FITQ storage changes can leave codebook and bits intact.
fn qwen4_moe_mc_template(dir: &Path, key: &str, build: impl FnOnce(&Path)) {
    const SOURCE: &str = concat!(
        include_str!("testing.rs"),
        include_str!("../../../cuteafd-loader-placement/src/plan/testing.rs"),
        include_str!("../../../cuteafd-loader-io/src/formats/exl3_storage.rs"),
        include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"),
        include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json"),
    );
    snapshot_with_source(dir, key, SOURCE.as_bytes(), build);
}

#[test]
fn qwen4_moe_mc_template_skips_legacy_headers_and_reuses_the_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let key = "qwen4-moe-mc-fitq-cache-test";
    cuteafd_loader_placement::plan::testing::header_templates::snapshot(dir.path(), key, |root| {
        fs::write(root.join("marker"), "legacy").unwrap();
    });
    qwen4_moe_mc_template(dir.path(), key, |root| {
        fs::write(root.join("marker"), "current").unwrap();
    });
    assert_eq!(fs::read(dir.path().join("marker")).unwrap(), b"current");
    fs::remove_file(dir.path().join("marker")).unwrap();
    qwen4_moe_mc_template(dir.path(), key, |_| panic!("matching builder rebuilt headers"));
    assert_eq!(fs::read(dir.path().join("marker")).unwrap(), b"current");
}

/// A complete synthetic MC checkpoint of Qwen4-35B-A3B in the #607 contract (section 5):
/// every tensor of the official publication at its exact header, with the target layers'
/// routed experts as per-expert uniform K`bits` EXL3 in `codebook`, the MTP module in source
/// BF16 with its routed experts as the two fused HF stacks every published MC quant keeps
/// (`mtp.layers.0.mlp.experts.gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I]), the PLE
/// table as 128 unscaled E4M3 shards plus one BF16 scale, and three core views (BF16
/// original, K6/K8 trellis over the keep-list). Headers only: payloads are sparse holes.
pub fn write_qwen4_moe_mc_snapshot(dir: &Path, codebook: &'static str, bits: usize) {
    qwen4_moe_mc_template(dir, &format!("qwen4-moe-mc-{codebook}-k{bits}-v2"), |dir| {
        write_qwen4_moe_mc_snapshot_uncached(dir, codebook, bits, None)
    });
}


/// MCQ #718: retain the two BF16 stacks in original and index one packed
/// expert shard from both compact views at the target package's routed width.
pub fn write_qwen4_moe_mc_snapshot_with_drafter(dir: &Path, codebook: &'static str, bits: usize) {
    qwen4_moe_mc_template(dir, &format!("qwen4-moe-mc-{codebook}-k{bits}-drafter-v2"), |dir| {
        write_qwen4_moe_mc_snapshot_uncached(dir, codebook, bits, Some(bits))
    });
}


/// Complete synthetic MC Qwen4-35B-A3B FITQ snapshot with arbitrary routed tier pair
/// (`tiers[0] == tiers[1]` for a flat single-tier checkpoint, `tiers[0] != tiers[1]` for a
/// 50/50 split across experts), explicit declared `bits` (including quarter-step mixed rates),
/// and `fitq_format` (`2` for FP16 row scales, `3` for FP32 row scales).
pub fn write_qwen4_moe_mc_fitq_snapshot(
    dir: &Path,
    tiers: [usize; 2],
    declared_bits: f64,
    fitq_format: u64,
) {
    let rate_tag = format!("{declared_bits:.2}").replace('.', "p");
    qwen4_moe_mc_template(
        dir,
        &format!("qwen4-moe-mc-fitq-f{fitq_format}-t{}-t{}-b{rate_tag}-v1", tiers[0], tiers[1]),
        |dir| {
            write_qwen4_moe_mc_snapshot_inner(
                dir,
                "fitq",
                tiers,
                Some(declared_bits),
                Some(fitq_format),
                None,
                false,
            )
        },
    );
}

pub(crate) fn write_qwen4_moe_mc_snapshot_uncached(dir: &Path, codebook: &str, bits: usize, draft_bits: Option<usize>) {
    write_qwen4_moe_mc_snapshot_inner(dir, codebook, [bits, bits], None, None, draft_bits, false);
}

fn write_qwen4_moe_mc_snapshot_inner(
    dir: &Path,
    codebook: &str,
    target_tiers: [usize; 2],
    declared_bits: Option<f64>,
    fitq_format: Option<u64>,
    draft_bits: Option<usize>,
    quantized_mtp: bool,
) {
    let drafter = draft_bits.is_some();
    let mut native_draft = Vec::new();
    let mut compact_draft = Vec::new();
    use crate::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
    let mut config = qwen4_moe_mc_config(codebook, target_tiers[0]);
    if let Some(rate) = declared_bits {
        config["quantization_config"]["bits"] = if rate.fract() == 0.0 { json!(rate as usize) } else { json!(rate) };
    }
    if let Some(fmt) = fitq_format {
        config["quantization_config"][cuteafd_loader_io::formats::exl3_storage::FITQ_FORMAT_KEY] = json!(fmt);
    }
    let f32_srow = fitq_format == Some(cuteafd_loader_io::formats::exl3_storage::FITQ_FORMAT_F32);
    let codebook = config["quantization_config"]["codebook"].as_str().unwrap();
    let cfg = Qwen4Config::from_moe_hf(&config).expect("qwen4_moe geometry");
    let (h, i, hc, shared) = (cfg.hidden, cfg.moe_intermediate, cfg.hc_width(), cfg.shared_intermediate);
    let mut tensors = vec![t("lm_head.weight", "BF16", &[cfg.vocab_size, h]),
        t("model.language_model.embed_tokens.weight", "BF16", &[cfg.vocab_size, h])];
    let mut core = std::collections::BTreeMap::new();
    let mixer = |tensors: &mut Vec<Tensor>, root: &str, inject: bool| {
        tensors.push(t(format!("{root}.hc_norm.weight"), "BF16", &[hc]));
        tensors.push(t(format!("{root}.input_mix_weight_down.weight"), "BF16", &[cfg.hc_lowrank, hc]));
        tensors.push(t(format!("{root}.input_mix_weight_up.weight"), "BF16", &[hc, cfg.hc_lowrank]));
        if inject { tensors.push(t(format!("{root}.block_inject_weight.weight"), "BF16", &[cfg.hc_count, hc])); }
    };
    for (root, count) in [("model.language_model", cfg.layers), ("mtp", cfg.mtp_layers)] {
        mixer(&mut tensors, &format!("{root}.hyper_connection_mixer"), false);
        for layer in 0..count {
            let stem = format!("{root}.layers.{layer}");
            let mut dense = vec![(format!("{stem}.mlp.gate.weight"), vec![cfg.experts, h]),
                (format!("{stem}.mlp.shared_expert.gate_proj.weight"), vec![shared, h]),
                (format!("{stem}.mlp.shared_expert.up_proj.weight"), vec![shared, h]),
                (format!("{stem}.mlp.shared_expert.down_proj.weight"), vec![h, shared]),
                (format!("{stem}.mlp.shared_expert_gate.weight"), vec![1, h])];
            for site in ["attn_hyper_connection", "mlp_hyper_connection"] { mixer(&mut tensors, &format!("{stem}.{site}"), true); }
            if root == "mtp" || cfg.attention[layer] == Qwen4Attention::Full {
                let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                let a = format!("{stem}.self_attn");
                dense.extend([(format!("{a}.q_proj.weight"), vec![2 * q, h]), (format!("{a}.k_proj.weight"), vec![kv, h]),
                    (format!("{a}.v_proj.weight"), vec![kv, h]), (format!("{a}.o_proj.weight"), vec![h, q]),
                    (format!("{a}.q_norm.weight"), vec![cfg.head_dim]), (format!("{a}.k_norm.weight"), vec![cfg.head_dim]),
                    (format!("{a}.indexer.index_qk_proj.weight"), vec![(cfg.index_heads + 1) * cfg.index_head_dim, h]),
                    (format!("{a}.indexer.k_layernorm.weight"), vec![cfg.index_head_dim]),
                    (format!("{a}.indexer.q_layernorm.weight"), vec![cfg.index_head_dim])]);
            } else {
                let a = format!("{stem}.linear_attn");
                let (v, c, out) = (cfg.gdn_value_heads, cfg.gdn_conv_width(), cfg.gdn_value_width());
                dense.extend([(format!("{a}.A_log"), vec![v]), (format!("{a}.dt_bias"), vec![v]),
                    (format!("{a}.conv1d.weight"), vec![c, 1, cfg.conv_kernel]), (format!("{a}.in_proj_a.weight"), vec![v, h]),
                    (format!("{a}.in_proj_b.weight"), vec![v, h]), (format!("{a}.in_proj_qkv.weight"), vec![c, h]),
                    (format!("{a}.in_proj_z.weight"), vec![out, h]), (format!("{a}.norm.weight"), vec![cfg.gdn_head_dim]),
                    (format!("{a}.out_proj.weight"), vec![h, out])]);
            }
            for (name, shape) in dense {
                let stem = name.strip_suffix(".weight").unwrap_or(&name);
                if root != "mtp" && crate::families::qwen4::core::compact_core_shape(&cfg, stem).is_some() {
                    core.insert(name.clone(), shape.clone());
                }
                tensors.push(t(name, "BF16", &shape));
            }
            let routed = if root == "mtp" {
                let original = if drafter { &mut native_draft } else { &mut tensors };
                original.push(t(format!("{stem}.mlp.experts.gate_up_proj"), "BF16", &[cfg.experts, 2 * i, h]));
                original.push(t(format!("{stem}.mlp.experts.down_proj"), "BF16", &[cfg.experts, h, i]));
                if !drafter { continue; }
                &mut compact_draft
            } else { &mut tensors };
            for expert in 0..cfg.experts {
                let expert_bits = if root == "mtp" {
                    draft_bits.unwrap_or(target_tiers[0])
                } else {
                    target_tiers[expert % 2]
                };
                for (proj, n, k) in [("gate", i, h), ("up", i, h), ("down", h, i)] {
                    let mut proj_tensors = exl3_codebook(&format!("{stem}.mlp.experts.{expert}.{proj}_proj"), n, k,
                        expert_bits, codebook);
                    if f32_srow {
                        for tensor in &mut proj_tensors {
                            if tensor.0.ends_with(".fitq_srow") {
                                tensor.1 = "F32";
                            }
                        }
                    }
                    routed.extend(proj_tensors);
                }
            }
        }
    }
    core.insert("lm_head.weight".into(), vec![cfg.vocab_size, h]);
    for (name, shape) in [("fc_embedding.weight", vec![h, h]), ("fc_hidden.weight", vec![h, h]),
        ("pre_fc_norm_embedding.weight", vec![h]), ("pre_fc_norm_hidden.weight", vec![hc])] {
        tensors.push(t(format!("mtp.{name}"), "BF16", &shape));
    }
    let ple = format!("model.language_model.layers.{}.ple", cfg.ple_layers[0]);
    for (name, shape) in [("conv1d.weight", vec![hc, 1, cfg.ple_conv]), ("key_proj.weight", vec![hc, h]),
        ("norm_key.weight", vec![hc]), ("norm_query.weight", vec![hc]), ("norm_conv.weight", vec![hc]),
        ("value_proj.weight", vec![h, h])] {
        tensors.push(t(format!("{ple}.{name}"), "BF16", &shape));
    }
    for (name, size) in [("layer_multipliers", cfg.ngram_size), ("ngram_heads_offsets", cfg.ple_rows()),
        ("ngram_heads_vocab_sizes", cfg.ple_rows())] {
        tensors.push(t(format!("{ple}.ple_embedding.{name}"), "I64", &[size]));
    }
    let rows = (crate::families::qwen4::NgramHasher::from_config(cfg.vocab_size, 10_000_000, cfg.ngram_size,
        cfg.heads_per_ngram, 0, 1234, cfg.eos).rows() as usize).next_multiple_of(512);
    for shard in 0..128 {
        tensors.push(t(format!("{ple}.ple_embedding.ngram_embedding.shard_{shard}.weight"), "F8_E4M3",
            &[rows / 128, cfg.ple_dim / cfg.ple_rows()]));
    }
    tensors.push(t(format!("{ple}.ple_embedding.ngram_embedding.weight_scale"), "BF16", &[1]));
    for (name, shape) in [("patch_embed.proj.weight", vec![1152, 3, 2, 16, 16]), ("patch_embed.proj.bias", vec![1152]),
        ("pos_embed.weight", vec![2304, 1152]), ("merger.norm.weight", vec![1152]), ("merger.norm.bias", vec![1152]),
        ("merger.linear_fc1.weight", vec![4608, 4608]), ("merger.linear_fc1.bias", vec![4608]),
        ("merger.linear_fc2.weight", vec![h, 4608]), ("merger.linear_fc2.bias", vec![h])] {
        tensors.push(t(format!("model.visual.{name}"), "BF16", &shape));
    }
    for block in 0..27 {
        let root = format!("model.visual.blocks.{block}");
        for (proj, n, k) in [("attn.qkv", 3456, 1152), ("attn.proj", 1152, 1152), ("mlp.linear_fc1", 4304, 1152),
            ("mlp.linear_fc2", 1152, 4304)] {
            tensors.push(t(format!("{root}.{proj}.weight"), "BF16", &[n, k]));
            tensors.push(t(format!("{root}.{proj}.bias"), "BF16", &[n]));
        }
        for norm in ["norm1", "norm2"] {
            tensors.push(t(format!("{root}.{norm}.weight"), "BF16", &[1152]));
            tensors.push(t(format!("{root}.{norm}.bias"), "BF16", &[1152]));
        }
    }
    if quantized_mtp {
        // #1079 uses the target width for the drafter core, independent of expert bits.
        for (name, _, shape) in &tensors {
            if name.starts_with("mtp.") && (name.ends_with("_proj.weight")
                || matches!(name.as_str(), "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight")) {
                core.insert(name.clone(), shape.clone());
            }
        }
    }
    write_mc_views(dir, &config, &tensors, &core, &Default::default(), &native_draft, &compact_draft);
    // The manifest's codebook declaration (#607 contract 5.1): MCG/MUL1 name their multiplier,
    // FITQ requires its feature and declares none.
    let path = dir.join(cuteafd_loader_placement::plan::checkpoint::mc::MC_MANIFEST);
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    match codebook {
        "fitq" => manifest["required_features"] = json!([cuteafd_loader_placement::plan::checkpoint::mc::FITQ_FEATURE]),
        "mcg" => manifest["exl3_codebook"] = json!({"name": "mcg", "multiplier": 0xCBAC_1FEDu64}),
        _ => manifest["exl3_codebook"] = json!({"name": "mul1", "multiplier": 0x83DC_D12Du64}),
    }
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
}


#[test]
fn fp8_compact_keeps_bundled_mtp_native() -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    use crate::families::qwen4::{Qwen4Config, core};
    let dir = tempfile::tempdir()?;
    write_qwen4_moe_mc_snapshot_inner(dir.path(), "mcg", [4, 4], None, None, Some(4), true);
    let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
    let checkpoint = Checkpoint::open_view(&view)?;
    let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
    assert_eq!(core::fp8_projections(&cfg, &checkpoint)?.len(), core::expected(&cfg).len());
    for name in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight", "mtp.layers.0.mlp.experts.gate_up_proj"] {
        assert!(checkpoint.header(name).is_some(), "{name}");
        assert!(!checkpoint.converts_to_fp8(name), "{name}");
    }
    Ok(())
}

#[test]
fn compact_bundled_mtp_owns_a_separate_whole_rank_zero_arena() -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    use crate::families::qwen4::{Qwen4Config, core, resident::Qwen4Representation, weight_layout};
    let dir = tempfile::tempdir()?;
    write_qwen4_moe_mc_snapshot_inner(dir.path(), "mcg", [4, 4], None, None, Some(4), true);
    for mode in [CoreView::K6Compact, CoreView::K8Compact] {
        let mut checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), mode)?)?;
        let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
        let selected = Qwen4Representation { fp8_projections: false, fp8_head: false };
        let target = weight_layout::compact_core(&checkpoint, &cfg)?;
        assert!(target.keys().all(|stem| !stem.starts_with("mtp.")));
        let draft = core::compact_mtp_projections(&cfg, &checkpoint, &target)?;
        assert_eq!(draft.len(), 10);
        let owners: Vec<_> = (0..cfg.layers).map(|i| usize::from(i >= cfg.layers / 2)).collect();
        let both = weight_layout::coordinator_arenas(&checkpoint, &cfg, &owners, 2, true, selected, 0)?;
        let fixed = weight_layout::CoordinatorArenaPlan::new(&checkpoint, &cfg, true, selected, 0)?;
        assert_eq!(both, fixed.arenas_for_owners(&owners, 2)?);
        assert_eq!(both.len(), 3);
        assert_eq!(both[2].0, 0);
        assert_eq!(both[2].1.id(), "qwen4/mtp/rank0");
        for (stem, projection) in &draft {
            for (name, bytes) in weight_layout::compact_weight(projection)?.arena_tensors(stem)? {
                assert_eq!(both[2].1.view(&name).unwrap().bytes(), bytes);
            }
            assert!(both[2].1.view(&format!("{stem}.weight")).is_none());
        }
        checkpoint.tensors.retain(|t| !t.meta.name.starts_with("mtp.fc_hidden."));
        checkpoint.weight_map.retain(|name, _| !name.starts_with("mtp.fc_hidden."));
        assert!(core::compact_mtp_projections(&cfg, &checkpoint, &target).unwrap_err()
            .to_string().contains("incomplete"));
        assert_eq!(both[..2], weight_layout::coordinator_arenas(&checkpoint, &cfg, &owners, 2, false, selected, 0)?);
    }
    Ok(())
}

#[test]
fn legacy_bundled_mtp_keeps_native_fc_slots() -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    use crate::families::qwen4::{Qwen4Config, resident::Qwen4Representation, weight_layout};
    let dir = tempfile::tempdir()?;
    write_qwen4_moe_mc_snapshot_with_drafter(dir.path(), "mcg", 4);
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::K6Compact)?)?;
    let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
    let selected = Qwen4Representation { fp8_projections: false, fp8_head: false };
    let both = weight_layout::coordinator_arenas(&checkpoint, &cfg, &vec![0; cfg.layers], 1, true, selected, 0)?;
    for name in ["mtp.fc_hidden.weight", "mtp.fc_embedding.weight"] {
        assert_eq!(both[1].1.view(name).unwrap().bytes(), cfg.hidden * cfg.hidden * 2);
    }
    Ok(())
}
