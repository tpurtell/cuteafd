//! Per-family offline copy-listed-files-only tests for `cuteafd plan --files` (#1254).
//!
//! For every registered family in `family_registry::registry()`, these tests:
//! 1. Build a realistic source checkpoint (with an extra decoy file `unused_decoy.bin`).
//! 2. Collect the manifest via the real `manifest_roles_view` path.
//! 3. Copy ONLY the listed files into a fresh empty `TempDir` (never copying `unused_decoy.bin`).
//! 4. Open the fresh copied directory through the real GPU-free loader/view/family open path.
//! 5. Run negative/mutation checks proving that omitting newly tracked required files
//!    (FP8 Engram shards, `fitq_manifest.json`, `cuteafd.json`, `cuteafd-mc.json`,
//!    `reply-ref-00001-of-00001.safetensors`, `inference/config.json`, standalone drafter
//!    weights, or EXLR8 v4 manifests) causes loader open / validation to fail closed.
use super::*;
use crate::plan::family_registry;
use crate::plan::testing::*;
use anyhow::{Context, Result};
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
use serde_json::json;
use std::collections::BTreeSet;
use std::path::{Component, Path};

const DECOY_FILE: &str = "unused_decoy.bin";

fn copy_sparse_file(from: &Path, to: &Path) -> std::io::Result<u64> {
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::unix::io::AsRawFd;

    let mut src = std::fs::File::open(from)?;
    let len = src.metadata()?.len();
    let mut dst = std::fs::File::create(to)?;
    dst.set_len(len)?;
    if len == 0 {
        return Ok(0);
    }
    let fd = src.as_raw_fd();
    let mut pos: i64 = 0;
    let end = i64::try_from(len).expect("file length fits in i64");
    let mut buf = [0u8; 64 * 1024];
    while pos < end {
        // SAFETY: `fd` is a live open file descriptor owned by `src`.
        let data = unsafe { libc::lseek(fd, pos, libc::SEEK_DATA) };
        if data < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENXIO) {
                break;
            }
            return Err(err);
        }
        // SAFETY: `fd` is a live open file descriptor owned by `src`.
        let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
        if hole < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if hole <= data {
            break;
        }
        let mut cur = data as u64;
        let extent_end = (hole as u64).min(len);
        src.seek(SeekFrom::Start(cur))?;
        dst.seek(SeekFrom::Start(cur))?;
        while cur < extent_end {
            let want = usize::try_from((extent_end - cur).min(buf.len() as u64)).unwrap();
            let n = src.read(&mut buf[..want])?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])?;
            cur += n as u64;
        }
        pos = hole;
    }
    Ok(len)
}

/// Copy ONLY the files listed in `manifest.files` from `src` into a fresh empty `dst`
/// (materializing symlinks as regular files while preserving sparse holes, matching `rsync -aL`),
/// asserting path safety, uniqueness, byte-size agreement, and exclusion of `DECOY_FILE`.
fn copy_listed_files(src: &Path, dst: &Path, manifest: &FileManifest) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    for entry in &manifest.files {
        let rel = Path::new(&entry.path);
        assert!(
            !rel.is_absolute() && rel.components().all(|c| matches!(c, Component::Normal(_))),
            "unsafe manifest path: {}",
            entry.path
        );
        assert!(seen.insert(entry.path.clone()), "duplicate manifest path: {}", entry.path);
        let from = src.join(rel);
        let to = dst.join(rel);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let len = copy_sparse_file(&from, &to)
            .unwrap_or_else(|e| panic!("manifest listed missing file {}: {e}", from.display()));
        if let Some(expected) = entry.bytes {
            assert_eq!(len, expected, "size mismatch for {}", entry.path);
        }
    }
    assert!(
        !dst.join(DECOY_FILE).exists(),
        "manifest must not pull in unrelated decoy file {DECOY_FILE}"
    );
    seen
}

/// Materialize sparse header-valid FP8 Engram part files declared in `cuteafd-mc.json`
/// (matching `ENGRAM_FP8_LAYOUT` `__metadata__` and `U8 [rows, 100]` headers) so loader header
/// checks and `copy_listed_files` operate on real files without allocating dense payloads.
fn populate_hy4_fp8_engram_shards(dir: &Path) {
    use std::io::Write;
    let view = CheckpointView::select(dir, CoreView::Original).unwrap();
    let engram = view.engram_fp8().expect("Hy4-flash MC view must declare engram_fp8");
    for layer in &engram.layers {
        let mut row_start = 0u64;
        for part in &layer.parts {
            let path = dir.join(&part.file);
            if !path.is_file() {
                let bytes = part.rows * engram.row_bytes as u64;
                let header = serde_json::to_vec(&json!({
                    "__metadata__": {
                        "engram_layout": cuteafd_loader_placement::plan::checkpoint::mc::ENGRAM_FP8_LAYOUT,
                        "row_start": row_start.to_string(),
                    },
                    &part.tensor: {
                        "dtype": "U8",
                        "shape": [part.rows, engram.row_bytes],
                        "data_offsets": [0, bytes],
                    }
                }))
                .unwrap();
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&header).unwrap();
                f.set_len(8 + header.len() as u64 + bytes).unwrap();
            }
            row_start += part.rows;
        }
    }
}

/// Plant `DECOY_FILE`, run `manifest_roles_view`, copy ONLY listed files into a fresh `TempDir`,
/// and verify the real loader opens every role cleanly without a GPU.
fn verify_copy_only_open(
    expected_family: &'static str,
    src: &Path,
    mode: CoreView,
    exlr8_manifest: Option<&str>,
    roles: &[ReadRole],
    expected_files: &[&str],
) -> (tempfile::TempDir, CheckpointView, BTreeSet<String>) {
    std::fs::write(src.join(DECOY_FILE), b"decoy-not-opened-by-loader").unwrap();
    let view = CheckpointView::select_with_manifest(src, mode, exlr8_manifest)
        .unwrap_or_else(|e| panic!("{expected_family}: select source view failed: {e:#}"));
    let manifest = manifest_roles_view(&view, roles)
        .unwrap_or_else(|e| panic!("{expected_family}: manifest_roles_view failed: {e:#}"));
    let dst = tempfile::tempdir().unwrap();
    let copied = copy_listed_files(src, dst.path(), &manifest);
    for req in expected_files {
        assert!(
            copied.contains(*req),
            "{expected_family}: expected {req:?} in manifest files {copied:?}"
        );
    }

    let copied_view = CheckpointView::select_with_manifest(dst.path(), mode, exlr8_manifest)
        .unwrap_or_else(|e| panic!("{expected_family}: select copied view failed: {e:#}"));
    assert_eq!(copied_view.fingerprint(), view.fingerprint(), "{expected_family}: view fingerprint drifted across copy-only");
    let inventory = Checkpoint::inventory_view(&copied_view)
        .unwrap_or_else(|e| panic!("{expected_family}: inventory_view on copy failed: {e:#}"));
    let detected = family_registry::detect(&inventory)
        .unwrap_or_else(|| panic!("{expected_family}: family_registry::detect returned None on copy"));
    assert_eq!(detected.id(), expected_family);

    for &role in roles {
        let opened = open_role_view(&copied_view, role)
            .unwrap_or_else(|e| panic!("{expected_family}: open_role_view({role:?}) failed on copy: {e:#}"));
        assert!(
            opened.missing_shards.is_empty(),
            "{expected_family}: open_role_view({role:?}) reported missing shards on copy: {:?}",
            opened.missing_shards
        );
        for tensor in &opened.tensors {
            assert!(
                copied.contains(&tensor.shard),
                "{expected_family}: loader opened unlisted shard {} for {role:?}",
                tensor.shard
            );
        }
        detected
            .open(&opened)
            .unwrap_or_else(|e| panic!("{expected_family}: Family::open({role:?}) failed on copy: {e:#}"));
    }
    (dst, copied_view, copied)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

fn write_minimal_lfm3_single_file(dir: &Path) {
    let cfg = json!({
        "model_type": "lfm3",
        "architectures": ["Lfm3ForCausalLM"],
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 128000,
        "max_position_embeddings": 32768,
        "sliding_window": 256,
        "norm_eps": 1e-5,
        "conv_L_cache": 7,
        "layer_types": ["conv", "full_attention"],
        "use_sandwich_norm": true,
        "conv_bias": false,
        "tie_word_embeddings": true,
        "rope_parameters": {
            "full_attention": { "rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5 },
            "sliding_attention": { "rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 1.0 }
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "config_groups": {
                "nvfp4": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "group_size": 16},
                    "input_activations": {"num_bits": 4, "group_size": 16}
                }
            }
        }
    });
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let (h, f, kv) = (2048usize, 7680usize, 512usize);
    let mut tensors = vec![
        t("model.embed_tokens.weight", "BF16", &[128000, h]),
        t("model.embedding_norm.weight", "BF16", &[h]),
    ];
    for (layer, is_conv) in [(0usize, true), (1usize, false)] {
        for norm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"] {
            tensors.push(t(format!("model.layers.{layer}.{norm}.weight"), "BF16", &[h]));
        }
        tensors.extend(nvfp4(&format!("model.layers.{layer}.feed_forward.w1"), f, h));
        tensors.extend(nvfp4(&format!("model.layers.{layer}.feed_forward.w3"), f, h));
        tensors.extend(nvfp4(&format!("model.layers.{layer}.feed_forward.w2"), h, f));
        if is_conv {
            tensors.push(t(format!("model.layers.{layer}.conv.in_proj.weight"), "BF16", &[3 * h, h]));
            tensors.push(t(format!("model.layers.{layer}.conv.conv.weight"), "BF16", &[h, 1, 7]));
            tensors.push(t(format!("model.layers.{layer}.conv.out_proj.weight"), "BF16", &[h, h]));
        } else {
            tensors.push(t(format!("model.layers.{layer}.self_attn.q_proj.weight"), "BF16", &[h, h]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.k_proj.weight"), "BF16", &[kv, h]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.v_proj.weight"), "BF16", &[kv, h]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.o_proj.weight"), "BF16", &[h, h]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.gate_proj.weight"), "BF16", &[16, h]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.q_norm.weight"), "BF16", &[128]));
            tensors.push(t(format!("model.layers.{layer}.self_attn.k_norm.weight"), "BF16", &[128]));
        }
    }
    // Single-file safetensors (no model.safetensors.index.json).
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn write_minimal_inkling2_snapshot(dir: &Path, separate_mtp_shard: bool) {
    use cuteafd_loader_inkling2::families::inkling2::Inkling2Config;
    let mut cfg: serde_json::Value =
        serde_json::from_str(include_str!("../families/inkling2/fixtures/config.json")).unwrap();
    let quant_cfg: serde_json::Value =
        serde_json::from_str(include_str!("../families/inkling2/fixtures/hf_quant_config.json")).unwrap();
    cfg["text_config"]["num_hidden_layers"] = 4.into();
    cfg["text_config"]["local_layer_ids"] = json!([0, 1, 2]);
    cfg["text_config"]["n_layers_per_attn_res_block"] = 2.into();
    cfg["text_config"]["n_routed_experts"] = 4.into();
    cfg["text_config"]["num_experts_per_tok"] = 2.into();
    cfg["mtp_config"]["target_layer_ids"] = json!([1, 4]);
    let c = Inkling2Config::from_hf(&cfg).unwrap();
    let (h, d, v, e, i, k) = (c.hidden, c.head_dim, c.vocab_size, c.experts, c.intermediate, c.sconv_kernel);
    let mut main = vec![
        t("model.llm.embed.weight", "BF16", &[v, h]),
        t("model.llm.unembed.weight", "BF16", &[v, h]),
        t("model.llm.embed_norm.weight", "BF16", &[h]),
        t("model.llm.norm.weight", "BF16", &[h]),
        t("model.llm.attn_res.output_query", "F32", &[h]),
    ];
    for layer in 0..c.layers {
        let local = c.local[layer];
        let p = format!("model.llm.layers.{layer}.");
        for (name, n, kk) in [
            ("wq_du", c.heads * d, h),
            ("wr_du", c.heads * c.d_rel, h),
            ("wk_dv", c.kv_heads * d, h),
            ("wv_dv", c.kv_heads * d, h),
            ("gate_attn", c.heads * d, h),
            ("attn_sink_proj", c.heads, h),
            ("wo_ud", h, c.heads * d),
        ] {
            main.push(t(format!("{p}attn.{name}.weight"), "BF16", &[n, kk]));
        }
        main.push(t(format!("{p}attn.q_l2_clip.scale"), "BF16", &[c.heads, d]));
        main.push(t(format!("{p}attn.rel_l2_clip.scale"), "BF16", &[c.heads, c.d_rel]));
        main.push(t(format!("{p}attn.rel_logits_proj.proj"), "BF16", &[c.d_rel, if local { c.window } else { c.rel_extent }]));
        for name in ["k", "v"] {
            if local {
                main.push(t(format!("{p}attn.{name}_sconv.weight"), "BF16", &[c.kv_heads * d, 1, k]));
            } else {
                main.push(t(format!("{p}attn.{name}_sconv.static_w"), "BF16", &[k, c.kv_heads * d]));
                main.push(t(format!("{p}attn.{name}_sconv.weight_proj"), "BF16", &[c.kv_heads * k, h]));
            }
        }
        for name in ["attn_sconv", "mlp_sconv"] {
            main.push(t(format!("{p}{name}.weight"), "BF16", &[h, 1, k]));
        }
        let norms: &[&str] = if local { &["attn_norm"] } else { &["q_input_norm", "k_input_norm", "v_input_norm"] };
        for norm in norms.iter().chain(["mlp_norm"].iter()) {
            main.push(t(format!("{p}{norm}.weight"), "BF16", &[h]));
        }
        main.push(t(format!("{p}mlp.gate.weight"), "BF16", &[e, h]));
        main.push(t(format!("{p}mlp.gate.bias"), "F32", &[e]));
        main.push(t(format!("model.llm.attn_res.mlp_queries.{layer}"), "F32", &[h]));
        if layer > 0 {
            let shape = if local { vec![h] } else { vec![3, h] };
            main.push(t(format!("model.llm.attn_res.attn_queries.{}", layer - 1), "F32", &shape));
        }
        main.push(t(format!("{p}mlp.experts.w13_weight"), "F8_E4M3", &[e, 2 * i, h]));
        main.push(t(format!("{p}mlp.experts.w13_weight_scale"), "U8", &[e, 2 * i, h / 32]));
        main.push(t(format!("{p}mlp.experts.w2_weight"), "F8_E4M3", &[e, h, i]));
        main.push(t(format!("{p}mlp.experts.w2_weight_scale"), "U8", &[e, h, i / 32]));
    }
    let mtp = vec![t("mtp.fc.weight", "BF16", &[h, 2 * h])];
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    std::fs::write(
        dir.join("hf_quant_config.json"),
        serde_json::to_vec(&quant_cfg).unwrap(),
    ).unwrap();
    let mut weight_map = serde_json::Map::new();
    if separate_mtp_shard {
        write_safetensors(&dir.join("model-00001-of-00002.safetensors"), &main);
        write_safetensors(&dir.join("mtp.safetensors"), &mtp);
        for (name, ..) in &main {
            weight_map.insert(name.clone(), json!("model-00001-of-00002.safetensors"));
        }
        for (name, ..) in &mtp {
            weight_map.insert(name.clone(), json!("mtp.safetensors"));
        }
    } else {
        main.extend(mtp);
        write_safetensors(&dir.join("model-00001-of-00001.safetensors"), &main);
        for (name, ..) in &main {
            weight_map.insert(name.clone(), json!("model-00001-of-00001.safetensors"));
        }
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map": weight_map})).unwrap(),
    ).unwrap();
}

fn write_minimal_inkling2_mini_snapshot(dir: &Path) {
    use cuteafd_loader_inkling2::families::inkling2_mini::weight_layout::{
        CONTROLLER_STREAMS, CROSS_PASS_KV_QUERIES, CROSS_PASS_QUERIES,
    };
    let cfg: serde_json::Value =
        serde_json::from_str(include_str!("../families/inkling2_mini/fixtures/config.json")).unwrap();
    let (h, v, d, heads, kv_heads, d_rel, rel_ext, win, k, e, i) =
        (2304usize, 201024, 128, 24, 8, 16, 1024, 1024, 4, 128, 1152);
    let mut tensors = vec![
        t("model.llm.embed.weight", "BF16", &[v, h]),
        t("model.llm.unembed.weight", "BF16", &[v, h]),
        t("model.llm.embed_norm.weight", "BF16", &[h]),
        t("model.llm.norm.weight", "BF16", &[h]),
        t("model.llm.attn_res.output_query", "F32", &[h]),
        t(CROSS_PASS_QUERIES, "F32", &[24, h]),
        t(CROSS_PASS_KV_QUERIES, "F32", &[24, h]),
    ];
    let globals = [5usize, 11, 17, 23];
    for layer in 0..24usize {
        let local = !globals.contains(&layer);
        let base = format!("model.llm.layers.{layer}");
        let a = format!("{base}.attn");
        for (proj, n, cols) in [
            ("wq_du", heads * d, h),
            ("wr_du", heads * d_rel, h),
            ("wk_dv", kv_heads * d, h),
            ("wv_dv", kv_heads * d, h),
            ("gate_attn", heads * d, h),
            ("attn_sink_proj", heads, h),
            ("wo_ud", h, heads * d),
        ] {
            tensors.push(t(format!("{a}.{proj}.weight"), "BF16", &[n, cols]));
        }
        tensors.push(t(format!("{a}.q_l2_clip.scale"), "BF16", &[heads, d]));
        tensors.push(t(format!("{a}.rel_l2_clip.scale"), "BF16", &[heads, d_rel]));
        tensors.push(t(format!("{a}.rel_logits_proj.proj"), "BF16", &[d_rel, if local { win } else { rel_ext }]));
        for name in ["k", "v"] {
            if local {
                tensors.push(t(format!("{a}.{name}_sconv.weight"), "BF16", &[kv_heads * d, 1, k]));
            } else {
                tensors.push(t(format!("{a}.{name}_sconv.static_w"), "BF16", &[k, kv_heads * d]));
                tensors.push(t(format!("{a}.{name}_sconv.weight_proj"), "BF16", &[kv_heads * k, h]));
            }
        }
        for name in ["attn_sconv", "mlp_sconv"] {
            tensors.push(t(format!("{base}.{name}.weight"), "BF16", &[h, 1, k]));
        }
        let norms: &[&str] = if local { &["attn_norm"] } else { &["q_input_norm", "k_input_norm", "v_input_norm"] };
        for norm in norms.iter().chain(["mlp_norm"].iter()) {
            tensors.push(t(format!("{base}.{norm}.weight"), "BF16", &[h]));
        }
        tensors.push(t(format!("{base}.mlp.gate.weight"), "BF16", &[e, h]));
        tensors.push(t(format!("{base}.mlp.gate.bias"), "F32", &[e]));
        tensors.push(t(format!("model.llm.attn_res.mlp_queries.{layer}"), "F32", &[h]));
        if layer > 0 {
            let shape = if local { vec![h] } else { vec![3, h] };
            tensors.push(t(format!("model.llm.attn_res.attn_queries.{}", layer - 1), "F32", &shape));
        }
        if (6..18).contains(&layer) {
            for stream in CONTROLLER_STREAMS {
                let c = format!("{base}.controllers.{stream}");
                tensors.push(t(format!("{c}.down_weight"), "BF16", &[64, 2 * h]));
                tensors.push(t(format!("{c}.forget_weight"), "BF16", &[h, 64]));
                tensors.push(t(format!("{c}.gain_weight"), "BF16", &[h, 64]));
            }
        }
        let w13 = format!("model.llm.layers.{layer}.mlp.experts.w13");
        let w2 = format!("model.llm.layers.{layer}.mlp.experts.w2");
        if layer < 20 {
            tensors.push(t(format!("{w13}_weight"), "U8", &[e, 2 * i, h / 2]));
            tensors.push(t(format!("{w13}_weight_scale"), "F8_E4M3", &[e, 2 * i, h / 16]));
            tensors.push(t(format!("{w13}_weight_amax"), "F32", &[e]));
            tensors.push(t(format!("{w13}_weight_outer_scale_denominator"), "F32", &[1]));
            tensors.push(t(format!("{w2}_weight"), "U8", &[e, h, i / 2]));
            tensors.push(t(format!("{w2}_weight_scale"), "F8_E4M3", &[e, h, i / 16]));
            tensors.push(t(format!("{w2}_weight_amax"), "F32", &[e]));
            tensors.push(t(format!("{w2}_weight_outer_scale_denominator"), "F32", &[1]));
        } else {
            tensors.push(t(format!("{w13}_weight"), "F8_E4M3", &[e, 2 * i, h]));
            tensors.push(t(format!("{w13}_weight_scale"), "U8", &[e, 2 * i, h / 32]));
            tensors.push(t(format!("{w2}_weight"), "F8_E4M3", &[e, h, i]));
            tensors.push(t(format!("{w2}_weight_scale"), "U8", &[e, h, i / 32]));
        }
    }
    write_snapshot(dir, &cfg, &tensors, None);
}

fn write_standalone_dflash2_snapshot(dir: &Path) {
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "sliding_window": 256,
        "num_target_layers": 8,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [1, 4],
            "mask_token_id": 0,
            "causal": true
        }
    });
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &[t("fc.weight", "BF16", &[256, 512])]);
}

fn write_standalone_dspark_snapshot(dir: &Path) {
    let cfg = json!({
        "architectures": ["DSparkDraftModel"],
        "speculators_model_type": "dspark",
        "aux_hidden_state_layer_ids": [1, 2],
        "block_size": 2,
        "confidence_head_with_markov": true,
        "draft_vocab_size": 16,
        "enable_confidence_head": true,
        "markov_head_type": "vanilla",
        "markov_rank": 256,
        "mask_token_id": 0,
        "sample_from_anchor": true,
        "sliding_window_non_causal": false,
        "transformer_layer_config": {
            "attention_bias": false,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 256,
            "intermediate_size": 256,
            "layer_types": ["full_attention"],
            "max_position_embeddings": 64,
            "model_type": "qwen3",
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": null,
            "vocab_size": 16
        }
    });
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &[t("fc.weight", "BF16", &[256, 512])]);
}

fn write_valid_fitq2_addendum(dir: &Path, family: &str) {
    let view = CheckpointView::select(dir, CoreView::Original).unwrap();
    let weights_sha256 = view.fitq2().unwrap().weights_sha256.clone();
    let addendum = json!({
        "schema": "cuteafd-fitq-v1",
        "family": family,
        "base": { "weights_sha256": weights_sha256 },
        "source": { "repo": format!("test/{family}"), "revision": "0".repeat(40) },
        "required_features": [],
    });
    std::fs::write(dir.join("cuteafd.json"), serde_json::to_vec(&addendum).unwrap()).unwrap();
}

/// Exhaustive copy-listed-files-only offline loader test across ALL 26 registered families.
/// Dynamically checks that every family in `family_registry::registry()` is covered.
#[test]
fn every_registered_family_opens_cleanly_from_copied_listed_files_only() {
    let mut covered = BTreeSet::new();
    let coord_all = [ReadRole::Coordinator { local_experts: true, speculator: true }];
    let coord_media = [
        ReadRole::Coordinator { local_experts: true, speculator: true },
        ReadRole::Vision,
        ReadRole::Audio,
    ];

    // 1. deepseek_v41 (official + encoding/encoding.py + README.md)
    {
        let src = tempfile::tempdir().unwrap();
        write_v41_snapshot(src.path());
        std::fs::create_dir_all(src.path().join("encoding")).unwrap();
        std::fs::write(src.path().join("encoding/encoding.py"), b"# v41 encoding\n").unwrap();
        std::fs::write(src.path().join("README.md"), b"# V4.1\n").unwrap();
        std::fs::write(src.path().join("tokenizer.json"), b"{}").unwrap();
        let (_dst, _, _) = verify_copy_only_open(
            "deepseek_v41",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json", "encoding/encoding.py", "README.md", "tokenizer.json"],
        );
        covered.insert("deepseek_v41");
    }

    // 2. deepseek_v4 (inference/config.json)
    {
        let src = tempfile::tempdir().unwrap();
        write_v4_snapshot(src.path());
        let (dst, _, _) = verify_copy_only_open(
            "deepseek_v4",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "inference/config.json", "model.safetensors.index.json"],
        );
        // Negative mutation: deleting inference/config.json breaks DeepSeek V4 open.
        std::fs::remove_file(dst.path().join("inference/config.json")).unwrap();
        assert!(
            open_role(dst.path(), coord_all[0]).is_err(),
            "deleting inference/config.json must fail deepseek_v4 open_role"
        );
        covered.insert("deepseek_v4");
    }

    // 3. glm5
    {
        let src = tempfile::tempdir().unwrap();
        write_snapshot(src.path(), &glm5_config(), &glm5_tensors(|n, o, i| fp8(n, o, i, None)), None);
        std::fs::write(src.path().join("chat_template.jinja"), b"{}").unwrap();
        verify_copy_only_open(
            "glm5",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json", "chat_template.jinja"],
        );
        covered.insert("glm5");
    }

    // 4. glm5_flash (plain FP8 + vision + embed_tokens.weight_scale_inv)
    {
        let src = tempfile::tempdir().unwrap();
        let cfg = glm5_flash_config(2);
        let mut tensors = glm5_flash_tensors(&cfg);
        tensors.extend(glm5_flash_vision_tensors());
        write_snapshot(src.path(), &cfg, &tensors, None);
        std::fs::write(src.path().join("preprocessor_config.json"), b"{}").unwrap();
        verify_copy_only_open(
            "glm5_flash",
            src.path(),
            CoreView::Original,
            None,
            &coord_media,
            &["config.json", "model.safetensors.index.json", "preprocessor_config.json"],
        );
        covered.insert("glm5_flash");
    }

    // 5. mimo_v2 (audio_tokenizer/ + FP8 lm_head.weight_scale_inv)
    {
        let src = tempfile::tempdir().unwrap();
        let mut tensors = mimo_flash_tensors();
        tensors.push(t("lm_head.weight_scale_inv", "F32", &[1, 1]));
        write_snapshot(src.path(), &mimo_flash_config(), &tensors, None);
        std::fs::create_dir_all(src.path().join("audio_tokenizer")).unwrap();
        std::fs::write(src.path().join("audio_tokenizer/config.json"), b"{}").unwrap();
        std::fs::write(src.path().join("audio_tokenizer/model.safetensors"), b"audio").unwrap();
        verify_copy_only_open(
            "mimo_v2",
            src.path(),
            CoreView::Original,
            None,
            &coord_media,
            &[
                "config.json",
                "model.safetensors.index.json",
                "audio_tokenizer/config.json",
                "audio_tokenizer/model.safetensors",
            ],
        );
        covered.insert("mimo_v2");
    }

    // 6. qwen4
    {
        let src = tempfile::tempdir().unwrap();
        let cfg = qwen4_config(4);
        let tensors = qwen4_coordinator(&cfg, false);
        write_snapshot(src.path(), &cfg, &tensors, None);
        verify_copy_only_open(
            "qwen4",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("qwen4");
    }

    // 7. qwen4_moe (MC compact view + native TikToken/chat/media files)
    {
        let src = tempfile::tempdir().unwrap();
        write_qwen4_moe_mc_snapshot(src.path(), "mul1", 4);
        for aux in [
            "tiktoken.model",
            "tokenization_qwen4.py",
            "encoding_qwen4.py",
            "processing_qwen4.py",
            "video_preprocessor_config.json",
        ] {
            std::fs::write(src.path().join(aux), b"fixture").unwrap();
        }
        verify_copy_only_open(
            "qwen4_moe",
            src.path(),
            CoreView::K8Compact,
            None,
            &coord_all,
            &[
                "cuteafd-mc.json",
                "config.json",
                "config.k8.json",
                "quantize_config.k8.json",
                "model.k8.safetensors.index.json",
                "tiktoken.model",
                "tokenization_qwen4.py",
                "encoding_qwen4.py",
                "processing_qwen4.py",
                "video_preprocessor_config.json",
            ],
        );
        covered.insert("qwen4_moe");
    }

    // 8. qwen3_5
    {
        let (src, _, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
        verify_copy_only_open(
            "qwen3_5",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("qwen3_5");
    }

    // 9. lfm3 (single-file model.safetensors, no index)
    {
        let src = tempfile::tempdir().unwrap();
        write_minimal_lfm3_single_file(src.path());
        verify_copy_only_open(
            "lfm3",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors"],
        );
        covered.insert("lfm3");
    }

    // 10. step5
    {
        let src = cuteafd_loader_step5::plan::families::step5::tests::snapshot("fp8");
        verify_copy_only_open(
            "step5",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("step5");
    }

    // 11. kimi_k3 (tiktoken.model + tokenization_kimi.py)
    {
        let src = tempfile::tempdir().unwrap();
        write_kimi_snapshot(src.path(), true);
        std::fs::write(src.path().join("tiktoken.model"), b"kimi-bpe").unwrap();
        std::fs::write(src.path().join("tokenization_kimi.py"), b"# kimi tokenizer\n").unwrap();
        verify_copy_only_open(
            "kimi_k3",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json", "tiktoken.model", "tokenization_kimi.py"],
        );
        covered.insert("kimi_k3");
    }

    // 12. muse_glimmer (FITQ 2.0 + cuteafd.json)
    {
        let src = tempfile::tempdir().unwrap();
        write_muse_glimmer_fixture(src.path()).unwrap();
        write_valid_fitq2_addendum(src.path(), "muse_glimmer");
        let (dst, copied_view, _) = verify_copy_only_open(
            "muse_glimmer",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "fitq_manifest.json", "cuteafd.json", "model.safetensors.index.json", "model.safetensors"],
        );
        assert!(copied_view.fitq2().unwrap().addendum.is_some());
        std::fs::remove_file(dst.path().join("fitq_manifest.json")).unwrap();
        assert!(CheckpointView::select(dst.path(), CoreView::Original).is_err());
        covered.insert("muse_glimmer");
    }

    // 13. muse_spark
    {
        let src = tempfile::tempdir().unwrap();
        write_muse_spark_snapshot(src.path(), &(0..62).collect::<Vec<_>>());
        verify_copy_only_open(
            "muse_spark",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("muse_spark");
    }

    // 14. ergo (MC k8-compact + reply-ref sidecar)
    {
        let hub = tempfile::tempdir().unwrap();
        let src = hub.path().join("models--test--ergo-mc/snapshots/0123456789012345678901234567890123456789");
        write_ergo_mc_snapshot(&src);
        publish_ergo_reply_ref(&src, &[1]);
        let (_dst, copied_view, _) = verify_copy_only_open(
            "ergo",
            &src,
            CoreView::K8Compact,
            None,
            &coord_all,
            &[
                "cuteafd-mc.json",
                "config.json",
                "config.k8.json",
                "quantize_config.k8.json",
                "model.k8.safetensors.index.json",
                "reply-ref-00001-of-00001.safetensors",
            ],
        );
        assert!(
            cuteafd_loader_ergo::families::ergo::reply_ref::Sidecar::open_view(&copied_view)
                .unwrap()
                .is_some()
        );
        covered.insert("ergo");
    }

    // 15. mistral_large4 (params.json + consolidated.safetensors.index.json + tekken.json + bundled mtp_dspark)
    {
        let src = tempfile::tempdir().unwrap();
        write_mistral_large4_snapshot(src.path(), Some(&[1]), false);
        std::fs::write(src.path().join("tekken.json"), b"{}").unwrap();
        verify_copy_only_open(
            "mistral_large4",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["params.json", "consolidated.safetensors.index.json", "tekken.json"],
        );
        covered.insert("mistral_large4");
    }

    // 16. minimax_m3
    {
        let (src, _) = cuteafd_loader_minimax_m3::plan::families::minimax::tests::concurrency_matrix_snapshot();
        verify_copy_only_open(
            "minimax_m3",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("minimax_m3");
    }

    // 17. inkling2 (hf_quant_config.json + bundled mtp.safetensors)
    {
        let src = tempfile::tempdir().unwrap();
        write_minimal_inkling2_snapshot(src.path(), true);
        verify_copy_only_open(
            "inkling2",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "hf_quant_config.json", "model.safetensors.index.json", "mtp.safetensors"],
        );
        covered.insert("inkling2");
    }

    // 18. inkling2_mini
    {
        let src = tempfile::tempdir().unwrap();
        write_minimal_inkling2_mini_snapshot(src.path());
        verify_copy_only_open(
            "inkling2_mini",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("inkling2_mini");
    }

    // 19. hy4_flash (EXL3-K4-MC with cuteafd-mc.json + 4 FP8 Engram tables!)
    {
        let (src, _) = cuteafd_loader_hy4::plan::families::hy4_flash::tests::concurrency_matrix_snapshot();
        populate_hy4_fp8_engram_shards(src.path());
        let (_, copied_view, copied) = verify_copy_only_open(
            "hy4_flash",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &[
                "cuteafd-mc.json",
                "config.json",
                "model.safetensors.index.json",
                "engram-fp8-layer-01-part-00000.safetensors",
                "engram-fp8-layer-11-part-00000.safetensors",
                "engram-fp8-layer-21-part-00000.safetensors",
                "engram-fp8-layer-31-part-00000.safetensors",
            ],
        );
        assert!(copied_view.engram_fp8().is_some());
        assert!(copied.contains("engram-fp8-layer-01-part-00000.safetensors"));
        covered.insert("hy4_flash");
    }

    // 20. hy4
    {
        let (src, _) = cuteafd_loader_hy4::plan::families::hy4::tests::concurrency_matrix_snapshot();
        verify_copy_only_open(
            "hy4",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("hy4");
    }

    // 21. ernie55_flash (encoding_ernie.py + decoding_ernie.py)
    {
        let (src, _) = cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::tests::concurrency_matrix_snapshot();
        std::fs::write(src.path().join("encoding_ernie.py"), b"# ernie enc\n").unwrap();
        std::fs::write(src.path().join("decoding_ernie.py"), b"# ernie dec\n").unwrap();
        verify_copy_only_open(
            "ernie55_flash",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json", "encoding_ernie.py", "decoding_ernie.py"],
        );
        covered.insert("ernie55_flash");
    }

    // 22. ling3
    {
        let (src, _) = cuteafd_loader_ling3::plan::families::ling3::tests::concurrency_matrix_case();
        verify_copy_only_open(
            "ling3",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "model.safetensors.index.json"],
        );
        covered.insert("ling3");
    }

    // 23. nemochonk (real MCQ writer FITQ 2.0 + cuteafd.json)
    {
        let src = tempfile::tempdir().unwrap();
        cuteafd_loader_nemochonk::plan::families::nemochonk::tests::materialize_real_writer_fitq2_tiny(src.path(), false);
        verify_copy_only_open(
            "nemochonk",
            src.path(),
            CoreView::Original,
            None,
            &coord_all,
            &["config.json", "fitq_manifest.json", "cuteafd.json", "model.safetensors.index.json"],
        );
        covered.insert("nemochonk");
    }

    // 24. dflash2 (standalone drafter single-file model.safetensors)
    {
        let src = tempfile::tempdir().unwrap();
        write_standalone_dflash2_snapshot(src.path());
        verify_copy_only_open(
            "dflash2",
            src.path(),
            CoreView::Original,
            None,
            &[ReadRole::Coordinator { local_experts: true, speculator: false }],
            &["config.json", "model.safetensors"],
        );
        covered.insert("dflash2");
    }

    // 25. dspark (standalone drafter single-file model.safetensors)
    {
        let src = tempfile::tempdir().unwrap();
        write_standalone_dspark_snapshot(src.path());
        verify_copy_only_open(
            "dspark",
            src.path(),
            CoreView::Original,
            None,
            &[ReadRole::Coordinator { local_experts: true, speculator: false }],
            &["config.json", "model.safetensors"],
        );
        covered.insert("dspark");
    }

    // 26. glm54 (FITQ 2.0 with vision and the native MTP layer; its drafter is a snapshot of its own)
    {
        let src = tempfile::tempdir().unwrap();
        cuteafd_loader_glm54::families::glm54::testing::write(src.path(), |_| {});
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "preprocessor_config.json"] {
            std::fs::write(src.path().join(name), b"{}").unwrap();
        }
        let (dst, _, copied) = verify_copy_only_open(
            "glm54",
            src.path(),
            CoreView::Original,
            None,
            &[coord_media[0], ReadRole::Vision, ReadRole::Spark { rank: 0, world: 4 }],
            &["config.json", "fitq_manifest.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "generation_config.json", "preprocessor_config.json"],
        );
        // Negative mutation: without any one of its weight or metadata files the package does not open.
        let required = copied.iter().filter(|name| name.ends_with(".safetensors") || matches!(name.as_str(),
            "config.json" | "fitq_manifest.json" | "model.safetensors.index.json")).collect::<Vec<_>>();
        assert!(required.len() > 3, "{required:?}");
        for name in required {
            let (file, aside) = (dst.path().join(name), dst.path().join("aside"));
            std::fs::rename(&file, &aside).unwrap();
            assert!(open_role(dst.path(), coord_all[0]).is_err(), "glm54 opened without {name}");
            std::fs::rename(&aside, &file).unwrap();
        }
        open_role(dst.path(), coord_all[0]).unwrap();
        covered.insert("glm54");
    }

    // 27. ling33 (stock FITQ 2.0 with kv_a + 111 decoded vision matrices, full fq2..fq6+plain8 dense ladder)
    {
        let src = tempfile::tempdir().unwrap();
        cuteafd_loader_ling33::families::ling33::testing::write_stock_package(
            src.path(),
            cuteafd_loader_ling33::families::ling33::testing::dense_code_4bpw,
            cuteafd_loader_ling33::families::ling33::testing::expert_code_4bpw,
            |_| {},
        );
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "preprocessor_config.json"] {
            std::fs::write(src.path().join(name), b"{}").unwrap();
        }
        let (dst, _, copied) = verify_copy_only_open(
            "ling33",
            src.path(),
            CoreView::Original,
            None,
            &[coord_media[0], ReadRole::Vision, ReadRole::Spark { rank: 0, world: 4 }],
            &["config.json", "fitq_manifest.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "generation_config.json", "preprocessor_config.json"],
        );
        let required = copied.iter().filter(|name| name.ends_with(".safetensors") || matches!(name.as_str(),
            "config.json" | "fitq_manifest.json" | "model.safetensors.index.json")).collect::<Vec<_>>();
        assert!(required.len() > 3, "{required:?}");
        for name in required {
            let (file, aside) = (dst.path().join(name), dst.path().join("aside"));
            std::fs::rename(&file, &aside).unwrap();
            assert!(open_role(dst.path(), coord_all[0]).is_err(), "ling33 opened without {name}");
            std::fs::rename(&aside, &file).unwrap();
        }
        open_role(dst.path(), coord_all[0]).unwrap();
        covered.insert("ling33");
    }

    let registered: BTreeSet<&'static str> = family_registry::registry().iter().map(|f| f.id()).collect();
    assert_eq!(
        covered, registered,
        "every registered family must have a copy-listed-files-only loader test"
    );
}

#[test]
fn hy4_flash_exl3_mc_fp8_engram_tables_copy_only_and_negative_mutations() -> Result<()> {
    use cuteafd_loader_hy4::families::hy4_flash::engram::engram_placement;
    use cuteafd_loader_hy4::families::hy4_flash::engram_remote::{
        prepare_hy4_flash_engram, prepare_hy4_flash_engram_from_snapshot,
    };
    use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;

    let (src, _) = cuteafd_loader_hy4::plan::families::hy4_flash::tests::concurrency_matrix_snapshot();
    populate_hy4_fp8_engram_shards(src.path());
    std::fs::write(src.path().join(DECOY_FILE), b"decoy")?;

    for mode in [CoreView::Original, CoreView::K8Compact] {
        let view = CheckpointView::select(src.path(), mode)?;
        let cfg = Hy4FlashConfig::from_hf(&view.config()?)?;
        let role = ReadRole::Coordinator { local_experts: true, speculator: false };
        let manifest = manifest_roles_view(&view, &[role])?;
        let dst = tempfile::tempdir()?;
        let copied = copy_listed_files(src.path(), dst.path(), &manifest);

        assert!(copied.contains("cuteafd-mc.json"), "mode={mode}");
        for layer in [1usize, 11, 21, 31] {
            let name = format!("engram-fp8-layer-{layer:02}-part-00000.safetensors");
            assert!(copied.contains(&name), "mode={mode}: missing {name}");
        }

        // Open the fresh copy-only directory without a GPU.
        let copied_view = CheckpointView::select(dst.path(), mode)?;
        let cp = open_role_view(&copied_view, role)?;
        family_registry::by_id("hy4_flash").unwrap().open(&cp)?;
        engram_placement(&cp, &cfg)?;
        prepare_hy4_flash_engram(&cp, &cfg, 2)?;
        prepare_hy4_flash_engram_from_snapshot(dst.path(), 2)?;

        // Negative mutation 1: omitting one FP8 Engram part shard fails loader open.
        std::fs::remove_file(dst.path().join("engram-fp8-layer-11-part-00000.safetensors"))?;
        assert!(
            prepare_hy4_flash_engram(&cp, &cfg, 2).is_err(),
            "mode={mode}: deleting FP8 Engram shard must fail prepare_hy4_flash_engram"
        );
        assert!(
            prepare_hy4_flash_engram_from_snapshot(dst.path(), 2).is_err(),
            "mode={mode}: deleting FP8 Engram shard must fail prepare_hy4_flash_engram_from_snapshot"
        );

        // Negative mutation 2: omitting cuteafd-mc.json fails K8Compact selection and engram_placement.
        std::fs::remove_file(dst.path().join("cuteafd-mc.json"))?;
        if mode == CoreView::K8Compact {
            assert!(
                CheckpointView::select(dst.path(), mode).is_err(),
                "deleting cuteafd-mc.json must fail K8Compact selection"
            );
        } else {
            let plain_view = CheckpointView::select(dst.path(), CoreView::Original)?;
            assert!(
                open_role_view(&plain_view, role).is_err(),
                "deleting cuteafd-mc.json must fail Hy4-flash open_role_view"
            );
        }
    }
    Ok(())
}

#[test]
fn fitq2_packages_include_manifest_cuteafd_json_reply_ref_and_negative_mutations() -> Result<()> {
    // 1. Real MCQ writer FITQ 2.0 package (Qwen4-like 3-code, fitq_manifest.json + cuteafd.json + shards).
    {
        let src = tempfile::tempdir()?;
        cuteafd_loader_placement::formats::fitq2_writer_fixture::materialize_fitq2_writer_3code(src.path())?;
        // Give the synthetic writer fixture a registered Qwen4 MoE family marker so `manifest_roles_view`
        // runs end-to-end (config.json is not part of fitq2 `weights_sha256`).
        let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(src.path().join("config.json"))?)?;
        cfg["model_type"] = json!("qwen4_moe");
        cfg["architectures"] = json!(["Qwen4MoeForConditionalGeneration"]);
        std::fs::write(src.path().join("config.json"), serde_json::to_vec(&cfg)?)?;
        std::fs::write(src.path().join(DECOY_FILE), b"decoy")?;
        let view = CheckpointView::select(src.path(), CoreView::Original)?;
        let role = ReadRole::Coordinator { local_experts: true, speculator: false };
        let manifest = manifest_roles_view(&view, &[role])?;
        let dst = tempfile::tempdir()?;
        let copied = copy_listed_files(src.path(), dst.path(), &manifest);
        for req in ["config.json", "fitq_manifest.json", "cuteafd.json", "model.safetensors.index.json"] {
            assert!(copied.contains(req), "fitq2_writer_3code missing {req}");
        }
        let copied_view = CheckpointView::select(dst.path(), CoreView::Original)?;
        assert_eq!(copied_view.fingerprint(), view.fingerprint());
        assert!(copied_view.fitq2().unwrap().addendum.is_some());

        // Deleting cuteafd.json drops addendum and alters view fingerprint.
        std::fs::remove_file(dst.path().join("cuteafd.json"))?;
        let no_addendum = CheckpointView::select(dst.path(), CoreView::Original)?;
        assert!(no_addendum.fitq2().unwrap().addendum.is_none());
        assert_ne!(no_addendum.fingerprint(), view.fingerprint());

        // Deleting fitq_manifest.json fails CheckpointView::select closed.
        std::fs::remove_file(dst.path().join("fitq_manifest.json"))?;
        assert!(CheckpointView::select(dst.path(), CoreView::Original).is_err());
    }

    // 2. NemoChonk FITQ 2.0 with cuteafd.json reply_ref + reply-ref-00001-of-00001.safetensors.
    {
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            tiny_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
        };
        let src = tempfile::tempdir()?;
        let opts = Fitq2FixtureOpts {
            reply_ref_layers: Some(vec![2]),
            ..Default::default()
        };
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(src.path(), &tiny_params_json(), &opts, &sha256_hex);
        let (dst, copied_view, _) = verify_copy_only_open(
            "nemochonk",
            src.path(),
            CoreView::Original,
            None,
            &[ReadRole::Coordinator { local_experts: true, speculator: true }],
            &[
                "config.json",
                "fitq_manifest.json",
                "cuteafd.json",
                "model.safetensors.index.json",
                "reply-ref-00001-of-00001.safetensors",
            ],
        );
        let rr = copied_view.reply_ref().context("NemoChonk FITQ 2.0 copy must retain reply_ref")?;
        assert_eq!(rr.file, "reply-ref-00001-of-00001.safetensors");
        cuteafd_loader_nemochonk::families::nemochonk::reply_ref::validate_sidecar_headers(
            &cfg,
            rr,
            dst.path(),
        )?;

        // Negative mutation: deleting reply-ref sidecar fails NemoChonk sidecar validation.
        std::fs::remove_file(dst.path().join("reply-ref-00001-of-00001.safetensors"))?;
        assert!(
            cuteafd_loader_nemochonk::families::nemochonk::reply_ref::validate_sidecar_headers(
                &cfg,
                rr,
                dst.path(),
            )
            .is_err(),
            "deleting reply-ref sidecar must fail validate_sidecar_headers"
        );
        // Negative mutation: deleting fitq_manifest.json fails CheckpointView::select.
        std::fs::remove_file(dst.path().join("fitq_manifest.json"))?;
        assert!(CheckpointView::select(dst.path(), CoreView::Original).is_err());
    }

    // 3. Hy4-flash FITQ 2.0 primary package (with cuteafd.json) + companion ENGRAM_MODEL_ID.
    {
        use cuteafd_loader_hy4::families::hy4_flash::engram::engram_placement;
        use cuteafd_loader_hy4::families::hy4_flash::second_source::{
            self,
            test_fixture::{package, source, tower_shapes, Vit},
        };
        use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;

        let src_pkg = tempfile::tempdir()?;
        package(src_pkg.path(), Vit::Encoded);
        std::fs::write(src_pkg.path().join(DECOY_FILE), b"decoy")?;

        let src_eng = tempfile::tempdir()?;
        source(src_eng.path(), &tower_shapes());
        std::fs::write(src_eng.path().join(DECOY_FILE), b"decoy")?;

        let pkg_view = CheckpointView::select(src_pkg.path(), CoreView::Original)?;
        let role = ReadRole::Coordinator { local_experts: true, speculator: false };
        let pkg_manifest = manifest_roles_view(&pkg_view, &[role])?;

        let dst_pkg = tempfile::tempdir()?;
        let copied_pkg = copy_listed_files(src_pkg.path(), dst_pkg.path(), &pkg_manifest);
        for req in [
            "config.json",
            "fitq_manifest.json",
            "cuteafd.json",
            "model.safetensors.index.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ] {
            assert!(copied_pkg.contains(req), "Hy4-flash FITQ 2.0 missing {req}");
        }

        // Companion manifest via CheckpointView::open_required_files + companion.shards().
        let bound = second_source::with_source(
            pkg_view.clone(),
            Some(src_eng.path()),
            cuteafd_loader_plan::plan::MediaMode::Auto,
        )?;
        let companion = bound.companion().context("expected Hy4-flash companion")?;
        let mut comp_files: BTreeSet<String> = companion
            .shards()
            .into_iter()
            .map(|p| Path::new(p).strip_prefix(companion.snapshot()).unwrap().to_string_lossy().into_owned())
            .collect();
        let comp_view = CheckpointView::select(companion.snapshot(), CoreView::Original)?;
        comp_files.extend(comp_view.open_required_files());
        let comp_manifest = manifest_from_files_view(
            companion.snapshot(),
            "engram".into(),
            comp_files,
            Some(&comp_view),
        )?;

        let dst_eng = tempfile::tempdir()?;
        let copied_eng = copy_listed_files(src_eng.path(), dst_eng.path(), &comp_manifest);
        assert!(copied_eng.contains("cuteafd-mc.json"));
        assert!(copied_eng.contains("engram-fp8-layer-01-part-00000.safetensors"));
        assert!(copied_eng.contains("engram-lookup.safetensors"));
        assert!(copied_eng.contains("native-globals-0001.safetensors"));

        // Open BOTH copied directories cleanly without a GPU.
        let opened_pkg = CheckpointView::select(dst_pkg.path(), CoreView::Original)?;
        assert!(opened_pkg.fitq2().unwrap().addendum.is_some());
        let opened_bound = second_source::with_source(
            opened_pkg,
            Some(dst_eng.path()),
            cuteafd_loader_plan::plan::MediaMode::Auto,
        )?;
        assert_eq!(second_source::tower(&opened_bound)?, second_source::Tower::Source);
        let cp = Checkpoint::open_view(&opened_bound)?;
        let cfg = Hy4FlashConfig::from_hf(&cp.config)?;
        engram_placement(&cp, &cfg)?;

        // Negative mutations: deleting fitq_manifest.json or an FP8 Engram shard fails closed.
        std::fs::remove_file(dst_eng.path().join("engram-fp8-layer-31-part-00000.safetensors"))?;
        let retry_pkg = CheckpointView::select(dst_pkg.path(), CoreView::Original)?;
        assert!(
            second_source::with_source(
                retry_pkg,
                Some(dst_eng.path()),
                cuteafd_loader_plan::plan::MediaMode::Auto,
            )
            .is_err(),
            "deleting FP8 Engram shard from companion must fail second_source::with_source"
        );
        std::fs::remove_file(dst_pkg.path().join("fitq_manifest.json"))?;
        assert!(CheckpointView::select(dst_pkg.path(), CoreView::Original).is_err());
    }
    Ok(())
}

#[test]
fn ergo_mc_and_bundled_dspark_and_standalone_drafters_negative_mutations() -> Result<()> {
    // 1. Ergo MC reply-ref negative mutations.
    {
        let hub = tempfile::tempdir()?;
        let src = hub.path().join("models--test--ergo-mc/snapshots/0123456789012345678901234567890123456789");
        write_ergo_mc_snapshot(&src);
        publish_ergo_reply_ref(&src, &[1]);
        let (dst, copied_view, _) = verify_copy_only_open(
            "ergo",
            &src,
            CoreView::K8Compact,
            None,
            &[ReadRole::Coordinator { local_experts: true, speculator: false }],
            &["cuteafd-mc.json", "reply-ref-00001-of-00001.safetensors"],
        );
        std::fs::remove_file(dst.path().join("reply-ref-00001-of-00001.safetensors"))?;
        assert!(cuteafd_loader_ergo::families::ergo::reply_ref::Sidecar::open_view(&copied_view).is_err());
        std::fs::remove_file(dst.path().join("cuteafd-mc.json"))?;
        assert!(CheckpointView::select(dst.path(), CoreView::K8Compact).is_err());
    }

    // 2. Inkling 2 bundled dSpark shard is included when speculator=true, omitted when speculator=false.
    {
        let src = tempfile::tempdir()?;
        write_minimal_inkling2_snapshot(src.path(), true);
        let with_spec = manifest_roles(
            src.path(),
            &[ReadRole::Coordinator { local_experts: true, speculator: true }],
        )?;
        assert!(with_spec.files.iter().any(|f| f.path == "mtp.safetensors"));
        let without_spec = manifest_roles(
            src.path(),
            &[ReadRole::Coordinator { local_experts: true, speculator: false }],
        )?;
        assert!(!without_spec.files.iter().any(|f| f.path == "mtp.safetensors"));
    }

    // 3. Standalone drafters include model.safetensors and fail if deleted.
    for (family_id, writer) in [
        ("dflash2", write_standalone_dflash2_snapshot as fn(&Path)),
        ("dspark", write_standalone_dspark_snapshot as fn(&Path)),
    ] {
        let src = tempfile::tempdir()?;
        writer(src.path());
        let (dst, _, _) = verify_copy_only_open(
            family_id,
            src.path(),
            CoreView::Original,
            None,
            &[ReadRole::Drafter],
            &["config.json", "model.safetensors"],
        );
        std::fs::remove_file(dst.path().join("model.safetensors"))?;
        assert!(
            open_role(dst.path(), ReadRole::Drafter).is_err(),
            "{family_id}: deleting model.safetensors must fail open_role"
        );
    }

    // 4. Native EXLR8 v4 Kimi manifest & shard discovery via CheckpointView::open_required_files.
    {
        use cuteafd_loader_placement::plan::exlr8::{pmul1x, v4};
        let src = tempfile::tempdir()?;
        let mut cfg = kimi_k3_config();
        cfg["architectures"] = json!(["KimiK31ForConditionalGeneration"]);
        let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        cfg["text_config"]["dsa_config"] = json!({
            "dsa_layers": full_attn,
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        });
        std::fs::write(src.path().join("config.json"), serde_json::to_vec(&cfg)?)?;
        std::fs::create_dir_all(src.path().join("manifests"))?;
        std::fs::create_dir_all(src.path().join("experts"))?;
        let routed_row = vec![1.5f64; pmul1x::UNITS];
        let gate_up = vec![routed_row; pmul1x::EXPERTS];
        let down = vec![1.5f64; pmul1x::EXPERTS];
        let shared_gu = vec![2.0f64; v4::SHARED_UNITS];
        let mut layers = serde_json::Map::new();
        for layer in v4::FIRST_MOE_LAYER..v4::LAYERS {
            layers.insert(
                layer.to_string(),
                json!({
                    "gate": &gate_up,
                    "up": &gate_up,
                    "down": &down,
                    "shared": { "gate": &shared_gu, "up": &shared_gu, "down": 2.0 },
                }),
            );
        }
        let manifest_json = json!({
            "format": v4::MANIFEST_FORMAT,
            "name": "k1p5",
            "version": "1",
            "source": "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
            "requires": { "trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"], "stores": [], "mixing": "none" },
            "layers": layers,
        });
        std::fs::write(
            src.path().join("manifests/exlr8-manifest-k1p5.json"),
            serde_json::to_vec(&manifest_json)?,
        )?;
        let meta = serde_json::to_vec(&json!({
            "__metadata__": { "format": v4::FORMAT, "scheme": v4::SCHEME, "model": v4::MODEL }
        }))?;
        let mut marker = Vec::with_capacity(8 + meta.len());
        marker.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        marker.extend_from_slice(&meta);
        std::fs::write(src.path().join("experts/exlr8-layer-001.index.safetensors"), &marker)?;

        let view = CheckpointView::select_with_manifest(src.path(), CoreView::Original, Some("k1p5"))?;
        let required: BTreeSet<String> = view.open_required_files().into_iter().collect();
        assert!(required.contains("config.json"));
        assert!(required.contains("manifests/exlr8-manifest-k1p5.json"));
        assert!(required.contains("dense/exlr8-vocab.safetensors"));
        assert!(required.contains("dense/exlr8-dense-000.safetensors"));
        assert!(required.contains("dense/exlr8-dense-092.safetensors"));
        assert!(required.contains("experts/exlr8-layer-001.index.safetensors"));
        assert!(required.contains("experts/exlr8-layer-001.k1p5.safetensors"));
        assert!(required.contains("experts/exlr8-layer-001.k2.safetensors"));
        assert!(required.contains("experts/exlr8-layer-092.k2.safetensors"));
        // Negative mutation: deleting manifests/exlr8-manifest-k1p5.json fails selection.
        std::fs::remove_file(src.path().join("manifests/exlr8-manifest-k1p5.json"))?;
        assert!(CheckpointView::select_with_manifest(src.path(), CoreView::Original, Some("k1p5")).is_err());
    }

    Ok(())
}
