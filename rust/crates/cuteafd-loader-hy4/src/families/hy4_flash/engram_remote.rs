//! Hy4-flash (`hy4_flash`) Remote Engram source and 64-column [`EngramColumnMap`] builder
//! (Item #954 PR 3).
//!
//! Hy4-flash stores 4 FP8 Engram layers (`[1, 11, 21, 31]`, 16 heads per layer = 64 columns),
//! each as contiguous row-interleaved `U8` shards (`engram-fp8-layer-XX-part-*.safetensors`,
//! `fp8_e4m3_f32scale_row_interleaved_v1`, `100 B/row` = `96` E4M3 codes + `4` F32 scale)
//! declared in `cuteafd-mc.json`'s `engram_fp8` manifest.
//!
//! Columns pack contiguously inside each Spark rank's RemoteArena (`EngramColumnMap::from_layer_columns`),
//! supporting arbitrary unaligned byte offsets (`100 B × prime`), and always charge the actual
//! heaviest-rank 2 MiB THP-rounded arena size (`EngramColumnMap::per_rank_arena_bytes()`).
use std::path::{Component, Path};

use anyhow::{Context, Result, ensure};
use cuteafd_core::remote_arena::{ENGRAM_HY4_FLASH_FP8_ROW_BYTES, EngramColumnMap};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_io::TablePart;
use cuteafd_loader_placement::plan::checkpoint::mc::{ENGRAM_FP8_LAYOUT, EngramFp8};
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
use cuteafd_loader_placement::push_load::builder::EngramLayerSource;

use super::config::Hy4FlashConfig;
use super::engram::{
    ENGRAM_EMBED_WIDTH, ENGRAM_FP8_ROW_BYTES, ENGRAM_HEADS, engram_placement, read_fp8_part_header,
};

/// Detail text for structured `[UNQUALIFIED_WORK]` warnings when `ENGRAM_PLACEMENT=auto` promotes
/// a Hy4-flash topology onto Spark RemoteArena before live hardware qualification.
pub const UNVERIFIED_HY4_FLASH_AUTO_ENGRAM_DETAIL: &str =
    "auto-promoted ENGRAM_PLACEMENT=spark on a feasible but unverified cell; harvest for live verification";

/// Validated Hy4-flash Remote Engram layout: 64-column map (4 layers × 16 heads) and 4 contiguous
/// single-plane `100 B/row` checkpoint sources.
#[derive(Debug, Clone)]
pub struct Hy4FlashEngramLayout {
    pub cfg: Hy4FlashConfig,
    pub column_map: EngramColumnMap,
    pub sources: Vec<EngramLayerSource>,
}

/// Builds the 4-layer × 16-head (64-column) [`EngramColumnMap`] for Hy4-flash directly from
/// `cfg.engram_vocab_sizes` (`100 B/row`), validating every layer's head count and total row count.
pub fn build_hy4_flash_column_map(cfg: &Hy4FlashConfig, world: usize) -> Result<EngramColumnMap> {
    super::second_source::require_fp8_for_spark(cfg)?;
    const _: () = assert!(ENGRAM_HY4_FLASH_FP8_ROW_BYTES == ENGRAM_FP8_ROW_BYTES);
    ensure!(
        cfg.engram_head_width() == ENGRAM_EMBED_WIDTH,
        "Hy4-flash Remote Engram head width {} differs from expected {ENGRAM_EMBED_WIDTH}",
        cfg.engram_head_width()
    );
    ensure!(
        cfg.engram_total_heads() == ENGRAM_HEADS,
        "Hy4-flash Remote Engram requires {ENGRAM_HEADS} heads per layer, config declares {}",
        cfg.engram_total_heads()
    );
    ensure!(
        !cfg.engram_layers.is_empty(),
        "Hy4-flash config declares zero Engram layers"
    );

    let mut per_layer_slices: Vec<&[u64]> = Vec::with_capacity(cfg.engram_layers.len());
    let mut expected_totals: Vec<u64> = Vec::with_capacity(cfg.engram_layers.len());
    for &layer in &cfg.engram_layers {
        let sizes = cfg
            .engram_vocab_sizes
            .get(&layer)
            .with_context(|| format!("Hy4-flash layer {layer} missing engram_vocab_sizes entry"))?;
        ensure!(
            sizes.len() == ENGRAM_HEADS,
            "Hy4-flash layer {layer} has {} Engram heads, expected {ENGRAM_HEADS}",
            sizes.len()
        );
        let mut total = 0u64;
        for (head, &rows) in sizes.iter().enumerate() {
            ensure!(
                rows > 0,
                "Hy4-flash layer {layer} head {head} has zero Engram rows"
            );
            total = total
                .checked_add(rows)
                .with_context(|| format!("Hy4-flash layer {layer} Engram row sum overflow"))?;
        }
        per_layer_slices.push(sizes.as_slice());
        expected_totals.push(total);
    }

    let column_map = EngramColumnMap::from_layer_columns(
        &per_layer_slices,
        ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
        world,
    )?;
    ensure!(
        column_map.num_layers() == cfg.engram_layers.len(),
        "Hy4-flash EngramColumnMap layer count {} differs from config ({})",
        column_map.num_layers(),
        cfg.engram_layers.len()
    );
    for (idx, (&layer, &expected)) in cfg.engram_layers.iter().zip(&expected_totals).enumerate() {
        ensure!(
            column_map.layer_rows(idx) == Some(expected),
            "Hy4-flash EngramColumnMap layer_idx {idx} (decoder layer {layer}) rows {:?} differs from config ({expected})",
            column_map.layer_rows(idx)
        );
    }
    Ok(column_map)
}

/// Strictly validates every `engram-fp8-layer-XX-part-*.safetensors` shard header on disk for all
/// Hy4-flash Engram layers and builds the ordered `Vec<EngramLayerSource>` (`SinglePlane`, `100 B/row`).
///
/// Propagates every file-open, header-decode, row-offset, and truncation I/O error fail-closed.
pub fn hy4_flash_engram_sources(
    snapshot: &Path,
    cfg: &Hy4FlashConfig,
    engram_fp8: &EngramFp8,
) -> Result<Vec<EngramLayerSource>> {
    ensure!(
        engram_fp8.layout == ENGRAM_FP8_LAYOUT
            && engram_fp8.row_bytes == ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
        "Hy4-flash Remote Engram requires layout {ENGRAM_FP8_LAYOUT} at {} B/row, found {} at {} B/row",
        ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
        engram_fp8.layout,
        engram_fp8.row_bytes
    );
    ensure!(
        cfg.engram_head_width() == ENGRAM_EMBED_WIDTH && cfg.engram_total_heads() == ENGRAM_HEADS,
        "Hy4-flash Remote Engram requires {ENGRAM_HEADS} heads × {ENGRAM_EMBED_WIDTH} dims"
    );
    ensure!(
        engram_fp8.layers.len() == cfg.engram_layers.len(),
        "engram_fp8 declares {} layers, config expects {} ({:?})",
        engram_fp8.layers.len(),
        cfg.engram_layers.len(),
        cfg.engram_layers
    );

    let mut sources = Vec::with_capacity(cfg.engram_layers.len());
    let mut total_bytes = 0u64;
    for &layer in &cfg.engram_layers {
        let expected_rows = cfg
            .engram_rows(layer)
            .with_context(|| format!("Hy4-flash layer {layer} is not an Engram layer"))?;
        let entry = engram_fp8.layer(layer).with_context(|| {
            format!(
                "engram_fp8 lacks layer {layer} (expected engram-fp8-layer-{layer:02}-part-*.safetensors)"
            )
        })?;
        let layer_rows = entry.total_rows()?;
        ensure!(
            layer_rows == expected_rows,
            "Hy4-flash FP8 Engram layer {layer} has {layer_rows} rows, config expects {expected_rows}"
        );
        let mut parts = Vec::with_capacity(entry.parts.len());
        let mut row_start = 0u64;
        for part in &entry.parts {
            ensure!(
                !part.file.is_empty()
                    && Path::new(&part.file)
                        .components()
                        .all(|c| matches!(c, Component::Normal(_))),
                "invalid FP8 Engram part shard path {}",
                part.file
            );
            let path = snapshot.join(&part.file);
            let offset = read_fp8_part_header(&path, &part.tensor, row_start, part.rows)?;
            parts.push(TablePart {
                path,
                offset,
                rows: part.rows,
            });
            row_start = row_start
                .checked_add(part.rows)
                .context("Hy4-flash FP8 Engram row_start overflow")?;
        }
        ensure!(
            row_start == expected_rows,
            "Hy4-flash FP8 Engram layer {layer} part sum {row_start} differs from expected {expected_rows}"
        );
        let layer_bytes = expected_rows
            .checked_mul(ENGRAM_HY4_FLASH_FP8_ROW_BYTES as u64)
            .context("Hy4-flash FP8 Engram layer bytes overflow")?;
        total_bytes = total_bytes
            .checked_add(layer_bytes)
            .context("Hy4-flash FP8 Engram total bytes overflow")?;
        sources.push(EngramLayerSource::SinglePlane {
            row_bytes: ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
            parts,
        });
    }

    let declared = engram_fp8
        .total_bytes()
        .context("invalid engram_fp8 byte total")?;
    ensure!(
        declared == total_bytes,
        "engram_fp8 total bytes ({declared}) differs from validated shard total ({total_bytes})"
    );
    Ok(sources)
}

/// Strict runtime entry point: validates `cuteafd-mc.json` `engram_fp8`, opens and validates
/// every `engram-fp8-layer-XX-part-*.safetensors` shard header on disk, validates every layer's
/// shard row total against `column_map.layer_rows(layer_idx)`, and builds `(column_map, sources)`.
pub fn prepare_hy4_flash_engram(
    checkpoint: &Checkpoint,
    cfg: &Hy4FlashConfig,
    world: usize,
) -> Result<Hy4FlashEngramLayout> {
    super::second_source::require_spark_readable(checkpoint, cfg)?;
    let engram_fp8 = checkpoint
        .view
        .as_ref()
        .and_then(|v| v.engram_fp8())
        .context("Hy4-flash requires FP8 Engram shards (engram-fp8-layer-*-part-*.safetensors) declared in cuteafd-mc.json or cuteafd.json")?;
    let column_map = build_hy4_flash_column_map(cfg, world)?;
    let sources = hy4_flash_engram_sources(&checkpoint.snapshot, cfg, engram_fp8)?;
    ensure!(
        sources.len() == column_map.num_layers(),
        "Hy4-flash Engram source layer count ({}) differs from column map ({})",
        sources.len(),
        column_map.num_layers()
    );
    for (layer_idx, source) in sources.iter().enumerate() {
        ensure!(
            source.row_bytes() == ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
            "Hy4-flash Engram source layer {layer_idx} row width ({} B) differs from {} B",
            source.row_bytes(),
            ENGRAM_HY4_FLASH_FP8_ROW_BYTES
        );
        let source_rows = source.total_rows()?;
        let expected_rows = column_map
            .layer_rows(layer_idx)
            .with_context(|| format!("missing Hy4-flash EngramColumnMap layer {layer_idx}"))?;
        ensure!(
            source_rows == expected_rows,
            "Hy4-flash Engram source layer {layer_idx} total rows ({source_rows}) differs from column map ({expected_rows})"
        );
    }
    Ok(Hy4FlashEngramLayout {
        cfg: cfg.clone(),
        column_map,
        sources,
    })
}

/// Strict Spark-worker snapshot entry point used by `prepare_remote_engram_sources`: selects the
/// validated MC checkpoint view from `snapshot`, reads `Hy4FlashConfig` + `engram_fp8`, validates
/// every `engram-fp8-layer-XX-part-*.safetensors` shard header on disk, and returns
/// `(EngramColumnMap, Vec<EngramLayerSource>)`.
pub fn prepare_hy4_flash_engram_from_snapshot(
    snapshot: &Path,
    world: usize,
) -> Result<(EngramColumnMap, Vec<EngramLayerSource>)> {
    let view = select_mc_view_for_engram(snapshot)?;
    let cfg = Hy4FlashConfig::from_hf(&view.config()?)?;
    super::second_source::require_fp8_for_spark(&cfg)?;
    let engram_fp8 = view
        .engram_fp8()
        .context("Hy4-flash requires FP8 Engram shards (engram-fp8-layer-*-part-*.safetensors) declared in cuteafd-mc.json or cuteafd.json")?;
    let column_map = build_hy4_flash_column_map(&cfg, world)?;
    let sources = hy4_flash_engram_sources(snapshot, &cfg, engram_fp8)?;
    ensure!(
        sources.len() == column_map.num_layers(),
        "Hy4-flash Engram source layer count ({}) differs from column map ({})",
        sources.len(),
        column_map.num_layers()
    );
    for (layer_idx, source) in sources.iter().enumerate() {
        let source_rows = source.total_rows()?;
        let expected_rows = column_map
            .layer_rows(layer_idx)
            .with_context(|| format!("missing Hy4-flash EngramColumnMap layer {layer_idx}"))?;
        ensure!(
            source_rows == expected_rows,
            "Hy4-flash Engram source layer {layer_idx} total rows ({source_rows}) differs from column map ({expected_rows})"
        );
    }
    Ok((column_map, sources))
}

fn select_mc_view_for_engram(snapshot: &Path) -> Result<CheckpointView> {
    let first_err = match CheckpointView::select(snapshot, CoreView::Original) {
        Ok(view) => return Ok(view),
        Err(err) => err,
    };
    for fallback in [CoreView::K8Compact, CoreView::K6Compact] {
        if let Ok(view) = CheckpointView::select(snapshot, fallback) {
            return Ok(view);
        }
    }
    Err(first_err)
}

/// Offline planner entry point (`cuteafd plan`): validates `cuteafd-mc.json` `engram_fp8` metadata
/// (`engram_placement`) and builds the exact 64-column `EngramColumnMap` from `cfg.engram_vocab_sizes`
/// without opening multi-GB shard payloads on disk.
pub fn hy4_flash_column_map_for_plan(
    checkpoint: &Checkpoint,
    cfg: &Hy4FlashConfig,
    world: usize,
) -> Result<EngramColumnMap> {
    super::second_source::require_spark_readable(checkpoint, cfg)?;
    let _ = engram_placement(checkpoint, cfg)?;
    build_hy4_flash_column_map(cfg, world)
}

/// Builds the structured `[UNQUALIFIED_WORK]` warning payload when `ENGRAM_PLACEMENT=auto`
/// promotes a feasible Hy4-flash topology onto Spark RemoteArena.
pub fn engram_unqualified_warning(
    rtx_gpus: usize,
    spark_ranks: usize,
    table_only: bool,
) -> UnqualifiedWorkWarning {
    let role = if table_only { "-table-only" } else { "" };
    let cell = format!("{rtx_gpus}xRTX+{spark_ranks}xSpark/engram-fp8-100b{role}");
    UnqualifiedWorkWarning::new(
        "engram_placement",
        "hy4_flash",
        cell,
        UNVERIFIED_HY4_FLASH_AUTO_ENGRAM_DETAIL,
    )
}

#[cfg(any(test, feature = "test-support"))]
pub mod test_fixture {
    use super::*;
    use cuteafd_loader_placement::plan::checkpoint::mc::MC_MANIFEST;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::Write;

    pub const LAYER_PRIMES: [[u64; 16]; 4] = [
        [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179],
        [181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269],
        [271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367],
        [373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461],
    ];

    pub fn write_fp8_engram_part(
        path: &Path,
        tensor_name: &str,
        row_start: u64,
        rows: u64,
        payload: &[u8],
    ) -> Result<()> {
        assert_eq!(payload.len(), rows as usize * ENGRAM_HY4_FLASH_FP8_ROW_BYTES);
        let header = json!({
            "__metadata__": {
                "engram_layout": ENGRAM_FP8_LAYOUT,
                "row_start": row_start.to_string(),
            },
            tensor_name: {
                "dtype": "U8",
                "shape": [rows, ENGRAM_HY4_FLASH_FP8_ROW_BYTES],
                "data_offsets": [0, payload.len()],
            }
        });
        let header_bytes = serde_json::to_vec(&header)?;
        let mut f = File::create(path)?;
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        f.write_all(payload)?;
        f.flush()?;
        Ok(())
    }

    pub fn write_empty_safetensors(path: &Path, name: &str, dtype: &str, shape: &[usize], bytes: usize) -> Result<()> {
        let header = json!({
            name: {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, bytes],
            }
        });
        let hbytes = serde_json::to_vec(&header)?;
        let mut f = File::create(path)?;
        f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
        f.write_all(&hbytes)?;
        f.write_all(&vec![0u8; bytes])?;
        f.flush()?;
        Ok(())
    }

    pub fn hy4_config_with_primes(primes: &[[u64; 16]; 4]) -> Value {
        let mut vocab_map = serde_json::Map::new();
        for (&one_based, sizes) in [2usize, 12, 22, 32].iter().zip(primes) {
            vocab_map.insert(
                one_based.to_string(),
                json!([&sizes[0..8], &sizes[8..16]]),
            );
        }
        let layer_types: Vec<&str> = (0..42)
            .map(|i| if i % 4 == 0 { "deepseek_sparse_attention" } else { "sliding_attention" })
            .collect();
        let mlp_types: Vec<&str> = (0..42)
            .map(|i| if i == 0 { "dense" } else { "sparse" })
            .collect();
        let mut root: serde_json::Value = serde_json::from_str(
            r#"{
                "model_type": "hy_v4_flash",
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "image_token_id": 120120,
                "video_token_id": 120124,
                "eos_token_id": 120025,
                "text_config": {
                    "vocab_size": 120832,
                    "hidden_size": 3072,
                    "num_hidden_layers": 42,
                    "intermediate_size": 13824,
                    "max_position_embeddings": 262144,
                    "rms_norm_eps": 1e-5,
                    "hidden_act": "silu",
                    "attention_bias": false,
                    "enable_ihc": true,
                    "use_mla": true,
                    "gated_mla": true,
                    "enable_lm_head_fp32": true,
                    "moe_router_enable_expert_bias": true,
                    "moe_router_use_sigmoid": true,
                    "compressed_indexer_key_pooling": "gated",
                    "compressed_indexer_skip_fine_select": true,
                    "learnable_sink": true,
                    "sandwich_norm": true,
                    "use_compressed_indexer": true,
                    "use_dsa": true,
                    "dsa_skip_attn_post_norm": false,
                    "hc_mult": 4,
                    "hc_eps": 1e-6,
                    "hc_magnitude": 2.0,
                    "q_lora_rank": 1024,
                    "kv_lora_rank": 512,
                    "qk_nope_head_dim": 192,
                    "qk_rope_head_dim": 64,
                    "v_head_dim": 256,
                    "num_attention_heads": 32,
                    "swa_num_attention_heads": 64,
                    "swa_qk_nope_head_dim": 192,
                    "swa_qk_rope_head_dim": 64,
                    "swa_v_head_dim": 256,
                    "sliding_window": 512,
                    "compressed_indexer_head_dim": 128,
                    "compressed_indexer_num_attention_heads": 16,
                    "compressed_indexer_compress_ratio": 4,
                    "compressed_indexer_group_topk": 512,
                    "compressed_indexer_candidate_topk": 2048,
                    "n_routed_experts": 512,
                    "num_experts_per_tok": 16,
                    "moe_intermediate_size": 1536,
                    "routed_expert_hidden_size": 1536,
                    "n_shared_experts": 1,
                    "n_group": 1,
                    "topk_group": 1,
                    "norm_topk_prob": true,
                    "routed_scaling_factor": 3.998,
                    "swiglu_limit": 10.0,
                    "engram_layer_ids": [2, 12, 22, 32],
                    "engram_max_ngram_size": 3,
                    "engram_n_embed_per_ngram": 768,
                    "engram_n_head_per_ngram": 8,
                    "engram_pad_id": 120002,
                    "engram_seed": 10007,
                    "engram_fp8_embedding": true,
                    "engram_lookup_table_size": 120818,
                    "rope_parameters": {
                        "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000.0, "mrope_interleaved": true},
                        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": true}
                    }
                }
            }"#,
        )
        .expect("static Hy4-flash config json must parse");
        let text = root
            .get_mut("text_config")
            .and_then(|v| v.as_object_mut())
            .expect("text_config object");
        text.insert("layer_types".into(), json!(layer_types));
        text.insert("mlp_layer_types".into(), json!(mlp_types));
        text.insert(
            "engram_layer_head_vocab_sizes".into(),
            serde_json::Value::Object(vocab_map),
        );
        root
    }

    /// Writes a minimal valid MC Hy4-flash snapshot containing real multi-part 100-byte FP8
    /// Engram shards and I32 `lookup_table` tensors across all 4 Engram layers (`[1, 11, 21, 31]`).
    pub fn write_hy4_fp8_engram_snapshot(
        dir: &Path,
        primes: &[[u64; 16]; 4],
        parts_per_layer: usize,
    ) -> Result<(Hy4FlashConfig, Vec<Vec<u8>>)> {
        write_hy4_fp8_engram_source(dir, &hy4_config_with_primes(primes), parts_per_layer, &[])
    }

    /// The same for any config, plus `extra` BF16 tensors in a sparse `native-globals-0001.safetensors`.
    pub fn write_hy4_fp8_engram_source(
        dir: &Path,
        cfg_json: &Value,
        parts_per_layer: usize,
        extra: &[(String, Vec<usize>)],
    ) -> Result<(Hy4FlashConfig, Vec<Vec<u8>>)> {
        let cfg = Hy4FlashConfig::from_hf(cfg_json)?;
        let cfg_bytes = serde_json::to_vec(cfg_json)?;
        std::fs::write(dir.join("config.json"), &cfg_bytes)?;
        std::fs::write(dir.join("config.k8.json"), &cfg_bytes)?;
        let quant_bytes = b"{}".to_vec();
        std::fs::write(dir.join("quantize_config.json"), &quant_bytes)?;
        std::fs::write(dir.join("quantize_config.k8.json"), &quant_bytes)?;

        let core_tensor = "model.layers.0.self_attn.q_a_proj.weight";
        write_empty_safetensors(&dir.join("core.safetensors"), core_tensor, "BF16", &[1, 1], 2)?;

        let mut weight_map = BTreeMap::<String, String>::new();
        weight_map.insert(core_tensor.to_string(), "core.safetensors".to_string());

        // Write one shared lookup-table safetensors file carrying all 4 layers' `lookup_table` I32 tensors.
        let lookup_len = cfg.engram_lookup_table_size;
        let lookup_payload: Vec<u8> = (0..lookup_len)
            .flat_map(|i| (i as i32).to_le_bytes())
            .collect();
        let mut lookup_header = serde_json::Map::new();
        let mut lookup_off = 0usize;
        for &layer in &cfg.engram_layers {
            let name = format!("model.layers.{layer}.engram_layer.lookup_table");
            let end = lookup_off + lookup_payload.len();
            lookup_header.insert(
                name.clone(),
                json!({
                    "dtype": "I32",
                    "shape": [lookup_len],
                    "data_offsets": [lookup_off, end],
                }),
            );
            weight_map.insert(name, "engram-lookup.safetensors".to_string());
            lookup_off = end;
        }
        let lh_bytes = serde_json::to_vec(&Value::Object(lookup_header))?;
        let mut lf = File::create(dir.join("engram-lookup.safetensors"))?;
        lf.write_all(&(lh_bytes.len() as u64).to_le_bytes())?;
        lf.write_all(&lh_bytes)?;
        for _ in &cfg.engram_layers {
            lf.write_all(&lookup_payload)?;
        }
        lf.flush()?;

        if !extra.is_empty() {
            let (mut header, mut end) = (serde_json::Map::new(), 0usize);
            for (name, shape) in extra {
                let bytes = shape.iter().product::<usize>() * 2;
                header.insert(name.clone(), json!({"dtype": "BF16", "shape": shape, "data_offsets": [end, end + bytes]}));
                weight_map.insert(name.clone(), "native-globals-0001.safetensors".to_string());
                end += bytes;
            }
            let header = serde_json::to_vec(&Value::Object(header))?;
            let mut file = File::create(dir.join("native-globals-0001.safetensors"))?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            file.set_len((8 + header.len() + end) as u64)?;
        }

        let mut layer_tables: Vec<Vec<u8>> = Vec::with_capacity(4);
        let mut engram_layers_json = Vec::with_capacity(4);
        for (layer_idx, &layer) in cfg.engram_layers.iter().enumerate() {
            let total_rows = cfg.engram_rows(layer).unwrap() as usize;
            let bf16_tensor = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            let bf16_file = format!("engram-bf16-layer-{layer:02}.safetensors");
            write_empty_safetensors(&dir.join(&bf16_file), &bf16_tensor, "BF16", &[1, 1], 2)?;
            weight_map.insert(bf16_tensor.clone(), bf16_file);

            let mut full_bytes = vec![0u8; total_rows * ENGRAM_HY4_FLASH_FP8_ROW_BYTES];
            for row in 0..total_rows {
                let tag = ((layer_idx as u64 + 1) << 40) ^ ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let base = row * ENGRAM_HY4_FLASH_FP8_ROW_BYTES;
                for b in 0..96 {
                    full_bytes[base + b] = (((tag >> ((b % 8) * 8)) as u8) ^ (b as u8)) & 0x7E;
                }
                let scale = 0.5f32 + (row % 17) as f32 * 0.125;
                full_bytes[base + 96..base + 100].copy_from_slice(&scale.to_le_bytes());
            }

            // Split rows unevenly across `parts_per_layer` shards so individual head columns span
            // multiple parts and start at unaligned byte offsets (`100 B × prime`).
            let base_rows = total_rows / parts_per_layer;
            let rem = total_rows % parts_per_layer;
            let mut cursor = 0usize;
            let mut parts_json = Vec::with_capacity(parts_per_layer);
            for p in 0..parts_per_layer {
                let take = base_rows + usize::from(p < rem);
                let part_file = format!("engram-fp8-layer-{layer:02}-part-{p:05}.safetensors");
                let part_tensor = format!(
                    "model.layers.{layer}.engram_layer.multi_head_embedding.embedding.strided_{p:05}"
                );
                let slice = &full_bytes[cursor * ENGRAM_HY4_FLASH_FP8_ROW_BYTES
                    ..(cursor + take) * ENGRAM_HY4_FLASH_FP8_ROW_BYTES];
                write_fp8_engram_part(
                    &dir.join(&part_file),
                    &part_tensor,
                    cursor as u64,
                    take as u64,
                    slice,
                )?;
                parts_json.push(json!({
                    "tensor": part_tensor,
                    "file": part_file,
                    "rows": take,
                    "sha256": "c".repeat(64),
                }));
                cursor += take;
            }
            assert_eq!(cursor, total_rows);
            layer_tables.push(full_bytes);
            engram_layers_json.push(json!({
                "tensor": bf16_tensor,
                "sha256": "b".repeat(64),
                "parts": parts_json,
            }));
        }

        let idx_bytes = serde_json::to_vec(&json!({"weight_map": weight_map}))?;
        std::fs::write(dir.join("model.safetensors.index.json"), &idx_bytes)?;
        std::fs::write(dir.join("model.k8.safetensors.index.json"), &idx_bytes)?;

        let mut shared = Sha256::new();
        for (k, v) in &weight_map {
            if k != core_tensor {
                shared.update(format!("{k}\0{v}\n"));
            }
        }
        let shared_digest = format!("{:x}", shared.finalize());
        let make_variant = |name: &str, cfg_f: &str, idx_f: &str, q_f: &str, bits: u8| {
            let mut metas = BTreeMap::new();
            metas.insert(cfg_f.to_string(), format!("{:x}", Sha256::digest(&cfg_bytes)));
            metas.insert(idx_f.to_string(), format!("{:x}", Sha256::digest(&idx_bytes)));
            metas.insert(q_f.to_string(), format!("{:x}", Sha256::digest(&quant_bytes)));
            let mut fp = Sha256::new();
            fp.update(format!("cuteafd-mc-view-v1\0{name}\0{shared_digest}\0"));
            for (k, v) in &metas {
                fp.update(format!("{k}\0{v}\n"));
            }
            json!({
                "name": name,
                "index": idx_f,
                "config": cfg_f,
                "quantize": q_f,
                "core_bits": bits,
                "core_tensors": [core_tensor],
                "metadata_sha256": metas,
                "fingerprint": format!("{:x}", fp.finalize()),
            })
        };

        let mc = json!({
            "schema": "cuteafd-mc-v1",
            "required_features": [],
            "source": {"repo": "synthetic/hy4-flash", "revision": "a".repeat(40)},
            "original_core_dtype": "BF16",
            "shared_inventory_sha256": shared_digest,
            "variants": [
                make_variant("original", "config.json", "model.safetensors.index.json", "quantize_config.json", 16),
                make_variant("k8-compact", "config.k8.json", "model.k8.safetensors.index.json", "quantize_config.k8.json", 8),
            ],
            "engram_fp8": {
                "layout": ENGRAM_FP8_LAYOUT,
                "row_bytes": ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
                "code_dtype": "F8_E4M3",
                "scale_dtype": "F32",
                "recipe": format!(
                    "vendor BF16 per-row E4M3 round trip, BF16 scale held in F32, decode = BF16(F32 code*scale); reference={}",
                    "a".repeat(40)
                ),
                "layers": engram_layers_json,
            },
            "exl3_codebook": {"name": "mul1", "multiplier": 2212286765u64},
        });
        std::fs::write(dir.join(MC_MANIFEST), serde_json::to_vec(&mc)?)?;
        Ok((cfg, layer_tables))
    }
}

#[cfg(test)]
mod tests {
    use super::test_fixture::*;
    use super::*;
    use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
    use cuteafd_loader_placement::push_load::builder::{
        build_engram_host_push_plan, load_rank_engram_from_local_mount,
    };
    use serde_json::json;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn hy4_flash_64_column_map_unaligned_starts_and_per_rank_arena_bytes_across_1_to_8_sparks() -> Result<()> {
        // Use large prime head sizes modeled on realistic ~10M-row Hy4 heads so 2 MiB THP rounding
        // and LPT imbalance across 1..=8 Sparks are directly observable.
        let large_primes: [[u64; 16]; 4] = [
            [
                9_000_011, 9_000_049, 9_000_059, 9_000_067, 9_000_089, 9_000_113, 9_000_121, 9_000_169,
                9_100_007, 9_100_019, 9_100_033, 9_100_061, 9_100_067, 9_100_073, 9_100_093, 9_100_103,
            ],
            [
                9_200_003, 9_200_017, 9_200_023, 9_200_059, 9_200_063, 9_200_089, 9_200_101, 9_200_111,
                9_300_007, 9_300_013, 9_300_029, 9_300_031, 9_300_043, 9_300_049, 9_300_061, 9_300_071,
            ],
            [
                9_400_001, 9_400_013, 9_400_031, 9_400_037, 9_400_043, 9_400_061, 9_400_069, 9_400_079,
                9_500_003, 9_500_009, 9_500_021, 9_500_027, 9_500_033, 9_500_051, 9_500_057, 9_500_069,
            ],
            [
                9_600_017, 9_600_029, 9_600_031, 9_600_043, 9_600_053, 9_600_059, 9_600_071, 9_600_077,
                9_700_003, 9_700_009, 9_700_019, 9_700_033, 9_700_039, 9_700_051, 9_700_067, 9_700_081,
            ],
        ];
        let cfg = Hy4FlashConfig::from_hf(&hy4_config_with_primes(&large_primes))?;
        let total_rows: u64 = cfg.engram_layers.iter().map(|&l| cfg.engram_rows(l).unwrap()).sum();
        let total_bytes = total_rows * ENGRAM_HY4_FLASH_FP8_ROW_BYTES as u64;

        for world in 1usize..=8 {
            let map = build_hy4_flash_column_map(&cfg, world)?;
            assert_eq!(map.num_layers(), 4, "world={world}");
            assert_eq!(map.num_ranks(), world);
            assert_eq!(map.row_bytes(), ENGRAM_HY4_FLASH_FP8_ROW_BYTES);
            assert_eq!(map.all_columns().count(), 64, "world={world}");

            for (idx, &layer) in cfg.engram_layers.iter().enumerate() {
                assert_eq!(map.layer_rows(idx), cfg.engram_rows(layer));
            }

            // Verify contiguous packing with unaligned (`100 B × prime`) column starts inside ranks!
            let mut found_unaligned = false;
            let mut max_rank_used = 0u64;
            for rank in 0..world {
                let mut rank_cols: Vec<_> = map.all_columns().filter(|c| c.rank == rank).collect();
                rank_cols.sort_by_key(|c| c.remote_base_offset);
                let mut cursor = 0u64;
                for col in &rank_cols {
                    assert_eq!(
                        col.remote_base_offset, cursor,
                        "world={world} rank={rank} columns must pack contiguously without 4 KiB gaps"
                    );
                    if cursor % 4096 != 0 {
                        found_unaligned = true;
                    }
                    assert_eq!(col.byte_len, col.row_count * ENGRAM_HY4_FLASH_FP8_ROW_BYTES as u64);
                    cursor += col.byte_len;
                }
                assert_eq!(map.rank_used_bytes(rank), Some(cursor));
                max_rank_used = max_rank_used.max(cursor);
            }
            assert!(
                found_unaligned,
                "world={world} must exercise unaligned 100 B × prime column starts"
            );

            // Actual per_rank_arena_bytes() MUST equal max_rank_used rounded up to 2 MiB THP
            // (strictly >= naive total_bytes / world, and strictly > when 64 % world != 0 like 3, 5, 6, 7).
            let arena = map.per_rank_arena_bytes() as u64;
            assert_eq!(arena % REMOTE_ARENA_THP_BYTES as u64, 0);
            assert_eq!(arena, max_rank_used.next_multiple_of(REMOTE_ARENA_THP_BYTES as u64));
            if 64 % world != 0 {
                assert!(
                    arena > total_bytes / world as u64,
                    "world={world}: heaviest-rank arena ({arena}) must exceed naive total/world ({})",
                    total_bytes / world as u64
                );
            }
        }
        Ok(())
    }

    #[test]
    fn hy4_flash_multi_part_push_and_local_mount_reads_are_byte_exact_with_unaligned_columns() -> Result<()> {
        for (world, parts_per_layer) in [(1usize, 3usize), (2, 4), (3, 5), (6, 4)] {
            let dir = tempfile::tempdir()?;
            let (_cfg, layer_tables) =
                write_hy4_fp8_engram_snapshot(dir.path(), &LAYER_PRIMES, parts_per_layer)?;
            let (map, sources) = prepare_hy4_flash_engram_from_snapshot(dir.path(), world)?;
            assert_eq!(sources.len(), 4);
            assert_eq!(map.num_layers(), 4);
            assert_eq!(map.all_columns().count(), 64);

            // Verify every layer spans multiple parts and has columns starting mid-part and unaligned.
            let mut saw_unaligned_remote = false;
            let mut saw_cross_part_col = false;
            for (layer_idx, source) in sources.iter().enumerate() {
                assert!(source.is_single_plane());
                assert_eq!(source.row_bytes(), ENGRAM_HY4_FLASH_FP8_ROW_BYTES);
                assert_eq!(source.shard_paths().len(), parts_per_layer);
                let EngramLayerSource::SinglePlane { parts, .. } = source else {
                    unreachable!();
                };
                let first_part_rows = parts[0].rows;
                for col in map.all_columns().filter(|c| c.layer == layer_idx) {
                    if col.remote_base_offset % 4096 != 0 {
                        saw_unaligned_remote = true;
                    }
                    if col.row_start < first_part_rows && col.row_start + col.row_count > first_part_rows {
                        saw_cross_part_col = true;
                    }
                }
            }
            assert!(saw_unaligned_remote, "world={world} must have unaligned remote column offset");
            assert!(saw_cross_part_col, "world={world} must have columns crossing multi-part boundaries");

            // 1. SparkNest host-arena push plan validates contiguously across all 4 layers × multi-parts.
            let push = build_engram_host_push_plan(dir.path(), &map, &sources)?;
            assert!(push.interleaved);
            assert_eq!(push.row_bytes, ENGRAM_HY4_FLASH_FP8_ROW_BYTES);
            assert_eq!(push.per_rank_arena_bytes, map.per_rank_arena_bytes() as u64);
            let total_expected_bytes: u64 = layer_tables.iter().map(|t| t.len() as u64).sum();
            assert_eq!(push.total_bytes(), total_expected_bytes);

            // 2. Spark-local parallel mount load reproduces every row across all 4 layers byte-for-byte!
            for rank in 0..world {
                let mut arena = vec![0xA5u8; map.per_rank_arena_bytes()];
                let summary = load_rank_engram_from_local_mount(&mut arena, &map, &sources, rank, 2)?;
                assert_eq!(summary.bytes, map.rank_used_bytes(rank).unwrap());
                for col in map.all_columns().filter(|c| c.rank == rank) {
                    let layer_data = &layer_tables[col.layer];
                    for local_row in 0..col.row_count {
                        let global_row = (col.row_start + local_row) as usize;
                        let dst_off =
                            col.remote_base_offset as usize + local_row as usize * ENGRAM_HY4_FLASH_FP8_ROW_BYTES;
                        let src_off = global_row * ENGRAM_HY4_FLASH_FP8_ROW_BYTES;
                        assert_eq!(
                            &arena[dst_off..dst_off + ENGRAM_HY4_FLASH_FP8_ROW_BYTES],
                            &layer_data[src_off..src_off + ENGRAM_HY4_FLASH_FP8_ROW_BYTES],
                            "world={world} rank={rank} layer={} col={} row={global_row}",
                            col.layer,
                            col.column
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn hy4_flash_engram_sources_fail_closed_on_missing_or_corrupt_shard_io() -> Result<()> {
        // 1. Missing shard file propagates I/O error fail-closed (never silently ignored).
        let dir = tempfile::tempdir()?;
        write_hy4_fp8_engram_snapshot(dir.path(), &LAYER_PRIMES, 2)?;
        std::fs::remove_file(dir.path().join("engram-fp8-layer-21-part-00001.safetensors"))?;
        let err = prepare_hy4_flash_engram_from_snapshot(dir.path(), 2)
            .expect_err("missing shard file must propagate I/O error");
        assert!(
            format!("{err:#}").contains("engram-fp8-layer-21-part-00001.safetensors"),
            "{err:#}"
        );

        // 2. Truncated shard file fails closed.
        let dir_trunc = tempfile::tempdir()?;
        write_hy4_fp8_engram_snapshot(dir_trunc.path(), &LAYER_PRIMES, 2)?;
        let part_path = dir_trunc.path().join("engram-fp8-layer-11-part-00000.safetensors");
        let len = std::fs::metadata(&part_path)?.len();
        File::options().write(true).open(&part_path)?.set_len(len - 10)?;
        let err_trunc = prepare_hy4_flash_engram_from_snapshot(dir_trunc.path(), 2)
            .expect_err("truncated shard file must fail closed");
        assert!(format!("{err_trunc:#}").contains("truncated"), "{err_trunc:#}");

        // 3. Wrong row width in shard header (e.g. 128 B instead of 100 B) fails closed.
        let dir_bad_width = tempfile::tempdir()?;
        write_hy4_fp8_engram_snapshot(dir_bad_width.path(), &LAYER_PRIMES, 1)?;
        let bad_part = dir_bad_width.path().join("engram-fp8-layer-01-part-00000.safetensors");
        let l1_rows: u64 = LAYER_PRIMES[0].iter().sum();
        let bad_payload = vec![0u8; l1_rows as usize * 128];
        let bad_header = json!({
            "__metadata__": {
                "engram_layout": ENGRAM_FP8_LAYOUT,
                "row_start": "0",
            },
            "model.layers.1.engram_layer.multi_head_embedding.embedding.strided_00000": {
                "dtype": "U8",
                "shape": [l1_rows, 128],
                "data_offsets": [0, bad_payload.len()],
            }
        });
        let hbytes = serde_json::to_vec(&bad_header)?;
        let mut f = File::create(&bad_part)?;
        f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
        f.write_all(&hbytes)?;
        f.write_all(&bad_payload)?;
        f.flush()?;
        let err_width = prepare_hy4_flash_engram_from_snapshot(dir_bad_width.path(), 2)
            .expect_err("wrong shard row width must fail closed");
        assert!(format!("{err_width:#}").contains("shape mismatch"), "{err_width:#}");
        Ok(())
    }
}
