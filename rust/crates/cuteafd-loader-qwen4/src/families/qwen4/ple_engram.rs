//! Qwen4 (`qwen4` Flash Next & `qwen4_moe` 35B MoE) PLE Remote Engram source and 16-column
//! [`EngramColumnMap`] builder (Item #954 PR 2).
//!
//! Qwen PLE stores one single-plane contiguous embedding table across up to 128 safetensors shards
//! (`model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{0..N}.weight`):
//! - `qwen4_moe` 35B MoE: `128 B/row` (`F8E4M3`, `ple_dim = 2048`, 16 heads × 128).
//! - `qwen4` Flash Next: `160 B/row` (`F8E4M3`) or `320 B/row` (`BF16`, `ple_dim = 2560`, 16 heads × 160).
//!
//! Logical rows are partitioned into 16 columns by `NgramHasher::sizes` with verified cumulative
//! `NgramHasher::offsets`. Qwen pads the stored table to a multiple of 512 rows (`<= 511`
//! unreachable tail rows); those tail rows are validated explicitly against the checkpoint shard
//! headers (`stored_rows - logical_rows <= 511`) and folded into column 15 so
//! `EngramColumnMap::layer_rows(0) == stored_rows == mapped.rows()`.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use cuteafd_core::remote_arena::{
    ENGRAM_QWEN4_BF16_ROW_BYTES, ENGRAM_QWEN4_FP8_ROW_BYTES, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
    EngramColumnMap,
};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_io::TablePart;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::push_load::builder::EngramLayerSource;

use super::config::{Qwen4Architecture, Qwen4Config};
use super::ngram::NgramHasher;

/// Number of Qwen PLE n-gram head columns (`(ngram_size - 1) * heads_per_ngram = 2 * 8 = 16`).
pub const QWEN4_PLE_HEADS: usize = 16;

/// Maximum unreachable tail-padding rows Qwen appends to align the PLE table to 512 rows.
pub const QWEN4_PLE_MAX_TAIL_PAD_ROWS: u64 = 511;

/// Detail text for structured `[UNQUALIFIED_WORK]` warnings when `ENGRAM_PLACEMENT=auto` promotes
/// a Qwen PLE topology onto Spark RemoteArena before live hardware qualification.
pub const UNVERIFIED_QWEN_AUTO_ENGRAM_DETAIL: &str =
    "auto-promoted ENGRAM_PLACEMENT=spark on a feasible but unverified cell; harvest for live verification";

/// Validated Qwen PLE Remote Engram layout, 16-column map, and single-plane checkpoint source.
#[derive(Debug, Clone)]
pub struct Qwen4PleEngramLayout {
    pub cfg: Qwen4Config,
    pub layer: usize,
    pub row_bytes: usize,
    pub fp8: bool,
    pub logical_rows: u64,
    pub stored_rows: u64,
    pub tail_pad_rows: u64,
    pub column_map: EngramColumnMap,
    pub source: EngramLayerSource,
}

/// Validates that `(architecture, dtype, row_bytes)` matches one of the locked Qwen PLE Remote
/// Engram contracts:
/// - `qwen4_moe`: `128 B` (`F8E4M3` only).
/// - `qwen4`: `160 B` (`F8E4M3`) or `320 B` (`BF16`).
pub fn validate_qwen4_ple_row_width(
    architecture: Qwen4Architecture,
    dtype: &DType,
    row_bytes: usize,
) -> Result<bool> {
    match (architecture, dtype, row_bytes) {
        (Qwen4Architecture::Moe, DType::F8E4M3, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES) => Ok(true),
        (Qwen4Architecture::FlashNext, DType::F8E4M3, ENGRAM_QWEN4_FP8_ROW_BYTES) => Ok(true),
        (Qwen4Architecture::FlashNext, DType::Bf16, ENGRAM_QWEN4_BF16_ROW_BYTES) => Ok(false),
        _ => anyhow::bail!(
            "unsupported Qwen PLE Remote Engram layout: architecture {:?}, dtype {:?}, row_bytes {} \
             (expected qwen4_moe F8E4M3 {} B, or qwen4 F8E4M3 {} B / BF16 {} B)",
            architecture,
            dtype,
            row_bytes,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
            ENGRAM_QWEN4_FP8_ROW_BYTES,
            ENGRAM_QWEN4_BF16_ROW_BYTES,
        ),
    }
}

/// Builds the 16-column [`EngramColumnMap`] for one Qwen PLE table from `hasher`, explicitly
/// validating logical prefix offsets AND the stored tail pad (`<= 511` unreachable rows folded
/// into column 15). Returns `(column_map, logical_rows, tail_pad_rows)`.
pub fn build_qwen4_ple_column_map(
    cfg: &Qwen4Config,
    hasher: &NgramHasher,
    stored_rows: u64,
    row_bytes: usize,
    world: usize,
) -> Result<(EngramColumnMap, u64, u64)> {
    ensure!(
        cfg.ple_layers.len() == 1,
        "Qwen PLE Remote Engram requires exactly 1 PLE layer, found {}",
        cfg.ple_layers.len()
    );
    ensure!(
        cfg.ple_rows() == QWEN4_PLE_HEADS,
        "Qwen PLE Remote Engram requires {QWEN4_PLE_HEADS} head columns, config declares {}",
        cfg.ple_rows()
    );
    ensure!(
        hasher.sizes.len() == QWEN4_PLE_HEADS && hasher.offsets.len() == QWEN4_PLE_HEADS,
        "Qwen PLE hasher requires {QWEN4_PLE_HEADS} sizes and offsets, found ({}, {})",
        hasher.sizes.len(),
        hasher.offsets.len()
    );
    match cfg.architecture {
        Qwen4Architecture::Moe => ensure!(
            row_bytes == ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
            "qwen4_moe PLE Remote Engram requires {} B/row, got {row_bytes} B",
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES
        ),
        Qwen4Architecture::FlashNext => ensure!(
            matches!(row_bytes, ENGRAM_QWEN4_FP8_ROW_BYTES | ENGRAM_QWEN4_BF16_ROW_BYTES),
            "qwen4 PLE Remote Engram requires {} B (FP8) or {} B (BF16) rows, got {row_bytes} B",
            ENGRAM_QWEN4_FP8_ROW_BYTES,
            ENGRAM_QWEN4_BF16_ROW_BYTES
        ),
    }

    let mut logical_rows = 0u64;
    let mut col_rows = Vec::with_capacity(QWEN4_PLE_HEADS);
    for (head, (&size, &offset)) in hasher.sizes.iter().zip(&hasher.offsets).enumerate() {
        ensure!(
            size > 0,
            "Qwen PLE head {head} has non-positive row count {size}"
        );
        let expected_offset = i64::try_from(logical_rows).context("Qwen PLE offset overflow")?;
        ensure!(
            offset == expected_offset,
            "Qwen PLE head {head} offset {offset} disagrees with logical prefix sum {expected_offset}"
        );
        let size_u64 = u64::try_from(size).context("Qwen PLE head size conversion")?;
        logical_rows = logical_rows
            .checked_add(size_u64)
            .context("Qwen PLE logical row count overflow")?;
        col_rows.push(size_u64);
    }

    ensure!(
        stored_rows >= logical_rows,
        "Qwen PLE stored table has {stored_rows} rows, fewer than logical hash range {logical_rows}"
    );
    let tail_pad = stored_rows - logical_rows;
    ensure!(
        tail_pad <= QWEN4_PLE_MAX_TAIL_PAD_ROWS,
        "Qwen PLE stored tail padding is {tail_pad} rows (stored {stored_rows}, logical {logical_rows}), \
         exceeding the 512-row alignment bound ({QWEN4_PLE_MAX_TAIL_PAD_ROWS} max)"
    );
    if tail_pad > 0 {
        let last = col_rows
            .last_mut()
            .expect("validated non-empty 16-column Qwen PLE map");
        *last = last
            .checked_add(tail_pad)
            .context("Qwen PLE column 15 tail-pad overflow")?;
    }

    let layers: [&[u64]; 1] = [&col_rows];
    let column_map = EngramColumnMap::from_layer_columns(&layers, row_bytes, world)?;
    ensure!(
        column_map.layer_rows(0) == Some(stored_rows),
        "Qwen PLE EngramColumnMap layer_rows {:?} differs from stored_rows {stored_rows}",
        column_map.layer_rows(0)
    );
    Ok((column_map, logical_rows, tail_pad))
}

/// Extracts and validates the contiguous single-plane PLE shard source from `checkpoint`.
/// Returns `(layer, row_bytes, fp8, stored_rows, source)`.
pub fn qwen4_ple_source_from_checkpoint(
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
) -> Result<(usize, usize, bool, u64, EngramLayerSource)> {
    ensure!(
        cfg.ple_layers.len() == 1,
        "Qwen PLE Remote Engram requires exactly 1 PLE layer, found {}",
        cfg.ple_layers.len()
    );
    let layer = cfg.ple_layers[0];
    ensure!(
        layer < cfg.layers,
        "Qwen PLE layer {layer} out of range for {} layers",
        cfg.layers
    );
    ensure!(
        cfg.ple_rows() == QWEN4_PLE_HEADS,
        "Qwen PLE Remote Engram requires {QWEN4_PLE_HEADS} head columns, config declares {}",
        cfg.ple_rows()
    );

    let shard_prefix = format!(
        "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_"
    );
    let mut shards = Vec::new();
    for shard in 0usize.. {
        let name = format!("{shard_prefix}{shard}.weight");
        match checkpoint
            .tensors
            .binary_search_by(|tensor| tensor.meta.name.cmp(&name))
        {
            Ok(idx) => shards.push(&checkpoint.tensors[idx]),
            Err(_) => break,
        }
    }
    ensure!(
        !shards.is_empty(),
        "missing Qwen PLE shard headers under {shard_prefix}*.weight"
    );
    let total_matching = checkpoint
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.meta.name.starts_with(&shard_prefix) && tensor.meta.name.ends_with(".weight")
        })
        .count();
    ensure!(
        total_matching == shards.len(),
        "Qwen PLE shard indices are non-contiguous: found {total_matching} shard tensors but only {} contiguous from shard_0",
        shards.len()
    );

    let dtype = shards[0].meta.dtype.clone();
    let elem_bytes = match dtype {
        DType::F8E4M3 => 1usize,
        DType::Bf16 => 2usize,
        other => anyhow::bail!("Qwen PLE shard dtype {other:?} is neither F8E4M3 nor BF16"),
    };
    ensure!(
        shards[0].meta.shape.len() == 2,
        "Qwen PLE shard_0 must be 2-D, got {:?}",
        shards[0].meta.shape
    );
    let width = shards[0].meta.shape[1];
    ensure!(
        width > 0 && width.checked_mul(cfg.ple_rows()) == Some(cfg.ple_dim),
        "Qwen PLE shard width {width} × {} heads does not match ple_dim {}",
        cfg.ple_rows(),
        cfg.ple_dim
    );
    let row_bytes = width
        .checked_mul(elem_bytes)
        .context("Qwen PLE row_bytes overflow")?;
    let fp8 = validate_qwen4_ple_row_width(cfg.architecture, &dtype, row_bytes)?;

    let mut stored_rows = 0u64;
    let mut parts = Vec::with_capacity(shards.len());
    for (idx, tensor) in shards.iter().enumerate() {
        ensure!(
            tensor.meta.dtype == dtype,
            "Qwen PLE shard_{idx} dtype {:?} disagrees with shard_0 dtype {:?}",
            tensor.meta.dtype,
            dtype
        );
        ensure!(
            tensor.meta.shape.len() == 2 && tensor.meta.shape[1] == width && tensor.meta.shape[0] > 0,
            "Qwen PLE shard_{idx} shape {:?} disagrees with [rows > 0, {width}]",
            tensor.meta.shape
        );
        let part_rows = u64::try_from(tensor.meta.shape[0]).context("Qwen PLE shard rows overflow")?;
        let expected_bytes = part_rows
            .checked_mul(u64::try_from(row_bytes)?)
            .context("Qwen PLE shard byte length overflow")?;
        ensure!(
            tensor.meta.byte_length == expected_bytes,
            "Qwen PLE shard_{idx} byte_length {} differs from rows ({part_rows}) * row_bytes ({row_bytes}) = {expected_bytes}",
            tensor.meta.byte_length
        );
        stored_rows = stored_rows
            .checked_add(part_rows)
            .context("Qwen PLE total stored rows overflow")?;
        parts.push(TablePart {
            path: checkpoint.snapshot.join(&tensor.shard),
            offset: tensor.meta.byte_offset,
            rows: part_rows,
        });
    }

    let source = EngramLayerSource::SinglePlane { row_bytes, parts };
    Ok((layer, row_bytes, fp8, stored_rows, source))
}

/// Strict runtime and Spark-worker entry point: validates checkpoint config, reads the published
/// `NgramHasher` I64 buffers directly from disk (never accepting zero-filled stubs), validates
/// shard headers and tail padding (`<= 511`), and builds `(EngramColumnMap, EngramLayerSource)`.
pub fn prepare_qwen4_ple_engram(
    checkpoint: &Checkpoint,
    world: usize,
) -> Result<Qwen4PleEngramLayout> {
    let cfg = Qwen4Config::from_config(&checkpoint.config)?;
    let (layer, row_bytes, fp8, stored_rows, source) =
        qwen4_ple_source_from_checkpoint(checkpoint, &cfg)?;
    let hasher = NgramHasher::from_checkpoint(checkpoint, &cfg, layer)?;
    let (column_map, logical_rows, tail_pad_rows) =
        build_qwen4_ple_column_map(&cfg, &hasher, stored_rows, row_bytes, world)?;
    Ok(Qwen4PleEngramLayout {
        cfg,
        layer,
        row_bytes,
        fp8,
        logical_rows,
        stored_rows,
        tail_pad_rows,
        column_map,
        source,
    })
}

/// Strict Spark-worker snapshot entry point used by `prepare_remote_engram_sources`: opens only
/// the PLE tensor headers from `snapshot` and builds `(EngramColumnMap, vec![EngramLayerSource])`.
pub fn prepare_qwen4_ple_engram_from_snapshot(
    snapshot: &Path,
    world: usize,
) -> Result<(EngramColumnMap, Vec<EngramLayerSource>)> {
    let checkpoint = Checkpoint::open_for_role(snapshot, "qwen4-ple-engram", |name| {
        name.contains(".ple.ple_embedding.")
    })?;
    let layout = prepare_qwen4_ple_engram(&checkpoint, world)?;
    Ok((layout.column_map, vec![layout.source]))
}

/// Header-only offline planner entry point (`cuteafd plan`): validates the `I64` PLE hash buffer
/// headers and shard headers strictly. When all three hash buffers on disk are sparse zero holes
/// (header-only synthetic plan fixtures created via `set_len`), derives the deterministic
/// `NgramHasher::from_config` so offline plans match real checkpoints without writing 20+ GiB
/// payloads; whenever ANY byte in those buffers is non-zero, runs strict
/// [`NgramHasher::from_checkpoint`] so corrupt non-zero data always fails closed.
pub fn qwen4_ple_column_map_for_plan(
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
    world: usize,
) -> Result<Qwen4PleEngramLayout> {
    let (layer, row_bytes, fp8, stored_rows, source) =
        qwen4_ple_source_from_checkpoint(checkpoint, cfg)?;
    let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.");
    let mut all_zero = true;
    for (suffix, count) in [
        ("layer_multipliers", cfg.ngram_size),
        ("ngram_heads_vocab_sizes", cfg.ple_rows()),
        ("ngram_heads_offsets", cfg.ple_rows()),
    ] {
        let name = format!("{prefix}{suffix}");
        let idx = checkpoint
            .tensors
            .binary_search_by(|tensor| tensor.meta.name.cmp(&name))
            .map_err(|_| anyhow::anyhow!("missing PLE buffer {name}"))?;
        let tensor = &checkpoint.tensors[idx];
        let bytes = count.checked_mul(8).context("PLE hash buffer size overflow")?;
        ensure!(
            tensor.meta.dtype == DType::I64
                && tensor.meta.shape == [count]
                && tensor.meta.byte_length == bytes as u64,
            "{name} requires I64 [{count}]"
        );
        let mut raw = vec![0u8; bytes];
        let path = checkpoint.snapshot.join(&tensor.shard);
        let file = File::open(&path)
            .with_context(|| format!("opening PLE hash buffer shard {} for {name}", path.display()))?;
        file.read_exact_at(&mut raw, tensor.meta.byte_offset)
            .with_context(|| {
                format!(
                    "reading {bytes} bytes of PLE hash buffer {name} from {} at offset {}",
                    path.display(),
                    tensor.meta.byte_offset
                )
            })?;
        if raw.iter().any(|&b| b != 0) {
            all_zero = false;
        }
    }
    let hasher = if all_zero {
        let text = checkpoint
            .config
            .get("text_config")
            .unwrap_or(&checkpoint.config);
        let default_base = match cfg.architecture {
            Qwen4Architecture::Moe => 10_000_000u64,
            Qwen4Architecture::FlashNext => 20_000_000u64,
        };
        let base = text
            .get("ngram_vocab_size_base")
            .map(|v| v.as_u64().context("invalid PLE vocabulary base"))
            .transpose()?
            .unwrap_or(default_base);
        let seed = text
            .get("seed")
            .map(|v| v.as_u64().context("invalid PLE seed"))
            .transpose()?
            .unwrap_or(1234);
        ensure!(base > 0, "invalid PLE vocabulary base 0");
        NgramHasher::from_config(
            cfg.vocab_size,
            base,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            0,
            seed,
            cfg.eos,
        )
    } else {
        NgramHasher::from_checkpoint(checkpoint, cfg, layer)?
    };
    let (column_map, logical_rows, tail_pad_rows) =
        build_qwen4_ple_column_map(cfg, &hasher, stored_rows, row_bytes, world)?;
    Ok(Qwen4PleEngramLayout {
        cfg: cfg.clone(),
        layer,
        row_bytes,
        fp8,
        logical_rows,
        stored_rows,
        tail_pad_rows,
        column_map,
        source,
    })
}

/// Builds the structured `[UNQUALIFIED_WORK]` warning payload when `ENGRAM_PLACEMENT=auto`
/// promotes a feasible Qwen PLE topology onto Spark RemoteArena.
pub fn engram_unqualified_warning(
    family: &'static str,
    rtx_gpus: usize,
    spark_ranks: usize,
    row_bytes: usize,
    table_only: bool,
) -> UnqualifiedWorkWarning {
    let format = match row_bytes {
        ENGRAM_QWEN4_MOE_FP8_ROW_BYTES => "ple-fp8-128b",
        ENGRAM_QWEN4_FP8_ROW_BYTES => "ple-fp8-160b",
        ENGRAM_QWEN4_BF16_ROW_BYTES => "ple-bf16-320b",
        _ => "ple",
    };
    let role = if table_only { "-table-only" } else { "" };
    let cell = format!("{rtx_gpus}xRTX+{spark_ranks}xSpark/{format}{role}");
    UnqualifiedWorkWarning::new(
        "engram_placement",
        family,
        cell,
        UNVERIFIED_QWEN_AUTO_ENGRAM_DETAIL,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
    use cuteafd_loader_placement::push_load::builder::{
        build_engram_host_push_plan, load_rank_engram_from_local_mount,
    };
    use serde_json::{Value, json};
    use std::io::Write;
    use std::path::PathBuf;

    fn i64_bytes(values: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 8);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            header.insert(
                name.to_owned(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header))?;
        let mut file = File::create(path)?;
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        file.write_all(&header_bytes)?;
        for &(_, _, _, data) in tensors {
            file.write_all(data)?;
        }
        file.flush()?;
        Ok(())
    }

    fn qwen_config_json(arch: Qwen4Architecture, vocab_base: u64) -> Value {
        let (model_type, text_type, arch_name, layers, hidden, ple_dim) = match arch {
            Qwen4Architecture::Moe => (
                "qwen4_moe",
                "qwen4_moe_text",
                "Qwen4MoeForConditionalGeneration",
                40,
                2048,
                2048,
            ),
            Qwen4Architecture::FlashNext => (
                "qwen4_exp",
                "qwen4_exp_text",
                "Qwen4ExpForConditionalGeneration",
                48,
                2560,
                2560,
            ),
        };
        let layer_types: Vec<&str> = (0..layers)
            .map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        json!({
            "model_type": model_type,
            "architectures": [arch_name],
            "text_config": {
                "model_type": text_type,
                "vocab_size": 248320,
                "hidden_size": hidden,
                "num_hidden_layers": layers,
                "layer_types": layer_types,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "rms_norm_eps": 1e-6,
                "hc_count": 4,
                "hc_lowrank": 256,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ple_embed_dim": ple_dim,
                "ple_conv_kernel_size": 4,
                "ngram_vocab_size_base": vocab_base,
                "seed": 1234,
                "eos_token_id": 248044,
                "output_gate_type": "sigmoid",
                "mtp_num_hidden_layers": 1
            }
        })
    }

    /// Writes a multi-shard Qwen PLE snapshot with real payload bytes where every row `r` carries
    /// a deterministic fingerprint `(r, byte_idx)` so cross-shard reads verify byte-for-byte.
    fn write_real_ple_snapshot(
        dir: &Path,
        arch: Qwen4Architecture,
        dtype: &str,
        width: usize,
        vocab_base: u64,
        tail_pad: usize,
        num_shards: usize,
        corrupt_offsets: Option<Vec<i64>>,
    ) -> Result<(PathBuf, NgramHasher, usize, Vec<u8>)> {
        let cfg_json = qwen_config_json(arch, vocab_base);
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;
        let hasher = NgramHasher::from_config(248_320, vocab_base, 3, 8, 0, 1234, 248_044);
        let logical_rows = usize::try_from(hasher.rows())?;
        let stored_rows = logical_rows + tail_pad;
        let elem_bytes = if dtype == "F8_E4M3" { 1 } else { 2 };
        let row_bytes = width * elem_bytes;

        let mut full_table = vec![0u8; stored_rows * row_bytes];
        for row in 0..stored_rows {
            let base = row * row_bytes;
            let row_tag = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for b in 0..row_bytes {
                full_table[base + b] = ((row_tag >> ((b % 8) * 8)) as u8) ^ (b as u8);
            }
        }

        let prefix = "model.language_model.layers.1.ple.ple_embedding.";
        let mult_bytes = i64_bytes(&hasher.multipliers);
        let size_bytes = i64_bytes(&hasher.sizes);
        let offsets = corrupt_offsets.unwrap_or_else(|| hasher.offsets.clone());
        let off_bytes = i64_bytes(&offsets);

        let mut weight_map = serde_json::Map::new();
        let meta_file = "ple-meta.safetensors";
        write_safetensors_file(
            &dir.join(meta_file),
            &[
                (&format!("{prefix}layer_multipliers"), "I64", &[3], &mult_bytes),
                (&format!("{prefix}ngram_heads_vocab_sizes"), "I64", &[16], &size_bytes),
                (&format!("{prefix}ngram_heads_offsets"), "I64", &[16], &off_bytes),
            ],
        )?;
        for suffix in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"] {
            weight_map.insert(format!("{prefix}{suffix}"), json!(meta_file));
        }

        // Partition stored_rows across `num_shards` shards (e.g. 128 shards) so individual head
        // columns span multiple shards and begin at unaligned mid-shard row offsets!
        let base_rows = stored_rows / num_shards;
        let rem = stored_rows % num_shards;
        let mut cursor = 0usize;
        for shard in 0..num_shards {
            let take = base_rows + usize::from(shard < rem);
            assert!(take > 0, "num_shards ({num_shards}) exceeds stored_rows ({stored_rows})");
            let file_name = format!("ple-shard-{shard:03}.safetensors");
            let tensor_name = format!("{prefix}ngram_embedding.shard_{shard}.weight");
            let slice = &full_table[cursor * row_bytes..(cursor + take) * row_bytes];
            write_safetensors_file(
                &dir.join(&file_name),
                &[(&tensor_name, dtype, &[take, width], slice)],
            )?;
            weight_map.insert(tensor_name, json!(file_name));
            cursor += take;
        }
        assert_eq!(cursor, stored_rows);

        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&json!({
                "metadata": { "total_size": full_table.len() },
                "weight_map": weight_map,
            }))?,
        )?;
        Ok((dir.to_path_buf(), hasher, row_bytes, full_table))
    }

    #[test]
    fn qwen_ple_16_column_map_validates_offsets_tail_pad_and_rejects_bad_padding_or_width() -> Result<()> {
        let cfg_moe = Qwen4Config::from_config(&qwen_config_json(Qwen4Architecture::Moe, 10_000_000))?;
        let hasher_moe = NgramHasher::from_config(248_320, 10_000_000, 3, 8, 0, 1234, 248_044);
        let logical = u64::try_from(hasher_moe.rows())?;
        assert_eq!(logical, 160_003_086);
        let padded_512 = logical.next_multiple_of(512);
        let tail = padded_512 - logical;
        assert!(tail > 0 && tail <= QWEN4_PLE_MAX_TAIL_PAD_ROWS);

        // Exact 512-padded Qwen4 MoE table folds tail pad into column 15 so layer_rows(0) == stored_rows.
        let (map, log_rows, pad_rows) =
            build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, padded_512, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, 6)?;
        assert_eq!(log_rows, logical);
        assert_eq!(pad_rows, tail);
        assert_eq!(map.layer_rows(0), Some(padded_512));
        assert_eq!(map.num_layers(), 1);
        assert_eq!(map.num_ranks(), 6);
        assert_eq!(map.all_columns().count(), 16);
        let col15 = map.all_columns().find(|c| c.column == 15).unwrap();
        assert_eq!(col15.row_count, hasher_moe.sizes[15] as u64 + tail);
        assert_eq!(col15.row_start, hasher_moe.offsets[15] as u64);

        // 6 ranks hold 16 columns -> LPT distributes 3, 3, 3, 3, 2, 2 columns per rank!
        // Size MUST come from actual per_rank_arena_bytes() (3 heads/rank rounded to 2 MiB THP),
        // strictly larger than naive `total_bytes / 6`!
        let mut counts_per_rank = vec![0usize; 6];
        for col in map.all_columns() {
            counts_per_rank[col.rank] += 1;
        }
        let mut sorted_counts = counts_per_rank.clone();
        sorted_counts.sort_unstable();
        assert_eq!(sorted_counts, vec![2, 2, 3, 3, 3, 3]);
        let total_bytes = padded_512 * ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64;
        let naive_per_rank = total_bytes / 6;
        let actual_arena = map.per_rank_arena_bytes() as u64;
        assert_eq!(actual_arena % REMOTE_ARENA_THP_BYTES as u64, 0);
        let max_rank_used = (0..6).map(|r| map.rank_used_bytes(r).unwrap()).max().unwrap();
        assert_eq!(
            actual_arena,
            max_rank_used.next_multiple_of(REMOTE_ARENA_THP_BYTES as u64)
        );
        assert!(
            actual_arena > naive_per_rank,
            "6-rank actual arena ({actual_arena}) must reflect 3-head max rank, exceeding total/6 ({naive_per_rank})"
        );

        // Tail pad == 511 passes; tail pad == 512 fails closed; stored_rows < logical fails closed.
        build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, logical + 511, 128, 4)?;
        let err_512 = build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, logical + 512, 128, 4)
            .expect_err("tail pad 512 must fail closed");
        assert!(err_512.to_string().contains("512-row alignment bound"), "{err_512:#}");
        let err_short = build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, logical - 1, 128, 4)
            .expect_err("stored_rows < logical_rows must fail closed");
        assert!(err_short.to_string().contains("fewer than logical hash range"), "{err_short:#}");

        // Bad logical prefix offset fails closed.
        let mut bad_hasher = hasher_moe.clone();
        bad_hasher.offsets[7] += 1;
        let err_off = build_qwen4_ple_column_map(&cfg_moe, &bad_hasher, padded_512, 128, 4)
            .expect_err("bad logical offset must fail closed");
        assert!(err_off.to_string().contains("disagrees with logical prefix sum"), "{err_off:#}");

        // Architecture width mismatches fail closed.
        assert!(build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, padded_512, 160, 4).is_err());
        assert!(build_qwen4_ple_column_map(&cfg_moe, &hasher_moe, padded_512, 320, 4).is_err());
        assert!(validate_qwen4_ple_row_width(Qwen4Architecture::Moe, &DType::Bf16, 256).is_err());

        let cfg_flash = Qwen4Config::from_config(&qwen_config_json(Qwen4Architecture::FlashNext, 20_000_000))?;
        let hasher_flash = NgramHasher::from_config(248_320, 20_000_000, 3, 8, 0, 1234, 248_044);
        let flash_logical = u64::try_from(hasher_flash.rows())?;
        let flash_padded = flash_logical.next_multiple_of(512);
        build_qwen4_ple_column_map(&cfg_flash, &hasher_flash, flash_padded, ENGRAM_QWEN4_FP8_ROW_BYTES, 4)?;
        build_qwen4_ple_column_map(&cfg_flash, &hasher_flash, flash_padded, ENGRAM_QWEN4_BF16_ROW_BYTES, 4)?;
        assert!(build_qwen4_ple_column_map(&cfg_flash, &hasher_flash, flash_padded, 128, 4).is_err());
        Ok(())
    }

    #[test]
    fn qwen_ple_128_shard_cross_shard_push_and_local_mount_reads_are_byte_exact() -> Result<()> {
        // Test all three Qwen PLE formats (128 B MoE FP8, 160 B FlashNext FP8, 320 B FlashNext BF16)
        // across 128 shards with unaligned head boundaries and tail padding, verifying BOTH
        // `build_engram_host_push_plan` AND `load_engram_rank_from_local_mount` byte-for-byte!
        for (arch, dtype, width, expected_row_bytes, tail_pad, world) in [
            (Qwen4Architecture::Moe, "F8_E4M3", 128, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, 17, 6),
            (Qwen4Architecture::FlashNext, "F8_E4M3", 160, ENGRAM_QWEN4_FP8_ROW_BYTES, 31, 4),
            (Qwen4Architecture::FlashNext, "BF16", 160, ENGRAM_QWEN4_BF16_ROW_BYTES, 19, 3),
        ] {
            let dir = tempfile::tempdir()?;
            // vocab_base = 100 yields 16 small primes (~101..179, total ~2,200 rows) split across
            // 128 shards (~17 rows/shard), so EVERY column spans ~6-10 shards and starts mid-shard!
            let (snap, hasher, row_bytes, full_table) = write_real_ple_snapshot(
                dir.path(),
                arch,
                dtype,
                width,
                100,
                tail_pad,
                128,
                None,
            )?;
            assert_eq!(row_bytes, expected_row_bytes);
            let (map, sources) = prepare_qwen4_ple_engram_from_snapshot(&snap, world)?;
            assert_eq!(sources.len(), 1);
            assert!(sources[0].is_single_plane());
            assert_eq!(sources[0].row_bytes(), expected_row_bytes);
            assert_eq!(sources[0].shard_paths().len(), 128);
            assert_eq!(map.layer_rows(0), Some(hasher.rows() as u64 + tail_pad as u64));

            // Verify at least one head starts at an unaligned mid-shard row and spans multiple shards.
            let EngramLayerSource::SinglePlane { parts, .. } = &sources[0] else {
                unreachable!();
            };
            let first_shard_rows = parts[0].rows;
            let col1 = map.all_columns().find(|c| c.column == 1).unwrap();
            assert_ne!(col1.row_start % first_shard_rows, 0, "column 1 should start unaligned");
            assert!(col1.row_count > first_shard_rows * 2, "column 1 should span multiple shards");

            // 1. SparkNest host-arena push plan validates contiguously across all 128 shards.
            let push = build_engram_host_push_plan(&snap, &map, &sources)?;
            assert!(push.interleaved);
            assert_eq!(push.row_bytes, expected_row_bytes);
            assert_eq!(push.per_rank_arena_bytes, map.per_rank_arena_bytes() as u64);
            assert_eq!(push.total_bytes(), full_table.len() as u64);

            // 2. Spark-local parallel mount read reproduces every assigned row byte-for-byte!
            for rank in 0..world {
                let mut arena = vec![0xAAu8; map.per_rank_arena_bytes()];
                let summary = load_rank_engram_from_local_mount(&mut arena, &map, &sources, rank, 2)?;
                assert_eq!(summary.bytes, map.rank_used_bytes(rank).unwrap());
                for col in map.all_columns().filter(|c| c.rank == rank) {
                    for local_row in 0..col.row_count {
                        let global_row = (col.row_start + local_row) as usize;
                        let dst_off = col.remote_base_offset as usize + local_row as usize * row_bytes;
                        let src_off = global_row * row_bytes;
                        assert_eq!(
                            &arena[dst_off..dst_off + row_bytes],
                            &full_table[src_off..src_off + row_bytes],
                            "arch={arch:?} rank={rank} col={} row={global_row}",
                            col.column
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen_ple_snapshot_rejects_corrupt_offsets_bad_tail_pad_and_wrong_dtype() -> Result<()> {
        // 1. Corrupt non-zero offsets fail closed on BOTH runtime and offline planner paths.
        let dir = tempfile::tempdir()?;
        let hasher = NgramHasher::from_config(248_320, 100, 3, 8, 0, 1234, 248_044);
        let mut bad_offsets = hasher.offsets.clone();
        bad_offsets[3] += 5;
        let (snap, _, _, _) = write_real_ple_snapshot(
            dir.path(),
            Qwen4Architecture::Moe,
            "F8_E4M3",
            128,
            100,
            7,
            8,
            Some(bad_offsets),
        )?;
        assert!(prepare_qwen4_ple_engram_from_snapshot(&snap, 2).is_err());
        let ckpt = Checkpoint::open_for_role(&snap, "test", |n| n.contains(".ple.ple_embedding."))?;
        let cfg = Qwen4Config::from_config(&ckpt.config)?;
        assert!(qwen4_ple_column_map_for_plan(&ckpt, &cfg, 2).is_err());

        // 2. Tail pad > 511 fails closed.
        let dir_pad = tempfile::tempdir()?;
        let (snap_pad, _, _, _) = write_real_ple_snapshot(
            dir_pad.path(),
            Qwen4Architecture::FlashNext,
            "F8_E4M3",
            160,
            100,
            512,
            8,
            None,
        )?;
        assert!(prepare_qwen4_ple_engram_from_snapshot(&snap_pad, 2).is_err());

        // 3. Wrong dtype (BF16 on Qwen4 MoE) fails closed.
        let dir_dtype = tempfile::tempdir()?;
        let (snap_dtype, _, _, _) = write_real_ple_snapshot(
            dir_dtype.path(),
            Qwen4Architecture::Moe,
            "BF16",
            128,
            100,
            7,
            8,
            None,
        )?;
        assert!(prepare_qwen4_ple_engram_from_snapshot(&snap_dtype, 2).is_err());

        // 4. Truncated or missing hash-buffer shard fails closed on offline planner path
        //    (never silently treated as an all-zero synthetic buffer).
        let dir_trunc = tempfile::tempdir()?;
        let (snap_trunc, _, _, _) = write_real_ple_snapshot(
            dir_trunc.path(),
            Qwen4Architecture::Moe,
            "F8_E4M3",
            128,
            100,
            7,
            8,
            None,
        )?;
        let ckpt_trunc =
            Checkpoint::open_for_role(&snap_trunc, "test", |n| n.contains(".ple.ple_embedding."))?;
        let cfg_trunc = Qwen4Config::from_config(&ckpt_trunc.config)?;
        let hash_shard_name = ckpt_trunc
            .tensors
            .iter()
            .find(|t| t.meta.name.ends_with(".ple.ple_embedding.layer_multipliers"))
            .expect("hash buffer tensor")
            .shard
            .clone();
        let hash_shard_path = snap_trunc.join(&hash_shard_name);
        // Truncate shard to 0 bytes -> read_exact_at must fail closed.
        File::create(&hash_shard_path)?.set_len(0)?;
        let err_trunc = qwen4_ple_column_map_for_plan(&ckpt_trunc, &cfg_trunc, 2)
            .expect_err("truncated hash shard must fail closed");
        assert!(
            format!("{err_trunc:#}").contains("reading") && format!("{err_trunc:#}").contains("layer_multipliers"),
            "unexpected error: {err_trunc:#}"
        );
        // Remove shard completely -> File::open must fail closed.
        std::fs::remove_file(&hash_shard_path)?;
        let err_missing = qwen4_ple_column_map_for_plan(&ckpt_trunc, &cfg_trunc, 2)
            .expect_err("missing hash shard must fail closed");
        assert!(
            format!("{err_missing:#}").contains("opening PLE hash buffer shard"),
            "unexpected error: {err_missing:#}"
        );
        Ok(())
    }
}
