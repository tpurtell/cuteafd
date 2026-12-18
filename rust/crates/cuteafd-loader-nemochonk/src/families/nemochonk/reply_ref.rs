//! NemoChonk `ReplyRef` sidecar contract (#31478, #993).
//!
//! `ReplyRef::covers(L)` and `ReplyRef::tensor_names(L)` are keyed strictly by
//! decoder **`block_idx`** (`NemoChonkConfig::moe_blocks()`, `0..cfg.blocks.len()`,
//! excluding MTP — NEVER consolidated `mixer_sublayer` index!).
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_placement::plan::checkpoint::mc::ReplyRef;

use super::config::{BlockSpec, NemoChonkConfig};

/// One validated NemoChonk `reply_ref` entry binding decoder `block_idx` (sidecar key)
/// to its consolidated `mixer_sublayer` (`layers.{mixer_sublayer}.experts.*.w2.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoChonkReplyRefLayer {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub down_input_mean: String,
    pub rows: String,
}

/// Whether `reply_ref` covers NemoChonk routed decoder block `block_idx`
/// (`block_idx` in `cfg.moe_blocks()`, never consolidated sublayer index or MTP).
pub fn covers_block(cfg: &NemoChonkConfig, reply_ref: &ReplyRef, block_idx: usize) -> bool {
    cfg.blocks.get(block_idx).is_some_and(BlockSpec::is_moe) && reply_ref.covers(block_idx)
}

/// Canonical `(down_input_mean, rows)` tensor names in `reply-ref-00001-of-00001.safetensors`
/// for NemoChonk routed decoder block `block_idx` (`0..cfg.blocks.len()`, excluding MTP).
pub fn tensor_names_for_block(cfg: &NemoChonkConfig, block_idx: usize) -> Result<(String, String)> {
    ensure!(
        block_idx != cfg.blocks.len(),
        "NemoChonk reply_ref must exclude MTP block {block_idx} (keyed strictly by trunk decoder block_idx 0..{})",
        cfg.blocks.len()
    );
    let block = cfg.blocks.get(block_idx).with_context(|| {
        format!(
            "NemoChonk reply_ref block_idx {block_idx} out of range (expected decoder block_idx in 0..{}, not consolidated sublayer index)",
            cfg.blocks.len()
        )
    })?;
    ensure!(
        block.is_moe(),
        "NemoChonk reply_ref block_idx {block_idx} is not a routed MoE block (sublayer {}); \
         reply_ref layers must be keyed by decoder block_idx (NemoChonkConfig::moe_blocks()), not consolidated sublayer index",
        block.mixer_sublayer
    );
    Ok(ReplyRef::tensor_names(block_idx))
}

/// Validate that a `ReplyRef` manifest entry matches NemoChonk's geometry and
/// decoder-block indexing contract (`#31478`):
/// - `experts == cfg.moe.num_experts`, `intermediate == cfg.moe.expert_hidden_dim`
/// - Every `layer` in `reply_ref.layers` is a trunk routed decoder `block_idx` in
///   `cfg.moe_blocks()` (`0..cfg.blocks.len()`), excluding MTP (`cfg.blocks.len()`)
///   and rejecting consolidated `mixer_sublayer` indices.
pub fn validate_reply_ref(
    cfg: &NemoChonkConfig,
    reply_ref: &ReplyRef,
) -> Result<Vec<NemoChonkReplyRefLayer>> {
    ensure!(
        reply_ref.experts == cfg.moe.num_experts
            && reply_ref.intermediate == cfg.moe.expert_hidden_dim,
        "NemoChonk reply_ref geometry ({} experts x {} intermediate) disagrees with params.json ({} x {})",
        reply_ref.experts,
        reply_ref.intermediate,
        cfg.moe.num_experts,
        cfg.moe.expert_hidden_dim
    );
    let moe_blocks: BTreeSet<usize> = cfg.moe_blocks().into_iter().collect();
    ensure!(
        !moe_blocks.is_empty(),
        "NemoChonk config has no routed MoE blocks for reply_ref"
    );
    let mut resolved = Vec::with_capacity(reply_ref.layers.len());
    for &block_idx in &reply_ref.layers {
        ensure!(
            block_idx != cfg.blocks.len(),
            "NemoChonk reply_ref must exclude MTP block {block_idx} (expected trunk decoder block_idx in {:?})",
            cfg.moe_blocks()
        );
        ensure!(
            moe_blocks.contains(&block_idx),
            "NemoChonk reply_ref layer {block_idx} is not a trunk routed decoder block_idx \
             (expected subset of NemoChonkConfig::moe_blocks() {:?}, NOT consolidated sublayer index)",
            cfg.moe_blocks()
        );
        ensure!(
            covers_block(cfg, reply_ref, block_idx),
            "NemoChonk reply_ref::covers({block_idx}) disagrees with reply_ref.layers"
        );
        let (down_input_mean, rows) = tensor_names_for_block(cfg, block_idx)?;
        resolved.push(NemoChonkReplyRefLayer {
            block_idx,
            mixer_sublayer: cfg.blocks[block_idx].mixer_sublayer,
            down_input_mean,
            rows,
        });
    }
    Ok(resolved)
}

/// Validate `reply_ref` against `cfg` AND verify that the sidecar safetensors file at
/// `snapshot.join(&reply_ref.file)` contains exact `F32 [E, I]` means and `I32 [E]` row
/// counts keyed by decoder `block_idx` (with no extra sublayer- or MTP-keyed tensors).
pub fn validate_sidecar_headers(
    cfg: &NemoChonkConfig,
    reply_ref: &ReplyRef,
    snapshot: &Path,
) -> Result<Vec<NemoChonkReplyRefLayer>> {
    let layers = validate_reply_ref(cfg, reply_ref)?;
    let path = snapshot.join(&reply_ref.file);
    let headers = cuteafd_loader_io::read_safetensors_metadata(&path)
        .with_context(|| format!("reading NemoChonk reply_ref sidecar {}", path.display()))?;
    let by_name: BTreeMap<&str, &cuteafd_loader_io::SafetensorsTensorMetadata> =
        headers.iter().map(|h| (h.name.as_str(), h)).collect();
    let mut expected_count = 0usize;
    for entry in &layers {
        let mean = by_name
            .get(entry.down_input_mean.as_str())
            .with_context(|| {
                format!(
                    "NemoChonk reply_ref sidecar lacks {} for decoder block_idx {}",
                    entry.down_input_mean, entry.block_idx
                )
            })?;
        ensure!(
            mean.dtype == DType::F32
                && mean.shape == [cfg.moe.num_experts, cfg.moe.expert_hidden_dim],
            "{}: expected F32 [{}, {}], found {:?} {:?}",
            mean.name,
            cfg.moe.num_experts,
            cfg.moe.expert_hidden_dim,
            mean.dtype,
            mean.shape
        );
        let rows = by_name.get(entry.rows.as_str()).with_context(|| {
            format!(
                "NemoChonk reply_ref sidecar lacks {} for decoder block_idx {}",
                entry.rows, entry.block_idx
            )
        })?;
        ensure!(
            rows.dtype == DType::I32 && rows.shape == [cfg.moe.num_experts],
            "{}: expected I32 [{}], found {:?} {:?}",
            rows.name,
            cfg.moe.num_experts,
            rows.dtype,
            rows.shape
        );
        expected_count += 2;
    }
    ensure!(
        headers.len() == expected_count,
        "NemoChonk reply_ref sidecar has {} tensors; expected {} for {} decoder blocks",
        headers.len(),
        expected_count,
        layers.len()
    );
    Ok(layers)
}
