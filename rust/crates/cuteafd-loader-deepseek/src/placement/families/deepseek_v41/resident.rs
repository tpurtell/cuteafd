//! V4.1's default CED placement and native resident representations. These
//! formulas mirror the startup owners, including packed scale copies.
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_core::memory_layout::{Basis, Category, Item};
use std::collections::BTreeMap;

pub const DEFAULT_POOL_TOKENS: u64 = 2 * 1_048_576;

/// One mode parser for checkpoint residency, startup packing and native execution
/// (`CUTEAFD_V41_FP8_HEAD`): `off` keeps the BF16 head; `draft` adds an E4M3 copy
/// for dSpark; `all` keeps only the E4M3 copy, for both; unset/`auto` selects
/// `packed`, the exact 12-bit copy of the BF16 head (`cuteafd_core::packed_head`):
/// target logits read it exactly, dSpark its coarse plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Head {
    Off, Draft, All, Packed,
    /// The checkpoint's own EXL3 module, for both; the setting does not apply.
    Exl3,
}

/// Vocabulary rows are hidden_size (5120) wide.
const HEAD_WIDTH: u64 = 5120;

impl Fp8Head {
    pub fn parse(mode: &str) -> Self {
        match mode {
            "off" | "0" | "bf16" => Self::Off,
            "draft" => Self::Draft,
            "" | "auto" | "packed" => Self::Packed,
            _ => Self::All,
        }
    }

    pub fn configured() -> Self {
        Self::parse(&std::env::var("CUTEAFD_V41_FP8_HEAD").unwrap_or_default())
    }

    /// The mode `catalog`'s vocabulary runs in: an EXL3 head as stored, else the configured copy.
    pub fn for_catalog(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> Self {
        if catalog.exl3_core().contains_key("head") { Self::Exl3 } else { Self::configured() }
    }

    /// Resolved setting shared by planner, execution and benchmark provenance.
    pub fn setting(self) -> &'static str {
        match self { Self::Off => "off", Self::Draft => "draft", Self::All => "all", Self::Packed => "packed", Self::Exl3 => "exl3" }
    }

    /// Target logits project through a resident copy (and its scratch), not BF16.
    pub fn target(self) -> bool { matches!(self, Self::All | Self::Packed | Self::Exl3) }
    /// dSpark projects through a resident copy.
    pub fn draft(self) -> bool { self != Self::Off }

    /// One E4M3 value and FP32 scales per 128-K block.
    pub fn packed_bytes(source: u64) -> u64 { source / 2 + source / 64 }

    /// The exact 12-bit copy of `source` BF16 bytes: both planes, bases, row
    /// pointers, the exception table and pack status, as the loader allocates them.
    pub fn packed12_bytes(source: u64) -> u64 {
        cuteafd_core::packed_head::PackedHeadLayout::bytes(source / (2 * HEAD_WIDTH), HEAD_WIDTH)
    }

    /// Peak while packing: the BF16 source and the copy's destination.
    pub fn load_bytes(self, source: u64) -> u64 {
        source + match self {
            Self::Off | Self::Exl3 => 0,
            Self::Draft | Self::All => Self::packed_bytes(source),
            Self::Packed => Self::packed12_bytes(source),
        }
    }

    pub fn resident(self, source: u64) -> (u64, &'static str) {
        match self {
            Self::Off => (source, "bf16"),
            Self::Exl3 => (source, "exl3"),
            Self::Draft => (self.load_bytes(source), "bf16+fp8-row128"),
            Self::All => (Self::packed_bytes(source), "fp8-row128"),
            Self::Packed => (Self::packed12_bytes(source), "bf16-packed12"),
        }
    }
}

/// Native MXFP4 packer storage from the measured storage policy. Full RTX
/// experts and independently packed TP slices each retain their own scale bases.
pub fn native_expert_bytes(experts: u64, hidden: u64, intermediate: u64) -> u64 {
    cuteafd_loader_io::formats::scale_codes::expert_bytes(experts, hidden, intermediate)
        .expect("validated V4.1 coded expert geometry")
}

/// NVFP4 native planes mirror `Nvfp4Side::plane_sizes`: fused FC1, FC2,
/// F8_128x4 scale planes and four per-expert FP32 vectors. TP3/TP6 are exact;
/// TP4 uses the default 576->640 kernel extent.
pub fn nvfp4_expert_bytes(experts: u64, hidden: u64, intermediate: u64) -> u64 {
    let stored = intermediate.div_ceil(128) * 128;
    experts * (3 * hidden * stored / 2
        + (2 * stored).div_ceil(128) * 128 * (hidden / 16).div_ceil(4) * 4
        + hidden.div_ceil(128) * 128 * (stored / 16).div_ceil(4) * 4 + 16)
}

pub fn packed_expert_bytes(package: &str, experts: u64, hidden: u64, intermediate: u64) -> Option<u64> {
    if package.starts_with("v41:mxfp4") {
        Some(native_expert_bytes(experts, hidden, intermediate))
    } else if package.starts_with("v41:nvfp4") {
        Some(nvfp4_expert_bytes(experts, hidden, intermediate))
    } else { None }
}

/// Default backbone/dSpark weights, without routed backbone experts. Vision
/// is admitted separately by the encoder placement. Target embedding lives on RTX0, target normalization
/// on the decoder (RTX1 under CED), and vocabulary is evenly partitioned
/// in the default exact packed representation.
/// dSpark weights stay on the decoder; default experts are full copies there.
/// Unsupported native format changes return None instead of an exact claim.
pub fn resident_weights(checkpoint: &Checkpoint, ranks: usize, dspark: bool)
    -> Option<Vec<Vec<Item>>> {
    resident_headers(&checkpoint.config, checkpoint.tensors.iter().map(|tensor| &tensor.meta), ranks, dspark)
}

/// The serving catalog and the offline checkpoint enumerate the same source
/// headers; neither caller needs to reopen payloads or reconstruct allocations.
pub fn resident_headers<'a>(config: &serde_json::Value,
    tensors: impl IntoIterator<Item = &'a cuteafd_loader_io::SafetensorsTensorMetadata>,
    ranks: usize, dspark: bool) -> Option<Vec<Vec<Item>>> {
    resident_inventory(config, tensors, &Default::default(), None, ranks, dspark, true)
}

/// [`resident_headers`] of an opened checkpoint, in the storage it runs: EXL3 modules and routed
/// draft experts included.
pub fn catalog_weights(catalog: &cuteafd_loader_placement::OfficialV41Catalog, config: &serde_json::Value,
    ranks: usize, dspark: bool) -> anyhow::Result<Vec<Vec<Item>>> {
    catalog_inventory(catalog, config, ranks, dspark, true)
}

/// [`drafter_weights`] of an opened checkpoint: the target itself, or the drafter beside a FITQ 2.0 target.
pub fn catalog_drafter_weights(catalog: &cuteafd_loader_placement::OfficialV41Catalog, config: &serde_json::Value,
    ranks: usize) -> anyhow::Result<Vec<Vec<Item>>> {
    catalog_inventory(catalog, config, ranks, true, false)
}

fn catalog_inventory(catalog: &cuteafd_loader_placement::OfficialV41Catalog, config: &serde_json::Value,
    ranks: usize, dspark: bool, target: bool) -> anyhow::Result<Vec<Vec<Item>>> {
    use anyhow::Context;
    anyhow::ensure!(catalog.fitq2().is_none() || !dspark,
        cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::NOT_BUNDLED);
    let draft_experts = match catalog.exl3() {
        Some(_) if dspark => Some(exl3_draft_expert_bytes(catalog, 1, 0)?),
        _ => None,
    };
    resident_inventory(config, catalog.tensors().iter().map(|tensor| &tensor.metadata), catalog.exl3_core(),
        draft_experts, ranks, dspark, target).context("unsupported V4.1 residency: check tensor formats and geometry")
}

/// Device bytes of the three drafter stages' EXL3 experts on `rank` of `world`.
pub fn exl3_draft_expert_bytes(catalog: &cuteafd_loader_placement::OfficialV41Catalog, world: usize, rank: usize)
    -> anyhow::Result<u64> {
    use anyhow::Context;
    let exl3 = catalog.exl3().context("the drafter's routed experts are not EXL3")?;
    (0..catalog.routed_experts().draft_stages).try_fold(0u64, |sum, stage| {
        let arena = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(stage), world, rank)?.device_arena_layout()?.1;
        sum.checked_add(arena as u64).context("EXL3 drafter experts overflow")
    })
}

/// Only the drafter's own checkpoint allocations; borrowed target owners are excluded.
pub fn drafter_weights(checkpoint: &Checkpoint, ranks: usize) -> Option<Vec<Vec<Item>>> {
    resident_inventory(&checkpoint.config, checkpoint.tensors.iter().map(|tensor| &tensor.meta), &Default::default(), None, ranks, true, false)
}

fn resident_inventory<'a>(config: &serde_json::Value,
    tensors: impl IntoIterator<Item = &'a cuteafd_loader_io::SafetensorsTensorMetadata>,
    core: &super::weight_layout::CoreModules, exl3_draft_experts: Option<u64>,
    ranks: usize, dspark: bool, target: bool) -> Option<Vec<Vec<Item>>> {
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::{core_layout, resident_bytes, resident_dtype};
    let stem = |name: &'a str| cuteafd_loader_placement::plan::format::split_stem(name).0;
    let config = config.get("text_config").unwrap_or(config);
    let tensors = tensors.into_iter().collect::<Vec<_>>();
    if ![1, 2].contains(&ranks) || config["num_hidden_layers"].as_u64() != Some(40)
        || config["hidden_size"].as_u64() != Some(5120)
        || tensors.iter().any(|t| {
            let name = &t.name;
            let backbone_expert = name.starts_with("layers.") && name.contains(".ffn.experts.")
                || name.starts_with("model.layers.") && name.contains(".mlp.experts.");
            !backbone_expert && !core.contains_key(stem(name))
                && !(exl3_draft_experts.is_some() && name.starts_with("mtp.") && name.contains(".ffn.experts."))
                && (dspark || !name.starts_with("mtp."))
                && !name.contains(".engram.embed.")
                && (name.ends_with("weight_scale_2") || name.contains(".qweight") || name.ends_with(".trellis"))
        }) {
        return None;
    }
    let decoder = ranks - 1;
    // The dense dSpark arena's inter-view alignment, from the same header
    // recipe the serving loader allocates; charged once beside its payload.
    let draft_padding = if dspark && tensors.iter().any(|t| t.name.starts_with("mtp.") && !t.name.contains(".ffn.experts.")) {
        super::weight_layout::draft_layout_from_headers(tensors.iter().copied(), core).ok()?.padding_bytes() as u64
    } else { 0 };
    let head_mode = Fp8Head::configured();
    let mut totals: Vec<BTreeMap<(Category, String, String), u64>> = vec![BTreeMap::new(); ranks];
    let mut add = |rank: usize, category, group: &str, format: &str, bytes: u64| {
        *totals[rank].entry((category, group.into(), format.into())).or_default() += bytes;
    };
    let mut draft_experts = false;
    for tensor in tensors {
        let name = tensor.name.as_str();
        let mut bytes = resident_bytes(tensor);
        let mut format = format!("{:?}", resident_dtype(tensor)).to_ascii_lowercase();
        let module = core.get(stem(name));
        if let Some(module) = module {
            // One entry per module, at its payload: the vectors join it, the marker stays on the host.
            if !name.ends_with(".trellis") { continue; }
            bytes = module.resident_bytes(1).ok()?;
            format = format!("exl3-k{}", module.width());
            if stem(name) == "head" && target {
                for rank in 0..ranks {
                    add(rank, Category::Weights, "lm_head", &format, core_layout(module, rank, ranks).ok()?.bytes as u64);
                }
                continue;
            }
        }
        if name.starts_with("mtp.") {
            if !dspark { continue; }
            if name.contains(".ffn.experts.") { draft_experts = true; continue; }
            // Auxiliary tensors all remain live, but only stage zero's main
            // projection is executed/packed; attention/shared matrices pack at
            // every stage. Grouped wo_a uses its stored n*k/groups extent.
            if name.ends_with(".weight") && format.contains("e4m3")
                && (!name.ends_with(".main_proj.weight") || name == "mtp.0.main_proj.weight") {
                bytes += tensor.shape.iter().product::<usize>() as u64 / 32;
            }
            add(decoder, Category::Drafter, "dspark-auxiliary", &format, bytes);
            continue;
        }
        if !target { continue; }
        if name == "head.weight" {
            let (resident, head_format) = head_mode.resident(bytes / ranks as u64);
            for rank in 0..ranks { add(rank, Category::Weights, "lm_head", head_format, resident); }
            continue;
        }
        if name == "embed.weight" { add(0, Category::Embedding, "embedding", &format, bytes); continue; }
        if name == "norm.weight" { add(decoder, Category::Weights, "norm", &format, bytes); continue; }
        if name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_") {
            continue;
        }
        let Some((layer, rest)) = name.strip_prefix("layers.").and_then(|s| s.split_once('.')) else { continue; };
        let layer: usize = layer.parse().ok()?;
        if layer >= 40 || rest.contains("ffn.experts.") || rest.starts_with("engram.embed.") { continue; }
        let source = [2, 8, 14, 20].contains(&layer);
        if rest.starts_with("attn.compressor.") && !source { continue; }
        if rest.starts_with("attn.indexer.") {
            if rest.contains(".wq_b.") || rest.contains(".weights_proj.") {
                if ![2, 8, 14, 20, 24, 28, 32, 36].contains(&layer) { continue; }
            } else if !source { continue; }
        }
        let (category, group) = if rest.starts_with("engram.") { (Category::Tables, "engram-projections") }
            else if rest.starts_with("ffn.shared_experts.") { (Category::Weights, "shared_expert") }
            else if rest.starts_with("ffn.gate.") { (Category::Weights, "router") }
            else if rest.starts_with("hc_") || rest.ends_with("norm.weight") { (Category::Weights, "norm-hc") }
            else if rest.starts_with("attn.indexer.") { (Category::Weights, "indexer") }
            else if rest.starts_with("attn.compressor.") { (Category::Weights, "compressor") }
            else { (Category::Weights, "attention") };
        if name.ends_with(".weight") && format.contains("e4m3") {
            bytes += tensor.shape.iter().product::<usize>() as u64 / 32;
        }
        if ranks == 2 && group == "shared_expert" {
            // Shared TP2 copies retain the packed scales only; checkpoint
            // scale tensors are transient. Three FP8 matrices per rank.
            if name.ends_with(".scale") { continue; }
            for rank in 0..2 {
                add(rank, category, group, &format, match module {
                    Some(module) => core_layout(module, rank, 2).ok()?.bytes as u64,
                    None => bytes / 2,
                });
            }
        } else { add(if ranks == 2 && layer >= 20 { 1 } else { 0 }, category, group, &format, bytes); }
    }
    // Standalone FITQ 2.0 dense projections live in `core` (not as `.trellis` entries in `tensors`).
    for module in core.values().filter(|module| module.codebook.is_fitq()) {
        if module.stem.starts_with("mtp.") {
            if !dspark { continue; }
            let code = cuteafd_loader_io::formats::fitq2::slots::code_kind(module.bits).unwrap_or("dense");
            add(decoder, Category::Drafter, "dspark-auxiliary", &format!("fitq2-{code}"), module.resident_bytes(1).ok()?);
            continue;
        }
        if !target { continue; }
        let code = cuteafd_loader_io::formats::fitq2::slots::code_kind(module.bits).unwrap_or("dense");
        let format = format!("fitq2-{code}");
        if module.stem == "head" {
            for rank in 0..ranks {
                add(rank, Category::Weights, "lm_head", &format, core_layout(module, rank, ranks).ok()?.bytes as u64);
            }
            continue;
        }
        let Some((layer, rest)) = module.stem.strip_prefix("layers.").and_then(|s| s.split_once('.')) else { continue };
        let layer: usize = layer.parse().ok()?;
        if layer >= 40 { continue; }
        let (category, group) = if rest.starts_with("engram.") { (Category::Tables, "engram-projections") }
            else if rest.starts_with("ffn.shared_experts.") { (Category::Weights, "shared_expert") }
            else if rest.starts_with("attn.indexer.") { (Category::Weights, "indexer") }
            else if rest.starts_with("attn.compressor.") { (Category::Weights, "compressor") }
            else { (Category::Weights, "attention") };
        if ranks == 2 && group == "shared_expert" {
            for rank in 0..2 {
                add(rank, category, group, &format, core_layout(module, rank, 2).ok()?.bytes as u64);
            }
        } else {
            add(if ranks == 2 && layer >= 20 { 1 } else { 0 }, category, group, &format, core_layout(module, 0, 1).ok()?.bytes as u64);
        }
    }
    if let Some(bytes) = exl3_draft_experts.filter(|_| draft_experts) {
        add(decoder, Category::Drafter, "dspark-experts", "exl3-packed", bytes);
    } else if draft_experts {
        let experts = config["dspark_n_routed_experts"].as_u64()?;
        let intermediate = config["moe_intermediate_size"].as_u64()?;
        add(decoder, Category::Drafter, "dspark-experts", "mxfp4-packed", 3 * native_expert_bytes(experts, 5120, intermediate));
    }
    if draft_padding > 0 { add(decoder, Category::Drafter, "dspark-auxiliary", "arena-padding", draft_padding); }
    Some(totals.into_iter().map(|rank| rank.into_iter().map(|((category, group, format), bytes)|
        Item::new(category, group, format, bytes, Basis::Formula)).collect()).collect())
}

/// Target snapshots always live on RTX0, even with partitioned live caches.
/// dSpark snapshots follow its decoder-owned windows (RTX1 under CED).
pub fn prefix_bytes(entries: u64, dspark: bool, ranks: usize) -> Result<Vec<u64>, cuteafd_loader_placement::placement::PlacementError> {
    let slots = if entries == 0 {
        0
    } else {
        entries
            .checked_mul(2)
            .and_then(|n| n.checked_add(2))
            .ok_or(cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 prefix mark slots"))?
    };
    prefix_arena_bytes(slots, dspark, ranks)
}

/// One complete prefix mark: 40 window rings and four compressor carries (the backbone mark)
/// plus, with dSpark, the three drafter rings. The serving `MarkRule` sizes the arena from it.
pub const fn prefix_mark_bytes(dspark: bool) -> u64 {
    40 * (128 * 528 + 8) + 4 * 4096 + if dspark { 3 * 128 * 528 } else { 0 }
}

fn map_dmabuf_alignment_error(
    what: &'static str,
    err: cuteafd_core::remote_arena::DmabufAlignmentError,
) -> cuteafd_loader_placement::placement::PlacementError {
    use cuteafd_core::remote_arena::DmabufAlignmentError;
    match err {
        DmabufAlignmentError::Overflow => cuteafd_loader_placement::placement::PlacementError::Overflow(what),
        source @ (DmabufAlignmentError::ZeroLength
        | DmabufAlignmentError::NullPointer
        | DmabufAlignmentError::InvalidPageSize { .. }
        | DmabufAlignmentError::InsufficientSlack { .. }) => {
            cuteafd_loader_placement::placement::PlacementError::DmabufAlignment { what, source }
        }
    }
}

/// Physical dma-buf exportable dSpark draft-mark arena bytes for `slots` slots.
/// Shared by offline layout (`plan/layout/v41.rs`), `prefix_arena_bytes`, and daemon admission.
pub fn draft_prefix_arena_bytes(slots: u64) -> Result<u64, cuteafd_loader_placement::placement::PlacementError> {
    if slots == 0 {
        return Ok(0);
    }
    let logical = slots
        .checked_mul(3 * 128 * 528)
        .ok_or(cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 draft prefix mark arena"))?;
    let logical_usize = usize::try_from(logical)
        .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 draft prefix mark arena"))?;
    cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
        logical_usize,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
    )
    .map(|bytes| bytes as u64)
    .map_err(|err| map_dmabuf_alignment_error("V4.1 draft prefix mark arena dma-buf", err))
}

pub fn prefix_arena_bytes(slots: u64, dspark: bool, ranks: usize) -> Result<Vec<u64>, cuteafd_loader_placement::placement::PlacementError> {
    if ranks == 0 {
        return Err(cuteafd_loader_placement::placement::PlacementError::Inventory("V4.1 prefix arena ranks"));
    }
    let mut bytes = vec![0; ranks];
    if slots == 0 {
        return Ok(bytes);
    }
    // Match `v41_backbone_cache::BackboneMark::BYTES` (`40 * WINDOW_PREFIX_BYTES + 4 * COMPRESSOR_PREFIX_BYTES`)
    // and `v41_native_serve::prefix::Arenas::new` (`Allocation::dmabuf_exportable`).
    let target = 40 * (128 * 528 + 8) + 4 * 4096u64;
    let target_logical = slots
        .checked_mul(target)
        .ok_or(cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 target prefix mark arena"))?;
    let target_usize = usize::try_from(target_logical)
        .map_err(|_| cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 target prefix mark arena"))?;
    bytes[0] = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
        target_usize,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
    )
    .map_err(|err| map_dmabuf_alignment_error("V4.1 target prefix mark arena dma-buf", err))? as u64;
    if dspark {
        let draft = draft_prefix_arena_bytes(slots)?;
        bytes[ranks - 1] = bytes[ranks - 1]
            .checked_add(draft)
            .ok_or(cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 combined prefix mark arena"))?;
    }
    Ok(bytes)
}

/// Persistent dSpark windows and their prefill source staging, shared across
/// lane workspaces. All three stages reside on the decoder GPU.
pub fn dspark_cache_bytes(slots: u64, prefill_rows: u64) -> u64 {
    3 * (slots * 128 * 528 + prefill_rows * 1024 + cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES as u64)
}

/// Engram tables themselves remain host-mapped. Each lane retains one device
/// gather upload; its two gates follow layers 1/14, both on RTX0 under CED.
/// Gate GEMM scratch is part of the family's workspace reservation.
pub fn engram_staging_bytes(prefill_rows: u64, lanes: u64) -> u64 {
    lanes * prefill_rows * (24 * (256 + 8 + 512) + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A FITQ 2.0 target is charged the drafter checkpoint's FP8 and MXFP4 storage. Its own BF16 copy has no price:
    /// sizing it is refused, so a caller that forgets the drafter cannot plan 28 GB or load it.
    #[test]
    fn a_fitq2_target_is_charged_its_drafter_checkpoint_and_never_its_own_copy() -> anyhow::Result<()> {
        use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::drafter, plan::testing::write_v41_snapshot,
            read_official_v41_catalog};
        let official = tempfile::tempdir()?;
        write_v41_snapshot(official.path());
        let config = serde_json::from_slice(&std::fs::read(official.path().join("config.json"))?)?;
        let native = read_official_v41_catalog(official.path())?;
        let mut target = read_official_v41_catalog(official.path())?.with_test_fitq2();
        for ranks in [1, 2] {
            for sized in [catalog_drafter_weights(&target, &config, ranks), catalog_weights(&target, &config, ranks, true)] {
                assert_eq!(sized.unwrap_err().to_string(), drafter::NOT_BUNDLED);
            }
        }
        target.attach_drafter(drafter::open(official.path())?)?;
        for ranks in [1, 2] {
            let bytes = |weights: Vec<Vec<Item>>| weights.iter().map(|rank| rank.iter().map(|item| (item.group.clone(), item.format.clone(),
                item.bytes)).collect::<Vec<_>>()).collect::<Vec<_>>();
            let charged = catalog_drafter_weights(target.draft(), &config, ranks)?;
            let total = charged.iter().flatten().map(|item| item.bytes).sum::<u64>();
            assert!((7 << 30..9 << 30).contains(&total), "{ranks} cards: {total} B");
            assert_eq!(bytes(charged), bytes(catalog_drafter_weights(&native, &config, ranks)?), "{ranks} cards");
            assert!(catalog_weights(&target, &config, ranks, false)?.iter().flatten()
                .all(|item| item.category != Category::Drafter));
        }
        Ok(())
    }

    fn checkpoint(tensors: Vec<cuteafd_loader_placement::plan::checkpoint::CheckpointTensor>) -> Checkpoint {
        Checkpoint {
            view: None, snapshot: Default::default(), quantize_config: None, weight_map: Default::default(),
            missing_shards: vec![], shard_bytes: 0,
            config: serde_json::json!({"num_hidden_layers":40,"hidden_size":5120}), tensors,
        }
    }

    fn tensor(name: &str, dtype: cuteafd_core::DType, shape: &[usize], bytes: u64)
        -> cuteafd_loader_placement::plan::checkpoint::CheckpointTensor {
        cuteafd_loader_placement::plan::checkpoint::CheckpointTensor {
            shard: "model.safetensors".into(), meta: cuteafd_loader_io::SafetensorsTensorMetadata {
                name: name.into(), dtype, shape: shape.to_vec(), byte_offset: 0, byte_length: bytes,
            },
        }
    }

    #[test]
    fn routed_quantization_does_not_change_native_backbone_residency() {
        use cuteafd_core::DType;
        for name in ["layers.0.ffn.experts.w1.weight_scale_2",
            "layers.0.ffn.experts.w1.qweight", "layers.0.ffn.experts.w1.trellis",
            "model.layers.0.mlp.experts.w1.qweight", "layers.1.engram.embed.qweight"] {
            let checkpoint = checkpoint(vec![
                tensor("layers.0.attn.wq_a.weight", DType::F8E4M3, &[3200], 3200),
                tensor(name, DType::U8, &[64], 64),
            ]);
            let items = resident_weights(&checkpoint, 1, false).unwrap();
            assert_eq!(items[0].iter().map(|item| item.bytes).sum::<u64>(), 3300, "{name}");
        }
        for name in ["layers.0.attn.wq_a.qweight", "layers.0.attn.wq_a.weight_scale_2",
            "mtp.0.attn.wq_a.trellis"] {
            let checkpoint = checkpoint(vec![tensor(name, DType::U8, &[64], 64)]);
            assert!(resident_weights(&checkpoint, 1, true).is_none(), "{name}");
            assert_eq!(resident_weights(&checkpoint, 1, false).is_some(), name.starts_with("mtp."), "{name}");
        }
    }

    #[test]
    fn draft_packs_only_the_executed_main_projection_and_stored_grouped_extent() {
        use cuteafd_core::DType;
        let mut tensors = Vec::new();
        for stage in 0..3 {
            tensors.push(tensor(&format!("mtp.{stage}.main_proj.weight"), DType::F8E4M3,
                &[5120, 15360], 5120 * 15360));
            tensors.push(tensor(&format!("mtp.{stage}.attn.wo_a.weight"), DType::F8E4M3,
                &[8192, 4096], 8192 * 4096));
        }
        let draft_checkpoint = checkpoint(tensors);
        let expected = 3 * (5120 * 15360 + 8192 * 4096)
            + 5120 * 15360 / 32 + 3 * 8192 * 4096 / 32;
        for ranks in 1..=2 {
            let items = resident_weights(&draft_checkpoint, ranks, true).unwrap();
            assert_eq!(items[ranks - 1].iter().map(|item| item.bytes).sum::<u64>(), expected);
            assert!(items[..ranks - 1].iter().all(Vec::is_empty));
            assert!(resident_weights(&draft_checkpoint, ranks, false).unwrap().iter().all(Vec::is_empty));
        }
        let checkpoint = checkpoint(vec![tensor("layers.0.attn.wo_a.weight", DType::F8E4M3,
            &[8192, 4096], 8192 * 4096)]);
        let items = resident_weights(&checkpoint, 1, false).unwrap();
        assert_eq!(items[0][0].bytes, 8192 * 4096 + 8192 * 4096 / 32);
    }

    #[test]
    fn drafter_weights_exclude_borrowed_target_embedding_head_and_backbone() {
        use cuteafd_core::DType;
        let target = vec![tensor("embed.weight", DType::Bf16, &[100], 200),
            tensor("head.weight", DType::Bf16, &[100], 200),
            tensor("norm.weight", DType::Bf16, &[10], 20),
            tensor("layers.0.attn.wq_a.weight", DType::F8E4M3, &[3200], 3200)];
        let draft = vec![tensor("mtp.0.main_proj.weight", DType::F8E4M3, &[3200], 3200),
            tensor("mtp.1.main_proj.weight", DType::F8E4M3, &[3200], 3200),
            tensor("mtp.0.norm.weight", DType::Bf16, &[10], 20)];
        let mut combined = target.clone();
        combined.extend(draft.clone());
        for ranks in [1, 2] {
            let owned = drafter_weights(&checkpoint(combined.clone()), ranks).unwrap();
            assert_eq!(owned, drafter_weights(&checkpoint(draft.clone()), ranks).unwrap());
            let layout = super::super::weight_layout::draft_layout_from_headers(draft.iter().map(|t| &t.meta), &Default::default()).unwrap();
            assert_eq!(owned[ranks - 1].iter().map(|i| i.bytes).sum::<u64>(), layout.bytes() as u64);
            assert_eq!(layout.payload_bytes(), 3200 + 100 + 3200 + 20);
            assert!(owned[..ranks - 1].iter().all(Vec::is_empty));
            assert!(drafter_weights(&checkpoint(target.clone()), ranks).unwrap().iter().all(Vec::is_empty));
        }
    }

    /// The planner charges exactly the dense dSpark arena the runtime allocates:
    /// payload, generated packed scales and inter-view alignment, from one
    /// header recipe. Unaligned extents make any padding split visible here.
    #[test]
    fn planned_dspark_dense_residency_equals_the_shared_arena_layout() {
        use cuteafd_core::DType;
        let draft = vec![
            tensor("mtp.0.main_proj.weight", DType::F8E4M3, &[96, 100], 9600),
            tensor("mtp.1.main_proj.weight", DType::F8E4M3, &[96, 100], 9600),
            tensor("mtp.0.attn.wq_a.weight", DType::F8E4M3, &[64, 33], 2112),
            tensor("mtp.0.attn.wq_a.scale", DType::F32, &[2, 2], 16),
            tensor("mtp.0.norm.weight", DType::Bf16, &[37], 74),
        ];
        let layout = super::super::weight_layout::draft_layout_from_headers(draft.iter().map(|t| &t.meta), &Default::default()).unwrap();
        assert!(layout.padding_bytes() > 0, "fixture must exercise alignment padding");
        for ranks in [1, 2] {
            let owned = drafter_weights(&checkpoint(draft.clone()), ranks).unwrap();
            let auxiliary = owned[ranks - 1].iter().filter(|i| i.group == "dspark-auxiliary").map(|i| i.bytes).sum::<u64>();
            assert_eq!(auxiliary, layout.bytes() as u64, "ranks={ranks}");
            let padding = owned[ranks - 1].iter().filter(|i| i.format == "arena-padding").collect::<Vec<_>>();
            assert_eq!(padding.len(), 1);
            assert_eq!(padding[0].bytes, layout.padding_bytes() as u64);
            assert!(owned[..ranks - 1].iter().all(Vec::is_empty));
        }
        // No dSpark: no draft arena and no padding owner.
        let target = vec![tensor("layers.0.attn.wq_a.weight", DType::F8E4M3, &[64, 33], 2112)];
        let items = resident_weights(&checkpoint(target), 1, true).unwrap();
        assert!(items[0].iter().all(|i| i.format != "arena-padding"));
    }

    #[test]
    fn snapshot_and_expert_placement_keep_physical_owners() {
        let (experts, hidden, logical) = (384u64, 5120u64, 576u64);
        let stored = cuteafd_core::mxfp4_layouts::stored_width(hidden as usize, logical as usize).unwrap() as u64;
        let payload = 3 * hidden * stored / 2;
        let scales = 2 * stored * (1 + 2 * (hidden / 128))
            + hidden * (1 + 2 * logical.div_ceil(128));
        assert_eq!(native_expert_bytes(experts, hidden, logical), experts * (payload + scales));
        let one = prefix_bytes(20, true, 1).unwrap();
        let two = prefix_bytes(20, true, 2).unwrap();
        assert_eq!(one[0], two.iter().sum::<u64>());
        assert_eq!(
            two[0],
            cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                42 * (40 * (128 * 528 + 8) + 4 * 4096),
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .unwrap() as u64
        );
        assert_eq!(two[1], draft_prefix_arena_bytes(42).unwrap());
        assert_eq!(
            two[1],
            cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                42 * 3 * 128 * 528,
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .unwrap() as u64
        );
        assert_eq!(prefix_bytes(0, true, 2).unwrap(), vec![0, 0]);
        assert_eq!(draft_prefix_arena_bytes(0).unwrap(), 0);
        // Overflow and invalid rank count propagate typed PlacementError instead of panicking.
        assert!(prefix_arena_bytes(u64::MAX, false, 1).is_err());
        assert!(prefix_arena_bytes(u64::MAX, true, 2).is_err());
        assert!(prefix_bytes(u64::MAX, true, 2).is_err());
        assert!(draft_prefix_arena_bytes(u64::MAX).is_err());
        assert!(prefix_arena_bytes(1, false, 0).is_err());
        // Non-overflow DmabufAlignmentError variants preserve their exact cause and source error.
        let invalid_page = map_dmabuf_alignment_error(
            "V4.1 draft prefix mark arena dma-buf",
            cuteafd_core::remote_arena::DmabufAlignmentError::InvalidPageSize { page_bytes: 2048 },
        );
        assert_eq!(
            invalid_page,
            cuteafd_loader_placement::placement::PlacementError::DmabufAlignment {
                what: "V4.1 draft prefix mark arena dma-buf",
                source: cuteafd_core::remote_arena::DmabufAlignmentError::InvalidPageSize { page_bytes: 2048 },
            }
        );
        assert!(invalid_page.to_string().contains("2048"));
        assert!(std::error::Error::source(&invalid_page).is_some());
        assert_eq!(
            map_dmabuf_alignment_error(
                "V4.1 target prefix mark arena dma-buf",
                cuteafd_core::remote_arena::DmabufAlignmentError::Overflow,
            ),
            cuteafd_loader_placement::placement::PlacementError::Overflow("V4.1 target prefix mark arena dma-buf")
        );
        assert_eq!(dspark_cache_bytes(16, 4096), 15_831_552);
    }

    #[test]
    fn tp3_and_tp6_charge_whole_native_and_nvfp4_planes() {
        for (tp, width) in [(3, 768), (6, 384)] {
            let native = native_expert_bytes(384, 5120, width);
            // FC2 carries one row base on every rank; gate/up bases partition.
            assert_eq!(native * tp, native_expert_bytes(384, 5120, 2304) + (tp - 1) * 384 * 5120);
            let nvfp4 = nvfp4_expert_bytes(384, 5120, width);
            assert_eq!(nvfp4, 384 * (3 * 5120 * width * 9 / 16 + 16));
            assert_eq!(nvfp4 * tp, nvfp4_expert_bytes(384, 5120, 2304) + (tp - 1) * 384 * 16);
        }
        assert_eq!(nvfp4_expert_bytes(384, 5120, 576), nvfp4_expert_bytes(384, 5120, 640));
    }

    #[test]
    fn vocabulary_modes_share_execution_residency_and_startup_semantics() {
        let source = 1_323_827_200;
        let packed = 682_598_400;
        let packed12 = 1_001_274_112;
        for (text, mode) in [("off", Fp8Head::Off), ("0", Fp8Head::Off),
            ("bf16", Fp8Head::Off), ("draft", Fp8Head::Draft),
            ("", Fp8Head::Packed), ("auto", Fp8Head::Packed),
            ("all", Fp8Head::All), ("other", Fp8Head::All),
            ("packed", Fp8Head::Packed)] {
            assert_eq!(Fp8Head::parse(text), mode);
            assert_eq!(mode.target(), matches!(mode, Fp8Head::All | Fp8Head::Packed));
            assert_eq!(mode.draft(), mode != Fp8Head::Off);
            assert_eq!(mode.load_bytes(source), source + match mode {
                Fp8Head::Off | Fp8Head::Exl3 => 0, Fp8Head::Draft | Fp8Head::All => packed, Fp8Head::Packed => packed12,
            });
            assert_eq!(mode.resident(source).0, match mode {
                Fp8Head::Off | Fp8Head::Exl3 => source, Fp8Head::Draft => source + packed, Fp8Head::All => packed,
                Fp8Head::Packed => packed12,
            });
        }
    }

    /// `packed` charges exactly what the loader allocates for each shard: 12 bits
    /// per weight, bases, row pointers, the exception table and status, each region 256-byte aligned.
    #[test]
    fn packed_head_charges_its_exact_allocation_per_shard() {
        use cuteafd_core::packed_head::PackedHeadLayout;
        let source = 129280 * 5120 * 2;
        for ranks in [1u64, 2] {
            let rows = 129280 / ranks as usize;
            let layout = PackedHeadLayout::new(rows, 5120).unwrap();
            let (bytes, format) = Fp8Head::Packed.resident(source / ranks);
            assert_eq!((bytes, format), (layout.total_bytes() as u64, "bf16-packed12"));
            assert_eq!(Fp8Head::Packed.load_bytes(source / ranks), source / ranks + bytes);
            assert_eq!(layout.capacity as u64, 1_292_800 / ranks);
        }
        assert_eq!(Fp8Head::Packed.resident(source).0, 1_001_274_112);
        assert_eq!(Fp8Head::Packed.resident(source / 2).0, 500_637_440);
        // Between the E4M3 copy and BF16: 1.5 bytes per weight plus under one percent.
        let per_weight = Fp8Head::Packed.resident(source).0 as f64 / (129280.0 * 5120.0);
        assert!(per_weight > 1.5 && per_weight < 1.5 * 1.01, "{per_weight}");
    }

    #[test]
    fn vocabulary_counts_single_fp8_copy_and_explicit_overrides() {
        let source = 129280 * 5120 * 2;
        let packed = 129280 * (5120 + 40 * 4);
        for text in ["", "auto", "packed"] {
            let mode = Fp8Head::parse(text);
            assert_eq!(mode.setting(), "packed");
            for ranks in [1, 2] {
                assert_eq!(mode.resident(source / ranks),
                    (Fp8Head::packed12_bytes(source / ranks), "bf16-packed12"));
            }
        }
        assert_eq!(Fp8Head::parse("all").resident(source), (packed, "fp8-row128"));
        assert_eq!(Fp8Head::parse("off").resident(source), (source, "bf16"));
        assert_eq!(Fp8Head::parse("draft").resident(source), (source + packed, "bf16+fp8-row128"));
        assert_eq!(Fp8Head::parse("all").resident(source / 2).0 * 2, packed);
    }

    #[test]
    fn resident_weights_match_ced_and_discard_transient_shared_scales() {
        use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
        use cuteafd_loader_io::SafetensorsTensorMetadata;
        use cuteafd_core::DType;
        let tensor = |name: &str, dtype, elements: usize, bytes: u64| CheckpointTensor {
            shard: "model.safetensors".into(), meta: SafetensorsTensorMetadata {
                name: name.into(), dtype, shape: vec![elements], byte_offset: 0, byte_length: bytes,
            },
        };
        let checkpoint = Checkpoint {
            view: None, snapshot: Default::default(), quantize_config: None, weight_map: Default::default(), missing_shards: vec![], shard_bytes: 0,
            config: serde_json::json!({"num_hidden_layers":40,"hidden_size":5120}),
            tensors: vec![tensor("embed.weight", DType::Bf16, 100, 200),
                tensor("head.weight", DType::Bf16, 129280 * 5120, 1_323_827_200),
                tensor("norm.weight", DType::Bf16, 10, 20),
                tensor("layers.0.attn.wq_a.weight", DType::F8E4M3, 3200, 3200),
                tensor("layers.20.attn.wq_a.weight", DType::F8E4M3, 6400, 6400),
                tensor("layers.0.ffn.shared_experts.w1.weight", DType::F8E4M3, 3200, 3200),
                tensor("layers.0.ffn.shared_experts.w1.scale", DType::F8E8M0, 100, 100),
                tensor("layers.1.engram.embed.weight", DType::Bf16, 100000, 200000)],
        };
        let single = resident_weights(&checkpoint, 1, false).unwrap();
        let dual = resident_weights(&checkpoint, 2, false).unwrap();
        let sum = |items: &[Item]| items.iter().map(|i| i.bytes).sum::<u64>();
        let head = Fp8Head::configured();
        assert_eq!(sum(&single[0]), 200 + head.resident(1_323_827_200).0 + 20 + 3300 + 6600 + 3300 + 100);
        assert_eq!(sum(&dual[0]), 200 + head.resident(661_913_600).0 + 3300 + 1650);
        assert_eq!(sum(&dual[1]), head.resident(661_913_600).0 + 20 + 6600 + 1650);
    }
}

/// Exact resident scratch owned by the V4.1 9216-patch tower, excluding weights.
pub fn vision_scratch_bytes() -> u64 { vision_scratch_requests().into_iter().sum() }

/// The tower's buffers (`VisionRuntime::buffer_sizes`) and its BLAS workspace.
pub fn vision_scratch_requests() -> Vec<u64> {
    let n = 9216u64;
    vec![n*588*2, n*2048, n*2048, n*6144, n*2048, n*2048, n*2048, n*2048, n*5632*2, n*2816*2,
        (n*3072).max(1024*5120)*4, n*16*128*4, n*16*128*2, 1024*9216*2, 1024*5120*2, 1024*5120*2, 1024*5120*2, 16*4,
        4*1024*1024]
}

/// The six `(K, N, is_aligner, has_bias)` geometries of the 130 native `#1405` `fq6` vision
/// matrices in V4.1, shared between admission scratch sizing, package gating, and `VisionRuntime`.
pub const V41_VISION_FQ6_GEOMETRIES: [(usize, usize, bool, bool); 6] = [
    (1024, 3072, false, true),  // vision.blocks.*.attn.wqkv
    (1024, 1024, false, true),  // vision.blocks.*.attn.wo
    (1024, 5632, false, false), // vision.blocks.*.mlp.w1
    (2816, 1024, false, false), // vision.blocks.*.mlp.w2
    (9216, 5120, true, true),   // aligner.w1
    (5120, 5120, true, true),   // aligner.w2
];

/// Exact shared `#1405` `fq6` vision kernel scratch bytes for `capacity` patches (`9216` default):
/// max across all six V4.1 vision geometries (`capacity` rows for ViT blocks, `capacity / 9` for
/// the aligner).
pub fn vision_fq6_scratch_bytes(capacity: usize, a8: bool) -> anyhow::Result<u64> {
    use anyhow::ensure;
    ensure!(capacity > 0, "vision fq6 scratch capacity must be positive");
    let aligner_rows = capacity.div_ceil(9);
    let mut max_bytes = 0usize;
    for &(k, n, aligner, _) in &V41_VISION_FQ6_GEOMETRIES {
        let rows = if aligner { aligner_rows } else { capacity };
        let bytes = cuteafd_loader_io::formats::fitq2::fq6_vision_scratch_bytes(rows, k, n, a8)?;
        max_bytes = max_bytes.max(bytes);
    }
    Ok(u64::try_from(max_bytes)?)
}

/// Vision tower scratch requests including the single shared native `#1405` `fq6` scratch allocation.
pub fn vision_scratch_requests_fitq2() -> anyhow::Result<Vec<u64>> {
    let mut requests = vision_scratch_requests();
    requests.push(vision_fq6_scratch_bytes(9216, true)?);
    Ok(requests)
}

/// Vision tower scratch requests for `catalog` (standard BF16 tower or FITQ 2.0 native `fq6` tower).
pub fn vision_scratch_requests_for_catalog(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> anyhow::Result<Vec<u64>> {
    if catalog.fitq2().is_some_and(|f| !f.vision_fq6.is_empty()) {
        vision_scratch_requests_fitq2()
    } else {
        Ok(vision_scratch_requests())
    }
}

/// Total vision tower scratch bytes for `catalog`.
pub fn vision_scratch_bytes_for_catalog(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
) -> anyhow::Result<u64> {
    Ok(vision_scratch_requests_for_catalog(catalog)?.into_iter().sum())
}
