//! Pure allocation contract; native scratch is injected as metadata queries.
use anyhow::{ensure, Context, Result};
use cuteafd_core::serving_capacity::MemoryReservation;
use super::{MimoV2Config, MimoKvFormats, MimoPrefillOutput};
pub use super::decode_graph::MimoDecodeCapacity;

/// One shared selector for planner and live admission; no family/topology depth.
pub fn prefill_shape(spark_ranks: usize, rows: Option<u64>) -> Result<cuteafd_loader_placement::serving_capacity::PrefillShape> {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillLimits, serving_capacity::prefill_waves::PrefillOverrides};
    let selected = prefill_shape(spark_ranks, PrefillLimits::default(), PrefillOverrides {
        unit_rows: rows, ..Default::default()
    })?;
    Ok(selected.units())
}

pub fn workspace_shapes(rows: usize, lead: bool, _spark: bool, _waves: usize, _output: MimoPrefillOutput, _mtp: usize,
    decode: MimoDecodeCapacity) -> Vec<(&'static str, bool, usize, bool)> {
    vec![("prefill", false, rows, lead), ("decode", true, decode.rows(), lead)]
}

pub fn tensor_bytes(label: &str, dimensions: &[usize]) -> Result<u64> {
    dimensions
        .iter()
        .try_fold(1u64, |bytes, &n| bytes.checked_mul(n as u64))
        .ok_or_else(|| anyhow::anyhow!("{label}: allocation size overflows"))
}

pub fn allocation_bytes(label: &str, dimensions: &[usize]) -> Result<u64> {
    Ok(tensor_bytes(label, dimensions)?.max(256))
}

pub struct DraftReservations {
    pub arena: super::capacity::MimoWeightArena,
    pub resident_weights: cuteafd_loader_placement::placement::ResidentWeights,
    pub steady: Vec<MemoryReservation>,
    /// FP8 scratch and one drained source matrix coexist with the separate
    /// immutable arena after target KV but before target workspaces.
    /// Empty for BF16-only, which needs no conversion staging.
    pub packing: Vec<MemoryReservation>,
}

/// Validate source tensor headers, then reserve the immutable selected
/// representation from the same pure layout consumed by the actual loader.
/// Metadata/native scratch queries do not allocate tensor storage or modules.
#[derive(Debug, Clone, Copy)]
pub enum DraftScratch {
    Fp8 {
        rows: usize,
        k: usize,
        n: usize,
    },
    Attention {
        sequences: usize,
        heads: usize,
        kv_heads: usize,
        block: usize,
        keys: usize,
    },
    Topk {
        rows: usize,
    },
}

pub fn draft_reservations_with(
    cfg: &super::draft_config::DflashConfig,
    headers: &[cuteafd_loader_io::SafetensorsTensorMetadata],
    mode: crate::families::mimo_v2::draft_representation::MimoDraftRepresentation,
    capacity: crate::families::mimo_v2::draft_representation::MimoDraftCapacity,
    scratch: impl FnMut(DraftScratch) -> Result<usize>,
) -> Result<DraftReservations> {
    draft_rank_reservations_with(cfg, headers, mode, capacity, 0, 1, scratch)
}

pub fn draft_rank_reservations_with(
    source_cfg: &super::draft_config::DflashConfig,
    headers: &[cuteafd_loader_io::SafetensorsTensorMetadata],
    mode: crate::families::mimo_v2::draft_representation::MimoDraftRepresentation,
    capacity: crate::families::mimo_v2::draft_representation::MimoDraftCapacity,
    rank: usize,
    ranks: usize,
    mut scratch: impl FnMut(DraftScratch) -> Result<usize>,
) -> Result<DraftReservations> {
    ensure!(rank < ranks, "invalid DFlash rank {rank}/{ranks}");
    let cfg = source_cfg;
    use super::draft_config::{RING, TAP_ROWS};
    use cuteafd_core::DType;
    const VOCABULARY_HEAD_WORKSPACE: usize = 4 << 20;
    use crate::families::mimo_v2::draft_representation::MimoDraftCapacity;
    let slots = capacity.context_slots;
    let max_sequences = capacity.max_batch_sequences;
    let expected = MimoDraftCapacity { kv_cache: capacity.kv_cache,
        ..MimoDraftCapacity::new(slots, max_sequences, cfg.block)? };
    ensure!(
        capacity == expected,
        "DFlash capacity does not match its configured block extent"
    );
    ensure!(
        slots > 0
            && max_sequences > 0
            && max_sequences <= slots
            && cfg.block > 1
            && cfg.hidden > 0
            && cfg.intermediate > 0
            && cfg.layers > 0
            && cfg.heads > 0
            && cfg.kv_heads > 0
            && cfg.head_dim == 128
            && cfg.vocab > 0
            && !cfg.taps.is_empty(),
        "invalid DFlash admission geometry"
    );
    let headers: std::collections::HashMap<_, _> =
        headers.iter().map(|t| (t.name.as_str(), t)).collect();
    let (h, inter) = (cfg.hidden, cfg.intermediate);
    let width = |heads: usize| {
        heads
            .checked_mul(128)
            .ok_or_else(|| anyhow::anyhow!("DFlash head width overflows"))
    };
    let (attention, kv) = (width(cfg.heads)?, width(cfg.kv_heads)?);
    let taps = cfg.taps.len().checked_mul(h).context("DFlash tap width")?;
    let source = |name: &str, shape: &[usize]| -> Result<()> {
        let t = headers
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("DFlash missing tensor {name}"))?;
        let bytes = tensor_bytes(name, &shape.iter().copied().chain([2]).collect::<Vec<_>>())?;
        ensure!(
            t.dtype == DType::Bf16 && t.shape == shape && t.byte_length == bytes,
            "DFlash {name}: expected BF16 {shape:?} ({bytes}B), found {:?} {:?} ({}B)",
            t.dtype,
            t.shape,
            t.byte_length
        );
        Ok(())
    };
    source("fc.weight", &[h, taps])?;
    source("hidden_norm.weight", &[h])?;
    source("norm.weight", &[h])?;
    for layer in 0..cfg.layers {
        let p = format!("layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            source(&format!("{p}.{norm}.weight"), &[h])?;
        }
        for (part, rows) in [("q", attention), ("k", kv), ("v", kv)] {
            source(&format!("{p}.self_attn.{part}_proj.weight"), &[rows, h])?;
        }
        for part in ["q", "k"] {
            source(&format!("{p}.self_attn.{part}_norm.weight"), &[128])?;
        }
        if cfg.sinks {
            source(&format!("{p}.self_attn.attention_sink_bias"), &[cfg.heads])?;
        }
        source(&format!("{p}.self_attn.o_proj.weight"), &[h, attention])?;
        for part in ["gate", "up"] {
            source(&format!("{p}.mlp.{part}_proj.weight"), &[inter, h])?;
        }
        source(&format!("{p}.mlp.down_proj.weight"), &[h, inter])?;
    }
    let local = source_cfg.for_tp(ranks)?;
    let cfg = &local;
    let inter = cfg.intermediate;
    let (attention, kv) = (width(cfg.heads)?, width(cfg.kv_heads)?);
    let qkv = attention.checked_add(kv.checked_mul(2).context("DFlash local KV width")?)
        .context("DFlash local QKV width")?;
    let layout = cfg.runtime_layout(mode, capacity)?;
    layout.weights.loading_peak_bytes()?;
    let arena = super::capacity::MimoWeightArena {
        kind: cuteafd_core::memory_layout::MemoryKind::DrafterWeights,
        layout: super::weight_arena::dflash_arena_requests(source_cfg, mode, rank, ranks)?,
        lifetime: cuteafd_loader_placement::placement::planner::Lifetime {
            first: cuteafd_loader_placement::placement::planner::Phase::DraftLoad,
            last: cuteafd_loader_placement::placement::planner::Phase::Growth,
        },
    };
    let resident_weights = cuteafd_loader_placement::placement::ResidentWeights(arena.layout.bytes() as u64);
    let mut costs = Vec::new();
    let mut packing = Vec::new();
    if let Some(fp8) = &layout.fp8_scratch {
        let bytes = fp8
            .shapes
            .iter()
            .map(|shape| {
                scratch(DraftScratch::Fp8 {
                    rows: fp8.rows,
                    k: usize::try_from(shape.k)?,
                    n: usize::try_from(shape.n)?,
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0)
            .max(256) as u64;
        let cost = MemoryReservation {
            name: "draft.fp8_scratch".into(),
            bytes,
        };
        costs.push(cost.clone());
        packing.push(cost);
    }
    if layout.weights.max_load_staging > 0 {
        packing.push(MemoryReservation {
            name: "loading.draft_source_matrix".into(),
            bytes: layout.weights.max_load_staging,
        });
    } else {
        packing.clear();
    }
    let mut reserve = |name: String, dims: &[usize]| -> Result<()> {
        costs.push(MemoryReservation {
            bytes: allocation_bytes(&name, dims)?,
            name,
        });
        Ok(())
    };
    for layer in 0..cfg.layers {
        for kind in ["k", "v"] {
            reserve(
                format!("draft.layer{layer}.{kind}_ring"),
                &[slots, RING, capacity.kv_cache.plane_record_bytes(cfg.kv_heads, cfg.head_dim)],
            )?;
        }
    }
    for (name, dims) in [
        ("taps", vec![TAP_ROWS, taps, 2]),
        ("fused", vec![TAP_ROWS, h, 2]),
        ("fused_norm", vec![TAP_ROWS, h, 2]),
        ("context_kv", vec![TAP_ROWS, 2, kv, 2]),
        ("context_positions", vec![TAP_ROWS, 8]),
        ("context_slots", vec![TAP_ROWS, 4]),
    ] {
        reserve(format!("draft.{name}"), &dims)?;
    }
    let rows = capacity.block_rows;
    let drafted = max_sequences
        .checked_mul(cfg.block - 1)
        .context("DFlash candidate rows")?;
    for (name, dims) in [
        ("head_workspace", vec![VOCABULARY_HEAD_WORKSPACE]),
        ("h", vec![rows, h, 2]),
        ("n", vec![rows, h, 2]),
        ("qkv", vec![rows, qkv, 2]),
        ("q", vec![rows, attention, 2]),
        ("k", vec![rows, kv, 2]),
        ("v", vec![rows, kv, 2]),
        ("attn", vec![rows, attention, 2]),
        ("delta", vec![rows, h, 2]),
        ("gate_up", vec![rows, 2, inter, 2]),
        ("act", vec![rows, inter, 2]),
        ("logits", vec![rows, cfg.vocab, 4]),
        ("unary", vec![drafted, 16, 4]),
        ("candidates", vec![drafted, 16, 4]),
        ("positions", vec![rows, 8]),
        ("tables", vec![3, max_sequences, 4]),
        ("ids", vec![rows, 4]),
        (
            "attention_workspace",
            vec![scratch(DraftScratch::Attention {
                sequences: max_sequences,
                heads: cfg.heads,
                kv_heads: cfg.kv_heads,
                block: cfg.block,
                keys: RING.checked_add(cfg.block).context("DFlash key extent")?,
            })?],
        ),
        (
            "topk_workspace",
            vec![if rank == 0 { scratch(DraftScratch::Topk { rows: drafted })? } else { 0 }],
        ),
    ] {
        if rank == 0 || !matches!(name, "head_workspace" | "logits" | "unary" | "candidates" | "topk_workspace") {
            reserve(format!("draft.workspace.{name}"), &dims)?;
        }
    }
    if ranks == 2 {
        reserve("draft.workspace.reduced".into(), &[rows, h, 2])?;
    }
    drop(reserve);
    costs
        .iter()
        .try_fold(0u64, |sum, r| sum.checked_add(r.bytes))
        .context("DFlash reservation sum")?;
    // Every steady owner above is its own device allocation, so each rounds an
    // SM120 backing on its own. Charge that slack once, outside every payload
    // (the rings and workspaces above 1 MiB plus the FP8 scratch).
    let tail = cuteafd_loader_placement::placement::planner::independent_backing_slack(costs.iter().map(|cost| cost.bytes))
        .context("DFlash backing granularity")?;
    costs.push(MemoryReservation { name: "draft.backing.tail".into(), bytes: tail });
    Ok(DraftReservations {
        arena,
        resident_weights,
        steady: costs,
        packing,
    })
}

pub fn workspace_scratch(
    cfg: &MimoV2Config,
    ranks: usize,
    rank: usize,
    decode: bool,
    capacity: MimoDecodeCapacity,
    kv: MimoKvFormats,
    fp8_output: bool,
    mut query: impl FnMut(&str) -> Result<u64>,
) -> Result<u64> {
    ensure!(
        [1, 2].contains(&ranks) && rank < ranks,
        "invalid MiMo workspace rank {rank}/{ranks}"
    );
    let family = cfg.program_family()?;
    let split_family = cfg.head_split(ranks)?.program_family()?;
    let lead = rank == 0;
    let mut scratch = query(&format!("{family}_router_scores"))?;
    let families: &[&str] = match (ranks, lead) {
        (1, _) => &[family],
        (_, true) => &[family, split_family],
        (_, false) => &[split_family],
    };
    let (cap, mode) = if decode {
        (capacity.program_cap(), "decode")
    } else {
        ("m4096", "prefill")
    };
    for family in families {
        let swa = kv.record_layout(super::MimoAttention::Sliding).program_tag();
        let kv = kv.record_layout(super::MimoAttention::Full).program_tag();
        for name in [
            format!("{family}_full_qkv_projection_{cap}"),
            format!("{family}_swa_qkv_projection_{cap}"),
            format!("{family}_full_qkv_post{kv}"),
            format!("{family}_swa_qkv_post{swa}"),
            format!("{family}_full_attention{kv}_{mode}_{cap}"),
            format!("{family}_swa_attention{swa}_{mode}_{cap}"),
            format!("{family}_ffn_{cap}"),
        ] {
            scratch = scratch.max(query(&name)?);
        }
        if fp8_output {
            scratch = scratch.max(query(&format!("{family}_o_w8_{cap}"))?);
        }
    }
    Ok(scratch)
}

/// Every decode-route program a launch over `families` (the geometry's own, plus the
/// head-split share's on TP2) runs at the boot capacity `decode`: both qkv producers, both
/// attention kinds at the selected record tags, the dense FFN, and each selected o_proj
/// sibling (`bf16_output` / `fp8_output`). `m64` names the shipping programs, `m128` the
/// wide exports (#438). The engine launches exactly these for decode and verify steps.
pub fn decode_programs(families: &[&str], kv: MimoKvFormats, decode: MimoDecodeCapacity,
    bf16_output: bool, fp8_output: bool) -> Vec<String> {
    let cap = decode.program_cap();
    let full = kv.record_layout(super::MimoAttention::Full).program_tag();
    let swa = kv.record_layout(super::MimoAttention::Sliding).program_tag();
    let mut names = Vec::new();
    for family in families {
        names.extend([
            format!("{family}_full_qkv_projection_{cap}"),
            format!("{family}_swa_qkv_projection_{cap}"),
            format!("{family}_full_attention{full}_decode_{cap}"),
            format!("{family}_swa_attention{swa}_decode_{cap}"),
            format!("{family}_ffn_{cap}"),
        ]);
        if bf16_output { names.push(format!("{family}_o_{cap}")); }
        if fp8_output { names.push(format!("{family}_o_w8_{cap}")); }
    }
    names
}

/// Peer exchange slots follow the same lanes as the selected expert backend.
pub fn peer_slots(waves: usize) -> usize { 4 + 4 * waves }

pub fn peer_slot_bytes(rows: usize, waves: usize, hidden: usize, capacity: MimoDecodeCapacity) -> Result<Vec<usize>> {
    let bytes = |rows| usize::try_from(allocation_bytes("MiMo peer slot", &[rows, hidden, 2])?)
        .context("MiMo peer slot exceeds process size");
    let decode = bytes(capacity.rows())?;
    let prefill = bytes(capacity.prefill_extent(rows))?;
    Ok(std::iter::repeat_n(decode, 4).chain(std::iter::repeat_n(prefill, 4 * waves)).collect())
}

pub fn spark_intake_probe_bytes(spark: bool, configured: Option<&str>) -> Result<u64> {
    if !spark { return Ok(0); }
    match configured {
        None | Some("auto" | "gpu") => Ok(64 << 20),
        Some("host" | "pinned") => Ok(0),
        Some(other) => anyhow::bail!("CUTEAFD_SPARK_INTAKE={other:?} is not auto, gpu, pinned or host"),
    }
}

pub fn attention_workspace_geometry(rank: usize, ranks: usize, decode: bool,
    all_target_layers_split: bool) -> super::MimoAttentionWorkspace {
    match (rank, ranks, decode, all_target_layers_split) {
        (1, 2, _, _) | (0, 2, false, true) => super::MimoAttentionWorkspace::PartitionedHeads { ranks: 2 },
        _ => super::MimoAttentionWorkspace::Global,
    }
}

pub fn workspace_options(cfg: &MimoV2Config, ranks: usize, rank: usize, rows: usize,
    context: usize, lanes: usize, spark: bool, expert_input: super::MimoExpertInput, kv: MimoKvFormats, mtp: usize,
    output: MimoPrefillOutput, fp8_output: bool, capacity: MimoDecodeCapacity,
    mut query: impl FnMut(&str) -> Result<u64>) -> Result<Vec<(String, super::MimoWorkspaceOptions)>> {
    workspace_shapes(rows, rank == 0, spark, lanes, output, mtp, capacity).into_iter()
        .map(|(name, decode, rows, with_head)| Ok((name.into(), super::MimoWorkspaceOptions {
            rows: rows as u64, waves: if decode { 1 } else { lanes as u64 }, decode, lead: rank == 0, with_head, spark: spark && rank == 0, expert_input,
            max_context: context as u64, pool_pages: 0, kv_cache: kv,
            attention: attention_workspace_geometry(rank, ranks, decode, true), prefill_output: output,
            native_scratch_bytes: workspace_scratch(cfg, ranks, rank, decode, capacity, kv, fp8_output, &mut query)?,
            head_workspace_bytes: 4 << 20,
        }))).collect()
}

/// Immutable endpoints: decode is one sequential wave of the boot decode capacity;
/// prefill keeps the selected unit capacity and the shared transport's full ring depth.
pub fn spark_endpoints(rows: usize, input: super::MimoExpertInput, capacity: MimoDecodeCapacity)
    -> Result<[cuteafd_core::SparkEndpoint; 2]> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    let decode = u32::try_from(capacity.rows())?;
    let decode_ingress = if input.bf16(true) { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
    let prefill_ingress = if input.bf16(false) { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 };
    Ok([SparkEndpoint { capacity: decode, ingress: decode_ingress, ring_depth: Some(1), partial_reply_bytes: None },
        SparkEndpoint { capacity: u32::try_from(capacity.prefill_extent(rows))?, ingress: prefill_ingress, ring_depth: None, partial_reply_bytes: None }])
}

#[allow(clippy::too_many_arguments)]
pub fn transport_reservations(cfg: &MimoV2Config, ranks: usize, rank: usize,
    rows: usize, lanes: usize, spark_ranks: usize, format: cuteafd_core::SparkReplyFormat,
    capacity: MimoDecodeCapacity) -> Result<Vec<MemoryReservation>> {
    let mut costs = Vec::new();
    if ranks == 2 {
        // Raw ledger and profile only. The contract prices each request separately,
        // including optional progress storage and the driver backing.
        let sizes = peer_slot_bytes(rows, lanes, cfg.hidden, capacity)?;
        let requests = cuteafd_loader_placement::serving_capacity::peer_storage::peer_exchange_requests(&sizes, false)?;
        let (control, receives) = requests.split_last().context("MiMo peer control")?;
        costs.push(MemoryReservation { name: "transport.peer_receive_slots".into(),
            bytes: receives.iter().try_fold(0u64, |sum, &bytes|
                sum.checked_add(bytes).context("MiMo peer receive slots overflow"))? });
        costs.push(MemoryReservation { name: "transport.peer_control".into(), bytes: control + 256 });
    }
    if rank == 0 && spark_ranks > 0 {
        use cuteafd_core::serving_capacity::spark_intake_allocation_bytes;
        use cuteafd_loader_placement::{serving_capacity::prefill_return_bytes_with_format, serving_capacity::spark_intake_bytes};
        let decode_rows = capacity.rows() as u64;
        let prefill_rows = capacity.prefill_extent(rows) as u64;
        costs.push(MemoryReservation { name: "transport.spark_intake_planes".into(),
            bytes: prefill_return_bytes_with_format(lanes as u64, prefill_rows,
                spark_ranks as u64, cfg.hidden as u64, format)?
                .checked_add(spark_intake_bytes(1, spark_ranks as u64, decode_rows, cfg.hidden as u64))
                .context("MiMo intake planes overflow")? });
        // One whole-rank plane allocation per rank and plane, each rounding an
        // SM120 backing on its own. Planes at or under the shared-request size share
        // driver blocks and carry no attributable slack: the `_m64` decode planes stay
        // there, but a wide (`_m128`) BF16 decode plane of a 6144-wide model does not.
        let planes = spark_intake_allocation_bytes(
            lanes as u64 * prefill_rows * cfg.hidden as u64 * 2)?;
        let decode_planes = spark_intake_allocation_bytes(decode_rows * cfg.hidden as u64 * 2)?;
        let tail = cuteafd_loader_placement::placement::planner::independent_backing_slack(
            std::iter::repeat_n(planes, spark_ranks).chain(std::iter::repeat_n(decode_planes, spark_ranks)))
            .context("MiMo intake backing granularity")?;
        costs.push(MemoryReservation { name: "transport.spark_intake_planes.tail".into(), bytes: tail });
    }
    Ok(costs)
}

/// Splits one rank's single physical `mimo/prefix-marks` dma-buf exportable arena
/// (`dmabuf_overalloc_bytes((slots * (target_mark + draft_mark)).max(256), 4096)`) into
/// `(exact_mark_arena, dflash_context_marks)`.
///
/// Computing the combined physical arena charge once and assigning the exact marginal delta
/// `combined - target_only` to `dflash_context_marks` guarantees
/// `exact_mark_arena + dflash_context_marks == combined` byte-for-byte for every arbitrary
/// `(slots, target_mark, draft_mark)`, including non-4 KiB-multiple `slots * target_mark` /
/// `slots * draft_mark` and tiny `< 256` B geometries.
pub fn mimo_mark_arena_split(target_mark: u64, draft_mark: u64, slots: u64) -> Result<(u64, u64)> {
    if slots == 0 || (target_mark == 0 && draft_mark == 0) {
        return Ok((0, 0));
    }
    let total_mark = target_mark
        .checked_add(draft_mark)
        .context("MiMo combined mark bytes overflow")?;
    let combined_logical = total_mark
        .checked_mul(slots)
        .context("MiMo combined prefix marks overflow")?
        .max(256);
    let combined = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
        usize::try_from(combined_logical).context("MiMo combined prefix marks exceed usize")?,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
    )
    .context("MiMo combined prefix marks dma-buf alignment failed")? as u64;
    let target_only = if target_mark == 0 {
        0
    } else {
        let target_logical = target_mark
            .checked_mul(slots)
            .context("MiMo target prefix marks overflow")?
            .max(256);
        cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
            usize::try_from(target_logical).context("MiMo target prefix marks exceed usize")?,
            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
        )
        .context("MiMo target prefix marks dma-buf alignment failed")? as u64
    };
    let draft_share = combined
        .checked_sub(target_only)
        .context("MiMo draft prefix marks underflow")?;
    Ok((target_only, draft_share))
}

pub fn draft_prefix_reservations(
    enabled: bool,
    target_mark: u64,
    draft_mark: u64,
    slots: u64,
    rings: u64,
) -> Result<Vec<MemoryReservation>> {
    if !enabled { return Ok(Vec::new()); }
    // Draft marks live inside the per-rank `dmabuf_exportable` mark arena (`mimo/prefix-marks`);
    // charge the combined arena once and attribute its exact marginal bytes above the target-only
    // base to `prefix.dflash_context_marks` so `exact_mark_arena + dflash_context_marks` equals
    // `dmabuf_overalloc_bytes((slots * (target + draft)).max(256), 4096)` for every geometry.
    let (_, marks_bytes) = mimo_mark_arena_split(target_mark, draft_mark, slots)?;
    let floors_logical = rings.checked_mul(8).context("DFlash ring metadata overflow")?;
    // `mimo/prefix-draft-floors` is its own `Allocation::dmabuf_exportable` on rank 0 (`rings > 0`).
    let floors_bytes = if floors_logical == 0 {
        0
    } else {
        cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
            usize::try_from(floors_logical).context("DFlash ring metadata exceeds usize")?,
            cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
        )
        .context("DFlash ring metadata dma-buf alignment failed")? as u64
    };
    Ok(vec![
        MemoryReservation { name: "prefix.dflash_context_marks".into(), bytes: marks_bytes },
        MemoryReservation { name: "prefix.dflash_valid_floor_transfer".into(), bytes: floors_bytes },
    ])
}

/// Pure counterparts of the handwritten draft kernels' workspace queries.
/// SM count is physical, not the planner's memory-cap override.
pub fn draft_scratch_bytes(shape: DraftScratch, sm_count: usize) -> Result<usize> {
    let align = |n: usize| n.div_ceil(256) * 256;
    Ok(match shape {
        DraftScratch::Fp8 { rows, k, n } => {
            ensure!(sm_count > 0 && n >= 16 && k >= 128, "invalid FP8 scratch geometry");
            let tiles = n / 16;
            let kbs = k / 128;
            let wanted = (sm_count * 16).div_ceil(tiles).clamp(1, kbs);
            let splits = kbs.div_ceil(kbs.div_ceil(wanted));
            align(2 * 64 * 4) + align(k.div_ceil(256) * 64 * 4) + align(k * 64 * 2)
                + if splits > 1 { align(splits * rows.min(64) * n * 4) } else { 0 }
        }
        DraftScratch::Attention { sequences, heads, kv_heads, block, keys } => {
            ensure!(kv_heads > 0 && heads > 0 && heads % kv_heads == 0, "invalid draft attention geometry");
            let queries = (heads / kv_heads).checked_mul(block).context("draft query extent")?;
            usize::try_from(cuteafd_loader_placement::serving_capacity::draft_attention_workspace_bytes(
                sequences as u64, kv_heads as u64, queries.div_ceil(32) as u64, keys as u64,
                128, sm_count as u64)?)?
        }
        DraftScratch::Topk { rows } => usize::try_from(tensor_bytes("DFlash topk scratch", &[rows, 64, 16, 8])?)?,
    })
}

/// Still-lazy coordinator host owners, shared by live and offline admission.
/// Intake/egress and synchronous staging are safe upper bounds; table extents
/// use the same checked layouts the engine allocates.
pub fn future_host_workspaces(cfg: &MimoV2Config, rows: usize, waves: usize, ranks: usize,
    pool_tokens: u64, context: usize, spark_ranks: usize, expert_input: super::MimoExpertInput,
    kv: MimoKvFormats, output: MimoPrefillOutput, serving: bool,
    diagnostic_rows: usize, diagnostic_layers: usize, rings: usize, prefill_span_rows: usize,
    capacity: MimoDecodeCapacity) -> Result<Vec<(String, u64)>> {
    super::bms::prefill_span_rows(prefill_span_rows, rows)?;
    let seal_banks = kv.full.bms_layout().map(|_| super::bms::MimoSealBanks::new(rings, prefill_span_rows)).transpose()?;
    let mut demands = vec![("mimo/mtp-staging".into(), 1 << 20)];
    let mut sync = 64u64 << 20; // embedding loader's pinned chunk / synchronous copy upper bound
    for rank in 0..ranks {
        for (name, mut options) in workspace_options(cfg, ranks, rank, rows, context, waves,
            spark_ranks > 0, expert_input, kv, 0, output, false, capacity, |_| Ok(0))? {
            options.pool_pages = pool_tokens.div_ceil(64);
            let layout = super::MimoWorkspaceLayout::new(cfg, options)?;
            let label = format!("mimo/owner-{rank}/{name}");
            demands.push((format!("{label}.ordered-tables"), layout.ordered_host_bytes(options.waves)?));
            sync = sync.max(layout.page_table).max(layout.step_inputs).max(layout.ids);
        }
        // One retained pinned source for each separately reserved call/commit view.
        // This is independent of wave count and layer count.
        if let Some(banks) = seal_banks {
            demands.push((format!("mimo/owner-{rank}/bms-seal-upload.prefill"), banks.prefill_bytes));
            demands.push((format!("mimo/owner-{rank}/bms-seal-upload.commit"), banks.commit_bytes));
        }
    }
    demands.push(("mimo/staging/sync-h2d-upper-bound".into(), sync));
    if diagnostic_layers > 0 {
        demands.push(("mimo/router-diagnostics".into(), tensor_bytes("MiMo route checks",
            &[diagnostic_rows.max(1), cfg.topk, 8, ranks, diagnostic_layers])?));
    }
    if serving {
        let rows = capacity.rows();
        let mask = allocation_bytes("MiMo sampling mask", &[rows, cfg.vocab_size.div_ceil(32), 4])?;
        demands.push(("mimo/sampling".into(), mask.checked_add(rows as u64 * (64 + 5 * 4 + 12))
            .context("MiMo sampling host overflow")?));
    }
    if spark_ranks > 0 {
        use cuteafd_core::{ExpertGeometry, SparkRings};
        let geometry = ExpertGeometry { hidden: u32::try_from(cfg.hidden)?, experts: u32::try_from(cfg.experts)?,
            topk: u32::try_from(cfg.topk)?, intermediate: u32::try_from(cfg.moe_intermediate)?, layers: u32::try_from(cfg.layers)?,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        let endpoints = spark_endpoints(rows, expert_input, capacity)?;
        let mut ring = 0usize;
        let mut prefix = 0usize;
        let base = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        for endpoint in endpoints {
            let (request, response) = endpoint.wire_bytes(geometry).context("MiMo host wire overflow")?;
            let rings = SparkRings { max_frame_bytes: (64 << 20).max(request).max(response), ..base };
            ring = ring.checked_add(endpoint.ring_bytes(geometry, rings).context("MiMo host rings overflow")?)
                .context("MiMo host rings overflow")?;
            prefix = prefix.checked_add(endpoint.response_prefix_bytes().context("MiMo response prefix")?)
                .context("MiMo response prefixes overflow")?;
        }
        demands.push(("mimo/transport/rdma-rings".into(), tensor_bytes("MiMo coordinator rings", &[ring, spark_ranks])?));
        demands.push(("mimo/transport/response-prefix".into(), tensor_bytes("MiMo response metadata", &[prefix, spark_ranks])?));
        let decode_rows = endpoints[0].capacity as usize;
        let prefill_rows = endpoints[1].capacity as usize;
        let intake_rows = prefill_rows.checked_mul(waves).and_then(|n| n.checked_add(decode_rows))
            .context("MiMo host intake rows overflow")?;
        demands.push(("mimo/spark-intake-upper-bound".into(), tensor_bytes("MiMo host intake", &[intake_rows, cfg.hidden, 2, spark_ranks])?));
        let request_bytes = |rows: usize, decode: bool| -> Result<usize> {
            Ok(geometry.compact_wire_bytes(u32::try_from(rows)?, expert_input.bf16(decode))
                .context("MiMo registered egress geometry overflow")?.0)
        };
        let decode_egress = request_bytes(decode_rows, true)?;
        let egress = request_bytes(prefill_rows, false)?.checked_mul(waves)
            .and_then(|n| n.checked_add(decode_egress))
            .context("MiMo registered egress slots overflow")?;
        demands.push(("mimo/transport/egress".into(), egress as u64));
    }
    Ok(demands)
}

pub fn sampling_wave_bytes(capacity: usize, vocab: usize) -> usize {
    capacity * (64 + 64 + 2 * vocab.div_ceil(32) * 4 + 2048 * 4 + 256 * 12 + 8 * 4)
}
pub fn sampling_reservations(vocab: usize, capacity: MimoDecodeCapacity) -> Result<Vec<MemoryReservation>> {
    let rows = capacity.rows();
    Ok(vec![MemoryReservation { name: "sampling.selector_output".into(), bytes: rows as u64 * 12 },
        MemoryReservation { name: "sampling.target_wave".into(), bytes: sampling_wave_bytes(rows, vocab) as u64 }])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #438: every per-row decode owner follows the boot capacity a resolved `DECODE_ROWS`
    /// selects (64 -> `_m64`; 65, 96 and 128 -> `_m128`): the decode workspace, its native
    /// scratch query names, the peer and Spark decode slots, the intake plane and the sampler.
    /// Prefill shapes never change.
    #[test]
    fn decode_owners_follow_the_boot_capacity() {
        let cfg = MimoV2Config::from_hf(&cuteafd_loader_plan::plan::testing::mimo_pro_config()).unwrap();
        let kv = MimoKvFormats::default();
        let hidden = cfg.hidden;
        let mut shipping = None;
        for (requested, rows, cap) in [(64usize, 64usize, "m64"), (65, 128, "m128"), (96, 128, "m128"), (128, 128, "m128")] {
            let capacity = MimoDecodeCapacity::for_rows(requested).unwrap();
            assert_eq!((capacity.rows(), capacity.program_cap()), (rows, cap), "{requested}");
            for ranks in [1, 2] {
                for rank in 0..ranks {
                    let mut queried = Vec::new();
                    let workspaces = workspace_options(&cfg, ranks, rank, 4096, 32768, 2, rank == 0,
                        super::super::MimoExpertInput::Fp8, kv, 0, MimoPrefillOutput::LastRow, true, capacity,
                        |name| { queried.push(name.to_string()); Ok(1 << 20) }).unwrap();
                    let decode = workspaces.iter().find(|(name, _)| name == "decode").unwrap().1;
                    let prefill = workspaces.iter().find(|(name, _)| name == "prefill").unwrap().1;
                    assert_eq!((decode.rows, decode.waves, decode.decode), (rows as u64, 1, true));
                    assert_eq!((prefill.rows, prefill.decode), (4096, false));
                    let decode_names = queried.iter().filter(|name| name.contains("_decode_") || name.ends_with(&format!("_{cap}")))
                        .collect::<Vec<_>>();
                    assert!(!decode_names.is_empty());
                    assert!(decode_names.iter().all(|name| name.ends_with(&format!("_{cap}"))), "{requested}: {decode_names:?}");
                    for stem in ["ffn", "o_w8", "full_qkv_projection", "swa_qkv_projection"] {
                        assert!(queried.iter().any(|name| name.ends_with(&format!("_{stem}_{cap}"))), "{stem}_{cap}");
                    }
                }
            }
            assert_eq!(peer_slot_bytes(4096, 2, hidden, capacity).unwrap()[..4], [rows * hidden * 2; 4]);
            let [decode, prefill] = spark_endpoints(4096, super::super::MimoExpertInput::Fp8, capacity).unwrap();
            assert_eq!((decode.capacity, prefill.capacity), (rows as u32, 4096));
            let narrow = spark_endpoints(64, super::super::MimoExpertInput::Fp8, capacity).unwrap();
            assert_eq!(narrow[1].capacity, rows as u32, "prefill endpoints cover every verify row");
            // Narrow prefill (64-row units) under either capacity: the peer prefill slots, the
            // Spark prefill endpoint and the expert scratch share the runtime's one extent.
            assert_eq!(capacity.prefill_extent(64), rows as usize);
            assert_eq!(capacity.prefill_extent(4096), 4096);
            assert_eq!(peer_slot_bytes(64, 2, hidden, capacity).unwrap()[4..], [rows * hidden * 2; 8]);
            assert_eq!(narrow[1].capacity as usize, capacity.prefill_extent(64));
            let sampling = sampling_reservations(cfg.vocab_size, capacity).unwrap();
            assert_eq!(sampling[0].bytes, rows as u64 * 12);
            assert_eq!(sampling[1].bytes, sampling_wave_bytes(rows, cfg.vocab_size) as u64);
            let transport = transport_reservations(&cfg, 2, 0, 4096, 2, 6, cuteafd_core::SparkReplyFormat::Bf16, capacity).unwrap();
            let total = transport.iter().map(|r| r.bytes).sum::<u64>();
            match shipping {
                None => shipping = Some(total),
                Some(m64) => assert!(total > m64, "the m128 decode slots and plane grow transport"),
            }
            // The decode intake planes' own backing slack is in the tail: none at `_m64`
            // (planes under 1 MiB share driver blocks), one rounding per Spark rank at `_m128`.
            use cuteafd_loader_placement::placement::planner::independent_backing_slack;
            use cuteafd_core::serving_capacity::spark_intake_allocation_bytes;
            let tail = transport.iter().find(|r| r.name == "transport.spark_intake_planes.tail").unwrap().bytes;
            let prefill = spark_intake_allocation_bytes(2 * 4096 * hidden as u64 * 2).unwrap();
            let decode = spark_intake_allocation_bytes(rows as u64 * hidden as u64 * 2).unwrap();
            let prefill_only = independent_backing_slack(std::iter::repeat_n(prefill, 6)).unwrap();
            let decode_only = independent_backing_slack(std::iter::repeat_n(decode, 6)).unwrap();
            assert_eq!(tail, independent_backing_slack(std::iter::repeat_n(prefill, 6)
                .chain(std::iter::repeat_n(decode, 6))).unwrap());
            if rows == 64 {
                assert!(decode <= 1 << 20 && decode_only == 0 && tail == prefill_only, "{requested}");
            } else {
                assert!(decode > 1 << 20 && decode_only > 0 && tail > prefill_only, "{requested}: decode {decode}");
            }
        }
    }

    #[test]
    fn mimo_mark_arena_split_matches_combined_dmabuf_for_unaligned_and_tiny_geometries() {
        let align = cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN;
        let cases: &[(u64, u64, u64)] = &[
            // Zero-slot and zero-byte boundary cases
            (0, 1000, 500),
            (0, 0, 0),
            (4, 0, 0),
            // Tiny < 256 B geometries (floor applied to combined & target)
            (1, 32, 48),
            (2, 64, 60),
            (1, 200, 100),
            // Non-4 KiB-multiple S*T and S*D that share one 4 KiB page (previously overcharged by 4096 B)
            (1, 3000, 500),
            (3, 1400, 1400),
            (5, 830, 830),
            // Non-4 KiB-multiple S*T and S*D that cross a 4 KiB page boundary
            (1, 3000, 2000),
            (3, 5000, 2000),
            (7, 1777, 1333),
            // Exact 4 KiB target + unaligned draft (e.g. DFlash 8-byte floor word)
            (42, 256 << 20, (20 << 20) + 8),
            // Zero target with nonzero draft, and nonzero target with zero draft
            (3, 0, 100),
            (3, 0, 5000),
            (3, 100, 0),
            (3, 5000, 0),
        ];
        for &(slots, target, draft) in cases {
            let (exact_marks, draft_marks) = mimo_mark_arena_split(target, draft, slots).unwrap();
            let reservations = draft_prefix_reservations(true, target, draft, slots, 16).unwrap();
            assert_eq!(reservations[0].name, "prefix.dflash_context_marks");
            assert_eq!(reservations[0].bytes, draft_marks);
            let expected_combined = if slots == 0 || (target == 0 && draft == 0) {
                0
            } else {
                cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                    ((target + draft) * slots).max(256) as usize,
                    align,
                )
                .unwrap() as u64
            };
            assert_eq!(
                exact_marks + draft_marks,
                expected_combined,
                "slots={slots}, target={target}, draft={draft}: exact={exact_marks} + draft={draft_marks} != combined={expected_combined}"
            );
            let expected_target = if slots == 0 || target == 0 {
                0
            } else {
                cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                    (target * slots).max(256) as usize,
                    align,
                )
                .unwrap() as u64
            };
            assert_eq!(exact_marks, expected_target, "slots={slots}, target={target}, draft={draft}");
        }
        // Overflow refuses cleanly.
        assert!(mimo_mark_arena_split(u64::MAX, 1, 1).is_err());
        assert!(mimo_mark_arena_split(1024, 1024, u64::MAX).is_err());
        assert!(draft_prefix_reservations(true, 1024, 1024, u64::MAX, 16).is_err());
    }
}
