//! Dense hybrid Qwen admission. The executor supplies native packed sizes and
//! exported workspace costs; `admission` declares them as shared-planner facts.
use cuteafd_loader_io::qwen::HybridAttention;
use crate::families::qwen3_5::Qwen35Config;
use cuteafd_loader_placement::placement::*;
use anyhow::{ensure, Result};
use cuteafd_core::DType;

mod admission;
pub mod decode;
pub mod dual;
use decode::DecodeCapacity;
pub use admission::{DenseFacts, ServingFacts, admit, forecast_budgets, sampled_budgets};
#[cfg(any(test, feature = "bms-rht128-candidate"))]
#[doc(hidden)]
pub use admission::admit_bms_candidate;
#[cfg(any(test, feature = "dev-qwen-wide-golden"))]
#[doc(hidden)]
pub use admission::admit_wide_golden;

pub const PAGE_ROWS: u64 = 64;
const WHOLE: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
/// Native dense blocks keep whole-layer ownership on one or two RTX ranks.
pub use cuteafd_loader_placement::placement::executor_modes::QWEN3_5 as EXECUTOR;

/// Drafter-owned allocations, excluding the target embedding and vocabulary head.
#[derive(Debug, Clone, Default)]
pub struct DrafterBytes {
    pub owned: u64,
    pub weights: ResidentWeights,
    /// The independently retired runtime arena; payload stays separate for workspace subtraction.
    pub weight_arena: Option<(&'static str, u64)>,
    pub scratch: u64,
    /// Shared target-scratch floor required by native MTP programs (sizes target
    /// `planes[6]`, not a separate allocation).
    pub shared_scratch: u64,
    /// Exact target-family programs used by the native MTP block. Empty for dSpark.
    pub native_programs: Vec<String>,
    /// Per target-pool-page bytes of every shared-pool KV backing, one entry per
    /// cudaMalloc the drafter keeps: dSpark's two planes of every layer, or
    /// native MTP's records and hidden sidecars.
    pub pools: Vec<u64>,
    /// Exact device requests behind the retained draft workspace (pool-independent).
    pub workspace_requests: Vec<u64>,
    /// The paged draft page table, its own device request.
    pub page_table_bytes: u64,
    /// The pinned D2H landing row retained by the draft workspace.
    pub landing: u64,
    /// Pinned ordered-H2D staging retained per drafter destination from its
    /// first upload; sized to the destination's whole extent.
    pub staging: Vec<(&'static str, u64)>,
    /// All wanted checkpoint tensors coexist in the prefetch HashMap at DraftLoad.
    pub host_prefetch: u64,
    /// Block dSpark prepares a GEMM head; native MTP borrows the target projection.
    pub gemm_head: bool,
}

impl DrafterBytes {
    /// One 64-row full-context draft page: every shared-pool backing's bytes per target pool
    /// page (native MTP's records and hidden sidecar, dSpark's two planes of every layer), the
    /// host tier's draft-page slab.
    pub fn page_bytes(&self) -> u64 { self.pools.iter().sum() }

    /// Native MTP owns one dense block, bounded hidden/logit planes and pooled KV sidecars.
    pub fn native_mtp(checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint, cfg: &Qwen35Config,
        kv_cache: cuteafd_core::GqaRowKvLayout) -> anyhow::Result<Self> {
        use crate::{families::qwen3_5::weight_layout::mtp_arena, families::qwen3_5::weight_layout::DenseFormat};
        let format = if checkpoint.tensors.iter().any(|t|
            t.meta.name == "mtp.layers.0.mlp.gate_proj.weight" && t.meta.dtype == DType::F8E4M3) {
            DenseFormat::Fp8
        } else { DenseFormat::Bf16 };
        let arena = mtp_arena(checkpoint, cfg, format)?;
        Ok(Self { weight_arena: Some(("qwen3_5/mtp/gpu0", arena.bytes() as u64)),
            ..Self::native_mtp_payload(checkpoint, cfg, kv_cache)? })
    }

    pub fn native_mtp_payload(checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint, cfg: &Qwen35Config,
        kv_cache: cuteafd_core::GqaRowKvLayout) -> anyhow::Result<Self> {
        use anyhow::Context;
        ensure!(cfg.mtp_layers == 1, "dense MTP requires one checkpoint-native layer");
        let tensor = |name: &str| checkpoint.tensors.iter().find(|t| t.meta.name == name)
            .with_context(|| format!("dense MTP tensor missing: {name}"));
        let fp8 = tensor("mtp.layers.0.mlp.gate_proj.weight")?.meta.dtype == DType::F8E4M3;
        let mut groups = vec![vec!["input_layernorm.weight"], vec!["post_attention_layernorm.weight"],
            vec!["mlp.down_proj.weight"], vec!["mlp.gate_proj.weight", "mlp.up_proj.weight"],
            vec!["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"],
            vec!["self_attn.q_norm.weight"], vec!["self_attn.k_norm.weight"], vec!["self_attn.o_proj.weight"]];
        let mut owned = 0u64;
        for group in groups.drain(..) {
            let projection = group[0].starts_with("mlp.") || matches!(group[0], "self_attn.q_proj.weight" | "self_attn.o_proj.weight");
            let mut bytes = 0;
            let mut scales = 0;
            for name in group {
                let full = format!("mtp.layers.0.{name}");
                let value = &tensor(&full)?.meta;
                ensure!(value.dtype == if fp8 && projection { DType::F8E4M3 } else { DType::Bf16 },
                    "{full}: unsupported native MTP dtype");
                bytes += value.byte_length;
                if fp8 && projection {
                    let scale = &tensor(&format!("{full}_scale_inv"))?.meta;
                    ensure!(matches!(scale.dtype, DType::Bf16 | DType::F32), "{full}: unsupported scale dtype");
                    scales += scale.byte_length * if scale.dtype == DType::Bf16 { 2 } else { 1 };
                }
            }
            owned += bytes.max(256);
            if fp8 && projection { owned += scales.max(256); }
        }
        for (name, shape) in [("fc", vec![cfg.hidden, 2 * cfg.hidden]), ("norm", vec![cfg.hidden]),
            ("pre_fc_norm_hidden", vec![cfg.hidden]), ("pre_fc_norm_embedding", vec![cfg.hidden])] {
            let full = format!("mtp.{name}.weight");
            let value = &tensor(&full)?.meta;
            ensure!(value.dtype == DType::Bf16 && value.shape == shape, "{full}: native MTP shape/dtype differs");
            owned += value.byte_length.max(256);
        }
        let weights = ResidentWeights(owned);
        // The MTP workspace is three device rows (concat, hidden, logits), and
        // the independent greedy selector owns one ID/status/log-probability
        // row; every one is its own cudaMalloc in `Mtp::load`.
        let workspace_requests = vec![((64 * 2) * cfg.hidden * 2) as u64,
            (4096 * cfg.hidden * 2) as u64, (64 * cfg.vocab * 4) as u64, 12];
        owned += workspace_requests.iter().sum::<u64>();
        let record = kv_cache.record_bytes(cfg.kv_heads, cfg.head_dim);
        Ok(Self { owned, weights, weight_arena: None, scratch: 0, shared_scratch: 0, native_programs: vec![],
            pools: vec![(64 * record) as u64, (cfg.hidden * 2) as u64],
            workspace_requests, page_table_bytes: 0, landing: 0, staging: vec![],
            host_prefetch: 0, gemm_head: false })
    }

    pub fn block_dspark(snapshot: &std::path::Path, config: &serde_json::Value, slots: usize, sms: u64, context: usize,
        kv_cache: cuteafd_core::GqaPlaneKvLayout)
        -> anyhow::Result<Self> {
        use cuteafd_loader_plan::{draft_representation::block_dspark_paged_resident_bytes, draft_representation::GlmDraftRepresentation};
        let model = cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::from_json(config)?;
        ensure!(model.window.is_none(), "dense dSpark requires full-context cache");
        let storage = cuteafd_loader_plan::formats::block_dspark::DraftStorage::Paged { context_limit: context, window: None };
        let layout = model.paged_cache_layout(storage, slots, PAGE_ROWS as usize, kv_cache)?;
        let residency = block_dspark_paged_resident_bytes(config, slots, slots, sms,
            GlmDraftRepresentation::Bf16Only, 0, storage, PAGE_ROWS as usize, kv_cache)?;
        let host_prefetch = cuteafd_loader_io::read_safetensors_metadata(&snapshot.join("model.safetensors"))?.iter()
            .filter(|tensor| tensor.name != "embed_tokens.weight" && tensor.name != "lm_head.weight")
            .try_fold(0u64, |bytes, tensor| bytes.checked_add(tensor.byte_length))
            .ok_or_else(|| anyhow::anyhow!("drafter prefetch bytes overflow"))?;
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("qwen3_5/dspark/gpu0",
            cuteafd_loader_plan::formats::block_dspark::block_dspark_arena_requests(snapshot, GlmDraftRepresentation::Bf16Only)?)?;
        ensure!(arena.payload_bytes() as u64 == residency.weights.0, "dense dSpark arena differs from weight payload");
        // Every retained device owner behind the shared inventory, in the order
        // the live drafter allocates it. The sum is asserted against the shared
        // residency formula so the plan and the executor cannot drift.
        let requests = dspark_requests(&model, slots)?;
        let workspace: u64 = requests.iter().try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .ok_or_else(|| anyhow::anyhow!("draft workspace request overflow"))?;
        let ring = layout.layer_bytes.first().copied().unwrap_or(0) as u64 / 2;
        let pools = vec![ring; layout.layer_bytes.len().checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("draft ring count overflow"))?];
        ensure!(pools.iter().try_fold(0u64, |sum, &unit| sum.checked_add(unit)) == Some(layout.full_bytes),
            "dense dSpark rings differ from the shared pool extent");
        let rows = slots.checked_mul(model.block).ok_or_else(|| anyhow::anyhow!("draft row overflow"))? as u64;
        let tables = layout.page_table_bytes.max(256);
        let total = residency.owned.checked_sub(residency.weights.0)
            .and_then(|bytes| bytes.checked_sub(layout.full_bytes))
            .ok_or_else(|| anyhow::anyhow!("draft inventory underflow"))?;
        ensure!(workspace.checked_add(tables) == Some(total),
            "dense dSpark workspace differs from the shared residency inventory");
        Ok(Self { owned: residency.owned.checked_sub(layout.full_bytes).ok_or_else(|| anyhow::anyhow!("draft inventory underflow"))?,
            weights: residency.weights, weight_arena: Some(("qwen3_5/dspark/gpu0", arena.bytes() as u64)),
            scratch: residency.scratch, shared_scratch: 0, native_programs: vec![], pools,
            workspace_requests: requests, page_table_bytes: tables, landing: rows * 8,
            // The serving draft path uploads these destinations through
            // copy_h2d_ordered, which sizes each retained pinned staging to
            // dst.bytes on its first upload.
            staging: vec![("draft.staging.page-table", tables), ("draft.staging.positions", rows * 8),
                ("draft.staging.tables", 3 * slots as u64 * 4), ("draft.staging.anchors", slots as u64 * 4),
                ("draft.staging.context-positions", 2048 * 8),
                ("draft.staging.context-slots", 2048 * 4),
                ("draft.staging.h", rows * model.hidden as u64 * 2),
                ("draft.staging.taps", 2048 * model.taps.len() as u64 * model.hidden as u64 * 2)],
            host_prefetch, gemm_head: true })
    }
}

/// The retained draft workspace requests, exactly as `DsparkDrafter::load_paged_with`
/// and `DsparkDrafter::workspace` allocate them. The paged page table is a
/// separate owner and not part of this list.
fn dspark_requests(model: &cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig, slots: usize) -> anyhow::Result<Vec<u64>> {
    const TAP_ROWS: u64 = 2048;
    let (h, inter) = (model.hidden as u64, model.intermediate as u64);
    let q = (model.heads * model.head_dim) as u64;
    let kv = (model.kv_heads * model.head_dim) as u64;
    let taps = model.taps.len() as u64;
    let rows = (slots as u64).checked_mul(model.block as u64).ok_or_else(|| anyhow::anyhow!("draft row overflow"))?;
    let sequences = slots as u64;
    let overflow = || anyhow::anyhow!("draft workspace overflow");
    let term = |a: u64, b: u64, c: u64| a.checked_mul(b).and_then(|n| n.checked_mul(c))
        .map(|bytes| bytes.max(256)).ok_or_else(overflow);
    let mut requests = vec![HEAD_WORKSPACE as u64];
    // The TAP_ROWS context-update buffers allocated with the drafter.
    for bytes in [term(TAP_ROWS, taps * h, 2)?, term(TAP_ROWS, h, 2)?, term(TAP_ROWS, h, 2)?,
        term(TAP_ROWS, 2 * kv, 2)?, term(TAP_ROWS, 8, 1)?, term(TAP_ROWS, 4, 1)?] {
        requests.push(bytes);
    }
    // The `workspace()` allocation order, each owner `.max(256)`.
    for bytes in [term(rows, h, 2)?, term(rows, h, 2)?, term(rows, q + 2 * kv, 2)?, term(rows, q, 2)?,
        term(rows, kv, 2)?, term(rows, kv, 2)?, term(rows, q, 2)?, term(rows, h, 2)?, term(rows, 2 * inter, 2)?,
        term(rows, inter, 2)?, term(rows, model.vocab as u64, 4)?, term(sequences, 4, 1)?, term(rows, 4, 1)?,
        term(rows, 4, 1)?, term(rows, 4, 1)?, term(rows, 8, 1)?, term(sequences, 12, 1)?] {
        requests.push(bytes);
    }
    requests.push(sequences.checked_mul(296 * 8).and_then(|n| n.checked_add(rows * 4))
        .map(|bytes| bytes.max(256)).ok_or_else(overflow)?);
    Ok(requests)
}

/// Geometry shared by offline admission and the live exact-prefix adapter: target pages, GDN
/// marks and the drafter's full-context pages.
pub fn host_prefix_geometry(cfg: &Qwen35Config, record_bytes: u64, mark_bytes: u64, drafter: Option<&DrafterBytes>)
    -> cuteafd_core::prefix::HostCacheGeometry {
    let full = cfg.attention.iter().filter(|&&kind| kind == HybridAttention::Full).count() as u64;
    cuteafd_core::prefix::HostCacheGeometry { unit_rows: PAGE_ROWS,
        page_bytes: PAGE_ROWS * full * record_bytes, mark_bytes, draft_bytes: 0,
        draft_page_bytes: drafter.map_or(0, DrafterBytes::page_bytes) }
}

/// [`host_prefix_geometry`] using the physical layout's page stride (including BMS block headers).
pub fn host_prefix_geometry_for_kv(cfg: &Qwen35Config, kv: cuteafd_core::GqaRowServingLayout,
    mark_bytes: u64, drafter: Option<&DrafterBytes>) -> cuteafd_core::prefix::HostCacheGeometry {
    cuteafd_core::prefix::HostCacheGeometry { unit_rows: PAGE_ROWS,
        page_bytes: cfg.full_kv_page_bytes(kv, PAGE_ROWS as usize) as u64, mark_bytes, draft_bytes: 0,
        draft_page_bytes: drafter.map_or(0, DrafterBytes::page_bytes) }
}

/// True iff `cfg` matches the dense `qwen3_5` 9B per-layer geometry (`H=4096, I=12288, heads=16`,
/// `GDN key_heads=16, value_heads=32, kv_heads=4, head_dim=256`) that passed Wave 1 physical
/// `i4mr` qualification (#493).
pub fn is_qwen35_9b_geometry(cfg: &Qwen35Config) -> bool {
    (cfg.hidden, cfg.intermediate, cfg.heads, cfg.gdn.key_heads, cfg.gdn.value_heads,
        cfg.kv_heads, cfg.head_dim)
        == (4096, 12288, 16, 16, 32, 4, 256)
}

/// True iff `cfg` matches the dense `qwen3_8` 27B per-layer geometry (`H=5120, I=17408, heads=24`,
/// `GDN key_heads=16, value_heads=48, kv_heads=4, head_dim=256`) that passed Wave 1 physical
/// `i4mr` qualification (#493).
pub fn is_qwen38_geometry(cfg: &Qwen35Config) -> bool {
    (cfg.hidden, cfg.intermediate, cfg.heads, cfg.gdn.key_heads, cfg.gdn.value_heads,
        cfg.kv_heads, cfg.head_dim)
        == (5120, 17408, 24, 16, 48, 4, 256)
}

/// Canonical native program prefix (`"qwen38"` or `"qwen35"`) when `(cfg, kv, ranks)` is in the
/// Wave 1 publicly promoted rotated-BMS scope (#493): `1×RTX` dense `qwen3_8` (27B) or `qwen3_5`
/// (9B) with uniform `GQA_KV_CACHE=i4mr`. Every other tuple (`i8:i4mr`, `2×RTX`, uncertified
/// dense geometries, etc.) returns `None` and stays fail-closed (`NeedsBmsRollout`) in default builds.
pub fn public_rht128_i4mr_prefix(
    cfg: &Qwen35Config,
    kv: cuteafd_core::GqaRowServingLayout,
    ranks: usize,
) -> Option<&'static str> {
    if kv != cuteafd_core::GqaRowServingLayout::I4mr || ranks != 1 {
        return None;
    }
    if is_qwen38_geometry(cfg) {
        Some("qwen38")
    } else if is_qwen35_9b_geometry(cfg) {
        Some("qwen35")
    } else {
        None
    }
}

/// True iff `(cfg, kv, ranks)` is in the Wave 1 publicly promoted rotated-BMS scope (#493):
/// `1×RTX` dense `qwen3_8` (27B) or `qwen3_5` (9B) with uniform `GQA_KV_CACHE=i4mr`.
/// Every other tuple (`i8:i4mr`, `2×RTX`, uncertified dense geometries, etc.) returns `false`
/// and stays fail-closed (`NeedsBmsRollout`) in default builds.
pub fn is_public_rht128_i4mr(
    cfg: &Qwen35Config,
    kv: cuteafd_core::GqaRowServingLayout,
    ranks: usize,
) -> bool {
    public_rht128_i4mr_prefix(cfg, kv, ranks).is_some()
}

/// Every exported BMS program dense Qwen (`qwen35` / `qwen38`) requires for `kv`;
/// rotated layouts reuse their unrotated base sealer cubins (`unrotated_sealer_base`).
/// Empty for non-BMS layouts.
pub fn bms_programs(prefix: &str, kv: cuteafd_core::GqaRowServingLayout) -> Vec<String> {
    let Some(bms) = kv.bms_layout() else { return Vec::new(); };
    let suffix = bms.program_suffix();
    let seal_suffix = bms.unrotated_sealer_base().program_suffix();
    let [seal, seal_from] = cuteafd_core::bms_seal_names(prefix, seal_suffix);
    vec![
        format!("{prefix}_attn_post{suffix}"),
        format!("{prefix}_full_gqa{suffix}_m64"),
        format!("{prefix}_full_gqa{suffix}_m4096"),
        seal,
        seal_from,
    ]
}

/// Plan one coordinator rank's RHT-128 sign-table arena using global HF layer indices
/// `0..cfg.attention.len()`, assigning `Rht128LayerSpec::unrotated(layer)` to GDN and foreign
/// layers. Always pass the uncompacted global `cfg` and `owners` slice so 2-RTX rank 1 keeps
/// exact global HF layer indices.
pub fn rht128_table_plan(
    cfg: &Qwen35Config,
    owners: &[usize],
    rank: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> Result<cuteafd_core::Rht128TablePlan> {
    ensure!(
        owners.len() == cfg.attention.len(),
        "dense Qwen RHT-128 layer owners ({}) must match global layer count ({})",
        owners.len(),
        cfg.attention.len()
    );
    let bms = layout.bms_layout().filter(|b| b.rotated());
    let specs: Vec<cuteafd_core::Rht128LayerSpec> = owners
        .iter()
        .enumerate()
        .map(|(layer_index, &owner)| {
            if owner == rank && cfg.attention[layer_index] == HybridAttention::Full {
                cuteafd_core::Rht128LayerSpec::from_bms_layout(layer_index, bms, cfg.head_dim, cfg.head_dim)
            } else {
                cuteafd_core::Rht128LayerSpec::unrotated(layer_index)
            }
        })
        .collect();
    Ok(cuteafd_core::Rht128TablePlan::new(&specs)?)
}

/// Build canonical cross-rank [`cuteafd_core::Rht128ArenaIdentity`] descriptors over all ranks
/// and global HF layer indices `0..cfg.attention.len()`.
pub fn rht128_arena_identities(
    cfg: &Qwen35Config,
    owners: &[usize],
    world_size: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> Result<Vec<cuteafd_core::Rht128ArenaIdentity>> {
    ensure!(world_size > 0, "dense Qwen RHT-128 arena identity requires positive world_size");
    ensure!(
        owners.len() == cfg.attention.len(),
        "dense Qwen RHT-128 layer owners ({}) must match global layer count ({})",
        owners.len(),
        cfg.attention.len()
    );
    ensure!(
        owners.iter().all(|&owner| owner < world_size),
        "dense Qwen RHT-128 owner rank out of range for world_size {world_size}"
    );
    let bms = layout.bms_layout().filter(|b| b.rotated());
    let mut arenas = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let plan = rht128_table_plan(cfg, owners, rank, layout)?;
        let layers: Vec<cuteafd_core::Rht128LayerIdentity> = owners
            .iter()
            .enumerate()
            .map(|(layer_index, &owner)| {
                if owner != rank {
                    cuteafd_core::Rht128LayerIdentity::foreign(layer_index, owner)
                } else if cfg.attention[layer_index] == HybridAttention::Full {
                    cuteafd_core::Rht128LayerIdentity::owned_from_bms_layout(
                        layer_index,
                        bms,
                        cfg.head_dim,
                        cfg.head_dim,
                        cfg.kv_heads,
                    )
                } else {
                    cuteafd_core::Rht128LayerIdentity::owned_unrotated(layer_index)
                }
            })
            .collect();
        arenas.push(cuteafd_core::Rht128ArenaIdentity::from_plan(
            rank,
            world_size,
            cfg.attention.len(),
            layers,
            &plan,
        )?);
    }
    Ok(arenas)
}

/// Canonical RHT-128 prefix-identity digest across all coordinator ranks (`None` when unrotated).
pub fn rht128_prefix_digest(
    cfg: &Qwen35Config,
    owners: &[usize],
    world_size: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> Result<Option<[u8; 32]>> {
    if !layout.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) {
        return Ok(None);
    }
    let arenas = rht128_arena_identities(cfg, owners, world_size, layout)?;
    Ok(cuteafd_core::rht128_identity_digest(&arenas)?)
}

/// Fail closed with [`cuteafd_core::BmsKernelsNotExported`] while the manifest lacks any program
/// of the selected BMS layout (no-op for non-BMS layouts).
pub fn require_bms_programs(prefix: &str, kv: cuteafd_core::GqaRowServingLayout,
    exported: impl Fn(&str) -> bool) -> Result<(), cuteafd_core::BmsKernelsNotExported> {
    let Some(bms) = kv.bms_layout() else { return Ok(()); };
    let names = bms_programs(prefix, kv);
    cuteafd_core::require_bms_exported("qwen3_5", "GQA_KV_CACHE", bms.label(), &names, exported)
}

/// One coordinator rank's Option (a) BMS runtime buffers for dense Qwen (`qwen35` / `qwen38`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseBmsRank {
    pub layout: cuteafd_core::GqaRowServingLayout,
    pub staging: cuteafd_core::BmsStaging,
    pub launch_rows: cuteafd_core::BmsLaunchRows,
    pub seal_list: cuteafd_core::BmsPreparedSealBanks,
    pub staging_slot_rows: usize,
    pub rht128_bytes: u64,
}

impl DenseBmsRank {
    pub fn new(cfg: &Qwen35Config, slots: usize, layout: cuteafd_core::GqaRowServingLayout)
        -> Result<Option<Self>, cuteafd_core::BmsError> {
        Self::for_layers(cfg, cfg.full_layer_count(), slots, layout)
    }

    pub fn for_layers(cfg: &Qwen35Config, full: usize, slots: usize, layout: cuteafd_core::GqaRowServingLayout)
        -> Result<Option<Self>, cuteafd_core::BmsError> {
        let Some(bms) = layout.bms_layout() else { return Ok(None); };
        if full == 0 {
            return Ok(None);
        }
        let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
        let staging = cuteafd_core::BmsStaging::new(slots, full, channels, VERIFY_ROWS)?;
        let launch_rows = cuteafd_core::BmsLaunchRows { rows: PREFILL_ROWS, channels };
        launch_rows.bytes()?;
        let seal_list = cuteafd_core::BmsPreparedSealBanks::new(slots, PREFILL_ROWS)?;
        seal_list.bytes()?;
        let rht128_bytes = if bms.rotated() {
            let specs: Vec<_> = (0..full)
                .map(|l| cuteafd_core::Rht128LayerSpec::from_bms_layout(l, Some(bms), cfg.head_dim, cfg.head_dim))
                .collect();
            cuteafd_core::Rht128TablePlan::new(&specs)
                .map_err(|_| cuteafd_core::BmsError::Overflow { slots, layers: full, channels })?
                .total_bytes() as u64
        } else {
            0
        };
        Ok(Some(Self { layout, staging, launch_rows, seal_list, staging_slot_rows: PREFILL_ROWS, rht128_bytes }))
    }

    /// Plan one coordinator rank's dense BMS buffers + exact RHT-128 sign-table bytes from global
    /// HF layer ownership (`0..cfg.attention.len()`).
    pub fn for_owners(
        cfg: &Qwen35Config,
        owners: &[usize],
        rank: usize,
        slots: usize,
        layout: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Option<Self>> {
        ensure!(
            owners.len() == cfg.attention.len(),
            "dense Qwen BMS layer owners ({}) must match global layer count ({})",
            owners.len(),
            cfg.attention.len()
        );
        let full = owners
            .iter()
            .zip(&cfg.attention)
            .filter(|(&owner, &kind)| owner == rank && kind == HybridAttention::Full)
            .count();
        let Some(mut plan) = Self::for_layers(cfg, full, slots, layout)? else {
            return Ok(None);
        };
        let rht_plan = rht128_table_plan(cfg, owners, rank, layout)?;
        plan.rht128_bytes = rht_plan.total_bytes() as u64;
        Ok(Some(plan))
    }

    pub fn staging_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.staging.bytes() }
    pub fn launch_rows_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.launch_rows.bytes() }
    pub fn seal_list_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.seal_list.bytes() }
    pub const fn staging_slots_bytes(self) -> u64 { (self.staging_slot_rows * 4) as u64 }
    pub const fn mark_segment(self) -> cuteafd_core::BmsMarkSegment { self.staging.mark_segment() }
}

pub const PREFILL_ROWS: usize = 4096;
pub const VERIFY_ROWS: usize = DecodeCapacity::M64.rows();
pub const HEAD_WORKSPACE: usize = 4 << 20;
/// Compiled per-row split-K cap and chunk size for dense Qwen decode (`max_rows <= 64`).
pub const DECODE_MAX_SPLITS: usize = 32;
pub const DECODE_SPLIT_CHUNK: usize = 512;

/// Validated per-row split-K contract read from a `full_gqa` program's geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullGqaSplits {
    pub max_splits: usize,
    pub split_chunk: usize,
}

/// Exact `full_attention_scratch_bytes` from `qwen_dense.py`, 1024-byte aligned.
pub fn full_attention_scratch_bytes(cfg: &Qwen35Config, rows: usize, max_splits: usize) -> Result<u64> {
    ensure!(rows > 0 && (1..=DECODE_MAX_SPLITS).contains(&max_splits),
        "dense full GQA scratch geometry invalid (rows={rows}, max_splits={max_splits})");
    let align = |n: u64| n.checked_add(1023).map(|v| v / 1024 * 1024);
    let partials = (rows as u64)
        .checked_mul(max_splits as u64)
        .and_then(|n| n.checked_mul(cfg.heads as u64))
        .and_then(|n| n.checked_mul(cfg.head_dim as u64))
        .and_then(|n| n.checked_mul(4))
        .and_then(align)
        .ok_or_else(|| anyhow::anyhow!("dense full GQA partial scratch overflow"))?;
    let lse = (rows as u64)
        .checked_mul(max_splits as u64)
        .and_then(|n| n.checked_mul(cfg.heads as u64))
        .and_then(|n| n.checked_mul(4))
        .and_then(align)
        .ok_or_else(|| anyhow::anyhow!("dense full GQA LSE scratch overflow"))?;
    partials.checked_add(lse).ok_or_else(|| anyhow::anyhow!("dense full GQA scratch overflow"))
}

/// Validate and extract `max_splits` / `split_chunk` from a `full_gqa` program's geometry.
pub fn full_gqa_splits(rows: usize, spec: &NativeProgram) -> Result<FullGqaSplits> {
    full_gqa_splits_for_capacity(rows, spec, DecodeCapacity::M64)
}

fn full_gqa_splits_for_capacity(rows: usize, spec: &NativeProgram, capacity: DecodeCapacity) -> Result<FullGqaSplits> {
    let max_splits = spec.geometry["max_splits"].as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| anyhow::anyhow!("{}: geometry.max_splits must be a positive integer", spec.name))?;
    let split_chunk = match spec.geometry.get("split_chunk") {
        None | Some(serde_json::Value::Null) => 0,
        Some(value) => value.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("{}: geometry.split_chunk must be a non-negative integer", spec.name))?,
    };
    let per_row = match spec.geometry.get("per_row_splits") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(flag)) => *flag,
        Some(other) => anyhow::bail!("{}: geometry.per_row_splits must be boolean, found {other}", spec.name),
    };
    if !capacity_allows_decode_splits(rows, capacity) {
        ensure!(max_splits == 1 && split_chunk == 0 && !per_row,
            "{}: prefill full_gqa must be single-split (max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})",
            spec.name);
    } else if max_splits == 1 {
        ensure!(split_chunk == 0 && !per_row,
            "{}: single-split full_gqa cannot enable per-row split chunking", spec.name);
    } else {
        ensure!((2..=DECODE_MAX_SPLITS).contains(&max_splits) && split_chunk > 0 && per_row,
            "{}: split decode full_gqa requires max_splits in 2..={DECODE_MAX_SPLITS}, split_chunk > 0, and per_row_splits=true (found max_splits={max_splits}, split_chunk={split_chunk}, per_row_splits={per_row})",
            spec.name);
    }
    Ok(FullGqaSplits { max_splits, split_chunk })
}

/// Whether a dense Qwen execution capacity uses the decode/verify split-K path.
/// The wide target retains M64 for narrow segments. Match export capacities
/// exactly, independent of the number of active rows.
pub fn capacity_allows_decode_splits(rows: usize, bank: DecodeCapacity) -> bool {
    rows == VERIFY_ROWS || rows == bank.rows()
}

/// Validate `full_gqa` split geometry and ensure declared scratch covers the
/// split partial+LSE buffers when `max_splits > 1`. Shared by offline planning
/// (`validate_program_inventory`) and startup binding (`DensePrograms::new`).
pub fn validate_full_gqa_splits_and_scratch(cfg: &Qwen35Config, rows: usize,
    spec: &NativeProgram) -> Result<FullGqaSplits> {
    validate_full_gqa_splits_and_scratch_for_capacity(cfg, rows, spec, DecodeCapacity::M64)
}

fn validate_full_gqa_splits_and_scratch_for_capacity(cfg: &Qwen35Config, rows: usize,
    spec: &NativeProgram, capacity: DecodeCapacity) -> Result<FullGqaSplits> {
    let splits = full_gqa_splits_for_capacity(rows, spec, capacity)?;
    if splits.max_splits > 1 {
        let required = full_attention_scratch_bytes(cfg, rows, splits.max_splits)?;
        let declared = spec.scratch.get("scratch").copied().unwrap_or(0);
        ensure!(declared >= required,
            "{}: split full_gqa scratch {declared} B below required {required} B for rows={rows}, max_splits={}",
            spec.name, splits.max_splits);
    }
    Ok(splits)
}

/// Exact allocation recipe, excluding checkpoint weights and the KV pool.
/// The separately admitted driver graph reserve is not a native allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeBuffers {
    pub planes: [usize; 13],
    pub logits: usize,
    pub head_rows: usize,
    pub ids: usize,
    pub head: usize,
    pub commit: usize,
    pub state_per_layer: usize,
    pub replay_per_layer: usize,
    pub verify: [usize; 3],
    pub prefix: usize,
    /// GDN recurrent + conv state bytes per slot (used by `verify[0]` checkpoints).
    pub gdn_mark_bytes: usize,
    /// Total prefix mark bytes per slot (`gdn_mark_bytes` plus any 16B-aligned BMS open-page segment).
    pub mark_bytes: usize,
    pub marks: usize,
    /// Option (a) BMS open-page staging, launch rows, split seal list, and staging slots when active.
    pub bms: Option<DenseBmsRank>,
}

impl NativeBuffers {
    pub fn new(cfg: &Qwen35Config, scratch: usize, slots: usize, marks: usize) -> Result<Self> {
        Self::new_for_kv(cfg, scratch, slots, marks, cuteafd_core::GqaRowServingLayout::Bf16)
    }

    pub fn new_for_kv(cfg: &Qwen35Config, scratch: usize, slots: usize, marks: usize,
        kv: cuteafd_core::GqaRowServingLayout) -> Result<Self> {
        let allow_rotated_i4mr = is_public_rht128_i4mr(cfg, kv, 1);
        Self::new_inner(cfg, None, scratch, slots, marks, kv, allow_rotated_i4mr)
    }

    /// Private BMS candidate buffer layout admitting rotated `i4mr` while keeping public
    /// [`Self::new_for_kv`] fail-closed and keeping `i8:i4mr` refused everywhere.
    #[cfg(any(test, feature = "bms-rht128-candidate"))]
    #[doc(hidden)]
    pub fn new_bms_candidate(cfg: &Qwen35Config, scratch: usize, slots: usize, marks: usize,
        kv: cuteafd_core::GqaRowServingLayout) -> Result<Self> {
        Self::new_inner(cfg, None, scratch, slots, marks, kv, true)
    }

    /// Buffer layout for one coordinator rank of a multi-GPU layer split, retaining uncompacted
    /// global HF layer indices from `global_cfg` and `owners`. Public entry point: admits Wave 1
    /// `1×RTX` `qwen3_8` (27B) and `qwen3_5` (9B) `i4mr` (`rank == 0` and all layers owned by
    /// rank 0); `2×RTX`, uncertified dense geometries, and `i8:i4mr` stay fail-closed.
    pub fn new_for_owners(
        global_cfg: &Qwen35Config,
        owners: &[usize],
        rank: usize,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Self> {
        let single_rank = rank == 0 && owners.iter().all(|&owner| owner == 0);
        let allow_rotated_i4mr = single_rank && is_public_rht128_i4mr(global_cfg, kv, 1);
        Self::new_inner(global_cfg, Some((owners, rank)), scratch, slots, marks, kv, allow_rotated_i4mr)
    }

    /// Private BMS candidate buffer layout for one coordinator rank of a multi-GPU layer split,
    /// retaining uncompacted global HF layer indices from `global_cfg` and `owners`.
    #[cfg(any(test, feature = "bms-rht128-candidate"))]
    #[doc(hidden)]
    pub fn new_bms_candidate_for_owners(
        global_cfg: &Qwen35Config,
        owners: &[usize],
        rank: usize,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Self> {
        Self::new_inner(global_cfg, Some((owners, rank)), scratch, slots, marks, kv, true)
    }

    pub fn new_for_owners_inner(
        global_cfg: &Qwen35Config,
        owners: &[usize],
        rank: usize,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
        allow_rotated_i4mr: bool,
    ) -> Result<Self> {
        Self::new_inner(global_cfg, Some((owners, rank)), scratch, slots, marks, kv, allow_rotated_i4mr)
    }

    /// Offline owner recipe for a candidate target. This is not a resolved
    /// placement or evidence of linked native programs. Wide BMS is not
    /// supported (its staging owners and exports remain limited to M64).
    pub fn for_decode_candidate(
        cfg: &Qwen35Config,
        placement: Option<(&[usize], usize)>,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
        capacity: DecodeCapacity,
    ) -> Result<Self> {
        ensure!(kv.bms_layout().is_none(), "dense candidate decode owner geometry excludes BMS");
        Self::new_for_capacity(cfg, placement, scratch, slots, marks, kv, false, capacity)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        cfg: &Qwen35Config,
        placement: Option<(&[usize], usize)>,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
        allow_rotated_i4mr: bool,
    ) -> Result<Self> {
        Self::new_for_capacity(cfg, placement, scratch, slots, marks, kv,
            allow_rotated_i4mr, DecodeCapacity::M64)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_for_capacity(
        cfg: &Qwen35Config,
        placement: Option<(&[usize], usize)>,
        scratch: usize,
        slots: usize,
        marks: usize,
        kv: cuteafd_core::GqaRowServingLayout,
        allow_rotated_i4mr: bool,
        capacity: DecodeCapacity,
    ) -> Result<Self> {
        ensure!(capacity == DecodeCapacity::M64 || kv.bms_layout().is_none(),
            "dense wide BMS owner geometry is not qualified");
        let verify_rows = capacity.rows();
        ensure!((1..=cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize).contains(&slots), "dense state storage must be in 1..=128 slots");
        // Bound all products below before computing the native allocation recipe.
        ensure!(cfg.hidden <= 16_777_216 && cfg.vocab <= 16_777_216
            && cfg.heads <= 1024 && cfg.head_dim <= 256 && cfg.attention.len() <= 4096,
            "dense allocation geometry exceeds supported bounds");
        let g = cfg.gdn;
        ensure!(g.key_heads > 0 && g.key_heads <= 1024 && g.value_heads > 0 && g.value_heads <= 1024
            && g.key_dim == 128 && g.value_dim == 128 && g.conv_kernel == 4
            && cfg.max_context <= 16_777_216, "unsupported dense native state geometry");
        if let Some(bms) = kv.bms_layout() {
            let allowed = allow_rotated_i4mr && bms == cuteafd_core::GqaBmsKvLayout::I4mr;
            ensure!(!bms.rotated() || allowed,
                "dense Qwen rotated BMS KV layout {} is not supported yet", bms.label());
        }
        let state_per_layer = g.state_bytes();
        let replay_row = g.key_heads * g.key_dim * 4 + g.value_heads * g.value_dim * 4
            + g.value_heads * 8 + g.conv_width() * 2;
        let replay_per_layer = (verify_rows * replay_row).div_ceil(1024) * 1024;
        let (local_layers, gdn, bms) = match placement {
            Some((owners, rank)) => {
                ensure!(owners.len() == cfg.attention.len(),
                    "dense Qwen layer owners ({}) must match global layer count ({})",
                    owners.len(), cfg.attention.len());
                let local_layers = owners.iter().filter(|&&owner| owner == rank).count();
                let gdn = owners.iter().zip(&cfg.attention)
                    .filter(|(&owner, &kind)| owner == rank && kind == HybridAttention::Gdn)
                    .count();
                let bms = DenseBmsRank::for_owners(cfg, owners, rank, slots, kv)?;
                (local_layers, gdn, bms)
            }
            None => {
                let single_owners = vec![0usize; cfg.attention.len()];
                let gdn = cfg.attention.iter().filter(|&&kind| kind == HybridAttention::Gdn).count();
                let bms = DenseBmsRank::for_owners(cfg, &single_owners, 0, slots, kv)?;
                (cfg.attention.len(), gdn, bms)
            }
        };
        let gdn_mark_bytes = gdn.checked_mul(state_per_layer).ok_or_else(|| anyhow::anyhow!("dense mark overflow"))?;
        let mark_bytes = match bms {
            Some(rank) => rank.mark_segment().extend(gdn_mark_bytes)
                .ok_or_else(|| anyhow::anyhow!("dense BMS mark overflow"))?.1,
            None => gdn_mark_bytes,
        };
        let hidden = PREFILL_ROWS * cfg.hidden * 2;
        let query = PREFILL_ROWS * cfg.heads * cfg.head_dim * 2;
        let planes = [hidden, hidden, hidden, query, query, query, scratch,
            PREFILL_ROWS * 4, PREFILL_ROWS * 4, PREFILL_ROWS * 12, PREFILL_ROWS * 8,
            PREFILL_ROWS * 8, verify_rows * cfg.max_context.div_ceil(64) * 4].map(|n| n.max(256));
        let head_rows = verify_rows;
        Ok(Self { planes, logits: head_rows * cfg.vocab * 4, head_rows, ids: PREFILL_ROWS * 4,
            head: HEAD_WORKSPACE, commit: 3 * verify_rows * 4, state_per_layer, replay_per_layer,
            verify: [gdn_mark_bytes.checked_mul(slots).ok_or_else(|| anyhow::anyhow!("dense verify mark overflow"))?.max(256),
                verify_rows * cfg.vocab * 4, local_layers * verify_rows * cfg.hidden * 2],
            prefix: marks.checked_mul(mark_bytes).ok_or_else(|| anyhow::anyhow!("dense prefix overflow"))?,
            gdn_mark_bytes, mark_bytes, marks, bms })
    }
}

/// Header-only native BF16/E4M3 allocations, including exact block scales and widened GDN operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeWeights {
    pub layers: Vec<u64>,
    pub norm: u64,
    pub head: u64,
    pub embedding: u64,
}

impl NativeWeights {
    pub fn native(checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint, cfg: &Qwen35Config,
        norm_dtype: cuteafd_core::DType) -> Result<Self> {
        use cuteafd_core::DType;
        ensure!(matches!(norm_dtype, DType::Bf16 | DType::F32), "invalid native GDN norm dtype");
        let tensor = |name: &str| checkpoint.tensors.iter().find(|t| t.meta.name == name)
            .ok_or_else(|| anyhow::anyhow!("checkpoint lacks {name}"));
        let bytes = |name: &str, widen: bool, norm: bool| -> Result<u64> {
            let t = tensor(name)?;
            let dtype = &t.meta.dtype;
            ensure!((widen && matches!(dtype, DType::Bf16 | DType::F32))
                || (!widen && *dtype == if norm { norm_dtype.clone() } else { DType::Bf16 }),
                "{name}: unsupported native dense BF16 operand {dtype:?}");
            Ok(if widen && *dtype == DType::Bf16 { t.meta.byte_length * 2 } else { t.meta.byte_length })
        };
        let fp8 = tensor("model.language_model.layers.0.mlp.gate_proj.weight")?.meta.dtype == DType::F8E4M3;
        let mut layers = Vec::new();
        for (index, &kind) in cfg.attention.iter().enumerate() {
            let p = format!("model.language_model.layers.{index}.");
            let one = |name: &str| bytes(&format!("{p}{name}.weight"), false, false).map(|n| n.max(256));
            let pack = |names: &[&str]| -> Result<u64> {
                names.iter().try_fold(0u64, |n, name| Ok(n + bytes(&format!("{p}{name}.weight"), false, false)?))
                    .map(|n| n.max(256))
            };
            let projection = |names: &[&str]| -> Result<u64> {
                if !fp8 { return pack(names); }
                let mut weights = 0u64;
                let mut scales = 0u64;
                let mut columns = None;
                for name in names {
                    let name = format!("{p}{name}.weight");
                    let w = tensor(&name)?;
                    let scale = tensor(&format!("{name}_scale_inv"))?;
                    ensure!(w.meta.dtype == DType::F8E4M3 && w.meta.shape.len() == 2
                        && w.meta.shape.iter().all(|n| *n > 0 && n % 128 == 0),
                        "{name}: expected whole 128x128 E4M3 blocks");
                    ensure!(columns.is_none_or(|n| n == w.meta.shape[1]), "{name}: packed columns differ");
                    columns = Some(w.meta.shape[1]);
                    ensure!(scale.meta.shape == w.meta.shape.iter().map(|n| n / 128).collect::<Vec<_>>()
                        && matches!(scale.meta.dtype, DType::Bf16 | DType::F32),
                        "{name}: invalid native FP8 block scale grid");
                    weights += w.meta.byte_length;
                    scales += if scale.meta.dtype == DType::Bf16 { scale.meta.byte_length * 2 } else { scale.meta.byte_length };
                }
                Ok(weights.max(256) + scales.max(256))
            };
            let mut total = one("input_layernorm")? + one("post_attention_layernorm")?
                + projection(&["mlp.down_proj"])? + projection(&["mlp.gate_proj", "mlp.up_proj"])?;
            total += if kind == HybridAttention::Gdn {
                (if fp8 { projection(&["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])?
                        + pack(&["linear_attn.in_proj_b", "linear_attn.in_proj_a"])? }
                     else { pack(&["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a"])? })
                    + projection(&["linear_attn.out_proj"])?
                    + bytes(&format!("{p}linear_attn.conv1d.weight"), true, false)?.max(256)
                    + bytes(&format!("{p}linear_attn.A_log"), true, false)?.max(256)
                    + bytes(&format!("{p}linear_attn.dt_bias"), true, false)?.max(256)
                    + bytes(&format!("{p}linear_attn.norm.weight"), false, true)?.max(256)
            } else {
                projection(&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])?
                    + projection(&["self_attn.o_proj"])? + one("self_attn.q_norm")? + one("self_attn.k_norm")?
            };
            layers.push(total);
        }
        let embedding = bytes("model.language_model.embed_tokens.weight", false, false)?;
        Ok(Self { layers, norm: bytes("model.language_model.norm.weight", false, false)?.max(256),
            head: bytes(if cfg.tied_embeddings { "model.language_model.embed_tokens.weight" } else { "lm_head.weight" }, false, false)?.max(256), embedding })
    }
}

/// CPU-readable contract shared with runtime native ABI validation.
#[derive(Debug, Clone)]
pub struct NativeProgram {
    pub name: String,
    pub geometry: serde_json::Value,
    pub capacity_rows: u64,
    pub pointers: Vec<String>,
    pub scalar_kinds: Vec<u8>,
    pub scratch: std::collections::HashMap<String, u64>,
}

impl NativeProgram {
    pub fn from_manifest(entry: &serde_json::Value) -> Result<Self> {
        use anyhow::Context;
        let name = entry["name"].as_str().context("native program name missing")?.to_owned();
        cuteafd_ffi::qwen_dense::validate_record_entry(&name, entry)?;
        let pointers = entry["pointers"].as_array().context("native pointers missing")?.iter()
            .map(|p| p["name"].as_str().map(str::to_owned).context("native pointer name missing"))
            .collect::<Result<_>>()?;
        let scalar_kinds = entry["scalars"].as_array().context("native scalars missing")?.iter()
            .map(|p| match p["type"].as_str() {
                Some("int32") => Ok(b'i'), Some("int64") => Ok(b'l'), Some("float32") => Ok(b'f'),
                _ => anyhow::bail!("{name}: unsupported native scalar"),
            }).collect::<Result<_>>()?;
        let scratch = entry["scratch_bytes_at_capacity"].as_object().context("native scratch inventory missing")?
            .iter().map(|(key, n)| Ok((key.clone(), n.as_u64().context("invalid native scratch size")?)))
            .collect::<Result<_>>()?;
        Ok(Self { name, geometry: entry["geometry"].clone(),
            capacity_rows: entry["capacity_rows"].as_u64().context("native capacity missing")?,
            pointers, scalar_kinds, scratch })
    }
}

fn integer(spec: &NativeProgram, field: &str, expected: usize) -> Result<()> {
    ensure!(spec.geometry[field].as_u64() == Some(expected as u64),
        "{}: geometry.{field} must be {expected}, found {}", spec.name, spec.geometry[field]);
    Ok(())
}

fn number(spec: &NativeProgram, field: &str, expected: f64) -> Result<()> {
    ensure!(spec.geometry[field].as_f64() == Some(expected),
        "{}: geometry.{field} must be {expected}, found {}", spec.name, spec.geometry[field]);
    Ok(())
}

pub fn norm_dtype(spec: &NativeProgram) -> Result<DType> {
    match spec.geometry["norm_dtype"].as_str() {
        Some("torch.float32") => Ok(DType::F32),
        Some("torch.bfloat16") => Ok(DType::Bf16),
        _ => anyhow::bail!("{}: missing or unsupported GDN norm dtype", spec.name),
    }
}

/// The complete set used by offline admission, daemon admission and packed rows.
pub fn native_program_inventory(fp8: bool) -> Vec<(&'static str, usize)> {
    native_program_inventory_for_kv(fp8, cuteafd_core::GqaRowServingLayout::Bf16)
}

pub fn native_program_inventory_for_kv(fp8: bool, kv: cuteafd_core::GqaRowServingLayout) -> Vec<(&'static str, usize)> {
    let mut ops = vec![("norm", 0), ("add", 0), ("gdn_commit", 0), ("attn_post", 4096)];
    for rows in [64, 4096] {
        ops.extend([("gdn", rows), ("full_gqa", rows), ("attn_o", rows), ("ffn", rows)]);
        if fp8 || rows == 4096 {
            ops.push(("attn_projection", rows));
        }
    }
    if kv.bms_layout().is_some() {
        ops.push(("bms_seal", 0));
        ops.push(("bms_seal_from", 0));
    }
    ops
}

pub fn native_program_name(prefix: &str, op: &str, rows: usize,
    kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> String {
    let suffix = match op {
        "attn_post" | "full_gqa" => kv.program_suffix(),
        "bms_seal" | "bms_seal_from" => kv
            .bms_layout()
            .map_or("", |bms| bms.unrotated_sealer_base().program_suffix()),
        _ => "",
    };
    // The BF16 projection is row-dynamic, and both step workspaces already
    // charge the maximum scratch. The writer is independent of the projection.
    let rows = if op == "attn_projection" && !fp8 { 4096 } else if matches!(op, "attn_post" | "bms_seal" | "bms_seal_from") { 0 } else { rows };
    let weights = if fp8 && matches!(op, "gdn" | "attn_projection" | "attn_o" | "ffn") { "_fp8" } else { "" };
    if rows == 0 { format!("{prefix}_{op}{weights}{suffix}") }
    else { format!("{prefix}_{op}{weights}{suffix}_m{rows}") }
}

/// Physical export names for the selected checkpoint and record layout.
pub fn native_program_names(prefix: &str, kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> Vec<String> {
    native_program_inventory_for_kv(fp8, kv).into_iter()
        .map(|(op, rows)| native_program_name(prefix, op, rows, kv, fp8)).collect()
}

pub fn validate_projection_format(op: &str, fp8: bool, spec: &NativeProgram) -> Result<()> {
    if matches!(op, "gdn" | "attn_projection" | "attn_o" | "ffn") {
        ensure!((spec.geometry["fp8_weights"] == "only") == fp8,
            "{}: checkpoint projection format mismatch", spec.name);
        if fp8 {
            ensure!(spec.geometry["weight_block"] == serde_json::json!([128, 128]),
                "{}: invalid FP8 block geometry", spec.name);
        }
    }
    Ok(())
}

pub fn validate(cfg: &Qwen35Config, op: &str, rows: usize, format: cuteafd_core::GqaRowServingLayout, spec: &NativeProgram) -> Result<()> {
    validate_for_capacity(cfg, op, rows, format, spec, DecodeCapacity::M64)
}

fn validate_for_capacity(cfg: &Qwen35Config, op: &str, rows: usize, format: cuteafd_core::GqaRowServingLayout,
    spec: &NativeProgram, capacity: DecodeCapacity) -> Result<()> {
    if rows > 0 {
        ensure!(spec.capacity_rows as usize >= rows, "{} capacity is smaller than {rows}", spec.name);
        integer(spec, "max_rows", rows)?;
    }
    if matches!(op, "norm" | "add" | "gdn" | "attn_projection" | "attn_post" | "attn_o" | "ffn") {
        integer(spec, "hidden", cfg.hidden)?;
    }
    match op {
        "norm" => {
            number(spec, "eps", cfg.rms_norm_eps)?;
            ensure!(spec.geometry["zero_centered"] == true, "{}: dense norm must be zero-centered", spec.name);
        }
        "gdn" => {
            integer(spec, "key_heads", cfg.gdn.key_heads)?;
            integer(spec, "value_heads", cfg.gdn.value_heads)?;
            integer(spec, "head_dim", cfg.gdn.key_dim)?;
            integer(spec, "in_width", cfg.gdn.conv_width() + cfg.gdn.value_width() + 2 * cfg.gdn.value_heads)?;
            number(spec, "eps", cfg.rms_norm_eps)?;
            ensure!(spec.geometry["output_gate"] == "silu"
                && (spec.geometry["fp8_weights"] == false || spec.geometry["fp8_weights"] == "only"),
                "{}: dense GDN needs SiLU and native checkpoint projections", spec.name);
            if spec.geometry["fp8_weights"] == "only" {
                ensure!(spec.geometry["gate_weights"] == "bf16" && spec.geometry["gate_order"] == serde_json::json!(["b", "a"]),
                    "{}: native GDN gates require BF16 b/a order", spec.name);
            }
            norm_dtype(spec)?;
        }
        "gdn_commit" => {
            integer(spec, "key_heads", cfg.gdn.key_heads)?;
            integer(spec, "value_heads", cfg.gdn.value_heads)?;
            integer(spec, "channels", cfg.gdn.conv_width())?;
            integer(spec, "replay_rows", capacity.rows())?;
            let buffers = NativeBuffers::new_for_capacity(cfg, None, 0, 1, 0,
                cuteafd_core::GqaRowServingLayout::Bf16, false, capacity)?;
            integer(spec, "replay_bytes", buffers.replay_per_layer)?;
        }
        "attn_projection" => integer(spec, "in_width", 2 * (cfg.heads + cfg.kv_heads) * cfg.head_dim)?,
        "attn_post" | "full_gqa" => {
            integer(spec, "heads", cfg.heads)?;
            integer(spec, "kv_heads", cfg.kv_heads)?;
            integer(spec, "head_dim", cfg.head_dim)?;
            integer(spec, "record_bytes", format.record_bytes(cfg.kv_heads, cfg.head_dim))?;
            ensure!(spec.geometry["kv_format"] == format.to_string(), "{}: dense KV format mismatch", spec.name);
            ensure!(spec.geometry["indexed"] == false, "{}: dense attention must not use QSA", spec.name);
            if let Some(bms) = format.bms_layout() {
                ensure!(bms != cuteafd_core::GqaBmsKvLayout::I8I4mr,
                    "{}: dense rotated BMS KV layout i8:i4mr is not supported yet", spec.name);
                ensure!(spec.geometry.get("live_rows").is_none(),
                    "{}: dense BMS program must not declare live_rows", spec.name);
                let page = cuteafd_core::BmsPageLayout::gqa_rows(
                    bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, cuteafd_core::KV_BMS_SEAL_ROWS);
                integer(spec, "bms_version", cuteafd_core::KV_BMS_PAGE_VERSION as usize)?;
                integer(spec, "header_bytes", page.header)?;
                integer(spec, "page_stride_bytes", page.stride())?;
                integer(spec, "page_rows", cuteafd_core::KV_BMS_SEAL_ROWS)?;
                if bms.rotated() {
                    integer(spec, "rht_layout_version", cuteafd_core::RHT_LAYOUT_VERSION as usize)?;
                    ensure!(spec.geometry["base_layout"] == bms.unrotated_sealer_base().label(),
                        "{}: dense rotated BMS base_layout mismatch", spec.name);
                } else {
                    ensure!(spec.geometry.get("rht_layout_version").is_none(),
                        "{}: unrotated dense BMS must not declare rht_layout_version", spec.name);
                }
                if op == "attn_post" {
                    let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
                    ensure!(spec.geometry["kv_cache"] == bms.label(), "{}: dense BMS kv_cache mismatch", spec.name);
                    integer(spec, "kv_bms_page_version", cuteafd_core::KV_BMS_PAGE_VERSION as usize)?;
                    integer(spec, "staging_channels", channels)?;
                    integer(spec, "staging_row_bytes", channels * 2)?;
                }
            }
            if op == "attn_post" {
                integer(spec, "in_width", 2 * (cfg.heads + cfg.kv_heads) * cfg.head_dim)?;
                integer(spec, "rope_dim", cfg.rope_dim)?;
                number(spec, "rope_theta", cfg.rope_theta)?;
            } else {
                integer(spec, "page_rows", 64)?;
                let splits = full_gqa_splits_for_capacity(rows, spec, capacity)?;
                if format.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) {
                    ensure!(splits.max_splits == 1 && splits.split_chunk == 0,
                        "{}: dense rotated i4mr full_gqa must be single-split (max_splits=1, split_chunk=0)",
                        spec.name);
                }
                ensure!(spec.geometry["causal"] == true && spec.geometry["empty_rows_zero"] == true,
                    "{}: dense attention requires causal traversal and zero inactive rows", spec.name);
            }
        }
        "bms_seal" | "bms_seal_from" => {
            let raw_bms = format.bms_layout().ok_or_else(|| anyhow::anyhow!("{}: BMS seal requires BMS layout", spec.name))?;
            ensure!(raw_bms != cuteafd_core::GqaBmsKvLayout::I8I4mr,
                "{}: dense rotated BMS KV layout i8:i4mr is not supported yet", spec.name);
            ensure!(spec.geometry.get("rht_layout_version").is_none(),
                "{}: dense BMS sealer must not declare rht_layout_version", spec.name);
            let bms = raw_bms.unrotated_sealer_base();
            let page = cuteafd_core::BmsPageLayout::gqa_rows(
                bms, cfg.kv_heads, cfg.head_dim, cfg.head_dim, cuteafd_core::KV_BMS_SEAL_ROWS);
            let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
            let mode = if op == "bms_seal" { "staging" } else { "launch_rows" };
            integer(spec, "kv_heads", cfg.kv_heads)?;
            integer(spec, "k_dim", cfg.head_dim)?;
            integer(spec, "v_dim", cfg.head_dim)?;
            ensure!(spec.geometry["kv_format"] == bms.label() && spec.geometry["kv_cache"] == bms.label()
                && spec.geometry["mode"] == mode, "{}: dense BMS seal format or mode mismatch", spec.name);
            integer(spec, "bms_version", cuteafd_core::KV_BMS_PAGE_VERSION as usize)?;
            integer(spec, "kv_bms_page_version", cuteafd_core::KV_BMS_PAGE_VERSION as usize)?;
            integer(spec, "page_rows", cuteafd_core::KV_BMS_SEAL_ROWS)?;
            integer(spec, "block_rows", cuteafd_core::KV_BMS_BLOCK_ROWS)?;
            integer(spec, "record_bytes", page.record)?;
            integer(spec, "header_bytes", page.header)?;
            integer(spec, "page_stride_bytes", page.stride())?;
            integer(spec, "staging_channels", channels)?;
            integer(spec, "staging_row_bytes", channels * 2)?;
        }
        "attn_o" => {
            integer(spec, "width", cfg.heads * cfg.head_dim)?;
            ensure!(spec.geometry["fp8_weights"] == false || spec.geometry["fp8_weights"] == "only", "{}: expected native checkpoint output projection", spec.name);
        }
        "ffn" => integer(spec, "intermediate", cfg.intermediate)?,
        "add" => (),
        _ => anyhow::bail!("unknown dense Qwen op {op}"),
    }
    Ok(())
}

pub fn validate_abi(op: &str, rows: usize, spec: &NativeProgram, kv: cuteafd_core::GqaRowServingLayout) -> Result<()> {
    validate_abi_for_capacity(op, rows, spec, kv, DecodeCapacity::M64)
}

fn validate_abi_for_capacity(op: &str, rows: usize, spec: &NativeProgram,
    kv: cuteafd_core::GqaRowServingLayout, capacity: DecodeCapacity) -> Result<()> {
    if kv.bms_layout() == Some(cuteafd_core::GqaBmsKvLayout::I8I4mr) {
        anyhow::bail!("{}: dense rotated BMS KV layout i8:i4mr is not supported yet", spec.name);
    }
    let is_bms = kv.bms_layout().is_some();
    let is_rotated_i4mr = kv == cuteafd_core::GqaRowServingLayout::I4mr;
    let is_bms_post = op == "attn_post" && is_bms;
    let mut pointers: Vec<&str> = match op {
        "norm" => vec!["x", "weight", "out"],
        "add" => vec!["a", "b", "out"],
        "gdn_commit" => vec!["state", "conv_state", "replay", "tables"],
        "gdn" => vec!["x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out",
            "conv_state", "state", "slots", "seq_first", "out"],
        "attn_projection" => vec!["x", "w_in", "scratch"],
        "attn_post" if is_bms_post && is_rotated_i4mr => vec!["proj", "q_norm", "k_norm", "rope_positions", "kv_slots",
            "kv_cache", "query", "gate", "staging", "staging_slots", "launch_rows", "k_signs", "v_signs"],
        "attn_post" if is_bms_post => vec!["proj", "q_norm", "k_norm", "rope_positions", "kv_slots",
            "kv_cache", "query", "gate", "staging", "staging_slots", "launch_rows"],
        "attn_post" => vec!["proj", "q_norm", "k_norm", "rope_positions", "kv_slots",
            "kv_cache", "query", "gate"],
        "full_gqa" if is_rotated_i4mr => vec!["query", "kv_cache", "positions", "page_table", "out", "scratch", "v_signs"],
        "full_gqa" => vec!["query", "kv_cache", "positions", "page_table", "out", "scratch"],
        "bms_seal" if is_bms => cuteafd_core::KV_BMS_SEAL_POINTERS.to_vec(),
        "bms_seal_from" if is_bms => cuteafd_core::KV_BMS_SEAL_FROM_POINTERS.to_vec(),
        "attn_o" => vec!["attn", "gate", "w_o", "out", "scratch"],
        "ffn" => vec!["x", "w_gate_up", "w_down", "out", "scratch"],
        _ => anyhow::bail!("unknown dense Qwen ABI {op} for KV layout {kv}"),
    };
    let fp8 = spec.geometry["fp8_weights"] == "only";
    if fp8 {
        pointers = match op {
            "gdn" => vec!["x", "w_qkvz_fp8", "w_qkvz_scale", "w_ba", "conv_w", "a_log", "dt_bias", "norm_w",
                "w_out_fp8", "w_out_scale", "conv_state", "state", "slots", "seq_first", "out"],
            "attn_projection" => vec!["x", "w_in_fp8", "w_in_scale", "scratch"],
            "attn_o" => vec!["attn", "gate", "w_o_fp8", "w_o_scale", "out", "scratch"],
            "ffn" => vec!["x", "w_gate_up_fp8", "w_gate_up_scale", "w_down_fp8", "w_down_scale", "out", "scratch"],
            _ => anyhow::bail!("unexpected FP8 projection ABI {op}"),
        };
    }
    if op == "gdn" {
        if rows == capacity.rows() { pointers.push("replay"); }
        pointers.push("scratch");
    }
    ensure!(spec.pointers == pointers, "{}: native pointer order differs from dense {op} ABI", spec.name);
    let expected_scalars: Vec<u8> = match op {
        "attn_post" if is_bms_post => b"ill".to_vec(),
        "bms_seal" => cuteafd_core::bms_seal_scalar_kinds(false),
        "bms_seal_from" => cuteafd_core::bms_seal_scalar_kinds(true),
        "gdn_commit" | "full_gqa" => b"iii".to_vec(),
        "gdn" if rows == capacity.rows() => b"ii".to_vec(),
        "attn_o" if fp8 && rows > capacity.rows() => b"ii".to_vec(),
        _ => b"i".to_vec(),
    };
    ensure!(spec.scalar_kinds == expected_scalars, "{}: dense scalar ABI differs", spec.name);
    if pointers.contains(&"scratch") {
        ensure!(spec.scratch.get("scratch").is_some_and(|&n| n > 0 && n % 1024 == 0),
            "{}: missing or unaligned scratch admission", spec.name);
    }
    Ok(())
}

/// Validate every native program in `(prefix, kv, fp8)` against `PROGRAMS.json`
/// entries, returning `(scratch_bytes, gdn_norm_dtype)`. Used by offline planning
/// for both the target model and checkpoint-native MTP so a variant missing from
/// the manifest or requiring larger shared scratch never passes planning.
pub fn validate_program_inventory(cfg: &Qwen35Config, entries: &[serde_json::Value], prefix: &str,
    kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> Result<(u64, DType)> {
    if let Some(bms) = kv.bms_layout() {
        let allowed_rotated = public_rht128_i4mr_prefix(cfg, kv, 1) == Some(prefix);
        ensure!(!bms.rotated() || allowed_rotated,
            "dense Qwen rotated BMS KV layout {} is not supported yet", bms.label());
    }
    validate_program_inventory_inner(cfg, entries, prefix, kv, fp8)
}

/// Crate-private BMS candidate inventory validator admitting rotated `i4mr` (with reused base
/// `i4m` sealers) while keeping `i8:i4mr` fail-closed.
#[cfg(test)]
pub fn validate_program_inventory_bms_candidate(cfg: &Qwen35Config, entries: &[serde_json::Value], prefix: &str,
    kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> Result<(u64, DType)> {
    if kv.bms_layout() == Some(cuteafd_core::GqaBmsKvLayout::I8I4mr) {
        anyhow::bail!("dense Qwen rotated BMS KV layout i8:i4mr is not supported yet");
    }
    validate_program_inventory_inner(cfg, entries, prefix, kv, fp8)
}

fn validate_program_inventory_inner(cfg: &Qwen35Config, entries: &[serde_json::Value], prefix: &str,
    kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> Result<(u64, DType)> {
    use anyhow::Context;
    require_bms_programs(prefix, kv, |name| entries.iter().any(|entry| entry["name"] == name))?;
    let mut scratch = 0u64;
    let mut norm = None;
    for (op, rows) in native_program_inventory_for_kv(fp8, kv) {
        let name = native_program_name(prefix, op, rows, kv, fp8);
        let entry = entries.iter().find(|entry| entry["name"] == name)
            .with_context(|| format!("missing native dense program {name}"))?;
        let spec = NativeProgram::from_manifest(entry)?;
        validate_projection_format(op, fp8, &spec)?;
        validate(cfg, op, rows, kv, &spec)?;
        validate_abi(op, rows, &spec, kv)?;
        if op == "full_gqa" {
            validate_full_gqa_splits_and_scratch(cfg, rows, &spec)?;
        }
        scratch = scratch.max(spec.scratch.values().copied().max().unwrap_or(0));
        if op == "gdn" {
            let dtype = norm_dtype(&spec)?;
            ensure!(norm.as_ref().is_none_or(|old| *old == dtype), "native GDN norm precision differs across shapes");
            norm = Some(dtype);
        }
    }
    ensure!(scratch > 0, "dense native prefill requires nonzero scratch");
    Ok((scratch, norm.context("missing GDN precision")?))
}

/// M128 decode-only exports. BF16 projection shares the row-dynamic prefill program.
pub fn wide_decode_ops(fp8: bool) -> impl Iterator<Item = &'static str> {
    ["gdn_commit", "gdn", "full_gqa", "attn_o", "ffn"].into_iter()
        .chain(fp8.then_some("attn_projection"))
}

/// Qualifies the M128 full_gqa reader against the admitted M64 split reduction recipe.
fn validate_wide_gqa_reader(cfg: &Qwen35Config, kv: cuteafd_core::GqaRowServingLayout,
    spec: &NativeProgram, expected: FullGqaSplits) -> Result<u64> {
    let capacity = DecodeCapacity::M128;
    let rows = capacity.rows();
    ensure!(kv.bms_layout().is_none() && spec.capacity_rows == rows as u64
        && spec.geometry["mode"] == "decode"
        && spec.geometry.get("live_rows").is_none_or(|v| v == false),
        "{}: exact M128 reader requires explicit decode phase and capacity", spec.name);
    validate_for_capacity(cfg, "full_gqa", rows, kv, spec, capacity)?;
    validate_abi_for_capacity("full_gqa", rows, spec, kv, capacity)?;
    ensure!(validate_full_gqa_splits_and_scratch_for_capacity(cfg, rows, spec, capacity)? == expected,
        "{}: wide decode cannot change the narrow split reduction recipe", spec.name);
    let bytes = spec.scratch.get("scratch").copied().unwrap_or(0);
    ensure!(bytes >= full_attention_scratch_bytes(cfg, rows, expected.max_splits)?,
        "{}: wide full GQA scratch undercharges partial/LSE extent", spec.name);
    Ok(bytes)
}

/// Compare the M128 decode subset with the M64 reader from the same publication.
pub fn validate_wide_decode_candidate(cfg: &Qwen35Config, entries: &[serde_json::Value],
    prefix: &str, kv: cuteafd_core::GqaRowServingLayout, fp8: bool) -> Result<(u64, DType)> {
    use anyhow::Context;
    ensure!(kv.bms_layout().is_none(), "dense wide BMS is not implemented");
    let lookup = |name: &str| {
        let mut matching = entries.iter().filter(|entry| entry["name"] == name);
        let entry = matching.next().with_context(|| format!("missing dense wide program {name}"))?;
        ensure!(matching.next().is_none(), "duplicate dense wide program {name}");
        NativeProgram::from_manifest(entry)
    };
    let narrow = lookup(&native_program_name(prefix, "full_gqa", VERIFY_ROWS, kv, fp8))?;
    let expected = validate_full_gqa_splits_and_scratch(cfg, VERIFY_ROWS, &narrow)?;
    validate_wide_decode_specs(cfg, prefix, kv, fp8, expected, lookup)
}

/// The runtime supplies card-selected descriptors from the linked program bank.
pub fn validate_wide_decode_specs(cfg: &Qwen35Config, prefix: &str, kv: cuteafd_core::GqaRowServingLayout,
    fp8: bool, expected: FullGqaSplits, mut lookup: impl FnMut(&str) -> Result<NativeProgram>) -> Result<(u64, DType)> {
    use anyhow::Context;
    let capacity = DecodeCapacity::M128;
    let width = capacity.rows();
    ensure!(match prefix { "qwen35" => is_qwen35_9b_geometry(cfg) && !fp8,
        "qwen38" => is_qwen38_geometry(cfg), _ => false },
        "unexported dense wide checkpoint geometry");
    ensure!(cfg.gdn.key_dim == 128 && cfg.gdn.value_dim == 128 && cfg.gdn.conv_kernel == 4,
        "dense Qwen exports require GDN128 and conv4");
    ensure!(kv.bms_layout().is_none(), "dense wide BMS is not implemented");
    let mut scratch = 0;
    let mut norm = None;
    for op in wide_decode_ops(fp8) {
        let name = native_program_name(prefix, op, width, kv, fp8);
        let spec = lookup(&name)?;
        ensure!(spec.name == name, "{name}: mismatched dense wide program");
        ensure!(spec.capacity_rows == width as u64, "{name}: wrong dense wide capacity");
        let rows = if op == "gdn_commit" { 0 } else { width };
        validate_projection_format(op, fp8, &spec)?;
        if op == "full_gqa" {
            validate_wide_gqa_reader(cfg, kv, &spec, expected)?;
        } else {
            validate_for_capacity(cfg, op, rows, kv, &spec, capacity)?;
            validate_abi_for_capacity(op, rows, &spec, kv, capacity)?;
        }
        if op == "gdn" {
            integer(&spec, "replay_rows", width)?;
            integer(&spec, "replay_bytes", NativeBuffers::for_decode_candidate(
                cfg, None, 0, 1, 0, kv, capacity)?.replay_per_layer)?;
            norm = Some(norm_dtype(&spec)?);
        }
        if fp8 && matches!(op, "gdn" | "attn_o" | "ffn" | "attn_projection") {
            ensure!(spec.geometry["mode"] == "decode", "{name}: wide decode requires explicit decode phase");
        }
        scratch = scratch.max(spec.scratch.values().copied().max().unwrap_or(0));
    }
    ensure!(scratch > 0, "wide dense workspace requires nonzero scratch");
    Ok((scratch, norm.context("missing wide GDN norm")?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate};

    fn cfg() -> Qwen35Config {
        Qwen35Config { hidden: 4096, intermediate: 12288, vocab: 248320,
            attention: vec![HybridAttention::Gdn, HybridAttention::Full], heads: 16, kv_heads: 4, head_dim: 256,
            gdn: GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
                conv_kernel: 4, output_gate: GdnOutputGate::Silu }, rope_dim: 64, rope_theta: 1e7,
            rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false }
    }

    #[test]
    fn dense_cpu_decode_owner_recipe_preserves_narrow_and_scales_candidate() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout as Kv;
        let cfg = cfg();
        let owners = [0, 1];
        for (placement, narrow) in [
            (None, NativeBuffers::new(&cfg, 4096, 16, 4)?),
            (Some((&owners[..], 0)), NativeBuffers::new_for_owners(&cfg, &owners, 0, 4096, 16, 4, Kv::Bf16)?),
            (Some((&owners[..], 1)), NativeBuffers::new_for_owners(&cfg, &owners, 1, 4096, 16, 4, Kv::Bf16)?),
        ] {
            assert_eq!(NativeBuffers::for_decode_candidate(&cfg, placement, 4096, 16, 4, Kv::Bf16,
                DecodeCapacity::M64)?, narrow);
            let wide = NativeBuffers::for_decode_candidate(&cfg, placement, 4096, 16, 4, Kv::Bf16,
                DecodeCapacity::M128)?;
            assert_wide_owners(&narrow, &wide);
        }
        for kv in [Kv::I4m, Kv::I8I4m, Kv::I4mr, Kv::I8I4mr] {
            assert!(NativeBuffers::for_decode_candidate(&cfg, None, 4096, 16, 4, kv,
                DecodeCapacity::M128).unwrap_err().to_string().contains("excludes BMS"));
            assert!(validate_wide_decode_candidate(&cfg, &[], "qwen35", kv, false)
                .unwrap_err().to_string().contains("BMS"));
        }
        assert!(NativeBuffers::new_for_kv(&cfg, 4096, 16, 4, Kv::Bf16)?.head_rows == 64);
        Ok(())
    }

    fn assert_wide_owners(narrow: &NativeBuffers, wide: &NativeBuffers) {
        assert_eq!(wide.replay_per_layer, 2 * narrow.replay_per_layer);
        assert_eq!(wide.logits, 2 * narrow.logits);
        assert_eq!(wide.commit, 2 * narrow.commit);
        assert_eq!(wide.verify[0], narrow.verify[0]);
        assert_eq!(wide.verify[1], 2 * narrow.verify[1]);
        assert_eq!(wide.verify[2], 2 * narrow.verify[2]);
        assert_eq!(wide.planes[12], 2 * narrow.planes[12]);
        assert_eq!(&wide.planes[..12], &narrow.planes[..12]);
        assert_eq!((wide.state_per_layer, wide.gdn_mark_bytes, wide.mark_bytes, wide.marks,
            wide.prefix, wide.ids, wide.head, wide.bms),
            (narrow.state_per_layer, narrow.gdn_mark_bytes, narrow.mark_bytes, narrow.marks,
            narrow.prefix, narrow.ids, narrow.head, narrow.bms));
        assert_eq!((narrow.head_rows, wide.head_rows), (64, 128));
    }

    #[test]
    #[ignore = "requires published PROGRAMS.json and dense Qwen checkpoint configs"]
    fn dense_cpu_decode_real_manifest_candidate() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout as Kv;
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN_DENSE_WIDE_CONFIGS")?);
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::env::var("CUTEAFD_QWEN_DENSE_WIDE_MANIFEST")?)?)?;
        let entries: Vec<_> = manifest["programs"].as_array().unwrap().iter()
            .filter(|p| matches!(p["family"].as_str(), Some("qwen35" | "qwen38"))).cloned().collect();
        for (prefix, config_name, fp8, expected_norm) in [
            ("qwen35", "qwen35-config.json", false, DType::F32),
            ("qwen38", "qwen38-config.json", false, DType::Bf16),
            ("qwen38", "qwen38-fp8-config.json", true, DType::Bf16),
        ] {
            let cfg = Qwen35Config::from_hf(&serde_json::from_slice(&std::fs::read(root.join(config_name))?)?)?;
            for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
                let (stock_scratch, stock_norm) = validate_program_inventory(&cfg, &entries, prefix, kv, fp8)?;
                assert!(stock_scratch > 0);
                assert_eq!(stock_norm, expected_norm);
                let (scratch, norm) = validate_wide_decode_candidate(&cfg, &entries, prefix, kv, fp8)?;
                assert_eq!(norm, expected_norm);
                // Conservatively pass identical max scratch to the owner
                // recipe comparison; this tests width, not cube residency.
                let scratch = usize::try_from(scratch.max(stock_scratch))?;
                let owners: Vec<usize> = (0..cfg.attention.len())
                    .map(|layer| usize::from(layer >= cfg.attention.len() / 2)).collect();
                for placement in [None, Some((&owners[..], 0)), Some((&owners[..], 1))] {
                    let narrow = match placement {
                        None => NativeBuffers::new_for_kv(&cfg, scratch, 64, 2, kv)?,
                        Some((owners, rank)) => NativeBuffers::new_for_owners(
                            &cfg, owners, rank, scratch, 64, 2, kv)?,
                    };
                    assert_eq!(NativeBuffers::for_decode_candidate(&cfg, placement, scratch, 64, 2,
                        kv, DecodeCapacity::M64)?, narrow);
                    let wide = NativeBuffers::for_decode_candidate(&cfg, placement, scratch, 64, 2,
                        kv, DecodeCapacity::M128)?;
                    assert_wide_owners(&narrow, &wide);
                }
                let gqa_name = native_program_name(prefix, "full_gqa", 128, kv, fp8);
                let gdn_name = native_program_name(prefix, "gdn", 128, kv, fp8);
                let gqa = entries.iter().position(|e| e["name"] == gqa_name).unwrap();
                let gdn = entries.iter().position(|e| e["name"] == gdn_name).unwrap();
                let mut invalid = entries.clone();
                invalid.remove(gdn);
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8)
                    .unwrap_err().to_string().contains("missing dense wide program"));
                invalid = entries.clone();
                invalid.push(entries[gdn].clone());
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8)
                    .unwrap_err().to_string().contains("duplicate dense wide program"));
                invalid = entries.clone();
                invalid[gqa]["geometry"]["mode"] = "prefill".into();
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8)
                    .unwrap_err().to_string().contains("explicit decode phase"));
                invalid[gqa] = entries[gqa].clone();
                invalid[gqa]["scratch_bytes_at_capacity"]["scratch"] = 1024.into();
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8).is_err());
                invalid[gqa] = entries[gqa].clone();
                invalid[gdn]["geometry"]["replay_rows"] = 64.into();
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8)
                    .unwrap_err().to_string().contains("replay_rows"));
                invalid[gdn] = entries[gdn].clone();
                invalid[gdn]["capacity_rows"] = 64.into();
                assert!(validate_wide_decode_candidate(&cfg, &invalid, prefix, kv, fp8)
                    .unwrap_err().to_string().contains("wrong dense wide capacity"));
                println!("{prefix} fp8={fp8} KV={kv}: published M64 and M128 program checks; candidate owner extents verified on both rank splits");
            }
        }
        Ok(())
    }

    #[test]
    fn native_fp8_header_inventory_charges_scales_and_keeps_bf16_gates() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CheckpointTensor};
        let cfg = cfg();
        let mut checkpoint = Checkpoint { view: None, snapshot: Default::default(), config: serde_json::json!({}),
            quantize_config: None, weight_map: Default::default(), tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
        let mut add = |name: String, dtype, shape: Vec<usize>, byte_length| checkpoint.tensors.push(CheckpointTensor {
            shard: "model.safetensors".into(), meta: cuteafd_loader_io::SafetensorsTensorMetadata {
                name, dtype, shape, byte_offset: 0, byte_length } });
        for name in ["embed_tokens.weight", "norm.weight"] {
            add(format!("model.language_model.{name}"), DType::Bf16, vec![128], 256);
        }
        add("lm_head.weight".into(), DType::Bf16, vec![128], 256);
        for (index, kind) in cfg.attention.iter().enumerate() {
            let prefix = format!("model.language_model.layers.{index}.");
            let mut ordinary = vec!["input_layernorm.weight", "post_attention_layernorm.weight"];
            let mut projections = vec!["mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"];
            if *kind == HybridAttention::Gdn {
                ordinary.extend(["linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
                    "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.norm.weight"]);
                projections.extend(["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]);
            } else {
                ordinary.extend(["self_attn.q_norm.weight", "self_attn.k_norm.weight"]);
                projections.extend(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]);
            }
            for name in ordinary { add(format!("{prefix}{name}"), DType::Bf16, vec![128], 256); }
            for name in projections {
                add(format!("{prefix}{name}.weight"), DType::F8E4M3, vec![128, 128], 16384);
                add(format!("{prefix}{name}.weight_scale_inv"), DType::Bf16, vec![1, 1], 2);
            }
        }
        let inventory = NativeWeights::native(&checkpoint, &cfg, DType::Bf16)?;
        assert_eq!(inventory.layers, [6 * 16384 + 4 * 256 + 2 * 256 + 2 * 256 + 3 * 512 + 256,
            7 * 16384 + 4 * 256 + 4 * 256]);
        for tensor in &mut checkpoint.tensors {
            if tensor.meta.name.ends_with("weight_scale_inv") {
                tensor.meta.dtype = DType::F32;
                tensor.meta.byte_length = 4;
            }
        }
        assert_eq!(NativeWeights::native(&checkpoint, &cfg, DType::Bf16)?, inventory);
        let scale = checkpoint.tensors.iter().position(|tensor| tensor.meta.name.ends_with("weight_scale_inv")).unwrap();
        checkpoint.tensors[scale].meta.shape = vec![2, 1];
        assert!(NativeWeights::native(&checkpoint, &cfg, DType::Bf16).is_err());
        checkpoint.tensors[scale].meta.shape = vec![1, 1];
        let gate = checkpoint.tensors.iter().position(|tensor| tensor.meta.name.ends_with("in_proj_a.weight")).unwrap();
        checkpoint.tensors[gate].meta.dtype = DType::F8E4M3;
        assert!(NativeWeights::native(&checkpoint, &cfg, DType::Bf16).is_err());
        checkpoint.tensors[gate].meta.dtype = DType::Bf16;
        checkpoint.tensors.remove(scale);
        assert!(NativeWeights::native(&checkpoint, &cfg, DType::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn target_and_mtp_inventory_only_names_their_selected_records() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8};
        for prefix in ["qwen35", "qwen38"] {
            let target = native_program_names(prefix, Fp8, true);
            let mtp = native_program_names(prefix, Bf16, false);
            for rows in [64, 4096] {
                let fp8 = format!("{prefix}_full_gqa_kv_fp8_m{rows}");
                let bf16 = format!("{prefix}_full_gqa_m{rows}");
                assert!(target.contains(&fp8) && !target.contains(&bf16));
                assert!(mtp.contains(&bf16) && !mtp.contains(&fp8));
                assert!(!target.contains(&format!("{prefix}_full_gqa_kv_i8_m{rows}")));
                assert!(!mtp.contains(&format!("{prefix}_full_gqa_kv_i8_m{rows}")));
            }
        }
    }

    #[test]
    fn integer_target_inventory_selects_only_exact_record_writer_and_readers() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8, I8I4, I4};
        for prefix in ["qwen35", "qwen38"] {
            for fp8 in [false, true] {
                let legacy = native_program_names(prefix, Fp8, fp8);
                for kv in [I8, I8I4, I4] {
                    let names = native_program_names(prefix, kv, fp8);
                    assert_eq!(names.len(), legacy.len());
                    for (actual, old) in names.iter().zip(&legacy) {
                        if old.contains("_kv_fp8") {
                            assert_eq!(*actual, old.replace("_kv_fp8", kv.program_suffix()));
                        } else { assert_eq!(actual, old); }
                    }
                    assert!(!names.contains(&native_program_name(prefix, "attn_post", 0, Bf16, fp8)));
                }
            }
        }
    }

    #[test]
    fn dense_integer_reader_geometry_is_record_exact() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{Fp8, I8, I8I4, I4};
        let cfg = cfg();
        for layout in [I8, I8I4, I4] {
            let bytes = layout.record_bytes(cfg.kv_heads, cfg.head_dim);
            let mut spec = NativeProgram { name: native_program_name("qwen35", "full_gqa", 64, layout, false),
                geometry: serde_json::json!({"max_rows":64,"heads":16,"kv_heads":4,
                    "head_dim":256,"record_bytes":bytes,"kv_format":layout.to_string(),"indexed":false,
                    "page_rows":64,"max_splits":1,"causal":true,"empty_rows_zero":true}),
                capacity_rows:64,pointers:vec![],scalar_kinds:vec![],scratch:Default::default() };
            validate(&cfg, "full_gqa", 64, layout, &spec)?;
            assert!(validate(&cfg, "full_gqa", 64, Fp8, &spec).is_err());
            spec.geometry["record_bytes"] = (bytes+16).into();
            assert!(validate(&cfg, "full_gqa", 64, layout, &spec).is_err());
        }
        Ok(())
    }

    #[test]
    fn native_fp8_names_and_block_contract_match_offline_and_runtime_admission() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8};
        for rows in [64, 4096] {
            assert_eq!(native_program_name("qwen38", "attn_projection", rows, Fp8, true),
                format!("qwen38_attn_projection_fp8_m{rows}"));
            assert_eq!(native_program_name("qwen38", "attn_projection", rows, Fp8, false),
                "qwen38_attn_projection_m4096");
            assert_eq!(native_program_name("qwen38", "attn_post", rows, Fp8, true),
                "qwen38_attn_post_kv_fp8");
            assert_eq!(native_program_name("qwen38", "full_gqa", rows, Fp8, true),
                format!("qwen38_full_gqa_kv_fp8_m{rows}"));
            assert_eq!(native_program_name("qwen38", "gdn", rows, Bf16, true),
                format!("qwen38_gdn_fp8_m{rows}"));
            for op in ["gdn", "attn_projection", "attn_o", "ffn"] {
                let mut spec = NativeProgram { name: op.into(), geometry: serde_json::json!({
                    "fp8_weights":"only", "weight_block":[128,128]}), capacity_rows: rows as u64,
                    pointers: vec![], scalar_kinds: vec![], scratch: Default::default() };
                validate_projection_format(op, true, &spec)?;
                assert!(validate_projection_format(op, false, &spec).is_err());
                spec.geometry["weight_block"] = serde_json::json!([64, 128]);
                assert!(validate_projection_format(op, true, &spec).is_err());
                spec.geometry["fp8_weights"] = serde_json::json!(false);
                validate_projection_format(op, false, &spec)?;
                assert!(validate_projection_format(op, true, &spec).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn dense_full_gqa_split_contract_and_scratch_accounting_match_export_policy() -> Result<()> {
        let cfg9b = cfg();
        let cfg27b = Qwen35Config { hidden: 5120, intermediate: 17408, heads: 24,
            gdn: GdnGeometry { key_heads: 16, value_heads: 48, ..cfg9b.gdn }, ..cfg9b.clone() };
        // Dense Qwen 3.8 27B (24 heads, head_dim 256, max_splits 32): 789,504 B/row (~0.753 MiB/row).
        assert_eq!(full_attention_scratch_bytes(&cfg27b, 1, 32)?, 786_432 + 3_072);
        assert_eq!(full_attention_scratch_bytes(&cfg27b, 64, 32)?, 64 * 789_504);
        assert_eq!(full_attention_scratch_bytes(&cfg9b, 64, 32)?, 33_554_432 + 131_072);
        let mk = |rows: usize, geo: serde_json::Value| NativeProgram {
            name: format!("qwen38_full_gqa_m{rows}"), geometry: geo, capacity_rows: rows as u64,
            pointers: vec![], scalar_kinds: vec![], scratch: Default::default(),
        };
        let split_decode = mk(64, serde_json::json!({
            "max_rows": 64, "heads": 24, "kv_heads": 4, "head_dim": 256,
            "record_bytes": 4096, "kv_format": "bf16", "indexed": false,
            "page_rows": 64, "max_splits": 32, "split_chunk": 512, "per_row_splits": true,
            "causal": true, "empty_rows_zero": true
        }));
        validate(&cfg27b, "full_gqa", 64, cuteafd_core::GqaRowServingLayout::Bf16, &split_decode)?;
        assert_eq!(full_gqa_splits(64, &split_decode)?, FullGqaSplits { max_splits: 32, split_chunk: 512 });
        for bank in [DecodeCapacity::M64, DecodeCapacity::M128] {
            for rows in [1, 64, 96, 128, 4096] {
                let mut geometry = split_decode.geometry.clone();
                geometry["max_rows"] = serde_json::json!(rows);
                let spec = mk(rows, geometry);
                let expected = rows == 64 || (rows == 128 && bank == DecodeCapacity::M128);
                assert_eq!(full_gqa_splits_for_capacity(rows, &spec, bank).is_ok(), expected,
                    "rows={rows} bank={bank:?}");
            }
        }
        // Prefill must remain single-split.
        let split_prefill = mk(4096, serde_json::json!({
            "max_rows": 4096, "heads": 24, "kv_heads": 4, "head_dim": 256,
            "record_bytes": 4096, "kv_format": "bf16", "indexed": false,
            "page_rows": 64, "max_splits": 32, "split_chunk": 512, "per_row_splits": true,
            "causal": true, "empty_rows_zero": true
        }));
        assert!(validate(&cfg27b, "full_gqa", 4096, cuteafd_core::GqaRowServingLayout::Bf16, &split_prefill).is_err());
        // Missing split_chunk or per_row_splits fails closed.
        for bad in [
            serde_json::json!({"max_splits": 32, "split_chunk": 0, "per_row_splits": true}),
            serde_json::json!({"max_splits": 32, "split_chunk": 512, "per_row_splits": false}),
            serde_json::json!({"max_splits": 33, "split_chunk": 512, "per_row_splits": true}),
            serde_json::json!({"max_splits": 0, "split_chunk": 0, "per_row_splits": false}),
            serde_json::json!({"max_splits": 1, "split_chunk": 512, "per_row_splits": true}),
        ] {
            assert!(full_gqa_splits(64, &mk(64, bad.clone())).is_err(), "{bad}");
        }
        Ok(())
    }
}
