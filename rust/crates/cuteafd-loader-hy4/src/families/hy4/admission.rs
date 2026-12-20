//! One fact gatherer for Hy4 (`hy_v4_vl`) admission shared by `cuteafd plan --layout`
//! and `serve-hy4`. They differ only in [`Coordinator`] (a planned card forecast vs
//! one measured pre-weight CUDA sample per GPU). The result is the shared recipe
//! [`Hy4Inputs`], admitted by `placement::planner::solve_prepared`.
use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context as _;

use crate::{families::hy4::execution::IndexTopkScratch, families::hy4::execution::INDEX_PAGE_BYTES};
use crate::{families::hy4::weight_layout::fp8_role, families::hy4::weight_layout::target_arenas, families::hy4::weight_layout::target_mount_load};
use crate::families::hy4::Hy4Config;
use cuteafd_core::MlaKvLayout;
use crate::families::hy4_common::PAGE_ROWS;
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use crate::{placement::families::hy4, placement::families::hy4::Hy4Inputs, placement::families::hy4::LocalBacking, placement::families::hy4::LocalPackage, placement::families::hy4::SparkCharge, placement::families::hy4::LANES};
use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Context, placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::ArchContext, placement::AttentionPlacement, placement::LayerMode, placement::PoolFacts, placement::PoolMemory, placement::ResidentWeights, placement::SparkWorkingSet};
use cuteafd_loader_placement::{serving_capacity::PackedWeightRegions, serving_capacity::WeightArenaLayout};

/// A refusal both plan and serve report the same way: what failed and how to fix it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{what}")]
pub struct Refused {
    pub what: String,
    pub how: String,
}

fn refused(what: impl Into<String>, how: impl Into<String>) -> Refused {
    Refused {
        what: what.into(),
        how: how.into(),
    }
}

/// Shared fail-closed launch-regime check for Hy4 integer MLA KV records (`i8`, `i8:i8`, `i4`,
/// `i4:i8`). Called by `cuteafd plan` (settings-only and layout), `admission::gather`,
/// `cache_geometry`, and `serve-hy4` so launcher, planner, and server agree identically.
///
/// Only the regimes qualified on GPUs are admitted for integer MLA KV:
/// - 1x RTX whole attention (with or without TP1 DFly2)
/// - 2x RTX ContextSplit (`ATTENTION_PLACEMENT=auto|context`, with `SPECULATOR=off` or
///   default `TP2_DFLASH=on`)
///
/// BF16 and FP8 launches are unaffected and continue to work identically to `dev`.
pub fn validate_kv_launch(
    kv_format: MlaKvLayout,
    gpus: usize,
    attention: AttentionPlacement,
    dfly2: bool,
    tp2_dflash: bool,
) -> Result<(), Refused> {
    if kv_format.int().is_none() {
        return Ok(());
    }
    if gpus == 2 {
        match attention {
            AttentionPlacement::Heads => {
                return Err(refused(
                    format!(
                        "Hy4 2-GPU integer MLA_KV_CACHE={kv_format} does not support ATTENTION_PLACEMENT=heads"
                    ),
                    "Use ATTENTION_PLACEMENT=auto or context (ContextSplit) with integer MLA_KV_CACHE, or MLA_KV_CACHE=fp8 or bf16.",
                ));
            }
            AttentionPlacement::Layers => {
                return Err(refused(
                    format!(
                        "Hy4 2-GPU integer MLA_KV_CACHE={kv_format} does not support ATTENTION_PLACEMENT=layers"
                    ),
                    "Use ATTENTION_PLACEMENT=auto or context (ContextSplit) with integer MLA_KV_CACHE, or MLA_KV_CACHE=fp8 or bf16.",
                ));
            }
            AttentionPlacement::Context => {}
        }
        if dfly2 && !tp2_dflash {
            return Err(refused(
                format!(
                    "Hy4 2-GPU integer MLA_KV_CACHE={kv_format} with DFly2 does not support TP2_DFLASH=off"
                ),
                "Use default TP2_DFLASH=on (split DFly2 across both GPUs), SPECULATOR=off, or MLA_KV_CACHE=fp8 or bf16.",
            ));
        }
    }
    Ok(())
}

/// The coordinator edge: planned cards or measured pre-weight samples.
#[derive(Debug, Clone)]
pub enum Coordinator {
    /// Planned card caps in bytes per GPU.
    Planned { rtx_bytes: Vec<u64> },
    /// One CUDA sample per GPU before weights: `(physical_total, logical_cap, free)`
    /// plus pending unloaded code allowance per GPU.
    Measured {
        samples: Vec<(u64, u64, u64)>,
        loaded_code: Vec<u64>,
    },
}

impl Coordinator {
    pub fn gpus(&self) -> usize {
        match self {
            Self::Planned { rtx_bytes } => rtx_bytes.len(),
            Self::Measured { samples, .. } => samples.len(),
        }
    }

    pub fn effective_cap(&self, gpu: usize) -> u64 {
        match self {
            Self::Planned { rtx_bytes } => rtx_bytes[gpu],
            Self::Measured { samples, .. } => samples[gpu].0.min(samples[gpu].1),
        }
    }
}

/// Every operator input Hy4 admission reads, resolved once by the caller.
pub struct FactsRequest<'a> {
    pub checkpoint: &'a cuteafd_loader_placement::plan::Checkpoint,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    pub cfg: &'a Hy4Config,
    pub model_core: &'a BTreeMap<String, CoreProjection>,
    pub kv_format: MlaKvLayout,
    pub dfly2: bool,
    pub tp2_dflash: bool,
    pub manifest_path: Option<&'a Path>,
    pub coordinator: Coordinator,
    pub attention: AttentionPlacement,
    pub spark_ranks: usize,
    pub spark_bytes: Vec<u64>,
    pub prefill: PrefillShape,
    pub decode_rows: u32,
    /// Explicit context, or 0 for the checkpoint's maximum.
    pub context_tokens: u64,
    pub pool_tokens: Option<u64>,
    pub target_pool_tokens: Option<u64>,
    pub sequences: u64,
    pub host: (u64, u64),
    pub host_cache_bytes: Option<u64>,
    pub prefix_entries: u64,
    /// `--prefix-cache-mark-mib` in bytes and an explicit mark slot count: only a BMS launch has
    /// positional marks (its open-page staging, RFC #402 C6).
    pub prefix_mark_budget: u64,
    pub prefix_slots: Option<u64>,
    pub replies: cuteafd_core::spark_reply::SparkReplyFormats,
    pub decode_graphs: bool,
    /// Requested `--decode-graph-buckets` (#648); with the MLA record and decode rows it
    /// picks the bucketed or exact-row graph census ([`crate::families::hy4_common::buckets_charged`]).
    pub decode_graph_buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Bundled 40-layer ViT placement policy (`VISION`), replicas and host feature cache.
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
}

/// Shared installed RTX onboarding owners from the real expert catalog and
/// installed `exl3-hy4-k45-mul1` manifests. Returns `LocalPackage::Missing`
/// honestly whenever the package is absent or incompatible.
pub fn build_local_backings(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    manifest: Option<&Path>,
    gpus: usize,
    rows: u64,
) -> LocalPackage {
    let workspace = || -> anyhow::Result<LocalPackage> {
        anyhow::ensure!(
            (1..=2).contains(&gpus),
            "Hy4 local package requires one or two ranks"
        );
        let exl3 = catalog
            .exl3()
            .context("Hy4 RTX onboarding requires an EXL3 MUL1 expert catalog")?;
        let routed = catalog.routed_experts();
        let layers: Vec<usize> = (routed.first_layer..routed.layers).collect();
        let requests = cuteafd_loader_placement::placement::rtx_onboard::expert_workspace_requests(
            catalog, manifest, rows, gpus, "hy4",
        )?;
        let exl3_regions: Vec<Vec<(String, usize)>> = (0..gpus)
            .map(|gpu| {
                layers
                    .iter()
                    .map(|&layer| {
                        let layout =
                            exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, gpu)?;
                        let name = if gpus == 1 {
                            format!("BackboneFull {{ layer: {layer} }}.0")
                        } else {
                            format!("BackboneTp2 {{ layer: {layer}, rank: {gpu} }}.0")
                        };
                        Ok((name, layout.device_arena_layout()?.1))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let last = requests
            .len()
            .checked_sub(1)
            .context("Hy4 EXL3 output owner absent")?;
        let mut backings = Vec::with_capacity(layers.len() + 1);
        backings.push(Vec::new()); // count == 0
        for count in 1..=layers.len() {
            let selected = layers[..count].to_vec();
            let mut owners = Vec::with_capacity(gpus);
            for gpu in 0..gpus {
                let regions = exl3_regions[gpu][..count].to_vec();
                let id =
                    cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", gpu as i32, &regions)?;
                let workspace = requests
                    .iter()
                    .enumerate()
                    .map(|(index, &bytes)| {
                        (
                            if index == last {
                                "output".into()
                            } else {
                                format!("scratch.{index}")
                            },
                            bytes,
                        )
                    })
                    .collect();
                owners.push(LocalBacking {
                    gpu,
                    layers: selected.clone(),
                    arena: WeightArenaLayout::new(id, regions)?,
                    workspace,
                    // Hy4 TP2 reduces routed expert F32 partials through its shared PeerExchange
                    // FFN slot 1 (charged directly in `hy4.peer.{gpu}.*`).
                    tp2_rows: None,
                });
            }
            backings.push(owners);
        }
        Ok(LocalPackage::Installed { backings })
    };
    workspace().unwrap_or_else(|error| LocalPackage::Missing(format!("{error:#}")))
}

/// Measured Spark charges from the shared catalog, shared endpoint I/O census
/// (`SparkWorkingSet::rank_endpoints_io`), and recorded SM121 `exl3-hy4-k45-mul1`
/// owner census (`spark_slots::catalog_owner_bytes`). Zero hand formulas.
pub fn build_spark_charges(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    routed: &[usize],
    ranks: usize,
    prefill: PrefillShape,
    decode_rows: u32,
    capacity_rows: u64,
) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    if ranks == 0 {
        return Ok(vec![Vec::new(); routed.len() + 1]);
    }
    let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
        "hy4",
        &backend.exports(),
        Some(decode_rows),
        prefill.rows,
        prefill.waves,
    )?;
    let endpoint = cuteafd_core::SparkEndpoint {
        ring_depth: None,
        capacity: u32::try_from(capacity_rows)?,
        ingress: cuteafd_core::SparkIngress::Fp8K32,
        partial_reply_bytes: None,
    };
    let rings = cuteafd_loader_plan::plan::layout::spark_ring_geometry(LANES as usize);
    let rings = cuteafd_core::SparkRings {
        max_frame_bytes: rings.max_frame_bytes,
        depth: rings.depth,
        slot_bytes: rings.slot_bytes,
        alignment: rings.alignment,
    };
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .context("Spark runtime residual")?;
    let geometry = cuteafd_core::ExpertGeometry::HY4;

    (0..=routed.len())
        .map(|count| {
            let working = SparkWorkingSet {
                rtx_layers: routed[..count].to_vec(),
                spark_layers: routed[count..].to_vec(),
                spark_ranks: ranks,
                prefill_lanes: LANES,
            };
            (0..ranks)
                .map(|rank| {
                    if count == routed.len() {
                        return Ok(SparkCharge {
                            experts: 0,
                            owners: 0,
                            runtime: 0,
                        });
                    }
                    let io = working.rank_endpoints_io(rank, geometry, &[endpoint], rings)?;
                    let owner_ws = executions
                        .workspace_bytes(|extent| {
                            cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(
                                catalog, "hy4", &working, rank, extent,
                            )
                        })?
                        .and_then(|bytes| bytes.total())
                        .context("Hy4 Spark owner sum overflow")?;
                    let owners = [
                        io.intake,
                        io.host_exchange,
                        io.row_indices,
                        io.mapped_rings,
                        io.endpoint_staging,
                        owner_ws,
                    ]
                    .into_iter()
                    .try_fold(0u64, |sum, bytes| sum.checked_add(bytes))
                    .context("Hy4 Spark owners overflow")?;
                    let regions = working
                        .spark_layers
                        .iter()
                        .map(|&layer| catalog.exl3_spark_arena_bytes(layer, ranks).map(|b| b[rank]))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    let resident = PackedWeightRegions::new(
                        regions
                            .into_iter()
                            .map(usize::try_from)
                            .collect::<Result<Vec<_>, _>>()?,
                    )?
                    .bytes as u64;
                    Ok(SparkCharge {
                        experts: resident,
                        owners,
                        runtime,
                    })
                })
                .collect()
        })
        .collect()
}

/// Gather every admitted Hy4 owner fact into the shared [`Hy4Inputs`] recipe.
pub fn gather(request: &FactsRequest<'_>) -> Result<Hy4Inputs, Refused> {
    let cfg = request.cfg;
    let gpus = request.coordinator.gpus();
    let ranks = request.spark_ranks;
    if !matches!(gpus, 1 | 2) {
        return Err(refused(
            format!("Hy4 needs one or two coordinator GPUs, not {gpus}"),
            "Use --rtx 1 or --rtx 2.",
        ));
    }
    // Before anything that depends on the drafter's ranks, such as the programs it needs.
    if request.tp2_dflash && (!request.dfly2 || gpus != 2) {
        return Err(refused(
            "Hy4 TP2_DFLASH requires two coordinator GPUs and DFly2",
            "Use two RTX GPUs with SPECULATOR=dfly2, or set TP2_DFLASH=off.",
        ));
    }
    validate_kv_launch(
        request.kv_format,
        gpus,
        request.attention,
        request.dfly2,
        request.tp2_dflash,
    )?;
    let modes = hy4::layer_modes(cfg, gpus, request.attention);
    let context_split = modes.iter().any(|m| *m == LayerMode::ContextSplit);
    // Verify required integer MLA KV programs early, before target/Spark/draft inventory work.
    let records = super::records::record_programs(
        request.kv_format,
        crate::families::hy4_records::RecordScope {
            gpus,
            context_split,
            draft_tp: request.dfly2.then_some(if request.tp2_dflash { 2 } else { 1 }),
        },
    );
    crate::families::hy4_records::require_installed("Hy4", request.manifest_path, &records)
        .map_err(|error| {
            refused(
                format!("{error:#}"),
                "Use a build that exports this record's Hy4 programs, or MLA_KV_CACHE=fp8 or bf16.",
            )
        })?;
    if request.spark_bytes.len() != ranks {
        return Err(refused(
            format!(
                "Hy4 Spark memory vector length {} differs from {ranks} ranks",
                request.spark_bytes.len()
            ),
            "Provide one Spark memory cap per configured rank.",
        ));
    }

    request
        .checkpoint
        .validate_fp8_roles_where(
            "hy4",
            |name| !name.ends_with(".self_attn.kv_b_proj.weight"),
            fp8_role,
        )
        .map_err(|error| {
            refused(
                format!("Hy4 fp8-compact validation refused: {error:#}"),
                "Ensure every fp8-compact core weight is a BF16 matrix with whole 128x128 blocks.",
            )
        })?;

    let shape = request.prefill;
    let targets = target_arenas(request.checkpoint, cfg, request.model_core, &modes, gpus)
        .map_err(|error| {
            refused(
                format!("Hy4 packed target arena refused: {error:#}"),
                "Check checkpoint core headers and selected MC view.",
            )
        })?;
    if request.decode_rows > 64 {
        let fp8_layouts: Vec<(&str, &cuteafd_loader_placement::formats::native_attention::NativeLayout)> = targets
            .iter()
            .flat_map(|target| target.fp8.iter().map(|(stem, layout)| (stem.as_str(), layout)))
            .collect();
        let draft_tp = request.dfly2.then_some(if request.tp2_dflash { 2 } else { 1 });
        match request.manifest_path {
            Some(manifest_path) => {
                crate::families::hy4_records::require_hy4_wide_decode_installed(
                    manifest_path,
                    gpus,
                    request.kv_format,
                    context_split,
                    draft_tp,
                    request.decode_rows as usize,
                    &fp8_layouts,
                )
                .map_err(|error| {
                    refused(
                        format!("Hy4 DECODE_ROWS={} manifest check refused: {error:#}", request.decode_rows),
                        "Use a build that exports Hy4 m128 wide decode programs, or set DECODE_ROWS=64.",
                    )
                })?;
            }
            None if matches!(request.coordinator, Coordinator::Measured { .. }) => {
                return Err(refused(
                    format!("Hy4 DECODE_ROWS={} serving requires an installed PROGRAMS.json manifest", request.decode_rows),
                    "Supply --manifest pointing to a PROGRAMS.json containing Hy4 m128 programs, or set DECODE_ROWS=64.",
                ));
            }
            None => {
                // No-manifest offline estimation: validate FP8 shapes/row ceilings without requiring PROGRAMS.json.
                crate::families::hy4_records::validate_hy4_native_fp8_decode(
                    "Hy4",
                    &fp8_layouts,
                    request.decode_rows as usize,
                    None,
                )
                .map_err(|error| {
                    refused(
                        format!("Hy4 DECODE_ROWS={} native FP8 validation refused: {error:#}", request.decode_rows),
                        "Use supported fp8-compact shapes or DECODE_ROWS=64.",
                    )
                })?;
            }
        }
    }

    let context_tokens = if request.context_tokens == 0 {
        cfg.max_position as u64
    } else {
        request.context_tokens.min(cfg.max_position as u64)
    };
    let context = Context::resolve(
        context_tokens,
        (request.context_tokens > 0).then_some(context_tokens),
    );

    let page_rows = if context_split {
        2 * PAGE_ROWS as u64
    } else {
        PAGE_ROWS as u64
    };
    let kv_page_bytes = request.kv_format.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS) as u64;
    let idx_page_bytes = INDEX_PAGE_BYTES as u64;
    let bytes_per_page_on = |gpu: usize| -> u64 {
        let mut owned_kv = 0u64;
        let mut owned_full_idx = 0u64;
        for (layer, &mode) in modes.iter().enumerate() {
            let owns = match mode {
                LayerMode::Whole { gpu: owner, .. } => usize::from(owner) == gpu,
                LayerMode::HeadSplit | LayerMode::ContextSplit => true,
            };
            if !owns {
                continue;
            }
            owned_kv += 1;
            if cfg.is_full_indexer(layer) {
                owned_full_idx += 1;
            }
        }
        owned_kv * kv_page_bytes + owned_full_idx * idx_page_bytes
    };
    let bytes_per_page_total: u64 = (0..gpus).map(bytes_per_page_on).sum();
    let mut facts = PoolFacts::new(context, request.pool_tokens.filter(|&n| n > 0), page_rows);
    facts.memory = (0..gpus)
        .map(|gpu| PoolMemory {
            available_bytes: request.coordinator.effective_cap(gpu),
            bytes_per_unit: bytes_per_page_on(gpu),
        })
        .collect();
    facts.target = request.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts).map_err(|error| {
        refused(
            format!("Hy4 pool policy refused: {error}"),
            "Supply consistent KV target, min and max bounds.",
        )
    })?;

    let routed = cfg.routed_layers();
    let capacity_rows = shape.rows.max(u64::from(request.decode_rows));
    let link_shape = PrefillShape {
        rows: capacity_rows,
        waves: shape.waves,
    };
    let local = build_local_backings(request.catalog, request.manifest_path, gpus, capacity_rows);
    let spark = build_spark_charges(request.catalog, &routed, ranks, shape, request.decode_rows, capacity_rows).map_err(|error| {
        refused(
            format!("Hy4 Spark charge census refused: {error:#}"),
            "Use a supported Spark world (TP3..=TP8) with an EXL3 MUL1 checkpoint.",
        )
    })?;

    let head_gpu = if modes
        .iter()
        .all(|m| matches!(m, LayerMode::HeadSplit | LayerMode::ContextSplit))
    {
        0u8
    } else {
        (gpus - 1) as u8
    };
    let links = hy4::spark_link(head_gpu, ranks, link_shape, request.replies).map_err(|error| {
        refused(
            format!("Hy4 Spark transport refused: {error}"),
            "Use supported Spark rank count and prefill shape.",
        )
    })?;

    let (host_total, host_available) = request.host;
    // Pages are the whole state, except a BMS launch's open page: its positional marks keep the
    // staged rows of every DSA layer (RFC #402 C6). Both ranks of a page-parity pair stage every
    // row, so a mark is one rank's segment.
    let bms_marks = request.kv_format.is_bms()
        .then_some(cuteafd_core::BmsMarkSegment { layers: cfg.layers, channels: cuteafd_core::KV_BMS_MLA_CHANNELS });
    let host_geometry = {
        let pages = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: page_rows,
            page_bytes: bytes_per_page_total,
            mark_bytes: 0,
            draft_bytes: 0, draft_page_bytes: 0,
        };
        match bms_marks {
            Some(segment) => pages.with_bms_marks(segment)
                .ok_or_else(|| refused("Hy4 BMS prefix mark overflow", "Use a supported KV record."))?,
            None => pages,
        }
    };
    let prefix_mark_slots = match bms_marks {
        Some(_) if request.prefix_entries > 0 => request.prefix_slots.unwrap_or_else(|| {
            cuteafd_core::prefix::mark_slots_with_host(request.sequences, request.prefix_entries,
                host_geometry.mark_bytes, request.prefix_mark_budget, request.host_cache_bytes != Some(0))
        }),
        _ => 0,
    } as usize;
    let host_chunk_bytes = host_geometry.chunk_bytes();
    let host_quota = if request.host_cache_bytes == Some(0) || request.prefix_entries == 0 {
        0u64
    } else {
        host_geometry.resolve(
            request.host_cache_bytes,
            context.maximum,
            request.sequences,
            host_total,
            host_chunk_bytes,
        )
        .ok_or_else(|| {
            refused(
                "Hy4 host prefix quota overflow",
                "Disable host retention or supply a supported quota.",
            )
        })?
    };
    let host_prefix = cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
        quota_bytes: host_quota,
        chunk_bytes: host_chunk_bytes.min(host_quota.max(1)),
    };
    let host_headroom = cuteafd_loader_placement::placement::reserve::host(host_total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR);

    let index_topk = IndexTopkScratch::resolve_for_rows(
        request.manifest_path,
        gpus,
        context_split,
        usize::try_from(context.maximum)
            .map_err(|_| refused("Hy4 context overflow", "Use a supported context length."))?,
        request.decode_rows as usize,
    )
    .map_err(|error| {
        refused(
            format!("Hy4 IndexCache top-k scratch resolution refused: {error:#}"),
            "Check PROGRAMS.json and context length.",
        )
    })?;

    let mut budgets: Vec<Budget> = Vec::with_capacity(gpus + ranks + 1);
    let mut code = Vec::with_capacity(gpus);
    let mut graph_reserve = Vec::with_capacity(gpus);
    let graph_layout = super::graph_reserve::Layout::resolve(gpus, ranks, request.attention);
    let twins = crate::families::hy4_common::live_twins_proof(request.manifest_path, ["hy4", "hy42"][usize::from(gpus == 2)]).is_ok();
    let buckets = crate::families::hy4_common::buckets_charged(request.decode_graph_buckets, super::graph_reserve::BUCKETS_QUALIFIED,
        request.decode_graphs, request.decode_rows, request.kv_format.is_bms(), twins);
    match &request.coordinator {
        Coordinator::Planned { rtx_bytes } => {
            for (gpu, &cap) in rtx_bytes.iter().enumerate() {
                let arch = ArchContext::for_device("sm_120", cap);
                budgets.push(hy4::planned_budget(gpu as u8, cap, cap, arch.context_bytes));
                code.push(
                    cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                        "hy4",
                        "exl3",
                        gpus == 2,
                        gpu as u8,
                        arch,
                        None,
                    )
                    .bytes,
                );
                let gr = super::graph_reserve::reserve_policy_for_rows(
                    graph_layout, gpus, gpu, request.decode_rows, request.decode_graphs, buckets,
                )
                    .map_err(|error| {
                        refused(
                            format!("Hy4 graph reserve refused: {error}"),
                            "Check GPU_GRAPH_RESERVE.",
                        )
                    })?
                    .bytes;
                graph_reserve.push(gr);
            }
        }
        Coordinator::Measured { samples, loaded_code } => {
            if loaded_code.len() != gpus {
                return Err(refused(
                    "Hy4 measured loaded_code count differs from GPUs",
                    "Sample one pending code allowance per coordinator GPU.",
                ));
            }
            for (gpu, &(total, logical, free)) in samples.iter().enumerate() {
                budgets.push(hy4::measured_budget(gpu as u8, total, logical, free));
                code.push(loaded_code[gpu]);
                let gr = super::graph_reserve::reserve_policy_for_rows(
                    graph_layout, gpus, gpu, request.decode_rows, request.decode_graphs, buckets,
                )
                    .map_err(|error| {
                        refused(
                            format!("Hy4 graph reserve refused: {error}"),
                            "Check GPU_GRAPH_RESERVE.",
                        )
                    })?
                    .bytes;
                graph_reserve.push(gr);
            }
        }
    }

    for (rank, &cap) in request.spark_bytes.iter().enumerate() {
        budgets.push(Budget {
            id: format!("spark{rank}"),
            locations: vec![Location {
                device: Device::Spark(rank as u8),
                domain: Domain::Managed,
            }],
            physical_bytes: cap,
            logical_bytes: cap,
            baseline: Baseline::Forecast {
                occupied: 0,
                source: "Spark worker arena owned by the serving process".into(),
                assumed: false,
            },
            headroom: cuteafd_loader_placement::placement::reserve::spark(),
        });
    }
    budgets.push(Budget {
        id: "host".into(),
        locations: vec![Location::HOST, Location::PINNED],
        physical_bytes: host_total,
        logical_bytes: host_total,
        baseline: Baseline::Forecast {
            occupied: host_total.saturating_sub(host_available),
            source: "host memory occupied outside cuteafd".into(),
            assumed: false,
        },
        headroom: host_headroom,
    });

    let target_mount_load = target_mount_load(request.checkpoint, gpus).map_err(|error| {
        refused(
            format!("Hy4 dense load staging refused: {error:#}"),
            "Check dense tensor header extents.",
        )
    })?;

    let vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(
        request.checkpoint,
        request.vision,
        request.vision_replicas,
        &budgets,
        request
            .media_cache_bytes
            .unwrap_or((8 << 30).min(host_total / 20)),
    )
    .map_err(|error| {
        refused(
            format!("Hy4 bundled vision inventory refused: {error:#}"),
            "Supply the bundled vit.* tower tensors or use VISION=off.",
        )
    })?;
    let draft = request
        .dfly2
        .then(|| {
            use super::{draft, Hy4DflyConfig};
            let checkpoint = request.checkpoint;
            let config = Hy4DflyConfig::from_hf(
                &checkpoint.config,
                "Hy4",
                cfg.layers,
                cfg.vocab_size,
            )?
            .context("no bundled DFly2 config")?;
            let source = checkpoint
                .view
                .as_ref()
                .map(|view| {
                    cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(
                        view,
                        "Hy4 DFly2",
                        |name| name.starts_with(draft::PREFIX),
                    )
                })
                .transpose()?;
            draft::Admission::new_tp_with_context(
                source.as_ref().unwrap_or(checkpoint),
                cfg,
                &config,
                request.model_core,
                request.kv_format,
                request.sequences as usize,
                request.decode_rows as usize,
                if request.tp2_dflash { 2 } else { 1 },
                context_split,
            )
        })
        .transpose()
        .map_err(|error| {
            refused(
                format!("Hy4 DFly2 admission refused: {error:#}"),
                "Use a supported bundled Hy4 drafter or SPECULATOR=off.",
            )
        })?;

    let fused_mul1_head = crate::families::hy4_common::manifest_supports_mul1_head(
        request.manifest_path,
        targets.iter().filter_map(|target| target.core.get(crate::families::hy4_common::HEAD_STEM)),
    )
    .map_err(|error| {
        refused(
            format!("Hy4 fused MUL1 lm_head manifest check refused: {error:#}"),
            "Rebuild or supply a valid PROGRAMS.json matching the runtime ABI v16 contract.",
        )
    })?;

    Ok(Hy4Inputs {
        cfg: cfg.clone(),
        vision,
        kv_format: request.kv_format,
        gpus,
        spark_ranks: ranks,
        context,
        pool,
        prefill: shape,
        decode_rows: request.decode_rows,
        sequences: request.sequences,
        prefix_mark_slots,
        targets,
        fused_mul1_head,
        target_prefill: None,
        target_mount_load,
        draft,
        index_topk,
        placement: request.attention,
        modes,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry {
            layers: cfg.layers,
            experts: cfg.experts,
            topk: cfg.topk,
            routed_layers: routed.clone(),
        }),
        routed,
        local,
        spark,
        links,
        budgets,
        code,
        graph_reserve,
        host_prefix,
        resident_weight_limit: request.resident_weight_limit,
    })
}
