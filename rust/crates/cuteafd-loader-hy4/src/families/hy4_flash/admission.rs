//! One fact gatherer for Hy4-flash admission shared by `cuteafd plan --layout`
//! and `serve-hy4f`. They differ only in [`Coordinator`] (a planned card forecast
//! vs one measured pre-weight CUDA sample per GPU). The result is the shared
//! recipe [`Hy4Inputs`], admitted by `placement::planner::solve`.
use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context as _;

use crate::{families::hy4_flash::engram::engram_placement, families::hy4_flash::engram::{EngramRows, Hy4EngramShape}};
use crate::{families::hy4_flash::execution::CacheLayout, families::hy4_flash::execution::INDEX_GROUP_RECORD_BYTES, families::hy4_flash::execution::PAGE_ROWS};
use crate::{families::hy4_flash::weight_layout::fp8_role, families::hy4_flash::weight_layout::target_arenas};
use crate::families::hy4_flash::Hy4FlashConfig;
use cuteafd_core::{expert_geometry::SparkWorkspaceBytes, MlaKvLayout};
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use crate::{placement::families::hy4_flash, placement::families::hy4_flash::Hy4Inputs, placement::families::hy4_flash::LocalBacking, placement::families::hy4_flash::LocalPackage, placement::families::hy4_flash::SparkCharge, placement::families::hy4_flash::LANES};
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
    Refused { what: what.into(), how: how.into() }
}

/// The coordinator edge: planned cards or measured pre-weight samples.
#[derive(Debug, Clone)]
pub enum Coordinator {
    /// Planned card caps in bytes per GPU.
    Planned { rtx_bytes: Vec<u64> },
    /// One CUDA sample per GPU before weights: `(physical_total, logical_cap, free)`
    /// plus pending unloaded code allowance per GPU.
    Measured { samples: Vec<(u64, u64, u64)>, loaded_code: Vec<u64> },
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

/// The routed experts of a launch and the programs that run them.
#[derive(Clone, Copy)]
pub enum Experts<'a> {
    Exl3(&'a cuteafd_loader_placement::OfficialV41Catalog),
    /// A FITQ 2.0 package. Its launch also has the programs of the dense part.
    Fitq2(&'a super::fitq2::launch::Launch),
}

/// Every operator input Hy4-flash admission reads, resolved once by the caller.
pub struct FactsRequest<'a> {
    pub checkpoint: &'a cuteafd_loader_placement::plan::Checkpoint,
    pub experts: Experts<'a>,
    pub cfg: &'a Hy4FlashConfig,
    pub model_core: &'a BTreeMap<String, CoreProjection>,
    pub kv_format: MlaKvLayout,
    /// SWA-512 ring records (`SWA_KV_CACHE` latent, `kv_format`'s RoPE key).
    pub swa_format: MlaKvLayout,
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
    pub prefix_mark_budget: u64,
    pub prefix_slots: Option<u64>,
    pub replies: cuteafd_core::spark_reply::SparkReplyFormats,
    pub decode_graphs: bool,
    /// Requested `--decode-graph-buckets` (#648); with the MLA record and decode rows it
    /// picks the bucketed or exact-row graph census ([`crate::families::hy4_common::buckets_charged`]).
    pub decode_graph_buckets: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    pub expert_usage: bool,
    pub resident_weight_limit: Option<ResidentWeights>,
    /// Bundled ViT placement policy (`VISION`), replicas and host feature cache.
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
    /// Exclusive whole-page KV tiering mode (`--kv-tier`, default `Off`; `#1521`).
    pub kv_tier: cuteafd_core::prefix::KvTierPlanMode,
}

/// Shared installed RTX onboarding owners from the real expert catalog and
/// installed `exl3-hy4f-k45-mul1` manifests. Returns `LocalPackage::Missing`
/// honestly whenever the package is absent or incompatible.
pub fn build_local_backings(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    manifest: Option<&Path>,
    gpus: usize,
    rows: u64,
) -> LocalPackage {
    let workspace = || -> anyhow::Result<LocalPackage> {
        anyhow::ensure!((1..=2).contains(&gpus), "Hy4-flash local package requires one or two ranks");
        let exl3 = catalog
            .exl3()
            .context("Hy4-flash RTX onboarding requires an EXL3 MUL1 expert catalog")?;
        let routed = catalog.routed_experts();
        let layers: Vec<usize> = (routed.first_layer..routed.layers).collect();
        let requests = cuteafd_loader_placement::placement::rtx_onboard::expert_workspace_requests(
            catalog, manifest, rows, gpus, "hy4f",
        )?;
        let exl3_regions: Vec<Vec<(String, usize)>> = (0..gpus)
            .map(|gpu| {
                layers
                    .iter()
                    .map(|&layer| {
                        let layout = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, gpu)?;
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
            .context("Hy4-flash EXL3 output owner absent")?;
        let mut backings = Vec::with_capacity(layers.len() + 1);
        backings.push(Vec::new()); // count == 0
        for count in 1..=layers.len() {
            let selected = layers[..count].to_vec();
            let mut owners = Vec::with_capacity(gpus);
            for gpu in 0..gpus {
                let regions = exl3_regions[gpu][..count].to_vec();
                let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", gpu as i32, &regions)?;
                let workspace = requests
                    .iter()
                    .enumerate()
                    .map(|(index, &bytes)| {
                        (
                            if index == last { "output".into() } else { format!("scratch.{index}") },
                            bytes,
                        )
                    })
                    .collect();
                owners.push(LocalBacking {
                    gpu,
                    layers: selected.clone(),
                    arena: WeightArenaLayout::new(id, regions)?,
                    workspace,
                    // Hy4-flash TP2 currently reduces expert partials through SharedScratch::delta_f32
                    // rather than a separate PeerExchange; keep tp2_rows None until PeerExchange lands.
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
/// (`SparkWorkingSet::rank_endpoints_io`), and recorded SM121 `exl3-hy4f-k45-mul1`
/// owner census (`spark_slots::catalog_owner_bytes`). Zero hand formulas.
pub fn build_spark_charges(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    routed: &[usize],
    ranks: usize,
    prefill: PrefillShape,
    decode_rows: u32,
    capacity_rows: u64,
) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
    spark_charges(routed, ranks, prefill, decode_rows, capacity_rows, &backend.exports(),
        |working, rank, executions| executions
            .workspace_bytes(|extent| {
                cuteafd_loader_plan::plan::layout::spark_slots::catalog_owner_bytes(
                    catalog, "hy4_flash", working, rank, extent,
                )
            })?
            .context("Hy4-flash Spark owner sum overflow"),
        |working, rank| {
            let regions = working
                .spark_layers
                .iter()
                .map(|&layer| catalog.exl3_spark_arena_bytes(layer, ranks).map(|b| b[rank]))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok(PackedWeightRegions::new(
                regions
                    .into_iter()
                    .map(usize::try_from)
                    .collect::<Result<Vec<_>, _>>()?,
            )?
            .bytes as u64)
        },
        |_, _| Ok(0))
}

/// [`build_spark_charges`] of a FITQ 2.0 package.
fn fitq2_spark_charges(
    launch: &super::fitq2::launch::Launch,
    routed: &[usize],
    prefill: PrefillShape,
    decode_rows: u32,
    capacity_rows: u64,
) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    let ranks = launch.bank.sparks;
    let experts = (0..ranks).map(|rank| launch.spark_experts(rank)).collect::<anyhow::Result<Vec<_>>>()?;
    spark_charges(routed, ranks, prefill, decode_rows, capacity_rows, &launch.bank.spark_exports()?,
        |_, rank, executions| launch.bank.spark_workspace(rank, executions),
        |working, rank| Ok(experts[rank][working.spark_layers.len()].0),
        |working, rank| experts[rank][working.spark_layers.len()].1.clone())
}

/// The charges of every Spark by the number of routed layers the cards hold. `workspace` is what a Spark's
/// executions allocate, `arena` what its experts take, `load` what it holds beside them only while they load.
#[allow(clippy::too_many_arguments)]
fn spark_charges(
    routed: &[usize],
    ranks: usize,
    prefill: PrefillShape,
    decode_rows: u32,
    capacity_rows: u64,
    exports: &[u32],
    workspace: impl Fn(&SparkWorkingSet, usize, &cuteafd_core::SparkExecutions) -> anyhow::Result<SparkWorkspaceBytes>,
    arena: impl Fn(&SparkWorkingSet, usize) -> anyhow::Result<u64>,
    load: impl Fn(&SparkWorkingSet, usize) -> Result<u64, String>,
) -> anyhow::Result<Vec<Vec<SparkCharge>>> {
    if ranks == 0 {
        return Ok(vec![Vec::new(); routed.len() + 1]);
    }
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
        "hy4_flash",
        exports,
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
    let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(ranks)?;
    let runtime = cuteafd_core::memory_layout::spark_runtime_reserve_bytes(0)
        .context("Spark runtime residual")?;
    let geometry = cuteafd_core::ExpertGeometry::HY4_FLASH;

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
                        return Ok(SparkCharge { experts: 0, owners: 0, runtime: 0, load: Ok(0) });
                    }
                    let io = working.rank_endpoints_io(rank, geometry, &[endpoint], rings)?;
                    // Both packages keep the input and routes in the execution slot and the
                    // BF16 output in its program scratch.
                    let owners = io.serve_owners(workspace(&working, rank, &executions)?)?;
                    let resident = arena(&working, rank)?;
                    Ok(SparkCharge { experts: resident, owners, runtime, load: load(&working, rank) })
                })
                .collect()
        })
        .collect()
}

/// Gather every admitted Hy4-flash owner fact into the shared [`Hy4Inputs`] recipe.
pub fn gather(request: &FactsRequest<'_>) -> Result<Hy4Inputs, Refused> {
    let cfg = request.cfg;
    let gpus = request.coordinator.gpus();
    let ranks = request.spark_ranks;
    if !matches!(gpus, 1 | 2) {
        return Err(refused(
            format!("Hy4-flash needs one or two coordinator GPUs, not {gpus}"),
            "Use --rtx 1 or --rtx 2.",
        ));
    }
    let formats = super::records::KvFormats { dsa: request.kv_format, swa: request.swa_format };
    formats.validate().map_err(|error| {
        refused(
            format!("{error:#}"),
            "Use matched BF16/FP8 (fp8/fp8, bf16/bf16) or a qualified integer pair (MLA_KV_CACHE=i8|i8:i8|i4|i4:i8 with SWA_KV_CACHE=i8).",
        )
    })?;
    if request.tp2_dflash && (!request.dfly2 || gpus != 2) {
        return Err(refused(
            "Hy4-flash TP2_DFLASH requires two coordinator GPUs and DFly2",
            "Use two RTX GPUs with SPECULATOR=dfly2, or set TP2_DFLASH=off.",
        ));
    }
    formats.check_attention_placement(gpus, request.attention).map_err(|error| {
        refused(
            format!("{error:#}"),
            "Use ATTENTION_PLACEMENT=auto/context on 2 GPUs, or 1 GPU.",
        )
    })?;
    formats.check_tp2_dflash(gpus, request.dfly2, request.tp2_dflash).map_err(|error| {
        refused(
            format!("{error:#}"),
            "Use default TP2_DFLASH=on (split DFly2 across both GPUs), SPECULATOR=off, or fp8/bf16 KV.",
        )
    })?;
    if request.spark_bytes.len() != ranks {
        return Err(refused(
            format!(
                "Hy4-flash Spark memory vector length {} differs from {ranks} ranks",
                request.spark_bytes.len()
            ),
            "Provide one Spark memory cap per configured rank.",
        ));
    }
    if request.kv_tier.is_enabled() && request.prefix_entries == 0 {
        return Err(refused(
            format!(
                "Hy4-flash KV_TIER={} requires PREFIX_CACHE_ENTRIES > 0 (#1521)",
                request.kv_tier.label()
            ),
            "Set PREFIX_CACHE_ENTRIES > 0 (or auto), or set KV_TIER=off.",
        ));
    }
    if request.kv_tier.uses_spark() && ranks == 0 {
        return Err(refused(
            format!(
                "Hy4-flash KV_TIER={} requires at least one Spark peer rank (got 0; #1521)",
                request.kv_tier.label()
            ),
            "Supply Spark peers (--peers / SPARK_COUNT > 0), or use KV_TIER=host-ddr5 or KV_TIER=off.",
        ));
    }

    // Absorbed MLA keeps `kv_b_proj` unpacked as BF16 W_UK/W_UV in the target arena across all views;
    // validate every FP8-executed core linear projection.
    request
        .checkpoint
        .validate_fp8_roles_where(
            "hy4_flash",
            |name| !name.ends_with(".self_attn.kv_b_proj.weight"),
            fp8_role,
        )
        .map_err(|error| {
            refused(
                format!("Hy4-flash fp8-compact validation refused: {error:#}"),
                "Ensure every fp8-compact core weight is a BF16 matrix with whole 128x128 blocks.",
            )
        })?;

    let shape = request.prefill;
    let parts = hy4_flash::target_parts(gpus, request.attention);
    let modes = hy4_flash::layer_modes(cfg, gpus, request.attention);
    let targets = target_arenas(request.checkpoint, cfg, request.model_core, &modes, gpus)
        .map_err(|error| {
            refused(
                format!("Hy4-flash packed target arena refused: {error:#}"),
                "Check checkpoint core headers and selected MC view.",
            )
        })?;

    let context_tokens = if request.context_tokens == 0 {
        cfg.max_position as u64
    } else {
        request.context_tokens.min(cfg.max_position as u64)
    };
    let context = Context::resolve(
        context_tokens,
        (request.context_tokens > 0).then_some(context_tokens),
    );

    let page_rows = if modes.iter().any(|m| *m == LayerMode::ContextSplit) {
        2 * PAGE_ROWS as u64
    } else {
        PAGE_ROWS as u64
    };
    let per_dsa_layer_page_bytes = request.kv_format.page_bytes(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS) as u64
        + (PAGE_ROWS / cfg.indexer_compress_ratio) as u64 * INDEX_GROUP_RECORD_BYTES as u64;
    let dsa_layers_on = |gpu: usize| -> u64 {
        targets[gpu].layers.iter().filter(|&&layer| cfg.sparse_layer[layer]).count() as u64
    };
    let bytes_per_dsa_page_total: u64 =
        (0..gpus).map(|g| dsa_layers_on(g) * per_dsa_layer_page_bytes).sum();
    let mut facts = PoolFacts::new(context, request.pool_tokens.filter(|&n| n > 0), page_rows);
    facts.memory = (0..gpus)
        .map(|gpu| PoolMemory {
            available_bytes: request.coordinator.effective_cap(gpu),
            bytes_per_unit: dsa_layers_on(gpu) * per_dsa_layer_page_bytes,
        })
        .collect();
    facts.target = request.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(facts).map_err(|error| {
        refused(
            format!("Hy4-flash pool policy refused: {error}"),
            "Supply consistent KV target, min and max bounds.",
        )
    })?;

    let routed = cfg.routed_layers();
    let capacity_rows = shape.rows.max(u64::from(request.decode_rows));
    let link_shape = PrefillShape { rows: capacity_rows, waves: shape.waves };
    let (local, spark, fitq2) = match request.experts {
        Experts::Exl3(catalog) => (
            build_local_backings(catalog, request.manifest_path, gpus, capacity_rows),
            build_spark_charges(catalog, &routed, ranks, shape, request.decode_rows, capacity_rows).map_err(|error| {
                refused(
                    format!("Hy4-flash Spark charge census refused: {error:#}"),
                    "Use a supported Spark world (TP1..=TP6) with an EXL3 MUL1 checkpoint.",
                )
            })?,
            None,
        ),
        Experts::Fitq2(launch) => {
            let refused = |error: anyhow::Error| refused(format!("Hy4-flash FITQ 2.0 package refused: {error:#}"),
                "Open the package's programs for exactly this launch.");
            let rows = launch.dense.rows;
            if launch.bank.cards != gpus || launch.bank.sparks != ranks || rows.prefill as u64 != shape.rows
                || rows.decode != request.decode_rows as usize {
                return Err(refused(anyhow::anyhow!("its programs were opened for {} cards, {} Sparks and {rows:?}",
                    launch.bank.cards, launch.bank.sparks)));
            }
            (
                launch.card_backings().map_err(refused)?,
                fitq2_spark_charges(launch, &routed, shape, request.decode_rows, capacity_rows).map_err(refused)?,
                Some(launch.dense.cards.iter().zip(launch.card_decode_bytes().map_err(refused)?).map(|(card, load_bytes)|
                    hy4_flash::Fitq2Card { scratch: card.scratch.clone(), load_bytes }).collect()),
            )
        }
    };

    // The Spark intake and reply buffers stay on rank zero even when
    // the final target layer and vocabulary head reside on rank one.
    let links = hy4_flash::spark_link(0, ranks, link_shape, request.replies).map_err(|error| {
        refused(
            format!("Hy4-flash Spark transport refused: {error}"),
            "Use supported Spark rank count and prefill shape.",
        )
    })?;

    let (host_total, host_available) = request.host;
    let unit_rows = usize::try_from(capacity_rows).map_err(|_| {
        refused("Hy4-flash prefill rows overflow", "Use a supported prefill unit size.")
    })?;
    let cache0 = CacheLayout::for_unit(
        cfg,
        request.kv_format,
        request.swa_format,
        request.sequences as usize,
        cfg.sparse_layers().len(),
        cfg.swa_layers().len(),
        unit_rows,
    )
    .map_err(|error| {
        refused(
            format!("Hy4-flash cache layout refused: {error:#}"),
            "Check concurrency and config.",
        )
    })?;
    let host_chunk_bytes = {
        let geom = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: page_rows,
            page_bytes: bytes_per_dsa_page_total,
            mark_bytes: cache0.mark_bytes_per_slot as u64,
            draft_bytes: 0, draft_page_bytes: 0,
        };
        geom.chunk_bytes()
    };
    let host_quota = if request.host_cache_bytes == Some(0) || request.prefix_entries == 0 {
        0u64
    } else {
        let geom = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: page_rows,
            page_bytes: bytes_per_dsa_page_total,
            mark_bytes: cache0.mark_bytes_per_slot as u64,
            draft_bytes: 0, draft_page_bytes: 0,
        };
        geom.resolve(
            request.host_cache_bytes,
            context.maximum,
            request.sequences,
            host_total,
            host_chunk_bytes,
        )
        .map_err(|error| {
            refused(
                format!("Hy4-flash host prefix cache refused: {error}"),
                "Set HOST_CACHE_BYTES to at least the required minimum, or to 0 to turn it off.",
            )
        })?
    };
    if request.kv_tier.is_enabled() && host_quota == 0 {
        return Err(refused(
            format!(
                "Hy4-flash KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
                request.kv_tier.label()
            ),
            "Pass --host-cache-bytes auto|<size>, or set KV_TIER=off.",
        ));
    }
    // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots hold live device marks until
    // KvTierRuntime evicts them to Spark/DDR5; keep full device MarkArena slots instead of shrinking
    // to 2 HostStore staging slots.
    let host_stages_marks = host_quota > 0 && !request.kv_tier.is_enabled();
    let prefix_mark_slots = request.prefix_slots.unwrap_or_else(|| {
        if request.prefix_entries == 0 {
            0
        } else {
            cuteafd_core::prefix::mark_slots_with_host(
                request.sequences,
                request.prefix_entries,
                cache0.mark_bytes_per_slot as u64,
                request.prefix_mark_budget,
                host_stages_marks,
            )
        }
    }) as usize;
    if request.kv_tier.is_enabled() && prefix_mark_slots == 0 {
        return Err(refused(
            format!(
                "Hy4-flash KV_TIER={} requires at least 1 device mark slot (got 0; #1521)",
                request.kv_tier.label()
            ),
            "Set PREFIX_CACHE_ENTRIES > 0 and PREFIX_SLOTS > 0 (or auto), or set KV_TIER=off.",
        ));
    }
    let host_prefix = cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
        quota_bytes: host_quota,
        chunk_bytes: host_chunk_bytes.min(host_quota.max(1)),
    };

    let engram_mapped = engram_placement(request.checkpoint, cfg).map_err(|error| {
        refused(
            format!("Hy4-flash Engram table inventory refused: {error:#}"),
            match cfg.engram_table_rows() {
                EngramRows::Fp8 => "Provide FP8 Engram shards (engram-fp8-layer-*-part-*.safetensors) declared in cuteafd-mc.json or cuteafd.json.",
                EngramRows::Bf16 => "Provide the model's BF16 Engram tables (engram_layer.multi_head_embedding.embedding.weight).",
            },
        )
    })?;
    let engram_shape = Hy4EngramShape::new(
        shape.rows as usize,
        shape.waves as usize,
        request.decode_rows as usize,
        cfg.engram_layers.len(),
        cfg.engram_table_rows(),
    )
    .map_err(|error| {
        refused(
            format!("Hy4-flash Engram staging shape refused: {error:#}"),
            "Use supported prefill unit rows and wave count.",
        )
    })?;
    let engram_row_cache_bytes = engram_shape.cache_bytes() as u64;
    let engram_staging_bytes = engram_shape.staging_bytes() as u64;
    let host_headroom = cuteafd_loader_placement::placement::reserve::host(host_total, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR);

    let mut budgets: Vec<Budget> = Vec::with_capacity(gpus + ranks + 1);
    let mut code = Vec::with_capacity(gpus);
    let mut graph_reserve = Vec::with_capacity(gpus);
    let graph_layout = crate::serving_capacity::hy4_graphs::Hy4GraphLayout::resolve(gpus, ranks);
    let twins = crate::families::hy4_common::live_twins_proof(request.manifest_path, ["hy4f", "hy4f2"][usize::from(parts == 2)]).is_ok();
    let buckets = crate::families::hy4_common::buckets_charged(request.decode_graph_buckets, crate::serving_capacity::hy4_graphs::BUCKETS_QUALIFIED,
        request.decode_graphs, request.decode_rows, request.kv_format.is_bms(), twins);
    match &request.coordinator {
        Coordinator::Planned { rtx_bytes } => {
            for (gpu, &cap) in rtx_bytes.iter().enumerate() {
                let arch = ArchContext::for_device("sm_120", cap);
                budgets.push(hy4_flash::planned_budget(gpu as u8, cap, cap, arch.context_bytes));
                code.push(
                    cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
                        "hy4_flash",
                        "exl3",
                        gpus == 2,
                        gpu as u8,
                        arch,
                        None,
                    )
                    .bytes,
                );
                let gr = crate::serving_capacity::hy4_graphs::reserve_policy_for_rows(
                    graph_layout,
                    gpus,
                    gpu,
                    request.dfly2 && request.tp2_dflash,
                    request.decode_rows,
                    request.decode_graphs,
                    buckets,
                )
                    .map_err(|error| {
                        refused(
                            format!("Hy4-flash graph reserve refused: {error}"),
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
                    "Hy4-flash measured loaded_code count differs from GPUs",
                    "Sample one pending code allowance per coordinator GPU.",
                ));
            }
            for (gpu, &(total, logical, free)) in samples.iter().enumerate() {
                budgets.push(hy4_flash::measured_budget(gpu as u8, total, logical, free));
                code.push(loaded_code[gpu]);
                let gr = crate::serving_capacity::hy4_graphs::reserve_policy_for_rows(
                    graph_layout,
                    gpus,
                    gpu,
                    request.dfly2 && request.tp2_dflash,
                    request.decode_rows,
                    request.decode_graphs,
                    buckets,
                )
                    .map_err(|error| {
                        refused(
                            format!("Hy4-flash graph reserve refused: {error}"),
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
            locations: vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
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

    let mut target_mount_load = super::weight_layout::target_mount_load(
        request.checkpoint, parts,
    )
        .map_err(|error| refused(
            format!("Hy4-flash dense load staging refused: {error:#}"),
            "Check dense tensor header extents.",
        ))?;
    if let Experts::Fitq2(launch) = &request.experts {
        target_mount_load.fitq2_lanes = launch.card_load_bytes(&targets).map_err(|error| refused(
            format!("Hy4-flash FITQ 2.0 load staging refused: {error:#}"),
            "Check the package's tensor extents.",
        ))?;
    }

    let context_split = modes.iter().any(|m| *m == LayerMode::ContextSplit);
    let draft_tp = request.dfly2.then_some(if request.tp2_dflash { 2 } else { 1 });
    let records = super::records::record_programs_for_rows(
        formats,
        crate::families::hy4_records::RecordScope {
            gpus: parts,
            context_split,
            draft_tp,
        },
        request.decode_rows as usize,
    );
    let bare_default_plan = matches!(request.coordinator, Coordinator::Planned { .. })
        && request.manifest_path.is_none()
        && formats == super::records::DEFAULT_KV;
    if !bare_default_plan {
        crate::families::hy4_records::require_installed("Hy4-flash", request.manifest_path, &records).map_err(|error| {
            refused(
                format!("{error:#}"),
                "Use a build that exports these records' Hy4-flash programs, or BF16 or FP8 KV records.",
            )
        })?;
    }
    if request.decode_rows > 64 {
        let fp8_layouts: Vec<(&str, &cuteafd_loader_placement::formats::native_attention::NativeLayout)> = targets
            .iter()
            .flat_map(|target| target.fp8.iter().map(|(stem, layout)| (stem.as_str(), layout)))
            .collect();
        match request.manifest_path {
            Some(manifest_path) => {
                // Validate every required wide m128 program (router, DSA/SWA sink_gate_uv,
                // SWA decode m128 across ALL formats including BF16/FP8, and native FP8 m128).
                crate::families::hy4_records::require_hy4_flash_wide_decode_installed(
                    manifest_path,
                    parts,
                    formats,
                    context_split,
                    draft_tp,
                    request.decode_rows as usize,
                    &fp8_layouts,
                )
                .map_err(|error| {
                    refused(
                        format!("Hy4-flash DECODE_ROWS={} manifest check refused: {error:#}", request.decode_rows),
                        "Use a build that exports Hy4-flash m128 wide decode programs, or set DECODE_ROWS=64.",
                    )
                })?;
            }
            None if matches!(request.coordinator, Coordinator::Measured { .. }) => {
                return Err(refused(
                    format!("Hy4-flash DECODE_ROWS={} serving requires an installed PROGRAMS.json manifest", request.decode_rows),
                    "Supply --manifest pointing to a PROGRAMS.json containing Hy4-flash m128 programs, or set DECODE_ROWS=64.",
                ));
            }
            None => {
                // No-manifest offline estimation: validate FP8 shapes/row ceilings without requiring PROGRAMS.json.
                crate::families::hy4_records::validate_hy4_native_fp8_decode(
                    "Hy4-flash",
                    &fp8_layouts,
                    request.decode_rows as usize,
                    None,
                )
                .map_err(|error| {
                    refused(
                        format!("Hy4-flash DECODE_ROWS={} native FP8 validation refused: {error:#}", request.decode_rows),
                        "Use supported fp8-compact shapes or DECODE_ROWS=64.",
                    )
                })?;
            }
        }
    }
    let draft = request.dfly2.then(|| {
        use super::{draft, Hy4DflyConfig};
        let checkpoint = request.checkpoint;
        let config = Hy4DflyConfig::from_hf(&checkpoint.config, cfg)?.context("no bundled DFly2 config")?;
        let source = checkpoint.view.as_ref().map(|view| {
            cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, "Hy4 DFly2", |name| name.starts_with(draft::PREFIX))
        }).transpose()?;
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
    }).transpose().map_err(|error| refused(
        format!("Hy4 DFly2 admission refused: {error:#}"),
        "Use a supported bundled Hy4 drafter or SPECULATOR=off.",
    ))?;

    // The bundled ViT shares the joint solve: one packed arena + scratch on its
    // chosen owner (an RTX GPU, or Spark replicas when experts leave room).
    let vision_refused = |error: anyhow::Error|
        refused(format!("Hy4-flash vision refused: {error:#}"), "Use VISION=auto or VISION=off.");
    let (mut vision_mode, mut vision_budgets) = (request.vision, budgets.clone());
    if let Some(view) = &request.checkpoint.view {
        vision_mode = super::second_source::vision_mode(view, request.vision).map_err(vision_refused)?.0;
        vision_budgets = super::second_source::vision_budgets(view, vision_budgets).map_err(vision_refused)?;
    }
    let vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(request.checkpoint,
        vision_mode, request.vision_replicas, &vision_budgets,
        request.media_cache_bytes.unwrap_or((8 << 30).min(host_total / 20)))
        .map_err(|error| refused(format!("Hy4-flash bundled vision inventory refused: {error:#}"),
            "Supply the bundled vit.* tower tensors or use VISION=off."))?;

    let fused_mul1_head = crate::families::hy4_common::manifest_supports_mul1_head(
        request.manifest_path,
        targets.iter().filter_map(|target| target.core.get(crate::families::hy4_common::HEAD_STEM)),
    )
    .map_err(|error| {
        refused(
            format!("Hy4-flash fused MUL1 lm_head manifest check refused: {error:#}"),
            "Rebuild or supply a valid PROGRAMS.json matching the runtime ABI v16 contract.",
        )
    })?;

    Ok(Hy4Inputs {
        cfg: cfg.clone(),
        vision,
        kv_format: request.kv_format,
        swa_format: request.swa_format,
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
        fitq2,
        target_mount_load,
        draft,
        placement: request.attention,
        modes,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry {
            layers: cfg.layers, experts: cfg.experts, topk: cfg.topk, routed_layers: routed.clone(),
        }),
        routed,
        local,
        spark,
        links,
        budgets,
        code,
        graph_reserve,
        host_prefix,
        engram_mapped,
        engram_row_cache_bytes,
        engram_scratch_bytes: 0,
        engram_staging_bytes,
        resident_weight_limit: request.resident_weight_limit,
        dmabuf_kv: request.kv_tier.uses_spark(),
    })
}
