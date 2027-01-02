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
use cuteafd_loader_placement::placement::expert_cache::Attempt;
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
    pub bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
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
    /// Minimum prefix snapshot length in tokens (`--prefix-cache-min-tokens`; `None` uses
    /// `DEFAULT_KV_TIER_MIN_TOKENS = 64` for offline `cuteafd plan`).
    pub prefix_min_tokens: Option<u64>,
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
    let host_geometry = host_cache_geometry(
        cfg,
        request.kv_format,
        request.swa_format,
        &targets,
        &modes,
        request.sequences as usize,
        unit_rows,
    )
    .map_err(|error| {
        refused(
            format!("Hy4-flash host prefix geometry refused: {error:#}"),
            "Check concurrency, attention placement, and config.",
        )
    })?;
    let host_chunk_bytes = host_geometry.chunk_bytes();
    let raw_host_quota = if request.host_cache_bytes == Some(0) || request.prefix_entries == 0 {
        0u64
    } else {
        host_geometry
            .resolve(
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
    if request.kv_tier.is_enabled() && raw_host_quota == 0 {
        return Err(refused(
            format!(
                "Hy4-flash KV_TIER={} requires positive HOST_CACHE_BYTES for vaulted positional marks (and DDR5 KV when enabled; #1521)",
                request.kv_tier.label()
            ),
            "Pass --host-cache-bytes auto|<size>, or set KV_TIER=off.",
        ));
    }
    let kv_tier_host = if request.kv_tier.is_enabled() {
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                request.kv_tier,
                raw_host_quota,
                request.host_cache_bytes.is_some(),
                &request.spark_bytes,
                request.target_pool_tokens,
                host_geometry,
                request.prefix_entries,
                request.prefix_min_tokens,
            )
            .map_err(|error| {
                refused(
                    format!("Hy4-flash KV_TIER host vault sizing refused: {error:#}"),
                    "Raise HOST_CACHE_BYTES or set KV_TIER=off.",
                )
            })?,
        )
    } else {
        None
    };
    let host_quota = kv_tier_host.map_or(raw_host_quota, |p| p.total_pinned_bytes);
    // Under KV_TIER != off, v10 HostStore is disabled and GPU snapshots hold live device marks until
    // KvTierRuntime evicts them to Spark/DDR5; keep full device MarkArena slots instead of shrinking
    // to 2 HostStore staging slots.
    let host_stages_marks = raw_host_quota > 0 && !request.kv_tier.is_enabled();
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
                    .bytes - arch.cublas_bytes,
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
                // The legacy code estimate (including its pending form) bundles
                // a handle on every rank. Charge the actual head separately.
                let arch = ArchContext::for_device("sm_120", total);
                code.push(loaded_code[gpu].checked_sub(arch.cublas_bytes).ok_or_else(|| refused(
                    "Incomplete Hy4-flash loaded code allowance", "Supply the full pending code estimate."))?);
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
        let mut admission = draft::Admission::new_tp_with_context(
            source.as_ref().unwrap_or(checkpoint),
            cfg,
            &config,
            request.model_core,
            request.kv_format,
            request.sequences as usize,
            request.decode_rows as usize,
            if request.tp2_dflash { 2 } else { 1 },
            context_split,
        )?;
        if admission.needs_fitq() {
            let Experts::Fitq2(launch) = request.experts else { anyhow::bail!("DFly2.1 fq6 requires a FITQ launch") };
            let path = request.manifest_path.context("DFly2.1 fq6 requires installed PROGRAMS.json")?;
            admission.bind_fitq_programs(&serde_json::from_slice(&std::fs::read(path)?)?, launch.dense.modes.decode)?;
        }
        Ok::<_, anyhow::Error>(admission)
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
        bf16_target_head: request.bf16_target_head,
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
        raw_host_quota_bytes: raw_host_quota,
        host_geometry,
        prefix_entries: request.prefix_entries,
        prefix_min_tokens: request.prefix_min_tokens,
        kv_tier_host,
        engram_mapped,
        engram_row_cache_bytes,
        engram_scratch_bytes: 0,
        engram_staging_bytes,
        resident_weight_limit: request.resident_weight_limit,
        partial_expert_cache: None,
        dmabuf_kv: request.kv_tier.uses_spark(),
    })
}

/// Exact logical host prefix geometry matching runtime `Hy4Prefix::layout()` across 1-GPU,
/// TP2 `Layers`, TP2 `Heads`, and TP2 `Context` (parity-owned logical pages of `PAGE_ROWS` tokens
/// with one rank's DSA page bytes, uniform modes summing DSA page bytes across ranks, and ALL
/// modes summing per-rank positional mark bytes across all owned coordinator ranks).
pub fn host_cache_geometry(
    cfg: &Hy4FlashConfig,
    kv_format: MlaKvLayout,
    swa_format: MlaKvLayout,
    targets: &[super::weight_layout::CoordinatorWeights],
    modes: &[LayerMode],
    sequences: usize,
    unit_rows: usize,
) -> anyhow::Result<cuteafd_core::prefix::HostCacheGeometry> {
    anyhow::ensure!(
        !targets.is_empty(),
        "Hy4-flash host prefix geometry requires at least one coordinator target rank"
    );
    let context_split = modes.iter().any(|m| *m == LayerMode::ContextSplit);
    let mut rank_page_bytes = Vec::with_capacity(targets.len());
    let mut total_mark_bytes = 0u64;
    for target in targets {
        let owned_dsa = target
            .layers
            .iter()
            .filter(|&&layer| cfg.sparse_layer[layer])
            .count();
        let owned_swa = target
            .layers
            .iter()
            .filter(|&&layer| !cfg.sparse_layer[layer])
            .count();
        let rank_cache = CacheLayout::for_unit(
            cfg,
            kv_format,
            swa_format,
            sequences,
            owned_dsa,
            owned_swa,
            unit_rows,
        )?;
        let per_layer_page = (rank_cache.dsa_kv_page_bytes as u64)
            .checked_add(rank_cache.dsa_index_page_bytes as u64)
            .context("Hy4-flash per-layer DSA page bytes overflow")?;
        let page = (owned_dsa as u64)
            .checked_mul(per_layer_page)
            .context("Hy4-flash rank DSA page bytes overflow")?;
        rank_page_bytes.push(page);
        total_mark_bytes = total_mark_bytes
            .checked_add(rank_cache.mark_bytes_per_slot as u64)
            .context("Hy4-flash rank-summed mark bytes overflow")?;
    }
    let page_bytes = if context_split {
        anyhow::ensure!(
            rank_page_bytes.iter().all(|&b| b == rank_page_bytes[0]),
            "Hy4-flash ContextSplit ranks disagree on per-page DSA bytes ({rank_page_bytes:?})"
        );
        rank_page_bytes[0]
    } else {
        rank_page_bytes.iter().try_fold(0u64, |acc, &b| {
            acc.checked_add(b)
                .context("Hy4-flash total DSA page bytes overflow")
        })?
    };
    Ok(cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: PAGE_ROWS as u64,
        page_bytes,
        mark_bytes: total_mark_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
    })
}

/// Converges `inputs.kv_tier_host`, `inputs.host_prefix.quota_bytes`, `admitted.solved`, and the
/// solved `#1519` `SparkKvTierPlan` using the final post-admission Spark capacity units and
/// `inputs.prefix_min_tokens` BEFORE publishing or allocating any runtime state.
pub fn finalize_kv_tier_host_with_readmit(
    mut inputs: Hy4Inputs,
    mut admitted: hy4_flash::AdmittedHy4,
    kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    explicit_host_budget: bool,
    target_pool_tokens: Option<u64>,
    mut readmit: impl FnMut(Hy4Inputs) -> anyhow::Result<(Hy4Inputs, hy4_flash::AdmittedHy4)>,
) -> anyhow::Result<(
    Hy4Inputs,
    hy4_flash::AdmittedHy4,
    Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
)> {
    if !kv_tier.uses_spark() {
        return Ok((inputs, admitted, None));
    }
    for pass in 0..=3 {
        let components = inputs
            .spark_kv_components()
            .map_err(|e| anyhow::anyhow!("Hy4-flash Spark KV-tier component layout refused: {e}"))?;
        let spark_kv_plan = cuteafd_loader_plan::plan::layout::plan_spark_kv_tier_for_solved(
            &admitted.solved,
            inputs.spark_ranks,
            PAGE_ROWS as u16,
            &components,
            target_pool_tokens,
        )?;
        let exact_host = inputs.exact_kv_tier_host_plan(
            kv_tier,
            explicit_host_budget,
            spark_kv_plan.runtime_capacity_units()?,
        )?;
        if inputs.kv_tier_host == exact_host {
            return Ok((inputs, admitted, Some(spark_kv_plan)));
        }
        if pass == 3 {
            break;
        }
        inputs.kv_tier_host = exact_host;
        if let Some(plan) = exact_host {
            inputs.host_prefix.quota_bytes = plan.total_pinned_bytes;
        }
        let (refined_inputs, refined_admitted) = readmit(inputs)?;
        inputs = refined_inputs;
        admitted = refined_admitted;
    }
    anyhow::bail!(
        "Hy4-flash KV_TIER={} host vault admission failed to converge within 3 refinement passes",
        kv_tier.label()
    )
}

/// Opt-in `#1572` `EXPERT_SWAP_BOUNDARY=static|on` configuration passed into [`admit_with_boundary`].
#[derive(Debug, Clone, Default)]
pub struct ExpertSwapOptions {
    pub boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Optional diagnostic byte cap on the partial expert cache arena.
    pub budget_bytes: Option<u64>,
    /// Optional diagnostic per-layer expert preference permutation.
    pub ranking: Option<std::collections::BTreeMap<usize, Vec<usize>>>,
    /// Where a server saves its decode use; its file ranks the experts unless `ranking` does.
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
}

fn is_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>()
            .is_some_and(cuteafd_loader_placement::placement::fitq2_admission::lacks_memory)
    })
}

fn refusal_is_spark_capacity(
    refusal: &cuteafd_loader_placement::placement::planner::Refusal,
) -> bool {
    use cuteafd_loader_placement::placement::planner::Refusal;
    match refusal {
        Refusal::Capacity { budget, .. } => budget.starts_with("spark"),
        Refusal::FullContextShortfall { limiting, .. } => refusal_is_spark_capacity(limiting),
        _ => false,
    }
}

fn is_spark_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>()
            .is_some_and(refusal_is_spark_capacity)
    })
}

fn classify_refusal(
    refusal: &cuteafd_loader_placement::placement::planner::Refusal,
    detail: String,
) -> hy4_flash::PartialCacheFallback {
    use cuteafd_loader_placement::placement::planner::Refusal;
    match refusal {
        Refusal::Capacity { budget, .. } if budget.starts_with("spark") => {
            hy4_flash::PartialCacheFallback::SparkCapacityShortfall { detail }
        }
        Refusal::Capacity { budget, .. } if budget.starts_with("rtx") => {
            hy4_flash::PartialCacheFallback::CardVramShortfall { detail }
        }
        Refusal::FullContextShortfall { limiting, .. } => classify_refusal(limiting, detail),
        Refusal::PoolExceedsMemoryBound { .. } | Refusal::ResidentWeightLimit { .. } => {
            hy4_flash::PartialCacheFallback::CardVramShortfall { detail }
        }
        _ => hy4_flash::PartialCacheFallback::HostOrOtherShortfall { detail },
    }
}

fn classify_shortfall(err: &anyhow::Error) -> hy4_flash::PartialCacheFallback {
    let detail = format!("{err:#}");
    for cause in err.chain() {
        if let Some(refusal) = cause.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>() {
            return classify_refusal(refusal, detail);
        }
    }
    hy4_flash::PartialCacheFallback::CardVramShortfall { detail }
}

fn fallback_off(
    mut pass1: hy4_flash::AdmittedHy4,
    reason: hy4_flash::PartialCacheFallback,
) -> hy4_flash::AdmittedHy4 {
    pass1.partial_cache_fallback = Some(reason);
    pass1
}

/// Upgrade an admitted Hy4-flash launch to 4-layer Spark Remote Engram (THP RowCaches +
/// registered scratch pools on coordinator `Location::PINNED`) while locking any active
/// `partial_expert_cache` (`pool_tokens` and `onboard` fixed) and preserving cache provenance.
pub fn re_admit_with_spark_engram(
    inputs: &Hy4Inputs,
    prior: &hy4_flash::AdmittedHy4,
    solve_req: cuteafd_loader_placement::placement::planner::Request,
) -> Result<(Hy4Inputs, hy4_flash::AdmittedHy4), cuteafd_loader_placement::placement::planner::Refusal> {
    let spark_inputs = inputs.with_spark_engram(true)?;
    let req = if prior.partial_expert_cache.is_some() {
        prior.solved.request.clone()
    } else {
        solve_req
    };
    let mut spark_admitted = spark_inputs.admit(req)?;
    if prior.partial_expert_cache.is_some()
        && (spark_admitted.placement.pool_tokens != prior.placement.pool_tokens
            || spark_admitted.onboard != prior.onboard)
    {
        return Err(cuteafd_loader_placement::placement::planner::Refusal::InvalidFact(format!(
            "Hy4-flash Spark Remote Engram upgrade changed partial-cache placement (pool_tokens {} -> {}, onboard {} -> {})",
            prior.placement.pool_tokens,
            spark_admitted.placement.pool_tokens,
            prior.onboard,
            spark_admitted.onboard,
        )));
    }
    spark_admitted.partial_expert_cache = prior.partial_expert_cache.clone();
    spark_admitted.partial_cache_fallback = prior.partial_cache_fallback.clone();
    Ok((spark_inputs, spark_admitted))
}

/// Upgrade an admitted Hy4-flash launch to 4-layer Spark Remote Engram and converge
/// `#1519`/`#1623` KV-tier host vault sizing while preserving boundary-aware
/// `admit_with_boundary` (`partial_expert_cache`) whenever refinement re-admits.
#[allow(clippy::too_many_arguments)]
pub fn upgrade_spark_engram_with_kv_tier(
    experts: Experts<'_>,
    base_inputs: &Hy4Inputs,
    inputs: &Hy4Inputs,
    admitted: &hy4_flash::AdmittedHy4,
    solve_req: cuteafd_loader_placement::placement::planner::Request,
    onboard: cuteafd_loader_placement::placement::Onboard,
    pool_tokens: Option<u64>,
    replies: cuteafd_core::spark_reply::SparkReplyFormats,
    swap: &ExpertSwapOptions,
    kv_tier: cuteafd_core::prefix::KvTierPlanMode,
    explicit_host_budget: bool,
    target_pool_tokens: Option<u64>,
) -> anyhow::Result<(
    Hy4Inputs,
    hy4_flash::AdmittedHy4,
    Option<cuteafd_core::remote_arena::SparkKvTierPlan>,
)> {
    let (spark_inputs, spark_admitted) =
        re_admit_with_spark_engram(inputs, admitted, solve_req.clone()).map_err(|error| {
            anyhow::anyhow!("Hy4-flash Spark Remote Engram host admission refused: {error}")
        })?;
    let spark_base = base_inputs.with_spark_engram(true).map_err(|error| {
        anyhow::anyhow!("Hy4-flash Spark Remote Engram base admission setup refused: {error}")
    })?;
    finalize_kv_tier_host_with_readmit(
        spark_inputs,
        spark_admitted,
        kv_tier,
        explicit_host_budget,
        target_pool_tokens,
        |refined| {
            let mut candidate = spark_base.clone();
            candidate.kv_tier_host = refined.kv_tier_host;
            candidate.host_prefix.quota_bytes = refined.host_prefix.quota_bytes;
            if swap.boundary.is_enabled() {
                admit_with_boundary(
                    experts,
                    candidate,
                    onboard,
                    pool_tokens,
                    replies,
                    swap,
                )
            } else {
                let admitted = candidate.admit(solve_req.clone()).map_err(|error| {
                    anyhow::anyhow!(
                        "Hy4-flash Spark Remote Engram refined host admission refused: {error}"
                    )
                })?;
                Ok((candidate, admitted))
            }
        },
    )
}

/// Solves Hy4-flash admission honoring `swap.boundary`:
/// - `Off`: 100% identical to `inputs.admit(solve_req)` (`partial_expert_cache = None`).
/// - `Static` / `On`: runs exact 2-pass discovery -> `P_min` -> zero-partial dry-run -> balanced
///   partial startup fill convergence (`other_bytes == 0`), failing closed on EXL3/non-FITQ2
///   checkpoints, TP2, 0 Sparks, unsupported Spark worlds, non-Slots/non-InputMajor formats, and
///   speculative drafting under `On`.
pub fn admit_with_boundary(
    experts: Experts<'_>,
    inputs: Hy4Inputs,
    onboard: cuteafd_loader_placement::placement::Onboard,
    pool_tokens: Option<u64>,
    replies: cuteafd_core::spark_reply::SparkReplyFormats,
    swap: &ExpertSwapOptions,
) -> anyhow::Result<(Hy4Inputs, hy4_flash::AdmittedHy4)> {
    use anyhow::{bail, ensure};
    use cuteafd_core::{
        expert_cache::StartupFillBudget,
        memory_layout::Category,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{rank_arena_layout, ExpertTileOrder, RoutedLayerStaging},
        placement::{
            expert_cache::{
                extract_online_expert_codes, solve_workspace, CacheWorkspace, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission,
                Fitq2SplitWorkSizing, OnlinePullPlanSizing,
            },
            planner::{Operation, Pin, Request},
            Onboard,
        },
    };
    use std::collections::BTreeSet;

    let solve_req = hy4_flash::request(
        inputs.context,
        pool_tokens,
        onboard,
        inputs.prefill,
        Operation::Serving,
        inputs.resident_weight_limit,
        replies,
    );

    let boundary = swap.boundary;
    if !boundary.is_enabled() {
        ensure!(
            swap.budget_bytes.is_none() && swap.ranking.is_none(),
            "expert static diagnostic overrides require EXPERT_SWAP_BOUNDARY=static or on"
        );
        let admitted = inputs.admit(solve_req)?;
        return Ok((inputs, admitted));
    }

    let launch = match experts {
        Experts::Fitq2(launch) => launch,
        Experts::Exl3(_) => bail!(
            "Hy4-flash EXPERT_SWAP_BOUNDARY={boundary} requires a FITQ 2.0 checkpoint (EXL3 / non-FITQ2 checkpoints are unsupported)"
        ),
    };

    let online_mode = boundary.is_online();
    ensure!(
        inputs.gpus == 1,
        "Hy4-flash EXPERT_SWAP_BOUNDARY={boundary} requires 1 coordinator GPU (TP2 is not supported in v1)"
    );
    ensure!(
        inputs.spark_ranks > 0
            && super::fitq2::routed::SPARK_WORLDS.contains(&inputs.spark_ranks),
        "Hy4-flash EXPERT_SWAP_BOUNDARY={boundary} requires active Sparks ({:?}), got {}",
        super::fitq2::routed::SPARK_WORLDS,
        inputs.spark_ranks
    );
    // Hy4-flash `bank.routed` is unconditionally `SlotPrograms` (slot-ABI).
    if online_mode {
        ensure!(
            launch.bank.tile_order == ExpertTileOrder::InputMajor,
            "Hy4-flash EXPERT_SWAP_BOUNDARY=on requires InputMajor tile order, got {:?}",
            launch.bank.tile_order
        );
    }
    if let Onboard::Layers(p) = onboard {
        ensure!(
            p < inputs.routed.len(),
            "Hy4-flash EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer \
             (RTX_EXPERT_LAYERS={p} pins all {} routed layers)",
            inputs.routed.len()
        );
    }

    // Pass 1: exact `Off` discovery to lock target KV pool (`pool_tokens*`) and audit baseline.
    let pass1 = inputs.admit(solve_req.clone())?;
    let target_pool_tokens = pass1.placement.pool_tokens;
    let ref_off_onboard_layers = pass1.placement.onboard_layers;
    let ref_off_arena_bytes: u64 = pass1
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| {
            a.location == Location::coordinator(0)
                && a.category == Category::Experts
                && a.view.is_none()
        })
        .map(|a| a.bytes)
        .sum();
    if ref_off_onboard_layers >= inputs.routed.len() {
        return Ok((inputs, fallback_off(pass1, hy4_flash::PartialCacheFallback::AllLayersOnCards)));
    }

    let cfg = &launch.catalog.cfg;
    let online_spark_extra = if online_mode {
        let (arena, reg) = cuteafd_loader_placement::placement::expert_cache::spark_expert_export_bytes()?;
        arena.saturating_add(reg)
    } else {
        0
    };

    // Account for any non-expert Spark allocations (e.g. bundled ViT on Spark 0) when picking initial P_min.
    let spark_non_expert_bytes: Vec<u64> = (0..inputs.spark_ranks)
        .map(|rank| {
            let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
            let expert_prefix = format!("hy4_flash.spark.{rank}.");
            pass1
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.location == loc && !a.id.starts_with(&expert_prefix))
                .map(|a| a.bytes)
                .sum::<u64>()
        })
        .collect();

    let initial_pinned_p = match onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => {
            let spark_fits = |p: usize| -> bool {
                inputs.spark.get(p).is_some_and(|ranks| {
                    ranks.len() == inputs.spark_ranks
                        && ranks.iter().enumerate().all(|(rank, charge)| {
                            let Ok(load_bytes) = charge.load else {
                                return false;
                            };
                            let Some(budget) = inputs.budgets.iter().find(|b| b.id == format!("spark{rank}")) else {
                                return false;
                            };
                            let Ok(avail) = budget.available() else {
                                return false;
                            };
                            let pt = cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(charge.experts);
                            let base = charge
                                .experts
                                .saturating_add(pt)
                                .saturating_add(charge.runtime)
                                .saturating_add(spark_non_expert_bytes[rank]);
                            let ready_need = base
                                .saturating_add(charge.owners)
                                .saturating_add(online_spark_extra);
                            let load_need = base.saturating_add(load_bytes);
                            ready_need <= avail && load_need <= avail
                        })
                })
            };
            (0..inputs.routed.len())
                .find(|&p| spark_fits(p))
                .unwrap_or(ref_off_onboard_layers)
        }
    };
    ensure!(
        initial_pinned_p < inputs.routed.len(),
        "Hy4-flash EXPERT_SWAP_BOUNDARY={boundary} requires at least one Spark-backed remote layer"
    );

    let capacity_rows = inputs.prefill.rows.max(u64::from(inputs.decode_rows));
    let capacity_rows_usize = usize::try_from(capacity_rows).context("Hy4 capacity rows overflow")?;
    let link_shape = PrefillShape { rows: capacity_rows, waves: inputs.prefill.waves };
    let masked_links = hy4_flash::spark_link_with_masks(0, inputs.spark_ranks, link_shape, replies, true)?;
    let max_pinned_p = match onboard {
        Onboard::Layers(p) => p,
        Onboard::Auto => ref_off_onboard_layers
            .max(initial_pinned_p)
            .min(inputs.routed.len() - 1),
    };
    let mut locked_pool = inputs.pool;
    locked_pool.pin_selected(target_pool_tokens);

    fn plans_of(staged: &[(usize, RoutedLayerStaging)]) -> Vec<&RoutedLayerStaging> {
        staged.iter().map(|(_, p)| p).collect()
    }

    struct DryCandidate {
        pinned_p: usize,
        workspace_rows: usize,
        card_workspace: [u64; 2],
        card_scratch: Vec<u64>,
        split: Fitq2SplitWorkSizing,
        online_sizing: Option<OnlinePullPlanSizing>,
        whole_staged: Vec<(usize, RoutedLayerStaging)>,
        dry_admitted: hy4_flash::AdmittedHy4,
        dry_omitted_online: bool,
    }

    let start = cuteafd_loader_placement::placement::saved_use::StartOrder::new(
        swap.ranking.as_ref(), swap.saved_use.as_ref(), &launch.view, &inputs.routed, cfg.experts,
    );

    // All that depends on the workspace on the card. A layer that the fill completes prefills there (#1775).
    let admit_cache = |workspace: CacheWorkspace| -> anyhow::Result<Attempt<(Hy4Inputs, hy4_flash::AdmittedHy4), hy4_flash::PartialCacheFallback>> {
        let run_dry_pass = |include_online: bool| -> anyhow::Result<(Option<DryCandidate>, Option<hy4_flash::PartialCacheFallback>)> {
            let mut last_fallback: Option<hy4_flash::PartialCacheFallback> = None;
            for pinned_p in initial_pinned_p..=max_pinned_p {
                let workspace_rows = workspace.rows(pinned_p > 0, inputs.decode_rows as usize, capacity_rows_usize);
                let [ws_scratch, ws_output] = launch.bank.card_workspace_for_rows(workspace_rows)?;
                let card_workspace = [ws_scratch as u64, ws_output as u64];
                let card_scratch = launch.bank.card_scratch_for_rows(workspace_rows)?;
                let remote_count = inputs.routed.len() - pinned_p;
                // Hy4-flash routed experts operate in latent space (`routed_expert_hidden = 1536`),
                // NOT full residual `hidden = 3072`.
                let split = Fitq2SplitWorkSizing::compute(
                    inputs.decode_rows as usize,
                    cfg.routed_expert_hidden,
                    cfg.topk,
                    cfg.experts,
                    remote_count,
                )?;
                let online_sizing = if include_online {
                    let spark_split = cuteafd_core::tp_units::fitq_spark_split(
                        inputs.spark_ranks,
                        cfg.moe_intermediate,
                    )
                    .map_err(|err| {
                        anyhow::anyhow!(
                            "Hy4-flash EXPERT_SWAP_BOUNDARY=on invalid FITQ 2.0 Spark split \
                             (sparks={}, intermediate={}): {err}",
                            inputs.spark_ranks,
                            cfg.moe_intermediate
                        )
                    })?;
                    Some(OnlinePullPlanSizing::compute_with_tp(
                        &launch.view,
                        cfg.routed_expert_hidden,
                        cfg.moe_intermediate,
                        cfg.experts,
                        true,
                        inputs.spark_ranks,
                        spark_split.tp,
                        remote_count,
                    )?)
                } else {
                    None
                };
                let whole_staged: Vec<(usize, RoutedLayerStaging)> = if pinned_p > 0 {
                    launch
                        .bank
                        .card_layers(&launch.view, &launch.catalog, 0, &inputs.routed[..pinned_p])?
                } else {
                    Vec::new()
                };
                let dry_arena = if whole_staged.is_empty() {
                    None
                } else {
                    Some(rank_arena_layout(0, "fitq2", &plans_of(&whole_staged))?)
                };

                let mut dry_inputs = inputs.clone();
                dry_inputs.pool = locked_pool;
                dry_inputs.links = masked_links.clone();
                dry_inputs.partial_expert_cache = Some(hy4_flash::PartialCacheContract {
                    pinned_layers: pinned_p,
                    arena_layout: dry_arena,
                    workspace_rows,
                    card_workspace,
                    card_scratch: card_scratch.clone(),
                    split,
                    online: online_sizing,
                });
                let dry_req = Request {
                    pool: Pin::Exact(target_pool_tokens),
                    onboard: Pin::Exact(pinned_p as u64),
                    ..solve_req.clone()
                };
                match dry_inputs.admit(dry_req) {
                    Ok(dry_admitted) => {
                        return Ok((
                            Some(DryCandidate {
                                pinned_p,
                                workspace_rows,
                                card_workspace,
                                card_scratch,
                                split,
                                online_sizing,
                                whole_staged,
                                dry_admitted,
                                dry_omitted_online: online_mode && !include_online,
                            }),
                            None,
                        ));
                    }
                    Err(err) => {
                        let err = anyhow::Error::new(err);
                        if onboard == Onboard::Auto
                            && pinned_p < max_pinned_p
                            && is_spark_capacity_shortfall(&err)
                        {
                            last_fallback = Some(classify_shortfall(&err));
                            continue;
                        }
                        if is_capacity_shortfall(&err) {
                            return Ok((None, Some(classify_shortfall(&err))));
                        }
                        return Err(err).context("Hy4-flash EXPERT_SWAP_BOUNDARY dry-run admission failed");
                    }
                }
            }
            Ok((None, last_fallback))
        };

        let (mut selected_dry, primary_fallback) = run_dry_pass(online_mode)?;
        if selected_dry.is_none() && online_mode {
            let (owner_free_dry, _) = run_dry_pass(false)?;
            selected_dry = owner_free_dry;
        }

        let Some(DryCandidate {
            pinned_p,
            workspace_rows,
            card_workspace,
            card_scratch,
            split,
            online_sizing,
            whole_staged,
            dry_admitted,
            dry_omitted_online,
        }) = selected_dry
        else {
            let reason = primary_fallback.unwrap_or_else(|| hy4_flash::PartialCacheFallback::CardVramShortfall {
                detail: "no feasible P_min found for partial expert cache".into(),
            });
            return Ok(Attempt::Refused(reason));
        };

        let target_pool_tokens = dry_admitted.placement.pool_tokens;
        let mut slack = dry_admitted
            .solved
            .phases
            .iter()
            .filter(|pb| pb.budget == "rtx0")
            .map(|pb| pb.available.saturating_sub(pb.owned.saturating_add(pb.opaque)))
            .min()
            .unwrap_or(0);
        if let Some(limit) = inputs.resident_weight_limit {
            let current_rw: u64 = dry_admitted
                .solved
                .facts
                .resident_weights
                .iter()
                .filter(|rw| rw.location == Location::coordinator(0))
                .map(|rw| rw.weights.0)
                .sum();
            slack = slack.min(limit.0.saturating_sub(current_rw));
        }
        let mut cache_budget = slack.saturating_mul(995) / 1000;
        if let Some(cap_bytes) = swap.budget_bytes {
            cache_budget = cache_budget.min(cap_bytes);
        }

        let pinned_set: BTreeSet<usize> = inputs.routed[..pinned_p].iter().copied().collect();

        // Pass 2: converge balanced partial startup fill + exact unified arena admission (`other_bytes == 0`).
        let mut dry_fallback_for_loop = primary_fallback.clone();
        run_pass2_convergence(cache_budget, dry_omitted_online, primary_fallback, |budget| {
            let fill_budget = StartupFillBudget {
                boundary,
                cache_bytes: budget,
                per_layer_local_cap: workspace.layer_cap(cfg.experts),
                arena_alignment_bytes: 256,
                exec_workspace_bytes: 0,
                decode_lanes: 1,
                split_work_bytes: 0,
            };
            let (plan, partial_staged, layer_specs) = launch.bank.plan_balanced_partial_fill(
                &launch.view,
                &launch.catalog,
                &pinned_set,
                &fill_budget,
                start.fill(),
            )?;
            if partial_staged.is_empty() {
                return Ok(Pass2Step::EmptyFill);
            }
            if workspace.idles(pinned_p > 0, &plan) {
                return Ok(Pass2Step::Idle);
            }
            let partial_layer_ids: Vec<usize> = partial_staged.iter().map(|(id, _)| *id).collect();
            let swappable_layer_ids: Vec<usize> = partial_staged
                .iter()
                .filter_map(|(id, st)| st.resident_experts.is_some().then_some(*id))
                .collect();
            if dry_omitted_online && !swappable_layer_ids.is_empty() {
                let reason = dry_fallback_for_loop.take().unwrap_or_else(|| {
                    hy4_flash::PartialCacheFallback::CardVramShortfall {
                        detail: "online pull/export allocations did not fit and cached layers did not fill completely".into(),
                    }
                });
                return Ok(Pass2Step::Fallback(reason));
            }
            let attempt_online_sizing = if online_mode && !swappable_layer_ids.is_empty() {
                online_sizing
            } else {
                None
            };

            let mut all_rtx_layers = whole_staged.clone();
            all_rtx_layers.extend(partial_staged);
            all_rtx_layers.sort_by_key(|(id, _)| *id);
            let arena_layout = rank_arena_layout(0, "fitq2", &plans_of(&all_rtx_layers))?;

            let mut pass2_inputs = inputs.clone();
            pass2_inputs.pool = locked_pool;
            pass2_inputs.links = masked_links.clone();
            pass2_inputs.partial_expert_cache = Some(hy4_flash::PartialCacheContract {
                pinned_layers: pinned_p,
                arena_layout: Some(arena_layout.clone()),
                workspace_rows,
                card_workspace,
                card_scratch: card_scratch.clone(),
                split,
                online: attempt_online_sizing,
            });
            let pass2_req = Request {
                pool: Pin::Exact(target_pool_tokens),
                onboard: Pin::Exact(pinned_p as u64),
                ..solve_req.clone()
            };
            match pass2_inputs.admit(pass2_req) {
                Ok(mut admitted) if admitted.placement.pool_tokens == target_pool_tokens => {
                    let online = attempt_online_sizing.map(|sizing| Fitq2OnlineCacheAdmission {
                        sizing,
                        expert_codes: extract_online_expert_codes(&layer_specs, &swappable_layer_ids),
                        start: start.clone(),
                    });
                    admitted.partial_expert_cache = Some(Fitq2PartialCacheAdmission {
                        plan,
                        rtx_layers: all_rtx_layers,
                        partial_layer_ids,
                        arena_layout,
                        card1: None,
                        spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
                        workspace_rows,
                        card_workspace,
                        card_scratch: card_scratch.clone(),
                        split,
                        online,
                        saved_use: start.saved().cloned(),
                        reference_off_onboard_layers: ref_off_onboard_layers,
                        reference_off_arena_bytes: ref_off_arena_bytes,
                    });
                    admitted.partial_cache_fallback = None;
                    Ok(Pass2Step::Admitted((pass2_inputs, admitted)))
                }
                Ok(admitted) => Ok(Pass2Step::CapacityRetry {
                    fallback: hy4_flash::PartialCacheFallback::CardVramShortfall {
                        detail: format!(
                            "Hy4-flash partial expert cache pass2 pool_tokens {} < target {}",
                            admitted.placement.pool_tokens,
                            target_pool_tokens
                        ),
                    },
                    next_budget: budget.saturating_mul(97) / 100,
                }),
                Err(err) => classify_pass2_refusal(err, budget),
            }
        })
    };

    match solve_workspace(admit_cache)? {
        Ok(converged) => Ok(converged),
        Err(reason) => Ok((inputs, fallback_off(pass1, reason))),
    }
}

enum Pass2Step<T> {
    /// Zero experts fit at this cache budget; exit retries and fall back to `pass1`.
    EmptyFill,
    /// The fill completes no layer, so the card has no use for the workspace for prefill.
    Idle,
    /// Immediate fallback to `pass1` with the given reason.
    Fallback(hy4_flash::PartialCacheFallback),
    /// Pass-2 admission converged.
    Admitted(T),
    /// Capacity or pool-token shortfall — preserve classified fallback reason and shrink budget.
    CapacityRetry {
        fallback: hy4_flash::PartialCacheFallback,
        next_budget: u64,
    },
}

fn classify_pass2_refusal<T>(
    err: cuteafd_loader_placement::placement::planner::Refusal,
    cache_budget: u64,
) -> anyhow::Result<Pass2Step<T>> {
    let err = anyhow::Error::new(err);
    if is_capacity_shortfall(&err) {
        Ok(Pass2Step::CapacityRetry {
            fallback: classify_shortfall(&err),
            next_budget: cache_budget.saturating_mul(96) / 100,
        })
    } else {
        Err(err).context("Hy4-flash EXPERT_SWAP_BOUNDARY pass-2 admission failed")
    }
}

fn run_pass2_convergence<T>(
    mut cache_budget: u64,
    dry_omitted_online: bool,
    primary_fallback: Option<hy4_flash::PartialCacheFallback>,
    mut attempt: impl FnMut(u64) -> anyhow::Result<Pass2Step<T>>,
) -> anyhow::Result<Attempt<T, hy4_flash::PartialCacheFallback>> {
    let mut last_fallback: Option<hy4_flash::PartialCacheFallback> = None;
    for _ in 0..6 {
        if cache_budget == 0 {
            break;
        }
        match attempt(cache_budget)? {
            Pass2Step::EmptyFill => break,
            Pass2Step::Idle => return Ok(Attempt::Idle),
            Pass2Step::Fallback(reason) => return Ok(Attempt::Refused(reason)),
            Pass2Step::Admitted(admitted) => return Ok(Attempt::Admitted(admitted)),
            Pass2Step::CapacityRetry { fallback, next_budget } => {
                last_fallback = Some(fallback);
                cache_budget = next_budget;
            }
        }
    }
    // Capacity retries that fail to admit a partial cache (including shrinking until the next fill
    // stages zero experts) fall back cleanly to the already-admitted `pass1` placement while
    // preserving the classified capacity refusal as the fallback reason. Non-capacity errors have
    // already propagated via `?` above.
    let reason = last_fallback
        .or_else(|| dry_omitted_online.then_some(primary_fallback).flatten())
        .unwrap_or_else(|| hy4_flash::PartialCacheFallback::CardVramShortfall {
            detail: "no partial experts fit in leftover card VRAM".into(),
        });
    Ok(Attempt::Refused(reason))
}

#[cfg(test)]
mod expert_paging_classification_tests {
    use super::*;
    use cuteafd_loader_placement::placement::planner::{ContextRequirement, Phase, Refusal};

    fn full_context_shortfall(budget: &str) -> anyhow::Error {
        let limiting = Refusal::Capacity {
            budget: budget.into(),
            phase: Phase::Ready,
            required: 120 << 30,
            available: 115 << 30,
            owners: Vec::new(),
        };
        anyhow::Error::new(Refusal::FullContextShortfall {
            context: 131_072,
            requirement: ContextRequirement::Pinned,
            tokens: 0,
            limiting: Box::new(limiting),
        })
    }

    #[test]
    fn classify_shortfall_recurses_into_full_context_shortfall_limiting_cause() {
        let spark_err = full_context_shortfall("spark0");
        assert!(is_spark_capacity_shortfall(&spark_err));
        match classify_shortfall(&spark_err) {
            hy4_flash::PartialCacheFallback::SparkCapacityShortfall { detail } => {
                assert!(detail.contains("spark0"), "outer detail lost: {detail}");
            }
            other => panic!("expected SparkCapacityShortfall, got {other:?}"),
        }

        let rtx_err = full_context_shortfall("rtx0");
        assert!(!is_spark_capacity_shortfall(&rtx_err));
        match classify_shortfall(&rtx_err) {
            hy4_flash::PartialCacheFallback::CardVramShortfall { detail } => {
                assert!(detail.contains("rtx0"), "outer detail lost: {detail}");
            }
            other => panic!("expected CardVramShortfall, got {other:?}"),
        }

        let host_err = full_context_shortfall("host");
        assert!(!is_spark_capacity_shortfall(&host_err));
        match classify_shortfall(&host_err) {
            hy4_flash::PartialCacheFallback::HostOrOtherShortfall { detail } => {
                assert!(detail.contains("host"), "outer detail lost: {detail}");
            }
            other => panic!("expected HostOrOtherShortfall, got {other:?}"),
        }
    }

    #[test]
    fn pass2_capacity_refusal_shrinking_to_zero_experts_falls_back_preserving_reason() -> anyhow::Result<()> {
        // Attempt 0 hits a pass-2 `rtx0` capacity refusal; shrinking drops below minimum fill so
        // attempt 1 stages 0 experts (`EmptyFill`). Must fall back cleanly (not error) while
        // preserving the pass-2 capacity refusal detail.
        let mut seen_budgets = Vec::new();
        let outcome = run_pass2_convergence::<()>(10_000_000, false, None, |budget| {
            seen_budgets.push(budget);
            if seen_budgets.len() == 1 {
                classify_pass2_refusal(
                    Refusal::Capacity {
                        budget: "rtx0".into(),
                        phase: Phase::Ready,
                        required: 97 << 30,
                        available: 96 << 30,
                        owners: Vec::new(),
                    },
                    budget,
                )
            } else {
                Ok(Pass2Step::EmptyFill)
            }
        })?;
        assert_eq!(seen_budgets, vec![10_000_000, 9_600_000]);
        match outcome {
            Attempt::Refused(hy4_flash::PartialCacheFallback::CardVramShortfall { detail }) => {
                assert!(
                    detail.contains("rtx0"),
                    "expected preserved rtx0 refusal detail, got: {detail}"
                );
            }
            other => panic!("expected CardVramShortfall fallback, got {other:?}"),
        }

        // Exhausting all 6 capacity retries without reaching 0 experts also falls back cleanly
        // with the classified refusal (here Spark `FullContextShortfall`).
        let mut attempts = 0usize;
        let exhausted = run_pass2_convergence::<()>(10_000_000, false, None, |budget| {
            attempts += 1;
            classify_pass2_refusal(
                Refusal::FullContextShortfall {
                    context: 131_072,
                    requirement: ContextRequirement::Pinned,
                    tokens: 0,
                    limiting: Box::new(Refusal::Capacity {
                        budget: "spark0".into(),
                        phase: Phase::Ready,
                        required: 121 << 30,
                        available: 120 << 30,
                        owners: Vec::new(),
                    }),
                },
                budget,
            )
        })?;
        assert_eq!(attempts, 6);
        match exhausted {
            Attempt::Refused(hy4_flash::PartialCacheFallback::SparkCapacityShortfall { detail }) => {
                assert!(detail.contains("spark0"), "detail lost: {detail}");
            }
            other => panic!("expected SparkCapacityShortfall fallback, got {other:?}"),
        }

        // Initial zero-expert fill with no prior refusal preserves the no-fit reason (or
        // `primary_fallback` when `dry_omitted_online` was set).
        let no_fill = run_pass2_convergence::<()>(1_000, false, None, |_| Ok(Pass2Step::EmptyFill))?;
        match no_fill {
            Attempt::Refused(hy4_flash::PartialCacheFallback::CardVramShortfall { detail }) => {
                assert!(detail.contains("no partial experts fit"), "unexpected detail: {detail}");
            }
            other => panic!("expected default no-fill CardVramShortfall, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn pass2_non_capacity_error_still_propagates() {
        let mut attempts = 0usize;
        let err = run_pass2_convergence::<()>(10_000_000, false, None, |budget| {
            attempts += 1;
            if attempts == 1 {
                classify_pass2_refusal(
                    Refusal::Capacity {
                        budget: "rtx0".into(),
                        phase: Phase::Ready,
                        required: 97 << 30,
                        available: 96 << 30,
                        owners: Vec::new(),
                    },
                    budget,
                )
            } else {
                classify_pass2_refusal(
                    Refusal::InvalidFact("synthetic corrupt partial arena metadata".into()),
                    budget,
                )
            }
        })
        .unwrap_err();
        assert_eq!(attempts, 2);
        let chain = format!("{err:#}");
        assert!(
            chain.contains("pass-2 admission failed")
                && chain.contains("synthetic corrupt partial arena metadata"),
            "unexpected non-capacity error chain: {chain}"
        );
    }
}
