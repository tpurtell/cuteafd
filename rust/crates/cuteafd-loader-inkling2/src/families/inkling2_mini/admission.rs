//! Unified fact gatherer for Inkling 2 Mini TP1 admission (`cuteafd plan --layout` and serve).
use crate::{families::inkling2::draft::prefix_mark_slots, families::inkling2::draft::DraftLayout, families::inkling2::draft::Selection};
use crate::families::inkling2::execution::SequenceLayout;
use crate::{families::inkling2_mini::weight_layout::layer_experts, families::inkling2_mini::weight_layout::MiniTargetWeights, families::inkling2_mini::Inkling2MiniConfig};
use cuteafd_core::GqaRowServingLayout;
use crate::{placement::families::inkling2_mini as shared, placement::families::inkling2_mini::LocalBacking, placement::families::inkling2_mini::LocalPackage, placement::families::inkling2_mini::MiniInputs};
use cuteafd_loader_placement::{placement::planner::serving, placement::planner::Budget, placement::planner::Context, placement::planner::PrefillShape};
use cuteafd_loader_placement::{placement::ArchContext, placement::ResidentWeights};
use anyhow::Context as _;
use std::{path::Path, sync::Arc};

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

#[derive(Debug, Clone)]
pub enum Coordinator {
    Planned { card: cuteafd_loader_placement::placement::CoordinatorCard },
    Measured { sample: (u64, u64, u64), loaded_code: u64 },
}

impl Coordinator {
    fn physical(&self) -> u64 {
        match self {
            Self::Planned { card } => card.physical_bytes,
            Self::Measured { sample, .. } => sample.0,
        }
    }

    fn budget(&self) -> Budget {
        match self {
            Self::Planned { card } => shared::planned_budget(
                card.physical_bytes,
                card.logical_bytes,
                ArchContext::for_device("sm_120", card.physical_bytes).context_bytes,
            ),
            Self::Measured { sample, .. } => shared::measured_budget(sample.0, sample.1, sample.2),
        }
    }
}

pub struct FactsRequest<'a> {
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    pub vision_replicas: usize,
    pub media_cache_bytes: Option<u64>,
    pub checkpoint: &'a cuteafd_loader_placement::plan::Checkpoint,
    pub catalog: &'a cuteafd_loader_placement::OfficialV41Catalog,
    pub cfg: &'a Inkling2MiniConfig,
    pub kv_format: GqaRowServingLayout,
    pub swa_format: GqaRowServingLayout,
    pub drafter: Option<Selection>,
    pub dflash: Option<(&'a Path, Selection)>,
    pub manifest_path: Option<&'a Path>,
    pub manifest: Option<Arc<serde_json::Value>>,
    pub coordinator: Coordinator,
    pub prefill: PrefillShape,
    /// `--decode-graphs` (default on): off charges no graph reserve.
    pub decode_graphs: bool,
    /// Whether the launch resolves zero-waste bucketed decode graphs (#650): the engine's
    /// startup decision at serve, [`crate::families::inkling2::buckets_resolved`] when
    /// planning. Charges the bucketed graph census.
    pub decode_graph_buckets: bool,
    /// Admitted per-lane decode/verify row budget (`DECODE_ROWS`, 1..=128).
    pub decode_rows: u32,
    pub context_tokens: u64,
    pub pool_tokens: Option<u64>,
    pub target_pool_tokens: Option<u64>,
    pub sequences: u64,
    pub host: (u64, u64),
    pub host_cache_bytes: Option<u64>,
    pub prefix_entries: u64,
    pub prefix_mark_budget: u64,
    pub head: serving::BlasHead,
    pub expert_usage: bool,
    pub resident_weight_limit: ResidentWeights,
}

/// Builds homogeneous TP1 local expert backings (NVFP4 layers 0..20, MXFP8 layers 20..24).
/// Fails closed when packages are missing in measured/installed mode; allows a bounded
/// formula estimate only for header-only planning when `allow_header_only_fallback` is true.
pub fn local_package(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    manifest: Option<&Path>,
    rows: u64,
    allow_header_only_fallback: bool,
) -> LocalPackage {
    let build = || -> anyhow::Result<LocalPackage> {
        let routed = catalog.routed_experts();
        let layers: Vec<usize> = (routed.first_layer..routed.layers).collect();
        let tensors = catalog
            .fp8()
            .context("Inkling 2 Mini requires native NVFP4/MXFP8 expert catalog")?;
        let mut backings = Vec::new();
        for (view, group_layers) in tensors.homogeneous_layers(&layers)? {
            let (scratch, output) = match cuteafd_loader_placement::placement::rtx_onboard::fp8_workspace_requests(
                &view,
                manifest,
                rows,
                1,
                "inkling2_mini",
            ) {
                Ok(requests) => {
                    let raw = *requests.first().context("native package scratch absent")?;
                    let (scratch, output, _) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(
                        usize::try_from(raw)?,
                        routed.hidden,
                        usize::try_from(rows)?,
                    )?;
                    (scratch, output)
                }
                Err(_) if allow_header_only_fallback && manifest.is_none() => {
                    // Header-only planning without installed packages beside PROGRAMS.json.
                    let (scratch, output, _) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(
                        128 << 20,
                        routed.hidden,
                        usize::try_from(rows)?,
                    )?;
                    (scratch, output)
                }
                Err(error) => return Err(error),
            };
            let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
                &view.for_coordinator(),
                &group_layers,
                1,
                0,
                cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(128),
            )?;
            let id = cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("fp8", 0, &regions)?;
            backings.push(LocalBacking {
                gpu: 0,
                layers: group_layers,
                arena: cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(id, regions)?,
                workspace: vec![("scratch".into(), scratch as u64), ("output".into(), output as u64)],
            });
        }
        Ok(LocalPackage::Installed { backings })
    };
    build().unwrap_or_else(|error| LocalPackage::Missing(format!("{error:#}")))
}

pub struct SelectedWeights {
    pub target: MiniTargetWeights,
    pub drafter: Option<(
        crate::families::inkling2::recurrent_draft::RecurrentBlockConfig,
        Vec<crate::families::inkling2::recurrent_draft::loading::RecurrentWeightLayout>,
        cuteafd_loader_placement::shared::dense_read::MountLoad,
    )>,
}

impl SelectedWeights {
    pub fn new(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, cfg: &Inkling2MiniConfig, draft: bool) -> anyhow::Result<Self> {
        let target = MiniTargetWeights::plan(checkpoint, cfg)?;
        let drafter = draft
            .then(|| {
                let view = checkpoint
                    .view
                    .as_ref()
                    .context("bundled drafter needs selected checkpoint view")?;
                DraftLayout::select_weights(view, 1, 0)
            })
            .transpose()?;
        Ok(Self { target, drafter })
    }
}

pub fn gather(request: &FactsRequest<'_>) -> Result<MiniInputs, Refused> {
    let weights = SelectedWeights::new(request.checkpoint, request.cfg, request.drafter.is_some()).map_err(|error| {
        refused(
            format!("Inkling 2 Mini target or drafter arena inventory refused: {error:#}"),
            "Provide complete headers for all 24 layers, cross-pass queries, and 144 controllers.",
        )
    })?;
    gather_with_weights(request, weights)
}

/// The released Mini opt-in geometry. This is checked by both planner and
/// serving before device allocation. Host+spec combined, graphs, external
/// drafters and media remain separate qualifications.
pub fn require_bms_options(kv: GqaRowServingLayout, swa: GqaRowServingLayout, graphs: bool,
    vision: cuteafd_loader_plan::plan::MediaMode, draft: Option<cuteafd_core::GqaPlaneKvLayout>,
    external_draft: bool, host_bytes: Option<u64>, decode_rows: u32, prefill: PrefillShape)
    -> anyhow::Result<Option<cuteafd_core::GqaBmsKvLayout>> {
    let Some(layout) = kv.bms_layout() else { return Ok(None) };
    crate::families::inkling2::bms_admission::format_pair(layout)?;
    let refuse = |gap| cuteafd_core::BmsEngineNotWired {
        family: "inkling2_mini", key: "GQA_KV_CACHE", choice: layout.label(), gap,
    };
    if decode_rows > 64 { return Err(cuteafd_core::BmsError::DecodeRows(decode_rows as usize).into()); }
    if decode_rows == 0 || prefill.waves != 1 || !(64..=4096).contains(&prefill.rows) || prefill.rows % 64 != 0 {
        return Err(refuse("Mini BMS requires 1..=64 decode rows and one page-aligned prefill wave").into());
    }
    if graphs { return Err(refuse("Mini BMS requires DECODE_GRAPHS=off").into()); }
    if vision != cuteafd_loader_plan::plan::MediaMode::Off { return Err(refuse("Mini BMS requires VISION=off").into()); }
    // Private G9 WIP only. Both early serving checks and the planner use
    // this gate. Shared gather below verifies the remaining solved geometry.
    let private_host = cfg!(feature = "dev-mini-bms-host-qualification")
        && host_bytes == Some(4 << 30)
        && draft.is_none() && !external_draft
        && decode_rows == 64 && prefill.rows == 64
        && std::env::var("CUTEAFD_PRIVATE_MINI_G9").as_deref() == Ok("1");
    if !private_host && host_bytes != Some(0) { return Err(refuse("Mini BMS requires HOST_CACHE_BYTES=0 until combined host/spec qualification").into()); }
    if swa != GqaRowServingLayout::I8 { return Err(refuse("Mini BMS requires SWA_KV_CACHE=i8").into()); }
    if external_draft || draft.is_some_and(|kv| kv != cuteafd_core::GqaPlaneKvLayout::Fp8) {
        return Err(refuse("Mini BMS supports SPECULATOR=off or bundled dspark with DRAFT_KV_CACHE=fp8").into());
    }
    Ok(Some(layout))
}

pub fn gather_with_weights(request: &FactsRequest<'_>, weights: SelectedWeights) -> Result<MiniInputs, Refused> {
    use crate::{families::inkling2::bms_admission::CandidateAdmission, families::inkling2::bms_plan};
    let reject=|error:anyhow::Error|refused(format!("Mini BMS: {error:#}"),"Use exact linked role and supported candidate geometry.");
    let layout=require_bms_options(request.kv_format,request.swa_format,request.decode_graphs,
        request.vision, request.drafter.map(|d|d.kv_cache), request.dflash.is_some(),
        request.host_cache_bytes, request.decode_rows, request.prefill).map_err(reject)?;
    let candidate = if let Some(layout) = layout {
        let context=if request.context_tokens==0 {request.cfg.text.max_position as u64} else {request.context_tokens};
        if request.host_cache_bytes != Some(0) && !(request.context_tokens == 4096
            && request.pool_tokens == Some(8192) && request.sequences == 4
            && request.prefix_entries == 4 && request.prefix_mark_budget == 2 << 30
            && request.manifest.is_some()) {
            return Err(reject(anyhow::anyhow!("Mini G9 needs C4/context4096/pool8192/4 entries/2 GiB marks and a manifest")));
        }
        let candidate=CandidateAdmission::mini(request.cfg,layout,request.swa_format,
            bms_plan::shape(request.sequences,context,request.decode_rows,request.prefill,0,1).map_err(reject)?).map_err(reject)?;
        bms_plan::validate_manifest(&candidate,request.manifest.as_deref(),&bms_plan::pinned_revision().map_err(reject)?).map_err(reject)?;
        Some(candidate)
    } else { None };
    gather_target(request,weights,candidate.as_ref())
}

fn gather_target(request: &FactsRequest<'_>, weights: SelectedWeights,
    candidate:Option<&crate::families::inkling2::bms_admission::CandidateAdmission>) -> Result<MiniInputs, Refused> {
    let cfg = request.cfg;
    let t = &cfg.text;
    let context = if request.context_tokens == 0 {
        t.max_position as u64
    } else {
        request.context_tokens
    };
    if context > t.max_position as u64 {
        return Err(refused(
            format!("Inkling 2 Mini context {context} exceeds checkpoint maximum {}", t.max_position),
            "Lower --max-context-tokens.",
        ));
    }
    let shape = request.prefill;
    let decode_rows = request.decode_rows;
    if !(1..=shared::MAX_DECODE_ROWS).contains(&decode_rows) {
        return Err(refused(
            format!(
                "Inkling 2 Mini decode_rows {decode_rows} exceeds supported 1..={}",
                shared::MAX_DECODE_ROWS
            ),
            "Set DECODE_ROWS to auto or 1..=128.",
        ));
    }
    let routed: Vec<usize> = (0..t.layers).collect();
    let SelectedWeights { target, drafter } = weights;
    let mut mount = target
        .mount_load(request.checkpoint)
        .map_err(|error| refused(format!("Inkling 2 Mini mount inventory refused: {error:#}"), "Check checkpoint headers."))?;
    let experts = layer_experts(request.checkpoint, cfg).map_err(|error| {
        refused(
            format!("Inkling 2 Mini routed expert inventory refused: {error:#}"),
            "Provide complete NVFP4 (layers 0..20) and MXFP8 (layers 20..24) headers.",
        )
    })?;
    let bare_default_plan = matches!(request.coordinator, Coordinator::Planned { .. })
        && request.manifest.is_none()
        && (request.kv_format, request.swa_format)
            == (crate::families::inkling2::DEFAULT_KV, crate::families::inkling2::DEFAULT_SWA_KV);
    if candidate.is_none() && !bare_default_plan {
        crate::families::inkling2::validate_target_records(request.manifest.as_deref(), true, 1,
            decode_rows as usize, request.kv_format, request.swa_format)
            .map_err(|e| refused(e.to_string(), "Install matching Inkling Mini KV exports."))?;
    }
    let allow_fallback = matches!(request.coordinator, Coordinator::Planned { .. });
    let local = local_package(
        request.catalog,
        request.manifest_path,
        shape.rows.max(u64::from(decode_rows)),
        allow_fallback,
    );
    let program_set = match (&request.coordinator, request.manifest.as_deref()) {
        (Coordinator::Planned { .. }, Some(manifest)) => {
            use crate::{families::inkling2::selected_target_program, families::inkling2::selected_draft_program};
            let recurrent = drafter.as_ref().zip(request.drafter).map(|((cfg, _, _), draft)|
                (draft.kv_cache, cfg.transformer.kv_heads));
            let mut set = cuteafd_loader_placement::placement::ProgramSet::from_manifest(manifest,
                &["inkling2_mini", "inkling_draft", "draft_bf16"]);
            let keep = |name: &str| match cuteafd_core::coordinator_programs::program_namespace(name) {
                Some("inkling2_mini") => selected_target_program(name, true, 1, decode_rows as usize, request.kv_format, request.swa_format),
                Some("inkling_draft") => selected_draft_program(name, recurrent),
                Some("draft_bf16") if recurrent.is_none() && request.dflash.is_none() => {
                    use cuteafd_ffi::draft_projection::ProjectionOutput::{Bf16, F32};
                    name == Bf16.program_name(t.heads * t.head_dim, t.hidden)
                        || name == Bf16.program_name(64, 1024)
                        || name == F32.program_name(t.hidden, t.experts)
                }
                _ => true,
            };
            set.names.retain(|name| keep(name));
            set.scratch.retain(|(name, _)| keep(name));
            Some(set)
        },
        _ => None,
    };
    let code = match &request.coordinator {
        Coordinator::Planned { .. } => cuteafd_loader_placement::placement::inventory::loaded_code_allowance(
            "inkling2_mini",
            "experts",
            false,
            0,
            ArchContext::for_device("sm_120", request.coordinator.physical()),
            program_set.as_ref(),
        )
        .bytes,
        Coordinator::Measured { loaded_code, .. } => *loaded_code,
    };
    let graph_keys = crate::serving_capacity::inkling2_mini_graphs::KeySpace::for_config(
        request.sequences,
        decode_rows as usize,
        request.drafter.is_some() || request.dflash.is_some(),
    ).bucketed(decode_rows as usize, request.decode_graph_buckets);
    let graph_reserve = crate::serving_capacity::inkling2_mini_graphs::policy(0, graph_keys, request.decode_graphs)
        .map_err(|error| refused(format!("Inkling 2 Mini graph reserve refused: {error}"), "Fix GPU_GRAPH_RESERVE."))?
        .bytes;

    let (host_total, host_available) = request.host;
    let budgets = vec![
        request.coordinator.budget(),
        cuteafd_loader_placement::placement::shared_helpers::host_budget(host_total, host_available),
    ];

    let page_bytes = if let Some(c)=candidate {c.host_page_bytes} else {
        let global_slots=cfg.global_cache_slots().len() as u64;
        let record_bytes=request.kv_format.record_bytes(t.kv_heads,t.head_dim) as u64;
        shared::PAGE_ROWS * record_bytes * global_slots
    };
    let mark_bytes = if let Some(c)=candidate {c.host_mark_bytes} else {(0..cfg.cache_slots())
        .map(|slot| SequenceLayout::with_swa(t, cfg.cache_slot_is_local(slot), 1, request.swa_format).map(|l| l.bytes as u64))
        .sum::<anyhow::Result<u64>>()
        .map_err(|error| refused(format!("Inkling 2 Mini 48-slot state refused: {error}"), "Check window geometry."))?};
    let dflash = request.dflash.map(|(snapshot, selection)| {
        super::dflash::Layout::new(snapshot, cfg, usize::try_from(request.sequences)?,
            usize::try_from(shape.rows)?, usize::try_from(shape.waves)?, decode_rows as usize, selection.sms,
            selection.kv_cache, request.manifest.as_deref())
    }).transpose().map_err(|error| refused(format!("Mini DFlash2 inventory refused: {error:#}"),
        "Provide complete DFlash2 checkpoint headers and native BF16 projection exports."))?;
    let draft_mark = request
        .drafter
        .zip(drafter.as_ref())
        .map(|(selection, (config, _, _))| config.window_mark_bytes(selection.kv_cache, 0, 1, 0))
        .transpose()
        .map_err(|error| refused(format!("Mini drafter mark inventory refused: {error:#}"), "Check bundled MTP config."))?
        .unwrap_or(0) as u64 + dflash.as_ref().map_or(0, |d| d.mark_bytes as u64);

    // Full-context draft pages ride the host tier's own slab class.
    let draft_page_bytes = request
        .drafter
        .zip(drafter.as_ref())
        .map(|(selection, (config, _, _))| config.draft_page_bytes(selection.kv_cache, 0, 1, 0))
        .transpose()
        .map_err(|error| refused(format!("Mini drafter page inventory refused: {error:#}"), "Check bundled MTP config."))?
        .unwrap_or(0) as u64;
    let host_prefix = if request.host_cache_bytes == Some(0) || request.prefix_entries == 0 {
        serving::HostPrefixOwners {
            quota_bytes: 0,
            chunk_bytes: 0,
        }
    } else {
        let geometry = cuteafd_core::prefix::HostCacheGeometry {
            unit_rows: shared::PAGE_ROWS,
            page_bytes,
            mark_bytes: mark_bytes + draft_mark,
            draft_bytes: 0,
            draft_page_bytes,
        };
        let quota = geometry
            .resolve(
                request.host_cache_bytes,
                context,
                request.sequences,
                host_total,
                geometry.chunk_bytes(),
            )
            .map_err(|error| {
                refused(
                    format!("Inkling 2 Mini host prefix cache refused: {error}"),
                    "Set HOST_CACHE_BYTES to at least the required minimum, or to 0 to turn it off.",
                )
            })?;
        if candidate.is_some() && (quota != 4 << 30 || geometry.chunk_bytes() != 256 << 20) {
            return Err(refused("Mini G9 host quota or chunk mismatch", "Require sixteen 256 MiB chunks."));
        }
        serving::HostPrefixOwners {
            quota_bytes: quota,
            chunk_bytes: geometry.chunk_bytes().min(quota.max(1)),
        }
    };

    let push_required = match cuteafd_loader_placement::push_load::namespace(&request.checkpoint.snapshot) {
        Ok(_) => true,
        Err(error)
            if error.kind() == std::io::ErrorKind::NotFound
                && error.raw_os_error().is_none()
                && request.checkpoint.snapshot.exists() =>
        {
            false
        }
        Err(error) => {
            return Err(refused(
                format!("Inkling 2 Mini checkpoint namespace refused: {error}"),
                "Restore SparkNest namespace metadata; required push cannot fall back to mount.",
            ));
        }
    };
    if !push_required {
        if let Some((_, _, draft_mount)) = &drafter {
            mount.merge(*draft_mount);
        }
    }

    let capacity = request.coordinator.budget().logical_bytes;
    let ctx = Context::resolve(context, (request.context_tokens > 0).then_some(request.context_tokens));
    let mut pool_facts = cuteafd_loader_placement::placement::PoolFacts::new(ctx, request.pool_tokens, shared::PAGE_ROWS);
    pool_facts.memory = vec![cuteafd_loader_placement::placement::PoolMemory {
        available_bytes: capacity,
        bytes_per_unit: page_bytes,
    }];
    pool_facts.target = request.target_pool_tokens;
    let pool = cuteafd_loader_placement::placement::prepare_pool(pool_facts)
        .map_err(|error| refused(format!("invalid KV pool policy: {error}"), "Set KV min <= target <= max."))?;

    let vision = cuteafd_loader_plan::placement::still_encoder::StillEncoder::planned(
        request.checkpoint,
        request.vision,
        request.vision_replicas,
        &budgets,
        request.media_cache_bytes.unwrap_or(256 << 20),
    )
    .map_err(|error| refused(format!("Inkling 2 Mini vision inventory refused: {error:#}"), "Provide bundled PE tensors."))?;

    let prefix_mark_slots = prefix_mark_slots(
        request.sequences,
        request.prefix_entries,
        candidate.map_or(mark_bytes,|c|c.mark_budget_bytes),
        draft_mark,
        request.prefix_mark_budget,
        host_prefix.quota_bytes > 0,
    )
    .map_err(|error| refused(format!("Inkling 2 Mini prefix slots refused: {error:#}"), "Check combined mark extent."))?;

    let drafter = request
        .drafter
        .zip(drafter)
        .map(|(selection, (config, weights, _))| {
            // Scored dSpark plans every eligible active sequence before head-score
            // settling trims to the verify row budget; admit up to the admitted
            // DECODE_ROWS so C48 runs in one compacted drafter batch instead of splitting.
            let draft_sequences = usize::try_from(request.sequences)?.min(decode_rows as usize);
            DraftLayout::from_weights_for_decode_rows(
                config,
                weights,
                usize::try_from(request.sequences)?,
                draft_sequences,
                usize::try_from(context)?,
                usize::try_from(pool.maximum_tokens())?,
                usize::try_from(shape.rows)?,
                usize::try_from(shape.waves)?,
                decode_rows as usize,
                selection.sms,
                selection.kv_cache,
                request.manifest.as_deref(),
            )
            .map(|layout| shared::Drafter { layout })
        })
        .transpose()
        .map_err(|error| refused(format!("Mini bundled drafter inventory refused: {error:#}"), "Check MTP headers and exports."))?;

    let target_format=match candidate {
        Some(c)=>crate::families::inkling2::bms_admission::format_pair(c.ranks[0].layout)
            .map_err(|error|refused(error.to_string(),"Check BMS format."))?.0,
        None=>request.kv_format,
    };
    Ok(MiniInputs {
        cfg: cfg.clone(),
        kv_format: target_format,
        bms_layout: candidate.map(|c| c.ranks[0].layout),
        swa_format: request.swa_format,
        context: ctx,
        pool,
        prefill: shape,
        decode_rows,
        sequences: request.sequences,
        prefix_entries: request.prefix_entries,
        prefix_mark_budget: request.prefix_mark_budget,
        prefix_mark_slots,
        prefix_mark_bytes: candidate.map_or(mark_bytes, |c| c.mark_budget_bytes) + draft_mark,
        target,
        routed: routed.clone(),
        experts,
        local,
        drafter,
        dflash,
        vision,
        budgets,
        code,
        graph_reserve,
        head: request.head,
        host_prefix,
        device_sampling: true,
        expert_usage: request.expert_usage.then(|| cuteafd_core::expert_usage::Geometry {
            layers: t.layers,
            experts: t.experts,
            topk: t.topk,
            routed_layers: routed,
        }),
        resident_weight_limit: Some(request.resident_weight_limit),
        mount,
        push_required,
    })
}
