//! GLM Flash plan adapter. All coordinator admission is the runtime's shared request.
use cuteafd_loader_plan::plan::layout::*;
use cuteafd_loader_plan::plan::{Component, ExpertPlacement, Owner, PlanReport, Status};
use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout, Waste};
use cuteafd_loader_placement::serving_capacity::{decode_graph_buckets::BucketsMode, Exl3Epilogue};
use anyhow::Context;
use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
use cuteafd_loader_placement::{placement, placement::Baseline, placement::Onboard};
use crate::placement::families::glm5_flash as glmf;
use crate::plan::families::glm5_flash::fitq2;
use crate::{families::glm5_flash::GlmNextConfig, families::glm5_flash::resident};

pub fn layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions) -> MemoryLayout {
    layout_with_native(report, model, input, options, None)
}

pub fn native_layout(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions,
    facts: &cuteafd_loader_placement::plan::exlr8::native::DenseFacts, metadata: &cuteafd_loader_placement::plan::exlr8::residency::MetadataInput)
    -> anyhow::Result<MemoryLayout> {
    let memory = layout_with_native(report, model, input, options, Some((facts, metadata)));
    anyhow::ensure!(report.solver_placement.is_some(), "{}", report.hints.iter()
        .map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; "));
    Ok(memory)
}

fn layout_with_native(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions,
    exlr8: Option<(&cuteafd_loader_placement::plan::exlr8::native::DenseFacts, &cuteafd_loader_placement::plan::exlr8::residency::MetadataInput)>) -> MemoryLayout {
    let physical_sparks = report.placement.spark_ranks();
    if let Some(view) = input.checkpoint().view.as_ref().filter(|view| view.fitq2().is_some()) {
        match fitq2::expert_contract(view, options.rtx_bytes.len()) {
            Ok(contract) => report.experts = Some(contract),
            Err(error) => {
                report.refuse_placement(format!("{error:#}"), "Use a package whose experts GLM Flash runs.");
                return MemoryLayout { devices: vec![], pool_tokens: 0, waste: vec![], notes: vec![] };
            }
        }
    }
    let routed = model.spec().moe_layers();
    let onboard_setting = options.resolve_onboard(routed);
    let all_onboarded = routed > 0 && onboard_setting == Some(Onboard::Layers(routed));
    let auto_onboard = matches!(onboard_setting, None | Some(Onboard::Auto));
    let remote_experts = report.spark_ranks > 0 && !all_onboarded
        && (exlr8.is_some() || report.experts.as_ref().is_some_and(|contract| contract.spark_worlds.contains(&report.spark_ranks)));
    let remote_world = if remote_experts { report.spark_ranks } else { 0 };
    let explicit_waves = requested_prefill_waves(options);

    // Explicit multi-wave prefill (`PREFILL_WAVES > 1`), explicit partial/full onboarding,
    // or zero remote-expert Sparks resolve in one pass via shared admission.
    if remote_world == 0 || !auto_onboard || explicit_waves.is_some_and(|w| w > 1) {
        return layout_for_experts(report, model, input, options, exlr8,
            remote_world, physical_sparks, all_onboarded, routed);
    }

    // `Onboard::Auto` with Sparks available and unset (or 1) prefill waves: evaluate both
    // the remote multi-wave geometry (`0..routed` via shared admission) and the full local
    // geometry (`expert_world = 0`, `1 x <=4096`, preserving physical Sparks for Vision).
    // Prefer all-local whenever it fits without losing KV pool capacity.
    let original_report = report.clone();
    let original_options = options.clone();
    let remote_memory = layout_for_experts(report, model, input, options, exlr8,
        remote_world, physical_sparks, false, routed);
    let remote_fits = layout_pass_fits(report, &remote_memory);
    if !remote_fits && (has_invalid_spark_policy(&original_options, physical_sparks) || configured_spark_rings().is_err()) {
        return remote_memory;
    }
    let mut local_report = original_report;
    let mut local_options = original_options;
    let local_memory = layout_for_experts(&mut local_report, model, input, &mut local_options, exlr8,
        0, physical_sparks, false, routed);
    let local_fits = layout_pass_fits(&local_report, &local_memory);
    if (!remote_fits && local_fits)
        || (remote_fits && local_fits && prefer_local_over_remote(&local_report, report, false))
    {
        *report = local_report;
        *options = local_options;
        return local_memory;
    }
    if !remote_fits && !local_fits {
        append_fallback_refusal_hints(report, &local_report);
    }
    remote_memory
}

#[allow(clippy::too_many_arguments)]
fn layout_for_experts(report: &mut PlanReport, model: &dyn cuteafd_loader_plan::plan::FamilyModel,
    input: &cuteafd_loader_plan::plan::PlanInput, options: &mut LayoutOptions,
    exlr8: Option<(&cuteafd_loader_placement::plan::exlr8::native::DenseFacts, &cuteafd_loader_placement::plan::exlr8::residency::MetadataInput)>,
    expert_world: usize, physical_sparks: usize, all_onboarded: bool, routed: usize) -> MemoryLayout {
    report.tp2_dflash = Some(options.tp2_dflash);
    let prefill = match resolve_prefill(input, report, options, expert_world,
        crate::plan::families::glm5_flash::flash_prefill_limits(expert_world)) {
        Ok(shape) => shape,
        Err(error) => return unsupported_prefill_for_onboard(report, error, all_onboarded, routed),
    };
    let shape = Shape::resolve(input, report, model, options, ShapePolicy::manifest_bounded());
    let (manifest, rows, sequences, context) = (shape.manifest.as_deref(), shape.prefill_rows,
        shape.concurrency, shape.context_tokens);
    let checkpoint = input.checkpoint();
    let mut notes = vec![format!("resolved context {context} tokens")];
    let ranks = if options.head_split && options.rtx_bytes.len() >= 2 { 2 } else { 1 };
    report.replay_records = Some(if options.glmf_shared_replay
        || (options.glmf_auto_replay && cuteafd_core::launch_settings::glmf_replay_records(None, None, ranks, options.pool_tokens.filter(|&n| n > 0).is_none(), expert_world > 0).value == "shared") {
        "shared"
    } else {
        "own"
    });
    let mut devices: Vec<_> = options.rtx_bytes.iter().take(ranks).enumerate().map(|(rank, &bytes)| DeviceLayout {
        kind: DeviceKind::Rtx, index: rank as u32, capacity_bytes: bytes.saturating_sub(cuteafd_loader_placement::placement::reserve::gpu("glm5_flash")), worker_budget_bytes: 0,
        items: vec![], kv_tokens: 0 }).collect();
    let mut pool = 0;
    let mut waste = Vec::new();
    let mut fitq_sparks = Vec::new();
    let admitted = (|| -> anyhow::Result<(placement::Placement, glmf::GlmfWorkingSet)> {
        // The launch's NoPE latent records (`MLA_KV_CACHE`) size the pool.
        let cfg = GlmNextConfig::from_hf(&checkpoint.config)?.with_kv_cache(options.mla_kv)?;
        let fp8 = cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8;
        anyhow::ensure!(fp8 || exlr8.is_none(),
            "EXLR8 GLM Flash stores fp8 latent records, not {}", cfg.kv_cache);
        // The fixed-size estimate used without a manifest describes FP8 programs.
        anyhow::ensure!(fp8 || manifest.is_some(),
            "GLM Flash {} records need --workspace-manifest with their programs", cfg.kv_cache);
        anyhow::ensure!(!options.tp2_dflash || (ranks == 2 && !options.glmf_drafter_disabled
            && options.drafter_bytes == 0),
            "TP2 DFlash requires two coordinator GPUs and checkpoint-derived physical owners");
        let spark_ranks = expert_world;
        let expert_placement = ExpertPlacement::from_spark_ranks(expert_world);
        let lanes = prefill.waves;
        let decode_rows_req = u64::from(options.decode_rows);
        let decode_rows = crate::serving_capacity::glmf_program_decode_rows(decode_rows_req);
        anyhow::ensure!(exlr8.is_none() || decode_rows_req <= 64,
            "GLM 5.3 Flash native EXLR8 --decode-rows > 64 is pending #435 hardware qualification (use --decode-rows <= 64)");
        let fitq = checkpoint.view.as_ref().and_then(|view| view.fitq2().map(|manifest| (view, manifest)));
        if let Some((view, manifest)) = fitq {
            if ranks == 1 && expert_world == 0 {
                let gb = |bytes: u64| bytes as f64 / 1e9;
                let experts = report.fitq2.as_ref().context("missing FITQ inventory")?.routed_bytes;
                let card = options.rtx_bytes.first().copied().unwrap_or(0);
                anyhow::ensure!(experts <= card, "GLM Flash FITQ requires two RTX cards, or one with Sparks: its experts alone take \
                    {:.1} GB, {:.1} GB more than this card has", gb(experts), gb(experts - card));
                anyhow::ensure!(physical_sparks > 0, "GLM Flash FITQ requires two RTX cards, or one with Sparks");
            }
            anyhow::ensure!(!options.host_embedding && options.decode_graphs && exlr8.is_none(),
                "GLM Flash FITQ requires GPU embedding and decode graphs");
            let block = manifest.a8;
            options.fitq_prefill = options.fitq_prefill.for_a8_block(block)?.for_decode_rows(decode_rows as u32)?;
            let programs = fitq2::installed_programs(options);
            let decision = fitq2::resolve_decode(view, &fitq2::DecodeLaunch {
                cards: ranks, manifest: programs, experts: programs, decode_rows: usize::try_from(options.decode_rows)?,
                bucketed_graphs: options.decode_graph_buckets == BucketsMode::On,
            }, options.fitq_decode)?;
            options.fitq_decode = decision.decode.into();
            report.exl3_decode = Some(decision);
        }
        let draft_config = if options.glmf_drafter_disabled || options.drafter_bytes > 0 { None } else {
            let path = match options.glmf_drafter_snapshot.clone() {
                Some(path) => path,
                None => cuteafd_loader_io::installed_drafter_snapshot("incoai/GLM-5.3-Flash-DFlash2",
                    "provide --glmf-drafter-snapshot or disable the drafter")?,
            };
            let config = std::fs::read(path.join("config.json")).with_context(|| format!("drafter {}", path.display()))?;
            let config = serde_json::from_slice::<serde_json::Value>(&config)?;
            let (slots, batch) = cuteafd_loader_plan::draft_representation::flash_serving_draft_limits(
                usize::try_from(sequences)?, usize::try_from(options.glm_draft_sequences())?,
                options.draft_context_slots.map(usize::try_from).transpose()?);
            let capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config, slots, batch)?;
            Some((config, capacity, path))
        };
        let attention_plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(
            64, draft_config.as_ref().map(|(_, capacity, _)| capacity.block_rows / capacity.max_batch_sequences - 1),
            options.glm5_attention_plan_rows)?;
        let sms = options.physical_sms.unwrap_or(placement::ArchContext::coordinator(options.rtx_bytes[0], None).sms);
        // The same selection as the daemon's: this launch's record first, then the card's plans.
        let card_manifest = shape.manifest.clone().map(|manifest| -> anyhow::Result<_> {
            use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
            let selected = launch_manifest(&RawManifest::from_planner_manifest(manifest)?, LaunchPrograms {
                family: "glm5_flash", record: cfg.kv_cache,
                precision: report.attention_precision.as_ref().map(|precision| precision.mode).unwrap_or_default() })?;
            Ok(selected.for_card(sms)?.with_attention_plan(attention_plan,
                |name| glmf::recipe_program(name, decode_rows > 64, ranks == 2))?)
        }).transpose()?;
        let manifest = card_manifest.as_ref().map(|card| card.manifest());
        // Context and step admission use the same boot-time numerical recipe as serving.
        let context_programs = if ranks == 2 && !matches!(report.requested_attention,
            Some(placement::AttentionPlacement::Heads | placement::AttentionPlacement::Layers)) {
            manifest.map(|m| glmf::manifest_context_for_cards_rows(
                m, cfg.heads, &[sms as usize], attention_plan, decode_rows)).transpose()?.flatten()
        } else { None };
        let requested_attention = if options.glmf_pool_marks && options.prefix_entries("glm5_flash") > 0
            && report.requested_attention.is_none() && ranks == 2 { Some(placement::AttentionPlacement::Heads) }
            else { report.requested_attention };
        let attention = glmf::resolve_attention(requested_attention, ranks, context_programs)?;
        if report.requested_attention.is_none() && ranks == 2 && context_programs.is_none() {
            notes.push(format!("auto attention fallback: layers; missing context programs: {}",
                glmf::context_program_list_rows(decode_rows)));
        }
        let lanes = glmf::admitted_prefill_waves(attention.mode, lanes)?;
        report.attention_placement = attention.mode;
        let index = match attention.mode {
            placement::AttentionPlacement::Context => cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact,
            placement::AttentionPlacement::Heads if ranks == 2 => cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys,
            _ => options.glmf_index,
        };
        if decode_rows > 64 {
            if let Some(m) = manifest {
                let lookup = crate::serving_capacity::glmf_manifest_scratch(m);
                if lookup("glmf_mhc_post_pre_m128").is_none() {
                    anyhow::bail!("wide decode needs CUTEAFD_GLMF_WIDE_DECODE_ROWS=128");
                }
                if ranks == 2 && ["glmf2_mla_producer_m128", "glmf2_o_m128", "glmf2_sparse_mla_decode_m128"]
                    .iter().any(|name| lookup(name).is_none()) {
                    anyhow::bail!("2-GPU GLM Flash wide decode needs glmf2_*_m128 exports (CUTEAFD_GLMF_WIDE_DECODE_ROWS=128)");
                }
            }
        }
        let core = if exlr8.is_some() { crate::families::glm5_flash::core::CoreInventory::default() }
            else { crate::families::glm5_flash::core::CoreInventory::for_decode(&cfg, checkpoint, options.fitq_decode.opt_in().core)? };
        let native = exlr8.is_some() || !core.projections.is_empty() || !core.native.is_empty();
        let native_mask = if exlr8.is_some() { crate::serving_capacity::GlmfCoreScratch { kda: true, mla: true, ffn: true } }
            else { core.scratch_mask(&cfg, cfg.layers) };
        let native_kda = native_mask.kda;
        let whole_mla = |first: usize| {
            let mut next = first;
            cfg.attention.iter().enumerate().filter_map(|(layer, kind)| {
                if attention.mode != placement::AttentionPlacement::Layers
                    || *kind != crate::families::glm5_flash::GlmNextAttention::Mla { return None; }
                let owner = next; next ^= 1; Some((layer, owner))
            }).collect::<std::collections::BTreeMap<_, _>>()
        };
        let native_resident = |first| -> anyhow::Result<_> {
            let facts = exlr8.context("native EXLR8 facts")?.0;
            resident::native_resident(&facts.selection, cfg.layers, &facts.plans(&whole_mla(first))?, &facts.shared_bytes)
        };
        let mut representation = options.glmf_representation;
        if native_kda {
            representation.kda_fp8 = false;
            representation.output_shard = false;
        }
        representation.head = representation.head.resolve(exlr8.is_some() || core.get_weight("lm_head").is_some() || core.native.contains_key("lm_head"), ranks);
        let state = options.kda_state;
        anyhow::ensure!(!native_mask.kda || state == cuteafd_loader_placement::family_options::KdaStateStorage::F32,
            "native Flash requires F32 KDA state programs");
        anyhow::ensure!(state == cuteafd_loader_placement::family_options::KdaStateStorage::F32 || ranks == 1,
            "BF16 KDA state needs one GPU; head-split BF16 state is not yet qualified");
        notes.push(format!("KDA projections: {}, state: {state:?}; shared target/draft head: {}",
            if exlr8.is_some() { "native EXLR8" } else if native_mask.kda { "selected trellis core" } else if representation.kda_fp8 { "FP8" } else { "BF16" },
            if exlr8.is_some() { "native EXLR8" } else if core.get_weight("lm_head").is_some() { "selected trellis core" } else { representation.head.name() }));
        let mut resident = if fitq.is_some() { Vec::new() } else if exlr8.is_some() { native_resident(attention.first_owner as usize)? }
            else { resident::resident_weights_placed(checkpoint, &cfg, cfg.layers, ranks, representation,
                attention.mode, attention.first_owner as usize).map_err(anyhow::Error::msg)? };
        let host_embedding = options.host_embedding || (options.rtx_bytes[0] <= 32 * GIB && !options.force_gpu_embedding);
        if host_embedding {
            anyhow::ensure!(fitq.is_none(), "GLM Flash FITQ requires a GPU embedding");
            resident::require_host_embedding(checkpoint)?;
            resident[0].embedding = 0;
            notes.push("embedding placement: host (single pinned mapped copy)".into());
        }
        let max_rows = crate::serving_capacity::glmf_expert_rows(rows, decode_rows);
        core.check_decode_body(options.fitq_decode.opt_in().core)?;
        let (catalog, onboard, available, experts) = if fitq.is_some() {
            (None, options.resolve_onboard(routed).unwrap_or_else(glmf::default_onboard), Some(0), Vec::new())
        } else {
            let catalog = input.expert_catalog()?;
            options.fitq_decode.check_checkpoint(
                &checkpoint.snapshot,
                "glm5_flash",
                catalog.exl3().map(|exl3| exl3.codebook()),
            )?;
            if options.fitq_decode.int8() {
                anyhow::ensure!(
                    exlr8.is_none(),
                    "EXLR8 GLM Flash does not support {}={}",
                    cuteafd_loader_placement::plan::fitq_decode::KEY,
                    options.fitq_decode
                );
                crate::families::glm5_flash::core_admission::check_decode(options.fitq_decode, usize::try_from(decode_rows_req)?)?;
                // The installed programs answer for a slot package's codes ([`glmf::expert_workspace_for_decode`]).
                if let Some(exl3) = catalog.exl3().filter(|exl3| exl3.fitq2_abi.is_paired()) {
                    options.fitq_decode.opt_in().check_tiers(exl3.decoder_tiers())?;
                }
            }
            let shape = catalog.routed_experts();
            let onboard = options.resolve_onboard(shape.routed_layers())
                .unwrap_or_else(glmf::default_onboard);
            let tp = if ranks == 2 { 2 } else { 1 };
            let scratch = if let Some((_, metadata)) = exlr8 {
                crate::families::glm5_flash::exlr8_native::flash_routed_workspace(metadata, &cfg,
                    manifest.context("native Flash requires PROGRAMS.json")?, ranks, max_rows)
            } else { glmf::expert_workspace_for_decode(&catalog, options.workspace_manifest.as_deref(), max_rows, tp, options.fitq_prefill, options.fitq_decode.opt_in()) };
            let needed = spark_ranks == 0 || (onboard != Onboard::Auto && onboard.layers(shape.layers - shape.first_layer) != Some(0));
            // An RTX package that only lacks int8 programs this launch runs is refused, as the engine refuses it, also
            // when it has some of them under `auto`. Falling through would move every routed layer to the Sparks.
            let exact = cuteafd_loader_placement::plan::fitq_prefill::Request::Exact;
            let needed = needed || ((options.fitq_prefill.routed() != exact || options.fitq_decode.int8()) && scratch.is_err() && exlr8.is_none()
                && glmf::expert_workspace(&catalog, options.workspace_manifest.as_deref(), max_rows, tp).is_ok());
            let available = match scratch { Ok(bytes) => Some(bytes), Err(error) if needed => return Err(error), Err(error) => {
                notes.push(format!("RTX expert onboarding unavailable: {error}")); None } };
            let experts = if let Some((_, metadata)) = exlr8 {
                cuteafd_loader_plan::plan::exlr8_native_plan::routed_expert_costs(metadata, &(shape.first_layer..cfg.layers).collect::<Vec<_>>())?
            } else { glmf::expert_costs(&catalog, ranks == 2 && available.is_some())? };
            (Some(catalog), onboard, available, experts)
        };
        let mark_budget_bytes = crate::serving_capacity::glm_flash_budget_mark_bytes(&cfg, cfg.layers, index, state.bytes())?;
        let marks = options.prefix_slots.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
            options.glmf_mark_lanes.unwrap_or(sequences), options.prefix_entries("glm5_flash"),
            mark_budget_bytes, options.mimo_prefix_mark_bytes, options.host_cache_bytes != Some(0)));
        let shared_replay = options.glmf_shared_replay
            || (options.glmf_auto_replay && cuteafd_core::launch_settings::glmf_replay_records(None, None, ranks, options.pool_tokens.filter(|&n| n > 0).is_none(), expert_world > 0).value == "shared");
        let shared = if shared_replay { crate::serving_capacity::glm_flash_kda_replay_bytes_rows(&cfg, cfg.layers, ranks, decode_rows)? } else { 0 };
        let local_shared = if options.glmf_shared_replay { shared } else { 0 };
        let step_workspace = |placement: &ExpertPlacement, lanes, shared| manifest.and_then(|m|
            glmf_step_workspace(m, checkpoint, placement, lanes, rows, context, decode_rows, shared,
                index == cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact,
                ranks == 2, representation, options.glmf_prefill_expanded && !native_kda,
                available.is_some() && (ranks == 2 || (exlr8.is_none() && catalog.is_some_and(|c| c.fp8().is_some()))),
                options.glmf_kda_fp32_partials && !native_kda, state, Some(native_mask)));
        let mut workspace = step_workspace(&expert_placement, lanes, shared);
        let mut local_workspace = step_workspace(&ExpertPlacement::Local, lanes, local_shared);
        if (workspace.is_none() || local_workspace.is_none()) && manifest.is_some() {
            anyhow::bail!("GLM Flash program manifest lacks the requested step scratch geometry");
        }
        if workspace.is_none() {
            notes.push("GLM Flash workspace estimate needs --workspace-manifest for qualification".into());
            let estimate = |lanes: u64| (0..ranks).map(|rank| glmf::GlmfBufferDemand::new(
                glmf::GlmfComponent::Always, rank as u8, Category::Workspace, "steps",
                (if ranks == 1 { gib(268) } else { gib(472) }) * (lanes * rows).max(8192) / 8192,
                Basis::Calibrated)).collect();
            workspace = Some(estimate(lanes));
            local_workspace = Some(estimate(lanes));
        }
        let mut workspace = workspace.unwrap();
        let mut local_workspace = local_workspace.unwrap();
        if checkpoint.tensors.iter().any(|t| t.meta.name.ends_with("mlp.gate_proj.weight") && t.meta.dtype == cuteafd_core::DType::U8) {
            let selected = match options.glmf_dense_manifest.as_ref() {
                Some(path) => placement::inventory::fp8moe_manifest(path)?
                    .map(|manifest| placement::inventory::fp8moe_scratch_bytes(&manifest, "tp1", max_rows))
                    .transpose()?.flatten(),
                None => None,
            };
            let dense = match selected {
                Some(bytes) => Some(bytes),
                None => placement::inventory::dense_package_scratch(
                    &placement::inventory::image_lib(options.workspace_manifest.as_deref()), "glmfdense", max_rows)?,
            }.ok_or_else(|| anyhow::anyhow!("dense NVFP4 package scratch manifest missing"))?;
            for profile in [&mut workspace, &mut local_workspace] {
                profile.push(glmf::GlmfBufferDemand::new(glmf::GlmfComponent::Always, 0,
                    Category::Workspace, "steps", dense + 8 * max_rows, Basis::Formula));
            }
        }
        let draft_sms: Vec<_> = options.rtx_bytes[..ranks].iter().map(|&total|
            options.physical_sms.unwrap_or(placement::ArchContext::coordinator(total, None).sms) as u64).collect();
        // Explicit fixture totals remain opaque: do not add inferred scratch on top.
        let mut draft_rows = None;
        let mut draft_tp2 = Vec::new();
        let (draft, drafter_weights, drafter_scratch, drafter_requests, drafter_bridge) =
            if options.glmf_drafter_disabled { (0, placement::ResidentWeights::default(), vec![0; ranks], None, None) }
            else if options.drafter_bytes > 0 && options.glmf_drafter_snapshot.is_none() {
                (options.drafter_bytes, placement::ResidentWeights(options.drafter_bytes), vec![0; ranks], None, None)
            } else {
            let (config, capacity, _) = draft_config.as_ref().context("resolved Flash drafter config")?;
            let (slots, batch) = (capacity.context_slots, capacity.max_batch_sequences);
            draft_rows = Some(capacity.block_rows);
            if options.tp2_dflash {
                let (_, _, path) = draft_config.as_ref().context("TP2 drafter snapshot")?;
                draft_tp2 = glmf::drafter_tp2_inventory(path, *capacity, &draft_sms,
                    options.glmf_draft_representation,
                    options.glmf_draft_fp8_mode, options.draft_kv_cache).with_context(|| format!("drafter {}", path.display()))?;
                (0, placement::ResidentWeights::default(), vec![0; ranks], None, None)
            } else {
            let (bytes, scratch) = glmf::drafter_inventory(config, slots, batch,
                &draft_sms, options.glmf_draft_representation, options.glmf_draft_fp8_mode, options.draft_kv_cache)?;
            let requests = cuteafd_loader_plan::draft_physical::draft_device_requests(config,
                slots, batch, &draft_sms, options.glmf_draft_representation,
                options.glmf_draft_fp8_mode, options.draft_kv_cache)?;
            // GPU1-whole remains unqualified.
            let bridge = None;
            anyhow::ensure!(options.drafter_bytes == 0 || options.drafter_bytes == bytes.resident_weights.0,
                "drafter weight override {} differs from checkpoint-resident weights {}",
                options.drafter_bytes, bytes.resident_weights.0);
            (bytes.memory.resident, bytes.resident_weights, scratch, requests, bridge)
            }
        };
        let core_charge = if native && exlr8.is_none() {
            let owners = (attention.mode == placement::AttentionPlacement::Layers).then(|| {
                let mut next = attention.first_owner as u8;
                cfg.attention.iter().map(|kind| {
                    let owner = next;
                    if *kind == crate::families::glm5_flash::GlmNextAttention::Mla { next ^= 1; }
                    owner
                }).collect::<Vec<_>>()
            });
            Some(crate::families::glm5_flash::core_admission::CoreCharges::from_package(&cfg, &core,
                cfg.layers, ranks, owners.as_deref(), rows as usize, lanes as usize,
                decode_rows as usize, draft_rows, ranks == 2 && representation.output_shard, cuteafd_loader_placement::plan::fitq_prefill::CorePrecision {
                fitq_decode: options.fitq_decode.opt_in().core, ..options.fitq_prefill.core_prefill()
            },
                &(0..ranks).map(|rank| options.coordinator_sms(rank) as usize).collect::<Vec<_>>(),
                manifest.ok_or_else(|| anyhow::anyhow!("Flash K6 requires PROGRAMS.json with native exports"))?)?)
        } else { None };
        if let Some(charge) = &core_charge {
            let demands = charge.workspace(cfg.hidden, "selected native core")?;
            workspace.extend_from_slice(&demands);
            local_workspace.extend(demands);
            notes.push("selected native core; exact staged projection owners and scratch".into());
        }
        let native_charge = exlr8.map(|(facts, _)| crate::families::glm5_flash::exlr8_native::FlashCharges::from_manifest(
            facts, &cfg, &whole_mla(attention.first_owner as usize), rows as usize, lanes as usize,
            decode_rows as usize, index, manifest.context("native Flash requires PROGRAMS.json")?)).transpose()?;
        if let Some(charge) = &native_charge {
            for profile in [&mut workspace, &mut local_workspace] {
                for (rank, bytes) in charge.bytes()?.into_iter().enumerate() {
                    profile.push(glmf::GlmfBufferDemand::new(glmf::GlmfComponent::Always, rank as u8,
                        Category::Workspace, "native EXLR8 core/shared expert", bytes, Basis::Exact));
                }
            }
            notes.push("native EXLR8 body/head; shared format-owned residency and scratch".into());
        }
        let local_tp2_exl3 = ranks == 2 && spark_ranks == 0 && catalog.is_some_and(|c| c.exl3().is_some());
        let mut baselines = Vec::new();
        let mut pending_code = Vec::new();
        for rank in 0..ranks {
            let total = options.rtx_bytes[rank];
            if fitq.is_some() {
                let (context_bytes, loaded_bytes) = fitq2::runtime_baseline(ranks)[rank];
                pending_code.push(0);
                baselines.push((total, Baseline::Planned { context_bytes, loaded_bytes }));
                continue;
            }
            let package = if exlr8.is_some() { "glmf:exlr8" } else if local_tp2_exl3 { "exl3-tp2-local" } else if catalog.is_some_and(|c| c.exl3().is_some()) { "exl3" } else { "fp8" };
            let runtime = if let (Some(charge), Some(manifest)) = (&native_charge, manifest) {
                let mut set = placement::ProgramSet::from_manifest(manifest, &["glmf", "glmf2", "exlr8_glmf"]);
                set.names.extend(charge.programs.iter().cloned()); set.names.sort(); set.names.dedup();
                let arch = placement::ArchContext::coordinator(total, None);
                let allowance = placement::inventory::loaded_code_allowance("glmf", package,
                    ranks == 2, rank as u8, &arch, Some(&set));
                Item::new(Category::Runtime, "context+modules", "", arch.context_bytes + allowance.bytes, allowance.basis)
            } else if let (Some(charge), Some(manifest)) = (&core_charge, manifest) {
                let mut set = placement::ProgramSet::from_manifest(manifest, &["glmf", "glmf2"]);
                set.names.extend(charge.programs.iter().cloned()); set.names.sort(); set.names.dedup();
                let arch = placement::ArchContext::coordinator(total, None);
                let allowance = placement::inventory::loaded_code_allowance("glmf-k6", package,
                    ranks == 2, rank as u8, &arch, Some(&set));
                Item::new(Category::Runtime, "context+modules", "", arch.context_bytes + allowance.bytes, allowance.basis)
            } else { runtime_item(manifest, &program_families("glmf", ranks == 2), package, ranks == 2, rank, total) };
            let context = placement::ArchContext::coordinator(total, None).context_bytes;
            pending_code.push(runtime.bytes.saturating_sub(context));
            notes.push(format!("RTX{rank} selected-program code residency estimated (#1463); BLAS and mapped backings charged separately"));
            baselines.push((total, Baseline::Planned { context_bytes: context, loaded_bytes: 0 }));
        }
        let speculation = draft > 0 || !draft_tp2.is_empty();
        let mut inputs = glmf::GlmfInputs { decode_graphs: options.decode_graphs, target_pool_tokens: options.target_pool_tokens,
        resident_weight_limit: Some(cuteafd_loader_placement::placement::ResidentWeights(options.weight_budget_bytes)), spark_reply_format: options.resolved_spark_reply_format(false), context: cuteafd_loader_placement::placement::planner::Context::resolve(context, (options.context_tokens > 0).then_some(options.context_tokens)), attention, cfg: &cfg, layers: cfg.layers, local_tp2_exl3: local_tp2_exl3 && exlr8.is_none() && core.projections.is_empty(), gpus: baselines, pending_code,
            headroom_bytes: cuteafd_loader_placement::placement::reserve::gpu("glm5_flash"), spark_ranks, prefill_lanes: lanes, prefill_rows: rows,
            decode_rows, partial_bytes: crate::serving_capacity::glmf_graphs::peer_value_bytes(options.glmf_kda_fp32_partials && !native_kda,
                core_charge.as_ref().is_some_and(|core| core.split_input())), max_context: context, sequences, speculation, state_slots: options.resolved_state_slots("glm5_flash"),
            mark_slots: marks, pool_marks: options.glmf_pool_marks && options.prefix_entries("glm5_flash") > 0,
            index, kda_state_bytes: state.bytes(), shared_replay, representation,
            blas_head: if exlr8.is_some() || core.get_weight("lm_head").is_some()
                || representation.head != resident::GlmfHeadFormat::Bf16 {
                placement::planner::serving::BlasHead::Native
            } else { options.bf16_target_head },
            resident, workspace, local_workspace, experts,
            expert_workspace: if ranks == 1 { available.unwrap_or(0) } else { 0 },
            tp2_workspace: if ranks == 2 { [available.unwrap_or(0); 2] } else { [0; 2] },
            drafter_bytes: draft, drafter_weights, drafter_scratch, drafter_requests, drafter_bridge, requested_pool: options.pool_tokens.filter(|&n| n > 0), onboard,

             };
        let host = cuteafd_loader_plan::plan::layout::recipe_host_memory(options)?;
        let geometry = if fitq.is_some() { glmf::admission::host_geometry_before_weights(&inputs)? }
            else { glmf::admission::host_geometry(&inputs)? };
        let quota = if options.prefix_entries("glm5_flash") == 0 || options.host_cache_bytes == Some(0) { 0 }
            else { geometry.resolve(options.host_cache_bytes, context, sequences, host.0, geometry.chunk_bytes())
                .context("invalid Flash host prefix geometry")? };
        if options.prefix_slots.is_none() {
            inputs.mark_slots = cuteafd_core::prefix::mark_slots_with_host(
                options.glmf_mark_lanes.unwrap_or(sequences), options.prefix_entries("glm5_flash"),
                mark_budget_bytes, options.mimo_prefix_mark_bytes, quota > 0);
        }
        let mut process = glmf::admission::ProcessOwners::new(host, cuteafd_loader_placement::placement::reserve::host(host.0, cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR));
        if fitq.is_none() && ranks == 2 && attention.mode == placement::AttentionPlacement::Layers && exlr8.is_none() && core.projections.is_empty() {
            let mut alternate = resident::resident_weights_placed(checkpoint, &cfg, cfg.layers, ranks,
                representation, attention.mode, (attention.first_owner ^ 1) as usize).map_err(anyhow::Error::msg)?;
            if host_embedding { for rank in &mut alternate { rank.embedding = 0; } }
            process.alternate_resident = Some(alternate);
        }
        if let Some((view, _)) = fitq {
            anyhow::ensure!(core_charge.is_some(), "FITQ requires native core workspace");
            inputs.representation.head = resident::GlmfHeadFormat::Auto;
            inputs.blas_head = if fitq2::bf16_head(view) { options.bf16_target_head }
                else { placement::planner::serving::BlasHead::Native };
        } else {
            process.target(checkpoint, &inputs, exlr8)?;
        }
        if let Some((_, metadata)) = exlr8 {
            if spark_ranks > 0 {
                let executions = cuteafd_loader_plan::plan::layout::planned_spark_executions("glm5_flash", SparkBackend::Exlr8,
                    Some(options.decode_rows), options)?;
                let geometry = catalog.context("EXLR8 catalog")?.routed_experts().geometry()?;
                process.spark_candidates = cuteafd_loader_plan::plan::exlr8_native_plan::spark_candidate_bytes(metadata,
                    manifest.context("EXLR8 Spark owners require PROGRAMS.json")?, geometry, &executions,
                    spark_ranks, &(0..cfg.layers).filter(|&layer| !cfg.dense[layer]).collect::<Vec<_>>(),
                    options.exlr8_prefill_activations)?;
            }
        }
        let embedding = if host_embedding { resident::embedding_bytes(checkpoint, &cfg)? } else { 0 };
        use cuteafd_loader_plan::{plan::encoder, plan::encoder::EncoderGpuBudget, plan::encoder::EncoderHardware, plan::encoder::EncoderKind, plan::encoder::EncoderPlacement, plan::encoder::EncoderRequest, plan::encoder::EncoderSparkBudget};
        let towers = glm_flash_towers(report, checkpoint);
        let (weights, scratch) = match towers.vision {
            Ok(bytes) => bytes,
            Err(_) if report.vision == cuteafd_loader_plan::plan::MediaMode::Off => (0, 0),
            Err(reason) => anyhow::bail!("Flash vision tower unavailable: {reason}"),
        };
        let hardware = EncoderHardware { v41: false,
            gpus: options.rtx_bytes[..ranks].iter().map(|&total| EncoderGpuBudget {
                free_bytes: total.saturating_sub(cuteafd_loader_placement::placement::reserve::gpu("glm5_flash")), kv_target_bytes: 0 }).collect(),
            // The server keeps the tower of a FITQ package on the cards.
            sparks: (0..if fitq.is_some() { 0 } else { physical_sparks }).map(|rank| {
                let physical = options.spark_capacity(rank);
                let free_bytes = cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap
                    .filter(|&cap| cap > 0 && cap <= physical).unwrap_or(physical);
                EncoderSparkBudget { rank, host: format!("spark{rank}"),
                    idle: false, expert_bytes: 0, free_bytes }
            }).collect() };
        process.encoders = encoder::candidates(&EncoderRequest { mode: report.vision, weights, scratch,
            copies: options.vision_replicas }, &hardware);
        process.physical_sparks = process.encoders.iter().flat_map(|encoder| encoder.spark_ranks())
            .max().map_or(spark_ranks, |rank| spark_ranks.max(rank + 1));
        process.spark_rank_caps = options.spark_capacities(process.physical_sparks);
        if report.vision == cuteafd_loader_plan::plan::MediaMode::Auto && weights > 0 {
            process.encoders.push(EncoderPlacement { kind: EncoderKind::Off, weights: 0, scratch: 0,
                replicas: vec![], reason: "auto vision disabled to preserve the GLM Flash KV pool floor".into(), shortfall: 0 });
        }
        anyhow::ensure!(!process.encoders.is_empty(), "requested Flash encoder has no executable owner");
        process.media_cache_bytes = options.media_cache_bytes.unwrap_or((8 << 30).min(host.0 / 20));
        process.serving(&inputs, quota, geometry.chunk_bytes().min(quota), embedding, 0)?;
        if fitq.is_none() { process.spark_link(&inputs, checkpoint.spark_input_is_bf16())?; }
        process.push_required = match cuteafd_loader_placement::push_load::namespace(&checkpoint.snapshot) {
            Ok(_) => true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
                && error.raw_os_error().is_none() && checkpoint.snapshot.exists() => false,
            Err(error) => return Err(error.into()),
        };
        if let Some((_, metadata)) = exlr8.filter(|_| process.push_required) {
            process.retained_expert_metadata = glmf::admission::retained_expert_metadata(&cfg, ranks, metadata)?;
        }
        // The serving drafter loads FP8-packed (its default) as its own push group.
        process.draft_tp2 = draft_tp2;
        if let Some((_, _, path)) = draft_config.as_ref() {
            process.draft(path, options.glmf_draft_representation, ranks, options.tp2_dflash)?;
        } else if draft > 0 {
            // An explicit offline byte override describes one opaque backing.
            process.draft_arenas = (0..ranks).map(|rank| cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("glm5_flash/draft/{rank}"), [("explicit.weights".into(), usize::try_from(draft)?)]))
                .collect::<anyhow::Result<_>>()?;
        }
        process.draft_push = draft_config.as_ref().filter(|_| draft > 0 || !process.draft_tp2.is_empty()).map(|(_, _, path)|
            glmf::admission::DraftPush::for_snapshot(path,
                options.glmf_draft_representation))
            .transpose()?.flatten().map(|push| push.for_tp(if options.tp2_dflash { 2 } else { 1 })).transpose()?;
        if fitq.is_none() && exlr8.is_none() && !process.push_required {
            process.mount_load = Some(glmf::admission::mount_load(checkpoint, ranks)?);
        }
        if let Some((facts, metadata)) = exlr8 {
            use cuteafd_loader_placement::{plan::exlr8::dense::DensePlan, plan::exlr8::dense::DenseRole, plan::exlr8::residency::ExpertSet};
            let owners = whole_mla(attention.first_owner as usize);
            let records = facts.records.iter().filter(|r| matches!(facts.selection.role(&r.tensor, cfg.layers),
                Ok(DenseRole::Vocabulary(_)))).cloned().collect::<Vec<_>>();
            let vocabulary = DensePlan::for_rank(&records, ranks, 0)?;
            let records = facts.selection.backbone(&facts.records, cfg.layers)?;
            let body = (0..ranks).map(|rank| DensePlan::for_rank_owned(&records, ranks, rank, &owners))
                .collect::<Result<Vec<_>, _>>()?;
            let shared = (0..ranks).map(|rank| (0..cfg.layers).filter(|&layer| !cfg.dense[layer])
                .map(|layer| metadata.plan(layer, ranks, rank, ExpertSet::Shared))
                .collect::<Result<Vec<_>, _>>()).collect::<Result<Vec<_>, _>>()?;
            process.native_load = Some(glmf::admission::NativeLoad::from_plans(&body, &vocabulary, &shared)?);
        }
        let selected = if let Some((view, _)) = fitq {
            fitq2::admit(view, inputs, sms as usize, options, process)?
        } else {
            glmf::admission::prepare(&inputs, sms as usize, available.is_some(), process)?.admit()?
        };
        report.encoder = selected.encoder.clone();
        if report.encoder.as_ref().is_some_and(|encoder| encoder.kind == EncoderKind::Off) {
            if let Some(component) = report.components.iter_mut().find(|component|
                component.component == Component::Vision && component.status != Status::Unused) {
                report.disabled_media_bytes += component.bytes;
                component.bytes = 0;
                component.status = Status::Disabled;
            }
        }
        if report.audio != cuteafd_loader_plan::plan::MediaMode::Off {
            let reason = towers.audio.err().unwrap_or_else(|| "Flash audio encoder unavailable".into());
            report.placement_supported = false;
            report.hints.push(cuteafd_loader_plan::plan::Hint { what: format!("audio tower unavailable: {reason}"),
                how: "Use --audio off or add the bundled tensors/exporter".into() });
            report.audio_encoder = Some(EncoderPlacement { kind: EncoderKind::Off, weights: 0,
                scratch: 0, replicas: vec![], shortfall: 0, reason });
        }
        report.phase_ledger = Some(cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&selected.solved));
        if fitq.is_some() {
            // The solver charged every owner on these Sparks.
            for rank in 0..selected.working.spark_ranks {
                let capacity = options.spark_capacity(rank);
                let items = selected.solved.items(placement::planner::Location {
                    device: placement::planner::Device::Spark(rank as u8), domain: placement::planner::Domain::Managed })?;
                fitq_sparks.push(DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: capacity,
                    worker_budget_bytes: capacity, kv_tokens: 0, items });
            }
        }
        report.host_budget_bytes = quota;
        notes.push(format!("exact-row graph reserve by GPU: {:?} bytes (lazy capture)",
            selected.graphs.charges()));
        let (placed, working) = (selected.placement, selected.working);
        let replicas = glmf::replicated_mla_bytes(&cfg, index, &placed)?;
        if replicas > 0 {
            waste.push(Waste { device: "rtx1".into(), what: "KV records replicated on both GPUs (MLA latent and index)".into(), bytes: replicas });
        }
        notes.push(format!("selected Spark ranks {}, prefill lanes {}, layers {:?}",
            working.spark_ranks, working.prefill_lanes, working.spark_layers));
        // The engine refuses these at startup; the plan must not report them as placeable.
        let codebook = if fitq.is_some() { Some(cuteafd_loader_io::Exl3Codebook::FitqF32) }
            else { catalog.and_then(|c| c.exl3()).map(|exl3| exl3.codebook()) };
        cuteafd_loader_placement::plan::fitq_prefill::check_spark_replies(options.fitq_prefill, codebook,
            !working.spark_layers.is_empty(), options.resolved_spark_reply_format(false))?;
        crate::families::glm5_flash::core_admission::check_decode(options.fitq_decode, usize::try_from(decode_rows_req)?)?;
        // The Sparks decode native FITQ 2.0 packages alone in INT8.
        if fitq.is_none() { options.fitq_decode.opt_in().check_spark_layers(!working.spark_layers.is_empty())?; }
        Ok((placed, working))
    })();
    let mut selected = None;
    match admitted {
        Ok((placed, working)) => {
            report.replay_records = Some(if options.glmf_shared_replay
                || (options.glmf_auto_replay && cuteafd_core::launch_settings::glmf_replay_records(None, None, ranks, options.pool_tokens.filter(|&n| n > 0).is_none(), working.spark_ranks > 0).value == "shared") {
                "shared"
            } else {
                "own"
            });
            if let Some(manifest) = checkpoint.view.as_ref().and_then(|view| view.fitq2()) {
                report.native_serving_admitted = true;
                let warning = fitq2::serving_warning(
                    manifest, ranks, working.spark_ranks, options.decode_rows, options.fitq_prefill, options.fitq_decode.opt_in(),
                );
                notes.push(warning.format());
                report.unqualified_work_warnings.push(warning);
            }
            report.solver_placement = Some(placed.clone());
            pool = placed.pool_tokens;
            selected = Some(working);
            for (device, items) in devices.iter_mut().zip(&placed.items) {
                device.items = items.clone(); device.kv_tokens = pool;
            }
            notes.push(format!("placement: {}", placed.summary()));
        }
        Err(error) => {
            let reason = format!("GLM Flash pool-first placement: {error:#}");
            // Discovery failures still report the bundled tower, but cannot
            // claim an encoder allocation without a successful joint recipe.
            if report.encoder.is_none() {
                use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
                let towers = glm_flash_towers(report, checkpoint);
                let (weights, scratch, encoder_reason) = match towers.vision {
                    Ok((weights, scratch)) if report.vision != cuteafd_loader_plan::plan::MediaMode::Off =>
                        (weights, scratch, format!("encoder not admitted: {reason}")),
                    Err(why) if report.vision != cuteafd_loader_plan::plan::MediaMode::Off => (0, 0, why),
                    _ => (0, 0, "disabled".into()),
                };
                report.encoder = Some(EncoderPlacement { kind: EncoderKind::Off, weights, scratch,
                    replicas: vec![], reason: encoder_reason, shortfall: 0 });
                if report.audio != cuteafd_loader_plan::plan::MediaMode::Off {
                    report.audio_encoder = Some(EncoderPlacement { kind: EncoderKind::Off, weights: 0,
                        scratch: 0, replicas: vec![], reason: towers.audio.err()
                            .unwrap_or_else(|| format!("encoder not admitted: {reason}")), shortfall: 0 });
                }
            }
            // `context` is the two-GPU default, so an absent program manifest fails the solve
            // before any pool or replay constraint applies: point at the programs to rebuild
            // rather than at the pool (issue #202).
            let how: String = if matches!(error.downcast_ref::<placement::PlacementError>(),
                Some(placement::PlacementError::MissingContextPrograms { .. })) {
                "Rebuild the GLM Flash coordinator programs with the context-split kernels \
                    (CUTEAFD_CONTEXT_SPLIT_AOT), or request `heads` explicitly.".into()
            } else {
                "Change the reported pool, replay-records or placement constraint.".into()
            };
            report.refuse_placement(reason.clone(), how);
            notes.push(reason);
        }
    }
    if let Some(widest) = fitq_sparks.iter().map(|spark: &DeviceLayout|
        spark.items.iter().filter(|item| item.category == Category::Experts).map(|item| item.bytes).sum::<u64>()).max() {
        let total = report.fitq2.as_ref().map_or(0, |inventory| inventory.routed_bytes);
        report.spark_rank_share = widest as f64 / total.max(1) as f64;
    }
    let native_fitq = !fitq_sparks.is_empty();
    devices.append(&mut fitq_sparks);
    if let Some(working) = selected.filter(|working| working.spark_ranks > 0 && exlr8.is_none() && !native_fitq) {
        let total = report.components.iter().filter(|c| c.component == Component::RoutedExpert).map(|c| c.bytes).sum::<u64>();
        let routed = model.spec().moe_layers().max(1);
        let remaining = total.saturating_sub(total / routed as u64 * working.rtx_layers.len() as u64);
        for rank in 0..working.spark_ranks {
            let physical = options.spark_capacity(rank);
            let effective = cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap
                .filter(|&cap| cap > 0 && cap <= physical).unwrap_or(physical);
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32, capacity_bytes: effective, worker_budget_bytes: effective,
                kv_tokens: 0, items: vec![Item::new(Category::Experts, "routed_expert", "", (remaining as f64 * report.spark_rank_share) as u64, Basis::Exact)] };
            let io = (|| -> anyhow::Result<()> {
                let moe = model.spec().moe.as_ref().context("Spark experts need routed geometry")?;
                let geometry = cuteafd_core::ExpertGeometry { hidden: model.spec().hidden as u32,
                    experts: moe.experts as u32, topk: moe.top_k as u32,
                    intermediate: moe.intermediate as u32, layers: model.spec().layers.len() as u32,
                    activation: cuteafd_core::ExpertActivation::SiluClamp10 };
                charge_worker_io(&mut device, &working, geometry, options, checkpoint.spark_input_is_bf16(),
                    configured_spark_rings()?)
            })();
            if let Err(error) = io {
                report.placement_supported = false;
                notes.push(format!("Spark rank {rank} I/O admission: {error}"));
            }
            let charged = input.expert_catalog().and_then(SparkBackend::for_catalog).and_then(|backend|
                cuteafd_loader_plan::plan::layout::planned_spark_executions("glm5_flash", backend,
                    Some(options.decode_rows), options))
                .and_then(|executions| spark_slots::charge_executions(&mut device, input, &working, "glm5_flash", &executions));
            if let Err(error) = charged {
                report.placement_supported = false;
                notes.push(format!("Spark rank {rank} execution owners: {error:#}"));
            }
            devices.push(device);
        }
    }
    if let Some(encoder) = &report.encoder {
        for rank in encoder.spark_ranks() {
            ensure_tower_spark(&mut devices, rank, options);
            if let Some(device) = devices.iter_mut().find(|device|
                device.kind == DeviceKind::Spark && device.index as usize == rank) {
                device.items.push(Item::new(Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "bundled encoder", encoder.weights, Basis::Exact));
                device.items.push(Item::new(Category::Workspace, "vision scratch", "bundled encoder", encoder.scratch, Basis::Formula));
            }
        }
        notes.push(format!("joint encoder {:?}: {} bytes admitted", encoder.kind, encoder.admitted_bytes()));
    }
    MemoryLayout { devices, pool_tokens: pool, waste, notes }
}

fn charge_worker_io(device: &mut DeviceLayout, working: &placement::SparkWorkingSet,
    geometry: cuteafd_core::ExpertGeometry, options: &LayoutOptions, bf16: bool,
    rings: cuteafd_core::SparkRings) -> anyhow::Result<()> {
    use crate::serving_capacity::{glmf_expert_rows, glmf_program_decode_rows};
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    let unit = u32::try_from(options.spark_capacity_rows).context("GLM Flash Spark prefill capacity")?;
    let decode = glmf_program_decode_rows(u64::from(options.decode_rows));
    let endpoint = SparkEndpoint {
        capacity: u32::try_from(glmf_expert_rows(u64::from(unit), decode)).context("GLM Flash Spark capacity")?,
        ingress: if bf16 { SparkIngress::Bf16 } else { SparkIngress::Fp8K32 },
        ring_depth: None, partial_reply_bytes: None,
    };
    // Only the legacy wave residual uses the prefill unit. The single link and
    // its shared planes must hold the wider of prefill and the decode program.
    charge_spark_links(device, working, geometry, unit, &[endpoint],
        rings, gib(56) * u64::from(unit) / 4096)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::coordinator_programs::{AttentionReductionPlan, select_core_view_plans, select_card_plans};
    use crate::{serving_capacity::GlmfCoreScratch, serving_capacity::GlmfScratchOptions, serving_capacity::GlmfStepShape, serving_capacity::glmf_core_step_scratch, serving_capacity::glmf_manifest_scratch, serving_capacity::glmf_step_workspaces, serving_capacity::glmf_table_pages};

    #[test]
    fn glmf_fp8_verified_slot_holds_intake_once() -> anyhow::Result<()> {
        use crate::plan::testing;
        use cuteafd_core::ExpertGeometry;
        let root = tempfile::tempdir()?;
        let cfg = testing::glm5_flash_config(4);
        testing::write_snapshot(root.path(), &cfg, &testing::glm5_flash_tensors(&cfg), None);
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(root.path(), crate::FAMILIES)?;
        let geometry = ExpertGeometry::GLM5_FLASH;
        let rings = configured_spark_rings()?;
        // fp8-glmf/tp2 SM121 package 1eb846837942, ABI 7. The worker
        // selects the first covering capacity and retains one scratch per owner.
        let scratch = |n: u64| [(1, 120_832), (16, 1_841_152), (80, 9_185_280),
            (128, 14_692_352), (256, 29_380_608), (1024, 159_454_208), (4096, 470_028_288)]
            .into_iter().find(|&(rows, _)| rows >= n).unwrap().1;
        let row = 4096 + 4096 / 32 + 8 * 8 + 4096 * 2;
        for (unit, decode_rows) in [(64, 64), (64, 65), (64, 96), (64, 128), (256, 128), (1024, 64), (4096, 128)] {
            let options = LayoutOptions { spark_capacity_rows: unit, decode_rows, prefill_waves: 1,
                prefill_unit_rows: Some(unit), ..Default::default() };
            let executions = planned_spark_executions("glm5_flash", SparkBackend::Fp8,
                Some(decode_rows), &options)?;
            let decode = if decode_rows > 64 { 128 } else { 64 };
            let working = placement::SparkWorkingSet { spark_layers: vec![3], spark_ranks: 2,
                prefill_lanes: 1, ..Default::default() };
            for rank in 0..2 {
                for bf16 in [false, true] {
                    let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank,
                        capacity_bytes: 0, worker_budget_bytes: 0, items: vec![], kv_tokens: 0 };
                    charge_worker_io(&mut device, &working, geometry, &options, bf16, rings)?;
                    let before = device.used_bytes();
                    let bytes = |device: &DeviceLayout, name| device.items.iter()
                        .filter(|i| i.group == name).map(|i| i.bytes).sum::<u64>();
                    let intake = bytes(&device, "expert intake");
                    let residual = bytes(&device, "expert waves");
                    assert_eq!(intake, unit.max(decode) * if bf16 { 4096 * 4 + 64 } else { row });
                    let worker = scratch(decode) + decode * row + (scratch(unit) + unit * row).saturating_sub(residual)
                        + (unit + decode) * 8 * 8;
                    device.capacity_bytes = before + worker - if bf16 { 0 } else { intake };
                    for _ in 0..2 {
                        spark_slots::charge_executions(&mut device, &input, &working, "glm5_flash", &executions)?;
                        assert_eq!(bytes(&device, "expert intake"), if bf16 { intake } else { 0 });
                        assert_eq!(device.free_bytes(), 0, "rank {rank} m{unit} decode {decode} bf16 {bf16}");
                    }
                    device.capacity_bytes -= 1;
                    assert_eq!(device.free_bytes(), -1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn glmf_worker_io_covers_the_decode_program() -> anyhow::Result<()> {
        use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
        let geometry = ExpertGeometry::GLM5_FLASH;
        let working = placement::SparkWorkingSet { spark_layers: vec![3], spark_ranks: 2,
            prefill_lanes: 1, ..Default::default() };
        let configured = configured_spark_rings()?;
        let overflow = LayoutOptions { spark_capacity_rows: u64::from(u32::MAX) + 1, ..Default::default() };
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 1,
            capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
        let error = charge_worker_io(&mut device, &working, geometry, &overflow, false, configured).unwrap_err();
        assert!(error.to_string().contains("GLM Flash Spark prefill capacity"));
        assert!(device.items.is_empty());
        for rings in [configured,
            cuteafd_core::SparkRings { depth: 2, slot_bytes: 1_048_577, ..configured },
            cuteafd_core::SparkRings { depth: 8, slot_bytes: 524_288, ..configured },
        ] {
            for (unit, decode_rows, capacity) in [(64, 64, 64), (64, 96, 128), (64, 128, 128), (256, 128, 256)] {
                let options = LayoutOptions { spark_capacity_rows: unit, decode_rows, ..Default::default() };
                for ingress in [SparkIngress::Bf16, SparkIngress::Fp8K32] {
                    let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 1,
                        capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
                    charge_worker_io(&mut device, &working, geometry, &options, ingress == SparkIngress::Bf16, rings)?;
                    let endpoint = SparkEndpoint { ring_depth: None, capacity, ingress, partial_reply_bytes: None };
                    let (send, recv) = endpoint.wire_bytes(geometry).unwrap();
                    let span = |bytes: usize| bytes.max(rings.slot_bytes).min(rings.max_frame_bytes)
                        .div_ceil(4096) * 4096 * rings.depth;
                    let expected = working.rank_endpoints_io(1, geometry, &[endpoint], rings)?;
                    for (name, bytes) in [("rdma rings", (span(send) + span(recv)) as u64),
                        ("endpoint response prefixes", 128 + 4 * u64::from(capacity)),
                        ("expert row indices", 4 * u64::from(capacity)), ("expert intake", expected.intake),
                        ("host expert exchange", expected.host_exchange)] {
                        let owners: Vec<_> = device.items.iter().filter(|i| i.group == name).map(|i| i.bytes).collect();
                        assert_eq!(owners, [bytes], "{name} {unit}/{decode_rows} {ingress:?}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_tp2_step_and_context_admission_match_selected_runtime_recipes() {
        let config = crate::plan::testing::glm5_flash_config(45);
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        crate::plan::testing::write_safetensors(&dir.path().join("model.safetensors"), &[]);
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(dir.path()).unwrap();
        let mut names = vec!["glmf_mhc_pre".to_string()];
        for (cap, mode) in [("m64", "decode"), ("m4096", "prefill")] {
            for stem in ["mhc_post_pre", "kda", "mla_producer", "o", "ffn_i2048", "ffn_i12288",
                "index_producer", "index_producer_c"] {
                names.push(format!("glmf_{stem}_{cap}"));
            }
            names.push(format!("glmf_sparse_mla_{mode}_{cap}"));
            names.push(format!("glmf_index_topk_{mode}_{cap}"));
        }
        names.extend(glmf::CONTEXT_PROGRAMS.iter().map(|name| name.to_string()));
        names.push("glmf2_kda_commit_c".into());
        let mut programs: Vec<_> = names.into_iter().map(|name| serde_json::json!({
            "name": name, "scratch_bytes_at_capacity": {"scratch": 256}})).collect();
        for begin in [0, 32] {
            for (split, cap, scratch) in [(1, 8, 4096), (9, 64, 65_536)] {
                programs.push(serde_json::json!({"name": format!("glmf_sparse_mla_partial_h{begin}_s{split}_m64"),
                    "params": {"row_caps": {"170": [cap], "188": [cap]}},
                    "scratch_bytes_at_capacity": {"scratch": scratch}}));
            }
        }
        let sparse = programs.iter_mut().find(|p| p["name"] == "glmf_sparse_mla_decode_m64").unwrap();
        sparse["geometry"] = serde_json::json!({"attention_plan_capacity_rows":64,
            "attention_plan_scratch":[{"rows_cap":8,"scratch":8192},{"rows_cap":64,"scratch":131072}]});
        sparse["scratch_bytes_at_capacity"]["scratch"] = 131072.into();
        let raw = serde_json::json!({"programs":programs});
        let native = GlmfCoreScratch { kda: true, mla: true, ffn: true };
        for sms in [170, 188] {
            for (drafts, expected_context) in [(Some(7), 4096), (None, 4096), (Some(15), 65_536)] {
                let plan = AttentionReductionPlan::new(64, drafts, None).unwrap();
                let mut selected = raw.clone();
                select_card_plans(&mut selected, sms).unwrap();
                select_core_view_plans(&mut selected, plan, |name| name.starts_with("glmf")).unwrap();
                let context = glmf::manifest_context_for_plan(&selected, cfg.heads, sms as usize, &plan).unwrap().unwrap();
                assert_eq!(context.partial_scratch, expected_context);
                let planned = glmf_step_workspace(&selected, &checkpoint, &ExpertPlacement::Local, 1,
                    4096, 1 << 20, 64, 0, true, true,
                    resident::GlmfRepresentation { kda_fp8: false, head: resident::GlmfHeadFormat::Bf16, output_shard: false }, false, true, false,
                    cuteafd_loader_placement::family_options::KdaStateStorage::F32, Some(native)).unwrap();
                // Runtime narrows individual specs, independently of the planner's manifest adapter.
                let lookup = |name: &str| {
                    let entry = raw["programs"].as_array()?.iter().find(|p| p["name"] == name)?;
                    let mut scratch = serde_json::from_value(entry["scratch_bytes_at_capacity"].clone()).unwrap();
                    cuteafd_core::coordinator_programs::select_core_view_scratch(&entry["geometry"], &mut scratch, plan).unwrap();
                    scratch.get("scratch").copied()
                };
                let options = GlmfScratchOptions { split: true, index_compact: true, ..Default::default() };
                let decode = glmf_core_step_scratch(lookup, &cfg, options, 64, true, native).unwrap();
                let prefill = glmf_core_step_scratch(lookup, &cfg, options, 4096, false, native).unwrap();
                let (table_pages, table_pool_pages) = glmf_table_pages(1 << 20);
                for rank in 0..2 {
                    let shape = GlmfStepShape { lead: rank == 0, split: true, local_experts: false,
                        tp2_experts: true, spark: false, partial_bytes: 2, output_shard: false,
                        table_pages, table_pool_pages };
                    let allocated = glmf_step_workspaces(&cfg, 1, 4096, 64, &shape, decode, prefill).device_bytes();
                    let charged = planned.iter().filter(|d| d.demand.gpu as usize == rank)
                        .map(|d| d.demand.bytes).sum::<u64>();
                    assert_eq!(charged, allocated, "SM{sms} rank{rank} drafts={drafts:?}");
                }
                assert_eq!(glmf_manifest_scratch(&selected)("glmf_sparse_mla_decode_m64"), Some(decode.programs));
            }
        }
    }
}

pub const GLM_FLASH_ENCODER_SCRATCH_BYTES: u64 = 791_907_584;
/// (`serving_capacity::glmf_*`, which the engine sizes its buffers from).
#[allow(clippy::too_many_arguments)]
fn glmf_step_workspace(manifest: &serde_json::Value, checkpoint: &cuteafd_loader_placement::plan::Checkpoint, placement: &ExpertPlacement,
    lanes: u64, rows: u64, context: u64, decode_rows: u64, shared_records: u64, index_compact: bool, split: bool,
    repr: cuteafd_loader_placement::family_options::GlmfRepresentation, expanded: bool, rtx_experts: bool, fp32_partials: bool,
    kda_state: cuteafd_loader_placement::family_options::KdaStateStorage,
    native: Option<crate::serving_capacity::GlmfCoreScratch>) -> Option<Vec<crate::placement::families::glm5_flash::GlmfBufferDemand>> {
    use crate::{serving_capacity::glmf_manifest_scratch, serving_capacity::glmf_core_step_scratch, serving_capacity::glmf_table_pages, serving_capacity::GlmfScratchOptions, serving_capacity::GlmfStepShape};
    let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(&checkpoint.config).ok()?;
    let lookup = glmf_manifest_scratch(manifest);
    // Requested precision must have its programs; never account for a silent BF16 fallback.
    let options = GlmfScratchOptions { index_compact, split, kda_fp32_partials: fp32_partials, kda_output_shard: split && repr.output_shard, kda_prefill_expanded: split && expanded,
        kda_w8: repr.kda_fp8, kda_state,
        ..Default::default() };
    let context = if context > 0 { context } else { manifest["capacities"]["max_context"].as_u64().unwrap_or(131_072) };
    let (table_pages, table_pool_pages) = glmf_table_pages(context);
    let spark = matches!(placement, ExpertPlacement::Sparks { .. });
    let shape = GlmfStepShape { lead: true, split, local_experts: !split && rtx_experts, tp2_experts: split && rtx_experts, spark, partial_bytes: if fp32_partials { 4 } else { 2 },
        output_shard: split && repr.output_shard, table_pages, table_pool_pages };
    let native = match native {
        Some(native) => native,
        None => crate::families::glm5_flash::core::CoreInventory::from_checkpoint(&cfg, checkpoint).ok()?.scratch_mask(&cfg, cfg.layers),
    };
    let decode = glmf_core_step_scratch(&lookup, &cfg, options, decode_rows, true, native).ok()?;
    let mut prefill = glmf_core_step_scratch(&lookup, &cfg, options, rows, false, native).ok()?;
    // Shared replay records live in the prefill scratch.
    prefill.programs = prefill.programs.max(shared_records);
    Some(crate::placement::families::glm5_flash::step_workspace_demands(&cfg,
        usize::try_from(lanes).ok()?, rows, decode_rows, shape, decode, prefill))
}

/// GLM Flash's official BF16 tower (refused for any other geometry). The headers say whether there is one: the report of
/// a FITQ 2.0 package lists no components. An explicit placement without a tower is an error, not a start without it.
pub fn glm_flash_towers(report: &PlanReport, checkpoint: &cuteafd_loader_placement::plan::Checkpoint) -> Towers {
    use crate::plan::families::glm5_flash::{glm_flash_vision_headers, glm_flash_vision_resident_weights};
    use cuteafd_loader_plan::plan::MediaMode;
    let absent = vision_source_bytes(report) == 0
        && glm_flash_vision_headers(checkpoint).is_ok_and(|tensors| tensors.is_empty());
    let vision = match report.vision {
        MediaMode::Rtx(_) | MediaMode::Spark(_) if absent => Err("this checkpoint has none (no model.visual tensors)".into()),
        _ if absent => Ok((0, 512 * MIB)),
        _ => glm_flash_vision_resident_weights(checkpoint).map(|weights| (weights, GLM_FLASH_ENCODER_SCRATCH_BYTES)),
    };
    Towers { name: "GLM Flash", vision, v41: false, audio: no_audio() }
}
