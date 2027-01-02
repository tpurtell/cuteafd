//! `cuteafd plan`: inspect a checkpoint and report what this build can serve.
mod discovery;
mod expert_aot;
use anyhow::{Context, Result};
use cuteafd_loader_plan::{plan::budget_bytes, plan::render, plan::ExpertPlacement, plan::PlanError, plan::PlanOptions};
#[cfg(test)]
use cuteafd_loader::plan::testing::plan;
use cuteafd_loader_io::{default_hf_home, resolve_snapshot_at_revision};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use std::path::PathBuf;

use crate::cli::PlanArgs;

fn clamp_qwen4_moe_mtp_depth(depth: usize) -> usize {
    let max_depth = crate::families::qwen4::engine::DECODE_ROWS - 1;
    if depth > max_depth {
        tracing::warn!(
            requested = depth,
            clamped = max_depth,
            "Qwen4 MoE SPECULATOR_DEPTH exceeds DECODE_ROWS - 1; clamping"
        );
        max_depth
    } else {
        depth
    }
}

fn validate_plan_kv_tier(args: &PlanArgs, family: &str) -> Result<()> {
    let mode = args.kv_tier.into_mode();
    if !mode.is_enabled() {
        return Ok(());
    }
    let canonical = cuteafd_core::prefix::canonical_kv_tier_family_id(family);
    let caps = crate::shared::prefix::FamilyPrefixCapabilities::for_family(canonical);
    let mut prefix = crate::shared::prefix::PrefixArgs::sidecar_device_only(1);
    prefix.kv_tier = args.kv_tier;
    prefix.host_cache_bytes = args.host_cache_bytes;
    prefix.check_kv_tier(caps, canonical, &format!("family {canonical}"))?;
    if mode.uses_spark() {
        let effective_sparks = args.spark_ranks.unwrap_or(args.available_sparks);
        anyhow::ensure!(
            effective_sparks > 0,
            "KV_TIER={} for family {canonical} requires at least one Spark rank for #1519 Spark \
             KV vaults (got 0 Sparks; use --kv-tier host-ddr5 or --kv-tier off)",
            mode.label()
        );
    }
    if canonical == "hy4" && args.kv.mla.is_bms() {
        anyhow::bail!(
            "KV_TIER={} is not supported for hy4 BMS open-page launches (MLA_KV_CACHE={}); \
             family mark-vault KV-tier wiring is not yet implemented for hy4 BMS (#1521)",
            mode.label(),
            args.kv.mla
        );
    }
    if canonical == "minimax_m3" {
        if args.kv.minimax.bms().is_some() {
            anyhow::bail!(
                "KV_TIER={} is not supported for minimax_m3 BMS open-page launches; \
                 family mark-vault KV-tier wiring is not yet implemented for minimax_m3 BMS (#1521)",
                mode.label()
            );
        }
        if !args.no_speculator && args.speculator != "off" {
            anyhow::bail!(
                "KV_TIER={} on minimax_m3 requires SPECULATOR=off (dSpark drafter carries \
                 positional window marks; family mark-vault KV-tier wiring is not yet implemented \
                 for minimax_m3 dSpark; #1521)",
                mode.label()
            );
        }
    }
    if canonical == "nemochonk" {
        let mtp_on = !args.no_speculator && args.speculator != "off" && args.native_mtp_layers > 0;
        if mtp_on {
            anyhow::bail!(
                "KV_TIER={} on nemochonk requires --native-mtp-layers 0 / SPECULATOR=off \
                 (native MTP pooled draft pages are not yet vaulted; #1521)",
                mode.label()
            );
        }
    }
    if canonical == "qwen4" {
        if args.prefix_draft == cuteafd_core::prefix::PrefixDraft::On {
            anyhow::bail!(
                "KV_TIER={} on qwen4 does not support --prefix-draft on \
                 (warm DFlash2 prefix rings are not yet vaulted; use --prefix-draft off or SPECULATOR=off; #1521)",
                mode.label()
            );
        }
        let mtp_on = !args.no_speculator
            && args.speculator != "off"
            && args.speculator != "dflash2"
            && args.native_mtp_layers > 0;
        if mtp_on {
            anyhow::bail!(
                "KV_TIER={} on qwen4 requires --native-mtp-layers 0 / SPECULATOR=off|dflash2 \
                 (native MTP drafter KV arena & lagging frontier are not yet vaulted; #1521)",
                mode.label()
            );
        }
    }
    Ok(())
}

fn plan_kv_tier_unqualified_warning(
    args: &PlanArgs,
    family: &str,
    attention: cuteafd_loader_placement::placement::AttentionPlacement,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    let mode = args.kv_tier.into_mode();
    if !mode.is_enabled() {
        return None;
    }
    let desc = cuteafd_core::prefix::family_kv_tier_descriptor(family)?;
    let parity = matches!(desc.family, "hy4" | "hy4_flash" | "glm54")
        && args.rtx == 2
        && attention == cuteafd_loader_placement::placement::AttentionPlacement::Context;
    Some(cuteafd_core::prefix::kv_tier_unqualified_warning(
        desc.family,
        mode.label(),
        desc.page_kind,
        parity,
    ))
}

fn coordinator_bytes(args: &PlanArgs) -> u64 {
    crate::shared::memory::budget::coordinator_capacity(&args.memory.policy())
}

/// The planning options `args` name, validated before any checkpoint is read.
fn options(args: &PlanArgs) -> Result<PlanOptions, PlanError> {
    if !args.layout && args.vision_replicas != 1 {
        return Err(PlanError::InvalidOption { option: "--vision-replicas", reason: "requires --layout to describe replica inventory".into() });
    }
    if !args.layout && args.card_memory_sample.is_some() {
        return Err(PlanError::InvalidOption { option: "--card-memory-sample", reason: "requires --layout (or --deployment)".into() });
    }
    let card_memory_samples = args.card_memory_sample.as_deref().map(|path| {
        let origin = args.card_memory_sample_label.clone().unwrap_or_else(|| path.display().to_string());
        cuteafd_loader_plan::plan::card_memory::CardMemorySamples::from_path_with_origin(path, origin)
    }).transpose().map_err(|error| PlanError::InvalidOption { option: "--card-memory-sample", reason: error.to_string() })?;
    let sampled_rtx_bytes = if let Some(samples) = &card_memory_samples {
        if samples.gpus.len() != args.rtx {
            return Err(PlanError::InvalidOption {
                option: "--card-memory-sample",
                reason: format!("card memory sample '{}' has {} GPU(s), but the plan requests {} RTX GPU(s)",
                    samples.origin, samples.gpus.len(), args.rtx),
            });
        }
        if let Some(selected_totals) = &args.card_memory_sample_total_bytes {
            samples.check_selected_totals(selected_totals)
                .map_err(|error| PlanError::InvalidOption { option: "--card-memory-sample", reason: error.to_string() })?;
        }
        let explicit_cap = args.memory.policy().gpu_cap;
        Some(samples.gpus.iter().map(|g| explicit_cap.map_or(g.total_bytes, |cap| cap.min(g.total_bytes))).collect::<Vec<_>>())
    } else { None };
    let primary_coordinator_bytes = sampled_rtx_bytes.as_ref().and_then(|v| v.first().copied()).unwrap_or_else(|| coordinator_bytes(args));
    let mapped_scale_preload = args.mapped_scale_preload_gib.to_policy()?;
    if args.engram_placement.into_mode() == cuteafd_core::remote_arena::EngramPlacementMode::Spark
        && args.engram_warm
    {
        return Err(PlanError::InvalidOption {
            option: "--engram-warm",
            reason: "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on".into(),
        });
    }
    if args.engram_placement.into_mode() == cuteafd_core::remote_arena::EngramPlacementMode::Spark {
        if let Some(preload_cap_bytes) = mapped_scale_preload.explicit_nonzero_cap_bytes() {
            return Err(PlanError::InvalidOption {
                option: "--mapped-scale-preload-gib",
                reason: cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::SparkEngramPreloadConflict {
                    preload_cap_bytes,
                }
                .to_string(),
            });
        }
    }
    let mut options = PlanOptions {
        lfm3_kv: args.kv.lfm3,
        fp8_prefill: args.fp8_prefill.clone(),
        fitq_prefill: args.fitq_prefill,
        fitq_decode: args.fitq_decode,
        decode_lanes: args.decode_lanes,
        decode_rows: args.decode_rows.as_option(),
        draft_length: args.draft_length,
        attention_precision: args.attention.attention_precision,
        mapped_scale_preload,
        mapped_scale_host_budget_bytes: None,
        draft_ownership: None,
        qwen_auto_mtp: false,
        attention_placement: cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
            .map_err(|reason| PlanError::InvalidOption { option: "--attention-placement", reason })?,
        vision: args.vision,
        audio: args.audio,
        placement: ExpertPlacement::from_spark_ranks(args.spark_ranks.unwrap_or(args.available_sparks)),
        spark_budget_bytes: args.memory.spark_memory_cap,
        coordinator_budget_bytes: budget_bytes("--coordinator-weight-budget-gib", cuteafd_core::launch_settings::coordinator_weight_budget(args.coordinator_weight_budget_gib, None, primary_coordinator_bytes).value)?,
        coordinator_gpu_budget_bytes: primary_coordinator_bytes,
        layout: args.layout.then(|| -> Result<_, PlanError> {
            if !(1..=2).contains(&args.rtx) {
                return Err(PlanError::InvalidOption { option: "--rtx", reason: "1 or 2 coordinator GPUs".into() });
            }
            Ok(cuteafd_loader_plan::plan::layout::LayoutOptions {
                #[cfg(test)]
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: match args.host_cache_bytes {
                    crate::shared::prefix::HostBudget::Auto => None,
                    crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
                },
                host_cache_placement: args.host_cache_placement.into_mode(),
                kv_tier: args.kv_tier.into_plan_mode(),
                engram_placement: args.engram_placement.into_mode(),
                engram_warm: args.engram_warm,
                media_cache_bytes: args.media_cache_bytes,
                rtx_bytes: sampled_rtx_bytes.unwrap_or_else(|| vec![coordinator_bytes(args); args.rtx]),
                card_memory_samples,
                spark_allocation_budget_bytes: args.memory.spark_memory_cap,
                pool_tokens: args.pool_tokens,
                // The detected family's layouts (resolve_kv_config); every other family's stay
                // at their defaults and are never read for this checkpoint.
                dense_qwen_kv: args.kv.dense_qwen,
                qwen_kv: args.kv.qwen,
                step5_kv: args.kv.step5,
                nemochonk_kv: args.kv.nemochonk,
                inkling_swa_kv: args.kv.inkling_swa, inkling_kv: args.kv.inkling,
                glimmer_kv: args.kv.glimmer,
                muse_kv: args.kv.muse,
                ergo_kv: args.kv.ergo,
                mla_kv: args.kv.mla,
                ernie_mla_kv: args.kv.ernie_mla,
                qwen_representation: cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation {
                    fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head },
                qwen_attention_plan_rows: args.attention_plan_rows,
                vision_replicas: args.vision_replicas as usize,
                kimi_device_sampling: args.token_select == crate::shared::token_io::SelectPlacement::Device,
                host_embedding: args.embedding_placement == Some(crate::shared::token_io::EmbedPlacement::Host),
                force_gpu_embedding: args.embedding_placement == Some(crate::shared::token_io::EmbedPlacement::Gpu),
                onboard: args.rtx_expert_layers,
                expert_swap_boundary: args.expert_swap_boundary,
                expert_prefill_on_card: args.expert_prefill_on_card,
                saved_use: args.usage_dir.as_deref().map(cuteafd_loader_placement::placement::saved_use::SavedUseDir::new),
                exchange_f32: args.exchange_f32,
                context_tokens: args.context_tokens.unwrap_or(0),
                kv_decode_reserve_chunk: args.kv_decode_reserve_chunk,
                prefill_rows: args.prefill_rows,
                bf16_target_head: args.target_head.unwrap_or_else(crate::shared::target_head::TargetHead::configured).blas_head(true),
                expert_usage: args.expert_usage.unwrap_or(true),
                // Lane families still read prefill_lanes until their unit ports land.
                prefill_lanes: args.prefill_waves,
                prefill_waves: args.prefill_waves.max(1),
                prefill_span_rows: (args.prefill_span_rows > 0).then_some(args.prefill_span_rows),
                glmf_representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
                    kda_fp8: args.kda_fp8 != crate::families::glm5_flash::fp8::KdaFp8::Off,
                    head: args.head_format, ..Default::default() },
                kda_state: args.kda_state.into(),
                fitq_prefill: args.fitq_prefill,
                fitq_decode: args.fitq_decode,
                glmf_index: args.index_cache.unwrap_or(crate::families::glm5_flash::engine::IndexCache::Keys).into(),
                glmf_pool_marks: args.prefix_marks == crate::families::glm5_flash::prefix::PrefixMarks::Pool,
                glmf_shared_replay: args.replay_records == Some(crate::cli::PlanReplayRecords::Shared),
                glmf_auto_replay: args.replay_records == Some(crate::cli::PlanReplayRecords::Auto),

                concurrency: args.concurrency,
                tp2_dspark_experts: args.tp2_dspark_experts,
                tp2_dflash: args.tp2_dflash.unwrap_or(false),
                state_slots: args.state_slots,
                glmf_mark_lanes: args.mark_lanes,
                prefix_slots: args.prefix_slots,
                mimo_prefix_entries: args.prefix_cache_entries.unwrap_or(u64::MAX),
                mimo_prefix_mark_bytes: args.prefix_cache_mark_mib
                    .map_or(Some(cuteafd_core::prefix::DEFAULT_MARK_BUDGET_BYTES), |mib| mib.checked_mul(1 << 20))
                    .ok_or_else(|| PlanError::InvalidOption { option: "--prefix-cache-mark-mib", reason: "byte budget overflows".into() })?,
                prefix_draft: args.prefix_draft,
                mimo_rings: args.mimo_rings,
                mimo_swa_kv: args.kv.mimo.sliding,
                mimo_full_kv: args.kv.mimo.full,
                mimo_expert_input: args.expert_input.into(),
                draft_sequences: args.draft_sequences,
                draft_kv_cache: args.draft_kv_cache,
                ernie_draft_kv: args.kv.ernie_draft,
                windowed_draft_kv: args.kv.windowed_draft,
                mimo_draft_kv: args.kv.mimo_draft,
                dense_qwen_draft_kv: Some(args.kv.dense_qwen_draft),
                minimax_kv: args.kv.minimax, minimax_draft_kv: args.kv.minimax_draft,
                ml4_draft_kv: args.kv.ml4_draft,
                ling33_draft_kv: args.kv.ling33_draft,
                kimi_mla_draft_kv: args.kv.kimi_mla_draft,
                hy4_flash_kv: args.kv.hy4_flash,
                draft_context_window: args.draft_context_window,
                draft_context_slots: args.draft_context_slots,
                decode_graphs: args.decode_graphs == "on",
                decode_graph_buckets: args.decode_graph_buckets.into(),
                qwen_exact_packing: args.prefill_packing == crate::shared::prefill_packing::PackingMode::Exact,
                physical_sms: args.physical_sms,
                mimo_draft_bf16: args.mimo_draft_bf16,
                mimo_expert_manifest: args.mimo_expert_manifest.clone(),
                native_mtp_layers: args.native_mtp_layers,
                workspace_manifest: args.workspace_manifest.clone(),
                glmf_drafter_disabled: args.no_speculator || args.speculator == "off",
                glmf_drafter_snapshot: args.drafter_snapshot.clone(),
                glm5_drafter_disabled: args.no_speculator || args.speculator == "off",
                glm5_drafter_snapshot: args.drafter_snapshot.clone(),
                glm5_draft_bf16: args.glm5_draft_bf16 || args.draft_fp8 == Some(false),
                kimi_drafter_snapshot: None,
                muse_drafter_snapshot: None,
                glimmer_drafter_snapshot: None,
                qwen4_moe_drafter_snapshot: None,
                muse_partial_bf16_max_rows: args.expert_partial_bf16_max_rows,
                dense_qwen_drafter_snapshot: args.drafter_snapshot.clone().filter(|_| args.speculator != "off"),
                lfm3_drafter_snapshot: args.drafter_snapshot.clone()
                    .filter(|_| !args.no_speculator && args.speculator == "dflash2"),
                lfm3_draft_fp8: args.draft_fp8,
                kimi_draft_fp8: args.draft_fp8.unwrap_or(false),
                glmf_draft_representation: cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(
                    args.draft_fp8),
                glmf_draft_fp8_mode: args.draft_linear.unwrap_or_default().code() as u8,
                glm5_attention_plan_rows: args.attention_plan_rows,
                drafter_bytes: if args.drafter_gib > 0.0 { budget_bytes("--drafter-gib", args.drafter_gib)? } else { 0 },
                ..Default::default()
            })
        }).transpose()?,
        ..Default::default()
    };
    #[cfg(test)]
    { options.inventory_host_memory = args.test_host_memory; }
    if let Some(layout) = &mut options.layout {
        if args.memory.spark_memory_cap.is_none() {
            let invalid = |error: anyhow::Error| PlanError::InvalidOption {
                option: "Spark memory inventory", reason: error.to_string() };
            use cuteafd_loader_placement::serving_capacity::spark_memory;
            let expert_ranks = args.spark_ranks.unwrap_or(usize::MAX);
            let mut parts = if let Some(samples) = &args.spark_memory_samples {
                // Ranks past the requested expert world host media only: no
                // routed-expert arena, so no display-carveout credit (#2546).
                spark_memory::sample_parts_for(samples, expert_ranks).map_err(invalid)?
            } else {
                let cfg = launch_config(args.config.as_deref()).map_err(invalid)?;
                let hosts = configured_spark_hosts(&cfg).into_iter()
                    .take(args.spark_ranks.unwrap_or(args.available_sparks)).collect::<Vec<_>>();
                if args.spark_ranks == Some(0) {
                    Vec::new()
                } else if hosts.iter().any(|host| host.starts_with("REPLACE-ME")) {
                    spark_memory::serving_parts_for(expert_ranks)
                } else if !hosts.is_empty() {
                    hosts.iter().enumerate().map(|(rank, host)|
                        spark_memory::measured_parts_for(host, rank, expert_ranks))
                        .collect::<anyhow::Result<Vec<_>>>().map_err(invalid)?
                } else if !args.deployment_peers.is_empty() {
                    args.deployment_peers.iter().take(args.spark_ranks.unwrap_or(args.available_sparks))
                        .enumerate().map(|(rank, peer)| spark_memory::measured_parts_for(peer, rank, expert_ranks))
                        .collect::<anyhow::Result<Vec<_>>>().map_err(invalid)?
                } else {
                    spark_memory::serving_parts_for(expert_ranks)
                }
            };
            if args.memory.spark_carveout == Some(crate::cli::SparkCarveout::Off) {
                for (_, carveout) in &mut parts {
                    *carveout = 0;
                }
            }
            layout.spark_rank_bytes = parts.iter().map(|&(available, carveout)| available.saturating_add(carveout)).collect();
            layout.spark_rank_parts = parts;
        } else {
            // Explicit SPARK_MEMORY_CAP carries zero separate display carveout credit.
            layout.spark_rank_parts.clear();
        }
    }
    options.apply_spark_budget();
    options.validate()?;
    Ok(options)
}

fn configured_spark_hosts(cfg: &std::collections::BTreeMap<String, String>) -> Vec<String> {
    if let Some(hosts) = cfg.get("SPARK_HOSTS").filter(|hosts| !hosts.is_empty()) {
        return hosts.split(',').map(str::to_owned).collect();
    }
    (0..8).map_while(|rank| cfg.get(&format!("SPARK_{rank}_HOST"))
        .filter(|host| !host.is_empty()).cloned()).collect()
}

type ResolvedSettings = std::collections::BTreeMap<String, cuteafd_core::launch_settings::Resolved<serde_json::Value>>;

fn setting<T: serde::Serialize>(value: cuteafd_core::launch_settings::Resolved<T>) -> cuteafd_core::launch_settings::Resolved<serde_json::Value> {
    cuteafd_core::launch_settings::Resolved { value: serde_json::to_value(value.value).expect("setting serialization"), provenance: value.provenance }
}

/// Mini BMS pre-restart settings-only guard uses the same typed option
/// and manifest checks as the full admission and actual serving startup.
fn check_mini_bms_record(args: &PlanArgs, config: &serde_json::Value) -> Result<()> {
    use cuteafd_loader_inkling2::{families::inkling2::bms_admission::CandidateAdmission, families::inkling2::bms_plan, families::inkling2_mini::admission::require_bms_options, families::inkling2_mini::Inkling2MiniConfig};
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_inkling2::plan::families::inkling2_mini::INKLING2_MINI;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    if args.kv.inkling.bms_layout().is_none() { return Ok(()); }
    let prefill=prefill_shape(0,cuteafd_loader_plan::plan::Family::prefill_limits(&INKLING2_MINI),
        PrefillOverrides {unit_rows:(args.prefill_rows!=0).then_some(args.prefill_rows),
            waves:(args.prefill_waves!=0).then_some(args.prefill_waves), ..Default::default()})?;
    let prefill=PrefillShape {rows:prefill.unit_rows,waves:prefill.waves};
    let rows=args.decode_rows.as_option().unwrap_or(64);
    let layout=require_bms_options(args.kv.inkling,args.kv.inkling_swa,args.decode_graphs!="off",
        args.vision,(args.speculator=="dspark").then_some(args.draft_kv_cache),
        args.drafter_snapshot.is_some() || (args.speculator!="off" && args.speculator!="dspark"),
        match args.host_cache_bytes {
            crate::shared::prefix::HostBudget::Auto=>None,
            crate::shared::prefix::HostBudget::Bytes(bytes)=>Some(bytes),
        },rows,prefill)?.context("Mini BMS format absent")?;
    let cfg=Inkling2MiniConfig::from_hf(config)?;
    let candidate=CandidateAdmission::mini(&cfg,layout,args.kv.inkling_swa,
        bms_plan::shape(args.concurrency.max(1),args.context_tokens.filter(|&v|v>0).unwrap_or(cfg.text.max_position as u64),
            rows,prefill,0,1)?)?;
    let path=args.workspace_manifest.as_deref().unwrap_or_else(||std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let manifest:serde_json::Value=cuteafd_loader_io::read_json_file(path)
        .with_context(||format!("Mini BMS requires the pinned role manifest {}",path.display()))?;
    bms_plan::validate_manifest(&candidate,Some(&manifest),&bms_plan::pinned_revision()?)
}

/// Before a restart, validate the K1 program ABI for the selected heads, rows and active caches.
/// TP2 assigns whole attention layers to a rank, so both ranks use the checkpoint's full head count.
fn check_nemochonk_record(args: &PlanArgs, config: &serde_json::Value) -> Result<()> {
    use cuteafd_core::GqaPlaneKvLayout;
    use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
    use cuteafd_loader_nemochonk::families::nemochonk::NemoChonkConfig;
    let target = args.kv.nemochonk.dsa;
    let draft = args.speculator == "mtp" && args.native_mtp_layers > 0
        && args.kv.nemochonk.draft == GqaPlaneKvLayout::I8;
    if !NemoChonkKvFormats::is_k1_target(target) && !draft {
        return Ok(());
    }
    let cfg = NemoChonkConfig::from_params(config)?;
    let rows = args.decode_rows.as_option().unwrap_or(cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS);
    let path = args.workspace_manifest.as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let manifest: serde_json::Value = cuteafd_loader_io::read_json_file(path)
        .with_context(|| format!("NemoChonk K1 KV requires the coordinator manifest {}", path.display()))?;
    crate::families::nemochonk::programs::check_k1_manifest(&cfg, rows as usize, target, draft, &manifest)
        .with_context(|| format!("NemoChonk K1 KV check failed in {}", path.display()))
}

/// Check explicit LFM3 budgets before restart, while the previous service still holds its memory.
fn check_lfm3_decode_rows(args: &PlanArgs) -> Result<()> {
    use cuteafd_loader_lfm3::families::lfm3::{draft, programs};
    let Some(rows) = args.decode_rows.as_option() else { return Ok(()) };
    let drafting = args.speculator == "dflash2";
    anyhow::ensure!(!drafting || args.rtx == 1, "{}", draft::ONE_CARD);
    let concurrency = if args.concurrency == 0 {
        cuteafd_core::serving_capacity::default_concurrency(coordinator_bytes(args))
    } else { args.concurrency };
    cuteafd_core::concurrency::validate("lfm3", concurrency)?;
    let rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "lfm3",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: Some(rows),
            concurrency,
            decode_lanes: 1,
            rtx_gpus: args.rtx,
            draft_length: if drafting { args.draft_length } else { Some(0) },
        },
    )? as usize;
    let path = args.workspace_manifest.as_deref()
        .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let manifest = programs::manifest(path).with_context(|| format!("reading {}", path.display()))?;
    let native = programs::serving_inventory(&manifest, args.rtx, args.kv.lfm3, drafting.then_some(rows))?;
    anyhow::ensure!(rows <= native.head_rows, "LFM3 decode rows exceed the private program manifest");
    Ok(())
}

/// [`check_record_programs`] for a GLM Flash launch.
fn check_flash_record(record: cuteafd_core::MlaKvLayout, snapshot: &std::path::Path,
    manifest: Option<&std::path::Path>) -> Result<()> {
    check_record_programs("glm5_flash", record, None, snapshot, manifest)
}

/// What a GLM-family launch with a record other than FP8 needs whatever its memory:
/// all of the record's programs. `draft` is ML4's drafter ring, whose record is separate.
/// run-family.sh checks this (settings only) before it stops anything.
fn check_record_programs(family: &str, record: cuteafd_core::MlaKvLayout, draft: Option<cuteafd_core::MlaKvLayout>,
    _snapshot: &std::path::Path, manifest: Option<&std::path::Path>) -> Result<()> {
    use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
    use cuteafd_core::MlaKvLayout;
    let name = match family { "glm5_flash" => "GLM Flash", "mistral_large4" => "Mistral Large 4", _ => "GLM 5.3" };
    let draft = draft.filter(|&draft| draft != MlaKvLayout::Fp8);
    if record == MlaKvLayout::Fp8 && draft.is_none() { return Ok(()); }
    let path = manifest.unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
    let bytes = std::fs::read(path).with_context(|| format!("{name} {} records need their programs: reading {}",
        draft.filter(|_| record == MlaKvLayout::Fp8).unwrap_or(record), path.display()))?;
    let selected = launch_manifest(&RawManifest::from_manifest_bytes(&bytes)?,
        LaunchPrograms { family, record, precision: Default::default() })?;
    let Some(draft) = draft else { return Ok(()) };
    let programs = selected.manifest()["programs"].as_array().context("invalid program manifest")?;
    // One GPU's drafter, and the two-GPU one, which a later setting may choose.
    for prefix in ["ml4_draft", "ml4_draft2"] {
        for stage in ["producer", "attention"] {
            let export = format!("{prefix}_{stage}{}_m64", draft.fp8_base_program_suffix(true));
            anyhow::ensure!(programs.iter().any(|program| program["name"] == export.as_str()),
                "{name} {draft} drafter records need the missing coordinator export {export}");
        }
    }
    Ok(())
}

/// What a Kimi launch with an integer target or active MLA drafter record needs before any service
/// is stopped: actual drafter config/ring compatibility, a qualified setup (shared contract in
/// `cuteafd_loader_kimi_k3::families::kimi_k3::records`) and, when `check_manifest` is true, the complete
/// set of installed Kimi integer programs.
///
/// When the final resolved drafter is `off`, any supported `DRAFT_KV_CACHE` (including `i8`) is
/// ignored (matching Muse). BF16 and FP8 launches return `Ok(())` immediately without touching the
/// snapshot or manifest.
fn check_kimi_record(args: &PlanArgs, snapshot: &std::path::Path, family_config: &serde_json::Value,
    check_manifest: bool) -> Result<()> {
    use cuteafd_core::{resolve_active_mla_draft_kv, ResolvedMlaDrafter};
    use cuteafd_loader_kimi_k3::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::IntegerKvSetup, families::kimi_k3::records::KvFormats, families::kimi_k3::records::resolve_draft_kv_from_snapshot};
    let draft = if args.speculator == "off" {
        resolve_active_mla_draft_kv("Kimi", args.kv.kimi_mla_draft, ResolvedMlaDrafter::Absent)?;
        DraftKv::Absent
    } else if let Some(drafter_snapshot) = args.drafter_snapshot.as_deref() {
        resolve_draft_kv_from_snapshot(drafter_snapshot, args.kv.kimi_mla_draft)?
    } else if args.speculator == "dspark" {
        // Provisional `dspark` label before snapshot resolution (e.g. initial defaults-only
        // lookup before SPECULATOR_MODEL_ID is resolved): defer actual drafter/ring validation
        // until `--drafter-snapshot` is available so reverse overrides pointing at MLA DFlash2
        // are not refused prematurely.
        DraftKv::Absent
    } else if args.speculator == "dflash2" {
        let active = resolve_active_mla_draft_kv("Kimi", args.kv.kimi_mla_draft, ResolvedMlaDrafter::Mla)?
            .expect("MLA drafter always yields Some");
        DraftKv::Mla(active)
    } else {
        DraftKv::Absent
    };
    let formats = KvFormats::new(args.kv.mla, draft)?;
    if !formats.is_integer() { return Ok(()); }
    let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(family_config)?;
    let is_k31 = cfg.dsa.is_some();
    let requested_attention = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)?;
    let attention = cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(requested_attention, args.rtx);
    // Surface the named integer DECODE_ROWS cap before generic concurrency-demand checks.
    let decode_rows = match args.decode_rows.as_option() {
        Some(rows) if rows > 64 => usize::try_from(rows)?,
        requested => usize::try_from(cuteafd_loader_plan::plan::resolve_decode_rows(
            "kimi_k3",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested,
                concurrency: args.concurrency,
                decode_lanes: 1,
                rtx_gpus: args.rtx,
                draft_length: args.draft_length,
            },
        )?)?,
    };
    let has_split_core = if is_k31 {
        true
    } else {
        let view = args.attention.select(snapshot)?;
        cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory::view_has_split_core(&view)?
    };
    formats.require_qualified_setup(IntegerKvSetup {
        is_k31,
        has_split_core,
        gpus: args.rtx,
        attention,
        decode_rows,
    })?;
    if check_manifest {
        let path = args.workspace_manifest.as_deref()
            .unwrap_or_else(|| std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json"));
        let bytes = std::fs::read(path)
            .with_context(|| format!("Kimi {} records need their programs: reading {}",
                formats.integer_kv_label().unwrap_or_default(), path.display()))?;
        let manifest: serde_json::Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        formats.require_installed(&manifest)?;
    }
    Ok(())
}

/// What a Hy4-flash launch needs whatever its memory: valid GPU count, serve placement (no
/// single-GPU `context`/`layers`, no 2-GPU `layers` with integer KV), decode width
/// within compiled capacity, bundled DFly2 config when active (never checked when
/// `SPECULATOR=off`), no 2-GPU DFly2 `TP2_DFLASH=off` with integer KV, and all of its integer
/// target + active DFly2 programs in `PROGRAMS.json`. `run-family.sh` checks this
/// (`--resolve-settings-only`) before stopping any running service.
fn check_hy4_flash_record(
    args: &PlanArgs,
    cfg: &std::collections::BTreeMap<String, String>,
    checkpoint_config: &serde_json::Value,
) -> Result<()> {
    let formats = args.kv.hy4_flash;
    formats.validate()?;
    let gpus = args.rtx;
    anyhow::ensure!(
        matches!(gpus, 1 | 2),
        "Hy4-flash needs one or two coordinator GPUs, not {gpus}"
    );
    let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(|reason| anyhow::anyhow!("ATTENTION_PLACEMENT: {reason}"))?;
    let attention = cuteafd_loader_hy4::placement::families::hy4_flash::HY4_FLASH
        .check_attention(requested, gpus, gpus == 2)
        .map_err(|error| anyhow::anyhow!("Hy4-flash attention placement refused: {error}"))?;
    let dfly2 = args.speculator == "dfly2";
    if dfly2 {
        anyhow::ensure!(
            cuteafd_loader_hy4::families::hy4_flash::Hy4DflyConfig::bundled(checkpoint_config),
            "Hy4-flash SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config"
        );
        let text = cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig::from_hf(checkpoint_config)
            .context("Hy4-flash SPECULATOR=dfly2 requires a valid target config in the selected view")?;
        let dfly = cuteafd_loader_hy4::families::hy4_flash::Hy4DflyConfig::from_hf(
            checkpoint_config,
            &text,
        )?
        .context("Hy4-flash SPECULATOR=dfly2 requires a bundled DFly2 config")?;
        dfly.validate_serving(&text)?;
    }
    cuteafd_loader_plan::plan::resolve_decode_rows(
        "hy4_flash",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: args.decode_rows.as_option(),
            concurrency: args.concurrency,
            decode_lanes: 1,
            rtx_gpus: gpus,
            draft_length: if dfly2 { args.draft_length } else { Some(0) },
        },
    )?;
    let tp2_dflash = if let Some(explicit) = args.tp2_dflash {
        explicit
    } else {
        match cfg.get("TP2_DFLASH").map(String::as_str) {
            None | Some("") => gpus == 2 && dfly2,
            Some("on") => true,
            Some("off") => false,
            Some(_) => anyhow::bail!("TP2_DFLASH must be on or off"),
        }
    };
    if tp2_dflash && (!dfly2 || gpus != 2) {
        anyhow::bail!("Hy4-flash TP2_DFLASH requires two coordinator GPUs and DFly2");
    }
    if !formats.has_int() {
        return Ok(());
    }
    formats.check_attention_placement(gpus, attention)?;
    if gpus == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Layers {
        use cuteafd_core::PhysicalKvLayout;
        anyhow::bail!(
            "hy4_flash 2-GPU integer KV (MLA_KV_CACHE={}, SWA_KV_CACHE={}) does not support \
             ATTENTION_PLACEMENT=layers; use ATTENTION_PLACEMENT=auto or context (ContextSplit), or fp8/bf16 KV",
            formats.dsa,
            formats.swa.format().content
        );
    }
    formats.check_tp2_dflash(gpus, dfly2, tp2_dflash)?;
    let context_split = gpus == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Context;
    let scope = cuteafd_loader_hy4::families::hy4_records::RecordScope {
        gpus,
        context_split,
        draft_tp: dfly2.then_some(if tp2_dflash { 2 } else { 1 }),
    };
    let programs = cuteafd_loader_hy4::families::hy4_flash::records::record_programs(formats, scope);
    let default_manifest = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
    let manifest = args
        .workspace_manifest
        .as_deref()
        .or_else(|| default_manifest.is_file().then_some(default_manifest));
    cuteafd_loader_hy4::families::hy4_records::require_installed("Hy4-flash", manifest, &programs)
        .with_context(|| format!("Hy4-flash {}/{} records need their programs", formats.dsa, formats.swa))?;
    Ok(())
}

/// What a Hy4 launch needs whatever its memory: valid GPU count, serve placement (no `layers`
/// or single-GPU `context`, and for integer KV only 1x RTX whole or 2x RTX ContextSplit without
/// `TP2_DFLASH=off`), decode width within compiled capacity, bundled DFly2 config when active
/// (never checked when `SPECULATOR=off`), and all of its target + active DFly2 record programs
/// in `PROGRAMS.json`. `run-family.sh` checks this (`--resolve-settings-only`) before stopping
/// any running service.
fn check_hy4_record(
    args: &PlanArgs,
    cfg: &std::collections::BTreeMap<String, String>,
    checkpoint_config: &serde_json::Value,
) -> Result<()> {
    let record = args.kv.mla;
    let gpus = args.rtx;
    anyhow::ensure!(
        matches!(gpus, 1 | 2),
        "Hy4 needs one or two coordinator GPUs, not {gpus}"
    );
    let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(|reason| anyhow::anyhow!("ATTENTION_PLACEMENT: {reason}"))?;
    let attention = cuteafd_loader_hy4::placement::families::hy4::HY4
        .check_attention(requested, gpus, gpus == 2)
        .map_err(|error| anyhow::anyhow!(
            "Hy4 ATTENTION_PLACEMENT={} refused for MLA_KV_CACHE={record}: {error}. Use ATTENTION_PLACEMENT=auto.",
            args.attention_placement
        ))?;
    let dfly2 = args.speculator == "dfly2";
    if dfly2 {
        anyhow::ensure!(
            cuteafd_loader_hy4::families::hy4::Hy4DflyConfig::bundled(checkpoint_config),
            "Hy4 SPECULATOR=dfly2 requires a bundled DFly2 drafter in the selected view config"
        );
        let text = cuteafd_loader_hy4::families::hy4::Hy4Config::from_hf(checkpoint_config)
            .context("Hy4 SPECULATOR=dfly2 requires a valid target config in the selected view")?;
        let dfly = cuteafd_loader_hy4::families::hy4::Hy4DflyConfig::from_hf(
            checkpoint_config,
            "Hy4",
            text.layers,
            text.vocab_size,
        )?
        .context("Hy4 SPECULATOR=dfly2 requires a bundled DFly2 config")?;
        cuteafd_loader_hy4::families::hy4::draft::validate_serving(checkpoint_config, &text, &dfly)?;
    }
    let decode_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "hy4",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: args.decode_rows.as_option(),
            concurrency: args.concurrency,
            decode_lanes: 1,
            rtx_gpus: gpus,
            draft_length: if dfly2 { args.draft_length } else { Some(0) },
        },
    )?;
    let tp2_dflash = if let Some(explicit) = args.tp2_dflash {
        explicit
    } else {
        match cfg.get("TP2_DFLASH").map(String::as_str) {
            None | Some("") => gpus == 2 && dfly2,
            Some("on") => true,
            Some("off") => false,
            Some(_) => anyhow::bail!("TP2_DFLASH must be on or off"),
        }
    };
    if tp2_dflash && (!dfly2 || gpus != 2) {
        anyhow::bail!("Hy4 TP2_DFLASH requires two coordinator GPUs and DFly2");
    }
    if record.int().is_none() {
        return Ok(());
    }
    cuteafd_loader_hy4::families::hy4::admission::validate_kv_launch(
        record, gpus, attention, dfly2, tp2_dflash,
    )
    .map_err(|refused| anyhow::anyhow!("{}: {}", refused.what, refused.how))?;
    let context_split = gpus == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Context;
    let default_manifest = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
    let manifest = args
        .workspace_manifest
        .as_deref()
        .or_else(|| default_manifest.is_file().then_some(default_manifest));
    cuteafd_loader_hy4::families::hy4_records::require_hy4_installed(
        manifest,
        record,
        cuteafd_loader_hy4::families::hy4_records::RecordScope {
            gpus,
            context_split,
            draft_tp: dfly2.then_some(if tp2_dflash { 2 } else { 1 }),
        },
        decode_rows as usize,
    )
    .with_context(|| format!("Hy4 {record} records need their programs"))?;
    Ok(())
}

/// ML4's drafter record, if this launch drafts. `resolve_speculator` must have settled the
/// choice, `auto` included. Like every MLA drafter, it has no ring when it is off.
fn active_ml4_draft(args: &PlanArgs, family: &str) -> Result<Option<cuteafd_core::MlaKvLayout>> {
    use cuteafd_core::{resolve_active_mla_draft_kv, ResolvedMlaDrafter};
    if family != "mistral_large4" { return Ok(None); }
    let drafter = if args.speculator == "off" { ResolvedMlaDrafter::Absent } else { ResolvedMlaDrafter::Mla };
    Ok(resolve_active_mla_draft_kv("Mistral Large 4", args.kv.ml4_draft, drafter)?)
}

fn resolve_settings(args: &mut PlanArgs, family: &str, cfg: &std::collections::BTreeMap<String, String>) -> Result<ResolvedSettings> {
    use cuteafd_core::launch_settings as defaults;
    use clap::ValueEnum;
    let mut resolved = ResolvedSettings::new();
    let budget = defaults::coordinator_weight_budget(args.coordinator_weight_budget_gib, None, coordinator_bytes(args));
    args.coordinator_weight_budget_gib = Some(budget.value);
    resolved.insert("coordinator_weight_budget_gib".into(), setting(budget));
    if family == "ernie55_flash" {
        resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.ernie_mla.label()), None, "", "")));
        anyhow::ensure!(args.kv.ernie_draft == cuteafd_core::DsparkRingKvLayout::Fp8 || args.speculator == "dspark",
            "ERNIE BF16 qualification requires the bundled dSpark enabled");
        if args.speculator == "dspark" {
            resolved.insert("draft_kv_cache".into(), setting(defaults::selected(Some(args.kv.ernie_draft.label()), None, "", "")));
        }
    }
    if matches!(family, "glm5" | "glm54") {
        if args.draft_fp8.is_none() {
            args.draft_fp8 = match cfg.get("SPECULATOR_FP8").map(String::as_str) {
                Some("off") => Some(false), Some("on") => Some(true), None | Some("") | Some("auto") => None,
                _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
            };
        }
        args.glm5_draft_bf16 |= args.draft_fp8 == Some(false);
    }
    // The records this plan sizes, as for GLM Flash below: the launcher gives serve these values
    // and no others. FP8 ones are left out, so an FP8 plan is unchanged.
    if matches!(family, "glm5" | "glm54" | "mistral_large4") && args.kv.mla != cuteafd_core::MlaKvLayout::Fp8 {
        resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.mla.label()), None, "", "")));
    }
    // Without a drafter there is no ring, so its record is checked but not named.
    if let Some(record) = active_ml4_draft(args, family)?.filter(|&record| record != cuteafd_core::MlaKvLayout::Fp8) {
        resolved.insert("draft_kv_cache".into(), setting(defaults::selected(Some(record.label()), None, "", "")));
    }
    if family == "glm5_flash" {
        let configured = |key: &str| cfg.get(key).map(String::as_str);
        let index = defaults::glmf_index_cache(args.index_cache.map(|v| v.to_possible_value().unwrap().get_name().to_owned()).as_deref(),
            configured("GLM5_FLASH_INDEX_CACHE"), args.rtx);
        args.index_cache = Some(crate::families::glm5_flash::engine::IndexCache::from_str(&index.value, false).map_err(|e| anyhow::anyhow!("GLM5_FLASH_INDEX_CACHE must be keys or compact: {e}"))?);
        resolved.insert("index_cache".into(), setting(index));
        let linear = defaults::glmf_draft_linear(args.draft_linear.map(|v| v.to_possible_value().unwrap().get_name().to_owned()).as_deref(),
            configured("GLM5_FLASH_DRAFT_LINEAR"), args.speculator != "off" && args.draft_fp8.unwrap_or(configured("SPECULATOR_FP8") != Some("off")));
        args.draft_linear = Some(crate::shared::fp8_linear::Fp8Rows::from_str(&linear.value, false).map_err(|e| anyhow::anyhow!("GLM5_FLASH_DRAFT_LINEAR must be w8a16, wide or w8a8: {e}"))?);
        resolved.insert("draft_linear".into(), setting(linear));
        // The record this plan sizes: the launcher gives serve this value and no other. An FP8
        // plan leaves it out and is unchanged.
        if args.kv.mla != cuteafd_core::MlaKvLayout::Fp8 {
            resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.mla.label()), None, "", "")));
        }
        if args.draft_fp8.is_none() {
            args.draft_fp8 = match configured("SPECULATOR_FP8") {
                Some("off") => Some(false), Some("on") => Some(true), None | Some("") | Some("auto") => None,
                _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
            };
        }
        if args.replay_records.is_none() {
            args.replay_records = Some(match configured("GLM5_FLASH_REPLAY_RECORDS") {
                None | Some("") | Some("auto") => crate::cli::PlanReplayRecords::Auto,
                Some("own") => crate::cli::PlanReplayRecords::Own,
                Some("shared") => crate::cli::PlanReplayRecords::Shared,
                _ => anyhow::bail!("GLM5_FLASH_REPLAY_RECORDS must be auto, own or shared"),
            });
        }
        anyhow::ensure!(args.rtx == 1 || args.replay_records != Some(crate::cli::PlanReplayRecords::Shared),
            "GLM5_FLASH_REPLAY_RECORDS=shared keeps the records in one GPU's prefill scratch; serve it without a head split");
    }
    if family == "hy4_flash" {
        use cuteafd_core::PhysicalKvLayout as _;
        let default = cuteafd_loader_hy4::families::hy4_flash::records::DEFAULT_KV;
        if args.kv.hy4_flash.dsa != default.dsa {
            resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.hy4_flash.dsa.label()), None, "", "")));
        }
        let swa = args.kv.hy4_flash.swa.format().content;
        if swa != default.swa.format().content {
            resolved.insert("swa_kv_cache".into(), setting(defaults::selected(Some(swa.label()), None, "", "")));
        }
    }
    if matches!(family, "hy4" | "ling33") && args.kv.mla != cuteafd_core::MlaKvLayout::Fp8 {
        resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.mla.label()), None, "", "")));
    }
    // Without a drafter there are no rings, so their record is checked but not named.
    if family == "ling33" && args.speculator == "dspark" && args.kv.ling33_draft != cuteafd_core::MlaKvLayout::Fp8 {
        resolved.insert("draft_kv_cache".into(), setting(defaults::selected(Some(args.kv.ling33_draft.label()), None, "", "")));
    }
    if family == "lfm3" && args.draft_fp8.is_none() {
        // The launcher passes the same choice to the server: unset and auto leave the engine's default, FP8 at load.
        args.draft_fp8 = match cfg.get("SPECULATOR_FP8").map(String::as_str) {
            Some("off") => Some(false), Some("on") => Some(true), Some("auto") | Some("") | None => None,
            _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
        };
    }
    if family == "ergo" && args.draft_fp8.is_none() {
        // SPECULATOR_FP8 (#598): unset, auto and on store the drafter body in FP8; off keeps BF16.
        args.draft_fp8 = match cfg.get("SPECULATOR_FP8").map(String::as_str) {
            Some("off") => Some(false), Some("on") | Some("auto") | Some("") | None => Some(true),
            _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
        };
    }
    if family == "kimi_k3" {
        if args.draft_fp8.is_none() {
            args.draft_fp8 = match cfg.get("SPECULATOR_FP8").map(String::as_str) {
                Some("on") => Some(true), Some("off") => Some(false), None | Some("") | Some("auto") => None,
                _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
            };
        }
        let native_default = args.speculator == "dspark" && kimi_qualification(args, cfg).qualified();
        let fp8 = defaults::selected(args.draft_fp8, None,
            args.speculator == "dflash2" || native_default,
            "FP8 for content-paired K3.1 block DSpark in every view and explicit Kimi DFlash2");
        args.draft_fp8 = Some(fp8.value);
        resolved.insert("draft_fp8".into(), setting(fp8));
        // The records this plan sizes: the launcher checks serve gets these values and no others.
        // Default FP8 leaves them out so existing FP8/default plan JSON is unchanged. When the
        // final resolved drafter is off, no drafter ring is sized so draft_kv_cache is omitted.
        if args.kv.mla != cuteafd_core::MlaKvLayout::Fp8 {
            resolved.insert("mla_kv_cache".into(), setting(defaults::selected(Some(args.kv.mla.label()), None, "", "")));
        }
        if args.speculator != "off" {
            let draft_kv = kimi_qualification(args, cfg).draft_kv;
            if draft_kv != "fp8" {
                resolved.insert("draft_kv_cache".into(), setting(defaults::selected(Some(draft_kv), None, "", "")));
            }
        }
    }
    if family == "qwen4" {
        let explicit = args.explicit_settings.contains("native_mtp_layers").then_some(args.native_mtp_layers);
        let configured = cfg.get("SPECULATOR_DEPTH").filter(|value| !value.is_empty())
            .map(|value| value.parse().context("SPECULATOR_DEPTH")).transpose()?;
        let enabled = matches!(args.speculator.as_str(), "auto" | "mtp");
        let depth = defaults::selected(explicit, configured, if enabled { 3 } else { 0 },
            "three recursive Qwen drafts when native MTP is selected; zero when disabled");
        args.native_mtp_layers = depth.value;
        resolved.insert("native_mtp_layers".into(), setting(depth));
    }
    if family == "qwen4_moe" {
        let depth = if args.speculator == "mtp" {
            let explicit = args.explicit_settings.contains("native_mtp_layers")
                .then_some(clamp_qwen4_moe_mtp_depth(args.native_mtp_layers));
            let configured = cfg.get("SPECULATOR_DEPTH").filter(|value| !value.is_empty())
                .map(|value| value.parse::<usize>().context("SPECULATOR_DEPTH").map(clamp_qwen4_moe_mtp_depth)).transpose()?;
            let resolved_depth = defaults::selected(explicit, configured, 3,
                "three recursive Qwen4 MoE drafts when native MTP is explicitly selected; zero when disabled");
            if resolved_depth.value == 0 {
                args.speculator = "off".into();
            }
            resolved_depth
        } else {
            defaults::selected(None, None, 0,
                "zero when Qwen4 MoE native MTP is disabled")
        };
        args.native_mtp_layers = depth.value;
        resolved.insert("native_mtp_layers".into(), setting(depth));
    }
    if family == "mimo_v2" {
        let configured = match cfg.get("SPECULATOR_FP8").map(String::as_str) {
            Some("on" | "auto") => Some(true), Some("off") => Some(false), None | Some("") => None,
            _ => anyhow::bail!("SPECULATOR_FP8 must be auto, on or off"),
        };
        let fp8 = defaults::selected(args.draft_fp8.or(args.mimo_draft_bf16.then_some(false)),
            configured, true, "FP8 MiMo DFlash body for unset/auto/on; off keeps BF16");
        args.draft_fp8 = Some(fp8.value);
        args.mimo_draft_bf16 = !fp8.value;
        resolved.insert("draft_fp8".into(), setting(fp8));
        let depth = defaults::mimo_mtp_depth((args.explicit_settings.contains("native_mtp_layers")).then_some(args.native_mtp_layers),
            cfg.get("SPECULATOR_DEPTH").filter(|v| !v.is_empty()).map(|v| v.parse().context("SPECULATOR_DEPTH")).transpose()?, args.speculator == "mtp");
        args.native_mtp_layers = depth.value;
        resolved.insert("native_mtp_layers".into(), setting(depth));
    }
    if let Some(mtp) = cuteafd_loader::plan::family_registry::by_id(family)
        .and_then(|entry| entry.native_mtp())
        .filter(|mtp| mtp.record_resolved_setting)
    {
        let depth = if args.speculator == "mtp" {
            let explicit = args.explicit_settings.contains("native_mtp_layers").then_some(args.native_mtp_layers);
            let configured = cfg.get("SPECULATOR_DEPTH").filter(|value| !value.is_empty())
                .map(|value| value.parse::<usize>().context("SPECULATOR_DEPTH")).transpose()?;
            defaults::selected(explicit, configured, mtp.default_depth, mtp.enabled_reason)
        } else {
            defaults::selected(None, None, 0, mtp.disabled_reason)
        };
        args.native_mtp_layers = depth.value;
        resolved.insert("native_mtp_layers".into(), setting(depth));
    }
    Ok(resolved)
}

fn resolved_output(mut value: serde_json::Value, args: &PlanArgs, mut settings: ResolvedSettings,
    cfg: &std::collections::BTreeMap<String, String>, replay_explicit: Option<crate::cli::PlanReplayRecords>) -> serde_json::Value {
    value["spark_memory_measurements"] = if let Some(bytes) = args.memory.spark_memory_cap {
        serde_json::json!({"source": "explicit --spark-memory-cap", "bytes": bytes})
    } else { args.spark_memory_samples.as_deref()
        .and_then(|text| serde_json::from_str(text).ok())
        .unwrap_or_else(|| serde_json::json!({"source": if configured_spark_hosts(cfg).is_empty() || configured_spark_hosts(cfg).iter().any(|host| host.starts_with("REPLACE-ME")) { "simulated canonical inventory" } else { "checked-in per-host idle MemAvailable inventory" },
            "inventory": serde_json::from_str::<serde_json::Value>(cuteafd_loader_placement::serving_capacity::spark_memory::INVENTORY).expect("inventory")})) };
    if value.get("family").and_then(serde_json::Value::as_str) == Some("glm5_flash") {
        let report = value.get("report").unwrap_or(&value);
        let sparks = report.get("spark_expert_world").and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| report.get("spark_ranks").and_then(serde_json::Value::as_u64).unwrap_or(0));
        let spelling = |v: crate::cli::PlanReplayRecords| match v { crate::cli::PlanReplayRecords::Auto => "auto", crate::cli::PlanReplayRecords::Own => "own", crate::cli::PlanReplayRecords::Shared => "shared" };
        let mut replay = cuteafd_core::launch_settings::glmf_replay_records(replay_explicit.map(spelling),
            cfg.get("GLM5_FLASH_REPLAY_RECORDS").map(String::as_str), args.rtx,
            args.pool_tokens.filter(|&n| n > 0).is_none(), sparks > 0);
        if let Some(actual) = report.get("replay_records").and_then(serde_json::Value::as_str) { replay.value = actual.into(); }
        settings.insert("replay_records".into(), setting(replay));
    }
    value["resolved_settings"] = serde_json::to_value(settings).expect("settings serialization");
    let report = value.get("report").unwrap_or(&value);
    let owner_items = report.pointer("/memory_layout/devices").and_then(serde_json::Value::as_array)
        .into_iter().flatten().map(|device| serde_json::json!({
            "kind": device["kind"], "index": device["index"],
            "owners": device["items"].as_array().into_iter().flatten()
                .filter(|item| item["category"] == "runtime" || item["category"] == "reserved")
                .cloned().collect::<Vec<_>>() })).collect::<Vec<_>>();
    value["planning_inputs"] = serde_json::json!({
        "device_capacity_bytes": coordinator_bytes(args),
        "device_capacity_source": if args.memory.policy().gpu_cap.is_some() { "explicit: --gpu-memory-cap" } else { "simulated: RTX PRO 6000 CUDA total" },
        "measured_owners": "planner estimates; no live CUDA/context or fabric probe",
        "runtime_owner_items": owner_items,
        "typical_card_baseline_beyond_tables_bytes": cuteafd_loader_placement::placement::reserve::untabled_baseline(
            report.get("family").and_then(serde_json::Value::as_str).unwrap_or("")),
        "physical_sms": args.physical_sms,
    });
    value
}

/// What the plan's launch decodes with. The launcher passes the value to the server, so that both run what was priced,
/// and prints the reason for 16 bits.
fn exl3_decode_setting(args: &PlanArgs, decision: &cuteafd_loader_placement::plan::fitq_decode::Decision)
    -> cuteafd_core::launch_settings::Resolved<String> {
    use cuteafd_loader_placement::plan::{fitq_decode::Request, fitq_prefill::Mode};
    let Request { core, routed } = args.fitq_decode;
    let explicit = ![core, routed].contains(&Mode::Auto);
    let value = decision.decode.to_string();
    cuteafd_core::launch_settings::selected(explicit.then(|| value.clone()), None, value, &decision.rule())
}

fn settings_only_output(
    family: &str,
    args: &PlanArgs,
    settings: ResolvedSettings,
    cfg: &std::collections::BTreeMap<String, String>,
    replay_explicit: Option<crate::cli::PlanReplayRecords>,
) -> serde_json::Value {
    let mut output = resolved_output(serde_json::json!({"family": family}), args, settings, cfg, replay_explicit);
    output["speculator"] = serde_json::json!(args.speculator);
    output["default_drafter"] = serde_json::json!(match (family, args.kimi_k3_target) {
        ("kimi_k3", true) => cuteafd_core::launch_settings::KIMI_K3_DFLASH2,
        ("kimi_k3", false) => cuteafd_core::launch_settings::KIMI_K31_DSPARK,
        ("qwen4_moe", _) => cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID,
        ("muse_glimmer", _) => crate::families::muse_glimmer::draft::DEFAULT_DRAFTER_MODEL,
        _ => GLMF_DEFAULT_DRAFTER });
    if family == "qwen4_moe" {
        output["default_drafter_revision"] = serde_json::json!(
            cuteafd_loader_qwen4::families::qwen4::draft_prefix::REVISION
        );
    }
    if family == "muse_glimmer" {
        output["default_drafter_revision"] = serde_json::json!(
            crate::families::muse_glimmer::draft::DEFAULT_DRAFTER_REVISION
        );
    }
    if family == "kimi_k3" {
        if args.speculator != "off" {
            output["draft_kv_cache"] = serde_json::json!(kimi_qualification(args, cfg).draft_kv);
        }
        output["default_drafter_revision"] = serde_json::json!(if args.kimi_k3_target {
            cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION } else { cuteafd_core::launch_settings::KIMI_K31_DSPARK_REVISION });
    }
    output
}

fn print_settings(value: &serde_json::Value) {
    if let Some(settings) = value["resolved_settings"].as_object() {
        println!("\nresolved launch settings");
        for (name, resolved) in settings { println!("  {name}: {} ({})", resolved["value"], resolved["provenance"].as_str().unwrap_or("")); }
    }
    println!("planning inputs: {}", value["planning_inputs"]);
}

fn resolve_config(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    let get = |key: &str| cfg.get(key).filter(|v| !v.is_empty());
    macro_rules! configured {
        ($field:ident, $key:literal) => {
            if !args.explicit_settings.contains(stringify!($field)) {
                if let Some(value) = get($key) { args.$field = value.parse().with_context(|| $key)?; }
            }
        };
    }
    if !args.explicit_settings.contains("rtx") {
        if let Some(value) = get("RTX_GPUS").filter(|v| *v != "auto") { args.rtx = value.parse().context("RTX_GPUS")?; }
    }
    configured!(attention_placement, "ATTENTION_PLACEMENT");
    configured!(concurrency, "CONCURRENCY");
    if args.embedding_placement.is_none() {
        if let Some(value) = get("EMBEDDING") {
            args.embedding_placement = Some(clap::ValueEnum::from_str(value, false)
                .map_err(|_| anyhow::anyhow!("EMBEDDING must be host or gpu"))?);
        }
    }
    configured!(draft_context_window, "DRAFT_CONTEXT_WINDOW");
    configured!(prefill_waves, "PREFILL_WAVES");
    if args.decode_lanes.is_none() {
        args.decode_lanes = get("DECODE_LANES").map(|v| v.parse().context("DECODE_LANES")).transpose()?;
    }
    if !args.explicit_settings.contains("decode_rows") {
        if let Some(value) = get("DECODE_ROWS") {
            args.decode_rows = value.parse()
                .map_err(|error| anyhow::anyhow!("DECODE_ROWS: {error}"))?;
        }
    }
    if args.draft_length.is_none() {
        args.draft_length = get("DRAFT_LENGTH").filter(|v| *v != "auto")
            .map(|v| v.parse().context("DRAFT_LENGTH")).transpose()?;
    }
    if !args.explicit_settings.contains("prefill_packing") {
        if let Some(value) = get("PREFILL_PACKING") {
            args.prefill_packing = clap::ValueEnum::from_str(value, false).map_err(anyhow::Error::msg)?;
        }
    }
    if !args.explicit_settings.contains("decode_graphs") {
        if let Some(value) = get("DECODE_GRAPHS") {
            anyhow::ensure!(matches!(value.as_str(), "on" | "off" | "auto"), "DECODE_GRAPHS must be on or off");
            args.decode_graphs = value.clone(); // Which family takes auto: `resolve_family_config`.
        }
    }
    if !args.explicit_settings.contains("decode_graph_buckets") {
        if let Some(value) = get("DECODE_GRAPH_BUCKETS") {
            args.decode_graph_buckets = <crate::shared::decode_graph::DecodeGraphBuckets as clap::ValueEnum>::from_str(value, false)
                .map_err(|_| anyhow::anyhow!("DECODE_GRAPH_BUCKETS must be auto, on, or off"))?;
        }
    }
    if !args.explicit_settings.contains("fp8_prefill") {
        if let Some(value) = get("FP8_PREFILL") { args.fp8_prefill = value.parse().map_err(anyhow::Error::msg)?; }
    }
    if !args.explicit_settings.contains("fitq_prefill") {
        if let Some(value) = get("EXL3_PREFILL") { args.fitq_prefill = value.parse().map_err(anyhow::Error::msg)?; }
    }
    if !args.explicit_settings.contains("fitq_decode") {
        if let Some(value) = get("EXL3_DECODE") { args.fitq_decode = value.parse().map_err(anyhow::Error::msg)?; }
    }
    if args.memory.spark_memory_cap.is_none() {
        args.memory.spark_memory_cap = get("SPARK_MEMORY_CAP").map(|v| v.parse::<cuteafd_core::memory_policy::Size>().map(|v| v.0)).transpose()?;
    }
    if args.memory.gpu_memory_cap.is_none() {
        args.memory.gpu_memory_cap = get("GPU_MEMORY_CAP").map(|v| v.parse::<cuteafd_core::memory_policy::Size>().map(|v| v.0)).transpose()?;
    }
    if args.pool_tokens.is_none() { args.pool_tokens = get("POOL_TOKENS").filter(|v| *v != "auto").map(|v| v.parse().context("POOL_TOKENS")).transpose()?; }
    if let Some(value) = get("ERGO_EXPERT_ACTIVATIONS") {
        // The launch key the serve path receives as CUTEAFD_ERGO_EXPERT_ACTIVATIONS;
        // an explicit --ergo-expert-activations that differs is refused.
        cuteafd_ffi::ergo::set_expert_activations(value.parse().context("ERGO_EXPERT_ACTIVATIONS")?)?;
    }
    if let Some(value) = get("ERGO_EXPERT_INPUT") {
        cuteafd_core::set_ergo_expert_input(value.parse().map_err(anyhow::Error::msg).context("ERGO_EXPERT_INPUT")?)
            .map_err(anyhow::Error::msg)?;
    }
    if let Some(value) = get("ERGO_SPARK_EXL3") {
        cuteafd_core::set_ergo_spark_exl3_mode(value.parse().map_err(anyhow::Error::msg).context("ERGO_SPARK_EXL3")?)
            .map_err(anyhow::Error::msg)?;
    }
    if args.chat_template_from.is_none() { args.chat_template_from = get("CHAT_TEMPLATE_FROM").cloned(); }
    if !args.explicit_settings.contains("attention_precision") {
        if let Some(value) = get("ATTENTION_PRECISION") { args.attention.attention_precision = value.parse()?; }
    }
    if !args.explicit_settings.contains("core_view") {
        if let Some(value) = get("CORE_VIEW") { args.attention.core_view = value.parse()?; }
    }
    if !args.explicit_settings.contains("fitq2_native_non128") {
        if let Some(value) = get("FITQ2_NATIVE_NON128") {
            args.attention.fitq2_native_non128 =
                crate::cli::parse_fitq2_native_non128(value).map_err(anyhow::Error::msg)?;
        }
    }
    if !args.explicit_settings.contains("vision") { if let Some(value) = get("VISION") { args.vision = value.parse().map_err(anyhow::Error::msg)?; } }
    resolve_plan_audio_config(args, cfg)?;
    if let (None, Some(mib)) = (args.prefix_cache_mark_mib, get("PREFIX_CACHE_MARK_MIB")) {
        args.prefix_cache_mark_mib = Some(mib.parse().context("PREFIX_CACHE_MARK_MIB is a number of MiB")?);
    }
    if !args.explicit_settings.contains("prefix_draft") {
        if let Some(value) = get("PREFIX_DRAFT") { args.prefix_draft = value.parse().map_err(|error| anyhow::anyhow!("PREFIX_DRAFT: {error}"))?; }
    }
    if !args.explicit_settings.contains("host_cache_bytes") {
        if let Some(value) = get("HOST_CACHE_BYTES") { args.host_cache_bytes = value.parse().map_err(anyhow::Error::msg)?; }
    }
    if !args.explicit_settings.contains("host_cache_placement") {
        if let Some(value) = get("HOST_CACHE_PLACEMENT") {
            args.host_cache_placement = clap::ValueEnum::from_str(value, false)
                .map_err(|_| anyhow::anyhow!("HOST_CACHE_PLACEMENT must be auto, local or spark"))?;
        }
    }
    if !args.explicit_settings.contains("kv_tier") {
        if let Some(value) = get("KV_TIER") {
            args.kv_tier = clap::ValueEnum::from_str(value, false)
                .map_err(|_| anyhow::anyhow!("KV_TIER must be off, spark, spark-ddr5, or host-ddr5"))?;
        }
    }
    if !args.explicit_settings.contains("engram_placement") {
        if let Some(value) = get("ENGRAM_PLACEMENT") {
            args.engram_placement = clap::ValueEnum::from_str(value, false)
                .map_err(|_| anyhow::anyhow!("ENGRAM_PLACEMENT must be auto, local or spark"))?;
        }
    }
    if !args.explicit_settings.contains("engram_warm") {
        if let Some(value) = get("ENGRAM_WARM") {
            anyhow::ensure!(matches!(value.as_str(), "on" | "off"), "ENGRAM_WARM must be on or off");
            args.engram_warm = value == "on";
        }
    }
    if args.rtx_expert_layers.is_none() { args.rtx_expert_layers = get("RTX_EXPERT_LAYERS").filter(|v| *v != "auto").map(|v| v.parse().map_err(anyhow::Error::msg)).transpose()?; }
    if !args.explicit_settings.contains("expert_swap_boundary") {
        if let Some(value) = get("EXPERT_SWAP_BOUNDARY") {
            let parsed: cuteafd_core::expert_cache::ExpertSwapBoundary = value.parse()?;
            args.expert_swap_boundary = parsed;
        }
    }
    if !args.explicit_settings.contains("expert_prefill_on_card") {
        if let Some(value) = get("EXPERT_PREFILL_ON_CARD") {
            args.expert_prefill_on_card = value.parse()?;
        }
    }
    Ok(())
}

fn resolve_plan_audio_config(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    if !args.explicit_settings.contains("audio") {
        if let Some(value) = cfg.get("AUDIO").filter(|value| !value.is_empty()) {
            args.audio = value.parse().map_err(|error| anyhow::anyhow!("AUDIO: {error}"))?;
        }
    }
    Ok(())
}

/// The physical KV layouts a plan charges: each family's default until
/// [`resolve_kv_config`] resolves the launch's KV cache keys for the detected family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanKv {
    pub(crate) lfm3: cuteafd_loader_lfm3::families::lfm3::cache::KvFormats,
    pub(crate) mla: cuteafd_core::MlaKvLayout,
    pub(crate) ernie_mla: cuteafd_core::MlaKvLayout,
    pub(crate) ernie_draft: cuteafd_core::DsparkRingKvLayout,
    pub(crate) qwen: cuteafd_core::GqaRowServingLayout,
    pub(crate) dense_qwen: cuteafd_core::GqaRowServingLayout,
    pub(crate) dense_qwen_draft: cuteafd_core::GqaPlaneKvLayout,
    pub(crate) minimax: cuteafd_ffi::minimax_m3::KvLayout,
    pub(crate) minimax_draft: cuteafd_core::GqaPlaneKvLayout,
    pub(crate) ml4_draft: cuteafd_core::MlaKvLayout,
    pub(crate) ling33_draft: cuteafd_core::MlaKvLayout,
    pub(crate) kimi_mla_draft: cuteafd_core::MlaKvLayout,
    pub(crate) hy4_flash: cuteafd_loader_hy4::families::hy4_flash::records::KvFormats,
    pub(crate) step5: cuteafd_loader_step5::serving_capacity::step5::Step5KvFormats,
    pub(crate) nemochonk: cuteafd_loader_placement::family_options::NemoChonkKvFormats,
    pub(crate) inkling_swa: cuteafd_core::GqaRowServingLayout,
    pub(crate) inkling: cuteafd_core::GqaRowServingLayout,
    pub(crate) glimmer: cuteafd_loader_placement::family_options::MuseKvFormats,
    pub(crate) muse: cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats,
    pub(crate) ergo: cuteafd_loader_ergo::families::ergo::cache::ErgoKvFormats,
    pub(crate) ergo_draft: cuteafd_core::GqaPlaneKvLayout,
    pub(crate) windowed_draft: Option<cuteafd_core::WindowedPlaneKvLayout>,
    pub(crate) mimo_draft: cuteafd_core::WindowedPlaneKvLayout,
    pub(crate) mimo: cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats,
}

impl Default for PlanKv {
    fn default() -> Self {
        let layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        Self { lfm3: Default::default(), mla: layout.mla_kv, ernie_mla: layout.ernie_mla_kv, ernie_draft: layout.ernie_draft_kv, qwen: layout.qwen_kv, dense_qwen: layout.dense_qwen_kv,
            dense_qwen_draft: layout.dense_qwen_draft_kv_format(), minimax: layout.minimax_kv, minimax_draft: layout.minimax_draft_kv,
            ml4_draft: layout.ml4_draft_kv, ling33_draft: layout.ling33_draft_kv, kimi_mla_draft: layout.kimi_mla_draft_kv, hy4_flash: layout.hy4_flash_kv,
            step5: layout.step5_kv,
            nemochonk: layout.nemochonk_kv,
            inkling_swa: layout.inkling_swa_kv, inkling: layout.inkling_kv, muse: layout.muse_kv,
            glimmer: layout.glimmer_kv,
            ergo: layout.ergo_kv,
            ergo_draft: layout.ergo_draft_kv,
            windowed_draft: layout.windowed_draft_kv,
            mimo_draft: layout.mimo_draft_kv,
            mimo: cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats { full: layout.mimo_full_kv, sliding: layout.mimo_swa_kv } }
    }
}

const MLA_KV_CACHE: &str = "MLA_KV_CACHE";
const GQA_KV_CACHE: &str = "GQA_KV_CACHE";
const SWA_KV_CACHE: &str = "SWA_KV_CACHE";
const DRAFT_KV_CACHE: &str = "DRAFT_KV_CACHE";

/// The KV cache keys `family` reads, one per kind of cache it stores (MLA layers,
/// full-attention GQA layers, main-model sliding-window layers, a drafter ring with a
/// launch-selected format). scripts/lib/family-keys.sh (`family_kv_caches`) and
/// docs/options.md list the same keys and values.
fn kv_cache_keys(family: &str) -> &'static [&'static str] {
    match family {
        "glm5" | "glm5_flash" | "glm54" | "mistral_large4" | "kimi_k3" | "ernie55_flash" => &[MLA_KV_CACHE, DRAFT_KV_CACHE],
        "hy4" => &[MLA_KV_CACHE],
        "ling33" => &[MLA_KV_CACHE, DRAFT_KV_CACHE],
        "hy4_flash" => &[MLA_KV_CACHE, SWA_KV_CACHE],
        "qwen4" => &[GQA_KV_CACHE],
        "qwen4_moe" | "qwen3_5" | "minimax_m3" | "nemochonk" => &[GQA_KV_CACHE, DRAFT_KV_CACHE],
        "step5" => &[GQA_KV_CACHE, SWA_KV_CACHE],
        "lfm3" => &[GQA_KV_CACHE, SWA_KV_CACHE, DRAFT_KV_CACHE],
        "ergo" => &[GQA_KV_CACHE, SWA_KV_CACHE, DRAFT_KV_CACHE],
        "muse_spark" | "muse_glimmer" | "inkling2" | "inkling2_mini" | "mimo_v2" => &[GQA_KV_CACHE, SWA_KV_CACHE, DRAFT_KV_CACHE],
        _ => &[],
    }
}

/// An explicit planner flag wins over the configuration key.
fn kv_choice<T: std::str::FromStr<Err = cuteafd_core::KvFormatError>>(explicit: Option<T>, key: &str,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<Option<T>> {
    match explicit {
        Some(choice) => Ok(Some(choice)),
        None => cfg.get(key).filter(|v| !v.is_empty()).map(|v| v.parse().with_context(|| format!("{key}={v}"))).transpose(),
    }
}

/// A cache whose format the family's kernels fix accepts only that format spelled out.
fn fixed_kv<T: PartialEq + std::fmt::Display>(family: &str, key: &str, named: Option<T>, fixed: T) -> Result<()> {
    match named {
        Some(named) if named != fixed => anyhow::bail!("{key}={named}: {family} stores {fixed} only"),
        _ => Ok(()),
    }
}

/// The per-lane K2 serving switches the KV resolver reads (`glm`: GLM 5.3 and ML4, its drafter
/// included; GLM Flash reads its own `GLM_FLASH_K2_MLA_KV_SERVING` through
/// `MlaKvLayout::glm_flash`); tests pass either side.
#[derive(Debug, Clone, Copy)]
struct K2Serving { glm: bool, kimi: bool, hy4: bool, hy4_flash: bool }

impl K2Serving {
    const BUILD: Self = Self { glm: cuteafd_core::K2_MLA_KV_SERVING, kimi: cuteafd_core::KIMI_K2_MLA_KV_SERVING, hy4: cuteafd_core::HY4_K2_MLA_KV_SERVING,
        hy4_flash: cuteafd_core::HY4_FLASH_K2_MLA_KV_SERVING };
}

/// The four KV cache keys as serve reads them for `family`, resolved to its physical
/// layouts. A key for a kind of cache the family does not store, a value no layout of
/// that kind stores, or a non-default value for a fixed cache is refused, never ignored.
fn resolve_kv_config(args: &mut PlanArgs, family: &str, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    resolve_kv_config_with(args, family, cfg, K2Serving::BUILD)
}

/// [`resolve_kv_config`] with the K2 switches given.
fn effective_rtx_sparks(args: &PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> (usize, usize) {
    let effective_rtx = if args.explicit_settings.contains("rtx") {
        args.rtx
    } else {
        cfg.get("RTX_GPUS").filter(|v| !v.is_empty() && *v != "auto")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(args.rtx)
    };
    let effective_sparks = if args.explicit_settings.contains("spark_ranks") {
        args.spark_ranks.unwrap_or(0)
    } else {
        let host_count = cfg.get("SPARK_HOSTS")
            .filter(|v| !v.trim().is_empty())
            .map(|v| v.split(',').filter(|h| !h.trim().is_empty()).count());
        cfg.get("SPARK_COUNT").filter(|v| !v.is_empty() && *v != "auto")
            .and_then(|v| v.parse::<usize>().ok())
            .or(host_count)
            .or(args.spark_ranks)
            .unwrap_or(0)
    };
    (effective_rtx, effective_sparks)
}

fn resolve_kv_config_with(args: &mut PlanArgs, family: &str, cfg: &std::collections::BTreeMap<String, String>,
    serving: K2Serving) -> Result<()> {
    use cuteafd_core::{KvPrecision, PhysicalKvLayout};
    // The launcher refuses an unknown key whatever its value (an empty `KV_CACHE=` too); a
    // direct planner config must too, rather than plan the family default as if no KV cache
    // had been named.
    anyhow::ensure!(cfg.get("KV_CACHE").is_none(), "unknown configuration key KV_CACHE \
        (KV caches are set with {MLA_KV_CACHE}, {GQA_KV_CACHE}, {SWA_KV_CACHE}, {DRAFT_KV_CACHE})");
    let set = cuteafd_core::KvFormatSet {
        mla: kv_choice(args.mla_kv_cache, MLA_KV_CACHE, cfg)?,
        gqa: kv_choice(args.gqa_kv_cache, GQA_KV_CACHE, cfg)?,
        swa: kv_choice(args.swa_kv_cache, SWA_KV_CACHE, cfg)?,
        // Drafter rings resolve through `args.draft_kv_cache` (resolve_draft_kv_config).
        draft: None,
    };
    let draft_choice = named_draft_kv(args, cfg);
    let draft = draft_choice.is_some();
    let keys = kv_cache_keys(family);
    for (key, named, kind) in [(MLA_KV_CACHE, set.mla.is_some(), "MLA"), (GQA_KV_CACHE, set.gqa.is_some(), "full-attention GQA"),
        (SWA_KV_CACHE, set.swa.is_some(), "sliding-window"), (DRAFT_KV_CACHE, draft, "selectable drafter")] {
        anyhow::ensure!(!named || keys.contains(&key), "{key} does not apply to {family}: it has no {kind} cache \
            this key selects (its KV cache keys: {})",
            if keys.is_empty() { "none".to_string() } else { keys.join(", ") });
    }
    let (effective_rtx, effective_sparks) = effective_rtx_sparks(args, cfg);
    let dense_qwen_public_i4mr = family == "qwen3_5"
        && effective_rtx == 1
        && set.gqa == Some(cuteafd_core::GqaKvFormat::uniform(KvPrecision::I4mr));
    let qwen4_moe_public_i4mr = family == "qwen4_moe"
        && cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
            effective_rtx,
            effective_sparks,
            cuteafd_core::GqaRowServingLayout::I4mr,
        )
        && set.gqa == Some(cuteafd_core::GqaKvFormat::uniform(KvPrecision::I4mr));
    let p3d_set = if dense_qwen_public_i4mr || qwen4_moe_public_i4mr {
        cuteafd_core::KvFormatSet { gqa: None, ..set }
    } else {
        set
    };
    if let Err(error) = cuteafd_core::require_p3c_kv_serving(family, &set, draft_choice)
        .and_then(|()| cuteafd_core::require_p3d_kv_serving(family, &p3d_set, draft_choice))
    {
        return match error {
            cuteafd_core::KvFormatError::Unknown(_) | cuteafd_core::KvFormatError::Single(_) => {
                Err(anyhow::Error::new(error)).with_context(|| format!("{family} {DRAFT_KV_CACHE}"))
            }
            _ => Err(error.into()),
        };
    }
    // Every refusal names the family and the values it was given (canonical spelling).
    let named = [(MLA_KV_CACHE, set.mla.map(|f| f.to_string())), (GQA_KV_CACHE, set.gqa.map(|f| f.to_string())),
        (SWA_KV_CACHE, set.swa.map(|p| p.to_string()))].into_iter()
        .filter_map(|(key, value)| value.map(|value| format!("{key}={value}"))).collect::<Vec<_>>().join(" ");
    let effective_attention = if args.explicit_settings.contains("attention_placement") || args.attention_placement != "auto" {
        args.attention_placement.clone()
    } else {
        cfg.get("ATTENTION_PLACEMENT").filter(|v| !v.is_empty()).cloned().unwrap_or_else(|| args.attention_placement.clone())
    };
    cuteafd_core::spark_reply::requested().require_family(family).map_err(anyhow::Error::msg)?;
    cuteafd_core::spark_reply::requested_transform().unwrap_or_default().admit(Some(family), cuteafd_core::spark_reply::requested())?;
    let kv = &mut args.kv;
    (|| -> Result<()> {
        match family {
            // GLM 5.3 and Mistral Large 4 latent records: FP8 (default), BF16 and the K1 integer
            // records (`i8`, `i8:i8`, `i4`, `i4:i8`; ML4 NoPE owners store the latent alone), the
            // non-FP8 records refused until this build serves the K2 records, and the BMS pages
            // (`i4m`, `i4m:i8`), which the launch refuses while their kernels are not exported.
            "glm5" | "mistral_large4" => kv.mla = set.mla_with_bms(cuteafd_core::MlaKvLayout::Fp8)?.glm_with(family, serving.glm)?,
            // GLM Flash records are NoPE: a RoPE component names a part they do not store.
            "glm5_flash" => kv.mla = set.mla.map(|f| f.nope().and_then(cuteafd_core::MlaKvLayout::resolve_with_bms))
                .transpose()?.unwrap_or(cuteafd_core::MlaKvLayout::Fp8).glm_flash()?,
            // Also BMS pages (`i4m`, `i4m:i8`, #1206): one RTX without graphs, which the plan itself checks.
            "glm54" => kv.mla = set.mla_with_bms(cuteafd_core::MlaKvLayout::Fp8)?,
            // The six ERNIE MLA-DSA layers share this record. HCA has no format key.
            "ernie55_flash" => kv.ernie_mla = cuteafd_loader_ernie55_flash::families::ernie55_flash::KvFormats::resolve(&set)?.mla,
            // Kimi K3 / K3.1 and Hy4 serve BF16/FP8 records (FP8 default) and their opt-in K1
            // integer records (`i8`, `i8:i8`, `i4`, `i4:i8`) when their lane serving switch is on.
            "kimi_k3" => kv.mla = set.mla(kv.mla)?.k2_int_with(family, serving.kimi)?,
            // Hy4 also serves BMS pages (`i4m`, `i4m:i8`, #421); a launch needs the BMS programs.
            "hy4" => {
                let layout = set.mla_with_bms(kv.mla)?;
                kv.mla = if layout.is_bms() && serving.hy4 { layout.hy4()? } else { layout.k2_int_with(family, serving.hy4)? };
            }
            // Ling-3.3's MLA layers store FP8 records by default, BF16, K1 integer records, or BMS pages.
            "ling33" => kv.mla = set.mla_with_bms(cuteafd_core::MlaKvLayout::Fp8)?,
            "hy4_flash" => {
                let default_formats = if serving.hy4_flash {
                    kv.hy4_flash
                } else {
                    cuteafd_loader_hy4::families::hy4_flash::records::KvFormats {
                        dsa: cuteafd_core::MlaKvLayout::Fp8,
                        swa: cuteafd_core::MlaKvLayout::Fp8,
                    }
                };
                let formats = cuteafd_loader_hy4::families::hy4_flash::records::KvFormats::resolve(
                    set.mla_with_bms(default_formats.dsa)?,
                    set.swa.unwrap_or(default_formats.swa.format().content),
                    set.swa.is_none(),
                    serving.hy4_flash,
                )?;
                if let Some(attention) = cuteafd_loader_placement::placement::attention::parse(&effective_attention)
                    .map_err(|reason| anyhow::anyhow!("ATTENTION_PLACEMENT={effective_attention}: {reason}"))? {
                    formats.check_attention_placement(effective_rtx, attention)?;
                }
                kv.hy4_flash = formats;
            }
            "lfm3" => kv.lfm3 = cuteafd_loader_lfm3::families::lfm3::cache::KvFormats::resolve(set.gqa, set.swa)?,
            "qwen4" | "qwen4_moe" => {
                kv.qwen = if qwen4_moe_public_i4mr {
                    cuteafd_core::GqaRowServingLayout::I4mr
                } else {
                    set.gqa.map(cuteafd_core::GqaRowServingLayout::resolve_unrotated_bms).transpose()?.unwrap_or(kv.qwen)
                };
            }
            "qwen3_5" => {
                kv.dense_qwen = if dense_qwen_public_i4mr {
                    cuteafd_core::GqaRowServingLayout::I4mr
                } else {
                    set.gqa.map(cuteafd_core::GqaRowServingLayout::resolve_unrotated_bms).transpose()?.unwrap_or(kv.dense_qwen)
                };
            }
            "minimax_m3" => kv.minimax = set.gqa.map(cuteafd_ffi::minimax_m3::KvLayout::resolve).transpose()?.unwrap_or(kv.minimax),
            "step5" => {
                kv.step5 = cuteafd_loader_step5::serving_capacity::step5::Step5KvFormats::resolve(
                    kv.step5, set.gqa, set.swa)?;
            }
            "nemochonk" => {
                kv.nemochonk.dsa = cuteafd_loader_placement::family_options::NemoChonkKvFormats::resolve(
                    set.gqa, None)?.dsa;
            }
            "muse_glimmer" => {
                kv.glimmer = crate::families::muse_glimmer::serve::resolve_kv(set.gqa, set.swa)?;
            }
            "muse_spark" => {
                kv.muse = cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats::resolve(
                    kv.muse, set.gqa, set.swa)?;
            }
            "ergo" => {
                kv.ergo = cuteafd_loader_ergo::families::ergo::cache::ErgoKvFormats::resolve(
                    kv.ergo, set.gqa, set.swa)?;
            }
            "inkling2" | "inkling2_mini" => {
                kv.inkling = set.gqa.map(|format| if family == "inkling2_mini" {
                    cuteafd_core::GqaRowServingLayout::resolve_unrotated_bms(format)
                } else { cuteafd_core::GqaRowServingLayout::resolve(format) }).transpose()?.unwrap_or(kv.inkling);
                if let Some(precision) = set.swa {
                    kv.inkling_swa = cuteafd_loader_inkling2::families::inkling2::execution::swa_layout(precision)?;
                }
            }
            "mimo_v2" => {
                let full = set.mimo_full(kv.mimo.full)?;
                kv.mimo = cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats {
                    full,
                    sliding: set.mimo_swa(kv.mimo.sliding.legacy().context("MiMo settings default is not legacy")?)?.into(),
                };
            }
            _ => {}
        }
        Ok(())
    })().with_context(|| format!("{family} {named}"))?;
    match family {
        // Mistral Large 4's bundled mtp_dspark is an MLA drafter: `DRAFT_KV_CACHE` names its
        // windowed rings' latent (`fp8` default, `bf16`, `i8`; a windowed ring has no `i4`), the
        // non-FP8 records refused until this build serves them (serve and golden use the same
        // check, `MlaKvLayout::ml4_draft`). It reaches the plan through the
        // config channel or an explicit `--draft-kv-cache`.
        "mistral_large4" => {
            let precision = draft_choice.map(str::parse::<KvPrecision>).transpose()
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
            args.kv.ml4_draft = cuteafd_core::MlaKvLayout::ml4_draft_with(precision, serving.glm)
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
        }
        // The rings of Ling-3.3's drafter are windowed MLA records: `fp8`, `bf16` or `i8`, whatever the target stores.
        "ling33" => {
            let named = draft_choice.map(str::parse::<KvPrecision>).transpose()
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
            args.kv.ling33_draft = cuteafd_core::KvFormatSet { draft: named, ..Default::default() }
                .draft_mla(cuteafd_core::MlaKvLayout::Fp8, cuteafd_core::DraftRing::Windowed)
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
        }
        // FP8 is the public default/refusal. The hidden direct qualification
        // path must prove the exact linked codec and matched role manifest.
        "ernie55_flash" => {
            use cuteafd_core::DsparkRingKvLayout;
            args.kv.ernie_draft = DsparkRingKvLayout::Fp8;
            if let Some(root) = &args.ernie_draft_qualification {
                let bundle = crate::families::ernie55_flash::draft_qualification::Bundle::verify(root)?;
                if let Some(manifest) = &args.workspace_manifest {
                    anyhow::ensure!(manifest.canonicalize()? == bundle.manifest,
                        "ERNIE qualification planner requires the exact sealed workspace manifest");
                }
                args.workspace_manifest = Some(bundle.manifest);
                let set = cuteafd_core::KvFormatSet {
                    draft: draft_choice.map(str::parse::<KvPrecision>).transpose()?,
                    ..Default::default()
                };
                args.kv.ernie_draft = set.dspark_ring_with(DsparkRingKvLayout::Fp8, true)?;
            } else {
                resolve_draft_kv_config(args, family, cfg)?;
                if draft { fixed_kv(family, DRAFT_KV_CACHE, Some(args.draft_kv_cache), cuteafd_core::GqaPlaneKvLayout::Fp8)?; }
            }
        }
        // Dense Qwen external dSpark defaults to i8 (native MTP overrides unset to bf16 in resolve_speculator).
        "qwen3_5" => {
            resolve_draft_kv_config(args, family, cfg)?;
            args.kv.dense_qwen_draft = if draft { args.draft_kv_cache } else { cuteafd_core::GqaPlaneKvLayout::I8 };
        }
        // MiniMax bundled dSpark keeps its BF16 default unless explicitly selected.
        "minimax_m3" => {
            resolve_draft_kv_config(args, family, cfg)?;
            args.kv.minimax_draft = if draft { args.draft_kv_cache } else { cuteafd_core::GqaPlaneKvLayout::Bf16 };
        }
        "mimo_v2" => {
            let layout = draft_choice.map(str::parse).transpose()?
                .unwrap_or(cuteafd_core::WindowedPlaneKvLayout::I8);
            args.kv.mimo_draft = layout;
            args.kv.windowed_draft = Some(layout);
            if layout != cuteafd_core::WindowedPlaneKvLayout::I8 {
                resolve_draft_kv_config(args, family, cfg)?;
            }
        }
        // The rings of LFM3's DFlash2 drafter: `fp8` unless named, `bf16` or `i8` (a windowed ring has no `i4`).
        "lfm3" => args.kv.windowed_draft = draft_choice.map(str::parse).transpose()
            .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?,
        "muse_spark" | "muse_glimmer" | "glm54" => {
            args.kv.windowed_draft = draft_choice.map(str::parse).transpose()?;
            if args.kv.windowed_draft != Some(cuteafd_core::WindowedPlaneKvLayout::I8) {
                resolve_draft_kv_config(args, family, cfg)?;
            }
        }
        "kimi_k3" => resolve_kimi_draft_kv(args, cfg, serving.kimi)?,
        // Ergo's paged dSpark K/V: fp8 (default), bf16 or i8.
        "ergo" => {
            resolve_draft_kv_config(args, family, cfg)?;
            args.kv.ergo_draft = if draft { args.draft_kv_cache } else { cuteafd_core::GqaPlaneKvLayout::Fp8 };
        }
        // NemoChonk native MTP DSA K/V: bf16 (default), fp8 or i8.
        "nemochonk" => {
            let precision = draft_choice
                .map(str::parse::<KvPrecision>)
                .transpose()
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
            let resolved = cuteafd_loader_placement::family_options::NemoChonkKvFormats::resolve(None, precision)
                .with_context(|| format!("{family} {DRAFT_KV_CACHE}={}", draft_choice.unwrap_or_default()))?;
            args.kv.nemochonk.draft = resolved.draft;
            if draft {
                args.draft_kv_cache = resolved.draft;
            }
        }
        _ if keys.contains(&DRAFT_KV_CACHE) => resolve_draft_kv_config(args, family, cfg)?,
        _ => {}
    }
    Ok(())
}

/// Kimi's `DRAFT_KV_CACHE` names the selected drafter's ring. The GQA block dSpark (K3.1)
/// stores GQA planes (`draft_kv_cache`: `bf16`, `fp8`); the MLA DFlash2 drafters store MLA
/// records with a BF16 RoPE key (`kimi_mla_draft`): K3's has full-context and 4096-window
/// layers and K3.1's causal one 1024-window layers, so its ring is windowed (`bf16`, `fp8`,
/// `i8`; no `i4`), and `i8` waits for the Kimi K2 lane (`kimi_serving`). Which drafter runs is
/// known only once its checkpoint is read: the block dSpark refuses an integer value there.
fn resolve_kimi_draft_kv(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>,
    kimi_serving: bool) -> Result<()> {
    use cuteafd_core::{GqaPlaneKvLayout, MlaKvLayout};
    let named = named_draft_kv(args, cfg);
    let context = || format!("kimi_k3 {DRAFT_KV_CACHE}={}", named.unwrap_or_default());
    let precision = named.map(str::parse::<cuteafd_core::KvPrecision>).transpose().with_context(context)?;
    let default = match args.draft_kv_cache { GqaPlaneKvLayout::Bf16 => MlaKvLayout::Bf16, GqaPlaneKvLayout::Fp8 => MlaKvLayout::Fp8, GqaPlaneKvLayout::I8 => MlaKvLayout::I8 };
    let mla = cuteafd_core::KvFormatSet { draft: precision, ..Default::default() }
        .draft_mla(default, cuteafd_core::DraftRing::Windowed)
        .and_then(|layout| layout.k2_int_with("kimi_k3 DFlash2", kimi_serving)).with_context(context)?;
    args.kv.kimi_mla_draft = mla;
    match mla {
        MlaKvLayout::Bf16 => args.draft_kv_cache = GqaPlaneKvLayout::Bf16,
        MlaKvLayout::Fp8 => args.draft_kv_cache = GqaPlaneKvLayout::Fp8,
        // An integer MLA ring has no GQA plane: the block dSpark refuses it at placement.
        _ => {}
    }
    Ok(())
}

fn named_draft_kv<'a>(args: &PlanArgs, cfg: &'a std::collections::BTreeMap<String, String>) -> Option<&'a str> {
    args.requested_draft_kv.map(|p| p.label())
        .or_else(|| cfg.get(DRAFT_KV_CACHE).filter(|value| !value.is_empty()).map(String::as_str))
}

/// Whether what this command plans or lists includes the drafter's checkpoint: a layout, or a file list of a role
/// that loads the drafter (the coordinator, a card, the drafter itself). A Spark's file list does not.
fn needs_drafter(args: &PlanArgs) -> Result<bool> {
    Ok(if let Some(layout) = &args.file_layout {
        let hosts: std::collections::BTreeMap<String, Vec<String>> =
            cuteafd_loader_io::read_json_file(layout)?;
        let roles = if let Some(host) = &args.host {
            hosts.get(host).with_context(|| format!("host {host} is absent from {}", layout.display()))?.clone()
        } else { hosts.into_values().flatten().collect() };
        roles.iter().any(|r| matches!(r.as_str(), "coordinator" | "rtx0" | "rtx1" | "drafter"))
    } else {
        args.role.as_deref().is_none_or(|r| matches!(r, "coordinator" | "rtx0" | "rtx1" | "drafter"))
    })
}

fn resolve_draft_kv_config(args: &mut PlanArgs, family: &str, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    if let Some(value) = named_draft_kv(args, cfg) {
        args.draft_kv_cache = match family {
            "glm5" | "glm5_flash" | "minimax_m3" => cuteafd_core::GqaPlaneKvLayout::parse_float_draft(value),
            _ => cuteafd_core::parse_single_kv(value),
        }.with_context(|| format!("{family} {DRAFT_KV_CACHE}={value}"))?;
    }
    Ok(())
}

fn resolve_family_config(args: &mut PlanArgs, family: &str, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    anyhow::ensure!(args.ernie_draft_qualification.is_none() || family == "ernie55_flash",
        "private dSpark qualification bundle is valid only for ERNIE");
    let get = |key: &str| cfg.get(key).filter(|v| !v.is_empty());
    if family == "ernie55_flash" {
        anyhow::ensure!(matches!(args.vision, cuteafd_loader_plan::plan::MediaMode::Auto | cuteafd_loader_plan::plan::MediaMode::Off)
            && matches!(args.audio, cuteafd_loader_plan::plan::MediaMode::Auto | cuteafd_loader_plan::plan::MediaMode::Off),
            "ERNIE has no media execution owner");
        args.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        args.audio = cuteafd_loader_plan::plan::MediaMode::Off;
        anyhow::ensure!(args.drafter_snapshot.is_none() && get("SPECULATOR_MODEL_ID").is_none()
            && get("SPECULATOR_MODEL_REVISION").is_none(), "ERNIE uses only its bundled dSpark");
        if !args.explicit_settings.contains("prefill_span_rows") {
            if let Some(value) = get("PREFILL_SPAN_ROWS") { args.prefill_span_rows = value.parse().context("PREFILL_SPAN_ROWS")?; }
        }
    }
    if family == "deepseek_v41" {
        resolve_v41_audio(args, cfg)?;
        match cfg.get("TP2_ATTENTION").map(String::as_str) {
            None | Some("off") => {}
            Some("on") => {
                anyhow::ensure!(args.rtx == 2 && matches!(args.attention_placement.as_str(), "auto" | "heads"),
                    "TP2_ATTENTION=on requires two RTX GPUs and ATTENTION_PLACEMENT=auto or heads");
                args.attention_placement = "heads".into();
            }
            Some(_) => anyhow::bail!("TP2_ATTENTION must be on or off"),
        }
    } else {
        anyhow::ensure!(
            args.host_cache_placement != crate::shared::prefix::HostCachePlacementArg::Spark,
            "HOST_CACHE_PLACEMENT=spark is only supported for DeepSeek V4.1"
        );
        if !matches!(family, "qwen4" | "qwen4_moe" | "hy4_flash") {
            anyhow::ensure!(
                args.engram_placement == crate::cli::EngramPlacementArg::Auto
                    && !args.explicit_settings.contains("engram_placement")
                    && get("ENGRAM_PLACEMENT").is_none(),
                "ENGRAM_PLACEMENT is only supported for DeepSeek V4.1, Qwen4 Flash Next, Qwen4 MoE, and Hy4-flash"
            );
            anyhow::ensure!(
                !args.engram_warm
                    && !args.explicit_settings.contains("engram_warm")
                    && get("ENGRAM_WARM").is_none(),
                "ENGRAM_WARM is only supported for DeepSeek V4.1, Qwen4 Flash Next, Qwen4 MoE, and Hy4-flash"
            );
        }
    }
    resolve_kv_config(args, family, cfg)?;
    // Other families default to on. GLM-5.4 and Ling-3.3 do not before a run with real weights has shown the gain.
    if matches!(family, "glm54" | "ling33") && !args.explicit_settings.contains("decode_graphs") && get("DECODE_GRAPHS").is_none() { args.decode_graphs = "off".into(); }
    if args.decode_graphs == "auto" {
        anyhow::ensure!(family == "ling33", "DECODE_GRAPHS must be on or off");
        // As the launcher plans it: the server records graphs where it can, and the programs of BMS pages have none.
        args.decode_graphs = if args.kv.mla.is_bms() { "off" } else { "on" }.into();
    }
    if family == "nemochonk"
        && !args.explicit_settings.contains("host_cache_bytes")
        && get("HOST_CACHE_BYTES").is_none()
    {
        // Match run-family.sh and serve-nemochonk. Explicit auto opts into local retention.
        args.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(0);
    }
    if family == "inkling2" {
        anyhow::ensure!(!args.draft_fp8.unwrap_or(false)
            && matches!(get("SPECULATOR_FP8").map(String::as_str), None | Some("auto" | "off")),
            "Inkling SPECULATOR_FP8 must be auto or off (checkpoint-native drafter)");
    }
    let glm = matches!(family, "glm5" | "mistral_large4");
    if glm || matches!(family, "muse_glimmer" | "glm54" | "ling33") {
        anyhow::ensure!(get("PREFILL_BATCH_TOKENS").is_none(), "unused configuration key: PREFILL_BATCH_TOKENS");
        if let Some(value) = get("MEDIA_CACHE_BYTES").filter(|_| args.media_cache_bytes.is_none()) {
            args.media_cache_bytes = Some(crate::shared::prefix::parse_bytes(value).map_err(anyhow::Error::msg)?);
        }
    }
    if !args.explicit_settings.contains("prefill_rows") {
        if family == "qwen3_5" { args.prefill_rows = 4096; }
        else {
            let value = match family {
                "step5" | "deepseek_v41" => get("PREFILL_BATCH_TOKENS"),
                "mimo_v2" | "kimi_k3" | "muse_glimmer" | "muse_spark" | "minimax_m3" | "glm5" | "glm54" | "mistral_large4" => get("PREFILL_ROWS"),
                _ => get("PREFILL_ROWS").or_else(|| get("PREFILL_BATCH_TOKENS")),
            };
            if let Some(value) = value { args.prefill_rows = value.parse().context("family prefill rows")?; }
        }
    }
    if (glm || matches!(family, "glm54" | "ling33")) && !args.explicit_settings.contains("prefill_span_rows") {
        if let Some(value) = get("PREFILL_SPAN_ROWS") { args.prefill_span_rows = value.parse().context("PREFILL_SPAN_ROWS")?; }
    }
    let has_declared_mtp = cuteafd_loader::plan::family_registry::by_id(family)
        .is_some_and(|entry| entry.native_mtp().is_some());
    if (has_declared_mtp || matches!(family, "qwen4" | "qwen4_moe" | "step5"))
        && !args.explicit_settings.contains("native_mtp_layers")
    {
        if let Some(value) = get("SPECULATOR_DEPTH") { args.native_mtp_layers = value.parse().context("SPECULATOR_DEPTH")?; }
    }
    Ok(())
}

fn resolve_v41_audio(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    use cuteafd_loader_plan::plan::MediaMode;
    let configured = cfg.get("AUDIO").is_some_and(|value| !value.is_empty());
    let requested = (configured || args.explicit_settings.contains("audio") || args.audio != MediaMode::Auto)
        .then_some(args.audio);
    args.audio = cuteafd_loader_plan::plan::v41_audio(requested)?;
    Ok(())
}

fn resolve_context_tokens(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    if args.context_tokens.is_none() {
        args.context_tokens = cfg.get("MAX_CONTEXT_TOKENS").filter(|value| !value.is_empty())
            .map(|value| crate::shared::context::parse_tokens::<u64>(value)
                .map_err(|error| anyhow::anyhow!("MAX_CONTEXT_TOKENS: {error}"))).transpose()?;
    }
    Ok(())
}

fn resolve_expert_usage(args: &mut PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    let configured = match cfg.get("EXPERT_USAGE").map(String::as_str) {
        None | Some("") | Some("on") => true,
        Some("off") => false,
        Some(_) => anyhow::bail!("EXPERT_USAGE must be on or off"),
    };
    args.expert_usage = Some(args.expert_usage.unwrap_or(configured));
    Ok(())
}

fn resolve_mimo_drafter(layout: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, speculator: &str) {
    layout.mimo_drafter_disabled = speculator != "dflash2";
}

/// Whether a launch takes its dSpark from the official V4.1 checkpoint beside a FITQ 2.0 target, whose own copy is BF16.
fn drafts_from_official_v41(family: &str, speculator: &str, config: &serde_json::Value) -> bool {
    family == "deepseek_v41" && speculator == "dspark"
        && cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::is_v41_fitq2(config)
}

/// The draft tensors a launch reads from the target checkpoint of `config`.
fn draft_ownership(family: &str, speculator: &str, config: &serde_json::Value) -> cuteafd_loader_plan::plan::spec::DraftOwnership {
    use cuteafd_loader_plan::plan::spec::DraftOwnership;
    if drafts_from_official_v41(family, speculator, config) { DraftOwnership::None }
        else { DraftOwnership::selected(family, speculator) }
}

fn v41_layout(layout: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, args: &PlanArgs) {
    // Absent: the loader sizes the arena with serving's `MarkRule` once dSpark is resolved.
    layout.prefix_slots = args.prefix_slots;
    // Workers must cover both prefill and the 256-row replay bucket.
    layout.spark_capacity_rows = if args.prefill_rows == 0 { 4096 }
        else if args.prefill_rows <= 256 { 256 }
        else if args.prefill_rows <= 1024 { 1024 }
        else { 4096 };
}

fn tp2_dspark_experts(args: &PlanArgs, family: &str,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<bool> {
    let applicable = args.layout && matches!(family, "deepseek_v41" | "deepseek_v4") && args.rtx == 2 && args.speculator == "dspark";
    let enabled = args.tp2_dspark_experts || match cfg.get("TP2_DSPARK_EXPERTS").map(String::as_str) {
        None | Some("") => applicable,
        Some("off") => false,
        Some("on") => true,
        Some(_) => anyhow::bail!("TP2_DSPARK_EXPERTS must be on or off"),
    };
    anyhow::ensure!(!enabled || applicable,
        "--tp2-dspark-experts requires V4/V4.1, --layout, --rtx 2 and dSpark");
    Ok(enabled)
}

fn tp2_dflash(args: &PlanArgs, family: &str,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<bool> {
    // Spark-range plans price both GPU counts; its one-GPU column clears TP2.
    let split = args.rtx == 2 || (matches!(family, "glm5" | "glm5_flash" | "mistral_large4" | "ernie55_flash") && args.spark_range);
    let applicable = if matches!(family, "mistral_large4" | "ernie55_flash") {
        args.layout && split && args.speculator == "dspark"
    } else if family == "muse_glimmer" {
        args.layout && split && args.speculator == "dflash2"
    } else {
        let draft_compatible = if matches!(family, "hy4" | "hy4_flash") {
            args.speculator == "dfly2"
        } else {
            args.speculator == "dflash2"
        };
        crate::cli::tp2_dflash_default(family, args.layout && split, draft_compatible)
    };
    let default_on = applicable
        && family != "muse_glimmer"
        && (!matches!(family, "glm5" | "glm5_flash" | "mistral_large4") || args.drafter_gib == 0.0);
    let configured = match cfg.get("TP2_DFLASH").map(String::as_str) {
        None | Some("") => default_on,
        Some("off") => false,
        Some("on") => true,
        Some(_) => anyhow::bail!("TP2_DFLASH must be on or off"),
    };
    let enabled = if family == "kimi_k3" && args.speculator == "dflash2" {
        let requested = args.tp2_dflash.or_else(|| cfg.get("TP2_DFLASH").filter(|v| !v.is_empty()).map(|v| v == "on"));
        match &args.drafter_snapshot {
            Some(snapshot) => cuteafd_loader_kimi_k3::families::kimi_k3::draft::resolve_context_split(snapshot, requested, default_on)?,
            None => args.tp2_dflash.unwrap_or(configured),
        }
    } else { args.tp2_dflash.unwrap_or(configured) };
    anyhow::ensure!(!enabled || applicable,
        "TP2_DFLASH requires GLM 5.3/MiMo/Kimi/GLM Flash/Muse with DFlash2, Mistral Large 4/ERNIE with dSpark, or Hy4/Hy4-flash with DFly2, --layout, and --rtx 2");
    anyhow::ensure!(!enabled || !matches!(family, "glm5" | "glm5_flash" | "mistral_large4") || args.drafter_gib == 0.0,
        "TP2 DFlash requires checkpoint-derived physical owners; --drafter-gib forces whole placement");
    Ok(enabled)
}

fn validate_glmf_precision(args: &PlanArgs, family: &str) -> Result<(), PlanError> {
    use crate::families::glm5_flash::head::GlmfHeadFormat;
    if family == "glm5_flash" && args.target_head == Some(crate::shared::target_head::TargetHead::Tensor)
        && args.head_format != GlmfHeadFormat::Bf16 {
        return Err(PlanError::InvalidOption { option: "--target-head", reason: format!(
            "explicit tensor head needs --fp8-head false; the {} head has its own GEMV", args.head_format.name()) });
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn run_plan(mut args: PlanArgs) -> Result<()> {
    args.test_host_memory = Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram);
    run_plan_with_host(args)
}

#[cfg(not(test))]
pub(crate) fn run_plan(args: PlanArgs) -> Result<()> { run_plan_with_host(args) }

fn run_plan_with_host(mut args: PlanArgs) -> Result<()> {
    if args.spark_range { args.layout = true; }
    if args.deployment {
        args.layout = true;
        if let Some(value) = &args.kv_pool_size {
            value.parse::<crate::shared::memory::budget::ByteSize>()?;
        }
    }
    if args.config.is_some() {
        let cfg = launch_config(args.config.as_deref())?;
        resolve_config(&mut args, &cfg)?;
        resolve_expert_usage(&mut args, &cfg)?;
        resolve_context_tokens(&mut args, &cfg)?;
        args.available_sparks = (0..8).take_while(|rank|
            cfg.get(&format!("SPARK_{rank}_HOST")).is_some_and(|host| !host.is_empty())).count();
        if args.spark_ranks.is_none() {
            let count = cfg.get("SPARK_COUNT").filter(|v| !v.is_empty())
                .map(|v| v.parse::<usize>().context("SPARK_COUNT")).transpose()?;
            let hosts = spark_hosts_count(&cfg)?;
            anyhow::ensure!(count.zip(hosts).is_none_or(|(count, hosts)| count == hosts),
                "SPARK_HOSTS must name exactly SPARK_COUNT hosts");
            args.spark_ranks = count.or(hosts);
        }
    }
    {
        let cfg = launch_config(args.config.as_deref())?;
        if args.revision.is_none() && !PathBuf::from(&args.model).is_dir() {
            args.revision = cfg.get("MODEL_REVISION").filter(|v| !v.is_empty()).cloned();
        }
    }
    let snapshot = if PathBuf::from(&args.model).is_dir() {
        PathBuf::from(&args.model)
    } else {
        let hf_home = args.hf_home.clone().unwrap_or_else(default_hf_home);
        let resolved = match resolve_snapshot_at_revision(&args.model, Some(&hf_home), args.revision.as_deref()) {
            Ok(resolved) => resolved,
            // A stale main ref: describe the only snapshot present (serving still refuses it).
            Err(error) if args.revision.is_none() => {
                let snapshots = cuteafd_loader_io::model_cache_dir(&hf_home, &args.model).join("snapshots");
                let present: Vec<PathBuf> = std::fs::read_dir(&snapshots).map(|entries| {
                    entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect()
                }).unwrap_or_default();
                let [only] = present.as_slice() else { return Err(error) };
                eprintln!("note: {error:#}; describing {}", only.display());
                let revision = only.file_name().and_then(|n| n.to_str()).context("snapshot name")?.to_owned();
                resolve_snapshot_at_revision(&args.model, Some(&hf_home), Some(&revision))?
            }
            Err(error) => return Err(error),
        };
        resolved
            .snapshot_path
            .with_context(|| format!("no snapshot of {} under {}", args.model, hf_home.display()))?
    };
    // Settings-only reads root config.json first so non-Hy4 families never touch MC manifests or
    // weight indices; Hy4/Hy4-flash then read their selected view's config metadata below.
    let cfg = launch_config(args.config.as_deref())?;
    let view = (!args.resolve_settings_only)
        .then(|| args.attention.select(&snapshot))
        .transpose()?;
    let mut family_config = match &view {
        Some(view) => view.config()?,
        None => cuteafd_loader_placement::plan::checkpoint::read_plain_config(&snapshot)?,
    };
    let family = if args.resolve_settings_only && (family_config["model_type"] == "glm5_next"
        || family_config["architectures"].as_array().is_some_and(|a| a.iter().any(|v| v == "Glm5NextForConditionalGeneration"))) {
        "glm5_flash"
    } else if args.resolve_settings_only && family_config["model_type"].as_str().is_some_and(|v| v.starts_with("mimo")) {
        "mimo_v2"
    } else {
        config_family(&snapshot, &family_config).unwrap_or("")
    };
    resolve_family_config(&mut args, family, &cfg)?;
    if family == "qwen3_5" && args.kv.dense_qwen == cuteafd_core::GqaRowServingLayout::I4mr {
        let qwen_cfg = cuteafd_loader_qwen3_5::families::qwen3_5::Qwen35Config::from_hf(&family_config)?;
        let effective_rtx = if args.explicit_settings.contains("rtx") {
            args.rtx
        } else {
            cfg.get("RTX_GPUS").filter(|v| !v.is_empty() && *v != "auto")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(args.rtx)
        };
        let has_sparks = args.spark_ranks.is_some_and(|n| n > 0)
            || matches!(args.vision, cuteafd_loader_plan::plan::MediaMode::Spark(_));
        if has_sparks
            || !cuteafd_loader_qwen3_5::placement::families::qwen3_5::is_public_rht128_i4mr(
                &qwen_cfg, args.kv.dense_qwen, effective_rtx,
            )
        {
            cuteafd_core::require_p3d_row_serving("qwen3_5", args.kv.dense_qwen, None)?;
        }
        // `resolve_config` has already merged `DECODE_ROWS` honoring explicit CLI
        // overrides (including `--decode-rows auto`); native MTP refusal runs in
        // `resolve_speculator` once CLI/config speculator precedence is settled.
        if let Some(rows) = args.decode_rows.as_option().filter(|&rows| rows > 64) {
            anyhow::bail!("unsupported --decode-rows={rows} for qwen3_5 (supported up to 64)");
        }
    }
    if family == "qwen4_moe" && args.kv.qwen.bms_layout().is_some() {
        if args.kv.qwen == cuteafd_core::GqaRowServingLayout::I4mr {
            let (effective_rtx, effective_sparks) = effective_rtx_sparks(&args, &cfg);
            if !cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                effective_rtx, effective_sparks, args.kv.qwen,
            ) {
                cuteafd_core::require_p3d_row_serving("qwen4_moe", args.kv.qwen, None)?;
            }
        }
        if let Some(rows) = args.decode_rows.as_option().filter(|&rows| rows > 64) {
            anyhow::bail!("unsupported --decode-rows={rows} for qwen4_moe (supported up to 64)");
        }
        let buckets_on = args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On
            || (!args.explicit_settings.contains("decode_graph_buckets")
                && cfg.get("DECODE_GRAPH_BUCKETS").is_some_and(|v| v == "on"));
        anyhow::ensure!(!buckets_on, "Qwen4 BMS live decode is unqualified");
    }
    if family == "minimax_m3" {
        crate::families::minimax_m3::validate_bms_decode_rows(
            args.kv.minimax,
            args.decode_rows.as_option(),
        )?;
    }
    if family == "mimo_v2" {
        crate::families::mimo_v2::validate_bms_decode_rows(
            args.kv.mimo.full,
            args.decode_rows.as_option(),
        )?;
    }
    if args.resolve_settings_only && matches!(family, "hy4_flash" | "hy4") {
        family_config = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_config(
            &snapshot,
            args.attention.core_view,
        )?;
    }
    let requested_speculator = args.speculator.clone();
    resolve_speculator_of(&mut args, &snapshot, view.as_ref(), family, &cfg)?;
    if family == "deepseek_v41" && args.rtx == 2 {
        use cuteafd_loader_placement::families::deepseek_v41::{v41_catalog::fitq2, validate_dual_rtx_expert_layers};
        if let Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(count)) = args.rtx_expert_layers {
            let allow_zero_partial =
                args.expert_swap_boundary.is_enabled() && fitq2::is_v41_fitq2(&family_config);
            if !allow_zero_partial {
                anyhow::ensure!(count != 0 || !fitq2::is_v41_fitq2(&family_config), fitq2::TP2_REQUIRES_LOCAL);
                validate_dual_rtx_expert_layers(count)?;
            } else {
                anyhow::ensure!(count <= 40, "dual RTX expert layers must be 0..=40");
            }
        }
    }
    validate_plan_kv_tier(&args, family)?;
    if family == "lfm3" {
        if args.kv.lfm3.full.bms_layout().is_some() {
            anyhow::ensure!(
                args.speculator != "dflash2",
                "{}",
                cuteafd_loader_lfm3::families::lfm3::draft::NO_BMS
            );
        }
        cuteafd_loader_lfm3::families::lfm3::validate_bms_decode_rows(
            args.kv.lfm3.full,
            args.decode_rows.as_option(),
        )?;
    }
    let replay_explicit = args.replay_records;
    let mut settings = resolve_settings(&mut args, family, &cfg)?;
    if family == "glm5_flash" {
        settings.insert("speculator".into(), setting(cuteafd_core::launch_settings::glmf_speculator(
            (requested_speculator != "auto" || args.explicit_settings.contains("speculator")).then_some(requested_speculator.as_str()), cfg.get("SPECULATOR").map(String::as_str))));
    }
    if family == "mimo_v2" {
        settings.insert("speculator".into(), setting(cuteafd_core::launch_settings::mimo_speculator(
            (requested_speculator != "auto" || args.explicit_settings.contains("speculator")).then_some(requested_speculator.as_str()),
            cfg.get("SPECULATOR").map(String::as_str), mimo_drafter_available(&args, &snapshot, &cfg))));
    }
    if (args.no_speculator || args.include_speculator || args.drafter_snapshot.is_some())
        && matches!(family, "glm5_flash" | "mimo_v2") {
        settings.insert("speculator".into(), setting(cuteafd_core::launch_settings::selected(
            Some(args.speculator.clone()), None, args.speculator.clone(), "explicit speculator inventory override")));
    }
    if family == "kimi_k3" {
        settings.insert("speculator".into(),setting(cuteafd_core::launch_settings::kimi_speculator(
            if args.no_speculator { Some("off") } else { (requested_speculator != "auto").then_some(requested_speculator.as_str()) },cfg.get("SPECULATOR").map(String::as_str), kimi_qualification(&args, &cfg))?));
    }
    // In front of every way on from here: settings, inventory, layout, Spark range and file lists.
    let codebook = cuteafd_loader_placement::plan::fitq_prefill::declared_codebook(&family_config);
    args.fitq_prefill.check_selected(&snapshot, family, codebook, view.as_ref().and_then(|v| v.declared_view()))?;
    args.fitq_decode.check_checkpoint(&snapshot, family, codebook)?;
    if args.resolve_settings_only {
        if family == "lfm3" { check_lfm3_decode_rows(&args)?; }
        if family == "nemochonk" { check_nemochonk_record(&args, &family_config)?; }
        if family == "inkling2_mini" { check_mini_bms_record(&args, &family_config)?; }
        if family == "glm5_flash" { check_flash_record(args.kv.mla, &snapshot, args.workspace_manifest.as_deref())?; }
        if matches!(family, "glm5" | "mistral_large4") {
            let ml4_draft = active_ml4_draft(&args, family)?;
            check_record_programs(family, args.kv.mla, ml4_draft, &snapshot, args.workspace_manifest.as_deref())?;
            // FP8 reads nothing new. The launcher passes its final TP2 choice.
            if let Some(record) = ml4_draft.filter(|&record| record != cuteafd_core::MlaKvLayout::Fp8) {
                let tp2 = match (args.tp2_dflash, cfg.get("TP2_DFLASH").map(String::as_str)) {
                    (Some(explicit), _) => explicit,
                    (None, None | Some("" | "off")) => false,
                    (None, Some("on")) => true,
                    (None, Some(_)) => anyhow::bail!("TP2_DFLASH must be on or off"),
                };
                cuteafd_loader_glm5::placement::families::glm5::check_ml4_drafter(&snapshot, tp2, record)
                    .with_context(|| format!("Mistral Large 4 {record} drafter records"))?;
            }
            if family == "glm5" && args.kv.mla != cuteafd_core::MlaKvLayout::Fp8 {
                // The launcher's early check passes the launch's core view.
                let view = args.attention.select(&snapshot)?;
                let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&view.config()?)?;
                cuteafd_loader_glm5::families::glm5::core::check_view_record_writer(&cfg.with_kv_cache(args.kv.mla), &view)?;
            }
        }
        if family == "kimi_k3" { check_kimi_record(&args, &snapshot, &family_config, true)?; }
        if family == "hy4_flash" { check_hy4_flash_record(&args, &cfg, &family_config)?; }
        if family == "hy4" { check_hy4_record(&args, &cfg, &family_config)?; }
        if family == "deepseek_v41" {
            // The launcher asks before a restart stops anything. This reads configs and headers and needs no GPU.
            resolve_v41_drafter(&mut args, &snapshot, &family_config, &cfg)?;
            if let Some(drafter) = &args.drafter_snapshot {
                cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::check(&family_config, drafter)?;
            }
        }
        let output = settings_only_output(family, &args, settings, &cfg, replay_explicit);
        println!("{}", serde_json::to_string(&output)?);
        return Ok(());
    }
    let view = view.context("checkpoint view after settings-only dispatch")?;
    if family == "kimi_k3" && !args.layout {
        check_kimi_record(&args, &snapshot, &family_config, false)?;
    }
    if family == "kimi_k3" && matches!(args.speculator.as_str(),"dflash2"|"dspark") && args.drafter_snapshot.is_none() {
        args.drafter_snapshot = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot;
        if !args.layout && args.drafter_snapshot.is_some() {
            check_kimi_record(&args, &snapshot, &family_config, false)?;
        }
    }
    if family == "lfm3" && args.speculator == "dflash2" && needs_drafter(&args)? {
        // A drafter that is on is always sized: without `--drafter-snapshot` the plan takes the pinned one from the
        // HF home, and fails if it is not there. It never plans the target alone under SPECULATOR=dflash2. The file
        // list of a role that does not load the drafter (`needs_drafter`) names the target's files only.
        if args.drafter_snapshot.is_none() {
            args.drafter_snapshot = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot;
        }
        anyhow::ensure!(args.drafter_snapshot.is_some(), "SPECULATOR=dflash2 needs the LFM3 drafter {}@{}: \
            download it or name it with --drafter-snapshot", cuteafd_loader_lfm3::families::lfm3::draft::MODEL,
            cuteafd_loader_lfm3::families::lfm3::draft::REVISION);
    }
    let mut options = options(&args)?;
    if family == "lfm3" {
        if args.speculator == "off" {
            options.draft_length = Some(0);
        } else if args.speculator == "dflash2" && args.layout {
            anyhow::ensure!(
                args.rtx == 1,
                "{}",
                cuteafd_loader_lfm3::families::lfm3::draft::ONE_CARD
            );
        }
    }
    let role_inventory = args.files || args.fetch || args.role.is_some();
    // A role's file list names the source as its own snapshot (`attach_snapshots`).
    let view = if role_inventory { view } else {
        with_engram_source(&args, view)?
    };
    let input = if role_inventory { None } else { Some(cuteafd_loader::plan::open_view(&view)?) };
    let inventory;
    let checkpoint = if let Some(input) = &input { input.checkpoint() } else {
        inventory = cuteafd_loader_placement::plan::Checkpoint::inventory_view(&view)?;
        &inventory
    };
    let family = cuteafd_loader::plan::family_registry::detect(checkpoint).map_or("", |family| family.id());
    args.attention.validate_view(&view)?;
    let mut precision = args.clone();
    if family == "glm5_flash" {
        let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        precision.head_format = args.head_format.resolve(core.get_weight("lm_head").is_some(), args.rtx);
    }
    validate_glmf_precision(&precision, family)?;
    let cfg = launch_config(args.config.as_deref())?;
    resolve_speculator_of(&mut args, &snapshot, Some(&view), family, &cfg)?;
    validate_plan_kv_tier(&args, family)?;
    options.qwen_auto_mtp = family == "qwen4" && args.speculator == "auto";
    let tp2_dspark_experts = tp2_dspark_experts(&args, family, &cfg)?;
    let tp2_dflash = tp2_dflash(&args, family, &cfg)?;
    options.draft_ownership = Some(draft_ownership(family, &args.speculator, &checkpoint.config));
    let v41_drafter = drafts_from_official_v41(family, &args.speculator, &checkpoint.config);
    // A plan without a layout sizes no drafter; one that names a drafter for a target with its own is refused all the same.
    if family == "deepseek_v41" && (args.layout || !v41_drafter) { resolve_v41_drafter(&mut args, &snapshot, &checkpoint.config, &cfg)?; }
    if let Some(layout) = &mut options.layout {
        layout.tp2_dspark_experts = tp2_dspark_experts;
        layout.tp2_dflash = tp2_dflash;
        if family == "ernie55_flash" && !args.explicit_settings.contains("decode_graphs") && cfg.get("DECODE_GRAPHS").is_none() {
            layout.decode_graphs = !args.spark_range && cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::default_decode_graphs(
                args.rtx, args.spark_ranks.unwrap_or(args.available_sparks), args.speculator == "dspark", tp2_dflash);
        }
        if v41_drafter {
            layout.v41_drafter_snapshot = args.drafter_snapshot.clone();
        } else if !options.qwen_auto_mtp && !options.draft_ownership.unwrap().uses_checkpoint() { layout.native_mtp_layers = 0; }
        layout.glmf_drafter_disabled = args.speculator == "off";
        layout.glm5_drafter_disabled = args.speculator == "off";
        layout.minimax_dspark = family == "minimax_m3" && args.speculator == "dspark";
        layout.inkling_dspark = matches!(family, "inkling2" | "inkling2_mini") && args.speculator == "dspark";
        if family == "inkling2_mini" && args.speculator == "dflash2" {
            layout.inkling_mini_dflash = Some(file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot
                .context("Inkling 2 Mini DFlash2 planning requires its checkpoint")?);
        }
        resolve_mimo_drafter(layout, &args.speculator);
        if family == "qwen3_5" {
            layout.dense_qwen_mtp = args.speculator == "mtp";
            layout.dense_qwen_draft_kv = Some(args.kv.dense_qwen_draft);
        }
        if family == "qwen3_5" && args.speculator == "dspark" {
            let resolved = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?;
            layout.dense_qwen_drafter_snapshot = Some(resolved.drafter_snapshot
                .context("dense dSpark planning requires its checkpoint")?);
        }
        if family == "muse_spark" && args.speculator != "off" {
            let resolved = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?;
            layout.muse_drafter_snapshot = Some(resolved.drafter_snapshot
                .context("Muse Spark DFlash2 planning requires its checkpoint")?);
        }
        if family == "glm54" && args.speculator != "off" {
            layout.glm5_drafter_snapshot = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot;
        }
        if family == "ling33" && args.speculator == "dspark" {
            layout.ling33_drafter_snapshot = Some(file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot
                .context("Ling-3.3's plan with a drafter needs its checkpoint (--drafter-snapshot)")?);
        }
        if family == "muse_glimmer" && args.speculator != "off" {
            let resolved = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?;
            layout.glimmer_drafter_snapshot = Some(resolved.drafter_snapshot
                .context("Muse-Glimmer DFlash-2 planning requires its checkpoint")?);
        }
        if family == "qwen4_moe" && args.speculator == "dflash2" {
            let resolved = file_args_of(args.clone(), &snapshot, &view, family, &family_config)?;
            layout.qwen4_moe_drafter_snapshot = Some(resolved.drafter_snapshot
                .context("Qwen4 MoE DFlash2 planning requires its checkpoint")?);
        }
        if family == "ergo" {
            layout.ergo_draft_kv = args.kv.ergo_draft;
            layout.ergo_draft_fp8 = args.draft_fp8.unwrap_or(false);
            if args.speculator != "off" {
                anyhow::ensure!(args.speculator == "dspark", "Ergo speculation requires --speculator dspark");
                let drafter = match args.drafter_snapshot.clone() {
                    Some(path) => path,
                    None => file_args_of(args.clone(), &snapshot, &view, family, &family_config)?.drafter_snapshot
                        .context("Ergo dSpark planning requires its checkpoint (--drafter-snapshot)")?,
                };
                layout.ergo_drafter_snapshot = Some(drafter);
            }
        }
        if family == "kimi_k3" && args.speculator != "off" {
            anyhow::ensure!(matches!(args.speculator.as_str(),"dflash2"|"dspark") && args.drafter_snapshot.is_some(),
                "Kimi speculation requires --speculator dflash2|dspark --drafter-snapshot SNAPSHOT");
            layout.kimi_drafter_snapshot = args.drafter_snapshot.clone();
        }
        let config = &checkpoint.config;
        let v41 = config.get("model_type").and_then(serde_json::Value::as_str) == Some("deepseek_v41")
            || config.get("architectures").and_then(serde_json::Value::as_array)
                .is_some_and(|arches| arches.iter().any(|arch| arch == "DeepseekV41ForCausalLM"));
        if v41 { v41_layout(layout, &args); }
    }
    if args.files || args.fetch || args.role.is_some() {
        use cuteafd_loader::plan::files::manifest_roles_view;
        use cuteafd_loader_plan::plan::files::ReadRole;
        let args = file_args_of(args, &snapshot, &view, family, &family_config)?;
        let placement = ExpertPlacement::from_spark_ranks(args.spark_ranks.unwrap_or(args.available_sparks));
        let parse = |name: &str| {
            anyhow::ensure!(!(args.no_speculator && name == "drafter"), "--no-speculator conflicts with drafter role");
            ReadRole::parse(name, placement, draft_ownership(family, &args.speculator, &checkpoint.config).uses_checkpoint())
        };
        let complete_roles = |mut roles: Vec<ReadRole>| {
            if roles.iter().any(|r| matches!(r, ReadRole::Coordinator { .. })) {
                if args.vision != cuteafd_loader_plan::plan::MediaMode::Off { roles.push(ReadRole::Vision); }
                if args.audio != cuteafd_loader_plan::plan::MediaMode::Off { roles.push(ReadRole::Audio); }
            }
            roles
        };
        let roles = if let Some(layout) = &args.file_layout {
            anyhow::ensure!(args.role.is_none(), "--role and --file-layout are mutually exclusive");
            let hosts: std::collections::BTreeMap<String, Vec<String>> =
                cuteafd_loader_io::read_json_file(layout)?;
            if let Some(host) = &args.host {
                hosts.get(host).with_context(|| format!("host {host} is absent from {}", layout.display()))?
                    .iter().map(|name| parse(name)).collect::<Result<Vec<_>>>()?
            } else {
                let manifests = hosts.iter().map(|(host, names)| {
                    let roles = complete_roles(names.iter().map(|name| parse(name)).collect::<Result<Vec<_>>>()?);
                    let mut manifest = manifest_roles_view(&view, &roles)?;
                    attach_snapshots(&mut manifest, &roles, &args, &view)?;
                    Ok((host.clone(), manifest))
                }).collect::<Result<std::collections::BTreeMap<_, _>>>()?;
                if args.fetch {
                    let hosts: Vec<_> = manifests.into_iter().collect();
                    for chunk in hosts.chunks(args.fetch_parallel as usize) {
                        std::thread::scope(|scope| -> Result<()> {
                            let handles: Vec<_> = chunk.iter().map(|(host, manifest)| {
                                let mut host_args = args.clone();
                                host_args.host = Some(host.clone());
                                let snapshot = &snapshot;
                                scope.spawn(move || transfer(snapshot, manifest, &host_args))
                            }).collect();
                            for handle in handles { handle.join().map_err(|_| anyhow::anyhow!("host transfer thread panicked"))??; }
                            Ok(())
                        })?;
                    }
                    eprintln!("layout: {} host transfers complete", hosts.len());
                    return Ok(());
                }
                anyhow::ensure!(args.json, "all-host inventory needs --json; select --host for a plain file list");
                println!("{}", serde_json::to_string_pretty(&manifests)?);
                return Ok(());
            }
        } else {
            anyhow::ensure!(args.host.is_none() || args.fetch, "--host needs --file-layout or --fetch");
            vec![parse(args.role.as_deref().unwrap_or("coordinator"))?]
        };
        let roles = complete_roles(roles);
        let mut manifest = manifest_roles_view(&view, &roles)?;
        attach_snapshots(&mut manifest, &roles, &args, &view)?;
        if args.fetch {
            transfer(&snapshot, &manifest, &args)?;
        } else if args.files {
            if args.json { println!("{}", serde_json::to_string_pretty(&manifest)?); }
            else {
                anyhow::ensure!(manifest.additional_snapshots.is_empty(), "multiple snapshot roots need --json; inventory each root separately for a plain rsync list");
                for file in &manifest.files { println!("{}", file.path); }
            }
        } else {
            let mut headers = 0;
            let open_view = if roles.iter().any(|r| matches!(r, ReadRole::Coordinator { .. })) {
                with_engram_source(&args, view.clone())?
            } else {
                view.clone()
            };
            for role in &roles { headers += cuteafd_loader::plan::files::open_role_view(&open_view, *role)?.tensors.len(); }
            if args.json { println!("{}", serde_json::to_string_pretty(&manifest)?); }
            else { println!("role {} HEADERS READY: {headers} tensor headers, {} required files",
                manifest.role, manifest.files.len()); }
        }
        return Ok(());
    }
    options.vision = glm_flash_vision_view(&args, family, &view);
    let input = input.context("full planner input missing after role-inventory dispatch")?;
    // Hold every linked group through all planning passes, including early returns.
    let _expert_workspace = expert_aot::prepare(&args, &mut options)?;
    let prediction = if let Some(path) = args.expert_aot_discover.as_deref() {
        anyhow::ensure!(!path.try_exists()?, "expert bundle output already exists: {}", path.display());
        let original = options.clone();
        Some((path, discovery::predict(&args, &input, &mut options)?, original))
    } else { None };
    if args.spark_range {
        let columns = input.spark_ranges(&options)?;
        if args.json { println!("{}", serde_json::to_string_pretty(&columns)?); }
        else { print!("{}", cuteafd_loader_plan::plan::spark_range::render(&columns)); }
        return Ok(());
    }
    let (mut report, mark_mib) = plan_marks(&args, &options, &input.checkpoint().config, |options|
        input.plan_spark_count(options, args.available_sparks, args.spark_ranks))?;
    let _discovered_workspace = if let Some((path, demand, original)) = prediction {
        anyhow::ensure!(report.executable(), "expert admission refused before compilation: {}", not_servable_reasons(&report));
        options = original;
        Some(demand.finish(path, &mut options)?)
    } else { None };
    if let Some(mark_mib) = mark_mib { settings.insert("prefix_cache_mark_mib".into(), setting(mark_mib)); }
    if let Some(decision) = &report.exl3_decode {
        settings.insert("exl3_decode".into(), setting(exl3_decode_setting(&args, decision)));
    }
    if let Some(warning) = plan_kv_tier_unqualified_warning(&args, family, report.attention_placement) {
        report.unqualified_work_warnings.push(warning);
    }
    report.emit_unqualified_work_warnings();
    if args.json || args.deployment {
        if let Some(warning) = &report.spark_count_warning { eprintln!("warning: {warning}"); }
    }
    if args.deployment {
        use cuteafd_loader_plan::{plan::deployment::AdmissionArgs, plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec};
        let deployment = DeploymentOptions {
            rtx_gpus: args.rtx, peers: args.deployment_peers.clone(),
            speculator: args.speculator.clone(),
            admission: AdmissionArgs { kv_pool_size: args.kv_pool_size.clone(),
                pool_tokens: args.pool_tokens, memory_policy: args.memory.policy() },
        };
        let mut spec = DeploymentSpec::from_report(&report, &deployment)?
            .with_asr_pool(args.sidecar_asr_pool_tokens)?
            .with_tts_sizing(args.sidecar_tts)?;
        if let Some(snapshot) = &args.sidecar_lfm3_snapshot {
            let mut sidecar = crate::shared::api::SidecarArgs::default();
            sidecar.lfm3_snapshot = Some(snapshot.clone());
            sidecar.lfm3_draft = args.sidecar_lfm3_draft.clone();
            sidecar.lfm3_pool_tokens = args.sidecar_lfm3_pool_tokens.unwrap_or(sidecar.lfm3_pool_tokens);
            sidecar.lfm3_max_sequences = args.sidecar_lfm3_max_sequences.unwrap_or(sidecar.lfm3_max_sequences);
            sidecar.lfm3_prefill_rows = args.sidecar_lfm3_prefill_rows;
            sidecar.validate_cpu(family == "lfm3")?;
            let layout = options.layout.as_ref().context("static LFM3 sidecar requires a deployment layout")?;
            spec = spec.with_lfm3_sizing(crate::families::lfm3::serve::static_sidecar_sizing(
                &sidecar, layout, &args.sidecar_lfm3_sms,
            )?);
        }
        println!("{}", serde_json::to_string_pretty(&resolved_output(serde_json::to_value(spec)?, &args, settings, &cfg, replay_explicit))?);
    } else if args.json {
        println!("{}", serde_json::to_string_pretty(&resolved_output(serde_json::to_value(&report)?, &args, settings, &cfg, replay_explicit))?);
    } else {
        print_settings(&resolved_output(serde_json::to_value(&report)?, &args, settings, &cfg, replay_explicit));
        print!("{}", render(&report));
        if let Some(layout) = &report.memory_layout {
            print!("\nmemory layout (planner)\n{}", layout.render());
        }
    }
    if args.require_ready && !report.executable() {
        anyhow::bail!("{} is not servable by this build: {}", args.model, not_servable_reasons(&report));
    }
    Ok(())
}

/// Why a report is not executable: its hints, and a family that serves from a build slot only, for which no hint is written.
fn not_servable_reasons(report: &cuteafd_loader_plan::plan::PlanReport) -> String {
    let mut reasons = report.hints.iter().map(|hint| hint.what.clone()).collect::<Vec<_>>();
    if report.runtime == Some(cuteafd_loader_plan::plan::RuntimeStatus::Planned) {
        reasons.push(format!("family {} is planned, not yet serving; it starts from a build slot only (--wip SLOT)",
            report.family.as_deref().unwrap_or("unknown")));
    }
    if reasons.is_empty() { reasons.push("the plan names no reason; run `cuteafd plan --json` for its components".into()); }
    reasons.join("; ")
}

/// Plans with the mark budget as set. Without a setting the plan may raise it, and names what it raised it to: the
/// server has to get that value, because it does not resolve one itself.
fn plan_marks(args: &PlanArgs, options: &PlanOptions, config: &serde_json::Value,
    plan: impl Fn(&PlanOptions) -> std::result::Result<cuteafd_loader_plan::plan::PlanReport, PlanError>)
    -> Result<(cuteafd_loader_plan::plan::PlanReport, Option<cuteafd_core::launch_settings::Resolved<u64>>)> {
    if args.prefix_cache_mark_mib.is_some() { return Ok((plan(options)?, None)); }
    let (report, raised) = cuteafd_loader_plan::plan::prefix_marks::plan_automatic(options, config, plan)?;
    let pool = report.memory_layout.as_ref().map_or(0, |layout| layout.pool_tokens);
    Ok((report, raised.map(|raised| cuteafd_core::launch_settings::selected(None, None, raised.mib, &raised.rule(pool)))))
}

/// The vision policy to plan: GLM 5.3 Flash's automatic vision is off when serve-glmf would serve
/// text (`serve::auto_vision`), so no encoder is placed for a checkpoint whose own chat template
/// cannot mark images; the note goes to stderr once. Chat files a plan cannot read leave the policy
/// as given: a plan needs only the checkpoint's config and tensor headers.
#[cfg(test)]
fn glm_flash_vision(args: &PlanArgs, family: &str, snapshot: &std::path::Path) -> cuteafd_loader_plan::plan::MediaMode {
    args.attention.select(snapshot).map(|view| glm_flash_vision_view(args, family, &view)).unwrap_or(args.vision)
}

fn glm_flash_vision_view(args: &PlanArgs, family: &str,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> cuteafd_loader_plan::plan::MediaMode {
    if family != "glm5_flash" { return args.vision; }
    match crate::families::glm5_flash::serve::auto_vision_view(args.vision, view, args.chat_template_from.as_deref()) {
        Ok((vision, note)) => {
            if let Some(note) = note { eprintln!("note: {note}"); }
            vision
        }
        Err(_) => args.vision,
    }
}

fn launch_config(path: Option<&std::path::Path>) -> Result<std::collections::BTreeMap<String, String>> {
    let Some(path) = path else { return Ok(Default::default()) };
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let configured: std::collections::BTreeMap<String, String> = text.lines().filter_map(|line| {
        let (key, value) = line.split_once('=')?;
        (!key.is_empty() && key.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_'))
            .then(|| (key.to_owned(), value.to_owned()))
    }).collect();
    Ok(configured)
}

/// The Engram source a coordinator of `view` opens: `--engram-snapshot`, the config's, or the pinned default in
/// `--hf-home`. None leaves the default to the checkpoint's own hub cache.
fn engram_source(args: &PlanArgs, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<Option<PathBuf>> {
    if args.engram_snapshot.is_some() { return Ok(args.engram_snapshot.clone()); }
    let (source, needed) = engram_source_of(view)?;
    let configured = configured_engram(source, args, &launch_config(args.config.as_deref())?)?;
    if configured.is_some() { return Ok(configured); }
    let Some(home) = &args.hf_home else { return Ok(None) };
    needed.then(|| source.resolve(None, None, Some(home))).transpose()
}

/// Where `view`'s family takes Engram tables from, and whether this checkpoint needs them.
fn engram_source_of(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView)
    -> Result<(&'static cuteafd_loader_placement::plan::checkpoint::EngramSource, bool)> {
    use cuteafd_loader_hy4::families::hy4_flash::second_source;
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3;
    Ok(if second_source::is_hy4_flash(view)? { (&second_source::SOURCE, second_source::needs_source(view)?) }
        else { (&exl3::SOURCE, exl3::needs_engram_source(view)?) })
}

/// `view` with the second checkpoint its family needs; any other checkpoint takes none.
fn with_engram_source(args: &PlanArgs, view: cuteafd_loader_placement::plan::checkpoint::CheckpointView)
    -> Result<cuteafd_loader_placement::plan::checkpoint::CheckpointView> {
    use cuteafd_loader_hy4::families::hy4_flash::second_source;
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3;
    let snapshot = engram_source(args, &view)?;
    if second_source::is_hy4_flash(&view)? { second_source::with_source(view, snapshot.as_deref(), args.vision) }
    else { exl3::with_engram_source(view, snapshot.as_deref()) }
}

/// The Engram source a config names; None leaves the pinned default to the checkpoint.
fn configured_engram(source: &cuteafd_loader_placement::plan::checkpoint::EngramSource, args: &PlanArgs, cfg: &std::collections::BTreeMap<String, String>) -> Result<Option<PathBuf>> {
    let key = |name: &str| cfg.get(name).filter(|value| !value.is_empty()).map(String::as_str);
    let (model, revision) = (key("ENGRAM_MODEL_ID"), key("ENGRAM_MODEL_REVISION"));
    if model.is_none() && revision.is_none() { return Ok(None); }
    let home = args.hf_home.clone().unwrap_or_else(default_hf_home);
    source.resolve(model, revision, Some(&home)).map(Some)
}

fn spark_hosts_count(cfg: &std::collections::BTreeMap<String, String>) -> Result<Option<usize>> {
    let Some(hosts) = cfg.get("SPARK_HOSTS").filter(|value| !value.is_empty()) else { return Ok(None) };
    let configured: std::collections::BTreeSet<&str> = (0..8)
        .filter_map(|rank| cfg.get(&format!("SPARK_{rank}_HOST")).map(String::as_str)).collect();
    let pool = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"];
    let mut seen = std::collections::BTreeSet::new();
    for host in hosts.split(',') {
        anyhow::ensure!(!host.is_empty() && host == host.trim(), "SPARK_HOSTS contains an empty or whitespace host");
        anyhow::ensure!(seen.insert(host), "SPARK_HOSTS contains duplicate host {host}");
        anyhow::ensure!(configured.contains(host) || pool.contains(&host), "SPARK_HOSTS names unknown Spark pool host {host}");
    }
    Ok(Some(seen.len()))
}

fn checkpoint_model_id<'a>(args: &'a PlanArgs, cfg: &'a std::collections::BTreeMap<String, String>) -> &'a str {
    args.checkpoint_model_id.as_deref().or_else(|| cfg.get("MODEL_ID").map(String::as_str))
        .unwrap_or(&args.model)
}

const GLMF_DEFAULT_DRAFTER: &str = "incoai/GLM-5.3-Flash-DFlash2";

fn kimi_target_matches(snapshot: &std::path::Path) -> Result<bool> {
    let config: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
    Ok(config["model_type"] == "kimi_k31" || config["architectures"].as_array()
        .is_some_and(|a| a.iter().any(|v| v == "KimiK31ForConditionalGeneration")))
}

fn kimi_content_matches(snapshot: &std::path::Path, draft: &std::path::Path) -> Result<bool> {
    let target: serde_json::Value = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
    let drafter: serde_json::Value = cuteafd_loader_io::read_json_file(&draft.join("config.json"))?;
    kimi_pair_metadata(&target, &drafter, snapshot)?;
    Ok(true)
}

enum DraftPairDialect<'a> {
    Speculators,
    Native { config: &'a serde_json::Value, draft: &'a serde_json::Value },
}

impl<'a> DraftPairDialect<'a> {
    fn read(draft: &'a serde_json::Value) -> Result<Self> {
        if draft.get("speculators_config").is_some() || draft["speculators_model_type"] == "dspark" {
            return Ok(Self::Speculators);
        }
        anyhow::ensure!(draft["architectures"].as_array().is_some_and(|a| a.iter().any(|v|
            matches!(v.as_str(),Some("Qwen3DSparkModel"|"DSparkDraftModel"|"DFlash2DraftModel")))),
            "drafter pairing: unsupported native draft architecture");
        let config=draft.get("dflash_config").context("drafter pairing: native dflash_config missing")?;
        Ok(Self::Native {config,draft})
    }
}

fn kimi_pair_metadata(target: &serde_json::Value, draft: &serde_json::Value, snapshot: &std::path::Path) -> Result<()> {
    if let DraftPairDialect::Native {config,draft}=DraftPairDialect::read(draft)? {
        let text=target.get("text_config").unwrap_or(target);
        anyhow::ensure!(target["architectures"].as_array().is_some_and(|a|
            a.iter().any(|v|v=="KimiK31ForConditionalGeneration")),
            "drafter pairing mismatch: native draft requires K3.1 target architectures");
        for (field,target_field) in [("num_target_layers","num_hidden_layers"),("hidden_size","hidden_size"),
            ("vocab_size","vocab_size"),("draft_vocab_size","vocab_size")] {
            anyhow::ensure!(draft[field].as_u64().is_some()&&draft[field]==text[target_field],
                "drafter pairing mismatch: {field}: drafter={}, target={}",draft[field],text[target_field]);
        }
        let layers=text["num_hidden_layers"].as_u64().context("drafter pairing: target layer count missing")?;
        let taps=config["target_layer_ids"].as_array().context("drafter pairing: native target_layer_ids missing")?;
        let mut unique=std::collections::BTreeSet::new();
        anyhow::ensure!(!taps.is_empty()&&taps.iter().all(|v|v.as_u64().is_some_and(|n|n<layers&&unique.insert(n))),
            "drafter pairing mismatch: target_layer_ids outside target layer count or duplicated");
        for field in ["bos_token_id","eos_token_id","pad_token_id"] {
            let expected=text.get(field).or_else(||target.get(field));
            anyhow::ensure!(draft.get(field).is_some_and(|v|!v.is_null()&&Some(v)==expected),
                "drafter pairing mismatch: {field} differs from target");
        }
        let vocab=text["vocab_size"].as_u64().unwrap_or(0);
        // Native block masking uses a dedicated vocabulary token, not PAD.
        anyhow::ensure!(config["mask_token_id"].as_u64().is_some_and(|n|n<vocab),
            "drafter pairing mismatch: native mask_token_id outside target vocabulary");
        return Ok(());
    }
    let verifier = &draft["speculators_config"]["verifier"];
    let architectures = verifier["architectures"].as_array().context("drafter pairing: verifier.architectures missing")?;
    anyhow::ensure!(architectures.iter().any(|v| target["architectures"].as_array().is_some_and(|a| a.contains(v))),
        "drafter pairing mismatch: verifier.architectures differs from target architectures");
    let declared = verifier["name_or_path"].as_str().context("drafter pairing: verifier.name_or_path missing")?;
    let manifest = snapshot.join("cuteafd-mc.json");
    let mc: serde_json::Value = if manifest.is_file() { cuteafd_loader_io::read_json_file(&manifest)? } else { serde_json::Value::Null };
    let hub_identity = snapshot.components().find_map(|part| part.as_os_str().to_str()?.strip_prefix("models--")
        .map(|name| name.replace("--", "/")));
    let identity = mc["source"]["repo"].as_str()
        .or_else(|| target["_name_or_path"].as_str().filter(|s| !s.is_empty()))
        .or(hub_identity.as_deref()).context("drafter pairing: target model identity missing (source.repo or _name_or_path)")?;
    // Organization aliases preserve the declared model name (official and verifier mirrors).
    let model_name = |id: &str| id.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_ascii_lowercase();
    anyhow::ensure!(model_name(declared) == model_name(identity),
        "drafter pairing mismatch: verifier.name_or_path={declared} differs from target source.repo={identity}");
    let text = target.get("text_config").unwrap_or(target);
    let body = draft.get("transformer_layer_config").unwrap_or(draft);
    for (field, value) in [("hidden_size",draft.get("target_hidden_size").filter(|v| !v.is_null()).unwrap_or(&body["hidden_size"])),
        ("vocab_size", &draft["draft_vocab_size"])] {
        anyhow::ensure!(value.as_u64().is_some() && value == &text[field],
            "drafter pairing mismatch: {field}: drafter={value}, target={}",text[field]);
    }
    anyhow::ensure!(body["vocab_size"] == text["vocab_size"], "drafter pairing mismatch: transformer_layer_config.vocab_size");
    let layers = text["num_hidden_layers"].as_u64().context("drafter pairing: num_hidden_layers missing")?;
    let taps = draft["aux_hidden_state_layer_ids"].as_array().context("drafter pairing: aux_hidden_state_layer_ids missing")?;
    anyhow::ensure!(!taps.is_empty() && taps.iter().all(|v| v.as_u64().is_some_and(|n| n > 0 && n <= layers)),
        "drafter pairing mismatch: aux_hidden_state_layer_ids outside target num_hidden_layers={layers}");
    let mask = draft["mask_token_id"].as_u64().context("drafter pairing: mask_token_id missing")?;
    anyhow::ensure!(mask < text["vocab_size"].as_u64().unwrap_or(0)
        && text.get("pad_token_id").or_else(|| target.get("pad_token_id")).and_then(|v|v.as_u64()) == Some(mask),
        "drafter pairing mismatch: mask_token_id differs from target pad_token_id or vocabulary");
    Ok(())
}

fn require_default_drafter(args: &PlanArgs, cfg: &std::collections::BTreeMap<String, String>,
    default_model: &str, default_revision: Option<&str>) -> Result<PathBuf> {
    let model = cfg.get("SPECULATOR_MODEL_ID").filter(|v| !v.is_empty()).map(String::as_str).unwrap_or(default_model);
    let revision = cfg.get("SPECULATOR_MODEL_REVISION").filter(|v| !v.is_empty()).map(String::as_str)
        .or_else(|| (model == default_model).then_some(default_revision).flatten());
    let home = args.hf_home.clone().unwrap_or_else(default_hf_home);
    let remedy = format!("default drafter {model}@{} is unavailable or missing config.json; run `nest hf download {model}{}` or set SPECULATOR=off",
        revision.unwrap_or("main"), revision.map(|r| format!(" --revision {r}")).unwrap_or_default());
    let path = if let Some(path) = &args.drafter_snapshot { path.clone() } else {
        resolve_snapshot_at_revision(model, Some(&home), revision).with_context(|| remedy.clone())?
            .snapshot_path.with_context(|| remedy.clone())?
    };
    anyhow::ensure!(path.join("config.json").is_file(), "{remedy}: {}", path.display());
    Ok(path)
}

fn resolve_kimi_content(args: &PlanArgs, snapshot: &std::path::Path,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<bool> {
    if args.no_speculator || args.speculator == "off"
        || (args.speculator == "auto" && cfg.get("SPECULATOR").is_some_and(|v| v == "off")) { return Ok(false); }
    if !kimi_target_matches(snapshot)? {
        anyhow::ensure!(args.speculator != "dspark" && cfg.get("SPECULATOR").is_none_or(|v| v != "dspark"),
            "drafter pairing mismatch: verifier.architectures requires a K3.1 target");
        return Ok(false);
    }
    let mut qualification = kimi_qualification(args, cfg);
    qualification.content_qualified = true;
    let selection = cuteafd_core::launch_settings::kimi_speculator(
        (args.speculator != "auto").then_some(args.speculator.as_str()), cfg.get("SPECULATOR").map(String::as_str), qualification)?;
    if args.no_speculator || selection.value == "off" { return Ok(false); }
    if selection.value != "dspark" { return Ok(false); }
    let draft = require_default_drafter(args, cfg, cuteafd_core::launch_settings::KIMI_K31_DSPARK,
        Some(cuteafd_core::launch_settings::KIMI_K31_DSPARK_REVISION))?;
    kimi_content_matches(snapshot, &draft)
}

fn kimi_qualification<'a>(args: &'a PlanArgs, _cfg: &'a std::collections::BTreeMap<String, String>)
    -> cuteafd_core::launch_settings::KimiDraftQualification<'a> {
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    cuteafd_core::launch_settings::KimiDraftQualification {
        content_qualified: args.kimi_content_qualified,
        k3_target: args.kimi_k3_target,
        core_view: match args.attention.core_view { CoreView::Original => "original", CoreView::K6Compact => "k6-compact", _ => "unqualified" },
        rtx: args.rtx,
        // Only launch values the Kimi qualification table knows; anything else is unqualified.
        target_kv: args.kv.mla.label(),
        // An integer MLA DFlash2 ring has no GQA plane spelling (resolve_kimi_draft_kv).
        draft_kv: if args.kv.kimi_mla_draft.int().is_some() { args.kv.kimi_mla_draft.label() } else { args.draft_kv_cache.label() },
    }
}


// Family detection already establishes the target architecture. Drafter loading
// validates native config, taps and tensor shapes; aliases and MC views do not
// change whether the checkpoint bundles (or explicitly configures) a drafter.
fn mimo_drafter_available(args: &PlanArgs, snapshot: &std::path::Path,
    cfg: &std::collections::BTreeMap<String, String>) -> bool {
    args.drafter_snapshot.is_some() || snapshot.join("dflash").is_dir()
        || cfg.get("SPECULATOR_MODEL_ID").is_some_and(|value| !value.is_empty())
}

/// Layouts where Qwen4 MoE BMS KV caches (`i4m`, `i8:i4m`, `i4mr`) default
/// `SPECULATOR=auto` to the external DFlash2 drafter (#788): `1..=2` RTX
/// coordinators and `0` Sparks (non-range, matching the hardware-qualified
/// 0-Spark lossless matrix and non-BMS `qwen4_moe` auto default). Spark-expert
/// BMS layouts (`1..=8` Sparks) keep `SPECULATOR=auto -> off` until qualified on
/// hardware, while explicit `SPECULATOR=dflash2` stays accepted across `1..=2`
/// RTX and `0..=8` Sparks. Native MTP stays refused on BMS (RFC #402 C2), and a
/// missing pinned/configured DFlash2 drafter on a qualified 0-Spark layout is
/// refused via `require_default_drafter` rather than silently degraded to `off`.
fn qwen4_moe_bms_dflash2_layout_qualified(
    args: &PlanArgs,
    cfg: &std::collections::BTreeMap<String, String>,
) -> bool {
    let (rtx, sparks) = effective_rtx_sparks(args, cfg);
    let effective_sparks = if !args.explicit_settings.contains("spark_ranks")
        && cfg.get("EXPERT_BACKEND").is_some_and(|v| v == "local")
    {
        0
    } else if args.spark_ranks.is_none()
        && cfg.get("SPARK_COUNT").is_none_or(|v| v.is_empty() || v == "auto")
        && cfg.get("SPARK_HOSTS").is_none_or(|v| v.trim().is_empty())
    {
        sparks.max(args.available_sparks)
    } else {
        sparks
    };
    !args.spark_range && matches!(rtx, 1 | 2) && effective_sparks == 0
}

/// Keep Gate A (#333) and add only the graph-off FP8 text layouts measured in #557.
/// Spark capacity alone cannot tell us which width or onboard split will be admitted.
fn qwen4_moe_non_bms_layout_qualified(args: &PlanArgs, model: &str, snapshot: &std::path::Path) -> Result<bool> {
    use cuteafd_loader_qwen4::{families::qwen4::moe_fp8::Publication, families::qwen4::moe_fp8::Qwen4MoeFp8};
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::MediaMode;
    if args.spark_range || args.kv.qwen.bms_layout().is_some() { return Ok(false); }
    let local = args.spark_ranks.unwrap_or(args.available_sparks) == 0;
    let all_spark = matches!((args.spark_ranks, args.rtx_expert_layers),
        (Some(1..=6), Some(OnboardSetting::Layers(0))));
    let gate_a = args.rtx == 1 && local;
    let expanded = ((args.rtx == 2 && local) || (args.rtx == 1 && all_spark))
        && model == "Qwen/Qwen4-35B-A3B-FP8"
        && args.kv.qwen == cuteafd_core::GqaRowServingLayout::Fp8
        && args.decode_graphs == "off"
        && matches!((args.vision, args.audio), (MediaMode::Off, MediaMode::Off));
    if !gate_a && !expanded { return Ok(false); }
    // A launcher-supplied model ID cannot attest the mounted publication. Geometry
    // includes the one-MTP-layer requirement. Other publications retain their defaults.
    let config = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_config(snapshot, args.attention.core_view)?;
    Ok(matches!(Qwen4MoeFp8::publication(&config), Ok(Publication::Fp8))
        && Qwen4MoeFp8::geometry(&config).is_ok())
}

fn apply_declared_native_mtp_policy(
    args: &mut PlanArgs,
    snapshot: &std::path::Path,
    view: Option<&CheckpointView>,
    family: &dyn cuteafd_loader_plan::plan::family::Family,
    policy: cuteafd_loader_plan::plan::family::NativeMtpPolicy,
    cfg: &std::collections::BTreeMap<String, String>,
) -> Result<()> {
    if args.speculator == "off" {
        args.native_mtp_layers = 0;
    } else if args.speculator == "mtp" {
        if policy.require_weights_on_explicit_mtp {
            anyhow::ensure!(
                family.has_native_mtp_weights(snapshot, view)?,
                "{} SPECULATOR=mtp requested, but checkpoint has no MTP layer",
                policy.label,
            );
        }
        let explicit = args.explicit_settings.contains("native_mtp_layers").then_some(args.native_mtp_layers);
        let configured = cfg.get("SPECULATOR_DEPTH").filter(|value| !value.is_empty())
            .map(|value| value.parse::<usize>().context("SPECULATOR_DEPTH")).transpose()?;
        let depth = explicit.or(configured).unwrap_or(policy.default_depth);
        anyhow::ensure!(
            (policy.min_depth..=policy.max_depth).contains(&depth),
            "{} SPECULATOR_DEPTH must be {} to {}, not {depth}",
            policy.label,
            policy.min_depth,
            policy.max_depth,
        );
        args.native_mtp_layers = depth;
    }
    Ok(())
}

#[cfg(test)]
fn resolve_speculator(args: &mut PlanArgs, snapshot: &std::path::Path, family: &str,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    resolve_speculator_of(args, snapshot, None, family, cfg)
}

/// `view`: the checkpoint, unless only the settings are asked for.
fn resolve_speculator_of(args: &mut PlanArgs, snapshot: &std::path::Path, view: Option<&CheckpointView>, family: &str,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    let family_entry = cuteafd_loader::plan::family_registry::by_id(family);
    let declared_mtp = family_entry.and_then(|entry| entry.native_mtp());
    if family == "kimi_k3" {
        resolve_kimi_draft_kv(args, cfg, K2Serving::BUILD.kimi)?;
        args.kimi_content_qualified = resolve_kimi_content(args, snapshot, cfg)?;
        args.kimi_k3_target = !kimi_target_matches(snapshot)?;
        // The opt-outs apply to the selection and the drafter check, never to the target class;
        // --no-speculator skips the selection entirely, so even an invalid SPECULATOR cannot fail it.
        if args.no_speculator { args.speculator = "off".into(); } else {
            let selection = cuteafd_core::launch_settings::kimi_speculator(
                (args.speculator != "auto").then_some(args.speculator.as_str()),cfg.get("SPECULATOR").map(String::as_str), kimi_qualification(&args, &cfg))?;
            if args.kimi_k3_target && selection.value == "dflash2" && selection.provenance.starts_with("auto:") {
                require_default_drafter(args, cfg, cuteafd_core::launch_settings::KIMI_K3_DFLASH2,
                    Some(cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION))?;
            }
            args.speculator = selection.value;
        }
    }
    let declared_has_mtp = match (family_entry, declared_mtp) {
        (Some(entry), Some(_)) if args.native_mtp_layers > 0 => entry.has_native_mtp_weights(snapshot, view)?,
        _ => false,
    };
    // --include-speculator asks for the drafter by name: where it does not run, its own refusal gives the reason.
    let lfm3_without = (family == "lfm3" && !args.include_speculator).then(|| cuteafd_loader_lfm3::families::lfm3::draft::auto_without(
        args.rtx, args.kv.lfm3.full.bms_layout().is_some())).flatten();
    let default = match family {
        "minimax_m3" | "inkling2" | "ergo" | "ling33" => "dspark",
        "inkling2_mini" => "dflash2",
        "hy4_flash" if (args.include_speculator || (args.speculator == "auto"
            && cfg.get("SPECULATOR").is_none_or(|value| value == "auto")))
            && cuteafd_loader_hy4::families::hy4_flash::Hy4DflyConfig::bundled(
                &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_config(
                    snapshot,
                    args.attention.core_view,
                )?) => "dfly2",
        "hy4" if (args.include_speculator || (args.speculator == "auto"
            && cfg.get("SPECULATOR").is_none_or(|value| value == "auto")))
            && cuteafd_loader_hy4::families::hy4::Hy4DflyConfig::bundled(
                &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_config(
                    snapshot,
                    args.attention.core_view,
                )?) => "dfly2",
        "glm5" | "glm5_flash" | "glm54" | "muse_spark" | "muse_glimmer" => "dflash2",
        "lfm3" if lfm3_without.is_none() => "dflash2",
        "qwen3_5" if serde_json::from_slice::<serde_json::Value>(&std::fs::read(snapshot.join("config.json"))?)
            .is_ok_and(|config| config.get("text_config").unwrap_or(&config)["hidden_size"] == 5120) => "dspark",
        "mimo_v2" if matches!(checkpoint_model_id(args, cfg), "XiaomiMiMo/MiMo-V2.6-Flash-MOPD" | "XiaomiMiMo/MiMo-V2.6-Pro-MOPD") => "dflash2",
        "qwen4" | "step5" if args.native_mtp_layers > 0 => "mtp",
        // Qwen4 MoE auto drafting requires a qualified non-BMS layout (#551, #557)
        // and a checkpoint with exactly one native MTP layer.
        "qwen4_moe" if !args.no_speculator && args.speculator == "auto"
            && cfg.get("SPECULATOR").is_none_or(|value| value == "auto")
            && args.native_mtp_layers > 0
            && qwen4_moe_non_bms_layout_qualified(args, checkpoint_model_id(args, cfg), snapshot)? => {
                // #732 qualified DFlash2 with all routed layers on one Spark.
                if args.rtx == 1 && args.spark_ranks == Some(1) { "dflash2" } else { "mtp" }
            }
        // Qwen4 MoE BMS KV caches (i4m, i8:i4m, i4mr) refuse native MTP (RFC #402 C2) and
        // default SPECULATOR=auto to the external DFlash2 drafter on qualified 0-Spark layouts
        // (1..=2 RTX, 0 Sparks); Spark-expert BMS layouts keep auto -> off until qualified on
        // hardware (#788).
        "qwen4_moe" if !args.no_speculator && args.speculator == "auto"
            && cfg.get("SPECULATOR").is_none_or(|value| value == "auto")
            && args.kv.qwen.bms_layout().is_some()
            && qwen4_moe_bms_dflash2_layout_qualified(args, cfg) => "dflash2",
        "deepseek_v4" | "deepseek_v41" if args.native_mtp_layers > 0 => "dspark",
        // The bundled 3-stage dSpark (width 7) is ERNIE's drafter; the planner charges its
        // weights, experts and context rings.
        "ernie55_flash" if args.native_mtp_layers > 0
            && cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig::bundled_dspark(
                &cuteafd_loader_io::read_json_file::<serde_json::Value>(&snapshot.join("config.json"))?) => "dspark",
        // Families declaring `Family::native_mtp()` draft with their bundled MTP layer when weights exist.
        _ if declared_has_mtp => "mtp",
        _ => "off",
    };
    if family == "qwen4_moe" && !args.no_speculator && default == "dflash2" {
        use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::MODEL_ID, families::qwen4::draft_prefix::REVISION};
        require_default_drafter(args, cfg, MODEL_ID, Some(REVISION))?;
    }
    if family == "glm5_flash" && !args.no_speculator {
        let resolved = cuteafd_core::launch_settings::glmf_speculator((args.speculator != "auto" || args.explicit_settings.contains("speculator")).then_some(args.speculator.as_str()),
            cfg.get("SPECULATOR").map(String::as_str));
        if resolved.provenance.starts_with("auto:") {
            require_default_drafter(args, cfg, GLMF_DEFAULT_DRAFTER, None)?;
        }
        args.speculator = resolved.value;
    }
    if family == "mimo_v2" && !args.no_speculator {
        args.speculator = cuteafd_core::launch_settings::mimo_speculator(
            (args.speculator != "auto" || args.explicit_settings.contains("speculator")).then_some(args.speculator.as_str()),
            cfg.get("SPECULATOR").map(String::as_str), mimo_drafter_available(args, snapshot, cfg)).value;
    }
    // Nobody chose: no flag, no config value and no named drafter.
    let automatic = !args.no_speculator && args.drafter_snapshot.is_none()
        && args.speculator == "auto" && cfg.get("SPECULATOR").is_none_or(|value| value == "auto");
    if args.speculator == "auto" {
        args.speculator = cfg.get("SPECULATOR").cloned().unwrap_or_else(|| {
            if let Some(mode) = cfg.get("DSPARK") { if mode == "on" { "dspark" } else { "off" }.into() }
            else if family == "qwen4" { "auto".into() }
            else { default.into() }
        });
    }
    if let Some(reason) = lfm3_without.filter(|_| automatic) { eprintln!("note: LFM3 serves without a drafter: {reason}"); }
    if args.speculator == "auto" && family != "qwen4" { args.speculator = default.into(); }
    anyhow::ensure!(["auto", "off", "mtp", "dspark", "dflash2", "dfly2"].contains(&args.speculator.as_str()), "unknown SPECULATOR={}", args.speculator);
    anyhow::ensure!(!(args.no_speculator && args.include_speculator), "--no-speculator conflicts with --include-speculator");
    if args.no_speculator {
        anyhow::ensure!(args.drafter_snapshot.is_none() && args.role.as_deref() != Some("drafter"), "--no-speculator conflicts with drafter inputs/role");
        args.speculator = "off".into();
    } else if (args.include_speculator || args.drafter_snapshot.is_some()) && args.speculator == "off" {
        args.speculator = if matches!(family, "kimi_k3" | "muse_spark" | "muse_glimmer" | "qwen4_moe" | "lfm3") && args.drafter_snapshot.is_some() { "dflash2".into() }
            else if matches!(family, "mimo_v2" | "qwen4_moe") && args.include_speculator { "mtp".into() }
            else { default.into() };
        anyhow::ensure!(args.speculator != "off", "this family has no default speculator");
    }
    let enabled = match (family, args.speculator.as_str()) {
        (_, "off") | ("hy4" | "hy4_flash", "dfly2") | ("qwen3_5", "dspark" | "mtp") | ("kimi_k3", "dflash2"|"dspark") | ("muse_spark" | "muse_glimmer" | "inkling2_mini" | "lfm3", "dflash2") | ("glm5" | "glm54", "dflash2") | ("glm5_flash", "dflash2" | "dspark")
        | ("ling33", "dspark") | ("mimo_v2", "dflash2" | "mtp") | ("qwen4", "auto") | ("qwen4" | "qwen4_moe" | "step5", "mtp") | ("qwen4_moe", "dflash2")
        | ("deepseek_v4" | "deepseek_v41" | "mistral_large4" | "minimax_m3" | "inkling2" | "inkling2_mini" | "ernie55_flash" | "ergo", "dspark") => true,
        (_, "mtp") if declared_mtp.is_some() => true,
        _ => false,
    };
    anyhow::ensure!(enabled, "SPECULATOR={} does not apply to {family}", args.speculator);
    if family == "qwen4_moe" {
        if args.speculator == "off" || args.speculator == "dflash2" {
            args.native_mtp_layers = 0;
        } else if args.speculator == "mtp" {
            let explicit = args.explicit_settings.contains("native_mtp_layers").then_some(args.native_mtp_layers);
            let configured = cfg.get("SPECULATOR_DEPTH").filter(|value| !value.is_empty())
                .map(|value| value.parse::<usize>().context("SPECULATOR_DEPTH")).transpose()?;
            let depth = clamp_qwen4_moe_mtp_depth(explicit.or(configured).unwrap_or(3));
            if depth == 0 {
                args.speculator = "off".into();
                args.native_mtp_layers = 0;
            } else {
                args.native_mtp_layers = depth;
            }
        }
    }
    if let (Some(entry), Some(policy)) = (family_entry, declared_mtp) {
        apply_declared_native_mtp_policy(args, snapshot, view, entry, policy, cfg)?;
    }
    if family == "qwen4_moe" && args.kv.qwen.bms_layout().is_some() {
        anyhow::ensure!(
            args.speculator != "mtp",
            "Qwen4 MoE BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=dflash2 or off"
        );
    }
    if family == "qwen3_5" && args.speculator == "mtp" {
        anyhow::ensure!(
            args.kv.dense_qwen != cuteafd_core::GqaRowServingLayout::I4mr,
            "dense Qwen BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off or use external dSpark"
        );
        if named_draft_kv(args, cfg).is_none() {
            args.kv.dense_qwen_draft = cuteafd_core::GqaPlaneKvLayout::Bf16;
        }
        args.kv.dense_qwen_draft.qwen_mtp()?;
    }
    if family == "ernie55_flash" && args.speculator == "dspark" {
        let config = cuteafd_loader_io::read_json_file::<serde_json::Value>(&snapshot.join("config.json"))?;
        let depth = config["dspark_target_layer_ids"].as_array().map_or(0, Vec::len);
        anyhow::ensure!(depth > 0 && args.native_mtp_layers == depth,
            "ERNIE bundled dSpark requires all {depth} checkpoint stages");
    }
    Ok(())
}

/// Sets the snapshot a V4.1 target of `config` drafts from, as the server chooses it, from the arguments and the launch
/// config. A file list of a role that does not load the drafter leaves it out.
fn resolve_v41_drafter(args: &mut PlanArgs, snapshot: &std::path::Path, config: &serde_json::Value,
    cfg: &std::collections::BTreeMap<String, String>) -> Result<()> {
    use cuteafd_loader_placement::families::deepseek_v41::v41_catalog;
    let named = |key: &str| cfg.get(key).filter(|v| !v.is_empty()).map(String::as_str);
    let fitq2 = v41_catalog::fitq2::is_v41_fitq2(config);
    if fitq2 && !needs_drafter(args)? { return Ok(()); }
    args.drafter_snapshot = v41_catalog::drafter::choose(snapshot, fitq2, args.speculator == "dspark", v41_catalog::drafter::Named {
        snapshot: args.drafter_snapshot.as_deref(), model: named("SPECULATOR_MODEL_ID"),
        revision: named("SPECULATOR_MODEL_REVISION"), hf_home: args.hf_home.as_deref() })?;
    Ok(())
}

/// The family that a checkpoint's config names.
fn config_family(snapshot: &std::path::Path, config: &serde_json::Value) -> Option<&'static str> {
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint { view: None, snapshot: snapshot.to_owned(),
        config: config.clone(), quantize_config: None, weight_map: Default::default(),
        tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
    cuteafd_loader::plan::family_registry::detect(&checkpoint).map(|family| family.id())
}

#[cfg(test)]
fn file_args(args: PlanArgs, snapshot: &std::path::Path) -> Result<PlanArgs> {
    let view = args.attention.select(snapshot)?;
    let config = view.config()?;
    let family = config_family(snapshot, &config).unwrap_or("");
    file_args_of(args, snapshot, &view, family, &config)
}

/// Resolve the release defaults or the launcher's plain KEY=VALUE config.
/// Never execute a shell configuration while constructing a file inventory.
/// `view` is the checkpoint that the plan has opened, `family` and `config` what it is.
fn file_args_of(mut args: PlanArgs, snapshot: &std::path::Path, view: &CheckpointView, family: &str,
    config: &serde_json::Value) -> Result<PlanArgs> {
    let cfg = launch_config(args.config.as_deref())?;
    anyhow::ensure!(!family.is_empty(), "unsupported checkpoint family");
    if let Some(model) = cfg.get("MODEL_ID") {
        if !PathBuf::from(&args.model).is_dir() {
            anyhow::ensure!(model == &args.model, "--config MODEL_ID={model} differs from {}", args.model);
        }
    }
    if args.spark_ranks.is_none() {
        if cfg.get("EXPERT_BACKEND").is_some_and(|v| v == "local") { args.spark_ranks = Some(0); }
        else if let Some(ranks) = cfg.get("SPARK_COUNT") { args.spark_ranks = Some(ranks.parse().context("SPARK_COUNT")?); }
    }
    if family == "kimi_k3" {
        if let Some(value) = cfg.get("TP2_DFLASH") {
            let configured = match value.as_str() {
                "on" => true, "off" => false,
                _ => anyhow::bail!("TP2_DFLASH must be on or off"),
            };
            args.tp2_dflash.get_or_insert(configured);
        }
    }
    resolve_speculator_of(&mut args, snapshot, Some(view), family, &cfg)?;
    // File inventories have no admitted layout. Retain the checkpoint-native
    // superset so fetching headers cannot omit a subsequently selected MTP owner.
    if family == "qwen4" && args.speculator == "auto" {
        args.speculator = if args.native_mtp_layers > 0 { "mtp" } else { "off" }.into();
    }
    if family == "deepseek_v41" { resolve_v41_drafter(&mut args, snapshot, config, &cfg)?; }
    if needs_drafter(&args)? && args.drafter_snapshot.is_none() && matches!(args.speculator.as_str(), "dflash2" | "dspark") {
        let model = cfg.get("SPECULATOR_MODEL_ID").filter(|v| !v.is_empty()).map(String::as_str).or(match (family, args.speculator.as_str()) {
                ("qwen3_5", "dspark") => Some("RadixArk/Qwen3.8-27B-DSpark"),
                ("kimi_k3", "dspark") => Some(cuteafd_core::launch_settings::KIMI_K31_DSPARK),
                ("kimi_k3", "dflash2") if args.kimi_k3_target => Some(cuteafd_core::launch_settings::KIMI_K3_DFLASH2),
                ("glm5", "dflash2") => Some("incoai/GLM-5.3-DFlash2"),
                ("muse_spark", "dflash2") => Some("nvidia/Muse-Spark-Open-816B-A42B-DFlash2"),
                ("muse_glimmer", "dflash2") => Some(crate::families::muse_glimmer::draft::DEFAULT_DRAFTER_MODEL),
                ("inkling2_mini", "dflash2") => Some(cuteafd_loader_inkling2::families::inkling2_mini::dflash::MODEL),
                ("glm5_flash", "dflash2") => Some("incoai/GLM-5.3-Flash-DFlash2"),
                ("glm54", "dflash2") => Some(cuteafd_loader_glm54::families::glm54::draft::MODEL),
                ("lfm3", "dflash2") => Some(cuteafd_loader_lfm3::families::lfm3::draft::MODEL),
                ("ling33", "dspark") => Some(cuteafd_loader_ling33::families::ling33::draft::MODEL),
                ("glm5_flash", "dspark") => Some("RedHatAI/GLM-5.3-Flash-speculator.dspark-preview"),
                ("qwen4_moe", "dflash2") => Some(cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID),
                ("ergo", "dspark") => Some(cuteafd_loader_ergo::families::ergo::DSPARK_MODEL),
                _ => None,
            });
        if let Some(model) = model {
            let hf_home = args.hf_home.clone().unwrap_or_else(default_hf_home);
            let revision = cfg.get("SPECULATOR_MODEL_REVISION").filter(|v| !v.is_empty()).map(String::as_str).or_else(|| {
                    if family == "kimi_k3" && model == cuteafd_core::launch_settings::KIMI_K31_DSPARK {
                        return Some(cuteafd_core::launch_settings::KIMI_K31_DSPARK_REVISION);
                    }
                    if family == "kimi_k3" && model == cuteafd_core::launch_settings::KIMI_K3_DFLASH2 {
                        return Some(cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION);
                    }
                    if family == "inkling2_mini" && model == cuteafd_loader_inkling2::families::inkling2_mini::dflash::MODEL {
                        return Some(cuteafd_loader_inkling2::families::inkling2_mini::dflash::REVISION);
                    }
                    if family == "muse_spark" && model == "nvidia/Muse-Spark-Open-816B-A42B-DFlash2" {
                        return Some("22e2669e4c60689f9bff0749a34d9d8e59ce7cd6");
                    }
                    if family == "muse_glimmer" && model == crate::families::muse_glimmer::draft::DEFAULT_DRAFTER_MODEL {
                        return Some(crate::families::muse_glimmer::draft::DEFAULT_DRAFTER_REVISION);
                    }
                    if family == "qwen4_moe" && model == cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID {
                        return Some(cuteafd_loader_qwen4::families::qwen4::draft_prefix::REVISION);
                    }
                    if family == "glm54" && model == cuteafd_loader_glm54::families::glm54::draft::MODEL {
                        return Some(cuteafd_loader_glm54::families::glm54::draft::REVISION);
                    }
                    if family == "lfm3" && model == cuteafd_loader_lfm3::families::lfm3::draft::MODEL {
                        return Some(cuteafd_loader_lfm3::families::lfm3::draft::REVISION);
                    }
                    if family == "ling33" && model == cuteafd_loader_ling33::families::ling33::draft::MODEL {
                        return Some(cuteafd_loader_ling33::families::ling33::draft::REVISION);
                    }
                    if family == "ergo" && model == cuteafd_loader_ergo::families::ergo::DSPARK_MODEL {
                        return Some(cuteafd_loader_ergo::families::ergo::DSPARK_REVISION);
                    }
                    (family == "qwen3_5" && args.speculator == "dspark"
                        && model == "RadixArk/Qwen3.8-27B-DSpark")
                        .then_some("85ef153be924f17ce4bf62726954eeaa4a73e854")
                });
            let missing = || format!("drafter {model} is unavailable; run `nest hf download {model}{}` or set SPECULATOR=off",
                revision.map(|r| format!(" --revision {r}")).unwrap_or_default());
            args.drafter_snapshot = Some(resolve_snapshot_at_revision(model, Some(&hf_home), revision).with_context(missing)?
                .snapshot_path.with_context(missing)?);
        }
    }
    if let Some(mode) = cfg.get("VISION") { args.vision = mode.parse().map_err(anyhow::Error::msg)?; }
    if family == "deepseek_v41" {
        resolve_plan_audio_config(&mut args, &cfg)?;
        resolve_v41_audio(&mut args, &cfg)?;
    } else {
        if let Some(mode) = cfg.get("AUDIO") { args.audio = mode.parse().map_err(anyhow::Error::msg)?; }
        args.audio = cuteafd_loader_plan::plan::resolve_audio_config(args.audio, snapshot, config)?;
    }
    Ok(args)
}

fn attach_snapshots(manifest: &mut cuteafd_loader_plan::plan::files::FileManifest,
    roles: &[cuteafd_loader_plan::plan::files::ReadRole], args: &PlanArgs,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<()> {
    use cuteafd_loader_plan::{plan::files::manifest_standalone, plan::files::ReadRole};
    let coordinator = roles.iter().any(|r| matches!(r, ReadRole::Coordinator { .. }));
    let spark = roles.iter().any(|r| matches!(r, ReadRole::Spark { .. }));
    let drafter_role = coordinator || roles.contains(&ReadRole::Drafter) || roles.contains(&ReadRole::ExternalDrafter);
    let v41_drafter = drafts_from_official_v41("deepseek_v41", &args.speculator, &view.config()?);
    let root = PathBuf::from(&manifest.snapshot);
    if drafter_role && args.speculator == "dflash2" && args.drafter_snapshot.is_none() {
        cuteafd_loader_plan::plan::files::include_directory(manifest, &root, "dflash")?;
    }
    if drafter_role && args.speculator == "dspark" && args.drafter_snapshot.is_none() && root.join("dspark").is_dir() {
        cuteafd_loader_plan::plan::files::include_directory(manifest, &root, "dspark")?;
    }
    let spark_engram = spark && match args.engram_placement {
        crate::cli::EngramPlacementArg::Spark => true,
        crate::cli::EngramPlacementArg::Auto => !args.engram_warm && !args.mapped_scale_preload_gib.is_explicit_nonzero(),
        crate::cli::EngramPlacementArg::Local => false,
    };
    if spark_engram {
        let fp8 = view.primary_engram_fp8_files();
        if !fp8.is_empty() {
            cuteafd_loader_plan::plan::files::include_files(manifest, &root, fp8);
        } else if view.fitq2().is_none() {
            let inventory = cuteafd_loader_placement::plan::checkpoint::Checkpoint::inventory_view(view)?;
            if let Some(family) = cuteafd_loader::plan::family_registry::detect(&inventory) {
                if matches!(family.id(), "deepseek_v41" | "qwen4" | "qwen4_moe") {
                    let model = family.open(&inventory)?;
                    let mapped: std::collections::BTreeSet<String> = inventory.tensor_names()
                        .filter(|name| family.classify(model.spec(), name)
                            .is_some_and(|role| role.component == cuteafd_loader_plan::plan::Component::MappedTable))
                        .filter_map(|name| inventory.weight_map.get(name).cloned())
                        .collect();
                    if !mapped.is_empty() {
                        cuteafd_loader_plan::plan::files::include_files(manifest, &root, mapped);
                    }
                }
            }
        }
    }
    let configured = [
        ("drafter", &args.drafter_snapshot, coordinator && args.speculator != "off"
            || roles.iter().any(|r| matches!(r, ReadRole::Drafter | ReadRole::ExternalDrafter | ReadRole::Coordinator { speculator: true, .. }))),
        ("vision", &args.vision_snapshot, roles.contains(&ReadRole::Vision)),
        ("audio", &args.audio_snapshot, roles.contains(&ReadRole::Audio)),
    ];
    for (role, path, enabled) in configured {
        let Some(path) = path.as_ref().filter(|_| enabled) else { continue };
        // The official V4.1 checkpoint is a drafter by three of its shards; a snapshot may hold just those.
        manifest.additional_snapshots.push(if role == "drafter" && v41_drafter {
            cuteafd_loader_plan::plan::files::manifest_from_files(path, role.into(),
                cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::files(path)?)?
        } else { manifest_standalone(path, role)? });
    }
    if coordinator {
        if let Some(companion) = with_engram_source(args, view.clone())?.companion() {
            let mut files = companion.shards().into_iter().map(|shard| Ok(std::path::Path::new(shard)
                .strip_prefix(companion.snapshot())?.to_string_lossy().into_owned())).collect::<Result<std::collections::BTreeSet<_>>>()?;
            let companion_view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                companion.snapshot(),
                cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            )?;
            files.extend(companion_view.open_required_files());
            let mut extra = cuteafd_loader_plan::plan::files::manifest_from_files_view(
                companion.snapshot(), "engram".into(), files, Some(&companion_view))?;
            if extra.repo_id.is_none() {
                extra.repo_id = companion.id().map(str::to_owned);
            }
            if extra.revision.is_none() {
                extra.revision = companion.revision().map(str::to_owned);
            }
            manifest.additional_snapshots.push(extra);
        }
    }
    manifest.total_bytes = manifest.additional_snapshots.iter().fold(manifest.total_bytes, |sum, repo|
        sum.and_then(|sum| sum.checked_add(repo.total_bytes?)));
    Ok(())
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// One SSH session for the entire file inventory, preserving input order.
fn remote_sizes(host: &str, root: &std::path::Path, files: &[cuteafd_loader_plan::plan::files::RequiredFile]) -> Result<Vec<Option<u64>>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("ssh").args([host,
        "while IFS= read -r path; do if test -f \"$path\"; then stat -Lc %s -- \"$path\" || exit 1; else printf '%s\\n' '-'; fi; done"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    let list = files.iter().map(|file| format!("{}\n", root.join(&file.path).display())).collect::<String>();
    child.stdin.take().context("SSH size list stdin")?.write_all(list.as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(output.status.success(), "host {host}: inspecting file sizes failed");
    parse_remote_sizes(host, &String::from_utf8(output.stdout)?, files.len())
}

fn parse_remote_sizes(host: &str, output: &str, count: usize) -> Result<Vec<Option<u64>>> {
    let sizes = output.lines().map(|line| {
        if line == "-" { Ok(None) } else { Ok(Some(line.parse::<u64>()?)) }
    }).collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(sizes.len() == count, "host {host}: expected {count} size results, got {}", sizes.len());
    Ok(sizes)
}

fn source_location(value: Option<&str>, snapshot: &std::path::Path) -> Result<(Option<String>, PathBuf)> {
    let value = value.map(str::to_owned).unwrap_or_else(|| snapshot.display().to_string());
    let (host, path) = if let Some((host, path)) = value.split_once(':') {
        anyhow::ensure!(!host.is_empty() && !host.starts_with('-') && host.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-@".contains(&c)), "invalid source host {host}");
        (Some(host.to_owned()), PathBuf::from(path))
    } else { (None, PathBuf::from(value)) };
    anyhow::ensure!(path.is_absolute() && !path.to_string_lossy().contains(['\n', '\r']), "source needs an absolute snapshot path");
    Ok((host, path))
}

fn transfer(snapshot: &std::path::Path, manifest: &cuteafd_loader_plan::plan::files::FileManifest,
    args: &PlanArgs) -> Result<()> {
    use anyhow::ensure;
    use std::io::Write;
    use std::process::Command;
    ensure!(manifest.additional_snapshots.is_empty(), "fetch separate snapshot roots individually; additional repos are listed in --files --json");
    let automatic = args.source.as_deref() == Some("auto");
    let (source_host, source_path) = source_location(if automatic { None } else { args.source.as_deref() }, snapshot)?;
    if automatic {
        use std::process::Command;
        let local = Command::new("hostname").arg("-s").output().ok()
            .and_then(|o| String::from_utf8(o.stdout).ok()).map(|s| s.trim().to_owned());
        let placement = manifest.repo_id.as_ref().and_then(|repo| {
            let selector = format!("hf:{repo}{}", manifest.revision.as_ref().map(|r| format!("@{r}")).unwrap_or_default());
            Command::new("nest").args(["where", &selector, "--json"]).output().ok()
                .filter(|o| o.status.success()).and_then(|o| serde_json::from_slice::<serde_json::Value>(&o.stdout).ok())
        });
        let sealed = snapshot.starts_with("/mnt/sparknest") && placement.as_ref()
            .and_then(|v| v["hosts"].as_array()).is_some_and(|hosts| hosts.iter().any(|host|
                host["ready"] == true && host["host"].as_str() == local.as_deref()));
        if sealed { eprintln!("source auto: sealed local sparknest copy at {}", snapshot.display()); }
        else if snapshot.starts_with("/mnt/sparknest") {
            eprintln!("source auto: no sealed local copy; streaming from sparknest at {}", snapshot.display());
        } else { eprintln!("source auto: using local snapshot {} (no sparknest discovery)", snapshot.display()); }
    }
    let destination = args.destination.as_ref().context("--fetch needs --destination")?;
    ensure!(destination.is_absolute(), "destination must be an absolute snapshot directory");
    let host = args.host.as_deref();
    if let Some(host) = host {
        ensure!(!host.starts_with('-') && host.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-@".contains(&c)),
            "invalid SSH host {host}");
    }
    let available = |program: &str| Command::new("sh").args(["-c", &format!("command -v {program} >/dev/null")])
        .status().is_ok_and(|s| s.success());
    let installed_remote = |host: &str| Command::new("ssh").args([host, "command -v rdmasync >/dev/null"])
        .status().is_ok_and(|s| s.success());
    let remote_rdma = host.is_none_or(installed_remote) && source_host.as_deref().is_none_or(installed_remote);
    let program = if (host.is_some() || source_host.is_some()) && available("rdmasync") && remote_rdma { "rdmasync" } else {
        eprintln!("warning: rdmasync unavailable on both ends; using rsync over SSH/local transport");
        "rsync"
    };
    ensure!(!destination.to_string_lossy().contains(['\n', '\r']), "destination contains a line break");
    for file in &manifest.files {
        ensure!(!file.path.contains(['\n', '\r']) && !std::path::Path::new(&file.path).is_absolute()
            && std::path::Path::new(&file.path).components().all(|c| matches!(c, std::path::Component::Normal(_))),
            "unsafe file-list path {}", file.path);
    }
    let source_sizes = if let Some(host) = source_host.as_deref() { remote_sizes(host, &source_path, &manifest.files)? }
        else { manifest.files.iter().map(|file| source_path.join(&file.path).metadata().ok()
            .filter(|m| m.is_file()).map(|m| m.len())).collect() };
    for (file, actual) in manifest.files.iter().zip(&source_sizes) {
        ensure!(actual.is_some(), "source host {} lacks {}", source_host.as_deref().unwrap_or("local"), file.path);
        if let Some(expected) = file.bytes { ensure!(*actual == Some(expected), "source {} size {:?}, expected {expected}", file.path, actual); }
    }
    let existing_sizes = if let Some(host) = host { remote_sizes(host, destination, &manifest.files)? }
        else { manifest.files.iter().map(|file| destination.join(&file.path).metadata().ok()
            .filter(|m| m.is_file()).map(|m| m.len())).collect() };
    let mut selected = Vec::new();
    let mut bytes = 0u64;
    for ((file, existing), source_bytes) in manifest.files.iter().zip(existing_sizes).zip(&source_sizes) {
        let source_bytes = source_bytes.context("source size missing after validation")?;
        if args.force || existing != Some(source_bytes) {
            bytes = bytes.checked_add(source_bytes).context("transfer bytes overflow")?;
            selected.push(file);
        }
    }
    let list = selected.iter().map(|file| format!("{}\n", file.path)).collect::<String>();
    let src = if host.is_none() { source_host.as_deref().map_or_else(|| format!("{}/", source_path.display()),
        |peer| format!("{peer}:{}/", source_path.display())) } else { format!("{}/", source_path.display()) };
    let dest = host.map_or_else(|| format!("{}/", destination.display()),
        |host| format!("{host}:{}/", destination.display()));
    let list_arg = "--files-from=-";
    let mut command = Command::new(program);
    // -L materializes HF blob symlinks as ordinary snapshot files accepted by
    // every loader. Never retain links pointing outside the destination cache.
    command.args(["-aL", "--info=progress2", "--protect-args", list_arg]);
    if args.force { command.arg("--ignore-times"); }
    else { command.arg("--size-only"); }
    command.args([&src, &dest]);
    // rsync cannot copy between two remote endpoints. Run it on the source
    // peer, which pushes to the selected target using its normal SSH access.
    if let Some(peer) = source_host.as_deref().filter(|_| host.is_some()) {
        let remote = std::iter::once(program.to_string()).chain(command.get_args().map(|a| shell_quote(&a.to_string_lossy())))
            .collect::<Vec<_>>().join(" ");
        command = Command::new("ssh");
        if args.forward_agent { command.arg("-A"); }
        command.args([peer, &remote]);
    }
    eprintln!("host {}: {} files, {bytes} bytes", host.unwrap_or("local"), selected.len());
    if args.dry_run {
        let rendered = std::iter::once(command.get_program().to_string_lossy().into_owned()).chain(command.get_args().map(|a| shell_quote(&a.to_string_lossy())))
            .collect::<Vec<_>>().join(" ");
        println!("{rendered}");
        for file in &selected {
            let size = manifest.files.iter().position(|entry| entry.path == file.path)
                .and_then(|index| source_sizes[index]).context("selected source size")?;
            println!("{size}\t{}", file.path);
        }
        return Ok(());
    }
    if host.is_none() { std::fs::create_dir_all(destination)?; }
    if let Some(host) = host {
        let status = Command::new("ssh").args([host, &format!("mkdir -p -- {}", shell_quote(&destination.display().to_string()))]).status()?;
        ensure!(status.success(), "host {host}: cannot create snapshot destination");
    }
    let mut child = command.stdin(std::process::Stdio::piped()).spawn()
        .with_context(|| format!("starting {program} for host {}", host.unwrap_or("local")))?;
    child.stdin.take().context("transfer list stdin")?.write_all(list.as_bytes())?;
    let status = child.wait()?;
    ensure!(status.success(), "host {} transfer failed ({status}); files: {:?}", host.unwrap_or("local"),
        selected.iter().map(|f| &f.path).collect::<Vec<_>>());
    let actual_sizes = if let Some(host) = host { remote_sizes(host, destination, &manifest.files)? }
        else { manifest.files.iter().map(|file| destination.join(&file.path).metadata().ok()
            .filter(|m| m.is_file()).map(|m| m.len())).collect() };
    for ((file, actual), expected) in manifest.files.iter().zip(actual_sizes).zip(source_sizes) {
        ensure!(actual == expected && actual.is_some(), "host {}: {} size {actual:?}, expected {expected:?}", host.unwrap_or("local"), file.path);
    }
    if destination.parent().and_then(|p| p.file_name()).is_some_and(|name| name == "snapshots") {
        let refs = destination.parent().and_then(|p| p.parent()).context("HF cache root")?.join("refs");
        let revision = destination.file_name().context("snapshot revision")?.to_string_lossy();
        if let Some(host) = host {
            let reference = shell_quote(&refs.join("main").display().to_string());
            let script = format!("mkdir -p -- {} && {{ test -e {reference} || (set -C; printf '%s\\n' {} > {reference}); }}",
                shell_quote(&refs.display().to_string()), shell_quote(&revision));
            ensure!(Command::new("ssh").args([host, &script]).status()?.success(), "host {host}: cannot create refs/main");
        } else {
            std::fs::create_dir_all(&refs)?;
            match std::fs::OpenOptions::new().write(true).create_new(true).open(refs.join("main")) {
                Ok(mut file) => writeln!(file, "{revision}")?,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {},
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_unit_options_carry_an_explicit_non_cli_host() {
        use clap::Parser;
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from(
            ["cuteafd", "plan", "/unused"]).unwrap().command else { panic!("plan") };
        request.test_host_memory = Some((20 << 30, 3 << 30));
        let options = options(&request).unwrap();
        assert!(options.layout.is_none());
        assert_eq!(options.inventory_host_memory, request.test_host_memory);
        assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/unused",
            "--test-host-memory", "20GiB"]).is_err());
    }
    use cuteafd_loader_placement::{plan::testing::mimo_flash_config, plan::testing::mimo_flash_tensors, plan::testing::mimo_pro_config, plan::testing::mimo_pro_tensors, plan::testing::write_snapshot};

    fn configured_context(flags: &[&str]) -> cuteafd_loader_placement::placement::planner::Context {
        use clap::Parser;
        // The retired Muse Core-K6 min recipe's declared serving context (#637).
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("muse-min.config");
        std::fs::write(&config, "MAX_CONTEXT_TOKENS=634304\n").unwrap();
        let argv = [vec!["cuteafd", "plan", "model", "--layout", "--config", config.to_str().unwrap()],
            flags.to_vec()].concat();
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from(argv).unwrap().command
            else { panic!("plan") };
        let cfg = launch_config(request.config.as_deref()).unwrap();
        resolve_context_tokens(&mut request, &cfg).unwrap();
        let layout = options(&request).unwrap().layout.unwrap();
        let value = flags.get(1).copied().unwrap_or(&cfg["MAX_CONTEXT_TOKENS"]);
        let crate::cli::Commands::ServeMuse(serve) = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-muse", "--snapshot", "/model", "--native-lib", "/native.so",
            "--max-context-tokens", value]).unwrap().command else { panic!("serve-muse") };
        let served = cuteafd_loader_placement::placement::planner::Context::resolve(1048576, serve.max_context);
        let planned = cuteafd_loader_placement::placement::planner::Context::resolve(1048576,
            (layout.context_tokens > 0).then_some(layout.context_tokens));
        assert_eq!(planned, served);
        planned
    }

    #[test]
    fn installed_kimi_min_auto_context_matches_serve_and_admitted_pool() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader_placement::placement::planner::Context;
        let config = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../examples/configs/kimi-k31-exl3-k2-mc-min.config");
        let cfg = launch_config(Some(&config))?;
        let hf_home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").map(PathBuf::from)
            .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required");
        let snapshot = cuteafd_loader_io::model_cache_dir(&hf_home, &cfg["MODEL_ID"])
            .join("snapshots").join(&cfg["MODEL_REVISION"]);
        anyhow::ensure!(snapshot.is_dir(), "required installed Kimi checkpoint missing: {}", snapshot.display());
        let manifest = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        anyhow::ensure!(manifest.is_file(), "installed Kimi context check requires {}", manifest.display());
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "plan", snapshot.to_str().unwrap(), "--layout", "--config", config.to_str().unwrap(),
            "--rtx", "1", "--spark-ranks", "6", "--core-view", &cfg["CORE_VIEW"], "--speculator", "dspark",
            "--vision", "off", "--audio", "off",
            "--workspace-manifest", manifest.to_str().unwrap(), "--prefill-rows", "1024",
            "--spark-memory-cap", "118111600640"])?;
        let crate::cli::Commands::Plan(mut request) = cli.command else { panic!("plan") };
        request.memory = cli.memory;
        request.hf_home = Some(hf_home);
        resolve_context_tokens(&mut request, &cfg)?;
        let mut request = file_args(request, &snapshot)?;
        let mut selected = options(&request)?;
        resolve_speculator(&mut request, &snapshot, "kimi_k3", &cfg)?;
        selected.layout.as_mut().unwrap().kimi_drafter_snapshot = request.drafter_snapshot.clone();
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot, request.attention.core_view)?;
        let report = cuteafd_loader::plan::testing::BudgetedPlanInput::open_view(&view)?.plan(&selected)?;
        anyhow::ensure!(report.fits && report.placement_supported, "installed Kimi minimum refused: {:?}", report.hints);
        let memory = report.memory_layout.context("installed Kimi minimum memory layout")?;
        let checkpoint: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let maximum = cuteafd_loader_placement::serving_capacity::checkpoint_context_limit(&checkpoint)?.context("Kimi model maximum")?;
        let crate::cli::Commands::ServeKimi(serve) = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-kimi", "--snapshot", snapshot.to_str().unwrap(), "--native-lib", "/native.so",
            "--max-context-tokens", cfg.get("MAX_CONTEXT_TOKENS").map(String::as_str).unwrap_or("auto")])?.command
            else { panic!("serve-kimi") };
        let served = crate::shared::context::pool_context("kimi_k3",
            Context::resolve(maximum, serve.max_context.map(|tokens| tokens as u64)), memory.pool_tokens as usize)?;
        assert_eq!(served as u64, maximum.min(memory.pool_tokens));
        assert!(served <= cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT);
        assert!(memory.notes.iter().any(|note| note.starts_with(&format!("Kimi API max context: {served} tokens;"))),
            "{:?}", memory.notes);
        Ok(())
    }

    /// The `plan` command takes one size for every GPU. This gives the same planner the unequal
    /// totals two RTX PRO 6000 cards in one host reported (#68), for each attention placement
    /// and opt-in record of the official FP8 checkpoint, both ways around.
    #[test]
    #[ignore = "reads the installed zai-org/GLM-5.3-Flash headers via CUTEAFD_DEPLOYMENT_TEST_HF_HOME"]
    fn installed_official_flash_plans_every_record_on_unequal_gpus() -> Result<()> {
        use clap::Parser;
        let hf_home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").map(PathBuf::from)
            .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required");
        let snapshot = cuteafd_loader_io::model_cache_dir(&hf_home, "zai-org/GLM-5.3-Flash")
            .join("snapshots/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a");
        let manifest = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        let config = std::collections::BTreeMap::new();
        for sparks in [2, 4] {
            for placement in ["heads", "layers"] {
                for record in ["bf16", "i8", "i4", "fp8"] {
                    for totals in [[101_396_774_912, 101_393_629_184], [101_393_629_184, 101_396_774_912]] {
                        let label = format!("{record} {placement} {sparks} Sparks {totals:?}");
                        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", snapshot.to_str().unwrap(),
                            "--layout", "--rtx", "2", "--attention-placement", placement, "--mla-kv-cache", record,
                            "--vision", "auto", "--audio", "off", "--speculator", "dflash2", "--core-view", "original",
                            "--concurrency", "16", "--prefix-cache-entries", "20", "--kda-fp8", "off",
                            "--draft-kv-cache", "fp8", "--workspace-manifest", manifest.to_str().unwrap()])?;
                        let crate::cli::Commands::Plan(mut request) = cli.command else { panic!("plan") };
                        request.memory = cli.memory;
                        request.hf_home = Some(hf_home.clone());
                        request.spark_ranks = Some(sparks);
                        resolve_family_config(&mut request, "glm5_flash", &config)?;
                        resolve_speculator(&mut request, &snapshot, "glm5_flash", &config)?;
                        resolve_settings(&mut request, "glm5_flash", &config)?;
                        let view = request.attention.select(&snapshot)?;
                        let mut options = options(&request)?;
                        options.vision = glm_flash_vision_view(&request, "glm5_flash", &view);
                        let ownership = cuteafd_loader_plan::plan::spec::DraftOwnership::selected("glm5_flash", &request.speculator);
                        options.draft_ownership = Some(ownership);
                        let tp2_dflash = tp2_dflash(&request, "glm5_flash", &config)?;
                        let layout = options.layout.as_mut().unwrap();
                        layout.tp2_dflash = tp2_dflash;
                        if !ownership.uses_checkpoint() { layout.native_mtp_layers = 0; }
                        layout.rtx_bytes = totals.to_vec();
                        let report = cuteafd_loader::plan::open_view(&view)?
                            .plan_spark_count(&options, sparks, Some(sparks))?;
                        anyhow::ensure!(report.fits && report.placement_supported, "{label} refused: {:?}", report.hints);
                        let memory = report.memory_layout.as_ref().context("memory layout")?;
                        let placed = report.solver_placement.as_ref().context("placement")?;
                        let owner = placed.layers.iter().find_map(|layer| match layer.mode {
                            cuteafd_loader_placement::placement::LayerMode::Whole { gpu, .. } => Some(gpu), _ => None });
                        assert_eq!(owner.is_some(), placement == "layers", "{label}");
                        eprintln!("plan: {label}: pool {} expert layers {} first owner {owner:?}",
                            memory.pool_tokens, placed.onboard_layers);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn plan_config_uses_configured_muse_context_pin() {
        use cuteafd_loader_placement::{placement::planner::Context, placement::planner::Pin};
        assert_eq!(configured_context(&[]), Context { maximum: 1048576, pin: Pin::Exact(634304) });
    }

    #[test]
    fn plan_context_cli_overrides_configured_muse_context() {
        use cuteafd_loader_placement::{placement::planner::Context, placement::planner::Pin};
        assert_eq!(configured_context(&["--max-context-tokens", "131072"]),
            Context { maximum: 1048576, pin: Pin::Exact(131072) });
        assert_eq!(configured_context(&["--max-context-tokens", "auto"]), Context::automatic(1048576));
    }

    #[test]
    fn plan_config_context_omitted_or_empty_stays_automatic() {
        for configured in [None, Some(""), Some("auto")] {
            let mut request = args(std::path::Path::new("model"), 4, false);
            request.context_tokens = None;
            let cfg = configured.map(|value| ("MAX_CONTEXT_TOKENS".into(), value.into()))
                .into_iter().collect();
            resolve_context_tokens(&mut request, &cfg).unwrap();
            assert_eq!(options(&request).unwrap().layout.unwrap().context_tokens, 0);
        }
    }

    #[test]
    fn plan_config_context_rejects_non_launcher_values() {
        for value in ["0", "-1", "+1", "01", "1048577", "18446744073709551616"] {
            let mut request = args(std::path::Path::new("model"), 4, false);
            request.context_tokens = None;
            let cfg = [("MAX_CONTEXT_TOKENS".into(), value.into())].into_iter().collect();
            assert!(resolve_context_tokens(&mut request, &cfg).unwrap_err().to_string()
                .contains("MAX_CONTEXT_TOKENS: context must be auto or a positive integer in 1..1048576"), "{value}");
        }
    }

    #[test]
    fn plan_prefill_waves_and_span_reach_both_layout_fields() {
        use clap::Parser;
        let parse = |argv: &[&str]| match crate::cli::Cli::try_parse_from(argv).unwrap().command {
            crate::cli::Commands::Plan(args) => options(&args).unwrap().layout.unwrap(),
            _ => panic!("expected plan command"),
        };
        let layout = parse(&["cuteafd", "plan", "model", "--layout", "--prefill-waves", "2",
            "--prefill-span-rows", "8192"]);
        assert_eq!((layout.prefill_lanes, layout.prefill_waves, layout.prefill_span_rows), (2, 2, Some(8192)));
        let default = parse(&["cuteafd", "plan", "model", "--layout"]);
        assert_eq!((default.prefill_lanes, default.prefill_waves, default.prefill_span_rows), (0, 1, None));
    }

    #[test]
    fn online_expert_swaps_keep_normal_automatic_and_explicit_drafting() {
        use cuteafd_core::expert_cache::ExpertSwapBoundary::{Off, On, Static};
        let target = tempfile::tempdir().unwrap();
        let dir = target.path();
        let empty = std::collections::BTreeMap::new();
        std::fs::write(dir.join("config.json"), hy4_flash_serving_config(true).to_string()).unwrap();

        // Option C3 (`#1520` Step 4, Decision #455): `off`, `static`, and `on` share identical
        // automatic and explicit speculator resolution across all 6 FITQ 2.0 paging families.
        for mode in [Off, Static, On] {
            let mut glm54_req = args(dir, 1, false);
            glm54_req.expert_swap_boundary = mode;
            resolve_speculator(&mut glm54_req, dir, "glm54", &empty).unwrap();
            assert_eq!(glm54_req.speculator, "dflash2", "{mode}");

            let mut hy4_req = args(dir, 1, false);
            hy4_req.expert_swap_boundary = mode;
            resolve_speculator(&mut hy4_req, dir, "hy4_flash", &empty).unwrap();
            assert_eq!(hy4_req.speculator, "dfly2", "{mode}");

            let mut glmf_req = args(dir, 1, false);
            glmf_req.expert_swap_boundary = mode;
            glmf_req.hf_home = Some(dir.to_owned());
            let error = resolve_speculator(&mut glmf_req, dir, "glm5_flash", &empty).unwrap_err();
            assert!(
                format!("{error:#}").contains("default drafter"),
                "{mode}: expected default drafter probe, got {error:#}"
            );

            let mut qwen_req = args(dir, 1, false);
            qwen_req.expert_swap_boundary = mode;
            resolve_speculator(&mut qwen_req, dir, "qwen4_moe", &empty).unwrap();
            assert_eq!(qwen_req.speculator, "off", "{mode}");
            let mut qwen_mtp = args(dir, 1, false);
            qwen_mtp.expert_swap_boundary = mode;
            qwen_mtp.speculator = "mtp".into();
            resolve_speculator(&mut qwen_mtp, dir, "qwen4_moe", &empty).unwrap();
            assert_eq!(qwen_mtp.speculator, "mtp", "{mode}");
            assert_eq!(qwen_mtp.native_mtp_layers, 3, "{mode}");

            let mut ling_req = args(dir, 1, false);
            ling_req.expert_swap_boundary = mode;
            ling_req.drafter_snapshot = Some(dir.join("draft"));
            resolve_speculator(&mut ling_req, dir, "ling33", &empty).unwrap();
            assert_eq!(ling_req.speculator, "dspark", "{mode}");
        }

        // Explicit named speculators remain preserved under `on`.
        for (family, named) in [
            ("glm5_flash", "dflash2"), ("glm54", "dflash2"), ("hy4_flash", "dfly2"),
            ("ling33", "dspark"), ("qwen4_moe", "mtp"), ("qwen4_moe", "dflash2"),
        ] {
            let mut request = args(dir, 1, false);
            request.expert_swap_boundary = On;
            let config = std::collections::BTreeMap::from([("SPECULATOR".into(), named.into())]);
            resolve_speculator(&mut request, dir, family, &config).unwrap();
            assert_eq!(request.speculator, named, "{family}");
        }
    }

    #[test]
    fn online_expert_swaps_respect_cli_and_config_precedence() {
        use clap::{CommandFactory, FromArgMatches};
        let target = tempfile::tempdir().unwrap();
        let dir = target.path();
        let parse = |flags: &[&str], config: &[(&str, &str)]| {
            let matches = crate::cli::Cli::command().try_get_matches_from(
                ["cuteafd", "plan", dir.to_str().unwrap()].into_iter().chain(flags.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::from_arg_matches(&matches).unwrap().command
                else { unreachable!() };
            request.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
            let cfg = config.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            resolve_config(&mut request, &cfg).unwrap();
            (request, cfg)
        };
        let on = [("EXPERT_SWAP_BOUNDARY", "on")];
        let (request, _) = parse(&["--expert-swap-boundary", "static"], &on);
        assert!(!request.expert_swap_boundary.is_online());
        let (mut request, cfg) = parse(&["--expert-swap-boundary", "on", "--speculator", "auto"],
            &[("EXPERT_SWAP_BOUNDARY", "off"), ("SPECULATOR", "dspark")]);
        assert!(request.expert_swap_boundary.is_online());
        request.hf_home = Some(dir.to_owned());
        let error = resolve_speculator(&mut request, dir, "glm5_flash", &cfg).unwrap_err();
        assert!(format!("{error:#}").contains("default drafter"));
        for (flags, expected) in [
            (&[][..], "dflash2"),
            (&["--include-speculator"][..], "dflash2"),
            (&["--speculator", "dflash2"][..], "dflash2"),
            (&["--no-speculator"][..], "off"),
        ] {
            let (mut request, cfg) = parse(flags, &on);
            assert!(request.expert_swap_boundary.is_online());
            resolve_speculator(&mut request, dir, "glm54", &cfg).unwrap();
            assert_eq!(request.speculator, expected);
        }
        let (mut request, cfg) = parse(&[], &[on[0], ("SPECULATOR", "off")]);
        resolve_speculator(&mut request, dir, "glm5_flash", &cfg).unwrap();
        assert_eq!(request.speculator, "off");
        for depth in ["0", "2"] {
            let (mut request, cfg) = parse(&["--speculator", "mtp", "--native-mtp-layers", depth], &on);
            resolve_speculator(&mut request, dir, "qwen4_moe", &cfg).unwrap();
            assert_eq!(request.speculator, if depth == "0" { "off" } else { "mtp" });
            assert_eq!(request.native_mtp_layers.to_string(), depth);
        }
    }

    #[test]
    fn nemochonk_speculator_defaults_to_mtp_when_weights_present() {
        let with_index = tempfile::tempdir().unwrap();
        std::fs::write(
            with_index.path().join("params.json"),
            r#"{"dim":3072,"mtp":{"num_layers":1,"shortcut_moe":true}}"#,
        ).unwrap();
        std::fs::write(
            with_index.path().join("consolidated.safetensors.index.json"),
            r#"{"weight_map":{"mtp_linear.weight":"consolidated-0001-of-0001.safetensors"}}"#,
        ).unwrap();
        use cuteafd_core::expert_cache::ExpertSwapBoundary::{Off, On, Static};
        let empty = std::collections::BTreeMap::new();
        for mode in [Off, Static, On] {
            let mut request = args(with_index.path(), 4, false);
            request.expert_swap_boundary = mode;
            resolve_speculator(&mut request, with_index.path(), "nemochonk", &empty).unwrap();
            assert_eq!(request.speculator, "mtp", "{mode}");
            assert_eq!(request.native_mtp_layers, 3, "{mode}");
        }
        for (selected, expected, depth) in [("auto", "mtp", 3), ("mtp", "mtp", 3), ("off", "off", 0)] {
            let mut request = args(with_index.path(), 4, false);
            request.expert_swap_boundary = On;
            request.speculator = selected.into();
            resolve_speculator(&mut request, with_index.path(), "nemochonk", &empty).unwrap();
            assert_eq!(request.speculator, expected);
            assert_eq!(request.native_mtp_layers, depth);
        }
        for depth in [0, 2, 99] {
            let mut request = args(with_index.path(), 4, false);
            request.expert_swap_boundary = On;
            request.explicit_settings.insert("native_mtp_layers".into());
            request.native_mtp_layers = depth;
            let result = resolve_speculator(&mut request, with_index.path(), "nemochonk", &empty);
            if depth == 99 {
                assert!(result.unwrap_err().to_string().contains("SPECULATOR_DEPTH"));
            } else {
                result.unwrap();
                assert_eq!(request.speculator, if depth == 0 { "off" } else { "mtp" });
                assert_eq!(request.native_mtp_layers, depth);
            }
        }
        let without_mtp = tempfile::tempdir().unwrap();
        std::fs::write(without_mtp.path().join("params.json"), r#"{"dim":3072}"#).unwrap();
        std::fs::write(
            without_mtp.path().join("consolidated.safetensors.index.json"),
            r#"{"weight_map":{"layers.0.attention.wq_a.weight":"consolidated-0001-of-0001.safetensors"}}"#,
        ).unwrap();
        let empty = std::collections::BTreeMap::new();
        for (dir, selected, cfg, want_spec, want_depth) in [
            (with_index.path(), "auto", empty.clone(), Ok("mtp"), 3usize),
            (with_index.path(), "auto", std::collections::BTreeMap::from([("SPECULATOR_DEPTH".into(), "2".into())]), Ok("mtp"), 2usize),
            (with_index.path(), "off", empty.clone(), Ok("off"), 0usize),
            (without_mtp.path(), "auto", empty.clone(), Ok("off"), 0usize),
            (without_mtp.path(), "mtp", empty.clone(), Err("NemoChonk SPECULATOR=mtp requested, but checkpoint has no MTP layer"), 0usize),
            (with_index.path(), "dspark", empty.clone(), Err("SPECULATOR=dspark does not apply to nemochonk"), 0usize),
            (with_index.path(), "mtp", std::collections::BTreeMap::from([("SPECULATOR_DEPTH".into(), "4".into())]), Err("NemoChonk SPECULATOR_DEPTH must be 1 to 3"), 0usize),
        ] {
            let mut request = args(dir, 4, false);
            request.speculator = selected.into();
            let resolved = resolve_speculator(&mut request, dir, "nemochonk", &cfg)
                .map(|()| (request.speculator.clone(), request.native_mtp_layers));
            match (resolved, want_spec) {
                (Ok((spec, depth)), Ok(want)) => {
                    assert_eq!(spec, want, "{selected} {cfg:?}");
                    assert_eq!(depth, want_depth, "{selected} {cfg:?}");
                    let settings = resolve_settings(&mut request, "nemochonk", &cfg).unwrap();
                    assert_eq!(settings["native_mtp_layers"].value, serde_json::json!(want_depth));
                }
                (Err(err), Err(want)) => assert!(err.to_string().contains(want), "{selected}: {err}"),
                (got, want) => panic!("{selected} {cfg:?}: {got:?} vs {want:?}"),
            }
        }
    }

    #[test]
    fn nemochonk_fitq2_quantized_mtp_pair_proj_defaults_to_mtp_and_honors_off() {
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            tiny_params_json, write_real_package_ragged_nemochonk_snapshot,
        };

        let dir = tempfile::tempdir().unwrap();
        let _cfg = write_real_package_ragged_nemochonk_snapshot(
            dir.path(),
            &tiny_params_json(),
            &|_sub_opt, e, full_blocks| if e % 2 == 0 { full_blocks - 1 } else { full_blocks },
            true,
            true,
            false,
            &|_| {},
        );
        let empty = std::collections::BTreeMap::new();

        // Omitted `--speculator` / `--native-mtp-layers` defaults to `("mtp", 3)` (#1629).
        let mut auto_req = args(dir.path(), 2, false);
        resolve_speculator(&mut auto_req, dir.path(), "nemochonk", &empty).unwrap();
        assert_eq!(auto_req.speculator, "mtp");
        assert_eq!(auto_req.native_mtp_layers, 3);

        // Explicit `--speculator mtp` and `--native-mtp-layers 3` resolve cleanly to `("mtp", 3)`.
        let mut explicit_spec = args(dir.path(), 2, false);
        explicit_spec.speculator = "mtp".into();
        resolve_speculator(&mut explicit_spec, dir.path(), "nemochonk", &empty).unwrap();
        assert_eq!(explicit_spec.speculator, "mtp");
        assert_eq!(explicit_spec.native_mtp_layers, 3);

        let mut explicit_depth = args(dir.path(), 2, false);
        explicit_depth.explicit_settings.insert("native_mtp_layers".into());
        explicit_depth.native_mtp_layers = 3;
        resolve_speculator(&mut explicit_depth, dir.path(), "nemochonk", &empty).unwrap();
        assert_eq!(explicit_depth.speculator, "mtp");
        assert_eq!(explicit_depth.native_mtp_layers, 3);

        // Explicit `--no-speculator` / `--speculator off` disables MTP cleanly.
        let mut off_req = args(dir.path(), 2, false);
        off_req.no_speculator = true;
        resolve_speculator(&mut off_req, dir.path(), "nemochonk", &empty).unwrap();
        assert_eq!(off_req.speculator, "off");
        assert_eq!(off_req.native_mtp_layers, 0);
    }

    #[test]
    fn nemochonk_host_cache_matches_serve_default_and_respects_explicit_auto() {
        use crate::shared::prefix::HostBudget;
        for (setting, explicit, want) in [
            (None, false, HostBudget::Bytes(0)),
            (Some("auto"), false, HostBudget::Auto),
            (Some("768MiB"), false, HostBudget::Bytes(768 << 20)),
            (Some("0"), true, HostBudget::Auto),
        ] {
            let mut request = args(std::path::Path::new("/model"), 0, false);
            if explicit {
                request.explicit_settings.insert("host_cache_bytes".into());
                request.host_cache_bytes = HostBudget::Auto;
            }
            let cfg = setting.into_iter().map(|s| ("HOST_CACHE_BYTES".into(), s.into())).collect();
            resolve_config(&mut request, &cfg).unwrap();
            resolve_family_config(&mut request, "nemochonk", &cfg).unwrap();
            assert_eq!(request.host_cache_bytes, want);
        }
    }

    #[test]
    fn nemochonk_k1_restart_requires_only_active_exports() {
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            nano_params_json, write_consolidated_snapshot,
        };
        let dir = tempfile::tempdir().unwrap();
        write_consolidated_snapshot(dir.path(), &nano_params_json());
        let config = dir.path().join("test.config");
        let manifest = dir.path().join("PROGRAMS.json");
        let check = |speculator: &str, launch: &str| {
            std::fs::write(&config, launch).unwrap();
            let mut req = args(dir.path(), 0, false);
            req.config = Some(config.clone());
            req.workspace_manifest = Some(manifest.clone());
            req.layout = false;
            req.resolve_settings_only = true;
            req.speculator = speculator.into();
            run_plan(req).map_err(|e| format!("{e:#}"))
        };
        let draft = "DRAFT_KV_CACHE=i8\n";
        let target = "GQA_KV_CACHE=i8\n";
        check("off", draft).unwrap();
        check("auto", "").unwrap();
        assert!(check("auto", draft).unwrap_err().contains("PROGRAMS.json"));
        use crate::families::nemochonk::programs::fixtures::mqa_programs;
        use cuteafd_ffi::nemochonk::NemoChonkGeometry;
        let mut available = mqa_programs(NemoChonkGeometry::NANO, 64).unwrap();
        available.extend(mqa_programs(NemoChonkGeometry::NANO, 128).unwrap());
        let publish = |entries: &[serde_json::Value]| {
            std::fs::write(&manifest, serde_json::json!({"programs": entries}).to_string()).unwrap();
        };
        let install = |names: &[&str]| {
            let entries = names.iter().map(|name| {
                available.iter().find(|e| e["name"] == *name).unwrap().clone()
            }).collect::<Vec<_>>();
            publish(&entries);
            entries
        };
        let write = "nemochonk_kv_cache_write_i8_p64_i64";
        let decode = "nemochonk_sparse_mqa_i8_decode_h16_m64";
        let prefill = "nemochonk_sparse_mqa_i8_prefill_h16_m4096";
        install(&[]);
        assert!(check("off", target).unwrap_err().contains(write));
        install(&[write, decode]);
        check("mtp", draft).unwrap();
        assert!(check("off", target).unwrap_err().contains(prefill));
        install(&[write, decode, prefill]);
        check("auto", "GQA_KV_CACHE=i8\nDRAFT_KV_CACHE=i8\n").unwrap();
        for (format, tag, page_bytes) in [("i8:i4", "i8_i4", 26_624), ("i4", "i4", 18_432)] {
            let launch = format!("GQA_KV_CACHE={format}\nDRAFT_KV_CACHE=i8\n");
            let target_write = format!("nemochonk_kv_cache_write_{tag}_p64_i64");
            let target_decode = format!("nemochonk_sparse_mqa_{tag}_decode_h16_m64");
            let target_prefill = format!("nemochonk_sparse_mqa_{tag}_prefill_h16_m4096");
            for speculator in ["off", "mtp"] {
                assert!(check(speculator, &launch).unwrap_err().contains(target_write.as_str()));
            }
            install(&[&target_write, &target_decode, &target_prefill]);
            check("off", &launch).unwrap();
            assert!(check("mtp", &launch).unwrap_err().contains(write));
            let active = install(&[&target_write, &target_decode, &target_prefill, write, decode]);
            check("mtp", &launch).unwrap();
            for (index, field, wrong) in [
                (0, "/geometry/page_bytes", 34_816), (1, "/geometry/row_bytes", 544),
                (2, "/capacity_rows", 64), (4, "/geometry/page_bytes", page_bytes),
            ] {
                let mut stale = active.clone();
                *stale[index].pointer_mut(field).unwrap() = wrong.into();
                publish(&stale);
                let error = check("mtp", &launch).unwrap_err();
                assert!(error.contains(active[index]["name"].as_str().unwrap()), "{error}");
                if index == 4 {
                    check("off", &launch).unwrap();
                }
            }
            install(&[write, decode, prefill]);
        }

        let wide = "GQA_KV_CACHE=i8\nDECODE_ROWS=128\n";
        let wide_decode = "nemochonk_sparse_mqa_i8_decode_h16_m128";
        assert!(check("off", wide).unwrap_err().contains(wide_decode));
        install(&[write, wide_decode, prefill]);
        check("off", wide).unwrap();
    }

    #[test]
    fn nemochonk_kv_cache_resolution_admits_k1_target_and_draft() {
        use cuteafd_core::{GqaPlaneKvLayout as Plane, GqaRowServingLayout as ServingRow};
        let default = resolved_kv("nemochonk", &[]).unwrap().nemochonk;
        assert_eq!(default.dsa, ServingRow::Fp8);
        assert_eq!(default.draft, Plane::Bf16);

        for (raw, expected) in [
            ("bf16", ServingRow::Bf16),
            ("fp8", ServingRow::Fp8),
            ("i8", ServingRow::I8),
            ("i8:i4", ServingRow::I8I4),
            ("i4", ServingRow::I4),
        ] {
            let kv = resolved_kv("nemochonk", &[("GQA_KV_CACHE", raw)]).unwrap().nemochonk;
            assert_eq!(kv.dsa, expected, "GQA_KV_CACHE={raw}");
        }
        for (raw, expected) in [("bf16", Plane::Bf16), ("fp8", Plane::Fp8), ("i8", Plane::I8)] {
            let kv = resolved_kv("nemochonk", &[("DRAFT_KV_CACHE", raw)]).unwrap().nemochonk;
            assert_eq!(kv.draft, expected, "DRAFT_KV_CACHE={raw}");
        }

        // BMS and unsupported splits must fail closed at option resolution.
        for bad_gqa in ["i4m", "i8:i4m", "i4mr", "i8:i4mr", "fp8:bf16", "i4:i8", "int8"] {
            assert!(
                resolved_kv("nemochonk", &[("GQA_KV_CACHE", bad_gqa)]).is_err(),
                "GQA_KV_CACHE={bad_gqa} must fail closed"
            );
        }
        for bad_draft in ["i4", "i4m", "i4mr", "i8:i4", "int8"] {
            assert!(
                resolved_kv("nemochonk", &[("DRAFT_KV_CACHE", bad_draft)]).is_err(),
                "DRAFT_KV_CACHE={bad_draft} must fail closed"
            );
        }
        for wrong_key in ["MLA_KV_CACHE", "SWA_KV_CACHE"] {
            assert!(
                resolved_kv("nemochonk", &[(wrong_key, "fp8")]).is_err(),
                "{wrong_key} must fail closed for nemochonk"
            );
        }
    }

    /// stays off, and other drafter kinds are refused before admission.
    #[test]
    fn ergo_speculator_defaults_to_dspark_only() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = std::collections::BTreeMap::new();
        for (selected, expected) in [("dspark", Ok("dspark")), ("auto", Ok("dspark")), ("off", Ok("off")),
            ("dflash2", Err("SPECULATOR=dflash2 does not apply to ergo")), ("mtp", Err("SPECULATOR=mtp does not apply to ergo"))] {
            let mut request = args(dir.path(), 1, false);
            request.speculator = selected.into();
            let resolved = resolve_speculator(&mut request, dir.path(), "ergo", &cfg).map(|()| request.speculator.clone());
            match (resolved, expected) {
                (Ok(value), Ok(want)) => assert_eq!(value, want, "{selected}"),
                (Err(error), Err(want)) => assert!(error.to_string().contains(want), "{selected}: {error}"),
                (got, want) => panic!("{selected}: {got:?} vs {want:?}"),
            }
        }
    }

    #[test]
    fn glmf_tp2_default_requires_two_gpus_dflash2_and_checkpoint_budget() {
        let dir = tempfile::tempdir().unwrap();
        for rtx in [1, 2] {
            for drafter_gib in [0.0, 12.0] {
                for speculator in ["dflash2", "off", "dspark"] {
                    let mut request = args(dir.path(), 0, false);
                    request.rtx = rtx;
                    request.drafter_gib = drafter_gib;
                    request.speculator = speculator.into();
                    let cfg = Default::default();
                    let eligible = rtx == 2 && drafter_gib == 0.0 && speculator == "dflash2";
                    assert_eq!(tp2_dflash(&request, "glm5_flash", &cfg).unwrap(), eligible);
                    request.tp2_dflash = Some(true);
                    assert_eq!(tp2_dflash(&request, "glm5_flash", &cfg).is_ok(), eligible);
                    request.tp2_dflash = Some(false);
                    let cfg = [("TP2_DFLASH".into(), "on".into())].into_iter().collect();
                    assert!(!tp2_dflash(&request, "glm5_flash", &cfg).unwrap());
                }
            }
        }
    }

    #[test]
    fn glmf_plan_preserves_explicit_drafter_representation_and_rows() {
        use clap::Parser;
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        for (flags, representation, mode) in [
            (vec![], GlmDraftRepresentation::Fp8Only, 0),
            (vec!["--draft-fp8", "false", "--draft-linear", "wide"], GlmDraftRepresentation::Bf16Only, 1),
            (vec!["--draft-fp8", "true", "--draft-linear", "w8a8"], GlmDraftRepresentation::Fp8Only, 2),
        ] {
            let argv = [vec!["cuteafd", "plan", "model", "--layout"], flags].concat();
            let crate::cli::Commands::Plan(request) = crate::cli::Cli::try_parse_from(argv).unwrap().command else { panic!("plan") };
            let layout = options(&request).unwrap().layout.unwrap();
            assert_eq!(layout.glmf_draft_representation, representation);
            assert_eq!(layout.glmf_draft_fp8_mode, mode);
        }
    }

    #[test]
    fn kimi_pairing_accepts_new_mc_revisions_and_k8_but_names_mismatches() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        let target = root.path().join("another-revision");
        let draft = root.path().join("drafter");
        std::fs::create_dir_all(&target)?;
        std::fs::create_dir_all(&draft)?;
        let config = serde_json::json!({"model_type":"kimi_k31","architectures":["KimiK31ForConditionalGeneration"],
            "text_config":{"hidden_size":7168,"vocab_size":163840,"num_hidden_layers":93,"pad_token_id":163839}});
        let mut drafter = serde_json::json!({"speculators_config":{"verifier":{"name_or_path":"Inferact/Kimi-K3.1-Pro",
            "architectures":["KimiK31ForConditionalGeneration"]}},"target_hidden_size":null,
            "transformer_layer_config":{"hidden_size":7168,"vocab_size":163840},"draft_vocab_size":163840,
            "aux_hidden_state_layer_ids":[76,80,84,88,92],"mask_token_id":163839});
        std::fs::write(target.join("config.json"),serde_json::to_vec(&config)?)?;
        std::fs::write(target.join("cuteafd-mc.json"),br#"{"source":{"repo":"moonshotai/Kimi-K3.1-Pro","revision":"another-revision"}}"#)?;
        std::fs::write(draft.join("config.json"),serde_json::to_vec(&drafter)?)?;
        assert!(kimi_content_matches(&target,&draft)?);
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from([
            "cuteafd","plan",target.to_str().unwrap(),"--core-view","k8-compact","--rtx","2",
            "--drafter-snapshot",draft.to_str().unwrap()
        ])?.command else { panic!("plan") };
        resolve_speculator(&mut request,&target,"kimi_k3",&Default::default())?;
        resolve_settings(&mut request,"kimi_k3",&Default::default())?;
        assert_eq!(request.speculator,"dspark"); assert_eq!(request.draft_fp8,Some(true));
        drafter["speculators_config"]["verifier"]["name_or_path"] = serde_json::json!("other/Wrong-Model");
        std::fs::write(draft.join("config.json"),serde_json::to_vec(&drafter)?)?;
        assert!(kimi_content_matches(&target,&draft).unwrap_err().to_string().contains("verifier.name_or_path"));
        request.speculator="dspark".into();
        assert!(resolve_speculator(&mut request,&target,"kimi_k3",&Default::default()).unwrap_err().to_string().contains("verifier.name_or_path"));
        for field in ["hidden_size","vocab_size","aux_hidden_state_layer_ids","mask_token_id"] {
            let mut changed=drafter.clone();
            changed["speculators_config"]["verifier"]["name_or_path"]=serde_json::json!("Inferact/Kimi-K3.1-Pro");
            match field {
                "hidden_size"=>changed["transformer_layer_config"][field]=serde_json::json!(123),
                "vocab_size"=>changed["draft_vocab_size"]=serde_json::json!(123),
                "aux_hidden_state_layer_ids"=>changed[field]=serde_json::json!([94]),
                _=>changed[field]=serde_json::json!(123),
            }
            assert!(kimi_pair_metadata(&config,&changed,&target).unwrap_err().to_string().contains(field));
        }
        Ok(())
    }

    #[test]
    fn native_draft_pairing_checks_checkpoint_geometry_taps_and_token_ids() -> Result<()> {
        let target=serde_json::json!({"architectures":["KimiK31ForConditionalGeneration"],
            "text_config":{"hidden_size":7168,"vocab_size":163840,"num_hidden_layers":93,
                "bos_token_id":163584,"eos_token_id":163586,"pad_token_id":163839}});
        let draft=serde_json::json!({"architectures":["Qwen3DSparkModel"],"num_target_layers":93,
            "hidden_size":7168,"vocab_size":163840,"draft_vocab_size":163840,
            "bos_token_id":163584,"eos_token_id":163586,"pad_token_id":163839,
            "dflash_config":{"mask_token_id":163824,"target_layer_ids":[7,23,67,83,91]}});
        let nonexistent=std::path::Path::new("/native-pairing-needs-no-side-files");
        for architecture in ["Qwen3DSparkModel","DSparkDraftModel","DFlash2DraftModel"] {
            let mut selected=draft.clone();selected["architectures"]=serde_json::json!([architecture]);
            kimi_pair_metadata(&target,&selected,nonexistent)?;
        }
        for field in ["hidden_size","vocab_size","draft_vocab_size","num_target_layers",
            "bos_token_id","eos_token_id","pad_token_id"] {
            let mut changed=draft.clone();changed[field]=serde_json::json!(123);
            assert!(kimi_pair_metadata(&target,&changed,nonexistent).unwrap_err().to_string().contains(field));
        }
        for taps in [serde_json::json!([93]),serde_json::json!([7,7]),serde_json::json!([])] {
            let mut changed=draft.clone();changed["dflash_config"]["target_layer_ids"]=taps;
            assert!(kimi_pair_metadata(&target,&changed,nonexistent).unwrap_err().to_string().contains("target_layer_ids"));
        }
        let mut changed=draft.clone();changed["dflash_config"]["mask_token_id"]=serde_json::json!(163840);
        assert!(kimi_pair_metadata(&target,&changed,nonexistent).unwrap_err().to_string().contains("mask_token_id"));
        Ok(())
    }

    #[test]
    fn automatic_external_drafter_requires_snapshot_and_config_but_off_does_not() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        let target = root.path().join("target");
        std::fs::create_dir_all(&target)?;
        std::fs::write(target.join("config.json"), "{}")?;
        for family in ["glm5_flash", "kimi_k3"] {
            let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", target.to_str().unwrap(), "--rtx", "2"
            ])?.command else { panic!("plan") };
            request.hf_home = Some(root.path().join("hf"));
            let model = if family == "glm5_flash" { GLMF_DEFAULT_DRAFTER } else { cuteafd_core::launch_settings::KIMI_K31_DSPARK };
            let revision = (family == "kimi_k3").then_some(cuteafd_core::launch_settings::KIMI_K31_DSPARK_REVISION);
            let error = require_default_drafter(&request, &Default::default(), model, revision).unwrap_err();
            assert!(error.to_string().contains(model) && error.to_string().contains("nest hf download"));
            if let Some(revision) = revision { assert!(error.to_string().contains(revision)); }
            let draft = root.path().join(format!("{family}-draft"));
            std::fs::create_dir_all(&draft)?;
            request.drafter_snapshot = Some(draft.clone());
            assert!(require_default_drafter(&request, &Default::default(), model, revision).unwrap_err().to_string().contains("config.json"));
            std::fs::write(draft.join("config.json"), "{}")?;
            assert_eq!(require_default_drafter(&request, &Default::default(), model, revision)?, draft);
            request.drafter_snapshot = None;
            request.speculator = "off".into();
            resolve_speculator(&mut request, &target, family, &Default::default())?;
            assert_eq!(request.speculator, "off");
        }
        Ok(())
    }

    #[test]
    fn kimi_k3_non_k31_target_defaults_to_its_pinned_dflash2_drafter() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        let target = root.path().join("k3");
        let draft = root.path().join("draft");
        std::fs::create_dir_all(&target)?;
        std::fs::create_dir_all(&draft)?;
        std::fs::write(target.join("config.json"), r#"{"model_type":"kimi_k3","architectures":["KimiK3ForConditionalGeneration"]}"#)?;
        let request = || -> Result<PlanArgs> {
            let crate::cli::Commands::Plan(request) = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", target.to_str().unwrap(), "--rtx", "2"])?.command else { panic!("plan") };
            Ok(PlanArgs { hf_home: Some(root.path().join("hf")), ..request })
        };
        // The automatic drafter must be installed; the refusal names the pinned DFlash2 repo and revision.
        let mut missing = request()?;
        let error = resolve_speculator(&mut missing, &target, "kimi_k3", &Default::default()).unwrap_err().to_string();
        assert!(error.contains(cuteafd_core::launch_settings::KIMI_K3_DFLASH2)
            && error.contains(cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION), "{error}");
        std::fs::write(draft.join("config.json"), "{}")?;
        let mut installed = PlanArgs { drafter_snapshot: Some(draft.clone()), ..request()? };
        resolve_speculator(&mut installed, &target, "kimi_k3", &Default::default())?;
        assert_eq!(installed.speculator, "dflash2");
        let off: std::collections::BTreeMap<String, String> = [("SPECULATOR".into(), "off".into())].into();
        let mut configured_off = request()?;
        resolve_speculator(&mut configured_off, &target, "kimi_k3", &off)?;
        assert_eq!(configured_off.speculator, "off");
        let mut no_speculator = PlanArgs { no_speculator: true, ..request()? };
        resolve_speculator(&mut no_speculator, &target, "kimi_k3", &Default::default())?;
        assert_eq!(no_speculator.speculator, "off");
        Ok(())
    }

    #[test]
    fn kimi_settings_only_reports_the_target_class_drafter_under_every_opt_out() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        let (k3, k31) = (root.path().join("k3"), root.path().join("k31"));
        for (dir, config) in [(&k3, r#"{"model_type":"kimi_k3"}"#), (&k31, r#"{"model_type":"kimi_k31"}"#)] {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join("config.json"), config)?;
        }
        let off: std::collections::BTreeMap<String, String> = [("SPECULATOR".into(), "off".into())].into();
        for (target, model, revision) in [
            (&k3, cuteafd_core::launch_settings::KIMI_K3_DFLASH2, cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION),
            (&k31, cuteafd_core::launch_settings::KIMI_K31_DSPARK, cuteafd_core::launch_settings::KIMI_K31_DSPARK_REVISION),
        ] {
            for opt_out in ["config", "speculator-off", "no-speculator"] {
                let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from([
                    "cuteafd", "plan", target.to_str().unwrap(), "--rtx", "2", "--resolve-settings-only"])?.command
                    else { panic!("plan") };
                request.hf_home = Some(root.path().join("hf"));
                let cfg = if opt_out == "config" { off.clone() } else { Default::default() };
                match opt_out {
                    "speculator-off" => request.speculator = "off".into(),
                    "no-speculator" => request.no_speculator = true,
                    _ => {}
                }
                resolve_speculator(&mut request, target, "kimi_k3", &cfg)?;
                let resolved = resolve_settings(&mut request, "kimi_k3", &cfg)?;
                let output = settings_only_output("kimi_k3", &request, resolved, &cfg, None);
                let label = format!("{} {opt_out}: {output}", target.display());
                assert_eq!(output["speculator"], "off", "{label}");
                assert_eq!(output["default_drafter"], model, "{label}");
                assert_eq!(output["default_drafter_revision"], revision, "{label}");
            }
        }
        Ok(())
    }

    #[test]
    fn kimi_no_speculator_skips_selection_even_with_an_invalid_configured_speculator() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        let target = root.path().join("k3");
        std::fs::create_dir_all(&target)?;
        std::fs::write(target.join("config.json"), r#"{"model_type":"kimi_k3"}"#)?;
        let cfg: std::collections::BTreeMap<String, String> = [("SPECULATOR".into(), "bogus".into())].into();
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from([
            "cuteafd", "plan", target.to_str().unwrap(), "--rtx", "2", "--resolve-settings-only", "--no-speculator"])?.command
            else { panic!("plan") };
        request.hf_home = Some(root.path().join("hf"));
        resolve_speculator(&mut request, &target, "kimi_k3", &cfg)?;
        let resolved = resolve_settings(&mut request, "kimi_k3", &cfg)?;
        let output = settings_only_output("kimi_k3", &request, resolved, &cfg, None);
        assert_eq!(output["speculator"], "off", "{output}");
        assert_eq!(output["default_drafter"], cuteafd_core::launch_settings::KIMI_K3_DFLASH2, "{output}");
        assert_eq!(output["default_drafter_revision"], cuteafd_core::launch_settings::KIMI_K3_DFLASH2_REVISION, "{output}");
        // Without the opt-out the invalid value is still refused.
        let mut refused = request.clone();
        (refused.no_speculator, refused.speculator) = (false, "auto".into());
        assert!(resolve_speculator(&mut refused, &target, "kimi_k3", &cfg).is_err());
        Ok(())
    }

    #[test]
    fn kimi_mc_default_weight_precision_tracks_content_and_explicit_override() {
        use clap::Parser;
        for tp in ["1", "2"] { for view in ["original", "k6-compact", "k8-compact", "fp8-compact"] {
            let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", "/renamed/local", "--rtx", tp, "--core-view", view
            ]).unwrap().command else { panic!("plan") };
            request.kimi_content_qualified = true;
            request.speculator = "dspark".into();
            resolve_settings(&mut request, "kimi_k3", &Default::default()).unwrap();
            assert_eq!(request.draft_fp8, Some(true));
            request.draft_fp8 = Some(false);
            resolve_settings(&mut request, "kimi_k3", &Default::default()).unwrap();
            assert_eq!(request.draft_fp8, Some(false));
        } }
    }

    #[test]
    fn expert_usage_plan_defaults_on_and_config_off_matches_explicit_cli_off() {
        use clap::Parser;
        for configured in [None, Some("on"), Some("off")] {
            for requested in [None, Some(false), Some(true)] {
                let mut argv = vec!["cuteafd", "plan", "/model", "--layout"];
                if let Some(enabled) = requested {
                    argv.push(if enabled { "--expert-usage" } else { "--expert-usage=false" });
                }
                let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from(argv).unwrap().command
                    else { panic!("expected plan") };
                let cfg = configured.map(|value| ("EXPERT_USAGE".into(), value.into())).into_iter().collect();
                resolve_expert_usage(&mut request, &cfg).unwrap();
                assert_eq!(options(&request).unwrap().layout.unwrap().expert_usage,
                    requested.unwrap_or(configured != Some("off")));
            }
        }
        let mut request = args(std::path::Path::new("/model"), 6, false);
        assert!(resolve_expert_usage(&mut request, &[("EXPERT_USAGE".into(), "bad".into())].into()).is_err());
    }

    #[test]
    fn step5_plan_defaults_to_fp8_and_preserves_explicit_bf16() {
        use cuteafd_core::{GqaKvFormat, GqaPlaneKvLayout, KvPrecision};
        let mut args = args(std::path::Path::new("/model"), 6, false);
        resolve_family_config(&mut args, "step5", &Default::default()).unwrap();
        assert_eq!(options(&args).unwrap().layout.unwrap().step5_kv, GqaPlaneKvLayout::Fp8.into());
        for (selected, format) in [(KvPrecision::Bf16, GqaPlaneKvLayout::Bf16), (KvPrecision::Fp8, GqaPlaneKvLayout::Fp8)] {
            // Sliding-window layers store the full-attention format today: both keys name it.
            args.gqa_kv_cache = Some(GqaKvFormat::uniform(selected));
            args.swa_kv_cache = Some(selected);
            resolve_family_config(&mut args, "step5", &Default::default()).unwrap();
            assert_eq!(options(&args).unwrap().layout.unwrap().step5_kv, format.into());
        }
    }

    #[test]
    fn glimmer_plan_and_serve_resolve_the_same_cache_records() {
        use clap::Parser;
        use cuteafd_core::GqaRowServingLayout::{Fp8, I8};
        use cuteafd_loader_placement::family_options::{MuseKvFormats, GLIMMER_DEFAULT_KV};
        let formats = |values: &[(&str, &str)]| resolved_kv("muse_glimmer", values).map(|kv| kv.glimmer);
        assert_eq!(formats(&[]).unwrap(), GLIMMER_DEFAULT_KV);
        assert_eq!(formats(&[("GQA_KV_CACHE", "i8"), ("SWA_KV_CACHE", "fp8")]).unwrap(),
            MuseKvFormats { full: I8, sliding: Fp8 });
        for full in ["i8:i4", "i4", "i8:i4m", "i4m", "i8:i4mr", "i4mr"] {
            assert_eq!(formats(&[("GQA_KV_CACHE", full)]).unwrap().full.label(), full);
            assert!(formats(&[("SWA_KV_CACHE", full)]).is_err());
        }
        for draft_kv in ["fp8", "bf16", "i8"] {
            let kv = resolved_kv("muse_glimmer", &[("DRAFT_KV_CACHE", draft_kv)]).unwrap();
            assert_eq!(kv.windowed_draft.unwrap().label(), draft_kv);
        }
        assert!(resolved_kv("muse_glimmer", &[("DRAFT_KV_CACHE", "i4")]).is_err());
        let crate::cli::Commands::ServeMuseGlimmer(serve) = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-muse-glimmer", "--snapshot", "/model", "--native-lib", "/native.so",
            "--gqa-kv-cache", "fp8", "--swa-kv-cache", "i8", "--decode-rows", "128", "--split-device", "1",
            "--draft", "/draft", "--draft-kv-cache", "i8", "--tp2-dflash", "true",
        ]).unwrap().command else { panic!("serve-muse-glimmer") };
        assert_eq!(serve.kv_formats().unwrap(), formats(&[("GQA_KV_CACHE", "fp8"), ("SWA_KV_CACHE", "i8")]).unwrap());
        assert_eq!(serve.draft_kv_cache, cuteafd_core::WindowedPlaneKvLayout::I8);
        assert!(serve.tp2_dflash);
        assert_eq!(serve.validate().unwrap(), 128);
    }

    #[test]
    fn glimmer_speculator_defaults_to_dflash2_and_honors_off_and_tp2_dflash() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"model_type":"muse_glimmer"}"#).unwrap();
        let empty = std::collections::BTreeMap::new();
        let mut req = args(dir.path(), 0, false);
        req.speculator = "auto".into();
        resolve_speculator(&mut req, dir.path(), "muse_glimmer", &empty).unwrap();
        assert_eq!(req.speculator, "dflash2");
        let mut off = args(dir.path(), 0, false);
        off.speculator = "off".into();
        resolve_speculator(&mut off, dir.path(), "muse_glimmer", &empty).unwrap();
        assert_eq!(off.speculator, "off");
        let mut bad = args(dir.path(), 0, false);
        bad.speculator = "dspark".into();
        assert!(resolve_speculator(&mut bad, dir.path(), "muse_glimmer", &empty).is_err());
        let mut tp2 = args(dir.path(), 0, true);
        tp2.rtx = 2;
        tp2.speculator = "dflash2".into();
        // Default off on 2x RTX pending live TP2 qualification (#1086); opt-in works.
        assert!(!tp2_dflash(&tp2, "muse_glimmer", &empty).unwrap());
        let on_cfg = [("TP2_DFLASH".into(), "on".into())].into_iter().collect();
        assert!(tp2_dflash(&tp2, "muse_glimmer", &on_cfg).unwrap());
        let off_cfg = [("TP2_DFLASH".into(), "off".into())].into_iter().collect();
        assert!(!tp2_dflash(&tp2, "muse_glimmer", &off_cfg).unwrap());
        tp2.tp2_dflash = Some(true);
        assert!(tp2_dflash(&tp2, "muse_glimmer", &empty).unwrap());
        tp2.tp2_dflash = Some(false);
        assert!(!tp2_dflash(&tp2, "muse_glimmer", &on_cfg).unwrap());
        tp2.tp2_dflash = None;
        tp2.rtx = 1;
        assert!(!tp2_dflash(&tp2, "muse_glimmer", &empty).unwrap());
        assert!(tp2_dflash(&tp2, "muse_glimmer", &on_cfg).is_err());
    }

    #[test]
    fn muse_plan_defaults_to_i8_and_preserves_explicit_formats() {
        use cuteafd_core::{GqaKvFormat, GqaRowKvLayout, GqaRowServingLayout, KvPrecision};
        let mut args = args(std::path::Path::new("/model"), 6, false);
        resolve_family_config(&mut args, "muse_spark", &Default::default()).unwrap();
        assert_eq!(options(&args).unwrap().layout.unwrap().muse_kv,
            cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats {
                full: GqaRowServingLayout::I8,
                sliding: GqaRowServingLayout::I8,
            });
        for (selected, format) in [(KvPrecision::Bf16, GqaRowKvLayout::Bf16), (KvPrecision::Fp8, GqaRowKvLayout::Fp8)] {
            args.gqa_kv_cache = Some(GqaKvFormat::uniform(selected));
            args.swa_kv_cache = Some(selected);
            resolve_family_config(&mut args, "muse_spark", &Default::default()).unwrap();
            assert_eq!(options(&args).unwrap().layout.unwrap().muse_kv, format.into());
        }
    }

    #[test]
    fn inkling_plan_and_config_preserve_selected_global_kv() {
        use cuteafd_core::{GqaKvFormat, KvPrecision};
        let mut args = args(std::path::Path::new("/model"), 6, false);
        assert_eq!(options(&args).unwrap().layout.unwrap().inkling_kv, cuteafd_core::GqaRowServingLayout::I8);
        assert_eq!(options(&args).unwrap().layout.unwrap().inkling_swa_kv, cuteafd_core::GqaRowServingLayout::I8);
        let config = [("GQA_KV_CACHE".into(), "fp8".into())].into_iter().collect();
        resolve_family_config(&mut args, "inkling2", &config).unwrap();
        assert_eq!(options(&args).unwrap().layout.unwrap().inkling_kv, cuteafd_core::GqaRowServingLayout::Fp8);
        args.gqa_kv_cache = Some(GqaKvFormat::uniform(KvPrecision::Bf16));
        resolve_family_config(&mut args, "inkling2", &config).unwrap();
        assert_eq!(options(&args).unwrap().layout.unwrap().inkling_kv, cuteafd_core::GqaRowServingLayout::Bf16);
    }

    #[test]
    fn mini_bms_resolves_only_unrotated_opt_in_values() {
        for value in ["i4m","i8:i4m"] {
            let kv = resolved_kv("inkling2_mini", &[("GQA_KV_CACHE",value)]).unwrap();
            assert_eq!(kv.inkling.to_string(), value);
            assert!(resolved_kv("inkling2", &[("GQA_KV_CACHE",value)]).is_err());
        }
        for value in ["i4mr","i8:i4mr"] {
            assert!(resolved_kv("inkling2_mini", &[("GQA_KV_CACHE",value)]).is_err());
        }
    }

    #[test]
    fn mini_bms_pre_restart_checks_real_option_tuple_before_manifest() -> Result<()> {
        use cuteafd_loader_plan::plan::MediaMode;
        let mut req = args(std::path::Path::new("/not-read"), 1, false);
        req.kv.inkling = cuteafd_core::GqaRowServingLayout::I4m;
        req.speculator = "off".into();
        req.decode_rows = "128".parse().unwrap();
        let err = check_mini_bms_record(&req, &serde_json::Value::Null).unwrap_err();
        assert_eq!(err.downcast_ref::<cuteafd_core::BmsError>(),Some(&cuteafd_core::BmsError::DecodeRows(128)));
        req.decode_rows = "64".parse().unwrap();
        req.decode_graphs = "off".into();
        req.vision = MediaMode::Off;
        req.host_cache_bytes = crate::shared::prefix::HostBudget::Auto;
        let err = check_mini_bms_record(&req, &serde_json::Value::Null).unwrap_err();
        assert!(err.downcast_ref::<cuteafd_core::BmsEngineNotWired>().is_some());
        assert!(err.to_string().contains("HOST_CACHE_BYTES=0"));
        req.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(0);
        req.speculator = "dflash2".into();
        let err = check_mini_bms_record(&req, &serde_json::Value::Null).unwrap_err();
        assert!(err.downcast_ref::<cuteafd_core::BmsEngineNotWired>().is_some());
        assert!(err.to_string().contains("bundled dspark"));
        Ok(())
    }

    #[test]
    fn inkling_bundled_speculator_is_explicit_and_preserves_draft_storage() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        use cuteafd_core::GqaPlaneKvLayout;
        let mut args = args(std::path::Path::new("/model"), 4, false);
        args.speculator = "auto".into();
        resolve_speculator(&mut args, std::path::Path::new("/model"), "inkling2", &Default::default()).unwrap();
        assert_eq!(args.speculator, "dspark");
        assert_eq!(DraftOwnership::selected("inkling2", &args.speculator), DraftOwnership::BundledDspark);
        args.speculator = "off".into();
        resolve_speculator(&mut args, std::path::Path::new("/model"), "inkling2", &Default::default()).unwrap();
        assert_eq!(DraftOwnership::selected("inkling2", &args.speculator), DraftOwnership::None);
        args.speculator = "dspark".into();
        resolve_speculator(&mut args, std::path::Path::new("/model"), "inkling2", &Default::default()).unwrap();
        assert_eq!(DraftOwnership::selected("inkling2", &args.speculator), DraftOwnership::BundledDspark);
        let config = [("DRAFT_KV_CACHE".into(), "bf16".into()), ("SPECULATOR_FP8".into(), "off".into())].into_iter().collect();
        resolve_family_config(&mut args, "inkling2", &config).unwrap();
        assert_eq!(options(&args).unwrap().layout.unwrap().draft_kv_cache, GqaPlaneKvLayout::Bf16);
        args.draft_fp8 = Some(true);
        assert!(resolve_family_config(&mut args, "inkling2", &config).is_err());
    }

    /// #598: Ergo's dSpark body is FP8 for unset, `auto` and `on`; `off` keeps the
    /// checkpoint BF16 body, an explicit `--draft-fp8` wins and other values refuse.
    #[test]
    fn ergo_draft_body_defaults_to_fp8_and_off_keeps_bf16() {
        let config = |value: Option<&str>| value
            .map(|value| [("SPECULATOR_FP8".to_string(), value.to_string())].into_iter().collect())
            .unwrap_or_default();
        for (value, fp8) in [(None, true), (Some(""), true), (Some("auto"), true), (Some("on"), true), (Some("off"), false)] {
            let mut request = args(std::path::Path::new("/not-read"), 6, false);
            resolve_settings(&mut request, "ergo", &config(value)).unwrap();
            assert_eq!(request.draft_fp8, Some(fp8), "SPECULATOR_FP8={value:?}");
        }
        for explicit in [false, true] {
            let mut request = args(std::path::Path::new("/not-read"), 6, false);
            request.draft_fp8 = Some(explicit);
            resolve_settings(&mut request, "ergo", &config(Some(if explicit { "off" } else { "on" }))).unwrap();
            assert_eq!(request.draft_fp8, Some(explicit));
        }
        let mut request = args(std::path::Path::new("/not-read"), 6, false);
        assert!(resolve_settings(&mut request, "ergo", &config(Some("bogus"))).is_err());
    }

    #[test]
    fn ernie55_flash_resolves_the_shared_resident_weight_budget() {
        for cap in [None, Some(72.5)] {
            let mut request = args(std::path::Path::new("/not-read"), 2, false);
            request.coordinator_weight_budget_gib = cap;
            let physical = coordinator_bytes(&request);
            let resolved = resolve_settings(&mut request, "ernie55_flash", &Default::default()).unwrap();
            let gib = cap.unwrap_or(physical as f64 / (1u64 << 30) as f64);
            assert_eq!(resolved["coordinator_weight_budget_gib"].value, serde_json::json!(gib));
            let options = options(&request).unwrap();
            assert_eq!(options.coordinator_budget_bytes, (gib * (1u64 << 30) as f64) as u64);
            assert_eq!(options.coordinator_gpu_budget_bytes, physical);
        }
    }

    #[test]
    fn ernie55_flash_defaults_to_its_bundled_dspark_and_honors_off() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::write(snapshot.path().join("config.json"),
            include_str!("../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json")).unwrap();
        let resolve = |speculator: &str, depth: usize, include: bool, cfg: &std::collections::BTreeMap<String, String>| {
            let mut request = args(snapshot.path(), 2, false);
            request.speculator = speculator.into();
            request.native_mtp_layers = depth;
            request.include_speculator = include;
            resolve_speculator(&mut request, snapshot.path(), "ernie55_flash", cfg).map(|()| request.speculator)
        };
        let none = Default::default();
        for (speculator, expected) in [("auto", "dspark"), ("dspark", "dspark"), ("off", "off")] {
            let resolved = resolve(speculator, 3, false, &none).unwrap();
            assert_eq!(resolved, expected);
            assert_eq!(DraftOwnership::selected("ernie55_flash", &resolved).uses_checkpoint(), expected == "dspark");
        }
        assert_eq!(DraftOwnership::selected("ernie55_flash", "dspark"), DraftOwnership::BundledDspark);
        // --include-speculator selects the bundled drafter over a configured SPECULATOR=off.
        let off = [("SPECULATOR".into(), "off".into())].into_iter().collect();
        assert_eq!(resolve("auto", 3, false, &off).unwrap(), "off");
        assert_eq!(resolve("auto", 3, true, &off).unwrap(), "dspark");
        // No native drafter stages requested: automatic selection is off.
        assert_eq!(resolve("auto", 0, false, &none).unwrap(), "off");
        for other in ["dflash2", "dfly2", "mtp"] {
            assert!(resolve(other, 3, false, &none).is_err(), "{other}");
        }
    }

    #[test]
    fn mini_speculator_defaults_to_dflash2_and_preserves_explicit_modes() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        for (requested, expected) in [("auto", "dflash2"), ("dflash2", "dflash2"), ("dspark", "dspark"), ("off", "off")] {
            let mut request = args(std::path::Path::new("/model"), 0, false);
            request.speculator = requested.into();
            resolve_speculator(&mut request, std::path::Path::new("/model"), "inkling2_mini", &Default::default()).unwrap();
            assert_eq!(request.speculator, expected);
            assert_eq!(DraftOwnership::selected("inkling2_mini", expected).uses_checkpoint(), expected == "dspark");
        }
    }

    /// The KV resolution with the Kimi / Hy4 K2 switches given, both sides of their pin bump.
    fn resolved_kv_with(family: &str, config: &[(&str, &str)], serving: K2Serving) -> Result<PlanArgs> {
        let mut request = args(std::path::Path::new("/model"), 6, false);
        let cfg = config.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
        resolve_kv_config_with(&mut request, family, &cfg, serving)?;
        Ok(request)
    }

    #[test]
    fn kimi_and_hy4_integer_records_resolve_only_once_their_lane_serves_them() {
        use cuteafd_core::{GqaPlaneKvLayout as Plane, MlaKvLayout as Mla};
        let on = K2Serving { glm: false, kimi: true, hy4: true, hy4_flash: true };
        let off = K2Serving { glm: false, kimi: false, hy4: false, hy4_flash: false };
        let hy4_only = K2Serving { hy4: true, ..off };
        let error = |family: &str, config: &[(&str, &str)], serving| format!("{:#}",
            resolved_kv_with(family, config, serving).err().unwrap_or_else(|| panic!("{family} {config:?} must refuse")));
        for (value, layout) in [("i8", Mla::I8), ("i8:bf16", Mla::I8), ("i8:i8", Mla::I8RopeI8), ("i4", Mla::I4),
            ("i4:bf16", Mla::I4), ("i4:i8", Mla::I4RopeI8)] {
            for family in ["kimi_k3", "hy4"] {
                assert_eq!(resolved_kv_with(family, &[("MLA_KV_CACHE", value)], on).unwrap().kv.mla, layout, "{family} {value}");
                let refused = error(family, &[("MLA_KV_CACHE", value)], off);
                assert!(refused.contains("needs the K2 kernels") && refused.contains(&format!("{family} stores bf16 or fp8")),
                    "{family} {value}: {refused}");
            }
        }
        for (family, value, layout) in [("kimi_k3", "bf16", Mla::Bf16), ("kimi_k3", "fp8", Mla::Fp8), ("hy4", "bf16", Mla::Bf16)] {
            assert_eq!(resolved_kv_with(family, &[("MLA_KV_CACHE", value)], off).unwrap().kv.mla, layout);
        }
        // Kimi's MLA DFlash2 ring is windowed: bf16, fp8, i8 (no i4). The block dSpark keeps GQA
        // planes; an integer ring leaves them alone (its placement refuses one).
        for (value, mla, plane) in [("bf16", Mla::Bf16, Plane::Bf16), ("fp8", Mla::Fp8, Plane::Fp8), ("i8", Mla::I8, Plane::Bf16)] {
            let resolved = resolved_kv_with("kimi_k3", &[("DRAFT_KV_CACHE", value)], on).unwrap();
            assert_eq!((resolved.kv.kimi_mla_draft, resolved.draft_kv_cache), (mla, plane), "{value}");
        }
        assert!(error("kimi_k3", &[("DRAFT_KV_CACHE", "i8")], off).contains("kimi_k3 DFlash2 MLA KV cache i8 needs the K2 kernels"));
        assert!(error("kimi_k3", &[("DRAFT_KV_CACHE", "i4")], on).contains("windowed drafter"));
        // Serving one Hy4 family does not serve the other.
        assert_eq!(resolved_kv_with("hy4", &[("MLA_KV_CACHE", "i4:i8")], hy4_only).unwrap().kv.mla, Mla::I4RopeI8);
        for config in [&[("MLA_KV_CACHE", "i8"), ("SWA_KV_CACHE", "i8")][..], &[("SWA_KV_CACHE", "i8")]] {
            assert!(error("hy4_flash", config, hy4_only).contains("needs the K2 kernels"), "{config:?}");
        }
        assert!(error("hy4", &[("MLA_KV_CACHE", "i8")], K2Serving { hy4_flash: true, ..off }).contains("needs the K2 kernels"));
        // Hy4-flash's SWA-512 ring: its own MLA record once served (latent SWA_KV_CACHE, RoPE key
        // MLA_KV_CACHE's); non-integer pairs must match (fp8/fp8, bf16/bf16; fp8/bf16 is refused);
        // integer KV requires integer records on both MLA and SWA layers (only the 4 GPU-qualified
        // integer pairs).
        for (mla, swa, layouts) in [
            ("fp8", "fp8", (Mla::Fp8, Mla::Fp8)), ("bf16", "bf16", (Mla::Bf16, Mla::Bf16)),
            ("i8", "i8", (Mla::I8, Mla::I8)),
            ("i4", "i8", (Mla::I4, Mla::I8)), ("i4:i8", "i8", (Mla::I4RopeI8, Mla::I8RopeI8)),
            ("i8:i8", "i8", (Mla::I8RopeI8, Mla::I8RopeI8))] {
            let kv = resolved_kv_with("hy4_flash", &[("MLA_KV_CACHE", mla), ("SWA_KV_CACHE", swa)], on).unwrap().kv;
            assert_eq!((kv.hy4_flash.dsa, kv.hy4_flash.swa), layouts, "MLA {mla} SWA {swa}");
            if layouts.0 == layouts.1 && layouts.0.int().is_none() {
                assert_eq!(resolved_kv_with("hy4_flash", &[("MLA_KV_CACHE", mla), ("SWA_KV_CACHE", swa)], off).unwrap().kv.hy4_flash.swa,
                    layouts.1);
            } else {
                let refused = error("hy4_flash", &[("MLA_KV_CACHE", mla), ("SWA_KV_CACHE", swa)], off);
                assert!(refused.contains("needs the K2 kernels") || refused.contains("must match"), "MLA {mla} SWA {swa}: {refused}");
            }
        }
        for (config, message) in [
            (&[("MLA_KV_CACHE", "i4"), ("SWA_KV_CACHE", "i4")][..], "no i4 record"),
            (&[("MLA_KV_CACHE", "fp8"), ("SWA_KV_CACHE", "bf16")], "non-integer sliding-window layers must match"),
            (&[("SWA_KV_CACHE", "bf16")], "requires integer records on both MLA and SWA layers"),
            (&[("MLA_KV_CACHE", "fp8")], "requires integer records on both MLA and SWA layers"),
            (&[("SWA_KV_CACHE", "fp8")], "only the MLA layers' own FP8"),
            (&[("MLA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "fp8")], "only the MLA layers' own FP8"),
            (&[("MLA_KV_CACHE", "i8:i8"), ("SWA_KV_CACHE", "bf16")], "no bf16:i8 layout"),
            (&[("MLA_KV_CACHE", "i4:i8"), ("SWA_KV_CACHE", "fp8")], "no fp8:i8 layout"),
            (&[("MLA_KV_CACHE", "fp8"), ("SWA_KV_CACHE", "i8")], "requires integer records on both MLA and SWA layers"),
            (&[("MLA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "i8")], "requires integer records on both MLA and SWA layers"),
            (&[("MLA_KV_CACHE", "i8"), ("SWA_KV_CACHE", "bf16")], "requires integer records on both MLA and SWA layers"),
            (&[("MLA_KV_CACHE", "i4"), ("SWA_KV_CACHE", "bf16")], "requires integer records on both MLA and SWA layers")] {
            assert!(error("hy4_flash", config, on).contains(message), "{config:?}: {}", error("hy4_flash", config, on));
        }
        for (mla, layouts) in [("i8", (Mla::I8, Mla::I8)), ("i4:i8", (Mla::I4RopeI8, Mla::I8RopeI8))] {
            let config = [("MLA_KV_CACHE", mla), ("SWA_KV_CACHE", "i8"), ("RTX_GPUS", "2"), ("ATTENTION_PLACEMENT", "heads")];
            let kv = resolved_kv_with("hy4_flash", &config, on).unwrap().kv.hy4_flash;
            assert_eq!((kv.dsa, kv.swa), layouts, "{config:?}");
        }
        assert!(error("hy4_flash", &[("SWA_KV_CACHE", "i8")], off).contains("hy4_flash SWA-512 MLA KV cache i8 needs the K2 kernels"));
    }

    fn resolved_kv(family: &str, config: &[(&str, &str)]) -> Result<PlanKv> {
        let mut request = args(std::path::Path::new("/model"), 6, false);
        let cfg = config.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
        resolve_family_config(&mut request, family, &cfg)?;
        Ok(request.kv)
    }

    /// As the launcher and the servers: these two run without graphs until they are asked for.
    #[test]
    fn decode_graphs_are_planned_where_the_family_records_them_unasked() {
        let planned = |family: &str, config: &[(&str, &str)]| -> Result<String> {
            let mut request = args(std::path::Path::new("/model"), 6, false);
            let cfg = config.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
            resolve_config(&mut request, &cfg)?;
            resolve_family_config(&mut request, family, &cfg)?;
            Ok(request.decode_graphs)
        };
        for (family, graphs) in [("glm54", "off"), ("ling33", "off"), ("glm5", "on")] {
            assert_eq!(planned(family, &[]).unwrap(), graphs, "{family}");
            for asked in ["on", "off"] {
                assert_eq!(planned(family, &[("DECODE_GRAPHS", asked)]).unwrap(), asked, "{family}");
            }
        }
        // Only Ling-3.3's server and launcher take auto.
        assert_eq!(planned("ling33", &[("DECODE_GRAPHS", "auto")]).unwrap(), "on");
        for record in ["i4m", "i4m:i8"] { assert_eq!(planned("ling33", &[("DECODE_GRAPHS", "auto"), ("MLA_KV_CACHE", record)]).unwrap(), "off"); }
        for (family, asked) in [("glm54", "auto"), ("glm5", "auto"), ("ling33", "true")] {
            let error = planned(family, &[("DECODE_GRAPHS", asked)]).unwrap_err().to_string();
            assert_eq!(error, "DECODE_GRAPHS must be on or off", "{family} {asked}");
        }
    }

    #[test]
    fn kv_cache_keys_resolve_each_family_kind_with_canonical_spellings() {
        use cuteafd_core::{GqaPlaneKvLayout as Plane, GqaRowKvLayout as Row, GqaRowServingLayout as ServingRow, MimoKvLayout as Mimo, MlaKvLayout as Mla};
        let default = PlanKv::default();
        // Muse, Hy4-flash, dense Qwen and Inkling (Small and Mini) default to i8, MiMo to signed I8 (DFlash2 draft i8), dense Qwen external dSpark to i8, and MiniMax drafter to BF16.
        assert_eq!((default.mla, default.hy4_flash, default.qwen, default.dense_qwen, default.dense_qwen_draft, default.mimo_draft, default.minimax_draft, default.ml4_draft),
            (Mla::Fp8, cuteafd_loader_hy4::families::hy4_flash::records::DEFAULT_KV, ServingRow::Fp8, ServingRow::I8, Plane::I8, cuteafd_core::WindowedPlaneKvLayout::I8, Plane::Bf16, Mla::Fp8));
        assert_eq!((default.step5, default.inkling, default.inkling_swa, default.muse, default.ergo, default.mimo.full, default.mimo.sliding),
            (Plane::Fp8.into(), ServingRow::I8, ServingRow::I8, cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats::DEFAULT, cuteafd_loader_ergo::families::ergo::cache::ErgoKvFormats::DEFAULT, Mimo::I8.into(), Mimo::I8.into()));
        assert_eq!(resolved_kv("deepseek_v41", &[]).unwrap(), default);
        for family in ["kimi_k3", "hy4"] {
            for value in ["bf16", "bf16:bf16"] {
                assert_eq!(resolved_kv(family, &[("MLA_KV_CACHE", value)]).unwrap().mla, Mla::Bf16, "{family} {value}");
            }
            assert_eq!(resolved_kv(family, &[("MLA_KV_CACHE", "fp8:bf16")]).unwrap().mla, Mla::Fp8, "{family}");
        }
        assert_eq!(resolved_kv("hy4_flash", &[]).unwrap().hy4_flash, cuteafd_loader_hy4::families::hy4_flash::records::DEFAULT_KV);
        assert_eq!(resolved_kv("hy4_flash", &[("MLA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "bf16")]).unwrap().hy4_flash.dsa, Mla::Bf16);
        assert_eq!(resolved_kv("hy4_flash", &[("MLA_KV_CACHE", "fp8"), ("SWA_KV_CACHE", "fp8")]).unwrap().hy4_flash.dsa, Mla::Fp8);
        assert_eq!(resolved_kv("hy4_flash", &[("SWA_KV_CACHE", "i8")]).unwrap().hy4_flash.dsa, Mla::I8);
        assert_eq!(resolved_kv("qwen4", &[("GQA_KV_CACHE", "bf16")]).unwrap().qwen, ServingRow::Bf16);
        assert_eq!(resolved_kv("qwen3_5", &[("GQA_KV_CACHE", "bf16:bf16")]).unwrap().dense_qwen, ServingRow::Bf16);
        assert_eq!(resolved_kv("qwen3_5", &[("DRAFT_KV_CACHE", "bf16")]).unwrap().dense_qwen_draft, Plane::Bf16);
        assert_eq!(resolved_kv("minimax_m3", &[("DRAFT_KV_CACHE", "bf16")]).unwrap().minimax_draft, Plane::Bf16);
        assert_eq!(resolved_kv("step5", &[("GQA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "bf16")]).unwrap().step5, Plane::Bf16.into());
        assert_eq!(resolved_kv("muse_spark", &[("GQA_KV_CACHE", "fp8:fp8"), ("SWA_KV_CACHE", "fp8")]).unwrap().muse, Row::Fp8.into());
        assert_eq!(resolved_kv("ergo", &[("GQA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "i8")]).unwrap().ergo,
            cuteafd_loader_ergo::families::ergo::cache::ErgoKvFormats { full: ServingRow::Bf16, sliding: ServingRow::I8 });
        assert_eq!(resolved_kv("ergo", &[("GQA_KV_CACHE", "i8"), ("SWA_KV_CACHE", "bf16")]).unwrap().ergo,
            cuteafd_loader_ergo::families::ergo::cache::ErgoKvFormats { full: ServingRow::I8, sliding: ServingRow::Bf16 });
        for family in ["inkling2", "inkling2_mini"] {
            let kv = resolved_kv(family, &[("SWA_KV_CACHE", "fp8")]).unwrap();
            assert_eq!((kv.inkling, kv.inkling_swa), (ServingRow::I8, ServingRow::Fp8), "{family}");
            assert_eq!(resolved_kv(family, &[("GQA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "bf16")]).unwrap().inkling, ServingRow::Bf16);
        }
        let mimo = resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "bf16"), ("SWA_KV_CACHE", "fp8")]).unwrap().mimo;
        assert_eq!((mimo.full, mimo.sliding), (Mimo::Bf16.into(), Mimo::Fp8.into()));
        let mimo = resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8:i8"), ("SWA_KV_CACHE", "bf16")]).unwrap().mimo;
        assert_eq!((mimo.full, mimo.sliding), (Mimo::I8.into(), Mimo::Bf16.into()));
        // GLM families run FP8 records until this build serves the K2 records, spelled either way.
        for family in ["glm5", "mistral_large4", "glm5_flash"] {
            for value in ["fp8", "fp8:bf16"] { assert_eq!(resolved_kv(family, &[("MLA_KV_CACHE", value)]).unwrap().mla, Mla::Fp8); }
        }
        // Whatever the launcher offers for GLM-5.4, the plan sizes under the same name.
        let launcher = include_str!("../../../../../scripts/lib/family-keys.sh");
        let offered = launcher.lines().find(|line| line.trim_start().starts_with("glm54) printf")).unwrap().split('\'')
            .find_map(|part| part.strip_prefix("MLA_KV_CACHE ")).unwrap().split(' ').collect::<Vec<_>>();
        assert_eq!(offered, ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"]);
        for value in offered { assert_eq!(resolved_kv("glm54", &[("MLA_KV_CACHE", value)]).unwrap().mla.label(), value); }
        for value in ["i4mr", "i8:i4m"] { assert!(resolved_kv("glm54", &[("MLA_KV_CACHE", value)]).is_err(), "{value}"); }
        // Ling-3.3 sizes what its launcher offers, which is the same.
        let ling = launcher.lines().find(|line| line.trim_start().starts_with("ling33) printf")).unwrap();
        let offered = ling.split('\'').find_map(|part| part.strip_prefix("MLA_KV_CACHE ")).unwrap().split(' ').collect::<Vec<_>>();
        assert_eq!(offered, ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"]);
        for value in offered { assert_eq!(resolved_kv("ling33", &[("MLA_KV_CACHE", value)]).unwrap().mla.label(), value); }
        for value in ["i4mr", "i8:i4m"] { assert!(resolved_kv("ling33", &[("MLA_KV_CACHE", value)]).is_err(), "{value}"); }
        // And the rings of its drafter, whatever the target's records are.
        let rings = ling.split('\'').find_map(|part| part.strip_prefix("DRAFT_KV_CACHE ")).unwrap().split(' ').collect::<Vec<_>>();
        assert_eq!(rings, ["fp8", "bf16", "i8"]);
        for value in rings { assert_eq!(resolved_kv("ling33", &[("MLA_KV_CACHE", "i4m"), ("DRAFT_KV_CACHE", value)]).unwrap().ling33_draft.label(), value); }
        for value in ["i4", "i8:i8", "i4m"] { assert!(resolved_kv("ling33", &[("DRAFT_KV_CACHE", value)]).is_err(), "{value}"); }
        resolved_kv("minimax_m3", &[("GQA_KV_CACHE", "fp8")]).unwrap();
        // MiniMax resolves unrotated BMS pages (#416) and Wave 2 opt-in rotated i4mr (#493);
        // MiMo resolves unrotated BMS pages and Wave 2 V-only rotated i8:i4mr (#493).
        for (value, bms) in [
            ("i4m", cuteafd_core::GqaBmsKvLayout::I4m),
            ("i8:i4m", cuteafd_core::GqaBmsKvLayout::I8I4m),
            ("i4mr", cuteafd_core::GqaBmsKvLayout::I4mr),
            ("i4mr:i4mr", cuteafd_core::GqaBmsKvLayout::I4mr),
        ] {
            assert_eq!(resolved_kv("minimax_m3", &[("GQA_KV_CACHE", value)]).unwrap().minimax.bms(), Some(bms), "{value}");
        }
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8:i4mr")]).unwrap().mimo.full.bms_layout(),
            Some(cuteafd_core::GqaBmsKvLayout::I8I4mr),
        );
        assert!(resolved_kv("minimax_m3", &[("GQA_KV_CACHE", "i8:i4mr")]).is_err());
        assert!(resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i4mr")]).is_err());
        assert_eq!(resolved_kv("mistral_large4", &[("DRAFT_KV_CACHE", "fp8")]).unwrap().ml4_draft, Mla::Fp8);
        // An explicit planner flag wins over the configuration.
        let mut explicit = args(std::path::Path::new("/model"), 6, false);
        explicit.gqa_kv_cache = Some("fp8".parse().unwrap());
        resolve_family_config(&mut explicit, "qwen4", &[("GQA_KV_CACHE".into(), "bf16".into())].into()).unwrap();
        assert_eq!(explicit.kv.qwen, ServingRow::Fp8);
    }

    /// With the GLM switch on, the target and ML4's drafter resolve separately. With it off,
    /// only FP8 does. GLM 5.3's DFlash2 formats don't follow the switch.
    #[test]
    fn glm_and_ml4_records_resolve_only_once_their_lane_serves_them() {
        use cuteafd_core::{GqaPlaneKvLayout, MlaKvLayout as Mla};
        let off = K2Serving { glm: false, ..K2Serving::BUILD };
        let on = K2Serving { glm: true, ..K2Serving::BUILD };
        for family in ["glm5", "mistral_large4"] {
            for (value, record) in [("fp8", Mla::Fp8), ("bf16", Mla::Bf16), ("i8", Mla::I8), ("i8:i8", Mla::I8RopeI8),
                ("i4", Mla::I4), ("i4:i8", Mla::I4RopeI8)] {
                let config = [("MLA_KV_CACHE", value)];
                let resolved = resolved_kv_with(family, &config, on).unwrap().kv;
                assert_eq!((resolved.mla, resolved.ml4_draft), (record, Mla::Fp8), "{family} {value}");
                assert_eq!(resolved_kv_with(family, &config, off).is_ok(), record == Mla::Fp8, "{family} {value}");
            }
        }
        for (value, record) in [("fp8", Mla::Fp8), ("bf16", Mla::Bf16), ("i8", Mla::I8)] {
            let config = [("DRAFT_KV_CACHE", value)];
            let resolved = resolved_kv_with("mistral_large4", &config, on).unwrap().kv;
            assert_eq!((resolved.mla, resolved.ml4_draft), (Mla::Fp8, record), "{value}");
            match resolved_kv_with("mistral_large4", &config, off) {
                Ok(resolved) => assert_eq!((record, resolved.kv.ml4_draft), (Mla::Fp8, Mla::Fp8)),
                Err(error) => assert!(record != Mla::Fp8 && format!("{error:#}").contains("isn't available yet"), "{value}: {error:#}"),
            }
        }
        for serving in [off, on] {
            assert!(resolved_kv_with("mistral_large4", &[("DRAFT_KV_CACHE", "i4")], serving).is_err());
            for (value, plane) in [("fp8", GqaPlaneKvLayout::Fp8), ("bf16", GqaPlaneKvLayout::Bf16)] {
                assert_eq!(resolved_kv_with("glm5", &[("DRAFT_KV_CACHE", value)], serving).unwrap().draft_kv_cache, plane);
            }
            assert!(resolved_kv_with("glm5", &[("DRAFT_KV_CACHE", "i8")], serving).is_err());
        }
    }

    #[test]
    fn kv_cache_keys_refuse_wrong_kinds_fixed_formats_and_values_without_a_layout() {
        use cuteafd_core::MlaKvLayout as Mla;
        let refused = |family: &str, config: &[(&str, &str)]| format!("{:#}", resolved_kv(family, config).unwrap_err());
        // A key for a kind of cache the family does not store names the family and its keys.
        for (family, key) in [("glm5", "GQA_KV_CACHE"), ("glm5", "SWA_KV_CACHE"), ("glm5_flash", "SWA_KV_CACHE"),
            ("kimi_k3", "GQA_KV_CACHE"), ("kimi_k3", "SWA_KV_CACHE"), ("hy4", "SWA_KV_CACHE"), ("hy4", "DRAFT_KV_CACHE"),
            ("hy4_flash", "GQA_KV_CACHE"), ("qwen4", "MLA_KV_CACHE"), ("qwen4", "SWA_KV_CACHE"), ("qwen4", "DRAFT_KV_CACHE"),
            ("qwen3_5", "SWA_KV_CACHE"), ("minimax_m3", "SWA_KV_CACHE"), ("minimax_m3", "MLA_KV_CACHE"),
            ("step5", "MLA_KV_CACHE"), ("step5", "DRAFT_KV_CACHE"), ("ergo", "MLA_KV_CACHE"), ("muse_spark", "MLA_KV_CACHE"),
            ("inkling2", "MLA_KV_CACHE"), ("mimo_v2", "MLA_KV_CACHE"), ("deepseek_v4", "MLA_KV_CACHE"),
            ("deepseek_v41", "GQA_KV_CACHE"), ("deepseek_v41", "DRAFT_KV_CACHE")] {
            let error = refused(family, &[(key, "fp8")]);
            assert!(error.contains(key) && error.contains(family) && error.contains("its KV cache keys"), "{family} {key}: {error}");
        }
        assert!(refused("hy4", &[("SWA_KV_CACHE", "fp8")]).contains("(its KV cache keys: MLA_KV_CACHE)"));
        assert!(refused("deepseek_v4", &[("MLA_KV_CACHE", "fp8")]).contains("(its KV cache keys: none)"));
        let mut flag = args(std::path::Path::new("/model"), 6, false);
        flag.mla_kv_cache = Some("fp8".parse().unwrap());
        assert!(resolve_family_config(&mut flag, "qwen4", &Default::default()).is_err());
        // This build serves every GLM 5.3 / ML4 record, and FP8 stays the default. GLM Flash has
        // its own switch, also on: it serves BF16, i8 and i4, and its NoPE records have no RoPE
        // storage to name.
        for family in ["glm5", "mistral_large4"] {
            let default = resolved_kv(family, &[]).unwrap();
            assert_eq!((default.mla, default.ml4_draft), (Mla::Fp8, Mla::Fp8), "{family}");
            for (value, layout) in [("bf16", Mla::Bf16), ("i8", Mla::I8), ("i8:bf16", Mla::I8), ("i8:i8", Mla::I8RopeI8),
                ("i4", Mla::I4), ("i4:bf16", Mla::I4), ("i4:i8", Mla::I4RopeI8)] {
                assert_eq!(resolved_kv(family, &[("MLA_KV_CACHE", value)]).unwrap().mla, layout, "{family} {value}");
            }
        }
        for (value, layout) in [("bf16", Mla::Bf16), ("i8", Mla::I8)] {
            assert_eq!(resolved_kv("mistral_large4", &[("DRAFT_KV_CACHE", value)]).unwrap().ml4_draft, layout, "{value}");
        }
        let k2 = |family: &str, config: &[(&str, &str)]| {
            let error = refused(family, config);
            assert!(error.contains("needs the K2 kernels") && error.contains(family), "{family} {config:?}: {error}");
        };
        assert_eq!(resolved_kv("glm5_flash", &[]).unwrap().mla, Mla::Fp8);
        for (value, layout) in [("bf16", Mla::Bf16), ("i8", Mla::I8), ("i8:bf16", Mla::I8), ("i4", Mla::I4), ("i4:bf16", Mla::I4)] {
            assert_eq!(resolved_kv("glm5_flash", &[("MLA_KV_CACHE", value)]).unwrap().mla, layout, "{value}");
        }
        for value in ["i8:i8", "i4:i8"] { assert!(refused("glm5_flash", &[("MLA_KV_CACHE", value)]).contains("NoPE"), "{value}"); }
        // A windowed mtp_dspark ring has no i4 record.
        assert!(refused("mistral_large4", &[("DRAFT_KV_CACHE", "i4")]).contains("windowed drafter"));
        assert!(refused("mistral_large4", &[("DRAFT_KV_CACHE", "i8:i8")]).contains("DRAFT_KV_CACHE"));
        // NoPE records refuse a RoPE component; RoPE families have no non-BF16 RoPE layout yet.
        assert!(refused("glm5_flash", &[("MLA_KV_CACHE", "fp8:i8")]).contains("NoPE"));
        for family in ["kimi_k3", "hy4", "glm5", "mistral_large4"] {
            assert!(refused(family, &[("MLA_KV_CACHE", "fp8:i8")]).contains("no fp8:i8 layout"), "{family}");
        }
        // Hy4-flash defaults to i8/i8 and serves matched fp8/fp8, bf16/bf16, and its 4 qualified
        // integer pairs; fp8 SWA still pairs only with fp8 MLA, and unqualified mixed float
        // (fp8/bf16) and mixed integer/non-integer pairs fail closed.
        assert!(refused("hy4_flash", &[("MLA_KV_CACHE", "bf16")]).contains("requires integer records on both MLA and SWA layers"));
        assert!(refused("hy4_flash", &[("MLA_KV_CACHE", "fp8")]).contains("requires integer records on both MLA and SWA layers"));
        assert!(refused("hy4_flash", &[("SWA_KV_CACHE", "bf16")]).contains("requires integer records on both MLA and SWA layers"));
        assert!(refused("hy4_flash", &[("SWA_KV_CACHE", "fp8")]).contains("only the MLA layers' own FP8"));
        assert!(refused("hy4_flash", &[("MLA_KV_CACHE", "fp8"), ("SWA_KV_CACHE", "bf16")])
            .contains("non-integer sliding-window layers must match"));
        // Kimi serves FP8 (default), BF16 and the K1 integer records (`KIMI_K2_MLA_KV_SERVING`);
        // Hy4-flash serves its 4 qualified integer pairs with SWA_KV_CACHE=i8 (`HY4_FLASH_K2_MLA_KV_SERVING`);
        // Hy4 waits for its K2 lane (`HY4_K2_MLA_KV_SERVING`); `int8` is not a spelling.
        assert_eq!(resolved_kv("kimi_k3", &[]).unwrap().mla, Mla::Fp8);
        assert_eq!(resolved_kv("kimi_k3", &[("DRAFT_KV_CACHE", "i8")]).unwrap().kimi_mla_draft, Mla::I8);
        for (value, dsa, swa) in [
            ("i8", Mla::I8, Mla::I8),
            ("i8:bf16", Mla::I8, Mla::I8),
            ("i8:i8", Mla::I8RopeI8, Mla::I8RopeI8),
            ("i4", Mla::I4, Mla::I8),
            ("i4:bf16", Mla::I4, Mla::I8),
            ("i4:i8", Mla::I4RopeI8, Mla::I8RopeI8),
        ] {
            assert_eq!(resolved_kv("kimi_k3", &[("MLA_KV_CACHE", value)]).unwrap().mla, dsa, "{value}");
            if !cuteafd_core::HY4_K2_MLA_KV_SERVING {
                k2("hy4", &[("MLA_KV_CACHE", value)]);
            }
            if cuteafd_core::HY4_FLASH_K2_MLA_KV_SERVING {
                let kv = resolved_kv("hy4_flash", &[("MLA_KV_CACHE", value), ("SWA_KV_CACHE", "i8")]).unwrap();
                assert_eq!((kv.hy4_flash.dsa, kv.hy4_flash.swa), (dsa, swa), "hy4_flash {value}");
            } else {
                k2("hy4_flash", &[("MLA_KV_CACHE", value), ("SWA_KV_CACHE", "i8")]);
            }
        }
        if !cuteafd_core::HY4_FLASH_K2_MLA_KV_SERVING { k2("hy4_flash", &[("SWA_KV_CACHE", "i8")]); }
        // Windowed drafter rings and SWA-512 rings have no i4 record.
        assert!(refused("kimi_k3", &[("DRAFT_KV_CACHE", "i4")]).contains("windowed drafter"));
        assert!(refused("hy4_flash", &[("SWA_KV_CACHE", "i4")]).contains("no i4 record"));
        refused("kimi_k3", &[("MLA_KV_CACHE", "int8")]);
        refused("kimi_k3", &[("DRAFT_KV_CACHE", "int8")]);
        for (family, key) in [
            ("glm5_flash", "DRAFT_KV_CACHE"), ("minimax_m3", "DRAFT_KV_CACHE"),
            ("glm5", "DRAFT_KV_CACHE")] {
            for value in ["i8", "i4", "int8"] { refused(family, &[(key, value)]); }
        }
        // Hy4 serves i8/i8:i8/i4/i4:i8 once HY4_K2_MLA_KV_SERVING is on, and still refuses `int8`.
        refused("hy4", &[("MLA_KV_CACHE", "int8")]);
        if cuteafd_core::HY4_K2_MLA_KV_SERVING {
            for (value, expected) in [("i8", cuteafd_core::MlaKvLayout::I8), ("i8:bf16", cuteafd_core::MlaKvLayout::I8),
                ("i8:i8", cuteafd_core::MlaKvLayout::I8RopeI8), ("i4", cuteafd_core::MlaKvLayout::I4),
                ("i4:bf16", cuteafd_core::MlaKvLayout::I4), ("i4:i8", cuteafd_core::MlaKvLayout::I4RopeI8)] {
                assert_eq!(resolved_kv("hy4", &[("MLA_KV_CACHE", value)]).unwrap().mla, expected, "{value}");
            }
        }
        // P3-C windowed drafters and SWA rings accept i8 but still refuse i4 and invalid spellings.
        for family in ["mimo_v2", "muse_spark"] {
            for value in ["i4", "int8"] { refused(family, &[("DRAFT_KV_CACHE", value)]); }
        }
        for family in ["step5", "muse_spark"] {
            refused(family, &[("GQA_KV_CACHE", "i4"), ("SWA_KV_CACHE", "i4")]);
            refused(family, &[("GQA_KV_CACHE", "int8")]);
        }
        for config in [&[("GQA_KV_CACHE", "i8:bf16")][..],
            &[("GQA_KV_CACHE", "int8")], &[("SWA_KV_CACHE", "i4")], &[("SWA_KV_CACHE", "int8")], &[("SWA_KV_CACHE", "i8:i8")]] {
            refused("mimo_v2", config);
        }
        // Single-valued keys take no colon form.
        assert!(refused("kimi_k3", &[("DRAFT_KV_CACHE", "fp8:fp8")]).contains("DRAFT_KV_CACHE"));
    }

    #[test]
    fn p3d_target_selection_keeps_independent_draft_records() {
        for family in ["qwen4", "qwen3_5", "inkling2", "inkling2_mini", "minimax_m3"] {
            for value in ["bf16", "fp8", "i8", "i8:i4", "i4"] {
                let kv = resolved_kv(family, &[("GQA_KV_CACHE", value)]).unwrap();
                let selected = match family {
                    "qwen4" => kv.qwen.to_string(),
                    "qwen3_5" => kv.dense_qwen.to_string(),
                    "minimax_m3" => kv.minimax.format().to_string(),
                    _ => kv.inkling.to_string(),
                };
                assert_eq!(selected, value, "{family}");
            }
            assert!(resolved_kv(family, &[("GQA_KV_CACHE", "i4:i8")]).is_err());
        }
        for family in ["inkling2", "inkling2_mini"] {
            let kv = resolved_kv(family, &[("GQA_KV_CACHE", "i8:i4"), ("SWA_KV_CACHE", "i8")]).unwrap();
            assert_eq!(kv.inkling_swa.to_string(), "i8");
            assert_eq!(kv.inkling.to_string(), "i8:i4");
            assert!(resolved_kv(family, &[("SWA_KV_CACHE", "i4")]).is_err());
            let default_kv = resolved_kv(family, &[]).unwrap();
            assert_eq!((default_kv.inkling, default_kv.inkling_swa),
                (cuteafd_core::GqaRowServingLayout::I8, cuteafd_core::GqaRowServingLayout::I8), "{family}");
        }
        for family in ["qwen3_5", "minimax_m3", "inkling2", "inkling2_mini"] {
            for draft in ["bf16", "fp8", "i8", "i4"] {
                let config = [("GQA_KV_CACHE", "i8:i4"), ("DRAFT_KV_CACHE", draft)];
                assert_eq!(resolved_kv(family, &config).is_ok(),
                    matches!(draft, "bf16" | "fp8") || (draft == "i8" && family != "minimax_m3"), "{family} {draft}");
            }
        }
    }

    #[test]
    fn p3c_optin_records_resolve_while_keeping_defaults_and_refusing_windowed_i4() {
        use cuteafd_core::{GqaPlaneServingLayout, GqaRowIntKvLayout, GqaRowServingLayout, MimoKvLayout, MimoServingKvLayout, WindowedPlaneKvLayout};
        // Shipping defaults remain unchanged.
        assert_eq!(
            resolved_kv("mimo_v2", &[]).unwrap().mimo,
            cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats::legacy(MimoKvLayout::I8, MimoKvLayout::I8)
        );
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8")]).unwrap().mimo.full,
            MimoKvLayout::I8.into()
        );
        assert_eq!(
            resolved_kv("step5", &[]).unwrap().step5,
            cuteafd_core::GqaPlaneKvLayout::Fp8.into()
        );
        assert_eq!(
            resolved_kv("muse_spark", &[]).unwrap().muse,
            cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats::DEFAULT
        );
        // Opt-in P3-C formats resolve cleanly.
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "fp8")]).unwrap().mimo.full,
            MimoKvLayout::Fp8.into()
        );
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8:i4")]).unwrap().mimo.full,
            MimoServingKvLayout::Integer(GqaRowIntKvLayout::I8I4)
        );
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i4")]).unwrap().mimo.full,
            MimoServingKvLayout::Integer(GqaRowIntKvLayout::I4)
        );
        assert_eq!(
            resolved_kv("mimo_v2", &[("DRAFT_KV_CACHE", "i8")]).unwrap().windowed_draft,
            Some(WindowedPlaneKvLayout::I8)
        );
        assert_eq!(
            resolved_kv("step5", &[("GQA_KV_CACHE", "i8"), ("SWA_KV_CACHE", "i8")]).unwrap().step5,
            cuteafd_loader_step5::serving_capacity::step5::Step5KvFormats {
                full: GqaPlaneServingLayout::I8,
                sliding: GqaPlaneServingLayout::I8,
            }
        );
        assert_eq!(
            resolved_kv("muse_spark", &[("GQA_KV_CACHE", "i4"), ("SWA_KV_CACHE", "i8")]).unwrap().muse,
            cuteafd_loader_muse_spark::families::muse_spark::cache::MuseKvFormats {
                full: GqaRowServingLayout::I4,
                sliding: GqaRowServingLayout::I8,
            }
        );
        assert_eq!(
            resolved_kv("muse_spark", &[("DRAFT_KV_CACHE", "i8")]).unwrap().windowed_draft,
            Some(WindowedPlaneKvLayout::I8)
        );
        // Windowed drafter i4 remains strictly refused.
        for family in ["mimo_v2", "muse_spark"] {
            let error = resolved_kv(family, &[("DRAFT_KV_CACHE", "i4")]).unwrap_err();
            assert!(format!("{error:#}").contains("windowed"));
        }
    }

    #[test]
    fn p3c_independent_swa_resolves_distinct_layouts_and_refuses_windowed_i4() {
        for (family, default, other) in [
            ("step5", "fp8", "bf16"), ("muse_spark", "i8", "fp8"),
        ] {
            for config in [
                vec![("GQA_KV_CACHE", other)],
                vec![("SWA_KV_CACHE", other)],
                vec![("GQA_KV_CACHE", default), ("SWA_KV_CACHE", other)],
                vec![("GQA_KV_CACHE", other), ("SWA_KV_CACHE", default)],
                vec![("GQA_KV_CACHE", default), ("SWA_KV_CACHE", default)],
                vec![("GQA_KV_CACHE", other), ("SWA_KV_CACHE", other)],
            ] {
                assert!(resolved_kv(family, &config).is_ok(), "{family} {config:?}");
            }
            for gqa in ["i8", "i8:i4", "i4"] {
                for swa in ["bf16", "fp8", "i8"] {
                    assert!(resolved_kv(family, &[("GQA_KV_CACHE", gqa), ("SWA_KV_CACHE", swa)]).is_ok(),
                        "{family} gqa={gqa} swa={swa}");
                }
            }
            // Unsupported full-attention K:V spellings keep their unsupported-layout diagnostic.
            for gqa in ["fp8:bf16", "i8:bf16"] {
                let error = resolved_kv(family, &[("GQA_KV_CACHE", gqa)]).unwrap_err();
                assert!(format!("{error:#}").contains(&format!("has no {gqa} layout")));
            }
            let error = resolved_kv(family, &[("SWA_KV_CACHE", "i4")]).unwrap_err();
            assert!(format!("{error:#}").contains("SWA_KV_CACHE (windowed) KV cache has no i4 layout (supported: fp8, bf16, i8)"));
        }
    }

    /// run-family.sh checks a non-default GLM 5.3 / ML4 record with this exact call (settings
    /// only, the record in --config, and ML4's final speculator) before --restart stops anything.
    /// Served records pass only with their programs, and GLM 5.3's FP8 attention weights take only
    /// FP8. The program names and geometry are constructed.
    #[test]
    fn settings_only_plan_checks_glm_and_ml4_records_for_the_launcher() {
        use cuteafd_loader::plan::testing;
        let dir = tempfile::tempdir().unwrap();
        let empty = dir.path().join("EMPTY.json");
        std::fs::write(&empty, r#"{"programs": []}"#).unwrap();
        let programs = dir.path().join("PROGRAMS.json");
        let mut exports = Vec::new();
        for (name, tag, bytes) in [("glm_sparse_mla_decode_m64", "fp8", 656), ("glm_sparse_mla_decode_kvi8_m64", "i8", 672),
            ("ml4_rank_pack_m64", "fp8", 656), ("ml4_rank_pack_kvi8_i8_m64", "i8_i8", 608),
            ("ml4_rank_pack_nope_m64", "fp8", 528), ("ml4_rank_pack_nope_kvi8_m64", "i8", 544)] {
            exports.push(serde_json::json!({"name": name, "geometry": {"kv_cache": tag, "record_bytes": bytes}}));
        }
        for prefix in ["ml4_draft", "ml4_draft2"] {
            for stage in ["producer", "attention"] {
                exports.push(serde_json::json!({"name": format!("{prefix}_{stage}_kvi8_m64"), "geometry": {}}));
            }
        }
        std::fs::write(&programs, serde_json::json!({"programs": exports}).to_string()).unwrap();
        let bf16 = dir.path().join("models--test--GLM-BF16/snapshots/test");
        testing::write_snapshot(&bf16, &testing::glm5_config(), &testing::glm5_bf16_attention_tensors(), None);
        let fp8 = dir.path().join("models--zai-org--GLM-5.3/snapshots/test");
        testing::write_snapshot(&fp8, &testing::glm5_config(),
            &testing::glm5_tensors(|n, r, k| testing::fp8(n, r, k, None)), None);
        let ml4 = dir.path().join("ml4");
        std::fs::create_dir(&ml4).unwrap();
        std::fs::write(ml4.join("config.json"), testing::mistral_large4_config().to_string()).unwrap();
        std::fs::write(ml4.join("params.json"), ml4_params("2048,2048,2048")).unwrap();
        let check_as = |speculator: &str, snapshot: &std::path::Path, launch: &str, manifest: &std::path::Path| {
            let config = dir.path().join("kv-check.config");
            std::fs::write(&config, launch).unwrap();
            let mut request = args(snapshot, 0, false);
            (request.config, request.workspace_manifest) = (Some(config), Some(manifest.into()));
            (request.layout, request.resolve_settings_only, request.speculator) = (false, true, speculator.into());
            run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"))
        };
        let check = |snapshot: &std::path::Path, launch: &str, manifest: &std::path::Path|
            check_as(if snapshot == ml4 { "dspark" } else { "off" }, snapshot, launch, manifest);
        // With no drafter, FP8, BF16 and i8 are ignored, so no drafter programs are needed. Values
        // the ring never takes are still refused. `auto` follows the final choice.
        let absent = dir.path().join("absent");
        for speculator in ["off", "auto"] {
            for draft in ["fp8", "bf16", "i8"] {
                let launch = format!("MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE={draft}\n");
                assert_eq!(check_as(speculator, &ml4, &launch, &absent), Ok(()), "{speculator} {draft}");
            }
            for draft in ["i4", "int8"] {
                let launch = format!("MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE={draft}\n");
                assert!(check_as(speculator, &ml4, &launch, &absent).unwrap_err().contains("DRAFT_KV_CACHE"), "{speculator} {draft}");
            }
        }
        assert!(check_as("auto", &ml4, "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nSPECULATOR=dspark\n", &empty).is_err());
        for (snapshot, launch) in [(&bf16, "MLA_KV_CACHE=i8\n"), (&ml4, "MLA_KV_CACHE=i8:i8\nDRAFT_KV_CACHE=fp8\n"),
            (&ml4, "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n"), (&ml4, "MLA_KV_CACHE=i8:i8\nDRAFT_KV_CACHE=i8\n")] {
            assert_eq!(check(snapshot, launch, &programs), Ok(()), "{launch:?}");
            assert!(check(snapshot, launch, &empty).is_err(), "{launch:?}");
        }
        // FP8 needs no programs or weights.
        for (snapshot, launch) in [(&bf16, "MLA_KV_CACHE=fp8\n"), (&fp8, "MLA_KV_CACHE=fp8\n"),
            (&ml4, "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=fp8\n")] {
            assert_eq!(check(snapshot, launch, &dir.path().join("absent")), Ok(()), "{launch:?}");
        }
        let error = check(&fp8, "MLA_KV_CACHE=i8\n", &programs).unwrap_err();
        assert!(error.contains("GLM 5.3 checkpoint zai-org/GLM-5.3 has FP8 attention weights, and i8 KV isn't available"), "{error}");
    }

    /// The early check reads the launch checkpoint's own drafter (so a model override's too), whole
    /// or TP2, before the launcher stops anything. FP8, and a launch with no drafter, read nothing.
    /// The program names are constructed.
    #[test]
    fn the_early_check_reads_ml4s_real_drafter() {
        let dir = tempfile::tempdir().unwrap();
        let mut programs = Vec::new();
        for prefix in ["ml4_draft", "ml4_draft2"] {
            for stage in ["producer", "attention"] {
                for tag in ["kvi8", "kvbf16"] {
                    programs.push(serde_json::json!({"name": format!("{prefix}_{stage}_{tag}_m64"), "geometry": {}}));
                }
            }
        }
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, serde_json::json!({"programs": programs}).to_string()).unwrap();
        let snapshot = |name: &str, params: Option<String>| {
            let path = dir.path().join(name);
            std::fs::create_dir(&path).unwrap();
            std::fs::write(path.join("config.json"),
                cuteafd_loader_placement::plan::testing::mistral_large4_config().to_string()).unwrap();
            if let Some(params) = params { std::fs::write(path.join("params.json"), params).unwrap(); }
            path
        };
        let good = snapshot("good", Some(ml4_params("2048,2048,2048")));
        let bad = [snapshot("window", Some(ml4_params("1024,1024,1024"))), snapshot("none", None),
            snapshot("no-drafter", Some("{}".into()))];
        let config = dir.path().join("kv-check.config");
        let check = |snapshot: &std::path::Path, draft: &str, speculator: &str, tp2: &str| {
            std::fs::write(&config, format!("MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE={draft}\nTP2_DFLASH={tp2}\n")).unwrap();
            let mut request = args(snapshot, 0, false);
            (request.config, request.workspace_manifest) = (Some(config.clone()), Some(manifest.clone()));
            (request.layout, request.resolve_settings_only) = (false, true);
            request.speculator = speculator.into();
            run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"))
        };
        assert_eq!(check(&good, "i8", "dspark", "both"), Err("TP2_DFLASH must be on or off".into()));
        for tp2 in ["off", "on"] {
            for draft in ["bf16", "i8"] {
                assert_eq!(check(&good, draft, "dspark", tp2), Ok(()), "{draft} {tp2}");
                for bad in &bad {
                    let error = check(bad, draft, "dspark", tp2).unwrap_err();
                    assert!(error.contains(&format!("Mistral Large 4 {draft} drafter records")), "{draft} {tp2}: {error}");
                    assert_eq!(check(bad, draft, "off", tp2), Ok(()), "{draft} {tp2}");
                }
            }
            for bad in &bad { assert_eq!(check(bad, "fp8", "dspark", tp2), Ok(()), "{tp2}"); }
        }
    }

    /// ML4's `params.json` drafter block, as released except for the rings' windows.
    fn ml4_params(windows: &str) -> String {
        serde_json::json!({"mtp": {"n_layers": 3, "depth": 3, "ragged_attention": windows,
            "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
            "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}}}).to_string()
    }

    /// A record other than FP8 is refused before the launcher stops anything if any
    /// of its programs is missing. The names and geometry are constructed.
    #[test]
    fn the_early_check_refuses_a_flash_record_without_its_programs() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        let check = |record| check_flash_record(record, dir.path(), Some(&manifest)).map_err(|e| format!("{e:#}"));
        assert_eq!(check(Fp8), Ok(())); // never reads the manifest
        assert!(check(I8).unwrap_err().contains("GLM Flash i8 records need their programs: reading"));
        let programs: Vec<_> = [Fp8, I8].into_iter().flat_map(|record| ["glmf_mla_producer", "glmf_sparse_mla_decode"].map(|stem|
            serde_json::json!({"name": format!("{stem}{}_m64", record.fp8_base_program_suffix(false)),
                "geometry": {"kv_cache": record.program_tag(), "record_bytes": record.nope_record_bytes()}}))).collect();
        std::fs::write(&manifest, serde_json::json!({"programs": programs}).to_string()).unwrap();
        assert_eq!(check(I8), Ok(()));
        for record in [Bf16, I4] {
            let error = check(record).unwrap_err();
            assert!(error.contains("need the missing coordinator export") && error.contains(record.program_tag()), "{error}");
        }
    }

    /// GLM 5.3 and ML4, before the launcher stops anything: the target's and ML4's drafter's
    /// programs are checked separately, and FP8 checks nothing. The names and geometry are constructed.
    #[test]
    fn the_early_check_covers_glm_and_ml4_targets_and_the_drafter() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8RopeI8, I8};
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        let check = |family, record, draft| check_record_programs(family, record, draft, dir.path(), Some(&manifest))
            .map_err(|e| format!("{e:#}"));
        assert_eq!(check("glm5", Fp8, None), Ok(())); // these never read the manifest
        assert_eq!(check("mistral_large4", Fp8, Some(Fp8)), Ok(()));
        assert!(check("glm5", I8, None).unwrap_err().contains("GLM 5.3 i8 records need their programs: reading"));
        assert!(check("mistral_large4", Fp8, Some(Bf16)).unwrap_err()
            .contains("Mistral Large 4 bf16 records need their programs: reading"));
        let mut programs = Vec::new();
        for (name, tag, bytes) in [("glm_sparse_mla_decode_m64", "fp8", 656), ("glm_sparse_mla_decode_kvi8_m64", "i8", 672),
            ("ml4_rank_pack_m64", "fp8", 656), ("ml4_rank_pack_kvi8_i8_m64", "i8_i8", 608),
            ("ml4_rank_pack_nope_m64", "fp8", 528), ("ml4_rank_pack_nope_kvi8_m64", "i8", 544)] {
            programs.push(serde_json::json!({"name": name, "geometry": {"kv_cache": tag, "record_bytes": bytes}}));
        }
        for prefix in ["ml4_draft", "ml4_draft2"] {
            for stage in ["producer", "attention"] {
                programs.push(serde_json::json!({"name": format!("{prefix}_{stage}_kvi8_m64"), "geometry": {}}));
            }
        }
        let write = |programs: &[serde_json::Value]|
            std::fs::write(&manifest, serde_json::json!({"programs": programs}).to_string()).unwrap();
        write(&programs);
        assert_eq!(check("glm5", I8, None), Ok(()));
        assert!(check("glm5", Bf16, None).unwrap_err().contains("glm_sparse_mla_decode_kvbf16_m64"));
        // ML4's target and drafter in every combination: neither stands in for the other.
        assert_eq!(check("mistral_large4", I8RopeI8, Some(I8)), Ok(()));
        assert_eq!(check("mistral_large4", I8RopeI8, Some(Fp8)), Ok(()));
        assert_eq!(check("mistral_large4", Fp8, Some(I8)), Ok(()));
        assert!(check("mistral_large4", Fp8, Some(Bf16)).unwrap_err()
            .contains("bf16 drafter records need the missing coordinator export ml4_draft_producer_kvbf16_m64"));
        let without: Vec<_> = programs.iter().filter(|p| p["name"] != "ml4_draft2_attention_kvi8_m64").cloned().collect();
        write(&without);
        assert!(check("mistral_large4", I8RopeI8, Some(I8)).unwrap_err().contains("ml4_draft2_attention_kvi8_m64"));
        assert_eq!(check("mistral_large4", I8RopeI8, Some(Fp8)), Ok(()));
    }

    /// The launcher compares both with what it serves. FP8 plans name neither, and a plan with no
    /// drafter names no drafter record.
    #[test]
    fn glm_and_ml4_plans_name_each_record_unless_it_is_fp8() {
        use cuteafd_core::MlaKvLayout::{self as Mla, Bf16, Fp8, I4RopeI8, I8};
        for family in ["glm5", "mistral_large4"] {
            for &target in <Mla as cuteafd_core::PhysicalKvLayout>::ALL {
                for (draft, speculator) in [Fp8, Bf16, I8].into_iter().flat_map(|draft| ["off", "dspark"].map(|s| (draft, s))) {
                    let mut request = args(std::path::Path::new("/model"), 0, false);
                    (request.kv.mla, request.kv.ml4_draft, request.speculator) = (target, draft, speculator.into());
                    let mut settings = resolve_settings(&mut request, family, &Default::default()).unwrap();
                    let mut named = |key: &str| settings.remove(key).map(|setting| setting.value);
                    assert_eq!(named("mla_kv_cache"), (target != Fp8).then(|| target.label().into()), "{family} {target}");
                    assert_eq!(named("draft_kv_cache"),
                        (family == "mistral_large4" && speculator != "off" && draft != Fp8).then(|| draft.label().into()),
                        "{family} {draft} {speculator}");
                    let layout = options(&request).unwrap().layout.unwrap();
                    assert_eq!((layout.mla_kv, layout.ml4_draft_kv), (target, draft));
                }
            }
        }
        assert_eq!(I4RopeI8.label(), "i4:i8");
    }

    /// The launcher prints the plan's decode with its reason and gives serve the value.
    #[test]
    fn a_plan_names_its_exl3_decode_and_why_it_is_not_int8() {
        use cuteafd_loader_placement::plan::{fitq_decode::{Decision, Decode, Request}, fitq_prefill::Policy::{Exact, Int8}};
        assert_eq!(args(std::path::Path::new("/model"), 0, false).fitq_decode, Request::AUTO);
        for (asked, runs, why, shown) in [
            ("auto", Decode { core: Int8, routed: Int8 }, None, "auto: int8, which this launch and its programs can run"),
            ("auto", Decode::EXACT, Some("this launch has experts on Sparks"), "auto: 16 bits, because this launch has experts on Sparks"),
            ("core:auto", Decode::EXACT, Some("no program"), "auto: 16 bits, because no program"),
            ("auto", Decode { core: Int8, routed: Exact }, Some("no program"), "auto: 16 bits for the experts, because no program"),
            ("int8", Decode { core: Int8, routed: Int8 }, None, "explicit"),
            ("exact", Decode::EXACT, None, "explicit"),
            ("rtx:int8", Decode { core: Exact, routed: Int8 }, None, "explicit"),
        ] {
            let mut request = args(std::path::Path::new("/model"), 0, false);
            request.fitq_decode = asked.parse().unwrap();
            let setting = exl3_decode_setting(&request, &Decision { decode: runs, why_exact: why.map(Into::into) });
            assert_eq!((setting.value, setting.provenance), (runs.to_string(), shown.to_owned()), "{asked}");
        }
    }

    /// The launcher gives serve the record the plan names, so only a non-FP8 Flash plan names one.
    #[test]
    fn a_flash_plan_names_its_record_unless_it_is_fp8() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I8};
        for record in [Fp8, Bf16, I8, I4] {
            let mut request = args(std::path::Path::new("/model"), 0, false);
            request.kv.mla = record;
        assert_eq!(
            resolve_settings(&mut request, "glm5_flash", &Default::default()).unwrap()
                .remove("mla_kv_cache").map(|setting| setting.value),
            (record != Fp8).then(|| record.label().into()),
            "{record}"
        );
        assert_eq!(options(&request).unwrap().layout.unwrap().mla_kv, record);
        }
    }

    /// Hy4 and Ling-3.3 plans also name their non-FP8 record so the launcher can assert plan == serve.
    #[test]
    fn hy4_and_ling33_plans_name_their_record_unless_it_is_fp8() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I4RopeI8, I4m, I4mRopeI8, I8, I8RopeI8};
        for family in ["hy4", "ling33"] {
            for record in [Fp8, Bf16, I8, I8RopeI8, I4, I4RopeI8, I4m, I4mRopeI8] {
                let mut request = args(std::path::Path::new("/model"), 0, false);
                request.kv.mla = record;
                let named = resolve_settings(&mut request, family, &Default::default()).unwrap()
                    .remove("mla_kv_cache").map(|setting| setting.value);
                assert_eq!(named, (record != Fp8).then(|| record.label().into()), "{family} {record}");
                assert_eq!(options(&request).unwrap().layout.unwrap().mla_kv, record);
            }
        }
    }

    /// Ling-3.3 drafts with dSpark on every layout unless it is told not to, as its launcher does (#1396). A plan that
    /// drafts names its rings unless they are FP8, and one that does not names none.
    #[test]
    fn a_ling33_plan_drafts_with_dspark_by_default_and_names_its_rings() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I8};
        let dir = tempfile::tempdir().unwrap();
        let resolved = |speculator: &str, cfg: &[(&str, &str)]| {
            let mut request = args(dir.path(), 0, false);
            (request.speculator, request.drafter_snapshot) = (speculator.into(), (speculator == "dspark").then(|| dir.path().join("drafter")));
            let cfg = cfg.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
            resolve_speculator(&mut request, dir.path(), "ling33", &cfg).map(|()| request)
        };
        for rtx in [1, 2] {
            for sparks in [0, 2] {
                for (configured, expected) in [(None, "dspark"), (Some("auto"), "dspark"), (Some("dspark"), "dspark"), (Some("off"), "off")] {
                    let mut request = args(dir.path(), sparks, false);
                    (request.rtx, request.speculator) = (rtx, "auto".into());
                    let cfg = configured.map(|value| ("SPECULATOR".to_string(), value.to_string())).into_iter().collect();
                    resolve_speculator(&mut request, dir.path(), "ling33", &cfg).unwrap();
                    assert_eq!(request.speculator, expected, "{rtx} RTX, {sparks} Sparks, {configured:?}");
                }
            }
        }
        let mut disabled = args(dir.path(), 0, false);
        disabled.no_speculator = true;
        resolve_speculator(&mut disabled, dir.path(), "ling33", &Default::default()).unwrap();
        assert_eq!(disabled.speculator, "off");
        // The launcher resolves an unset key and `auto` to the same drafter.
        let launcher = include_str!("../../../../../scripts/launch/run-family.sh");
        let rule = launcher.lines().skip_while(|line| !line.starts_with("if [[ \"$family\" == ling33 && ( -z \"$speculator\"")).nth(1);
        assert_eq!(rule, Some("  speculator=dspark"));
        // A drafter that is named is used.
        let mut named = args(dir.path(), 0, false);
        named.drafter_snapshot = Some(dir.path().join("drafter"));
        resolve_speculator(&mut named, dir.path(), "ling33", &Default::default()).unwrap();
        assert_eq!(named.speculator, "dspark");
        for refused in ["mtp", "dflash2"] {
            assert!(format!("{:#}", resolved(refused, &[]).unwrap_err()).contains("does not apply to ling33"), "{refused}");
        }
        for speculator in ["off", "dspark"] {
            for rings in [Fp8, Bf16, I8] {
                let mut request = resolved(speculator, &[]).unwrap();
                request.kv.ling33_draft = rings;
                let named = resolve_settings(&mut request, "ling33", &Default::default()).unwrap().remove("draft_kv_cache").map(|setting| setting.value);
                assert_eq!(named, (speculator == "dspark" && rings != Fp8).then(|| rings.label().into()), "{speculator} {rings}");
                assert_eq!(options(&request).unwrap().layout.unwrap().ling33_draft_kv, rings);
            }
        }
    }

    /// The launcher verifies serve gets the target and active draft records the plan sized, so
    /// only non-FP8 target records and non-FP8 active drafter records are named in
    /// `resolved_settings` (default FP8 plan JSON is unchanged, and `SPECULATOR=off` never emits
    /// `draft_kv_cache`).
    #[test]
    fn a_kimi_plan_names_its_records_unless_they_are_fp8() {
        use cuteafd_core::{GqaPlaneKvLayout, MlaKvLayout::{Bf16, Fp8, I4, I4RopeI8, I8, I8RopeI8}};
        for speculator in ["off", "dflash2", "dspark"] {
            for target in [Fp8, Bf16, I8, I8RopeI8, I4, I4RopeI8] {
                for (draft_mla, draft_plane, expected_draft) in [
                    (Fp8, GqaPlaneKvLayout::Fp8, None),
                    (Bf16, GqaPlaneKvLayout::Bf16, Some("bf16")),
                    (I8, GqaPlaneKvLayout::Fp8, Some("i8")),
                ] {
                    let mut request = args(std::path::Path::new("/model"), 6, false);
                    request.speculator = speculator.into();
                    request.kv.mla = target;
                    request.kv.kimi_mla_draft = draft_mla;
                    request.draft_kv_cache = draft_plane;
                    let resolved = resolve_settings(&mut request, "kimi_k3", &Default::default()).unwrap();
                    let named_target = resolved.get("mla_kv_cache").map(|setting| setting.value.clone());
                    let named_draft = resolved.get("draft_kv_cache").map(|setting| setting.value.clone());
                    assert_eq!(named_target, (target != Fp8).then(|| target.label().into()), "{speculator} {target} {draft_mla}");
                    let expected_active_draft = if speculator == "off" { None } else { expected_draft };
                    assert_eq!(named_draft, expected_active_draft.map(Into::into), "{speculator} {target} {draft_mla}");
                    // Top-level --resolve-settings-only `draft_kv_cache` is also omitted when speculator=off.
                    let output = settings_only_output("kimi_k3", &request, resolved, &Default::default(), None);
                    if speculator == "off" {
                        assert!(output.get("draft_kv_cache").is_none(), "{target} {draft_mla}: {output}");
                        assert!(output["resolved_settings"].get("draft_kv_cache").is_none(), "{target} {draft_mla}: {output}");
                    } else {
                        assert_eq!(output.get("draft_kv_cache").and_then(|v| v.as_str()),
                            Some(draft_mla.label()), "{speculator} {target} {draft_mla}");
                    }
                    let layout = options(&request).unwrap().layout.unwrap();
                    assert_eq!(layout.mla_kv, target);
                    assert_eq!(layout.kimi_mla_draft_kv, draft_mla);
                }
            }
        }
    }

    /// Pre-stop `--resolve-settings-only` (and storage-only plan) enforces all 4 untested-setup
    /// refusals and `KvFormats::require_installed` for Kimi integer KV, while allowing qualified
    /// Kimi setups and leaving BF16/FP8 routes untouched.
    #[test]
    fn check_kimi_record_refuses_all_four_untested_setups_and_missing_programs_before_stop() {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        use cuteafd_loader_kimi_k3::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};

        let make_k31 = |dir: &std::path::Path| {
            let mut k31 = cuteafd_loader_placement::plan::testing::kimi_k3_config();
            k31["model_type"] = serde_json::json!("kimi_k31");
            k31["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
            let full_layers = k31["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
            k31["text_config"]["dsa_config"] = serde_json::json!({
                "dsa_layers": full_layers, "index_num_heads": 64, "index_head_dim": 128, "index_topk": 2048,
                "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1, "index_skip_topk_offset": 1,
            });
            std::fs::write(dir.join("config.json"), serde_json::to_vec(&k31).unwrap()).unwrap();
        };
        let make_manifest = |path: &std::path::Path, omit: Option<&str>| {
            let mut programs = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for target in MlaKvLayout::ALL.iter().copied() {
                let draft = if matches!(target, MlaKvLayout::Fp8 | MlaKvLayout::Bf16 | MlaKvLayout::I8) {
                    DraftKv::Mla(target)
                } else {
                    DraftKv::Absent
                };
                for (name, record) in KvFormats::new(target, draft).unwrap().programs() {
                    if omit == Some(name.as_str()) || !seen.insert(name.clone()) { continue; }
                    let geometry = if name.contains("_gather") {
                        serde_json::json!({"row_bytes": record.record_bytes(), "page_bytes": 64 * record.record_bytes()})
                    } else {
                        serde_json::json!({"kv_cache": record.kernel_kv_cache(true)})
                    };
                    programs.push(serde_json::json!({"name": name, "geometry": geometry}));
                }
            }
            std::fs::write(path, serde_json::json!({"programs": programs}).to_string()).unwrap();
        };

        let k31_dir = tempfile::tempdir().unwrap();
        make_k31(k31_dir.path());

        let k3_bf16_dir = tempfile::tempdir().unwrap();
        std::fs::write(k3_bf16_dir.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap()).unwrap();
        std::fs::write(k3_bf16_dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {"language_model.model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors"}
            })).unwrap()).unwrap();

        let k3_k6_dir = tempfile::tempdir().unwrap();
        std::fs::write(k3_k6_dir.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap()).unwrap();
        std::fs::write(k3_k6_dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {"language_model.model.layers.0.self_attn.q_proj.trellis": "model-00001.safetensors"}
            })).unwrap()).unwrap();

        let manifest_dir = tempfile::tempdir().unwrap();
        let manifest = manifest_dir.path().join("PROGRAMS.json");
        make_manifest(&manifest, None);

        let dflash_dir = tempfile::tempdir().unwrap();
        std::fs::write(dflash_dir.path().join("config.json"), serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 7168, "intermediate_size": 14336,
            "num_hidden_layers": 5, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "rms_norm_eps": 1e-5,
            "vocab_size": 163840, "draft_vocab_size": 163840, "max_position_embeddings": 1048576,
            "num_target_layers": 93,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 4096, "use_sliding_window": true, "is_causal": false,
            "mla_use_output_gate": false, "attention_bias": false, "hidden_act": "silu", "fc_norm": false,
            "rope_parameters": {
                "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
                "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
                "mscale": 1.0, "mscale_all_dim": 1.0
            },
            "dflash_config": {
                "attention_mode": "mla", "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [0, 1], "mask_token_id": 163592
            }
        }).to_string()).unwrap();
        let dspark_dir = tempfile::tempdir().unwrap();
        std::fs::write(dspark_dir.path().join("config.json"), serde_json::json!({
            "speculators_model_type": "dspark"
        }).to_string()).unwrap();

        let run_check_with = |dir: &std::path::Path, launch: &str, manifest_path: Option<&std::path::Path>,
                              speculator: &str, drafter_snapshot: Option<&std::path::Path>,
                              settings_only: bool| -> Result<(), String> {
            let cfg_path = dir.join("kv-check.config");
            std::fs::write(&cfg_path, launch).unwrap();
            let mut request = args(dir, 0, false);
            request.config = Some(cfg_path);
            request.layout = false;
            request.resolve_settings_only = settings_only;
            request.speculator = speculator.into();
            request.drafter_snapshot = drafter_snapshot.map(PathBuf::from);
            request.workspace_manifest = manifest_path.map(PathBuf::from);
            run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"))
        };
        let run_check = |dir: &std::path::Path, launch: &str, manifest_path: Option<&std::path::Path>,
                         speculator: &str, settings_only: bool| -> Result<(), String> {
            run_check_with(dir, launch, manifest_path, speculator, None, settings_only)
        };

        // Qualified cards pass across all 4 integer formats, draft i8, SPECULATOR_FP8=on|off, and auto attention.
        for kv in ["i8", "i8:i8", "i4", "i4:i8"] {
            // kimi-k31-mc-min (1-RTX)
            run_check(k31_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=1\n"), Some(&manifest), "off", true).unwrap();
            // kimi-k31-mc-max (2-RTX, auto -> context)
            run_check(k31_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=2\nATTENTION_PLACEMENT=auto\n"), Some(&manifest), "off", true).unwrap();
            // kimi-k3-max (2-RTX compact core, auto -> context) + draft i8 + SPECULATOR_FP8 on|off
            for fp8 in ["on", "off"] {
                run_check_with(k3_k6_dir.path(), &format!(
                    "MLA_KV_CACHE={kv}\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=auto\nSPECULATOR_FP8={fp8}\n"
                ), Some(&manifest), "dflash2", Some(dflash_dir.path()), true).unwrap();
            }
        }
        // fp8 target + i8 draft passes on qualified K3 compact core with actual DFlash2 snapshot.
        run_check_with(k3_k6_dir.path(), "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\n",
            Some(&manifest), "dflash2", Some(dflash_dir.path()), true).unwrap();

        // Missing manifest / missing integer program is refused pre-stop.
        let missing_manifest = manifest_dir.path().join("absent.json");
        let err = run_check(k31_dir.path(), "MLA_KV_CACHE=i8\nRTX_GPUS=2\n", Some(&missing_manifest), "off", true).unwrap_err();
        assert!(err.contains("MLA_KV_CACHE=i8") && err.contains("need their programs"), "{err}");

        let partial = manifest_dir.path().join("partial.json");
        make_manifest(&partial, Some("kimik31_sparse_mla_h96_i8_m64"));
        let err = run_check(k31_dir.path(), "MLA_KV_CACHE=i8\nRTX_GPUS=1\n", Some(&partial), "off", true).unwrap_err();
        assert!(err.contains("kimik31_sparse_mla_h96_i8_m64") && err.contains("missing"), "{err}");

        // Drafter OFF ignores supported DRAFT_KV_CACHE=i8 (no drafter programs required and no
        // untested-setup refusal when target is float).
        let no_draft_i8_manifest = manifest_dir.path().join("no-draft-i8.json");
        make_manifest(&no_draft_i8_manifest, Some("kimik3_mla_draft_producer_i8_m64"));
        run_check(k3_bf16_dir.path(), "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\nDECODE_ROWS=128\n",
            Some(&missing_manifest), "off", true).unwrap();
        run_check(k31_dir.path(), "MLA_KV_CACHE=i8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\n",
            Some(&no_draft_i8_manifest), "off", true).unwrap();
        // With drafter ON (dflash2), omitting a DFlash2 i8 program IS refused pre-stop.
        let err = run_check_with(k3_k6_dir.path(), "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\n",
            Some(&no_draft_i8_manifest), "dflash2", Some(dflash_dir.path()), true).unwrap_err();
        assert!(err.contains("kimik3_mla_draft_producer_i8_m64") && err.contains("missing"), "{err}");

        // Provisional `dspark` label without a resolved drafter snapshot defers actual drafter
        // validation so a reverse override (`SPECULATOR=dspark` + MLA DFlash2 snapshot) is not
        // refused prematurely during defaults lookup; once `--drafter-snapshot` is provided,
        // actual `config.json` decides:
        let k31_cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(k31_dir.path().join("config.json")).unwrap()).unwrap();
        let mut dspark_req = args(k31_dir.path(), 0, false);
        dspark_req.speculator = "dspark".into();
        dspark_req.kv.kimi_mla_draft = MlaKvLayout::I8;
        dspark_req.workspace_manifest = Some(manifest.clone());
        check_kimi_record(&dspark_req, k31_dir.path(), &k31_cfg, true).unwrap();
        // Actual block dSpark snapshot refuses DRAFT_KV_CACHE=i8 under either `dspark` or `dflash2`.
        dspark_req.drafter_snapshot = Some(dspark_dir.path().to_path_buf());
        let err = format!("{:#}", check_kimi_record(&dspark_req, k31_dir.path(), &k31_cfg, true).unwrap_err());
        assert!(err.contains("block dSpark") && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        let err = run_check_with(k3_k6_dir.path(), "MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\nRTX_GPUS=2\n",
            Some(&missing_manifest), "dflash2", Some(dspark_dir.path()), true).unwrap_err();
        assert!(err.contains("block dSpark") && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        // Reverse override (`--speculator dspark` + actual MLA DFlash2 snapshot) resolves MLA i8,
        // passes on qualified setups, enforces installed DFlash2 i8 programs, and refuses untested setups.
        dspark_req.drafter_snapshot = Some(dflash_dir.path().to_path_buf());
        dspark_req.rtx = 2;
        check_kimi_record(&dspark_req, k31_dir.path(), &k31_cfg, true).unwrap();
        dspark_req.workspace_manifest = Some(no_draft_i8_manifest.clone());
        let err = format!("{:#}", check_kimi_record(&dspark_req, k31_dir.path(), &k31_cfg, true).unwrap_err());
        assert!(err.contains("kimik3_mla_draft_producer_i8_m64") && err.contains("missing"), "{err}");
        dspark_req.workspace_manifest = Some(manifest.clone());
        dspark_req.decode_rows = "128".parse().unwrap();
        let err = format!("{:#}", check_kimi_record(&dspark_req, k31_dir.path(), &k31_cfg, true).unwrap_err());
        assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128")
            && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        // [NIT 1] CONCURRENCY=1 + DECODE_ROWS=128 + integer KV surfaces the named integer cap
        // before generic concurrency-demand checks, and setup checks run before manifest reads.
        let err = run_check(k31_dir.path(), "MLA_KV_CACHE=i8\nRTX_GPUS=2\nCONCURRENCY=1\nDECODE_ROWS=128\n",
            Some(&missing_manifest), "off", true).unwrap_err();
        assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128")
            && err.contains("MLA_KV_CACHE=i8") && !err.contains("missing"), "{err}");

        // All 4 refusals on all 4 integer target formats AND fp8 target + active DFlash2 i8 draft
        // (in both --resolve-settings-only AND storage-only plan!).
        for (kv_cfg, spec, drafter, marker) in [
            ("MLA_KV_CACHE=i8\n", "off", None, "MLA_KV_CACHE=i8"),
            ("MLA_KV_CACHE=i8:i8\n", "off", None, "MLA_KV_CACHE=i8:i8"),
            ("MLA_KV_CACHE=i4\n", "off", None, "MLA_KV_CACHE=i4"),
            ("MLA_KV_CACHE=i4:i8\n", "off", None, "MLA_KV_CACHE=i4:i8"),
            ("MLA_KV_CACHE=fp8\nDRAFT_KV_CACHE=i8\n", "dflash2", Some(dflash_dir.path()), "DRAFT_KV_CACHE=i8"),
        ] {
            for settings_only in [true, false] {
                let err = run_check_with(k31_dir.path(), &format!("{kv_cfg}RTX_GPUS=2\nDECODE_ROWS=128\n"),
                    Some(&manifest), spec, drafter, settings_only).unwrap_err();
                assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128")
                    && err.contains(marker) && !err.contains("missing"), "{err}");

                for placement in ["heads", "layers"] {
                    let err = run_check_with(k31_dir.path(),
                        &format!("{kv_cfg}RTX_GPUS=2\nATTENTION_PLACEMENT={placement}\n"),
                        Some(&manifest), spec, drafter, settings_only).unwrap_err();
                    assert!(err.contains("has not been tested")
                        && err.contains(&format!("ATTENTION_PLACEMENT={placement}"))
                        && err.contains(marker) && !err.contains("missing"), "{err}");
                }

                let err = run_check_with(k3_k6_dir.path(), &format!("{kv_cfg}RTX_GPUS=1\n"),
                    Some(&manifest), spec, drafter, settings_only).unwrap_err();
                assert!(err.contains("has not been tested") && err.contains("RTX_GPUS=1")
                    && err.contains(marker) && !err.contains("missing"), "{err}");

                let err = run_check_with(k3_bf16_dir.path(), &format!("{kv_cfg}RTX_GPUS=2\n"),
                    Some(&manifest), spec, drafter, settings_only).unwrap_err();
                assert!(err.contains("has not been tested") && err.contains("original BF16 core")
                    && err.contains(marker) && !err.contains("missing"), "{err}");
            }
        }

        // Float KV (fp8 and bf16) passes all 4 setups without even needing a manifest.
        for kv in ["fp8", "bf16"] {
            run_check(k31_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=2\nDECODE_ROWS=128\n"),
                Some(&missing_manifest), "off", true).unwrap();
            run_check(k31_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=2\nATTENTION_PLACEMENT=heads\n"),
                Some(&missing_manifest), "off", true).unwrap();
            run_check(k31_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=2\nATTENTION_PLACEMENT=layers\n"),
                Some(&missing_manifest), "off", true).unwrap();
            run_check(k3_k6_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=1\n"),
                Some(&missing_manifest), "off", true).unwrap();
            run_check(k3_bf16_dir.path(), &format!("MLA_KV_CACHE={kv}\nRTX_GPUS=2\n"),
                Some(&missing_manifest), "off", true).unwrap();
        }
    }

    fn hy4_serving_config(with_dfly: bool) -> serde_json::Value {
        let indexer_types: Vec<&str> = (0..78)
            .map(|i| if i == 0 || (i >= 1 && (i - 1) % 4 == 0) { "full" } else { "shared" })
            .collect();
        let layer_types: Vec<&str> = vec!["deepseek_sparse_attention"; 78];
        let mlp_layer_types: Vec<&str> = (0..78).map(|i| if i == 0 { "dense" } else { "sparse" }).collect();
        let mut cfg: serde_json::Value = serde_json::from_str(r#"{
            "architectures": ["HYV4VLForConditionalGeneration"],
            "model_type": "hy_v4_vl",
            "vocab_size": 120832,
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "image_token_id": 120120,
            "video_token_id": 120124,
            "eos_token_id": 120025,
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "hy_v4",
                "vocab_size": 120832,
                "hidden_size": 6144,
                "num_hidden_layers": 78,
                "intermediate_size": 18432,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-5,
                "hidden_act": "silu",
                "attention_bias": false,
                "enable_ihc": true,
                "gated_mla": true,
                "gating_type": "elementwise",
                "enable_lm_head_fp32": true,
                "learnable_sink": true,
                "tie_word_embeddings": false,
                "hc_mult": 4,
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "num_attention_heads": 64,
                "q_lora_rank": 2048,
                "kv_lora_rank": 512,
                "qk_head_dim": 256,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 2048,
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.827,
                "swiglu_limit": 10.0,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000000,
                    "rope_type": "default"
                }
            }
        }"#).unwrap();
        cfg["text_config"]["indexer_types"] = serde_json::json!(indexer_types);
        cfg["text_config"]["layer_types"] = serde_json::json!(layer_types);
        cfg["text_config"]["mlp_layer_types"] = serde_json::json!(mlp_layer_types);
        if with_dfly {
            let map = cfg.as_object_mut().unwrap();
            map.insert("dfly_enable_ihc".into(), serde_json::json!(false));
            map.insert("dfly_mtp_fusion".into(), serde_json::json!("slot0"));
            map.insert("dfly_target_index_topk".into(), serde_json::json!(2048));
            map.insert("dfly_context_local_window".into(), serde_json::Value::Null);
            map.insert("dfly_enable_hidden_correction".into(), serde_json::json!(true));
            map.insert("dfly_num_hidden_layers".into(), serde_json::json!(5));
            map.insert("dfly_mlp_type".into(), serde_json::json!("dense"));
            map.insert("dfly_mask_token_id".into(), serde_json::json!(120009));
            map.insert("dfly_target_index_layer".into(), serde_json::json!([61, 65, 69, 73, 77]));
            map.insert("dfly_target_kv_layers".into(), serde_json::json!([61, 65, 69, 73, 77]));
            map.insert("dfly_attn_causal".into(), serde_json::json!(true));
            map.insert("dfly_block_size".into(), serde_json::json!(7));
        }
        cfg
    }

    fn hy4_flash_serving_config(with_dfly: bool) -> serde_json::Value {
        let mut cfg: serde_json::Value = serde_json::from_str(r#"{
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "image_token_id": 120001,
            "video_token_id": 120002,
            "eos_token_id": 2,
            "text_config": {
                "vocab_size": 120832,
                "hidden_size": 3072,
                "num_hidden_layers": 42,
                "intermediate_size": 13824,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-5,
                "hidden_act": "silu",
                "attention_bias": false,
                "enable_ihc": true,
                "use_mla": true,
                "gated_mla": true,
                "enable_lm_head_fp32": true,
                "moe_router_enable_expert_bias": true,
                "moe_router_use_sigmoid": true,
                "compressed_indexer_key_pooling": "gated",
                "compressed_indexer_skip_fine_select": true,
                "learnable_sink": true,
                "sandwich_norm": true,
                "use_compressed_indexer": true,
                "use_dsa": true,
                "dsa_skip_attn_post_norm": false,
                "hc_mult": 4,
                "hc_eps": 1e-6,
                "hc_magnitude": 2.0,
                "q_lora_rank": 1024,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "num_attention_heads": 32,
                "swa_num_attention_heads": 64,
                "swa_qk_nope_head_dim": 192,
                "swa_qk_rope_head_dim": 64,
                "swa_v_head_dim": 256,
                "sliding_window": 512,
                "compressed_indexer_head_dim": 128,
                "compressed_indexer_num_attention_heads": 16,
                "compressed_indexer_compress_ratio": 4,
                "compressed_indexer_group_topk": 512,
                "compressed_indexer_candidate_topk": 2048,
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "moe_intermediate_size": 1536,
                "routed_expert_hidden_size": 1536,
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": true,
                "routed_scaling_factor": 3.998,
                "swiglu_limit": 10.0,
                "engram_layer_ids": [2, 12, 22, 32],
                "engram_max_ngram_size": 3,
                "engram_n_embed_per_ngram": 768,
                "engram_n_head_per_ngram": 8,
                "engram_pad_id": 0,
                "engram_seed": 10007,
                "engram_fp8_embedding": true,
                "engram_lookup_table_size": 120818,
                "engram_layer_head_vocab_sizes": {
                    "2": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                    "12": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                    "22": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]],
                    "32": [[10,10,10,10,10,10,10,10],[10,10,10,10,10,10,10,10]]
                },
                "rope_parameters": {
                    "deepseek_sparse_attention": {"rope_type": "default", "rope_theta": 10000000.0, "mrope_interleaved": true},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": true}
                }
            }
        }"#).unwrap();
        cfg["text_config"]["layer_types"] = serde_json::json!(
            (0..42).map(|i| if i % 4 == 0 { "deepseek_sparse_attention" } else { "sliding_attention" }).collect::<Vec<_>>()
        );
        cfg["text_config"]["mlp_layer_types"] = serde_json::json!(
            (0..42).map(|i| if i == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>()
        );
        if with_dfly {
            let map = cfg.as_object_mut().unwrap();
            map.insert("dfly_num_hidden_layers".into(), serde_json::json!(5));
            map.insert("dfly_target_kv_layers".into(), serde_json::json!([20, 24, 28, 32, 36]));
            map.insert("dfly_target_index_layer".into(), serde_json::json!([20, 24, 28, 32, 36]));
            map.insert("dfly_target_index_topk".into(), serde_json::json!(2048));
            map.insert("dfly_mask_token_id".into(), serde_json::json!(120009));
            map.insert("dfly_enable_hidden_correction".into(), serde_json::json!(true));
            map.insert("dfly_mtp_fusion".into(), serde_json::json!("slot0"));
            map.insert("dfly_context_local_window".into(), serde_json::Value::Null);
            map.insert("speculative_config".into(), serde_json::json!({"method": "dfly", "num_speculative_tokens": 5}));
        }
        cfg
    }

    /// Hy4's settings-only early check refuses the three untested 2x RTX integer regimes AND
    /// missing/mismatched integer programs before `--restart` stops anything, while accepting
    /// every qualified regime and never reading the manifest for BF16/FP8.
    #[test]
    fn the_early_check_refuses_hy4_integer_records_on_refused_regimes_or_missing_programs() {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        use cuteafd_loader_hy4::families::hy4::records::record_programs;
        use cuteafd_loader_hy4::families::hy4_records::RecordScope;

        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        let empty = dir.path().join("empty.json");
        std::fs::write(&empty, r#"{"programs":[]}"#).unwrap();

        let mut entries = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for &layout in MlaKvLayout::ALL.iter().filter(|l| l.int().is_some()) {
            for (gpus, context_split, draft_tp) in [(1, false, Some(1)), (2, true, Some(2))] {
                for (name, fmt) in record_programs(layout, RecordScope { gpus, context_split, draft_tp }) {
                    if !seen.insert(name.clone()) { continue; }
                    entries.push(cuteafd_loader_hy4::families::hy4_records::exported_entry(&name, fmt));
                }
            }
        }
        assert_eq!(entries.len(), 40);
        std::fs::write(&manifest, serde_json::json!({"programs": entries}).to_string()).unwrap();

        let with_dfly = hy4_serving_config(true);
        let without_dfly = hy4_serving_config(false);
        let run_check = |record: MlaKvLayout, rtx: usize, att: &str, spec: &str, tp2: Option<&str>, man: Option<&PathBuf>, ckpt: &serde_json::Value| {
            let mut request = args(dir.path(), 0, false);
            request.rtx = rtx;
            request.attention_placement = att.into();
            request.speculator = spec.into();
            request.kv.mla = record;
            request.workspace_manifest = man.cloned();
            let mut cfg = std::collections::BTreeMap::new();
            if let Some(v) = tp2 { cfg.insert("TP2_DFLASH".into(), v.into()); }
            check_hy4_record(&request, &cfg, ckpt).map_err(|e| format!("{e:#}"))
        };

        // BF16/FP8 never touch the manifest. Whole-layer ownership has no executor in any format.
        for fmt in [MlaKvLayout::Fp8, MlaKvLayout::Bf16] {
            let error = run_check(fmt, 2, "layers", "off", None, None, &with_dfly).unwrap_err();
            assert!(error.contains("ATTENTION_PLACEMENT=layers") && error.contains("executor not implemented"), "{error}");
            for (rtx, att, spec, tp2) in [
                (1, "auto", "dfly2", None),
                (2, "heads", "dfly2", Some("on")),
                (2, "context", "dfly2", Some("off")),
            ] {
                assert_eq!(run_check(fmt, rtx, att, spec, tp2, None, &with_dfly), Ok(()), "{fmt} {rtx} {att} {spec} {tp2:?}");
            }
        }

        // Target-only manifest (no drafter programs): proves SPECULATOR=off ignores drafter
        // programs while SPECULATOR=dfly2 requires them before --restart stops anything.
        let target_only_manifest = dir.path().join("target-only.json");
        let target_only: Vec<_> = entries.iter()
            .filter(|e| !e["name"].as_str().unwrap().contains("_draft_"))
            .cloned()
            .collect();
        std::fs::write(&target_only_manifest, serde_json::json!({"programs": target_only}).to_string()).unwrap();

        for bms in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let err = run_check(bms, 2, "heads", "off", None, None, &with_dfly).unwrap_err();
            assert!(err.contains("ATTENTION_PLACEMENT=heads"), "{err}");
        }
        for &fmt in MlaKvLayout::ALL.iter().filter(|l| l.int().is_some()) {
            // Supported regimes succeed with complete manifest and refuse early without programs.
            for (rtx, att, spec, tp2) in [
                (1, "auto", "off", None),
                (1, "auto", "dfly2", None),
                (2, "heads", "off", None),
                (2, "heads", "dfly2", Some("on")),
                (2, "auto", "off", None),
                (2, "context", "dfly2", Some("on")),
                (2, "auto", "dfly2", None),
            ] {
                assert_eq!(run_check(fmt, rtx, att, spec, tp2, Some(&manifest), &with_dfly), Ok(()), "{fmt} {rtx} {att} {spec}");
                let missing = run_check(fmt, rtx, att, spec, tp2, Some(&empty), &with_dfly).unwrap_err();
                assert!(missing.contains("no Hy4 programs"), "{fmt} {rtx} {att} {spec}: {missing}");
                assert!(run_check(fmt, rtx, att, spec, tp2, None, &with_dfly).unwrap_err().contains("PROGRAMS.json"));
            }
            // Drafter OFF needs only target programs (succeeds without drafter programs).
            assert_eq!(run_check(fmt, 2, "auto", "off", None, Some(&target_only_manifest), &without_dfly), Ok(()));
            // Drafter ON refuses when drafter programs are missing OR bundled DFly2 config is absent.
            assert!(run_check(fmt, 2, "auto", "dfly2", Some("on"), Some(&target_only_manifest), &with_dfly)
                .unwrap_err().contains("draft_attention"));
            assert!(run_check(fmt, 2, "auto", "dfly2", Some("on"), Some(&manifest), &without_dfly)
                .unwrap_err().contains("bundled DFly2"));
            let err = run_check(fmt, 2, "layers", "off", None, Some(&manifest), &with_dfly).unwrap_err();
            assert!(err.contains("ATTENTION_PLACEMENT=layers") && err.contains(&format!("MLA_KV_CACHE={fmt}")), "{err}");
            for placement in ["heads", "context"] {
                let err = run_check(fmt, 2, placement, "dfly2", Some("off"), Some(&manifest), &with_dfly).unwrap_err();
                assert!(err.contains("TP2_DFLASH=off") && err.contains(&format!("MLA_KV_CACHE={fmt}")), "{err}");
            }
            // Pre-stop 1-GPU context placement and excessive DECODE_ROWS fail closed.
            let err_1gpu_ctx = run_check(fmt, 1, "context", "off", None, Some(&manifest), &with_dfly).unwrap_err();
            assert!(err_1gpu_ctx.contains("requires two coordinator GPUs"), "{err_1gpu_ctx}");
            let mut wide = args(dir.path(), 0, false);
            wide.rtx = 2;
            wide.attention_placement = "context".into();
            wide.speculator = "off".into();
            wide.kv.mla = fmt;
            wide.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(128);
            wide.workspace_manifest = Some(manifest.clone());
            let err_wide = check_hy4_record(&wide, &Default::default(), &with_dfly).unwrap_err().to_string();
            assert!(err_wide.contains("128") && err_wide.contains("64"), "{err_wide}");
        }
    }

    /// #1531 through the real plan command: LFM3 with SPECULATOR=dflash2 is accepted and its drafter is opened and
    /// sized (a drafter that does not fit the target, two cards and BMS pages are refused by the drafter's own
    /// reasons); a drafter that is on is never planned without its checkpoint.
    #[test]
    fn lfm3_dflash2_reaches_the_drafter_through_the_plan_command() {
        use cuteafd_loader_lfm3::families::lfm3::{draft, programs::synthetic_drafter_manifest, testing};
        let dir = tempfile::tempdir().unwrap();
        let (target, drafter, foreign) = (dir.path().join("target"), dir.path().join("drafter"), dir.path().join("foreign"));
        testing::write_target(&target);
        let published = cuteafd_loader_plan::draft_physical::lfm3_drafter_config();
        testing::write_drafter(&drafter, &published);
        let mut other = published.clone();
        other["target_model"] = "LiquidAI/LFM3-8B".into();
        testing::write_drafter(&foreign, &other);
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, serde_json::to_vec(&synthetic_drafter_manifest(64, 4096)).unwrap()).unwrap();
        let empty_home = dir.path().join("hf");
        std::fs::create_dir_all(&empty_home).unwrap();
        let plan = |speculator: &str, rtx: usize, snapshot: Option<&std::path::Path>, change: &dyn Fn(&mut PlanArgs)| {
            let mut request = args(&target, 0, true);
            request.rtx = rtx;
            request.speculator = speculator.into();
            request.drafter_snapshot = snapshot.map(Into::into);
            request.workspace_manifest = Some(manifest.clone());
            request.hf_home = Some(empty_home.clone());
            change(&mut request);
            run_plan(request).map_err(|error| format!("{error:#}"))
        };
        let same = |_: &mut PlanArgs| {};
        // The target alone needs no drafter checkpoint.
        for rtx in [1, 2] { plan("off", rtx, None, &same).unwrap(); }
        // With the drafter on one card.
        plan("dflash2", 1, Some(&drafter), &same).unwrap();
        plan("dflash2", 1, Some(&drafter), &|request| request.draft_fp8 = Some(false)).unwrap();
        // The plan opened the drafter: one made for another target is refused, as are two cards and BMS pages.
        assert!(plan("dflash2", 1, Some(&foreign), &same).unwrap_err().contains("not for LiquidAI/LFM3-1.7B"));
        let two = plan("dflash2", 2, Some(&drafter), &same).unwrap_err();
        assert!(two.contains("split by vocabulary rows") && two.contains("SPECULATOR=off"), "{two}");
        let bms = plan("dflash2", 1, Some(&drafter), &|request| {
            request.gqa_kv_cache = Some("i4m".parse().unwrap());
            request.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(64);
        }).unwrap_err();
        assert!(bms.contains(draft::NO_BMS), "{bms}");
        // On without a checkpoint: refused with the drafter's name, never sized as the target alone.
        let absent = plan("dflash2", 1, None, &same).unwrap_err();
        assert!(absent.contains("LFM3-1.7B-DFlash2") && absent.contains(draft::REVISION), "{absent}");
        // Other speculators still do not apply.
        assert!(plan("dspark", 1, None, &same).unwrap_err().contains("does not apply to lfm3"));
        // A file list of a role that does not load the drafter needs no drafter checkpoint and names the target's
        // files only; the coordinator's is refused without one, as its layout is.
        fn files(role: &'static str) -> impl Fn(&mut PlanArgs) {
            move |request| {
                request.layout = false;
                request.files = true;
                request.role = Some(role.into());
                request.spark_ranks = Some(1);
            }
        }
        plan("dflash2", 1, None, &files("spark0")).unwrap();
        let mut spark = args(&target, 1, false);
        spark.speculator = "dflash2".into();
        spark.role = Some("spark0".into());
        spark.hf_home = Some(empty_home.clone());
        assert!(!needs_drafter(&spark).unwrap());
        assert_eq!(file_args(spark, &target).unwrap().drafter_snapshot, None);
        let coordinator = plan("dflash2", 1, None, &files("coordinator")).unwrap_err();
        assert!(coordinator.contains("LFM3-1.7B-DFlash2"), "{coordinator}");
        plan("dflash2", 1, Some(&drafter), &files("coordinator")).unwrap();
        // DRAFT_KV_CACHE is the user's: every ring format of a windowed drafter is planned, and one it has not is
        // refused with the formats it has.
        for format in ["fp8", "bf16", "i8"] {
            plan("dflash2", 1, Some(&drafter), &|request| request.requested_draft_kv = Some(format.parse().unwrap()))
                .unwrap_or_else(|error| panic!("{format}: {error}"));
        }
        let i4 = plan("dflash2", 1, Some(&drafter), &|request| request.requested_draft_kv = Some("i4".parse().unwrap()))
            .unwrap_err();
        assert!(i4.contains("DRAFT_KV_CACHE") && i4.contains("bf16, fp8, i8"), "{i4}");
    }

    /// #1581: with no speculator chosen, by flag or config, LFM3 drafts with its pinned DFlash2 checkpoint on one RTX,
    /// and plans the target alone on two and over BMS KV pages. A missing drafter fails with the way on.
    #[test]
    fn lfm3_drafts_by_default_where_its_drafter_runs() {
        use cuteafd_loader_lfm3::families::lfm3::{draft, programs::synthetic_drafter_manifest, testing};
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        testing::write_target(&target);
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, serde_json::to_vec(&synthetic_drafter_manifest(64, 4096)).unwrap()).unwrap();
        // Three HF homes: the published drafter, one made for another target (so opening it shows), and none.
        let published = cuteafd_loader_plan::draft_physical::lfm3_drafter_config();
        let mut other = published.clone();
        other["target_model"] = "LiquidAI/LFM3-8B".into();
        let home = |name: &str, drafter: Option<&serde_json::Value>| {
            let home = dir.path().join(name);
            std::fs::create_dir_all(&home).unwrap();
            if let Some(config) = drafter {
                testing::write_drafter(&cuteafd_loader_io::model_cache_dir(&home, draft::MODEL)
                    .join("snapshots").join(draft::REVISION), config);
            }
            home
        };
        let (installed, foreign, empty) = (home("installed", Some(&published)), home("foreign", Some(&other)), home("empty", None));
        let config = dir.path().join("lfm3.config");
        // A plan that names no cards has as many as the command's own parser gives it.
        use clap::Parser as _;
        let crate::cli::Commands::Plan(unnamed) = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/model"]).unwrap().command
            else { panic!("plan") };
        let unnamed_cards = unnamed.rtx;
        let request = |keys: &str, home: &std::path::Path| {
            std::fs::write(&config, keys).unwrap();
            let mut request = args(&target, 0, true);
            request.rtx = unnamed_cards;
            request.config = Some(config.clone());
            request.workspace_manifest = Some(manifest.clone());
            request.hf_home = Some(home.into());
            request
        };
        let resolved = |mut request: PlanArgs| {
            let cfg = launch_config(request.config.as_deref()).unwrap();
            resolve_config(&mut request, &cfg).unwrap();
            resolve_family_config(&mut request, "lfm3", &cfg).unwrap();
            resolve_speculator(&mut request, &target, "lfm3", &cfg).map(|()| request.speculator)
        };
        let plan = |request: PlanArgs| run_plan(request).map_err(|error| format!("{error:#}"));
        for (keys, speculator) in [("", "dflash2"), ("RTX_GPUS=1\nGQA_KV_CACHE=i8:i4\n", "dflash2"),
            ("RTX_GPUS=2\n", "off"), ("GQA_KV_CACHE=i4m\n", "off"), ("GQA_KV_CACHE=i8:i4m\n", "off"), ("RTX_GPUS=2\nGQA_KV_CACHE=i4m\n", "off")] {
            for chosen in ["", "SPECULATOR=auto\n"] {
                assert_eq!(resolved(request(&format!("{keys}{chosen}"), &empty)).unwrap(), speculator, "{keys}{chosen}");
            }
            for off in ["SPECULATOR=off\n", "SPECULATOR=dflash2\n"] {
                assert_eq!(resolved(request(&format!("{keys}{off}"), &empty)).unwrap(), off.trim()["SPECULATOR=".len()..], "{keys}{off}");
            }
            let mut disabled = request(keys, &empty);
            disabled.no_speculator = true;
            assert_eq!(resolved(disabled).unwrap(), "off");
            for chosen in ["", "SPECULATOR=auto\n", "SPECULATOR=off\n"] {
                let mut included = request(&format!("{keys}{chosen}"), &empty);
                included.include_speculator = true;
                assert_eq!(resolved(included).unwrap(), "dflash2", "--include-speculator: {keys}{chosen}");
            }
        }
        // The plan takes the pinned drafter from the HF home, opens it, and says how to go on without it.
        plan(request("", &installed)).unwrap();
        // The same for every number of requests that is served; a draft pass takes at most 32 of them.
        for requests in [1, 16, 32, 33, 64] {
            let keys = format!("CONCURRENCY={requests}\n");
            plan(request(&keys, &installed)).unwrap_or_else(|error| panic!("{keys}{error}"));
            assert!(plan(request(&keys, &foreign)).unwrap_err().contains("not for LiquidAI/LFM3-1.7B"), "{keys}");
        }
        let missing = plan(request("", &empty)).unwrap_err();
        assert!(missing.contains(&format!("run `nest hf download {} --revision {}` or set SPECULATOR=off", draft::MODEL, draft::REVISION)), "{missing}");
        // Where it does not run, nothing of it is looked for; asked for by name, it is refused as before.
        plan(request("SPECULATOR=off\n", &empty)).unwrap();
        plan(request("RTX_GPUS=2\n", &empty)).unwrap();
        assert!(plan(request("RTX_GPUS=2\nSPECULATOR=dflash2\n", &installed)).unwrap_err().contains("split by vocabulary rows"));
        assert!(plan(request("GQA_KV_CACHE=i4m\nSPECULATOR=dflash2\n", &installed)).unwrap_err().contains(draft::NO_BMS));
        for (keys, reason) in [("RTX_GPUS=2\n", "split by vocabulary rows"), ("GQA_KV_CACHE=i4m\n", draft::NO_BMS)] {
            for chosen in ["", "SPECULATOR=off\n"] {
                let mut included = request(&format!("{keys}{chosen}"), &installed);
                included.include_speculator = true;
                let refused = plan(included).unwrap_err();
                assert!(refused.contains(reason), "--include-speculator: {keys}{chosen}{refused}");
            }
        }
        let mut named = request("RTX_GPUS=2\n", &empty);
        named.drafter_snapshot = Some(cuteafd_loader_io::model_cache_dir(&installed, draft::MODEL).join("snapshots").join(draft::REVISION));
        assert!(plan(named).unwrap_err().contains("split by vocabulary rows"));
        // The launcher gives the same reasons.
        let launcher = include_str!("../../../../../scripts/launch/run-family.sh");
        for (ranks, bms) in [(2, false), (1, true)] {
            let line = format!("echo \"note: LFM3 serves without a drafter: {}\" >&2", draft::auto_without(ranks, bms).unwrap());
            assert_eq!(launcher.matches(&line).count(), 1, "{line}");
        }
        assert_eq!(draft::auto_without(1, false), None);
    }

    /// #1583: every prefix mark of LFM3 in the plan has room for the drafter's rings in the format of DRAFT_KV_CACHE:
    /// with a host tier by default, without one if asked, and never without a drafter.
    #[test]
    fn lfm3_plan_counts_the_drafters_rings_in_each_mark() {
        use cuteafd_core::prefix::PrefixDraft;
        use cuteafd_loader_lfm3::families::lfm3::{programs::synthetic_drafter_manifest, testing};
        let dir = tempfile::tempdir().unwrap();
        let (target, drafter, manifest) = (dir.path().join("target"), dir.path().join("drafter"), dir.path().join("PROGRAMS.json"));
        testing::write_target(&target);
        testing::write_drafter(&drafter, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        std::fs::write(&manifest, serde_json::to_vec(&synthetic_drafter_manifest(128, 4096)).unwrap()).unwrap();
        // Marks, their bytes on the card, and the pool.
        let marks = |prefix_draft: &str, host: Option<u64>, kv: &str, rows: u32, drafts: bool| {
            let mut request = args(&target, 0, true);
            (request.rtx, request.concurrency) = (1, 16);
            request.host_cache_bytes = host.map_or(crate::shared::prefix::HostBudget::Auto, crate::shared::prefix::HostBudget::Bytes);
            request.speculator = if drafts { "dflash2" } else { "off" }.into();
            request.drafter_snapshot = drafts.then(|| drafter.clone());
            request.workspace_manifest = Some(manifest.clone());
            request.requested_draft_kv = Some(kv.parse().unwrap());
            request.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(rows);
            let key = [("PREFIX_DRAFT".to_owned(), prefix_draft.to_owned())].into_iter().collect();
            resolve_config(&mut request, &key).unwrap();
            resolve_family_config(&mut request, "lfm3", &key).unwrap();
            assert_eq!(request.prefix_draft, prefix_draft.parse::<PrefixDraft>().unwrap());
            let report = cuteafd_loader::plan::open(&target).unwrap().plan(&options(&request).unwrap()).unwrap();
            let layout = report.memory_layout.unwrap_or_else(|| panic!("{:?}", report.hints));
            let count: u64 = layout.notes.iter().find_map(|note| note.split(" state slots and ").nth(1)?.split(' ').next()?.parse().ok()).unwrap();
            let bytes: u64 = layout.devices[0].items.iter().filter(|item| item.group == "device prefix marks").map(|item| item.bytes).sum();
            assert!(count > 0 && bytes % count == 0, "{count} marks in {bytes} bytes");
            (count, bytes / count, layout.pool_tokens)
        };
        let (on_card, tiered) = (Some(0), Some(64u64 << 30));
        let target_mark = marks("off", on_card, "fp8", 64, true).1;
        for rows in [64, 128] {
            for (kv, rings) in [("fp8", 10_813_440), ("bf16", 20_971_520), ("i8", 11_141_120)] {
                assert_eq!(marks("on", on_card, kv, rows, true).1, target_mark + rings, "{kv}");
                for tier in [tiered, None] {
                    let (off, auto) = (marks("off", tier, kv, rows, true), marks("auto", tier, kv, rows, true));
                    assert_eq!((off.1, auto.1), (target_mark, target_mark + rings), "{kv}");
                    assert_eq!(auto, marks("on", tier, kv, rows, true));
                    assert!(auto.0 == off.0 && auto.2 < off.2, "{auto:?} against {off:?}");
                }
                assert_eq!(marks("auto", on_card, kv, rows, true), marks("off", on_card, kv, rows, true));
            }
        }
        for tier in [on_card, tiered] {
            assert_eq!(marks("on", tier, "fp8", 64, false), marks("off", tier, "fp8", 64, false), "no drafter, no rings");
        }
        // `#1521` x `#1583`: under `KV_TIER=host-ddr5` with positive `HOST_CACHE_BYTES`, `cuteafd plan`
        // (`LayoutOptions::keeps_draft("lfm3")`) and `serve-lfm3` (`PrefixArgs::keeps_draft_for("lfm3")`)
        // agree that `PREFIX_DRAFT=auto` keeps LFM3's drafter rings inside the vaulted mark.
        let mut kv_req = args(&target, 0, true);
        (kv_req.rtx, kv_req.concurrency) = (1, 16);
        kv_req.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(64u64 << 30);
        kv_req.kv_tier = crate::shared::prefix::KvTierModeArg::HostDdr5;
        kv_req.speculator = "dflash2".into();
        kv_req.drafter_snapshot = Some(drafter.clone());
        kv_req.workspace_manifest = Some(manifest.clone());
        kv_req.requested_draft_kv = Some("fp8".parse().unwrap());
        kv_req.prefix_draft = PrefixDraft::Auto;
        let kv_opts = options(&kv_req).unwrap();
        assert!(kv_opts.layout.as_ref().unwrap().keeps_draft("lfm3"));
        assert!(!kv_opts.layout.as_ref().unwrap().keeps_draft("qwen4_moe"));
        let kv_report = cuteafd_loader::plan::open(&target).unwrap().plan(&kv_opts).unwrap();
        let kv_layout = kv_report.memory_layout.unwrap_or_else(|| panic!("{:?}", kv_report.hints));
        let kv_count: u64 = kv_layout.notes.iter().find_map(|note| note.split(" state slots and ").nth(1)?.split(' ').next()?.parse().ok()).unwrap();
        let kv_bytes: u64 = kv_layout.devices[0].items.iter().filter(|item| item.group == "device prefix marks").map(|item| item.bytes).sum();
        assert_eq!(kv_bytes / kv_count, target_mark + 10_813_440);
    }

    /// #1542: LFM3 supports DECODE_ROWS=128 on one RTX with DFlash2 (default stays 64), chunks draft batches at
    /// CONCURRENCY=64, and refuses unsupported combinations (>128, SPECULATOR=off, 2 RTX, BMS, low demand) with
    /// the same reasons across plan and serve-lfm3.
    #[test]
    fn lfm3_decode_rows_128_agrees_across_speculator_concurrency_and_refusals() {
        use cuteafd_loader_lfm3::families::lfm3::{draft, programs::synthetic_drafter_manifest, testing};
        use cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting;
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        testing::write_target(&target);
        let manifest_128 = dir.path().join("PROGRAMS-128.json");
        std::fs::write(&manifest_128, serde_json::to_vec(&synthetic_drafter_manifest(128, 4096)).unwrap()).unwrap();
        let manifest_64 = dir.path().join("PROGRAMS-64.json");
        std::fs::write(&manifest_64, serde_json::to_vec(&synthetic_drafter_manifest(64, 4096)).unwrap()).unwrap();
        let home = dir.path().join("hf");
        testing::write_drafter(
            &cuteafd_loader_io::model_cache_dir(&home, draft::MODEL)
                .join("snapshots")
                .join(draft::REVISION),
            &cuteafd_loader_plan::draft_physical::lfm3_drafter_config(),
        );
        let run = |manifest: &std::path::Path, change: &dyn Fn(&mut PlanArgs)| {
            let mut request = args(&target, 0, true);
            request.rtx = 1;
            request.speculator = "auto".into();
            request.workspace_manifest = Some(manifest.into());
            request.hf_home = Some(home.clone());
            change(&mut request);
            run_plan(request).map_err(|error| format!("{error:#}"))
        };
        // Default remains 64; explicit 128 succeeds with DFlash2 at concurrency 8, 16 and 64 (and DRAFT_LENGTH=7 at 16).
        run(&manifest_128, &|_| {}).unwrap();
        for concurrency in [8u64, 16, 64] {
            for speculator in ["auto", "dflash2"] {
                run(&manifest_128, &|request| {
                    request.speculator = speculator.into();
                    request.concurrency = concurrency;
                    request.decode_rows = DecodeRowsSetting::explicit(128);
                })
                .unwrap_or_else(|error| panic!("C={concurrency} spec={speculator}: {error}"));
            }
        }
        run(&manifest_128, &|request| {
            request.concurrency = 16;
            request.draft_length = Some(7);
            request.decode_rows = DecodeRowsSetting::explicit(128);
        })
        .unwrap();
        // A wide head alone cannot cover DFlash2. Both replay programs must cover the selected budget.
        for name in ["lfm3_tp1_conv_spec", "lfm3_tp1_conv_commit"] {
            let mut short = synthetic_drafter_manifest(128, 4096);
            let entry = short["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
            entry["capacity_rows"] = serde_json::json!(64);
            let path = dir.path().join(format!("{name}.json"));
            std::fs::write(&path, serde_json::to_vec(&short).unwrap()).unwrap();
            for probe in [false, true] {
                let check = |manifest, rows, concurrency| run(manifest, &|request| {
                    request.resolve_settings_only = probe;
                    request.layout = !probe;
                    request.concurrency = concurrency;
                    request.decode_rows = DecodeRowsSetting::explicit(rows);
                });
                check(&manifest_128, 128, 8).unwrap();
                check(&path, 64, 8).unwrap();
                let short = check(&path, 128, 8).unwrap_err();
                assert!(short.contains(name), "probe={probe}: {short}");
                let low = check(&manifest_128, 128, 4).unwrap_err();
                assert!(low.contains("exceeds boot verify demand 64"), "probe={probe}: {low}");
            }
        }
        // Narrow manifest fails closed when 128 rows are requested.
        let narrow = run(&manifest_64, &|request| {
            request.concurrency = 16;
            request.decode_rows = DecodeRowsSetting::explicit(128);
        })
        .unwrap_err();
        assert!(narrow.contains("decode rows exceed the private program manifest"), "{narrow}");
        // >128 fails closed with capacity 128.
        let over = run(&manifest_128, &|request| {
            request.concurrency = 64;
            request.decode_rows = DecodeRowsSetting::explicit(129);
        })
        .unwrap_err();
        assert!(over.contains("128") && over.contains("at most 128 rows"), "{over}");
        // Insufficient boot demand (C=4 with native block 15, C=16 with DRAFT_LENGTH=3, or SPECULATOR=off even at C=64).
        let low_c = run(&manifest_128, &|request| {
            request.concurrency = 4;
            request.decode_rows = DecodeRowsSetting::explicit(128);
        })
        .unwrap_err();
        assert!(low_c.contains("exceeds boot verify demand 64"), "{low_c}");
        let low_draft = run(&manifest_128, &|request| {
            request.concurrency = 16;
            request.draft_length = Some(3);
            request.decode_rows = DecodeRowsSetting::explicit(128);
        })
        .unwrap_err();
        assert!(low_draft.contains("exceeds boot verify demand 64"), "{low_draft}");
        for layout in [false, true] {
            let off = run(&manifest_128, &|request| {
                request.layout = layout;
                request.speculator = "off".into();
                request.concurrency = 64;
                request.decode_rows = DecodeRowsSetting::explicit(128);
            })
            .unwrap_err();
            assert!(
                off.contains("exceeds boot verify demand 64")
                    && off.contains("enable drafting or lower DECODE_ROWS")
                    && !off.contains("raise CONCURRENCY"),
                "layout={layout}: {off}"
            );
        }
        // Two RTX cards: auto/off refuses 128 with multi-GPU 64 cap; explicit dflash2 / --include-speculator refuses with ONE_CARD.
        for speculator in ["auto", "off"] {
            let two_auto = run(&manifest_128, &|request| {
                request.rtx = 2;
                request.speculator = speculator.into();
                request.concurrency = 64;
                request.decode_rows = DecodeRowsSetting::explicit(128);
            })
            .unwrap_err();
            assert!(two_auto.contains("two RTX serves without a drafter"), "spec={speculator}: {two_auto}");
        }
        for include in [false, true] {
            let two_draft = run(&manifest_128, &|request| {
                request.rtx = 2;
                request.speculator = if include { "auto".into() } else { "dflash2".into() };
                request.include_speculator = include;
                request.concurrency = 16;
                request.decode_rows = DecodeRowsSetting::explicit(128);
            })
            .unwrap_err();
            assert!(two_draft.contains("split by vocabulary rows"), "include={include}: {two_draft}");
        }
        // BMS KV pages: auto/off refuses 128 with BMS cap; dflash2 / --include-speculator refuses with NO_BMS.
        for bms in ["i4m", "i8:i4m"] {
            let bms_auto = run(&manifest_128, &|request| {
                request.gqa_kv_cache = Some(bms.parse().unwrap());
                request.concurrency = 64;
                request.decode_rows = DecodeRowsSetting::explicit(128);
            })
            .unwrap_err();
            assert!(bms_auto.contains("BMS KV pages need DECODE_ROWS of at most 64 (got 128)"), "{bms}: {bms_auto}");
            for include in [false, true] {
                let bms_draft = run(&manifest_128, &|request| {
                    request.gqa_kv_cache = Some(bms.parse().unwrap());
                    request.speculator = if include { "auto".into() } else { "dflash2".into() };
                    request.include_speculator = include;
                    request.concurrency = 16;
                    request.decode_rows = DecodeRowsSetting::explicit(128);
                })
                .unwrap_err();
                assert!(bms_draft.contains(draft::NO_BMS), "{bms} include={include}: {bms_draft}");
            }
        }
    }

    /// What the plan command hands the LFM3 layout for the drafter's rings: nothing unless `DRAFT_KV_CACHE` or
    /// `--draft-kv-cache` names a format, so the default stays FP8 at the one place that reads it.
    #[test]
    fn lfm3_draft_kv_cache_reaches_the_layout_only_when_named() {
        use cuteafd_core::WindowedPlaneKvLayout as Ring;
        assert_eq!(resolved_kv("lfm3", &[]).unwrap().windowed_draft, None);
        for (value, ring) in [("fp8", Ring::Fp8), ("bf16", Ring::Bf16), ("i8", Ring::I8)] {
            assert_eq!(resolved_kv("lfm3", &[("DRAFT_KV_CACHE", value)]).unwrap().windowed_draft, Some(ring));
            let mut request = args(std::path::Path::new("/model"), 0, false);
            request.requested_draft_kv = Some(value.parse().unwrap());
            resolve_family_config(&mut request, "lfm3", &Default::default()).unwrap();
            assert_eq!(options(&request).unwrap().layout.unwrap().windowed_draft_kv, Some(ring));
        }
        let mut unnamed = args(std::path::Path::new("/model"), 0, false);
        resolve_family_config(&mut unnamed, "lfm3", &Default::default()).unwrap();
        assert_eq!(options(&unnamed).unwrap().layout.unwrap().windowed_draft_kv, None);
        assert!(format!("{:#}", resolved_kv("lfm3", &[("DRAFT_KV_CACHE", "i4m")]).unwrap_err()).contains("bf16, fp8, i8"));
    }

    /// run-family.sh's early record check: the settings-only plan, --speculator off, the
    /// record in --config.
    fn settings_only_kv_check(dir: &std::path::Path, config: serde_json::Value, launch: &str, refused: bool) {
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        let path = dir.join("kv-check.config");
        std::fs::write(&path, launch).unwrap();
        let mut request = args(dir, 0, false);
        request.config = Some(path);
        request.layout = false;
        request.resolve_settings_only = true;
        request.speculator = "off".into();
        let result = run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"));
        if refused {
            let error = result.unwrap_err();
            assert!(error.contains("needs the K2 kernels"), "{launch:?}: {error}");
        } else {
            result.unwrap_or_else(|error| panic!("{launch:?}: {error}"));
        }
    }

    #[test]
    fn settings_only_plan_refuses_unserved_kimi_and_hy4_records_for_the_launcher_check() {
        // run-family.sh checks a non-default integer Hy4 / Hy4-flash record with the same
        // call before --restart stops anything; served BF16/FP8 records pass (Kimi integer
        // records now serve on qualified setups and are tested in check_kimi_record_*).
        let dir = tempfile::tempdir().unwrap();
        let hy4 = |model_type: &str| serde_json::json!({"model_type": model_type, "num_hidden_layers": 2,
            "mlp_layer_types": ["dense", "sparse"]});
        let hy4_lane = cuteafd_core::HY4_K2_MLA_KV_SERVING;
        for (config, launch, refused) in [
            (cuteafd_loader_placement::plan::testing::kimi_k3_config(), "MLA_KV_CACHE=bf16\nDRAFT_KV_CACHE=fp8\n", false),
            (hy4("hy_v4_vl"), "MLA_KV_CACHE=bf16\n", false),
            (hy4("hy_v4_flash"), "MLA_KV_CACHE=bf16\nSWA_KV_CACHE=bf16\n", false),
            (hy4("hy_v4_flash"), "MLA_KV_CACHE=bf16\nSWA_KV_CACHE=bf16\nRTX_GPUS=2\nATTENTION_PLACEMENT=heads\n", false),
        ] {
            settings_only_kv_check(dir.path(), config, launch, refused);
        }
        if !hy4_lane {
            settings_only_kv_check(dir.path(), hy4("hy_v4_vl"), "MLA_KV_CACHE=i4\n", true);
        }
    }

    #[test]
    fn v41_plan_checks_dual_rtx_expert_layers_before_admission() {
        use cuteafd_loader_placement::placement::OnboardSetting;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), include_str!(
            "../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
        let mut request = args(dir.path(), 6, false);
        request.speculator = "off".into();
        request.rtx_expert_layers = Some(OnboardSetting::Layers(0));
        let message = "dual RTX expert layers must be 1..=40";
        assert_eq!(run_plan(request.clone()).unwrap_err().to_string(), message);
        (request.layout, request.resolve_settings_only) = (false, true);
        assert_eq!(run_plan(request.clone()).unwrap_err().to_string(), message);
        request.rtx = 1;
        run_plan(request.clone()).unwrap();
        request.rtx = 2;
        request.rtx_expert_layers = Some(OnboardSetting::Layers(41));
        assert_eq!(run_plan(request.clone()).unwrap_err().to_string(), message);
        for setting in [OnboardSetting::Layers(1), OnboardSetting::Layers(40), OnboardSetting::Auto, OnboardSetting::All] {
            request.rtx_expert_layers = Some(setting);
            run_plan(request.clone()).unwrap();
        }
    }

    #[test]
    fn settings_only_accepts_v41_fitq2_target_with_its_drafter_by_default() {
        use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::fitq2, plan::testing};
        let dir = tempfile::tempdir().unwrap();
        let mut config = testing::v41_exl3_config(testing::V41_EXL3_MIN);
        config["quantization_config"] = serde_json::json!({
            "quant_method": "fitq", "version": "2.0",
            "tile_order": "input_major", "manifest": "fitq_manifest.json",
        });
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let mut request = args(dir.path(), 0, false);
        (request.layout, request.resolve_settings_only) = (false, true);
        for spec in [None, Some("auto"), Some("off"), Some("dspark")] {
            let mut candidate = request.clone();
            let cfg = spec.map(|value| std::collections::BTreeMap::from([("SPECULATOR".into(), value.into())]))
                .unwrap_or_default();
            resolve_speculator(&mut candidate, dir.path(), "deepseek_v41", &cfg).unwrap();
            assert_eq!(candidate.speculator, if spec == Some("off") { "off" } else { "dspark" }, "{spec:?}");
        }
        // The launcher's check before a restart opens the drafter too, unless nothing drafts.
        let home = tempfile::tempdir().unwrap();
        request.hf_home = Some(home.path().into());
        let missing = run_plan(request.clone()).map_err(|error| format!("{error:#}")).unwrap_err();
        assert!(missing.contains("is unavailable") && missing.contains("nest hf download"), "{missing}");
        testing::write_v41_snapshot(&v41_drafter_hub(home.path()));
        for speculator in ["auto", "dspark", "off"] {
            request.speculator = speculator.into();
            run_plan(request.clone()).unwrap();
        }
        request.rtx_expert_layers = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        request.rtx = 1;
        run_plan(request.clone()).unwrap();
        request.rtx = 2;
        assert_eq!(run_plan(request).unwrap_err().to_string(), fitq2::TP2_REQUIRES_LOCAL);
    }

    fn v41_drafter_hub(home: &std::path::Path) -> PathBuf {
        use cuteafd_core::launch_settings::{V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION};
        let snapshot = home.join(format!("hub/models--{}/snapshots/{V41_FITQ_DSPARK_REVISION}", V41_FITQ_DSPARK.replace('/', "--")));
        std::fs::create_dir_all(&snapshot).unwrap();
        snapshot
    }

    /// The launcher's check before a restart refuses a drafter that is there but cannot draft for the target.
    #[test]
    fn settings_only_refuses_a_present_but_unusable_v41_drafter() {
        use cuteafd_loader_placement::plan::testing;
        let target = tempfile::tempdir().unwrap();
        let mut config = testing::v41_exl3_config(testing::V41_EXL3_MIN);
        config["quantization_config"] = serde_json::json!({"quant_method": "fitq", "version": "2.0",
            "tile_order": "input_major", "manifest": "fitq_manifest.json"});
        std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
        let read = |path: PathBuf| serde_json::from_slice::<serde_json::Value>(&std::fs::read(path).unwrap()).unwrap();
        // A fixture's files may be links to a template: replace them, never write into them.
        let replace = |path: PathBuf, value: &serde_json::Value| {
            std::fs::remove_file(&path).unwrap();
            std::fs::write(path, value.to_string()).unwrap();
        };
        for (what, reason) in [("whole", ""), ("two stages", "inventory count mismatch"), ("geometry", "hidden_size"),
            ("quantized", "is quantized"), ("a shard", "lacks ")] {
            let drafter = tempfile::tempdir().unwrap();
            testing::write_v41_snapshot(drafter.path());
            let (index, config_path) = (drafter.path().join("model.safetensors.index.json"), drafter.path().join("config.json"));
            match what {
                "two stages" => {
                    let mut value = read(index.clone());
                    value["weight_map"].as_object_mut().unwrap().retain(|name, _| !name.starts_with("mtp.2."));
                    replace(index, &value);
                }
                "geometry" => {
                    let mut value = read(config_path.clone());
                    let text = if value["text_config"].is_object() { &mut value["text_config"] } else { &mut value };
                    assert!(text["hidden_size"].is_u64());
                    text["hidden_size"] = 4096.into();
                    replace(config_path, &value);
                }
                "quantized" => replace(config_path, &config),
                "a shard" => {
                    let shard = read(index)["weight_map"]["mtp.1.attn_norm.weight"].as_str().unwrap().to_owned();
                    std::fs::remove_file(drafter.path().join(shard)).unwrap();
                }
                _ => {}
            }
            let mut request = args(target.path(), 0, false);
            (request.layout, request.resolve_settings_only, request.speculator) = (false, true, "dspark".into());
            request.drafter_snapshot = Some(drafter.path().into());
            let result = run_plan(request).map_err(|error| format!("{error:#}"));
            if reason.is_empty() { result.unwrap(); } else {
                let error = result.unwrap_err();
                assert!(error.contains(reason), "{what}: {error}");
            }
        }
    }

    /// `plan` refuses a drafter for a checkpoint with its own dSpark whichever way it plans, as the server does.
    #[test]
    fn every_way_to_plan_refuses_a_drafter_for_an_official_v41_checkpoint() {
        let target = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(target.path());
        let launch = target.path().join("launch.config");
        std::fs::write(&launch, "SPECULATOR_MODEL_ID=someone/drafter\n").unwrap();
        let ways: [(&str, fn(&mut PlanArgs)); 4] = [("layout", |_| ()), ("no layout", |plan| plan.layout = false),
            ("files", |plan| (plan.layout, plan.files) = (false, true)),
            ("settings", |plan| (plan.layout, plan.resolve_settings_only) = (false, true))];
        for (way, select) in ways {
            for named in ["path", "config"] {
                let mut request = args(target.path(), 2, false);
                request.speculator = "dspark".into();
                if named == "path" { request.drafter_snapshot = Some("/drafter".into()); } else { request.config = Some(launch.clone()); }
                select(&mut request);
                let error = run_plan(request).map_err(|error| format!("{error:#}")).expect_err(&format!("{way}, {named}: accepted"));
                assert!(error.contains("drafts with its own dSpark"), "{way}, {named}: {error}");
            }
        }
    }

    /// A FITQ 2.0 target takes its drafter from one snapshot: the launcher's, the configured one, or the pinned official
    /// one. A checkpoint that runs its own dSpark takes none.
    #[test]
    fn v41_fitq2_resolves_one_drafter_and_official_checkpoints_refuse_one() {
        use cuteafd_core::launch_settings::{V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION};
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter;
        let home = tempfile::tempdir().unwrap();
        let official = serde_json::json!({"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"});
        let mut fitq = official.clone();
        fitq["quantization_config"] = serde_json::json!({"quant_method": "fitq", "version": "2.0",
            "tile_order": "input_major", "manifest": "fitq_manifest.json"});
        let resolve = |speculator: &str, config: &serde_json::Value, keys: &[(&str, &str)], launcher: Option<&str>| {
            let mut request = args(home.path(), 2, false);
            (request.speculator, request.hf_home) = (speculator.into(), Some(home.path().into()));
            request.drafter_snapshot = launcher.map(PathBuf::from);
            let cfg = keys.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect();
            resolve_v41_drafter(&mut request, std::path::Path::new("target"), config, &cfg)
                .map(|()| request.drafter_snapshot).map_err(|error| format!("{error:#}"))
        };
        let (model, revision) = (("SPECULATOR_MODEL_ID", "someone/drafter"), ("SPECULATOR_MODEL_REVISION", "abc"));

        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        assert_eq!(draft_ownership("deepseek_v41", "dspark", &official), DraftOwnership::BundledDspark);
        assert_eq!(draft_ownership("deepseek_v41", "dspark", &fitq), DraftOwnership::None, "the package's own copy is not read");
        assert_eq!(resolve("dspark", &official, &[], None).unwrap(), None);
        for (keys, launcher) in [(&[model][..], None), (&[revision][..], None), (&[][..], Some("/drafter"))] {
            for (speculator, config, reason) in [("dspark", &official, "drafts with its own dSpark"),
                ("off", &official, "does not draft with SPECULATOR=off"), ("off", &fitq, "does not draft with SPECULATOR=off")] {
                let error = resolve(speculator, config, keys, launcher).unwrap_err();
                assert!(error.contains(&format!("target {reason}; unset SPECULATOR_MODEL_ID")), "{error}");
            }
        }

        let error = resolve("dspark", &fitq, &[], None).unwrap_err();
        let missing = format!("drafter {V41_FITQ_DSPARK}@{V41_FITQ_DSPARK_REVISION} is unavailable");
        for part in [&missing, "nest hf download", "SPECULATOR=off"].into_iter().chain(drafter::SHARDS) {
            assert!(error.contains(part), "no {part} in {error}");
        }
        assert_eq!(resolve("off", &fitq, &[], None).unwrap(), None);
        let hub = |model: &str, revision: &str| {
            let snapshot = home.path().join(format!("hub/models--{}/snapshots/{revision}", model.replace('/', "--")));
            std::fs::create_dir_all(&snapshot).unwrap();
            snapshot
        };
        let (pinned, other) = (hub(V41_FITQ_DSPARK, V41_FITQ_DSPARK_REVISION), hub(model.1, revision.1));
        assert_eq!(resolve("dspark", &fitq, &[], None).unwrap(), Some(pinned));
        assert_eq!(resolve("dspark", &fitq, &[model, revision], None).unwrap(), Some(other));
        assert_eq!(resolve("dspark", &fitq, &[model, revision], Some("/launcher")).unwrap(), Some("/launcher".into()));

        // Without --hf-home the drafter beside the target counts, as for the server, not the one of the default home.
        let ours = tempfile::tempdir().unwrap();
        let target = ours.path().join("hub/models--someone--fitq/snapshots/rev");
        std::fs::create_dir_all(&target).unwrap();
        let expected = v41_drafter_hub(ours.path());
        let mut request = args(&target, 2, false);
        (request.speculator, request.hf_home) = ("dspark".into(), None);
        resolve_v41_drafter(&mut request, &target, &fitq, &Default::default()).unwrap();
        assert_eq!(request.drafter_snapshot, Some(expected));
    }

    /// Settings-only plans check checkpoint eligibility. The layout checks installed programs.
    #[test]
    fn settings_only_plan_refuses_int8_prefill_the_checkpoint_cannot_run() {
        use cuteafd_loader_placement::plan::testing;
        let quantized = |mut config: serde_json::Value, quant: serde_json::Value| { config["quantization_config"] = quant; config };
        for (config, runs) in [
            (testing::v41_exl3_config(testing::V41_EXL3_MIN), true),
            (quantized(testing::glm5_flash_config(2), serde_json::json!({"quant_method": "exl3"})), false),
            (testing::glm5_flash_config(2), false),
            (quantized(testing::glm5_flash_config(2), serde_json::json!({"quant_method": "exl3", "codebook": "mul1"})), true),
            (testing::qwen4_moe_mc_config("mul1", 4), true),
            (testing::qwen4_moe_mc_config("mul1", 2), true),
            (testing::qwen4_config(2), false), (testing::kimi_k3_config(), false),
        ] {
            for (value, refused) in [("auto", false), ("exact", false), ("int8", !runs), ("rtx:int8", !runs)] {
                let dir = tempfile::tempdir().unwrap();
                std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
                let launch = dir.path().join("launch.config");
                std::fs::write(&launch, format!("EXL3_PREFILL={value}\n")).unwrap();
                let mut request = args(dir.path(), 0, false);
                (request.config, request.layout, request.resolve_settings_only) = (Some(launch), false, true);
                request.speculator = "off".into();
                let result = run_plan(request).map_err(|error| format!("{error:#}"));
                assert_eq!(result.is_err(), refused, "{value}: {result:?} {config}");
                if let Err(error) = result { assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{error}"); }
            }
        }
    }

    /// A plan without a layout, a Spark range and the file lists never reach the layout's
    /// check (#898). Each refuses int8 as the settings-only plan does.
    #[test]
    fn every_way_to_plan_refuses_int8_prefill_the_checkpoint_cannot_run() {
        let fp8 = tempfile::tempdir().unwrap();
        write_snapshot(fp8.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let ways: [(&str, fn(&mut PlanArgs)); 6] = [("layout", |_| ()), ("no layout", |plan| plan.layout = false),
            ("deployment", |plan| plan.deployment = true), ("Spark range", |plan| plan.spark_range = true),
            ("files", |plan| (plan.layout, plan.files) = (false, true)),
            ("role", |plan| (plan.layout, plan.role) = (false, Some("coordinator".into())))];
        for (way, select) in ways {
            for value in ["auto", "exact", "int8"] {
                let mut request = args(fp8.path(), 4, false);
                request.speculator = "off".into();
                request.fitq_prefill = value.parse().unwrap();
                select(&mut request);
                let result = run_plan(request).map_err(|error| format!("{error:#}"));
                let refused = result.as_ref().is_err_and(|error| error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"));
                assert_eq!(refused, value == "int8", "FP8, {way}, {value}: {result:?}");
                assert!(result.is_ok() != refused, "FP8, {way}, {value}: {result:?}");
            }
        }
    }

    #[test]
    fn a_hy4_flash_plan_names_its_records_unless_they_are_default_i8() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I4RopeI8, I8, I8RopeI8};
        use cuteafd_loader_hy4::families::hy4_flash::records::KvFormats;
        for (dsa, swa, exp_mla, exp_swa) in [
            (I8, I8, None, None),
            (Fp8, Fp8, Some("fp8"), Some("fp8")),
            (Bf16, Bf16, Some("bf16"), Some("bf16")),
            (I8RopeI8, I8RopeI8, Some("i8:i8"), None),
            (I4, I8, Some("i4"), None),
            (I4RopeI8, I8RopeI8, Some("i4:i8"), None),
        ] {
            let mut request = args(std::path::Path::new("/model"), 0, false);
            request.kv.hy4_flash = KvFormats { dsa, swa };
            let mut resolved = resolve_settings(&mut request, "hy4_flash", &Default::default()).unwrap();
            assert_eq!(resolved.remove("mla_kv_cache").map(|s| s.value), exp_mla.map(Into::into), "{dsa}/{swa}");
            assert_eq!(resolved.remove("swa_kv_cache").map(|s| s.value), exp_swa.map(Into::into), "{dsa}/{swa}");
            let layout = options(&request).unwrap().layout.unwrap();
            assert_eq!(layout.hy4_flash_kv, KvFormats { dsa, swa });
        }
    }

    #[test]
    fn the_early_check_refuses_hy4_flash_integer_record_without_its_programs() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4, I4RopeI8, I8, I8RopeI8};
        use cuteafd_loader_hy4::{families::hy4_flash::records::record_programs, families::hy4_flash::records::KvFormats};
        use cuteafd_loader_hy4::families::hy4_records::RecordScope;

        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        let with_dfly = hy4_flash_serving_config(true);
        let without_dfly = hy4_flash_serving_config(false);
        let check = |formats: KvFormats, gpus: usize, attention: &str, spec: &str, tp2: Option<&str>,
                     decode_rows: Option<u32>, m: Option<&std::path::Path>, ckpt: &serde_json::Value| {
            let mut request = args(dir.path(), 0, false);
            request.rtx = gpus;
            request.attention_placement = attention.into();
            request.speculator = spec.into();
            request.kv.hy4_flash = formats;
            request.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting(decode_rows);
            request.workspace_manifest = m.map(std::path::Path::to_path_buf);
            let mut cfg = std::collections::BTreeMap::new();
            if let Some(v) = tp2 { cfg.insert("TP2_DFLASH".into(), v.into()); }
            check_hy4_flash_record(&request, &cfg, ckpt).map_err(|e| format!("{e:#}"))
        };
        // Matched non-integer records never read the manifest and allow 2-GPU heads and 2-GPU TP2_DFLASH=off.
        for formats in [
            KvFormats { dsa: Fp8, swa: Fp8 },
            KvFormats { dsa: Bf16, swa: Bf16 },
        ] {
            assert_eq!(check(formats, 1, "heads", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            assert_eq!(check(formats, 2, "context", "dfly2", Some("on"), None, Some(&manifest), &with_dfly), Ok(()));
            assert_eq!(check(formats, 2, "context", "dfly2", Some("off"), None, Some(&manifest), &with_dfly), Ok(()));
            assert_eq!(check(formats, 2, "heads", "dfly2", Some("on"), None, Some(&manifest), &with_dfly), Ok(()));
            assert_eq!(check(formats, 2, "heads", "dfly2", Some("off"), None, Some(&manifest), &with_dfly), Ok(()));
        }
        // Unqualified mixed float pair (Fp8, Bf16) fails closed.
        assert!(check(KvFormats { dsa: Fp8, swa: Bf16 }, 1, "auto", "off", None, None, Some(&manifest), &without_dfly)
            .unwrap_err().contains("non-integer sliding-window layers must match"));
        // Missing manifest fails closed for integer records.
        assert!(check(KvFormats { dsa: I8, swa: I8 }, 1, "auto", "off", None, None, Some(&manifest), &without_dfly)
            .unwrap_err().contains("reading PROGRAMS.json"));
        // Build a target-only manifest (no DFly2 draft programs) covering all 4 qualified integer pairs.
        let mut target_programs = std::collections::BTreeMap::new();
        for formats in [
            KvFormats { dsa: I8, swa: I8 },
            KvFormats { dsa: I8RopeI8, swa: I8RopeI8 },
            KvFormats { dsa: I4, swa: I8 },
            KvFormats { dsa: I4RopeI8, swa: I8RopeI8 },
        ] {
            target_programs.extend(record_programs(formats, RecordScope { gpus: 1, context_split: false, draft_tp: None }));
            target_programs.extend(record_programs(formats, RecordScope { gpus: 2, context_split: true, draft_tp: None }));
        }
        let to_manifest = |programs: &std::collections::BTreeMap<String, cuteafd_core::MlaKvLayout>| {
            let entries: Vec<_> = programs.iter().map(|(name, layout)| {
                let bytes = layout.record_bytes();
                let geometry = if name.contains("_gather_") {
                    serde_json::json!({"row_bytes": bytes, "page_bytes": bytes * 64})
                } else {
                    serde_json::json!({"kv_cache": layout.kernel_kv_cache(true)})
                };
                serde_json::json!({"name": name, "geometry": geometry})
            }).collect();
            serde_json::json!({"programs": entries}).to_string()
        };
        std::fs::write(&manifest, to_manifest(&target_programs)).unwrap();

        for formats in [
            KvFormats { dsa: I8, swa: I8 },
            KvFormats { dsa: I8RopeI8, swa: I8RopeI8 },
            KvFormats { dsa: I4, swa: I8 },
            KvFormats { dsa: I4RopeI8, swa: I8RopeI8 },
        ] {
            // Drafter OFF passes with target-only manifest and without bundled DFly2 in config.json.
            assert_eq!(check(formats, 1, "auto", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            assert_eq!(check(formats, 1, "heads", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            assert_eq!(check(formats, 2, "auto", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            assert_eq!(check(formats, 2, "context", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            // Drafter ON fails closed when bundled DFly2 is absent OR DFly2 programs are missing.
            assert!(check(formats, 1, "auto", "dfly2", None, None, Some(&manifest), &without_dfly)
                .unwrap_err().contains("bundled DFly2"));
            assert!(check(formats, 1, "auto", "dfly2", None, None, Some(&manifest), &with_dfly)
                .unwrap_err().contains("draft_attention"));
            assert!(check(formats, 2, "context", "dfly2", Some("on"), None, Some(&manifest), &with_dfly)
                .unwrap_err().contains("draft_attention"));
            assert_eq!(check(formats, 2, "heads", "off", None, None, Some(&manifest), &without_dfly), Ok(()));
            assert!(check(formats, 2, "heads", "dfly2", Some("on"), None, Some(&manifest), &with_dfly)
                .unwrap_err().contains("draft_attention"));
            // Refusal C: 2-GPU active DFly2 with TP2_DFLASH=off is refused fail-closed.
            assert!(check(formats, 2, "context", "dfly2", Some("off"), None, Some(&manifest), &with_dfly)
                .unwrap_err().contains("TP2_DFLASH=off"));
            // Pre-stop 1-GPU context placement and excessive DECODE_ROWS fail closed.
            assert!(check(formats, 1, "context", "off", None, None, Some(&manifest), &without_dfly)
                .unwrap_err().contains("requires two coordinator GPUs"));
            assert!(check(formats, 2, "context", "off", None, Some(128), Some(&manifest), &without_dfly)
                .unwrap_err().contains("128"));
        }
        // End-to-end settings-only plan refuses Refusal B (including fp8/bf16), Refusal C
        // (2-GPU DFly2 + TP2_DFLASH=off), 1-GPU context, excessive DECODE_ROWS, and missing DFly2 programs.
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&with_dfly).unwrap()).unwrap();
        let run_early = |launch: &str, speculator: &str| {
            let path = dir.path().join("kv-check.config");
            std::fs::write(&path, launch).unwrap();
            let mut request = args(dir.path(), 0, false);
            request.config = Some(path);
            request.layout = false;
            request.resolve_settings_only = true;
            request.speculator = speculator.into();
            request.workspace_manifest = Some(manifest.clone());
            run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"))
        };
        for launch in [
            "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=1\nATTENTION_PLACEMENT=heads\n",
            "MLA_KV_CACHE=i8:i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\n",
            "MLA_KV_CACHE=i4\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=auto\n",
            "MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\n",
        ] {
            run_early(launch, "off").unwrap_or_else(|e| panic!("{launch:?}: {e}"));
        }
        // Drafter ON (dfly2) fails closed when target-only manifest lacks DFly2 integer programs,
        // and refuses 2-GPU TP2_DFLASH=off with active DFly2 even before checking programs.
        assert!(run_early("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=on\n", "dfly2")
            .unwrap_err().contains("hy4f2_draft_attention_i8"));
        assert!(run_early("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=off\n", "dfly2")
            .unwrap_err().contains("TP2_DFLASH=off"));
        // Once DFly2 integer programs are installed in PROGRAMS.json, 2-GPU TP2_DFLASH=on and 1-GPU dfly2 pass,
        // while 2-GPU DFly2 + TP2_DFLASH=off stays refused and FP8/BF16 + TP2_DFLASH=off stays accepted.
        let mut full_programs = target_programs;
        for formats in [
            KvFormats { dsa: I8, swa: I8 },
            KvFormats { dsa: I8RopeI8, swa: I8RopeI8 },
            KvFormats { dsa: I4, swa: I8 },
            KvFormats { dsa: I4RopeI8, swa: I8RopeI8 },
        ] {
            full_programs.extend(record_programs(formats, RecordScope { gpus: 1, context_split: false, draft_tp: Some(1) }));
            full_programs.extend(record_programs(formats, RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) }));
        }
        std::fs::write(&manifest, to_manifest(&full_programs)).unwrap();
        run_early("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "dfly2").unwrap();
        run_early("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=on\n", "dfly2").unwrap();
        run_early("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=fp8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=off\n", "dfly2").unwrap();
        run_early("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=bf16\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=off\n", "dfly2").unwrap();
        assert!(run_early("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nTP2_DFLASH=off\n", "dfly2")
            .unwrap_err().contains("TP2_DFLASH=off"));
        run_early("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=heads\n", "dfly2").unwrap();
        run_early("MLA_KV_CACHE=i4:i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=heads\n", "dfly2").unwrap();
        for (launch, needle) in [
            ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=bf16\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "non-integer sliding-window layers must match"),
            ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=1\nATTENTION_PLACEMENT=context\n", "requires two coordinator GPUs"),
            ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\nDECODE_ROWS=128\n", "128"),
            ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=bf16\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "requires integer records on both MLA and SWA layers"),
            ("MLA_KV_CACHE=fp8\nSWA_KV_CACHE=i8\nRTX_GPUS=2\nATTENTION_PLACEMENT=context\n", "requires integer records on both MLA and SWA layers"),
            ("MLA_KV_CACHE=i4\nSWA_KV_CACHE=bf16\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "requires integer records on both MLA and SWA layers"),
            ("MLA_KV_CACHE=bf16\nSWA_KV_CACHE=i8\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "requires integer records on both MLA and SWA layers"),
            ("MLA_KV_CACHE=i8\nSWA_KV_CACHE=fp8\nRTX_GPUS=1\nATTENTION_PLACEMENT=auto\n", "only the MLA layers' own FP8"),
        ] {
            let err = run_early(launch, "off").unwrap_err();
            assert!(err.contains(needle), "{launch:?}: {err}");
        }
    }

    #[test]
    fn hy4_and_hy4_flash_settings_only_reads_selected_view_config_fail_closed() {
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader_hy4::{families::hy4::records as hy4_records, families::hy4_flash::records as hy4f_records, families::hy4_flash::records::KvFormats, families::hy4_records::RecordScope};
        use sha2::{Digest, Sha256};

        let write_mc_metadata_only = |dir: &std::path::Path, orig_cfg: &serde_json::Value, k8_cfg: Option<&serde_json::Value>| {
            let orig_bytes = serde_json::to_vec(orig_cfg).unwrap();
            std::fs::write(dir.join("config.json"), &orig_bytes).unwrap();
            let orig_hash = format!("{:x}", Sha256::digest(&orig_bytes));
            let shared_digest = "0".repeat(64);
            let dummy_hash = "1".repeat(64);
            let k8_hash = if let Some(k8) = k8_cfg {
                let bytes = serde_json::to_vec(k8).unwrap();
                std::fs::write(dir.join("config.k8.json"), &bytes).unwrap();
                format!("{:x}", Sha256::digest(&bytes))
            } else {
                let _ = std::fs::remove_file(dir.join("config.k8.json"));
                "2".repeat(64)
            };
            let variant = |name: &str, bits: u8, cfg_name: &str, cfg_hash: &str, idx: &str, q: &str, core: &[&str]| {
                let mut hashes = std::collections::BTreeMap::new();
                hashes.insert(cfg_name.to_owned(), cfg_hash.to_owned());
                hashes.insert(idx.to_owned(), dummy_hash.clone());
                hashes.insert(q.to_owned(), dummy_hash.clone());
                let mut h = Sha256::new();
                h.update(format!("cuteafd-mc-view-v1\0{name}\0{shared_digest}\0"));
                for (k, v) in &hashes {
                    h.update(format!("{k}\0{v}\n"));
                }
                serde_json::json!({
                    "name": name,
                    "index": idx,
                    "config": cfg_name,
                    "quantize": q,
                    "core_bits": bits,
                    "core_tensors": core,
                    "metadata_sha256": hashes,
                    "fingerprint": format!("{:x}", h.finalize()),
                })
            };
            let mc = serde_json::json!({
                "schema": "cuteafd-mc-v1",
                "source": {"repo": "test/hy4-mc", "revision": "deadbeef"},
                "original_core_dtype": "BF16",
                "shared_inventory_sha256": shared_digest,
                "variants": [
                    variant("original", 16, "config.json", &orig_hash, "model.safetensors.index.json", "quantize_config.json", &["model.layers.0.self_attn.o_proj.weight"]),
                    variant("k8-compact", 8, "config.k8.json", &k8_hash, "model.k8.safetensors.index.json", "quantize_config.k8.json", &["model.layers.0.self_attn.o_proj.trellis"]),
                ],
            });
            std::fs::write(dir.join("cuteafd-mc.json"), serde_json::to_vec(&mc).unwrap()).unwrap();
        };

        let to_manifest = |programs: &std::collections::BTreeMap<String, MlaKvLayout>| {
            let entries: Vec<_> = programs.iter().map(|(name, layout)| {
                let bytes = layout.record_bytes();
                let geometry = if name.contains("_gather_") {
                    serde_json::json!({"row_bytes": bytes, "page_bytes": bytes * 64})
                } else {
                    serde_json::json!({"kv_cache": layout.kernel_kv_cache(true)})
                };
                serde_json::json!({"name": name, "geometry": geometry})
            }).collect();
            serde_json::json!({"programs": entries}).to_string()
        };

        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        let mut all_programs = std::collections::BTreeMap::new();
        all_programs.extend(hy4f_records::record_programs(
            KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 },
            RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
        ));
        all_programs.extend(hy4_records::record_programs(
            MlaKvLayout::I8,
            RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
        ));
        std::fs::write(&manifest, to_manifest(&all_programs)).unwrap();

        let target_only_manifest = dir.path().join("TARGET_ONLY.json");
        let target_only: std::collections::BTreeMap<_, _> = all_programs
            .iter()
            .filter(|(name, _)| !name.contains("_draft_"))
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        std::fs::write(&target_only_manifest, to_manifest(&target_only)).unwrap();

        let run_settings_only = |snap: &std::path::Path, launch: &str, spec: &str, man: &std::path::Path| {
            let path = dir.path().join("kv-check.config");
            std::fs::write(&path, launch).unwrap();
            let mut request = args(snap, 0, false);
            request.config = Some(path);
            request.layout = false;
            request.resolve_settings_only = true;
            request.speculator = spec.into();
            request.workspace_manifest = Some(man.to_path_buf());
            run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}"))
        };

        for (family, orig_cfg, without_dfly, kv_keys) in [
            ("hy4_flash", hy4_flash_serving_config(true), hy4_flash_serving_config(false), "MLA_KV_CACHE=i8\nSWA_KV_CACHE=i8\n"),
            ("hy4", hy4_serving_config(true), hy4_serving_config(false), "MLA_KV_CACHE=i8\n"),
        ] {
            let snap = dir.path().join(family);
            std::fs::create_dir_all(&snap).unwrap();

            // Case 1: Root original config has valid DFly2, but selected k8-compact lacks DFly2.
            write_mc_metadata_only(&snap, &orig_cfg, Some(&without_dfly));
            // Original view + active dfly2 succeeds (zero tensor shards needed!).
            run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=original\n"), "dfly2", &manifest)
                .unwrap_or_else(|e| panic!("{family} original dfly2: {e}"));
            // Selected k8-compact + active dfly2 MUST fail closed pre-stop.
            let err = run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "dfly2", &manifest).unwrap_err();
            assert!(err.contains("bundled DFly2"), "{family} missing dfly2 in k8-compact: {err}");
            // Selected k8-compact + SPECULATOR=off MUST still succeed (even with target-only manifest).
            run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "off", &target_only_manifest)
                .unwrap_or_else(|e| panic!("{family} k8-compact speculator=off: {e}"));

            // Case 2: Root original config has valid DFly2, but selected k8-compact invalidates DFly2 serving contract.
            let mut invalid_dfly = orig_cfg.clone();
            invalid_dfly["dfly_context_local_window"] = serde_json::json!(512);
            write_mc_metadata_only(&snap, &orig_cfg, Some(&invalid_dfly));
            let err = run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "dfly2", &manifest).unwrap_err();
            let refusal = if family == "hy4_flash" { "dfly_context_local_window=512" } else { "shared full recall" };
            assert!(err.contains(refusal), "{family} invalid dfly2 in k8-compact: {err}");
            run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "off", &target_only_manifest)
                .unwrap_or_else(|e| panic!("{family} invalid dfly2 speculator=off: {e}"));

            // Case 3: Selected k8-compact has dfly_num_hidden_layers=5 but malformed/incomplete target config.
            let malformed_target = serde_json::json!({
                "model_type": orig_cfg["model_type"],
                "dfly_num_hidden_layers": 5,
            });
            write_mc_metadata_only(&snap, &orig_cfg, Some(&malformed_target));
            let err = run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "dfly2", &manifest).unwrap_err();
            assert!(err.contains("valid target config"), "{family} malformed target config with dfly2: {err}");
            // SPECULATOR=off never requires draft/target DFly2 validation.
            run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "off", &target_only_manifest)
                .unwrap_or_else(|e| panic!("{family} malformed target config speculator=off: {e}"));

            // Case 4: Selected k8-compact config file missing on disk fails closed.
            write_mc_metadata_only(&snap, &orig_cfg, None);
            let err = run_settings_only(&snap, &format!("{kv_keys}RTX_GPUS=2\nCORE_VIEW=k8-compact\n"), "dfly2", &manifest).unwrap_err();
            assert!(err.contains("config.k8.json"), "{family} missing k8 config: {err}");
        }
    }

    #[test]
    fn hy4_flash_plan_and_serve_agree_on_kv_pairs_and_placements() {
        use clap::Parser;

        let mla_values = ["fp8", "bf16", "i8", "i8:bf16", "i8:i8", "i4", "i4:bf16", "i4:i8"];
        let swa_values = ["fp8", "bf16", "i8", "i4"];
        let topologies = [(1usize, "auto"), (1, "heads"), (2, "auto"), (2, "context"), (2, "heads")];
        for mla in mla_values {
            for swa in swa_values {
                for (rtx, placement) in topologies {
                    let mut plan_req = args(std::path::Path::new("/model"), 0, false);
                    plan_req.rtx = rtx;
                    plan_req.attention_placement = placement.into();
                    let cfg: std::collections::BTreeMap<String, String> = [
                        ("MLA_KV_CACHE".into(), mla.into()),
                        ("SWA_KV_CACHE".into(), swa.into()),
                    ].into_iter().collect();
                    let plan_res = resolve_family_config(&mut plan_req, "hy4_flash", &cfg)
                        .map(|()| plan_req.kv.hy4_flash);

                    let mut argv = vec![
                        "cuteafd", "serve-hy4f", "--snapshot", "/s", "--native-lib", "/l",
                        "--mla-kv-cache", mla, "--swa-kv-cache", swa, "--attention-placement", placement,
                    ];
                    if rtx == 2 { argv.extend(["--split-device", "1"]); }
                    let serve_res = crate::cli::Cli::try_parse_from(&argv).map_err(anyhow::Error::from).and_then(|cli| {
                        let crate::cli::Commands::ServeHy4f(serve) = cli.command else { panic!("ServeHy4f") };
                        serve.validate_kv_and_placement().map(|(formats, _, _)| formats)
                    });

                    assert_eq!(plan_res.is_ok(), serve_res.is_ok(),
                        "plan vs serve disagreement on MLA={mla} SWA={swa} rtx={rtx} placement={placement}: plan={plan_res:?} serve={serve_res:?}");
                    if let (Ok(pf), Ok(sf)) = (plan_res, serve_res) {
                        assert_eq!(pf, sf, "physical format mismatch on MLA={mla} SWA={swa} rtx={rtx} placement={placement}");
                    }
                }
            }
        }
    }

    #[test]
    fn unknown_kv_cache_config_key_is_refused_on_every_planner_path() {
        // `KV_CACHE` is an unknown key: refused, never ignored, so `KV_CACHE=bf16` cannot
        // quietly plan the family's FP8 default.
        // An empty value is still the key, as the launcher reads it.
        for (family, value) in ["qwen4", "kimi_k3", "mimo_v2", "glm5", "deepseek_v4"].into_iter()
            .flat_map(|family| [(family, "bf16"), (family, "")]) {
            let cfg = [("KV_CACHE".into(), value.into())].into_iter().collect();
            let error = format!("{:#}", resolve_family_config(&mut args(std::path::Path::new("/model"), 6, false), family, &cfg)
                .unwrap_err());
            assert!(error.contains("unknown configuration key KV_CACHE") && error.contains("MLA_KV_CACHE")
                && error.contains("GQA_KV_CACHE") && error.contains("SWA_KV_CACHE") && error.contains("DRAFT_KV_CACHE"),
                "{family} KV_CACHE={value:?}: {error}");
        }
        // End to end through --config, on the settings-only and storage-only paths too.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::qwen4_config(4)).unwrap()).unwrap();
        let config = dir.path().join("launch.config");
        std::fs::write(&config, "KV_CACHE=bf16\n").unwrap();
        for settings_only in [true, false] {
            let mut request = args(dir.path(), 0, false);
            request.config = Some(config.clone());
            request.layout = false;
            request.resolve_settings_only = settings_only;
            let error = run_plan(request).map(|_| ()).map_err(|error| format!("{error:#}")).unwrap_err();
            assert!(error.contains("unknown configuration key KV_CACHE"), "settings_only={settings_only}: {error}");
        }
    }

    #[test]
    fn configured_kv_cache_without_a_layout_fails_closed_on_every_planner_path() {
        let model = std::path::Path::new("/model");
        // Kimi and Hy4 map i8 to the K1 MLA record, refused until their lane serves it.
        for (family, serving) in [("kimi_k3", cuteafd_core::KIMI_K2_MLA_KV_SERVING), ("hy4", cuteafd_core::HY4_K2_MLA_KV_SERVING),
            ("hy4_flash", cuteafd_core::HY4_FLASH_K2_MLA_KV_SERVING)] {
            if serving { continue; }
            let i8 = [(MLA_KV_CACHE.into(), "i8".into())].into_iter().collect();
            let error = resolve_family_config(&mut args(model, 6, false), family, &i8).unwrap_err();
            assert!(format!("{error:#}").contains("needs the K2 kernels"), "{family}: {error:#}");
        }
        // End to end: the settings-only and storage-only (no --layout) paths return before
        // layout options are built, so the family configuration itself must refuse.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::qwen4_config(4)).unwrap()).unwrap();
        let config = dir.path().join("launch.config");
        for (value, refused) in [("i8", false), ("i8:i4", false), ("i4", false), ("bf16", false), ("fp8", false), ("i4:i8", true)] {
            std::fs::write(&config, format!("GQA_KV_CACHE={value}\n")).unwrap();
            for settings_only in [true, false] {
                let mut request = args(dir.path(), 0, false);
                request.config = Some(config.clone());
                request.layout = false;
                request.resolve_settings_only = settings_only;
                request.speculator = "off".into();
                let result = run_plan(request).map_err(|error| format!("{error:#}"));
                let kv_refusal = result.as_ref().err().is_some_and(|error| error.contains(&format!("no {value} layout")));
                assert_eq!(kv_refusal, refused, "GQA_KV_CACHE={value} settings_only={settings_only}: {result:?}");
            }
        }
    }

    #[test]
    fn ernie_draft_qualification_requires_real_bundle_and_exact_family() -> Result<()> {
        let mut request = args(std::path::Path::new("/model"), 6, false);
        request.requested_draft_kv = Some(cuteafd_core::KvPrecision::Bf16);
        assert!(resolve_family_config(&mut request, "ernie55_flash", &Default::default()).is_err());
        let dir = tempfile::tempdir()?;
        request.ernie_draft_qualification = Some(dir.path().to_owned());
        assert!(resolve_family_config(&mut request, "ernie55_flash", &Default::default()).is_err());
        assert!(resolve_family_config(&mut request, "deepseek_v41", &Default::default()).is_err());
        assert_eq!(PlanKv::default().ernie_draft, cuteafd_core::DsparkRingKvLayout::Fp8);
        Ok(())
    }

    #[test]
    fn ernie55_flash_selects_only_the_mla_record() {
        use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
        let omitted = resolved_kv("ernie55_flash", &[]).unwrap();
        assert_eq!(omitted.ernie_mla, MlaKvLayout::I8);
        assert_eq!(omitted.mla, MlaKvLayout::Fp8);
        let mut request = args(std::path::Path::new("/model"), 2, false);
        request.mla_kv_cache = Some("fp8".parse().unwrap());
        let config = [("MLA_KV_CACHE".into(), "i4".into())].into_iter().collect();
        resolve_kv_config(&mut request, "ernie55_flash", &config).unwrap();
        let layout = options(&request).unwrap().layout.unwrap();
        assert_eq!(layout.ernie_mla_kv, MlaKvLayout::Fp8);
        request.mla_kv_cache = None;
        resolve_kv_config(&mut request, "ernie55_flash", &config).unwrap();
        assert_eq!(options(&request).unwrap().layout.unwrap().ernie_mla_kv, MlaKvLayout::I4);
        for &layout in MlaKvLayout::ALL {
            for spelling in [layout.label(), layout.kernel_kv_cache(true)] {
                let kv = resolved_kv("ernie55_flash", &[("MLA_KV_CACHE", spelling), ("DRAFT_KV_CACHE", "fp8")]).unwrap();
                assert_eq!(kv.ernie_mla, layout);
            }
        }
        assert_eq!(resolved_kv("ernie55_flash", &[("MLA_KV_CACHE", "fp8:bf16")]).unwrap().ernie_mla, MlaKvLayout::Fp8);
        let refused = |config: &[(&str, &str)]| format!("{:#}", resolved_kv("ernie55_flash", config).unwrap_err());
        assert!(refused(&[("DRAFT_KV_CACHE", "bf16")]).contains("stores fp8 only"));
        for key in ["GQA_KV_CACHE", "SWA_KV_CACHE"] {
            assert!(refused(&[(key, "fp8")]).contains("(its KV cache keys: MLA_KV_CACHE, DRAFT_KV_CACHE)"), "{key}");
        }
        // The launcher's explicit --draft-kv-cache fp8 is the fixed value; bf16 is refused.
        let mut draft = args(std::path::Path::new("/model"), 6, false);
        draft.requested_draft_kv = Some(cuteafd_core::KvPrecision::Bf16);
        assert!(resolve_family_config(&mut draft, "ernie55_flash", &Default::default()).is_err());
        draft.requested_draft_kv = Some(cuteafd_core::KvPrecision::Fp8);
        resolve_family_config(&mut draft, "ernie55_flash", &Default::default()).unwrap();
    }

    #[test]
    fn integer_kv_layouts_select_only_implemented_family_cache_types() {
        let spellings = cuteafd_core::MlaIntKvLayout::ALL.map(cuteafd_core::MlaIntKvLayout::label).into_iter()
            .chain(cuteafd_core::GqaRowIntKvLayout::ALL.map(cuteafd_core::GqaRowIntKvLayout::label));
        // Once each lane serves its K2 records: GLM-family MLA records (NoPE GLM Flash names no
        // RoPE storage) and ML4's windowed mtp_dspark i8 ring; Kimi and Hy4 MLA records and Kimi's
        // windowed MLA DFlash2 i8 ring; Hy4-flash defaults to i8/i8, so an integer MLA record
        // pairs with the i8 SWA default and SWA_KV_CACHE=i8 pairs with the i8 MLA default.
        let (glm, kimi, hy4, hy4_flash) = (cuteafd_core::K2_MLA_KV_SERVING, cuteafd_core::KIMI_K2_MLA_KV_SERVING,
            cuteafd_core::HY4_K2_MLA_KV_SERVING, cuteafd_core::HY4_FLASH_K2_MLA_KV_SERVING);
        let k2_selects = |family: &str, key: &str, label: &str| match key {
            MLA_KV_CACHE => label.parse::<cuteafd_core::MlaKvLayout>().is_ok() && match family {
                "glm5" | "mistral_large4" => glm,
                "glm5_flash" => cuteafd_core::GLM_FLASH_K2_MLA_KV_SERVING && !label.ends_with(":i8"),
                "ernie55_flash" => true,
                "kimi_k3" => kimi,
                "hy4" => hy4,
                "hy4_flash" => hy4_flash,
                _ => false,
            },
            SWA_KV_CACHE => label == "i8" && hy4_flash && family == "hy4_flash",
            DRAFT_KV_CACHE => label == "i8" && ((glm && family == "mistral_large4") || (kimi && family == "kimi_k3")),
            _ => false,
        };
        let families = ["glm5", "glm5_flash", "mistral_large4", "kimi_k3", "ernie55_flash", "hy4", "hy4_flash", "qwen4",
            "qwen3_5", "minimax_m3", "step5", "ergo", "muse_spark", "inkling2", "inkling2_mini", "mimo_v2", "deepseek_v4"];
        let p3c_selects = |family: &str, key: &str, label: &str| match (family, key) {
            ("mimo_v2" | "step5" | "muse_spark", GQA_KV_CACHE) => matches!(label, "i8" | "i8:i8" | "i8:i4" | "i4" | "i4:i4"),
            ("ergo", GQA_KV_CACHE) => matches!(label, "i8" | "i8:i8"),
            ("mimo_v2" | "step5" | "muse_spark" | "ergo", SWA_KV_CACHE) => label == "i8",
            ("mimo_v2" | "muse_spark", DRAFT_KV_CACHE) => label == "i8",
            _ => false,
        };
        for label in spellings {
            for family in families {
                for key in [MLA_KV_CACHE, GQA_KV_CACHE, SWA_KV_CACHE, DRAFT_KV_CACHE] {
                    let result = resolved_kv(family, &[(key, label)]);
                    let native_gqa = matches!(family, "qwen4" | "qwen3_5" | "minimax_m3" | "inkling2" | "inkling2_mini")
                        && key == GQA_KV_CACHE && label.parse::<cuteafd_core::GqaRowServingLayout>().is_ok();
                    let inkling_ring = matches!(family, "inkling2" | "inkling2_mini") && key == SWA_KV_CACHE && label == "i8";
                    let draft_plane = matches!(family, "inkling2" | "inkling2_mini" | "qwen3_5" | "ergo") && key == DRAFT_KV_CACHE && label == "i8";
                    if native_gqa || inkling_ring || draft_plane || p3c_selects(family, key, label) {
                        assert!(result.is_ok(), "{family} {key}={label}: {result:?}");
                    } else if k2_selects(family, key, label) {
                        let kv = result.unwrap();
                        assert!((family == "ernie55_flash" && kv.ernie_mla.int().is_some()) || kv.mla.int().is_some() || kv.ml4_draft.int().is_some() || kv.kimi_mla_draft.int().is_some()
                            || kv.hy4_flash.has_int(), "{family} {key}={label}");
                    } else {
                        assert!(result.is_err(), "{family} {key}={label} must fail closed");
                    }
                }
            }
        }
    }

    #[test]
    fn draft_kv_cache_config_reaches_every_selectable_drafter() {
        use cuteafd_core::{GqaPlaneKvLayout, MlaKvLayout};
        let model = std::path::Path::new("/model");
        // Default per-family drafter formats when DRAFT_KV_CACHE is unset (the test helper sets draft_kv_cache = Bf16).
        let defaults = options(&args(model, 6, false)).unwrap().layout.unwrap();
        assert_eq!((defaults.draft_kv_cache, defaults.dense_qwen_draft_kv_format(), defaults.mimo_draft_kv, defaults.minimax_draft_kv, defaults.ml4_draft_kv),
            (GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::I8, cuteafd_core::WindowedPlaneKvLayout::I8, GqaPlaneKvLayout::Bf16, MlaKvLayout::Fp8));
        let bf16 = [("DRAFT_KV_CACHE".into(), "bf16".into())].into_iter().collect();
        let fp8 = [("DRAFT_KV_CACHE".into(), "fp8".into())].into_iter().collect();
        for family in ["kimi_k3", "inkling2", "inkling2_mini", "glm5", "glm5_flash", "mimo_v2", "muse_spark"] {
            let mut request = args(model, 6, false);
            request.draft_kv_cache = GqaPlaneKvLayout::Fp8;
            resolve_family_config(&mut request, family, &bf16).unwrap();
            let layout = options(&request).unwrap().layout.unwrap();
            assert_eq!(layout.draft_kv_cache, GqaPlaneKvLayout::Bf16, "{family}");
            let mut fp8_req = args(model, 6, false);
            resolve_family_config(&mut fp8_req, family, &fp8).unwrap();
            let fp8_layout = options(&fp8_req).unwrap().layout.unwrap();
            assert_eq!(fp8_layout.draft_kv_cache, GqaPlaneKvLayout::Fp8, "{family}");
            let mut explicit = args(model, 6, false);
            explicit.requested_draft_kv = Some(cuteafd_core::KvPrecision::Fp8);
            resolve_family_config(&mut explicit, family, &bf16).unwrap();
            assert_eq!(explicit.draft_kv_cache, GqaPlaneKvLayout::Fp8, "{family}");
            for bad in ["int8", "i4", "fp8:fp8"] {
                let unsupported = [("DRAFT_KV_CACHE".into(), bad.into())].into_iter().collect();
                assert!(resolve_family_config(&mut args(model, 6, false), family, &unsupported).is_err(), "{family} {bad}");
            }
            let i8_cfg = [("DRAFT_KV_CACHE".into(), "i8".into())].into_iter().collect();
            if matches!(family, "mimo_v2" | "muse_spark") {
                let mut i8_req = args(model, 6, false);
                resolve_family_config(&mut i8_req, family, &i8_cfg).unwrap();
                assert_eq!(i8_req.kv.windowed_draft, Some(cuteafd_core::WindowedPlaneKvLayout::I8), "{family} i8");
            } else if matches!(family, "inkling2" | "inkling2_mini") {
                let mut request = args(model, 6, false);
                resolve_family_config(&mut request, family, &i8_cfg).unwrap();
                assert_eq!(options(&request).unwrap().layout.unwrap().draft_kv_cache, GqaPlaneKvLayout::I8);
            } else if family == "kimi_k3" && cuteafd_core::KIMI_K2_MLA_KV_SERVING {
                let mut i8_req = args(model, 6, false);
                resolve_family_config(&mut i8_req, family, &i8_cfg).unwrap();
                assert_eq!(i8_req.kv.kimi_mla_draft, MlaKvLayout::I8, "{family} i8");
            } else {
                assert!(resolve_family_config(&mut args(model, 6, false), family, &i8_cfg).is_err(), "{family} i8");
            }
        }
        // Dense Qwen external dSpark defaults to i8 while MiniMax keeps BF16; both honor explicit FP8/BF16.
        for family in ["qwen3_5", "minimax_m3"] {
            let mut unset = args(model, 6, false);
            unset.draft_kv_cache = GqaPlaneKvLayout::Fp8;
            resolve_family_config(&mut unset, family, &Default::default()).unwrap();
            let layout = options(&unset).unwrap().layout.unwrap();
            assert_eq!((layout.dense_qwen_draft_kv_format(), layout.minimax_draft_kv),
                (GqaPlaneKvLayout::I8, GqaPlaneKvLayout::Bf16), "{family}");
            let mut request = args(model, 6, false);
            resolve_family_config(&mut request, family, &bf16).unwrap();
            resolve_family_config(&mut request, family, &fp8).unwrap();
            let layout = options(&request).unwrap().layout.unwrap();
            let selected = if family == "qwen3_5" { layout.dense_qwen_draft_kv_format() } else { layout.minimax_draft_kv };
            assert_eq!(selected, GqaPlaneKvLayout::Fp8, "{family}");
            let mut i8_request = args(model, 6, false);
            i8_request.requested_draft_kv = Some(cuteafd_core::KvPrecision::I8);
            let i8 = resolve_family_config(&mut i8_request, family, &bf16);
            if family == "qwen3_5" {
                i8.unwrap();
                assert_eq!(options(&i8_request).unwrap().layout.unwrap().dense_qwen_draft_kv_format(), GqaPlaneKvLayout::I8);
            } else {
                assert!(i8.is_err());
            }
            for bad in ["int8", "i4", "fp8:fp8"] {
                let unsupported = [("DRAFT_KV_CACHE".into(), bad.into())].into_iter().collect();
                assert!(resolve_family_config(&mut args(model, 6, false), family, &unsupported).is_err(), "{family} {bad}");
            }
        }
        for family in ["qwen4", "step5", "hy4", "hy4_flash"] {
            assert!(resolve_family_config(&mut args(model, 6, false), family, &bf16).is_err(), "{family}");
            let mut explicit = args(model, 6, false);
            explicit.requested_draft_kv = Some(cuteafd_core::KvPrecision::Bf16);
            assert!(resolve_family_config(&mut explicit, family, &Default::default()).is_err(), "{family}");
            // The CLI default alone is not a selection.
            resolve_family_config(&mut args(model, 6, false), family, &Default::default()).unwrap();
        }
    }

    /// The KV flags run-family.sh always passes to `cuteafd plan` (scripts/launch/run-family.sh
    /// plan_draft_args) parse with clap's explicit sources and resolve for each fixed family:
    /// GLM 5.3 and GLM Flash always carry `--draft-kv-cache "$DRAFT_KV_CACHE"` (default fp8).
    /// ML4's drafter goes through the config instead, but a direct plan takes the flag. MiMo carries --gqa-kv-cache and --swa-kv-cache; every other family its own
    /// key flags (--swa-kv-cache only when SWA_KV_CACHE is configured).
    #[test]
    fn launcher_kv_argv_resolves_for_every_family_it_is_sent_to() {
        use clap::{CommandFactory, FromArgMatches};
        let plan = |extra: &[&str]| {
            let matches = crate::cli::Cli::command().try_get_matches_from(
                ["cuteafd", "plan", "/model", "--layout"].into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut args) = crate::cli::Cli::from_arg_matches(&matches).unwrap().command
                else { panic!("plan") };
            args.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
            args.test_host_memory = Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram);
            args
        };
        // ML4's drafter takes exactly the record the flag names. Its windowed rings have no i4.
        for (family, draft, accepted) in [("mistral_large4", "fp8", true), ("mistral_large4", "bf16", true),
            ("mistral_large4", "i8", true), ("mistral_large4", "i4", false),
            ("glm5", "fp8", true), ("glm5", "bf16", true), ("glm5_flash", "fp8", true), ("glm5_flash", "bf16", true),
            ("mimo_v2", "fp8", true), ("qwen3_5", "bf16", true), ("qwen3_5", "fp8", true),
            ("minimax_m3", "bf16", true), ("minimax_m3", "fp8", true)] {
            let mut args = plan(&["--draft-kv-cache", draft]);
            assert!(args.explicit_settings.contains("draft_kv_cache"));
            assert_eq!(resolve_family_config(&mut args, family, &Default::default()).is_ok(), accepted,
                "{family} --draft-kv-cache {draft}");
            if accepted {
                let layout = options(&args).unwrap().layout.unwrap();
                if family == "mistral_large4" {
                    assert_eq!((args.kv.ml4_draft.label(), layout.ml4_draft_kv.label()), (draft, draft));
                }
            }
        }
        for family in ["mimo_v2", "muse_spark"] {
            let mut args = plan(&["--draft-kv-cache", "i8"]);
            let config = [(DRAFT_KV_CACHE.to_owned(), "bf16".to_owned())].into_iter().collect();
            resolve_family_config(&mut args, family, &config).unwrap();
            assert_eq!(args.kv.windowed_draft, Some(cuteafd_core::WindowedPlaneKvLayout::I8));
            options(&args).unwrap();
            let mut i4_args = plan(&["--draft-kv-cache", "i4"]);
            let error = resolve_family_config(&mut i4_args, family, &config).unwrap_err();
            assert!(matches!(error.downcast_ref::<cuteafd_core::KvFormatError>(),
                Some(cuteafd_core::KvFormatError::Unsupported { cache: "DRAFT_KV_CACHE (windowed)", choice, .. }) if choice == "i4"));
        }
        let mut mimo = plan(&["--gqa-kv-cache", "i8", "--swa-kv-cache", "i8", "--draft-kv-cache", "fp8"]);
        resolve_family_config(&mut mimo, "mimo_v2", &Default::default()).unwrap();
        let layout = options(&mimo).unwrap().layout.unwrap();
        assert_eq!((layout.mimo_full_kv, layout.mimo_swa_kv), (cuteafd_core::MimoKvLayout::I8.into(), cuteafd_core::MimoKvLayout::I8.into()));
        // Each family's key flags as the launcher sends them (SWA only when configured).
        for (family, flag, swa) in [("kimi_k3", "--mla-kv-cache", false), ("hy4", "--mla-kv-cache", false),
            ("hy4_flash", "--mla-kv-cache", true), ("qwen3_5", "--gqa-kv-cache", false), ("qwen4", "--gqa-kv-cache", false),
            ("step5", "--gqa-kv-cache", true), ("inkling2", "--gqa-kv-cache", false),
            ("inkling2_mini", "--gqa-kv-cache", false), ("muse_spark", "--gqa-kv-cache", true)] {
            for kv in ["bf16", "fp8"] {
                let mut argv = vec![flag, kv];
                if swa { argv.extend(["--swa-kv-cache", kv]); }
                let mut args = plan(&argv);
                resolve_family_config(&mut args, family, &Default::default()).unwrap();
                options(&args).unwrap();
            }
        }
        // Each of these accepts FP8 when named.
        for (family, flag) in [("glm5", "--mla-kv-cache"), ("glm5_flash", "--mla-kv-cache"),
            ("mistral_large4", "--mla-kv-cache"), ("minimax_m3", "--gqa-kv-cache")] {
            assert!(resolve_family_config(&mut plan(&[flag, "fp8"]), family, &Default::default()).is_ok(), "{family}");
            // They also serve BF16 when named.
            assert!(resolve_family_config(&mut plan(&[flag, "bf16"]), family, &Default::default()).is_ok(), "{family}");
        }
    }

    #[test]
    fn mimo_kv_cache_keys_match_serving() {
        use cuteafd_core::MimoKvLayout;
        let model = std::path::Path::new("/model");
        let layout = options(&args(model, 6, false)).unwrap().layout.unwrap();
        assert_eq!((layout.mimo_full_kv, layout.mimo_swa_kv), (MimoKvLayout::I8.into(), MimoKvLayout::I8.into()));
        let config = [("GQA_KV_CACHE".into(), "bf16".into()), ("SWA_KV_CACHE".into(), "fp8".into())].into_iter().collect();
        let mut request = args(model, 6, false);
        resolve_family_config(&mut request, "mimo_v2", &config).unwrap();
        let layout = options(&request).unwrap().layout.unwrap();
        assert_eq!((layout.mimo_full_kv, layout.mimo_swa_kv), (MimoKvLayout::Bf16.into(), MimoKvLayout::Fp8.into()));
        let mut explicit = args(model, 6, false);
        explicit.swa_kv_cache = Some(cuteafd_core::KvPrecision::I8);
        resolve_family_config(&mut explicit, "mimo_v2", &config).unwrap();
        assert_eq!((explicit.kv.mimo.full, explicit.kv.mimo.sliding), (MimoKvLayout::Bf16.into(), MimoKvLayout::I8.into()));
        // P3-C opt-in full attention formats (fp8, i8:i4, i4) resolve cleanly while windowed SWA i4 fails closed.
        let fp8 = [("GQA_KV_CACHE".into(), "fp8".into())].into_iter().collect();
        let mut fp8_req = args(model, 6, false);
        resolve_family_config(&mut fp8_req, "mimo_v2", &fp8).unwrap();
        assert_eq!(fp8_req.kv.mimo.full, MimoKvLayout::Fp8.into());
        assert_eq!(cuteafd_core::MimoServingKvLayout::full("i8:i4".parse().unwrap()).unwrap(),
            cuteafd_core::MimoServingKvLayout::Integer(cuteafd_core::GqaRowIntKvLayout::I8I4));
        let swa_i4 = [("SWA_KV_CACHE".into(), "i4".into())].into_iter().collect();
        assert!(resolve_family_config(&mut args(model, 6, false), "mimo_v2", &swa_i4).is_err());
    }

    #[test]
    fn kimi_plan_defaults_to_fp8_and_preserves_explicit_bf16() {
        use cuteafd_core::MlaKvLayout;
        let mut args = args(std::path::Path::new("/model"), 6, false);
        assert_eq!(options(&args).unwrap().layout.unwrap().mla_kv, MlaKvLayout::Fp8);
        for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            args.mla_kv_cache = Some(cuteafd_core::PhysicalKvLayout::format(format));
            resolve_family_config(&mut args, "kimi_k3", &Default::default()).unwrap();
            assert_eq!(options(&args).unwrap().layout.unwrap().mla_kv, format);
            assert_eq!(kimi_qualification(&args, &Default::default()).target_kv, format.label());
        }
    }

    #[test]
    fn kimi_structural_draft_default_matches_direct_serve_and_explicit_refusal() -> Result<()> {
        use clap::{CommandFactory, FromArgMatches};
        let root = tempfile::tempdir()?;
        for (heads, causal, expected) in [(64, false, true), (96, true, false)] {
            let block = if causal { 5 } else { 8 };
            let mut raw = serde_json::json!({"architectures":["DFlash2DraftModel"],"hidden_size":7168,
                "intermediate_size":14336,"num_hidden_layers":5,"num_attention_heads":heads,
                "num_key_value_heads":heads,"q_lora_rank":1536,"kv_lora_rank":512,
                "qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"rms_norm_eps":1e-5,
                "vocab_size":163840,"draft_vocab_size":163840,"max_position_embeddings":1048576,
                "num_target_layers":93,"layer_types":vec!["sliding_attention";5],
                "sliding_window":if causal {1024}else{4096},"use_sliding_window":true,
                "is_causal":causal,"mla_use_output_gate":false,"fc_norm":false,"attention_bias":false,"hidden_act":"silu",
                "rope_parameters":{"rope_type":"yarn","rope_theta":50000.,"factor":32.,
                    "original_max_position_embeddings":32768,"beta_fast":32,"beta_slow":1,"mscale":1.,"mscale_all_dim":1.},
                "dflash_config":{"attention_mode":"mla","block_size":block,"conv_kernel_size":2,"conv_group_size":16,
                    "selector_rank":256,"selector_top_k":if causal{32}else{16},"target_layer_ids":[7,23,51,67,83,91],"mask_token_id":163824}});
            if causal { raw["mla_use_nope"]=false.into();raw["rope_interleave"]=true.into();raw["dflash_config"]["aux_hidden_stream"]="attn_res".into(); }
            std::fs::write(root.path().join("config.json"), serde_json::to_vec(&raw)?)?;
            for explicit in [None,Some(false),Some(true)] {
                let mut plan = args(std::path::Path::new("/model"),6,false);
                plan.layout=true;plan.rtx=2;plan.speculator="dflash2".into();plan.drafter_snapshot=Some(root.path().into());plan.tp2_dflash=explicit;
                let mut argv=vec!["cuteafd","serve-kimi","--snapshot","/model","--native-lib","/native.so","--split-device","1","--draft",root.path().to_str().unwrap()];
                if let Some(value)=explicit {argv.extend(["--tp2-dflash",if value{"true"}else{"false"}]);}
                let matches=crate::cli::Cli::command().try_get_matches_from(argv)?;
                let mut cli=crate::cli::Cli::from_arg_matches(&matches)?;
                let direct=crate::cli::resolve_tp2_dflash(&mut cli.command,&matches);
                let planned=tp2_dflash(&plan,"kimi_k3",&Default::default());
                if causal && explicit==Some(true) {
                    for error in [direct.unwrap_err(),planned.unwrap_err()] {
                        assert!(error.to_string().contains("kimik31_mla_draft_partial_causal_w1024_h96_m64"));
                    }
                } else {
                    direct?;
                    let crate::cli::Commands::ServeKimi(served)=cli.command else {panic!("serve-kimi")};
                    assert_eq!(planned?,explicit.unwrap_or(expected));
                    assert_eq!(served.tp2_dflash,explicit.unwrap_or(expected));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tp2_dflash_plan_and_direct_serve_defaults_agree() {
        use clap::{CommandFactory, FromArgMatches, Parser};
        for (family, command) in [("glm5", "serve-glm"), ("mimo_v2", "serve-mimo"), ("muse_spark", "serve-muse")] {
            for split in [false, true] {
                for draft in [false, true] {
                    for explicit in [None, Some(false), Some(true)] {
                        let mut plan = vec!["cuteafd", "plan", "model", "--layout", "--rtx", if split { "2" } else { "1" },
                            "--speculator", if draft { "dflash2" } else { "off" }];
                        let mut serve = vec!["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so"];
                        if split { serve.extend(["--split-device", "1"]); }
                        if draft { serve.extend(["--draft", "/draft"]); }
                        if let Some(enabled) = explicit {
                            let flag = if enabled { "true" } else { "false" };
                            plan.extend(["--tp2-dflash", flag]);
                            serve.extend(["--tp2-dflash", flag]);
                        }
                        let crate::cli::Commands::Plan(planned) = crate::cli::Cli::try_parse_from(plan).unwrap().command
                            else { panic!("expected plan") };
                        let matches = crate::cli::Cli::command().try_get_matches_from(serve).unwrap();
                        let mut parsed = crate::cli::Cli::from_arg_matches(&matches).unwrap();
                        crate::cli::resolve_tp2_dflash(&mut parsed.command, &matches).unwrap();
                        let served = match parsed.command {
                            crate::cli::Commands::ServeGlm(args) => args.engine.tp2_dflash,
                            crate::cli::Commands::ServeMimo(args) => args.engine.tp2_dflash,
                            crate::cli::Commands::ServeKimi(args) => args.tp2_dflash,
                            crate::cli::Commands::ServeMuse(args) => args.tp2_dflash,
                            _ => panic!("expected serve"),
                        };
                        let resolved = tp2_dflash(&planned, family, &Default::default());
                        if explicit == Some(true) && !(split && draft) { assert!(resolved.is_err()); }
                        else { assert_eq!(resolved.unwrap(), served); }
                        assert_eq!(served, explicit.unwrap_or(split && draft));
                    }
                }
            }
        }
    }

    #[test]
    fn tp2_dflash_explicit_off_overrides_config_on() {
        use clap::Parser;
        let argv = ["cuteafd", "plan", "model", "--layout", "--rtx", "2", "--speculator", "dflash2"];
        let cfg = [("TP2_DFLASH".into(), "on".into())].into();
        for (explicit, expected) in [("false", false), ("true", true)] {
            let crate::cli::Commands::Plan(request) = crate::cli::Cli::try_parse_from(
                argv.into_iter().chain(["--tp2-dflash", explicit])).unwrap().command
                else { panic!("expected plan") };
            for family in ["glm5", "mimo_v2", "kimi_k3", "glm5_flash", "muse_spark"] {
                assert_eq!(tp2_dflash(&request, family, &cfg).unwrap(), expected);
            }
            assert_eq!(options(&request).unwrap().layout.unwrap().tp2_dflash, expected);
        }
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from(argv).unwrap().command
            else { panic!("expected plan") };
        for family in ["glm5", "mimo_v2", "kimi_k3", "glm5_flash", "muse_spark"] {
            assert!(tp2_dflash(&request, family, &Default::default()).unwrap());
            assert!(!tp2_dflash(&request, family, &[("TP2_DFLASH".into(), "off".into())].into()).unwrap());
            assert!(tp2_dflash(&request, family, &cfg).unwrap());
        }
        request.drafter_gib = 8.0;
        assert!(!tp2_dflash(&request, "glm5", &Default::default()).unwrap());
        assert!(tp2_dflash(&request, "glm5", &cfg).is_err());
        request.drafter_gib = 0.0;
        request.rtx = 1;
        for family in ["glm5", "mimo_v2", "kimi_k3", "glm5_flash", "muse_spark"] {
            assert!(!tp2_dflash(&request, family, &Default::default()).unwrap());
            assert!(tp2_dflash(&request, family, &cfg).is_err());
        }
        // Mistral Large 4 bundled dspark defaults TP2 on with 2 RTX GPUs, honors off/--drafter-gib, refuses 1 RTX.
        let ml4_argv = ["cuteafd", "plan", "model", "--layout", "--rtx", "2", "--speculator", "dspark"];
        for (explicit, expected) in [("false", false), ("true", true)] {
            let crate::cli::Commands::Plan(ml4) = crate::cli::Cli::try_parse_from(
                ml4_argv.into_iter().chain(["--tp2-dflash", explicit])).unwrap().command
                else { panic!("expected plan") };
            assert_eq!(tp2_dflash(&ml4, "mistral_large4", &cfg).unwrap(), expected);
        }
        let crate::cli::Commands::Plan(mut ml4) = crate::cli::Cli::try_parse_from(ml4_argv).unwrap().command
            else { panic!("expected plan") };
        assert!(tp2_dflash(&ml4, "mistral_large4", &Default::default()).unwrap());
        assert!(!tp2_dflash(&ml4, "mistral_large4", &[("TP2_DFLASH".into(), "off".into())].into()).unwrap());
        ml4.drafter_gib = 8.0;
        assert!(!tp2_dflash(&ml4, "mistral_large4", &Default::default()).unwrap());
        assert!(tp2_dflash(&ml4, "mistral_large4", &cfg).is_err());
        ml4.drafter_gib = 0.0;
        ml4.rtx = 1;
        assert!(!tp2_dflash(&ml4, "mistral_large4", &Default::default()).unwrap());
        assert!(tp2_dflash(&ml4, "mistral_large4", &cfg).is_err());
    }

    #[test]
    fn v41_tp2_attention_requires_valid_switch_and_compatible_layout() {
        use clap::Parser;
        let crate::cli::Commands::Plan(base) = crate::cli::Cli::try_parse_from(
            ["cuteafd", "plan", "model", "--layout"]).unwrap().command else { unreachable!() };
        for rtx in [1, 2] {
            for mode in ["auto", "heads", "layers"] {
                for switch in ["on", "off", "true", "1", ""] {
                    let mut request = base.clone();
                    request.rtx = rtx;
                    request.attention_placement = mode.into();
                    let cfg = [("TP2_ATTENTION".into(), switch.into())].into();
                    let result = resolve_family_config(&mut request, "deepseek_v41", &cfg);
                    if switch == "off" || (switch == "on" && rtx == 2 && mode != "layers") {
                        result.unwrap();
                        assert_eq!(request.attention_placement, if switch == "on" { "heads" } else { mode });
                    } else {
                        assert!(result.unwrap_err().to_string().contains("TP2_ATTENTION"));
                    }
                }
            }
        }
    }

    #[test]
    fn v4_and_v41_tp2_dspark_cli_and_config_resolve_before_layout() {
        use clap::Parser;
        let argv = ["cuteafd", "plan", "model", "--layout", "--rtx", "2", "--speculator", "dspark"];
        let crate::cli::Commands::Plan(mut request) = crate::cli::Cli::try_parse_from(argv).unwrap().command
            else { panic!("expected plan") };
        for (configured, expected) in [(None, true), (Some(""), true), (Some("off"), false), (Some("on"), true)] {
            let cfg = configured.map(|value| [("TP2_DSPARK_EXPERTS".into(), value.into())].into()).unwrap_or_default();
            for family in ["deepseek_v4", "deepseek_v41"] {
                assert_eq!(tp2_dspark_experts(&request, family, &cfg).unwrap(), expected);
            }
        }
        let cfg = [("TP2_DSPARK_EXPERTS".into(), "on".into())].into();
        for (family, rtx, layout, speculator) in [("glm5_flash", 2, true, "dspark"),
            ("deepseek_v41", 1, true, "dspark"), ("deepseek_v41", 2, false, "dspark"),
            ("deepseek_v41", 2, true, "off"), ("deepseek_v4", 1, true, "dspark"),
            ("deepseek_v4", 2, false, "dspark"), ("deepseek_v4", 2, true, "off")] {
            request.rtx = rtx;
            request.layout = layout;
            request.speculator = speculator.into();
            assert!(!tp2_dspark_experts(&request, family, &Default::default()).unwrap());
            let off = [("TP2_DSPARK_EXPERTS".into(), "off".into())].into();
            assert!(!tp2_dspark_experts(&request, family, &off).unwrap());
            assert!(tp2_dspark_experts(&request, family, &cfg).is_err());
        }
        let crate::cli::Commands::Plan(request) = crate::cli::Cli::try_parse_from(
            argv.into_iter().chain(["--tp2-dspark-experts"])).unwrap().command else { panic!("expected plan") };
        assert!(options(&request).unwrap().layout.unwrap().tp2_dspark_experts);
        assert!(tp2_dspark_experts(&request, "deepseek_v41", &Default::default()).unwrap());
        assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "model", "--tp2-dspark-experts"]).is_err());
        let mut request = request;
        request.tp2_dspark_experts = false;
        let invalid = [("TP2_DSPARK_EXPERTS".into(), "invalid".into())].into();
        assert!(tp2_dspark_experts(&request, "deepseek_v41", &invalid).is_err());
    }

    fn args(model: &std::path::Path, spark_ranks: usize, require_ready: bool) -> PlanArgs {
        PlanArgs {
            kimi_content_qualified: false,
            kimi_k3_target: false,
            explicit_settings: Default::default(),

            test_host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            fp8_prefill: Default::default(),
            fitq_prefill: Default::default(),
            fitq_decode: Default::default(),
            attention: Default::default(),
            requested_draft_kv: None,
            draft_kv_cache: cuteafd_core::GqaPlaneKvLayout::Bf16,
            draft_context_window: 0,
            expert_partial_bf16_max_rows: cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
            mapped_scale_preload_gib: cuteafd_loader_plan::plan::ScalePreloadSetting::Auto,
            vision_replicas: 1,
            vision: cuteafd_loader_plan::plan::MediaMode::Auto,
            audio: cuteafd_loader_plan::plan::MediaMode::Off,
            chat_template_from: None,
            model: model.display().to_string(),
            token_select: crate::shared::token_io::SelectPlacement::Device,
            embedding_placement: Some(crate::shared::token_io::EmbedPlacement::Gpu),
            revision: None,
            hf_home: None,
            spark_ranks: Some(spark_ranks),
            available_sparks: 6,
            spark_range: false,
            coordinator_weight_budget_gib: Some(80.0),
            memory: crate::cli::MemoryArgs { spark_memory_cap: Some(100 << 30), ..Default::default() },
            json: true,
            resolve_settings_only: false,
            checkpoint_model_id: None,
            deployment: false, sidecar_lfm3_snapshot: None, sidecar_lfm3_draft: None, sidecar_lfm3_sms: vec![],
            sidecar_lfm3_pool_tokens: None, sidecar_lfm3_max_sequences: None, sidecar_lfm3_prefill_rows: None,
            sidecar_asr_pool_tokens: None, sidecar_tts: false, deployment_peers: vec![], spark_memory_samples: None,
            kv_pool_size: None,
            files: false, role: None, host: None, file_layout: None, fetch_parallel: 2, fetch: false, destination: None, source: None, forward_agent: false,
            dry_run: false, force: false, include_speculator: false,
            config: None, speculator: "auto".into(), no_speculator: false,
            drafter_snapshot: None, draft_fp8: None, draft_linear: Default::default(), engram_snapshot: None, vision_snapshot: None, audio_snapshot: None,
            require_ready,
            layout: true,
            rtx: 2,
            card_memory_sample: None,
            card_memory_sample_label: None,
            card_memory_sample_total_bytes: None,
            pool_tokens: None,
            mla_kv_cache: None,
            gqa_kv_cache: None,
            swa_kv_cache: None,
            kv: Default::default(),
            fp8_decode: false, mtp_fp8_head: true, attention_plan_rows: None,
            kda_fp8: crate::families::glm5_flash::fp8::KdaFp8::Row128,
            kda_state: crate::families::glm5_flash::engine::KdaState::F32,
            head_format: crate::families::glm5_flash::head::GlmfHeadFormat::Fp8, target_head: None,
            draft_head: crate::shared::speculation::dflash::DraftHead::Exact,
            drafter_gib: 0.0,
            rtx_expert_layers: None,
            expert_swap_boundary: Default::default(),
            expert_prefill_on_card: Default::default(),
            usage_dir: None,
            deprecated_peer_expert_ranges: false,
            exchange_f32: false,
            attention_placement: "auto".into(),
            context_tokens: Some(262144),
            kv_decode_reserve_chunk: cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
            prefill_rows: 0, expert_usage: Some(false),
            prefill_waves: 0, prefill_span_rows: 0, decode_lanes: None,
            decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::AUTO, draft_length: None,
            index_cache: Some(crate::families::glm5_flash::engine::IndexCache::Keys),
            replay_records: Some(crate::cli::PlanReplayRecords::Own),
            concurrency: 8,
            tp2_dspark_experts: false,
            tp2_dflash: None,
            state_slots: None,
            mark_lanes: None,
            prefix_slots: None,
            host_cache_bytes: crate::shared::prefix::HostBudget::Auto,
            host_cache_placement: crate::shared::prefix::HostCachePlacementArg::Auto,
            kv_tier: crate::shared::prefix::KvTierModeArg::Off,
            engram_placement: crate::cli::EngramPlacementArg::Auto,
            engram_warm: false,
            media_cache_bytes: None,
            prefix_cache_entries: None,
            prefix_cache_mark_mib: None,
            prefix_draft: Default::default(),
            mimo_rings: 0,
            expert_input: crate::families::mimo_v2::engine::ExpertInput::Fp8,
            draft_sequences: None,
            draft_context_slots: None,
            decode_graphs: "on".into(),
            decode_graph_buckets: Default::default(),
            prefill_packing: Default::default(),
            physical_sms: None,
            mimo_draft_bf16: false,
            glm5_draft_bf16: false,
            mimo_expert_manifest: None,
            prefix_marks: crate::families::glm5_flash::prefix::PrefixMarks::Arena,
            native_mtp_layers: 3,
            workspace_manifest: None,
            ernie_draft_qualification: None,
            expert_aot_bundle: None,
            expert_aot_discover: None,
        }
    }

    fn original_view(snapshot: &std::path::Path) -> cuteafd_loader_placement::plan::checkpoint::CheckpointView {
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        CheckpointView::select(snapshot, CoreView::Original).unwrap()
    }

    #[test]
    fn v41_exl3_files_list_the_engram_source_for_its_coordinator_only() {
        use cuteafd_core::launch_settings::{V41_ENGRAM, V41_ENGRAM_REVISION};
        use cuteafd_loader_placement::plan::testing::{write_v41_engram_source, write_v41_exl3_hub, V41_EXL3_MAX};
        use cuteafd_loader_plan::plan::files::ReadRole;
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        let mut args = args(&snapshot, 2, false);
        (args.speculator, args.hf_home) = ("dspark".into(), Some(home.path().into()));
        let sources = |role: ReadRole, args: &PlanArgs| {
            let mut manifest = cuteafd_loader::plan::files::manifest_roles(&snapshot, &[role]).unwrap();
            attach_snapshots(&mut manifest, &[role], args, &original_view(&snapshot)).map(|()| manifest.additional_snapshots)
        };
        let coordinator = ReadRole::Coordinator { local_experts: false, speculator: true };
        assert!(sources(ReadRole::Spark { rank: 0, world: 2 }, &args).unwrap().is_empty());
        let [engram] = &sources(coordinator, &args).unwrap()[..] else { panic!("one Engram source") };
        assert_eq!((engram.repo_id.as_deref(), engram.revision.as_deref()), (Some(V41_ENGRAM), Some(V41_ENGRAM_REVISION)));
        let shards = engram.files.iter().filter(|file| file.path.ends_with(".safetensors")).map(|file| file.path.as_str()).collect::<Vec<_>>();
        assert_eq!(shards, ["model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"]);

        // A config names another source once; its revision is not the default model's.
        let v41 = &cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::SOURCE;
        let configured = |text: &str| configured_engram(v41, &args, &text.lines().filter_map(|line| line.split_once('='))
            .map(|(key, value)| (key.to_owned(), value.to_owned())).collect());
        assert_eq!(configured("ENGRAM_MODEL_ID=\nENGRAM_MODEL_REVISION=").unwrap(), None);
        let pinned = home.path().join(format!("hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/{V41_ENGRAM_REVISION}"));
        assert_eq!(configured(&format!("ENGRAM_MODEL_ID={V41_ENGRAM}")).unwrap(), Some(pinned));
        let other = home.path().join("hub/models--someone--engram/snapshots/abc");
        write_v41_engram_source(&other);
        assert_eq!(configured("ENGRAM_MODEL_ID=someone/engram\nENGRAM_MODEL_REVISION=abc").unwrap(), Some(other.clone()));
        let error = format!("{:#}", configured("ENGRAM_MODEL_REVISION=def").unwrap_err());
        assert!(error.contains(&format!("{V41_ENGRAM}@def is not downloaded")), "{error}");
        args.engram_snapshot = Some(other);
        assert_eq!(sources(coordinator, &args).unwrap()[0].repo_id.as_deref(), Some("someone/engram"));

        // A Spark host needs no source, whatever its config names.
        let config = home.path().join("launch.env");
        std::fs::write(&config, "ENGRAM_MODEL_ID=someone/absent\n").unwrap();
        (args.engram_snapshot, args.config) = (None, Some(config));
        assert!(sources(ReadRole::Spark { rank: 0, world: 2 }, &args).unwrap().is_empty());
        let error = format!("{:#}", sources(coordinator, &args).unwrap_err());
        assert!(error.contains("someone/absent is not downloaded"), "{error}");

        // `--hf-home` holds the default source of a checkpoint outside any hub cache.
        let local = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_v41_full_exl3_snapshot(local.path(), V41_EXL3_MAX);
        args.config = None;
        let pinned = engram_source(&args, &original_view(local.path())).unwrap().unwrap();
        assert!(pinned.starts_with(home.path()) && pinned.ends_with(V41_ENGRAM_REVISION), "{}", pinned.display());
        args.hf_home = None;
        assert_eq!(engram_source(&args, &original_view(local.path())).unwrap(), None);
    }

    #[test]
    fn hy4_flash_takes_the_same_settings_with_its_own_default() {
        use cuteafd_core::launch_settings::{HY4_FLASH_ENGRAM, HY4_FLASH_ENGRAM_REVISION};
        use cuteafd_loader_hy4::families::hy4_flash::{engram_remote::test_fixture::{hy4_config_with_primes,
            write_hy4_fp8_engram_source, LAYER_PRIMES}, second_source::SOURCE};
        assert_eq!((SOURCE.model, SOURCE.revision), (HY4_FLASH_ENGRAM, HY4_FLASH_ENGRAM_REVISION));
        let home = tempfile::tempdir().unwrap();
        let snapshot = home.path().join("hub/models--someone--hy4/snapshots/abc");
        std::fs::create_dir_all(&snapshot).unwrap();
        write_hy4_fp8_engram_source(&snapshot, &hy4_config_with_primes(&LAYER_PRIMES), 1, &[]).unwrap();
        let mut args = args(&snapshot, 0, false);
        args.hf_home = Some(home.path().into());
        // A checkpoint with FP8 tables needs no source, and one named for it is refused.
        let view = original_view(&snapshot);
        assert_eq!(engram_source(&args, &view).unwrap(), None);
        assert!(with_engram_source(&args, view.clone()).unwrap().companion().is_none());
        args.engram_snapshot = Some(snapshot.clone());
        let error = with_engram_source(&args, view.clone()).unwrap_err().to_string();
        args.engram_snapshot = None;
        assert!(error.contains("takes no separate Engram tables; unset ENGRAM_MODEL_ID"), "{error}");
        // The settings resolve against Hy4-flash's default, not V4.1's.
        let config = home.path().join("launch.env");
        args.config = Some(config.clone());
        std::fs::write(&config, "ENGRAM_MODEL_ID=someone/hy4\nENGRAM_MODEL_REVISION=abc\n").unwrap();
        assert_eq!(engram_source(&args, &view).unwrap(), Some(snapshot));
        std::fs::write(&config, "ENGRAM_MODEL_REVISION=def\n").unwrap();
        let error = format!("{:#}", engram_source(&args, &view).unwrap_err());
        assert!(error.contains(&format!("{HY4_FLASH_ENGRAM}@def is not downloaded")), "{error}");
        // The plan's vision policy decides about the source's tower, as serving's does.
        use cuteafd_loader_hy4::families::hy4_flash::second_source::test_fixture::{package, source, tower_shapes, Vit};
        let (dir, broken) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        package(dir.path(), Vit::Encoded);
        source(broken.path(), &tower_shapes()[1..]);
        args.engram_snapshot = Some(broken.path().into());
        args.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        assert!(with_engram_source(&args, original_view(dir.path())).unwrap().companion().is_some());
        args.vision = cuteafd_loader_plan::plan::MediaMode::Auto;
        assert!(format!("{:#}", with_engram_source(&args, original_view(dir.path())).unwrap_err()).contains("vit.* tensors"));
    }

    #[test]
    fn standalone_repos_are_inventory_only_when_the_host_runs_that_role() {
        use cuteafd_loader::plan::files::manifest_roles;
        use cuteafd_loader_plan::plan::files::ReadRole;
        let main = tempfile::tempdir().unwrap();
        write_snapshot(main.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let draft = tempfile::tempdir().unwrap();
        write_snapshot(draft.path(), &serde_json::json!({"model_type":"external_drafter"}),
            &[cuteafd_loader_placement::plan::testing::t("draft.weight", "BF16", &[2])], None);
        let mut args = args(main.path(), 4, false);
        args.drafter_snapshot = Some(draft.path().into());
        let spark = ReadRole::Spark { rank: 0, world: 4 };
        let mut manifest = manifest_roles(main.path(), &[spark]).unwrap();
        attach_snapshots(&mut manifest, &[spark], &args, &original_view(main.path())).unwrap();
        assert!(manifest.additional_snapshots.is_empty());
        let coordinator = ReadRole::Coordinator { local_experts: false, speculator: true };
        let mut manifest = manifest_roles(main.path(), &[coordinator]).unwrap();
        attach_snapshots(&mut manifest, &[coordinator], &args, &original_view(main.path())).unwrap();
        assert_eq!(manifest.additional_snapshots.len(), 1);
        assert!(manifest.additional_snapshots[0].files.iter().any(|f| f.path == "model-00001-of-00001.safetensors"));
    }

    #[test]
    fn mimo_external_drafter_is_owned_only_by_dflash2() {
        let snapshot = tempfile::tempdir().unwrap();
        write_snapshot(snapshot.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        // A bad bundled config must be irrelevant to both off and native MTP.
        std::fs::create_dir(snapshot.path().join("dflash")).unwrap();
        std::fs::write(snapshot.path().join("dflash/config.json"), "{}").unwrap();
        std::fs::write(snapshot.path().join("dflash/dflash_draft_model.safetensors"), "").unwrap();
        for speculator in ["off", "mtp", "dflash2"] {
            let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions {
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), native_mtp_layers: 0,
                host_cache_bytes: Some(0), ..Default::default() };
            resolve_mimo_drafter(&mut layout, speculator);
            assert_eq!(layout.mimo_drafter_disabled, speculator != "dflash2");
            let report = plan(snapshot.path(), &cuteafd_loader_plan::plan::PlanOptions {
                layout: Some(layout), placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 },
                ..Default::default() }).unwrap();
            if speculator == "dflash2" {
                assert!(!report.placement_supported, "the selected drafter's invalid geometry must refuse");
            } else {
                assert!(report.placement_supported, "{speculator}: {:?}", report.hints);
                assert!(!report.memory_layout.unwrap().devices[0].items.iter()
                    .any(|item| item.category == cuteafd_core::memory_layout::Category::Drafter));
            }
        }
    }

    #[test]
    fn kimi_tp2_dflash_config_preserves_explicit_cli_false() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &kimi_k3_config(), &[t("unused.weight", "BF16", &[2])], None);
        let config = target.path().join("pair.config");
        std::fs::write(&config, "SPECULATOR=off\nTP2_DFLASH=on\nVISION=off\nAUDIO=off\n").unwrap();
        let mut input = args(target.path(), 6, false);
        input.config = Some(config.clone());
        assert_eq!(file_args(input.clone(), target.path()).unwrap().tp2_dflash, Some(true));
        input.tp2_dflash = Some(false);
        assert_eq!(file_args(input.clone(), target.path()).unwrap().tp2_dflash, Some(false));
        std::fs::write(&config, "SPECULATOR=off\nTP2_DFLASH=auto\nVISION=off\nAUDIO=off\n").unwrap();
        assert!(file_args(input, target.path()).is_err());
    }

    #[test]
    fn minimax_speculator_defaults_on_for_every_placement_and_preserves_off() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let target = tempfile::tempdir().unwrap();
        for gpus in [1, 2] {
            for placement in ["auto", "heads", "layers"] {
                for configured in [None, Some("auto"), Some("off"), Some("dspark")] {
                    for explicit in ["auto", "off", "dspark"] {
                        let mut input = args(target.path(), 4, false);
                        input.rtx = gpus;
                        input.attention_placement = placement.into();
                        input.speculator = explicit.into();
                        let cfg = configured.map(|mode| ("SPECULATOR".into(), mode.into()))
                            .into_iter().collect();
                        resolve_speculator(&mut input, target.path(), "minimax_m3", &cfg).unwrap();
                        let enabled = explicit != "off" && !(explicit == "auto" && configured == Some("off"));
                        assert_eq!(input.speculator, if enabled { "dspark" } else { "off" });
                        assert_eq!(DraftOwnership::selected("minimax_m3", &input.speculator),
                            if enabled { DraftOwnership::BundledDspark } else { DraftOwnership::None });
                        input.no_speculator = true;
                        resolve_speculator(&mut input, target.path(), "minimax_m3", &cfg).unwrap();
                        assert_eq!(input.speculator, "off");
                    }
                }
            }
        }
    }

    #[test]
    fn muse_speculator_policy_defaults_to_dflash2_and_honors_off() {
        let target = tempfile::tempdir().unwrap();
        let draft = tempfile::tempdir().unwrap();
        let cfg = std::collections::BTreeMap::new();
        let mut automatic = args(target.path(), 4, false);
        resolve_speculator(&mut automatic, target.path(), "muse_spark", &cfg).unwrap();
        assert_eq!(automatic.speculator, "dflash2");
        automatic = args(target.path(), 4, false);
        automatic.drafter_snapshot = Some(draft.path().into());
        resolve_speculator(&mut automatic, target.path(), "muse_spark", &cfg).unwrap();
        assert_eq!(automatic.speculator, "dflash2");
        for mode in ["off", "dflash2", "mtp", "dspark"] {
            let mut explicit = args(target.path(), 4, false);
            explicit.speculator = mode.into();
            let resolved = resolve_speculator(&mut explicit, target.path(), "muse_spark", &cfg);
            assert_eq!(resolved.is_ok(), matches!(mode, "off" | "dflash2"), "{mode}");
        }
        let mut disabled = automatic.clone();
        disabled.no_speculator = true;
        assert!(resolve_speculator(&mut disabled, target.path(), "muse_spark", &cfg).is_err());
        disabled.drafter_snapshot = None;
        resolve_speculator(&mut disabled, target.path(), "muse_spark", &cfg).unwrap();
        assert_eq!(disabled.speculator, "off");
    }

    #[test]
    fn muse_launch_config_resolves_both_pinned_drafters() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &muse_spark_config(), &[t("unused.weight", "BF16", &[2])], None);
        let home = tempfile::tempdir().unwrap();
        for (model, revision) in [
            ("RadixArk/Muse-Spark-Open-DFlash2", "46c90f412549c472941a68382d91a99e5e6372a0"),
            ("nvidia/Muse-Spark-Open-816B-A42B-DFlash2", "22e2669e4c60689f9bff0749a34d9d8e59ce7cd6"),
        ] {
            let draft = cuteafd_loader_io::model_cache_dir(home.path(), model).join("snapshots").join(revision);
            std::fs::create_dir_all(&draft).unwrap();
            std::fs::write(draft.join("config.json"), "{}").unwrap();
            let config = target.path().join("pair.config");
            std::fs::write(&config, format!("SPECULATOR=dflash2\nSPECULATOR_MODEL_ID={model}\nSPECULATOR_MODEL_REVISION={revision}\nVISION=off\nAUDIO=off\n")).unwrap();
            let mut input = args(target.path(), 4, false);
            input.config = Some(config);
            input.hf_home = Some(home.path().into());
            let resolved = file_args(input, target.path()).unwrap();
            assert_eq!(resolved.speculator, "dflash2");
            assert_eq!(resolved.drafter_snapshot.as_deref(), Some(draft.as_path()));
        }
    }

    /// Finding the drafter, or the native MTP weights, takes nothing that the plan has not read by then (#1691).
    #[test]
    fn a_plan_opens_its_package_once() {
        use cuteafd_loader::plan::testing::*;
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{tiny_params_json, write_real_package_ragged_nemochonk_snapshot};
        use cuteafd_loader_placement::plan::checkpoint::view::times_opened;
        let (muse, home) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        write_snapshot(muse.path(), &muse_spark_config(), &[t("unused.weight", "BF16", &[2])], None);
        let drafter = cuteafd_loader_io::model_cache_dir(home.path(), "nvidia/Muse-Spark-Open-816B-A42B-DFlash2")
            .join("snapshots/22e2669e4c60689f9bff0749a34d9d8e59ce7cd6");
        std::fs::create_dir_all(&drafter).unwrap();
        std::fs::write(drafter.join("config.json"), "{}").unwrap();
        let nemochonk = tempfile::tempdir().unwrap();
        write_real_package_ragged_nemochonk_snapshot(
            nemochonk.path(),
            &tiny_params_json(),
            &|_sub_opt, e, full_blocks| if e % 2 == 0 { full_blocks - 1 } else { full_blocks },
            true,
            true,
            false,
            &|_| {},
        );
        for (what, snapshot, speculator) in [("an external drafter", muse.path(), "dflash2"), ("native MTP", nemochonk.path(), "mtp")] {
            let mut input = args(snapshot, 4, false);
            (input.layout, input.speculator, input.hf_home) = (true, speculator.into(), Some(home.path().into()));
            run_plan(input).unwrap();
            assert_eq!(times_opened(snapshot), 1, "{what}");
        }
    }

    #[test]
    fn muse_default_resolves_the_measured_nvidia_revision_not_main() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &muse_spark_config(), &[t("unused.weight", "BF16", &[2])], None);
        let home = tempfile::tempdir().unwrap();
        let model = "nvidia/Muse-Spark-Open-816B-A42B-DFlash2";
        let revision = "22e2669e4c60689f9bff0749a34d9d8e59ce7cd6";
        let cache = cuteafd_loader_io::model_cache_dir(home.path(), model);
        for rev in [revision, "unqualified-main"] {
            let draft = cache.join("snapshots").join(rev);
            std::fs::create_dir_all(&draft).unwrap();
            std::fs::write(draft.join("config.json"), "{}").unwrap();
        }
        std::fs::create_dir_all(cache.join("refs")).unwrap();
        std::fs::write(cache.join("refs/main"), "unqualified-main").unwrap();
        let mut input = args(target.path(), 4, false);
        input.hf_home = Some(home.path().into());
        let resolved = file_args(input.clone(), target.path()).unwrap();
        assert_eq!(resolved.speculator, "dflash2");
        assert_eq!(resolved.drafter_snapshot, Some(cache.join("snapshots").join(revision)));
        input.no_speculator = true;
        let disabled = file_args(input, target.path()).unwrap();
        assert_eq!(disabled.speculator, "off");
        assert!(disabled.drafter_snapshot.is_none());
    }

    /// #530 (TJ #210): with no speculator chosen, Ergo plans the pinned Amazon-FMR/Ergo-dspark
    /// revision the cards ran, never the cache's main ref; `--no-speculator` opts out.
    #[test]
    fn ergo_default_resolves_the_pinned_dspark_revision_not_main() {
        let target = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(target.path());
        let home = tempfile::tempdir().unwrap();
        let (model, revision) = (cuteafd_loader_ergo::families::ergo::DSPARK_MODEL, cuteafd_loader_ergo::families::ergo::DSPARK_REVISION);
        assert_default_dspark_is_pinned(target.path(), home.path(), model, revision);
    }

    /// The same for Ling-3.3 (#1396), from the FP8 original and from a FITQ 2.0 package.
    #[test]
    fn ling33_default_resolves_the_pinned_dspark_revision_not_main() {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_ling33::families::ling33::draft::{MODEL, REVISION};
        let (original, package) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        testing::write_ling33_official_snapshot(original.path());
        testing::write_ling33_stock_package(package.path(), testing::ling33_dense_code_4bpw, testing::ling33_expert_code_4bpw, |_| {});
        for target in [original, package] {
            let home = tempfile::tempdir().unwrap();
            let mut input = args(target.path(), 2, false);
            input.hf_home = Some(home.path().into());
            // Without the checkpoint there is no plan, and no quiet start without a drafter.
            let missing = format!("{:#}", file_args(input, target.path()).unwrap_err());
            assert!(missing.contains(&format!("run `nest hf download {MODEL} --revision {REVISION}` or set SPECULATOR=off")), "{missing}");
            assert_default_dspark_is_pinned(target.path(), home.path(), MODEL, REVISION);
        }
    }

    fn assert_default_dspark_is_pinned(target: &std::path::Path, home: &std::path::Path, model: &str, revision: &str) {
        let cache = cuteafd_loader_io::model_cache_dir(home, model);
        for rev in [revision, "unqualified-main"] {
            let draft = cache.join("snapshots").join(rev);
            std::fs::create_dir_all(&draft).unwrap();
            std::fs::write(draft.join("config.json"), "{}").unwrap();
        }
        std::fs::create_dir_all(cache.join("refs")).unwrap();
        std::fs::write(cache.join("refs/main"), "unqualified-main").unwrap();
        let mut input = args(target, 6, false);
        input.hf_home = Some(home.into());
        let resolved = file_args(input.clone(), target).unwrap();
        assert_eq!(resolved.speculator, "dspark");
        assert_eq!(resolved.drafter_snapshot, Some(cache.join("snapshots").join(revision)));
        input.no_speculator = true;
        let disabled = file_args(input, target).unwrap();
        assert_eq!(disabled.speculator, "off");
        assert!(disabled.drafter_snapshot.is_none());
    }

    #[test]
    #[ignore = "requires the exact hardware pair configs and downloaded snapshots"]
    fn muse_exact_pair_configs_use_the_real_snapshot_resolver() {
        let configs = std::env::var_os("CUTEAFD_MUSE_PAIR_CONFIGS")
            .expect("set CUTEAFD_MUSE_PAIR_CONFIGS to the two exact config paths separated by colon");
        let configs = std::env::split_paths(&configs).collect::<Vec<_>>();
        assert_eq!(configs.len(), 2);
        for config in configs {
            let cfg = launch_config(Some(&config)).unwrap();
            let home = default_hf_home();
            let target = resolve_snapshot_at_revision(&cfg["MODEL_ID"], Some(&home), Some(&cfg["MODEL_REVISION"]))
                .unwrap().snapshot_path.unwrap();
            let mut input = args(&target, 4, false);
            input.config = Some(config.clone());
            let resolved = file_args(input, &target).unwrap();
            assert_eq!(resolved.speculator, "dflash2", "{}", config.display());
            let draft = resolve_snapshot_at_revision(&cfg["SPECULATOR_MODEL_ID"], Some(&home),
                Some(&cfg["SPECULATOR_MODEL_REVISION"])).unwrap().snapshot_path.unwrap();
            assert_eq!(resolved.drafter_snapshot.as_deref(), Some(draft.as_path()), "{}", config.display());
        }
    }

    #[test]
    fn qwen_recursive_depth_default_and_overrides_are_resolved_once() {
        let root = tempfile::tempdir().unwrap();
        for (mode, explicit, configured, expected) in [
            ("auto", None, None, 3), ("mtp", None, None, 3), ("off", None, None, 0),
            ("auto", None, Some(2), 2), ("mtp", Some(4), Some(2), 4)] {
            let mut request = args(root.path(), 2, false);
            request.speculator = mode.into();
            if let Some(depth) = explicit {
                request.native_mtp_layers = depth;
                request.explicit_settings.insert("native_mtp_layers".into());
            }
            let cfg = configured.map(|depth: usize| [("SPECULATOR_DEPTH".into(), depth.to_string())].into()).unwrap_or_default();
            let resolved = resolve_settings(&mut request, "qwen4", &cfg).unwrap();
            assert_eq!(request.native_mtp_layers, expected);
            assert_eq!(resolved["native_mtp_layers"].value, serde_json::json!(expected));
        }
    }

    #[test]
    fn qwen_speculator_auto_is_deferred_but_overrides_and_file_owners_are_explicit() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        let config = qwen4_config(4);
        write_snapshot(target.path(), &config, &[t("mtp.layers.0.enorm.weight", "BF16", &[2560])], None);
        for (selected, configured, disabled, expected) in [
            ("auto", None, false, "auto"),
            ("auto", Some("auto"), false, "auto"),
            ("auto", Some("mtp"), false, "mtp"),
            ("auto", Some("off"), false, "off"),
            ("mtp", Some("off"), false, "mtp"),
            ("off", Some("mtp"), false, "off"),
            ("auto", None, true, "off"),
        ] {
            let mut request = args(target.path(), 2, false);
            request.speculator = selected.into();
            request.no_speculator = disabled;
            let cfg = configured.map(|value| std::collections::BTreeMap::from([("SPECULATOR".into(), value.into())]))
                .unwrap_or_default();
            resolve_speculator(&mut request, target.path(), "qwen4", &cfg).unwrap();
            assert_eq!(request.speculator, expected);
        }
        let files = file_args(args(target.path(), 2, false), target.path()).unwrap();
        assert_eq!(files.speculator, "mtp", "file inventory retains MTP's checkpoint superset");
        let mut off = args(target.path(), 2, false);
        off.speculator = "off".into();
        assert_eq!(file_args(off, target.path()).unwrap().speculator, "off");
    }

    fn qwen4_moe_fp8_config() -> serde_json::Value {
        let mut cfg: serde_json::Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap();
        let fp8: serde_json::Value = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json")).unwrap();
        cfg["vision_config"] = fp8["vision_config"].clone();
        cfg["quantization_config"] = fp8["quantization_config"].clone();
        cfg
    }

    #[test]
    fn qwen4_moe_mc_mtp_requires_explicit_opt_in_on_gate_a_layout() {
        let target = tempfile::tempdir().unwrap();
        for (publication, auto) in [("fp8", "mtp"), ("exl3", "off"), ("bf16", "off")] {
            let mut config = qwen4_moe_fp8_config();
            if publication == "bf16" {
                config.as_object_mut().unwrap().remove("quantization_config");
            } else if publication == "exl3" {
                config["quantization_config"] = serde_json::json!({"quant_method": "exl3", "codebook": "mcg"});
            }
            std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
            for (cli, setting, disabled, expected) in [
                ("auto", None, false, auto), ("auto", Some("auto"), false, auto),
                ("auto", Some("mtp"), false, "mtp"), ("mtp", None, false, "mtp"),
                ("auto", Some("off"), false, "off"), ("off", None, false, "off"),
                ("auto", None, true, "off"),
            ] {
                let mut request = args(target.path(), 0, false);
                request.rtx = 1;
                request.spark_ranks = Some(0);
                request.no_speculator = disabled;
                request.speculator = cli.into();
                let cfg = setting.map(|v| std::collections::BTreeMap::from([("SPECULATOR".into(), v.into())]))
                    .unwrap_or_default();
                resolve_speculator(&mut request, target.path(), "qwen4_moe", &cfg).unwrap();
                assert_eq!(request.speculator, expected, "{publication} {cli} {setting:?}");
                assert_eq!(request.native_mtp_layers, if expected == "mtp" { 3 } else { 0 });
            }
        }
    }

    #[test]
    fn qwen4_moe_auto_speculator_follows_checkpoint_mtp_layers_on_qualified_layouts() {
        let fixture: serde_json::Value = qwen4_moe_fp8_config();
        // Two MTP layers are refused by the Qwen4 MoE planner/loader, so auto falls back to off;
        // explicit mtp keeps the planner's existing validation (resolution alone does not refuse it).
        for mtp_layers in [1, 0, 2] {
            let target = tempfile::tempdir().unwrap();
            let mut config = fixture.clone();
            config["text_config"]["mtp_num_hidden_layers"] = mtp_layers.into();
            std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
            for (selected, configured, expected_with_mtp) in [
                ("auto", None, "mtp"),
                ("auto", Some("auto"), "mtp"),
                ("auto", Some("off"), "off"),
                ("off", None, "off"),
                ("mtp", None, "mtp"),
            ] {
                let mut request = args(target.path(), 0, false);
                request.rtx = 1;
                request.speculator = selected.into();
                let cfg = configured.map(|value| std::collections::BTreeMap::from([("SPECULATOR".into(), value.into())]))
                    .unwrap_or_default();
                resolve_speculator(&mut request, target.path(), "qwen4_moe", &cfg).unwrap();
                let expected = if mtp_layers != 1 && selected == "auto" { "off" } else { expected_with_mtp };
                assert_eq!(request.speculator, expected, "mtp_layers={mtp_layers} selected={selected} config={configured:?}");
                assert_eq!(request.native_mtp_layers, if expected == "mtp" { 3 } else { 0 });
            }
        }
    }

    #[test]
    fn drafter_checkpoint_keys_never_select_the_speculator() {
        // run-family picks the speculator from SPECULATOR alone (#595): neither the drafter
        // checkpoint key nor the removed DRAFT_MODEL_ID spelling turns Qwen4 MoE auto into DFlash2.
        let target = tempfile::tempdir().unwrap();
        let mut config: serde_json::Value = qwen4_moe_fp8_config();
        config["text_config"]["mtp_num_hidden_layers"] = 1.into();
        std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
        for key in ["SPECULATOR_MODEL_ID", "DRAFT_MODEL_ID"] {
            let mut request = args(target.path(), 0, false);
            request.rtx = 1;
            request.speculator = "auto".into();
            let cfg = std::collections::BTreeMap::from([(key.into(), "test/drafter".into())]);
            resolve_speculator(&mut request, target.path(), "qwen4_moe", &cfg).unwrap();
            assert_eq!(request.speculator, "mtp", "{key}");
        }
    }

    #[test]
    fn qwen4_moe_compact_multi_wave_prefill_keeps_mc_auto_off() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::{placement::OnboardSetting, plan::checkpoint::CoreView};
        use cuteafd_loader_plan::plan::MediaMode;
        let target = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(target.path(), "mul1", 4);
        // The launch ID deliberately claims native FP8. Even the converted FP8
        // core keeps EXL3 experts. #736 binds each prefill unit, never the span.
        for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact, CoreView::Fp8Compact] {
            for (rtx, sparks) in [(1, 0), (2, 0), (1, 1)] {
                let mut request = args(target.path(), sparks, false);
                request.attention.core_view = view;
                request.rtx = rtx;
                request.rtx_expert_layers = Some(OnboardSetting::Layers(0));
                request.checkpoint_model_id = Some("Qwen/Qwen4-35B-A3B-FP8".into());
                request.decode_graphs = "off".into();
                request.vision = MediaMode::Off;
                request.audio = MediaMode::Off;
                request.kv.qwen = cuteafd_core::GqaRowServingLayout::Fp8;
                request.prefill_rows = 2752;
                request.prefill_waves = 3;
                request.prefill_span_rows = 8256;
                resolve_speculator(&mut request, target.path(), "qwen4_moe", &Default::default())?;
                assert_eq!(request.speculator, "off", "{view} {rtx} RTX {sparks} Sparks");
                assert_eq!(request.native_mtp_layers, 0);
                let layout = options(&request)?.layout.unwrap();
                assert_eq!((layout.prefill_rows, layout.prefill_waves, layout.prefill_span_rows), (2752, 3, Some(8256)));
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_auto_drafter_is_scoped_to_qualified_layouts() {
        let target = tempfile::tempdir().unwrap();
        let path = target.path().join("config.json");
        let mut config = qwen4_moe_fp8_config();
        std::fs::write(&path, config.to_string()).unwrap();
        // (rtx, exact Spark ranks, available Sparks, header-only range) -> auto result.
        // Preserve Gate A and explicit MTP outside the #557 FP8 configurations.
        for (rtx, ranks, available, range, expected) in [
            (1, Some(0), 6, false, "mtp"),
            (1, None, 0, false, "mtp"),
            (2, Some(0), 6, false, "off"),
            (1, Some(6), 6, false, "off"),
            (1, Some(1), 6, false, "off"),
            (1, None, 6, false, "off"),
            (2, Some(6), 6, false, "off"),
            (1, Some(0), 6, true, "off"),
        ] {
            let mut auto = args(target.path(), 0, false);
            (auto.rtx, auto.spark_ranks, auto.available_sparks, auto.spark_range) = (rtx, ranks, available, range);
            auto.speculator = "auto".into();
            resolve_speculator(&mut auto, target.path(), "qwen4_moe", &Default::default()).unwrap();
            assert_eq!(auto.speculator, expected, "rtx={rtx} ranks={ranks:?} available={available} range={range}");
            assert_eq!(auto.native_mtp_layers, if expected == "mtp" { 3 } else { 0 });
            let mut explicit = args(target.path(), 0, false);
            (explicit.rtx, explicit.spark_ranks, explicit.available_sparks, explicit.spark_range) = (rtx, ranks, available, range);
            explicit.speculator = "mtp".into();
            resolve_speculator(&mut explicit, target.path(), "qwen4_moe", &Default::default()).unwrap();
            assert_eq!(explicit.speculator, "mtp", "explicit SPECULATOR=mtp is not layout-scoped");
        }

        use cuteafd_loader_placement::placement::OnboardSetting;
        use cuteafd_loader_plan::plan::MediaMode;
        let mut fp8 = args(target.path(), 0, false);
        fp8.speculator = "auto".into();
        fp8.checkpoint_model_id = Some("Qwen/Qwen4-35B-A3B-FP8".into());
        fp8.decode_graphs = "off".into();
        fp8.vision = MediaMode::Off;
        fp8.audio = MediaMode::Off;
        fp8.kv.qwen = cuteafd_core::GqaRowServingLayout::Fp8;
        fp8.rtx = 2;
        let check = |mut request: PlanArgs, expected: &str| {
            resolve_speculator(&mut request, target.path(), "qwen4_moe", &Default::default()).unwrap();
            assert_eq!(request.speculator, expected);
            assert_eq!(request.native_mtp_layers, if expected == "mtp" { 3 } else { 0 });
        };
        // Local Gate A permits row KV formats. Neither ordinary nor rotated
        // BMS pages can accompany native speculation, even on the FP8 publication.
        use cuteafd_core::GqaRowServingLayout as Kv;
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
            let mut local = fp8.clone();
            local.rtx = 1;
            local.kv.qwen = kv;
            check(local, "mtp");
        }
        check(fp8.clone(), "mtp");
        check(PlanArgs { spark_ranks: None, available_sparks: 0, ..fp8.clone() }, "mtp");
        check(PlanArgs { spark_ranks: None, available_sparks: 6, ..fp8.clone() }, "off");
        let mut bf16 = fp8.clone();
        bf16.kv.qwen = cuteafd_core::GqaRowServingLayout::Bf16;
        check(bf16, "off");
        fp8.rtx = 1;
        fp8.rtx_expert_layers = Some(OnboardSetting::Layers(0));
        use cuteafd_loader_qwen4::families::qwen4::draft_prefix::{MODEL_ID, REVISION};
        let home = tempfile::tempdir().unwrap();
        fp8.hf_home = Some(home.path().to_path_buf());
        fp8.spark_ranks = Some(1);
        let err = resolve_speculator(&mut fp8.clone(), target.path(), "qwen4_moe", &Default::default()).unwrap_err();
        assert!(err.to_string().contains("nest hf download"));
        let pinned = home.path().join("hub").join(format!("models--{}", MODEL_ID.replace('/', "--")))
            .join("snapshots").join(REVISION);
        std::fs::create_dir_all(&pinned).unwrap();
        std::fs::write(pinned.join("config.json"), include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json")).unwrap();
        for ranks in 1..=6 {
            fp8.spark_ranks = Some(ranks);
            check(fp8.clone(), if ranks == 1 { "dflash2" } else { "mtp" });
            check(PlanArgs { speculator: "mtp".into(), ..fp8.clone() }, "mtp");
            for kv in [Kv::I4m, Kv::I8I4m, Kv::I4mr, Kv::I8I4mr] {
                let mut bms = fp8.clone();
                bms.kv.qwen = kv;
                check(bms, "off");
            }
        }
        check(PlanArgs { rtx: 2, ..fp8.clone() }, "off");
        check(PlanArgs { spark_ranks: Some(7), ..fp8.clone() }, "off");
        check(PlanArgs { spark_ranks: None, available_sparks: 6, ..fp8.clone() }, "off");
        check(PlanArgs { spark_range: true, ..fp8.clone() }, "off");
        check(PlanArgs { rtx_expert_layers: None, ..fp8.clone() }, "off");
        check(PlanArgs { rtx_expert_layers: Some(OnboardSetting::Layers(1)), ..fp8.clone() }, "off");
        check(PlanArgs { checkpoint_model_id: None, ..fp8.clone() }, "off");
        check(PlanArgs { decode_graphs: "on".into(), ..fp8.clone() }, "off");
        check(PlanArgs { audio: MediaMode::Auto, ..fp8.clone() }, "off");
        check(PlanArgs { vision: MediaMode::Auto, ..fp8.clone() }, "off");
        check(PlanArgs { speculator: "off".into(), ..fp8.clone() }, "off");

        // A valid FP8 quantization declaration alone does not attest geometry.
        let mut wrong = config.clone();
        wrong["text_config"]["hidden_size"] = 4096.into();
        std::fs::write(&path, wrong.to_string()).unwrap();
        check(fp8.clone(), "off");
        check(PlanArgs { rtx: 2, spark_ranks: Some(0), ..fp8.clone() }, "off");

        // The FP8 ID cannot override MC EXL3 or unquantized BF16 checkpoint metadata.
        for quant in [serde_json::json!({"quant_method": "exl3"}), serde_json::Value::Null] {
            config["quantization_config"] = quant;
            std::fs::write(&path, config.to_string()).unwrap();
            check(fp8.clone(), "off");
            check(PlanArgs { spark_ranks: Some(0), ..fp8.clone() }, "off");
            check(PlanArgs { rtx: 2, spark_ranks: Some(0), ..fp8.clone() }, "off");
        }
    }

    #[test]
    fn qwen4_moe_bms_auto_dflash2_is_scoped_to_local_layouts() {
        let target = tempfile::tempdir().unwrap();
        std::fs::write(target.path().join("config.json"), qwen4_moe_fp8_config().to_string()).unwrap();
        // #788: On BMS KV caches (i4m, i8:i4m, i4mr), SPECULATOR=auto resolves to dflash2 on the
        // qualified 0-Spark layouts (1..=2 RTX, 0 Sparks) and refuses cleanly when the pinned
        // drafter is missing (never silently degrading to off or selecting native MTP); Spark-expert
        // BMS layouts (1..=8 Sparks) keep SPECULATOR=auto -> off until qualified on hardware while
        // explicit SPECULATOR=dflash2 stays accepted across 1..=2 RTX and 0..=8 Sparks and explicit
        // mtp stays refused.
        let empty_hf = tempfile::tempdir().unwrap();
        let seeded_hf = tempfile::tempdir().unwrap();
        let pinned_dir = seeded_hf.path()
            .join("hub")
            .join(format!("models--{}", cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID.replace('/', "--")))
            .join("snapshots")
            .join(cuteafd_loader_qwen4::families::qwen4::draft_prefix::REVISION);
        std::fs::create_dir_all(&pinned_dir).unwrap();
        std::fs::write(
            pinned_dir.join("config.json"),
            include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
        ).unwrap();

        for kv in [
            cuteafd_core::GqaRowServingLayout::I4m,
            cuteafd_core::GqaRowServingLayout::I8I4m,
            cuteafd_core::GqaRowServingLayout::I4mr,
            cuteafd_core::GqaRowServingLayout::I8I4mr,
        ] {
            for (rtx, ranks, auto_qualified) in [
                (1, Some(0), true),
                (2, Some(0), true),
                (1, Some(1), false),
                (1, Some(8), false),
                (2, Some(4), false),
            ] {
                // With DFlash2 drafter installed in HF_HOME: 0-Spark -> dflash2, Sparks -> off.
                let mut auto_with = args(target.path(), 0, false);
                (auto_with.rtx, auto_with.spark_ranks, auto_with.available_sparks) = (rtx, ranks, ranks.unwrap_or(0));
                auto_with.hf_home = Some(seeded_hf.path().to_path_buf());
                auto_with.kv.qwen = kv;
                auto_with.speculator = "auto".into();
                resolve_speculator(&mut auto_with, target.path(), "qwen4_moe", &Default::default()).unwrap();
                let expected_auto = if auto_qualified { "dflash2" } else { "off" };
                assert_eq!(auto_with.speculator, expected_auto,
                    "BMS auto with installed DFlash2: kv={kv:?} rtx={rtx} ranks={ranks:?}");
                assert_eq!(auto_with.native_mtp_layers, 0);

                // Without DFlash2 drafter (native-MTP-only checkpoint): qualified 0-Spark layouts
                // refuse clearly with download instructions; Spark layouts resolve off (never MTP).
                let mut auto_without = args(target.path(), 0, false);
                (auto_without.rtx, auto_without.spark_ranks, auto_without.available_sparks) = (rtx, ranks, ranks.unwrap_or(0));
                auto_without.hf_home = Some(empty_hf.path().to_path_buf());
                auto_without.kv.qwen = kv;
                auto_without.speculator = "auto".into();
                if auto_qualified {
                    let err = resolve_speculator(&mut auto_without, target.path(), "qwen4_moe", &Default::default()).unwrap_err();
                    let msg = format!("{err:#}");
                    assert!(
                        msg.contains(cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID)
                            && msg.contains(cuteafd_loader_qwen4::families::qwen4::draft_prefix::REVISION)
                            && msg.contains("nest hf download")
                            && msg.contains("SPECULATOR=off"),
                        "missing pinned drafter on qualified BMS layout must refuse clearly: kv={kv:?} rtx={rtx} err={msg}",
                    );
                } else {
                    resolve_speculator(&mut auto_without, target.path(), "qwen4_moe", &Default::default()).unwrap();
                    assert_eq!(auto_without.speculator, "off",
                        "BMS Spark auto without DFlash2 must resolve off (never mtp): kv={kv:?} rtx={rtx} ranks={ranks:?}");
                    assert_eq!(auto_without.native_mtp_layers, 0);
                }

                // Explicit off stays off with either seeded or empty HF_HOME.
                for hf in [&seeded_hf, &empty_hf] {
                    let mut explicit_off = args(target.path(), 0, false);
                    (explicit_off.rtx, explicit_off.spark_ranks, explicit_off.available_sparks) = (rtx, ranks, ranks.unwrap_or(0));
                    explicit_off.hf_home = Some(hf.path().to_path_buf());
                    explicit_off.kv.qwen = kv;
                    explicit_off.speculator = "off".into();
                    resolve_speculator(&mut explicit_off, target.path(), "qwen4_moe", &Default::default()).unwrap();
                    assert_eq!(explicit_off.speculator, "off");
                    assert_eq!(explicit_off.native_mtp_layers, 0);
                }

                let mut explicit_dflash = args(target.path(), 0, false);
                (explicit_dflash.rtx, explicit_dflash.spark_ranks, explicit_dflash.available_sparks) =
                    (rtx, ranks, ranks.unwrap_or(0));
                explicit_dflash.kv.qwen = kv;
                explicit_dflash.speculator = "dflash2".into();
                resolve_speculator(&mut explicit_dflash, target.path(), "qwen4_moe", &Default::default()).unwrap();
                assert_eq!(explicit_dflash.speculator, "dflash2", "explicit dflash2 on BMS must succeed: kv={kv:?} rtx={rtx}");
                assert_eq!(explicit_dflash.native_mtp_layers, 0);

                let mut explicit_mtp = args(target.path(), 0, false);
                (explicit_mtp.rtx, explicit_mtp.spark_ranks, explicit_mtp.available_sparks) =
                    (rtx, ranks, ranks.unwrap_or(0));
                explicit_mtp.kv.qwen = kv;
                explicit_mtp.speculator = "mtp".into();
                let err = resolve_speculator(&mut explicit_mtp, target.path(), "qwen4_moe", &Default::default()).unwrap_err();
                assert!(
                    format!("{err:#}").contains("refuses native MTP"),
                    "explicit mtp on BMS must stay refused with RFC #402 C2 diagnostic: kv={kv:?} rtx={rtx} err={err:#}",
                );
            }
        }
    }

    #[test]
    fn qwen4_moe_bms_auto_dflash2_drafter_sources_and_file_args_resolution() {
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::MODEL_ID, families::qwen4::draft_prefix::REVISION};

        let target = tempfile::tempdir().unwrap();
        let mut target_cfg = qwen4_moe_fp8_config();
        target_cfg["text_config"]["mtp_num_hidden_layers"] = 1.into();
        write_snapshot(
            target.path(),
            &target_cfg,
            &[cuteafd_loader_placement::plan::testing::t("model.language_model.embed_tokens.weight", "BF16", &[2, 2])],
            None,
        );

        let draft_cfg = include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json");
        let empty_hf = tempfile::tempdir().unwrap();

        // 1. Pinned default drafter installed in HF_HOME resolves auto -> dflash2 on qualified
        //    0-Spark layouts AND file_args finds it; Spark-expert layouts resolve auto -> off
        //    while explicit SPECULATOR=dflash2 on Sparks still resolves dflash2 and finds it.
        let pinned_hf = tempfile::tempdir().unwrap();
        let pinned_snap = pinned_hf.path()
            .join("hub")
            .join(format!("models--{}", MODEL_ID.replace('/', "--")))
            .join("snapshots")
            .join(REVISION);
        std::fs::create_dir_all(&pinned_snap).unwrap();
        std::fs::write(pinned_snap.join("config.json"), draft_cfg).unwrap();

        for kv in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m, GqaRowServingLayout::I4mr] {
            for rtx in [1usize, 2usize] {
                let mut req = args(target.path(), 0, false);
                req.rtx = rtx;
                req.spark_ranks = Some(0);
                req.available_sparks = 0;
                req.hf_home = Some(pinned_hf.path().to_path_buf());
                req.kv.qwen = kv;
                req.speculator = "auto".into();
                let resolved = file_args(req, target.path()).unwrap();
                assert_eq!(resolved.speculator, "dflash2", "kv={kv:?} rtx={rtx}");
                assert_eq!(resolved.native_mtp_layers, 0);
                assert_eq!(resolved.drafter_snapshot.as_deref(), Some(pinned_snap.as_path()));
            }
            for (rtx, sparks) in [(1usize, 1usize), (1, 6), (1, 8), (2, 4)] {
                let mut auto_req = args(target.path(), sparks, false);
                auto_req.rtx = rtx;
                auto_req.spark_ranks = Some(sparks);
                auto_req.available_sparks = sparks;
                auto_req.hf_home = Some(pinned_hf.path().to_path_buf());
                auto_req.kv.qwen = kv;
                auto_req.speculator = "auto".into();
                let resolved_auto = file_args(auto_req, target.path()).unwrap();
                assert_eq!(resolved_auto.speculator, "off", "spark auto must stay off: kv={kv:?} rtx={rtx} sparks={sparks}");
                assert_eq!(resolved_auto.native_mtp_layers, 0);
                assert_eq!(resolved_auto.drafter_snapshot, None);

                let mut explicit_req = args(target.path(), sparks, false);
                explicit_req.rtx = rtx;
                explicit_req.spark_ranks = Some(sparks);
                explicit_req.available_sparks = sparks;
                explicit_req.hf_home = Some(pinned_hf.path().to_path_buf());
                explicit_req.kv.qwen = kv;
                explicit_req.speculator = "dflash2".into();
                let resolved_exp = file_args(explicit_req, target.path()).unwrap();
                assert_eq!(resolved_exp.speculator, "dflash2", "spark explicit dflash2: kv={kv:?} rtx={rtx} sparks={sparks}");
                assert_eq!(resolved_exp.native_mtp_layers, 0);
                assert_eq!(resolved_exp.drafter_snapshot.as_deref(), Some(pinned_snap.as_path()));
            }
        }

        // 2. Snapshot directory missing config.json on a qualified 0-Spark layout is refused
        //    clearly with download instructions rather than silently degrading to off.
        let incomplete_hf = tempfile::tempdir().unwrap();
        let incomplete_snap = incomplete_hf.path()
            .join("hub")
            .join(format!("models--{}", MODEL_ID.replace('/', "--")))
            .join("snapshots")
            .join(REVISION);
        std::fs::create_dir_all(&incomplete_snap).unwrap();
        let mut req = args(target.path(), 0, false);
        req.rtx = 1;
        req.spark_ranks = Some(0);
        req.hf_home = Some(incomplete_hf.path().to_path_buf());
        req.kv.qwen = GqaRowServingLayout::I4mr;
        req.speculator = "auto".into();
        let err = resolve_speculator(&mut req, target.path(), "qwen4_moe", &Default::default()).unwrap_err();
        let err_msg = format!("{err:#}");
        assert!(
            err_msg.contains("config.json") && err_msg.contains("nest hf download") && err_msg.contains("SPECULATOR=off"),
            "incomplete snapshot must refuse clearly: {err_msg}",
        );

        // 3. Custom SPECULATOR_MODEL_ID resolves auto -> dflash2 on 0-Spark when installed,
        //    and refuses clearly when absent.
        let custom_hf = tempfile::tempdir().unwrap();
        let custom_rev = "0123456789abcdef0123456789abcdef01234567";
        let custom_repo = custom_hf.path().join("hub/models--custom--Qwen4-DFlash2");
        let custom_snap = custom_repo.join("snapshots").join(custom_rev);
        std::fs::create_dir_all(custom_repo.join("refs")).unwrap();
        std::fs::create_dir_all(&custom_snap).unwrap();
        std::fs::write(custom_repo.join("refs/main"), custom_rev).unwrap();
        std::fs::write(custom_snap.join("config.json"), draft_cfg).unwrap();

        let custom_cfg = std::collections::BTreeMap::from([
            ("SPECULATOR".into(), "auto".into()),
            ("SPECULATOR_MODEL_ID".into(), "custom/Qwen4-DFlash2".into()),
        ]);
        let mut custom_req = args(target.path(), 0, false);
        custom_req.rtx = 1;
        custom_req.spark_ranks = Some(0);
        custom_req.hf_home = Some(custom_hf.path().to_path_buf());
        custom_req.kv.qwen = GqaRowServingLayout::I4mr;
        custom_req.speculator = "auto".into();
        resolve_speculator(&mut custom_req, target.path(), "qwen4_moe", &custom_cfg).unwrap();
        assert_eq!(custom_req.speculator, "dflash2");

        let mut missing_custom = args(target.path(), 0, false);
        missing_custom.rtx = 1;
        missing_custom.spark_ranks = Some(0);
        missing_custom.hf_home = Some(empty_hf.path().to_path_buf());
        missing_custom.kv.qwen = GqaRowServingLayout::I4mr;
        missing_custom.speculator = "auto".into();
        let custom_err = resolve_speculator(&mut missing_custom, target.path(), "qwen4_moe", &custom_cfg).unwrap_err();
        let custom_err_msg = format!("{custom_err:#}");
        assert!(
            custom_err_msg.contains("custom/Qwen4-DFlash2") && custom_err_msg.contains("nest hf download"),
            "missing custom drafter must refuse clearly: {custom_err_msg}",
        );

        // 4. Explicit --drafter-snapshot activates dflash2 under auto even with empty HF_HOME
        //    (both on qualified 0-Spark and Spark layouts), and EXPERT_BACKEND=local qualifies as 0-Spark.
        for sparks in [0usize, 1usize] {
            let mut snap_req = args(target.path(), sparks, false);
            snap_req.rtx = 1;
            snap_req.spark_ranks = Some(sparks);
            snap_req.hf_home = Some(empty_hf.path().to_path_buf());
            snap_req.drafter_snapshot = Some(custom_snap.clone());
            snap_req.kv.qwen = GqaRowServingLayout::I8I4m;
            snap_req.speculator = "auto".into();
            resolve_speculator(&mut snap_req, target.path(), "qwen4_moe", &Default::default()).unwrap();
            assert_eq!(snap_req.speculator, "dflash2", "sparks={sparks}");
        }

        let local_cfg = std::collections::BTreeMap::from([("EXPERT_BACKEND".into(), "local".into())]);
        let mut local_req = args(target.path(), 6, false);
        local_req.rtx = 1;
        local_req.spark_ranks = None;
        local_req.available_sparks = 6;
        local_req.hf_home = Some(pinned_hf.path().to_path_buf());
        local_req.kv.qwen = GqaRowServingLayout::I4mr;
        local_req.speculator = "auto".into();
        resolve_speculator(&mut local_req, target.path(), "qwen4_moe", &local_cfg).unwrap();
        assert_eq!(local_req.speculator, "dflash2");

        // 5. Non-qualified topologies (3 RTX, Sparks, spark_range) and --no-speculator stay off
        //    even without DFlash2 installed.
        for (label, rtx, sparks, range, no_spec) in [
            ("3xRTX", 3, Some(0), false, false),
            ("1 Spark", 1, Some(1), false, false),
            ("8 Sparks", 1, Some(8), false, false),
            ("2xRTX 4 Sparks", 2, Some(4), false, false),
            ("9 Sparks", 1, Some(9), false, false),
            ("spark_range", 1, Some(0), true, false),
            ("no_speculator", 1, Some(0), false, true),
        ] {
            let mut req = args(target.path(), sparks.unwrap_or(0), false);
            req.rtx = rtx;
            req.spark_ranks = sparks;
            req.available_sparks = sparks.unwrap_or(0);
            req.spark_range = range;
            req.no_speculator = no_spec;
            req.hf_home = Some(empty_hf.path().to_path_buf());
            req.kv.qwen = GqaRowServingLayout::I4m;
            req.speculator = "auto".into();
            resolve_speculator(&mut req, target.path(), "qwen4_moe", &Default::default()).unwrap();
            assert_eq!(req.speculator, "off", "{label} must resolve to off");
        }

        // 6. Config-file SPECULATOR=off overrides auto (even with empty HF_HOME), and
        //    config-file SPECULATOR=mtp is refused on BMS.
        let cfg_off = std::collections::BTreeMap::from([("SPECULATOR".into(), "off".into())]);
        let mut off_req = args(target.path(), 0, false);
        off_req.rtx = 1;
        off_req.spark_ranks = Some(0);
        off_req.hf_home = Some(empty_hf.path().to_path_buf());
        off_req.kv.qwen = GqaRowServingLayout::I4mr;
        off_req.speculator = "auto".into();
        resolve_speculator(&mut off_req, target.path(), "qwen4_moe", &cfg_off).unwrap();
        assert_eq!(off_req.speculator, "off");

        let cfg_mtp = std::collections::BTreeMap::from([("SPECULATOR".into(), "mtp".into())]);
        let mut mtp_req = args(target.path(), 0, false);
        mtp_req.rtx = 1;
        mtp_req.spark_ranks = Some(0);
        mtp_req.hf_home = Some(pinned_hf.path().to_path_buf());
        mtp_req.kv.qwen = GqaRowServingLayout::I4mr;
        mtp_req.speculator = "auto".into();
        let err = resolve_speculator(&mut mtp_req, target.path(), "qwen4_moe", &cfg_mtp).unwrap_err();
        assert!(format!("{err:#}").contains("refuses native MTP"), "{err:#}");
    }

    #[test]
    fn hy4_flash_bundled_dfly2_auto_is_independent_of_spark_layout() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let target = tempfile::tempdir().unwrap();
        for bundled in [true, false] {
            let config = serde_json::json!({"dfly_num_hidden_layers": if bundled { 5 } else { 0 }});
            std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
            for ranks in [Some(0), Some(1), Some(4), None] {
                for configured in [None, Some("auto"), Some("off")] {
                    let mut request = args(target.path(), 0, false);
                    request.spark_ranks = ranks;
                    let cfg = configured.map(|value| std::collections::BTreeMap::from([
                        ("SPECULATOR".into(), value.into())])).unwrap_or_default();
                    resolve_speculator(&mut request, target.path(), "hy4_flash", &cfg).unwrap();
                    let expected = if bundled && configured != Some("off") { "dfly2" } else { "off" };
                    assert_eq!(request.speculator, expected, "ranks={ranks:?}, config={configured:?}");
                    assert_eq!(DraftOwnership::selected("hy4_flash", &request.speculator),
                        if expected == "dfly2" { DraftOwnership::BundledDfly2 } else { DraftOwnership::None });
                }
            }
        }
    }

    #[test]
    fn hy4_bundled_dfly2_auto_is_independent_of_spark_layout() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let target = tempfile::tempdir().unwrap();
        for bundled in [true, false] {
            let config = serde_json::json!({"dfly_num_hidden_layers": if bundled { 5 } else { 0 }});
            std::fs::write(target.path().join("config.json"), config.to_string()).unwrap();
            for ranks in [Some(0), Some(4), Some(6), None] {
                for configured in [None, Some("auto"), Some("off")] {
                    let mut request = args(target.path(), 0, false);
                    request.spark_ranks = ranks;
                    let cfg = configured.map(|value| std::collections::BTreeMap::from([
                        ("SPECULATOR".into(), value.into())])).unwrap_or_default();
                    resolve_speculator(&mut request, target.path(), "hy4", &cfg).unwrap();
                    let expected = if bundled && configured != Some("off") { "dfly2" } else { "off" };
                    assert_eq!(request.speculator, expected, "ranks={ranks:?}, config={configured:?}");
                    assert_eq!(DraftOwnership::selected("hy4", &request.speculator),
                        if expected == "dfly2" { DraftOwnership::BundledDfly2 } else { DraftOwnership::None });
                }
            }
        }
    }

    #[test]
    fn auto_speculators_equal_the_sanitized_release_configs() {
        use cuteafd_loader::plan::testing::*;
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../../scripts/fixtures/release-configs");
        let v41 = serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
        let v4 = serde_json::json!({"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"});
        for (name, config, expected) in [
            ("glm53-exl3", glm5_config(), "dflash2"),
            ("glm53f-exl3", glm5_flash_config(2), "dflash2"),
            ("mimo26-flash", mimo_flash_mopd_config(), "dflash2"),
            ("qwen38-exl3", qwen4_config(4), "mtp"),
            ("v4-flash", v4, "dspark"), ("v41-flash", v41, "dspark"),
        ] {
            let target = tempfile::tempdir().unwrap();
            write_snapshot(target.path(), &config, &[t("unused.weight", "BF16", &[2])], None);
            if name == "mimo26-flash" { std::fs::create_dir(target.path().join("dflash")).unwrap(); }
            let draft = tempfile::tempdir().unwrap();
            std::fs::write(draft.path().join("config.json"), "{}").unwrap();
            let mut auto = args(target.path(), 4, false);
            if name == "mimo26-flash" { auto.checkpoint_model_id = Some("XiaomiMiMo/MiMo-V2.6-Flash-MOPD".into()); }
            // Resolve policy independently of the machine's HF cache.
            if name.starts_with("glm") { auto.drafter_snapshot = Some(draft.path().into()); }
            let automatic = file_args(auto.clone(), target.path()).unwrap();
            auto.config = Some(root.join(format!("{name}.config")));
            let configured = file_args(auto, target.path()).unwrap();
            assert_eq!(automatic.speculator, expected, "{name}");
            assert_eq!(automatic.speculator, configured.speculator, "{name}");
            assert_eq!(automatic.drafter_snapshot, configured.drafter_snapshot);
        }
    }

    #[test]
    fn glm_flash_coordinator_files_need_only_the_primary_checkpoint() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &glm5_flash_config(2), &[t("lm_head.weight", "BF16", &[2])], None);
        let mut input = args(target.path(), 4, false);
        input.speculator = "off".into();
        let roles = [cuteafd_loader_plan::plan::files::ReadRole::Coordinator { local_experts: false, speculator: false }];
        let mut manifest = cuteafd_loader::plan::files::manifest_roles(target.path(), &roles).unwrap();
        let primary_bytes = manifest.total_bytes;
        attach_snapshots(&mut manifest, &roles, &input, &original_view(target.path())).unwrap();
        assert!(manifest.additional_snapshots.is_empty());
        assert_eq!(manifest.total_bytes, primary_bytes);
    }

    #[test]
    fn configured_off_is_explicit_but_include_speculator_cannot_be_silenced() {
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let config = target.path().join("serving.config");
        std::fs::write(&config, "SPECULATOR=off\nVISION=off\nAUDIO=off\n").unwrap();
        let mut input = args(target.path(), 4, false);
        input.config = Some(config);
        let off = file_args(input.clone(), target.path()).unwrap();
        assert_eq!(off.speculator, "off");
        input.include_speculator = true;
        assert_eq!(file_args(input.clone(), target.path()).unwrap().speculator, "mtp");
        input.no_speculator = true;
        assert!(file_args(input, target.path()).is_err());
        std::fs::create_dir(target.path().join("dflash")).unwrap();
        let explicit_off = target.path().join("explicit-off.config");
        std::fs::write(&explicit_off, "SPECULATOR=off\n").unwrap();
        let mut input = args(target.path(), 4, false);
        input.config = Some(explicit_off);
        assert_eq!(file_args(input, target.path()).unwrap().speculator, "off");
    }

    #[test]
    fn config_local_experts_and_spark_only_layout_match_launcher_requirements() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let config = target.path().join("launch.config");
        std::fs::write(&config, "EXPERT_BACKEND=local\nSPARK_COUNT=4\nSPECULATOR=off\n").unwrap();
        let mut input = args(target.path(), 4, false);
        input.spark_ranks = None;
        input.config = Some(config);
        let effective = file_args(input, target.path()).unwrap();
        assert_eq!(effective.spark_ranks, Some(0));
        let role = cuteafd_loader_plan::plan::files::ReadRole::parse("coordinator",
            ExpertPlacement::from_spark_ranks(effective.spark_ranks.unwrap()), false).unwrap();
        let manifest = cuteafd_loader::plan::files::manifest(target.path(), role).unwrap();
        assert!(manifest.files.iter().any(|f| f.path.ends_with(".safetensors")));

        let glm = tempfile::tempdir().unwrap();
        write_snapshot(glm.path(), &glm5_config(), &[t("unused.weight", "BF16", &[2])], None);
        let layout = glm.path().join("layout.json");
        std::fs::write(&layout, r#"{"spark0":["spark0"],"head":["coordinator"]}"#).unwrap();
        let mut input = args(glm.path(), 4, false);
        input.file_layout = Some(layout);
        input.host = Some("spark0".into());
        let empty_cache = tempfile::tempdir().unwrap();
        input.hf_home = Some(empty_cache.path().into());
        assert!(file_args(input, glm.path()).unwrap().drafter_snapshot.is_none());
    }

    #[test]
    fn no_speculator_rejects_drafter_in_a_file_layout() {
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let layout = target.path().join("layout.json");
        std::fs::write(&layout, r#"{"worker":["drafter"]}"#).unwrap();
        let mut input = args(target.path(), 4, false);
        input.files = true;
        input.no_speculator = true;
        input.file_layout = Some(layout);
        assert!(run_plan(input).unwrap_err().to_string().contains("conflicts with drafter role"));
    }

    #[test]
    fn bundled_inventory_contains_every_drafter_input_and_off_excludes_it() {
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &mimo_flash_config(), &mimo_flash_tensors(), None);
        let draft = target.path().join("dflash");
        std::fs::create_dir(&draft).unwrap();
        for name in ["config.json", "mask_embedding.pt", "model.safetensors.index.json", "dflash_draft_model.safetensors", "dflash.py"] {
            std::fs::write(draft.join(name), b"fixture").unwrap();
        }
        let mut official = args(target.path(), 4, false);
        official.checkpoint_model_id = Some("XiaomiMiMo/MiMo-V2.6-Flash-MOPD".into());
        let automatic = file_args(official, target.path()).unwrap();
        let roles = [cuteafd_loader_plan::plan::files::ReadRole::Coordinator { local_experts: false, speculator: false }];
        let mut manifest = cuteafd_loader::plan::files::manifest_roles(target.path(), &roles).unwrap();
        attach_snapshots(&mut manifest, &roles, &automatic, &original_view(target.path())).unwrap();
        for entry in std::fs::read_dir(&draft).unwrap() {
            let relative = format!("dflash/{}", entry.unwrap().file_name().to_str().unwrap());
            assert!(manifest.files.iter().any(|f| f.path == relative), "loader input missing: {relative}");
        }
        let mut input = args(target.path(), 4, false);
        input.no_speculator = true;
        let off = file_args(input, target.path()).unwrap();
        let mut manifest = cuteafd_loader::plan::files::manifest_roles(target.path(), &roles).unwrap();
        attach_snapshots(&mut manifest, &roles, &off, &original_view(target.path())).unwrap();
        assert!(!manifest.files.iter().any(|f| f.path.starts_with("dflash/")));
        let external = cuteafd_loader_plan::plan::files::ReadRole::parse("drafter", ExpertPlacement::Local, false).unwrap();
        assert_eq!(external, cuteafd_loader_plan::plan::files::ReadRole::ExternalDrafter);
        let inventory = cuteafd_loader_placement::plan::Checkpoint::inventory(target.path()).unwrap();
        assert!(cuteafd_loader::plan::files::required_tensors(&inventory, external).unwrap().is_empty());
        let mut manifest = cuteafd_loader::plan::files::manifest_roles(target.path(), &[external]).unwrap();
        attach_snapshots(&mut manifest, &[external], &automatic, &original_view(target.path())).unwrap();
        assert!(manifest.files.iter().any(|f| f.path.starts_with("dflash/")));
    }

    #[test]
    fn peer_source_paths_are_absolute_and_hosts_cannot_supply_options() {
        assert_eq!(source_location(Some("worker:/models/snapshot"), std::path::Path::new("/unused")).unwrap(),
            (Some("worker".into()), PathBuf::from("/models/snapshot")));
        assert!(source_location(Some("-oProxyCommand=bad:/snapshot"), std::path::Path::new("/unused")).is_err());
        assert!(source_location(Some("worker:relative"), std::path::Path::new("/unused")).is_err());
        assert!(source_location(Some("worker:/line\nbreak"), std::path::Path::new("/unused")).is_err());
    }

    #[test]
    fn batched_size_results_preserve_order_and_reject_partial_or_invalid_output() {
        assert_eq!(parse_remote_sizes("peer", "17\n-\n0\n", 3).unwrap(), vec![Some(17), None, Some(0)]);
        assert!(parse_remote_sizes("peer", "17\n", 2).unwrap_err().to_string().contains("peer"));
        assert!(parse_remote_sizes("peer", "banner\n17\n", 2).is_err());
    }

    #[test]
    fn files_cli_and_local_transfer_skip_matching_sizes_without_deleting() {
        use clap::Parser;
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        std::fs::write(source.path().join("config.json"), b"config").unwrap();
        std::fs::write(destination.path().join("keep.txt"), b"keep").unwrap();
        let manifest = cuteafd_loader_plan::plan::files::FileManifest {
            role: "coordinator".into(), snapshot: source.path().display().to_string(),
            repo_id: None, revision: None, files: vec![cuteafd_loader_plan::plan::files::RequiredFile {
                path: "config.json".into(), bytes: Some(6) }], total_bytes: Some(6), additional_snapshots: Vec::new() };
        let mut args = args(source.path(), 4, false);
        args.fetch = true;
        args.destination = Some(destination.path().into());
        if std::process::Command::new("rsync").arg("--version").output().is_ok() {
            transfer(source.path(), &manifest, &args).unwrap();
            assert_eq!(std::fs::read(destination.path().join("config.json")).unwrap(), b"config");
            std::fs::write(destination.path().join("config.json"), b"custom").unwrap();
            transfer(source.path(), &manifest, &args).unwrap();
            assert_eq!(std::fs::read(destination.path().join("config.json")).unwrap(), b"custom");
            args.force = true;
            transfer(source.path(), &manifest, &args).unwrap();
            assert_eq!(std::fs::read(destination.path().join("config.json")).unwrap(), b"config");
            assert_eq!(std::fs::read(destination.path().join("keep.txt")).unwrap(), b"keep");
        }
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--files",
            "--role", "spark0", "--spark-ranks", "4"]).unwrap();
        let crate::cli::Commands::Plan(args) = cli.command else { unreachable!() };
        assert!(args.files && args.role.as_deref() == Some("spark0"));
    }

    /// The launcher gives DRAFT_SEQUENCES to the planner and then to the server.
    #[test]
    fn a_draft_batch_of_none_is_refused_by_name() {
        use clap::Parser;
        for command in ["plan", "serve-glm", "serve-glmf", "serve-glm54", "serve-mimo"] {
            let parse = |sequences: &str| {
                let paths: &[&str] = if command == "plan" { &["/not-read"] } else { &["--snapshot", "/not-read", "--native-lib", "/not-loaded"] };
                crate::cli::Cli::try_parse_from(["cuteafd", command].iter().chain(paths).chain(&["--draft-sequences", sequences])).map(drop)
            };
            parse("1").unwrap_or_else(|error| panic!("{command}: {error}"));
            let error = parse("0").expect_err(command).to_string();
            assert!(error.contains("'0'") && error.contains("--draft-sequences"), "{command}: {error}");
        }
    }

    #[test]
    fn planner_and_serving_share_draft_head_capacity_and_charge() {
        use clap::Parser;
        use cuteafd_loader_plan::draft_representation as glm;
        use cuteafd_loader_mimo_v2::families::mimo_v2::draft_representation as mimo;
        use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
        let config = serde_json::json!({"hidden_size":4096, "intermediate_size":12288,
            "num_hidden_layers":5, "num_attention_heads":32, "num_key_value_heads":8,
            "head_dim":128, "vocab_size":154880,
            "dflash_config":{"target_layer_ids":[0,8,16,24,32], "conv_group_size":16,
                "selector_rank":256, "block_size":8}});
        for command in ["serve-glmf", "serve-glm", "serve-mimo"] {
            for concurrency in [0usize, 1, 8, 16, 32, 64] {
                for extra in [vec![], vec!["--draft-sequences", "8"],
                    vec!["--draft-sequences", "8", "--draft-context-slots", "40"]] {
                    let count = concurrency.to_string();
                    let family = match command { "serve-glmf" => "glm5_flash", "serve-glm" => "glm5", _ => "mimo_v2" };
                    let plan = crate::cli::Cli::try_parse_from(
                        ["cuteafd", "plan", "/not-read", "--layout", "--concurrency", &count]
                            .into_iter().chain(extra.iter().copied())).unwrap();
                    let crate::cli::Commands::Plan(args) = plan.command else { unreachable!() };
                    let layout = options(&args).unwrap().layout.unwrap();
                    let resolved = layout.resolved_concurrency(family) as usize;
                    let mut argv = vec!["cuteafd", command, "--snapshot", "/not-read", "--native-lib", "/not-loaded"];
                    if concurrency > 0 { argv.extend(["--max-sequences", &count]); }
                    let serving = crate::cli::Cli::try_parse_from(argv.into_iter().chain(extra.iter().copied())).unwrap();
                    let (planned, started) = match serving.command {
                        crate::cli::Commands::ServeGlmf(mut args) => {
                            let (slots, batch) = glm::flash_serving_draft_limits(resolved,
                                layout.glm_draft_sequences() as usize, layout.draft_context_slots.map(|n| n as usize));
                            let planned = glm::flash_draft_capacity(&config, slots, batch).unwrap();
                            let concurrency = crate::shared::memory::budget::resolve_serving_concurrency(
                                args.max_sequences, || Ok(layout.rtx_bytes[0])).unwrap();
                            assert_eq!(resolved, concurrency);
                            args.prefix.resolve_entries(concurrency);
                            assert_eq!(layout.resolved_state_slots(family),
                                cuteafd_core::concurrency::state_slots(concurrency as u64));
                            let marks = args.prefix.mark_rule(concurrency);
                            assert_eq!(marks.entries as u64, layout.prefix_entries(family));
                            for mark_bytes in [1024, 1 << 20, 32 << 20] {
                                assert_eq!(marks.slots(mark_bytes) as u64,
                                    cuteafd_core::prefix::mark_slots_with_host(resolved as u64,
                                        layout.prefix_entries(family), mark_bytes as u64,
                                        marks.budget_bytes, marks.host));
                            }
                            let (slots, batch) = crate::families::glm5_flash::serve::draft_capacity(
                                concurrency, args.engine.draft_sequences, args.engine.draft_context_slots);
                            let started = glm::flash_draft_capacity(&config, slots, batch).unwrap();
                            assert_eq!(planned, started);
                            (planned.block_rows, started.block_rows)
                        }
                        crate::cli::Commands::ServeGlm(args) => {
                            let concurrency = crate::shared::memory::budget::resolve_serving_concurrency(
                                args.max_sequences, || Ok(layout.rtx_bytes[0])).unwrap();
                            assert_eq!(resolved, concurrency);
                            let batch = layout.glm_draft_sequences() as usize;
                            let slots = glm::serving_draft_context_slots(batch, resolved,
                                layout.draft_context_slots.map(|n| n as usize));
                            let startup_slots = glm::serving_draft_context_slots(args.engine.draft_sequences,
                                concurrency, args.engine.draft_context_slots);
                            let planned = glm::GlmDraftCapacity::new(slots, batch, 8).unwrap();
                            let started = glm::GlmDraftCapacity::new(startup_slots, args.engine.draft_sequences, 8).unwrap();
                            assert_eq!(planned, started);
                            (planned.block_rows, started.block_rows)
                        }
                        crate::cli::Commands::ServeMimo(args) => {
                            let concurrency = crate::shared::memory::budget::resolve_serving_concurrency(
                                args.max_sequences, || Ok(layout.rtx_bytes[0])).unwrap();
                            assert_eq!(resolved, concurrency);
                            let batch = layout.mimo_draft_sequences().max(resolved as u64);
                            let slots = mimo::mimo_draft_context_slots(batch, layout.mimo_rings(),
                                layout.draft_context_slots);
                            let startup_batch = args.engine.draft_sequences.max(concurrency);
                            let startup_slots = mimo::mimo_draft_context_slots(startup_batch as u64,
                                cuteafd_core::concurrency::request_slots(concurrency as u64, args.engine.rings as u64),
                                args.engine.draft_context_slots.map(|n| n as u64));
                            let planned = mimo::MimoDraftCapacity::new(slots as usize, batch as usize, 8).unwrap();
                            let started = mimo::MimoDraftCapacity::new(startup_slots as usize, startup_batch, 8).unwrap();
                            assert_eq!(planned, started);
                            (planned.block_rows, started.block_rows)
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(planned, started, "{command} {concurrency} {extra:?}");
                    let charge = |rows| if command == "serve-mimo" {
                        // MiMo borrows a BF16/FP8 head, not K6: F32 logits plus fixed GEMM workspace.
                        cuteafd_loader_mimo_v2::families::mimo_v2::admission::allocation_bytes("draft.workspace.logits",
                            &[rows, 154880, 4]).unwrap() as usize + (4 << 20)
                    } else { ProjectionScratchLayout::new(4096, 154880, rows).unwrap().bytes().unwrap() };
                    assert_eq!(charge(planned), charge(started), "{command} draft head charge");
                    if command == "serve-glmf" && concurrency == 16 && extra.is_empty() {
                        assert_eq!(planned, 128);
                        assert_eq!(charge(planned), 397_541_448 + cuteafd_loader_placement::formats::trellis_core::ROTATED_ALIGN);
                    }
                }
            }
        }
    }

    #[test]
    fn planner_threads_warm_draft_context_override() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout",
            "--prefix-draft", "on", "--rings", "20", "--draft-sequences", "8",
            "--draft-context-slots", "25", "--attention-plan-rows", "8"]).unwrap();
        let crate::cli::Commands::Plan(args) = cli.command else { unreachable!() };
        let layout = options(&args).unwrap().layout.unwrap();
        assert!(layout.keeps_draft("mimo_v2"));
        assert_eq!(layout.mimo_rings, 20);
        assert_eq!(layout.draft_sequences, Some(8));
        assert_eq!(layout.draft_context_slots, Some(25));
        assert_eq!(layout.glm5_attention_plan_rows, Some(8));
        assert_eq!(layout.qwen_attention_plan_rows, Some(8));
    }

    #[test]
    fn ingested_config_keys_match_explicit_family_planner_argv() {
        use clap::Parser;
        let families = ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "kimi_k3", "mimo_v2",
            "qwen4", "qwen3_5", "step5", "muse_spark", "minimax_m3", "mistral_large4"];
        let common = [("RTX_GPUS", "2", "--rtx", "2"),
            ("ATTENTION_PLACEMENT", "heads", "--attention-placement", "heads"),
            ("CONCURRENCY", "4", "--concurrency", "4"),
            ("PREFILL_WAVES", "2", "--prefill-waves", "2"),
            ("FP8_PREFILL", "off", "--fp8-prefill", "off"),
            ("EXL3_PREFILL", "exact", "--exl3-prefill", "exact"),
            ("EXL3_DECODE", "int8", "--exl3-decode", "int8"),
            ("GPU_MEMORY_CAP", "32GiB", "--gpu-memory-cap", "32GiB"),
            ("SPARK_MEMORY_CAP", "110GiB", "--spark-memory-cap", "110GiB"),
            ("POOL_TOKENS", "65536", "--pool-tokens", "65536"),
            ("CHAT_TEMPLATE_FROM", "vendor/template", "--chat-template-from", "vendor/template"),
            ("CORE_VIEW", "fp8-compact", "--core-view", "fp8-compact"),
            ("VISION", "rtx", "--vision", "rtx"), ("AUDIO", "off", "--audio", "off"),
            ("HOST_CACHE_BYTES", "2GiB", "--host-cache-bytes", "2GiB"),
            ("RTX_EXPERT_LAYERS", "0", "--rtx-expert-layers", "0"),
            ("MAX_CONTEXT_TOKENS", "65536", "--max-context-tokens", "65536"),
            ("EXPERT_USAGE", "off", "--expert-usage", "false")];
        for family in families {
            // Unsupported family knobs must not leak into planner charging.
            let mut ignored = vec![];
            if matches!(family, "glm5" | "glm5_flash" | "deepseek_v4" | "deepseek_v41" | "minimax_m3" | "mistral_large4") {
                ignored.push(("SPECULATOR_DEPTH", "not-a-depth"));
            }
            if !matches!(family, "glm5" | "mistral_large4") { ignored.push(("PREFILL_SPAN_ROWS", "not-rows")); }
            for (key, value) in ignored {
                let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/unused", "--layout"]).unwrap();
                let crate::cli::Commands::Plan(mut baseline) = cli.command else { panic!("plan") };
                resolve_family_config(&mut baseline, family, &Default::default()).unwrap();
                let mut configured = baseline.clone();
                let cfg = [(key.into(), value.into())].into_iter().collect();
                resolve_config(&mut configured, &cfg).unwrap();
                resolve_family_config(&mut configured, family, &cfg).unwrap();
                assert_eq!(format!("{:?}", options(&baseline).unwrap()), format!("{:?}", options(&configured).unwrap()), "{family} ignores {key}");
            }
            let mut cases = common.to_vec();
            if matches!(family, "step5" | "deepseek_v41") { cases.push(("PREFILL_BATCH_TOKENS", "1024", "--prefill-rows", "1024")); }
            else if family != "qwen3_5" { cases.push(("PREFILL_ROWS", "1024", "--prefill-rows", "1024")); }
            if matches!(family, "glm5" | "mistral_large4") {
                cases.extend([("PREFILL_SPAN_ROWS", "4096", "--prefill-span-rows", "4096"),
                    ("DECODE_GRAPHS", "off", "--decode-graphs", "off"),
                    ("MEDIA_CACHE_BYTES", "256MiB", "--media-cache-bytes", "256MiB")]);
                let mut request = args(std::path::Path::new("/model"), 4, false);
                let cfg = [("PREFILL_BATCH_TOKENS".into(), "1024".into())].into_iter().collect();
                let error = resolve_family_config(&mut request, family, &cfg).unwrap_err();
                assert!(error.to_string().contains("PREFILL_BATCH_TOKENS"));
            }
            // Each KV cache key reaches the plan as its flag does (values a single key can change).
            if family == "mimo_v2" {
                for value in ["i8", "bf16"] { cases.push(("GQA_KV_CACHE", value, "--gqa-kv-cache", value)); }
                cases.push(("SWA_KV_CACHE", "fp8", "--swa-kv-cache", "fp8"));
            } else if matches!(family, "qwen4" | "qwen3_5" | "inkling2" | "inkling2_mini") {
                cases.push(("GQA_KV_CACHE", "bf16", "--gqa-kv-cache", "bf16"));
            } else if matches!(family, "kimi_k3" | "hy4") {
                cases.push(("MLA_KV_CACHE", "bf16", "--mla-kv-cache", "bf16"));
            } else if matches!(family, "glm5" | "glm5_flash" | "mistral_large4") {
                cases.push(("MLA_KV_CACHE", "fp8", "--mla-kv-cache", "fp8"));
            }
            if matches!(family, "qwen4" | "step5") { cases.push(("SPECULATOR_DEPTH", "2", "--native-mtp-layers", "2")); }
            for (key, configured, flag, value) in cases {
                let parse = |extra: &[&str]| {
                    let mut argv = vec!["cuteafd", "plan", "/unused", "--layout"];
                    if flag == "--expert-usage" && !extra.is_empty() { argv.push("--expert-usage=false"); }
                    else { argv.extend_from_slice(extra); }
                    let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
                    let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
                    args.memory = cli.memory; args.vision = cli.vision.unwrap_or(args.vision); args.audio = cli.audio.unwrap_or(args.audio);
                    args
                };
                let cfg = [(key.into(), configured.into())].into_iter().collect();
                let mut from_config = parse(&[]);
                resolve_config(&mut from_config, &cfg).unwrap();
                resolve_family_config(&mut from_config, family, &cfg).unwrap();
                resolve_context_tokens(&mut from_config, &cfg).unwrap();
                resolve_expert_usage(&mut from_config, &cfg).unwrap();
                let mut explicit = parse(&[flag, value]);
                resolve_family_config(&mut explicit, family, &Default::default()).unwrap();
                // The dense executor always uses its fixed 4096-row serving unit.
                if family == "qwen3_5" { explicit.prefill_rows = 4096; }
                assert_eq!(format!("{:?}", options(&from_config).unwrap()), format!("{:?}", options(&explicit).unwrap()), "{family} {key}");
                assert_eq!(from_config.attention.core_view, explicit.attention.core_view, "{family} {key}");
                assert_eq!(from_config.chat_template_from, explicit.chat_template_from, "{family} {key}");
            }
        }
    }

    #[test]
    fn plan_resolves_embedding_from_flag_then_config() {
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("launch.config");
        let resolve = |text: &str, flags: &[&str]| -> Result<_> {
            std::fs::write(&config, text)?;
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", "/unused", "--layout", "--config", config.to_str().unwrap()]
                    .into_iter().chain(flags.iter().copied()))?;
            let crate::cli::Commands::Plan(mut plan) = cli.command else { unreachable!() };
            let cfg = launch_config(plan.config.as_deref())?;
            resolve_config(&mut plan, &cfg)?;
            let layout = options(&plan)?.layout.unwrap();
            Ok((layout.host_embedding, layout.force_gpu_embedding))
        };
        for text in ["", "EMBEDDING="] {
            assert_eq!(resolve(text, &[]).unwrap(), (false, false));
        }
        for (value, other, expected) in [("host", "gpu", (true, false)), ("gpu", "host", (false, true))] {
            assert_eq!(resolve(&format!("EMBEDDING={value}"), &[]).unwrap(), expected);
            let flag = ["--embedding-placement", value];
            assert_eq!(resolve(&format!("EMBEDDING={other}"), &flag).unwrap(), expected);
            assert_eq!(resolve("EMBEDDING=invalid", &flag).unwrap(), expected);
        }
        assert!(resolve("EMBEDDING=auto", &[]).unwrap_err().to_string().contains("EMBEDDING must be host or gpu"));
    }

    /// The planner reads the bucket mode serving runs (flag over config key,
    /// default `auto`) and hands it to the layout, where V4.1 charges the
    /// matching graph working set.
    #[test]
    fn plan_resolves_decode_graph_buckets_from_flag_then_config() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use clap::{CommandFactory, FromArgMatches};
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        let parse = |args: &[&str]| {
            let matches = crate::cli::Cli::command().try_get_matches_from(
                ["cuteafd", "plan", "/unused"].into_iter().chain(args.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut plan) = crate::cli::Cli::from_arg_matches(&matches).unwrap().command
                else { unreachable!() };
            plan.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
            plan
        };
        let mut default = parse(&[]);
        resolve_config(&mut default, &Default::default()).unwrap();
        assert_eq!(default.decode_graph_buckets, DecodeGraphBuckets::Auto);
        assert_eq!(BucketsMode::from(default.decode_graph_buckets), cuteafd_loader_plan::plan::layout::LayoutOptions::default().decode_graph_buckets);
        for (value, mode, layout) in [("off", DecodeGraphBuckets::Off, BucketsMode::Off),
            ("auto", DecodeGraphBuckets::Auto, BucketsMode::Auto), ("on", DecodeGraphBuckets::On, BucketsMode::On)] {
            let cfg = [("DECODE_GRAPH_BUCKETS".to_string(), value.to_string())].into_iter().collect();
            let mut configured = parse(&[]);
            resolve_config(&mut configured, &cfg).unwrap();
            assert_eq!(configured.decode_graph_buckets, mode);
            assert_eq!(BucketsMode::from(mode), layout);
            let other = if value == "off" { "on" } else { "off" };
            let mut explicit = parse(&["--decode-graph-buckets", other]);
            resolve_config(&mut explicit, &cfg).unwrap();
            assert_ne!(explicit.decode_graph_buckets, mode, "the flag wins over the config key");
        }
        let cfg = [("DECODE_GRAPH_BUCKETS".to_string(), "true".to_string())].into_iter().collect();
        assert!(resolve_config(&mut parse(&[]), &cfg).unwrap_err().to_string().contains("DECODE_GRAPH_BUCKETS"));
    }

    #[test]
    fn v41_planner_audio_defaults_off_and_refuses_explicit_non_off_modes() {
        use cuteafd_loader_plan::plan::MediaMode;
        let parse = |args: &[&str]| {
            use clap::{CommandFactory, FromArgMatches};
            let matches = crate::cli::Cli::command().try_get_matches_from(
                ["cuteafd", "plan", "/unused"].into_iter().chain(args.iter().copied())).unwrap();
            let cli = crate::cli::Cli::from_arg_matches(&matches).unwrap();
            let crate::cli::Commands::Plan(mut plan) = cli.command else { unreachable!() };
            if let Some(mode) = cli.audio {
                plan.audio = mode;
                plan.explicit_settings.insert("audio".into());
            }
            plan
        };
        let mut plan = parse(&[]);
        resolve_v41_audio(&mut plan, &Default::default()).unwrap();
        assert_eq!(plan.audio, MediaMode::Off);
        for value in ["auto", "rtx", "spark:0"] {
            let cfg = [("AUDIO".into(), value.into())].into_iter().collect();
            let mut configured = parse(&[]);
            resolve_config(&mut configured, &cfg).unwrap();
            assert!(resolve_v41_audio(&mut configured, &cfg).unwrap_err().to_string().contains("AUDIO"));
            assert!(resolve_v41_audio(&mut parse(&["--audio", value]), &Default::default()).is_err());
            let mut explicit_off = parse(&["--audio", "off"]);
            resolve_config(&mut explicit_off, &cfg).unwrap();
            resolve_v41_audio(&mut explicit_off, &cfg).unwrap();
            assert_eq!(explicit_off.audio, MediaMode::Off);
        }
    }

    #[test]
    fn media_modes_parse_on_every_command_and_invalid_modes_fail() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--vision", "off", "--audio", "auto"]).unwrap();
        assert_eq!(cli.vision, Some(cuteafd_loader_plan::plan::MediaMode::Off));
        assert_eq!(cli.audio, Some(cuteafd_loader_plan::plan::MediaMode::Auto));
        assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--vision", "bad"]).is_err());
    }

    #[test]
    fn resolved_checkpoint_ownership_matches_config_and_legacy_choices() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let dir = tempfile::tempdir().unwrap();
        use cuteafd_loader_placement::plan::testing;
        let config = testing::v41_exl3_config(testing::V41_EXL3_MIN);
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        for (family, key, value, expected) in [
            ("glm5_flash", "SPECULATOR", "dspark", DraftOwnership::None),
            ("glm5", "SPECULATOR", "off", DraftOwnership::None),
            ("mimo_v2", "SPECULATOR", "dflash2", DraftOwnership::None),
            ("mimo_v2", "SPECULATOR", "mtp", DraftOwnership::NativeMtp),
            ("qwen4", "SPECULATOR", "off", DraftOwnership::None),
            ("hy4_flash", "SPECULATOR", "dfly2", DraftOwnership::BundledDfly2),
            ("deepseek_v4", "DSPARK", "off", DraftOwnership::None),
            ("deepseek_v41", "DSPARK", "on", DraftOwnership::BundledDspark),
        ] {
            let mut request = args(dir.path(), 4, false);
            let cfg = std::collections::BTreeMap::from([(key.into(), value.into())]);
            resolve_speculator(&mut request, dir.path(), family, &cfg).unwrap();
            assert_eq!(DraftOwnership::selected(family, &request.speculator), expected);
            request.speculator = "off".into();
            resolve_speculator(&mut request, dir.path(), family, &cfg).unwrap();
            assert_eq!(DraftOwnership::selected(family, &request.speculator), DraftOwnership::None);
        }
        std::fs::create_dir(dir.path().join("dflash")).unwrap();
        let mut request = args(dir.path(), 4, false);
        request.checkpoint_model_id = Some("XiaomiMiMo/MiMo-V2.6-Flash-MOPD".into());
        resolve_speculator(&mut request, dir.path(), "mimo_v2", &Default::default()).unwrap();
        assert_eq!(request.speculator, "dflash2");
        let mut request = args(dir.path(), 4, false);
        request.native_mtp_layers = 0;
        resolve_speculator(&mut request, dir.path(), "deepseek_v4", &Default::default()).unwrap();
        assert_eq!(request.speculator, "off");
    }

    #[test]
    fn mimo_draft_precision_and_plan_accounting_share_one_resolution() {
        let dir = tempfile::tempdir().unwrap();
        for alias in ["XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "community/MiMo-MC", "renamed/local"] {
            for (mode, expected) in [(None, true), (Some("on"), true), (Some("auto"), true), (Some("off"), false)] {
                let mut request = args(dir.path(), 4, false);
                request.checkpoint_model_id = Some(alias.into());
                request.speculator = "dflash2".into();
                let cfg = mode.map(|mode| [("SPECULATOR_FP8".into(), mode.into())].into()).unwrap_or_default();
                let resolved = resolve_settings(&mut request, "mimo_v2", &cfg).unwrap();
                assert_eq!(resolved["draft_fp8"].value, serde_json::json!(expected));
                assert_eq!(request.draft_fp8, Some(expected));
                assert_eq!(options(&request).unwrap().layout.unwrap().mimo_draft_bf16, !expected);
                request.draft_fp8 = Some(!expected);
                resolve_settings(&mut request, "mimo_v2", &cfg).unwrap();
                assert_eq!(options(&request).unwrap().layout.unwrap().mimo_draft_bf16, expected);
            }
        }
    }

    #[test]
    fn mimo_default_drafter_tracks_checkpoint_contents_not_alias_or_core_view() {
        let dir = tempfile::tempdir().unwrap();
        for view in [cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,
            cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact] {
            let mut request = args(dir.path(), 6, false);
            request.attention.core_view = view;
            request.checkpoint_model_id = Some("community/MiMo-MC".into());
            assert!(!mimo_drafter_available(&request, dir.path(), &Default::default()));
            std::fs::create_dir_all(dir.path().join("dflash")).unwrap();
            resolve_speculator(&mut request, dir.path(), "mimo_v2", &Default::default()).unwrap();
            assert_eq!(request.speculator, "dflash2");
            request.speculator = "off".into();
            resolve_speculator(&mut request, dir.path(), "mimo_v2", &Default::default()).unwrap();
            assert_eq!(request.speculator, "off");
            std::fs::remove_dir(dir.path().join("dflash")).unwrap();
        }
        let request = args(dir.path(), 4, false);
        let configured = [("SPECULATOR_MODEL_ID".into(), "community/pairable-drafter".into())].into_iter().collect();
        assert!(mimo_drafter_available(&request, dir.path(), &configured));
        let removed = [("DRAFT_MODEL_ID".into(), "community/pairable-drafter".into())].into_iter().collect();
        assert!(!mimo_drafter_available(&request, dir.path(), &removed));
    }

    #[test]
    fn file_planning_preserves_auto_vision_for_bundled_towers_and_explicit_off() {
        use cuteafd_loader::plan::testing::*;
        use cuteafd_loader_plan::plan::MediaMode;
        for mut config in [serde_json::json!({"model_type":"inkling2"}),
            serde_json::json!({"model_type":"minimax_m3_vl", "vision_config":{}}),
            serde_json::json!({"model_type":"deepseek_v4", "architectures":["DeepseekV4ForCausalLM"]})] {
            let dir = tempfile::tempdir().unwrap();
            config["architectures"] = match config["model_type"].as_str().unwrap() {
                "inkling2" => serde_json::json!(["Inkling2ForConditionalGeneration"]),
                "minimax_m3_vl" => serde_json::json!(["MiniMaxM3SparseForConditionalGeneration"]),
                _ => config["architectures"].clone(),
            };
            write_snapshot(dir.path(), &config, &[t("unused.weight", "BF16", &[2])], None);
            let mut request = args(dir.path(), 4, false);
            request.speculator = "off".into();
            request.vision = MediaMode::Auto;
            assert_eq!(file_args(request.clone(), dir.path()).unwrap().vision, MediaMode::Auto);
            let config_path = dir.path().join("launch.config");
            std::fs::write(&config_path, "VISION=off\nSPECULATOR=off\n").unwrap();
            request.config = Some(config_path);
            assert_eq!(file_args(request, dir.path()).unwrap().vision, MediaMode::Off);
        }
    }

    #[test]
    fn step5_mtp_defaults_on_and_preserves_admitted_depth() {
        use cuteafd_loader_plan::plan::spec::DraftOwnership;
        let dir = tempfile::tempdir().unwrap();
        let mut automatic = args(dir.path(), 6, false);
        automatic.layout = true;
        resolve_speculator(&mut automatic, dir.path(), "step5", &Default::default()).unwrap();
        assert_eq!(automatic.speculator, "mtp");
        assert_eq!(automatic.native_mtp_layers, 3);
        assert_eq!(options(&automatic).unwrap().layout.unwrap().native_mtp_layers, 3);
        for disabled in ["flag", "config", "depth"] {
            let mut request = args(dir.path(), 6, false);
            let cfg = if disabled == "config" {
                std::collections::BTreeMap::from([("SPECULATOR".into(), "off".into())])
            } else { Default::default() };
            if disabled == "flag" { request.no_speculator = true; }
            if disabled == "depth" { request.native_mtp_layers = 0; }
            resolve_speculator(&mut request, dir.path(), "step5", &cfg).unwrap();
            assert_eq!(request.speculator, "off", "{disabled}");
            assert_eq!(DraftOwnership::selected("step5", &request.speculator), DraftOwnership::None);
        }
        for depth in 1..=3 {
            for configured in [false, true] {
                let mut request = args(dir.path(), 6, false);
                request.layout = true;
                request.rtx = 2;
                request.native_mtp_layers = depth;
                let cfg = if configured {
                    std::collections::BTreeMap::from([("SPECULATOR".into(), "mtp".into())])
                } else {
                    request.speculator = "mtp".into();
                    Default::default()
                };
                resolve_speculator(&mut request, dir.path(), "step5", &cfg).unwrap();
                assert_eq!(request.speculator, "mtp");
                assert_eq!(DraftOwnership::selected("step5", &request.speculator), DraftOwnership::NativeMtp);
                assert_eq!(options(&request).unwrap().layout.unwrap().native_mtp_layers, depth);
            }
        }
    }

    #[test]
    fn planner_and_glm_flash_share_auto_default_and_explicit_off() {
        use clap::Parser;
        use cuteafd_loader_plan::plan::MediaMode;
        for command in ["plan", "serve-glmf"] {
            for mode in [None, Some("off")] {
                let mut argv = vec!["cuteafd", command, "--snapshot", "/not-read", "--native-lib", "/not-loaded"];
                if command == "plan" { argv = vec!["cuteafd", command, "/not-read"]; }
                if let Some(mode) = mode { argv.extend(["--vision", mode]); }
                let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
                let expected = if mode.is_some() { MediaMode::Off } else { MediaMode::Auto };
                assert_eq!(crate::resolve_vision(cli.vision, None), expected);
                match cli.command {
                    crate::cli::Commands::Plan(args) => assert_eq!(args.vision, MediaMode::Auto),
                    crate::cli::Commands::ServeGlmf(args) => assert_eq!(args.vision, MediaMode::Auto),
                    _ => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn spark_range_cli_is_header_only_and_excludes_other_output_modes() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--spark-range", "--json"]).unwrap();
        let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan") };
        assert!(args.spark_range && args.json);
        for mode in ["--deployment", "--files", "--fetch"] {
            assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--spark-range", mode]).is_err());
        }
    }

    #[test]
    fn replicas_require_an_explicit_layout_inventory() {
        let mut request = args(std::path::Path::new("/not-read"), 4, false);
        request.layout = false;
        request.vision_replicas = 2;
        assert!(matches!(options(&request), Err(PlanError::InvalidOption { option: "--vision-replicas", .. })));
        request.layout = true;
        assert_eq!(options(&request).unwrap().layout.unwrap().vision_replicas, 2);
    }

    #[test]
    fn gpu_memory_cap_bounds_every_layout_gpu_and_rejects_percentages() {
        use clap::Parser;
        for (size, bytes) in [("32GiB", 32u64 << 30), ("34359738368", 32 << 30), ("32768MiB", 32 << 30), ("40GB", 40_000_000_000)] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout", "--rtx", "2",
                "--gpu-memory-cap", size]).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.memory = cli.memory;
            let options = options(&args).unwrap();
            assert_eq!(options.coordinator_gpu_budget_bytes, bytes);
            assert_eq!(options.layout.unwrap().rtx_bytes, vec![bytes; 2]);
            assert_eq!(options.coordinator_budget_bytes, bytes);
        }
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read"]).unwrap();
        let crate::cli::Commands::Plan(plan_args) = cli.command else { panic!("plan") };
        assert!(options(&plan_args).unwrap().layout.is_none());
        for invalid in ["50%", "-1GiB", "NaN", "32TB", "GiB"] {
            assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--gpu-memory-cap", invalid]).is_err(),
                "{invalid}");
        }
        for removed in ["--coordinator-gpu-budget-gib", "--rtx-budget-gib", "--rtx-gib"] {
            assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", removed, "32"]).is_err(), "{removed}");
        }
        let mut invalid = PlanOptions::default();
        invalid.coordinator_gpu_budget_bytes = 0;
        assert!(matches!(invalid.validate(), Err(PlanError::InvalidOption { option: "coordinator GPU budget", .. })));
    }

    #[test]
    fn simulated_5090_layout_uses_the_explicit_physical_sm_count() {
        use clap::Parser;
        for (args, sms) in [(&[][..], 170), (&["--physical-sms", "170"][..], 170),
                            (&["--physical-sms", "188"][..], 188)] {
            let cli = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", "/not-read", "--layout", "--rtx", "2",
                "--gpu-memory-cap", "32GiB",
            ].into_iter().chain(args.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut plan) = cli.command else { panic!("plan") };
            plan.memory = cli.memory;
            let layout = options(&plan).unwrap().layout.unwrap();
            assert_eq!(layout.rtx_bytes, vec![32 << 30; 2]);
            // Kimi sizes the drafter on the head rank, a separate GPU in TP2.
            assert_eq!(layout.coordinator_sms(1), sms);
        }
    }

    #[test]
    fn v41_prefix_and_worker_layout_match_launch_arguments() {
        let mut args = args(std::path::Path::new("/not-read"), 4, false);
        let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() };
        for entries in [0, 1, 20, 128] {
            args.prefix_cache_entries = Some(entries);
            for (rows, capacity) in [(0, 4096), (80, 256), (256, 256), (1024, 1024), (2048, 4096)] {
                args.prefill_rows = rows;
                v41_layout(&mut layout, &args);
                assert_eq!(layout.prefix_slots, None);
                assert_eq!(layout.spark_capacity_rows, capacity);
            }
        }
        args.prefix_slots = Some(8);
        v41_layout(&mut layout, &args);
        assert_eq!(layout.prefix_slots, Some(8));
    }

    #[test]
    fn explicit_spark_hosts_are_validated_before_planning() {
        let cfg = |hosts: &str| std::collections::BTreeMap::from([
            ("SPARK_HOSTS".into(), hosts.into()), ("SPARK_0_HOST".into(), "custom".into())]);
        assert_eq!(spark_hosts_count(&cfg("ostrich,custom")).unwrap(), Some(2));
        let mut eight = cfg("worker0,worker1,worker2,worker3,worker4,worker5,worker6,worker7");
        for rank in 0..8 { eight.insert(format!("SPARK_{rank}_HOST"), format!("worker{rank}")); }
        assert_eq!(spark_hosts_count(&eight).unwrap(), Some(8));
        for hosts in ["ostrich,ostrich", "ostrich,", ",ostrich", "ostrich, emu", "unknown"] {
            assert!(spark_hosts_count(&cfg(hosts)).is_err(), "{hosts}");
        }
    }

    #[test]
    fn gpu_memory_cap_is_global_on_either_side_of_the_subcommand() {
        use clap::Parser;
        let parse = |before: bool| {
            let argv = if before {
                vec!["cuteafd", "--gpu-memory-cap", "31.8GiB", "plan", "/not-read", "--layout"]
            } else {
                vec!["cuteafd", "plan", "/not-read", "--layout", "--gpu-memory-cap", "31.8GiB"]
            };
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.memory = cli.memory;
            let mut selected = options(&args).unwrap();
            selected.layout.as_mut().unwrap().host_memory = Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram);
            selected
        };
        let expected = parse(false);
        let snapshot = tempfile::tempdir().unwrap();
        write_snapshot(snapshot.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let expected_report = serde_json::to_value(plan(snapshot.path(), &expected).unwrap()).unwrap();
        let actual = parse(true);
        assert_eq!(serde_json::to_value(plan(snapshot.path(), &actual).unwrap()).unwrap(), expected_report);
        assert_eq!(actual.layout.unwrap().rtx_bytes, expected.layout.as_ref().unwrap().rtx_bytes);
        // The same decimal size the serving cap would install.
        let serving = cuteafd_core::serving_capacity::GpuMemoryBudget::from_gib(31.8).unwrap();
        assert_eq!(expected.layout.unwrap().rtx_bytes, vec![serving.0]);
    }

    #[test]
    fn weight_budget_is_global_and_independent_of_total_memory() {
        use clap::Parser;
        for argv in [
            vec!["cuteafd", "--coordinator-weight-budget-gib", "10", "plan", "/not-read", "--layout"],
            vec!["cuteafd", "plan", "/not-read", "--layout", "--coordinator-weight-budget-gib", "10"],
        ] {
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.coordinator_weight_budget_gib = cli.coordinator_weight_budget_gib;
            let options = options(&args).unwrap();
            assert_eq!(options.coordinator_budget_bytes, 10 << 30);
            assert_eq!(options.layout.unwrap().rtx_bytes, vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES]);
        }
    }

    #[test]
    fn named_config_hosts_select_inventory_and_placeholders_are_simulated() {
        let directory = tempfile::tempdir().unwrap();
        let config = directory.path().join("hosts.config");
        let mut request = args(std::path::Path::new("/not-read"), 2, false);
        request.memory.spark_memory_cap = None;
        request.config = Some(config.clone());
        request.deployment_peers = vec!["192.0.2.1:19441".into(), "192.0.2.2:19441".into()];
        std::fs::write(&config, "SPARK_0_HOST=rhea\nSPARK_1_HOST=ostrich\n").unwrap();
        let layout = options(&request).unwrap().layout.unwrap();
        assert_eq!(layout.spark_capacity(0), cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("rhea").unwrap());
        assert_eq!(layout.spark_capacity(1), cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("ostrich").unwrap());
        std::fs::write(&config, "SPARK_0_HOST=unknown\n").unwrap();
        request.spark_ranks = Some(0);
        assert!(options(&request).unwrap().layout.unwrap().spark_rank_bytes.is_empty());
        request.spark_ranks = Some(2);
        let error = options(&request).unwrap_err().to_string();
        assert!(error.contains("unknown") && error.contains("spark_memory.json"));
        std::fs::write(&config, "SPARK_0_HOST=REPLACE-ME-spark-0\n").unwrap();
        assert_eq!(options(&request).unwrap().layout.unwrap().spark_capacities(6),
            cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(2));
    }

    #[test]
    fn deployment_peers_select_measured_rank_capacities_and_explicit_wins() {
        let mut request = args(std::path::Path::new("/not-read"), 2, false);
        request.memory.spark_memory_cap = None;
        request.deployment_peers = vec!["10.55.0.5:19441".into(), "10.55.0.1:19441".into()];
        let layout = options(&request).unwrap().layout.unwrap();
        assert_eq!(layout.spark_capacities(2), vec![
            cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("rhea").unwrap(),
            cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("ostrich").unwrap()]);
        request.deployment_peers[0] = "unknown:19441".into();
        assert!(options(&request).is_err());
        request.memory.spark_memory_cap = Some(82 << 30);
        assert_eq!(options(&request).unwrap().layout.unwrap().spark_capacities(2), vec![82 << 30; 2]);
    }

    #[test]
    fn spark_encoder_admission_honors_runtime_budget() {
        let mut request = args(std::path::Path::new("/not-read"), 4, false);
        request.memory.spark_memory_cap = Some(82 << 30);
        let options = options(&request).unwrap();
        assert_eq!(options.spark_budget_bytes, Some(82 << 30));
        let layout = options.layout.unwrap();
        assert_eq!(layout.spark_allocation_budget_bytes, Some(82 << 30));
        assert_eq!(layout.spark_bytes, 82 << 30);
    }

    #[test]
    fn unset_spark_budget_preserves_separate_defaults() {
        let mut request = args(std::path::Path::new("/not-read"), 4, false);
        request.memory.spark_memory_cap = None;
        let options = options(&request).unwrap();
        assert_eq!(options.spark_budget_bytes, None);
        assert_eq!(options.maximum_spark_capacity(), cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(4).into_iter().max().unwrap());
        let layout = options.layout.unwrap();
        assert_eq!(layout.spark_allocation_budget_bytes, None);
        assert_eq!(layout.spark_capacities(6), cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes_for(4));
    }

    #[test]
    fn glm5_draft_representation_reaches_the_layout() {
        use clap::Parser;
        for (extra, bf16) in [(&[][..], false), (&["--glm5-draft-bf16"][..], true)] {
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan") };
            let layout = options(&args).unwrap().layout.unwrap();
            assert_eq!(layout.glm5_draft_bf16, bf16);
            assert!(!layout.mimo_draft_bf16, "GLM's representation must not affect MiMo");
        }
    }

    #[test]
    fn glm_flash_precision_reaches_the_layout_without_duplicate_heads() {
        use clap::Parser;
        use crate::families::glm5_flash::{fp8::KdaFp8, engine::KdaState};
        let parse = |extra: &[&str]| {
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan") };
            args
        };
        use crate::families::glm5_flash::head::GlmfHeadFormat;
        let defaults = parse(&[]);
        assert_eq!((defaults.kda_fp8, defaults.kda_state, defaults.head_format),
            (KdaFp8::Off, KdaState::F32, GlmfHeadFormat::Auto));
        for state in ["f32", "bf16", "bf16-tile"] {
            for kda in ["off", "row128", "channel"] {
                for (head, format) in [("true", GlmfHeadFormat::Fp8), ("false", GlmfHeadFormat::Bf16),
                    ("packed", GlmfHeadFormat::Packed), ("fp8", GlmfHeadFormat::Fp8), ("bf16", GlmfHeadFormat::Bf16)] {
                    let args = parse(&["--kda-state", state, "--kda-fp8", kda, "--fp8-head", head]);
                    let layout = options(&args).unwrap().layout.unwrap();
                    assert_eq!(layout.kda_state.bytes(), if state == "f32" { 4 } else { 2 });
                    assert_eq!(layout.kda_state.program("m4096"), match state {
                        "f32" => "kda_m4096", "bf16" => "kda_s16_m4096", _ => "kda_s16t_m4096",
                    });
                    assert_eq!(layout.glmf_representation.kda_fp8, kda != "off");
                    assert_eq!(layout.glmf_representation.head, format);
                }
            }
        }
        assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout", "--fp8-head", "maybe"]).is_err());
        let tensor = parse(&["--target-head", "tensor"]);
        assert!(validate_glmf_precision(&tensor, "glm5_flash").is_err());
        assert!(validate_glmf_precision(&tensor, "glm5").is_ok());
        // The packed head runs its own exact GEMV: an explicit tensor route is refused, exact is inert.
        let packed_tensor = parse(&["--fp8-head", "packed", "--target-head", "tensor"]);
        let error = validate_glmf_precision(&packed_tensor, "glm5_flash").unwrap_err().to_string();
        assert!(error.contains("exact 12-bit"), "{error}");
        assert!(validate_glmf_precision(&parse(&["--fp8-head", "packed", "--target-head", "exact"]), "glm5_flash").is_ok());
        for target in ["exact", "tensor"] {
            for draft in ["exact", "tensor"] {
                let layout = options(&parse(&["--fp8-head", "false", "--target-head", target,
                    "--draft-head", draft])).unwrap().layout.unwrap();
                assert_eq!(layout.glmf_representation.head, GlmfHeadFormat::Bf16);
                assert_eq!(layout.drafter_bytes, 0, "head arithmetic must not add a weight copy");
            }
        }
    }

    #[test]
    fn dense_dspark_pins_qualified_revision_and_preserves_overrides() {
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &serde_json::json!({"model_type":"qwen3_5", "text_config": {
            "model_type":"qwen3_5_text", "hidden_size":5120}}), &[t("unused.weight", "BF16", &[2])], None);
        let home = tempfile::tempdir().unwrap();
        let repo = home.path().join("hub/models--RadixArk--Qwen3.8-27B-DSpark");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "unavailable-main").unwrap();
        let config = target.path().join("launch.config");
        for selected in [None, Some("explicit-revision")] {
            let revision = selected.unwrap_or("85ef153be924f17ce4bf62726954eeaa4a73e854");
            let draft = repo.join("snapshots").join(revision);
            std::fs::create_dir_all(&draft).unwrap();
            std::fs::write(&config, selected.map_or_else(String::new,
                |revision| format!("SPECULATOR_MODEL_REVISION={revision}\n"))).unwrap();
            let mut input = args(target.path(), 0, false);
            input.hf_home = Some(home.path().into());
            input.config = Some(config.clone());
            let resolved = file_args(input, target.path()).unwrap();
            assert_eq!(resolved.speculator, "dspark");
            assert_eq!(resolved.drafter_snapshot, Some(draft));
        }
    }

    #[test]
    fn dense_kv_defaults_to_i8_and_preserves_explicit_formats() {
        use clap::Parser;
        use cuteafd_core::GqaRowServingLayout;
        for (extra, expected) in [(&[][..], GqaRowServingLayout::I8),
            (&["--gqa-kv-cache", "bf16"][..], GqaRowServingLayout::Bf16),
            (&["--gqa-kv-cache", "fp8"][..], GqaRowServingLayout::Fp8),
            (&["--gqa-kv-cache", "i8"][..], GqaRowServingLayout::I8)] {
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            resolve_family_config(&mut args, "qwen3_5", &Default::default()).unwrap();
            assert_eq!(options(&args).unwrap().layout.unwrap().dense_qwen_kv, expected);
        }
    }

    #[test]
    fn dense_qwen_draft_kv_defaults_to_i8_for_dspark_and_bf16_for_mtp() {
        use clap::Parser;
        use cuteafd_core::GqaPlaneKvLayout;
        use cuteafd_loader::plan::testing::*;
        let target = tempfile::tempdir().unwrap();
        write_snapshot(target.path(), &serde_json::json!({"model_type":"qwen3_5", "text_config": {
            "model_type":"qwen3_5_text", "hidden_size":5120, "mtp_num_hidden_layers": 1}}),
            &[t("unused.weight", "BF16", &[2])], None);
        let parse = |extra: &[&str]| {
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", target.path().to_str().unwrap(), "--layout"]
                    .into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan") };
            args
        };
        // External dSpark (default on 27B) defaults to i8 and accepts explicit bf16/fp8.
        for (extra, cfg_pairs, expected) in [
            (&[][..], &[][..], GqaPlaneKvLayout::I8),
            (&["--speculator", "dspark"][..], &[][..], GqaPlaneKvLayout::I8),
            (&["--draft-kv-cache", "bf16"][..], &[][..], GqaPlaneKvLayout::Bf16),
            (&["--draft-kv-cache", "fp8"][..], &[][..], GqaPlaneKvLayout::Fp8),
            (&[][..], &[("DRAFT_KV_CACHE", "bf16")][..], GqaPlaneKvLayout::Bf16),
            (&[][..], &[("DRAFT_KV_CACHE", "fp8")][..], GqaPlaneKvLayout::Fp8),
        ] {
            let mut plan_args = parse(extra);
            let cfg: std::collections::BTreeMap<String, String> = cfg_pairs.iter()
                .map(|(k, v)| (k.to_string(), v.to_string())).collect();
            resolve_family_config(&mut plan_args, "qwen3_5", &cfg).unwrap();
            resolve_speculator(&mut plan_args, target.path(), "qwen3_5", &cfg).unwrap();
            assert_eq!(plan_args.speculator, "dspark");
            assert_eq!(plan_args.kv.dense_qwen_draft, expected, "{extra:?} {cfg_pairs:?}");
            assert_eq!(options(&plan_args).unwrap().layout.unwrap().dense_qwen_draft_kv_format(), expected);
        }
        // Native MTP defaults cleanly to bf16 when DRAFT_KV_CACHE is unset, accepts explicit bf16/fp8,
        // and still fails closed on explicit i8 (CLI flag or config key).
        for (extra, cfg_pairs, expected) in [
            (&["--speculator", "mtp"][..], &[][..], GqaPlaneKvLayout::Bf16),
            (&[][..], &[("SPECULATOR", "mtp")][..], GqaPlaneKvLayout::Bf16),
            (&["--speculator", "mtp", "--draft-kv-cache", "fp8"][..], &[][..], GqaPlaneKvLayout::Fp8),
            (&[][..], &[("SPECULATOR", "mtp"), ("DRAFT_KV_CACHE", "bf16")][..], GqaPlaneKvLayout::Bf16),
        ] {
            let mut plan_args = parse(extra);
            let cfg: std::collections::BTreeMap<String, String> = cfg_pairs.iter()
                .map(|(k, v)| (k.to_string(), v.to_string())).collect();
            resolve_family_config(&mut plan_args, "qwen3_5", &cfg).unwrap();
            resolve_speculator(&mut plan_args, target.path(), "qwen3_5", &cfg).unwrap();
            assert_eq!(plan_args.speculator, "mtp");
            assert_eq!(plan_args.kv.dense_qwen_draft, expected, "{extra:?} {cfg_pairs:?}");
            assert_eq!(options(&plan_args).unwrap().layout.unwrap().dense_qwen_draft_kv_format(), expected);
        }
        for (extra, cfg_pairs) in [
            (&["--speculator", "mtp", "--draft-kv-cache", "i8"][..], &[][..]),
            (&[][..], &[("SPECULATOR", "mtp"), ("DRAFT_KV_CACHE", "i8")][..]),
            (&["--speculator", "mtp"][..], &[("DRAFT_KV_CACHE", "i8")][..]),
        ] {
            let mut plan_args = parse(extra);
            let cfg: std::collections::BTreeMap<String, String> = cfg_pairs.iter()
                .map(|(k, v)| (k.to_string(), v.to_string())).collect();
            resolve_family_config(&mut plan_args, "qwen3_5", &cfg).unwrap();
            let err = resolve_speculator(&mut plan_args, target.path(), "qwen3_5", &cfg).unwrap_err();
            assert!(format!("{err:#}").contains("i8"), "{extra:?} {cfg_pairs:?}: {err:#}");
        }
    }

    #[test]
    fn mimo_draft_kv_defaults_to_i8_while_muse_stays_fp8() {
        use clap::Parser;
        use cuteafd_core::WindowedPlaneKvLayout;
        let parse = |extra: &[&str]| {
            let cli = crate::cli::Cli::try_parse_from(
                ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(args) = cli.command else { panic!("plan") };
            args
        };
        for (extra, cfg_pairs, expected) in [
            (&[][..], &[][..], WindowedPlaneKvLayout::I8),
            (&["--draft-kv-cache", "fp8"][..], &[][..], WindowedPlaneKvLayout::Fp8),
            (&["--draft-kv-cache", "bf16"][..], &[][..], WindowedPlaneKvLayout::Bf16),
            (&["--draft-kv-cache", "i8"][..], &[][..], WindowedPlaneKvLayout::I8),
            (&[][..], &[("DRAFT_KV_CACHE", "fp8")][..], WindowedPlaneKvLayout::Fp8),
            (&[][..], &[("DRAFT_KV_CACHE", "bf16")][..], WindowedPlaneKvLayout::Bf16),
        ] {
            let mut plan_args = parse(extra);
            let cfg: std::collections::BTreeMap<String, String> = cfg_pairs.iter()
                .map(|(k, v)| (k.to_string(), v.to_string())).collect();
            resolve_family_config(&mut plan_args, "mimo_v2", &cfg).unwrap();
            let layout = options(&plan_args).unwrap().layout.unwrap();
            assert_eq!(layout.mimo_draft_format(), expected, "{extra:?} {cfg_pairs:?}");
        }
        // Muse Spark keeps its fp8 default when DRAFT_KV_CACHE is unset.
        let mut muse_args = parse(&[]);
        resolve_family_config(&mut muse_args, "muse_spark", &Default::default()).unwrap();
        let muse_layout = options(&muse_args).unwrap().layout.unwrap();
        assert_eq!(muse_layout.windowed_draft_format(), WindowedPlaneKvLayout::Fp8);
    }

    #[test]
    fn glm_flash_index_cache_reaches_the_layout() {
        use clap::Parser;
        use cuteafd_loader_placement::serving_capacity::GlmfIndexCache;
        let parse = |extra: &[&str]| crate::cli::Cli::try_parse_from(
            ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied()));
        for (extra, index) in [(&[][..], GlmfIndexCache::Keys),
            (&["--index-cache", "keys"][..], GlmfIndexCache::Keys),
            (&["--index-cache", "compact"][..], GlmfIndexCache::Compact)] {
            let crate::cli::Commands::Plan(args) = parse(extra).unwrap().command else { panic!("plan") };
            assert_eq!(options(&args).unwrap().layout.unwrap().glmf_index, index);
        }
        assert!(parse(&["--index-cache", "auto"]).is_err());
    }

    #[test]
    fn glm_flash_prefix_marks_reach_the_layout() {
        use clap::Parser;
        let parse = |extra: &[&str]| crate::cli::Cli::try_parse_from(
            ["cuteafd", "plan", "/not-read", "--layout"].into_iter().chain(extra.iter().copied()));
        for (extra, pool) in [(&[][..], false), (&["--prefix-marks", "arena"][..], false),
            (&["--prefix-marks", "pool"][..], true)] {
            let crate::cli::Commands::Plan(args) = parse(extra).unwrap().command else { panic!("plan") };
            assert_eq!(options(&args).unwrap().layout.unwrap().glmf_pool_marks, pool);
        }
        assert!(parse(&["--prefix-marks", "host"]).is_err());
    }

    /// The flags the launcher's encoder placement plan passes for GLM 5.3 Flash size its layout as
    /// serve-glmf allocates: its recurrent state holds max(--slots 8, --max-sequences) slots
    /// (`serve.rs`, `engine_args.slots.max(args.max_sequences)`) and its mark arena counts
    /// min(--max-sequences, DECODE_ROWS = 64) lanes (`serve.rs`, `prefix.mark_rule(lanes)`), over the
    /// entries and mark budget it gets. The launcher passes those counts as --state-slots and
    /// --mark-lanes beside --concurrency; without them the planner derives both from --concurrency.
    #[test]
    fn glm_flash_serving_knobs_reach_the_layout() {
        use clap::Parser;
        let mut config = cuteafd_loader_placement::plan::testing::glm5_flash_config(45);
        config["text_config"]["layer_types"] = serde_json::json!((0..45)
            .map(|l| if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
        let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&config).unwrap();
        let rank = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_cache_geometry(&cfg, 45).unwrap().ranks[0];
        // The standard 45-layer FP32-state geometry: a mark and a sequence's state are 147,619,840 B.
        let (mark, per_sequence) = (rank.retained_mark_bytes, rank.active_state_per_sequence_bytes);
        assert_eq!((mark, per_sequence), (147_619_840, 147_619_840));
        let snapshot = tempfile::tempdir().unwrap();
        write_snapshot(snapshot.path(), &config, &cuteafd_loader_glm5_flash::plan::testing::glm5_flash_tensors(&config), None);
        let model = snapshot.path().display().to_string();
        let layout = |extra: &[&str]| {
            let argv = ["cuteafd", "plan", model.as_str(), "--layout", "--spark-ranks", "4", "--rtx", "1",
                "--gpu-memory-cap", "96GiB", "--pool-tokens", "0", "--drafter-gib", "2"];
            let cli = crate::cli::Cli::try_parse_from(argv.into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.memory = cli.memory;
            options(&args).unwrap()
        };
        // (marks, state) bytes on the GPU.
        let planned = |extra: &[&str]| {
            let memory = plan(std::path::Path::new(&model), &layout(extra)).unwrap().memory_layout.unwrap();
            let group = |name: &str| memory.devices[0].items.iter().filter(|i| i.group == name).map(|i| i.bytes)
                .sum::<u64>();
            (group("marks"), group("KDA state and replay") + group("DSA index tails and replay") + group("commit tables"))
        };
        let state = |slots: u64| rank.fixed_state_bytes + per_sequence * slots + rank.speculative_replay_bytes;
        // serve-glmf's own counts for `sequences`, `entries` and a mark budget (MiB).
        let served = |sequences: u64, entries: u64, mib: u64| {
            let (slots, lanes) = (cuteafd_core::concurrency::state_slots(sequences), sequences);
            (cuteafd_core::prefix::mark_slots_with_host(lanes, entries, mark, mib << 20, true) * mark, state(slots))
        };
        // The launcher's arguments for CONCURRENCY, PREFIX_CACHE_ENTRIES and PREFIX_CACHE_MARK_MIB.
        let launcher = |sequences: u64, entries: u64, mib: Option<u64>| {
            let mut argv = vec!["--concurrency".to_string(), sequences.to_string(), "--state-slots".into(),
                cuteafd_core::concurrency::state_slots(sequences).to_string(), "--mark-lanes".into(), sequences.to_string(),
                "--prefix-cache-entries".into(), entries.to_string()];
            if let Some(mib) = mib { argv.extend(["--prefix-cache-mark-mib".into(), mib.to_string()]); }
            argv
        };
        for (sequences, entries, mib) in [(1, 0, None), (1, 20, None), (5, 6, Some(1971)), (8, 20, None),
            (16, 20, None), (16, 6, Some(1971)), (64, 20, None)] {
            let argv = launcher(sequences, entries, mib);
            let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
            assert_eq!(planned(&argv), served(sequences, entries, mib.unwrap_or(2048)), "{argv:?}");
        }
        // Host-on reserves a fixed staging working set even when mark lanes change.
        let staging = cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS;
        assert_eq!(planned(&launcher(1, 0, None).iter().map(String::as_str).collect::<Vec<_>>()), (0, state(1)));
        assert_eq!(planned(&["--concurrency", "1", "--prefix-cache-entries", "0"]), (0, state(1)));
        for concurrency in [16, 64] {
            let args = launcher(concurrency, 20, None);
            assert_eq!(planned(&args.iter().map(String::as_str).collect::<Vec<_>>()),
                (staging * mark, state(cuteafd_core::concurrency::state_slots(concurrency))));
            assert_eq!(planned(&["--concurrency", &concurrency.to_string()]),
                (staging * mark, state(cuteafd_core::concurrency::state_slots(concurrency))));
        }
        let default_sequences = cuteafd_core::serving_capacity::LARGE_CARD_DEFAULT_CONCURRENCY;
        assert_eq!(planned(&[]), served(default_sequences, 20, 2048));
        // Host-off retention remains budgeted separately from the C active state slots.
        assert_eq!(planned(&["--host-cache-bytes", "0", "--concurrency", "16"]), (cuteafd_core::prefix::mark_slots_for(16, 20, mark, 2048 << 20) * mark, state(16)));
        // Only a budget that is not set follows the pool. 2048 as a setting is 2048, and 0 is none.
        let marks_of = |extra: &[&str]| {
            use clap::Parser;
            let argv = ["cuteafd", "plan", model.as_str(), "--layout", "--spark-ranks", "4", "--rtx", "1", "--gpu-memory-cap",
                "96GiB", "--pool-tokens", "0", "--drafter-gib", "2", "--host-cache-bytes", "0", "--concurrency", "16"];
            let cli = crate::cli::Cli::try_parse_from(argv.into_iter().chain(extra.iter().copied())).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.memory = cli.memory;
            let (report, setting) = plan_marks(&args, &options(&args).unwrap(), &config,
                |options| plan(std::path::Path::new(&model), options)).unwrap();
            let bytes = report.memory_layout.unwrap().devices[0].items.iter().filter(|i| i.group == "marks").map(|i| i.bytes).sum::<u64>();
            (bytes / mark, setting)
        };
        assert_eq!(marks_of(&["--prefix-cache-mark-mib", "2048"]), (14, None));
        assert_eq!(marks_of(&["--prefix-cache-mark-mib", "0"]), (0, None));
        assert_eq!(marks_of(&["--prefix-cache-entries", "0"]), (0, None));
        let (slots, raised) = marks_of(&[]);
        let raised = raised.expect("the pool pays for more than 14 marks");
        assert!(slots > 14 && raised.value == (slots * mark).div_ceil(1 << 20), "{slots} {raised:?}");
        assert!(raised.provenance.starts_with(&format!("auto: {slots} prefix marks instead of 14, for ")), "{raised:?}");
        assert_eq!(marks_of(&["--prefix-cache-mark-mib", &raised.value.to_string()]), (slots, None));
        // The other knobs serve-glmf gets reach the layout as given.
        let custom = layout(&["--concurrency", "16", "--state-slots", "16", "--mark-lanes", "16",
            "--prefix-cache-entries", "6", "--prefix-cache-mark-mib", "1971", "--replay-records", "shared"]);
        let knobs = custom.layout.as_ref().unwrap();
        assert_eq!((knobs.concurrency, knobs.state_slots, knobs.glmf_mark_lanes, knobs.mimo_prefix_entries,
            knobs.mimo_prefix_mark_bytes, knobs.glmf_shared_replay, knobs.glmf_auto_replay),
            (16, Some(16), Some(16), 6, 1971 << 20, true, false));
        let auto_replay = layout(&["--replay-records", "auto"]);
        let auto_knobs = auto_replay.layout.as_ref().unwrap();
        assert_eq!((auto_knobs.glmf_shared_replay, auto_knobs.glmf_auto_replay), (false, true));
        for zero in ["--state-slots", "--mark-lanes"] {
            assert!(crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout", zero, "0"]).is_err());
        }
    }

    #[test]
    fn layout_refuses_full_storage_shortfall_even_when_weights_fit() {
        let snapshot = tempfile::tempdir().unwrap();
        write_snapshot(snapshot.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let tiny = PlanArgs { memory: crate::cli::MemoryArgs { gpu_memory_cap: Some(2 << 30), ..args(snapshot.path(), 4, true).memory },
            ..args(snapshot.path(), 4, true) };
        let mut weight_only = options(&tiny).unwrap();
        weight_only.layout = None;
        assert_eq!(weight_only.coordinator_budget_bytes, 80 << 30);
        assert_eq!(weight_only.coordinator_gpu_budget_bytes, 2 << 30);
        let inventory = plan(snapshot.path(), &weight_only).unwrap();
        assert!(!inventory.fits && !inventory.placement_supported && !inventory.executable());
        assert!(inventory.hints.iter().any(|h| h.what.contains("MiMo placement")
            && h.what.contains("memory budget 'rtx0'")), "{:?}", inventory.hints);
        let report = plan(snapshot.path(), &options(&tiny).unwrap()).unwrap();
        assert!(!report.fits && !report.executable());
        assert!(report.hints.iter().any(|h| h.what.contains("MiMo placement")
            && h.what.contains("memory budget 'rtx0'")), "{:?}", report.hints);
        let error = run_plan(tiny).unwrap_err();
        assert!(error.to_string().contains("is not servable"), "{error:#}");
    }

    #[test]
    fn resident_weight_shortfall_refuses_even_when_storage_is_sufficient() {
        let snapshot = tempfile::tempdir().unwrap();
        write_snapshot(snapshot.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        for layout in [false, true] {
            let request = PlanArgs { layout, memory: crate::cli::MemoryArgs { gpu_memory_cap: Some((95 << 30) + (1 << 29)),
                ..args(snapshot.path(), 4, true).memory }, ..args(snapshot.path(), 4, true) };
            let admitted = plan(snapshot.path(), &options(&request).unwrap()).unwrap();
            assert!(admitted.executable(), "{:?}", admitted.hints);
            let capped = PlanArgs { coordinator_weight_budget_gib: Some(0.125), ..request };
            let selected = options(&capped).unwrap();
            assert_eq!(selected.coordinator_budget_bytes, 128 << 20);
            assert_eq!(selected.coordinator_gpu_budget_bytes, (95 << 30) + (1 << 29));
            let refused = plan(snapshot.path(), &selected).unwrap();
            assert!(!refused.fits && !refused.executable());
            use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoV2Config, families::mimo_v2::resident::MimoResidentLayout, families::mimo_v2::resident::MimoResidentOptions, families::mimo_v2::projection::MimoProjectionRepresentation as R};
            let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(snapshot.path()).unwrap();
            let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
            let ranks = selected.layout.as_ref().map_or(1, |options| options.rtx_bytes.len());
            use cuteafd_loader_mimo_v2::{families::mimo_v2::weight_policy::default_policy, families::mimo_v2::weight_policy::MimoDefaultPolicy};
            let qualified_fp8 = default_policy(&checkpoint, &cfg) == MimoDefaultPolicy::Fp8;
            let representation = |name: &str| {
                let tensor = checkpoint.tensors.iter().find(|tensor| tensor.meta.name == name).unwrap();
                if tensor.meta.dtype == cuteafd_core::DType::Bf16 && !qualified_fp8 { R::Bf16 } else { R::Fp8 }
            };
            let owners = MimoResidentLayout::new(&checkpoint, &cfg, &MimoResidentOptions {
                layers: cfg.layers, coordinator_ranks: ranks, checkpoint_tp: 1, native_mtp_layers: 0,
                gpu_embedding: true, head_format: representation("lm_head.weight"),
                output_formats: (0..cfg.layers).map(|layer| {
                    let name = format!("model.layers.{layer}.self_attn.o_proj.weight");
                    let format = representation(&name);
                    (name, format)
                }).collect(),
            }).unwrap();
            let required = owners.ranks[0].iter().map(|owner| owner.bytes).sum::<u64>();
            let refusal = format!("rtx0 resident weights need {required} bytes, over the {} byte weight budget", 128 << 20);
            assert!(refused.hints.iter().any(|h| h.what.contains(&refusal)), "{:?}", refused.hints);
            let error = run_plan(capped).unwrap_err();
            assert!(error.to_string().contains("is not servable"), "{error:#}");
        }
    }

    /// `cuteafd plan` plans the vision policy serve-glmf serves: automatic vision on a GLM 5.3 Flash
    /// checkpoint whose own chat template cannot mark images is off unless the launcher passes the
    /// template source; explicit placements, other families and unreadable chat files plan as given.
    #[test]
    fn glm_flash_auto_vision_plans_text_when_the_template_cannot_mark_images() {
        use clap::Parser;
        use crate::families::glm5_flash::serve::auto_vision_tests::{chat_files, MARKS_IMAGES, TEXT_ONLY};
        use cuteafd_loader_plan::plan::MediaMode;
        let snapshot = tempfile::tempdir().unwrap();
        let model = snapshot.path().display().to_string();
        let planned = |family: &str, extra: &[&str]| {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", model.as_str()].into_iter()
                .chain(extra.iter().copied())).unwrap();
            let vision = crate::resolve_vision(cli.vision, None);
            let crate::cli::Commands::Plan(mut args) = cli.command else { panic!("plan") };
            args.vision = vision;
            glm_flash_vision(&args, family, snapshot.path())
        };
        chat_files(snapshot.path(), TEXT_ONLY, true, None);
        assert_eq!(planned("glm5_flash", &[]), MediaMode::Off);
        assert_eq!(planned("glm5_flash", &["--vision", "auto"]), MediaMode::Off);
        assert_eq!(planned("glm5_flash", &["--chat-template-from", "zai-org/GLM-5.3-Flash"]), MediaMode::Auto);
        for mode in ["spark", "spark:1", "rtx", "rtx:0", "off"] {
            assert_eq!(planned("glm5_flash", &["--vision", mode]), mode.parse().unwrap(), "{mode}");
        }
        assert_eq!(planned("mimo_v2", &[]), MediaMode::Auto);
        // A plan reads headers: without the chat files it keeps the policy it was given.
        std::fs::remove_file(snapshot.path().join("tokenizer.json")).unwrap();
        assert_eq!(planned("glm5_flash", &[]), MediaMode::Auto);
        chat_files(snapshot.path(), MARKS_IMAGES, true, None);
        assert_eq!(planned("glm5_flash", &[]), MediaMode::Auto);
        chat_files(snapshot.path(), TEXT_ONLY, true, Some("zai-org/GLM-5.3-Flash"));
        assert_eq!(planned("glm5_flash", &[]), MediaMode::Auto);
        chat_files(snapshot.path(), TEXT_ONLY, false, None);
        assert_eq!(planned("glm5_flash", &[]), MediaMode::Auto);
    }

    #[test]
    fn require_ready_exits_by_verdict_and_options_fail_typed() {
        let flash = tempfile::tempdir().unwrap();
        write_snapshot(flash.path(), &mimo_flash_config(), &mimo_flash_tensors(), Some(1));
        let pro = tempfile::tempdir().unwrap();
        write_snapshot(pro.path(), &mimo_pro_config(), &mimo_pro_tensors(), Some(8));
        // Complete inventories at packaged worlds are servable.
        run_plan(args(flash.path(), 4, true)).unwrap();
        run_plan(args(pro.path(), 6, true)).unwrap();
        // No implicit local native package is installed in this CPU fixture.
        run_plan(args(pro.path(), 0, false)).unwrap();
        let local_error = run_plan(args(pro.path(), 0, true)).unwrap_err();
        assert!(local_error.to_string().contains("is not servable"), "{local_error:#}");
        assert!(plan(pro.path(), &options(&args(pro.path(), 0, false)).unwrap()).unwrap().hints
            .iter().any(|h| h.what.contains("BF16 package manifest")));
        // V2.6 Pro has no tp4 MXFP4 layout: a verdict, an error only with --require-ready.
        run_plan(args(pro.path(), 4, false)).unwrap();
        let error = run_plan(args(pro.path(), 4, true)).unwrap_err();
        assert!(error.to_string().contains("is not servable by this build"), "{error:#}");
        // Options that describe no deployment fail before the checkpoint is read.
        for (ranks, budget) in [(9, 100u64 << 30), (4, 0)] {
            let error = run_plan(PlanArgs { memory: crate::cli::MemoryArgs { spark_memory_cap: Some(budget), ..Default::default() },
                ..args(flash.path(), ranks, false) }).unwrap_err();
            assert!(matches!(error.downcast_ref::<PlanError>(), Some(PlanError::InvalidOption { .. })),
                "{ranks} ranks, {budget} bytes: {error:#}");
        }
    }

    #[test]
    fn ergo_cli_layout_plan_resolves_gqa_and_swa_kv_caches_and_refuses_i4_or_foreign_keys() {
        use clap::{CommandFactory, FromArgMatches};
        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(snapshot.path());
        let manifest = cuteafd_loader_placement::plan::testing::write_ergo_installed_inventory(snapshot.path());
        let model = snapshot.path().display().to_string();
        let manifest_str = manifest.display().to_string();
        // An empty HF home: the default drafter is never found on the test host.
        let hf_home = tempfile::tempdir().unwrap();
        let hf_home_str = hf_home.path().display().to_string();
        let run_cli = |extra: &[&str]| {
            let mut argv = vec![
                "cuteafd", "plan", model.as_str(), "--layout",
                "--rtx", "2", "--spark-ranks", "6",
                "--workspace-manifest", manifest_str.as_str(),
                "--hf-home", hf_home_str.as_str(),
            ];
            argv.extend_from_slice(extra);
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let crate::cli::Commands::Plan(mut args) = crate::cli::Cli::from_arg_matches(&matches).unwrap().command else {
                panic!("plan")
            };
            args.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
            args.test_host_memory = Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram);
            run_plan(args)
        };
        run_cli(&["--speculator", "off", "--gqa-kv-cache", "bf16", "--swa-kv-cache", "i8"]).unwrap();
        run_cli(&["--speculator", "off", "--gqa-kv-cache", "i8", "--swa-kv-cache", "fp8"]).unwrap();
        // The dSpark ring key applies (fp8 default, bf16, i8); without a drafter it charges nothing.
        run_cli(&["--speculator", "off", "--draft-kv-cache", "bf16"]).unwrap();
        run_cli(&["--speculator", "off", "--draft-kv-cache", "i8"]).unwrap();
        for bad in [
            &["--speculator", "off", "--gqa-kv-cache", "i4"][..],
            &["--speculator", "off", "--gqa-kv-cache", "i8:i4"][..],
            &["--speculator", "off", "--swa-kv-cache", "i4"][..],
            &["--speculator", "off", "--mla-kv-cache", "fp8"][..],
            &["--speculator", "off", "--draft-kv-cache", "i4"][..],
            // The default (dspark) and an explicit dspark need the pinned drafter checkpoint
            // (#530): a missing one refuses the plan rather than planning without it.
            &[][..],
            &["--speculator", "dspark"][..],
        ] {
            assert!(run_cli(bad).is_err(), "Ergo CLI plan should refuse {bad:?}");
        }
    }

    #[test]
    fn qwen4_moe_plan_resolves_gqa_kv_and_speculator_settings_without_disturbing_qwen4() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            qwen4_moe_fp8_config().to_string(),
        ).unwrap();
        assert_eq!(kv_cache_keys("qwen4_moe"), &[GQA_KV_CACHE, DRAFT_KV_CACHE]);
        assert_eq!(kv_cache_keys("qwen4"), &[GQA_KV_CACHE]);
        for choice in ["fp8", "bf16", "i8", "i8:i4", "i4"] {
            assert_eq!(resolved_kv("qwen4_moe", &[("GQA_KV_CACHE", choice)]).unwrap().qwen.to_string(), choice);
        }
        for foreign in ["MLA_KV_CACHE", "SWA_KV_CACHE"] {
            assert!(resolved_kv("qwen4_moe", &[(foreign, "fp8")]).is_err(), "qwen4_moe must refuse {foreign}");
        }
        for (choice, expected) in [("fp8", cuteafd_core::GqaPlaneKvLayout::Fp8),
            ("i8", cuteafd_core::GqaPlaneKvLayout::I8), ("bf16", cuteafd_core::GqaPlaneKvLayout::Bf16)] {
            assert_eq!(resolved_kv_with("qwen4_moe", &[("DRAFT_KV_CACHE", choice)], K2Serving::BUILD)
                .unwrap().draft_kv_cache, expected);
        }
        assert!(resolved_kv("qwen4_moe", &[("DRAFT_KV_CACHE", "i4")]).is_err());
        assert!(resolved_kv("qwen4", &[("DRAFT_KV_CACHE", "fp8")]).is_err());
        let cfg = std::collections::BTreeMap::new();
        let mut auto_req = args(dir.path(), 0, false);
        auto_req.rtx = 1;
        auto_req.speculator = "auto".into();
        resolve_speculator(&mut auto_req, dir.path(), "qwen4_moe", &cfg).unwrap();
        // The fixture checkpoint ships MTP layers, so auto on 1 RTX/0 Sparks drafts with native MTP (#551).
        assert_eq!(auto_req.speculator, "mtp");
        let resolved_auto = resolve_settings(&mut auto_req, "qwen4_moe", &cfg).unwrap();
        assert_eq!(auto_req.native_mtp_layers, 3);
        assert_eq!(resolved_auto["native_mtp_layers"].value, serde_json::json!(3));

        let mut off_req = args(dir.path(), 0, false);
        off_req.speculator = "off".into();
        resolve_speculator(&mut off_req, dir.path(), "qwen4_moe", &cfg).unwrap();
        let resolved_off = resolve_settings(&mut off_req, "qwen4_moe", &cfg).unwrap();
        assert_eq!(off_req.native_mtp_layers, 0);
        assert_eq!(resolved_off["native_mtp_layers"].value, serde_json::json!(0));

        let mut mtp_req = args(dir.path(), 0, false);
        mtp_req.speculator = "mtp".into();
        resolve_speculator(&mut mtp_req, dir.path(), "qwen4_moe", &cfg).unwrap();
        assert_eq!(mtp_req.speculator, "mtp");
        let resolved_mtp = resolve_settings(&mut mtp_req, "qwen4_moe", &cfg).unwrap();
        assert_eq!(mtp_req.native_mtp_layers, 3);
        assert_eq!(resolved_mtp["native_mtp_layers"].value, serde_json::json!(3));

        // The external DFlash2 drafter is an explicit choice that replaces native MTP.
        let mut draft_req = args(dir.path(), 0, false);
        let kept = [("PREFIX_DRAFT".to_owned(), "on".to_owned())].into_iter().collect();
        resolve_config(&mut draft_req, &kept).unwrap();
        assert_eq!(draft_req.prefix_draft, cuteafd_core::prefix::PrefixDraft::On);
        draft_req.speculator = "dflash2".into();
        draft_req.native_mtp_layers = 3;
        resolve_speculator(&mut draft_req, dir.path(), "qwen4_moe", &cfg).unwrap();
        assert_eq!((draft_req.speculator.as_str(), draft_req.native_mtp_layers), ("dflash2", 0));
        let resolved_draft = resolve_settings(&mut draft_req, "qwen4_moe", &cfg).unwrap();
        assert_eq!(resolved_draft["native_mtp_layers"].value, serde_json::json!(0));

        for unsupported in ["dspark", "dfly2"] {
            let mut bad_req = args(dir.path(), 0, false);
            bad_req.speculator = unsupported.into();
            assert!(resolve_speculator(&mut bad_req, dir.path(), "qwen4_moe", &cfg).is_err(),
                "qwen4_moe must refuse SPECULATOR={unsupported}");
        }
    }

    #[test]
    fn qwen4_moe_mtp_cli_and_config_coherence_follows_checkpoint_mtp_default() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            qwen4_moe_fp8_config().to_string(),
        ).unwrap();

        // 1. The default (auto) on the qualified 1 RTX/0 Spark layout drafts with the checkpoint's
        //    native MTP at the configured depth.
        let mut cfg_with_depth = std::collections::BTreeMap::new();
        cfg_with_depth.insert("SPECULATOR_DEPTH".into(), "2".into());
        let mut auto_req = args(dir.path(), 0, false);
        auto_req.rtx = 1;
        auto_req.speculator = "auto".into();
        resolve_speculator(&mut auto_req, dir.path(), "qwen4_moe", &cfg_with_depth).unwrap();
        let resolved = resolve_settings(&mut auto_req, "qwen4_moe", &cfg_with_depth).unwrap();
        assert_eq!(auto_req.speculator, "mtp");
        assert_eq!(auto_req.native_mtp_layers, 2);
        assert_eq!(resolved["native_mtp_layers"].value, serde_json::json!(2));
        assert_eq!(
            cuteafd_loader_plan::plan::spec::DraftOwnership::selected("qwen4_moe", &auto_req.speculator),
            cuteafd_loader_plan::plan::spec::DraftOwnership::NativeMtp
        );

        // 2. Explicit SPECULATOR=mtp + depth 0 (via config or CLI) turns MTP off coherently.
        let mut cfg_zero = std::collections::BTreeMap::new();
        cfg_zero.insert("SPECULATOR".into(), "mtp".into());
        cfg_zero.insert("SPECULATOR_DEPTH".into(), "0".into());
        let mut zero_cfg_req = args(dir.path(), 0, false);
        zero_cfg_req.speculator = "auto".into();
        resolve_speculator(&mut zero_cfg_req, dir.path(), "qwen4_moe", &cfg_zero).unwrap();
        let resolved_zero = resolve_settings(&mut zero_cfg_req, "qwen4_moe", &cfg_zero).unwrap();
        assert_eq!(zero_cfg_req.speculator, "off");
        assert_eq!(zero_cfg_req.native_mtp_layers, 0);
        assert_eq!(resolved_zero["native_mtp_layers"].value, serde_json::json!(0));

        let empty = std::collections::BTreeMap::new();
        let mut zero_cli_req = args(dir.path(), 0, false);
        zero_cli_req.speculator = "mtp".into();
        zero_cli_req.native_mtp_layers = 0;
        zero_cli_req.explicit_settings.insert("native_mtp_layers".into());
        resolve_speculator(&mut zero_cli_req, dir.path(), "qwen4_moe", &empty).unwrap();
        let resolved_zero_cli = resolve_settings(&mut zero_cli_req, "qwen4_moe", &empty).unwrap();
        assert_eq!(zero_cli_req.speculator, "off");
        assert_eq!(zero_cli_req.native_mtp_layers, 0);
        assert_eq!(resolved_zero_cli["native_mtp_layers"].value, serde_json::json!(0));

        // 3. Explicit SPECULATOR=mtp respects depth 1..=3 and clamps oversized depths to DECODE_ROWS - 1 (63).
        for (input, expected) in [(1usize, 1usize), (2, 2), (3, 3), (63, 63), (64, 63), (99, 63)] {
            let mut req = args(dir.path(), 0, false);
            req.speculator = "mtp".into();
            req.native_mtp_layers = input;
            req.explicit_settings.insert("native_mtp_layers".into());
            resolve_speculator(&mut req, dir.path(), "qwen4_moe", &empty).unwrap();
            let resolved = resolve_settings(&mut req, "qwen4_moe", &empty).unwrap();
            assert_eq!(req.speculator, "mtp");
            assert_eq!(req.native_mtp_layers, expected, "input depth {input}");
            assert_eq!(resolved["native_mtp_layers"].value, serde_json::json!(expected));
            assert_eq!(
                cuteafd_loader_plan::plan::spec::DraftOwnership::selected("qwen4_moe", &req.speculator),
                cuteafd_loader_plan::plan::spec::DraftOwnership::NativeMtp
            );
        }

        // 4. --include-speculator activates MTP for qwen4_moe file inventories.
        let mut inc = args(dir.path(), 0, false);
        inc.speculator = "auto".into();
        inc.include_speculator = true;
        resolve_speculator(&mut inc, dir.path(), "qwen4_moe", &empty).unwrap();
        assert_eq!(inc.speculator, "mtp");
        assert_eq!(inc.native_mtp_layers, 3);
    }

    #[test]
    fn wave1_dense_qwen_1rtx_i4mr_public_promotion_and_fail_closed_matrix() {
        use clap::Parser;
        use cuteafd_core::{GqaRowServingLayout, KvFormatError};
        use serde_json::json;

        let make_dense_snapshot = |hidden: usize, intermediate: usize, heads: usize, values: usize| {
            let dir = tempfile::tempdir().unwrap();
            let layers = 4usize;
            let cfg = json!({
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": hidden,
                    "intermediate_size": intermediate,
                    "num_hidden_layers": layers,
                    "vocab_size": 64,
                    "num_attention_heads": heads,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": values,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "full_attention_interval": 4,
                    "hidden_act": "silu",
                    "attention_bias": false,
                    "attn_output_gate": true,
                    "output_gate_type": "swish",
                    "mamba_ssm_dtype": "float32",
                    "rms_norm_eps": 1e-6,
                    "max_position_embeddings": 262144,
                    "mtp_num_hidden_layers": 1,
                    "tie_word_embeddings": false,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": true
                    }
                }
            });
            std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
            dir
        };

        let q38_dir = make_dense_snapshot(5120, 17408, 24, 48);
        let q35_dir = make_dense_snapshot(4096, 12288, 16, 32);
        let q4b_dir = make_dense_snapshot(2560, 9216, 16, 32);
        let q14b_dir = make_dense_snapshot(4096, 14336, 16, 32);

        let run_settings_only = |snapshot: &std::path::Path, extra: &[&str], cfg_lines: &[&str]| -> Result<()> {
            let cfg_dir = (!cfg_lines.is_empty()).then(|| {
                let tmp = tempfile::tempdir().unwrap();
                std::fs::write(tmp.path().join("launch.config"), cfg_lines.join("\n") + "\n").unwrap();
                tmp
            });
            let mut argv = vec![
                "cuteafd".to_string(), "plan".to_string(),
                snapshot.to_str().unwrap().to_string(),
                "--resolve-settings-only".to_string(),
            ];
            if let Some(ref d) = cfg_dir {
                argv.push("--config".into());
                argv.push(d.path().join("launch.config").to_str().unwrap().into());
            }
            argv.extend(extra.iter().map(|s| (*s).to_string()));
            let cli = crate::cli::Cli::try_parse_from(&argv).map_err(anyhow::Error::from)?;
            let crate::cli::Commands::Plan(mut plan_args) = cli.command else { panic!("plan") };
            if extra.iter().any(|&a| a == "--rtx") {
                plan_args.explicit_settings.insert("rtx".into());
            }
            if extra.iter().any(|&a| a == "--decode-rows") {
                plan_args.explicit_settings.insert("decode_rows".into());
            }
            run_plan_with_host(plan_args)
        };

        // 1. Default dense Qwen KV remains i8 (unchanged).
        assert_eq!(resolved_kv("qwen3_5", &[]).unwrap().dense_qwen, GqaRowServingLayout::I8);

        // 2. Positive: 1xRTX qwen3_8 (27B) and qwen3_5 (9B) with i4mr / i4mr:i4mr, DECODE_ROWS<=64.
        assert_eq!(
            resolved_kv("qwen3_5", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1")]).unwrap().dense_qwen,
            GqaRowServingLayout::I4mr
        );
        assert_eq!(
            resolved_kv("qwen3_5", &[("GQA_KV_CACHE", "i4mr:i4mr"), ("RTX_GPUS", "1")]).unwrap().dense_qwen,
            GqaRowServingLayout::I4mr
        );
        for (label, dir) in [("qwen3_8 27B", &q38_dir), ("qwen3_5 9B", &q35_dir)] {
            run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr"])
                .unwrap_or_else(|e| panic!("{label} i4mr: {e:#}"));
            run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr:i4mr", "RTX_GPUS=1", "DECODE_ROWS=64"])
                .unwrap_or_else(|e| panic!("{label} i4mr:i4mr: {e:#}"));
        }
        run_settings_only(q38_dir.path(), &["--speculator", "dspark"], &["GQA_KV_CACHE=i4mr"]).unwrap();

        let assert_needs_bms_rollout = |err: anyhow::Error, label: &str| {
            let is_rollout = err.chain().any(|cause| {
                cause.downcast_ref::<KvFormatError>().is_some_and(|e| matches!(e, KvFormatError::NeedsBmsRollout { .. }))
            }) || format!("{err:#}").contains("BMS page format");
            assert!(is_rollout, "{label}: expected NeedsBmsRollout, got: {err:#}");
        };

        // 3. Negative: 2xRTX and Spark topologies on BOTH 27B and 9B -> NeedsBmsRollout.
        assert_needs_bms_rollout(
            resolved_kv("qwen3_5", &[("GQA_KV_CACHE", "i4mr")]).unwrap_err(),
            "qwen3_5 default test args rtx=2",
        );
        for (label, dir) in [("qwen3_8 27B", &q38_dir), ("qwen3_5 9B", &q35_dir)] {
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=2"]).unwrap_err(),
                &format!("{label} 2xRTX via config"),
            );
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--rtx", "2", "--speculator", "off"], &["GQA_KV_CACHE=i4mr"]).unwrap_err(),
                &format!("{label} 2xRTX via --rtx 2"),
            );
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--rtx", "2", "--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1"]).unwrap_err(),
                &format!("{label} explicit --rtx 2 overrides RTX_GPUS=1"),
            );
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=1"]).unwrap_err(),
                &format!("{label} SPARK_COUNT=1"),
            );
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "VISION=spark"]).unwrap_err(),
                &format!("{label} VISION=spark"),
            );
        }

        // 4. Negative: uncertified dense Qwen widths (4B, mutated 14B) on BOTH 1xRTX and 2xRTX -> NeedsBmsRollout.
        for (label, dir) in [("qwen3_5 4B", &q4b_dir), ("qwen3_5 uncertified 14B", &q14b_dir)] {
            for rtx in ["1", "2"] {
                assert_needs_bms_rollout(
                    run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr", &format!("RTX_GPUS={rtx}")]).unwrap_err(),
                    &format!("{label} {rtx}xRTX i4mr"),
                );
            }
        }

        // 5. Negative: i8:i4mr on BOTH 27B and 9B, and i4mr/i8:i4mr on every other family -> fail closed.
        for (label, dir) in [("qwen3_8 27B", &q38_dir), ("qwen3_5 9B", &q35_dir)] {
            assert_needs_bms_rollout(
                run_settings_only(dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i8:i4mr"]).unwrap_err(),
                &format!("{label} i8:i4mr"),
            );
        }
        for family in ["qwen4", "lfm3", "inkling2", "inkling2_mini"] {
            for rotated in ["i4mr", "i8:i4mr"] {
                let err = resolved_kv(family, &[("GQA_KV_CACHE", rotated), ("RTX_GPUS", "1")]).unwrap_err();
                assert_needs_bms_rollout(err, &format!("{family} {rotated}"));
            }
        }
        // #493, #788: Qwen4-MoE promotes uniform i4mr across 1..=2 RTX and 0..=8 Sparks while
        // keeping i8:i4mr and out-of-range RTX/Spark counts fail-closed.
        for (label, extra) in [
            ("1xRTX 0-Spark i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "0")][..]),
            ("1xRTX 0-Spark i4mr:i4mr", &[("GQA_KV_CACHE", "i4mr:i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "0")][..]),
            ("2xRTX 0-Spark i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "2"), ("SPARK_COUNT", "0")][..]),
            ("1xRTX default-6-sparks i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1")][..]),
            ("1xRTX spark1 i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "1")][..]),
            ("2xRTX spark4 i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "2"), ("SPARK_COUNT", "4")][..]),
            ("1xRTX spark_hosts i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1"), ("SPARK_HOSTS", "ostrich")][..]),
        ] {
            assert_eq!(resolved_kv("qwen4_moe", extra).unwrap().qwen, GqaRowServingLayout::I4mr, "{label}");
        }
        for (label, extra) in [
            ("qwen4_moe i8:i4mr", &[("GQA_KV_CACHE", "i8:i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "0")][..]),
            ("qwen4_moe 3xRTX i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "3"), ("SPARK_COUNT", "0")][..]),
            ("qwen4_moe 9-sparks i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "9")][..]),
        ] {
            assert_needs_bms_rollout(resolved_kv("qwen4_moe", extra).unwrap_err(), label);
        }
        assert_needs_bms_rollout(
            resolved_kv("minimax_m3", &[("GQA_KV_CACHE", "i8:i4mr"), ("RTX_GPUS", "1")]).unwrap_err(),
            "minimax_m3 i8:i4mr",
        );
        // Wave 2 (#493): MiniMax-M3 i4mr and MiMo-V2 V-only i8:i4mr resolve publicly in default builds.
        assert_eq!(
            resolved_kv("minimax_m3", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1")]).unwrap().minimax.bms(),
            Some(cuteafd_core::GqaBmsKvLayout::I4mr),
        );
        assert_eq!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8:i4mr"), ("RTX_GPUS", "1")]).unwrap().mimo.full,
            cuteafd_core::MimoServingKvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I8I4mr),
        );
        for family in ["muse_spark", "step5", "ergo"] {
            for rotated in ["i4mr", "i8:i4mr"] {
                assert!(
                    resolved_kv(family, &[("GQA_KV_CACHE", rotated), ("RTX_GPUS", "1")]).is_err(),
                    "{family} {rotated} must stay refused"
                );
            }
        }
        assert!(
            resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1")]).is_err(),
            "mimo_v2 i4mr must stay refused"
        );

        // 6. Negative: BOTH 27B and 9B i4mr with DECODE_ROWS > 64, SPECULATOR=mtp, or DRAFT_KV_CACHE=i4m|i4mr.
        for (label, dir) in [("qwen3_8 27B", &q38_dir), ("qwen3_5 9B", &q35_dir)] {
            let wide_cfg = run_settings_only(
                dir.path(), &["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "DECODE_ROWS=128"],
            ).unwrap_err();
            assert!(format!("{wide_cfg:#}").contains("supported up to 64"), "{label}: {wide_cfg:#}");
            let wide_cli = run_settings_only(
                dir.path(), &["--speculator", "off", "--decode-rows", "128"], &["GQA_KV_CACHE=i4mr"],
            ).unwrap_err();
            assert!(format!("{wide_cli:#}").contains("supported up to 64"), "{label}: {wide_cli:#}");

            let mtp_cli = run_settings_only(
                dir.path(), &["--speculator", "mtp"], &["GQA_KV_CACHE=i4mr"],
            ).unwrap_err();
            assert!(format!("{mtp_cli:#}").contains("refuses native MTP"), "{label}: {mtp_cli:#}");
            let mtp_cfg = run_settings_only(
                dir.path(), &[], &["GQA_KV_CACHE=i4mr", "SPECULATOR=mtp"],
            ).unwrap_err();
            assert!(format!("{mtp_cfg:#}").contains("refuses native MTP"), "{label}: {mtp_cfg:#}");

            for draft in ["i4m", "i4mr"] {
                let err = run_settings_only(
                    dir.path(), &["--speculator", "off"],
                    &["GQA_KV_CACHE=i4mr", &format!("DRAFT_KV_CACHE={draft}")],
                ).unwrap_err();
                assert!(format!("{err:#}").contains("DRAFT_KV_CACHE") || format!("{err:#}").contains(draft), "{label}: {err:#}");
            }
        }
    }

    #[test]
    fn qwen4_moe_1rtx_i4mr_public_promotion_and_fail_closed_matrix() {
        use clap::Parser;
        use cuteafd_core::KvFormatError;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"),
        )
        .unwrap();

        let seeded_hf = tempfile::tempdir().unwrap();
        let pinned_dir = seeded_hf.path()
            .join("hub")
            .join(format!("models--{}", cuteafd_loader_qwen4::families::qwen4::draft_prefix::MODEL_ID.replace('/', "--")))
            .join("snapshots")
            .join(cuteafd_loader_qwen4::families::qwen4::draft_prefix::REVISION);
        std::fs::create_dir_all(&pinned_dir).unwrap();
        std::fs::write(
            pinned_dir.join("config.json"),
            include_str!("../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
        ).unwrap();
        let empty_hf = tempfile::tempdir().unwrap();

        let run_settings_only_with_hf = |hf_home: &std::path::Path, extra: &[&str], cfg_lines: &[&str]| -> Result<()> {
            let cfg_dir = (!cfg_lines.is_empty()).then(|| {
                let tmp = tempfile::tempdir().unwrap();
                std::fs::write(tmp.path().join("launch.config"), cfg_lines.join("\n") + "\n").unwrap();
                tmp
            });
            let mut argv = vec![
                "cuteafd".to_string(), "plan".to_string(),
                dir.path().to_str().unwrap().to_string(),
                "--resolve-settings-only".to_string(),
                "--hf-home".to_string(),
                hf_home.to_str().unwrap().to_string(),
            ];
            if let Some(ref d) = cfg_dir {
                argv.push("--config".into());
                argv.push(d.path().join("launch.config").to_str().unwrap().into());
            }
            argv.extend(extra.iter().map(|s| (*s).to_string()));
            let cli = crate::cli::Cli::try_parse_from(&argv).map_err(anyhow::Error::from)?;
            let crate::cli::Commands::Plan(mut plan_args) = cli.command else { panic!("plan") };
            if extra.iter().any(|&a| a == "--rtx") {
                plan_args.explicit_settings.insert("rtx".into());
            }
            if extra.iter().any(|&a| a == "--decode-rows") {
                plan_args.explicit_settings.insert("decode_rows".into());
            }
            if extra.iter().any(|&a| a == "--decode-graph-buckets") {
                plan_args.explicit_settings.insert("decode_graph_buckets".into());
            }
            run_plan_with_host(plan_args)
        };
        let run_settings_only = |extra: &[&str], cfg_lines: &[&str]| -> Result<()> {
            run_settings_only_with_hf(seeded_hf.path(), extra, cfg_lines)
        };

        let assert_needs_bms_rollout = |err: anyhow::Error, context: &str| {
            let has_typed = err.chain().any(|cause| {
                matches!(cause.downcast_ref::<KvFormatError>(), Some(KvFormatError::NeedsBmsRollout { .. }))
            });
            assert!(has_typed, "{context}: expected NeedsBmsRollout, got {err:#}");
        };

        // Positive (#493, #788): 1x/2x RTX, 0..=8 Sparks, DECODE_ROWS<=64, SPECULATOR=auto
        // (dflash2 on 0-Spark with installed drafter, off on Sparks) | off | dflash2 across i4m, i8:i4m, i4mr.
        for (label, hf_home, extra, cfg) in [
            ("1xRTX i4mr off", empty_hf.path(), &["--speculator", "off"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=0"][..]),
            ("1xRTX i4mr:i4mr dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr:i4mr", "RTX_GPUS=1", "SPARK_COUNT=0", "DECODE_ROWS=64", "DECODE_GRAPH_BUCKETS=off"][..]),
            ("1xRTX i4mr auto", seeded_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=0"][..]),
            ("1xRTX i4m auto", seeded_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4m", "RTX_GPUS=1", "SPARK_COUNT=0"][..]),
            ("1xRTX i8:i4m auto", seeded_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i8:i4m", "RTX_GPUS=1", "SPARK_COUNT=0"][..]),
            ("2xRTX i4mr auto", seeded_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=2", "SPARK_COUNT=0"][..]),
            ("1xRTX spark1 i4mr auto (empty hf -> off)", empty_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=1"][..]),
            ("1xRTX spark8 i4mr auto (empty hf -> off)", empty_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=8"][..]),
            ("2xRTX spark4 i4mr auto (empty hf -> off)", empty_hf.path(), &["--speculator", "auto"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=2", "SPARK_COUNT=4"][..]),
            ("1xRTX i4mr vision spark", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "VISION=spark"][..]),
            ("2xRTX cfg i4mr dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=2", "SPARK_COUNT=0"][..]),
            ("2xRTX cli i4mr dflash2", seeded_hf.path(), &["--rtx", "2", "--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr"][..]),
            ("1xRTX spark1 i4mr dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=1"][..]),
            ("1xRTX spark_hosts i4mr dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_HOSTS=ostrich"][..]),
            ("2xRTX spark4 i4mr dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=2", "SPARK_COUNT=4"][..]),
            ("2xRTX i4m dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i4m", "RTX_GPUS=2", "SPARK_COUNT=0"][..]),
            ("2xRTX i8:i4m dflash2", seeded_hf.path(), &["--speculator", "dflash2"][..], &["GQA_KV_CACHE=i8:i4m", "RTX_GPUS=2", "SPARK_COUNT=0"][..]),
        ] {
            run_settings_only_with_hf(hf_home, extra, cfg).unwrap_or_else(|e| panic!("{label}: {e:#}"));
        }

        // Negative: missing pinned drafter on qualified 0-Spark BMS auto refuses clearly.
        for rtx in ["1", "2"] {
            let missing = run_settings_only_with_hf(
                empty_hf.path(),
                &["--speculator", "auto"],
                &["GQA_KV_CACHE=i4mr", &format!("RTX_GPUS={rtx}"), "SPARK_COUNT=0"],
            ).unwrap_err();
            let msg = format!("{missing:#}");
            assert!(
                msg.contains("nest hf download") && msg.contains("SPECULATOR=off"),
                "{rtx}xRTX missing pinned drafter must refuse clearly: {msg}",
            );
        }

        // Negative: i8:i4mr, >2 RTX, and >8 Sparks fail closed with NeedsBmsRollout.
        for (label, extra, cfg) in [
            ("i8:i4mr", &["--speculator", "off"][..], &["GQA_KV_CACHE=i8:i4mr", "RTX_GPUS=1"][..]),
            ("3xRTX cfg", &["--speculator", "off"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=3"][..]),
            ("3xRTX cli", &["--rtx", "3", "--speculator", "off"][..], &["GQA_KV_CACHE=i4mr"][..]),
            ("spark9 cfg", &["--speculator", "off"][..], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPARK_COUNT=9"][..]),
        ] {
            assert_needs_bms_rollout(run_settings_only(extra, cfg).unwrap_err(), label);
        }

        // Negative: DECODE_ROWS > 64, DECODE_GRAPH_BUCKETS=on, and native MTP stay refused on all BMS layouts.
        for kv in ["i4m", "i8:i4m", "i4mr"] {
            let wide = run_settings_only(&["--speculator", "off"], &[&format!("GQA_KV_CACHE={kv}"), "RTX_GPUS=1", "DECODE_ROWS=128"]).unwrap_err();
            assert!(format!("{wide:#}").contains("supported up to 64"), "{kv}: {wide:#}");
            let buckets = run_settings_only(&["--speculator", "off"], &[&format!("GQA_KV_CACHE={kv}"), "RTX_GPUS=1", "DECODE_GRAPH_BUCKETS=on"]).unwrap_err();
            assert!(format!("{buckets:#}").contains("Qwen4 BMS live decode is unqualified"), "{kv}: {buckets:#}");
            let mtp = run_settings_only(&["--speculator", "mtp"], &[&format!("GQA_KV_CACHE={kv}"), "RTX_GPUS=1"]).unwrap_err();
            assert!(format!("{mtp:#}").contains("refuses native MTP"), "{kv}: {mtp:#}");
        }
    }

    #[test]
    fn wave1_dense_qwen_i4mr_cli_overrides_config_speculator_and_decode_rows() {
        use clap::{CommandFactory, FromArgMatches};
        use serde_json::json;

        for (label, hidden, intermediate, heads, values, test_dspark) in [
            ("qwen3_8 27B", 5120usize, 17408usize, 24usize, 48usize, true),
            ("qwen3_5 9B", 4096usize, 12288usize, 16usize, 32usize, false),
        ] {
            let model_dir = tempfile::tempdir().unwrap();
            let cfg_json = json!({
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": hidden,
                    "intermediate_size": intermediate,
                    "num_hidden_layers": 4,
                    "vocab_size": 64,
                    "num_attention_heads": heads,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": values,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "full_attention_interval": 4,
                    "hidden_act": "silu",
                    "attention_bias": false,
                    "attn_output_gate": true,
                    "output_gate_type": "swish",
                    "mamba_ssm_dtype": "float32",
                    "rms_norm_eps": 1e-6,
                    "max_position_embeddings": 262144,
                    "mtp_num_hidden_layers": 1,
                    "tie_word_embeddings": false,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": true
                    }
                }
            });
            std::fs::write(model_dir.path().join("config.json"), cfg_json.to_string()).unwrap();

            let run_cli = |extra: &[&str], cfg_lines: &[&str]| -> Result<()> {
                let cfg_dir = tempfile::tempdir().unwrap();
                let cfg_path = cfg_dir.path().join("launch.config");
                std::fs::write(&cfg_path, cfg_lines.join("\n") + "\n").unwrap();
                let mut argv = vec![
                    "cuteafd".to_string(), "plan".to_string(),
                    model_dir.path().to_str().unwrap().to_string(),
                    "--resolve-settings-only".to_string(),
                    "--config".to_string(),
                    cfg_path.to_str().unwrap().to_string(),
                ];
                argv.extend(extra.iter().map(|s| (*s).to_string()));
                let matches = crate::cli::Cli::command().try_get_matches_from(&argv)?;
                let crate::cli::Commands::Plan(mut plan_args) = crate::cli::Cli::from_arg_matches(&matches)?.command
                    else { panic!("plan") };
                plan_args.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
                run_plan_with_host(plan_args)
            };

            // Explicit CLI `--speculator off|dspark` and `--no-speculator` override config `SPECULATOR=mtp`.
            run_cli(&["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPECULATOR=mtp"])
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            if test_dspark {
                run_cli(&["--speculator", "dspark"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPECULATOR=mtp"])
                    .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            }
            run_cli(&["--no-speculator"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPECULATOR=mtp"])
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));

            // Explicit CLI `--decode-rows auto` and `--decode-rows 64` override config `DECODE_ROWS=128`.
            run_cli(&["--speculator", "off", "--decode-rows", "auto"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "DECODE_ROWS=128"])
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));
            run_cli(&["--speculator", "off", "--decode-rows", "64"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "DECODE_ROWS=128"])
                .unwrap_or_else(|e| panic!("{label}: {e:#}"));

            // Combined explicit CLI overrides suppress both config `SPECULATOR=mtp` and `DECODE_ROWS=128`.
            run_cli(
                &["--speculator", "off", "--decode-rows", "auto"],
                &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPECULATOR=mtp", "DECODE_ROWS=128"],
            ).unwrap_or_else(|e| panic!("{label}: {e:#}"));

            // Without explicit CLI override, config `SPECULATOR=mtp` and `DECODE_ROWS=128` still fail closed.
            let mtp_err = run_cli(&[], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "SPECULATOR=mtp"]).unwrap_err();
            assert!(format!("{mtp_err:#}").contains("refuses native MTP"), "{label}: {mtp_err:#}");
            let rows_err = run_cli(&["--speculator", "off"], &["GQA_KV_CACHE=i4mr", "RTX_GPUS=1", "DECODE_ROWS=128"]).unwrap_err();
            assert!(format!("{rows_err:#}").contains("supported up to 64"), "{label}: {rows_err:#}");
        }
    }

    #[test]
    fn wave2_minimax_i4mr_and_mimo_i8_i4mr_public_optin_and_fail_closed_gates() {
        use clap::CommandFactory;
        use cuteafd_core::{
            GqaBmsKvLayout, GqaPlaneKvLayout, GqaRowServingLayout, KvFormatError, MimoKvLayout,
            MimoServingKvLayout,
        };
        use cuteafd_ffi::minimax_m3::KvLayout as MiniMaxKv;

        // 1. All 8-bit defaults stay 100% unchanged when GQA_KV_CACHE is unset.
        let minimax_default = resolved_kv("minimax_m3", &[]).unwrap();
        assert_eq!(minimax_default.minimax, MiniMaxKv::Fp8);
        assert_eq!(minimax_default.minimax_draft, GqaPlaneKvLayout::Bf16);
        let mimo_default = resolved_kv("mimo_v2", &[]).unwrap();
        assert_eq!(mimo_default.mimo.full, MimoServingKvLayout::Legacy(MimoKvLayout::I8));
        assert_eq!(mimo_default.mimo.sliding, MimoServingKvLayout::Legacy(MimoKvLayout::I8));
        assert_eq!(resolved_kv("qwen3_5", &[]).unwrap().dense_qwen, GqaRowServingLayout::I8);
        assert_eq!(resolved_kv("qwen4", &[]).unwrap().qwen, GqaRowServingLayout::Fp8);
        assert_eq!(resolved_kv("qwen4_moe", &[]).unwrap().qwen, GqaRowServingLayout::Fp8);
        assert_eq!(resolved_kv("lfm3", &[]).unwrap().lfm3.full, GqaRowServingLayout::Fp8);

        // 2. MiniMax-M3 opt-in i4mr / i4mr:i4mr resolve publicly across 1x and 2x RTX;
        //    MiMo-V2 opt-in V-only i8:i4mr resolves publicly across 1x and 2x RTX.
        for rtx in ["1", "2"] {
            for value in ["i4mr", "i4mr:i4mr"] {
                assert_eq!(
                    resolved_kv("minimax_m3", &[("GQA_KV_CACHE", value), ("RTX_GPUS", rtx)]).unwrap().minimax,
                    MiniMaxKv::Bms(GqaBmsKvLayout::I4mr),
                    "minimax_m3 rtx={rtx} {value}",
                );
            }
            assert_eq!(
                resolved_kv("mimo_v2", &[("GQA_KV_CACHE", "i8:i4mr"), ("RTX_GPUS", rtx)]).unwrap().mimo.full,
                MimoServingKvLayout::Bms(GqaBmsKvLayout::I8I4mr),
                "mimo_v2 rtx={rtx} i8:i4mr",
            );
        }

        // 3. End-to-end `--resolve-settings-only` for MiniMax-M3, MiMo-V2 Flash, and MiMo-V2 Pro.
        let make_snapshot = |cfg: serde_json::Value| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
            dir
        };
        let minimax_dir = make_snapshot(serde_json::json!({
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        }));
        let mimo_flash_dir = make_snapshot(serde_json::json!({
            "model_type": "mimo_v2_flash",
            "architectures": ["MiMoV2FlashForCausalLM"],
        }));
        let mimo_pro_dir = make_snapshot(serde_json::json!({
            "model_type": "mimo_v2",
            "architectures": ["MiMoV2ForCausalLM"],
        }));

        let run_settings_only = |snapshot: &std::path::Path, extra: &[&str], cfg_lines: &[&str]| -> Result<()> {
            let cfg_dir = (!cfg_lines.is_empty()).then(|| {
                let tmp = tempfile::tempdir().unwrap();
                std::fs::write(tmp.path().join("launch.config"), cfg_lines.join("\n") + "\n").unwrap();
                tmp
            });
            let mut argv = vec![
                "cuteafd".to_string(), "plan".to_string(),
                snapshot.to_str().unwrap().to_string(),
                "--resolve-settings-only".to_string(),
            ];
            if let Some(ref d) = cfg_dir {
                argv.push("--config".into());
                argv.push(d.path().join("launch.config").to_str().unwrap().into());
            }
            argv.extend(extra.iter().map(|s| (*s).to_string()));
            let matches = crate::cli::Cli::command().try_get_matches_from(&argv).map_err(anyhow::Error::from)?;
            let cli = <crate::cli::Cli as clap::FromArgMatches>::from_arg_matches(&matches).map_err(anyhow::Error::from)?;
            let crate::cli::Commands::Plan(mut plan_args) = cli.command else { panic!("plan") };
            plan_args.explicit_settings = crate::cli::explicit_settings(matches.subcommand().unwrap().1);
            run_plan_with_host(plan_args)
        };

        // MiniMax-M3 i4mr passes settings-only preflight with DECODE_ROWS<=64 and SPECULATOR=off|dspark.
        for cfg in [
            &["GQA_KV_CACHE=i4mr", "DECODE_ROWS=64"][..],
            &["GQA_KV_CACHE=i4mr:i4mr", "RTX_GPUS=2", "DECODE_ROWS=64"][..],
        ] {
            run_settings_only(minimax_dir.path(), &["--speculator", "off"], cfg)
                .unwrap_or_else(|e| panic!("minimax {cfg:?}: {e:#}"));
            run_settings_only(minimax_dir.path(), &["--speculator", "dspark"], cfg)
                .unwrap_or_else(|e| panic!("minimax dspark {cfg:?}: {e:#}"));
        }
        // MiniMax-M3 i4mr refuses DECODE_ROWS > 64, i8:i4mr, and DRAFT_KV_CACHE=i4m|i4mr;
        // non-BMS fp8 still allows DECODE_ROWS=128.
        for rows in ["65", "128"] {
            let wide_minimax = run_settings_only(
                minimax_dir.path(),
                &["--speculator", "off"],
                &["GQA_KV_CACHE=i4mr", &format!("DECODE_ROWS={rows}")],
            ).unwrap_err();
            assert_eq!(
                wide_minimax.downcast_ref::<cuteafd_core::BmsError>(),
                Some(&cuteafd_core::BmsError::DecodeRows(rows.parse().unwrap())),
                "{wide_minimax:#}",
            );
            assert!(
                format!("{wide_minimax:#}").contains(&format!("BMS KV pages need DECODE_ROWS of at most 64 (got {rows})")),
                "{wide_minimax:#}",
            );
        }
        run_settings_only(
            minimax_dir.path(),
            &["--speculator", "dspark"],
            &["GQA_KV_CACHE=fp8", "DECODE_ROWS=128", "CONCURRENCY=16"],
        ).unwrap();
        let bad_minimax_split = run_settings_only(
            minimax_dir.path(),
            &["--speculator", "off"],
            &["GQA_KV_CACHE=i8:i4mr"],
        ).unwrap_err();
        assert!(
            bad_minimax_split.chain().any(|c| matches!(c.downcast_ref::<KvFormatError>(), Some(KvFormatError::NeedsBmsRollout { .. }))),
            "minimax i8:i4mr must fail closed with NeedsBmsRollout: {bad_minimax_split:#}",
        );
        for bad_draft in ["i4m", "i4mr"] {
            assert!(
                run_settings_only(minimax_dir.path(), &["--speculator", "off"], &[&format!("DRAFT_KV_CACHE={bad_draft}")]).is_err(),
                "minimax DRAFT_KV_CACHE={bad_draft} must fail closed",
            );
        }

        // MiMo-V2 Flash and Pro i8:i4mr pass settings-only preflight across 1x and 2x RTX.
        for (label, dir) in [("mimo_v2_flash", &mimo_flash_dir), ("mimo_v2_pro", &mimo_pro_dir)] {
            for rtx in ["1", "2"] {
                run_settings_only(
                    dir.path(),
                    &["--speculator", "off"],
                    &["GQA_KV_CACHE=i8:i4mr", &format!("RTX_GPUS={rtx}"), "DECODE_ROWS=64"],
                ).unwrap_or_else(|e| panic!("{label} rtx={rtx}: {e:#}"));
            }
            // MiMo-V2 permanently refuses full K+V i4mr (192-dim keys), DECODE_ROWS > 64, and SWA/DRAFT BMS.
            let bad_mimo_i4mr = run_settings_only(
                dir.path(),
                &["--speculator", "off"],
                &["GQA_KV_CACHE=i4mr"],
            ).unwrap_err();
            assert!(
                bad_mimo_i4mr.chain().any(|c| matches!(c.downcast_ref::<KvFormatError>(), Some(KvFormatError::Unsupported { cache: "MiMo GQA", .. })))
                    && format!("{bad_mimo_i4mr:#}").contains("192-dim keys"),
                "{label} i4mr must fail closed as Unsupported: {bad_mimo_i4mr:#}",
            );
            for rows in ["65", "128"] {
                let wide_mimo = run_settings_only(
                    dir.path(),
                    &["--speculator", "off"],
                    &["GQA_KV_CACHE=i8:i4mr", &format!("DECODE_ROWS={rows}")],
                ).unwrap_err();
                assert_eq!(
                    wide_mimo.downcast_ref::<cuteafd_core::BmsError>(),
                    Some(&cuteafd_core::BmsError::DecodeRows(rows.parse().unwrap())),
                    "{label} DECODE_ROWS={rows}: {wide_mimo:#}",
                );
                assert!(
                    format!("{wide_mimo:#}").contains(&format!("BMS KV pages need DECODE_ROWS of at most 64 (got {rows})")),
                    "{label} DECODE_ROWS={rows}: {wide_mimo:#}",
                );
            }
            for key in ["SWA_KV_CACHE", "DRAFT_KV_CACHE"] {
                for bad in ["i4m", "i4mr"] {
                    assert!(
                        run_settings_only(dir.path(), &["--speculator", "off"], &[&format!("{key}={bad}")]).is_err(),
                        "{label} {key}={bad} must fail closed",
                    );
                }
            }
        }

        // 4. Unverified families stay strictly fail-closed in default builds.
        for family in ["qwen4", "lfm3", "inkling2", "inkling2_mini", "muse_spark", "step5", "ergo"] {
            for rotated in ["i4mr", "i8:i4mr"] {
                assert!(
                    resolved_kv(family, &[("GQA_KV_CACHE", rotated), ("RTX_GPUS", "1")]).is_err(),
                    "{family} {rotated} must stay fail-closed",
                );
            }
        }
        // Qwen4 MoE publicly promotes uniform i4mr across 1..=2 RTX and 0..=8 Sparks (#493, #788),
        // while keeping i8:i4mr and out-of-range coordinator/Spark counts fail-closed.
        assert!(
            resolved_kv("qwen4_moe", &[("GQA_KV_CACHE", "i8:i4mr"), ("RTX_GPUS", "1")]).is_err(),
            "qwen4_moe i8:i4mr must stay fail-closed",
        );
        for (label, extra) in [
            ("3x RTX qwen4_moe i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "3"), ("SPARK_COUNT", "0")][..]),
            ("9-Spark qwen4_moe i4mr", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "1"), ("SPARK_COUNT", "9")][..]),
        ] {
            assert!(
                resolved_kv("qwen4_moe", extra).is_err(),
                "{label} must stay fail-closed",
            );
        }
        assert!(
            resolved_kv("qwen3_5", &[("GQA_KV_CACHE", "i4mr"), ("RTX_GPUS", "2")]).is_err(),
            "2x RTX dense qwen3_5 i4mr must stay fail-closed",
        );
    }

    #[test]
    fn v41_plan_options_wire_engram_host_cache_carveout_and_refuse_preload_conflict() {
        use cuteafd_core::remote_arena::{EngramPlacementMode, HostCachePlacementMode};

        let model = std::path::Path::new("/unused");
        let empty_cfg = std::collections::BTreeMap::new();

        // 1. Default uncapped options carry nonzero carveout parts and forward explicit engram/host-cache modes.
        let mut a = args(model, 4, false);
        a.layout = true;
        a.spark_ranks = Some(4);
        a.memory.spark_memory_cap = None;
        a.engram_placement = crate::cli::EngramPlacementArg::Spark;
        a.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Spark;
        a.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Auto;
        let opts = options(&a).unwrap();
        assert_eq!(
            opts.mapped_scale_preload,
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto
        );
        let layout = opts.layout.as_ref().unwrap();
        assert_eq!(layout.engram_placement, EngramPlacementMode::Spark);
        assert_eq!(layout.host_cache_placement, HostCachePlacementMode::Spark);
        assert_eq!(layout.spark_capacity_parts(4).len(), 4);
        assert!(layout.spark_capacity_parts(4)[1].1 > 0, "dodo census carveout should be nonzero");

        // 1b. Explicit --engram-placement spark + --mapped-scale-preload-gib 0 also succeeds.
        let mut explicit_zero = a.clone();
        explicit_zero.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(0.0);
        assert_eq!(
            options(&explicit_zero).unwrap().mapped_scale_preload,
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0)
        );

        // 2. --spark-carveout off zeroes every rank's carveout without changing available bytes.
        let mut carveout_off = a.clone();
        carveout_off.memory.spark_carveout = Some(crate::cli::SparkCarveout::Off);
        let off_parts = options(&carveout_off).unwrap().layout.unwrap().spark_capacity_parts(4);
        let on_parts = layout.spark_capacity_parts(4);
        for rank in 0..4 {
            assert_eq!(off_parts[rank], (on_parts[rank].0, 0));
        }

        // 3. Explicit --spark-memory-cap zeroes carveout (zero double credit).
        let mut capped = a.clone();
        capped.memory.spark_memory_cap = Some(100u64 << 30);
        let capped_layout = options(&capped).unwrap().layout.unwrap();
        assert_eq!(capped_layout.spark_capacity_parts(4), vec![(100u64 << 30, 0); 4]);

        // 4. Explicit --engram-placement spark + explicit nonzero --mapped-scale-preload-gib refuses cleanly.
        let mut conflict = a.clone();
        conflict.mapped_scale_preload_gib = cuteafd_loader_plan::plan::ScalePreloadSetting::Gib(6.0);
        let err = options(&conflict).unwrap_err();
        assert!(
            err.to_string().contains("ENGRAM_PLACEMENT=spark cannot be combined with nonzero MAPPED_SCALE_PRELOAD_GIB"),
            "{err}"
        );

        // 4b. Explicit --engram-placement spark + --engram-warm refuses cleanly, while
        //     `ENGRAM_PLACEMENT=auto` + `--engram-warm` forwards `engram_warm: true`.
        let mut warm_conflict = a.clone();
        warm_conflict.engram_warm = true;
        let err = options(&warm_conflict).unwrap_err();
        assert!(
            err.to_string().contains("ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"),
            "{err}"
        );
        let mut warm_auto = a.clone();
        warm_auto.engram_placement = crate::cli::EngramPlacementArg::Auto;
        warm_auto.engram_warm = true;
        assert!(options(&warm_auto).unwrap().layout.unwrap().engram_warm);

        // 5. Config family scope: V4.1, qwen4, qwen4_moe, and hy4_flash accept ENGRAM_PLACEMENT &
        //    ENGRAM_WARM; other families reject them; HOST_CACHE_PLACEMENT=spark stays V4.1-only.
        for unsupported in ["glm5", "hy4"] {
            let mut bad_ep = args(model, 4, false);
            bad_ep.engram_placement = crate::cli::EngramPlacementArg::Spark;
            let err = resolve_family_config(&mut bad_ep, unsupported, &empty_cfg).unwrap_err();
            assert!(err.to_string().contains("DeepSeek V4.1"), "{unsupported}: {err}");

            let mut bad_ew = args(model, 4, false);
            bad_ew.engram_warm = true;
            let err = resolve_family_config(&mut bad_ew, unsupported, &empty_cfg).unwrap_err();
            assert!(err.to_string().contains("DeepSeek V4.1"), "{unsupported}: {err}");
        }

        let mut non_v41_hc = args(model, 4, false);
        non_v41_hc.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Spark;
        let err = resolve_family_config(&mut non_v41_hc, "deepseek_v4", &empty_cfg).unwrap_err();
        assert!(err.to_string().contains("DeepSeek V4.1"), "{err}");

        for engram_family in ["qwen4", "qwen4_moe", "hy4_flash"] {
            let mut fam_spark = args(model, 4, false);
            fam_spark.engram_placement = crate::cli::EngramPlacementArg::Spark;
            resolve_family_config(&mut fam_spark, engram_family, &empty_cfg).unwrap();

            let mut fam_warm = args(model, 4, false);
            let mut warm_cfg = std::collections::BTreeMap::new();
            warm_cfg.insert("ENGRAM_WARM".into(), "on".into());
            resolve_config(&mut fam_warm, &warm_cfg).unwrap();
            assert!(fam_warm.engram_warm);
            resolve_family_config(&mut fam_warm, engram_family, &warm_cfg).unwrap();

            let mut fam_hc = args(model, 4, false);
            fam_hc.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Spark;
            let err = resolve_family_config(&mut fam_hc, engram_family, &empty_cfg).unwrap_err();
            assert!(err.to_string().contains("HOST_CACHE_PLACEMENT=spark"), "{engram_family}: {err}");
        }

        let mut v41_ok = args(model, 4, false);
        v41_ok.engram_placement = crate::cli::EngramPlacementArg::Spark;
        v41_ok.host_cache_placement = crate::shared::prefix::HostCachePlacementArg::Spark;
        resolve_family_config(&mut v41_ok, "deepseek_v41", &empty_cfg).unwrap();

        let mut v41_warm_cfg = args(model, 4, false);
        let mut warm_cfg = std::collections::BTreeMap::new();
        warm_cfg.insert("ENGRAM_WARM".into(), "on".into());
        resolve_config(&mut v41_warm_cfg, &warm_cfg).unwrap();
        assert!(v41_warm_cfg.engram_warm);
        resolve_family_config(&mut v41_warm_cfg, "deepseek_v41", &warm_cfg).unwrap();
    }

    fn copy_sparse_file(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<u64> {
        use std::io::{Read, Seek, SeekFrom, Write};
        use std::os::unix::io::AsRawFd;

        let mut src = std::fs::File::open(from)?;
        let len = src.metadata()?.len();
        let mut dst = std::fs::File::create(to)?;
        dst.set_len(len)?;
        if len == 0 { return Ok(0); }
        let fd = src.as_raw_fd();
        let mut pos: i64 = 0;
        let end = i64::try_from(len).expect("file length fits in i64");
        let mut buf = [0u8; 64 * 1024];
        while pos < end {
            // SAFETY: `fd` is a live open file descriptor owned by `src`.
            let data = unsafe { libc::lseek(fd, pos, libc::SEEK_DATA) };
            if data < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENXIO) { break; }
                return Err(err);
            }
            // SAFETY: `fd` is a live open file descriptor owned by `src`.
            let hole = unsafe { libc::lseek(fd, data, libc::SEEK_HOLE) };
            if hole < 0 { return Err(std::io::Error::last_os_error()); }
            if hole <= data { break; }
            let mut cur = data as u64;
            let extent_end = (hole as u64).min(len);
            src.seek(SeekFrom::Start(cur))?;
            dst.seek(SeekFrom::Start(cur))?;
            while cur < extent_end {
                let want = usize::try_from((extent_end - cur).min(buf.len() as u64)).unwrap();
                let n = src.read(&mut buf[..want])?;
                if n == 0 { break; }
                dst.write_all(&buf[..n])?;
                cur += n as u64;
            }
            pos = hole;
        }
        Ok(len)
    }

    fn copy_manifest_files(src: &std::path::Path, dst: &std::path::Path, manifest: &cuteafd_loader_plan::plan::files::FileManifest) -> std::collections::BTreeSet<String> {
        let mut copied = std::collections::BTreeSet::new();
        for entry in &manifest.files {
            assert!(copied.insert(entry.path.clone()), "duplicate file {}", entry.path);
            let from = src.join(&entry.path);
            let to = dst.join(&entry.path);
            if let Some(parent) = to.parent() { std::fs::create_dir_all(parent).unwrap(); }
            let len = copy_sparse_file(&from, &to).unwrap_or_else(|e| panic!("missing {}: {e}", from.display()));
            if let Some(expected) = entry.bytes { assert_eq!(len, expected, "size mismatch for {}", entry.path); }
        }
        assert!(!dst.join("unused_decoy.bin").exists(), "manifest must not copy decoy file");
        copied
    }

    #[test]
    fn hy4_flash_fitq2_plan_files_lists_fitq_manifest_cuteafd_json_and_separate_engram_repo_and_opens_copy_only() {
        use cuteafd_loader_hy4::families::hy4_flash::engram::engram_placement;
        use cuteafd_loader_hy4::families::hy4_flash::second_source::{
            self,
            test_fixture::{hub, package, source, tower_shapes, Vit},
        };
        use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use cuteafd_loader_plan::plan::{files::ReadRole, MediaMode};

        let home = tempfile::tempdir().unwrap();
        let pkg_rev = "1111111111111111111111111111111111111111";
        let eng_rev = "2222222222222222222222222222222222222222";
        let pkg_dir = hub(home.path(), "local/Hy4-flash-FITQ", pkg_rev);
        let eng_dir = hub(home.path(), "local/Hy4-flash-EXL3-MC", eng_rev);
        package(&pkg_dir, Vit::Encoded);
        std::fs::write(pkg_dir.join("unused_decoy.bin"), b"decoy").unwrap();
        source(&eng_dir, &tower_shapes());
        std::fs::write(eng_dir.join("processor_config.json"), b"{}").unwrap();
        std::fs::write(eng_dir.join("unused_decoy.bin"), b"decoy").unwrap();

        let view = CheckpointView::select(&pkg_dir, CoreView::Original).unwrap();
        let coord = ReadRole::Coordinator { local_experts: true, speculator: false };

        let mut plan_args = args(&pkg_dir, 0, false);
        plan_args.speculator = "off".into();
        plan_args.engram_snapshot = Some(eng_dir.clone());
        plan_args.vision = MediaMode::Auto;

        let mut manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[coord]).unwrap();
        attach_snapshots(&mut manifest, &[coord], &plan_args, &view).unwrap();
        assert_eq!(manifest.repo_id.as_deref(), Some("local/Hy4-flash-FITQ"));
        assert_eq!(manifest.revision.as_deref(), Some(pkg_rev));
        assert_eq!(manifest.additional_snapshots.len(), 1);
        let engram_manifest = &manifest.additional_snapshots[0];
        assert_eq!(engram_manifest.role, "engram");
        assert_eq!(engram_manifest.repo_id.as_deref(), Some("local/Hy4-flash-EXL3-MC"));
        assert_eq!(engram_manifest.revision.as_deref(), Some(eng_rev));

        // Copy ONLY listed files into two separate fresh directories (preserving repo separation).
        let copy_pkg = tempfile::tempdir().unwrap();
        let copy_eng = tempfile::tempdir().unwrap();
        let pkg_files = copy_manifest_files(&pkg_dir, copy_pkg.path(), &manifest);
        let eng_files = copy_manifest_files(&eng_dir, copy_eng.path(), engram_manifest);

        for req in [
            "config.json",
            "fitq_manifest.json",
            "cuteafd.json",
            "model.safetensors.index.json",
            "model-00001-of-00003.safetensors",
            "model-00002-of-00003.safetensors",
            "model-00003-of-00003.safetensors",
        ] {
            assert!(pkg_files.contains(req), "primary missing {req}");
        }
        for req in [
            "cuteafd-mc.json",
            "config.json",
            "model.safetensors.index.json",
            "quantize_config.json",
            "processor_config.json",
            "engram-lookup.safetensors",
            "native-globals-0001.safetensors",
            "engram-fp8-layer-01-part-00000.safetensors",
            "engram-fp8-layer-11-part-00000.safetensors",
            "engram-fp8-layer-21-part-00000.safetensors",
            "engram-fp8-layer-31-part-00000.safetensors",
        ] {
            assert!(eng_files.contains(req), "companion engram repo missing {req}");
        }

        // Open BOTH copied directories cleanly without a GPU.
        let opened_view = CheckpointView::select(copy_pkg.path(), CoreView::Original).unwrap();
        assert!(opened_view.fitq2().unwrap().addendum.is_some());
        let bound = second_source::with_source(opened_view, Some(copy_eng.path()), MediaMode::Auto).unwrap();
        assert_eq!(second_source::tower(&bound).unwrap(), second_source::Tower::Source);
        let cp = Checkpoint::open_view(&bound).unwrap();
        let cfg = Hy4FlashConfig::from_hf(&cp.config).unwrap();
        engram_placement(&cp, &cfg).unwrap();

        // VISION=off omits the companion's vision shard while keeping FP8 Engram tables & lookup tables.
        let mut vision_off_args = plan_args.clone();
        vision_off_args.vision = MediaMode::Off;
        let mut vision_off_manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[coord]).unwrap();
        attach_snapshots(&mut vision_off_manifest, &[coord], &vision_off_args, &view).unwrap();
        let off_eng_files: std::collections::BTreeSet<&str> = vision_off_manifest.additional_snapshots[0]
            .files.iter().map(|f| f.path.as_str()).collect();
        assert!(!off_eng_files.contains("native-globals-0001.safetensors"));
        assert!(off_eng_files.contains("engram-fp8-layer-01-part-00000.safetensors"));

        // Plain `--files` refuses mixed roots; `--files --json` succeeds.
        let mut cli_plain = plan_args.clone();
        cli_plain.files = true;
        cli_plain.json = false;
        let err = run_plan(cli_plain).unwrap_err().to_string();
        assert!(err.contains("multiple snapshot roots need --json"), "{err}");
        let mut cli_json = plan_args.clone();
        cli_json.files = true;
        cli_json.json = true;
        run_plan(cli_json).unwrap();

        // Spark-only role on FITQ 2.0 has no additional_snapshots and still opens copy-only cleanly.
        let spark_role = ReadRole::Spark { rank: 0, world: 2 };
        let mut spark_manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[spark_role]).unwrap();
        attach_snapshots(&mut spark_manifest, &[spark_role], &plan_args, &view).unwrap();
        assert!(spark_manifest.additional_snapshots.is_empty());
        let copy_spark = tempfile::tempdir().unwrap();
        copy_manifest_files(&pkg_dir, copy_spark.path(), &spark_manifest);
        assert!(CheckpointView::select(copy_spark.path(), CoreView::Original).is_ok());

        // Negative mutations: removing cuteafd.json, fitq_manifest.json, or an FP8 Engram shard fails closed.
        std::fs::remove_file(copy_eng.path().join("engram-fp8-layer-11-part-00000.safetensors")).unwrap();
        let retry = CheckpointView::select(copy_pkg.path(), CoreView::Original).unwrap();
        assert!(second_source::with_source(retry, Some(copy_eng.path()), MediaMode::Auto).is_err());
        std::fs::remove_file(copy_pkg.path().join("cuteafd.json")).unwrap();
        let no_addendum = CheckpointView::select(copy_pkg.path(), CoreView::Original).unwrap();
        assert!(no_addendum.fitq2().unwrap().addendum.is_none());
        std::fs::remove_file(copy_pkg.path().join("fitq_manifest.json")).unwrap();
        assert!(CheckpointView::select(copy_pkg.path(), CoreView::Original).is_err());
    }

    #[test]
    fn hy4_flash_exl3_mc_plan_files_handles_spark_engram_placement_and_negative_mutation() {
        use cuteafd_loader_hy4::families::hy4_flash::engram_remote::prepare_hy4_flash_engram_from_snapshot;
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_plan::plan::files::ReadRole;

        let (src, _) = cuteafd_loader_hy4::plan::families::hy4_flash::tests::concurrency_matrix_snapshot();
        let view = CheckpointView::select(src.path(), CoreView::Original).unwrap();
        let engram = view.engram_fp8().unwrap();
        for layer in &engram.layers {
            use std::io::Write;
            let mut row_start = 0u64;
            for part in &layer.parts {
                let bytes = part.rows * engram.row_bytes as u64;
                let header = serde_json::to_vec(&serde_json::json!({
                    "__metadata__": {
                        "engram_layout": cuteafd_loader_placement::plan::checkpoint::mc::ENGRAM_FP8_LAYOUT,
                        "row_start": row_start.to_string(),
                    },
                    &part.tensor: {
                        "dtype": "U8",
                        "shape": [part.rows, engram.row_bytes],
                        "data_offsets": [0, bytes],
                    }
                })).unwrap();
                let mut f = std::fs::File::create(src.path().join(&part.file)).unwrap();
                f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&header).unwrap();
                f.set_len(8 + header.len() as u64 + bytes).unwrap();
                row_start += part.rows;
            }
        }
        std::fs::write(src.path().join("unused_decoy.bin"), b"decoy").unwrap();
        let spark = ReadRole::Spark { rank: 0, world: 2 };

        // Default ENGRAM_PLACEMENT=auto (engram_warm=false) and explicit ENGRAM_PLACEMENT=spark
        // both include all 4 FP8 Engram shards for Spark workers.
        for placement in [crate::cli::EngramPlacementArg::Auto, crate::cli::EngramPlacementArg::Spark] {
            let mut plan_args = args(src.path(), 2, false);
            plan_args.engram_placement = placement;
            let mut manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[spark]).unwrap();
            attach_snapshots(&mut manifest, &[spark], &plan_args, &view).unwrap();
            let dst = tempfile::tempdir().unwrap();
            let copied = copy_manifest_files(src.path(), dst.path(), &manifest);
            for layer in [1usize, 11, 21, 31] {
                assert!(copied.contains(&format!("engram-fp8-layer-{layer:02}-part-00000.safetensors")));
            }
            prepare_hy4_flash_engram_from_snapshot(dst.path(), 2).unwrap();
            std::fs::remove_file(dst.path().join("engram-fp8-layer-21-part-00000.safetensors")).unwrap();
            assert!(prepare_hy4_flash_engram_from_snapshot(dst.path(), 2).is_err());
        }

        // ENGRAM_PLACEMENT=local or ENGRAM_WARM=on omits FP8 Engram shards from Spark role.
        for (placement, warm) in [
            (crate::cli::EngramPlacementArg::Local, false),
            (crate::cli::EngramPlacementArg::Auto, true),
        ] {
            let mut plan_args = args(src.path(), 2, false);
            plan_args.engram_placement = placement;
            plan_args.engram_warm = warm;
            let mut manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[spark]).unwrap();
            attach_snapshots(&mut manifest, &[spark], &plan_args, &view).unwrap();
            assert!(
                !manifest.files.iter().any(|f| f.path.starts_with("engram-fp8-")),
                "placement={placement:?} warm={warm} should omit FP8 Engram shards from Spark role"
            );
        }
    }

    #[test]
    fn v41_exl3_engram_companion_and_minimax_bundled_dspark_open_copy_only() {
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3;
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_placement::plan::testing::{write_v41_exl3_hub, V41_EXL3_MAX};
        use cuteafd_loader_plan::plan::files::ReadRole;

        // 1. DeepSeek V4.1 EXL3 + ENGRAM_MODEL_ID companion copy-only open + negative mutation.
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        std::fs::write(snapshot.join("unused_decoy.bin"), b"decoy").unwrap();
        let mut plan_args = args(&snapshot, 2, false);
        plan_args.speculator = "dspark".into();
        plan_args.hf_home = Some(home.path().into());
        let coord = ReadRole::Coordinator { local_experts: false, speculator: true };
        let view = original_view(&snapshot);
        let mut manifest = cuteafd_loader::plan::files::manifest_roles_view(&view, &[coord]).unwrap();
        attach_snapshots(&mut manifest, &[coord], &plan_args, &view).unwrap();
        assert_eq!(manifest.additional_snapshots.len(), 1);
        let eng_manifest = &manifest.additional_snapshots[0];
        let eng_src = std::path::PathBuf::from(&eng_manifest.snapshot);
        std::fs::write(eng_src.join("unused_decoy.bin"), b"decoy").unwrap();

        let copy_primary = tempfile::tempdir().unwrap();
        let copy_eng = tempfile::tempdir().unwrap();
        copy_manifest_files(&snapshot, copy_primary.path(), &manifest);
        copy_manifest_files(&eng_src, copy_eng.path(), eng_manifest);

        let copied_view = CheckpointView::select(copy_primary.path(), CoreView::Original).unwrap();
        let bound = exl3::with_engram_source(copied_view, Some(copy_eng.path())).unwrap();
        cuteafd_loader::plan::files::open_role_view(&bound, coord).unwrap();

        // Negative mutation: deleting one companion shard fails exl3::with_engram_source.
        std::fs::remove_file(copy_eng.path().join("model-00047-of-00048.safetensors")).unwrap();
        let retry = CheckpointView::select(copy_primary.path(), CoreView::Original).unwrap();
        assert!(exl3::with_engram_source(retry, Some(copy_eng.path())).is_err());

        // 2. MiniMax M3 bundled dspark/ directory included when speculator=dspark, omitted when off.
        let mm_src = tempfile::tempdir().unwrap();
        let mut mm_cfg: serde_json::Value = serde_json::from_str(
            include_str!("../../../cuteafd-loader/src/families/minimax_m3/fixtures/config.json"),
        ).unwrap();
        let experts = 4usize;
        mm_cfg["text_config"]["num_hidden_layers"] = 4.into();
        mm_cfg["text_config"]["num_local_experts"] = experts.into();
        mm_cfg["text_config"]["moe_layer_freq"].as_array_mut().unwrap().truncate(4);
        for key in ["sparse_attention_freq", "sparse_disable_index_value"] {
            mm_cfg["text_config"]["sparse_attention_config"][key].as_array_mut().unwrap().truncate(4);
        }
        mm_cfg.as_object_mut().unwrap().remove("vision_config");
        let vocab = mm_cfg["text_config"]["vocab_size"].as_u64().unwrap() as usize;
        let hidden = mm_cfg["text_config"]["hidden_size"].as_u64().unwrap() as usize;
        use cuteafd_loader_placement::plan::testing::t;
        let mut mm_tensors = vec![
            t("language_model.model.embed_tokens.weight", "BF16", &[vocab, hidden]),
            t("language_model.lm_head.weight", "BF16", &[vocab, hidden]),
            t("language_model.model.norm.weight", "BF16", &[hidden]),
        ];
        for layer in 0..4usize {
            let p = format!("language_model.model.layers.{layer}.");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                mm_tensors.push(t(format!("{p}{norm}.weight"), "BF16", &[hidden]));
            }
            for (name, n, k) in [("q_proj", 8192, 6144), ("k_proj", 512, 6144), ("v_proj", 512, 6144),
                ("o_proj", 6144, 8192), ("index_q_proj", 512, 6144), ("index_k_proj", 128, 6144)] {
                mm_tensors.push(t(format!("{p}self_attn.{name}.weight"), "F8_E4M3", &[n, k]));
                mm_tensors.push(t(format!("{p}self_attn.{name}.weight_scale_inv"), "U8", &[n, k / 32]));
            }
            let (stem, inter) = if layer == 3 { ("block_sparse_moe.shared_experts", 3072) } else { ("mlp", 12288) };
            for (proj, n, k) in [("gate", inter, 6144), ("up", inter, 6144), ("down", 6144, inter)] {
                mm_tensors.push(t(format!("{p}{stem}.{proj}_proj.weight"), "F8_E4M3", &[n, k]));
                mm_tensors.push(t(format!("{p}{stem}.{proj}_proj.weight_scale_inv"), "U8", &[n, k / 32]));
            }
            for norm in ["q_norm", "k_norm", "index_q_norm", "index_k_norm"] {
                mm_tensors.push(t(format!("{p}self_attn.{norm}.weight"), "BF16", &[128]));
            }
            if layer == 3 {
                mm_tensors.push(t(format!("{p}block_sparse_moe.gate.weight"), "F32", &[experts, 6144]));
                mm_tensors.push(t(format!("{p}block_sparse_moe.e_score_correction_bias"), "F32", &[experts]));
                for e in 0..experts {
                    for (w, n, k) in [("w1", 3072, 6144), ("w3", 3072, 6144), ("w2", 6144, 3072)] {
                        let s = format!("{p}block_sparse_moe.experts.{e}.{w}");
                        mm_tensors.push(t(format!("{s}.weight_packed"), "U8", &[n, k / 2]));
                        mm_tensors.push(t(format!("{s}.weight_scale"), "F8_E4M3", &[n, k / 16]));
                        mm_tensors.push(t(format!("{s}.weight_global_scale"), "F32", &[]));
                        mm_tensors.push(t(format!("{s}.input_global_scale"), "F32", &[]));
                    }
                }
            }
        }
        write_snapshot(mm_src.path(), &mm_cfg, &mm_tensors, None);
        std::fs::create_dir_all(mm_src.path().join("dspark")).unwrap();
        std::fs::write(
            mm_src.path().join("dspark/config.json"),
            serde_json::to_vec(&serde_json::json!({
                "architectures": ["DSparkMiniMaxDraftModel"],
                "dspark_markov_head_type": "vanilla",
                "dspark_use_dense_ffn": true,
                "num_hidden_layers": 1,
                "layer_types": ["sliding_attention"],
                "dspark_target_layer_ids": [1, 2],
                "dspark_block_size": 8,
                "dspark_markov_rank": 256,
                "dspark_noise_token_id": 1,
                "sliding_window": 256,
                "dspark_ffn_hidden_size": 1024,
                "enable_confidence_head": true
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(mm_src.path().join("dspark/model.safetensors"), b"dspark-fixture").unwrap();
        std::fs::write(mm_src.path().join("unused_decoy.bin"), b"decoy").unwrap();
        let mm_view = original_view(mm_src.path());
        let mm_coord = ReadRole::Coordinator { local_experts: true, speculator: true };

        let mut mm_on = args(mm_src.path(), 0, false);
        mm_on.speculator = "dspark".into();
        let mut mm_manifest = cuteafd_loader::plan::files::manifest_roles_view(&mm_view, &[mm_coord]).unwrap();
        attach_snapshots(&mut mm_manifest, &[mm_coord], &mm_on, &mm_view).unwrap();
        let copy_mm = tempfile::tempdir().unwrap();
        let mm_files = copy_manifest_files(mm_src.path(), copy_mm.path(), &mm_manifest);
        assert!(mm_files.contains("dspark/config.json") && mm_files.contains("dspark/model.safetensors"));
        assert!(cuteafd_loader_plan::formats::block_dspark::MiniMaxM3DsparkConfig::read(copy_mm.path()).unwrap().is_some());

        // Negative mutation: deleting dspark/config.json drops bundled dSpark discovery.
        std::fs::remove_file(copy_mm.path().join("dspark/config.json")).unwrap();
        assert!(cuteafd_loader_plan::formats::block_dspark::MiniMaxM3DsparkConfig::read(copy_mm.path()).unwrap().is_none());

        let mut mm_off = args(mm_src.path(), 0, false);
        mm_off.speculator = "off".into();
        let mut mm_off_manifest = cuteafd_loader::plan::files::manifest_roles_view(&mm_view, &[mm_coord]).unwrap();
        attach_snapshots(&mut mm_off_manifest, &[mm_coord], &mm_off, &mm_view).unwrap();
        assert!(!mm_off_manifest.files.iter().any(|f| f.path.starts_with("dspark/")));
    }

    #[test]
    fn card_memory_sample_cli_parsing_host_label_and_fail_closed() {
        use clap::Parser;
        let dir = tempfile::tempdir().unwrap();
        let mount_path = dir.path().join("container-mount.log");
        std::fs::write(&mount_path,
            "2026-12-26T03:41:21Z INFO inv: runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 sms=188 arch=sm_120 driver=13.2 phase=PreWeight\n\
             2026-12-26T03:41:21Z INFO inv: loaded code reserved beside admission device=0 family=\"glm54\" pending_bytes=71303168\n").unwrap();
        let post_only = dir.path().join("postload.log");
        std::fs::write(&post_only, "runtime inventory device=0 total_bytes=100 free_bytes=50 phase=PostLoad\n").unwrap();

        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "plan", "/not-read", "--layout", "--rtx", "1",
            "--card-memory-sample", mount_path.to_str().unwrap(),
            "--card-memory-sample-label", "/host/runs/coordinator.log",
            "--card-memory-sample-total-bytes", "101973491712",
        ]).unwrap();
        let crate::cli::Commands::Plan(parsed) = cli.command else { panic!("plan") };
        let opts = options(&parsed).unwrap();
        let sample = opts.layout.unwrap().card_memory_samples.unwrap();
        assert_eq!(sample.origin, "/host/runs/coordinator.log");

        // Mismatched selected card total (e.g., raptor GPU 0 vs GPU 1 3 MiB difference) fails closed by name.
        let mut wrong_total = parsed.clone();
        wrong_total.card_memory_sample_total_bytes = Some(vec![101_970_345_984]);
        let err = options(&wrong_total).unwrap_err().to_string();
        assert!(err.contains("/host/runs/coordinator.log")
            && err.contains("101973491712")
            && err.contains("101970345984")
            && !err.contains("container-mount.log"), "{err}");

        // Error messages show the host label instead of the container mount path.
        let mut wrong_count = parsed.clone();
        wrong_count.rtx = 2;
        let err = options(&wrong_count).unwrap_err().to_string();
        assert!(err.contains("/host/runs/coordinator.log") && !err.contains("container-mount.log"), "{err}");

        let mut no_layout = parsed;
        no_layout.layout = false;
        assert!(options(&no_layout).unwrap_err().to_string().contains("--layout"));

        let mut post_args = args(std::path::Path::new("/not-read"), 1, false);
        post_args.rtx = 1;
        post_args.card_memory_sample = Some(post_only);
        post_args.card_memory_sample_label = Some("/host/post.log".into());
        let err = options(&post_args).unwrap_err().to_string();
        assert!(err.contains("PostLoad") && err.contains("/host/post.log"), "{err}");
    }

    #[test]
    fn plan_options_threads_expert_swap_boundary_and_rejects_unsupported_families() {
        use clap::Parser;
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_loader_placement::plan::testing::{write_v41_exl3_hub, V41_EXL3_MAX};

        // CLI `--expert-swap-boundary static` and `on` both thread into `LayoutOptions`.
        for (flag, expected) in [
            ("static", ExpertSwapBoundary::Static),
            ("on", ExpertSwapBoundary::On),
        ] {
            let cli = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", "/not-read", "--layout", "--rtx", "1",
                "--expert-swap-boundary", flag,
            ]).unwrap();
            let crate::cli::Commands::Plan(parsed) = cli.command else { panic!("plan") };
            let opts = options(&parsed).unwrap();
            assert_eq!(opts.layout.as_ref().unwrap().expert_swap_boundary, expected);
            assert!(opts.layout.as_ref().unwrap().saved_use.is_none());
            assert_eq!(
                opts.layout.as_ref().unwrap().kv_decode_reserve_chunk,
                cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
            );
        }
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout", "--usage-dir", "/usage"]).unwrap();
        let crate::cli::Commands::Plan(parsed) = cli.command else { panic!("plan") };
        assert!(options(&parsed).unwrap().layout.unwrap().saved_use.is_some());
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--layout", "--expert-prefill-on-card", "all"]).unwrap();
        let crate::cli::Commands::Plan(parsed) = cli.command else { panic!("plan") };
        assert_eq!(options(&parsed).unwrap().layout.unwrap().expert_prefill_on_card,
            cuteafd_core::expert_cache::ExpertPrefillOnCard::All);

        // CLI `--kv-decode-reserve-chunk` threads into `LayoutOptions` and rejects zero.
        for chunk in [1_024u64, 4_096, 32_768] {
            let text = chunk.to_string();
            let cli = crate::cli::Cli::try_parse_from([
                "cuteafd", "plan", "/not-read", "--layout", "--rtx", "1",
                "--kv-decode-reserve-chunk", &text,
            ]).unwrap();
            let crate::cli::Commands::Plan(parsed) = cli.command else { panic!("plan") };
            let opts = options(&parsed).unwrap();
            assert_eq!(opts.layout.as_ref().unwrap().kv_decode_reserve_chunk, chunk);
        }
        assert!(crate::cli::Cli::try_parse_from([
            "cuteafd", "plan", "/not-read", "--layout", "--rtx", "1",
            "--kv-decode-reserve-chunk", "0",
        ]).is_err());

        // Non-FITQ2 DeepSeek-V4.1-Flash (MC EXL3) refuses BOTH `static` and `on` fail-closed
        // rather than silently planning `off`.
        let home = tempfile::tempdir().unwrap();
        let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
        for mode in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            let mut v41_args = args(&snapshot, 2, false);
            v41_args.rtx = 1;
            v41_args.expert_swap_boundary = mode;
            let v41_opts = options(&v41_args).unwrap();
            let report = cuteafd_loader::plan::plan(&snapshot, &v41_opts).unwrap();
            assert!(!report.placement_supported, "non-FITQ2 V4.1 must refuse {mode} boundary in plan");
            let needle = format!("EXPERT_SWAP_BOUNDARY={mode}");
            assert!(
                report.hints.iter().any(|h| h.what.contains(&needle) && h.what.contains("FITQ 2.0")),
                "expected {needle} FITQ 2.0 refusal hint, got: {:?}",
                report.hints
            );
        }
    }

    #[test]
    fn kv_tier_plan_validation_defaults_off_emits_unqualified_work_and_fails_closed() {
        use clap::Parser;
        let parse = |extra: &[&str]| -> PlanArgs {
            let mut argv = vec!["cuteafd", "plan", "/not-read"];
            argv.extend_from_slice(extra);
            let crate::cli::Commands::Plan(parsed) = crate::cli::Cli::try_parse_from(argv).unwrap().command else {
                panic!("plan")
            };
            parsed
        };

        use cuteafd_loader_placement::placement::AttentionPlacement;
        // Default `--kv-tier off`: succeeds on every family and emits ZERO warnings.
        let off = parse(&[]);
        assert_eq!(off.kv_tier, crate::shared::prefix::KvTierModeArg::Off);
        for d in cuteafd_core::prefix::ALL_FAMILY_KV_TIER_DESCRIPTORS {
            validate_plan_kv_tier(&off, d.family).unwrap();
            assert!(plan_kv_tier_unqualified_warning(&off, d.family, AttentionPlacement::Heads).is_none());
        }

        // `hy4` non-BMS + `--kv-tier host-ddr5|ddr5|spark|spark-ddr5`: succeeds and derives
        // `parity` from resolved `AttentionPlacement::Context` (NOT raw `--attention-placement auto`).
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let hy4_ok = parse(&["--kv-tier", mode_flag, "--rtx", "2"]);
            validate_plan_kv_tier(&hy4_ok, "hy4").unwrap();
            let w_ctx = plan_kv_tier_unqualified_warning(&hy4_ok, "hy4", AttentionPlacement::Context)
                .expect("unverified warning");
            assert_eq!(w_ctx.area, "kv_tier");
            assert_eq!(w_ctx.family, "hy4");
            assert!(
                w_ctx.cell.contains(&format!("tier={expected_label}"))
                    && w_ctx.cell.contains("parity=true")
                    && w_ctx.cell.contains("tracking=#1521"),
                "{}",
                w_ctx.cell
            );
            let w_heads = plan_kv_tier_unqualified_warning(&hy4_ok, "hy4", AttentionPlacement::Heads)
                .expect("unverified warning");
            assert!(w_heads.cell.contains("parity=false"), "{}", w_heads.cell);
        }

        // `hy4` with 0 Sparks fails closed for `spark` and `spark-ddr5`.
        for spark_mode in ["spark", "spark-ddr5"] {
            let zero_sparks = parse(&["--kv-tier", spark_mode, "--spark-ranks", "0"]);
            assert!(
                validate_plan_kv_tier(&zero_sparks, "hy4").is_err(),
                "{spark_mode} with 0 Sparks must fail closed"
            );
        }

        // `hy4` BMS + `--kv-tier host-ddr5|spark|spark-ddr5`: fails closed.
        for mode_flag in ["host-ddr5", "spark", "spark-ddr5"] {
            let mut hy4_bms = parse(&["--kv-tier", mode_flag]);
            hy4_bms.kv.mla = cuteafd_core::MlaKvLayout::I4m;
            assert!(validate_plan_kv_tier(&hy4_bms, "hy4").is_err());
        }

        // `minimax_m3` non-BMS with SPECULATOR=off (including config-resolved off): succeeds across
        // host-ddr5/ddr5/spark/spark-ddr5; with dSpark drafter or 0 Sparks: fails closed.
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let mut mm_ok = parse(&["--kv-tier", mode_flag]);
            let mut mm_cfg = std::collections::BTreeMap::new();
            mm_cfg.insert("SPECULATOR".into(), "off".into());
            resolve_speculator(&mut mm_ok, std::path::Path::new("."), "minimax_m3", &mm_cfg).unwrap();
            assert_eq!(mm_ok.speculator, "off");
            validate_plan_kv_tier(&mm_ok, "minimax_m3").unwrap();
            let w = plan_kv_tier_unqualified_warning(&mm_ok, "minimax_m3", AttentionPlacement::Heads)
                .unwrap();
            assert_eq!(w.family, "minimax_m3");
            assert!(w.cell.contains(&format!("tier={expected_label}")));

            let mut mm_draft = parse(&["--kv-tier", mode_flag]);
            mm_draft.speculator = "dspark".into();
            assert!(validate_plan_kv_tier(&mm_draft, "minimax_m3").is_err());
        }
        let mut mm_zero_sparks = parse(&["--kv-tier", "spark", "--spark-ranks", "0"]);
        mm_zero_sparks.speculator = "off".into();
        assert!(validate_plan_kv_tier(&mm_zero_sparks, "minimax_m3").is_err());

        // `glm54` (non-BMS and BMS CarriedByMark, 1-GPU Uniform and 2-GPU Parity ContextSplit,
        // with or without DFlash2): succeeds across host-ddr5/ddr5/spark/spark-ddr5; fails closed
        // on 0 Sparks under spark/spark-ddr5 and on HOST_CACHE_BYTES=0 under all enabled modes!
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let glm_ok = parse(&["--kv-tier", mode_flag, "--rtx", "2"]);
            validate_plan_kv_tier(&glm_ok, "glm54").unwrap();
            let w_ctx = plan_kv_tier_unqualified_warning(&glm_ok, "glm54", AttentionPlacement::Context)
                .expect("unverified warning");
            assert_eq!(w_ctx.family, "glm54");
            assert!(
                w_ctx.cell.contains(&format!("tier={expected_label}"))
                    && w_ctx.cell.contains("parity=true")
                    && w_ctx.cell.contains("tracking=#1521"),
                "{}",
                w_ctx.cell
            );
            let mut glm_bms = parse(&["--kv-tier", mode_flag]);
            glm_bms.kv.mla = cuteafd_core::MlaKvLayout::I4m;
            validate_plan_kv_tier(&glm_bms, "glm54").unwrap();

            let glm_zero_host = parse(&["--kv-tier", mode_flag, "--host-cache-bytes", "0"]);
            assert!(
                validate_plan_kv_tier(&glm_zero_host, "glm54").is_err(),
                "glm54 {mode_flag} with HOST_CACHE_BYTES=0 must fail closed (requires mark budget)"
            );
        }
        for spark_mode in ["spark", "spark-ddr5"] {
            let glm_zero_sparks = parse(&["--kv-tier", spark_mode, "--spark-ranks", "0"]);
            assert!(validate_plan_kv_tier(&glm_zero_sparks, "glm54").is_err());
        }

        // `nemochonk` with MTP disabled (`--native-mtp-layers 0` or `SPECULATOR=off`): succeeds
        // across host-ddr5/ddr5/spark/spark-ddr5; with MTP active, 0 Sparks, or HOST_CACHE_BYTES=0:
        // fails closed!
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let nc_ok = parse(&["--kv-tier", mode_flag, "--native-mtp-layers", "0"]);
            validate_plan_kv_tier(&nc_ok, "nemochonk").unwrap();
            let w = plan_kv_tier_unqualified_warning(&nc_ok, "nemochonk", AttentionPlacement::Layers)
                .unwrap();
            assert_eq!(w.family, "nemochonk");
            assert!(
                w.cell.contains(&format!("tier={expected_label}"))
                    && w.cell.contains("parity=false")
                    && w.cell.contains("tracking=#1521"),
                "{}",
                w.cell
            );
            let nc_mtp = parse(&["--kv-tier", mode_flag]); // default native_mtp_layers=3
            assert!(validate_plan_kv_tier(&nc_mtp, "nemochonk").is_err());
            let nc_zero_host = parse(&[
                "--kv-tier", mode_flag, "--native-mtp-layers", "0", "--host-cache-bytes", "0",
            ]);
            assert!(validate_plan_kv_tier(&nc_zero_host, "nemochonk").is_err());
        }
        let nc_zero_sparks = parse(&[
            "--kv-tier", "spark", "--native-mtp-layers", "0", "--spark-ranks", "0",
        ]);
        assert!(validate_plan_kv_tier(&nc_zero_sparks, "nemochonk").is_err());

        // `hy4_flash` (Uniform and Parity ContextSplit, non-BMS & BMS CarriedByMark, with or
        // without DFly2): succeeds across host-ddr5/ddr5/spark/spark-ddr5; fails closed on
        // HOST_CACHE_BYTES=0 and 0 Sparks under spark/spark-ddr5.
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let hy4f_ok = parse(&["--kv-tier", mode_flag, "--rtx", "2"]);
            validate_plan_kv_tier(&hy4f_ok, "hy4_flash").unwrap();
            let w_ctx = plan_kv_tier_unqualified_warning(&hy4f_ok, "hy4_flash", AttentionPlacement::Context)
                .expect("unverified warning");
            assert_eq!(w_ctx.family, "hy4_flash");
            assert!(
                w_ctx.cell.contains(&format!("tier={expected_label}"))
                    && w_ctx.cell.contains("parity=true")
                    && w_ctx.cell.contains("tracking=#1521"),
                "{}",
                w_ctx.cell
            );
            let mut hy4f_bms = parse(&["--kv-tier", mode_flag]);
            hy4f_bms.kv.mla = cuteafd_core::MlaKvLayout::I4m;
            validate_plan_kv_tier(&hy4f_bms, "hy4_flash").unwrap();
            let hy4f_zero_host = parse(&["--kv-tier", mode_flag, "--host-cache-bytes", "0"]);
            assert!(validate_plan_kv_tier(&hy4f_zero_host, "hy4_flash").is_err());
        }
        for spark_mode in ["spark", "spark-ddr5"] {
            let hy4f_zero_sparks = parse(&["--kv-tier", spark_mode, "--spark-ranks", "0"]);
            assert!(validate_plan_kv_tier(&hy4f_zero_sparks, "hy4_flash").is_err());
        }

        // `ling33` (non-BMS & BMS CarriedByMark, with or without dSpark): succeeds across
        // host-ddr5/ddr5/spark/spark-ddr5; fails closed on HOST_CACHE_BYTES=0 and 0 Sparks.
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            let ling_ok = parse(&["--kv-tier", mode_flag]);
            validate_plan_kv_tier(&ling_ok, "ling33").unwrap();
            let w = plan_kv_tier_unqualified_warning(&ling_ok, "ling33", AttentionPlacement::Layers)
                .unwrap();
            assert_eq!(w.family, "ling33");
            assert!(
                w.cell.contains(&format!("tier={expected_label}"))
                    && w.cell.contains("parity=false")
                    && w.cell.contains("tracking=#1521"),
                "{}",
                w.cell
            );
            let ling_zero_host = parse(&["--kv-tier", mode_flag, "--host-cache-bytes", "0"]);
            assert!(validate_plan_kv_tier(&ling_zero_host, "ling33").is_err());
        }
        for spark_mode in ["spark", "spark-ddr5"] {
            let ling_zero_sparks = parse(&["--kv-tier", spark_mode, "--spark-ranks", "0"]);
            assert!(validate_plan_kv_tier(&ling_zero_sparks, "ling33").is_err());
        }

        // `qwen4` / `qwen4_moe` (1x/2x RTX Layers/Heads, non-BMS & BMS CarriedByMark, cold
        // DFlash2 or SPECULATOR=off): succeeds across host-ddr5/ddr5/spark/spark-ddr5; fails
        // closed on native MTP, warm DFlash2 (`--prefix-draft on`), HOST_CACHE_BYTES=0,
        // and 0 Sparks under spark/spark-ddr5.
        for (mode_flag, expected_label) in [
            ("host-ddr5", "host_ddr5"),
            ("ddr5", "host_ddr5"),
            ("spark", "spark"),
            ("spark-ddr5", "spark_ddr5"),
        ] {
            for fam in ["qwen4", "qwen4_moe"] {
                let qwen_ok = parse(&["--kv-tier", mode_flag, "--native-mtp-layers", "0"]);
                validate_plan_kv_tier(&qwen_ok, fam).unwrap();
                let w = plan_kv_tier_unqualified_warning(&qwen_ok, fam, AttentionPlacement::Layers)
                    .unwrap();
                assert_eq!(w.family, "qwen4");
                assert!(
                    w.cell.contains(&format!("tier={expected_label}"))
                        && w.cell.contains("parity=false")
                        && w.cell.contains("tracking=#1521"),
                    "{}",
                    w.cell
                );
                let mut qwen_dflash = parse(&["--kv-tier", mode_flag]);
                qwen_dflash.speculator = "dflash2".into();
                validate_plan_kv_tier(&qwen_dflash, fam).unwrap();

                let qwen_mtp = parse(&["--kv-tier", mode_flag]); // default native_mtp_layers=3
                assert!(validate_plan_kv_tier(&qwen_mtp, fam).is_err());

                let mut qwen_warm = parse(&["--kv-tier", mode_flag, "--native-mtp-layers", "0"]);
                qwen_warm.prefix_draft = cuteafd_core::prefix::PrefixDraft::On;
                assert!(validate_plan_kv_tier(&qwen_warm, fam).is_err());

                let qwen_zero_host = parse(&[
                    "--kv-tier", mode_flag, "--native-mtp-layers", "0", "--host-cache-bytes", "0",
                ]);
                assert!(validate_plan_kv_tier(&qwen_zero_host, fam).is_err());
            }
        }
        for spark_mode in ["spark", "spark-ddr5"] {
            let qwen_zero_sparks = parse(&[
                "--kv-tier", spark_mode, "--native-mtp-layers", "0", "--spark-ranks", "0",
            ]);
            assert!(validate_plan_kv_tier(&qwen_zero_sparks, "qwen4").is_err());
            assert!(validate_plan_kv_tier(&qwen_zero_sparks, "qwen4_moe").is_err());
        }

        // `lfm3` (RTX-only, 0 Sparks): succeeds on host-ddr5/ddr5 with positive HOST_CACHE_BYTES,
        // fails closed on spark/spark-ddr5 and HOST_CACHE_BYTES=0.
        for mode_flag in ["host-ddr5", "ddr5"] {
            let lfm_ok = parse(&["--kv-tier", mode_flag]);
            validate_plan_kv_tier(&lfm_ok, "lfm3").unwrap();
            let w = plan_kv_tier_unqualified_warning(&lfm_ok, "lfm3", AttentionPlacement::Heads)
                .unwrap();
            assert_eq!(w.family, "lfm3");
            assert!(
                w.cell.contains("tier=host_ddr5")
                    && w.cell.contains("parity=false")
                    && w.cell.contains("tracking=#1521"),
                "{}",
                w.cell
            );
            let lfm_zero_host = parse(&["--kv-tier", mode_flag, "--host-cache-bytes", "0"]);
            assert!(validate_plan_kv_tier(&lfm_zero_host, "lfm3").is_err());
        }
        for spark_mode in ["spark", "spark-ddr5"] {
            let lfm_spark = parse(&["--kv-tier", spark_mode]);
            assert!(validate_plan_kv_tier(&lfm_spark, "lfm3").is_err());
        }

        // Unsupported families fail closed for ALL enabled KV_TIER modes (including spark & spark-ddr5).
        for mode_flag in ["host-ddr5", "ddr5", "spark", "spark-ddr5"] {
            let arg = parse(&["--kv-tier", mode_flag]);
            assert!(validate_plan_kv_tier(&arg, "deepseek_v4").is_err());
            assert!(validate_plan_kv_tier(&arg, "deepseek_v41").is_err());
        }
    }

    #[test]
    fn resolve_config_honors_fitq2_native_non128_and_cli_precedence() {
        use clap::CommandFactory;
        use std::collections::BTreeMap;
        let parse_with_explicit = |extra: &[&str]| {
            let mut argv = vec!["cuteafd", "plan", "/tmp/snap"];
            argv.extend_from_slice(extra);
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let (_, sub) = matches.subcommand().unwrap();
            let explicit = crate::cli::explicit_settings(sub);
            let cli = <crate::cli::Cli as clap::FromArgMatches>::from_arg_matches(&matches).unwrap();
            let crate::cli::Commands::Plan(mut args) = cli.command else { unreachable!() };
            args.explicit_settings = explicit;
            args
        };

        let mut on = parse_with_explicit(&[]);
        resolve_config(&mut on, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), "on".into())])).unwrap();
        assert!(on.attention.fitq2_native_non128);

        let mut off = parse_with_explicit(&[]);
        resolve_config(&mut off, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), "off".into())])).unwrap();
        assert!(!off.attention.fitq2_native_non128);

        let mut true_val = parse_with_explicit(&[]);
        resolve_config(&mut true_val, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), "true".into())])).unwrap();
        assert!(true_val.attention.fitq2_native_non128);

        let mut false_val = parse_with_explicit(&[]);
        resolve_config(&mut false_val, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), "false".into())])).unwrap();
        assert!(!false_val.attention.fitq2_native_non128);

        // Explicit CLI `--fitq2-native-non128` wins over `FITQ2_NATIVE_NON128=off` in config.
        let mut cli_wins = parse_with_explicit(&["--fitq2-native-non128"]);
        resolve_config(&mut cli_wins, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), "off".into())])).unwrap();
        assert!(cli_wins.attention.fitq2_native_non128);

        // Invalid value fails closed.
        for bad_val in ["maybe", "bogus", "1", "yes"] {
            let mut bad = parse_with_explicit(&[]);
            let err = resolve_config(&mut bad, &BTreeMap::from([("FITQ2_NATIVE_NON128".into(), bad_val.into())]))
                .unwrap_err()
                .to_string();
            assert!(err.contains("FITQ2_NATIVE_NON128 must be on or off"), "{bad_val}: {err}");
        }
    }
}
