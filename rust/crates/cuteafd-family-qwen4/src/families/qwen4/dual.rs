//! Qwen on two RTX: whole-layer attention owners with admitted TP2/Spark expert homes, or Flash Next's head split.
use super::{admission, attention_plan, engine, ple, required_fp8_programs, weights, EngineArgs, Opened};
use anyhow::{ensure, Context, Result};
use crate::shared::memory::device::{Device, Stream};
use cuteafd_loader_placement::{placement::GpuBudget, placement::LayerMode, placement::Onboard};
use cuteafd_loader_qwen4::{families::qwen4::head_split, placement::families::qwen4};

/// Every layer at its owner, or without owners the head split's halves on both GPUs.
fn load_model<'a>(loader: &weights::Qwen4Loader<'a>, cfg: &cuteafd_loader_qwen4::families::qwen4::Qwen4Config, layers: usize,
    owners: &[usize], ranks: [(Device<'a>, *mut std::ffi::c_void); 2], mtp: bool, fp8_head: bool) -> Result<weights::Qwen4Weights<'a>> {
    if owners.is_empty() { loader.model_heads(cfg, layers, ranks, mtp, fp8_head) }
    else { loader.model_placed(cfg, owners, &ranks, mtp, fp8_head) }
}

impl Opened {
    pub(super) fn with_dual_engine<T>(&self, args: &EngineArgs, local_fallback_args: Option<EngineArgs>,
        peer: i32, attention: cuteafd_loader_placement::placement::AttentionPlacement, context: cuteafd_loader_placement::placement::planner::Context,
        media: impl FnOnce() -> Result<crate::shared::experts::rtx::dense::Records>,
        body: impl FnOnce(&engine::Qwen4Engine<'_>) -> Result<T>) -> Result<T> {
        ensure!(!args.shared_only && args.expert_window.is_none(), "Qwen dual needs resident admitted experts");
        ensure!(peer != args.device, "Qwen dual devices must differ");
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let heads = attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads;
        let mtp = args.mtp > 0 && layers == self.cfg.layers;
        let decode_rows = args.resolved_decode_rows(args.slots as u64)?;
        if args.kv_format.bms_layout().is_some() {
            ensure!(args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
                "Qwen4 BMS live decode is unqualified");
            ensure!(!mtp, "Qwen4 BMS KV cache refuses native MTP (RFC #402 C2); set SPECULATOR=off");
            ensure!(decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS,
                "{}", cuteafd_core::BmsError::DecodeRows(decode_rows));
        }
        cuteafd_bench::context::set_resolved("decode-rows", &decode_rows.to_string());
        cuteafd_bench::context::set_resolved("mtp", &if mtp { args.mtp.min(engine::DECODE_ROWS - 1) } else { 0 }.to_string());
        let devices = [args.device, peer].map(|id| Device { library: &self.library, id });
        let _entry = devices[0].enter()?;
        for rank in 0..2 { devices[rank].run(|| self.library.cuda_enable_peer(devices[1-rank].id))?; }
        let live = args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On;
        let selected = |name: &str| cuteafd_loader_qwen4::families::qwen4::selected_program(name, args.kv_format, live);
        let halves = if heads { head_split::programs(args.kv_format) } else { Vec::new() };
        let launched = |name: &str| selected(name) || halves.iter().any(|half| half == name);
        let plan = attention_plan(args, mtp)?;
        let mut programs = Vec::with_capacity(2);
        for device in devices {
            programs.push(device.run(|| self.library.programs()?.with_manifest(&args.manifest)?
                .with_attention_plan(plan, launched))?);
        }
        for program in &programs {
            program.capacities().require_context("qwen4", args.max_context)?;
            super::programs::validate_selected(&self.cfg, program, args.max_context, args.kv_format, selected)?;
            for name in required_fp8_programs(args, decode_rows) { program.spec(&name)?; }
            if heads { head_split::check_programs(args.kv_format, |name| program.contains(name))?; }
        }
        let inventory = crate::shared::inventory::RuntimeInventory::measure(&self.library,
            &[args.device, peer], crate::shared::inventory::InventoryPhase::PreWeight, |id| {
                let rank = usize::from(id == peer);
                programs[rank].load_matching(|name| launched(name))?;
                self.library.peer_exchange_initialize()?;
                self.library.peer_abort_initialize()?;
                if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                    self.library.peer_diagnostic_initialize()?;
                }
                Ok(())
            })?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&args.manifest)?)?;
        let sms = [devices[0].run(|| self.library.sm_count())?, devices[1].run(|| self.library.sm_count())?];
        let manifests = qwen4::dual_program_manifests(&manifest,
            [u32::try_from(sms[0])?, u32::try_from(sms[1])?], plan, args.kv_format, live)?;
        let catalog = self.experts.as_ref().context("Qwen TP2 needs the selected expert catalog")?;
        let costs = qwen4::dual_expert_costs(catalog, layers, attention)?;
        let weights = admission::dual_weights(args, &self.checkpoint, &self.cfg, layers, mtp, attention)?;
        let mut base_fixed = weights.fixed;
        let local_rtx_encoder = args.serving_encoder.as_ref()
            .filter(|enc| matches!(enc.kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { .. }));
        if local_rtx_encoder.is_none() {
            base_fixed.extend(admission::loaded_media_weights(&[args.device, peer], args.planner_media_weights)?);
        }
        let ple_info = self.checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
            .map(|t| (weights.resident.ple_row_bytes, t.meta.dtype == cuteafd_core::DType::F8E4M3));
        // One mark over both GPUs, as Qwen4Prefix stores it: the head split's halves also repeat the index tails.
        let [_, mark_bytes] = cuteafd_loader_qwen4::serving_capacity::qwen_prefix_strides(&self.cfg, layers, mtp, args.kv_format,
            decode_rows, heads)?;
        let code = if catalog.exl3().is_some() { "exl3" } else { "fp8" };
        let mut pending = [0; 2];
        // The planner's program set: the half programs of the selected KV format only (plan/layout/qwen.rs).
        let halves = cuteafd_loader_qwen4::families::qwen4::head_split::programs(args.kv_format);
        for rank in 0..2 {
            pending[rank] = crate::shared::inventory::pending_code(&self.library, devices[rank].id,
                rank, true, "qwen4", code,
                &cuteafd_loader_placement::placement::ProgramSet::from_manifest_filtered(&manifests[rank],
                    if heads { &["qwen4", "qwen42"] } else { &["qwen4"] },
                    |name| !name.starts_with("qwen42_") || halves.iter().any(|half| half == name)))?;
        }
        let baselines = inventory.baselines(&[]);
        // Namespace identity alone selects push: both GPUs' dense records (and a
        // coordinator tower's) form one standalone group, admitted from headers here.
        use crate::shared::experts::rtx::push::{CoordinatorPush, PushPolicy};
        let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
        let host_embedding = if args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Host {
            u64::try_from(cuteafd_loader_qwen4::families::qwen4::weight_layout::embedding_table_bytes(&self.checkpoint)?)?
        } else { 0 };
        let peer_list: Vec<String> = args.peers.as_deref().unwrap_or("").split(',')
            .filter(|p| !p.is_empty()).map(str::to_owned).collect();
        let spark_caps = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_physical_bytes(
            &peer_list, peer_list.len())?;

        struct DualCandidate {
            rows: usize,
            sparks: usize,
            experts: qwen4::QwenExperts,
            host: qwen4::QwenHost,
            placement: cuteafd_loader_placement::placement::Placement,
            solved: cuteafd_loader_placement::placement::planner::ResolvedPlan,
            draft_budget: usize,
        }

        let solve_dual = |cand: &EngineArgs, spark_kv_units: Option<u64>| -> Result<DualCandidate> {
            let rows = cand.prefill_wave_rows().max(decode_rows);
            let sparks = cand.peers.as_ref().map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
            let mut experts = qwen4::QwenExperts::read(catalog, &cand.native_lib, layers, 2, attention, rows as u64)?;
            experts.remap_devices(&[cand.device, peer])?;
            let mut fixed = base_fixed.clone();
            let draft = if mtp { qwen4::dual_draft_demands(catalog, &cand.native_lib, rows as u64)? }
                else { Vec::new() };
            let draft_budget = usize::try_from(draft.iter().map(|d| d.bytes).sum::<u64>())?;
            fixed.extend(draft);
            let inputs = admission::inputs(cand, &self.cfg, layers, mtp, heads, Some(&manifests[0]), ple_info, 0)?;
            ensure!(mark_bytes > 0 && inputs.mark_bytes % mark_bytes == 0, "Qwen prefix reservation must name complete marks");
            let cand_spark_caps = &spark_caps[..sparks.min(spark_caps.len())];
            let host = admission::host_owners(cand, &self.cfg, layers, mtp, 2, heads, sparks, self.spark_bf16(),
                ple_info.map(|(row_bytes, _)| row_bytes), host_embedding, cand_spark_caps, spark_kv_units)?;
            let encoders = if let Some(encoder) = local_rtx_encoder {
                cuteafd_loader_qwen4::placement::families::qwen4::encoder::QwenEncoders {
                    candidates: vec![encoder.clone()],
                    media_cache: cand.planner_media_cache_bytes,
                    spark_budgets: Vec::new(),
                }
            } else {
                Default::default()
            };
            let (placement, solved) = qwen4::dual_admitted_with_dmabuf(&qwen4::QwenDualInputs {
                attention,
                decode_graphs: cand.decode_graphs, target_pool: None,
                experts: Some(experts.clone()), blas_head: crate::shared::target_head::TargetHead::configured().blas_head(!cand.mtp_fp8_head),
                resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()), context,
                owner_manifests: manifests.each_ref().map(Some),
                mark_slots: inputs.mark_bytes / mark_bytes, admission: inputs,
                gpus: [0, 1].map(|rank| GpuBudget { capacity_bytes: baselines[rank].0,
                    baseline: baselines[rank].1, reserve_bytes: cuteafd_loader_placement::placement::reserve::gpu("qwen4") }),
                arenas: &weights.arenas, layer_experts: &costs,
                layer_extra: &weights.layer_extra, fixed, tp2_workspace: [0; 2], pending_code_bytes: pending,
                max_context: cand.max_context as u64, requested_pool: (cand.pool_tokens > 0).then_some(cand.pool_tokens as u64),
                spark_ranks: sparks,
                onboard: cand.onboard.map(|setting| setting.resolve(catalog.routed_experts().routed_layers()))
                    .unwrap_or(Onboard::Auto),
                host: host.clone(), encoders,
            }, cand.kv_tier_mode().uses_spark())?;
            Ok(DualCandidate { rows, sparks, experts, host, placement, solved, draft_budget })
        };

        let (admitted_args, mut chosen) = super::admit_qwen_with_local_fallback(
            args.clone(),
            local_fallback_args,
            &spark_caps,
            |cand| solve_dual(cand, None),
            |cand| &cand.solved,
        )?;
        let args = &admitted_args;
        let kv_owners = if heads { vec![0usize; layers] } else { qwen4::dual_owners(layers) };
        let (mut spark_kv_plan, mut spark_kv_deduct) = self.plan_flash_next_spark_kv_tier(
            args,
            &chosen.placement,
            layers,
            &kv_owners,
            heads,
            decode_rows,
        )?;
        if args.kv_tier_mode().uses_spark() {
            let chosen_spark_caps = &spark_caps[..chosen.sparks.min(spark_caps.len())];
            let mut converged = false;
            for pass in 0..=3 {
                let units = spark_kv_plan
                    .as_ref()
                    .context("Qwen4 dual Spark KV-tier admission missing Spark vault plan")?
                    .runtime_capacity_units()?;
                let refined_host = admission::host_owners(
                    args,
                    &self.cfg,
                    layers,
                    mtp,
                    2,
                    heads,
                    chosen.sparks,
                    self.spark_bf16(),
                    ple_info.map(|(row_bytes, _)| row_bytes),
                    host_embedding,
                    chosen_spark_caps,
                    Some(units),
                )?;
                if refined_host.kv_tier_host == chosen.host.kv_tier_host {
                    converged = true;
                    break;
                }
                if pass == 3 {
                    break;
                }
                chosen = solve_dual(args, Some(units))?;
                let (next_plan, next_deduct) = self.plan_flash_next_spark_kv_tier(
                    args,
                    &chosen.placement,
                    layers,
                    &kv_owners,
                    heads,
                    decode_rows,
                )?;
                spark_kv_plan = next_plan;
                spark_kv_deduct = next_deduct;
            }
            ensure!(
                converged,
                "Qwen4 dual KV_TIER={} host vault admission failed to converge within 3 refinement passes",
                args.kv_tier_mode().label()
            );
        }
        let DualCandidate { rows, sparks, experts, mut host, placement, solved, draft_budget } = chosen;
        let host_headroom = super::engram::host_headroom_from_solved(&solved);
        let mut engram_plan = self.resolve_flash_next_engram_plan(
            args,
            &placement,
            layers,
            2,
            decode_rows,
            &mut host,
            host_headroom,
            spark_kv_deduct,
        )?;
        tracing::info!(ledger = %serde_json::to_string(&cuteafd_loader_plan::plan::SolvedPhaseLedger::from(&solved))?,
            "Qwen dual admitted phase ledger");
        cuteafd_loader_placement::placement::reserve::log_plan(&solved, "qwen4");
        if mtp {
            crate::shared::draft::report::publish(admission::mtp_report(&devices.map(|device| device.id), &solved, &[])?);
        }
        admission::publish_reconciliation(args, &inventory.gpus, &solved, sparks)?;
        inventory.record("qwen4", &inventory.gpus.iter().map(|g| g.free_bytes).collect::<Vec<_>>());
        cuteafd_bench::context::ResolvedSettings::placement(&placement).publish();
        tracing::info!(placement = %placement.summary(), pool_tokens = placement.pool_tokens,
            "Qwen dual shared solver admission before allocation");
        let media = media()?;
        let owners = placement.layers.iter().map(|layer| match layer.mode {
            LayerMode::Whole { gpu, .. } if !heads => Ok(Some(gpu as usize)),
            LayerMode::HeadSplit if heads => Ok(None),
            _ => anyhow::bail!("Qwen dual owner mode")
        }).collect::<Result<Option<Vec<_>>>>()?.unwrap_or_default();
        // The admitted arenas were planned at the fixed cut; allocate exactly those. The head split has no owners.
        if !heads {
            qwen4::check_dual_layer_owners(&owners)?;
            ensure!(owners == qwen4::dual_owners(layers), "Qwen dual solved owners differ from the planned arena cut");
        }
        let streams = [std::rc::Rc::new(Stream::new(devices[0])?), std::rc::Rc::new(Stream::new(devices[1])?)];
        let loader = weights::Qwen4Loader { library: &self.library, checkpoint: &self.checkpoint,
            fp8_decode: args.fp8_decode, fp8_scales: args.fp8_scales, stream: streams[0].raw,
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(&self.library)), arenas: None, half: None };
        let ranks = [(devices[0], streams[0].raw), (devices[1], streams[1].raw)];
        let embedding_on_gpu = args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu;
        let loader = if heads { loader.with_head_split_arenas(&self.cfg, layers, &ranks, mtp, args.mtp_fp8_head, embedding_on_gpu)? }
            else { loader.with_arenas(&self.cfg, &owners, &ranks, mtp, args.mtp_fp8_head, embedding_on_gpu)? };
        let (embedding, model) = match push_policy {
            PushPolicy::Required => {
                let load = std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::push(&self.library));
                let planning = weights::Qwen4Loader { dense: load.clone(), ..loader.clone() };
                let model = {
                    let _scope = cuteafd_ffi::memory_ledger::scope("weights");
                    load_model(&planning, &self.cfg, layers, &owners, ranks, mtp, args.mtp_fp8_head)?
                };
                let ((embedding, ()), mut records) = crate::shared::experts::rtx::dense::recording(||
                    crate::shared::token_io::TokenEmbedding::load_with(&self.library, self.embed_source()?,
                        args.token_io.embed_placement, || Ok(()), |name, bytes| loader.embedding_allocation(name, bytes)))?;
                records.extend(load.sink.as_ref().context("push sink")?.take_all());
                records.extend(media);
                let (landed, operands, staged, steps, largest, finishes) = records.summary();
                tracing::info!(landed, operands, staged, steps, largest_step_bytes = largest, finishes,
                    "Qwen dual coordinator dense records planned");
                let planned = crate::shared::experts::rtx::dense::plan_records(&args.snapshot, records, &devices, 0);
                let push = CoordinatorPush::prepare_alone(&args.snapshot, None, 2, None)
                    .map_err(crate::shared::experts::rtx::push::PushStartupError::Planning)?;
                let split = crate::shared::memory::load_timing::Split::start();
                let (pushed, ()) = push.receive_with(devices.to_vec(), None, 0, Some(planned), || ());
                let pushed = push_policy.committed(pushed).context("Qwen dual coordinator push delivery")?;
                tracing::info!(pushed = pushed.is_some(), "Qwen dual coordinator dense operands landed");
                split.log("qwen4 dual dense push");
                (embedding, model)
            }
            PushPolicy::Mount => {
                anyhow::ensure!(media.operands.is_empty() && media.steps.is_empty(),
                    "Qwen dual media records exist only under a push namespace");
                crate::shared::token_io::TokenEmbedding::load_with(&self.library, self.embed_source()?,
                    args.token_io.embed_placement, || {
                        let _scope = cuteafd_ffi::memory_ledger::scope("weights");
                        load_model(&loader, &self.cfg, layers, &owners, ranks, mtp, args.mtp_fp8_head)
                    }, |name, bytes| loader.embedding_allocation(name, bytes))?
            }
        };
        let (projections, head) = model.check_single_residency(args.fp8_decode, args.mtp_fp8_head)?;
        let expected = cuteafd_loader_qwen4::families::qwen4::resident::resident_bytes(&self.cfg, layers, mtp,
            cuteafd_loader_qwen4::families::qwen4::resident::Qwen4Representation {
                fp8_projections: args.fp8_decode, fp8_head: args.mtp_fp8_head });
        let expected_projections = if heads {
            // Both halves of every layer, each with the whole indexer projection, and the whole MTP layer.
            use cuteafd_loader_qwen4::families::qwen4::resident::resident_bytes;
            let projections = |cfg: &_, mtp| resident_bytes(cfg, layers, mtp, Default::default()).projections;
            2 * projections(&self.cfg.tp2_half()?, false) + projections(&self.cfg, mtp) - projections(&self.cfg, false)
        } else { expected.projections };
        ensure!(projections == expected_projections && head == expected.head,
            "Qwen dual selectable weight residency disagrees with admission");
        weights::arena::probe(&self.library, &[devices[0].id, devices[1].id], &model, &embedding)?;
        let admitted = admission::ExpertAdmission { placement: placement.clone(),
            candidate: Some(experts.selected(&solved.decisions.onboard_layers[0])?.clone()),
            moe_layers: None, moe_experts: None, exl3_spark: None, spark_sessions: None, draft_budget, host_headroom };
        let mut engram_outcome = crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
        let hybrid = self.load_hybrid_with_engram(args, &devices, &streams.each_ref().map(|stream| stream.raw),
            &[&programs[0], &programs[1]], &admitted, Some(&mut engram_plan), &mut engram_outcome)?;
        let engram_row_bytes = engram_plan.row_bytes as u64;
        let spark_session = super::engram::resolve_live_engram_outcome(
            &mut engram_plan,
            &mut host,
            &self.cfg,
            args.prefill_wave_rows() as u64,
            args.resolved_prefill()?.waves,
            engram_row_bytes,
            decode_rows,
            engram_outcome,
        )?;
        let ple_warm = args.engram_warm && spark_session.is_none();
        let ple = match self.cfg.ple_layers.first().copied().filter(|&layer| layer < layers) {
            Some(layer) => Some(devices[owners.get(layer).copied().unwrap_or(0)].run(|| ple::PleTable::load_with_options(&self.library, &self.checkpoint,
                &self.cfg, layer, args.prefill_wave_rows(), args.resolved_prefill()?.waves as usize,
                decode_rows, None, spark_session, ple_warm))?), None => None,
        };
        let pool = usize::try_from(placement.pool_tokens)?;
        let context = crate::shared::context::pool_context("qwen4", context, pool)?;
        let engine_ranks = [(devices[0], &programs[0], std::rc::Rc::clone(&streams[0])), (devices[1], &programs[1], std::rc::Rc::clone(&streams[1]))];
        let prefill_shape = args.prefill_shape()?;
        let mut engine = engine::Qwen4Engine::new_placed_with_decode_rows_dmabuf(&self.library, self.cfg.clone(), model, ple, &owners,
            &engine_ranks, context, args.prefill_rows, prefill_shape, pool.div_ceil(engine::PAGE_ROWS), args.slots, decode_rows, args.kv_format, embedding, None, args.kv_tier_mode().uses_spark())?;
        if let Some(kv_plan) = spark_kv_plan {
            let peers = super::hybrid::parse_peers(args)?;
            let peer_count = peers.len();
            let spark_kv_units = kv_plan.runtime_capacity_units()?;
            engine.set_spark_kv_tier(
                crate::shared::prefix::SparkKvTierSpec {
                    library: std::sync::Arc::clone(&self.library),
                    peers,
                    per_rank_arena_bytes: usize::try_from(kv_plan.per_rank_arena_bytes)?,
                    gpu_ids: vec![devices[0].id, devices[1].id],
                    shared_ctx: None,
                    timeout: std::time::Duration::from_secs(30),
                },
                format!("2xRTX+{peer_count}xSpark"),
                spark_kv_units,
            );
        }
        engine.use_graphs = args.decode_graphs;
        engine.configure_buckets(args.decode_graph_buckets, live, None)?;
        engine.attention_plan = plan;
        engine.spark_bf16 = self.spark_bf16();
        engine.w8a8_prefill = args.fp8_prefill_w8a8;
        engine.install_hybrid(hybrid, &placement, cuteafd_loader_placement::placement::HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
            row_bytes: self.cfg.hc_width() as u64 * 2, rows: rows as u64, lanes: 1, entry_gpu: 0, head_gpu: 0, terminal: cuteafd_loader_placement::placement::TerminalHome::AttentionOwner })?;
        // The head split's sums leave no Spark-like wait to prefetch in.
        if let Some(budget) = if heads { None } else { args.l2.budget(&self.library, crate::shared::l2_prefetch::OTHER_DEFAULT)? } {
            engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(&self.library, budget, &engine.decode_read_order())?);
        }
        engine.configure_packing(args.prefill_packing)?;
        engine.admitted_host = Some(host);
        engine.admit_host_memory(args)?;
        // Weights and both expert halves are resident: release the load's
        // transient pinned upload high-water before serving.
        crate::shared::memory_report::release_load_staging(&self.library)?;
        let result = body(&engine);
        engine.drain_state()?;
        drop(engine);
        for stream in &streams { stream.drain()?; }
        result
    }
}
