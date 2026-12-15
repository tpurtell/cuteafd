//! The launched Spark world shared by both daemons, and its checkpoint
//! qualification.
//!
//! The only source of rank identity is
//! [`cuteafd_transport::expert::SparkTopology`]: this module never
//! re-derives executor ids or rank maps, so transport, worker shard selection
//! and coordinator assembly cannot drift apart.
use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
use anyhow::{ensure, Result};
use cuteafd_loader_placement::OfficialV41Catalog;
use cuteafd_transport::expert::SparkWorld;

/// The canonical world for the launched physical rank count (coordinator
/// peers / worker `--world`).
pub fn world(ranks: usize) -> Result<SparkWorld> {
    SparkWorld::canonical(ranks)
}

/// Check the checkpoint's reply formats before admitting any world.
pub fn require_supported(catalog: &OfficialV41Catalog) -> Result<()> {
    if catalog.exlr8_codec() == Some(Exlr8Codec::Pmul1xF16K1p5) {
        ensure!(catalog.routed_experts().geometry()? == cuteafd_core::ExpertGeometry::KIMI_K3,
            "PMUL1x-F16 Spark requires Kimi E896/K16/H3584/U24 SiTU geometry");
        require_pmul1x_replies(cuteafd_core::spark_reply::requested())?;
    }
    if let Some(tensors) = catalog.fp8() {
        super::experts::fp8::validate_reply_formats(tensors.format(), cuteafd_core::spark_reply::requested())?;
    }
    Ok(())
}

fn require_pmul1x_replies(formats: cuteafd_core::spark_reply::SparkReplyFormats) -> Result<()> {
    ensure!(!formats.can_compress(), "Kimi PMUL1x-F16 Spark requires compact BF16 replies for prefill and decode");
    Ok(())
}

pub fn require_pmul1x_admission(model: &cuteafd_transport::worker_selection::ModelAdmission,
    formats: cuteafd_core::spark_reply::SparkReplyFormats) -> Result<()> {
    require_pmul1x_replies(formats)?;
    model.validate_pmul1x()
}

/// Every rank count in the checkpoint's Spark package range is served on the
/// canonical wire; the registry, not a per-family list, gates native worlds.
pub fn require_wire(world: SparkWorld, catalog: &OfficialV41Catalog) -> Result<()> {
    require_supported(catalog)?;
    if catalog.exlr8_codec().is_some() {
        ensure!((1..=8).contains(&world.topology().world_size()), "EXLR8 requires 1..=8 ranks");
        return Ok(());
    }
    if catalog.exl3().is_none() && catalog.fp8().is_none() {
        let geometry = catalog.routed_experts().geometry()?;
        let family = geometry.family().unwrap_or("v41");
        let format = if catalog.nvfp4().is_some() { "nvfp4" } else { "mxfp4" };
        ensure!(cuteafd_core::tp_units::spark_package_worlds(family, format)
                .contains(&(world.topology().tp() as usize)),
            "checkpoint has no native Spark width-class recipe for TP{}", world.topology().tp());
    }
    Ok(())
}

/// Each rank's Ling class banks when `tp` Sparks host `layers`; `None` for every
/// other checkpoint. Supports both EXL3 K4 and official FP8 checkpoints and any
/// valid routed-layer suffix (including when RTX onboarding hosts a prefix).
pub fn ling_spark_banks(catalog: &OfficialV41Catalog, tp: usize, layers: &[usize])
    -> Result<Option<Vec<cuteafd_loader_ling3::plan::experts::ling::LingRankBanks>>> {
    use cuteafd_loader_ling3::{
        families::ling3::routed::{LingRoutedFormat, LingRoutedRole},
        plan::experts::ling::ling_rank_banks_meta,
    };
    let (cfg, format) = if let Some(cfg) = catalog.exl3().and_then(|manifest| manifest.ling3()) {
        (cfg, LingRoutedFormat::Exl3K45Mul1)
    } else if let Some(cfg) = catalog.fp8().and_then(|tensors| tensors.ling3()) {
        (cfg, LingRoutedFormat::Fp8)
    } else {
        return Ok(None);
    };
    Ok(Some(ling_rank_banks_meta(cfg, LingRoutedRole::Spark, format, tp, layers)?))
}

pub fn require_world(world: SparkWorld, catalog: &OfficialV41Catalog, layers: &[usize]) -> Result<()> {
    require_wire(world, catalog)?;
    if catalog.exlr8_codec().is_some() {
        let shape = catalog.routed_experts();
        ensure!(!layers.is_empty() && layers.windows(2).all(|pair| pair[0] < pair[1])
            && layers.iter().all(|&layer| layer >= shape.first_layer && layer < shape.layers),
            "EXLR8 hosted layers must be nonempty, sorted, unique routed target layers");
        return Ok(());
    }
    let tp = world.topology().tp() as usize;
    if ling_spark_banks(catalog, tp, layers)?.is_some() { return Ok(()); }
    let headers = cuteafd_loader::plan::files::open_role(catalog.snapshot(),
        cuteafd_loader_plan::plan::files::ReadRole::Spark { rank: 0, world: tp })?;
    cuteafd_loader::plan::experts::checkpoint_spark_recipe(&headers, tp, layers)?;
    Ok(())
}

/// Roles published by the native Spark TP shard families, for callers that
/// need the expected role without loading the library: each rank holds one
/// disjoint intermediate slice of every expert. Multi-rank layouts reduce
/// through the native generic N-plane entry point; admission uses
/// `V41CompactReducer::require_rank_count` on the loaded library before any
/// allocation or readiness publication, so a missing artifact fails startup
/// rather than the first request.
pub const SPARK_TP2_ROLE: u32 = 5;
pub const SPARK_TP3_ROLE: u32 = 6;
pub const SPARK_TP6_ROLE: u32 = 7;

#[cfg(any(test, feature = "test-support"))]
#[allow(dead_code)]
pub mod tests {
    use super::*;

    pub fn require_world(world: SparkWorld, catalog: &OfficialV41Catalog) -> Result<()> {
        let shape = catalog.routed_experts();
        super::require_world(world, catalog, &(shape.first_layer..shape.layers).collect::<Vec<_>>())
    }

    #[cfg(test)]
    #[test]
    fn pmul1x_spark_refuses_cross_role_inputs_replies_and_decode_extents() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkExecutions, SparkIngress, SparkReplyFormat};
        use cuteafd_core::spark_reply::SparkReplyFormats;
        for compressed in [SparkReplyFormat::Fp8, SparkReplyFormat::Nvfp4] {
            for (prefill, decode) in [(Some(compressed), None), (None, Some(compressed))] {
                assert!(require_pmul1x_replies(SparkReplyFormats { prefill, decode }).is_err());
            }
        }
        let endpoint = SparkEndpoint { ring_depth: None, capacity: 4096,
            ingress: SparkIngress::Fp8K32, partial_reply_bytes: None };
        let model = cuteafd_transport::worker_selection::ModelAdmission::new(vec![endpoint],
            cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 2, slot_bytes: 1 << 20, alignment: 4096 },
            SparkExecutions::admit(&[64], 4096, 4096, 1, &[64, 4096])?)?;
        require_pmul1x_admission(&model, SparkReplyFormats::default())?;
        for ingress in [SparkIngress::Native, SparkIngress::Bf16, SparkIngress::Bf16Decode { rows: 64 }] {
            let mut invalid = model.clone();
            invalid.endpoints[0].ingress = ingress;
            assert!(require_pmul1x_admission(&invalid, SparkReplyFormats::default()).is_err());
        }
        let mut invalid = model.clone();
        invalid.endpoints[0].partial_reply_bytes = Some(4 * 3584 * 4096);
        assert!(require_pmul1x_admission(&invalid, SparkReplyFormats::default()).is_err());
        for (rows, compiled) in [(64, 80), (65, 80), (128, 128)] {
            let mut invalid = model.clone();
            invalid.executions = SparkExecutions::admit(&[rows], 4096, 4096, 1, &[compiled, 4096])?;
            assert!(require_pmul1x_admission(&invalid, SparkReplyFormats::default()).is_err());
        }
        Ok(())
    }

    /// Execute `items` across up to `workers` scoped threads, stopping further claims
    /// immediately on either an `Err` or an assertion panic while preserving the original
    /// panic payload.
    pub fn run_fail_fast_parallel<T: Sync, F>(items: &[T], workers: usize, f: F) -> Result<()>
    where
        F: Fn(&T, &std::sync::atomic::AtomicBool) -> Result<()> + Sync,
    {
        struct StopOnUnwind<'a>(
            &'a std::sync::atomic::AtomicBool,
            &'a std::sync::Mutex<(usize, bool)>,
        );
        impl Drop for StopOnUnwind<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.store(true, std::sync::atomic::Ordering::Release);
                    self.1.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
                }
            }
        }

        let workers = workers.max(1).min(items.len().max(1));
        let queue_state = std::sync::Mutex::new((0usize, false));
        let stop = std::sync::atomic::AtomicBool::new(false);
        let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let queue_state = &queue_state;
                    let stop = &stop;
                    let first_err = &first_err;
                    let f = &f;
                    scope.spawn(move || {
                        let _stop_on_unwind = StopOnUnwind(stop, queue_state);
                        loop {
                            let idx = {
                                let mut guard =
                                    queue_state.lock().unwrap_or_else(|e| e.into_inner());
                                if guard.1
                                    || stop.load(std::sync::atomic::Ordering::Acquire)
                                    || guard.0 >= items.len()
                                {
                                    break;
                                }
                                let idx = guard.0;
                                guard.0 += 1;
                                idx
                            };
                            if stop.load(std::sync::atomic::Ordering::Acquire) {
                                break;
                            }
                            if let Err(err) = f(&items[idx], stop) {
                                let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                                drop(slot);
                                stop.store(true, std::sync::atomic::Ordering::Release);
                                queue_state.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
                                break;
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                if let Err(payload) = h.join() {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
            }
        });
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn fail_fast_parallel_stops_surviving_workers_on_panic_and_preserves_payload() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Barrier,
        };
        use std::time::{Duration, Instant};

        // Assertion panic path: surviving worker observes stop and does not claim items 2..10,
        // and the exact original panic payload is preserved and rethrown.
        let items: Vec<usize> = (0..10).collect();
        let barrier = Barrier::new(2);
        let claimed = AtomicUsize::new(0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = run_fail_fast_parallel(&items, 2, |&item, stop| {
                claimed.fetch_add(1, Ordering::SeqCst);
                if item < 2 {
                    barrier.wait();
                }
                if item == 0 {
                    panic!("expected assertion payload #1493");
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                assert!(stop.load(Ordering::Acquire), "surviving worker did not observe stop on unwind");
                Ok(())
            });
        }));
        let payload = panicked.expect_err("panic payload must be rethrown");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .expect("string panic payload");
        assert_eq!(message, "expected assertion payload #1493");
        assert_eq!(claimed.load(Ordering::SeqCst), 2, "surviving worker claimed further cases after panic");

        // Error path: surviving worker also stops claiming further cases and first error is returned.
        let barrier = Barrier::new(2);
        let claimed = AtomicUsize::new(0);
        let err = run_fail_fast_parallel(&items, 2, |&item, stop| {
            claimed.fetch_add(1, Ordering::SeqCst);
            if item < 2 {
                barrier.wait();
            }
            if item == 0 {
                anyhow::bail!("expected error #1493");
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert!(stop.load(Ordering::Acquire), "surviving worker did not observe stop on error");
            Ok(())
        })
        .expect_err("first worker error must be returned");
        assert!(err.to_string().contains("expected error #1493"), "{err:#}");
        assert_eq!(claimed.load(Ordering::SeqCst), 2, "surviving worker claimed further cases after error");
    }


    pub fn write_inkling_release_text_snapshot(snapshot: &std::path::Path, format: &str,
        source: &std::path::Path) -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_inkling2::families::inkling2::Inkling2Config;
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_snapshot};
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(source.join(
            "rust/crates/cuteafd-loader/src/families/inkling2/fixtures/config.json"))?)?;
        config.as_object_mut().unwrap().remove("vision_config");
        config.as_object_mut().unwrap().remove("mtp_config");
        // Keep a subset of the real layer pattern with enough routed bytes
        // to exercise the eight-rank size policy in every expert format.
        let layers = if format == "mxfp8" { 12 } else { 24 };
        let text = &mut config["text_config"];
        text["num_hidden_layers"] = layers.into();
        text["local_layer_ids"].as_array_mut().unwrap()
            .retain(|id| id.as_u64().unwrap() < layers);
        if format == "exl3" { config["quantization_config"] = testing::exl3_compact(4); }
        let cfg = Inkling2Config::from_hf(&config)?;
        let mut tensors = vec![t("model.llm.embed.weight", "BF16", &[cfg.vocab_size, cfg.hidden]),
            t("model.llm.unembed.weight", "BF16", &[cfg.vocab_size, cfg.hidden]),
            t("model.llm.embed_norm.weight", "BF16", &[cfg.hidden]), t("model.llm.norm.weight", "BF16", &[cfg.hidden]),
            t("model.llm.attn_res.output_query", "F32", &[cfg.hidden])];
        for layer in 0..cfg.layers {
            let p = format!("model.llm.layers.{layer}");
            for (name, n) in [("wq_du", 6144), ("wr_du", 768), ("wk_dv", 1024), ("wv_dv", 1024),
                ("gate_attn", 6144), ("attn_sink_proj", 48)] {
                tensors.push(t(format!("{p}.attn.{name}.weight"), "BF16", &[n, 4608]));
            }
            tensors.push(t(format!("{p}.attn.wo_ud.weight"), "BF16", &[4608, 6144]));
            tensors.push(t(format!("{p}.attn.q_l2_clip.scale"), "BF16", &[48, 128]));
            tensors.push(t(format!("{p}.attn.rel_l2_clip.scale"), "BF16", &[48, 16]));
            tensors.push(t(format!("{p}.attn.rel_logits_proj.proj"), "BF16", &[16, 1024]));
            for branch in ["k", "v"] {
                if cfg.local[layer] { tensors.push(t(format!("{p}.attn.{branch}_sconv.weight"), "BF16", &[1024, 1, 4])); }
                else {
                    tensors.push(t(format!("{p}.attn.{branch}_sconv.static_w"), "BF16", &[4, 1024]));
                    tensors.push(t(format!("{p}.attn.{branch}_sconv.weight_proj"), "BF16", &[32, 4608]));
                }
            }
            for name in ["attn_sconv", "mlp_sconv"] { tensors.push(t(format!("{p}.{name}.weight"), "BF16", &[4608, 1, 4])); }
            for name in if cfg.local[layer] { vec!["attn_norm", "mlp_norm"] }
                else { vec!["q_input_norm", "k_input_norm", "v_input_norm", "mlp_norm"] } {
                tensors.push(t(format!("{p}.{name}.weight"), "BF16", &[4608]));
            }
            tensors.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[384, 4608]));
            tensors.push(t(format!("{p}.mlp.gate.bias"), "F32", &[384]));
            tensors.push(t(format!("model.llm.attn_res.mlp_queries.{layer}"), "F32", &[4608]));
            if layer > 0 { tensors.push(t(format!("model.llm.attn_res.attn_queries.{}", layer-1), "F32",
                if cfg.local[layer] { &[4608] } else { &[3, 4608] })); }
            if format == "exl3" {
                for expert in 0..384 {
                    for (name, n, k) in [("gate_proj", 2304, 4608), ("up_proj", 2304, 4608), ("down_proj", 4608, 2304)] {
                        tensors.extend(testing::exl3(&format!("{p}.mlp.experts.{expert}.{name}"), n, k, 4));
                    }
                }
            } else {
                let nvfp4 = format == "nvfp4" && layer + 8 < cfg.layers;
                for (name, n, k) in [("w13", 4608, 4608), ("w2", 4608, 2304)] {
                    tensors.push(t(format!("{p}.mlp.experts.{name}_weight"), if nvfp4 { "U8" } else { "F8_E4M3" },
                        &[384, n, k / if nvfp4 { 2 } else { 1 }]));
                    tensors.push(t(format!("{p}.mlp.experts.{name}_weight_scale"), if nvfp4 { "F8_E4M3" } else { "U8" },
                        &[384, n, k / if nvfp4 { 16 } else { 32 }]));
                    if nvfp4 {
                        tensors.push(t(format!("{p}.mlp.experts.{name}_weight_amax"), "F32", &[384]));
                        tensors.push(t(format!("{p}.mlp.experts.{name}_weight_outer_scale_denominator"), "F32", &[1]));
                    }
                }
            }
        }
        write_snapshot(snapshot, &config, &tensors, None);
        Ok(())
    }

    pub fn write_minimax_release_text_snapshot(snapshot: &std::path::Path, source: &std::path::Path) -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_snapshot};
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(source.join(
            "rust/crates/cuteafd-loader/src/families/minimax_m3/fixtures/config.json"))?)?;
        config.as_object_mut().unwrap().remove("vision_config");
        let mut tensors = vec![
            t("language_model.model.embed_tokens.weight", "BF16", &[200064, 6144]),
            t("language_model.lm_head.weight", "BF16", &[200064, 6144]),
            t("language_model.model.norm.weight", "BF16", &[6144]),
        ];
        // Independent release-header recipe: full text depth and all 128 native experts.
        for layer in 0..60 {
            let p = format!("language_model.model.layers.{layer}.");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                tensors.push(t(format!("{p}{norm}.weight"), "BF16", &[6144]));
            }
            for (name, n, k) in [("q_proj", 8192, 6144), ("k_proj", 512, 6144),
                ("v_proj", 512, 6144), ("o_proj", 6144, 8192),
                ("index_q_proj", 512, 6144), ("index_k_proj", 128, 6144)] {
                let stem = format!("{p}self_attn.{name}");
                tensors.push(t(format!("{stem}.weight"), "F8_E4M3", &[n, k]));
                tensors.push(t(format!("{stem}.weight_scale_inv"), "U8", &[n, k / 32]));
            }
            for norm in ["q_norm", "k_norm", "index_q_norm", "index_k_norm"] {
                tensors.push(t(format!("{p}self_attn.{norm}.weight"), "BF16", &[128]));
            }
            let (stem, intermediate) = if layer < 3 { ("mlp", 12288) }
                else { ("block_sparse_moe.shared_experts", 3072) };
            for (proj, n, k) in [("gate", intermediate, 6144), ("up", intermediate, 6144),
                ("down", 6144, intermediate)] {
                let stem = format!("{p}{stem}.{proj}_proj");
                tensors.push(t(format!("{stem}.weight"), "F8_E4M3", &[n, k]));
                tensors.push(t(format!("{stem}.weight_scale_inv"), "U8", &[n, k / 32]));
            }
            if layer < 3 { continue; }
            tensors.push(t(format!("{p}block_sparse_moe.gate.weight"), "F32", &[128, 6144]));
            tensors.push(t(format!("{p}block_sparse_moe.e_score_correction_bias"), "F32", &[128]));
            for expert in 0..128 {
                for (proj, n, k) in [("w1", 3072, 6144), ("w3", 3072, 6144), ("w2", 6144, 3072)] {
                    let stem = format!("{p}block_sparse_moe.experts.{expert}.{proj}");
                    tensors.push(t(format!("{stem}.weight_packed"), "U8", &[n, k / 2]));
                    tensors.push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[n, k / 16]));
                    for scale in ["weight_global_scale", "input_global_scale"] {
                        tensors.push(t(format!("{stem}.{scale}"), "F32", &[]));
                    }
                }
            }
        }
        write_snapshot(snapshot, &config, &tensors, None);
        Ok(())
    }

    // Header-only topology fixture (no inference or fabricated reference
    // numerics). Keep the complete published geometry and real family tensor
    // contract. The separate installed MC fit tests qualify compact views.
    // Published target-only routed bytes from the pinned checkpoint's headers.
    // 42 * 512 * 3 K4 MUL1 projections, 2,105,348 bytes each.
    pub const ERNIE_ROUTED_BYTES: u64 = 135_820_210_176;

    pub fn check_ernie_native_layout(report: &cuteafd_loader_plan::plan::PlanReport, budgets: &[u64]) -> Result<()> {
        use cuteafd_core::memory_layout::{Category, DeviceKind};
        use cuteafd_loader_plan::plan::Component;
        let routed: u64 = report.components.iter().filter(|c| c.component == Component::RoutedExpert)
            .map(|c| c.bytes).sum();
        ensure!(routed == ERNIE_ROUTED_BYTES, "ERNIE published target header bytes: {routed}");
        let experts = report.experts.as_ref().ok_or_else(|| anyhow::anyhow!("ERNIE missing native recipe"))?;
        ensure!(experts.package == "ernie55f:exl3-k45-mul1" && experts.spark_worlds.contains(&8)
            && experts.spark_worlds.contains(&budgets.len()), "ERNIE native recipe/world: {experts:?}");
        let layout = report.memory_layout.as_ref().ok_or_else(|| anyhow::anyhow!("ERNIE missing native layout"))?;
        ensure!(layout.pool_tokens > 0 && layout.devices.iter().all(|d| d.used_bytes() <= d.capacity_bytes),
            "ERNIE native layout pool/device capacity: {:?}", report.hints);
        let spark: Vec<_> = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
        ensure!(spark.iter().map(|d| d.index).collect::<Vec<_>>() == (0..budgets.len() as u32).collect::<Vec<_>>(),
            "ERNIE native layout rank identities");
        for d in spark {
            ensure!(d.worker_budget_bytes == budgets[d.index as usize], "ERNIE rank {} budget", d.index);
            ensure!(d.items.iter().any(|item| item.category == Category::Experts &&
                item.format == "exl3-k45-mul1" && item.bytes > 0), "ERNIE rank {} missing native expert owner", d.index);
        }
        Ok(())
    }

    pub fn check_ernie_serving_report(report: &cuteafd_loader_plan::plan::PlanReport, budgets: &[u64]) -> Result<()> {
        use cuteafd_loader_plan::plan::RuntimeStatus;
        check_ernie_native_layout(report, budgets)?;
        ensure!(report.spark_range_refusal.is_none(), "ERNIE unexpected N{} range refusal", budgets.len());
        ensure!(report.runtime == Some(RuntimeStatus::Serving) && report.fits && report.placement_supported
            && report.executable() && report.wip_launchable(), "ERNIE topology guard");
        ensure!(report.hints.is_empty(), "ERNIE unexpected planner hint: {:?}", report.hints);
        Ok(())
    }

    /// Fault controls on the two genuine planner results. With all packaged
    /// worlds enabled, refusing a packaged world is itself the regression.
    pub fn check_ernie_topology_negative_controls(n8: &cuteafd_loader_plan::plan::PlanReport,
        n7: &cuteafd_loader_plan::plan::PlanReport, budgets: &[u64]) {
        use cuteafd_core::memory_layout::{Category, DeviceKind};
        use cuteafd_loader_plan::{plan::Hint, plan::RuntimeStatus, plan::spark_range::BindingCap, plan::spark_range::RangeRefusal};
        let size = |requested, maximum| RangeRefusal::Unsupported { requested, minimum: 0, maximum, binding: vec![BindingCap::Size] };
        let reject = |name: &str, report: &cuteafd_loader_plan::plan::PlanReport, ranks: &[u64], expected: &str| {
            let error = check_ernie_serving_report(report, ranks).expect_err(name).to_string();
            assert!(error.starts_with(expected), "ERNIE control {name}: expected {expected}, got {error}");
        };
        for max in [6, 7, 8] {
            let mut bad = n8.clone();
            bad.spark_range_refusal = Some(size(8, max));
            reject("unexpected Size refusal", &bad, budgets, "ERNIE unexpected N8 range refusal");
        }
        let mut bad = n8.clone();
        bad.spark_range_refusal = Some(RangeRefusal::Geometry("wrong kind".into()));
        reject("wrong refusal type", &bad, budgets, "ERNIE unexpected N8 range refusal");
        let mut bad = n8.clone();
        bad.experts.as_mut().unwrap().spark_worlds.retain(|n| *n != 8);
        reject("recipe limited to N7", &bad, budgets, "ERNIE native recipe/world");
        let mut bad = n8.clone();
        bad.experts.as_mut().unwrap().package = "ernie55f:exl3-k4-mul1".into();
        reject("wrong native recipe", &bad, budgets, "ERNIE native recipe/world");
        let mut bad = n8.clone();
        bad.memory_layout.as_mut().unwrap().devices.iter_mut().find(|d| d.kind == DeviceKind::Spark && d.index == 7)
            .unwrap().items.retain(|item| item.category != Category::Experts);
        reject("missing N8 expert owner", &bad, budgets, "ERNIE rank 7 missing native expert owner");
        let mut bad = n7.clone();
        bad.spark_range_refusal = Some(size(7, 6));
        reject("N7 refused", &bad, &budgets[..7], "ERNIE unexpected N7 range refusal");
        let mut bad = n8.clone();
        bad.hints.push(Hint { what: "unexpected geometry refusal".into(), how: "test control".into() });
        reject("extra hint", &bad, budgets, "ERNIE unexpected planner hint");
        let mut bad = n8.clone();
        bad.fits = false;
        bad.placement_supported = false;
        reject("topology guard regressed", &bad, budgets, "ERNIE topology guard");
        let mut bad = n8.clone();
        bad.runtime = Some(RuntimeStatus::Planned);
        reject("runtime status regressed", &bad, budgets, "ERNIE topology guard");
    }

    pub fn write_ernie55_exl3_snapshot(snapshot: &std::path::Path, source: &std::path::Path) -> Result<()> {
        use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::weights, families::ernie55_flash::weights::Storage};
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_snapshot};
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(source.join(
            "rust/crates/cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        let cfg = Ernie55FlashConfig::from_hf(&config)?;
        let contract = weights::contract(&cfg);
        let mut tensors: Vec<_> = contract.into_iter().map(|(name, entry)|
            t(name, match entry.storage { Storage::Bf16 => "BF16", Storage::F32 => "F32" }, &entry.shape)).collect();
        for base in cfg.routed_layers().into_iter().map(|layer| format!("model.layers.{layer}"))
            .chain((0..cfg.dspark_stages()).map(|stage| format!("model.mtp.{stage}"))) {
            for expert in 0..cfg.experts {
                for (projection, n, k) in [("w1", cfg.moe_intermediate, cfg.latent),
                    ("w3", cfg.moe_intermediate, cfg.latent), ("w2", cfg.latent, cfg.moe_intermediate)] {
                    let stem = format!("{base}.block_sparse_moe.experts.{expert}.{projection}");
                    tensors.push(t(format!("{stem}.trellis"), "I16", &[k/16,n/16,64]));
                    tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
                    tensors.push(t(format!("{stem}.svh"), "F16", &[n]));
                    tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
                }
            }
        }
        write_snapshot(snapshot, &config, &tensors, None);
        Ok(())
    }

    pub fn write_hy4_exl3_snapshot(snapshot: &std::path::Path) -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_snapshot, plan::testing::Tensor};
        let indexer_types: Vec<&str> = (0..78)
            .map(|i| if i == 0 || (i >= 1 && (i - 1) % 4 == 0) { "full" } else { "shared" })
            .collect();
        let layer_types: Vec<&str> = vec!["deepseek_sparse_attention"; 78];
        let mlp_layer_types: Vec<&str> = (0..78).map(|i| if i == 0 { "dense" } else { "sparse" }).collect();
        let mut text_config: serde_json::Value = serde_json::from_str(r#"{
            "model_type": "hy_v4", "vocab_size": 120832, "hidden_size": 6144, "num_hidden_layers": 78,
            "intermediate_size": 18432, "first_k_dense_replace": 1, "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-5, "hidden_act": "silu", "attention_bias": false,
            "enable_ihc": true, "gated_mla": true, "gating_type": "elementwise",
            "enable_lm_head_fp32": true, "learnable_sink": true, "tie_word_embeddings": false,
            "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
            "num_attention_heads": 64, "q_lora_rank": 2048, "kv_lora_rank": 512,
            "qk_head_dim": 256, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
            "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "norm_topk_prob": true,
            "routed_scaling_factor": 2.827, "swiglu_limit": 10.0,
            "rope_parameters": { "mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_theta": 10000000, "rope_type": "default" }
        }"#)?;
        text_config["indexer_types"] = serde_json::json!(indexer_types);
        text_config["layer_types"] = serde_json::json!(layer_types);
        text_config["mlp_layer_types"] = serde_json::json!(mlp_layer_types);
        let config = serde_json::json!({
            "architectures": ["HYV4VLForConditionalGeneration"],
            "model_type": "hy_v4_vl",
            "vocab_size": 120832,
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "tie_word_embeddings": false,
            "image_token_id": 120120,
            "video_token_id": 120124,
            "eos_token_id": [120025],
            "quantization_config": {
                "quant_method": "exl3", "format": "exl3", "checkpoint_format": "exl3",
                "bits": 4.0, "codebook": "mul1", "mul1_multiplier": 2212286765u64, "expert_bits": 4.0
            },
            "text_config": text_config
        });
        let (h, v, hc) = (6144usize, 120832usize, 4usize);
        let mut tensors: Vec<Tensor> = vec![
            t("model.embed_tokens.weight", "BF16", &[v, h]),
            t("model.norm.weight", "BF16", &[h]),
            t("model.hc_head.hc_head_fn", "F32", &[hc, hc * h]),
            t("model.hc_head.hc_head_base", "F32", &[hc]),
            t("model.hc_head.hc_head_scale", "F32", &[1]),
            t("lm_head.weight", "BF16", &[v, h]),
        ];
        for layer in 0..78usize {
            let base = format!("model.layers.{layer}");
            tensors.push(t(format!("{base}.input_layernorm.weight"), "BF16", &[h]));
            tensors.push(t(format!("{base}.post_attention_layernorm.weight"), "BF16", &[h]));
            for tag in ["hc_attn_layer", "hc_mlp_layer"] {
                let p = format!("{base}.{tag}.hc_pre");
                tensors.push(t(format!("{p}.hc_fn"), "F32", &[2 * hc, hc * h]));
                tensors.push(t(format!("{p}.hc_base"), "F32", &[2 * hc]));
                tensors.push(t(format!("{p}.hc_scale"), "F32", &[2]));
            }
            let a = format!("{base}.self_attn");
            tensors.push(t(format!("{a}.q_a_proj.weight"), "BF16", &[2048, h]));
            tensors.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[2048]));
            tensors.push(t(format!("{a}.q_b_proj.weight"), "BF16", &[64 * 256, 2048]));
            tensors.push(t(format!("{a}.kv_a_proj_with_mqa.weight"), "BF16", &[576, h]));
            tensors.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[512]));
            tensors.push(t(format!("{a}.kv_b_proj.weight"), "BF16", &[64 * 448, 512]));
            tensors.push(t(format!("{a}.linear_gate.weight"), "BF16", &[64 * 256, h]));
            tensors.push(t(format!("{a}.o_proj.weight"), "BF16", &[h, 64 * 256]));
            tensors.push(t(format!("{a}.learnable_sink_param"), "F32", &[64]));
            if layer == 0 || (layer >= 1 && (layer - 1) % 4 == 0) {
                let ip = format!("{a}.indexer");
                tensors.push(t(format!("{ip}.wq_b.weight"), "BF16", &[32 * 128, 2048]));
                tensors.push(t(format!("{ip}.wk.weight"), "BF16", &[128, h]));
                tensors.push(t(format!("{ip}.k_norm.weight"), "BF16", &[128]));
                tensors.push(t(format!("{ip}.k_norm.bias"), "BF16", &[128]));
                tensors.push(t(format!("{ip}.weights_proj.weight"), "BF16", &[32, h]));
            }
            if layer == 0 {
                tensors.push(t(format!("{base}.mlp.gate_proj.weight"), "BF16", &[18432, h]));
                tensors.push(t(format!("{base}.mlp.up_proj.weight"), "BF16", &[18432, h]));
                tensors.push(t(format!("{base}.mlp.down_proj.weight"), "BF16", &[h, 18432]));
            } else {
                tensors.push(t(format!("{base}.mlp.gate.weight"), "BF16", &[256, h]));
                tensors.push(t(format!("{base}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
                tensors.push(t(format!("{base}.mlp.shared_experts.gate_proj.weight"), "BF16", &[2048, h]));
                tensors.push(t(format!("{base}.mlp.shared_experts.up_proj.weight"), "BF16", &[2048, h]));
                tensors.push(t(format!("{base}.mlp.shared_experts.down_proj.weight"), "BF16", &[h, 2048]));
                for expert in 0..256usize {
                    for (proj, n, k) in [("gate_proj", 2048usize, h), ("up_proj", 2048, h), ("down_proj", h, 2048)] {
                        let stem = format!("{base}.mlp.experts.{expert}.{proj}");
                        tensors.push(t(format!("{stem}.trellis"), "I16", &[k / 16, n / 16, 64]));
                        tensors.push(t(format!("{stem}.suh"), "F16", &[k]));
                        tensors.push(t(format!("{stem}.svh"), "F16", &[n]));
                        tensors.push(t(format!("{stem}.mul1"), "I32", &[]));
                    }
                }
            }
        }
        write_snapshot(snapshot, &config, &tensors, None);
        Ok(())
    }

    // Small family fixtures intentionally understate routed bytes. Complete all
    // experts and extend real layer templates so the N8 size policy applies.
    pub fn expand_eight_rank_fixture(snapshot: &std::path::Path) -> Result<()> {
        use cuteafd_loader::plan::testing;
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let inference_path = snapshot.join("inference/config.json");
        let native = inference_path.is_file();
        let text = if config.get("text_config").is_some() { &mut config["text_config"] } else { &mut config };
        let old_layers = if native { 4 } else { text["num_hidden_layers"].as_u64().unwrap() as usize };
        let layers = 48;
        let experts = if native {
            let mut args: serde_json::Value = serde_json::from_slice(&std::fs::read(&inference_path)?)?;
            args["n_layers"] = layers.into();
            let ratios = args["compress_ratios"].as_array().unwrap().clone();
            args["compress_ratios"] = (0..layers).map(|i| ratios[i.min(old_layers - 1)].clone()).collect();
            let experts = args["n_routed_experts"].as_u64().unwrap() as usize;
            std::fs::write(&inference_path, serde_json::to_vec(&args)?)?;
            experts
        } else {
            text["num_hidden_layers"] = layers.into();
            for key in ["layer_types", "mlp_layer_types", "hybrid_layer_pattern", "moe_layer_freq", "indexer_types"] {
                if let Some(original) = text.get(key).and_then(|v| v.as_array()).cloned() {
                    text[key] = (0..layers).map(|i| original[i.min(old_layers - 1)].clone()).collect();
                }
            }
            text["n_routed_experts"].as_u64().unwrap() as usize
        };
        let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("model.safetensors.index.json"))?)?;
        let shard = index["weight_map"].as_object().unwrap().values().next().unwrap().as_str().unwrap().to_owned();
        use std::io::Read;
        let mut file = std::fs::File::open(snapshot.join(&shard))?;
        let mut length = [0u8; 8]; file.read_exact(&mut length)?;
        let mut bytes = vec![0; u64::from_le_bytes(length) as usize]; file.read_exact(&mut bytes)?;
        let header: serde_json::Value = serde_json::from_slice(&bytes)?;
        let mut globals = Vec::new();
        let mut templates = std::collections::BTreeMap::<usize, Vec<testing::Tensor>>::new();
        for (name, tensor) in header.as_object().unwrap() {
            if name == "__metadata__" { continue; }
            let dtype = match tensor["dtype"].as_str().unwrap() {
                "BF16" => "BF16", "F16" => "F16", "F32" => "F32", "I32" => "I32", "F8_E4M3" => "F8_E4M3",
                "F8_E8M0" => "F8_E8M0", "I8" => "I8", "U8" => "U8", "I16" => "I16", "I64" => "I64",
                other => anyhow::bail!("unhandled fixture dtype {other}"),
            };
            let shape = tensor["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect::<Vec<_>>();
            let item = testing::t(name, dtype, &shape);
            if let Some((_, tail)) = name.split_once("layers.") {
                let layer = tail.split('.').next().unwrap().parse::<usize>()?;
                templates.entry(layer).or_default().push(item);
            } else { globals.push(item); }
        }
        let mut map = serde_json::Map::new();
        for layer in 0..layers {
            let template = layer.min(old_layers - 1);
            let mut tensors = if layer == 0 { globals.clone() } else { Vec::new() };
            let complete_experts = templates[&template].iter().any(|(name, ..)| name.contains(".experts.1."));
            for (name, dtype, shape) in &templates[&template] {
                let name = name.replacen(&format!("layers.{template}."), &format!("layers.{layer}."), 1);
                if name.contains(".experts.0.") && !complete_experts {
                    for expert in 0..experts { tensors.push(testing::t(name.replace(".experts.0.", &format!(".experts.{expert}.")), dtype, shape)); }
                } else { tensors.push(testing::t(name, dtype, shape)); }
            }
            let filename = format!("eight-rank-{layer:03}.safetensors");
            testing::write_safetensors(&snapshot.join(&filename), &tensors);
            for (name, ..) in tensors { map.insert(name, filename.clone().into()); }
        }
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&config)?)?;
        index["weight_map"] = map.into();
        std::fs::write(snapshot.join("model.safetensors.index.json"), serde_json::to_vec(&index)?)?;
        std::fs::remove_file(snapshot.join(shard))?;
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn native_worlds_share_serve_transport_and_launch_qualification() -> Result<()> {
        use cuteafd_loader::plan::testing;
        launch_check()?;
        {
            let root = tempfile::tempdir()?;
            testing::write_v41_snapshot(root.path());
            let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
            let supported = cuteafd_core::tp_units::spark_package_worlds("v41", "mxfp4");
            for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
                let canonical = require_world(SparkWorld::canonical(ranks)?, &catalog);
                assert_eq!(canonical.is_ok(), supported.contains(&ranks), "v41 TP{ranks}: {canonical:?}");
            }
        }
        // V4.1 serves every rank count its MXFP4 package range names on the
        // canonical wire, the frozen NVFP4 range only its admitted worlds.
        assert_eq!(cuteafd_core::tp_units::spark_package_worlds("v41", "mxfp4"), [2, 3, 4, 5, 6, 7, 8]);
        let root = tempfile::tempdir()?;
        testing::write_v41_nvfp4_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            let served = require_world(SparkWorld::canonical(ranks)?, &catalog);
            assert_eq!(served.is_ok(), matches!(ranks, 2 | 3 | 4 | 6), "NVFP4 TP{ranks}: {served:?}");
        }
        Ok(())
    }

    /// The launcher carries no Spark topology keys: every count passes its
    /// shell validation and checkpoint recipes are checked by serve.
    fn launch_check() -> Result<()> {
        let source = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon").join("../../..");
        let output = cuteafd_loader_placement::plan::testing::process::test_process("bash")
            .args(["-c", "source \"$1/scripts/lib/release-common.sh\"; for SPARK_COUNT in {1..8}; do release_validate_spark_count || exit; done", "launch-test"])
            .arg(source).output()?;
        assert!(output.status.success(), "launcher count qualification: {}", String::from_utf8_lossy(&output.stderr));
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn generic_worlds_share_serve_and_launch_qualification() -> Result<()> {
        use cuteafd_loader::plan::testing;
        // Generic FP8 and EXL3 representative checkpoints; the recipe is
        // checked against every world supported by the transport.
        for family in ["glmf", "qwen4"] {
            let root = tempfile::tempdir()?;
            let (format, intermediate) = match family {
                "glmf" => { let cfg = testing::glm5_flash_config(3); testing::write_snapshot(root.path(), &cfg, &testing::glm5_flash_tensors(&cfg), None); ("fp8", 2048) }
                "qwen4" => { let (tensors, _) = testing::qwen4_exl3(3, 4); testing::write_snapshot(root.path(), &testing::qwen4_config(3), &tensors, None); ("exl3-k4", 640) }
                _ => unreachable!(),
            };
            let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
            for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
                let expected = cuteafd_loader_placement::plan::experts_core::spark_recipe(&format!("{family}:{format}"), intermediate, ranks).is_ok();
                let served = require_world(SparkWorld::canonical(ranks)?, &catalog);
                assert_eq!(served.is_ok(), expected, "{family} TP{ranks}: {served:?}");
            }
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn checkpoint_recipe_refuses_unqualified_generic_world() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        let root = tempfile::tempdir()?;
        let (tensors, _) = qwen4_exl3(3, 4);
        write_snapshot(root.path(), &qwen4_config(3), &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        require_world(SparkWorld::canonical(1)?, &catalog)?;
        require_world(SparkWorld::canonical(3)?, &catalog)?;
        let error = require_world(SparkWorld::canonical(5)?, &catalog).unwrap_err();
        assert!(error.downcast_ref::<cuteafd_loader_placement::plan::experts_core::SparkRecipeRefusal>().is_some(),
            "{error:#}");
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn world_binds_count_and_device_exchange_is_tp4_and_tp6() {
        launch_check().expect("shell launcher accepts exactly the supported Spark world range");
        for count in 1..=cuteafd_core::MAX_SPARK_WORLD {
            let resolved = world(count).unwrap();
            assert_eq!(resolved.topology().world_size(), count);
            assert_eq!(resolved.supports_device_exchange(), matches!(count, 4 | 6));
        }
        for count in [0, cuteafd_core::MAX_SPARK_WORLD + 1] { assert!(world(count).is_err()); }
        assert_eq!(world(6).unwrap().topology().executor_ids(), [27, 28, 29, 30, 31, 32]);
    }

    #[cfg(test)]
    #[test]
    fn ling_fp8_spark_banks_admit_full_and_partial_suffix_across_worlds() -> Result<()> {
        use cuteafd_loader_ling3::families::ling3::{
            routed::{LingRoutedClass, LingRoutedFormat, LingRoutedRole},
            Ling3Attention, Ling3Config,
        };
        use cuteafd_loader_plan::plan::testing::{fp8, t, write_snapshot};
        let mut config: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/ling3/fixtures/config.json"
        )))?;
        config.as_object_mut().unwrap().remove("vision_config");
        config.as_object_mut().unwrap().remove("quantization_config");
        let text = &mut config["text_config"];
        for (k, v) in [
            ("num_hidden_layers", serde_json::json!(4)),
            ("first_k_dense_replace", serde_json::json!(1)),
            ("layer_group_size", serde_json::json!(4)),
            ("expert_swiglu_limit_list", serde_json::json!([0, 0, 0, 10.0])),
            ("share_expert_swiglu_limit_list", serde_json::json!([0, 0, 0, 10.0])),
        ] {
            text[k] = v;
        }
        let cfg = Ling3Config::from_hf(&config)?;
        let (h, heads, v) = (cfg.hidden, cfg.heads, cfg.vocab);
        let mut tensors = vec![
            t("model.word_embeddings.weight", "BF16", &[v, h]),
            t("lm_head.weight", "BF16", &[v, h]),
            t("model.norm.weight", "BF16", &[h]),
        ];
        for layer in 0..cfg.layers {
            let b = format!("model.layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                tensors.push(t(format!("{b}.{norm}.weight"), "BF16", &[h]));
            }
            let a = format!("{b}.attention");
            if cfg.attention[layer] == Ling3Attention::Kda {
                let d = cfg.kda_width();
                for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                    tensors.extend(fp8(&format!("{a}.{proj}"), d, h, None));
                }
                tensors.push(t(format!("{a}.b_proj.weight"), "BF16", &[heads, h]));
                tensors.extend(fp8(&format!("{a}.o_proj"), h, d, None));
                for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    tensors.push(t(format!("{a}.{conv}.weight"), "BF16", &[d, 1, cfg.conv_kernel]));
                }
                tensors.push(t(format!("{a}.A_log"), "F32", &[heads]));
                tensors.push(t(format!("{a}.dt_bias"), "F32", &[d]));
                tensors.push(t(format!("{a}.o_norm.weight"), "BF16", &[cfg.kda_head_dim]));
            } else {
                tensors.extend(fp8(&format!("{a}.q_a_proj"), cfg.q_lora_rank, h, None));
                tensors.extend(fp8(&format!("{a}.q_b_proj"), heads * cfg.q_head_dim(), cfg.q_lora_rank, None));
                tensors.extend(fp8(&format!("{a}.kv_a_proj_with_mqa"), cfg.kv_lora_rank + cfg.qk_rope_dim, h, None));
                tensors.extend(fp8(&format!("{a}.kv_b_proj"), heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank, None));
                tensors.extend(fp8(&format!("{a}.dense"), h, heads * cfg.v_head_dim, None));
                tensors.push(t(format!("{a}.g_proj.weight"), "BF16", &[heads, h]));
                tensors.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[cfg.q_lora_rank]));
                tensors.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[cfg.kv_lora_rank]));
            }
            let m = format!("{b}.mlp");
            let push_ffn = |out: &mut Vec<_>, p: String, i: usize| {
                out.extend(fp8(&format!("{p}.gate_proj"), i, h, None));
                out.extend(fp8(&format!("{p}.up_proj"), i, h, None));
                out.extend(fp8(&format!("{p}.down_proj"), h, i, None));
            };
            if !cfg.is_moe(layer) {
                push_ffn(&mut tensors, m, cfg.dense_intermediate);
                continue;
            }
            tensors.push(t(format!("{m}.gate.weight"), "BF16", &[cfg.experts, h]));
            tensors.push(t(format!("{m}.gate.expert_bias"), "F32", &[cfg.experts]));
            push_ffn(&mut tensors, format!("{m}.shared_experts"), cfg.shared_intermediate);
            for expert in 0..cfg.experts {
                push_ffn(&mut tensors, format!("{m}.experts.{expert}"), cfg.moe_intermediate);
            }
        }
        let root = tempfile::tempdir()?;
        write_snapshot(root.path(), &config, &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        assert!(catalog.fp8().and_then(|f| f.ling3()).is_some());
        let routed = cfg.routed_layers();
        for ranks in [1, 2, 4, 6, 8] {
            let full = ling_spark_banks(&catalog, ranks, &routed)?.expect("Ling FP8 Spark banks");
            assert_eq!(full.len(), ranks);
            assert!(full.iter().all(|rank| rank.required().iter().all(|k| {
                k.role() == LingRoutedRole::Spark && k.format() == LingRoutedFormat::Fp8 && k.world() == ranks
            })));
            // Layer 1, 2 are Once0; layer 3 is Post10.
            assert_eq!(full[0].layer(1).unwrap().key.class(), LingRoutedClass::Once0);
            assert_eq!(full[0].layer(3).unwrap().key.class(), LingRoutedClass::Post10);
            // Partial routed suffix when RTX onboarding hosts layer 1.
            let suffix = ling_spark_banks(&catalog, ranks, &routed[1..])?.expect("partial suffix");
            assert_eq!(suffix[0].layers().count(), routed.len() - 1);
            super::require_world(SparkWorld::canonical(ranks)?, &catalog, &routed[1..])?;
        }
        // Empty layer list or non-routed dense layer 0 is refused.
        assert!(ling_spark_banks(&catalog, 2, &[]).is_err());
        assert!(ling_spark_banks(&catalog, 2, &[0, 1]).is_err());
        Ok(())
    }
}
