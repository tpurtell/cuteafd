//! A representative report for render tests and page development.
use crate::report::*;
use std::path::{Path, PathBuf};

pub fn report(failed: bool) -> Report {
    let gpu = |index: u32, used: bool| Gpu { index, name: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition".into(),
        uuid: Some(format!("GPU-{index}")), memory_mib: Some(97_887), power_limit_w: Some(325.0),
        power_max_w: Some(600.0), sm_count: Some(188), compute_cap: Some("12.0".into()), pcie: Some("Gen5 x16".into()),
        used };
    let names = ["ostrich", "dodo", "emu", "kiwi"];
    let hardware = Hardware {
        host: Some("raptor".into()), gpus: vec![gpu(0, true), gpu(1, false)], driver: Some("580.95.05".into()),
        cuda: Some("13.0".into()),
        sparks: names.iter().enumerate().map(|(i, n)| Spark { address: format!("10.55.0.{}", i + 1),
            name: Some(n.to_string()), rank: i as u32 }).collect(),
        fabric: vec![FabricPort { device: "mlx5_0".into(), port: 1, active: true, link_gbps: 400.0,
            pcie: Some("32 GT/s x16".into()), netdev: Some("enp1s0f0np0".into()),
            subnets: vec!["10.55.0.0/24".into(), "10.55.1.0/24".into()] }],
        rails: Some("2 rails on one 400 Gb/s port; using 1 (link rate < PCIe ingress)".into()),
        power: None,
    };
    let setting = |name: &str, value: &str, default: Option<&str>, source: &str| Setting { name: name.into(),
        value: Some(value.into()), default: default.map(str::to_string), source: source.into() };
    let configuration = Configuration {
        draft: "adaptive".into(),
        supports_thinking_off: None,
        supports_tools: None,
        snapshot: Some("/mnt/sparknest/hf-home/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/dba1be0a40aa".into()),
        quant: vec![QuantGroup { group: "attention".into(), formats: vec!["fp8_block".into()] },
            QuantGroup { group: "routed expert".into(), formats: vec!["mxfp4".into()] },
            QuantGroup { group: "shared expert".into(), formats: vec!["fp8_block".into()] }],
        speculator: Some("dSpark (≤5 drafts)".into()),
        layout: Some("1 RTX · experts TP4 over 4 Sparks".into()),
        mapped_placement: None,
        settings: vec![setting("dspark", "true", Some("false"), "cli"), setting("concurrency", "16", Some("16"), "cli"),
            setting("prefill-batch-tokens", "4096", Some("2048"), "cli"),
            setting("CUTEAFD_NVFP4_ACTIVATIONS", "a16", None, "env")],
    };
    let timing = |completion: u64, decode_s: f64| StreamTiming { prompt_tokens: 61, completion_tokens: completion,
        ttft_s: 0.12, total_s: 0.12 + decode_s, decode_s, ..StreamTiming::default() };
    let rate = |content: &str, tok_s: f64| ContentRate { content: content.into(), tok_s,
        runs: vec![timing(320, 319.0 / tok_s)], acceptance: None, prompt_sha256: None, throttle: None };
    let mut quality = Quality::default();
    let mut check = |id: &str, title: &str, status: CheckStatus, summary: &str, metrics: &[(&str, f64)]| {
        let mut c = Check::new(id, title);
        c.status = status;
        c.summary = summary.into();
        c.seconds = 4.2;
        for (k, v) in metrics {
            c.set(k, *v);
        }
        quality.checks.push(c);
    };
    check("fidelity", "Logit fidelity", if failed { CheckStatus::Fail } else { CheckStatus::Pass },
        if failed { "KL 0.912 · top-1 41.0% · NLL 5.120 vs 3.338 · 512 tokens vs Qwen 3.8 Flash Next reference" }
        else { "KL 0.058 · top-1 89.9% · NLL 3.402 vs 3.338 · 512 tokens vs Qwen 3.8 Flash Next reference" },
        &[("kl", if failed { 0.912 } else { 0.0581 }), ("top1", if failed { 0.41 } else { 0.899 })]);
    check("cache_exact", "Prefix-cache restore", CheckStatus::Pass,
        "prompt end: 1104/1472 restored byte-identical · turn end: 1536/1632 restored byte-identical", &[]);
    check("spec_lossless", "Speculation lossless", CheckStatus::Pass,
        "dSpark (≤5 drafts): 128 greedy tokens identical with drafts on and off (187 vs 61.2 tok/s)", &[]);
    check("template", "Template round trip", CheckStatus::Pass,
        "tool call parsed · reasoning kept · re-render identical (412 tokens, 410 cached)", &[]);
    check("c1_c4", "C1 vs C4 divergence", CheckStatus::Info, "4 of 4 concurrent greedy outputs identical to C1 (64 tokens)", &[]);
    quality.settle();
    let baseline = Baseline {
        fingerprint: "3f9a2c41d07be5a1".into(), run_id: "7c1e2d3f4a5b6c7d8e9f".into(), created: "2026-10-02T10:12:00Z".into(),
        card: BasicCard { thinking: None, decode_prompts: None, decode: vec![rate("code", 187.3), rate("prose", 142.6), rate("json", 201.9)],
            concurrency: [(1, 187.3, 187.3), (4, 640.0, 158.0), (8, 960.0, 118.0), (16, 1280.0, 78.0)]
                .into_iter().map(|(width, aggregate_tok_s, per_stream_median_tok_s)| ConcurrentRate {
                    width, aggregate_tok_s, per_stream_median_tok_s, decode_s: 319.0 / per_stream_median_tok_s,
                    runs: (0..width).map(|_| ConcurrentTiming { sent_s: 0.0,
                        timing: timing(320, 319.0 / per_stream_median_tok_s) }).collect(), warmup_s: 3.0,
                    prompts: Some(if width == 1 { "code" } else { crate::panels::speed::DISTINCT_PROMPTS }.into()), prompt_sha256: None, throttle: None })
                .collect(),
            prefill: Some(PrefillRate { prompt_tokens: 8192, tok_s: 2415.0, ttft_s: 3.392, runs: vec![], ..Default::default() }),
            prefill_tail: None, skipped_prefill: vec![], warmup_s: Some(14.2), prompt_token_ratio: None,
            capacity: Some(Capacity { kv_tokens: Some(14_710_000), max_tokens: None, kv_pages: Some(28_728),
                kv_format: Some("FP4 compressed (CSA/HCA) + FP8 window".into()), max_requests: Some(16),
                max_context: Some(1 << 20), max_output: Some(131_072), host_cache_bytes: Some(64 << 30) }) },
        quality, seconds: 151.0, thermal: None, fabric: vec![],
    };
    Report {
        schema: SCHEMA.into(), prelude: None, prompt_content: Some(crate::text::PROMPT_CONTENT.into()), id: "7c1e2d3f4a5b6c7d8e9f".into(), created: "2026-10-02T10:12:00Z".into(),
        finished: Some("2026-10-02T10:14:31Z".into()), status: RunStatus::Done, profile: "smoke".into(),
        plan: vec![PlannedPanel { id: "hardware".into(), passes: 1 }, PlannedPanel { id: "configuration".into(), passes: 1 }],
        server: ServerInfo { model: "deepseek-ai/DeepSeek-V4.1-Flash".into(), executor: Some("serve-native".into()), family: Some("deepseek_v41".into()),
            revision: Some("dba1be0a40aa45a94ad051997016db3960a90277".into()),
            build: BuildInfo { version: "0.1.0".into(), release: None, image: None,
                remote: Some("https://github.com/tpurtell/cuteafd".into()),
                commit: Some("8facee6a1b2c3d4e5f60718293a4b5c6d7e8f901".into()), dirty: Some(false) },
            hardware, configuration, drafter: None, readiness_s: Some(112.4), started: Some("2026-10-02T10:10:07Z".into()) },
        fingerprint: "3f9a2c41d07be5a1".into(), baseline: Some(baseline),
        panels: vec![PanelResult { id: "hardware".into(), title: "Hardware".into(), status: PanelStatus::Done,
            passes: vec![serde_json::json!({})], ..PanelResult::default() }],
        error: None, fabric: vec![],
    }
}

#[cfg(test)]
mod tests {
    use crate::render;
    use crate::report::{Capacity, Report, Setting};

    #[test]
    fn obsolete_single_point_reports_are_refused_and_migrated_history_keeps_c8() {
        let mut value = serde_json::to_value(super::report(false)).unwrap();
        let card = value["baseline"]["card"].as_object_mut().unwrap();
        let sweep = card.remove("concurrency").unwrap();
        card.insert("concurrent".into(), sweep[2].clone());
        let error = serde_json::from_value::<crate::report::Report>(value).unwrap_err().to_string();
        assert!(error.contains("unknown field `concurrent`"), "{error}");
        let report: crate::report::Report = serde_json::from_str(include_str!(
            "../../../../benchmarks/mimo_v2/2026-10-09-smoke-mimo-v2-6-flash-mopd-1rtx-2spark-mimo26-flash-min-rc3/report.json")).unwrap();
        assert!((report.baseline.as_ref().unwrap().card.concurrent_at(8).unwrap().aggregate_tok_s - 171.12859).abs() < 0.001);
        assert!(render::card::card_svg(&report).contains(">171</text>"));
    }

    #[test]
    fn a_published_card_renders_unchanged_under_the_fidelity_rule() {
        let report: crate::report::Report = serde_json::from_str(include_str!(
            "../../../../benchmarks/mimo_v2/2026-10-09-smoke-mimo-v2-6-flash-mopd-1rtx-2spark-mimo26-flash-min-rc3/report.json")).unwrap();
        let before = render::card::card_svg(&report);
        let mut reconciled = report.clone();
        crate::quality::reconcile(&mut reconciled);
        assert_eq!(reconciled.baseline.as_ref().unwrap().quality.status, report.baseline.as_ref().unwrap().quality.status);
        assert_eq!(render::card::card_svg(&reconciled), before);
    }

    #[test]
    fn scaling_card_snapshots_cover_pro_small_and_missing_points() {
        let dir = std::env::var_os("CUTEAFD_BENCH_SAMPLE_DIR").map(std::path::PathBuf::from);
        // The axis is the measured sweep: four levels on a PRO 6000, three under a
        // 32 GiB cap, and only the levels a report with gaps (or a single point)
        // actually ran. An unmeasured C is neither a point nor a label.
        for (case, dropped) in [("pro", &[][..]), ("32gb", &[][..]), ("missing", &[4, 8][..]),
            ("c1c8", &[4, 16][..]), ("c1", &[4, 8, 16][..]), ("none", &[1, 4, 8, 16][..])] {
            let mut report = super::report(false);
            if case == "32gb" { report.server.hardware.gpus[0].memory_mib = Some(32 * 1024); }
            if !dropped.is_empty() {
                report.baseline.as_mut().unwrap().card.concurrency.retain(|point| !dropped.contains(&point.width));
            }
            let baseline = report.baseline.as_ref().unwrap();
            let measured: Vec<usize> = report.server.card_levels().iter().copied()
                .filter(|width| baseline.card.concurrent_at(*width).is_some()).collect();
            let card = render::card::card_svg(&report);
            let panel = render::report::panel_svg(&report, "baseline");
            assert!(card.contains(r#"<line x1="428" y1="352" x2="712" y2="352""#));
            assert!(card.contains("DECODE SCALING") && panel.contains("DECODE SCALING"));
            assert!(card.contains(r#"x="800" y="246""#));
            let points = |svg: &str| svg.matches("<circle ").count();
            assert_eq!(points(&card), measured.len(), "{case}");
            assert_eq!(points(&panel), measured.len(), "{case}");
            for level in report.server.card_levels() {
                assert_eq!(card.contains(&format!(">C{level}</text>")), measured.contains(level), "{case} label C{level}");
            }
            // A lone measured level is centred rather than divided by zero; two span the axis.
            if measured.len() == 1 {
                assert!(card.contains(r#"<circle cx="570""#), "{case}");
            }
            if measured.len() == 2 {
                assert!(card.contains(r#"<circle cx="444""#) && card.contains(r#"<circle cx="696""#), "{case}");
            }
            if let Some(third) = baseline.card.concurrent_at(8) {
                assert!(card.contains(r##"r="6.5" fill="#d66086""##));
                // Median is 118, deliberately not the aggregate / width (120).
                assert!(card.contains(&format!("aggregate tps · {}/stream at C8",
                    render::rate(third.per_stream_median_tok_s))));
                assert!(card.contains(">distinct prompts</text>"), "{case}: prompt set label");
                assert!(!card.contains("120/stream"));
            } else {
                assert!(card.contains("C8 not measured"));
                assert!(!card.contains(r#"r="6.5""#));
            }
            if let Some(dir) = &dir {
                std::fs::create_dir_all(dir).unwrap();
                std::fs::write(dir.join(format!("card-{case}.svg")), &card).unwrap();
                std::fs::write(dir.join(format!("card-{case}.png")), render::png::png(&card, 1.0).unwrap()).unwrap();
            }
        }
    }
    #[test]
    fn cap_flag_requires_measurement_and_footer_does_not_overlap_chips() {
        use crate::report::{Power, PowerGpu, Setting};
        let mut report = super::report(false);
        report.server.hardware.power = Some(Power { governor: Some("gpu-powerd".into()), gpus: vec![PowerGpu {
            mean_limit_w: 325.0, min_limit_w: 325.0, max_limit_w: 325.0, ..Default::default()
        }], ..Default::default() });
        assert!(!render::card::card_svg(&report).contains("POWER-CAPPED"));
        report.server.hardware.power.as_mut().unwrap().gpus[0].cap_seconds = 0.25;
        report.server.configuration.settings.push(Setting { name: "pool-tokens".into(), value: Some("0".into()),
            source: "resolved".into(), ..Default::default() });
        let card = render::card::card_svg(&report);
        assert!(card.contains("POWER-CAPPED 250 ms"));
        assert!(!card.contains("pool-tokens=0"));
        report.server.hardware.power.as_mut().unwrap().gpus[0].cap_seconds = 5.001;
        assert!(render::card::card_svg(&report).contains("POWER-CAPPED 5.00 s"));
        for i in 0..10 {
            report.server.configuration.settings.push(Setting { name: format!("long-option-{i}"), value: Some("x".repeat(80)),
                source: "cli".into(), ..Default::default() });
        }
        // Health evidence must not steal the second chip row.
        report.fabric.push(crate::fabric::Phase { timed: true, ports: vec![crate::fabric::Port {
            health: Some(cuteafd_transport::fabric_health::Health {
                verdict: cuteafd_transport::fabric_health::Verdict::Warn,
                retransmit_pct: Some(1.2), retransmit_judged: true, ..Default::default()
            }), ..Default::default()
        }], ..Default::default() });
        let card = render::card::card_svg(&report);
        assert!(card.contains("POWER-CAPPED"));
        assert!(card.contains("Fabric: peak retransmits 1.2% of packets (above 0.5%)"));
        assert!(card.contains(r#"x="56" y="516""#));
        // Last bar ends at 496; health text starts no higher than 504 (12px font).
        let last_bar_bottom = 416.0 + 2.0 * 30.0 + 4.0 + 16.0;
        let health_top = 516.0 - 12.0;
        assert!(health_top - last_bar_bottom >= 8.0);
        assert!(card.contains(r#"x="146" y="480""#)); // Last bar's actual geometry.
        assert!(card.contains(r#"y="598""#)); // Second chip row starts here.
        assert!(!card.contains(r#"y="614""#)); // No health text among chips.
        assert!(card.contains("more in report"));
        assert!(card.contains(r#"y="629""#)); // Badge begins after both chip rows (ending at 618).
        assert!(!card.contains(r#"y="624""#)); // No third chip row.
        assert!(!card.contains(r#"y="638""#));
        assert!(card.contains(r#"x="56" y="647""#));
    }

    #[test]
    fn resolved_onboard_count_enriches_capacity_only_for_spark_cards() {
        let mut report = super::report(false);
        let original = report.capacity_line();
        let mut setting = Setting { name: "rtx-expert-layers".into(), value: Some("auto".into()),
            source: "cli".into(), ..Default::default() };
        report.server.configuration.settings.push(setting.clone());
        assert_eq!(report.capacity_line(), original);
        assert!(!render::card::card_svg(&report).contains("rtx-expert-layers="));
        for count in [0, 11] {
            setting.source = "resolved".into();
            setting.value = Some(count.to_string());
            *report.server.configuration.settings.last_mut().unwrap() = setting.clone();
            assert!(report.capacity_line().contains(&format!("{count} RTX expert layers")));
            let card = render::card::card_svg(&report);
            assert!(card.contains(&format!("{count} RTX expert layers")));
            assert!(!card.contains("rtx-expert-layers="));
        }
        report.baseline = None;
        assert_eq!(report.capacity_line(), "11 RTX expert layers · 16 req max");
        report.server.hardware.sparks.clear();
        assert_eq!(report.capacity_line(), "all RTX · 16 req max");
    }

    #[test]
    fn kv_capacity_line_shows_only_a_larger_maximum() {
        let mut capacity = Capacity { kv_tokens: Some(1_800_000), max_tokens: Some(2_100_000),
            ..Default::default() };
        assert_eq!(capacity.line(), "KV 1.8M tok (max 2.1M)");
        for max in [Some(1_800_000), Some(1_000_000), None] {
            capacity.max_tokens = max;
            assert_eq!(capacity.line(), "KV 1.8M tok");
        }
        capacity.kv_tokens = Some(0);
        capacity.max_tokens = Some(2_100_000);
        assert_eq!(capacity.line(), "");
        capacity.kv_tokens = None;
        assert_eq!(capacity.line(), "");
    }

    #[test]
    fn spark_capacity_keeps_maximum_before_resolved_expert_count() {
        let mut report = super::report(false);
        assert!(!report.server.hardware.sparks.is_empty());
        report.server.configuration.settings.push(Setting { name: "rtx-expert-layers".into(),
            value: Some("20".into()), source: "resolved".into(), ..Default::default() });
        report.baseline.as_mut().unwrap().card.capacity = Some(Capacity {
            kv_tokens: Some(1_800_000), max_tokens: Some(2_100_000),
            kv_format: Some("FP8 MLA latent".into()), ..Default::default() });
        let expected = "KV 1.8M tok (max 2.1M) · 20 RTX expert layers · FP8 MLA latent";
        assert_eq!(report.capacity_line(), expected);
        let restored: Report = serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(restored.capacity_line(), expected);
        report.baseline.as_mut().unwrap().card.capacity.as_mut().unwrap().kv_tokens = Some(0);
        assert_eq!(report.capacity_line(), "20 RTX expert layers · FP8 MLA latent");
    }

    #[test]
    fn contract_capacity_without_counterfactual_renders_and_round_trips() {
        let mut report = super::report(false);
        report.server.family = Some("glm5".into());
        report.server.configuration.settings.push(Setting { name: "rtx-expert-layers".into(),
            value: Some("6".into()), source: "resolved".into(), ..Default::default() });
        report.baseline.as_mut().unwrap().card.capacity = Some(Capacity {
            kv_tokens: Some(1_800_000), max_tokens: None,
            kv_format: Some("FP8 MLA latent".into()), ..Default::default() });
        let expected = "KV 1.8M tok · 6 RTX expert layers · FP8 MLA latent";
        assert_eq!(report.capacity_line(), expected);
        let card = render::card::card_svg(&report);
        assert!(card.contains(expected));
        assert!(!card.contains("KV 0") && !card.contains("null tokens") && !card.contains("(max "));
        let json = serde_json::to_string(&report).unwrap();
        assert!(!json.contains("\"max_tokens\""));
        let restored: Report = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.capacity().max_tokens, None);
        assert_eq!(restored.capacity_line(), expected);
        assert!(render::card::card_svg(&restored).contains(expected));
    }

    #[test]
    fn old_reports_without_maximum_still_load() {
        let original = super::report(false);
        let json = serde_json::to_string(&original).unwrap();
        assert!(!json.contains("max_tokens"));
        let restored: Report = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.capacity().max_tokens, None);
        assert_eq!(restored.capacity_line(), original.capacity_line());
    }

    #[test]
    fn no_spark_moe_capacity_is_all_rtx_without_onboarding_tradeoff() {
        let mut report = super::report(false);
        report.server.hardware.sparks.clear();
        report.server.family = Some("glm5_flash".into());
        report.server.configuration.settings.push(Setting { name: "rtx-expert-layers".into(),
            value: Some("45".into()), source: "resolved".into(), ..Default::default() });
        report.baseline.as_mut().unwrap().card.capacity = Some(Capacity {
            kv_tokens: Some(1_800_000), max_tokens: Some(2_100_000),
            kv_format: Some("FP8 MLA latent + KDA state".into()), max_requests: Some(16),
            ..Default::default() });
        assert_eq!(report.capacity_line(), "KV 1.8M tok · all RTX · FP8 MLA latent + KDA state · 16 req max");
    }

    #[test]
    fn no_spark_dense_capacity_is_all_rtx_without_resolved_expert_count() {
        let mut report = super::report(false);
        report.server.hardware.sparks.clear();
        report.server.family = Some("qwen3_5".into());
        report.baseline.as_mut().unwrap().card.capacity = Some(Capacity {
            kv_tokens: Some(260_000), max_tokens: Some(300_000), ..Default::default() });
        assert_eq!(report.capacity_line(), "KV 260K tok · all RTX");
        report.baseline.as_mut().unwrap().card.capacity.as_mut().unwrap().kv_tokens = Some(0);
        assert_eq!(report.capacity_line(), "all RTX");
    }

    #[test]
    fn card_chips_prioritize_performance_and_keep_order_within_tiers() {
        let mut report = super::report(false);
        report.server.configuration.settings = ["api-key-file", "max-output", "host-cache-bytes",
            "v4-graph-captures", "route-source", "attention-placement", "pool-tokens",
            "prefill-waves", "prefill-rows", "draft-fp8", "draft"]
            .into_iter().map(|name| Setting { name: name.into(), value: Some("1".into()),
                source: "resolved".into(), ..Default::default() }).collect();
        let card = render::card::card_svg(&report);
        let expected = ["draft-fp8=1", "draft=1", "prefill-waves=1", "prefill-rows=1", "pool-tokens=1",
            "attention-placement=1", "route-source=1", "v4-graph-captures=1", "host-cache-bytes=1", "max-output=1"];
        for pair in expected.windows(2) {
            assert!(card.find(pair[0]).unwrap() < card.find(pair[1]).unwrap(), "{pair:?}");
        }
        // The full configuration retains even the options omitted from the strip.
        let full = render::report::panel_svg(&report, "configuration");
        assert!(full.contains("api-key-file"));
        assert!(!card.contains("api-key-file"));
        report.server.configuration.settings = ["CUTEAFD_HOST_ISA_SELECTED", "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS",
            "CUTEAFD_THERMAL", "request-timeout", "rtx-expert-ranges", "route-source", "max-output"]
            .into_iter().map(|name| Setting { name: name.into(),
                value: Some(if name == "rtx-expert-ranges" { "0..0,0..0" } else { "1" }.into()),
                source: "resolved".into(), ..Default::default() }).collect();
        let card = render::card::card_svg(&report);
        let expected = ["route-source=1", "rtx-expert-ranges=0..0,0..0", "max-output=1",
            "CUTEAFD_HOST_ISA_SELECTED=1", "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS=1", "CUTEAFD_THERMAL=1", "request-timeout=1"];
        for pair in expected.windows(2) {
            assert!(card.find(pair[0]).unwrap() < card.find(pair[1]).unwrap(), "{pair:?}");
        }
    }

    #[test]
    fn publication_evidence_stays_in_full_report_not_card_options() {
        let mut report = super::report(false);
        let card = render::card::card_svg(&report);
        for name in ["provenance.artifacts", "qualification.conditions", "supersedes-checkpoint"] {
            report.server.configuration.settings.push(crate::report::Setting {
                name: name.into(), value: Some("x".repeat(2048)), default: None, source: "publication".into(),
            });
        }
        assert_eq!(render::card::card_svg(&report), card);
        let full = render::report::panel_svg(&report, "configuration");
        for name in ["provenance.artifacts", "qualification.conditions", "supersedes-checkpoint"] {
            assert!(full.contains(name), "{name} evidence missing from full report");
        }
    }

    /// Renders every export of a normal and a failed report; with
    /// `CUTEAFD_BENCH_SAMPLE_DIR` set, writes them there for a look.
    #[test]
    fn sample_exports_render_to_svg_and_png() {
        let dir = std::env::var_os("CUTEAFD_BENCH_SAMPLE_DIR").map(std::path::PathBuf::from);
        for failed in [false, true] {
            let report = super::report(failed);
            assert_eq!(report.quality_failed(), failed);
            let tag = if failed { "failed" } else { "ok" };
            let files = [("report", render::report::report_svg(&report)), ("card", render::card::card_svg(&report)),
                ("panel-baseline", render::report::panel_svg(&report, "baseline")),
                ("panel-hardware", render::report::panel_svg(&report, "hardware")),
                ("panel-configuration", render::report::panel_svg(&report, "configuration"))];
            for (name, svg) in files {
                assert!(!svg.contains("<script") && !svg.contains("http://www.w3.org/1999/xlink")
                    && !svg.contains("href="), "{name}: external reference");
                assert_eq!(svg.contains("UNVERIFIED — QUALITY GATE FAILED"), failed, "{name}");
                let png = render::png::png(&svg, 1.0).unwrap_or_else(|e| panic!("{name}: {e:#}"));
                assert!(png.starts_with(b"\x89PNG"));
                if let Some(dir) = &dir {
                    std::fs::create_dir_all(dir).unwrap();
                    std::fs::write(dir.join(format!("{name}-{tag}.svg")), &svg).unwrap();
                    std::fs::write(dir.join(format!("{name}-{tag}.png")), &png).unwrap();
                }
            }
            let card = render::card::card_svg(&report);
            assert!(card.contains(r#"width="1200" height="675""#));
        }
    }
}

/// A checkpoint directory whose own `config.json` declares `algo` for its
/// routed experts — what the fidelity rule reads, and all it reads: the model
/// name or the directory it sits in never decides the class.
pub fn nvfp4_snapshot(hub: &Path, algo: &str) -> PathBuf {
    let path = hub.join("models--nvidia--Qwen3.8-Flash-Next-NVFP4").join("snapshots").join("2061e0b0");
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("config.json"), serde_json::json!({"quantization_config": {
        "quant_method": "modelopt", "quant_algo": algo, "group_size": 16,
        "quantized_layers": {"model.language_model.layers.0.mlp.experts": {"quant_algo": algo}}}})
        .to_string()).unwrap();
    path
}

/// The Qwen NVFP4 max card as it was published: KL 0.039 and top-1 93.7%
/// against a bar of 0.040 and 94.0%, stored as a failure by the rule in force
/// then, and a caption note that leads with that verdict. `failing` — a check
/// id, or `""` for none — is the gate left failing beside it, which is what
/// keeps such a card failing once the fidelity check is reclassified.
pub fn qwen_nvfp4_max(hub: &Path, algo: &str, failing: &str) -> Report {
    let mut report = report(true);
    report.id = "2b1e2d3f4a5b6c7d".into();
    report.server.model = "nvidia/Qwen3.8-Flash-Next-NVFP4".into();
    report.server.family = Some("qwen4".into());
    report.server.configuration.snapshot = Some(nvfp4_snapshot(hub, algo).display().to_string());
    report.server.configuration.settings.push(Setting { name: "qualification.caveat".into(),
        source: "publication".into(), value: Some("FAIL: not recommended. KL > 0.04 on a calibrated quant.".into()),
        default: None });
    let baseline = report.baseline.as_mut().unwrap();
    let fidelity = baseline.quality.checks.iter_mut().find(|check| check.id == "fidelity").unwrap();
    fidelity.summary = "KL 0.039 · top-1 93.7% · 1433 generated / 4096 total rows".into();
    fidelity.set("kl", 0.03866);
    fidelity.set("top1", 0.93719);
    fidelity.set("kl_max", 0.04);
    fidelity.set("top1_min", 0.94);
    if !failing.is_empty() {
        let check = baseline.quality.checks.iter_mut().find(|check| check.id == failing)
            .unwrap_or_else(|| panic!("no check {failing}"));
        check.status = CheckStatus::Fail;
    }
    baseline.quality.settle();
    report
}

/// A report with synthetic passes of every measurement panel (render work).
pub fn full_report() -> Report {
    use serde_json::json;
    let mut report = report(false);
    let pass = |id: &str, value: serde_json::Value| PanelResult { id: id.into(), title: id.into(),
        status: PanelStatus::Done, passes: vec![value], ..PanelResult::default() };
    let contents = ["code", "prose", "json", "math", "chat", "translation", "summary", "table"];
    let rows: Vec<_> = contents.iter().enumerate().map(|(i, c)| json!({"content": c, "tok_s": 140.0 + 9.0 * i as f64,
        "tokens": 256, "ttft_s": 0.12, "acceptance": 0.6 + 0.03 * i as f64})).collect();
    let levels = ["off", "10", "low 25", "high 50", "xhigh 75", "max 100"];
    let mut reasoning = Vec::new();
    for (l, level) in levels.iter().enumerate() {
        for (k, tier) in ["medium", "medium", "medium", "hard", "hard", "brutal", "aime", "aime"].iter().enumerate() {
            let tokens = (40.0 * 2f64.powi(l as i32) * (1.0 + k as f64 * 0.4)) as u64;
            reasoning.push(json!({"level": level, "tier": tier, "correct": (l + k) % 3 != 0 || l > 3,
                "hit_cap": l == 5 && k == 7, "reasoning_tokens": tokens, "solo_s": tokens as f64 / 180.0}));
        }
    }
    let fidelity_score = crate::reference::Fidelity::from_records((0..64).flat_map(|window| (0..8).map(move |position|
        crate::reference::Position { window: format!("a{window:02}"), block: "A".into(), bucket: "0-2K".into(),
            role: "gen".into(), position, agree: true, confident: true, top3_contained: true, agree_text: true,
            finite: true, kl: 0.005, nll: 0.5, ref_nll: 0.5, argmax: 1, reference_argmax: 1 })).collect());
    let mut fidelity_run = crate::fidelity::Run { schema: "cuteafd.fidelity.run/2".into(), arm: "synthetic".into(),
        checkpoint: "synthetic".into(), family: None, set_sha256: "synthetic".into(), reference_sha256: "synthetic".into(),
        tier: "standard".into(), path_shape: "decode-shaped".into(), kl_kind: "full-vocabulary".into(),
        verify_rows: None, reference_selection: None, standard_balance: None, dataset: Some(json!({"config": "synthetic-long-config-for-responsive-layout",
            "revision": "a".repeat(40)})), engine: "synthetic".into(), settings: json!({}), seconds: 346.0,
        score: fidelity_score, floor_top1: 0.985, floor_kl: 0.06,
        precision: Some(crate::fidelity_precision::Precision::new(3.25, "exl3", false, "synthetic").unwrap()), tripwire_expect: None };
    let full_score = fidelity_run.score.clone();
    fidelity_run.score = crate::reference::Fidelity::from_records(full_score.records.iter().filter(|p| p.window[1..].parse::<usize>().unwrap() < 32).cloned().collect());
    fidelity_run.tier = crate::fidelity_dataset::STANDARD_TIER.into();
    fidelity_run.dataset.as_mut().unwrap()["standard_subset"] = json!({"version":"standard-v2", "mode":"32 decode / 32 prefill"});
    let mut fidelity = crate::panels::fidelity::record(&fidelity_run, Some(&fidelity_run));
    fidelity_run.path_shape = "prefill-shaped".into();
    fidelity_run.score = crate::reference::Fidelity::from_records(full_score.records.iter().filter(|p| p.window[1..].parse::<usize>().unwrap() >= 32).cloned().collect());
    for (key, value) in crate::panels::fidelity::record(&fidelity_run, None).as_object().unwrap() {
        if key.starts_with("prefill") { fidelity[key] = value.clone(); }
    }
    fidelity_run.path_shape = "decode-shaped".into();
    fidelity_run.dataset.as_mut().unwrap().as_object_mut().unwrap().remove("standard_subset");
    fidelity_run.score = full_score;
    fidelity_run.tier = "full".into();
    let mut full_fidelity = crate::panels::fidelity::record(&fidelity_run, Some(&fidelity_run));
    fidelity_run.path_shape = "prefill-shaped".into(); fidelity_run.seconds = 240.0;
    for (key, value) in crate::panels::fidelity::record(&fidelity_run, None).as_object().unwrap() {
        if key.starts_with("prefill") { full_fidelity[key] = value.clone(); }
    }
    report.panels = vec![
        pass("fidelity", fidelity), pass("fidelity_full", full_fidelity),
        pass("decode_content", json!({"rows": rows})),
        pass("concurrency", json!({"points": ([1, 2, 4, 8, 16].iter().map(|&c| json!({"c": c,
            "aggregate_tok_s": 187.0 * (c as f64).powf(0.7), "per_request_tok_s": 187.0 / (c as f64).powf(0.3),
            "ttft_s": 0.1 * c as f64})).collect::<Vec<_>>())})),
        pass("prefill", json!({"points": ([1024, 2048, 4096, 8192, 16384, 32768, 65536].iter().map(|&l| json!({
            "target": l, "prompt_tokens": l, "cold_ttft_s": l as f64 / 2400.0 + 0.05, "cold_tok_s": 2400.0 - l as f64 / 100.0,
            "cached_tokens": l - 256, "cached_ttft_s": 0.11 + l as f64 / 1e6})).collect::<Vec<_>>())})),
        pass("retained", json!({"points": ([0, 4096, 16384, 65536].iter().map(|&c| json!({"context": c, "prompt_tokens": c + 60,
            "decode_tok_s": 187.0 - c as f64 / 1000.0})).collect::<Vec<_>>())})),
        pass("prefix_cache", json!({"turns": (1..=6).map(|t| json!({"turn": t, "prompt_tokens": 1000 + 300 * t,
            "cached_tokens": if t == 1 { 0 } else { 1000 + 300 * (t - 1) }, "ttft_s": if t == 1 { 0.6 } else { 0.15 },
            "cold_ttft_s": 0.5 + 0.1 * t as f64})).collect::<Vec<_>>()})),
        pass("structured", json!({"rows": [{"schema": "person", "valid": true, "tok_s": 150.0, "free_tok_s": 170.0},
            {"schema": "order", "valid": true, "tok_s": 140.0, "free_tok_s": 168.0},
            {"schema": "ticket", "valid": false, "tok_s": 120.0, "free_tok_s": 160.0}]})),
        pass("needle", json!({"cells": ([2048, 8192, 32768, 131072].iter().flat_map(|&l| [0.0, 0.25, 0.5, 0.75, 1.0]
            .iter().map(move |&d| json!({"length": l, "depth": d, "found": !(l == 131072 && d == 0.5)}))).collect::<Vec<_>>())})),
        pass("math", json!({"correct": 10, "rows": (0..12).map(|i| json!({"question": format!("problem {i}"),
            "correct": i % 6 != 5})).collect::<Vec<_>>()})),
        pass("code", json!({"passed": 9, "sandbox": "subprocess, no network", "rows": (["is_palindrome", "fizzbuzz",
            "merge_intervals", "roman", "anagram_groups", "longest_unique", "primes_upto", "flatten", "rle", "balanced",
            "top_k_words", "matrix_spiral"].iter().enumerate().map(|(i, p)| json!({"problem": p, "passed": i % 4 != 3}))
            .collect::<Vec<_>>())})),
        pass("ifeval", json!({"prompt_accuracy": 0.85, "instruction_accuracy": 0.9, "rows": (0..20).map(|i|
            json!({"passed": i % 7 != 0})).collect::<Vec<_>>()})),
        pass("reasoning_effort", json!({"levels": levels, "rows": reasoning})),
        pass("agentic", json!({"task": "money", "success": true, "seconds": 182.0, "turns": (1..=7).map(|t| json!({"turn": t,
            "prompt_tokens": 6000 + 1800 * t, "cached_tokens": if t == 1 { 0 } else { 6000 + 1800 * (t - 1) },
            "ttft_s": if t == 1 { 2.1 } else { 0.4 }, "decode_tok_s": 120.0, "full_turn_reused": t > 1,
            "invalid_tool_calls": 0})).collect::<Vec<_>>()})),
        pass("startup", json!({"phases": [{"name": "engine loaded", "at_s": 98.0}, {"name": "API listening", "at_s": 99.1}],
            "readiness_s": 99.1, "warmup_s": 14.2})),
        PanelResult { id: "tool_eval".into(), title: "Tool eval".into(), status: PanelStatus::Done,
            passes: vec![json!({"standard": 121, "standard_max": 138, "hard": 19, "hard_max": 30, "total": 140, "total_max": 168})],
            history: vec![json!({"standard": 117, "hard": 21, "total": 138}), json!({"standard": 124, "hard": 17, "total": 141})],
            ..PanelResult::default() },
    ];
    report
}

#[cfg(test)]
mod full_tests {
    #[test]
    fn every_panel_renders() {
        let dir = std::env::var_os("CUTEAFD_BENCH_SAMPLE_DIR").map(std::path::PathBuf::from);
        let report = super::full_report();
        if let Some(dir) = &dir {
            std::fs::write(dir.join("full-report.json"), serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        }
        for panel in &report.panels {
            let svg = crate::render::report::panel_svg(&report, &panel.id);
            assert!(!svg.contains("Pass 1"), "{} fell back to the generic body", panel.id);
            let png = crate::render::png::png(&svg, 1.0).unwrap();
            if let Some(dir) = &dir {
                std::fs::write(dir.join(format!("full-{}.png", panel.id)), png).unwrap();
                if panel.id.starts_with("fidelity") {
                    let narrow = crate::render::report::panel_body_svg(&report, &panel.id, 320.0);
                    std::fs::write(dir.join(format!("narrow-{}.png", panel.id)), crate::render::png::png(&narrow, 1.0).unwrap()).unwrap();
                }
            }
        }
        let svg = crate::render::report::report_svg(&report);
        if let Some(dir) = &dir {
            std::fs::write(dir.join("full-report.png"), crate::render::png::png(&svg, 1.0).unwrap()).unwrap();
        }
    }
}
