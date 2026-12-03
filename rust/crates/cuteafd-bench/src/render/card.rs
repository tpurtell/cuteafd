//! The 1200×675 share card (grows for wrapped header details): model, C1 and code decode scaling beside 8K
//! prefill, three content bars, one hardware line, the non-default option
//! chips, the build footer and the fidelity badge.
use super::bodies::{self, chips, content_color, LOGO, LOGO_ASPECT};
use super::svg::{fit, text_width, Anchor, Doc, Font};
use super::{grouped, rate, seconds, Theme};
use crate::context::DEPLOYMENT;
use crate::report::{Report, Setting};

pub const WIDTH: f64 = 1200.0;
pub const HEIGHT: f64 = 675.0;

// Approximate performance impact, highest first. Stable sorting preserves
// configuration order within each tier; measured power-cap evidence is prepended.
const CHIP_PRIORITY: &[&[&str]] = &[
    &["POWER-CAPPED", "per-layer-timing"],
    &["draft", "dspark", "speculat", "mtp", "CUTEAFD_DRAFT_"],
    &["prefill-", "CUTEAFD_PREFILL_"],
    &["max-sequences", "concurrency", "pool-tokens"],
    &["attention-", "kv-", "split-device", "split_device"],
    &["rtx-", "route-"],
    &["*graph*"],
    &["host-cache-", "prefix-cache-"],
    &["*"],
    &["api-key", "usage", "console-", "CUTEAFD_CONSOLE_", "CUTEAFD_FIDELITY_CACHE", "enable-bench",
        "CUTEAFD_HOST_", "CUTEAFD_THERMAL", "CUTEAFD_SPARK_ADMISSION_", "CUTEAFD_SPARK_INTAKE", "*timeout*"],
];

fn chip_priority(setting: &Setting) -> usize {
    let name = setting.name.as_str();
    let fallback = CHIP_PRIORITY.iter().position(|tier| tier.contains(&"*")).unwrap();
    if name.starts_with("rtx-") || name.starts_with("route-") {
        let value = setting.value.as_deref().unwrap_or("").trim();
        let empty_ranges = value.split(',').all(|range| range.trim().split_once("..")
            .is_some_and(|(start, end)| start.trim().parse::<usize>().ok()
                .zip(end.trim().parse::<usize>().ok()).is_some_and(|(start, end)| start == end)));
        if matches!(value, "" | "0" | "false" | "[]" | "{}") || empty_ranges { return fallback; }
    }
    // Match the plumbing tier before the catch-all tier.
    CHIP_PRIORITY.iter().enumerate().filter(|(_, patterns)| !patterns.contains(&"*"))
        .find(|(_, patterns)| patterns.iter().any(|pattern| match *pattern {
            "*graph*" => name.contains("graph"),
            "*timeout*" => name.to_ascii_lowercase().contains("timeout"),
            prefix => name.starts_with(prefix),
        })).map_or(fallback, |(rank, _)| rank)
}

// One vertical cursor for all metadata, including the optional drafter and
// fidelity tier. Wrap before laying out the body so neither can steal a row.
const HEADER_BASELINE: f64 = 182.0;
const HEADER_LINE_STEP: f64 = 20.0;
const METRIC_BASELINE: f64 = 246.0;
const HEADER_TO_METRIC: f64 = 24.0;

fn header_lines(r: &Report, width: f64) -> Vec<(f64, String)> {
    let c = &r.server.configuration;
    let mut sub = Vec::new();
    if let Some(rev) = &r.server.revision {
        sub.push(format!("rev {}", &rev[..rev.len().min(10)]));
    }
    let quant: Vec<String> = c.quant.iter().filter(|q| q.group.contains("routed")).map(|q| q.formats.join("+")).collect();
    if !quant.is_empty() {
        sub.push(format!("experts {}", quant.join(" ")));
    }
    sub.push(format!("speculator {}", c.speculator_label()));
    if !c.supports_thinking_off() { sub.insert(0, c.thinking_label().into()); }
    let mut rows = vec![(15.0, sub.join(" · "))];
    if let Some(drafter) = &r.server.drafter {
        let line = format!("Drafter: {}", drafter.label());
        rows.push((15.0, line));
    }
    if let Some(check) = r.baseline.as_ref().and_then(|b| b.quality.check("fidelity")) {
        if let Some(precision) = check.metrics.get("precision")
            .and_then(|v| serde_json::from_value::<crate::fidelity_precision::Precision>(v.clone()).ok()) {
            let verdicts: Vec<_> = check.metrics.get("verdict").into_iter().collect();
            let label = crate::fidelity::ScoringPolicy::precision_label_for_verdicts(&verdicts, &precision);
            rows.push((12.0, label));
        }
    }
    rows.into_iter().flat_map(|(size, text)|
        bodies::wrap(&text, size, width).into_iter().map(move |line| (size, line))).collect()
}

pub fn card_svg(report: &Report) -> String {
    let t = Theme::for_report(report.quality_failed());
    let r = report;
    let pad = 56.0;
    let header = header_lines(r, WIDTH - 2.0 * pad);
    let last_header = HEADER_BASELINE + HEADER_LINE_STEP * header.len().saturating_sub(1) as f64;
    let shift = (last_header + HEADER_TO_METRIC - METRIC_BASELINE).max(0.0);
    let height = HEIGHT + shift;
    let mut doc = Doc::new(WIDTH, height);
    doc.defs(&t.defs());
    doc.rect(0.0, 0.0, WIDTH, height, 24.0, t.bg);
    doc.rect_attrs(0.0, 0.0, WIDTH, height, 24.0, r#"fill="url(#glow-a)""#);
    doc.rect_attrs(0.0, 0.0, WIDTH, height, 24.0, r#"fill="url(#glow-b)""#);
    doc.rect_attrs(0.5, 0.5, WIDTH - 1.0, height - 1.0, 24.0, &format!(r#"fill="none" stroke="{}""#, t.line2));
    doc.nested(LOGO, pad, 36.0, 46.0 * LOGO_ASPECT, 46.0);
    doc.text(WIDTH - pad, 62.0, Font::new(13.0, t.muted).anchor(Anchor::End).spacing(1.5),
        &format!("{} · {}", crate::profiles::title_of(&r.profile).to_uppercase(), super::date(&r.created)));
    let draft = r.server.configuration.draft_mode();
    let label = match draft {
        "no speculation" => "no speculation".into(),
        _ => draft.strip_prefix("fixed ").map_or_else(|| "adaptive draft".into(), |n| format!("fixed draft {n}")),
    };
    if draft.starts_with("fixed ") {
        let width = text_width(&label, 15.0) + 28.0;
        doc.rect_attrs(WIDTH - pad - width, 83.0, width, 32.0, 8.0,
            &format!(r#"fill="{}" stroke="{}" stroke-width="1.5""#, t.panel2, t.ink2));
    }
    doc.text(WIDTH - pad - 14.0, 105.0, Font::new(15.0, t.ink2).anchor(Anchor::End).weight(600), &label);
    bodies::title(&mut doc, &t, pad, 148.0, 40.0, &r.server.checkpoint(), WIDTH - 2.0 * pad);
    for (i, (size, line)) in header.iter().enumerate() {
        doc.text(pad, HEADER_BASELINE + HEADER_LINE_STEP * i as f64, Font::new(*size, t.ink2), line);
    }
    let c = &r.server.configuration;
    let dim = if t.scary { 0.55 } else { 1.0 };
    let warn = if t.scary { "⚠" } else { "" };
    let baseline = r.baseline.as_ref();
    let code = baseline.and_then(|b| b.card.decode_of("code")).map_or(0.0, |d| d.tok_s);
    let prefill = baseline.and_then(|b| b.card.prefill.as_ref());
    let gap = 28.0;
    let column_width = (WIDTH - 2.0 * pad - gap * 2.0) / 3.0;
    let max_size: f64 = 88.0;
    let sub_size = 13.0;
    // Reserve the unit's width before sizing numerals, including commas and the failure badge.
    let huge = |doc: &mut Doc, x: f64, label: &str, value: &str, sub: &str, color: &str| {
        doc.text(x, METRIC_BASELINE + shift, Font::new(15.0, t.muted).spacing(3.0).weight(600), label);
        let shown = format!("{warn}{value}");
        let count = shown.chars().count() as f64;
        let size = max_size.min((column_width - text_width("tps", 24.0) - 14.0 + 3.0 * count) / (0.6 * count));
        doc.text(x, 352.0 + shift, Font::new(size, color).bold().opacity(dim).spacing(-3.0), &shown);
        let width = text_width(&shown, size) - 3.0 * count;
        doc.text(x + width + 14.0, 352.0 + shift, Font::new(24.0, t.ink2), "tps");
        doc.text(x, 386.0 + shift, Font::new(sub_size, t.ink2), &fit(sub, sub_size, column_width));
    };
    if let Some(reason) = r.no_fit_reason() {
        doc.text(pad, 280.0 + shift, Font::new(42.0, t.ink).bold(), "Doesn't fit");
        doc.text(pad, 330.0 + shift, Font::new(18.0, t.ink2), &fit(reason, 18.0, WIDTH - 2.0 * pad));
        doc.text(pad, 386.0 + shift, Font::new(15.0, t.muted), "Planner-only qualification; no performance measured");
    } else {
        // First, so fitting a long sub-label never cuts it off.
        let code_mark = if baseline.and_then(|b| b.card.decode_of("code")).is_some_and(|d| d.throttled()) { "throttled · " } else { "" };
        huge(&mut doc, pad, "C1 CODE DECODE", &rate(code), &format!("{code_mark}{} · one request", c.thinking_label()), t.series[0]);
        bodies::decode_scaling(&mut doc, &t, r, pad + column_width + gap, METRIC_BASELINE + shift, column_width - 60.0, 1.0);
        let prefill_x = pad + 2.0 * (column_width + gap);
        match prefill {
            Some(p) => huge(&mut doc, prefill_x, "8K PREFILL", &rate(p.tok_s),
                &format!("TTFT {} for {} tokens", seconds(p.ttft_s), grouped(p.prompt_tokens as f64)), t.series[3]),
            None => huge(&mut doc, prefill_x, "8K PREFILL", "—", "not measured", t.series[3]),
        }
    }
    // Three content bars.
    let (bx, by, bw) = (pad, 416.0 + shift, WIDTH - 2.0 * pad);
    if let Some(b) = baseline {
        let max = b.card.decode.iter().map(|d| d.tok_s).fold(1.0f64, f64::max) * 1.08;
        for (i, d) in b.card.decode.iter().take(3).enumerate() {
            let y = by + 30.0 * i as f64;
            let color = content_color(&t, &d.content);
            doc.text(bx, y + 16.0, Font::new(14.0, t.ink2), &d.content);
            let track = bw - 200.0;
            doc.rect(bx + 90.0, y + 4.0, track, 16.0, 4.0, t.well);
            doc.rect_attrs(bx + 90.0, y + 4.0, track * (d.tok_s / max).clamp(0.0, 1.0), 16.0, 4.0,
                &format!(r#"fill="{color}" opacity="{dim}""#));
            doc.text(bx + bw, y + 18.0, Font::new(16.0, t.ink).anchor(Anchor::End).bold().opacity(dim),
                &format!("{} tps{}", rate(d.tok_s), d.throttle_mark()));
        }
    }
    // Hardware, options, build and badge.
    let hw = &r.server.hardware;
    if let Some(health) = crate::fabric::health_header(&r.fabric) {
        doc.text(pad, 516.0 + shift, Font::new(12.0, t.ink2), &fit(&health, 12.0, WIDTH - 2.0 * pad));
    }
    let hardware = r.server.hardware_line();
    let fabric = crate::fabric::header(&r.fabric);
    let rail_width = fabric.as_ref().map_or(0.0, |line| line.chars().count() as f64 * 8.5 + 24.0);
    doc.text(pad, 538.0 + shift, Font::new(16.0, t.ink).weight(600), &fit(&hardware, 16.0, WIDTH - 2.0 * pad - rail_width));
    if let Some(fabric) = fabric {
        doc.text(WIDTH - pad, 538.0 + shift, Font::new(13.0, t.ink2).anchor(Anchor::End), &fabric);
    }
    doc.text(pad, 560.0 + shift, Font::new(13.0, t.ink2), &fit(&r.capacity_line(), 13.0, WIDTH - 2.0 * pad));
    // Publication evidence belongs in the full report, not the fixed-height option strip.
    let mut settings: Vec<_> = c.non_default().filter(|s| !DEPLOYMENT.contains(&s.name.as_str())
        && !s.name.starts_with("provenance.") && !s.name.starts_with("qualification.")
        && !(s.name == "pool-tokens" && matches!(s.value.as_deref(), Some("0" | "auto")))
        && !matches!(s.name.as_str(), "supersedes-checkpoint" | "rtx-expert-layers" | "draft-mode" | "draft-length"))
        .collect();
    settings.sort_by_key(|s| chip_priority(s));
    let mut options: Vec<String> = settings.into_iter().map(Setting::chip).collect();
    if let Some(power) = hw.power.as_ref().filter(|power| power.capped()) {
        // Report the longest per-GPU evidence, not a sum of GPU-seconds.
        let capped = power.gpus.iter().map(|gpu| gpu.cap_seconds).fold(0.0, f64::max);
        options.insert(0, format!("POWER-CAPPED {}", seconds(capped)));
    }
    // Both option rows remain available regardless of fabric health evidence.
    let omitted = |items: &[String]| {
        let mut probe = Doc::new(WIDTH, height);
        chips(&mut probe, &t, pad, 572.0 + shift, WIDTH - 2.0 * pad, items, t.series[2]) > 46.0
    };
    let total = options.len();
    while omitted(&options) {
        options.pop();
    }
    if options.len() < total {
        loop {
            let mut shown = options.clone();
            shown.push(format!("+{} more in report", total - options.len()));
            if !omitted(&shown) {
                options = shown;
                break;
            }
            options.pop();
        }
    }
    chips(&mut doc, &t, pad, 572.0 + shift, WIDTH - 2.0 * pad, &options, t.series[2]);
    let b = &r.server.build;
    let mut build = format!("build {}", b.label());
    if let Some(remote) = &b.remote {
        build.push_str(&format!(" · {}", remote.trim_start_matches("https://")));
    }
    let (badge, status) = match baseline {
        Some(b) => (b.quality.badge(), b.quality.status),
        None => {
            // New MC reports retain explicit metadata even when no baseline ran.
            // Do not infer a new label for historical reports without that field.
            let quality = crate::report::Quality {
                core_dtype: r.server.setting("core-original-dtype").and_then(|_| r.server.mc_core_dtype()),
                ..Default::default()
            };
            (quality.badge(), quality.status)
        },
    };
    let color = t.status(status);
    // Include the MC core prefix in the measured width; long badges still fit the cap.
    let width = (text_width(&badge, 14.0) + 36.0).min(520.0);
    doc.text(pad, height - 28.0, Font::new(13.0, t.muted), &fit(&build, 13.0, WIDTH - 2.0 * pad - width - 24.0));
    doc.rect_attrs(WIDTH - pad - width, height - 46.0, width, 34.0, 17.0,
        &format!(r#"fill="{}" stroke="{color}" stroke-width="1.5""#, t.panel2));
    doc.text(WIDTH - pad - width / 2.0, height - 24.0, Font::new(14.0, color).anchor(Anchor::Middle).weight(600),
        &fit(&badge, 14.0, width - 20.0));
    bodies::watermark(&mut doc, &t);
    doc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::{DrafterKind, DrafterLayout, DrafterPlacement, DrafterRank};

    fn text_y(svg: &str, label: &str) -> f64 {
        let text = format!(">{}</text>", super::super::svg::escape(label));
        let node = svg.split("<text ").find(|node| node.contains(&text)).expect(label);
        node.split(" y=\"").nth(1).unwrap().split('"').next().unwrap().parse().unwrap()
    }

    #[test]
    fn drafter_and_fidelity_tier_use_separate_header_rows_and_wrap() {
        let mut report = crate::sample::full_report();
        report.server.drafter = Some(DrafterLayout {
            kind: DrafterKind::Dspark, placement: Some(DrafterPlacement::Whole),
            ranks: vec![DrafterRank::CudaRank(0)], lead: Some(DrafterRank::CudaRank(0)),
            arena_bytes: vec![11_420_000_000], gpu_uuids: Default::default(),
        });
        let fidelity = report.baseline.as_mut().unwrap().quality.checks.iter_mut()
            .find(|check| check.id == "fidelity").unwrap();
        let precision = crate::fidelity_precision::Precision::new(4.0, "exl3-k4", true, "test").unwrap();
        fidelity.metrics.insert("precision".into(), serde_json::to_value(&precision).unwrap());
        let header = header_lines(&report, WIDTH - 112.0);
        assert_eq!(header.len(), 3);
        assert!(header[1].1.starts_with("Drafter:"));
        let svg = card_svg(&report);
        let y: Vec<_> = header.iter().map(|(_, label)| text_y(&svg, label)).collect();
        assert!(y.windows(2).all(|pair| pair[1] - pair[0] >= HEADER_LINE_STEP));
        assert!(text_y(&svg, "C1 CODE DECODE") - y[2] >= HEADER_TO_METRIC);
        assert!(svg.contains(r#"width="1200" height="675""#));
        assert!(crate::render::png::png(&svg, 1.0).is_ok());

        // Long metadata is wrapped, not clipped or drawn over the metric row;
        // the entire body, including the footer, moves by the extra height.
        let long: String = (0..15).map(|i| format!("long-checkpoint-revision-{i:02}-")).collect();
        report.server.configuration.speculator = Some(long.clone());
        let header = header_lines(&report, WIDTH - 112.0);
        assert!(header.len() > 3);
        assert!(header.iter().map(|(_, line)| line.as_str()).collect::<String>().contains(&long));
        assert!(header.iter().all(|(size, line)| text_width(line, *size) <= WIDTH - 112.0));
        let wrapped = card_svg(&report);
        let y: Vec<_> = header.iter().map(|(_, line)| text_y(&wrapped, line)).collect();
        assert!(y.windows(2).all(|pair| pair[1] - pair[0] >= HEADER_LINE_STEP));
        assert!(text_y(&wrapped, "C1 CODE DECODE") - y.last().unwrap() >= HEADER_TO_METRIC);
        let shift = text_y(&wrapped, "C1 CODE DECODE") - text_y(&svg, "C1 CODE DECODE");
        assert!(shift > 0.0);
        assert_eq!(text_y(&wrapped, "8K PREFILL"), text_y(&svg, "8K PREFILL") + shift);
        // The badge/footer stays tied to the new bottom of the canvas.
        let build_y = |svg: &str| -> f64 {
            svg.split("<text ").find(|node| node.contains(">build ")).unwrap()
                .split(" y=\"").nth(1).unwrap().split('"').next().unwrap().parse().unwrap()
        };
        assert_eq!(build_y(&wrapped), build_y(&svg) + shift);
        assert!(wrapped.contains(&format!(r#"width="1200" height="{}""#, HEIGHT + shift)));
        assert!(crate::render::png::png(&wrapped, 1.0).is_ok());
    }
}
