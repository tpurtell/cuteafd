//! Earlier-start coordinator card memory samples parsed from server startup logs (`--card-memory-sample FILE`).
//!
//! One input format (server log `runtime inventory ... phase=PreWeight` plus optional
//! `loaded code reserved beside admission ... pending_bytes=...`), exact `family_id()`
//! matching (no alias table), and one shared sampled-budget helper reused across families.
use cuteafd_loader_placement::placement::planner::{Baseline, Budget, Location, Phase};
use std::collections::BTreeMap;
use std::path::Path;
use std::str::FromStr;
use thiserror::Error;

pub const SUPPORTED_FAMILIES: &[&str] = &[
    "glm54", "ergo", "lfm3", "ling3", "ling33", "nemochonk", "inkling2", "inkling2_mini", "minimax_m3",
];

/// Families whose server logs the program code it has yet to load. Their plan charges it, so a sample without it is refused.
pub fn logs_pending_code(family: &str) -> bool { matches!(family, "glm54" | "ling33") }

#[derive(Debug, Error)]
pub enum CardMemorySampleError {
    #[error("failed to read card memory sample '{origin}': {source}")]
    Read { origin: String, #[source] source: std::io::Error },
    #[error("card memory sample '{origin}' is empty")]
    Empty { origin: String },
    #[error("--card-memory-sample is not supported for family '{family}' (supported: {})", SUPPORTED_FAMILIES.join(", "))]
    UnsupportedFamily { family: String },
    #[error("card memory sample '{origin}' line {line} is malformed: {reason}")]
    InvalidLogLine { origin: String, line: usize, reason: String },
    #[error("card memory sample '{origin}' contains only PostLoad samples and no PreWeight sample before weights")]
    PostLoadOnly { origin: String },
    #[error("card memory sample '{origin}' contains no PreWeight runtime inventory line")]
    MissingSample { origin: String },
    #[error("card memory sample '{origin}' is ambiguous: {reason}")]
    Ambiguous { origin: String, reason: String },
    #[error("card memory sample '{origin}' GPU rank {rank} is invalid: {reason}")]
    InvalidCard { origin: String, rank: usize, reason: String },
    #[error("card memory sample '{origin}' has {sampled} GPU(s), but the plan requests {requested} RTX GPU(s)")]
    CardCountMismatch { origin: String, sampled: usize, requested: usize },
    #[error("card memory sample '{origin}' GPU rank {rank} total_bytes ({sampled}) does not match selected card total_bytes ({selected})")]
    CardTotalMismatch { origin: String, rank: usize, sampled: u64, selected: u64 },
    #[error("card memory sample '{origin}' is from family '{sampled}', not '{planned}'")]
    FamilyMismatch { origin: String, sampled: String, planned: String },
    #[error("card memory sample '{origin}' for family '{family}' is missing 'loaded code reserved beside admission' pending_bytes for device {device}")]
    MissingPendingCode { origin: String, family: String, device: i32 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardMemorySample {
    pub device: i32,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub context_bytes: u64,
    pub pending_code_bytes: Option<u64>,
    pub sms: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardMemorySamples {
    pub origin: String,
    pub family: Option<String>,
    pub gpus: Vec<CardMemorySample>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCardSample {
    pub rank: usize,
    pub device: i32,
    pub physical_bytes: u64,
    pub logical_bytes: u64,
    pub free_bytes: u64,
    pub pending_code_bytes: Option<u64>,
    pub sms: Option<u32>,
}

impl ResolvedCardSample {
    pub fn occupied_bytes(&self) -> u64 { self.physical_bytes.saturating_sub(self.free_bytes) }
    pub fn pending_code(&self) -> u64 { self.pending_code_bytes.unwrap_or(0) }
}

impl CardMemorySamples {
    pub fn from_path_with_origin(path: &Path, origin: impl Into<String>) -> Result<Self, CardMemorySampleError> {
        let origin = origin.into();
        let text = std::fs::read_to_string(path)
            .map_err(|source| CardMemorySampleError::Read { origin: origin.clone(), source })?;
        Self::parse_log(origin, &text)
    }

    pub fn parse_log(origin: impl Into<String>, text: &str) -> Result<Self, CardMemorySampleError> {
        let origin = origin.into();
        if text.trim().is_empty() { return Err(CardMemorySampleError::Empty { origin }); }
        let (mut gpus, mut family, mut saw_post_load) = (Vec::<CardMemorySample>::new(), None::<String>, false);
        let mut pending_by_device = BTreeMap::<i32, u64>::new();

        for (index, raw_segment) in text.split_inclusive('\n').enumerate() {
            let line_no = index + 1;
            let complete = raw_segment.ends_with('\n');
            let cleaned = strip_ansi(raw_segment.trim_end_matches(['\r', '\n']));
            if let Some((_, rest)) = cleaned.split_once("runtime inventory ") {
                let fields = scan_kv_fields(rest);
                // Ignore unrelated prose lines containing "runtime inventory " without phase=,
                // unless the line itself was truncated before newline.
                let Some(phase) = fields.get("phase").map(String::as_str) else {
                    if !complete {
                        return Err(CardMemorySampleError::InvalidLogLine {
                            origin, line: line_no, reason: "truncated line (missing trailing newline)".into(),
                        });
                    }
                    continue;
                };
                if !complete {
                    return Err(CardMemorySampleError::InvalidLogLine {
                        origin, line: line_no, reason: "truncated line (missing trailing newline)".into(),
                    });
                }
                match phase {
                    "PostLoad" => { saw_post_load = true; continue; }
                    "PreWeight" => {}
                    "ExpertModulesPreWeight" => return Err(CardMemorySampleError::Ambiguous {
                        origin, reason: "multi-phase ExpertModulesPreWeight sample is not supported".into(),
                    }),
                    other => return Err(CardMemorySampleError::InvalidLogLine {
                        origin, line: line_no, reason: format!("unsupported runtime inventory phase '{other}'"),
                    }),
                }
                let device: i32 = parse_field(&origin, line_no, &fields, "device")?;
                if gpus.iter().any(|g| g.device == device) {
                    return Err(CardMemorySampleError::Ambiguous { origin, reason: format!("multiple PreWeight samples for device {device}") });
                }
                let total_bytes: u64 = parse_field(&origin, line_no, &fields, "total_bytes")?;
                let free_bytes: u64 = parse_field(&origin, line_no, &fields, "free_bytes")?;
                let context_bytes: u64 = match fields.contains_key("context_bytes") {
                    true => parse_field(&origin, line_no, &fields, "context_bytes")?,
                    false => total_bytes.saturating_sub(free_bytes),
                };
                let sms = fields.contains_key("sms").then(|| parse_field::<u32>(&origin, line_no, &fields, "sms"))
                    .transpose()?.filter(|&n| n > 0);
                record_family(&mut family, &fields, &origin)?;
                validate_card(&origin, gpus.len(), device, total_bytes, free_bytes, context_bytes)?;
                gpus.push(CardMemorySample { device, total_bytes, free_bytes, context_bytes, pending_code_bytes: None, sms });
            } else if let Some((_, rest)) = cleaned.split_once("loaded code reserved beside admission ") {
                if !complete {
                    return Err(CardMemorySampleError::InvalidLogLine {
                        origin, line: line_no, reason: "truncated line (missing trailing newline)".into(),
                    });
                }
                let fields = scan_kv_fields(rest);
                let device: i32 = parse_field(&origin, line_no, &fields, "device")?;
                let pending: u64 = parse_field(&origin, line_no, &fields, "pending_bytes")?;
                record_family(&mut family, &fields, &origin)?;
                if pending_by_device.insert(device, pending).is_some() {
                    return Err(CardMemorySampleError::Ambiguous { origin, reason: format!("multiple loaded-code pending_bytes lines for device {device}") });
                }
            }
        }
        if gpus.is_empty() {
            return Err(if saw_post_load { CardMemorySampleError::PostLoadOnly { origin } } else { CardMemorySampleError::MissingSample { origin } });
        }
        for (device, pending) in pending_by_device {
            let Some((rank, gpu)) = gpus.iter_mut().enumerate().find(|(_, g)| g.device == device) else {
                return Err(CardMemorySampleError::Ambiguous { origin, reason: format!("pending_bytes for device {device} has no matching PreWeight sample") });
            };
            if pending > gpu.total_bytes {
                return Err(CardMemorySampleError::InvalidCard { origin, rank, reason: format!("pending_code_bytes ({pending}) exceeds total_bytes ({})", gpu.total_bytes) });
            }
            gpu.pending_code_bytes = Some(pending);
        }
        Ok(Self { origin, family, gpus })
    }

    pub fn check_selected_totals(&self, selected_totals: &[u64]) -> Result<(), CardMemorySampleError> {
        if self.gpus.len() != selected_totals.len() {
            return Err(CardMemorySampleError::CardCountMismatch {
                origin: self.origin.clone(), sampled: self.gpus.len(), requested: selected_totals.len(),
            });
        }
        for (rank, (gpu, &selected)) in self.gpus.iter().zip(selected_totals).enumerate() {
            if gpu.total_bytes != selected {
                return Err(CardMemorySampleError::CardTotalMismatch {
                    origin: self.origin.clone(), rank, sampled: gpu.total_bytes, selected,
                });
            }
        }
        Ok(())
    }

    pub fn warning_line(&self) -> String {
        let totals = self.gpus.iter().map(|g| g.total_bytes.to_string()).collect::<Vec<_>>().join(", ");
        let family = self.family.as_deref().unwrap_or("not recorded");
        format!("valid only for the same build, card and settings; total {totals}, family {family}")
    }

    pub fn summary_line(&self, resolved: &[ResolvedCardSample]) -> String {
        let cards = resolved.iter().map(|c| match c.pending_code_bytes {
            Some(p) => format!("rtx{} free={}B used={}B pending_code={p}B", c.rank, c.free_bytes, c.occupied_bytes()),
            None => format!("rtx{} free={}B used={}B", c.rank, c.free_bytes, c.occupied_bytes()),
        }).collect::<Vec<_>>().join("; ");
        format!("measured from {} ({}): {cards}", self.origin, self.warning_line())
    }
}

pub fn resolve_for_family(samples: &CardMemorySamples, family: &str, rtx_caps: &[u64])
    -> Result<Vec<ResolvedCardSample>, CardMemorySampleError> {
    if !SUPPORTED_FAMILIES.contains(&family) {
        return Err(CardMemorySampleError::UnsupportedFamily { family: family.to_owned() });
    }
    if samples.gpus.len() != rtx_caps.len() {
        return Err(CardMemorySampleError::CardCountMismatch { origin: samples.origin.clone(), sampled: samples.gpus.len(), requested: rtx_caps.len() });
    }
    if let Some(sampled) = &samples.family {
        if sampled != family {
            return Err(CardMemorySampleError::FamilyMismatch { origin: samples.origin.clone(), sampled: sampled.clone(), planned: family.to_owned() });
        }
    }
    samples.gpus.iter().zip(rtx_caps).enumerate().map(|(rank, (gpu, &cap))| {
        if logs_pending_code(family) && gpu.pending_code_bytes.is_none() {
            return Err(CardMemorySampleError::MissingPendingCode { origin: samples.origin.clone(), family: family.to_owned(), device: gpu.device });
        }
        Ok(ResolvedCardSample {
            rank, device: gpu.device, physical_bytes: gpu.total_bytes, logical_bytes: cap.min(gpu.total_bytes),
            free_bytes: gpu.free_bytes, pending_code_bytes: gpu.pending_code_bytes, sms: gpu.sms,
        })
    }).collect()
}

/// Shared coordinator budget built from a resolved pre-weight card sample.
pub fn sampled_coordinator_budget(rank: usize, card: &ResolvedCardSample, headroom: u64, source: impl Into<String>) -> Budget {
    Budget {
        id: format!("rtx{rank}"),
        locations: vec![Location::coordinator(rank as u8)],
        physical_bytes: card.physical_bytes,
        logical_bytes: card.logical_bytes,
        headroom,
        baseline: Baseline::Sampled { free: card.free_bytes, phase: Phase::Load, source: source.into() },
    }
}

fn record_family(family: &mut Option<String>, fields: &BTreeMap<String, String>, origin: &str) -> Result<(), CardMemorySampleError> {
    if let Some(fam) = fields.get("family").filter(|s| !s.is_empty()) {
        if let Some(existing) = family.as_deref() {
            if existing != fam {
                return Err(CardMemorySampleError::Ambiguous {
                    origin: origin.to_owned(),
                    reason: format!("conflicting families '{existing}' and '{fam}'"),
                });
            }
        } else {
            *family = Some(fam.clone());
        }
    }
    Ok(())
}

fn validate_card(origin: &str, rank: usize, device: i32, total: u64, free: u64, context: u64) -> Result<(), CardMemorySampleError> {
    let invalid = |reason: String| CardMemorySampleError::InvalidCard { origin: origin.to_owned(), rank, reason };
    if device < 0 { return Err(invalid(format!("device ordinal ({device}) must be non-negative"))); }
    if total == 0 { return Err(invalid("total_bytes must be positive".into())); }
    if free > total { return Err(invalid(format!("free_bytes ({free}) exceeds total_bytes ({total})"))); }
    if context > total - free { return Err(invalid(format!("context_bytes ({context}) exceeds occupied bytes ({})", total - free))); }
    Ok(())
}

fn strip_ansi(line: &str) -> String {
    let (mut out, mut chars) = (String::with_capacity(line.len()), line.chars().peekable());
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() { if ('@'..='~').contains(&next) { break; } }
        } else { out.push(c); }
    }
    out
}

fn scan_kv_fields(input: &str) -> BTreeMap<String, String> {
    let (mut fields, bytes, mut i) = (BTreeMap::new(), input.as_bytes(), 0);
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        let key_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' { i += 1; }
        if i >= bytes.len() || bytes[i] != b'=' {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() { i += 1; }
            continue;
        }
        let key = &input[key_start..i];
        i += 1;
        let value = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut val = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() { i += 1; }
                val.push(bytes[i] as char);
                i += 1;
            }
            if i < bytes.len() { i += 1; }
            val
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() { i += 1; }
            input[start..i].to_owned()
        };
        if !key.is_empty() { fields.insert(key.to_owned(), value); }
    }
    fields
}

fn parse_field<T: FromStr>(origin: &str, line: usize, fields: &BTreeMap<String, String>, key: &str) -> Result<T, CardMemorySampleError> {
    let raw = fields.get(key).ok_or_else(|| CardMemorySampleError::InvalidLogLine {
        origin: origin.to_owned(), line, reason: format!("missing '{key}'"),
    })?;
    raw.parse().map_err(|_| CardMemorySampleError::InvalidLogLine {
        origin: origin.to_owned(), line, reason: format!("invalid '{key}={raw}'"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_37012_excerpt_and_synthetic_family_samples_parse_and_check_totals() {
        const GPU0_TOTAL: u64 = 101_973_491_712;
        const GPU1_TOTAL: u64 = 101_970_345_984;
        const FREE: u64 = 101_292_703_744;
        // Real #37012 GLM-5.4 startup log lines (pre-family-field runtime inventory + loaded code reserved).
        let real_37012 = concat!(
            "2026-12-26T03:41:21.637519Z  INFO cuteafd_daemon_shared::shared::inventory: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage=\"after context and program modules, before weights\"\n",
            "2026-12-26T03:41:21.637572Z  INFO cuteafd_daemon_shared::shared::inventory: loaded code reserved beside admission device=0 family=\"glm54\" experts=\"fitq2\" loaded_code_bytes=117440512 untracked_bytes=680787968 basis=Formula pending_bytes=71303168\n",
            "2026-12-26T03:49:58.968916Z  INFO cuteafd_daemon_shared::shared::inventory: runtime inventory device=0 total_bytes=101973491712 free_bytes=493092864 context_bytes=773677716 module_bytes=0 sms=188 arch=sm_120 driver=13.2 phase=PostLoad stage=\"after retained weights and execution workspace\"\n",
        );
        let parsed_37012 = CardMemorySamples::parse_log("/host/real-37012/coordinator.log", real_37012).unwrap();
        assert_eq!(parsed_37012.family.as_deref(), Some("glm54"));
        assert!(parsed_37012.check_selected_totals(&[GPU0_TOTAL]).is_ok());
        let wrong_card = parsed_37012.check_selected_totals(&[GPU1_TOTAL]).unwrap_err();
        assert!(matches!(wrong_card, CardMemorySampleError::CardTotalMismatch { rank: 0, sampled: GPU0_TOTAL, selected: GPU1_TOTAL, .. }), "{wrong_card}");
        assert!(wrong_card.to_string().contains("/host/real-37012/coordinator.log")
            && wrong_card.to_string().contains(&GPU0_TOTAL.to_string())
            && wrong_card.to_string().contains(&GPU1_TOTAL.to_string()), "{wrong_card}");
        let resolved_37012 = resolve_for_family(&parsed_37012, "glm54", &[GPU0_TOTAL]).unwrap();
        assert_eq!((resolved_37012[0].physical_bytes, resolved_37012[0].logical_bytes, resolved_37012[0].free_bytes, resolved_37012[0].pending_code_bytes),
            (GPU0_TOTAL, GPU0_TOTAL, FREE, Some(71_303_168)));

        // Synthetic per-family parser coverage (real tracing emitter coupling lives in cuteafd-daemon-shared).
        for &family in SUPPORTED_FAMILIES {
            let mut log = format!(
                "2026-12-26T04:00:00Z INFO inv: {family} runtime inventory prose without phase is ignored\n\
                 2026-12-26T04:00:01Z INFO inv: runtime inventory device=0 family=\"{family}\" total_bytes={GPU0_TOTAL} free_bytes={FREE} context_bytes=680787968 sms=188 phase=PreWeight\n"
            );
            let expected_pending = logs_pending_code(family).then_some(71_303_168);
            if let Some(pending) = expected_pending {
                log.push_str(&format!("2026-12-26T04:00:01Z INFO inv: loaded code reserved beside admission device=0 family=\"{family}\" pending_bytes={pending}\n"));
            }
            let parsed = CardMemorySamples::parse_log("/host/logs/coordinator.log", &log).unwrap();
            let resolved = resolve_for_family(&parsed, family, &[GPU0_TOTAL]).unwrap();
            assert_eq!((resolved[0].physical_bytes, resolved[0].logical_bytes, resolved[0].free_bytes, resolved[0].pending_code_bytes),
                (GPU0_TOTAL, GPU0_TOTAL, FREE, expected_pending), "{family}");
            let summary = parsed.summary_line(&resolved);
            assert!(summary.contains("/host/logs/coordinator.log")
                && summary.contains(&format!("valid only for the same build, card and settings; total {GPU0_TOTAL}, family {family}")), "{summary}");
            let other = if family == "glm54" { "ergo" } else { "glm54" };
            assert!(matches!(resolve_for_family(&parsed, other, &[GPU0_TOTAL]), Err(CardMemorySampleError::FamilyMismatch { .. })));
        }
    }

    #[test]
    fn fail_closed_on_loaded_code_family_mismatch_truncated_line_and_missing_samples() {
        // Legacy log with no family on either line emits "family not recorded".
        let legacy_no_family = "2026-12-26T03:41:21Z INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 sms=188 arch=sm_120 driver=13.2 phase=PreWeight\n";
        let parsed_legacy = CardMemorySamples::parse_log("host.log", legacy_no_family).unwrap();
        assert_eq!(parsed_legacy.family, None);
        assert_eq!(parsed_legacy.warning_line(), "valid only for the same build, card and settings; total 101973491712, family not recorded");
        assert!(resolve_for_family(&parsed_legacy, "ergo", &[101_973_491_712]).is_ok());

        // Legacy logs whose PreWeight line omitted family= still record family= from loaded code reserved,
        // rejecting Hy4-flash and Qwen4 logs when planning GLM-5.4.
        let hy4_flash = concat!(
            "2026-12-26T03:41:21Z INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 sms=188 phase=PreWeight\n",
            "2026-12-26T03:41:21Z INFO hy4: Hy4-flash loaded code reserved beside admission device=0 family=\"hy4_flash\" loaded_code_bytes=117440512 untracked_bytes=680787968 basis=Formula pending_bytes=71303168\n",
        );
        let qwen4 = concat!(
            "2026-12-26T03:41:21Z INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 sms=188 phase=PreWeight\n",
            "2026-12-26T03:41:21Z INFO inv: loaded code reserved beside admission device=0 family=\"qwen4\" experts=\"exl3\" loaded_code_bytes=117440512 untracked_bytes=680787968 basis=Formula pending_bytes=71303168\n",
        );
        for (expected_fam, log) in [("hy4_flash", hy4_flash), ("qwen4", qwen4)] {
            let parsed = CardMemorySamples::parse_log("other.log", log).unwrap();
            assert_eq!(parsed.family.as_deref(), Some(expected_fam));
            let err = resolve_for_family(&parsed, "glm54", &[101_973_491_712]).unwrap_err();
            assert!(matches!(err, CardMemorySampleError::FamilyMismatch { ref sampled, ref planned, .. }
                if sampled == expected_fam && planned == "glm54"), "{err}");
        }

        // Conflicting family between PreWeight and loaded code reserved fails closed as ambiguous.
        let conflicting = concat!(
            "runtime inventory device=0 family=\"ergo\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight\n",
            "loaded code reserved beside admission device=0 family=\"glm54\" pending_bytes=71303168\n",
        );
        assert!(matches!(CardMemorySamples::parse_log("conflict.log", conflicting), Err(CardMemorySampleError::Ambiguous { .. })));

        // Truncated lines (missing trailing newline) are refused so mid-integer cutoffs never parse.
        let truncated_pending = concat!(
            "runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight\n",
            "loaded code reserved beside admission device=0 family=\"glm54\" pending_bytes=713",
        );
        let err = CardMemorySamples::parse_log("cut.log", truncated_pending).unwrap_err();
        assert!(matches!(err, CardMemorySampleError::InvalidLogLine { line: 2, .. }) && err.to_string().contains("truncated"), "{err}");
        let truncated_inventory = "runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight";
        assert!(matches!(CardMemorySamples::parse_log("cut.log", truncated_inventory), Err(CardMemorySampleError::InvalidLogLine { line: 1, .. })));
        let truncated_before_phase = "runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101";
        assert!(matches!(CardMemorySamples::parse_log("cut.log", truncated_before_phase), Err(CardMemorySampleError::InvalidLogLine { line: 1, .. })));
        // An unrelated trailing line without newline after complete sample lines is ignored.
        let complete_with_trailing_other = concat!(
            "runtime inventory device=0 family=\"ergo\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight\n",
            "2026-12-26T03:42:00Z INFO server: loading weights",
        );
        assert!(CardMemorySamples::parse_log("ok.log", complete_with_trailing_other).is_ok());

        for unsupported in ["mimo_v2", "mistral_large4", "qwen3_5", "glm5", "deepseek_v41"] {
            let err = resolve_for_family(&parsed_legacy, unsupported, &[101_973_491_712]).unwrap_err();
            assert!(matches!(err, CardMemorySampleError::UnsupportedFamily { .. }) && err.to_string().contains(unsupported));
        }
        let no_pending = CardMemorySamples::parse_log("host.log",
            "runtime inventory device=0 family=\"glm54\" total_bytes=101973491712 free_bytes=101292703744 phase=PreWeight\n").unwrap();
        assert!(matches!(resolve_for_family(&no_pending, "glm54", &[101_973_491_712]), Err(CardMemorySampleError::MissingPendingCode { .. })));
        assert!(matches!(CardMemorySamples::parse_log("a", "  "), Err(CardMemorySampleError::Empty { .. })));
        assert!(matches!(CardMemorySamples::parse_log("a", "runtime inventory prose without phase\n"), Err(CardMemorySampleError::MissingSample { .. })));
        assert!(matches!(CardMemorySamples::parse_log("a", "runtime inventory device=0 total_bytes=100 free_bytes=50 phase=PostLoad\n"), Err(CardMemorySampleError::PostLoadOnly { .. })));
        assert!(matches!(CardMemorySamples::parse_log("a",
            "runtime inventory device=0 total_bytes=100 free_bytes=50 phase=PreWeight\nruntime inventory device=0 total_bytes=100 free_bytes=40 phase=PreWeight\n"),
            Err(CardMemorySampleError::Ambiguous { .. })));
        assert!(matches!(resolve_for_family(&parsed_legacy, "ergo", &[101_973_491_712, 101_973_491_712]), Err(CardMemorySampleError::CardCountMismatch { .. })));
    }
}
