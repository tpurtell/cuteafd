//! Earlier-start coordinator card memory samples for offline planning (`--dry-run` / `cuteafd plan --layout`).
//!
//! Live servers sample each coordinator GPU after loading CUDA context and program modules,
//! before weights (`RuntimeInventory::measure(..., PreWeight)` + `pending_code`), whereas
//! offline dry runs normally estimate those bytes from architecture/program tables
//! (`ArchContext`, `loaded_code_allowance`). This module parses an earlier start's startup
//! log or structured JSON memory record so dry runs can plan with the exact same measured
//! card baseline and pending code as the live server, and fails closed on missing, unreadable,
//! ambiguous, post-load-only, or mismatched samples.
use cuteafd_loader_placement::placement::inventory::{ArchContext, CodeAllowance};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use thiserror::Error;

const MIB: f64 = (1u64 << 20) as f64;

/// Typed errors for loading, parsing, and validating earlier-start card memory samples.
#[derive(Debug, Error)]
pub enum CardMemorySampleError {
    #[error("failed to read card memory sample '{}': {source}", path.display())]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("card memory sample '{origin}' is empty")]
    Empty { origin: String },
    #[error("card memory sample '{origin}' is not valid JSON: {reason}")]
    InvalidJson { origin: String, reason: String },
    #[error("card memory sample '{origin}' line {line} is malformed: {reason}")]
    InvalidLogLine {
        origin: String,
        line: usize,
        reason: String,
    },
    #[error("card memory sample '{origin}' contains only PostLoad samples and no PreWeight sample before weights")]
    PostLoadOnly { origin: String },
    #[error("card memory sample '{origin}' contains no PreWeight runtime inventory or placement inventory record")]
    MissingSample { origin: String },
    #[error("card memory sample '{origin}' is ambiguous: {reason}")]
    Ambiguous { origin: String, reason: String },
    #[error("card memory sample '{origin}' GPU rank {rank} is invalid: {reason}")]
    InvalidCard {
        origin: String,
        rank: usize,
        reason: String,
    },
    #[error("card memory sample '{origin}' has {sampled} GPU(s), but the plan requests {requested} RTX GPU(s)")]
    CardCountMismatch {
        origin: String,
        sampled: usize,
        requested: usize,
    },
    #[error("card memory sample '{origin}' is from family '{sampled}', not '{planned}'")]
    FamilyMismatch {
        origin: String,
        sampled: String,
        planned: String,
    },
}

/// One coordinator GPU's pre-weight memory sample from an earlier start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemorySample {
    /// Physical CUDA device ordinal from the earlier start, when recorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<i32>,
    /// Physical CUDA-reported total memory in bytes (`total_bytes`).
    pub total_bytes: u64,
    /// Pre-weight CUDA-reported free memory in bytes (`free_bytes`).
    pub free_bytes: u64,
    /// Pre-weight untracked occupancy (`context_bytes`; defaults to `total_bytes - free_bytes`).
    pub context_bytes: u64,
    /// Program module bytes measured during the pre-weight window (`module_bytes`).
    pub module_bytes: u64,
    /// Pending unloaded program/library code bytes recorded beside admission, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_code_bytes: Option<u64>,
    /// Sampled streaming multiprocessor count, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sms: Option<u32>,
    /// Sampled GPU architecture (e.g. `"sm_120"`), when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Sampled driver version string, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
}

impl CardMemorySample {
    /// Validate internal byte invariants of a single card sample.
    pub fn validate(&self, origin: &str, rank: usize) -> Result<(), CardMemorySampleError> {
        let invalid = |reason: String| CardMemorySampleError::InvalidCard {
            origin: origin.to_owned(),
            rank,
            reason,
        };
        if self.total_bytes == 0 {
            return Err(invalid("total_bytes must be positive".into()));
        }
        if self.free_bytes > self.total_bytes {
            return Err(invalid(format!(
                "free_bytes ({}) exceeds total_bytes ({})",
                self.free_bytes, self.total_bytes
            )));
        }
        let occupied = self.total_bytes - self.free_bytes;
        if self.context_bytes > occupied {
            return Err(invalid(format!(
                "context_bytes ({}) exceeds occupied bytes total_bytes - free_bytes ({occupied})",
                self.context_bytes
            )));
        }
        if self.module_bytes > self.total_bytes {
            return Err(invalid(format!(
                "module_bytes ({}) exceeds total_bytes ({})",
                self.module_bytes, self.total_bytes
            )));
        }
        if let Some(pending) = self.pending_code_bytes {
            if pending > self.total_bytes {
                return Err(invalid(format!(
                    "pending_code_bytes ({pending}) exceeds total_bytes ({})",
                    self.total_bytes
                )));
            }
        }
        if let Some(device) = self.device {
            if device < 0 {
                return Err(invalid(format!("device ordinal ({device}) must be non-negative")));
            }
        }
        Ok(())
    }

    /// Bytes occupied on the card at the pre-weight sample (`total_bytes - free_bytes`).
    pub fn occupied_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.free_bytes)
    }
}

/// Parsed coordinator card samples from one earlier start's log or JSON memory record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemorySamples {
    /// Display origin (path or caller label).
    pub origin: String,
    /// Input record format (`runtime-inventory-log`, `placement-inventory-log`, `json-record`).
    pub format: String,
    /// Family tag recorded in the sample, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// Coordinator cards in logical rank order (`rtx0`, `rtx1`).
    pub gpus: Vec<CardMemorySample>,
}

/// Rank-bound resolved card sample combining an earlier start's measurement with any active cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCardSample {
    pub rank: usize,
    pub origin: String,
    pub device: Option<i32>,
    /// Physical CUDA total bytes from the earlier start.
    pub physical_bytes: u64,
    /// Logical card limit (`min(configured cap, physical_bytes)`).
    pub limit_bytes: u64,
    /// Sampled pre-weight CUDA free bytes (against `physical_bytes`).
    pub free_bytes: u64,
    /// Sampled pre-weight occupied bytes (`physical_bytes - free_bytes`).
    pub occupied_bytes: u64,
    /// Sampled untracked context+module bytes (`context_bytes`).
    pub context_bytes: u64,
    /// Sampled pre-weight loaded module bytes (`module_bytes`).
    pub module_bytes: u64,
    /// Explicit pending unloaded code bytes from the earlier start, when recorded.
    pub pending_code_bytes: Option<u64>,
    /// Sampled SM count, when recorded.
    pub sms: Option<u32>,
    /// Sampled GPU arch (defaults to `"sm_120"` when omitted).
    pub arch: String,
    /// Sampled driver version, when recorded.
    pub driver: Option<String>,
}

impl ResolvedCardSample {
    /// Matching architecture entry for pending-code calculation.
    pub fn arch_context(&self) -> &'static ArchContext {
        ArchContext::for_device(&self.arch, self.physical_bytes)
    }

    /// Pending unloaded code bytes for families whose live startup calls `pending_code` or
    /// `loaded_code_allowance(...).pending(untracked, arch.context_bytes)`: prefers the
    /// explicit `pending_bytes` recorded by the earlier start, otherwise evaluates the exact
    /// same `CodeAllowance::pending` formula against `context_bytes`.
    pub fn resolve_pending_code(&self, allowance: CodeAllowance, arch_context_bytes: u64) -> u64 {
        self.pending_code_bytes
            .unwrap_or_else(|| allowance.pending(self.context_bytes, arch_context_bytes))
    }

    /// Pending code bytes for families whose live startup preloads all modules inside the
    /// `PreWeight` window and reserves zero pending code unless explicitly recorded.
    pub fn pending_or_zero(&self) -> u64 {
        self.pending_code_bytes.unwrap_or(0)
    }

    /// Effective free bytes inside `limit_bytes` (`limit_bytes - occupied_bytes`), for
    /// families whose `Baseline::Measured { free_bytes }` subtracts from `capacity_bytes = limit_bytes`.
    pub fn effective_free_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.occupied_bytes)
    }

    /// Build a reporting entry for this resolved card and its resolved pending code.
    pub fn device_report(&self, pending_code_bytes: u64) -> CardMemoryDeviceReport {
        CardMemoryDeviceReport {
            rank: self.rank,
            device: self.device,
            physical_bytes: self.physical_bytes,
            limit_bytes: self.limit_bytes,
            free_bytes: self.free_bytes,
            occupied_bytes: self.occupied_bytes,
            pending_code_bytes,
        }
    }
}

/// Which source supplied coordinator pre-weight card memory and program code to a dry run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardMemorySourceKind {
    /// Offline tables (`ArchContext`, `loaded_code_allowance` / `ProgramSet`).
    Planned,
    /// Pre-weight card sample recorded by an earlier start (`--card-memory-sample`).
    Measured,
}

impl fmt::Display for CardMemorySourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Planned => "planned",
            Self::Measured => "measured",
        })
    }
}

/// Per-coordinator-GPU pre-weight baseline and pending code used by a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemoryDeviceReport {
    pub rank: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<i32>,
    pub physical_bytes: u64,
    pub limit_bytes: u64,
    pub free_bytes: u64,
    pub occupied_bytes: u64,
    pub pending_code_bytes: u64,
}

/// Explicit provenance for coordinator pre-weight card memory in dry runs and plan reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardMemoryReport {
    pub source: CardMemorySourceKind,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    pub gpus: Vec<CardMemoryDeviceReport>,
}

impl CardMemoryReport {
    /// Build a report for offline planned tables (`ArchContext` + program code allowance).
    pub fn planned(gpus: Vec<CardMemoryDeviceReport>) -> Self {
        Self {
            source: CardMemorySourceKind::Planned,
            detail: "planned tables (ArchContext + program code)".into(),
            origin: None,
            format: None,
            gpus,
        }
    }

    /// Build a report for measured pre-weight card samples from an earlier start.
    pub fn measured(samples: &CardMemorySamples, gpus: Vec<CardMemoryDeviceReport>) -> Self {
        Self {
            source: CardMemorySourceKind::Measured,
            detail: format!(
                "measured from earlier start ({}, {})",
                samples.origin, samples.format
            ),
            origin: Some(samples.origin.clone()),
            format: Some(samples.format.clone()),
            gpus,
        }
    }

    /// One-line human-readable summary naming the source and per-card bytes.
    pub fn summary_line(&self) -> String {
        let cards = self
            .gpus
            .iter()
            .map(|gpu| {
                let ord = gpu
                    .device
                    .map_or_else(String::new, |device| format!(" (cuda:{device})"));
                format!(
                    "rtx{}{ord}: {} B ({:.2} MiB) in use, free {} / {} B, pending code {} B ({:.2} MiB)",
                    gpu.rank,
                    gpu.occupied_bytes,
                    gpu.occupied_bytes as f64 / MIB,
                    gpu.free_bytes,
                    gpu.physical_bytes,
                    gpu.pending_code_bytes,
                    gpu.pending_code_bytes as f64 / MIB,
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        if cards.is_empty() {
            format!("{} ({})", self.source, self.detail)
        } else {
            format!("{} ({}): {cards}", self.source, self.detail)
        }
    }
}

/// Normalize family / program-family identifiers when validating sample provenance against
/// the planned checkpoint family.
pub fn family_matches(sample_family: &str, plan_family: &str) -> bool {
    let sample = sample_family.trim().to_ascii_lowercase();
    let planned = plan_family.trim().to_ascii_lowercase();
    if sample == planned {
        return true;
    }
    let canonical = |name: &str| -> &'static str {
        if name == "glm54" {
            "glm54"
        } else if name == "kimik3" || name == "kimi_k3" {
            "kimi_k3"
        } else if name == "deepseek_v4" || name.starts_with("dsv4") {
            "deepseek_v4"
        } else if name == "deepseek_v41" || name == "v41" {
            "deepseek_v41"
        } else if name == "qwen4moe" || name == "qwen4_moe" {
            "qwen4_moe"
        } else if name == "qwen4" || name == "qwen42" {
            "qwen4"
        } else if name == "qwen3_5" || name == "qwen35" {
            "qwen3_5"
        } else if name == "glm5_flash" || name.starts_with("glmf") {
            "glm5_flash"
        } else if name == "mistral_large4" || name == "ml4" || name == "ml42" {
            "mistral_large4"
        } else if name == "glm5" || name == "glm" || name == "glm2" {
            "glm5"
        } else if name == "mimo_v2" || name.starts_with("mimo") {
            "mimo_v2"
        } else if name == "muse_spark" || name == "muse" || name == "muse2" {
            "muse_spark"
        } else if name == "muse_glimmer" || name == "glimmer" {
            "muse_glimmer"
        } else if name == "minimax_m3" || name == "minimax" {
            "minimax_m3"
        } else if name == "hy4_flash" {
            "hy4_flash"
        } else if name == "hy4" {
            "hy4"
        } else if name == "inkling2_mini" {
            "inkling2_mini"
        } else if name == "inkling2" {
            "inkling2"
        } else if name == "ernie55_flash" {
            "ernie55_flash"
        } else if name == "ergo" || name.starts_with("ergo_") {
            "ergo"
        } else if name == "lfm3" {
            "lfm3"
        } else if name == "ling3" {
            "ling3"
        } else if name == "nemochonk" {
            "nemochonk"
        } else if name == "step5" || name == "step52" {
            "step5"
        } else {
            ""
        }
    };
    let s = canonical(&sample);
    let p = canonical(&planned);
    if !s.is_empty() && s == p {
        return true;
    }
    // GLM 5.3 and Mistral Large 4 share the `glm`/`glm2` program family name in pending_code logs.
    matches!(
        (sample.as_str(), planned.as_str()),
        ("glm" | "glm2", "mistral_large4") | ("mistral_large4", "glm" | "glm2")
    )
}

fn is_post_load_family(family: &str) -> bool {
    family.ends_with("-serving-loaded")
}

impl CardMemorySamples {
    /// Load and parse a card memory sample from a startup log file or JSON memory record.
    pub fn from_path(path: &Path) -> Result<Self, CardMemorySampleError> {
        let text = std::fs::read_to_string(path).map_err(|source| CardMemorySampleError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_str(path.display().to_string(), &text)
    }

    /// Parse card memory samples from a startup log or structured JSON memory record.
    pub fn parse_str(origin: impl Into<String>, text: &str) -> Result<Self, CardMemorySampleError> {
        let origin = origin.into();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(CardMemorySampleError::Empty { origin });
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Self::parse_json(origin, trimmed);
        }
        Self::parse_log(origin, text)
    }

    /// Validate sample count and family tag and resolve against configured per-rank caps.
    pub fn resolve(
        &self,
        family: &str,
        rtx_caps: &[u64],
    ) -> Result<Vec<ResolvedCardSample>, CardMemorySampleError> {
        if self.gpus.len() != rtx_caps.len() {
            return Err(CardMemorySampleError::CardCountMismatch {
                origin: self.origin.clone(),
                sampled: self.gpus.len(),
                requested: rtx_caps.len(),
            });
        }
        if let Some(sampled) = &self.family {
            if !family_matches(sampled, family) {
                return Err(CardMemorySampleError::FamilyMismatch {
                    origin: self.origin.clone(),
                    sampled: sampled.clone(),
                    planned: family.to_owned(),
                });
            }
        }
        self.gpus
            .iter()
            .zip(rtx_caps)
            .enumerate()
            .map(|(rank, (gpu, &cap))| {
                gpu.validate(&self.origin, rank)?;
                let limit_bytes = if cap > 0 {
                    cap.min(gpu.total_bytes)
                } else {
                    gpu.total_bytes
                };
                Ok(ResolvedCardSample {
                    rank,
                    origin: self.origin.clone(),
                    device: gpu.device,
                    physical_bytes: gpu.total_bytes,
                    limit_bytes,
                    free_bytes: gpu.free_bytes,
                    occupied_bytes: gpu.occupied_bytes(),
                    context_bytes: gpu.context_bytes,
                    module_bytes: gpu.module_bytes,
                    pending_code_bytes: gpu.pending_code_bytes,
                    sms: gpu.sms,
                    arch: gpu.arch.clone().unwrap_or_else(|| "sm_120".into()),
                    driver: gpu.driver.clone(),
                })
            })
            .collect()
    }

    fn parse_json(origin: String, text: &str) -> Result<Self, CardMemorySampleError> {
        let value: Value =
            serde_json::from_str(text).map_err(|error| CardMemorySampleError::InvalidJson {
                origin: origin.clone(),
                reason: error.to_string(),
            })?;
        Self::from_json_value(origin, "json-record", &value)
    }

    fn from_json_value(
        origin: String,
        format: &str,
        value: &Value,
    ) -> Result<Self, CardMemorySampleError> {
        let invalid = |reason: String| CardMemorySampleError::InvalidJson {
            origin: origin.clone(),
            reason,
        };
        // Unwrap `{"memory_reconciliation_provenance": {...}}` when supplied directly.
        let root = value
            .as_object()
            .and_then(|map| map.get("memory_reconciliation_provenance"))
            .unwrap_or(value);
        if let Some(obj) = root.as_object() {
            if let Some(phase) = obj.get("phase").and_then(Value::as_str) {
                if phase == "PostLoad" {
                    return Err(CardMemorySampleError::PostLoadOnly { origin });
                }
                if !matches!(phase, "PreWeight" | "ExpertModulesPreWeight") {
                    return Err(invalid(format!("unsupported phase '{phase}'")));
                }
            }
            if let Some(stage) = obj.get("stage").and_then(Value::as_str) {
                if matches!(stage, "ready" | "failure" | "coordinator" | "expertd") {
                    return Err(invalid(format!(
                        "memory ledger record (stage '{stage}') is not a pre-weight card memory sample"
                    )));
                }
            }
        }
        let family = root
            .as_object()
            .and_then(|obj| obj.get("family"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(fam) = &family {
            if is_post_load_family(fam) {
                return Err(CardMemorySampleError::PostLoadOnly { origin });
            }
        }
        let entries: Vec<&Value> = if let Some(arr) = root.as_array() {
            arr.iter().collect()
        } else if let Some(obj) = root.as_object() {
            if let Some(gpus) = obj.get("gpus") {
                gpus.as_array()
                    .ok_or_else(|| invalid("'gpus' must be a JSON array".into()))?
                    .iter()
                    .collect()
            } else if let Some(devices) = obj.get("devices") {
                devices
                    .as_array()
                    .ok_or_else(|| invalid("'devices' must be a JSON array".into()))?
                    .iter()
                    .collect()
            } else if obj.contains_key("total_bytes") || obj.contains_key("sample") {
                vec![root]
            } else {
                return Err(invalid(
                    "expected a JSON object with 'gpus' (or 'devices' / 'total_bytes') or a JSON array of GPU samples".into(),
                ));
            }
        } else {
            return Err(invalid("expected a JSON object or array".into()));
        };
        if entries.is_empty() {
            return Err(invalid("GPU sample list is empty".into()));
        }
        let mut gpus = Vec::with_capacity(entries.len());
        for (rank, entry) in entries.iter().enumerate() {
            let gpu = parse_json_gpu(&origin, rank, entry)?;
            gpu.validate(&origin, rank)?;
            gpus.push(gpu);
        }
        Ok(Self {
            origin,
            format: format.into(),
            family,
            gpus,
        })
    }

    fn parse_log(origin: String, text: &str) -> Result<Self, CardMemorySampleError> {
        let mut pre_weight: Vec<CardMemorySample> = Vec::new();
        let mut expert_phase_devices: Vec<i32> = Vec::new();
        let mut saw_expert_phase = false;
        let mut saw_post_load = false;
        let mut pending_by_device: BTreeMap<i32, (u64, Option<String>)> = BTreeMap::new();
        let mut placement_records: Vec<CardMemorySamples> = Vec::new();

        for (index, raw_line) in text.lines().enumerate() {
            let line_no = index + 1;
            let cleaned = strip_ansi(raw_line);
            let line = cleaned.as_str();

            if let Some(rest) = find_after_marker(line, "runtime inventory ") {
                let fields = parse_kv_fields(&origin, line_no, rest)?;
                let phase = fields.get("phase").map(String::as_str).ok_or_else(|| {
                    CardMemorySampleError::InvalidLogLine {
                        origin: origin.clone(),
                        line: line_no,
                        reason: "runtime inventory line missing 'phase'".into(),
                    }
                })?;
                if phase == "PostLoad" {
                    saw_post_load = true;
                    continue;
                }
                let device = parse_required_i32(&origin, line_no, &fields, "device")?;
                let total_bytes = parse_required_u64(&origin, line_no, &fields, "total_bytes")?;
                let free_bytes = parse_required_u64(&origin, line_no, &fields, "free_bytes")?;
                let context_bytes = match fields.get("context_bytes") {
                    Some(_) => parse_required_u64(&origin, line_no, &fields, "context_bytes")?,
                    None => total_bytes.saturating_sub(free_bytes),
                };
                let module_bytes = match fields.get("module_bytes") {
                    Some(_) => parse_required_u64(&origin, line_no, &fields, "module_bytes")?,
                    None => 0,
                };
                let sms = match fields.get("sms") {
                    Some(_) => {
                        let parsed = parse_required_u32(&origin, line_no, &fields, "sms")?;
                        (parsed > 0).then_some(parsed)
                    }
                    None => None,
                };
                let arch = fields.get("arch").filter(|s| !s.is_empty()).cloned();
                let driver = fields.get("driver").filter(|s| !s.is_empty()).cloned();
                let sample = CardMemorySample {
                    device: Some(device),
                    total_bytes,
                    free_bytes,
                    context_bytes,
                    module_bytes,
                    pending_code_bytes: None,
                    sms,
                    arch,
                    driver,
                };
                sample.validate(&origin, pre_weight.len())?;

                match phase {
                    "PreWeight" => {
                        if saw_expert_phase
                            || pre_weight.iter().any(|gpu| gpu.device == Some(device))
                        {
                            return Err(CardMemorySampleError::Ambiguous {
                                origin,
                                reason: format!(
                                    "found multiple PreWeight starts (repeated device={device} at line {line_no}); pass a log or JSON record from a single start"
                                ),
                            });
                        }
                        pre_weight.push(sample);
                    }
                    "ExpertModulesPreWeight" => {
                        saw_expert_phase = true;
                        if expert_phase_devices.contains(&device) {
                            return Err(CardMemorySampleError::Ambiguous {
                                origin,
                                reason: format!(
                                    "repeated ExpertModulesPreWeight sample for device={device} at line {line_no}"
                                ),
                            });
                        }
                        let Some(existing) =
                            pre_weight.iter_mut().find(|gpu| gpu.device == Some(device))
                        else {
                            return Err(CardMemorySampleError::InvalidLogLine {
                                origin,
                                line: line_no,
                                reason: format!(
                                    "ExpertModulesPreWeight for device={device} appeared without a prior PreWeight sample"
                                ),
                            });
                        };
                        existing.total_bytes = sample.total_bytes;
                        existing.free_bytes = sample.free_bytes;
                        existing.context_bytes = sample.context_bytes;
                        existing.module_bytes =
                            existing.module_bytes.saturating_add(sample.module_bytes);
                        if sample.sms.is_some() {
                            existing.sms = sample.sms;
                        }
                        if sample.arch.is_some() {
                            existing.arch = sample.arch;
                        }
                        if sample.driver.is_some() {
                            existing.driver = sample.driver;
                        }
                        expert_phase_devices.push(device);
                    }
                    other => {
                        return Err(CardMemorySampleError::InvalidLogLine {
                            origin,
                            line: line_no,
                            reason: format!("unknown runtime inventory phase '{other}'"),
                        });
                    }
                }
                continue;
            }

            if let Some(rest) = find_after_marker(line, "loaded code reserved beside admission ") {
                let fields = parse_kv_fields(&origin, line_no, rest)?;
                let device = parse_required_i32(&origin, line_no, &fields, "device")?;
                let pending = parse_required_u64(&origin, line_no, &fields, "pending_bytes")?;
                let family = fields.get("family").filter(|s| !s.is_empty()).cloned();
                if pending_by_device.insert(device, (pending, family)).is_some() {
                    return Err(CardMemorySampleError::Ambiguous {
                        origin,
                        reason: format!(
                            "found multiple 'loaded code reserved beside admission' lines for device={device} (line {line_no}); pass a log from a single start"
                        ),
                    });
                }
                continue;
            }

            if let Some(rest) = find_after_marker(line, "placement inventory record=") {
                let json_slice = extract_leading_json_object(rest).ok_or_else(|| {
                    CardMemorySampleError::InvalidLogLine {
                        origin: origin.clone(),
                        line: line_no,
                        reason: "placement inventory line has malformed JSON record".into(),
                    }
                })?;
                let value: Value = serde_json::from_str(json_slice).map_err(|error| {
                    CardMemorySampleError::InvalidLogLine {
                        origin: origin.clone(),
                        line: line_no,
                        reason: format!("placement inventory JSON error: {error}"),
                    }
                })?;
                if value
                    .get("family")
                    .and_then(Value::as_str)
                    .is_some_and(is_post_load_family)
                {
                    saw_post_load = true;
                    continue;
                }
                let parsed = Self::from_json_value(
                    origin.clone(),
                    "placement-inventory-log",
                    &value,
                )?;
                placement_records.push(parsed);
            }
        }

        if placement_records.len() > 1 {
            return Err(CardMemorySampleError::Ambiguous {
                origin,
                reason: format!(
                    "found {} pre-weight 'placement inventory' records in log; pass a log or JSON record from a single start",
                    placement_records.len()
                ),
            });
        }
        if saw_expert_phase && expert_phase_devices.len() != pre_weight.len() {
            return Err(CardMemorySampleError::Ambiguous {
                origin,
                reason: format!(
                    "ExpertModulesPreWeight covered {} of {} PreWeight GPU(s)",
                    expert_phase_devices.len(),
                    pre_weight.len()
                ),
            });
        }

        let (format, mut gpus, mut family) = if !pre_weight.is_empty() {
            let mut fam: Option<String> = None;
            if let Some(placement) = placement_records.first() {
                if placement.gpus.len() != pre_weight.len() {
                    return Err(CardMemorySampleError::Ambiguous {
                        origin,
                        reason: format!(
                            "runtime inventory logged {} GPU(s) while placement inventory logged {} GPU(s)",
                            pre_weight.len(),
                            placement.gpus.len()
                        ),
                    });
                }
                for (rank, (rt, pl)) in pre_weight.iter().zip(&placement.gpus).enumerate() {
                    if rt.total_bytes != pl.total_bytes {
                        return Err(CardMemorySampleError::Ambiguous {
                            origin,
                            reason: format!(
                                "GPU rank {rank} total_bytes disagrees between runtime inventory ({}) and placement inventory ({})",
                                rt.total_bytes, pl.total_bytes
                            ),
                        });
                    }
                }
                fam = placement.family.clone();
            }
            ("runtime-inventory-log".to_owned(), pre_weight, fam)
        } else if let Some(placement) = placement_records.into_iter().next() {
            (
                "placement-inventory-log".to_owned(),
                placement.gpus,
                placement.family,
            )
        } else if saw_post_load {
            return Err(CardMemorySampleError::PostLoadOnly { origin });
        } else {
            return Err(CardMemorySampleError::MissingSample { origin });
        };

        if !pending_by_device.is_empty() {
            for (&dev, (_, fam)) in &pending_by_device {
                if !gpus.iter().any(|gpu| gpu.device == Some(dev)) {
                    return Err(CardMemorySampleError::Ambiguous {
                        origin,
                        reason: format!(
                            "loaded code reserved beside admission logged device={dev}, which has no matching PreWeight runtime inventory sample"
                        ),
                    });
                }
                if let Some(pending_fam) = fam {
                    if let Some(existing) = &family {
                        if !family_matches(pending_fam, existing) {
                            return Err(CardMemorySampleError::Ambiguous {
                                origin,
                                reason: format!(
                                    "log mixes families '{existing}' and '{pending_fam}'"
                                ),
                            });
                        }
                    } else {
                        family = Some(pending_fam.clone());
                    }
                }
            }
            if pending_by_device.len() != gpus.len() {
                return Err(CardMemorySampleError::Ambiguous {
                    origin,
                    reason: format!(
                        "loaded code reserved beside admission covered {} of {} sampled GPU(s)",
                        pending_by_device.len(),
                        gpus.len()
                    ),
                });
            }
            for (rank, gpu) in gpus.iter_mut().enumerate() {
                let dev = gpu.device.ok_or_else(|| CardMemorySampleError::Ambiguous {
                    origin: origin.clone(),
                    reason: format!("GPU rank {rank} has no device ordinal to pair pending_bytes"),
                })?;
                let (pending, _) = pending_by_device[&dev];
                gpu.pending_code_bytes = Some(pending);
                gpu.validate(&origin, rank)?;
            }
        }

        Ok(Self {
            origin,
            format,
            family,
            gpus,
        })
    }
}

fn parse_json_gpu(
    origin: &str,
    rank: usize,
    entry: &Value,
) -> Result<CardMemorySample, CardMemorySampleError> {
    let invalid = |reason: String| CardMemorySampleError::InvalidCard {
        origin: origin.to_owned(),
        rank,
        reason,
    };
    let outer = entry
        .as_object()
        .ok_or_else(|| invalid("GPU entry must be a JSON object".into()))?;
    let sample_obj = match outer.get("sample") {
        Some(nested) => nested
            .as_object()
            .ok_or_else(|| invalid("'sample' field must be a JSON object".into()))?,
        None => outer,
    };
    if let Some(phase) = outer
        .get("phase")
        .or_else(|| sample_obj.get("phase"))
        .and_then(Value::as_str)
    {
        if phase == "PostLoad" {
            return Err(CardMemorySampleError::PostLoadOnly {
                origin: origin.to_owned(),
            });
        }
        if !matches!(phase, "PreWeight" | "ExpertModulesPreWeight") {
            return Err(invalid(format!("unsupported phase '{phase}'")));
        }
    }
    let get_u64 = |obj: &serde_json::Map<String, Value>, key: &str| -> Result<Option<u64>, CardMemorySampleError> {
        match obj.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_u64()
                .ok_or_else(|| invalid(format!("'{key}' must be a non-negative integer")))
                .map(Some),
        }
    };
    let total_bytes = get_u64(sample_obj, "total_bytes")?
        .or(get_u64(outer, "total_bytes")?)
        .ok_or_else(|| invalid("missing required 'total_bytes'".into()))?;
    let sample_free = get_u64(sample_obj, "free_bytes")?;
    let admission_free = get_u64(outer, "admission_free_bytes")?;
    let used_bytes = get_u64(outer, "used_bytes")?.or(get_u64(sample_obj, "used_bytes")?);

    let free_bytes = match (sample_free, admission_free, used_bytes) {
        (Some(free), Some(adm), _) => {
            if adm > total_bytes {
                return Err(invalid(format!(
                    "admission_free_bytes ({adm}) exceeds total_bytes ({total_bytes})"
                )));
            }
            if adm > 0 {
                adm
            } else {
                free
            }
        }
        (Some(free), None, Some(used)) => {
            if free.checked_add(used) != Some(total_bytes) {
                return Err(invalid(format!(
                    "free_bytes ({free}) + used_bytes ({used}) != total_bytes ({total_bytes})"
                )));
            }
            free
        }
        (Some(free), None, None) => free,
        (None, Some(adm), Some(used)) => {
            if adm.checked_add(used) != Some(total_bytes) {
                return Err(invalid(format!(
                    "admission_free_bytes ({adm}) + used_bytes ({used}) != total_bytes ({total_bytes})"
                )));
            }
            adm
        }
        (None, Some(adm), None) => adm,
        (None, None, Some(used)) => total_bytes.checked_sub(used).ok_or_else(|| {
            invalid(format!(
                "used_bytes ({used}) exceeds total_bytes ({total_bytes})"
            ))
        })?,
        (None, None, None) => {
            return Err(invalid(
                "missing required 'free_bytes' (or 'admission_free_bytes' / 'used_bytes')".into(),
            ));
        }
    };

    let context_bytes = get_u64(sample_obj, "context_bytes")?
        .or(get_u64(outer, "context_bytes")?)
        .unwrap_or_else(|| total_bytes.saturating_sub(free_bytes));
    let module_bytes = get_u64(sample_obj, "module_bytes")?
        .or(get_u64(outer, "module_bytes")?)
        .unwrap_or(0);

    let pending_a = get_u64(outer, "pending_code_bytes")?.or(get_u64(sample_obj, "pending_code_bytes")?);
    let pending_b = get_u64(outer, "pending_bytes")?.or(get_u64(sample_obj, "pending_bytes")?);
    let pending_code_bytes = match (pending_a, pending_b) {
        (Some(a), Some(b)) if a != b => {
            return Err(invalid(format!(
                "conflicting pending_code_bytes ({a}) and pending_bytes ({b})"
            )));
        }
        (Some(a), _) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let device = match sample_obj.get("device").or_else(|| outer.get("device")) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let id = v
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| invalid("'device' must be a 32-bit integer".into()))?;
            Some(id)
        }
    };
    let sms = match sample_obj.get("sms").or_else(|| outer.get("sms")) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| invalid("'sms' must be a non-negative integer".into()))?;
            (n > 0).then_some(n)
        }
    };
    let arch = sample_obj
        .get("arch")
        .or_else(|| outer.get("arch"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let driver = sample_obj
        .get("driver")
        .or_else(|| outer.get("driver"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    Ok(CardMemorySample {
        device,
        total_bytes,
        free_bytes,
        context_bytes,
        module_bytes,
        pending_code_bytes,
        sms,
        arch,
        driver,
    })
}

fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn find_after_marker<'a>(line: &'a str, marker: &str) -> Option<&'a str> {
    let idx = line.find(marker)?;
    // Require the marker to start at beginning or after whitespace/colon to avoid partial word hits.
    if idx > 0 {
        let prev = line.as_bytes()[idx - 1];
        if !prev.is_ascii_whitespace() && prev != b':' {
            return None;
        }
    }
    Some(&line[idx + marker.len()..])
}

fn parse_kv_fields(
    origin: &str,
    line: usize,
    input: &str,
) -> Result<BTreeMap<String, String>, CardMemorySampleError> {
    let mut out = BTreeMap::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            // Trailing prose token without `=`; stop parsing key=value pairs.
            break;
        }
        let key = &input[key_start..i];
        i += 1; // skip '='
        if i >= bytes.len() {
            return Err(CardMemorySampleError::InvalidLogLine {
                origin: origin.to_owned(),
                line,
                reason: format!("missing value for field '{key}'"),
            });
        }
        let value = if bytes[i] == b'"' {
            i += 1;
            let mut buf = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'\\' && i + 1 < bytes.len() {
                    buf.push(bytes[i + 1] as char);
                    i += 2;
                } else if b == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    let ch = input[i..].chars().next().unwrap();
                    buf.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(CardMemorySampleError::InvalidLogLine {
                    origin: origin.to_owned(),
                    line,
                    reason: format!("unterminated quoted value for field '{key}'"),
                });
            }
            buf
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            input[val_start..i].to_owned()
        };
        out.insert(key.to_owned(), value);
    }
    Ok(out)
}

fn extract_leading_json_object(input: &str) -> Option<&str> {
    let trimmed = input.trim_start();
    if !trimmed.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (idx, ch) in trimmed.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(&trimmed[..=idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_required_u64(
    origin: &str,
    line: usize,
    fields: &BTreeMap<String, String>,
    key: &str,
) -> Result<u64, CardMemorySampleError> {
    let raw = fields.get(key).ok_or_else(|| CardMemorySampleError::InvalidLogLine {
        origin: origin.to_owned(),
        line,
        reason: format!("missing '{key}'"),
    })?;
    raw.parse::<u64>()
        .map_err(|_| CardMemorySampleError::InvalidLogLine {
            origin: origin.to_owned(),
            line,
            reason: format!("invalid u64 for '{key}': '{raw}'"),
        })
}

fn parse_required_u32(
    origin: &str,
    line: usize,
    fields: &BTreeMap<String, String>,
    key: &str,
) -> Result<u32, CardMemorySampleError> {
    let raw = fields.get(key).ok_or_else(|| CardMemorySampleError::InvalidLogLine {
        origin: origin.to_owned(),
        line,
        reason: format!("missing '{key}'"),
    })?;
    raw.parse::<u32>()
        .map_err(|_| CardMemorySampleError::InvalidLogLine {
            origin: origin.to_owned(),
            line,
            reason: format!("invalid u32 for '{key}': '{raw}'"),
        })
}

fn parse_required_i32(
    origin: &str,
    line: usize,
    fields: &BTreeMap<String, String>,
    key: &str,
) -> Result<i32, CardMemorySampleError> {
    let raw = fields.get(key).ok_or_else(|| CardMemorySampleError::InvalidLogLine {
        origin: origin.to_owned(),
        line,
        reason: format!("missing '{key}'"),
    })?;
    raw.parse::<i32>()
        .map_err(|_| CardMemorySampleError::InvalidLogLine {
            origin: origin.to_owned(),
            line,
            reason: format!("invalid i32 for '{key}': '{raw}'"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLM54_37012_LOG: &str = r#"
2026-12-26T03:41:21.605278Z  INFO cuteafd_family_glm54::families::glm54::startup: GLM-5.4 programs loaded device=0 loaded=94 skipped=560
2026-12-26T03:41:21.637519Z  INFO cuteafd_daemon_shared::shared::inventory: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage="after context and program modules, before weights"
2026-12-26T03:41:21.637572Z  INFO cuteafd_daemon_shared::shared::inventory: loaded code reserved beside admission device=0 family="glm54" experts="fitq2" loaded_code_bytes=117440512 untracked_bytes=680787968 basis=Formula pending_bytes=71303168
2026-12-26T03:41:26.468390Z ERROR cuteafd_daemon_shared::shared::api: reason=scheduler stopped: GLM-5.4 does not fit
"#;

    #[test]
    fn parses_real_37012_coordinator_log_exact_bytes() {
        let parsed = CardMemorySamples::parse_str("coordinator.log", GLM54_37012_LOG).unwrap();
        assert_eq!(parsed.format, "runtime-inventory-log");
        assert_eq!(parsed.family.as_deref(), Some("glm54"));
        assert_eq!(parsed.gpus.len(), 1);
        let gpu = &parsed.gpus[0];
        assert_eq!(gpu.device, Some(0));
        assert_eq!(gpu.total_bytes, 101_973_491_712);
        assert_eq!(gpu.free_bytes, 101_292_703_744);
        assert_eq!(gpu.occupied_bytes(), 680_787_968);
        assert_eq!(gpu.context_bytes, 680_787_968);
        assert_eq!(gpu.module_bytes, 94_371_840);
        assert_eq!(gpu.pending_code_bytes, Some(71_303_168));
        assert_eq!(gpu.sms, Some(188));
        assert_eq!(gpu.arch.as_deref(), Some("sm_120"));
        assert_eq!(gpu.driver.as_deref(), Some("13.2"));
    }

    #[test]
    fn ignores_post_load_lines_in_ready_log_and_keeps_preweight() {
        let log = format!(
            "{GLM54_37012_LOG}\n\
2026-12-26T03:42:26.686987Z  INFO cuteafd::placement: placement inventory record={{\"family\":\"glm54\",\"gpus\":[{{\"sample\":{{\"device\":0,\"total_bytes\":101973491712,\"free_bytes\":101292703744,\"context_bytes\":680787968,\"module_bytes\":94371840,\"sms\":188,\"arch\":\"sm_120\",\"driver\":\"13.2\"}},\"admission_free_bytes\":101292703744}}]}}\n\
2026-12-26T03:49:58.968916Z  INFO cuteafd_daemon_shared::shared::inventory: runtime inventory device=0 total_bytes=101973491712 free_bytes=493092864 context_bytes=773677716 module_bytes=0 sms=188 arch=sm_120 driver=13.2 phase=PostLoad stage=\"after retained weights and execution workspace\"\n\
2026-12-26T03:49:58.970727Z  INFO cuteafd::placement: placement inventory record={{\"family\":\"glm54-serving-loaded\",\"gpus\":[{{\"sample\":{{\"device\":0,\"total_bytes\":101973491712,\"free_bytes\":493092864,\"context_bytes\":773677716,\"module_bytes\":0,\"sms\":188,\"arch\":\"sm_120\",\"driver\":\"13.2\"}},\"admission_free_bytes\":493092864}}]}}\n"
        );
        let parsed = CardMemorySamples::parse_str("log.ready-raptor", &log).unwrap();
        assert_eq!(parsed.gpus.len(), 1);
        assert_eq!(parsed.gpus[0].free_bytes, 101_292_703_744);
        assert_eq!(parsed.gpus[0].pending_code_bytes, Some(71_303_168));
    }

    #[test]
    fn parses_two_gpu_tp2_log_preserving_logged_ordinal_order_and_ansi_codes() {
        let log = "\
\x1b[2m2026-12-26T03:41:21Z\x1b[0m  INFO inv: runtime inventory device=1 total_bytes=101970345984 free_bytes=101250000000 context_bytes=720345984 module_bytes=80000000 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage=\"after context and program modules, before weights\"
\x1b[2m2026-12-26T03:41:21Z\x1b[0m  INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage=\"after context and program modules, before weights\"
2026-12-26T03:41:21Z  INFO inv: Hy4 loaded code reserved beside admission device=0 family=\"hy4\" loaded_code_bytes=100000000 untracked_bytes=680787968 basis=Formula pending_bytes=71303168
2026-12-26T03:41:21Z  INFO inv: Hy4 loaded code reserved beside admission device=1 family=\"hy4\" loaded_code_bytes=100000000 untracked_bytes=720345984 basis=Formula pending_bytes=67108864
";
        let parsed = CardMemorySamples::parse_str("tp2.log", log).unwrap();
        assert_eq!(parsed.family.as_deref(), Some("hy4"));
        assert_eq!(parsed.gpus.len(), 2);
        // Logical rank 0 is device 1, rank 1 is device 0 (order preserved, pending matched by device id).
        assert_eq!(parsed.gpus[0].device, Some(1));
        assert_eq!(parsed.gpus[0].pending_code_bytes, Some(67_108_864));
        assert_eq!(parsed.gpus[1].device, Some(0));
        assert_eq!(parsed.gpus[1].pending_code_bytes, Some(71_303_168));
    }

    #[test]
    fn parses_expert_modules_preweight_phase_update() {
        let log = "\
INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101300000000 context_bytes=673491712 module_bytes=50000000 sms=188 arch=sm_120 driver=13.2 phase=PreWeight stage=\"before\"
INFO inv: loaded code reserved beside admission device=0 family=\"kimik3\" experts=\"exl3\" loaded_code_bytes=60000000 untracked_bytes=673491712 basis=Estimated pending_bytes=4194304
INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101200000000 context_bytes=773491712 module_bytes=100000000 sms=188 arch=sm_120 driver=13.2 phase=ExpertModulesPreWeight stage=\"after expert modules\"
";
        let parsed = CardMemorySamples::parse_str("kimi.log", log).unwrap();
        assert_eq!(parsed.gpus[0].free_bytes, 101_200_000_000);
        assert_eq!(parsed.gpus[0].module_bytes, 150_000_000);
        assert_eq!(parsed.gpus[0].pending_code_bytes, Some(4_194_304));
        let resolved = parsed.resolve("kimi_k3", &[101_973_491_712]).unwrap();
        assert_eq!(resolved[0].occupied_bytes, 773_491_712);
    }

    #[test]
    fn parses_placement_inventory_json_and_flat_json_records() {
        let placement_json = r#"{"family":"glm54","gpus":[{"sample":{"device":0,"total_bytes":101973491712,"free_bytes":101292703744,"context_bytes":680787968,"module_bytes":94371840,"sms":188,"arch":"sm_120","driver":"13.2"},"admission_free_bytes":101292703744,"pending_code_bytes":71303168}]}"#;
        let parsed = CardMemorySamples::parse_str("record.json", placement_json).unwrap();
        assert_eq!(parsed.format, "json-record");
        assert_eq!(parsed.gpus[0].free_bytes, 101_292_703_744);
        assert_eq!(parsed.gpus[0].pending_code_bytes, Some(71_303_168));

        let used_json = r#"{"gpus":[{"total_bytes":101973491712,"used_bytes":680787968,"pending_bytes":71303168}]}"#;
        let parsed2 = CardMemorySamples::parse_str("used.json", used_json).unwrap();
        assert_eq!(parsed2.gpus[0].free_bytes, 101_292_703_744);
        assert_eq!(parsed2.gpus[0].occupied_bytes(), 680_787_968);
        assert_eq!(parsed2.gpus[0].pending_code_bytes, Some(71_303_168));
    }

    #[test]
    fn fails_closed_on_ambiguous_postload_only_mismatched_and_malformed_inputs() {
        // Empty input.
        assert!(matches!(
            CardMemorySamples::parse_str("empty.log", "   \n"),
            Err(CardMemorySampleError::Empty { .. })
        ));
        // No inventory lines at all.
        assert!(matches!(
            CardMemorySamples::parse_str("noise.log", "INFO startup ok\n"),
            Err(CardMemorySampleError::MissingSample { .. })
        ));
        // Only PostLoad lines.
        let post_only = "INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=493092864 context_bytes=773677716 module_bytes=0 sms=188 arch=sm_120 driver=13.2 phase=PostLoad stage=\"after\"\n";
        assert!(matches!(
            CardMemorySamples::parse_str("post.log", post_only),
            Err(CardMemorySampleError::PostLoadOnly { .. })
        ));
        // Post-load placement inventory JSON (`-serving-loaded`).
        let post_json = r#"{"family":"glm54-serving-loaded","gpus":[{"sample":{"device":0,"total_bytes":101973491712,"free_bytes":493092864}}]}"#;
        assert!(matches!(
            CardMemorySamples::parse_str("post.json", post_json),
            Err(CardMemorySampleError::PostLoadOnly { .. })
        ));
        // Multiple starts in one log -> ambiguous.
        let two_starts = format!("{GLM54_37012_LOG}\n{GLM54_37012_LOG}");
        assert!(matches!(
            CardMemorySamples::parse_str("two.log", &two_starts),
            Err(CardMemorySampleError::Ambiguous { .. })
        ));
        // Partial pending_bytes (only 1 of 2 GPUs).
        let partial_pending = "\
INFO inv: runtime inventory device=0 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight
INFO inv: runtime inventory device=1 total_bytes=101973491712 free_bytes=101292703744 context_bytes=680787968 module_bytes=94371840 sms=188 arch=sm_120 driver=13.2 phase=PreWeight
INFO inv: loaded code reserved beside admission device=0 family=\"glm54\" pending_bytes=71303168
";
        assert!(matches!(
            CardMemorySamples::parse_str("partial.log", partial_pending),
            Err(CardMemorySampleError::Ambiguous { .. })
        ));
        // Card count mismatch.
        let one = CardMemorySamples::parse_str("one.log", GLM54_37012_LOG).unwrap();
        assert!(matches!(
            one.resolve("glm54", &[101_973_491_712; 2]),
            Err(CardMemorySampleError::CardCountMismatch {
                sampled: 1,
                requested: 2,
                ..
            })
        ));
        // Family mismatch.
        assert!(matches!(
            one.resolve("hy4", &[101_973_491_712]),
            Err(CardMemorySampleError::FamilyMismatch { .. })
        ));
        // Invalid JSON free > total.
        let bad_free = r#"{"gpus":[{"total_bytes":1000,"free_bytes":1001}]}"#;
        assert!(matches!(
            CardMemorySamples::parse_str("bad.json", bad_free),
            Err(CardMemorySampleError::InvalidCard { .. })
        ));
        // Invalid JSON conflicting free_bytes + used_bytes.
        let bad_sum = r#"{"gpus":[{"total_bytes":1000,"free_bytes":600,"used_bytes":300}]}"#;
        assert!(matches!(
            CardMemorySamples::parse_str("badsum.json", bad_sum),
            Err(CardMemorySampleError::InvalidCard { .. })
        ));
        // Memory ledger failure JSON rejected.
        let ledger = r#"{"stage":"failure","devices":[]}"#;
        assert!(matches!(
            CardMemorySamples::parse_str("ledger.json", ledger),
            Err(CardMemorySampleError::InvalidJson { .. })
        ));
    }

    #[test]
    fn resolve_caps_limit_bytes_without_altering_physical_or_occupied() {
        let parsed = CardMemorySamples::parse_str("coordinator.log", GLM54_37012_LOG).unwrap();
        let resolved = parsed.resolve("glm54", &[32u64 << 30]).unwrap();
        assert_eq!(resolved[0].physical_bytes, 101_973_491_712);
        assert_eq!(resolved[0].limit_bytes, 32u64 << 30);
        assert_eq!(resolved[0].free_bytes, 101_292_703_744);
        assert_eq!(resolved[0].occupied_bytes, 680_787_968);
        assert_eq!(
            resolved[0].effective_free_bytes(),
            (32u64 << 30) - 680_787_968
        );
    }
}
