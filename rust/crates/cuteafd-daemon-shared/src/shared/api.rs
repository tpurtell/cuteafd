//! Common API policy for every serving family.
use cuteafd_api::openai::{auth::{ApiKey, Auth}, health::HealthWitness, ModelProfile};
use anyhow::Context;
use cuteafd_loader_plan::plan::sidecar::SidecarKind;
use std::{future::IntoFuture, path::PathBuf, sync::Arc};
mod loading;
pub use loading::LoadingListener;

/// Admission errors terminate only this request, never the scheduler's receive loop.
pub fn admission_result<T>(events: &tokio::sync::mpsc::UnboundedSender<
    Result<cuteafd_api::openai::InferenceChunk, cuteafd_api::openai::NativeFailure>>,
    result: anyhow::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            let _ = events.send(Err(cuteafd_api::openai::NativeFailure::from_admission_error(error)));
            None
        }
    }
}

/// Opt-in in-process sidecar configuration flattened into every `serve-*`
/// command's [`ApiArgs`]. Off by default (`lfm3_snapshot == None`: zero overhead).
#[derive(Debug, Clone, clap::Args)]
pub struct SidecarArgs {
    /// Local snapshot path for the opt-in in-process LFM3 sidecar (`SIDECAR_LFM3`).
    #[arg(long = "sidecar-lfm3-snapshot", env = "CUTEAFD_SIDECAR_LFM3_SNAPSHOT")]
    pub lfm3_snapshot: Option<PathBuf>,
    /// Local DFlash2 snapshot for the static LFM3 sidecar, independent of the primary drafter.
    #[arg(long = "sidecar-lfm3-draft", requires = "lfm3_snapshot")]
    pub lfm3_draft: Option<PathBuf>,
    /// Public model ID advertised for the in-process LFM3 sidecar (defaults to
    /// the HF repo ID derived from `--sidecar-lfm3-snapshot`).
    #[arg(long = "sidecar-lfm3-model-id")]
    pub lfm3_model_id: Option<String>,
    /// Logical RTX CUDA device ordinal for the in-process LFM3 sidecar (defaults
    /// to the primary engine's device 0).
    #[arg(long = "sidecar-lfm3-device")]
    pub lfm3_device: Option<i32>,
    /// Pinned KV pool token capacity for the in-process LFM3 sidecar (default 131072:
    /// ~792 MiB FP8 KV, ~2.83 GiB total in-process on the shared CUDA context).
    #[arg(long = "sidecar-lfm3-pool-tokens", default_value_t = 131_072)]
    pub lfm3_pool_tokens: u64,
    /// Maximum concurrent sequences admitted by the in-process LFM3 sidecar.
    #[arg(long = "sidecar-lfm3-max-sequences", default_value_t = 8)]
    pub lfm3_max_sequences: usize,
    /// Optional prefill unit rows for LFM3 (unset = full unthrottled 4096 rows).
    #[arg(long = "sidecar-lfm3-prefill-rows")]
    pub lfm3_prefill_rows: Option<usize>,
    /// Optional served context cap for LFM3 (defaults to `min(pool_tokens, 262144)`).
    #[arg(long = "sidecar-lfm3-max-context-tokens")]
    pub lfm3_max_context_tokens: Option<usize>,
    /// Full-attention GQA KV cache format for the in-process LFM3 sidecar.
    #[arg(long = "sidecar-lfm3-gqa-kv-cache", default_value = "fp8")]
    pub lfm3_gqa_kv_cache: cuteafd_core::GqaKvFormat,
    /// Sliding-window KV cache format for the in-process LFM3 sidecar.
    #[arg(long = "sidecar-lfm3-swa-kv-cache", default_value = "fp8")]
    pub lfm3_swa_kv_cache: cuteafd_core::KvPrecision,
    /// Enable TP1 decode CUDA graphs for the in-process LFM3 sidecar (default true).
    #[arg(long = "sidecar-lfm3-decode-graphs", default_value_t = true, action = clap::ArgAction::Set)]
    pub lfm3_decode_graphs: bool,
    /// Extra model aliases or trailing-`*` patterns routed to LFM3 (repeatable,
    /// e.g. `--sidecar-lfm3-alias claude-haiku-*`; `lfm3` is always registered).
    #[arg(long = "sidecar-lfm3-alias", value_delimiter = ',')]
    pub lfm3_aliases: Vec<String>,
    /// Local snapshot path for the opt-in in-process Qwen3-ASR-0.6B STT sidecar (`SIDECAR_ASR`).
    #[arg(long = "sidecar-asr-snapshot", env = "CUTEAFD_SIDECAR_ASR_SNAPSHOT")]
    pub asr_snapshot: Option<PathBuf>,
    /// Public model ID advertised for the in-process Qwen3-ASR sidecar (defaults to
    /// the HF repo ID derived from `--sidecar-asr-snapshot`, or `Qwen/Qwen3-ASR-0.6B`).
    #[arg(long = "sidecar-asr-model-id")]
    pub asr_model_id: Option<String>,
    /// Logical RTX CUDA device ordinal for the in-process Qwen3-ASR sidecar (defaults
    /// to the primary engine's device 0).
    #[arg(long = "sidecar-asr-device")]
    pub asr_device: Option<i32>,
    /// Pinned BF16 KV pool token capacity for the in-process Qwen3-ASR sidecar (default 8192:
    /// 896.00 MiB BF16 KV supporting up to 300 s unsplit + up to 4096 output tokens).
    #[arg(long = "sidecar-asr-pool-tokens", default_value_t = 8_192)]
    pub asr_pool_tokens: u32,
    /// Default output token cap per transcription chunk (1..=4096, default 4096).
    #[arg(long = "sidecar-asr-max-new-tokens", default_value_t = 4_096)]
    pub asr_max_new_tokens: usize,
    /// Extra model aliases or trailing-`*` patterns routed to Qwen3-ASR (repeatable,
    /// e.g. `--sidecar-asr-alias whisper-1,gpt-4o-transcribe`; `qwen3-asr` is always registered).
    #[arg(long = "sidecar-asr-alias", value_delimiter = ',')]
    pub asr_aliases: Vec<String>,
    /// Local snapshot path for the opt-in in-process Qwen3-TTS sidecar (`SIDECAR_TTS`).
    #[arg(long = "sidecar-tts-snapshot", env = "CUTEAFD_SIDECAR_TTS_SNAPSHOT")]
    pub tts_snapshot: Option<PathBuf>,
    /// Public model ID advertised for the in-process Qwen3-TTS sidecar (defaults to
    /// the HF repo ID derived from `--sidecar-tts-snapshot`).
    #[arg(long = "sidecar-tts-model-id")]
    pub tts_model_id: Option<String>,
    /// Logical RTX CUDA device ordinal for the in-process Qwen3-TTS sidecar (defaults
    /// to the primary engine's device 0).
    #[arg(long = "sidecar-tts-device")]
    pub tts_device: Option<i32>,
    /// Per-owner JSON from coordinator admission. Direct launches use the native plan.
    #[arg(long = "sidecar-tts-owner-bytes", hide = true, requires = "tts_snapshot")]
    pub tts_owner_bytes: Option<String>,
    /// Default built-in speaker or OpenAI voice alias for the in-process Qwen3-TTS sidecar.
    #[arg(long = "sidecar-tts-default-voice", default_value = "vivian")]
    pub tts_default_voice: String,
    /// Extra model aliases or trailing-`*` patterns routed to Qwen3-TTS (repeatable,
    /// e.g. `--sidecar-tts-alias gpt-4o-mini-tts`; `qwen3-tts`, `tts-1`, and `tts-1-hd`
    /// are always registered).
    #[arg(long = "sidecar-tts-alias", value_delimiter = ',')]
    pub tts_aliases: Vec<String>,
    /// Remote Spark `CAFDSC03` endpoint (`<SPARK_r_LANE_A>:<sidecar_port>`) hosting Qwen3-ASR.
    #[arg(long = "sidecar-asr-peer")]
    pub asr_peer: Option<String>,
    /// Path to `0600` 32-byte HMAC secret file authenticating `CAFDSC03` RPC to the Spark worker.
    #[arg(long = "sidecar-asr-auth-file")]
    pub asr_auth_file: Option<PathBuf>,
    /// Deterministic 64-lowercase-hex SHA-256 sidecar placement plan hash verified on `CAFDSC03`.
    #[arg(long = "sidecar-asr-plan-hash")]
    pub asr_plan_hash: Option<String>,
    /// Physical Spark rank (`0..=7`) hosting remote Qwen3-ASR.
    #[arg(long = "sidecar-asr-spark-rank")]
    pub asr_spark_rank: Option<usize>,
    /// Exact SM121 total admitted sidecar deduction bytes on `asr_spark_rank`.
    #[arg(long = "sidecar-asr-deduction-bytes")]
    pub asr_deduction_bytes: Option<u64>,
    /// Exact native CUDA ledger bytes for `SidecarPreweightOwner` on `asr_spark_rank`.
    #[arg(long = "sidecar-asr-native-ledger-bytes")]
    pub asr_native_ledger_bytes: Option<u64>,
    /// Exact SM121 cuBLAS allowance bytes for `SidecarPreweightOwner` on `asr_spark_rank`.
    #[arg(long = "sidecar-asr-blas-bytes")]
    pub asr_blas_bytes: Option<u64>,
    /// True when the Spark worker runs in `--sidecar-only` worker mode (no primary
    /// experts or engram on this rank; includes encoder/drafter-only + sidecar ranks).
    #[arg(long = "sidecar-asr-sidecar-only", default_value_t = false)]
    pub asr_sidecar_only: bool,
    /// True only when the Spark rank is truly dedicated (`experts=0, engram=0, encoder=0,
    /// audio=0, drafter=0`), enabling independent `503` + 5 s `HEALTH` restart recovery.
    #[arg(long = "sidecar-asr-dedicated", default_value_t = false)]
    pub asr_dedicated: bool,
    /// Human-readable placement decision reason logged at startup and surfaced under `/v1/stats`.
    #[arg(long = "sidecar-asr-placement-reason")]
    pub asr_placement_reason: Option<String>,
    /// Remote Spark `CAFDSC03` endpoint (`<SPARK_r_LANE_A>:<sidecar_port>`) hosting Qwen3-TTS.
    #[arg(long = "sidecar-tts-peer")]
    pub tts_peer: Option<String>,
    /// Path to `0600` 32-byte HMAC secret file authenticating `CAFDSC03` RPC to the Spark TTS worker.
    #[arg(long = "sidecar-tts-auth-file")]
    pub tts_auth_file: Option<PathBuf>,
    /// Deterministic 64-lowercase-hex SHA-256 sidecar placement plan hash verified on `CAFDSC03`.
    #[arg(long = "sidecar-tts-plan-hash")]
    pub tts_plan_hash: Option<String>,
    /// Physical Spark rank (`0..=7`) hosting remote Qwen3-TTS.
    #[arg(long = "sidecar-tts-spark-rank")]
    pub tts_spark_rank: Option<usize>,
    /// Exact SM121 total admitted sidecar deduction bytes on `tts_spark_rank`.
    #[arg(long = "sidecar-tts-deduction-bytes")]
    pub tts_deduction_bytes: Option<u64>,
    /// Exact native CUDA ledger bytes for `SidecarPreweightOwner` on `tts_spark_rank`.
    #[arg(long = "sidecar-tts-native-ledger-bytes")]
    pub tts_native_ledger_bytes: Option<u64>,
    /// Exact SM121 cuBLAS allowance bytes for `SidecarPreweightOwner` on `tts_spark_rank`.
    #[arg(long = "sidecar-tts-blas-bytes")]
    pub tts_blas_bytes: Option<u64>,
    /// True when the Spark TTS worker runs in `--sidecar-only` worker mode (no primary
    /// experts or engram on this rank; includes encoder/drafter-only + sidecar ranks).
    #[arg(long = "sidecar-tts-sidecar-only", default_value_t = false)]
    pub tts_sidecar_only: bool,
    /// True only when the Spark TTS rank is truly dedicated (`experts=0, engram=0, encoder=0,
    /// audio=0, drafter=0`), enabling independent `503` + 5 s `HEALTH` restart recovery.
    #[arg(long = "sidecar-tts-dedicated", default_value_t = false)]
    pub tts_dedicated: bool,
    /// Human-readable placement decision reason logged at startup and surfaced under `/v1/stats`.
    #[arg(long = "sidecar-tts-placement-reason")]
    pub tts_placement_reason: Option<String>,
    /// Expected checkpoint revision verified against Spark `HEALTH`/`PROBE` metadata (optional).
    #[arg(long = "sidecar-tts-revision")]
    pub tts_revision: Option<String>,
    /// Opt-in CUDA Driver VMM elastic KV-backed sidecar residency (`ELASTIC_VMM=off|on`).
    /// Default `off`: zero overhead, Track 1 static carveout unchanged.
    #[arg(long = "elastic-vmm", env = "CUTEAFD_ELASTIC_VMM", default_value = "off", value_parser = ["off", "on"])]
    pub elastic_vmm: String,
    /// Physical elastic VMM slab and dummy-handle size in MiB (`ELASTIC_VMM_SLAB_MIB`, default 16; refuses < 16).
    #[arg(long = "elastic-vmm-slab-mib", default_value_t = crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_SLAB_MIB)]
    pub elastic_vmm_slab_mib: usize,
    /// Minimum primary KV pool fraction protected from cold prefix eviction during sidecar wake (`SIDECAR_PREFIX_FLOOR`).
    #[arg(long = "sidecar-prefix-floor", default_value_t = crate::shared::elastic_vmm::config::DEFAULT_SIDECAR_PREFIX_FLOOR)]
    pub sidecar_prefix_floor: f64,
    /// Bounded wait in ms for cold sidecar wake before fail-closed HTTP 503 (`SIDECAR_STAGE_TIMEOUT_MS`).
    #[arg(long = "sidecar-stage-timeout-ms", default_value_t = crate::shared::elastic_vmm::config::DEFAULT_SIDECAR_STAGE_TIMEOUT_MS)]
    pub sidecar_stage_timeout_ms: u64,
    /// Minimum dwell time in ms before idle/LRU sidecar eviction (`ELASTIC_VMM_MIN_DWELL_MS`).
    #[arg(long = "elastic-vmm-min-dwell-ms", default_value_t = crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_MIN_DWELL_MS)]
    pub elastic_vmm_min_dwell_ms: u64,
    /// Idle timeout in ms before proactively returning sidecar slabs to primary KV (`ELASTIC_VMM_IDLE_EVICT_MS`; 0 = hold).
    #[arg(long = "elastic-vmm-idle-evict-ms", default_value_t = crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_IDLE_EVICT_MS)]
    pub elastic_vmm_idle_evict_ms: u64,
}

impl Default for SidecarArgs {
    fn default() -> Self {
        Self {
            lfm3_snapshot: None,
            lfm3_draft: None,
            lfm3_model_id: None,
            lfm3_device: None,
            lfm3_pool_tokens: 131_072,
            lfm3_max_sequences: 8,
            lfm3_prefill_rows: None,
            lfm3_max_context_tokens: None,
            lfm3_gqa_kv_cache: cuteafd_core::GqaKvFormat::uniform(cuteafd_core::KvPrecision::Fp8),
            lfm3_swa_kv_cache: cuteafd_core::KvPrecision::Fp8,
            lfm3_decode_graphs: true,
            lfm3_aliases: Vec::new(),
            asr_snapshot: None,
            asr_model_id: None,
            asr_device: None,
            asr_pool_tokens: 8_192,
            asr_max_new_tokens: 4_096,
            asr_aliases: Vec::new(),
            tts_snapshot: None,
            tts_model_id: None,
            tts_device: None,
            tts_owner_bytes: None,
            tts_default_voice: "vivian".into(),
            tts_aliases: Vec::new(),
            asr_peer: None,
            asr_auth_file: None,
            asr_plan_hash: None,
            asr_spark_rank: None,
            asr_deduction_bytes: None,
            asr_native_ledger_bytes: None,
            asr_blas_bytes: None,
            asr_sidecar_only: false,
            asr_dedicated: false,
            asr_placement_reason: None,
            tts_peer: None,
            tts_auth_file: None,
            tts_plan_hash: None,
            tts_spark_rank: None,
            tts_deduction_bytes: None,
            tts_native_ledger_bytes: None,
            tts_blas_bytes: None,
            tts_sidecar_only: false,
            tts_dedicated: false,
            tts_placement_reason: None,
            tts_revision: None,
            elastic_vmm: "off".into(),
            elastic_vmm_slab_mib: crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_SLAB_MIB,
            sidecar_prefix_floor: crate::shared::elastic_vmm::config::DEFAULT_SIDECAR_PREFIX_FLOOR,
            sidecar_stage_timeout_ms: crate::shared::elastic_vmm::config::DEFAULT_SIDECAR_STAGE_TIMEOUT_MS,
            elastic_vmm_min_dwell_ms: crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_MIN_DWELL_MS,
            elastic_vmm_idle_evict_ms: crate::shared::elastic_vmm::config::DEFAULT_ELASTIC_VMM_IDLE_EVICT_MS,
        }
    }
}

impl SidecarArgs {
    pub fn enabled(&self) -> bool {
        self.lfm3_enabled() || self.asr_enabled() || self.tts_enabled()
    }

    pub fn in_process_enabled(&self) -> bool {
        self.lfm3_enabled() || self.asr_in_process_enabled() || self.tts_in_process_enabled()
    }

    pub fn lfm3_enabled(&self) -> bool {
        self.lfm3_snapshot.is_some()
    }

    pub fn asr_enabled(&self) -> bool {
        self.asr_snapshot.is_some() || self.asr_peer.is_some()
    }

    pub fn asr_in_process_enabled(&self) -> bool {
        self.asr_snapshot.is_some()
    }

    pub fn asr_remote_enabled(&self) -> bool {
        self.asr_peer.is_some()
    }

    pub fn tts_enabled(&self) -> bool {
        self.tts_snapshot.is_some() || self.tts_peer.is_some()
    }

    pub fn tts_in_process_enabled(&self) -> bool {
        self.tts_snapshot.is_some()
    }

    pub fn tts_remote_enabled(&self) -> bool {
        self.tts_peer.is_some()
    }

    /// Direct CLI launches may omit the launcher's deductions. On one worker,
    /// match any supplied costs against the two placement orders, preferring
    /// the planner's TTS-first order when neither role identifies the owner.
    pub fn spark_audio_charges(&self, kind: SidecarKind) -> anyhow::Result<(Option<u64>, Option<u64>)> {
        use cuteafd_loader_plan::plan::sidecar::{
            price_spark_sidecar, qwen3_asr_native_ledger_bytes, SparkBlas, TTS_NATIVE_LEDGER_BYTES,
        };
        let supplied = match kind {
            SidecarKind::Asr => (self.asr_deduction_bytes, self.asr_blas_bytes),
            SidecarKind::Tts => (self.tts_deduction_bytes, self.tts_blas_bytes),
            SidecarKind::Lfm3 => anyhow::bail!("LFM3 is not an audio sidecar"),
        };
        if matches!(supplied, (Some(_), Some(_)))
            || !self.asr_remote_enabled() || !self.tts_remote_enabled()
            || self.asr_spark_rank != self.tts_spark_rank
        {
            return Ok(supplied);
        }
        let asr_native = match self.asr_native_ledger_bytes {
            Some(bytes) => bytes,
            None => qwen3_asr_native_ledger_bytes(self.asr_pool_tokens)?,
        };
        let tts_native = self.tts_native_ledger_bytes.unwrap_or(TTS_NATIVE_LEDGER_BYTES);
        let mut candidates = Vec::with_capacity(4);
        for first in [SparkBlas::Cold, SparkBlas::Gemm] {
            let shared = SparkBlas::GemmAndLt;
            for (asr, tts) in [(shared, first), (first, shared)] {
                let asr = price_spark_sidecar(SidecarKind::Asr, asr_native, true, asr)?;
                let tts = price_spark_sidecar(SidecarKind::Tts, tts_native, true, tts)?;
                if self.asr_deduction_bytes.is_none_or(|v| v == asr.total_bytes)
                    && self.tts_deduction_bytes.is_none_or(|v| v == tts.total_bytes)
                    && self.asr_blas_bytes.is_none_or(|v| v == asr.total_blas_bytes())
                    && self.tts_blas_bytes.is_none_or(|v| v == tts.total_blas_bytes())
                {
                    let price = if kind == SidecarKind::Asr { asr } else { tts };
                    return Ok((Some(price.total_bytes), Some(price.total_blas_bytes())));
                }
                candidates.push((asr.total_bytes, tts.total_bytes, asr.total_blas_bytes(), tts.total_blas_bytes()));
            }
        }
        anyhow::bail!(
            "cannot infer {} charges on Spark rank {:?} from shared audio flags \
             (asr_deduction, tts_deduction, asr_blas, tts_blas) = {:?}, expected one of {candidates:?}",
            kind.label(), self.asr_spark_rank,
            (self.asr_deduction_bytes, self.tts_deduction_bytes, self.asr_blas_bytes, self.tts_blas_bytes),
        )
    }

    pub fn elastic_vmm_enabled(&self) -> bool {
        self.elastic_vmm == "on"
    }

    pub fn elastic_vmm_config(&self) -> crate::shared::elastic_vmm::ElasticVmmConfig {
        let voice_stage_timeout_ms = if self.sidecar_stage_timeout_ms
            != crate::shared::elastic_vmm::config::DEFAULT_SIDECAR_STAGE_TIMEOUT_MS
        {
            self.sidecar_stage_timeout_ms
        } else {
            crate::shared::elastic_vmm::config::DEFAULT_VOICE_STAGE_TIMEOUT_MS
        };
        crate::shared::elastic_vmm::ElasticVmmConfig {
            enabled: self.elastic_vmm_enabled(),
            slab_mib: self.elastic_vmm_slab_mib,
            prefix_floor: self.sidecar_prefix_floor,
            stage_timeout_ms: self.sidecar_stage_timeout_ms,
            voice_stage_timeout_ms,
            min_dwell_ms: self.elastic_vmm_min_dwell_ms,
            idle_evict_ms: self.elastic_vmm_idle_evict_ms,
        }
    }
    /// Parse configured extra aliases plus the default short alias `"lfm3"`.
    /// Accepts either `PATTERN` or `PATTERN=TARGET` (where `TARGET` is `"lfm3"`
    /// or matches `canonical_model_id`).
    pub fn resolved_aliases(&self, canonical_model_id: &str) -> anyhow::Result<Vec<String>> {
        Self::parse_sidecar_aliases(
            &self.lfm3_aliases,
            &["lfm3"],
            "lfm3",
            canonical_model_id,
            "--sidecar-lfm3-alias",
        )
    }

    /// Parse configured extra aliases plus default TTS aliases (`qwen3-tts`, `tts-1`, `tts-1-hd`).
    pub fn resolved_tts_aliases(&self, canonical_model_id: &str) -> anyhow::Result<Vec<String>> {
        Self::parse_sidecar_aliases(
            &self.tts_aliases,
            &["qwen3-tts", "tts-1", "tts-1-hd"],
            "qwen3-tts",
            canonical_model_id,
            "--sidecar-tts-alias",
        )
    }

    fn parse_sidecar_aliases(
        raw_aliases: &[String],
        defaults: &[&str],
        short_target: &str,
        canonical_model_id: &str,
        flag: &str,
    ) -> anyhow::Result<Vec<String>> {
        let mut out: Vec<String> = defaults
            .iter()
            .filter(|&&d| d != canonical_model_id)
            .map(|&d| d.to_owned())
            .collect();
        for raw in raw_aliases {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let pattern = match trimmed.split_once('=') {
                Some((lhs, rhs)) => {
                    anyhow::ensure!(
                        rhs == short_target || rhs == canonical_model_id,
                        "{flag} {trimmed:?} targets unknown model {rhs:?} (expected {short_target:?} or {canonical_model_id:?})"
                    );
                    lhs
                }
                None => trimmed,
            };
            anyhow::ensure!(
                !pattern.is_empty() && !pattern.chars().any(char::is_whitespace),
                "invalid {flag} pattern {pattern:?}"
            );
            if let Some(prefix) = pattern.strip_suffix('*') {
                anyhow::ensure!(
                    !prefix.is_empty() && !prefix.contains('*'),
                    "invalid wildcard {flag} pattern {pattern:?}"
                );
            } else {
                anyhow::ensure!(
                    !pattern.contains('*'),
                    "invalid wildcard {flag} pattern {pattern:?}"
                );
            }
            if pattern != canonical_model_id && !out.iter().any(|existing| existing == pattern) {
                out.push(pattern.to_owned());
            }
        }
        Ok(out)
    }

    /// Resolve the canonical served model ID consistently across CPU validation
    /// and runtime sidecar boot (`--sidecar-lfm3-model-id`, else HF snapshot ID,
    /// else `LiquidAI/LFM3-1.7B-NVFP4`).
    pub fn resolved_model_id(&self) -> String {
        self.lfm3_model_id
            .clone()
            .or_else(|| {
                self.lfm3_snapshot
                    .as_deref()
                    .and_then(cuteafd_api::openai::snapshot_model_id)
            })
            .unwrap_or_else(|| "LiquidAI/LFM3-1.7B-NVFP4".to_owned())
    }

    /// Parse configured extra aliases plus the default short alias `"qwen3-asr"`.
    pub fn resolved_asr_aliases(&self, canonical_model_id: &str) -> anyhow::Result<Vec<String>> {
        Self::parse_sidecar_aliases(
            &self.asr_aliases,
            &["qwen3-asr"],
            "qwen3-asr",
            canonical_model_id,
            "--sidecar-asr-alias",
        )
    }

    /// Resolve the canonical served model ID for the Qwen3-ASR sidecar.
    pub fn resolved_asr_model_id(&self) -> String {
        self.asr_model_id
            .clone()
            .or_else(|| {
                self.asr_snapshot
                    .as_deref()
                    .and_then(cuteafd_api::openai::snapshot_model_id)
            })
            .unwrap_or_else(|| "Qwen/Qwen3-ASR-0.6B".to_owned())
    }

    /// Resolve the canonical served model ID for the in-process Qwen3-TTS sidecar.
    pub fn resolved_tts_model_id(&self) -> String {
        self.tts_model_id
            .clone()
            .or_else(|| {
                self.tts_snapshot
                    .as_deref()
                    .and_then(cuteafd_api::openai::snapshot_model_id)
            })
            .unwrap_or_else(|| "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".to_owned())
    }

    /// CPU-only startup validation before touching any GPU or worker state.
    pub fn validate_cpu(&self, primary_is_lfm3: bool) -> anyhow::Result<()> {
        if self.elastic_vmm_enabled() {
            self.elastic_vmm_config().validate()?;
        }
        if let Some(draft) = &self.lfm3_draft {
            anyhow::ensure!(
                self.lfm3_enabled() && !draft.as_os_str().is_empty() && !self.elastic_vmm_enabled(),
                "--sidecar-lfm3-draft requires a snapshot, an enabled LFM3 sidecar and ELASTIC_VMM=off"
            );
        }
        let mut lfm3_tokens: Option<(String, Vec<String>)> = None;
        let mut asr_tokens: Option<(String, Vec<String>)> = None;
        if let Some(snapshot) = &self.lfm3_snapshot {
            anyhow::ensure!(
                !primary_is_lfm3,
                "--sidecar-lfm3-snapshot cannot be enabled when the primary model is already serve-lfm3"
            );
            anyhow::ensure!(
                !snapshot.as_os_str().is_empty(),
                "--sidecar-lfm3-snapshot must not be empty"
            );
            if let Some(dev) = self.lfm3_device {
                anyhow::ensure!(dev >= 0, "--sidecar-lfm3-device must be non-negative (got {dev})");
            }
            anyhow::ensure!(
                self.lfm3_pool_tokens >= 64 && self.lfm3_pool_tokens % 64 == 0,
                "--sidecar-lfm3-pool-tokens must be a positive multiple of 64 (got {})",
                self.lfm3_pool_tokens
            );
            anyhow::ensure!(
                (1..=64).contains(&self.lfm3_max_sequences),
                "--sidecar-lfm3-max-sequences must be in 1..=64 (got {})",
                self.lfm3_max_sequences
            );
            if let Some(rows) = self.lfm3_prefill_rows {
                anyhow::ensure!(
                    (64..=4096).contains(&rows),
                    "--sidecar-lfm3-prefill-rows must be in 64..=4096 (got {rows})"
                );
            }
            if let Some(ctx) = self.lfm3_max_context_tokens {
                anyhow::ensure!(
                    ctx >= 64 && ctx as u64 <= self.lfm3_pool_tokens && ctx <= 262_144,
                    "--sidecar-lfm3-max-context-tokens ({ctx}) must be in 64..=min(pool_tokens, 262144)"
                );
            }
            let canonical = self.resolved_model_id();
            let aliases = self.resolved_aliases(&canonical)?;
            lfm3_tokens = Some((canonical, aliases));
        }

        if self.asr_peer.is_none() {
            anyhow::ensure!(
                self.asr_auth_file.is_none()
                    && self.asr_plan_hash.is_none()
                    && self.asr_spark_rank.is_none()
                    && self.asr_deduction_bytes.is_none()
                    && self.asr_native_ledger_bytes.is_none()
                    && self.asr_blas_bytes.is_none()
                    && !self.asr_sidecar_only
                    && !self.asr_dedicated
                    && self.asr_placement_reason.is_none(),
                "remote Spark ASR options (--sidecar-asr-auth-file, --sidecar-asr-plan-hash, \
                 --sidecar-asr-spark-rank, --sidecar-asr-deduction-bytes, \
                 --sidecar-asr-native-ledger-bytes, --sidecar-asr-blas-bytes, \
                 --sidecar-asr-sidecar-only, --sidecar-asr-dedicated, \
                 --sidecar-asr-placement-reason) require --sidecar-asr-peer"
            );
        }

        if self.asr_enabled() {
            if let Some(peer) = &self.asr_peer {
                anyhow::ensure!(
                    self.asr_snapshot.is_none(),
                    "--sidecar-asr-peer (Spark remote) and --sidecar-asr-snapshot (RTX local) are mutually exclusive"
                );
                anyhow::ensure!(
                    self.asr_device.is_none(),
                    "--sidecar-asr-device cannot be combined with Spark-hosted --sidecar-asr-peer"
                );
                peer.parse::<std::net::SocketAddr>().with_context(|| {
                    format!("--sidecar-asr-peer {peer:?} must be IP:PORT")
                })?;
                let auth_file = self
                    .asr_auth_file
                    .as_ref()
                    .context("--sidecar-asr-auth-file is required with --sidecar-asr-peer")?;
                anyhow::ensure!(
                    !auth_file.as_os_str().is_empty(),
                    "--sidecar-asr-auth-file must not be empty"
                );
                let plan_hash = self
                    .asr_plan_hash
                    .as_deref()
                    .context("--sidecar-asr-plan-hash is required with --sidecar-asr-peer")?;
                cuteafd_transport::sidecar_rpc::parse_hex_32(plan_hash)
                    .context("--sidecar-asr-plan-hash must be 64 hexadecimal digits")?;
                let rank = self
                    .asr_spark_rank
                    .context("--sidecar-asr-spark-rank is required with --sidecar-asr-peer")?;
                anyhow::ensure!(
                    rank < 8,
                    "--sidecar-asr-spark-rank must be in 0..=7 (got {rank})"
                );
            } else if let Some(snapshot) = &self.asr_snapshot {
                anyhow::ensure!(
                    !snapshot.as_os_str().is_empty(),
                    "--sidecar-asr-snapshot must not be empty"
                );
                if let Some(dev) = self.asr_device {
                    anyhow::ensure!(
                        dev >= 0,
                        "--sidecar-asr-device must be non-negative (got {dev})"
                    );
                }
            }
            anyhow::ensure!(
                self.asr_pool_tokens >= 4_096
                    && self.asr_pool_tokens <= 65_536
                    && self.asr_pool_tokens % 64 == 0,
                "--sidecar-asr-pool-tokens must be a multiple of 64 in 4096..=65536 (got {})",
                self.asr_pool_tokens
            );
            anyhow::ensure!(
                (1..=4_096).contains(&self.asr_max_new_tokens),
                "--sidecar-asr-max-new-tokens must be in 1..=4096 (got {})",
                self.asr_max_new_tokens
            );
            let canonical = self.resolved_asr_model_id();
            let aliases = self.resolved_asr_aliases(&canonical)?;
            if let Some((lfm3_id, lfm3_aliases)) = &lfm3_tokens {
                for tok in std::iter::once(&canonical).chain(aliases.iter()) {
                    anyhow::ensure!(
                        tok != lfm3_id && !lfm3_aliases.iter().any(|existing| existing == tok),
                        "sidecar model/alias {tok:?} collides between LFM3 and Qwen3-ASR sidecars"
                    );
                }
            }
            asr_tokens = Some((canonical, aliases));
        }

        if self.tts_peer.is_none() {
            anyhow::ensure!(
                self.tts_auth_file.is_none()
                    && self.tts_plan_hash.is_none()
                    && self.tts_spark_rank.is_none()
                    && self.tts_deduction_bytes.is_none()
                    && self.tts_native_ledger_bytes.is_none()
                    && self.tts_blas_bytes.is_none()
                    && !self.tts_sidecar_only
                    && !self.tts_dedicated
                    && self.tts_placement_reason.is_none()
                    && self.tts_revision.is_none(),
                "remote Spark TTS options (--sidecar-tts-auth-file, --sidecar-tts-plan-hash, \
                 --sidecar-tts-spark-rank, --sidecar-tts-deduction-bytes, \
                 --sidecar-tts-native-ledger-bytes, --sidecar-tts-blas-bytes, \
                 --sidecar-tts-sidecar-only, --sidecar-tts-dedicated, \
                 --sidecar-tts-placement-reason, --sidecar-tts-revision) require --sidecar-tts-peer"
            );
        }

        if self.tts_enabled() {
            if let Some(peer) = &self.tts_peer {
                anyhow::ensure!(
                    self.tts_snapshot.is_none(),
                    "--sidecar-tts-peer (Spark remote) and --sidecar-tts-snapshot (RTX local) are mutually exclusive"
                );
                anyhow::ensure!(
                    self.tts_device.is_none(),
                    "--sidecar-tts-device cannot be combined with Spark-hosted --sidecar-tts-peer"
                );
                anyhow::ensure!(
                    self.tts_owner_bytes.is_none(),
                    "--sidecar-tts-owner-bytes cannot be combined with Spark-hosted --sidecar-tts-peer"
                );
                peer.parse::<std::net::SocketAddr>().with_context(|| {
                    format!("--sidecar-tts-peer {peer:?} must be IP:PORT")
                })?;
                let auth_file = self
                    .tts_auth_file
                    .as_ref()
                    .context("--sidecar-tts-auth-file is required with --sidecar-tts-peer")?;
                anyhow::ensure!(
                    !auth_file.as_os_str().is_empty(),
                    "--sidecar-tts-auth-file must not be empty"
                );
                let plan_hash = self
                    .tts_plan_hash
                    .as_deref()
                    .context("--sidecar-tts-plan-hash is required with --sidecar-tts-peer")?;
                cuteafd_transport::sidecar_rpc::parse_hex_32(plan_hash)
                    .context("--sidecar-tts-plan-hash must be 64 hexadecimal digits")?;
                let rank = self
                    .tts_spark_rank
                    .context("--sidecar-tts-spark-rank is required with --sidecar-tts-peer")?;
                anyhow::ensure!(
                    rank < 8,
                    "--sidecar-tts-spark-rank must be in 0..=7 (got {rank})"
                );
                if let Some(rev) = self.tts_revision.as_deref() {
                    anyhow::ensure!(
                        (40..=64).contains(&rev.len())
                            && rev.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                        "--sidecar-tts-revision must be 40..=64 lowercase hex digits (got {rev:?})"
                    );
                }
            } else if let Some(snapshot) = &self.tts_snapshot {
                anyhow::ensure!(
                    !snapshot.as_os_str().is_empty(),
                    "--sidecar-tts-snapshot must not be empty"
                );
                if let Some(dev) = self.tts_device {
                    anyhow::ensure!(
                        dev >= 0,
                        "--sidecar-tts-device must be non-negative (got {dev})"
                    );
                }
            }
            let voice = self.tts_default_voice.trim().to_ascii_lowercase();
            const VALID_VOICES: [&str; 22] = [
                "serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric",
                "dylan", "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin",
                "nova", "onyx", "sage", "shimmer", "verse",
            ];
            anyhow::ensure!(
                VALID_VOICES.contains(&voice.as_str()),
                "invalid --sidecar-tts-default-voice {:?} (expected one of: {})",
                self.tts_default_voice,
                VALID_VOICES.join(", ")
            );
            let canonical = self.resolved_tts_model_id();
            let aliases = self.resolved_tts_aliases(&canonical)?;
            if let Some((lfm3_id, lfm3_aliases)) = &lfm3_tokens {
                anyhow::ensure!(
                    lfm3_id != &canonical && !lfm3_aliases.contains(&canonical),
                    "sidecar TTS model_id {:?} collides with sidecar LFM3",
                    canonical
                );
                for alias in &aliases {
                    anyhow::ensure!(
                        alias != lfm3_id && !lfm3_aliases.iter().any(|a| a == alias),
                        "sidecar TTS alias {:?} collides with sidecar LFM3",
                        alias
                    );
                }
            }
            if let Some((asr_id, asr_aliases)) = &asr_tokens {
                anyhow::ensure!(
                    asr_id != &canonical && !asr_aliases.contains(&canonical),
                    "sidecar TTS model_id {:?} collides with sidecar Qwen3-ASR",
                    canonical
                );
                for alias in &aliases {
                    anyhow::ensure!(
                        alias != asr_id && !asr_aliases.iter().any(|a| a == alias),
                        "sidecar TTS alias {:?} collides with sidecar Qwen3-ASR",
                        alias
                    );
                }
            }
        }
        Ok(())
    }

    /// CPU-only startup validation enforcing both sidecar flags and `ELASTIC_VMM=on`
    /// family allowlist / WSL / `HOST_CACHE_PLACEMENT=spark` fail-closed guards.
    pub fn validate_cpu_for_family(
        &self,
        family: &str,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
        proc_version: &str,
    ) -> anyhow::Result<()> {
        self.validate_cpu(family == "lfm3")?;
        if self.elastic_vmm_enabled() {
            crate::shared::elastic_vmm::validate_elastic_vmm_cli_cpu(
                &self.elastic_vmm_config(),
                family,
                host_cache_placement,
                proc_version,
            )?;
        }
        Ok(())
    }
}

/// Per-engine terminal health handle so an in-process sidecar failure marks
/// ONLY that sidecar unhealthy (`503` on sidecar routes) without touching the
/// primary process's `/health`.
#[derive(Clone, Default)]
pub struct EngineHealth {
    faulted: Arc<std::sync::atomic::AtomicBool>,
    reason: Arc<std::sync::Mutex<Option<String>>>,
}

impl EngineHealth {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_healthy(&self) -> bool {
        !self.faulted.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<String> {
        if self.is_healthy() {
            return None;
        }
        self.reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .or_else(|| Some("sidecar engine faulted".into()))
    }

    pub fn record_failure(&self, reason: impl Into<String>) {
        let mut guard = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(reason.into());
        }
        self.faulted
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn witness(&self) -> HealthWitness {
        let handle = self.clone();
        HealthWitness(Arc::new(move || handle.reason()))
    }
}

thread_local! {
    static SCOPED_ENGINE_HEALTH: std::cell::RefCell<Option<EngineHealth>> = const { std::cell::RefCell::new(None) };
}

/// Restores the thread's previous [`EngineHealth`] scope on drop.
pub struct EngineHealthGuard(Option<EngineHealth>);

impl Drop for EngineHealthGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        SCOPED_ENGINE_HEALTH.with(|slot| *slot.borrow_mut() = prev);
    }
}

/// Route `publish_scheduler_failure` calls on this thread into `health` instead
/// of the process-global primary `cuteafd_transport::health`.
#[must_use = "the engine health scope ends when the guard drops"]
pub fn scope_engine_health(health: EngineHealth) -> EngineHealthGuard {
    let prev = SCOPED_ENGINE_HEALTH.with(|slot| slot.borrow_mut().replace(health));
    EngineHealthGuard(prev)
}

/// True when the current thread has a scoped [`EngineHealth`] that has already
/// recorded a terminal fault (e.g. a sidecar graph drain failure).
pub fn scoped_engine_health_failed() -> bool {
    SCOPED_ENGINE_HEALTH.with(|slot| slot.borrow().as_ref().is_some_and(|h| !h.is_healthy()))
}

/// Watch a sidecar scheduler worker task and mark ONLY `health` faulted on exit
/// or panic — never touching the primary engine's global health state.
pub async fn watch_sidecar_scheduler(
    worker: tokio::task::JoinHandle<anyhow::Result<()>>,
    health: EngineHealth,
) {
    let reason = match worker.await {
        Ok(Ok(())) => "sidecar scheduler stopped".into(),
        Ok(Err(error)) => format!("sidecar scheduler stopped: {error:#}"),
        Err(error) => format!("sidecar scheduler panicked: {error}"),
    };
    tracing::error!(%reason);
    health.record_failure(reason);
}

static PROCESS_SIDECARS: std::sync::OnceLock<std::sync::Mutex<Vec<cuteafd_api::sidecar::SidecarEntry>>> =
    std::sync::OnceLock::new();

/// RAII guard clearing or restoring process-registered in-process sidecars on drop.
pub struct ProcessSidecarGuard {
    restore_len: Option<usize>,
}

impl Drop for ProcessSidecarGuard {
    fn drop(&mut self) {
        if let Some(cell) = PROCESS_SIDECARS.get() {
            let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
            match self.restore_len {
                Some(len) => guard.truncate(len),
                None => guard.clear(),
            }
        }
    }
}

/// Register booted in-process sidecar entries for the primary `ApiPolicy::serve`
/// call in this daemon process.
pub fn install_process_sidecars(
    entries: Vec<cuteafd_api::sidecar::SidecarEntry>,
) -> anyhow::Result<ProcessSidecarGuard> {
    let _ = cuteafd_api::sidecar::SidecarRouter::new(entries.clone())?;
    let mut guard = PROCESS_SIDECARS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = entries;
    Ok(ProcessSidecarGuard { restore_len: None })
}

/// Append additional in-process sidecar entries (e.g. deferred elastic VMM
/// sidecars spawned after primary KV sizing) without displacing earlier static
/// sidecar entries registered at process startup.
pub fn append_process_sidecars(
    entries: Vec<cuteafd_api::sidecar::SidecarEntry>,
) -> anyhow::Result<ProcessSidecarGuard> {
    let mut guard = PROCESS_SIDECARS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev_len = guard.len();
    let mut combined = guard.clone();
    combined.extend(entries);
    let _ = cuteafd_api::sidecar::SidecarRouter::new(combined.clone())?;
    *guard = combined;
    Ok(ProcessSidecarGuard {
        restore_len: Some(prev_len),
    })
}

fn registered_process_sidecars() -> Vec<cuteafd_api::sidecar::SidecarEntry> {
    PROCESS_SIDECARS
        .get()
        .map(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default()
}

#[derive(Debug, Clone, clap::Args)]
pub struct ApiArgs {
    /// Require a bearer key from this file on /v1/* (health stays open).
    #[arg(long, env = "API_KEY_FILE")]
    pub api_key_file: Option<PathBuf>,
    /// Mount benchmark controls and lockout; the console cookie (or --api-key-file's key) runs them.
    #[arg(long, env = "CUTEAFD_ENABLE_BENCH")]
    pub enable_bench: bool,
    /// Usage history directory; absent uses an in-memory store.
    #[arg(long, env = "CUTEAFD_USAGE_DIR")]
    pub usage_dir: Option<PathBuf>,
    /// Request accounting (metadata only; measured at no C1 cost).
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    pub usage: Option<String>,
    /// File containing the host console secret (never an API credential).
    #[arg(long)]
    pub console_secret_file: Option<PathBuf>,
    /// Always mark the console cookie Secure.
    #[arg(long)]
    pub console_cookie_secure: bool,
    /// Serve Anthropic Messages, OpenAI Responses (HTTP and WebSocket) and
    /// Realtime beside /v1/chat/completions, over the same engine.
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    pub gateway: String,
    /// Answer the official Claude Code and Codex model ids (and any other id)
    /// with the served model, and list them in /v1/models.
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    pub official_model_names: String,
    /// Replace or extend the advertised official ids (text or JSON list).
    #[arg(long)]
    pub official_model_names_file: Option<PathBuf>,
    /// Hosted web search for the gateway: none, exa (EXA_API_KEY), or searxng=URL.
    #[arg(long, default_value = "none")]
    pub gateway_search: String,
    /// Browser origin (scheme://host[:port]) allowed to open Responses and
    /// Realtime sockets without the API key; repeatable. Same-origin pages,
    /// keyed requests and clients that send no Origin are always allowed.
    #[arg(long = "gateway-allow-origin")]
    pub gateway_allow_origins: Vec<String>,
    #[command(flatten)]
    pub sidecar: SidecarArgs,
}
impl Default for ApiArgs {
    fn default() -> Self {
        Self { api_key_file: None, enable_bench: false, usage_dir: None, usage: Some("on".into()), console_secret_file: None,
            console_cookie_secure: false, gateway: "on".into(), official_model_names: "on".into(),
            official_model_names_file: None, gateway_search: "none".into(), gateway_allow_origins: Vec::new(),
            sidecar: SidecarArgs::default() }
    }
}
pub struct ApiPolicy {
    pub key: Option<ApiKey>,
    bench: bool,
    usage: Option<Arc<cuteafd_usage::Store>>,
    gate: cuteafd_api::console_gate::ConsoleGate,
    gateway: Option<GatewayPolicy>,
    /// Verifies a running benchmark's token for usage's bench exemption.
    bench_token: Option<Arc<dyn Fn(&str) -> bool + Send + Sync>>,
    /// The engine's active count for /usage (read from the console snapshot).
    live: Option<cuteafd_usage::http::LiveCount>,
}
/// The serving gateway's model names and hosted search.
#[derive(Clone)]
struct GatewayPolicy {
    official: bool,
    allowed_origins: Vec<String>,
    names_file: Option<String>,
    search: Option<Arc<dyn cuteafd_api::gateway::SearchProvider>>,
}
impl ApiArgs {
    /// Validate sidecar flags together with `--gateway` policy before any GPU
    /// initialization starts.
    pub fn validate_sidecar_cpu(&self, primary_is_lfm3: bool) -> anyhow::Result<()> {
        self.sidecar.validate_cpu(primary_is_lfm3)?;
        if self.sidecar.enabled() {
            anyhow::ensure!(
                self.gateway == "on",
                "in-process sidecars require --gateway on (Anthropic Messages and OpenAI Responses routes must be mounted)"
            );
        }
        Ok(())
    }

    /// Validate sidecar + elastic VMM flags together with `--gateway`, family allowlist,
    /// WSL refusal, and `HOST_CACHE_PLACEMENT=spark` refusal before any GPU initialization starts.
    pub fn validate_sidecar_cpu_for_family(
        &self,
        family: &str,
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode,
    ) -> anyhow::Result<()> {
        self.validate_sidecar_cpu(family == "lfm3")?;
        if !self.sidecar.elastic_vmm_enabled() {
            return Ok(());
        }
        let proc_version = crate::shared::elastic_vmm::read_proc_version()
            .map_err(|_| crate::shared::elastic_vmm::StartupGuardError::UnverifiableHostKernel)?;
        self.sidecar
            .validate_cpu_for_family(family, host_cache_placement, &proc_version)?;
        Ok(())
    }

    /// Where expert paging saves its decode use, also with `--usage off`, which is about requests.
    pub fn saved_use(&self) -> Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir> {
        self.usage_dir.as_deref().map(cuteafd_loader_placement::placement::saved_use::SavedUseDir::new)
    }

    pub fn load(&self) -> anyhow::Result<ApiPolicy> {
        if self.sidecar.enabled() {
            anyhow::ensure!(
                self.gateway == "on",
                "in-process sidecars require --gateway on (Anthropic Messages and OpenAI Responses routes must be mounted)"
            );
        }
        let key = self.api_key_file.as_deref().map(ApiKey::from_file).transpose()?;
        let usage = if self.usage.as_deref() == Some("off") { None } else { Some(cuteafd_usage::Store::open(self.usage_dir.as_deref())?) };
        let gate = self.console_secret_file.as_deref().map(|p| cuteafd_api::console_gate::ConsoleGate::from_file(p, self.console_cookie_secure)).transpose()?.unwrap_or_else(cuteafd_api::console_gate::ConsoleGate::locked);
        let gateway = if self.gateway == "on" {
            let names_file = self.official_model_names_file.as_deref()
                .map(|p| std::fs::read_to_string(p).with_context(|| format!("read {}", p.display()))).transpose()?;
            let search: Option<Arc<dyn cuteafd_api::gateway::SearchProvider>> = match self.gateway_search.as_str() {
                "none" => None,
                "exa" => Some(Arc::new(cuteafd_api::gateway::search::Exa::new(
                    std::env::var("EXA_API_KEY").context("--gateway-search exa needs EXA_API_KEY")?)?)),
                other => match other.strip_prefix("searxng=") {
                    Some(url) => Some(Arc::new(cuteafd_api::gateway::search::Searxng::new(url)?)),
                    None => anyhow::bail!("--gateway-search must be none, exa, or searxng=URL"),
                },
            };
            Some(GatewayPolicy { official: self.official_model_names == "on" || names_file.is_some(), names_file, search,
                allowed_origins: self.gateway_allow_origins.clone() })
        } else { None };
        if let Some(store) = &usage {
            // The server's own secrets never reach the full log, wherever a client pastes them.
            let mut secrets = vec![];
            for file in [&self.api_key_file, &self.console_secret_file].into_iter().flatten() {
                if let Ok(text) = std::fs::read_to_string(file) { secrets.push(text.trim().to_owned()); }
            }
            store.log.set_secrets(secrets);
        }
        Ok(ApiPolicy { key, bench: self.enable_bench, usage, gate, gateway, bench_token: None, live: None })
    }
}
impl ApiPolicy {
    /// Install the gateway mount on a family's profile (`--gateway on`).
    /// `snapshot` holds the tokenizer `count_tokens` uses.
    pub fn serve(&self, profile: ModelProfile, snapshot: &std::path::Path) -> anyhow::Result<ModelProfile> {
        self.serve_with_sidecars(profile, snapshot, registered_process_sidecars())
    }

    fn serve_with_sidecars(
        &self,
        profile: ModelProfile,
        snapshot: &std::path::Path,
        sidecars: Vec<cuteafd_api::sidecar::SidecarEntry>,
    ) -> anyhow::Result<ModelProfile> {
        cuteafd_bench::context::set_thinking_off(profile.encoding.supports_thinking_off());
        let profile = profile.with_tokenizer(snapshot)?;
        let mut profile = profile_with_health(profile);
        let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let (drafter, missing) = crate::shared::draft::report::resolve_serving(
            &cuteafd_bench::context::get(),
            visible.as_deref(),
        );
        if let Some(warning) = missing {
            tracing::error!("{warning}");
        }
        tracing::info!(layout = %drafter.label(), gpu_uuids = ?drafter.gpu_uuids, "resolved serving drafter");
        cuteafd_bench::context::set_drafter(drafter);
        profile.stats_diagnostics = Some(collect_stats);
        profile.expert_paging = Some(Arc::new(crate::shared::experts::cache::steering::Paging::of(snapshot)));
        let sidecar_router = if !sidecars.is_empty() {
            anyhow::ensure!(
                self.gateway.is_some(),
                "in-process sidecars require --gateway on (Anthropic Messages and OpenAI Responses routes must be mounted)"
            );
            let router = Arc::new(cuteafd_api::sidecar::SidecarRouter::new(sidecars)?);
            router.validate_primary_id(&profile.id)?;
            Some(router)
        } else {
            None
        };
        if let Some(policy) = &self.gateway {
            use cuteafd_api::gateway::ModelMap;
            let mut models = if policy.official { ModelMap::official_names(profile.id.clone()) } else { ModelMap::single(profile.id.clone()) };
            if let Some(text) = &policy.names_file { models.apply_names_file(text).map_err(anyhow::Error::msg)?; }
            let snapshot = Some(snapshot.to_path_buf());
            let gate = self.bench.then(|| cuteafd_bench::http::gate(cuteafd_bench::Bench::global()));
            let transcriber = sidecar_router
                .as_ref()
                .and_then(|router| router.realtime_transcriber(gate.clone(), models.accept_any));
            let synthesizer = sidecar_router.as_ref().and_then(|r| r.tts_synthesizer());
            profile.gateway = Some(Arc::new(cuteafd_api::openai::GatewayMount { models, snapshot,
                search: policy.search.clone(),
                transcriber,
                synthesizer,
                gate,
                origins: cuteafd_api::gateway::OriginPolicy { key: self.key.clone(), allowed: policy.allowed_origins.clone() } }));
        }
        if let Some(router) = sidecar_router {
            profile = profile.with_sidecars(router);
        }
        Ok(profile)
    }
    pub fn gateway_auth(&self) -> cuteafd_api::gateway::auth::GatewayAuth {
        cuteafd_api::gateway::auth::GatewayAuth { key: self.key.clone() }
    }
    pub fn app(self, router: axum::Router, hub: Arc<cuteafd_api::openai::ConsoleHub>) -> axum::Router {
        // Token text reaches only viewers holding the console cookie.
        hub.set_gate(self.gate.clone());
        let snapshot_hub = hub.clone();
        let mut this = self;
        this.live = Some(Arc::new(move || {
            serde_json::from_str::<serde_json::Value>(&snapshot_hub.snapshot()).ok()?["g"]["active"].as_u64()
        }));
        let self_ = this;
        let (router, internal) = if self_.bench {
            let bench = cuteafd_bench::Bench::global();
            bench.set_console(hub);
            if let Some(store) = &self_.usage { bench.set_usage(usage_toggle(store.clone())); }
            if let Some(key) = &self_.key { bench.set_api_key(key.clone()); }
            bench.set_console_gate(self_.gate.clone());
            let witness = bench.clone();
            let internal: Arc<dyn Fn(&str, &axum::http::HeaderMap) -> bool + Send + Sync> = Arc::new(move |path, headers| {
                matches!(path, "/v1/chat/completions" | "/v1/completions" | "/v1/models" | "/v1/stats"
                    | cuteafd_api::openai::BENCH_COUNT_PATH)
                    && cuteafd_api::openai::auth::bearer(headers).is_some_and(|token| witness.accepts_internal(token))
            });
            let verify = bench.clone();
            // Learn the served configuration in the background once the API answers.
            let discovering = bench.clone();
            let _ = std::thread::Builder::new().name("bench-discover".into()).spawn(move || discovering.discover());
            (cuteafd_bench::http::mount(router, bench), Some((internal, verify)))
        } else {
            (router.route("/bench", axum::routing::get(cuteafd_api::openai::console::bench_off)), None)
        };
        let mut policy = self_;
        let internal = internal.map(|(internal, verify)| {
            policy.bench_token = Some(Arc::new(move |token: &str| verify.accepts_internal(token)));
            internal
        });
        let router = policy.mount_console(router);
        let router = router.layer(axum::middleware::from_fn_with_state(Auth { key: policy.key.clone(), internal },
            cuteafd_api::openai::auth::require_key));
        policy.track(router)
    }
    /// The cookie-gated usage routes, `/usage` and `/console/unlock`.
    pub fn mount_console(&self, router: axum::Router) -> axum::Router {
        let router = if let Some(store) = &self.usage {
            cuteafd_usage::http::mount_with_live(router, store.clone(), self.gate.clone(), self.live.clone())
        } else { router };
        self.gate.log_location();
        self.gate.mount(router)
    }
    /// The outermost layer: request accounting and full-log capture.
    pub fn track(self, router: axum::Router) -> axum::Router {
        if let Some(store) = self.usage {
            let mut middleware = cuteafd_api::usage::Middleware::new(store);
            if let Some(verify) = self.bench_token { middleware = middleware.with_bench(verify); }
            router.layer(axum::middleware::from_fn_with_state(middleware, cuteafd_api::usage::track))
        } else { router }
    }
}
fn collect_stats(stats: &mut serde_json::Value) {
    crate::shared::probe::graph_capture_stats(stats);
    stats["drafter"] = serde_json::json!(cuteafd_bench::context::drafter());
    if let Some(elastic) = crate::shared::elastic_vmm::elastic_vmm_stats_snapshot() {
        stats["elastic_vmm"] = elastic;
    }
}

/// The bench page's include/skip switch for benchmark requests in usage history.
fn usage_toggle(store: Arc<cuteafd_usage::Store>) -> cuteafd_bench::UsageToggle {
    let read = store.clone();
    cuteafd_bench::UsageToggle {
        get: Arc::new(move || read.settings().record_bench),
        set: Arc::new(move |record| {
            let mut settings = store.settings();
            settings.record_bench = record;
            store.update_settings(settings).map_err(|e| e.to_string())
        }),
    }
}
pub fn catch_scheduler_panic(work: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
    // The worker's state is discarded after unwind; no partially mutated engine is reused.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("scheduler panicked")))
}
/// Borrow scheduler request owners from outside `work`, so fatal diagnostics precede channel closure.
/// Publish while the caller still owns the in-flight reply channels.
pub fn publish_scheduler_failure(error: &anyhow::Error) {
    let reason = format!("scheduler stopped: {error:#}");
    let scoped = SCOPED_ENGINE_HEALTH.with(|slot| slot.borrow().clone());
    if let Some(health) = scoped {
        health.record_failure(reason);
        return;
    }
    cuteafd_transport::health::record_failure(reason);
}

pub fn run_scheduler(work: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<()> {
    run_scheduler_with_health(work, |reason| {
        if let Some(health) = SCOPED_ENGINE_HEALTH.with(|slot| slot.borrow().clone()) {
            health.record_failure(reason);
        } else {
            cuteafd_transport::health::record_failure(reason);
        }
    })
}

fn run_scheduler_with_health(work: impl FnOnce() -> anyhow::Result<()>, publish: impl FnOnce(String)) -> anyhow::Result<()> {
    let result = catch_scheduler_panic(work);
    if let Err(error) = &result {
        let reason = format!("scheduler stopped: {error:#}");
        publish(reason.clone());
        tracing::error!(%reason);
    }
    result
}
pub async fn watch_scheduler(worker: &mut Option<tokio::task::JoinHandle<anyhow::Result<()>>>) {
    let Some(handle) = worker.as_mut() else { std::future::pending::<()>().await; return };
    let result = handle.await;
    worker.take();
    let reason = match result {
        Ok(Ok(())) => "scheduler stopped".into(),
        Ok(Err(error)) => format!("scheduler stopped: {error:#}"),
        Err(error) => format!("scheduler stopped: {error}"),
    };
    tracing::error!(%reason);
    cuteafd_transport::health::record_failure(reason);
    // Stay pending so select keeps polling the HTTP server after worker death.
    std::future::pending::<()>().await;
}
/// Stop monitoring streams immediately, while letting in-flight completions finish.
pub async fn serve_http(listener: tokio::net::TcpListener, router: axum::Router,
    family: &str,
) -> std::io::Result<()> {
    serve_http_until(listener, router, family, cuteafd_bench::shutdown_signal(),
        std::time::Duration::from_secs(10)).await
}

async fn serve_http_until(listener: tokio::net::TcpListener, router: axum::Router,
    family: &str, shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    grace: std::time::Duration,
) -> std::io::Result<()> {
    let drain = cuteafd_api::shutdown::Drain::default();
    let signal_drain = drain.clone();
    let (stopping, stopped) = tokio::sync::oneshot::channel();
    let signal = async move {
        shutdown.await;
        signal_drain.stop_monitors();
        let _ = stopping.send(());
    };
    let http = axum::serve(listener, drain.layer(router)
        .into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(signal).into_future();
    let server = async {
        http.await?;
        drain.sessions_finished().await;
        Ok(())
    };
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => result,
        _ = stopped => match tokio::time::timeout(grace, &mut server).await {
            Ok(result) => result,
            Err(_) => {
                drain.stop_requests();
                // Dropping Axum's listener future does not cancel spawned connection tasks.
                // The body middleware cancels those tasks' work before producer shutdown.
                let result = tokio::time::timeout(std::time::Duration::from_secs(1), &mut server).await;
                tracing::warn!(family, ?grace, "HTTP completion grace elapsed; cancelled remaining requests");
                result.unwrap_or(Ok(()))
            }
        }
    }
}

/// A server from the moment its engine is ready: `open` makes the router and binds the port, and HTTP is served until
/// shutdown. However that ends, also with an error of `open` or of HTTP, this waits for the scheduler's worker, so that
/// the engine lets go of its cards and Sparks in order; for as long as [`finish_scheduler`] does, since a worker that hangs
/// must not keep the process alive. The worker ends when its queue closes: `open` owns every sender of it.
pub async fn serve_ready<F>(worker: tokio::task::JoinHandle<anyhow::Result<()>>, family: &str, open: impl FnOnce() -> F) -> anyhow::Result<()>
where F: std::future::Future<Output = anyhow::Result<(tokio::net::TcpListener, axum::Router)>> {
    let mut worker = Some(worker);
    let served = async {
        let (listener, router) = open().await?;
        cuteafd_bench::ready(&listener);
        crate::shared::memory_report::log("ready");
        tokio::select! {
            served = serve_http(listener, router, family) => Ok(served?),
            _ = watch_scheduler(&mut worker) => unreachable!(),
        }
    }.await;
    let joined = finish_scheduler(&mut worker, family).await;
    // What ended the server says more than what its worker made of that.
    served.and(joined)
}

/// Only called after the listener stops: a broken peer must not prevent trace drain.
pub async fn finish_scheduler(worker: &mut Option<tokio::task::JoinHandle<anyhow::Result<()>>>, family: &str) -> anyhow::Result<()> {
    let Some(worker) = worker.take() else { return Ok(()) };
    finish_scheduler_with_timeout(worker, family, std::time::Duration::from_secs(10)).await
}

async fn finish_scheduler_with_timeout(worker: tokio::task::JoinHandle<anyhow::Result<()>>, family: &str, timeout: std::time::Duration) -> anyhow::Result<()> {
    match tokio::time::timeout(timeout, worker).await {
        Ok(result) => result.context("serving worker join")?,
        Err(_) => { tracing::warn!(family, ?timeout, "serving worker did not stop; draining available traces"); Ok(()) }
    }
}

fn profile_with_health(mut profile: ModelProfile) -> ModelProfile {
    profile.engine_health = Some(HealthWitness(Arc::new(cuteafd_transport::health::failure_reason)));
    profile
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_audio_fallback_preserves_one_lt_plan() -> anyhow::Result<()> {
        let mut args = SidecarArgs {
            asr_peer: Some("127.0.0.1:9103".into()), tts_peer: Some("127.0.0.1:9103".into()),
            asr_spark_rank: Some(0), tts_spark_rank: Some(0), ..Default::default()
        };
        use cuteafd_loader_plan::plan::sidecar::{SM121_CUBLAS_INIT_BYTES, SM121_CUBLAS_THREAD_BYTES};
        use SidecarKind::{Asr, Tts};
        let thread = Some(SM121_CUBLAS_THREAD_BYTES);
        let first = Some(SM121_CUBLAS_THREAD_BYTES + SM121_CUBLAS_INIT_BYTES);
        // Native arenas, page tables, thread, host runtime and RPC per role.
        // ASR also pays cuFFT. TTS owns GEMM and Lt first use by default.
        assert_eq!(args.spark_audio_charges(Asr)?, (Some(3_055_822_208), thread));
        assert_eq!(args.spark_audio_charges(Tts)?, (Some(3_519_170_352), first));
        args.asr_deduction_bytes = Some(3_415_958_912);
        assert_eq!(args.spark_audio_charges(Tts)?, (Some(3_159_033_648), thread));
        args.asr_deduction_bytes = Some(3_257_283_968); // GEMM-only media, ASR owns Lt.
        assert_eq!(args.spark_audio_charges(Asr)?, (args.asr_deduction_bytes, thread));
        assert_eq!(args.spark_audio_charges(Tts)?, (Some(3_159_033_648), thread));

        // Complete TTS flags stand alone, but ambiguous ASR flags must be diagnosable.
        args.tts_deduction_bytes = Some(3_519_170_352);
        args.tts_blas_bytes = first;
        assert_eq!(args.spark_audio_charges(Tts)?, (args.tts_deduction_bytes, first));
        let message = args.spark_audio_charges(Asr).unwrap_err().to_string();
        assert!(message.contains("Some(3257283968)") && message.contains("Some(3519170352)"));
        assert!(message.contains("3055822208") && message.contains("expected one of"));
        args.tts_spark_rank = Some(1);
        assert_eq!(args.spark_audio_charges(Asr)?, (args.asr_deduction_bytes, None));
        Ok(())
    }

    #[tokio::test]
    async fn every_serving_profile_publishes_draft_totals_and_startup_layout() {
        use axum::{body::Body, http::Request};
        use tower::ServiceExt;
        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(snapshot.path());
        let policy = ApiArgs::default().load().unwrap();
        let profile = cuteafd_api::openai::ModelProfile::new("test", cuteafd_api::openai::ModelEncoding::DeepseekV41);
        let profile = policy.serve(profile, snapshot.path()).unwrap();
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let router = cuteafd_api::openai::router_for_model(tx, Default::default(),
            Arc::new(std::sync::Mutex::new(serde_json::json!({"verify":{"drafted_tokens":99}}))),
            std::time::Duration::from_secs(1), cuteafd_api::openai::ConsoleHub::disabled(), profile);
        let response = router.oneshot(Request::get("/v1/stats").body(Body::empty()).unwrap()).await.unwrap();
        let stats: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(stats["drafter"], serde_json::json!({"kind":"none", "placement":null,
            "ranks":[], "lead":null, "arena_bytes":[]}));
        assert!(stats["totals"]["draft_verify_passes"].is_u64());
        assert!(stats["totals"]["accepted_drafts"].is_u64());
        assert_eq!(stats["verify"]["drafted_tokens"], 99, "preserve private diagnostics");
    }

    #[tokio::test]
    async fn every_family_profile_publishes_shared_graph_phase_and_exchange_stats() {
        use axum::{body::Body, http::Request};
        use cuteafd_api::openai::{chat, ModelEncoding, ModelProfile};
        use tower::ServiceExt;

        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(snapshot.path());
        let kimi_dir = tempfile::tempdir().unwrap();
        let mut added = serde_json::Map::new();
        for (id, content) in [(163587, "<|open|>"), (163588, "<|close|>"), (163589, "<|sep|>"), (163586, "<|end_of_msg|>")] {
            added.insert(id.to_string(), serde_json::json!({"content": content}));
        }
        std::fs::write(kimi_dir.path().join("tokenizer_config.json"),
            serde_json::json!({"added_tokens_decoder": added}).to_string()).unwrap();
        std::fs::write(kimi_dir.path().join("generation_config.json"),
            serde_json::json!({"eos_token_id": 163586}).to_string()).unwrap();
        std::fs::write(kimi_dir.path().join("config.json"),
            serde_json::json!({"model_type": "kimi_k3"}).to_string()).unwrap();

        let template = "{{ messages[0].content }}";
        let glm = Arc::new(chat::glm5::GlmEncoding::new(template, chat::glm5::GlmTokenIds {
            eos: vec![1], think_close: 2, tool_call: [3, 4], turn_markers: vec![],
        }).unwrap());
        let qwen = Arc::new(chat::qwen4::QwenEncoding::new(template, chat::qwen4::QwenTokenIds {
            eos: vec![1], think_close: 2, tool_call: [3, 4], turn_markers: vec![],
        }).unwrap());
        let lfm3 = Arc::new(chat::lfm3::Lfm3Encoding::new(template, chat::lfm3::Lfm3TokenIds {
            eos: vec![1], think_close: 2, tool_call: [3, 4], turn_markers: vec![],
        }, None).unwrap());
        let kimi = Arc::new(chat::kimi::KimiEncoding::from_snapshot(kimi_dir.path()).unwrap());
        let minimax = Arc::new(chat::minimax::MiniMaxEncoding::new(template, chat::minimax::MiniMaxTokenIds {
            eos: vec![1], think: [2, 3], namespace: 4, tool_call: [5, 6], turn_markers: vec![],
        }).unwrap());
        let step5 = Arc::new(chat::step5::Step5Encoding::new(template, chat::step5::Step5TokenIds {
            bos: 0, eos: vec![1], think_close: 2, tool_call: [3, 4], turn_markers: vec![],
        }, "<s>".into()).unwrap());
        let hy4 = Arc::new(chat::hy4_flash::Hy4Encoding::new(template, chat::hy4_flash::Hy4TokenIds {
            eos: vec![1],
            think_open: 2,
            think_close: 3,
            tools: chat::hy4_flash::Hy4ToolTokens {
                tool_calls: [4, 5],
                tool_call: [6, 7],
                arg_key: [8, 9],
                arg_value: [10, 11],
            },
            turn_markers: vec![],
        }).unwrap());
        let inkling = Arc::new(chat::inkling2::InklingEncoding::new(template, chat::inkling2::InklingTokenIds {
            eos: vec![1], message_model: 2, thinking: 3, text: 4, invoke_tool_json: 5, end_message: 6,
        }).unwrap());
        let muse = Arc::new(chat::muse::MuseEncoding::new(template, chat::muse::MuseTokenIds {
            bos: 0, eos: vec![1], start: 2, message: 3, end_of_message: 4,
        }, "<s>".into()).unwrap());
        let mistral = Arc::new(chat::mistral::MistralEncoding::new(template, chat::mistral::MistralTokenIds {
            eos: vec![1], think: [2, 3], tool_calls: 4, args: 5, turn_markers: vec![],
        }, "<s>".into(), "</s>".into()).unwrap());

        let families = [
            ("deepseek_v4", ModelEncoding::DeepseekV4),
            ("deepseek_v41", ModelEncoding::DeepseekV41),
            ("glm5", ModelEncoding::Glm(glm.clone())),
            ("glm5_flash", ModelEncoding::Glm(glm)),
            ("kimi_k3", ModelEncoding::Kimi(kimi)),
            ("qwen4", ModelEncoding::Qwen(qwen.clone())),
            ("qwen3_5", ModelEncoding::Qwen(qwen.clone())),
            ("lfm3", ModelEncoding::Lfm3(lfm3)),
            ("mimo_v2", ModelEncoding::Qwen(qwen)),
            ("minimax_m3", ModelEncoding::MiniMax(minimax)),
            ("step5", ModelEncoding::Step5(step5)),
            ("hy4_flash", ModelEncoding::Hy4Flash(hy4)),
            ("inkling2", ModelEncoding::Inkling(inkling.clone())),
            ("inkling2_mini", ModelEncoding::Inkling(inkling)),
            ("muse_spark", ModelEncoding::Muse(muse)),
            ("mistral_large4", ModelEncoding::Mistral(mistral)),
        ];
        let policy = ApiArgs::default().load().unwrap();
        for (family, encoding) in families {
            let profile = policy.serve(ModelProfile::new(family, encoding), snapshot.path()).unwrap();
            let (tx, _rx) = tokio::sync::mpsc::channel(1);
            let router = cuteafd_api::openai::router_for_model(
                tx,
                Default::default(),
                Arc::new(std::sync::Mutex::new(serde_json::json!({"active": 2}))),
                std::time::Duration::from_secs(1),
                cuteafd_api::openai::ConsoleHub::disabled(),
                profile,
            );
            let response = router.oneshot(Request::get("/v1/stats").body(Body::empty()).unwrap()).await.unwrap();
            let stats: serde_json::Value = serde_json::from_slice(
                &axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap(),
            ).unwrap();
            // Shared graph group.
            assert!(stats["graph_captures"].is_u64(), "{family}: missing graph_captures");
            assert!(stats["graph_capture_sites"].is_array(), "{family}: missing graph_capture_sites");
            assert!(stats["graph_capture_site_deltas"].is_array(), "{family}: missing graph_capture_site_deltas");
            assert!(stats["graph_cache"].is_array(), "{family}: missing graph_cache");
            assert!(stats["graph_missing_variants"].is_array(), "{family}: missing graph_missing_variants");
            assert!(stats["graph_instantiate_ns"].is_u64(), "{family}: missing graph_instantiate_ns");
            // Shared phase group.
            let phases = &stats["phases"];
            for phase in ["prefill_round", "decode_call", "decode_call_with_prefill_waiting", "idle_wait"] {
                assert!(phases["phase_ns_total"][phase].is_u64(), "{family}: missing phases.phase_ns_total.{phase}");
            }
            assert!(phases["phase_ns_total"].get("graph_instantiate").is_none(),
                "{family}: graph_instantiate must not be duplicated under phases");
            assert!(phases["rounds_total"]["prefill"].is_u64(), "{family}: missing rounds_total.prefill");
            assert!(phases["rounds_total"]["decode_calls"].is_u64(), "{family}: missing rounds_total.decode_calls");
            assert!(phases["decode_call_members_total"].is_u64(), "{family}: missing decode_call_members_total");
            assert!(phases["prefill_prompt_rounds_total"].is_u64(), "{family}: missing prefill_prompt_rounds_total");
            assert!(phases["prefill_queue_wait_ns_total"].is_u64(), "{family}: missing prefill_queue_wait_ns_total");
            assert_eq!(phases["active_decode"], 2, "{family}: active_decode must mirror published active count");
            // Shared exchange group.
            let exchange = &stats["exchange"];
            for key in ["staging", "post", "wait"] {
                assert!(exchange["wave_ns_total"][key].is_u64(), "{family}: missing exchange.wave_ns_total.{key}");
            }
            assert!(exchange["waves_total"].is_u64(), "{family}: missing exchange.waves_total");
            assert!(exchange["wave_rows_total"].is_u64(), "{family}: missing exchange.wave_rows_total");
            assert!(exchange["reply_plane_bytes_total"].is_u64(), "{family}: missing exchange.reply_plane_bytes_total");
            for key in ["busy_ns_total", "idle_ns_total", "units_total"] {
                assert_eq!(exchange["expert_prefill_units"][key].as_array().unwrap().len(),
                    cuteafd_core::MAX_SPARK_WORLD, "{family}: bad expert_prefill_units.{key}");
            }
        }
    }

    #[test]
    fn sigterm_closes_monitor_but_preserves_completion_grace() {
        const CHILD: &str = "CUTEAFD_HTTP_DRAIN_CHILD";
        if std::env::var_os(CHILD).is_some() {
            tokio::runtime::Runtime::new().unwrap().block_on(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let (queue, _requests) = tokio::sync::mpsc::channel(1);
                // The completion stays in flight until the monitor has ended:
                // a monitor that waited for in-flight completions (or for the
                // 10 s grace) never ends before it, and the completion is then
                // cut off. An ordering proof, not a wall-clock bound.
                let gate = Arc::new(tokio::sync::Notify::new());
                let completion_gate = gate.clone();
                let router = cuteafd_api::openai::router(queue).route("/completion-fixture", axum::routing::get(move || {
                    let gate = completion_gate.clone();
                    async move {
                        let stream = async_stream::stream! {
                            yield Ok::<_, std::convert::Infallible>("data: started\n\n");
                            gate.notified().await;
                            yield Ok("data: [DONE]\n\n");
                        };
                        axum::body::Body::from_stream(stream)
                    }
                }));
                let clients = tokio::spawn(async move {
                    let client = reqwest::Client::new();
                    let monitor = client.get(format!("http://{address}/v1/console/events")).send().await.unwrap();
                    let mut completion = client.get(format!("http://{address}/completion-fixture")).send().await.unwrap();
                    assert!(completion.chunk().await.unwrap().is_some());
                    println!("TRACE_SERVER_READY {}", std::process::id());
                    use std::io::Write;
                    std::io::stdout().flush().unwrap();
                    let text = monitor.text().await.unwrap();
                    assert!(text.contains("data:"));
                    // The monitor stopped while the completion was still held.
                    gate.notify_one();
                    assert!(completion.text().await.unwrap().contains("[DONE]"), "completion cut off during grace");
                });
                crate::shared::api::serve_http(listener, router, "trace fixture").await.unwrap();
                clients.await.unwrap();
            });
            return;
        }
        let mut child = std::process::Command::new("/usr/bin/timeout")
            .args(["--signal=KILL", "120"]).arg(std::env::current_exe().unwrap())
            .args(["--exact", "shared::api::tests::sigterm_closes_monitor_but_preserves_completion_grace", "--nocapture"])
            .env(CHILD, "1").stdout(std::process::Stdio::piped()).spawn().unwrap();
        use std::io::BufRead;
        let reader = std::io::BufReader::new(child.stdout.take().unwrap());
        let mut signalled = false;
        for line in reader.lines() {
            let line = line.unwrap();
            if let Some((_, pid)) = line.split_once("TRACE_SERVER_READY ") {
                assert!(std::process::Command::new("/bin/kill").args(["-TERM", pid.trim()]).status().unwrap().success());
                signalled = true;
            }
        }
        assert!(child.wait().unwrap().success());
        assert!(signalled);
    }

    #[tokio::test]
    async fn stalled_completion_is_cancelled_after_its_grace() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (signal, shutdown) = tokio::sync::oneshot::channel();
        let router = axum::Router::new().route("/stalled", axum::routing::get(|| async {
            let stream = async_stream::stream! {
                yield Ok::<_, std::convert::Infallible>("started");
                std::future::pending::<()>().await;
            };
            axum::body::Body::from_stream(stream)
        }));
        let server = tokio::spawn(serve_http_until(listener, router, "stalled fixture",
            async { let _ = shutdown.await; }, std::time::Duration::from_millis(30)));
        let mut response = reqwest::get(format!("http://{address}/stalled")).await.unwrap();
        assert!(response.chunk().await.unwrap().is_some());
        let start = std::time::Instant::now();
        signal.send(()).unwrap();
        // Hang guards only; the lower bound is the grace under test.
        assert!(tokio::time::timeout(std::time::Duration::from_secs(30), response.text()).await.unwrap().unwrap().is_empty());
        assert!(start.elapsed() >= std::time::Duration::from_millis(25));
        tokio::time::timeout(std::time::Duration::from_secs(30), server).await.unwrap().unwrap().unwrap();
    }

    #[tokio::test]
    async fn scheduler_join_is_only_after_http_ends_and_is_bounded() {
        let (finish, wait) = tokio::sync::oneshot::channel();
        let mut worker = Some(tokio::spawn(async { let _ = wait.await; Ok(()) }));
        let mut served = false;
        tokio::select! {
            _ = async { served = true; } => (),
            _ = watch_scheduler(&mut worker) => panic!("watch must stay pending"),
        }
        assert!(served && worker.is_some());
        finish.send(()).unwrap();
        finish_scheduler(&mut worker, "fixture").await.unwrap();
        assert!(worker.is_none());
        let worker = tokio::spawn(std::future::pending::<anyhow::Result<()>>());
        let abort = worker.abort_handle();
        finish_scheduler_with_timeout(worker, "stuck fixture", std::time::Duration::from_millis(1)).await.unwrap();
        abort.abort();
    }

    #[tokio::test]
    async fn a_server_that_cannot_open_still_joins_its_scheduler() {
        for worker_fails in [false, true] {
            let (queue, mut receive) = tokio::sync::mpsc::channel::<()>(1);
            let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let seen = ended.clone();
            let worker = tokio::spawn(async move {
                while receive.recv().await.is_some() {}
                seen.store(true, std::sync::atomic::Ordering::SeqCst);
                anyhow::ensure!(!worker_fails, "the engine broke as well");
                Ok(())
            });
            let error = serve_ready(worker, "fixture", || async move {
                let _queue = queue;
                anyhow::bail!("the port is taken")
            }).await.unwrap_err();
            assert!(ended.load(std::sync::atomic::Ordering::SeqCst), "returned before the worker ended");
            assert_eq!(error.to_string(), "the port is taken");
        }
    }

    #[test]
    fn scheduler_error_is_published_before_request_owners_close() {
        use tracing_subscriber::{layer::SubscriberExt, Layer};
        use std::sync::Mutex;
        struct Observe {
            client: Arc<Mutex<tokio::sync::mpsc::UnboundedReceiver<()>>>,
            messages: Arc<Mutex<Vec<String>>>,
        }
        impl<S: tracing::Subscriber> Layer<S> for Observe {
            fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
                assert_eq!(*event.metadata().level(), tracing::Level::ERROR);
                assert!(!self.client.lock().unwrap().is_closed());
                struct Message(String);
                impl tracing::field::Visit for Message {
                    fn record_debug(&mut self, _: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                        self.0.push_str(&format!("{value:?}"));
                    }
                }
                let mut message = Message(String::new());
                event.record(&mut message);
                self.messages.lock().unwrap().push(message.0);
            }
        }
        let (owner, client) = tokio::sync::mpsc::unbounded_channel();
        let client = Arc::new(Mutex::new(client));
        let messages = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(Observe {
            client: client.clone(), messages: messages.clone(),
        });
        let published = std::cell::RefCell::new(None);
        let result = cuteafd_core::test_tracing::with_default(subscriber, || run_scheduler_with_health(|| {
            assert!(!owner.is_closed());
            Err(anyhow::anyhow!("underlying CUDA failure")).context("decode scheduler")
        }, |reason| {
            assert!(!client.lock().unwrap().is_closed());
            published.replace(Some(reason));
        }));
        assert_eq!(published.into_inner().as_deref(), Some("scheduler stopped: decode scheduler: underlying CUDA failure"));
        assert_eq!(format!("{:#}", result.unwrap_err()), "decode scheduler: underlying CUDA failure");
        let messages = messages.lock().unwrap();
        assert_eq!(messages.len(), 1);
        assert!(messages[0].contains("decode scheduler: underlying CUDA failure"));
        assert!(!client.lock().unwrap().is_closed());
        drop(owner);
        assert!(client.lock().unwrap().is_closed());
    }

    #[test]
    fn scheduler_panic_publishes_health_without_touching_the_process_latch() {
        let mut published = None;
        let result = run_scheduler_with_health(|| panic!("scheduler fixture"), |reason| published = Some(reason));
        assert!(result.is_err());
        assert_eq!(published.as_deref(), Some("scheduler stopped: scheduler panicked"));
    }

    #[tokio::test]
    async fn default_has_no_benchmark_routes_and_keyed_auth_is_outermost() {
        use axum::{body::Body, http::StatusCode};
        use tower::ServiceExt;
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let app = ApiArgs::default().load().unwrap().app(cuteafd_api::openai::router(tx),
            cuteafd_api::openai::ConsoleHub::disabled());
        assert_eq!(app.clone().oneshot(axum::http::Request::get("/v1/bench/status").body(Body::empty()).unwrap())
            .await.unwrap().status(), StatusCode::NOT_FOUND);
        // The page itself says the runner is off instead of 404.
        let page = app.oneshot(axum::http::Request::get("/bench").body(Body::empty()).unwrap()).await.unwrap();
        assert_eq!(page.status(), StatusCode::OK);
        let body = axum::body::to_bytes(page.into_body(), 1 << 20).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("ENABLE_BENCH=on"));
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        let app = ApiPolicy { key: Some(ApiKey::new("secret").unwrap()), bench: false, usage: None, gate: cuteafd_api::console_gate::ConsoleGate::locked(), gateway: None, bench_token: None, live: None }.app(
            cuteafd_api::openai::router(tx), cuteafd_api::openai::ConsoleHub::disabled());
        assert_eq!(app.clone().oneshot(axum::http::Request::post("/v1/chat/completions")
            .body(Body::from("malformed")).unwrap()).await.unwrap().status(), StatusCode::UNAUTHORIZED);
        assert_eq!(app.oneshot(axum::http::Request::get("/health").body(Body::empty()).unwrap())
            .await.unwrap().status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    #[tokio::test]
    async fn usage_off_preserves_chat_headers_and_body() {
        use axum::{body::Body, http::Request};
        use tower::ServiceExt;
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        let original = cuteafd_api::openai::router(tx);
        let policy = ApiArgs { usage: Some("off".into()), ..Default::default() }.load().unwrap();
        assert!(policy.usage.is_none());
        let tracked = policy.app(original.clone(), cuteafd_api::openai::ConsoleHub::disabled());
        let make = || Request::post("/v1/chat/completions").header("content-type", "application/json").body(Body::from("{}" )).unwrap();
        let baseline = original.oneshot(make()).await.unwrap();
        let result = tracked.oneshot(make()).await.unwrap();
        assert_eq!(baseline.status(), result.status());
        assert_eq!(baseline.headers(), result.headers());
        assert_eq!(axum::body::to_bytes(baseline.into_body(), 4096).await.unwrap(), axum::body::to_bytes(result.into_body(), 4096).await.unwrap());
    }
    /// The server's API key and console secret are scrubbed from logged payloads.
    #[tokio::test]
    async fn server_secrets_never_reach_the_full_log() {
        use axum::{body::Body, http::Request};
        use tower::ServiceExt;
        let dir = tempfile::tempdir().unwrap();
        let key = dir.path().join("key");
        std::fs::write(&key, "sk-local-SERVER-KEY-777\n").unwrap();
        let secret = dir.path().join("secret");
        std::fs::write(&secret, "e".repeat(64)).unwrap();
        let usage = dir.path().join("usage");
        let policy = ApiArgs { api_key_file: Some(key), console_secret_file: Some(secret), usage_dir: Some(usage.clone()), ..Default::default() }.load().unwrap();
        let store = policy.usage.clone().unwrap();
        let router = axum::Router::new().route("/v1/chat/completions", axum::routing::post(|_: axum::body::Bytes| async { "{}" }));
        let app = policy.app(router, cuteafd_api::openai::ConsoleHub::disabled());
        let body = format!(r#"{{"messages":[{{"role":"user","content":"my key is sk-local-SERVER-KEY-777 and {}"}}]}}"#, "e".repeat(64));
        let r = app.oneshot(Request::post("/v1/chat/completions").header("Authorization", "Bearer sk-local-SERVER-KEY-777")
            .body(Body::from(body)).unwrap()).await.unwrap();
        axum::body::to_bytes(r.into_body(), 4096).await.unwrap();
        store.log.flush().unwrap();
        store.flush().unwrap();
        let full = store.log.get(&store.rows().unwrap()[0].rid).unwrap().unwrap();
        assert!(full["request"]["messages"][0]["content"].as_str().unwrap().contains("[REDACTED]"));
        for entry in std::fs::read_dir(&usage).unwrap() {
            let text = String::from_utf8_lossy(&std::fs::read(entry.unwrap().path()).unwrap()).into_owned();
            assert!(!text.contains("SERVER-KEY-777") && !text.contains(&"e".repeat(64)));
        }
    }
    #[test]
    fn usage_is_on_unless_turned_off() {
        assert!(ApiArgs::default().load().unwrap().usage.is_some());
        assert!(ApiArgs { usage: Some("off".into()), ..Default::default() }.load().unwrap().usage.is_none());
    }
    #[test]
    fn serving_requires_a_real_snapshot_tokenizer() {
        let snapshot = tempfile::tempdir().unwrap();
        let policy = ApiArgs::default().load().unwrap();
        let profile = cuteafd_api::openai::ModelProfile::new("test", cuteafd_api::openai::ModelEncoding::DeepseekV41);
        assert!(policy.serve(profile, snapshot.path()).is_err());
    }

    #[test]
    fn scheduler_panic_becomes_terminal_error() {
        let stopped = catch_scheduler_panic(|| panic!("private scheduler payload"));
        assert_eq!(stopped.unwrap_err().to_string(), "scheduler panicked");
        assert!(catch_scheduler_panic(|| Ok(())).is_ok());
        assert_eq!(catch_scheduler_panic(|| anyhow::bail!("worker failed")).unwrap_err().to_string(), "worker failed");
    }
    #[test]
    fn benchmark_controls_need_no_api_key() {
        assert!(ApiArgs { enable_bench: true, api_key_file: None, ..Default::default() }.load().is_ok());
    }

    #[tokio::test]
    async fn sidecar_engine_health_fault_never_poisons_primary_health() {
        let sidecar = EngineHealth::new();
        assert!(sidecar.is_healthy());
        assert!(sidecar.reason().is_none());
        let primary_before = cuteafd_transport::health::failure_reason();
        {
            let _guard = scope_engine_health(sidecar.clone());
            publish_scheduler_failure(&anyhow::anyhow!("sidecar cuda fault"));
        }
        assert!(!sidecar.is_healthy());
        assert!(sidecar.reason().unwrap().contains("sidecar cuda fault"));
        assert_eq!(
            cuteafd_transport::health::failure_reason(),
            primary_before,
            "sidecar health fault must not affect process-global primary health"
        );

        let panic_health = EngineHealth::new();
        let handle = tokio::spawn(async move {
            panic!("boom");
        });
        watch_sidecar_scheduler(handle, panic_health.clone()).await;
        assert!(!panic_health.is_healthy());
        assert!(panic_health.reason().unwrap().contains("sidecar scheduler panicked"));
        assert_eq!(cuteafd_transport::health::failure_reason(), primary_before);

        // `run_scheduler` inside a sidecar health scope must route both errors
        // and panics ONLY into the sidecar's `EngineHealth`, never touching the
        // primary process's `cuteafd_transport::health`.
        let scoped_err = EngineHealth::new();
        {
            let _guard = scope_engine_health(scoped_err.clone());
            assert!(run_scheduler(|| Err(anyhow::anyhow!("sidecar loop error"))).is_err());
        }
        assert!(!scoped_err.is_healthy());
        assert!(scoped_err.reason().unwrap().contains("sidecar loop error"));
        assert_eq!(cuteafd_transport::health::failure_reason(), primary_before);

        let scoped_panic = EngineHealth::new();
        {
            let _guard = scope_engine_health(scoped_panic.clone());
            assert!(run_scheduler(|| panic!("sidecar loop panic")).is_err());
        }
        assert!(!scoped_panic.is_healthy());
        assert!(scoped_panic.reason().unwrap().contains("scheduler panicked"));
        assert_eq!(cuteafd_transport::health::failure_reason(), primary_before);
    }

    #[test]
    fn sidecar_args_cpu_validation_and_alias_resolution() {
        let default = SidecarArgs::default();
        assert!(!default.enabled());
        default.validate_cpu(false).unwrap();
        default.validate_cpu(true).unwrap();

        let valid = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            lfm3_pool_tokens: 131_072,
            lfm3_max_sequences: 8,
            lfm3_aliases: vec!["claude-haiku-*=lfm3".into(), "fast".into()],
            ..Default::default()
        };
        valid.validate_cpu(false).unwrap();
        assert!(valid.validate_cpu(true).is_err(), "lfm3 primary cannot attach lfm3 sidecar");
        let aliases = valid.resolved_aliases("LiquidAI/LFM3-1.7B-NVFP4").unwrap();
        assert_eq!(aliases, vec!["lfm3", "claude-haiku-*", "fast"]);

        let mut drafting = SidecarArgs { lfm3_draft: Some("/fixture/draft".into()), ..valid.clone() };
        drafting.validate_cpu(false).unwrap();
        drafting.elastic_vmm = "on".into();
        assert!(drafting.validate_cpu(false).is_err());
        drafting.elastic_vmm = "off".into();
        drafting.lfm3_snapshot = None;
        assert!(drafting.validate_cpu(false).is_err());

        let bad_pool = SidecarArgs { lfm3_pool_tokens: 100, ..valid.clone() };
        assert!(bad_pool.validate_cpu(false).is_err());
        let bad_conc = SidecarArgs { lfm3_max_sequences: 0, ..valid.clone() };
        assert!(bad_conc.validate_cpu(false).is_err());
        let bad_prefill = SidecarArgs { lfm3_prefill_rows: Some(8192), ..valid.clone() };
        assert!(bad_prefill.validate_cpu(false).is_err());
        let bad_alias = SidecarArgs { lfm3_aliases: vec!["*".into()], ..valid.clone() };
        assert!(bad_alias.validate_cpu(false).is_err());
        let bad_target = SidecarArgs { lfm3_aliases: vec!["x=other".into()], ..valid };
        assert!(bad_target.validate_cpu(false).is_err());
    }

    #[test]
    fn sidecar_args_resolved_model_id_matches_snapshot_derived_id_for_aliases() {
        // Without explicit --sidecar-lfm3-model-id, validate_cpu must resolve
        // the canonical ID from the HF snapshot path so aliases targeting that
        // snapshot-derived ID are accepted consistently with InProcessSidecarSpec.
        let snapshot = PathBuf::from(
            "/hf/hub/models--CustomOrg--LFM3-Custom/snapshots/0123456789abcdef0123456789abcdef01234567",
        );
        let args = SidecarArgs {
            lfm3_snapshot: Some(snapshot),
            lfm3_model_id: None,
            lfm3_aliases: vec!["fast=CustomOrg/LFM3-Custom".into()],
            ..Default::default()
        };
        assert_eq!(args.resolved_model_id(), "CustomOrg/LFM3-Custom");
        args.validate_cpu(false)
            .expect("alias targeting snapshot-derived canonical model ID must be accepted");
        let aliases = args.resolved_aliases(&args.resolved_model_id()).unwrap();
        assert_eq!(aliases, vec!["lfm3", "fast"]);
    }

    #[test]
    fn sidecar_rejects_gateway_off_at_load_and_validate_cpu() {
        let mut api = ApiArgs::default();
        api.gateway = "off".into();
        api.sidecar.lfm3_snapshot = Some(PathBuf::from("/fixture/lfm3"));
        let err = api.validate_sidecar_cpu(false).unwrap_err().to_string();
        assert!(err.contains("--gateway on"), "unexpected error: {err}");
        let load_err = api.load().err().expect("load must reject --gateway off with sidecar").to_string();
        assert!(load_err.contains("--gateway on"), "unexpected error: {load_err}");

        // Without sidecars, --gateway off remains valid.
        let mut off_no_sidecar = ApiArgs::default();
        off_no_sidecar.gateway = "off".into();
        off_no_sidecar.validate_sidecar_cpu(false).unwrap();
        assert!(off_no_sidecar.load().is_ok());
    }

    #[test]
    fn sidecar_asr_args_validation_coexistence_and_gateway_requirement() {
        let valid_asr = SidecarArgs {
            asr_snapshot: Some(PathBuf::from("/fixture/qwen3-asr")),
            asr_pool_tokens: 8192,
            asr_max_new_tokens: 4096,
            asr_aliases: vec!["whisper-1".into(), "stt=qwen3-asr".into()],
            ..Default::default()
        };
        assert!(valid_asr.enabled());
        assert!(valid_asr.asr_enabled());
        assert!(!valid_asr.lfm3_enabled());
        // ASR sidecar is allowed even when the primary family is LFM3.
        valid_asr.validate_cpu(false).unwrap();
        valid_asr.validate_cpu(true).unwrap();
        let aliases = valid_asr.resolved_asr_aliases("Qwen/Qwen3-ASR-0.6B").unwrap();
        assert_eq!(aliases, vec!["qwen3-asr", "whisper-1", "stt"]);

        // Pool tokens must be >= 4096 and a multiple of 64.
        let bad_pool_small = SidecarArgs { asr_pool_tokens: 2048, ..valid_asr.clone() };
        assert!(bad_pool_small.validate_cpu(false).is_err());
        let bad_pool_align = SidecarArgs { asr_pool_tokens: 8193, ..valid_asr.clone() };
        assert!(bad_pool_align.validate_cpu(false).is_err());
        // max_new_tokens must be in 1..=4096.
        let bad_max_new_zero = SidecarArgs { asr_max_new_tokens: 0, ..valid_asr.clone() };
        assert!(bad_max_new_zero.validate_cpu(false).is_err());
        let bad_max_new_big = SidecarArgs { asr_max_new_tokens: 4097, ..valid_asr.clone() };
        assert!(bad_max_new_big.validate_cpu(false).is_err());

        // Coexistence with LFM3 sidecar succeeds when aliases are disjoint...
        let both = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            lfm3_aliases: vec!["fast".into()],
            ..valid_asr.clone()
        };
        both.validate_cpu(false).unwrap();
        // ...and fails closed if an alias collides across LFM3 and ASR.
        let collide = SidecarArgs {
            lfm3_aliases: vec!["whisper-1".into()],
            ..both
        };
        assert!(collide.validate_cpu(false).is_err());

        // --gateway off is rejected when ASR sidecar is enabled.
        let mut api = ApiArgs::default();
        api.gateway = "off".into();
        api.sidecar = valid_asr.clone();
        assert!(api.validate_sidecar_cpu(false).is_err());
        assert!(api.load().is_err());

        // Remote-only ASR options without `--sidecar-asr-peer` MUST fail closed, both
        // standalone and when paired with a local `--sidecar-asr-snapshot`.
        let remote_only_cases: Vec<SidecarArgs> = vec![
            SidecarArgs {
                asr_auth_file: Some(PathBuf::from("/run/cuteafd/sidecar/auth.key")),
                ..Default::default()
            },
            SidecarArgs {
                asr_plan_hash: Some("a".repeat(64)),
                ..Default::default()
            },
            SidecarArgs {
                asr_spark_rank: Some(0),
                ..Default::default()
            },
            SidecarArgs {
                asr_deduction_bytes: Some(2_918_471_040),
                ..Default::default()
            },
            SidecarArgs {
                asr_native_ledger_bytes: Some(2_604_170_240),
                ..Default::default()
            },
            SidecarArgs {
                asr_blas_bytes: Some(226_183_168),
                ..Default::default()
            },
            SidecarArgs {
                asr_sidecar_only: true,
                ..Default::default()
            },
            SidecarArgs {
                asr_dedicated: true,
                ..Default::default()
            },
            SidecarArgs {
                asr_placement_reason: Some("idle spark".into()),
                ..Default::default()
            },
            SidecarArgs {
                asr_auth_file: Some(PathBuf::from("/run/cuteafd/sidecar/auth.key")),
                asr_spark_rank: Some(1),
                ..valid_asr
            },
        ];
        for case in remote_only_cases {
            let err = case
                .validate_cpu(false)
                .expect_err("expected missing --sidecar-asr-peer failure")
                .to_string();
            assert!(err.contains("require --sidecar-asr-peer"), "unexpected error: {err}");
        }

        // Symmetrically, remote-only TTS options without `--sidecar-tts-peer` MUST fail closed.
        let remote_only_tts_cases: Vec<SidecarArgs> = vec![
            SidecarArgs {
                tts_auth_file: Some(PathBuf::from("/run/cuteafd/sidecar/auth.key")),
                ..Default::default()
            },
            SidecarArgs {
                tts_plan_hash: Some("b".repeat(64)),
                ..Default::default()
            },
            SidecarArgs {
                tts_spark_rank: Some(1),
                ..Default::default()
            },
            SidecarArgs {
                tts_sidecar_only: true,
                ..Default::default()
            },
            SidecarArgs {
                tts_dedicated: true,
                ..Default::default()
            },
        ];
        for case in remote_only_tts_cases {
            let err = case
                .validate_cpu(false)
                .expect_err("expected missing --sidecar-tts-peer failure")
                .to_string();
            assert!(err.contains("require --sidecar-tts-peer"), "unexpected error: {err}");
        }
    }

    #[test]
    fn sidecar_tts_canonical_id_colliding_with_lfm3_alias_is_rejected_at_cpu_preflight() {
        // Default LFM3 alias "lfm3" collides with --sidecar-tts-model-id lfm3.
        let collides_default = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            tts_snapshot: Some(PathBuf::from("/fixture/tts")),
            tts_model_id: Some("lfm3".into()),
            ..Default::default()
        };
        let err = collides_default.validate_cpu(false).unwrap_err().to_string();
        assert!(err.contains("collides with sidecar LFM3"), "unexpected error: {err}");

        // Custom LFM3 alias collides with --sidecar-tts-model-id fast.
        let collides_custom = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            lfm3_aliases: vec!["fast".into()],
            tts_snapshot: Some(PathBuf::from("/fixture/tts")),
            tts_model_id: Some("fast".into()),
            ..Default::default()
        };
        let err = collides_custom.validate_cpu(false).unwrap_err().to_string();
        assert!(err.contains("collides with sidecar LFM3"), "unexpected error: {err}");

        // Converse: LFM3 canonical ID colliding with a default TTS alias.
        let collides_converse = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            lfm3_model_id: Some("qwen3-tts".into()),
            tts_snapshot: Some(PathBuf::from("/fixture/tts")),
            ..Default::default()
        };
        assert!(collides_converse.validate_cpu(false).is_err());

        // Non-colliding pair passes cleanly.
        let valid_pair = SidecarArgs {
            lfm3_snapshot: Some(PathBuf::from("/fixture/lfm3")),
            tts_snapshot: Some(PathBuf::from("/fixture/tts")),
            ..Default::default()
        };
        valid_pair.validate_cpu(false).unwrap();

        // OpenAI Realtime/Speech default voice aliases are accepted.
        for voice in ["ballad", "cedar", "fable", "marin", "onyx", "alloy", "echo", "shimmer"] {
            let valid_voice = SidecarArgs {
                tts_snapshot: Some(PathBuf::from("/fixture/tts")),
                tts_default_voice: voice.into(),
                ..Default::default()
            };
            valid_voice.validate_cpu(false).unwrap();
        }
    }

    #[test]
    fn api_policy_serve_wires_gateway_synthesizer_only_when_tts_sidecar_is_installed() {
        use cuteafd_api::{
            gateway::{audio_chunk_stream_from_receiver, AudioChunkStream, GatewayError, SynthesisRequest, Synthesizer},
            openai::{health::HealthWitness, ModelEncoding, ModelProfile},
            sidecar::SidecarEntry,
            speech::{SpeechBackend, SpeechFuture, SpeechOutput, ValidatedSpeechRequest, SPEECH_SAMPLE_RATE},
        };
        use std::sync::Mutex;

        static PROCESS_SIDECAR_TEST_LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
        let _lock = PROCESS_SIDECAR_TEST_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        struct DummyTts;
        impl SpeechBackend for DummyTts {
            fn synthesize(&self, _req: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(async {
                    Ok(SpeechOutput {
                        pcm_i16: vec![0, 1],
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 1,
                        codec_frames: 1,
                        hit_max_frames: false,
                    })
                })
            }
        }
        impl Synthesizer for DummyTts {
            fn synthesize_stream(
                &self,
                _req: SynthesisRequest,
                _text_rx: tokio::sync::mpsc::Receiver<String>,
                _cancel: tokio::sync::watch::Receiver<bool>,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<AudioChunkStream, GatewayError>> + Send + 'static>>
            {
                Box::pin(async {
                    let (_tx, rx) = tokio::sync::mpsc::channel(1);
                    Ok(audio_chunk_stream_from_receiver(rx, || {}))
                })
            }
        }

        let dir = tempfile::tempdir().unwrap();
        cuteafd_loader_io::tokenizer::testing::write_kimi_tokenizer(dir.path());
        let policy = ApiArgs {
            usage: Some("off".into()),
            gateway: "on".into(),
            ..Default::default()
        }
        .load()
        .unwrap();

        // 1. No TTS sidecar installed -> GatewayMount.synthesizer is None.
        let without_tts = policy
            .serve(ModelProfile::new("test/primary", ModelEncoding::DeepseekV41), dir.path())
            .unwrap();
        assert!(without_tts.gateway.as_ref().unwrap().synthesizer.is_none());
        assert!(without_tts.gateway.as_ref().unwrap().transcriber.is_none());

        // 2. TTS sidecar installed -> GatewayMount.synthesizer is automatically wired.
        let dummy = Arc::new(DummyTts);
        let entry = SidecarEntry::from_tts_engine(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
            vec!["qwen3-tts".into()],
            HealthWitness(Arc::new(|| None)),
            vec!["vivian".into()],
            vec!["auto".into()],
            dummy.clone(),
            None,
        )
        .with_tts_synthesizer(dummy);
        let guard = install_process_sidecars(vec![entry]).unwrap();
        let with_tts = policy
            .serve(ModelProfile::new("test/primary", ModelEncoding::DeepseekV41), dir.path())
            .unwrap();
        assert!(with_tts.gateway.as_ref().unwrap().synthesizer.is_some());
        assert!(with_tts.gateway.as_ref().unwrap().transcriber.is_none());
        drop(guard);
    }

    #[tokio::test]
    async fn api_policy_wires_gateway_transcriber_iff_asr_sidecar_is_enabled() {
        use cuteafd_api::{
            audio_transcriptions::{TranscriptionBackend, TranscriptionOutput, TranscriptionRequest},
            gateway::{
                realtime::audio::next_transcript_event, GatewayError, TranscriptEvent,
                TranscriptionRequest as RealtimeReq,
            },
            openai::{ModelEncoding, ModelProfile},
            sidecar::SidecarEntry,
        };
        use std::future::Future;
        use std::pin::Pin;

        struct StubAsr;
        impl TranscriptionBackend for StubAsr {
            fn transcribe(
                &self,
                req: TranscriptionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<TranscriptionOutput, GatewayError>> + Send + 'static>> {
                Box::pin(async move {
                    let pcm = cuteafd_loader_io::media::audio::decode_asr_16k(
                        &req.audio_bytes,
                        req.format,
                        cuteafd_loader_io::media::audio::AudioDecodeLimits::default(),
                    )
                    .map_err(|e| GatewayError::invalid(e.to_string()))?;
                    Ok(TranscriptionOutput {
                        segments: Vec::new(),
                        text: format!("ok:{}", pcm.len()),
                        language: req.language,
                        duration_seconds: pcm.len() as f64 / 16_000.0,
                        prompt_tokens: 10,
                        output_tokens: 2,
                        truncated: false,
                        finish_reason: "stop".into(),
                        compute_start_ms: None,
                        compute_end_ms: None,
                    })
                })
            }
        }

        let snapshot = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(snapshot.path());
        let policy = ApiArgs::default().load().unwrap();

        // 1. No sidecars -> GatewayMount.transcriber is strictly None.
        let plain = policy
            .serve_with_sidecars(
                ModelProfile::new("primary-model", ModelEncoding::DeepseekV41),
                snapshot.path(),
                vec![],
            )
            .unwrap();
        assert!(
            plain.gateway.as_ref().unwrap().transcriber.is_none(),
            "GatewayMount.transcriber must be None when ASR sidecar is off"
        );

        // 2. Non-ASR sidecar only -> GatewayMount.transcriber stays None.
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        tokio::spawn(async move { while rx.recv().await.is_some() {} });
        let lfm3_entry = SidecarEntry::from_native_engine(
            tx,
            cuteafd_api::openai::NativeLimits::new(65_536, 16_384).unwrap(),
            Arc::new(std::sync::Mutex::new(serde_json::json!({}))),
            std::time::Duration::from_secs(5),
            ModelProfile::new("LiquidAI/LFM3-1.7B-NVFP4", ModelEncoding::DeepseekV41),
            vec!["lfm3".into()],
            None,
            None,
        );
        let llm_only = policy
            .serve_with_sidecars(
                ModelProfile::new("primary-model", ModelEncoding::DeepseekV41),
                snapshot.path(),
                vec![lfm3_entry],
            )
            .unwrap();
        assert!(
            llm_only.gateway.as_ref().unwrap().transcriber.is_none(),
            "GatewayMount.transcriber must remain None when only LLM sidecar is registered"
        );

        // 3. ASR sidecar enabled -> GatewayMount.transcriber is automatically wired in-process!
        let asr_entry = SidecarEntry::from_asr_backend(
            "Qwen/Qwen3-ASR-0.6B".into(),
            vec!["qwen3-asr".into()],
            8192,
            4096,
            HealthWitness(Arc::new(|| None)),
            None,
            Arc::new(StubAsr),
        );
        let with_asr = policy
            .serve_with_sidecars(
                ModelProfile::new("primary-model", ModelEncoding::DeepseekV41),
                snapshot.path(),
                vec![asr_entry],
            )
            .unwrap();
        let transcriber = with_asr
            .gateway
            .as_ref()
            .unwrap()
            .transcriber
            .clone()
            .expect("GatewayMount.transcriber must be wired when ASR sidecar is active");
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let mut stream = transcriber
            .transcribe_stream(RealtimeReq {
                item_id: "item_1".into(),
                format: "pcm16".into(),
                audio: vec![0x00u8, 0x08].repeat(2_400), // 100 ms @ 24 kHz -> 1,600 @ 16 kHz
                model: Some("qwen3-asr".into()),
                language: Some("en".into()),
                prompt: None,
                cancel: cancel_rx,
                usage: None,
            })
            .await
            .unwrap();
        let ev = next_transcript_event(&mut stream).await.unwrap().unwrap();
        assert_eq!(
            ev,
            TranscriptEvent::Completed {
                text: "ok:1600".into(),
                language: Some("en".into()),
                truncated: false,
            }
        );
    }
}
