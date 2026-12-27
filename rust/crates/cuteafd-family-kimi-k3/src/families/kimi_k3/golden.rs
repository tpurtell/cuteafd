//! Shared-engine residual-prefix diagnostics and all-layer fidelity scoring.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{net::SocketAddr, path::{Path, PathBuf}, sync::Arc};
use super::{admission, engine::Engine};
use crate::shared::inventory::{InventoryPhase, RuntimeInventory};
use cuteafd_core::ExpertGeometry;
#[cfg(test)]
use cuteafd_core::memory_layout::Basis;
use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config;

const HIDDEN: usize = 7168;
const REVISION: &str = "f831ab66814297da540d832a5235f8e904f29d06";
const SOURCE: [(&str, &str); 3] = [
    ("configuration_kimi_k3_sha256", "735eb9ebe593e17d231e08e1df7f7be9b5ee0e079f511aa201f9572077b416ae"),
    ("modeling_kimi_linear_sha256", "9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a"),
    ("modeling_kimi_k3_sha256", "b9171c96726eda55234c92ac8dfae7e24c512fda68968ae8f2c3782b42665ea2"),
];

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[cfg(test)]
    #[arg(skip)]
    integer_wide_oracle: bool,
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    #[arg(long = "mla-kv-cache", default_value = "fp8", value_parser = cuteafd_core::MlaKvLayout::parse_kimi)] kv_cache: cuteafd_core::MlaKvLayout,
    /// Score the full quick panel with BMS MLA pages (i4m or i4m:i8), eager TP2 Context prefill only.
    #[arg(long, requires_all = ["nll", "split_device", "peers"], value_parser = parse_bms_prefill,
        conflicts_with_all = ["kv_cache", "partial_scope", "step_scored", "window", "last_layer", "graphs"])]
    bms_prefill: Option<cuteafd_core::MlaKvLayout>,
    /// Prefill unit rows for scoring chunks; unset uses the shared serving policy.
    #[arg(long)] prefill_rows: Option<usize>,
    /// Prefill units in flight while scoring; unset uses the shared serving policy.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))] prefill_waves: Option<u8>,
    #[arg(long)] pub snapshot: PathBuf,
    /// Published EXLR8 v4 manifest name (e.g. `k1p5`) for native EXLR8 Kimi checkpoints.
    #[arg(long, env = "EXLR8_MANIFEST")] pub exlr8_manifest: Option<String>,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] native_lib: Option<PathBuf>,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")] manifest: PathBuf,
    /// Read-only cuteafd.kimi.layer-state/1 export, never a qualified reference panel.
    #[arg(long, group = "partial_scope", required_unless_present = "nll")] reference_state: Option<PathBuf>,
    /// Original token panel whose set and window hashes bind the residual state.
    #[arg(long, required_unless_present = "nll")] windows: Option<PathBuf>,
    /// Prefix window, or one quick-subset window for a full-model smoke.
    #[arg(long, required_unless_present = "nll")] window: Option<String>,
    /// Inclusive zero-based decoder layer; inventory is truncated before admission.
    #[arg(long, required_unless_present = "nll", requires = "partial_scope")] last_layer: Option<usize>,
    /// Immutable published F32 reference directory, consumed by shared fidelity code.
    #[arg(long, requires = "nll")] golden: Option<PathBuf>,
    /// New output directory for the shared probe row dumps and fidelity metrics.
    #[arg(long, requires = "nll")] save_logits: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', conflicts_with = "skip_routed_experts")] peers: Vec<SocketAddr>,
    /// Golden only: run router and shared experts, with zero routed contribution.
    #[arg(long, group = "partial_scope", requires = "nll")] skip_routed_experts: bool,
    #[arg(long, default_value_t = 0)] device: i32,
    /// Optional distinct physical peer; absent scores on the primary device alone.
    #[arg(long)] split_device: Option<i32>,
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto",
        value_parser = ["auto", "heads", "context", "layers"])] attention_placement: String,
    #[arg(long)] check_headers: bool,
    /// Routed layers on coordinator GPUs: auto (startup planner), all or N.
    #[arg(long, default_value = "auto")] rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting,
    /// Informational F32 comparison only; direct gate/up is the speed-first default.
    #[arg(long, env = "CUTEAFD_KIMI_COMPENSATED_FFN")]
    compensated_ffn: bool,
    /// All-layer (or partial --skip-routed-experts --last-layer) logits scored against the immutable reference quick subset.
    #[arg(long, requires_all = ["golden", "save_logits"], conflicts_with_all = ["reference_state", "windows"])] nll: bool,
    /// Score the windows as 1-row serving decode steps from score_from:
    /// the prompt is prefilled up to score_from, then committed 1 row per step.
    #[arg(long, group = "step_scored", requires = "nll")] decode: bool,
    /// Score the windows as teacher-forced speculative verify cycles of this
    /// many rows (2..=128; all rows accepted) instead of prefill-shaped chunks:
    /// the C1 serving verify shape, with the prompt prefilled up to score_from.
    #[arg(long, group = "step_scored", requires = "nll", value_parser = clap::value_parser!(u16).range(2..=128))] verify_rows: Option<u16>,
    /// Maximum decode/verify batch rows admitted for this golden run (`auto`, `64`, or `128`).
    #[arg(long, default_value = "auto")] decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Multi-sequence 128-row verify + KDA commit + graphed replay parity oracle (16 x 8 = 128 rows).
    #[arg(long, group = "step_scored", requires = "nll")] wide_batch: bool,
    /// With --decode or --verify-rows: replay startup graphs (on) or run eagerly (off).
    /// Context placement needs startup graphs except for the prefill-only BMS oracle.
    #[arg(long, requires = "step_scored", default_value = "on", value_parser = ["on", "off"])] graphs: String,
    /// Zero-waste `*d_live_rows` bucketed decode/verify CUDA graphs (`auto`, `on`, or `off`).
    #[arg(long, value_enum, default_value = "auto")]
    decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Grouped K6 KDA q/k/v/g input launch (on) or the four standalone launches
    /// (off; eager scoring only, since startup graphs capture the grouped launch).
    #[arg(long, default_value = "on", value_parser = ["on", "off"])] grouped_kda: String,
    /// With --verify-rows: score only the first N verify rows of each window.
    #[arg(long, requires = "verify_rows")] verify_limit: Option<usize>,
    /// Bounded prefill-only native/residual/router diagnostics, below --save-logits.
    #[arg(long, value_delimiter = ',', requires_all = ["capture_rows", "nll", "window", "save_logits"], conflicts_with = "step_scored")]
    capture_layers: Vec<usize>,
    /// Half-open input-row interval, at most 64 rows in one prefill unit.
    #[arg(long, requires = "capture_layers", value_parser = capture_rows)]
    capture_rows: Option<std::ops::Range<usize>>,
}

struct Reference { tokens: Vec<u32>, hidden: Vec<f32> }

fn parse_bms_prefill(value: &str) -> std::result::Result<cuteafd_core::MlaKvLayout, String> {
    match value {
        "i4m" => Ok(cuteafd_core::MlaKvLayout::I4m),
        "i4m:i8" => Ok(cuteafd_core::MlaKvLayout::I4mRopeI8),
        _ => Err("expected i4m or i4m:i8".into()),
    }
}

fn capture_rows(value: &str) -> std::result::Result<std::ops::Range<usize>, String> {
    let (first, end) = value.split_once(':').ok_or("capture rows must be FIRST:END")?;
    let first = first.parse::<usize>().map_err(|_| "invalid first capture row")?;
    let end = end.parse::<usize>().map_err(|_| "invalid capture row end")?;
    if first >= end || end - first > 64 { return Err("capture needs 1..=64 rows".into()); }
    Ok(first..end)
}

/// Golden-only owner, attached after startup and armed for one prefill call.
/// All blocking readback stays here, never in the serving operator off path.
pub struct Capture {
    root: PathBuf,
    layers: Vec<usize>,
    rows: std::ops::Range<usize>,
    call: std::cell::Cell<Option<usize>>,
    provenance: Value,
}

fn router_top17(scores: &[f32], bias: &[f32], selected: &[u32]) -> Result<Value> {
    ensure!(scores.len() == 896 && bias.len() == 896 && selected.len() == 16,
        "Kimi captured router geometry differs");
    let corrected = scores.iter().zip(bias).map(|(score, bias)| score + bias).collect::<Vec<_>>();
    ensure!(corrected.iter().all(|score| score.is_finite()), "nonfinite captured router score");
    let mut ids = (0..896usize).collect::<Vec<_>>();
    ids.sort_by(|&a, &b| corrected[b].partial_cmp(&corrected[a]).unwrap().then(a.cmp(&b)));
    ensure!(ids[..16].iter().copied().eq(selected.iter().map(|&id| id as usize)),
        "CPU corrected top16 differs from actual GPU selected IDs; do not interpret margin");
    Ok(serde_json::json!({"ids":&ids[..17],
        "corrected_scores":ids[..17].iter().map(|&id| corrected[id]).collect::<Vec<_>>(),
        "margin_16_17":corrected[ids[15]] - corrected[ids[16]], "gpu_top16_equal":true}))
}

impl Capture {
    pub(super) fn after_ffn(capture: Option<&Self>, layer: usize,
        work: impl FnOnce(&Self) -> Result<()>) -> Result<()> {
        if let Some(capture) = capture.filter(|capture|
            capture.call.get().is_some() && capture.layers.contains(&layer)) {
            work(capture)?;
        }
        Ok(())
    }

    fn new(args: &GoldenArgs, windows: &[cuteafd_bench::reference::Window], capacity: usize,
        unit_rows: usize, provenance: Value) -> Result<Option<std::rc::Rc<Self>>> {
        let Some(rows) = args.capture_rows.clone() else { return Ok(None); };
        ensure!(args.nll && args.verify_rows.is_none() && !args.decode && windows.len() == 1
            && !args.capture_layers.is_empty() && args.capture_layers.iter().all(|&layer| layer < 93),
            "Kimi capture requires one prefill window and valid layers");
        let chunks = forward_chunks(windows[0].tokens.len(), capacity)?;
        let chunk = chunks.iter().find(|chunk| chunk.contains(&rows.start))
            .context("capture rows outside live input")?;
        ensure!(chunk.len() > 64 && rows.end <= chunk.end
            && (rows.start - chunk.start) / unit_rows == (rows.end - 1 - chunk.start) / unit_rows,
            "capture rows must fit one >64-row forward and one prefill unit");
        Ok(Some(std::rc::Rc::new(Self {
            root: args.save_logits.as_ref().context("capture output missing")?.join("capture"),
            layers: args.capture_layers.clone(), rows, call: std::cell::Cell::new(None), provenance,
        })))
    }

    fn arm(&self, first: usize, rows: usize) {
        self.call.set((first <= self.rows.start && self.rows.end <= first + rows).then_some(first));
    }

    pub fn record(&self, stream: &crate::shared::memory::device::Stream<'_>, mut site: Value,
        tensors: &[(&str, cuteafd_ffi::CuteafdDeviceBuffer, usize, &str)],
        bias: Option<cuteafd_ffi::CuteafdDeviceBuffer>) -> Result<()> {
        let Some(first) = self.call.get() else { return Ok(()); };
        let layer = site["layer"].as_u64().context("capture layer absent")? as usize;
        if !self.layers.contains(&layer) { return Ok(()); }
        let unit = site["unit_offset"].as_u64().context("capture unit absent")? as usize;
        let live = site["live_rows"].as_u64().context("capture rows absent")? as usize;
        if first + unit > self.rows.start || self.rows.end > first + unit + live { return Ok(()); }
        let start = self.rows.start - first - unit;
        let rows = self.rows.len();
        // Hooks run before scratch reuse; drain only this exact producer stream.
        stream.drain()?;
        let download = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; buffer.bytes];
            stream.copy_d2h(&mut bytes, buffer)?;
            Ok(bytes)
        };
        let rank = site["rank"].as_u64().context("capture rank absent")?;
        let kind = site["kind"].as_str().context("capture kind absent")?;
        let dir = self.root.join(format!("layer-{layer:02}-rank-{rank}-{kind}"));
        std::fs::create_dir_all(&dir)?;
        let mut entries = Vec::new();
        let mut values = Vec::new();
        for &(name, buffer, width, dtype) in tensors {
            let element = if dtype == "BF16" { 2 } else { 4 };
            let buffer = crate::shared::prefix::view(buffer, start * width * element, rows * width * element)?;
            let bytes = download(buffer)?;
            let file = format!("{name}.bin");
            let mut output = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&file))?;
            std::io::Write::write_all(&mut output, &bytes)?;
            entries.push(serde_json::json!({"name":name,"file":file,"dtype":dtype,
                "shape":[rows,width],"byte_order":"little","sha256":digest(&bytes)}));
            values.push(bytes);
        }
        if let Some(bias) = bias {
            let bias = download(crate::shared::prefix::view(bias, 0, 896 * 4)?)?;
            let floats = |bytes: &[u8]| bytes.chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
            let scores = floats(&values[0]);
            let correction = floats(&bias);
            let ids = values[1].chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
            let top = (0..rows).map(|row| router_top17(&scores[row*896..(row+1)*896],
                &correction, &ids[row*16..(row+1)*16])).collect::<Result<Vec<_>>>()?;
            std::fs::write(dir.join("bias.f32.bin"), &bias)?;
            site["router"] = serde_json::json!({"score_semantics":"post-GPU-sigmoid; add F32 bias once",
                "bias_file":"bias.f32.bin","bias_sha256":digest(&bias),"top17":top});
        }
        site["schema"] = serde_json::json!("cuteafd.kimi.capture/1");
        site["call_offset"] = serde_json::json!(first);
        site["input_rows"] = serde_json::json!([self.rows.start,self.rows.end]);
        site["tensors"] = serde_json::json!(entries);
        site["provenance"] = self.provenance.clone();
        // A metadata file is the completion marker, published only after all data and checks.
        let out = std::fs::OpenOptions::new().write(true).create_new(true).open(dir.join("metadata.json"))?;
        serde_json::to_writer(out, &site)?;
        Ok(())
    }
}

impl GoldenArgs {
    fn ffn_mode(&self) -> cuteafd_ffi::KimiFfnMode {
        if self.compensated_ffn { cuteafd_ffi::KimiFfnMode::Compensated }
        else { cuteafd_ffi::KimiFfnMode::default() }
    }

    fn prefill(&self) -> Result<cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan> {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
        Ok(prefill_shape(self.peers.len(), cuteafd_loader_plan::plan::Family::prefill_limits(
            &cuteafd_loader_kimi_k3::plan::families::kimi::KIMI_K3), PrefillOverrides {
            unit_rows: self.prefill_rows.map(|rows| rows as u64),
            waves: self.prefill_waves.map(u64::from), span_rows: None, reserve_rows: None,
        })?)
    }

    fn resolved_decode_rows(&self) -> Result<usize> {
        let gpus = 1 + usize::from(self.split_device.is_some());
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows(
            "kimi_k3",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: 16,
                decode_lanes: 1,
                rtx_gpus: gpus,
                draft_length: None,
            },
        )?;
        Ok(usize::try_from(rows)?)
    }

    fn startup_graphs(&self) -> Result<bool> {
        let context = self.resolved_attention() == cuteafd_loader_placement::placement::AttentionPlacement::Context;
        if self.bms_prefill.is_some() {
            ensure!(context && self.split_device.is_some() && self.resolved_decode_rows()? == 64
                && self.nll && !self.skip_routed_experts && self.last_layer.is_none() && self.window.is_none()
                && !self.decode && self.verify_rows.is_none() && !self.wide_batch && !self.peers.is_empty(),
                "Kimi BMS requires full routed TP2 Context prefill, decode capacity 64 and the entire quick panel");
            return Ok(false);
        }
        ensure!(!context || self.graphs == "on", "Kimi context cannot score without startup decode graphs");
        Ok((context || self.decode || self.verify_rows.is_some() || self.wide_batch) && self.graphs == "on")
    }

    fn role(&self) -> super::startup::Role {
        #[cfg(test)]
        if self.integer_wide_oracle { return super::startup::Role::IntegerWideOracle; }
        super::startup::Role::Golden { skip_routed_experts: self.skip_routed_experts }
    }

    fn hosted(&self, cfg: &KimiK3Config) -> Result<Option<Vec<usize>>> {
        if self.skip_routed_experts {
            ensure!(self.peers.is_empty() && matches!(self.rtx_expert_layers,
                cuteafd_loader_placement::placement::OnboardSetting::Auto | cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                "Kimi skipped-routed golden refuses real peers and explicit expert onboarding");
            return Ok(None);
        }
        let hosted = hosted_layers(&std::env::var("CUTEAFD_GOLDEN_EXPERT_LAYERS")?)?;
        check_hosted_hint(self.rtx_expert_layers, cfg, &hosted)?;
        ensure!((1..=8).contains(&self.peers.len()), "Kimi golden requires 1..8 real expert ranks");
        Ok(Some(hosted))
    }

    fn reference_receipt(&self) -> Result<Value> {
        let bytes = std::fs::read(self.golden.as_ref().context("golden reference missing")?.join("manifest.json"))?;
        let manifest: Value = serde_json::from_slice(&bytes)?;
        let partial = self.skip_routed_experts && self.last_layer.is_some();
        let comparable = !self.skip_routed_experts && self.last_layer.is_none();
        #[cfg(test)]
        let comparable = comparable && !self.integer_wide_oracle;
        let treatment = match (self.skip_routed_experts, self.last_layer) {
            (true, Some(last)) => format!(
                "diagnostic partial prefix (layers 0..={last}, routed experts skipped) scored against full-model F32 reference; NLL/KL are non-comparable and never a pass/fail gate"
            ),
            (true, None) => "diagnostic dense/attention/DSA run with routed experts skipped against full-model F32 reference; NLL/KL are non-comparable and never a pass/fail gate".into(),
            (false, _) => "full-model".into(),
        };
        Ok(serde_json::json!({"config":manifest["config"], "revision":manifest["revision"], "tier":"quick",
            "manifest_sha256":digest(&bytes), "diagnostic_only": !comparable,
            "partial_prefix": partial, "nll_kl_comparable": comparable,
            "treatment":treatment}))
    }

    fn provenance(&self) -> Value {
        let comparable = self.nll && !self.skip_routed_experts && self.last_layer.is_none();
        #[cfg(test)]
        let comparable = comparable && !self.integer_wide_oracle;
        serde_json::json!({"schema": "cuteafd.kimi.run/1", "ffn_mode": self.ffn_mode().name(), "kv_cache": self.bms_prefill.unwrap_or(self.kv_cache).label(),
            "gate_up_programs": ([3072, 16896].map(|width| self.ffn_mode().gate_up_stem(width))),
            "rtx_expert_layers":self.rtx_expert_layers.to_string(), "attention_placement": self.attention_placement, "window": self.window, "last_layer": self.last_layer,
            "diagnostic_only": !comparable,
            "partial_prefix": self.last_layer.is_some(),
            "nll_kl_comparable": comparable,
            "skip_routed_experts": self.skip_routed_experts,
            "resolved_attention_placement": self.resolved_attention(),
            "decode": self.decode,
            "wide_batch": self.wide_batch,
            "decode_rows": self.resolved_decode_rows().ok(),
            "verify_rows": self.verify_rows, "graphs": if self.bms_prefill.is_some() { Some("off") } else {
                (self.decode || self.verify_rows.is_some() || self.wide_batch
                    || self.resolved_attention() == cuteafd_loader_placement::placement::AttentionPlacement::Context)
                    .then_some(self.graphs.as_str()) },
            "decode_graph_buckets": self.decode_graph_buckets.as_str(),
            "grouped_kda": self.grouped_kda,
            "verify_limit": self.verify_limit, "prefill_rows": self.prefill_rows, "prefill_waves": self.prefill_waves})
    }

    fn selected_provenance(&self, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Value {
        let mut provenance = self.provenance();
        if let Some(manifest) = &self.exlr8_manifest {
            provenance["exlr8_manifest"] = serde_json::json!(manifest);
        }
        for (name, value) in crate::cli::core_view_settings(view) {
            provenance[name.replace('-', "_")] = serde_json::json!(value);
        }
        provenance
    }

    fn loaded_provenance(&self, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        full: &KimiK3Config, cfg: &KimiK3Config, ownership: &super::startup::Ownership,
        decode_graph_buckets_active: bool) -> Value {
        let mut provenance = self.selected_provenance(view);
        provenance["resolved_ownership"] = serde_json::json!(ownership);
        provenance["decode_graph_buckets_active"] = serde_json::json!(decode_graph_buckets_active);
        if self.last_layer.is_some() {
            provenance["diagnostic_only"] = serde_json::json!(true);
            provenance["partial_prefix"] = serde_json::json!(true);
            provenance["nll_kl_comparable"] = serde_json::json!(false);
            provenance["nll_kl_note"] = serde_json::json!(
                "truncated BF16 prefix with routed experts skipped scored against full-model F32 reference; NLL/KL are diagnostic only, non-comparable, and never a pass/fail gate"
            );
            provenance["dsa_layers_included"] = serde_json::json!(
                cfg.dsa.is_some().then(|| cfg.mla_layers()).unwrap_or(0));
            provenance["dsa_layers_total"] = serde_json::json!(
                full.dsa.is_some().then(|| full.mla_layers()).unwrap_or(0));
        }
        provenance
    }

    fn resolved_attention(&self) -> cuteafd_loader_placement::placement::AttentionPlacement {
        cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(
            cuteafd_loader_placement::placement::attention::parse(&self.attention_placement).expect("clap validated attention"),
            if self.split_device.is_some() { 2 } else { 1 })
    }

    /// Enforce the shared Kimi integer-KV qualified-setup contract before loading native
    /// libraries or weights. BF16 and FP8 runs are unaffected.
    pub fn validate_integer_kv(
        &self,
        checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
        full: &KimiK3Config,
    ) -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::records::IntegerKvSetup;
        if self.bms_prefill.is_some() {
            self.startup_graphs()?;
            return Ok(());
        }
        let formats = super::kv_programs::formats(self.kv_cache, None)?;
        #[cfg(test)]
        if self.integer_wide_oracle {
            ensure!(formats.is_integer() && self.wide_batch && self.resolved_decode_rows()? == 128
                && !self.skip_routed_experts && self.last_layer.is_none() && self.graphs == "on"
                && self.peers.len() == 6 && self.device == 0 && self.split_device == Some(1),
                "integer wide oracle requires full K3 M128 with six workers and both GPUs");
        }
        if !formats.is_integer() { return Ok(()); }
        let gpus = 1 + usize::from(self.split_device.is_some());
        let decode_rows = match self.decode_rows.as_option() {
            Some(rows) if rows > 64 => usize::try_from(rows)?,
            _ => self.resolved_decode_rows()?,
        }
        .max(self.verify_rows.map_or(0, usize::from))
        .max(if self.wide_batch { 128 } else { 0 });
        let has_split_core = if full.dsa.is_some() {
            true
        } else if !checkpoint.tensors.is_empty() {
            cuteafd_loader_kimi_k3::plan::families::kimi::core_inventory(checkpoint)?.has_split_core()
        } else if let Some(view) = checkpoint.view.as_ref() {
            cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory::view_has_split_core(view)?
        } else {
            false
        };
        self.role().check_kv(formats, IntegerKvSetup {
            is_k31: full.dsa.is_some(),
            has_split_core,
            gpus,
            attention: self.resolved_attention(),
            decode_rows,
        })
    }
}

fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }
fn sha(value: &Value) -> bool {
    value.as_str().is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
}

fn reference(root: &Path, panel: &Value, window: &str, last: usize) -> Result<Reference> {
    ensure!(!window.is_empty() && window.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'),
        "Kimi unsafe reference window ID");
    let meta: Value = serde_json::from_slice(&std::fs::read(root.join("latest.json"))?)?;
    ensure!(meta["schema"] == "cuteafd.kimi.layer-state/1" && meta["layer"].as_u64() == Some(last as u64)
        && meta["diagnostic_prefix"].as_u64() == Some(last as u64),
        "Kimi requires a flagged diagnostic state retaining exactly --last-layer");
    let binding = &meta["binding"];
    ensure!(binding["state_dtype"] == "float32" && panel["family"] == "kimi_k3"
        && sha(&panel["set_sha256"]) && binding["set_sha256"] == panel["set_sha256"],
        "Kimi reference dtype, family or set binding differs");
    ensure!(binding["arithmetic"] == serde_json::json!({"dtype":"float32", "matmul_precision":"highest",
        "torch_matmul_tf32":false, "cudnn_tf32":false, "triton_dot_precision":"ieee",
        "kda_solve_tril_precision":"ieee"}), "Kimi reference F32 arithmetic policy differs");
    let identity = &binding["snapshot_identity"];
    ensure!(identity["snapshot_revision"] == REVISION && sha(&identity["config_sha256"])
        && sha(&identity["tokenizer_sha256"]), "Kimi reference snapshot identity differs");
    if let Some(arm) = panel.get("reference_snapshot") {
        for key in ["snapshot_revision", "config_sha256", "tokenizer_sha256", "checkpoint", "precision"] {
            if let Some(expected) = arm.get(key) {
                ensure!(identity.get(key) == Some(expected), "Kimi panel reference identity differs: {key}");
            }
        }
    }
    if let Some(expected) = panel.get("tokenizer_sha256") {
        ensure!(&identity["tokenizer_sha256"] == expected, "Kimi panel tokenizer identity differs");
    }
    let pins = &binding["source_pin"];
    ensure!(pins["revision"] == REVISION, "Kimi reference official revision differs");
    for (key, expected) in SOURCE { ensure!(pins[key] == expected, "Kimi reference source pin differs: {key}"); }
    for key in ["fla_source_sha256", "transformers_source_sha256", "compressed_tensors_source_sha256",
        "reference_adapter_sha256", "reference_runner_sha256"] {
        ensure!(sha(&pins[key]), "Kimi missing reference runtime/source digest: {key}");
    }
    let matches = panel["windows"].as_array().context("Kimi panel has no windows")?.iter()
        .filter(|w| w["id"] == window).collect::<Vec<_>>();
    ensure!(matches.len() == 1, "Kimi window absent or duplicated");
    ensure!(matches[0]["media"].as_array().is_none_or(Vec::is_empty), "Kimi diagnostic is text-only");
    let ids = matches[0]["tokens"].as_array().context("Kimi window has no tokens")?;
    let tokens = ids.iter().map(|id| id.as_u64().filter(|id| *id < 163840)
        .map(|id| id as u32).context("Kimi token outside vocabulary")).collect::<Result<Vec<_>>>()?;
    ensure!((1..=4096).contains(&tokens.len()), "Kimi cold diagnostic window must fit one 4096-row lane");
    ensure!(binding["windows"][window] == digest(&serde_json::to_vec(&tokens)?),
        "Kimi window token hash differs");
    let blob = &meta["windows"][window]["hidden"];
    let name = format!("layer{last:03}/{window}.bin");
    ensure!(blob["path"] == name && sha(&blob["sha256"]), "Kimi residual path or SHA256 differs");
    let root = root.canonicalize()?;
    let path = root.join(&name);
    ensure!(path.canonicalize()?.starts_with(&root) && !path.symlink_metadata()?.file_type().is_symlink(),
        "Kimi residual path escapes state directory");
    let expected = tokens.len().checked_mul(HIDDEN * 4).context("Kimi residual extent overflow")?;
    ensure!(blob["bytes"].as_u64() == Some(expected as u64) && path.metadata()?.len() == expected as u64,
        "Kimi reference residual shape differs");
    let bytes = std::fs::read(path)?;
    ensure!(blob["sha256"] == digest(&bytes), "Kimi residual file SHA256 differs");
    let hidden = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    ensure!(hidden.iter().all(|v| v.is_finite()), "Kimi non-finite reference residual");
    Ok(Reference { tokens, hidden })
}

fn compare(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    ensure!(!actual.is_empty() && actual.len() == expected.len()
        && actual.iter().chain(expected).all(|v| v.is_finite()), "Kimi residual comparison shape/finite failure");
    let (mut aa, mut bb, mut ab, mut dd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (f64::from(a), f64::from(b));
        aa += a * a; bb += b * b; ab += a * b; dd += (a - b) * (a - b);
    }
    ensure!(aa > 0.0 && bb > 0.0, "Kimi zero-norm residual comparison");
    Ok((ab / (aa.sqrt() * bb.sqrt()), (dd / bb).sqrt()))
}

pub(super) fn hosted_layers(value: &str) -> Result<Vec<usize>> {
    if value.is_empty() { return Ok(vec![]); }
    value.split(',').map(|s| s.parse::<usize>().context("Kimi hosted layer ID")).collect()
}

fn check_hosted_hint(setting: cuteafd_loader_placement::placement::OnboardSetting,
    cfg: &KimiK3Config, hosted: &[usize]) -> Result<()> {
    let routed = cfg.dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer))
        .collect::<Vec<_>>();
    ensure!(hosted.iter().all(|layer| routed.binary_search(layer).is_ok()),
        "Kimi worker layer hint includes a non-routed layer");
    if let cuteafd_loader_placement::placement::Onboard::Layers(count) = setting.resolve(routed.len()) {
        ensure!(count <= routed.len(), "Kimi onboarding exceeds routed layer count");
        super::startup::check_hosted_layers(setting, &routed[count..], hosted)?;
    } else {
        ensure!(hosted.windows(2).all(|pair| pair[0] < pair[1]),
            "Kimi worker layer hint must be sorted and unique");
    }
    Ok(())
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    on_engine_thread(move || run(args)).await
}

async fn on_engine_thread(work: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
    // Like serving, the golden owns its CUDA state and transport runtime on a blocking worker.
    tokio::task::spawn_blocking(work).await?
}

fn run(args: GoldenArgs) -> Result<()> {
    if args.nll { return full_run(args); }
    tracing::info!(ffn_mode = args.ffn_mode().name(), "Kimi FFN numerics selection");
    let last = args.last_layer.context("prefix requires --last-layer")?;
    let panel: Value = serde_json::from_slice(&std::fs::read(args.windows.as_ref().context("prefix requires --windows")?)?)?;
    let reference = reference(args.reference_state.as_deref().context("prefix requires --reference-state")?,
        &panel, args.window.as_deref().context("prefix requires --window")?, last)?;
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select_with_manifest(
            &args.snapshot, args.exlr8_manifest.as_deref()))?;
    args.attention.validate_view(&view)?;
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &view, false, false)?;
    println!("Kimi run provenance: {}", args.selected_provenance(checkpoint.view.as_ref()
        .context("Kimi golden requires the immutable selected checkpoint view")?));
    let full = KimiK3Config::from_hf(&checkpoint.config)?;
    full.release_geometry()?;
    args.validate_integer_kv(&checkpoint, &full)?;
    let cfg = admission::prefix(&full, last.checked_add(1).context("Kimi last-layer overflow")?)?;
    args.hosted(&cfg)?;
    if args.check_headers {
        println!("Kimi diagnostic reference/header binding valid: layers=0..{} rows={}; no numerical qualification",
            last, reference.tokens.len());
        return Ok(());
    }
    native(&args, &checkpoint, &full, &cfg, reference, None)
}

fn diagnostic_source(root: &Path, manifest: &Value, cfg: &KimiK3Config) -> Result<()> {
    ensure!(KimiK3Config::from_hf(&manifest["checkpoint_config"])? == *cfg
        && manifest["vocab"].as_u64() == Some(cfg.vocab_size as u64),
        "Kimi diagnostic checkpoint config/vocabulary differs");
    let revision = if cfg.dsa.is_some() { "6d0a0202956796543364d666ab19c6ad1a494ee1" } else { REVISION };
    ensure!(manifest["revision"] == revision
        && manifest["source_pin"]["revision"] == revision
        && manifest["snapshot_identity"]["snapshot_revision"] == revision,
        "Kimi diagnostic source/snapshot revision differs");
    for (key, bytes) in [
        ("reference_runner_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/golden.py").as_slice()),
        ("reference_adapter_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/model.py").as_slice()),
    ] {
        ensure!(manifest["source_pin"][key] == digest(bytes), "Kimi diagnostic source pin differs: {key}");
    }
    let pins = &manifest["source_pin"];
    let base = if cfg.dsa.is_some() { &pins["base_decoder"] } else { pins };
    ensure!(base["revision"] == REVISION, "Kimi diagnostic base decoder revision differs");
    for (key, expected) in SOURCE {
        ensure!(base[key] == expected, "Kimi diagnostic base decoder source differs: {key}");
    }
    for key in ["fla_source_sha256", "transformers_source_sha256", "compressed_tensors_source_sha256"] {
        ensure!(sha(&pins[key]), "Kimi diagnostic runtime source digest missing: {key}");
    }
    ensure!(sha(&manifest["set_sha256"]) && sha(&manifest["checkpoint_config_sha256"])
        && manifest["checkpoint_config_sha256"] == manifest["snapshot_identity"]["config_sha256"]
        && sha(&manifest["snapshot_identity"]["tokenizer_sha256"]),
        "Kimi diagnostic config/tokenizer/set binding differs");
    if cfg.dsa.is_some() {
        for (key, bytes) in [
            ("dsa_adapter_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/k31.py").as_slice()),
            ("indexer_ops_sha256", include_bytes!("../../../../../../python/reference/families/mistral_large4/ops.py").as_slice()),
            ("shape_invariant_sha256", include_bytes!("../../../../../../python/reference/shape_invariant.py").as_slice()),
        ] {
            ensure!(pins[key] == digest(bytes), "Kimi diagnostic DSA source differs: {key}");
        }
    }
    let config_bytes = std::fs::read(root.join("checkpoint-config.json"))?;
    ensure!(manifest["checkpoint_config_sha256"] == digest(&config_bytes)
        && serde_json::from_slice::<Value>(&config_bytes)? == manifest["checkpoint_config"],
        "Kimi diagnostic raw checkpoint config differs");
    Ok(())
}

fn skipped_reference(root: &Path, manifest: &Value, cfg: &KimiK3Config)
    -> Result<cuteafd_bench::reference::Reference> {
    ensure!(manifest["schema"] == "cuteafd.kimi.skipped-routed/1"
        && manifest["diagnostic_only"] == true && manifest["tier"] == "quick"
        && manifest["treatment"] == "router+shared-experts; routed contribution zero",
        "Kimi skipped-routed golden requires a matching diagnostic reference, not a full-model reference");
    diagnostic_source(root, manifest, cfg)?;
    let proof = &manifest["prefix_qualification"];
    ensure!(proof["schema"] == "cuteafd.fidelity.prefix/1" && proof["passed"] == true
        && proof["finite"] == true && proof["different_rows"] == serde_json::json!([])
        && proof["argmax_disagreements"] == 0 && proof["rows"] == 512
        && proof["score_from"] == 64 && proof["lengths"] == serde_json::json!([576, 640])
        && proof["fixed_rows"] == 128 && proof["family"] == if cfg.dsa.is_some() { "kimi_k31" } else { "kimi_k3" }
        && proof["set_sha256"] == manifest["set_sha256"]
        && proof["snapshot_identity"] == manifest["snapshot_identity"],
        "Kimi diagnostic reference prefix qualification differs");
    let bytes = std::fs::read(root.join("reference.json"))?;
    ensure!(manifest["reference_sha256"] == digest(&bytes), "Kimi diagnostic reference checksum differs");
    let reference: cuteafd_bench::reference::Reference = serde_json::from_slice(&bytes)?;
    reference.validate()?;
    ensure!(reference.set_sha256 == manifest["set_sha256"].as_str().context("diagnostic set hash")?
        && reference.checkpoint == manifest["checkpoint"].as_str().context("diagnostic checkpoint")?
        && reference.vocab == cfg.vocab_size, "Kimi diagnostic reference identity differs");
    Ok(reference)
}

fn arithmetic_reference(root: &Path, manifest: &Value, cfg: &KimiK3Config,
    args: &GoldenArgs) -> Result<cuteafd_bench::reference::Reference> {
    ensure!(args.skip_routed_experts && !args.capture_layers.is_empty() && args.capture_rows.is_some()
        && args.window.is_some() && args.verify_rows.is_none()
        && manifest["schema"] == "cuteafd.kimi.arithmetic-diagnostic/1"
        && manifest["diagnostic_only"] == true && manifest["qualification_reference"] == false
        && manifest["diagnostic"]["arithmetic"] == "f32"
        && manifest["diagnostic"]["window"].as_str() == args.window.as_deref()
        && manifest["treatment"] == "router+shared-experts; routed contribution zero",
        "Kimi arithmetic diagnostic is capture-only, never an NLL qualification reference");
    diagnostic_source(root, manifest, cfg)?;
    let binding = &manifest["binding"];
    ensure!(binding["source_pin"] == manifest["source_pin"]
        && binding["snapshot_identity"] == manifest["snapshot_identity"]
        && binding["set_sha256"] == manifest["set_sha256"]
        && binding["skip_routed_experts"] == true && binding["state_dtype"] == "float32",
        "Kimi arithmetic diagnostic binding differs");
    let platform_bytes = std::fs::read(root.join("platform.json"))?;
    let platform: Value = serde_json::from_slice(&platform_bytes)?;
    ensure!(manifest["platform_sha256"] == digest(&platform_bytes) && manifest["platform"] == platform
        && sha(&platform["image_sha256"])
        && binding["image_sha256"].as_str() == platform["image_sha256"].as_str()
            .map(|hash| format!("sha256:{hash}")).as_deref(),
        "Kimi arithmetic diagnostic image/platform binding differs");
    let bytes = std::fs::read(root.join("reference.json"))?;
    ensure!(manifest["reference_sha256"] == digest(&bytes), "Kimi arithmetic reference checksum differs");
    let reference: cuteafd_bench::reference::Reference = serde_json::from_slice(&bytes)?;
    reference.validate()?;
    ensure!(reference.windows.len() == 1 && reference.windows[0].id == *args.window.as_ref().unwrap()
        && Some(reference.set_sha256.as_str()) == manifest["set_sha256"].as_str()
        && Some(reference.checkpoint.as_str()) == manifest["checkpoint"].as_str()
        && reference.vocab == cfg.vocab_size, "Kimi arithmetic reference window/identity differs");
    let window = &reference.windows[0];
    ensure!(binding["windows"][&window.id] == digest(&serde_json::to_vec(&window.tokens)?),
        "Kimi arithmetic window tokens differ");
    let logits = root.join("windows").join(&window.id).join("logits.bin");
    ensure!(logits.metadata()?.len() == (window.positions.len() * cfg.vocab_size * 4) as u64
        && manifest["logits_sha256"][&window.id] == digest(&std::fs::read(logits)?),
        "Kimi arithmetic logits checksum/shape differs");
    Ok(reference)
}

fn full_reference(args: &GoldenArgs, cfg: &KimiK3Config) -> Result<cuteafd_bench::reference::Reference> {
    use cuteafd_bench::fidelity_dataset;
    let root = args.golden.as_deref().context("--nll requires --golden")?;
    let bytes = std::fs::read(root.join("manifest.json"))?;
    let manifest: Value = serde_json::from_slice(&bytes)?;
    let mut reference = if manifest["schema"] == "cuteafd.kimi.arithmetic-diagnostic/1" {
        arithmetic_reference(root, &manifest, cfg, args)?
    } else if args.skip_routed_experts
        && (args.last_layer.is_none() || manifest["schema"] == "cuteafd.kimi.skipped-routed/1") {
        skipped_reference(root, &manifest, cfg)?
    } else {
        let (hash, config) = if cfg.dsa.is_some() {
            (fidelity_dataset::KIMI_K31_MANIFEST_SHA256, fidelity_dataset::KIMI_K31_CONFIG)
        } else { (fidelity_dataset::KIMI_K3_MANIFEST_SHA256, fidelity_dataset::KIMI_K3_CONFIG) };
        ensure!(digest(&bytes) == hash, "Kimi F32 reference manifest differs from immutable publication");
        ensure!(manifest["config"] == config && manifest["vocab"].as_u64() == Some(cfg.vocab_size as u64),
            "Kimi F32 reference config/vocabulary differs");
        fidelity_dataset::load(root, &manifest)?
    };
    let mut windows = if manifest["schema"] == "cuteafd.kimi.arithmetic-diagnostic/1" {
        // The strict capture-only envelope already selected its one explicit window.
        reference.windows
    } else {
        fidelity_dataset::quick_windows(&reference)?
    };
    if let Some(id) = &args.window {
        windows.retain(|window| &window.id == id);
        ensure!(windows.len() == 1, "Kimi smoke window must belong to the sealed quick subset");
    }
    ensure!(windows.iter().all(|window| window.media.is_empty() && window.tokens.len() <= 16384
        && window.score_from > 0 && window.score_from < window.tokens.len()),
        "Kimi full-forward window needs text-only bounded causal scoring");
    reference.windows = windows;
    Ok(reference)
}

struct Scoring {
    panel: cuteafd_bench::reference::Reference,
    bms: Option<BmsTarget>,
}

struct BmsTarget {
    layout: cuteafd_core::MlaKvLayout,
    model: String,
    precision: cuteafd_bench::fidelity_precision::Precision,
}

impl GoldenArgs {
    /// Resolve the same active core and expert manifest as the golden loader
    /// before native startup, including for a headers-only preflight.
    fn bms_target(&self, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        reference_root: &str) -> Result<Option<BmsTarget>> {
        let Some(layout) = self.bms_prefill else { return Ok(None); };
        if let Some(selected) = view.exlr8_v4_manifest() {
            ensure!(self.exlr8_manifest.as_deref() == Some(selected.name.as_str()),
                "Kimi BMS expert manifest differs from the selected EXLR8 view");
        }
        let model = cuteafd_api::openai::snapshot_model_id(view.snapshot())
            .unwrap_or_else(|| view.snapshot().display().to_string());
        let mut settings = vec![serde_json::json!({"name":"core-view", "value":view.mode().name()})];
        if let Some(manifest) = &self.exlr8_manifest {
            settings.push(serde_json::json!({"name":"exlr8-manifest", "value":manifest}));
        }
        let precision = cuteafd_bench::fidelity_precision::resolve(&model, Some(view.snapshot()),
            &Value::Array(settings), reference_root, None)?;
        Ok(Some(BmsTarget { layout, model, precision }))
    }
}

fn full_run(args: GoldenArgs) -> Result<()> {
    ensure!(args.last_layer.is_none() || args.skip_routed_experts,
        "Kimi partial --last-layer --nll requires --skip-routed-experts");
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select_with_manifest(
            &args.snapshot, args.exlr8_manifest.as_deref()))?;
    args.attention.validate_view(&view)?;
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &view, false, false)?;
    let full = KimiK3Config::from_hf(&checkpoint.config)?;
    full.release_geometry()?;
    args.validate_integer_kv(&checkpoint, &full)?;
    let cfg = match args.last_layer {
        Some(last) => admission::prefix(&full, last.checked_add(1).context("Kimi last-layer overflow")?)?,
        None => full.clone(),
    };
    args.hosted(&cfg)?;
    let panel = full_reference(&args, &full)?;
    let windows = &panel.windows;
    let view = checkpoint.view.as_ref().context("Kimi golden requires the immutable selected checkpoint view")?;
    let bms = args.bms_target(view, &panel.checkpoint)?;
    let mut provenance = args.selected_provenance(view);
    if args.last_layer.is_some() {
        provenance["diagnostic_only"] = serde_json::json!(true);
        provenance["partial_prefix"] = serde_json::json!(true);
        provenance["nll_kl_comparable"] = serde_json::json!(false);
        provenance["nll_kl_note"] = serde_json::json!(
            "truncated BF16 prefix with routed experts skipped scored against full-model F32 reference; NLL/KL are diagnostic only, non-comparable, and never a pass/fail gate"
        );
        provenance["dsa_layers_included"] = serde_json::json!(
            cfg.dsa.is_some().then(|| cfg.mla_layers()).unwrap_or(0));
        provenance["dsa_layers_total"] = serde_json::json!(
            full.dsa.is_some().then(|| full.mla_layers()).unwrap_or(0));
    }
    println!("Kimi {} run provenance: {provenance}",
        if args.last_layer.is_some() { "partial-prefix" } else { "all-layer" });
    println!("Kimi F32 reference: {} windows={} scored_rows={}", args.reference_receipt()?,
        windows.len(), windows.iter().map(|w| w.positions.len()).sum::<usize>());
    if args.check_headers { return Ok(()); }
    let output = args.save_logits.as_deref().context("--nll requires --save-logits")?;
    ensure!(!output.try_exists()? && output.parent().is_some_and(Path::is_dir),
        "Kimi logits output needs an existing parent and a new directory");
    native(&args, &checkpoint, &full, &cfg, Reference { tokens: vec![], hidden: vec![] }, Some(&Scoring { panel, bms }))
}

fn forward_chunks(tokens: usize, capacity: usize) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!((2..=16384).contains(&tokens)
        && (1..=cuteafd_loader_kimi_k3::families::kimi_k3::allocation::LANE_ROWS_MAX).contains(&capacity),
        "Kimi causal window/chunk extent differs");
    let count = tokens - 1;
    Ok((0..count).step_by(capacity).map(|first| first..(first + capacity).min(count)).collect())
}

fn score_windows(args: &GoldenArgs, engine: &Engine<'_>, pool: &mut cuteafd_engine::prefix::RefPagePool,
    scoring: &Scoring, capacity: usize,
    full: &KimiK3Config, cfg: &KimiK3Config, ownership: &super::startup::Ownership) -> Result<()> {
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_bench::{fidelity_rows, reference::Fidelity};
    use std::io::Write;
    let root = args.save_logits.as_deref().context("--nll requires --save-logits")?;
    std::fs::create_dir(root).context("Kimi logits output must be a new directory")?;
    let provenance = args.loaded_provenance(engine.target_view(), full, cfg, ownership, engine.decode_buckets_active()?);
    let panel = &scoring.panel;
    let windows = &panel.windows;
    let started = std::time::Instant::now();
    let capture = Capture::new(args, windows, capacity, args.prefill()?.unit_rows as usize,
        provenance.clone())?;
    if let Some(capture) = &capture { engine.attach_capture(capture.clone())?; }
    let mut records = Vec::new();
    engine.reset_cold_state()?;
    for window in windows {
        let chunks = forward_chunks(window.tokens.len(), capacity)?;
        let count = window.tokens.len() - 1;
        let pages = pool.alloc(count.div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
        let dump = root.join(&window.id);
        let probe = Probe::new(ProbeSpec { cold: true, no_speculation: true,
            prompt_ids: Some(window.tokens.clone()), score_from: Some(window.score_from),
            score_positions: Some(window.positions.iter().map(|p| p.pos).collect()),
            top_k: 32, want: window.want(), dump_rows: Some(dump.clone()), ..Default::default() });
        probe.admitted("kimi_k3", &window.tokens, 0);
        probe.selected_score_path("prefill");
        probe.provenance(provenance.clone());
        let mut forward_seconds = 0.0;
        for chunk in chunks {
            let (first, end) = (chunk.start, chunk.end);
            if let Some(capture) = &capture { capture.arm(first, end - first); }
            let sequences = vec![vec![super::device::SequenceRows {
                slot: 0, start: first, rows: end - first, pages: &pages }]];
            let forward_started = std::time::Instant::now();
            engine.forward(&[window.tokens[first..end].to_vec()], &sequences, pool,
                |lane, offset, rows, logits| {
                    ensure!(lane == 0 && logits.len() == rows * 163840, "Kimi full-forward logits shape differs");
                    for (row, logits) in logits.chunks_exact(163840).enumerate() {
                        let position = first + offset + row + 1;
                        if position >= window.score_from { probe.row(position, logits); }
                    }
                    Ok(())
                })?;
            forward_seconds += forward_started.elapsed().as_secs_f64();
            probe.scored_prefill_chunk(first + 1, end - first);
        }
        println!("Kimi scored prefill window {}: tokens={} forward_seconds={:.6} tokens_per_second={:.3} includes_head_and_readback=true",
            window.id, count, forward_seconds, count as f64 / forward_seconds);
        let record = probe.record();
        ensure!(record.error.is_none(), "Kimi row dump failed: {:?}", record.error);
        let mut score = window.score(&record.rows);
        ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(),
            "Kimi full-forward did not cover every finite scored row");
        fidelity_rows::score_compact(163840, window, &dump, &mut score)?;
        println!("Kimi window {}: rows={} top-1={:.4}% mean NLL={:.8} mean KL(top1024+tail)={:.8}",
            window.id, score.positions, score.top1 * 100.0, score.nll, score.kl);
        let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(format!("{}.json", window.id)))?;
        serde_json::to_writer(&mut out, &serde_json::json!({"probe":record,"score":score,"prefill_timing":{
            "tokens":count,"forward_seconds":forward_seconds,"tokens_per_second":count as f64 / forward_seconds,
            "includes_head_and_readback":true}}))?;
        out.write_all(b"\n")?;
        records.extend(score.records);
        // Forward's terminal head readback joins both producer ranks. Reset
        // joins each exact lane before reusing slot zero and its logical pages.
        engine.reset_cold_state()?;
        pool.release(&pages);
    }
    let score = Fidelity::from_records(records);
    if let Some(target) = &scoring.bms {
        use cuteafd_bench::{fidelity, fidelity_dataset as dataset};
        let seconds = started.elapsed().as_secs_f64();
        let (revision, config, manifest) = if full.dsa.is_some() {
            (dataset::KIMI_K31_REVISION, dataset::KIMI_K31_CONFIG, dataset::KIMI_K31_MANIFEST_SHA256)
        } else {
            (dataset::KIMI_K3_REVISION, dataset::KIMI_K3_CONFIG, dataset::KIMI_K3_MANIFEST_SHA256)
        };
        let run = fidelity::Run {
            schema: "cuteafd.fidelity.run/2".into(), arm: target.layout.label().into(), checkpoint: target.model.clone(),
            family: Some(full.family_id().into()), set_sha256: panel.set_sha256.clone(),
            reference_sha256: manifest.into(), tier: "quick".into(), path_shape: "prefill-shaped".into(),
            kl_kind: "reference-top1024-plus-tail".into(), verify_rows: None,
            dataset: Some(serde_json::json!({"repository":dataset::REPOSITORY, "revision":revision, "config":config})),
            reference_selection: None, standard_balance: None, engine: "kimi-golden".into(),
            settings: provenance, seconds, score, precision: Some(target.precision.clone()),
            floor_top1: panel.expect.top1_min, floor_kl: panel.expect.kl_max,
            tripwire_expect: panel.expect.tripwires.clone(),
        };
        return write_bms_report(root, &run);
    }
    println!("Kimi prefill logits: rows={} top-1 agreement {:.4}% | mean NLL engine {:.8} | mean KL(top1024+tail) {:.8}",
        score.positions, score.top1 * 100.0, score.nll, score.kl);
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("fidelity.json"))?;
    serde_json::to_writer(out, &serde_json::json!({"schema":"cuteafd.kimi.golden/1",
        "reference":args.reference_receipt()?,
        "path_shape":"prefill-shaped","kl_kind":"top1024+tail","provenance":provenance,"score":score}))?;
    Ok(())
}

fn write_bms_report(root: &Path, run: &cuteafd_bench::fidelity::Run) -> Result<()> {
    let verdict = cuteafd_bench::fidelity::verdict(run);
    let out = std::fs::File::create_new(root.join("fidelity.json"))?;
    serde_json::to_writer(out, &serde_json::json!({"run":run, "verdict":verdict}))?;
    println!("Kimi BMS prefill generated rows={} pass={} top-1={:.4}% KL={:.8}",
        verdict.generated.positions, verdict.pass, verdict.generated.top1 * 100.0, verdict.generated.kl);
    ensure!(verdict.pass, "Kimi BMS prefill generated-row fidelity failed: {:?}", verdict.reasons);
    Ok(())
}

/// 1-row serving decode scoring: prefill each window up to `score_from`, then
/// step 1 row at a time (`speculative = false`, `Cycle::Decode`), replaying
/// startup `rows=1` decode graphs when enabled.
fn score_decode(args: &GoldenArgs, engine: &Engine<'_>, pool: &mut cuteafd_engine::prefix::RefPagePool,
    windows: &[cuteafd_bench::reference::Window], capacity: usize, graphs: bool,
    full: &KimiK3Config, cfg: &KimiK3Config, ownership: &super::startup::Ownership) -> Result<()> {
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_bench::{fidelity_rows, reference::Fidelity};
    use cuteafd_engine::prefix::PrefixFamily;
    use std::io::Write;
    let root = args.save_logits.as_deref().context("--nll requires --save-logits")?;
    std::fs::create_dir(root).context("Kimi logits output must be a new directory")?;
    let provenance = args.loaded_provenance(engine.target_view(), full, cfg, ownership, engine.decode_buckets_active()?);
    let family = engine.prefix_family()?;
    let library = engine.library();
    let mut records = Vec::new();
    let captures = cuteafd_ffi::graph_captures();
    for window in windows {
        let count = window.tokens.len() - 1;
        let units = pool.alloc(window.tokens.len().div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
        let mut placement = super::prefix::Placement { media_spans: Vec::new(), units: units.clone(), slot: 0, len: 0, state_len: 0 };
        family.bind(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        let dump = root.join(&window.id);
        let probe = Probe::new(ProbeSpec { cold: true, no_speculation: true,
            prompt_ids: Some(window.tokens.clone()), score_from: Some(window.score_from),
            score_positions: Some(window.positions.iter().map(|p| p.pos).collect()),
            top_k: 32, want: window.want(), dump_rows: Some(dump.clone()), ..Default::default() });
        probe.admitted("kimi_k3", &window.tokens, 0);
        probe.selected_score_path(if graphs { "decode-graphs" } else { "decode-eager" });
        probe.provenance(provenance.clone());
        let prefix = window.score_from - 1;
        for first in (0..prefix).step_by(capacity) {
            let chunk = &window.tokens[first..(first + capacity).min(prefix)];
            engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Prefill, &mut [(&mut placement, chunk)], pool, 1, true)?;
        }
        for first in prefix..count {
            let logits = engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, &mut [(&mut placement, &window.tokens[first..first + 1])], pool, 1, graphs)?;
            library.cuda_set_device(args.split_device.unwrap_or(args.device))?;
            let values = logits.to_host(library)?;
            ensure!(values.len() == 163840, "Kimi decode logits shape differs");
            let position = first + 1;
            if position >= window.score_from { probe.row(position, &values); }
        }
        let record = probe.record();
        ensure!(record.error.is_none(), "Kimi row dump failed: {:?}", record.error);
        let mut score = window.score(&record.rows);
        ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == window.positions.len(),
            "Kimi decode scoring did not cover every finite scored row");
        fidelity_rows::score_compact(163840, window, &dump, &mut score)?;
        println!("Kimi window {} decode graphs={graphs}: rows={} top-1={:.4}% mean NLL={:.8} mean KL(top1024+tail)={:.8}",
            window.id, score.positions, score.top1 * 100.0, score.nll, score.kl);
        let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(format!("{}.json", window.id)))?;
        serde_json::to_writer(&mut out, &serde_json::json!({"probe":record,"score":score}))?;
        out.write_all(b"\n")?;
        records.extend(score.records);
        family.drain().map_err(|error| anyhow::anyhow!("{error}"))?;
        family.discard(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        pool.release(&units);
    }
    let steady = cuteafd_ffi::graph_captures() - captures;
    let replays = engine.graph_replays()?;
    let score = Fidelity::from_records(records);
    println!("Kimi decode logits: graphs={graphs} replays={replays} steady_captures={steady} rows={} top-1 agreement {:.4}% | mean NLL engine {:.8} | mean KL(top1024+tail) {:.8}",
        score.positions, score.top1 * 100.0, score.nll, score.kl);
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("fidelity.json"))?;
    serde_json::to_writer(out, &serde_json::json!({"schema":"cuteafd.kimi.golden/1",
        "reference":args.reference_receipt()?,
        "path_shape":"decode-shaped","kl_kind":"top1024+tail","provenance":provenance,
        "graph_replays":replays,"score":score}))?;
    Ok(())
}

/// Decode-shaped scoring: prefill each window to score_from, then verify
/// `verify` teacher-forced rows per cycle and accept them all, exactly the
/// serving speculative path (replay records, verify MLA, KDA commit). With
/// startup graphs on, every exact width up to `verify` replays; the final
/// shorter cycle uses its own exact width.
fn score_verify(args: &GoldenArgs, engine: &Engine<'_>, pool: &mut cuteafd_engine::prefix::RefPagePool,
    windows: &[cuteafd_bench::reference::Window], capacity: usize, verify: usize, graphs: bool,
    full: &KimiK3Config, cfg: &KimiK3Config, ownership: &super::startup::Ownership) -> Result<()> {
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use cuteafd_bench::{fidelity_rows, reference::Fidelity};
    use cuteafd_engine::prefix::PrefixFamily;
    use std::io::Write;
    let root = args.save_logits.as_deref().context("--nll requires --save-logits")?;
    std::fs::create_dir(root).context("Kimi logits output must be a new directory")?;
    let provenance = args.loaded_provenance(engine.target_view(), full, cfg, ownership, engine.decode_buckets_active()?);
    let family = engine.prefix_family()?;
    let library = engine.library();
    if graphs && verify > 64 {
        let _startup = crate::shared::decode_graph::sites::startup(true);
        engine.warm_explicit_verify_graphs(verify)?;
    }
    if graphs {
        crate::shared::decode_graph::device::seal_cross_device_capture();
    }
    let mut records = Vec::new();
    let captures = cuteafd_ffi::graph_captures();
    for window in windows {
        let count = window.tokens.len() - 1;
        let end = args.verify_limit.map_or(count, |limit| count.min(window.score_from - 1 + limit));
        let units = pool.alloc(window.tokens.len().div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
        let mut placement = super::prefix::Placement { media_spans: Vec::new(), units: units.clone(), slot: 0, len: 0, state_len: 0 };
        family.bind(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        let dump = root.join(&window.id);
        let probe = Probe::new(ProbeSpec { cold: true, no_speculation: true,
            prompt_ids: Some(window.tokens.clone()), score_from: Some(window.score_from),
            score_positions: Some(window.positions.iter().map(|p| p.pos)
                .filter(|&pos| pos <= end).collect()),
            top_k: 32, want: window.want(), dump_rows: Some(dump.clone()), ..Default::default() });
        probe.admitted("kimi_k3", &window.tokens, 0);
        probe.selected_score_path(if graphs { "verify-graphs" } else { "verify-eager" });
        probe.provenance(provenance.clone());
        // Prompt prefix: rows 0..score_from-1, chunked at the lane capacity.
        let prefix = window.score_from - 1;
        for first in (0..prefix).step_by(capacity) {
            let chunk = &window.tokens[first..(first + capacity).min(prefix)];
            engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Prefill, &mut [(&mut placement, chunk)], pool, 1, true)?;
        }
        let mut first = prefix;
        while first < end {
            let rows = &window.tokens[first..(first + verify).min(end)];
            let start = placement.len;
            let logits = engine.verify_device(&mut [(&mut placement, rows)], pool, graphs)?;
            library.cuda_set_device(args.split_device.unwrap_or(args.device))?;
            let values = logits.to_host(library)?;
            for (row, logits) in values.chunks_exact(163840).enumerate() {
                let position = first + row + 1;
                if position >= window.score_from { probe.row(position, logits); }
            }
            let mut seq = super::backend::DraftState::default();
            placement.len = start + rows.len();
            engine.accept_provisional::<_, ()>(&mut [crate::shared::qwen::scheduler::Verified {
                placement: &mut placement, seq: &mut seq, start, history: (), rows,
                first_row: 0, kept: Some((rows.len(), 0)), finished: false, neural: false }])?;
            first += rows.len();
        }
        let record = probe.record();
        ensure!(record.error.is_none(), "Kimi row dump failed: {:?}", record.error);
        let mut scored = window.clone();
        scored.positions.retain(|p| p.pos <= end);
        let mut score = scored.score(&record.rows);
        ensure!(score.missing == 0 && score.non_finite == 0 && score.records.len() == scored.positions.len(),
            "Kimi verify scoring did not cover every finite scored row");
        fidelity_rows::score_compact(163840, &scored, &dump, &mut score)?;
        println!("Kimi window {} verify={verify} graphs={graphs}: rows={} top-1={:.4}% mean NLL={:.8} mean KL(top1024+tail)={:.8}",
            window.id, score.positions, score.top1 * 100.0, score.nll, score.kl);
        let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(format!("{}.json", window.id)))?;
        serde_json::to_writer(&mut out, &serde_json::json!({"probe":record,"score":score}))?;
        out.write_all(b"\n")?;
        records.extend(score.records);
        family.drain().map_err(|error| anyhow::anyhow!("{error}"))?;
        family.discard(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        pool.release(&units);
    }
    // The bounded controller captures a returning unpinned width on its second
    // miss (the shorter final verify cycle has its own width, and speculative
    // row one is never in the startup geometry). That is the intended adaptive
    // policy, not a startup seal; report the count beside the replays.
    let steady = cuteafd_ffi::graph_captures() - captures;
    let replays = engine.graph_replays()?;
    let score = Fidelity::from_records(records);
    println!("Kimi verify logits: verify={verify} graphs={graphs} replays={replays} steady_captures={steady} rows={} top-1 agreement {:.4}% | mean NLL engine {:.8} | mean KL(top1024+tail) {:.8}",
        score.positions, score.top1 * 100.0, score.nll, score.kl);
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("fidelity.json"))?;
    serde_json::to_writer(out, &serde_json::json!({"schema":"cuteafd.kimi.golden/1",
        "reference":args.reference_receipt()?,
        "path_shape":"verify-shaped","kl_kind":"top1024+tail","provenance":provenance,
        "graph_replays":replays,"score":score}))?;
    Ok(())
}

fn check_wide_logits(values: &[f32], rows: usize, vocab: usize) -> Result<()> {
    ensure!(rows > 0 && vocab > 0 && rows.checked_mul(vocab) == Some(values.len()),
        "Kimi wide-batch expected {rows} x {vocab} logits, got {}", values.len());
    ensure!(values.iter().all(|v| v.is_finite()), "Kimi wide-batch nonfinite logits");
    Ok(())
}

// Top-1 and cosine remain diagnostics. Every path must preserve the target bits,
// including the next decode after a partial KDA commit.
fn require_wide_parity(stage: &str, rows: usize, identical: [usize; 3]) -> Result<()> {
    ensure!(rows > 0 && identical == [rows; 3],
        "Kimi wide-batch {stage} mismatch: bit-identical rows {identical:?}, expected {rows} per comparison");
    Ok(())
}

/// Multi-sequence 128-row verify + KDA commit + graphed replay oracle.
/// Runs 16 independent sequences (distinct prefixes, 8 verify tokens each = 128 rows)
/// solo (1x8), batched 16x8 eager, and batched 16x8 graphed (capture + replay),
/// then commits partial kept counts (1..=8) via `kda_commit_m128` and checks
/// post-commit follow-up decode logits against solo.
fn score_wide_batch(args: &GoldenArgs, engine: &Engine<'_>, pool: &mut cuteafd_engine::prefix::RefPagePool,
    windows: &[cuteafd_bench::reference::Window], full: &KimiK3Config, cfg: &KimiK3Config,
    ownership: &super::startup::Ownership) -> Result<()> {
    use cuteafd_engine::prefix::PrefixFamily;
    let decode_rows = args.resolved_decode_rows()?;
    ensure!(decode_rows == 128, "Kimi --wide-batch requires --decode-rows 128 (got {decode_rows})");
    ensure!(!windows.is_empty(), "Kimi --wide-batch needs at least one reference window");
    let root = args.save_logits.as_deref().context("--wide-batch requires --save-logits")?;
    std::fs::create_dir(root).context("Kimi wide-batch output must be a new directory")?;
    let provenance = args.loaded_provenance(engine.target_view(), full, cfg, ownership, engine.decode_buckets_active()?);
    let family = engine.prefix_family()?;
    let library = engine.library();
    let head_device = args.split_device.unwrap_or(args.device);
    let vocab = cfg.vocab_size;

    const SEQS: usize = 16;
    const VERIFY: usize = 8;
    const TOTAL_ROWS: usize = SEQS * VERIFY;
    // Build 16 distinct (prefix, verify[8], kept, followup_tok) samples from the sealed quick windows.
    struct Sample { prefix: Vec<u32>, verify: Vec<u32>, kept: usize, followup: u32 }
    let mut samples = Vec::with_capacity(SEQS);
    for idx in 0..SEQS {
        let win = &windows[idx % windows.len()];
        let prefix_len = 24 + (idx * 5) % 40;
        let offset = (idx / windows.len()) * 80;
        ensure!(offset + prefix_len + VERIFY + 1 <= win.tokens.len(), "Kimi --wide-batch window too short");
        let prefix = win.tokens[offset..offset + prefix_len].to_vec();
        let verify = win.tokens[offset + prefix_len..offset + prefix_len + VERIFY].to_vec();
        let kept = (idx % VERIFY) + 1; // exercises kept = 1..=8 across the 16 slots
        let followup = win.tokens[offset + prefix_len + kept];
        samples.push(Sample { prefix, verify, kept, followup });
    }

    let argmax = |row: &[f32]| -> usize {
        row.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i).unwrap_or(0)
    };
    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (x as f64, y as f64);
            dot += xd * yd; na += xd * xd; nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    };
    let compare_rows = |a: &[Vec<f32>], b: &[Vec<f32>]| -> (usize, usize, f64, f64) {
        let mut bit_eq = 0usize;
        let mut top1_eq = 0usize;
        let mut max_abs = 0.0f64;
        let mut min_cos = 1.0f64;
        for (ra, rb) in a.iter().zip(b.iter()) {
            let mut exact = true;
            for (&x, &y) in ra.iter().zip(rb.iter()) {
                if x.to_bits() != y.to_bits() { exact = false; }
                let diff = (f64::from(x) - f64::from(y)).abs();
                if diff > max_abs { max_abs = diff; }
            }
            if exact { bit_eq += 1; }
            if argmax(ra) == argmax(rb) { top1_eq += 1; }
            let c = cosine(ra, rb);
            if c < min_cos { min_cos = c; }
        }
        (bit_eq, top1_eq, max_abs, min_cos)
    };

    // 0. Explicitly capture 128-row verify graphs per rank sequentially without launching (#1878),
    // then seal cross-device capture for live 2-GPU steps (matching serve-kimi startup).
    let warmed_128 = {
        let _startup = crate::shared::decode_graph::sites::startup(true);
        engine.warm_explicit_verify_graphs(TOTAL_ROWS)?
    };
    crate::shared::decode_graph::device::seal_cross_device_capture();

    // 1. Solo reference: each sequence individually (8-row verify + partial commit + 1-row follow-up).
    let mut solo_verify: Vec<Vec<f32>> = Vec::with_capacity(TOTAL_ROWS);
    let mut solo_followup: Vec<Vec<f32>> = Vec::with_capacity(SEQS);
    for sample in &samples {
        let total_toks = sample.prefix.len() + VERIFY + 1;
        let units = pool.alloc(total_toks.div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
        let mut placement = super::prefix::Placement { media_spans: Vec::new(), units: units.clone(), slot: 0, len: 0, state_len: 0 };
        family.bind(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Prefill, &mut [(&mut placement, &sample.prefix)], pool, 1, false)?;
        let start = placement.len;
        let logits = engine.verify_device(&mut [(&mut placement, &sample.verify)], pool, false)?;
        library.cuda_set_device(head_device)?;
        let values = logits.to_host(library)?;
        check_wide_logits(&values, VERIFY, vocab)?;
        for row in values.chunks_exact(vocab) { solo_verify.push(row.to_vec()); }
        let mut seq = super::backend::DraftState::default();
        placement.len = start + sample.kept;
        engine.accept_provisional::<_, ()>(&mut [crate::shared::qwen::scheduler::Verified {
            placement: &mut placement, seq: &mut seq, start, history: (), rows: &sample.verify,
            first_row: 0, kept: Some((sample.kept, 0)), finished: false, neural: false }])?;
        let follow = engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, &mut [(&mut placement, &[sample.followup])], pool, 1, false)?;
        library.cuda_set_device(head_device)?;
        let follow_vals = follow.to_host(library)?;
        check_wide_logits(&follow_vals, 1, vocab)?;
        solo_followup.push(follow_vals);
        family.drain().map_err(|error| anyhow::anyhow!("{error}"))?;
        family.discard(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
        pool.release(&units);
    }

    // Helper: run all 16 sequences together as one 128-row verify + 16-slot commit + 16-row follow-up.
    let mut run_batched = |graphed: bool| -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, u64, u64)> {
        let mut all_units = Vec::with_capacity(SEQS);
        let mut placements = Vec::with_capacity(SEQS);
        for (slot, sample) in samples.iter().enumerate() {
            let total_toks = sample.prefix.len() + VERIFY + 1;
            let units = pool.alloc(total_toks.div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
            let mut placement = super::prefix::Placement { media_spans: Vec::new(), units: units.clone(), slot, len: 0, state_len: 0 };
            family.bind(&mut placement).map_err(|error| anyhow::anyhow!("{error}"))?;
            engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Prefill, &mut [(&mut placement, &sample.prefix)], pool, 1, false)?;
            all_units.push(units);
            placements.push(placement);
        }
        let starts: Vec<usize> = placements.iter().map(|p| p.len).collect();
        let captures_before = cuteafd_ffi::graph_captures();
        let replays_before = engine.graph_replays()?;
        let logits = {
            let mut batch: Vec<(&mut super::prefix::Placement, &[u32])> = placements.iter_mut()
                .zip(&samples).map(|(p, s)| (p, s.verify.as_slice())).collect();
            engine.verify_device(&mut batch, pool, graphed)?
        };
        library.cuda_set_device(head_device)?;
        let values = logits.to_host(library)?;
        let captures_delta = cuteafd_ffi::graph_captures() - captures_before;
        let replays_delta = engine.graph_replays()? - replays_before;
        check_wide_logits(&values, TOTAL_ROWS, vocab)?;
        let verify_rows: Vec<Vec<f32>> = values.chunks_exact(vocab).map(|r| r.to_vec()).collect();
        let mut states: Vec<super::backend::DraftState> = (0..SEQS).map(|_| Default::default()).collect();
        for ((p, &start), s) in placements.iter_mut().zip(&starts).zip(&samples) { p.len = start + s.kept; }
        {
            let mut verified: Vec<crate::shared::qwen::scheduler::Verified<'_, super::prefix::Placement, super::backend::DraftState, ()>> =
                placements.iter_mut().zip(states.iter_mut()).zip(&starts).zip(&samples).enumerate()
                    .map(|(i, (((p, seq), &start), s))| crate::shared::qwen::scheduler::Verified {
                        placement: p, seq, start, history: (), rows: &s.verify,
                        first_row: i * VERIFY, kept: Some((s.kept, 0)), finished: false, neural: false
                    }).collect();
            engine.accept_provisional(&mut verified)?;
        }
        // Run each sequence's 1-token follow-up individually so it executes the exact same 1-row
        // decode path as solo, isolating the 16-slot kda_commit_m128 state commit.
        let mut follow_rows = Vec::with_capacity(SEQS);
        for (p, s) in placements.iter_mut().zip(&samples) {
            let follow_logits = engine.step_device(cuteafd_ffi::expert_usage::UsagePhase::Decode, &mut [(p, &[s.followup])], pool, 1, false)?;
            library.cuda_set_device(head_device)?;
            let follow_vals = follow_logits.to_host(library)?;
            check_wide_logits(&follow_vals, 1, vocab)?;
            follow_rows.push(follow_vals);
        }
        family.drain().map_err(|error| anyhow::anyhow!("{error}"))?;
        for p in &mut placements { family.discard(p).map_err(|error| anyhow::anyhow!("{error}"))?; }
        for units in &all_units { pool.release(units); }
        Ok((verify_rows, follow_rows, captures_delta, replays_delta))
    };

    // 2. Batched 128-row eager (KDA + FFN run eagerly; Context replays its prewarmed 128-row graph).
    let (eager_verify, eager_follow, eager_caps, eager_replays) = run_batched(false)?;
    let verify = compare_rows(&solo_verify, &eager_verify);
    let follow = compare_rows(&solo_followup, &eager_follow);
    #[cfg(test)]
    if args.integer_wide_oracle {
        // Persist the numerical hold point even if a later graph launch fails.
        let out = std::fs::OpenOptions::new().write(true).create_new(true)
            .open(root.join("integer-solo-vs-eager.json"))?;
        serde_json::to_writer_pretty(out, &serde_json::json!({
            "diagnostic_only": true, "provenance": provenance,
            "verify": {"identical":verify.0,"rows":TOTAL_ROWS,"max_abs_diff":verify.2},
            "followup": {"identical":follow.0,"rows":SEQS,"max_abs_diff":follow.2},
        }))?;
        ensure!(verify.0 == TOTAL_ROWS && follow.0 == SEQS,
            "integer wide solo vs eager mismatch: verify {verify:?}, follow-up {follow:?}");
    }
    // 3. Two batched 128-row graphed replay passes (KDA + FFN + Context all replay; 0 new captures).
    let (rep1_verify, rep1_follow, rep1_caps, rep1_replays) = run_batched(true)?;
    let (rep2_verify, rep2_follow, rep2_caps, rep2_replays) = run_batched(true)?;

    let (solo_vs_eager_bit, solo_vs_eager_top1, solo_vs_eager_max, solo_vs_eager_cos) = verify;
    let (eager_vs_rep_bit, eager_vs_rep_top1, eager_vs_rep_max, eager_vs_rep_cos) = compare_rows(&eager_verify, &rep1_verify);
    let (rep1_vs_rep2_bit, rep1_vs_rep2_top1, rep1_vs_rep2_max, rep1_vs_rep2_cos) = compare_rows(&rep1_verify, &rep2_verify);
    let (follow_solo_vs_eager_bit, follow_solo_vs_eager_top1, follow_solo_vs_eager_max, follow_solo_vs_eager_cos) = follow;
    let (follow_solo_vs_rep_bit, follow_solo_vs_rep_top1, follow_solo_vs_rep_max, follow_solo_vs_rep_cos) = compare_rows(&solo_followup, &rep1_follow);
    let (follow_rep1_vs_rep2_bit, follow_rep1_vs_rep2_top1, follow_rep1_vs_rep2_max, follow_rep1_vs_rep2_cos) = compare_rows(&rep1_follow, &rep2_follow);

    let per_slot_followup: Vec<serde_json::Value> = (0..SEQS).map(|i| {
        let max_d = solo_followup[i].iter().zip(&rep1_follow[i]).map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).fold(0.0f64, f64::max);
        serde_json::json!({
            "slot": i, "kept": samples[i].kept,
            "solo_top1": argmax(&solo_followup[i]), "eager_top1": argmax(&eager_follow[i]), "rep_top1": argmax(&rep1_follow[i]),
            "cosine": cosine(&solo_followup[i], &rep1_follow[i]), "max_abs_diff": max_d,
        })
    }).collect();

    let receipt = serde_json::json!({
        "schema": "cuteafd.kimi.wide-batch-128/1",
        "decode_rows": decode_rows,
        "sequences": SEQS,
        "verify_per_sequence": VERIFY,
        "total_verify_rows": TOTAL_ROWS,
        "provenance": provenance,
        "warmed_128_executables": warmed_128,
        "passes": {
            "eager": { "captures": eager_caps, "replays": eager_replays },
            "graphed_replay_1": { "captures": rep1_caps, "replays": rep1_replays },
            "graphed_replay_2": { "captures": rep2_caps, "replays": rep2_replays },
        },
        "verify_parity": {
            "solo_vs_eager": { "bit_identical_rows": solo_vs_eager_bit, "top1_exact_rows": solo_vs_eager_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": solo_vs_eager_max, "min_cosine": solo_vs_eager_cos },
            "eager_vs_graphed_replay": { "bit_identical_rows": eager_vs_rep_bit, "top1_exact_rows": eager_vs_rep_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": eager_vs_rep_max, "min_cosine": eager_vs_rep_cos },
            "graphed_replay_1_vs_2": { "bit_identical_rows": rep1_vs_rep2_bit, "top1_exact_rows": rep1_vs_rep2_top1, "total_rows": TOTAL_ROWS, "max_abs_diff": rep1_vs_rep2_max, "min_cosine": rep1_vs_rep2_cos },
        },
        "kda_commit_m128_followup_parity": {
            "solo_vs_eager": { "bit_identical_rows": follow_solo_vs_eager_bit, "top1_exact_rows": follow_solo_vs_eager_top1, "total_rows": SEQS, "max_abs_diff": follow_solo_vs_eager_max, "min_cosine": follow_solo_vs_eager_cos },
            "solo_vs_graphed_replay": { "bit_identical_rows": follow_solo_vs_rep_bit, "top1_exact_rows": follow_solo_vs_rep_top1, "total_rows": SEQS, "max_abs_diff": follow_solo_vs_rep_max, "min_cosine": follow_solo_vs_rep_cos },
            "graphed_replay_1_vs_2": { "bit_identical_rows": follow_rep1_vs_rep2_bit, "top1_exact_rows": follow_rep1_vs_rep2_top1, "total_rows": SEQS, "max_abs_diff": follow_rep1_vs_rep2_max, "min_cosine": follow_rep1_vs_rep2_cos },
            "per_slot": per_slot_followup,
        },
    });
    println!("Kimi wide-batch 128-row oracle: {}", serde_json::to_string_pretty(&receipt)?);
    let out = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join("wide-batch-128.json"))?;
    serde_json::to_writer_pretty(out, &receipt)?;

    ensure!(warmed_128 > 0 && rep1_caps == 0 && rep2_caps == 0 && rep1_replays > eager_replays && rep2_replays == rep1_replays,
        "Kimi 128-row graphed replay failed (warmed={warmed_128}, eager_replays={eager_replays}, rep1=({rep1_caps},{rep1_replays}), rep2=({rep2_caps},{rep2_replays}))");
    require_wide_parity("verify", TOTAL_ROWS, [solo_vs_eager_bit, eager_vs_rep_bit, rep1_vs_rep2_bit])?;
    require_wide_parity("kda_commit_m128 follow-up", SEQS,
        [follow_solo_vs_eager_bit, follow_solo_vs_rep_bit, follow_rep1_vs_rep2_bit])
}

fn target_options<const RANKS: usize>(args: &GoldenArgs, devices: [i32; RANKS], hosted_layers: Option<Vec<usize>>,
    prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan, graphs: bool, verify: usize)
    -> Result<super::startup::Options<'_, RANKS>> {
    let decode_rows = args.resolved_decode_rows()?;
    ensure!(verify <= decode_rows, "Kimi golden --verify-rows {verify} exceeds resolved --decode-rows {decode_rows}");
    let slots = if args.wide_batch { 16 } else { 1 };
    Ok(super::startup::Options { token_select: crate::shared::token_io::SelectPlacement::Device, media: None, role: args.role(), expert_usage: false, expert_usage_reader: Default::default(),
        cache_format: args.bms_prefill.unwrap_or(args.kv_cache), devices,
        attention: cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?,
        native_lib: args.native_lib.as_deref().context("--native-lib required")?,
        manifest: &args.manifest,
        peers: args.peers.clone(), rtx_expert_layers: args.rtx_expert_layers,
        rows: usize::try_from(prefill.span_rows)?, waves: usize::try_from(prefill.waves)?,
        prefill_rows: Some(usize::try_from(prefill.unit_rows)?),
        context: cuteafd_loader_placement::placement::planner::Context::pinned(cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT as u64), slots, marks: 1, max_context: cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT,
        pool_tokens: Some(1_048_576), graphs, decode_graphs: graphs, decode_graph_buckets: args.decode_graph_buckets, draft: None, ffn_mode: args.ffn_mode(),
        hosted_layers, verify_rows: verify, decode_rows, prefix: None,
        #[cfg(test)] prove_serve_admission: false,
    })
}

fn load_target<'a, const RANKS: usize>(args: &GoldenArgs, library: &'a Arc<cuteafd_ffi::NativeLibrary>,
    opened: &'a super::kv_programs::Opened<'a>, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    full: &KimiK3Config, cfg: &KimiK3Config, devices: [i32; RANKS],
    prefill: cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan, graphs: bool, verify: usize)
    -> Result<super::startup::Loaded<'a>> {
    let options = target_options(args, devices, args.hosted(cfg)?, prefill, graphs, verify)?;
    if args.bms_prefill.is_some() {
        // The table supplies stock projections. Only the verified candidate
        // below can touch MLA pages, whose layout travels in options.
        super::startup::load_bms_prefill(library, &opened.programs, checkpoint, full, cfg, options)
    } else {
        super::startup::load_opened(library, opened, checkpoint, full, cfg, options)
    }
}

fn native(args: &GoldenArgs, checkpoint: &cuteafd_loader_placement::plan::Checkpoint,
    full: &KimiK3Config, cfg: &KimiK3Config, reference: Reference,
    scoring: Option<&Scoring>) -> Result<()> {
    cuteafd_core::set_expert_geometry(ExpertGeometry::KIMI_K3)
        .map_err(|_| anyhow::anyhow!("Kimi golden needs an isolated process"))?;
    if !args.skip_routed_experts {
        super::startup::preflight(checkpoint, &args.manifest, args.native_lib.as_deref().context("--native-lib required")?)?;
    }
    // SAFETY: sealed runner supplies the DSO; all borrowing owners drop before it.
    let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(args.native_lib.as_ref().context("--native-lib required")?)? });
    let opened = super::kv_programs::open(&library, &args.manifest, super::kv_programs::formats(args.kv_cache, None)?)?;
    let prefill = args.prefill()?;
    cuteafd_bench::context::ResolvedSettings::prefill(prefill).publish();
    let rows = usize::try_from(prefill.span_rows)?;
    let verify = args.verify_rows.map(usize::from);
    let graphs = args.startup_graphs()?;
    ensure!(args.device >= 0 && args.split_device.is_none_or(|peer| peer >= 0 && peer != args.device),
        "Kimi golden devices must name distinct physical owners");
    let super::startup::Loaded { engine, admission_free, admitted_bytes, ownership, .. } = match args.split_device {
        Some(peer) => load_target(args, &library, &opened, checkpoint, full, cfg,
            [args.device, peer], prefill, graphs, verify.unwrap_or(if args.wide_batch { 8 } else { 0 }))?,
        None => load_target(args, &library, &opened, checkpoint, full, cfg,
            [args.device], prefill, graphs, verify.unwrap_or(if args.wide_batch { 8 } else { 0 }))?,
    };
    let devices = std::iter::once(args.device).chain(args.split_device).collect::<Vec<_>>();
    // Diagnostic A/B: the four standalone launches; refused once graphs are captured.
    if args.grouped_kda == "off" { engine.set_grouped_kda(false)?; }
    use cuteafd_engine::prefix::PrefixFamily;
    let layout = engine.prefix_family()?.layout();
    let loaded = RuntimeInventory::measure(&library, &devices, InventoryPhase::PostLoad, |_| Ok(()))?;
    loaded.record(if scoring.is_some() { "kimi_k3-full-loaded" } else { "kimi_k3-prefix-loaded" }, &admission_free);
    for (rank, sample) in loaded.gpus.iter().enumerate() {
        tracing::info!(rank, device = sample.device, admitted_bytes = admitted_bytes[rank],
            measured_growth_bytes = admission_free[rank].saturating_sub(sample.free_bytes),
            "Kimi diagnostic loaded usage against admission");
    }
    let mut pool = super::prefix::diagnostic_pool(layout);
    let actual = if let Some(scoring) = scoring {
        let windows = &scoring.panel.windows;
        if args.wide_batch {
            score_wide_batch(args, &engine, &mut pool, windows, full, cfg, &ownership)?;
        } else if let Some(verify) = verify {
            score_verify(args, &engine, &mut pool, windows, rows, verify, graphs, full, cfg, &ownership)?;
        } else if args.decode {
            score_decode(args, &engine, &mut pool, windows, rows, graphs, full, cfg, &ownership)?;
        } else {
            score_windows(args, &engine, &mut pool, scoring, rows, full, cfg, &ownership)?;
        }
        None
    } else {
        let allocated = pool.alloc(rows.div_ceil(cuteafd_ffi::MLA_PAGE_ROWS))?;
        Some(engine.prefix_residual(&reference.tokens, &allocated, &pool)?)
    };
    let steady = RuntimeInventory::measure(&library, &devices, InventoryPhase::PostLoad, |_| Ok(()))?;
    steady.record(if scoring.is_some() { "kimi_k3-full-steady" } else { "kimi_k3-prefix-steady" }, &admission_free);
    for (rank, sample) in steady.gpus.iter().enumerate() {
        tracing::info!(rank, device = sample.device, admitted_bytes = admitted_bytes[rank],
            measured_growth_bytes = admission_free[rank].saturating_sub(sample.free_bytes),
            "Kimi diagnostic steady usage against admission");
    }
    let Some(actual) = actual else { return Ok(()); };
    let (cosine, relative_l2) = compare(&actual, &reference.hidden)?;
    println!("Kimi diagnostic only: layer={} rows={} cosine={cosine:.12} relative_l2={relative_l2:.12}; no NLL/KL or qualification",
        args.last_layer.unwrap(), rows);
    Ok(())
}

#[cfg(test)]
use super::startup::{code_demand, exchange_demands};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "manual archive check, install retired Kimi-K3-EXL3-K2-Core-K6@1a28050d29; needs two RTX, six Spark workers and the immutable quick panel"]
    fn k3_integer_wide_solo_vs_eager() -> Result<()> {
        use clap::Parser;
        use std::env::var;
        let out = format!("{}/integer-wide", var("CUTEAFD_GOLDEN_OUT")?);
        let crate::cli::Commands::KimiGolden(mut args) = crate::cli::Cli::try_parse_from([
            "cuteafd", "kimi-golden", "--snapshot", &var("CUTEAFD_GOLDEN_SNAPSHOT")?,
            "--native-lib", &var("CUTEAFD_NATIVE_LIB")?, "--manifest", &var("CUTEAFD_PROGRAM_MANIFEST")?,
            "--peers", &var("CUTEAFD_GOLDEN_PEERS")?, "--split-device", "1",
            "--attention-placement", "context", "--mla-kv-cache", &var("KIMI_WIDE_KV")?,
            "--decode-rows", "128", "--wide-batch", "--graphs", "on", "--decode-graph-buckets", "off",
            "--nll", "--golden", &var("CUTEAFD_GOLDEN_FIXTURES")?, "--save-logits", &out,
        ])?.command else { unreachable!() };
        args.integer_wide_oracle = true;
        run(args)
    }

    #[test]
    fn wide_batch_requires_complete_finite_logits_and_exact_rows_on_every_path() {
        check_wide_logits(&[1., -0.], 1, 2).unwrap();
        assert!(check_wide_logits(&[1.], 1, 2).is_err());
        assert!(check_wide_logits(&[], 1, 0).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check_wide_logits(&[1., bad], 1, 2).is_err());
        }
        for rows in [128, 16] {
            require_wide_parity("test", rows, [rows; 3]).unwrap();
            for path in 0..3 {
                let mut counts = [rows; 3];
                counts[path] -= 1;
                assert!(require_wide_parity("test", rows, counts).is_err());
            }
        }
    }

    #[test]
    fn golden_engine_thread_drives_its_transport_runtime_outside_async_command() -> Result<()> {
        for runtime in [
            tokio::runtime::Builder::new_current_thread().enable_all().build()?,
            tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build()?,
        ] {
            runtime.block_on(async {
                let command_thread = std::thread::current().id();
                on_engine_thread(move || {
                    assert_ne!(std::thread::current().id(), command_thread);
                    let transport = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
                    transport.block_on(async {
                        tokio::task::yield_now().await;
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    });
                    Ok(())
                }).await?;
                let error = on_engine_thread(|| anyhow::bail!("engine completion failed"))
                    .await.unwrap_err();
                assert_eq!(error.to_string(), "engine completion failed");
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(())
    }

    fn fixture(root: &Path) -> Result<Value> {
        std::fs::create_dir_all(root.join("layer003"))?;
        let bytes = vec![0u8; 2 * HIDDEN * 4];
        std::fs::write(root.join("layer003/w.bin"), &bytes)?;
        let mut pins = json!({"revision":REVISION});
        for (key, value) in SOURCE { pins[key] = json!(value); }
        for key in ["fla_source_sha256", "transformers_source_sha256", "compressed_tensors_source_sha256",
            "reference_adapter_sha256", "reference_runner_sha256"] { pins[key] = json!("a".repeat(64)); }
        let panel = json!({"family":"kimi_k3", "set_sha256":"b".repeat(64), "windows":[{"id":"w","tokens":[1,2]}]});
        let state = json!({"schema":"cuteafd.kimi.layer-state/1", "layer":3, "diagnostic_prefix":3,
            "binding":{"source_pin":pins,"state_dtype":"float32","set_sha256":panel["set_sha256"],
                "arithmetic":{"dtype":"float32","matmul_precision":"highest","torch_matmul_tf32":false,
                    "cudnn_tf32":false,"triton_dot_precision":"ieee","kda_solve_tril_precision":"ieee"},
                "snapshot_identity":{"snapshot_revision":REVISION,"config_sha256":"c".repeat(64),
                    "tokenizer_sha256":"d".repeat(64)},"windows":{"w":digest(b"[1,2]")}},
            "windows":{"w":{"hidden":{"path":"layer003/w.bin","bytes":bytes.len(),"sha256":digest(&bytes)},"blocks":[]}}});
        std::fs::write(root.join("latest.json"), serde_json::to_vec(&state)?)?;
        Ok(panel)
    }

    #[test]
    fn flagged_reference_validates_native_source_tokens_extent_and_hash() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let panel = fixture(tmp.path())?;
        let loaded = reference(tmp.path(), &panel, "w", 3)?;
        assert_eq!(loaded.tokens, [1, 2]);
        assert_eq!(loaded.hidden.len(), 2 * HIDDEN);
        assert!(reference(tmp.path(), &panel, "w", 2).is_err());
        assert!(reference(tmp.path(), &panel, "../w", 3).is_err());
        let mut changed = panel.clone(); changed["windows"][0]["tokens"][0] = json!(3);
        assert!(reference(tmp.path(), &changed, "w", 3).is_err());
        let original = std::fs::read(tmp.path().join("latest.json"))?;
        for pointer in ["/diagnostic_prefix", "/binding/state_dtype", "/binding/set_sha256",
            "/binding/source_pin/revision", "/binding/source_pin/modeling_kimi_linear_sha256",
            "/binding/source_pin/reference_runner_sha256", "/binding/windows/w",
            "/binding/arithmetic/torch_matmul_tf32", "/binding/arithmetic/triton_dot_precision",
            "/binding/snapshot_identity/snapshot_revision", "/binding/snapshot_identity/config_sha256",
            "/windows/w/hidden/bytes", "/windows/w/hidden/path", "/windows/w/hidden/sha256"] {
            let mut state: Value = serde_json::from_slice(&original)?;
            *state.pointer_mut(pointer).unwrap() = Value::Null;
            std::fs::write(tmp.path().join("latest.json"), serde_json::to_vec(&state)?)?;
            assert!(reference(tmp.path(), &panel, "w", 3).is_err(), "{pointer}");
        }
        std::fs::write(tmp.path().join("latest.json"), original)?;
        let mut bytes = std::fs::read(tmp.path().join("layer003/w.bin"))?; bytes[0] = 1;
        std::fs::write(tmp.path().join("layer003/w.bin"), bytes)?;
        assert!(reference(tmp.path(), &panel, "w", 3).is_err());
        Ok(())
    }

    #[test]
    fn diagnostic_cli_requires_reference_and_layer_and_refuses_scores() -> Result<()> {
        use clap::Parser;
        let args = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--windows", "/panel",
            "--reference-state", "/state", "--window", "w", "--last-layer", "3"];
        let parsed = crate::cli::Cli::try_parse_from(args)?;
        let crate::cli::Commands::KimiGolden(parsed) = parsed.command else { panic!("Kimi command"); };
        assert_eq!(parsed.last_layer, Some(3));
        assert_eq!(parsed.kv_cache, cuteafd_core::MlaKvLayout::Fp8);
        assert_eq!(parsed.split_device, None);
        use cuteafd_loader_placement::placement::OnboardSetting;
        assert_eq!(parsed.rtx_expert_layers, OnboardSetting::Auto);
        for (value, expected) in [("auto", OnboardSetting::Auto), ("all", OnboardSetting::All),
            ("0", OnboardSetting::Layers(0)), ("5", OnboardSetting::Layers(5))] {
            let crate::cli::Commands::KimiGolden(selected) = crate::cli::Cli::try_parse_from(
                args.into_iter().chain(["--rtx-expert-layers", value]))?.command else { panic!("Kimi command"); };
            assert_eq!(selected.rtx_expert_layers, expected);
            assert_eq!(selected.provenance()["rtx_expert_layers"], value);
        }
        let crate::cli::Commands::KimiGolden(pair) = crate::cli::Cli::try_parse_from(
            args.into_iter().chain(["--device", "0", "--split-device", "1"]))?.command else { panic!("Kimi command"); };
        assert_eq!((pair.device, pair.split_device), (0, Some(1)));
        let crate::cli::Commands::KimiGolden(bf16) = crate::cli::Cli::try_parse_from(
            args.into_iter().chain(["--mla-kv-cache", "bf16"]))?.command else { panic!("Kimi command"); };
        assert_eq!(bf16.kv_cache, cuteafd_core::MlaKvLayout::Bf16);
        assert_eq!(parsed.reference_state.as_deref(), Some(Path::new("/state")));
        for flag in ["--last-layer", "--reference-state"] {
            let at = args.iter().position(|arg| *arg == flag).unwrap();
            assert!(crate::cli::Cli::try_parse_from(args.iter().enumerate()
                .filter_map(|(index, arg)| (!(at..at + 2).contains(&index)).then_some(*arg))).is_err());
        }
        assert!(crate::cli::Cli::try_parse_from(args.into_iter().chain(["--nll"])).is_err());
        Ok(())
    }

    #[test]
    fn post_ffn_capture_is_inert_without_an_armed_selected_layer() -> Result<()> {
        let calls = std::cell::Cell::new(0);
        Capture::after_ffn(None, 0, |_| { calls.set(calls.get() + 1); Ok(()) })?;
        let capture = Capture { root: PathBuf::new(), layers: vec![3], rows: 1..2,
            call: std::cell::Cell::new(None), provenance: Value::Null };
        Capture::after_ffn(Some(&capture), 3, |_| { calls.set(calls.get() + 1); Ok(()) })?;
        capture.call.set(Some(0));
        Capture::after_ffn(Some(&capture), 2, |_| { calls.set(calls.get() + 1); Ok(()) })?;
        assert_eq!(calls.get(), 0);
        Capture::after_ffn(Some(&capture), 3, |_| { calls.set(calls.get() + 1); Ok(()) })?;
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    #[test]
    fn capture_is_bounded_prefill_only_and_checks_actual_router_ids() -> Result<()> {
        use clap::Parser;
        let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output"];
        let capture = ["--window", "a00", "--capture-layers", "0,3,14,92", "--capture-rows", "1440:1500"];
        let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(
            base.into_iter().chain(capture))?.command else { panic!("Kimi command"); };
        assert_eq!(args.capture_layers, [0,3,14,92]);
        assert_eq!(args.capture_rows, Some(1440..1500));
        let mut window = cuteafd_bench::reference::Window { id: "a00".into(), block: "a".into(),
            bucket: "0-2K".into(), tokens: vec![0;1835], roles: vec![], score_from: 1323,
            top_k: 32, positions: vec![], media: vec![] };
        assert!(Capture::new(&args, &[window.clone()], 8256, 2752, Value::Null)?.is_some());
        assert!(Capture::new(&args, &[window.clone()], 1000, 1000, Value::Null)?.is_some());
        assert!(Capture::new(&args, &[window.clone()], 1460, 1460, Value::Null).is_err());
        assert!(Capture::new(&args, &[window.clone()], 8256, 1460, Value::Null).is_err());
        assert!(Capture::new(&args, &[window.clone(),window.clone()], 8256, 2752, Value::Null).is_err());
        window.tokens.truncate(1450);
        assert!(Capture::new(&args, &[window], 8256, 2752, Value::Null).is_err());
        for bad in [vec!["--capture-rows", "0:1"], vec!["--capture-layers", "3"],
            vec!["--capture-layers", "3", "--capture-rows", "0:65", "--window", "a00"],
            vec!["--capture-layers", "3", "--capture-rows", "1:1", "--window", "a00"],
            vec!["--capture-layers", "3", "--capture-rows", "0:1"],
            capture.into_iter().chain(["--verify-rows", "8"]).collect()] {
            assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(bad)).is_err());
        }
        let scores = vec![0.5f32;896];
        let mut bias = vec![0.0f32;896];
        let ids = (0..16).collect::<Vec<u32>>();
        let top = router_top17(&scores, &bias, &ids)?;
        assert_eq!(top["ids"], serde_json::json!((0..17).collect::<Vec<_>>()));
        assert_eq!(top["margin_16_17"], 0.0);
        bias[16] = 0.25;
        assert!(router_top17(&scores, &bias, &ids).is_err());
        let ids = std::iter::once(16).chain(0..15).collect::<Vec<_>>();
        assert!(router_top17(&scores, &bias, &ids).is_ok());
        bias[0] = f32::NAN;
        assert!(router_top17(&scores, &bias, &ids).is_err());
        Ok(())
    }

    fn skipped_fixture(root: &Path, k31: bool) -> Result<(KimiK3Config, Value)> {
        let mut config = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        if k31 {
            config["model_type"] = json!("kimi_k31");
            config["architectures"] = json!(["KimiK31ForConditionalGeneration"]);
            config["text_config"]["dsa_config"] = json!({
                "dsa_layers":config["text_config"]["linear_attn_config"]["full_attn_layers"],
                "index_num_heads":32,"index_head_dim":128,"index_topk":2048,
                "index_rope_dim":0,"index_k_norm_type":"layernorm","index_topk_freq":1,
                "index_skip_topk_offset":1});
        }
        let cfg = KimiK3Config::from_hf(&config)?;
        let config_bytes = serde_json::to_vec(&config)?;
        std::fs::write(root.join("checkpoint-config.json"), &config_bytes)?;
        let revision = if k31 { "6d0a0202956796543364d666ab19c6ad1a494ee1" } else { REVISION };
        let mut base = json!({"revision":REVISION});
        for (key, value) in SOURCE { base[key] = json!(value); }
        let mut pins = if k31 { json!({"revision":revision,"base_decoder":base}) } else { base };
        for (key, bytes) in [
            ("reference_runner_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/golden.py").as_slice()),
            ("reference_adapter_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/model.py").as_slice()),
            ("dsa_adapter_sha256", include_bytes!("../../../../../../python/reference/families/kimi_k3/k31.py").as_slice()),
            ("indexer_ops_sha256", include_bytes!("../../../../../../python/reference/families/mistral_large4/ops.py").as_slice()),
            ("shape_invariant_sha256", include_bytes!("../../../../../../python/reference/shape_invariant.py").as_slice()),
        ] { pins[key] = json!(digest(bytes)); }
        for key in ["fla_source_sha256", "transformers_source_sha256", "compressed_tensors_source_sha256"] {
            pins[key] = json!("a".repeat(64));
        }
        let identity = json!({"snapshot_revision":revision,"config_sha256":digest(&config_bytes),
            "tokenizer_sha256":"b".repeat(64)});
        let reference = json!({"name":"skipped diagnostic","models":["fixture"],"vocab":cfg.vocab_size,
            "expect":{"kl_max":0.03,"top1_min":0.95},"schema":"cuteafd.fidelity.reference/2",
            "checkpoint":"fixture","set_sha256":"c".repeat(64),"quick_windows":["w"],
            "windows":[{"id":"w","block":"a","bucket":"0-2K","tokens":[1,2],
                "roles":["ctx","gen"],"score_from":1,"top_k":1,"positions":[{
                    "pos":1,"next":2,"next_lp":-1.0,"top":[{"id":2,"lp":-1.0}],"tail_lp":-0.5}]}]});
        let bytes = serde_json::to_vec(&reference)?;
        std::fs::write(root.join("reference.json"), &bytes)?;
        let manifest = json!({"schema":"cuteafd.kimi.skipped-routed/1","diagnostic_only":true,"tier":"quick",
            "treatment":"router+shared-experts; routed contribution zero","checkpoint_config":config,
            "checkpoint_config_sha256":digest(&config_bytes),"vocab":cfg.vocab_size,"revision":revision,
            "source_pin":pins,"snapshot_identity":identity,"set_sha256":"c".repeat(64),
            "checkpoint":"fixture","reference_sha256":digest(&bytes),"prefix_qualification":{
                "schema":"cuteafd.fidelity.prefix/1","passed":true,"finite":true,"different_rows":[],
                "argmax_disagreements":0,"rows":512,"score_from":64,"lengths":[576,640],"fixed_rows":128,
                "family":if k31 { "kimi_k31" } else { "kimi_k3" },"set_sha256":"c".repeat(64),
                "snapshot_identity":identity}});
        Ok((cfg, manifest))
    }

    #[test]
    fn skipped_reference_binds_treatment_config_sources_proof_and_logits() -> Result<()> {
        for k31 in [false, true] {
            let tmp = tempfile::tempdir()?;
            let (cfg, manifest) = skipped_fixture(tmp.path(), k31)?;
            assert_eq!(skipped_reference(tmp.path(), &manifest, &cfg)?.windows.len(), 1);
            let mut paths = vec!["/schema", "/diagnostic_only", "/tier", "/treatment", "/vocab", "/revision",
                "/checkpoint_config/text_config/hidden_size", "/checkpoint_config_sha256",
                "/source_pin/reference_runner_sha256", "/source_pin/reference_adapter_sha256",
                "/source_pin/fla_source_sha256", "/snapshot_identity/config_sha256",
                "/snapshot_identity/tokenizer_sha256", "/prefix_qualification/fixed_rows",
                "/prefix_qualification/lengths", "/prefix_qualification/score_from",
                "/prefix_qualification/family", "/prefix_qualification/passed",
                "/prefix_qualification/snapshot_identity", "/set_sha256", "/reference_sha256"];
            if k31 { paths.extend(["/source_pin/dsa_adapter_sha256", "/source_pin/indexer_ops_sha256",
                "/source_pin/shape_invariant_sha256", "/source_pin/base_decoder/modeling_kimi_linear_sha256"]); }
            else { paths.push("/source_pin/modeling_kimi_linear_sha256"); }
            for path in paths {
                let mut changed = manifest.clone();
                *changed.pointer_mut(path).with_context(|| format!("fixture path missing: {path}"))? = Value::Null;
                assert!(skipped_reference(tmp.path(), &changed, &cfg).is_err(), "k31={k31} {path}");
            }
            std::fs::write(tmp.path().join("checkpoint-config.json"), b"{}")?;
            assert!(skipped_reference(tmp.path(), &manifest, &cfg).is_err());
            let (cfg, manifest) = skipped_fixture(tmp.path(), k31)?;
            std::fs::write(tmp.path().join("reference.json"), b"{}")?;
            assert!(skipped_reference(tmp.path(), &manifest, &cfg).is_err());
        }
        Ok(())
    }

    #[test]
    fn arithmetic_reference_requires_capture_and_rejects_nll_qualification() -> Result<()> {
        use clap::Parser;
        let tmp = tempfile::tempdir()?;
        let (cfg, mut manifest) = skipped_fixture(tmp.path(), true)?;
        manifest["schema"] = json!("cuteafd.kimi.arithmetic-diagnostic/1");
        manifest["qualification_reference"] = json!(false);
        manifest["diagnostic"] = json!({"arithmetic":"f32","window":"w"});
        let platform = json!({"image_sha256":"d".repeat(64)});
        let bytes = serde_json::to_vec(&platform)?;
        std::fs::write(tmp.path().join("platform.json"), &bytes)?;
        manifest["platform_sha256"] = json!(digest(&bytes));
        manifest["platform"] = platform;
        manifest["binding"] = json!({"source_pin":manifest["source_pin"],
            "snapshot_identity":manifest["snapshot_identity"],"set_sha256":manifest["set_sha256"],
            "skip_routed_experts":true,"state_dtype":"float32","image_sha256":format!("sha256:{}","d".repeat(64)),
            "windows":{"w":digest(&serde_json::to_vec(&vec![1u32,2])?)}});
        let folder = tmp.path().join("windows/w");
        std::fs::create_dir_all(&folder)?;
        let logits = vec![0u8; cfg.vocab_size * 4];
        std::fs::write(folder.join("logits.bin"), &logits)?;
        manifest["logits_sha256"] = json!({"w":digest(&logits)});
        let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output", "--skip-routed-experts"];
        let crate::cli::Commands::KimiGolden(mut args) = crate::cli::Cli::try_parse_from(base)?.command
            else { panic!("Kimi golden"); };
        assert!(arithmetic_reference(tmp.path(), &manifest, &cfg, &args).is_err());
        args.window = Some("w".into());
        assert!(arithmetic_reference(tmp.path(), &manifest, &cfg, &args).is_err());
        args.capture_layers = vec![0];
        args.capture_rows = Some(0..1);
        assert_eq!(arithmetic_reference(tmp.path(), &manifest, &cfg, &args)?.windows.len(), 1);
        std::fs::write(tmp.path().join("manifest.json"), serde_json::to_vec(&manifest)?)?;
        args.golden = Some(tmp.path().to_path_buf());
        assert_eq!(full_reference(&args, &cfg)?.windows[0].id, "w");
        let selected = std::mem::take(&mut args.capture_layers);
        assert!(full_reference(&args, &cfg).is_err());
        args.capture_layers = selected;
        for path in ["/qualification_reference", "/diagnostic/arithmetic", "/binding/source_pin",
            "/platform_sha256", "/source_pin/reference_runner_sha256", "/logits_sha256/w"] {
            let mut changed = manifest.clone();
            *changed.pointer_mut(path).context("arithmetic fixture path")? = Value::Null;
            assert!(arithmetic_reference(tmp.path(), &changed, &cfg, &args).is_err(), "{path}");
        }
        Ok(())
    }

    #[test]
    fn skipped_routed_flag_is_golden_only_and_conflicts_with_peers() -> Result<()> {
        use clap::Parser;
        let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output", "--skip-routed-experts"];
        let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(base)?.command
            else { panic!("Kimi golden"); };
        assert!(args.role().skip_routed_experts());
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        assert!(args.hosted(&cfg)?.is_none());
        assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(["--peers", "127.0.0.1:1234"])).is_err());
        let serve = ["cuteafd", "serve-kimi", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--peers", "127.0.0.1:1234"];
        assert!(crate::cli::Cli::try_parse_from(serve).is_ok());
        assert!(crate::cli::Cli::try_parse_from(serve.into_iter().chain(["--skip-routed-experts"])).is_err());
        assert_eq!(args.provenance()["diagnostic_only"], true);
        Ok(())
    }

    #[test]
    fn golden_prefill_defaults_and_overrides_match_serving() -> Result<()> {
        use clap::Parser;
        for ranks in [0, 6] {
            let peers = (0..ranks).map(|rank| format!("127.0.0.1:{}", rank + 1))
                .collect::<Vec<_>>().join(",");
            for extra in [vec![], vec!["--prefill-waves", "2"],
                vec!["--prefill-rows", "2048", "--prefill-waves", "1"]] {
                let mut common = extra.clone();
                if ranks > 0 { common.extend(["--peers", peers.as_str()]); }
                let crate::cli::Commands::KimiGolden(golden) = crate::cli::Cli::try_parse_from(
                    ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
                        "--golden", "/reference", "--save-logits", "/output"].into_iter()
                        .chain(common.iter().copied()))?.command else { panic!("Kimi golden"); };
                let crate::cli::Commands::ServeKimi(serve) = crate::cli::Cli::try_parse_from(
                    ["cuteafd", "serve-kimi", "--snapshot", "/checkpoint", "--native-lib", "/native.so"].into_iter()
                        .chain(common.iter().copied()))?.command else { panic!("Kimi serve"); };
                assert_eq!(golden.prefill()?, serve.prefill()?);
                if extra.is_empty() {
                    assert_eq!(golden.prefill_waves, None);
                    let shape = golden.prefill()?;
                    assert_eq!((shape.unit_rows, shape.waves, shape.span_rows),
                        if ranks == 0 { (4096, 1, 4096) } else { (2752, 3, 8256) });
                }
            }
        }
        for value in ["0", "5"] {
            assert!(crate::cli::Cli::try_parse_from(["cuteafd", "kimi-golden", "--snapshot",
                "/checkpoint", "--nll", "--golden", "/reference", "--save-logits", "/output",
                "--prefill-waves", value]).is_err());
        }
        Ok(())
    }

    #[test]
    fn golden_provenance_binds_selected_mode_bundle_and_fp8_recipe() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView};
        let dir = tempfile::tempdir()?;
        let config = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        let tensors = cuteafd_loader_placement::plan::testing::kimi_k3_tensors(false);
        let expected = tensors.iter().map(|(name, _, shape)| (name.clone(), shape.clone())).collect();
        let shapes = tensors.iter().filter(|(name, ..)| name.strip_suffix(".weight")
            .is_some_and(|stem| cuteafd_loader_kimi_k3::families::kimi_k3::core::split(stem).is_some()))
            .map(|(name, _, shape)| (name.clone(), shape.clone())).collect();
        cuteafd_loader_placement::plan::testing::write_mc_snapshot(dir.path(), &config, &tensors, &shapes);
        let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from([
            "cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output"])?.command
            else { panic!("Kimi command"); };
        let mut fingerprints = std::collections::BTreeSet::new();
        for mode in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let provenance = args.selected_provenance(&view);
            assert_eq!(provenance["core_view"], serde_json::to_value(mode)?);
            assert_eq!(provenance["core_view_fingerprint"], view.fingerprint());
            assert_eq!(provenance["core_fp8_recipe"], "none");
            if mode == CoreView::Original {
                let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view(&view)?;
                let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
                let core = cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory::from_checkpoint(
                    &cfg, &checkpoint, &expected)?;
                assert!(core.native.is_empty(), "original view must schedule zero FP8 conversions");
            }
            fingerprints.insert(view.fingerprint().to_owned());
        }
        assert_eq!(fingerprints.len(), 3);
        let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
        let provenance = args.selected_provenance(&view);
        assert_eq!(provenance["core_view"], "fp8-compact");
        assert_eq!(provenance["core_view_fingerprint"], view.fingerprint());
        assert_eq!(provenance["core_fp8_recipe"], cuteafd_loader_placement::plan::checkpoint::view::FP8_RECIPE);
        assert!(fingerprints.insert(view.fingerprint().to_owned()));
        let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view(&view)?;
        let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory::from_checkpoint(&cfg, &checkpoint, &expected)?;
        assert!(core.projections.is_empty());
        assert_eq!(core.native.len(), shapes.len());
        assert!(core.native.keys().all(|stem| shapes.contains_key(&format!("{stem}.weight"))));
        assert_eq!(core.fp8_head()?.expect("selected vocabulary head").shape, [cfg.vocab_size, cfg.hidden]);
        Ok(())
    }

    #[test]
    fn full_cli_requires_published_reference_and_new_logits_output() -> Result<()> {
        use clap::Parser;
        let args = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output"];
        let parsed = crate::cli::Cli::try_parse_from(args)?;
        let crate::cli::Commands::KimiGolden(parsed) = parsed.command else { panic!("Kimi command"); };
        assert!(parsed.nll && parsed.last_layer.is_none() && parsed.reference_state.is_none());
        assert_eq!(parsed.provenance()["diagnostic_only"], false);
        for flag in ["--golden", "--save-logits"] {
            let at = args.iter().position(|arg| *arg == flag).unwrap();
            assert!(crate::cli::Cli::try_parse_from(args.iter().enumerate()
                .filter_map(|(index, arg)| (!(at..at + 2).contains(&index)).then_some(*arg))).is_err());
        }
        for tail in [["--reference-state", "/state"], ["--last-layer", "3"], ["--windows", "/panel"]] {
            assert!(crate::cli::Cli::try_parse_from(args.into_iter().chain(tail)).is_err());
        }
        assert!(crate::cli::Cli::try_parse_from(args.into_iter().chain(["--window", "legacy"])).is_ok());
        let crate::cli::Commands::KimiGolden(verify) = crate::cli::Cli::try_parse_from(args.into_iter()
            .chain(["--verify-rows", "8", "--graphs", "off", "--verify-limit", "64"]))?.command else { panic!("Kimi command"); };
        assert_eq!((verify.verify_rows, verify.graphs.as_str(), verify.verify_limit), (Some(8), "off", Some(64)));
        assert_eq!(verify.provenance()["graphs"], "off");
        assert_eq!(parsed.provenance()["graphs"], serde_json::Value::Null);
        for bad in [&["--verify-rows", "1"][..], &["--verify-rows", "129"], &["--graphs", "off"], &["--verify-limit", "4"],
            &["--grouped-kda", "maybe"]] {
            assert!(crate::cli::Cli::try_parse_from(args.into_iter().chain(bad.iter().copied())).is_err(), "{bad:?}");
        }
        let crate::cli::Commands::KimiGolden(wide) = crate::cli::Cli::try_parse_from(args.into_iter()
            .chain(["--decode-rows", "128", "--wide-batch"]))?.command else { panic!("Kimi command"); };
        assert!(wide.wide_batch && wide.resolved_decode_rows()? == 128 && wide.startup_graphs()?);
        Ok(())
    }

    #[test]
    fn bms_requires_full_routed_context_prefill() -> Result<()> {
        use clap::Parser;
        let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output", "--split-device", "1",
            "--peers", "127.0.0.1:9000", "--bms-prefill"];
        for invalid in ["i4m:fp8", "i4mr", "fp8", "i8:i4m"] {
            assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain([invalid])).is_err(), "{invalid}");
        }
        for required in ["--split-device", "--peers"] {
            let at = base.iter().position(|arg| *arg == required).unwrap();
            let mut missing = base.to_vec();
            drop(missing.drain(at..at + 2));
            assert!(crate::cli::Cli::try_parse_from(missing.into_iter().chain(["i4m"])).is_err(), "{required}");
        }
        for format in ["i4m", "i4m:i8"] {
            let crate::cli::Commands::KimiGolden(defaults) = crate::cli::Cli::try_parse_from(
                base.into_iter().chain([format]))?.command else { panic!("Kimi command"); };
            assert_eq!(defaults.resolved_attention(), cuteafd_loader_placement::placement::AttentionPlacement::Context);
            assert_eq!(defaults.resolved_decode_rows()?, 64);
            assert!(!defaults.startup_graphs()?);
            let argv = base.into_iter().chain([format, "--attention-placement", "context", "--decode-rows", "64"]);
            let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(argv.clone())?.command
                else { panic!("Kimi command"); };
            assert!(!args.startup_graphs()?);
            assert_eq!(args.provenance()["kv_cache"], format);
            assert_eq!(args.provenance()["graphs"], "off");
            for extra in [&["--window", "a20"][..], &["--decode"], &["--verify-rows", "8"],
                &["--wide-batch"], &["--last-layer", "7"], &["--graphs", "off"],
                &["--mla-kv-cache", "fp8"], &["--skip-routed-experts"]] {
                assert!(crate::cli::Cli::try_parse_from(argv.clone().chain(extra.iter().copied())).is_err(), "{extra:?}");
            }
            for (placement, rows) in [("heads", "64"), ("layers", "64"), ("context", "128")] {
                let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(base.into_iter()
                    .chain([format, "--attention-placement", placement, "--decode-rows", rows]))?.command
                    else { panic!("Kimi command"); };
                assert!(args.startup_graphs().is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn bms_precision_uses_the_selected_exlr8_manifest_before_native_startup() -> Result<()> {
        use clap::Parser;
        let checkpoint = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(checkpoint.path())?;
        let crate::cli::Commands::KimiGolden(mut args) = crate::cli::Cli::try_parse_from([
            "cuteafd", "kimi-golden", "--snapshot", checkpoint.path().to_str().unwrap(), "--nll",
            "--golden", "/reference", "--save-logits", "/output", "--split-device", "1",
            "--peers", "127.0.0.1:9000", "--bms-prefill", "i4m:i8", "--core-view", "original",
            "--exlr8-manifest", "k1p5", "--check-headers",
        ])?.command else { panic!("Kimi command"); };
        let view = args.attention.select_with_manifest(&args.snapshot, args.exlr8_manifest.as_deref())?;
        let root = "moonshotai/Kimi-K3.1-Pro";
        let target = args.bms_target(&view, root)?.expect("BMS target");
        assert_eq!(target.precision.expert_bpw, 1.5);
        assert!(target.precision.source.contains("exlr8-manifest-k1p5.json"));
        assert_eq!(args.selected_provenance(&view)["exlr8_manifest"], "k1p5");
        for invalid in [None, Some("missing".to_owned())] {
            args.exlr8_manifest = invalid;
            assert!(args.bms_target(&view, root).is_err());
        }
        Ok(())
    }

    #[test]
    fn bms_report_gates_only_generated_rows_and_retains_failures() -> Result<()> {
        use cuteafd_bench::{fidelity::test_support, reference::Fidelity};
        let mut run = test_support::run(1, 2);
        let mut records = run.score.records;
        records[0].role = "ctx".into();
        records[0].kl = 1.0;
        for fail in [false, true] {
            if fail { records[1].kl = records[0].kl; }
            run.score = Fidelity::from_records(records.clone());
            let output = tempfile::tempdir()?;
            let result = write_bms_report(output.path(), &run);
            let report: Value = serde_json::from_slice(&std::fs::read(output.path().join("fidelity.json"))?)?;
            assert_eq!(report["verdict"]["generated"]["positions"], 1);
            assert_eq!(report["verdict"]["generated"]["kl"], records[1].kl);
            assert_eq!(report["verdict"]["pass"], !fail);
            assert_eq!(result.is_err(), fail);
        }
        Ok(())
    }

    #[test]
    fn bms_startup_rejects_serving_partial_single_rank_graphs_and_wide_rows() -> Result<()> {
        use clap::Parser;
        use super::super::startup::{validate_bms_prefill, Role};
        let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from([
            "cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll", "--native-lib", "/native",
            "--golden", "/reference", "--save-logits", "/output", "--split-device", "1",
            "--peers", "127.0.0.1:9000", "--bms-prefill", "i4m",
        ])?.command else { panic!("Kimi command"); };
        let full = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let hosted = || Some((1..full.layers).collect());
        let mut opts = target_options(&args, [0, 1], hosted(), args.prefill()?, args.startup_graphs()?, 0)?;
        validate_bms_prefill(&full, &full, &opts)?;
        let single = target_options(&args, [0], hosted(), args.prefill()?, false, 0)?;
        assert!(validate_bms_prefill(&full, &full, &single).is_err());
        assert!(validate_bms_prefill(&full, &admission::prefix(&full, 8)?, &opts).is_err());
        opts.role = Role::Serve;
        assert!(validate_bms_prefill(&full, &full, &opts).is_err());
        opts.role = args.role();
        opts.graphs = true;
        assert!(validate_bms_prefill(&full, &full, &opts).is_err());
        opts.graphs = false;
        opts.decode_rows = 128;
        assert!(validate_bms_prefill(&full, &full, &opts).is_err());
        Ok(())
    }

    #[test]
    fn context_golden_requires_graphs_even_without_verify_scoring() -> Result<()> {
        use clap::Parser;
        let argv = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output"];
        for ranks in [1, 2] {
            for mode in ["auto", "heads", "layers", "context"] {
                let mut argv = argv.to_vec();
                if ranks == 2 { argv.extend(["--split-device", "1"]); }
                let context = mode == "context" || (mode == "auto" && ranks == 2);
                let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(argv.iter().copied()
                    .chain(["--attention-placement", mode]))?.command else { panic!("Kimi command"); };
                assert_eq!(args.startup_graphs()?, context);
                assert_eq!(args.provenance()["graphs"], if context { serde_json::json!("on") }
                    else { serde_json::Value::Null });
                assert_eq!(args.resolved_attention(), cuteafd_loader_kimi_k3::families::kimi_k3::resolve_attention(
                    cuteafd_loader_placement::placement::attention::parse(mode).unwrap(), ranks));
                for graphs in ["on", "off"] {
                    let crate::cli::Commands::KimiGolden(args) = crate::cli::Cli::try_parse_from(argv.iter().copied()
                        .chain(["--attention-placement", mode, "--verify-rows", "8", "--graphs", graphs]))?.command
                        else { panic!("Kimi command"); };
                    if context && graphs == "off" { assert!(args.startup_graphs().is_err()); }
                    else { assert_eq!(args.startup_graphs()?, graphs == "on"); }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn full_chunks_cover_causal_positions_without_truncation() -> Result<()> {
        let lengths = [(513, 1), (1835, 1323), (1823, 1311), (4669, 4157),
            (10827, 10315), (1024, 512), (1827, 1315), (1816, 1304)];
        let mut scored = 0;
        for (tokens, score_from) in lengths {
            let chunks = forward_chunks(tokens, 4096)?;
            let positions = chunks.iter().flat_map(|chunk| chunk.clone().map(|row| row + 1)).collect::<Vec<_>>();
            assert_eq!(positions, (1..tokens).collect::<Vec<_>>());
            assert!(chunks.iter().all(|chunk| !chunk.is_empty() && chunk.len() <= 4096));
            assert_eq!(chunks.len(), (tokens - 1).div_ceil(4096));
            let count = positions.iter().filter(|&&pos| pos >= score_from).count();
            assert_eq!(count, 512);
            scored += count;
        }
        assert_eq!(scored, 4096);
        assert_eq!(forward_chunks(10827, 8256)?, [0..8256, 8256..10826]);
        for (tokens, capacity) in [(1, 1), (16385, 4096), (513, 0), (513, 8257)] {
            assert!(forward_chunks(tokens, capacity).is_err());
        }
        Ok(())
    }

    #[test]
    fn cold_window_reuse_retains_one_slot_and_releases_completed_pages() {
        let device = include_str!("device.rs");
        let reset = device.split("pub fn reset_cold_state").nth(1).unwrap()
            .split("pub fn stage_attention").next().unwrap();
        assert!(reset.contains("self.kda.slot(layer, 0)?") && reset.contains("KimiAttention::Kda"));
        assert!(reset.contains("cuda_zero_bytes_async(buffer, buffer.bytes, self.stream().raw)"));
        let engine = include_str!("engine.rs");
        let reset = engine.split("pub fn reset_cold_state").nth(1).unwrap()
            .split("pub fn forward").next().unwrap();
        assert!(reset.contains("lanes.local.len() == 1"));
        assert!(reset.find("cuda_stream_synchronize").unwrap() < reset.find("local.reset_cold_state()?").unwrap());
        assert!(!reset.contains("shutdown") && !reset.contains("drain_compute"));
        let source = include_str!("golden.rs");
        let score = source.split("fn score_windows").nth(1).unwrap().split("fn native").next().unwrap();
        assert!(score.find("engine.forward").unwrap() < score.rfind("engine.reset_cold_state()?").unwrap());
        assert!(score.rfind("engine.reset_cold_state()?").unwrap() < score.find("pool.release(&pages)").unwrap());
        assert!(score.contains("slot: 0") && score.contains("fidelity_rows::score_compact"));
    }

    #[test]
    #[ignore = "requires immutable Kimi F32 reference readback; set CUTEAFD_KIMI_F32_REFERENCE"]
    fn mounted_full_reference_uses_shared_quick_subset() -> Result<()> {
        use clap::Parser;
        let root = std::env::var("CUTEAFD_KIMI_F32_REFERENCE")?;
        let parsed = crate::cli::Cli::try_parse_from(["cuteafd", "kimi-golden", "--snapshot", "/checkpoint",
            "--nll", "--golden", &root, "--save-logits", "/output"])?;
        let crate::cli::Commands::KimiGolden(mut args) = parsed.command else { panic!("Kimi command"); };
        let windows = full_reference(&args, &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?)?.windows;
        assert_eq!(windows.len(), 8);
        assert_eq!(windows.iter().map(|w| w.positions.len()).sum::<usize>(), 4096);
        for id in cuteafd_bench::fidelity_dataset::QUICK_WINDOWS {
            let window = windows.iter().find(|window| window.id == id).unwrap();
            let positions = forward_chunks(window.tokens.len(), 4096)?.into_iter()
                .flat_map(|chunk| chunk.map(|row| row + 1)).collect::<std::collections::BTreeSet<_>>();
            assert!(window.positions.iter().all(|p| positions.contains(&p.pos)));
        }
        args.window = Some("legacy".into());
        assert_eq!(full_reference(&args, &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?)?.windows.len(), 1);
        args.window = Some("a01".into());
        assert!(full_reference(&args, &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?).is_err());
        Ok(())
    }

    #[test]
    fn ffn_cli_and_env_opt_in_are_explicit_and_recorded() -> Result<()> {
        use clap::{CommandFactory, FromArgMatches};
        let args = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--windows", "/panel",
            "--reference-state", "/state", "--window", "w", "--last-layer", "3"];
        // Remove the inherited environment from the command, without mutating
        // process-global state shared with other CPU tests.
        for (value, tail, expected) in [(None, vec![], "direct"),
            (Some("true"), vec![], "compensated"),
            (Some("false"), vec![], "direct"),
            (Some("false"), vec!["--compensated-ffn"], "compensated")] {
            let command = crate::cli::Cli::command().mut_subcommand("kimi-golden", |command|
                command.mut_arg("compensated_ffn", |arg|
                    arg.env(None::<&str>).default_value(value.unwrap_or("false"))));
            let matches = command.try_get_matches_from(args.into_iter().chain(tail))?;
            let parsed = crate::cli::Cli::from_arg_matches(&matches)?;
            let crate::cli::Commands::KimiGolden(parsed) = parsed.command else { panic!("Kimi command"); };
            assert_eq!(parsed.ffn_mode().name(), expected);
            assert_eq!(parsed.provenance()["ffn_mode"], expected);
            let suffix = if expected == "compensated" { "_comp" } else { "" };
            assert_eq!(parsed.provenance()["gate_up_programs"], serde_json::json!([
                format!("kimik3_ffn_gate_up_i3072{suffix}"), format!("kimik3_ffn_gate_up_i16896{suffix}")]));
        }
        let command = crate::cli::Cli::command();
        let sub = command.get_subcommands().find(|command| command.get_name() == "kimi-golden").unwrap();
        let arg = sub.get_arguments().find(|arg| arg.get_id() == "compensated_ffn").unwrap();
        assert_eq!(arg.get_env().unwrap(), "CUTEAFD_KIMI_COMPENSATED_FFN");
        Ok(())
    }

    #[test]
    fn terminal_prefix_path_never_applies_output_mix_or_head() {
        let source = include_str!("device.rs");
        let terminal = source.split("pub fn terminal_residual").nth(1).unwrap()
            .split("pub fn draft_stream").next().unwrap();
        assert!(terminal.contains("8 * self.lane.rows() * 7168 * 2"));
        assert!(terminal.contains("self.programs.add.launch(prefix, delta, output"));
        assert!(!terminal.contains("MixSite::Output"));
        let source = include_str!("engine.rs");
        let terminal = source.split("pub fn prefix_residual").nth(1).unwrap()
            .split("pub fn forward").next().unwrap();
        assert!(terminal.contains("super::layers::Output::Residual"));
        assert!(!terminal.contains(".project("));
        assert!(!terminal.contains("MixSite::Output"));
    }

    #[test]
    fn selected_hosted_layers_allow_dense_only_but_reject_missing_ids() -> Result<()> {
        assert!(hosted_layers("")?.is_empty());
        assert_eq!(hosted_layers("1,2,3")?, [1, 2, 3]);
        for invalid in [",", "1,", ",1", "1,,2", "-1", "a"] {
            assert!(hosted_layers(invalid).is_err(), "{invalid}");
        }
        Ok(())
    }

    #[test]
    fn reference_identity_cannot_be_rebound_by_the_panel() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let panel = fixture(tmp.path())?;
        for (key, value) in [("snapshot_revision", "wrong"), ("config_sha256", "e"),
            ("tokenizer_sha256", "f"), ("checkpoint", "wrong"), ("precision", "bf16")] {
            let mut changed = panel.clone();
            changed["reference_snapshot"] = serde_json::json!({key:value});
            assert!(reference(tmp.path(), &changed, "w", 3).is_err(), "{key}");
        }
        let mut changed = panel.clone();
        changed["tokenizer_sha256"] = serde_json::json!("e".repeat(64));
        assert!(reference(tmp.path(), &changed, "w", 3).is_err());
        Ok(())
    }

    #[test]
    fn selected_code_allowance_excludes_private_head_and_peer_storage() -> Result<()> {
        use cuteafd_loader_placement::{placement::ArchContext, placement::ProgramSet, placement::inventory::loaded_code_allowance};
        let arch = ArchContext::for_device("sm_120", 96 << 30);
        let programs = ProgramSet::from_names(&["kimik3"], ["kimik3_kda_m64", "other_m64"]);
        for rank in 0..2 {
            let code = loaded_code_allowance("kimik3", "exl3", true, rank as u8, arch, Some(&programs));
            assert_eq!(code.basis, Basis::Estimated);
            assert_eq!(code.bytes, programs.module_bytes());
            let demand = code_demand(rank, code.bytes)?;
            assert_eq!(demand.basis, Basis::Estimated);
            assert_eq!(demand.bytes, code.bytes);
            assert_eq!(code.pending(arch.context_bytes + code.bytes, arch.context_bytes), 0);
        }
        assert!(code_demand(2, 0).is_err());
        Ok(())
    }

    #[test]
    fn peer_exchange_fixed_charges_exclude_solver_owned_hop_planes() -> Result<()> {
        for rows in [1, 64, 4096] {
            for diagnostics in [false, true] {
                let demands = exchange_demands(rows, diagnostics)?;
                let progress = if diagnostics {
                    (2 * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256)
                } else { 0 };
                for (rank, demand) in demands.iter().enumerate() {
                    assert_eq!(demand.gpu as usize, rank);
                    assert_eq!(demand.basis, Basis::Exact);
                    assert_eq!(demand.bytes as usize, (rows * HIDDEN * 2).max(256)
                        + 256 + 256 + progress);
                }
            }
        }
        assert!(exchange_demands(0, false).is_err());
        assert!(exchange_demands(4097, false).is_err());
        Ok(())
    }

    #[test]
    fn residual_metrics_are_finite_unscored_diagnostics() -> Result<()> {
        let (cos, l2) = compare(&[1.0, 2.0], &[1.0, 2.0])?;
        assert!((cos - 1.0).abs() < 1e-14 && l2 == 0.0);
        assert!(compare(&[f32::NAN], &[1.0]).is_err());
        assert!(compare(&[1.0], &[1.0, 2.0]).is_err());
        assert!(compare(&[0.0], &[0.0]).is_err());
        Ok(())
    }

    #[test]
    fn partial_prefix_nll_and_decode_cli_enforce_skipped_experts_and_provenance() -> Result<()> {
        use clap::Parser;
        let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output"];
        // Without --skip-routed-experts, --last-layer is still rejected for --nll.
        assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(["--last-layer", "59"])).is_err());

        let partial = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
            "--golden", "/reference", "--save-logits", "/output",
            "--skip-routed-experts", "--last-layer", "59"];
        let crate::cli::Commands::KimiGolden(prefill) = crate::cli::Cli::try_parse_from(partial)?.command
            else { panic!("Kimi golden"); };
        assert_eq!(prefill.last_layer, Some(59));
        assert!(prefill.skip_routed_experts && !prefill.decode && prefill.verify_rows.is_none());
        assert!(!prefill.startup_graphs()?);
        assert_eq!(prefill.provenance()["diagnostic_only"], true);
        assert_eq!(prefill.provenance()["partial_prefix"], true);
        assert_eq!(prefill.provenance()["nll_kl_comparable"], false);

        let ref_dir = tempfile::tempdir()?;
        std::fs::write(
            ref_dir.path().join("manifest.json"),
            r#"{"config":"kimi-k31-v1_20261105_own-text-effort-matched-mxfp4-f32","revision":"a09a542737757710542b2460b5e1334ef6f79853"}"#,
        )?;
        let mut with_ref = prefill;
        with_ref.golden = Some(ref_dir.path().to_path_buf());
        let receipt = with_ref.reference_receipt()?;
        assert_eq!(receipt["diagnostic_only"], true);
        assert_eq!(receipt["partial_prefix"], true);
        assert_eq!(receipt["nll_kl_comparable"], false);
        assert!(receipt["treatment"].as_str().unwrap_or_default().contains("non-comparable"));

        let crate::cli::Commands::KimiGolden(decode) = crate::cli::Cli::try_parse_from(
            partial.into_iter().chain(["--decode", "--graphs", "on"]))?.command
            else { panic!("Kimi golden"); };
        assert!(decode.decode && decode.startup_graphs()?);
        assert_eq!(decode.provenance()["decode"], true);
        assert_eq!(decode.provenance()["graphs"], "on");

        // --decode and --verify-rows are mutually exclusive; --capture-layers conflicts with --decode.
        assert!(crate::cli::Cli::try_parse_from(
            partial.into_iter().chain(["--decode", "--verify-rows", "5"])).is_err());
        assert!(crate::cli::Cli::try_parse_from(
            partial.into_iter().chain(["--decode", "--window", "a00", "--capture-layers", "3", "--capture-rows", "0:16"])).is_err());
        Ok(())
    }

    #[test]
    fn direct_kimi_golden_enforces_shared_integer_kv_refusals_and_preserves_float_kv() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::Checkpoint};

        let parse = |extra: &[&str]| -> Result<GoldenArgs> {
            let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
                "--golden", "/reference", "--save-logits", "/output"];
            let crate::cli::Commands::KimiGolden(args) =
                crate::cli::Cli::try_parse_from(base.into_iter().chain(extra.iter().copied()))?.command
                else { panic!("Kimi golden") };
            Ok(args)
        };

        let k3_bf16_dir = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(k3_bf16_dir.path(), false);
        let k3_bf16_view = CheckpointView::select(k3_bf16_dir.path(), CoreView::Original)?;
        let k3_bf16_cp = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &k3_bf16_view, false, false)?;
        let k3_cfg = KimiK3Config::from_hf(&k3_bf16_cp.config)?;

        let k3_k6_dir = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_core_snapshot(k3_k6_dir.path(), false);
        let k3_k6_view = CheckpointView::select(k3_k6_dir.path(), CoreView::Original)?;
        let k3_k6_cp = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_kimi_k3::FAMILIES, &k3_k6_view, false, false)?;

        let k31_dir = tempfile::tempdir()?;
        let mut k31_json = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        k31_json["model_type"] = serde_json::json!("kimi_k31");
        k31_json["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        let full_layers = k31_json["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        k31_json["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": full_layers, "index_num_heads": 64, "index_head_dim": 128, "index_topk": 2048,
            "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1, "index_skip_topk_offset": 1,
        });
        std::fs::write(k31_dir.path().join("config.json"), serde_json::to_vec(&k31_json)?)?;
        let k31_view = CheckpointView::select(k31_dir.path(), CoreView::Original)?;
        let k31_cp = Checkpoint { view: Some(k31_view), snapshot: k31_dir.path().to_path_buf(),
            config: k31_json, quantize_config: None, weight_map: Default::default(),
            tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
        let k31_cfg = KimiK3Config::from_hf(&k31_cp.config)?;

        for kv in ["i8", "i8:i8", "i4", "i4:i8"] {
            let marker = format!("MLA_KV_CACHE={kv}");
            // Qualified setups pass.
            parse(&["--mla-kv-cache", kv])?.validate_integer_kv(&k31_cp, &k31_cfg)?;
            parse(&["--split-device", "1", "--mla-kv-cache", kv])?.validate_integer_kv(&k31_cp, &k31_cfg)?;
            parse(&["--split-device", "1", "--attention-placement", "context", "--mla-kv-cache", kv])?
                .validate_integer_kv(&k3_k6_cp, &k3_cfg)?;

            let mut oracle = parse(&["--split-device", "1", "--wide-batch", "--decode-rows", "128",
                "--attention-placement", "context", "--mla-kv-cache", kv,
                "--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6"])?;
            assert!(oracle.validate_integer_kv(&k3_k6_cp, &k3_cfg).is_err());
            oracle.integer_wide_oracle = true;
            oracle.validate_integer_kv(&k3_k6_cp, &k3_cfg)?;
            assert!(oracle.validate_integer_kv(&k3_bf16_cp, &k3_cfg).is_err());
            assert!(oracle.validate_integer_kv(&k31_cp, &k31_cfg).is_err());
            oracle.attention_placement = "heads".into();
            assert!(oracle.validate_integer_kv(&k3_k6_cp, &k3_cfg).is_err());

            // 1. DECODE_ROWS > 64 (explicit, --wide-batch, --verify-rows 128).
            for extra in [
                &["--split-device", "1", "--decode-rows", "128", "--mla-kv-cache", kv][..],
                &["--split-device", "1", "--wide-batch", "--mla-kv-cache", kv][..],
                &["--split-device", "1", "--verify-rows", "128", "--mla-kv-cache", kv][..],
            ] {
                let err = format!("{:#}", parse(extra)?.validate_integer_kv(&k31_cp, &k31_cfg).unwrap_err());
                assert!(err.contains("has not been tested") && err.contains("DECODE_ROWS=128")
                    && err.contains(&marker) && !err.contains("missing"), "{err}");
            }

            // 2. 2-RTX heads and layers.
            for placement in ["heads", "layers"] {
                let err = format!("{:#}", parse(&["--split-device", "1", "--attention-placement", placement,
                    "--mla-kv-cache", kv])?.validate_integer_kv(&k31_cp, &k31_cfg).unwrap_err());
                assert!(err.contains("has not been tested")
                    && err.contains(&format!("ATTENTION_PLACEMENT={placement}"))
                    && err.contains(&marker), "{err}");
            }

            // 3. 1-RTX K3 dense.
            let err = format!("{:#}", parse(&["--mla-kv-cache", kv])?.validate_integer_kv(&k3_k6_cp, &k3_cfg).unwrap_err());
            assert!(err.contains("has not been tested") && err.contains("RTX_GPUS=1") && err.contains(&marker), "{err}");

            // 4. K3 original BF16 core.
            let err = format!("{:#}", parse(&["--split-device", "1", "--mla-kv-cache", kv])?
                .validate_integer_kv(&k3_bf16_cp, &k3_cfg).unwrap_err());
            assert!(err.contains("has not been tested") && err.contains("original BF16 core")
                && err.contains(&marker), "{err}");
        }

        // Verify env-var channels (`CUTEAFD_ATTENTION_PLACEMENT`, `CUTEAFD_CORE_VIEW`) bind to
        // the exact fields checked by `validate_integer_kv`, so env vars cannot bypass refusals.
        let cmd = <crate::cli::Cli as clap::CommandFactory>::command();
        let golden_cmd = cmd.find_subcommand("kimi-golden").expect("kimi-golden subcommand");
        assert_eq!(golden_cmd.get_arguments().find(|a| a.get_id() == "attention_placement")
            .and_then(|a| a.get_env()).and_then(|s| s.to_str()), Some("CUTEAFD_ATTENTION_PLACEMENT"));
        assert_eq!(golden_cmd.get_arguments().find(|a| a.get_id() == "core_view")
            .and_then(|a| a.get_env()).and_then(|s| s.to_str()), Some("CUTEAFD_CORE_VIEW"));

        // Float KV (fp8 and bf16) allows all 4 setups cleanly.
        for kv in ["fp8", "bf16"] {
            parse(&["--split-device", "1", "--decode-rows", "128", "--wide-batch", "--mla-kv-cache", kv])?
                .validate_integer_kv(&k31_cp, &k31_cfg)?;
            for placement in ["heads", "layers"] {
                parse(&["--split-device", "1", "--attention-placement", placement, "--mla-kv-cache", kv])?
                    .validate_integer_kv(&k31_cp, &k31_cfg)?;
            }
            parse(&["--mla-kv-cache", kv])?.validate_integer_kv(&k3_k6_cp, &k3_cfg)?;
            parse(&["--split-device", "1", "--mla-kv-cache", kv])?.validate_integer_kv(&k3_bf16_cp, &k3_cfg)?;
        }
        Ok(())
    }

    #[test]
    fn golden_provenance_records_decode_graph_buckets_mode_and_active_state() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

        let parse = |extra: &[&str]| -> Result<GoldenArgs> {
            let base = ["cuteafd", "kimi-golden", "--snapshot", "/checkpoint", "--nll",
                "--golden", "/reference", "--save-logits", "/output", "--decode"];
            let crate::cli::Commands::KimiGolden(args) =
                crate::cli::Cli::try_parse_from(base.into_iter().chain(extra.iter().copied()))?.command
                else { panic!("Kimi golden") };
            Ok(args)
        };

        let default_args = parse(&[])?;
        let on_args = parse(&["--decode-graph-buckets", "on"])?;
        let off_args = parse(&["--decode-graph-buckets", "off"])?;
        assert_eq!(default_args.provenance()["decode_graph_buckets"], "auto");
        assert_eq!(on_args.provenance()["decode_graph_buckets"], "on");
        assert_eq!(off_args.provenance()["decode_graph_buckets"], "off");
        assert_ne!(on_args.provenance(), off_args.provenance());
        assert!(default_args.provenance().get("decode_graph_buckets_active").is_none());

        let snap = tempfile::tempdir()?;
        cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot(snap.path(), false);
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let ownership = super::super::startup::Ownership {
            rtx_expert_layers: 0,
            spark_layers: vec![],
            inactive_seeded_layers: 0,
            inactive_loaded_layers: 0,
        };
        let auto_active = default_args.loaded_provenance(&view, &cfg, &cfg, &ownership, true);
        let auto_fallback = default_args.loaded_provenance(&view, &cfg, &cfg, &ownership, false);
        assert_eq!(auto_active["decode_graph_buckets"], "auto");
        assert_eq!(auto_active["decode_graph_buckets_active"], true);
        assert_eq!(auto_fallback["decode_graph_buckets"], "auto");
        assert_eq!(auto_fallback["decode_graph_buckets_active"], false);
        assert_ne!(auto_active, auto_fallback);

        let on_loaded = on_args.loaded_provenance(&view, &cfg, &cfg, &ownership, true);
        let off_loaded = off_args.loaded_provenance(&view, &cfg, &cfg, &ownership, false);
        assert_eq!(on_loaded["decode_graph_buckets"], "on");
        assert_eq!(on_loaded["decode_graph_buckets_active"], true);
        assert_eq!(off_loaded["decode_graph_buckets"], "off");
        assert_eq!(off_loaded["decode_graph_buckets_active"], false);
        Ok(())
    }
}
