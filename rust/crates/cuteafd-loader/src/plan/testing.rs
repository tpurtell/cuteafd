//! Checkpoint fixtures for planner tests (this crate's and the daemon's CLI
//! tests): headers with the real geometry of each family over sparse,
//! all-zero payloads, so a fixture costs no disk.
pub mod exlr8;
pub mod env;
pub mod process;
mod header_templates;
pub use env::SimCluster;
pub use header_templates::snapshot_with_source;

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;

/// Derive a fixture's finite pool domain from its simulated budgets and native slopes.
pub fn pool_facts(cards: &[u64], context: impl Into<crate::placement::planner::Context>,
    requested: Option<u64>, unit_rows: u64, rank_unit_bytes: &[u64]) -> crate::placement::PoolFacts {
    assert_eq!(cards.len(), rank_unit_bytes.len(), "one pool slope per simulated card");
    let mut facts = crate::placement::PoolFacts::new(context, requested, unit_rows);
    facts.memory = cards.iter().zip(rank_unit_bytes).map(|(&available_bytes, &bytes_per_unit)|
        crate::placement::PoolMemory { available_bytes, bytes_per_unit }).collect();
    facts
}

/// `published` without and with every Kimi integer-record program, for tests that BF16 and FP8
/// launches ignore them. The names come from the Rust list, never from the exporter's table, and
/// only those exact names are removed or added, so a program on neither side still counts. A
/// publication with only some of them is refused. One with none (before they are published) gets
/// labelled copies of each program's FP8 counterpart.
pub fn kimi_record_manifests(published: &Value) -> (Value, Value) {
    use crate::families::kimi_k3::records::{excluded_bms_candidates, integer_record_programs, record_programs};
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    let integer = integer_record_programs();
    let bms = excluded_bms_candidates();
    assert_eq!(integer.len(), 161, "unique Kimi integer-record programs");
    let entries = published["programs"].as_array().expect("published program inventory");
    let found = entries.iter().filter_map(|entry| entry["name"].as_str()).filter(|name| integer.contains(*name))
        .collect::<Vec<_>>();
    let unique = found.iter().copied().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(found.len(), unique.len(), "an integer-record program is published twice");
    assert!(unique.is_empty() || unique.len() == integer.len(),
        "{} of {} integer-record programs are published", unique.len(), integer.len());
    let mut baseline = published.clone();
    baseline["programs"].as_array_mut().unwrap().retain(|entry| {
        !entry["name"].as_str().is_some_and(|name| {
            integer.contains(name)
                || bms.contains(name)
                || name.strip_suffix("_live").is_some_and(|base| integer.contains(base) || bms.contains(base))
        })
    });
    if !unique.is_empty() { return (baseline, published.clone()); }
    let mut full = baseline.clone();
    let programs = full["programs"].as_array_mut().unwrap();
    for record in MlaKvLayout::ALL.iter().filter(|record| record.int().is_some()) {
        // Every record's list is in one order; only i8 has the drafters' at its end.
        for (fp8, name) in record_programs(MlaKvLayout::Fp8).into_iter().zip(record_programs(*record)) {
            let mut entry = entries.iter().find(|entry| entry["name"] == fp8.as_str())
                .unwrap_or_else(|| panic!("published FP8 counterpart {fp8} of {name}")).clone();
            entry["name"] = name.into();
            entry["test_data"] = json!(format!("unpublished integer-record program, copied from {fp8}"));
            entry["scratch_bytes_at_capacity"] = json!({"scratch": 1u64 << 30});
            programs.push(entry);
        }
    }
    let live_integer: Vec<Value> = entries.iter()
        .filter(|entry| {
            entry["name"].as_str()
                .and_then(|name| name.strip_suffix("_live"))
                .is_some_and(|base| integer.contains(base))
        })
        .cloned()
        .collect();
    let live_integer_count = live_integer.len();
    programs.extend(live_integer);
    assert_eq!(
        full["programs"].as_array().unwrap().len(),
        baseline["programs"].as_array().unwrap().len() + integer.len() + live_integer_count,
    );
    (baseline, full)
}

/// A planner's reference machine, never a sample of the machine running the test.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulatedHost {
    pub host_ram: (u64, u64),
    pub gpu_count: usize,
    pub gpu_bytes: u64,
    pub spark_count: usize,
    /// Explicit simulated ceiling; zero uses the measured per-host inventory.
    pub spark_bytes: u64,
}

impl SimulatedHost {
    /// Raptor /proc/meminfo MemTotal, measured once on 2026-11-15 (192730532 kB).
    pub const RAPTOR_RAM_BYTES: u64 = 192_730_532 * 1024;
    /// Quiet-host fixture policy, not measured free RAM: leave 16 GiB for the system.
    pub const SYSTEM_RESERVE_BYTES: u64 = 16 << 30;

    pub const fn raptor() -> Self {
        Self { host_ram: (Self::RAPTOR_RAM_BYTES, Self::RAPTOR_RAM_BYTES - Self::SYSTEM_RESERVE_BYTES),
            // AGENTS.md cluster inventory; card bytes come from the CUDA-measured inventory.
            gpu_count: 2, gpu_bytes: crate::placement::inventory::PRO_TOTAL_BYTES,
            spark_count: 6, spark_bytes: 0 }
    }

    pub fn layout(&self) -> super::layout::LayoutOptions {
        super::layout::LayoutOptions { host_memory: Some(self.host_ram),
            rtx_bytes: vec![self.gpu_bytes; self.gpu_count], spark_bytes: self.spark_bytes,
            ..Default::default() }
    }

    /// CLI tests use the same fixture as in-process plans. Normal binaries ignore this input.
    /// The process inherits no live root setting ([`process::LIVE_ROOT_SETTINGS`]).
    pub fn plan_command(&self, binary: impl AsRef<std::ffi::OsStr>) -> std::process::Command {
        let mut command = process::test_process(binary);
        command.env("CUTEAFD_TEST_HOST", serde_json::to_string(self).expect("serialize simulated host"));
        command
    }

    /// [`Self::plan_command`] for a process that starts a launcher, with its own `HOME` and
    /// `TMPDIR` inside `private` ([`process::launcher_process`]).
    pub fn launcher_command(&self, binary: impl AsRef<std::ffi::OsStr>, private: &Path) -> std::process::Command {
        let mut command = process::launcher_process(binary, private).expect("private HOME and TMPDIR for a launcher");
        command.env("CUTEAFD_TEST_HOST", serde_json::to_string(self).expect("serialize simulated host"));
        command
    }
}

/// Only test-support builds may replace OS probes. Missing input still means live probing.
pub(crate) fn injected_host_memory() -> anyhow::Result<Option<(u64, u64)>> {
    #[cfg(feature = "test-support")]
    if let Some(value) = std::env::var_os("CUTEAFD_TEST_HOST") {
        use anyhow::{Context, ensure};
        let host: SimulatedHost = serde_json::from_str(value.to_str().context("CUTEAFD_TEST_HOST must be UTF-8")?)
            .context("invalid CUTEAFD_TEST_HOST")?;
        ensure!(host.host_ram.0 > 0 && host.host_ram.1 <= host.host_ram.0,
            "CUTEAFD_TEST_HOST requires positive total RAM and available <= total");
        return Ok(Some(host.host_ram));
    }
    Ok(None)
}

/// The most CPU time one plan, or opening one checkpoint, may use. On a Threadripper 9970X, the
/// heaviest plan used 5.2 s with one matrix worker and 8.0 s in a busier run with four. Slower CPUs
/// need more. This catches only very large slowdowns. A plan that becomes twice as slow still passes.
pub const PLAN_CPU_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Combined CPU-time budget for [`BudgetedPlanInput::plan`], which charges first-use checkpoint
/// open together with catalog, report, layout and admission work on the calling thread.
pub const FULL_PLAN_CPU_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

fn thread_cpu_time() -> std::time::Duration {
    std::time::Duration::from_secs_f64(cuteafd_ffi::thread_cpu_seconds().unwrap())
}

/// Runs `work` and checks how much CPU time this thread used. Time spent waiting (for a CPU, a lock,
/// the disk or another thread) doesn't count. Planning and opening a checkpoint run entirely on the
/// calling thread. If either ever starts threads, their CPU time must be counted too.
#[track_caller]
pub fn within_cpu_limit<T>(limit: std::time::Duration, what: &str, work: impl FnOnce() -> T) -> T {
    let (start, before) = (std::time::Instant::now(), thread_cpu_time());
    let result = work();
    let (used, real) = (thread_cpu_time().saturating_sub(before), start.elapsed());
    eprintln!("{what}: {used:?} CPU, {real:?} real");
    assert!(used < limit, "{what}: used {used:?} of CPU time (limit {limit:?}) in {real:?}");
    result
}

/// Shared full-plan CPU budget, including first-use metadata rather than only a warm report.
pub struct BudgetedPlanInput {
    input: super::PlanInput,
    host: SimulatedHost,
    open_cpu: std::time::Duration,
    open_cpu_charged: std::sync::atomic::AtomicBool,
}

impl BudgetedPlanInput {
    pub fn open(snapshot: &Path) -> anyhow::Result<Self> {
        Self::open_on(snapshot, SimulatedHost::raptor())
    }

    pub fn open_on(snapshot: &Path, host: SimulatedHost) -> anyhow::Result<Self> {
        let before = thread_cpu_time();
        let input = super::PlanInput::open(snapshot)?;
        let open_cpu = thread_cpu_time().saturating_sub(before);
        Ok(Self { input, host, open_cpu, open_cpu_charged: std::sync::atomic::AtomicBool::new(false) })
    }

    pub fn open_view(view: &super::checkpoint::CheckpointView) -> anyhow::Result<Self> {
        let before = thread_cpu_time();
        let input = super::PlanInput::open_view(view)?;
        let open_cpu = thread_cpu_time().saturating_sub(before);
        Ok(Self { input, host: SimulatedHost::raptor(), open_cpu, open_cpu_charged: std::sync::atomic::AtomicBool::new(false) })
    }

    pub fn from_checkpoint(checkpoint: super::Checkpoint) -> Self {
        Self {
            input: super::PlanInput::from_checkpoint(checkpoint),
            host: SimulatedHost::raptor(),
            open_cpu: std::time::Duration::ZERO,
            open_cpu_charged: std::sync::atomic::AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(crate) fn raw(&self) -> &super::PlanInput { &self.input }

    pub fn checkpoint(&self) -> &super::Checkpoint { self.input.checkpoint() }

    pub fn expert_catalog(&self) -> anyhow::Result<&crate::OfficialV41Catalog> { self.input.expert_catalog() }

    #[track_caller]
    pub fn plan_spark_count(&self, options: &super::PlanOptions, available: usize,
        explicit: Option<usize>) -> Result<super::PlanReport, super::PlanError> {
        super::plan_spark_count_with(&self.input, options, available, explicit, |candidate| self.plan(candidate))
    }

    #[track_caller]
    pub fn plan(&self, options: &super::PlanOptions) -> Result<super::PlanReport, super::PlanError> {
        self.plan_with_cpu_limit(options, FULL_PLAN_CPU_LIMIT)
    }

    #[track_caller]
    pub(crate) fn plan_with_cpu_limit(&self, options: &super::PlanOptions, limit: std::time::Duration)
        -> Result<super::PlanReport, super::PlanError> {
        let mut options = options.clone();
        #[cfg(any(test, feature = "test-support"))]
        {
            options.inventory_host_memory = Some(self.host.host_ram);
            let manifest = self.checkpoint().snapshot.join("share/PROGRAMS.json");
            if matches!(self.checkpoint().config["model_type"].as_str(), Some("deepseek_v4" | "deepseek_v41"))
                && manifest.is_file() { options.inventory_workspace_manifest = Some(manifest); }
        }
        if let Some(layout) = &mut options.layout {
            // Synthetic worlds 7/8 repeat an explicitly measured serving-host capacity;
            // production's serving pool remains the six RoCE hosts.
            if options.placement.spark_ranks() > 6 && layout.spark_rank_bytes.len() == 6 {
                layout.spark_rank_bytes.extend([crate::serving_capacity::spark_memory::measured_bytes("ostrich").unwrap(); 2]);
                if layout.spark_rank_parts.len() == 6 {
                    layout.spark_rank_parts.extend([crate::serving_capacity::spark_memory::census_parts("ostrich").unwrap(); 2]);
                }
            }
            layout.host_memory.get_or_insert(self.host.host_ram);
            let manifest = self.checkpoint().snapshot.join("share/PROGRAMS.json");
            if layout.workspace_manifest.is_none() && manifest.is_file() { layout.workspace_manifest = Some(manifest); }
        }
        let before_cpu = thread_cpu_time();
        let (result, phases) = self.input.plan_with_timings(&options);
        let plan_cpu = thread_cpu_time().saturating_sub(before_cpu);
        let open_cpu = if self.open_cpu_charged.swap(true, std::sync::atomic::Ordering::Relaxed) {
            std::time::Duration::ZERO
        } else {
            self.open_cpu
        };
        let cpu_used = open_cpu + plan_cpu;
        eprintln!("full-plan {:?} ranks={} cpu={cpu_used:?} (open={open_cpu:?} plan={plan_cpu:?}) phases={phases:?}",
            self.checkpoint().snapshot, options.placement.spark_ranks());
        assert!(cpu_used < limit,
            "full plan exceeded {limit:?} CPU time ({cpu_used:?} CPU, {:?} wall): snapshot={} ranks={} phases={phases:?} options={options:?}",
            phases.total(), self.checkpoint().snapshot.display(), options.placement.spark_ranks());
        result
    }
}

#[track_caller]
pub fn plan(snapshot: &Path, options: &super::PlanOptions) -> Result<super::PlanReport, super::PlanError> {
    BudgetedPlanInput::open(snapshot)?.plan(options)
}

/// Rendered admission must retain exact arena extents and one tail per backing.
#[track_caller]
pub fn assert_weight_arena_items(
    device: &cuteafd_core::memory_layout::DeviceLayout,
    arenas: &[(&crate::serving_capacity::WeightArenaLayout, cuteafd_core::memory_layout::MemoryKind)],
) {
    let roots = device.items.iter().filter(|item| item.group == "weight arena").collect::<Vec<_>>();
    let mut expected = std::collections::BTreeMap::new();
    for (arena, kind) in arenas {
        *expected.entry(kind.category()).or_insert(0u64) += arena.bytes() as u64;
    }
    assert_eq!(roots.len(), expected.len());
    for root in &roots {
        assert_eq!(Some(&root.bytes), expected.get(&root.category));
    }
    let bytes = arenas.iter().map(|(arena, _)| arena.bytes() as u64).sum::<u64>();
    let mut tails = 0;
    for (arena, kind) in arenas {
        let id = format!("{}.tail (", arena.id());
        let owners = device.items.iter().filter(|item| item.group == "allocation granularity"
            && item.format.starts_with(&id)).collect::<Vec<_>>();
        assert_eq!(owners.len(), 1, "{}", arena.id());
        assert_eq!(owners[0].category, kind.category(), "{}", arena.id());
        let extent = arena.bytes() as u64;
        let tail = extent.div_ceil(2 << 20) * (2 << 20) - extent;
        assert_eq!(owners[0].bytes, tail, "{}", arena.id());
        tails += owners[0].bytes;
    }
    assert_eq!(bytes + tails, arenas.iter().map(|(arena, _)|
        (arena.bytes() as u64).div_ceil(2 << 20) * (2 << 20)).sum::<u64>());
}

/// Tiny native TikToken snapshot, deliberately without tokenizer.json.
pub fn write_kimi_tokenizer(snapshot: &Path) {
    use base64::Engine;
    let ranks = (0..=255u8).map(|byte| format!("{} {byte}\n",
        base64::engine::general_purpose::STANDARD.encode([byte]))).collect::<String>();
    fs::write(snapshot.join("tiktoken.model"), ranks).unwrap();
    fs::write(snapshot.join("tokenization_kimi.py"), format!("{}\nnum_reserved_special_tokens = 256\n",
        crate::tokenizer::tiktoken::KIMI_PATTERN.join("\n"))).unwrap();
    fs::write(snapshot.join("tokenizer_config.json"), json!({"added_tokens_decoder": {
        "256": {"content": "<|open|>"}, "257": {"content": "<|end_of_msg|>"}
    }}).to_string()).unwrap();
}

/// Real Kimi geometry with one sparse shard per layer, below the header limit.
pub fn write_kimi_snapshot(dir: &Path, all: bool) {
    header_templates::snapshot(dir, &format!("kimi-headers-v2-{all}"), |root| write_kimi_tensors(root, kimi_k3_tensors(all)));
}

/// Sparse K6 header fixture only, not a numerically quantized checkpoint.
/// The payload is intentionally unsuitable for layer-forward qualification.
pub fn write_kimi_core_snapshot(dir: &Path, all: bool) {
    header_templates::snapshot(dir, &format!("kimi-core-headers-v2-{all}"), |root| write_kimi_core_snapshot_uncached(root, all));
}

fn write_kimi_core_snapshot_uncached(dir: &Path, all: bool) {
    let mut tensors = Vec::new();
    for tensor in kimi_k3_tensors(all) {
        if let Some(stem) = tensor.0.strip_suffix(".weight").filter(|stem|
            crate::families::kimi_k3::core::split(stem).is_some()) {
            let n = if stem.ends_with(".kv_a_proj_with_mqa") { tensor.2[0].next_multiple_of(128) } else { tensor.2[0] };
            tensors.extend(exl3(stem, n, tensor.2[1], 6));
        } else { tensors.push(tensor); }
    }
    write_kimi_tensors(dir, tensors);
}

fn write_kimi_tensors(dir: &Path, tensors: Vec<Tensor>) {
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.split(".layers.").nth(1)
            .and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("model-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    fs::write(dir.join("config.json"), kimi_k3_config().to_string()).unwrap();
    fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map":weight_map}).to_string()).unwrap();
}

/// (name, safetensors dtype, shape).
pub type Tensor = (String, &'static str, Vec<usize>);

pub fn t(name: impl Into<String>, dtype: &'static str, shape: &[usize]) -> Tensor {
    (name.into(), dtype, shape.to_vec())
}

/// Native E4M3 expert codes with byte-exact UE8M0 K32 scales.
pub fn mxfp8(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![t(format!("{name}.weight"), "F8_E4M3", &[n, k]),
        t(format!("{name}.weight_scale"), "U8", &[n, k / 32])]
}

fn width(dtype: &str) -> u64 {
    match dtype {
        "BF16" | "F16" | "I16" => 2,
        "F32" | "I32" => 4,
        "I64" => 8,
        _ => 1,
    }
}

/// One safetensors file whose payload is a hole of the right length.
pub fn write_safetensors(path: &Path, tensors: &[Tensor]) {
    use serde::ser::{SerializeMap, Serializer as _};
    // Serialize in the same insertion order as the previous JSON object, but
    // borrow the descriptor fields rather than allocating a Value tree for
    // every tensor in a complete large-model header.
    #[derive(serde::Serialize)]
    struct Header<'a> {
        dtype: &'a str,
        shape: &'a [usize],
        data_offsets: [u64; 2],
    }
    let mut header = Vec::new();
    let mut serializer = serde_json::Serializer::new(&mut header);
    let mut map = serializer.serialize_map(None).unwrap();
    let mut offset = 0u64;
    // Fixtures composed from several generators may declare one tensor twice
    // (e.g. a router both the coordinator and expert fixtures carry): write it
    // once. A conflicting second declaration is a broken fixture, never merged.
    let mut seen = std::collections::HashMap::<&str, (&str, &[usize])>::new();
    for (name, dtype, shape) in tensors {
        if let Some(&(first_dtype, first_shape)) = seen.get(name.as_str()) {
            assert!(first_dtype == *dtype && first_shape == shape.as_slice(),
                "fixture declares {name} twice with different headers");
            continue;
        }
        seen.insert(name.as_str(), (dtype, shape.as_slice()));
        let bytes = shape.iter().product::<usize>() as u64 * width(dtype);
        map.serialize_entry(name, &Header { dtype, shape, data_offsets: [offset, offset + bytes] }).unwrap();
        offset += bytes;
    }
    map.end().unwrap();
    let mut file = fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + offset).unwrap();
}

/// `config.json`, one shard and its index (with `metadata.tp_size` when given).
pub fn write_snapshot(dir: &Path, config: &Value, tensors: &[Tensor], tp_size: Option<usize>) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
    write_safetensors(&dir.join("model-00001-of-00001.safetensors"), tensors);
    let weight_map: serde_json::Map<String, Value> =
        tensors.iter().map(|(name, ..)| (name.clone(), json!("model-00001-of-00001.safetensors"))).collect();
    let mut index = json!({"weight_map": weight_map});
    if let Some(tp) = tp_size {
        index["metadata"] = json!({"tp_size": tp});
    }
    fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
}

/// E4M3 `[n, k]` with FP32 128x128 block scales (`grid_rows` scale rows, by
/// default uniform).
pub fn fp8(name: &str, n: usize, k: usize, grid_rows: Option<usize>) -> Vec<Tensor> {
    vec![
        t(format!("{name}.weight"), "F8_E4M3", &[n, k]),
        t(format!("{name}.weight_scale_inv"), "F32", &[grid_rows.unwrap_or(n.div_ceil(128)), k.div_ceil(128)]),
    ]
}

/// MXFP4 `[n, k]`: packed E2M1 U8 `[n, k/2]`, UE8M0 U8 `[n, k/32]`.
pub fn mxfp4(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![t(format!("{name}.weight"), "U8", &[n, k / 2]), t(format!("{name}.weight_scale"), "U8", &[n, k / 32])]
}

/// ModelOpt NVFP4 `[n, k]`: packed E2M1 U8 `[n, k/2]`, E4M3 `[n, k/16]`, FP32
/// `weight_scale_2` and `input_scale` scalars.
pub fn nvfp4(name: &str, n: usize, k: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.weight"), "U8", &[n, k / 2]),
        t(format!("{name}.weight_scale"), "F8_E4M3", &[n, k / 16]),
        t(format!("{name}.weight_scale_2"), "F32", &[]),
        t(format!("{name}.input_scale"), "F32", &[]),
    ]
}

/// A complete EXL3 projection `[n, k]` at `bits`.
pub fn exl3(name: &str, n: usize, k: usize, bits: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, 16 * bits]),
        t(format!("{name}.suh"), "F16", &[k]),
        t(format!("{name}.svh"), "F16", &[n]),
        t(format!("{name}.mcg"), "I32", &[]),
    ]
}

/// A complete EXL3 MUL1 projection `[n, k]` at `bits`.
pub fn exl3_mul1(name: &str, n: usize, k: usize, bits: usize) -> Vec<Tensor> {
    vec![
        t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, 16 * bits]),
        t(format!("{name}.suh"), "F16", &[k]),
        t(format!("{name}.svh"), "F16", &[n]),
        t(format!("{name}.mul1"), "I32", &[]),
    ]
}

/// MiMo V2 Flash's config with two layers (full + dense, SWA + MoE) in the
/// hub spelling.
pub fn mimo_flash_config() -> Value {
    let mut config = json!({
        "architectures": ["MiMoV2FlashForCausalLM"], "model_type": "mimo_v2_flash", "vocab_size": 64,
        "hidden_size": 4096, "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 64, "num_key_value_heads": 4,
        "head_dim": 192, "v_head_dim": 128, "swa_num_attention_heads": 64, "swa_num_key_value_heads": 8,
        "swa_head_dim": 192, "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 5000000,
        "swa_rope_theta": 10000, "sliding_window": 128, "sliding_window_size": 128,
        "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1], "add_swa_attention_sink_bias": true,
        "add_full_attention_sink_bias": false, "intermediate_size": 16384, "n_routed_experts": 256,
        "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "routed_scaling_factor": null,
        "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1, "norm_topk_prob": true,
        "layernorm_epsilon": 1e-5, "attention_value_scale": 0.707
    });
    config["quantization_config"] = FP8_BLOCK.clone();
    config
}

fn mimo_common(h: usize, vocab: usize) -> Vec<Tensor> {
    vec![
        t("lm_head.weight", "BF16", &[vocab, h]),
        t("model.embed_tokens.weight", "BF16", &[vocab, h]),
        t("model.norm.weight", "BF16", &[h]),
    ]
}

/// Every tensor serve-mimo stages for `mimo_flash_config` (one expert per layer).
pub fn mimo_flash_tensors() -> Vec<Tensor> {
    let h = 4096;
    let mut out = mimo_common(h, 64);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        out.push(t(format!("{p}.input_layernorm.weight"), "BF16", &[h]));
        out.push(t(format!("{p}.post_attention_layernorm.weight"), "BF16", &[h]));
        out.extend(fp8(&format!("{p}.self_attn.q_proj"), 64 * 192, h, None));
        out.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[h, 64 * 128]));
        if layer == 0 {
            // Full layer: 4 KV heads; k_proj's grid restarts per 192-row head.
            out.extend(fp8(&format!("{p}.self_attn.k_proj"), 4 * 192, h, Some(8)));
            out.extend(fp8(&format!("{p}.self_attn.v_proj"), 4 * 128, h, None));
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 16384, None));
        } else {
            out.extend(fp8(&format!("{p}.self_attn.k_proj"), 8 * 192, h, None));
            out.extend(fp8(&format!("{p}.self_attn.v_proj"), 8 * 128, h, None));
            out.push(t(format!("{p}.self_attn.attention_sink_bias"), "BF16", &[64]));
            out.push(t(format!("{p}.mlp.gate.weight"), "F32", &[256, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
            out.extend(fp8(&format!("{p}.mlp.experts.0.gate_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.experts.0.up_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.experts.0.down_proj"), h, 2048, None));
        }
    }
    out
}

/// V2.6 Flash MOPD: Flash shapes with BF16 routing and MXFP4 experts.
pub fn mimo_flash_mopd_config() -> Value {
    let mut config = mimo_flash_config();
    config["architectures"] = json!(["MiMoV2ForCausalLM"]);
    config["model_type"] = json!("mimo_v2");
    config["rope_theta"] = json!(1e7);
    config["layernorm_epsilon"] = json!(1e-6);
    config["moe_router_dtype"] = json!("bfloat16");
    config["attention_projection_layout"] = json!("fused_qkv");
    config["quantization_config"]["store_dtype"] = json!("mxfp4");
    config["quantization_config"]["mxfp4_block_size"] = json!(32);
    config
}

/// TP4 fused QKV: full has one KV head per shard; SWA has two.
pub fn mimo_flash_mopd_tensors() -> Vec<Tensor> {
    let mut out = mimo_flash_tensors();
    out.retain(|(name, ..)| !["q_proj", "k_proj", "v_proj"].iter()
        .any(|proj| name.contains(&format!("self_attn.{proj}."))) && !name.contains(".experts."));
    for layer in 0..2 {
        let (rows, scales) = if layer == 0 { (13568, 108) } else { (14848, 116) };
        out.extend(fp8(&format!("model.layers.{layer}.self_attn.qkv_proj"), rows, 4096, Some(scales)));
    }
    let router = out.iter_mut().find(|(name, ..)| name == "model.layers.1.mlp.gate.weight").unwrap();
    router.1 = "BF16";
    for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
        out.extend(mxfp4(&format!("model.layers.1.mlp.experts.0.{proj}"), n, k));
    }
    out
}

/// MiMo V2.6 Pro's config with two layers (full + dense, SWA + MoE).
pub fn mimo_pro_config() -> Value {
    let mut config = json!({
        "architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2", "vocab_size": 64, "hidden_size": 6144,
        "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 128, "num_key_value_heads": 8, "head_dim": 192,
        "v_head_dim": 128, "swa_num_attention_heads": 128, "swa_num_key_value_heads": 8, "swa_head_dim": 192,
        "swa_v_head_dim": 128, "partial_rotary_factor": 0.334, "rope_theta": 10000000, "swa_rope_theta": 10000,
        "sliding_window": 128, "sliding_window_size": 128, "hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1],
        "add_swa_attention_sink_bias": true, "add_full_attention_sink_bias": false, "intermediate_size": 16384,
        "n_routed_experts": 384, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
        "routed_scaling_factor": null, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1,
        "norm_topk_prob": true, "layernorm_epsilon": 1e-5, "attention_value_scale": 0.612
    });
    config["quantization_config"] = FP8_BLOCK.clone();
    config["quantization_config"]["store_dtype"] = json!("mxfp4");
    config["quantization_config"]["mxfp4_block_size"] = json!(32);
    config
}

/// Every tensor serve-mimo stages for `mimo_pro_config`: fused TP8 qkv
/// (27136 rows over a 216-row grid), MXFP4 experts.
pub fn mimo_pro_tensors() -> Vec<Tensor> {
    let h = 6144;
    let mut out = mimo_common(h, 64);
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        out.push(t(format!("{p}.input_layernorm.weight"), "BF16", &[h]));
        out.push(t(format!("{p}.post_attention_layernorm.weight"), "BF16", &[h]));
        out.extend(fp8(&format!("{p}.self_attn.qkv_proj"), 27136, h, Some(216)));
        out.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[h, 128 * 128]));
        if layer == 0 {
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 16384, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 16384, None));
        } else {
            out.push(t(format!("{p}.self_attn.attention_sink_bias"), "BF16", &[128]));
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[384, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[384]));
            out.extend(mxfp4(&format!("{p}.mlp.experts.0.gate_proj"), 2048, h));
            out.extend(mxfp4(&format!("{p}.mlp.experts.0.up_proj"), 2048, h));
            out.extend(mxfp4(&format!("{p}.mlp.experts.0.down_proj"), h, 2048));
        }
    }
    out
}

/// GLM 5.3's config with two layers (dense, MoE with a shared indexer).
/// [`glm5_config`] with GLM 5.3's real 78 layers, as zai-org/GLM-5.3 and the K4-MC checkpoint
/// list them: 3 dense layers, and 21 full and 57 shared indexers. For tests that read only the config.
pub fn glm5_full_config() -> Value {
    let mut config = glm5_config();
    config["num_hidden_layers"] = 78.into();
    config["first_k_dense_replace"] = 3.into();
    config["mlp_layer_types"] = (0..78).map(|layer| if layer < 3 { "dense" } else { "sparse" }).collect();
    config["indexer_types"] = (0..78).map(|layer| if layer < 3 || (layer - 2) % 4 == 0 { "full" } else { "shared" }).collect();
    config
}

pub fn glm5_config() -> Value {
    json!({
        "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "vocab_size": 64,
        "hidden_size": 6144, "num_hidden_layers": 2, "max_position_embeddings": 1048576,
        "num_attention_heads": 64, "q_lora_rank": 2048,
        "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048, "indexer_types": ["full", "shared"],
        "first_k_dense_replace": 1, "mlp_layer_types": ["dense", "sparse"], "intermediate_size": 12288,
        "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "n_shared_experts": 1,
        "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "topk_method": "noaux_tc", "n_group": 1,
        "rope_interleave": true, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"}, "num_nextn_predict_layers": 0,
        "eos_token_id": [154820], "quantization_config": FP8_BLOCK.clone()
    })
}

/// The geometry of GLM 5.3's default DFlash2 drafter (`incoai/GLM-5.3-DFlash2`
/// config.json), so GLM admission tests never read the shared HF home (#35).
pub fn glm5_dflash2_config() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "vocab_size": 154880,
        "hidden_size": 6144, "intermediate_size": 12288, "num_hidden_layers": 6,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "sliding_window": 2048,
        "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 154856, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61, 75]}
    })
}

/// A GLM 5.3 DFlash2 drafter snapshot: `glm5_dflash2_config` and its BF16
/// `model.safetensors` (every tensor the loader requires, sparse payload).
pub fn write_glm5_dflash2_drafter(dir: &Path) {
    let config = glm5_dflash2_config();
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let shapes = crate::families::glm5::draft_physical::GlmDflashConfig::from_value(&config).unwrap().tensor_shapes();
    write_safetensors(&dir.join("model.safetensors"),
        &shapes.iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
}

/// [`glm5_tensors`] with FP8 experts and BF16 attention weights, as the K4-MC checkpoint's original core has.
pub fn glm5_bf16_attention_tensors() -> Vec<Tensor> {
    let attention = |name: &str| name.contains(".self_attn.") && !name.contains(".indexer.");
    glm5_tensors(|name, n, k| fp8(name, n, k, None)).into_iter()
        .filter(|(name, ..)| !(attention(name) && name.ends_with(".weight_scale_inv")))
        .map(|(name, dtype, shape)| {
            let dtype = if attention(&name) { "BF16" } else { dtype };
            (name, dtype, shape)
        }).collect()
}

/// Every tensor serve-glm stages for `glm5_config`; `expert` supplies layer
/// 1's routed expert 0 (`model.layers.1.mlp.experts.0`).
pub fn glm5_tensors(expert: impl Fn(&str, usize, usize) -> Vec<Tensor>) -> Vec<Tensor> {
    let h = 6144;
    let mut out = vec![
        t("lm_head.weight", "BF16", &[64, h]),
        t("model.embed_tokens.weight", "BF16", &[64, h]),
        t("model.norm.weight", "BF16", &[h]),
    ];
    for layer in 0..2 {
        let p = format!("model.layers.{layer}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            out.push(t(format!("{p}.{norm}.weight"), "BF16", &[h]));
        }
        out.push(t(format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", &[2048]));
        out.push(t(format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", &[512]));
        out.extend(fp8(&format!("{p}.self_attn.q_a_proj"), 2048, h, None));
        out.extend(fp8(&format!("{p}.self_attn.kv_a_proj_with_mqa"), 576, h, None));
        out.extend(fp8(&format!("{p}.self_attn.q_b_proj"), 64 * 256, 2048, None));
        out.extend(fp8(&format!("{p}.self_attn.kv_b_proj"), 64 * 448, 512, None));
        out.extend(fp8(&format!("{p}.self_attn.o_proj"), h, 64 * 256, None));
        if layer == 0 {
            out.extend(fp8(&format!("{p}.self_attn.indexer.wq_b"), 4096, 2048, None));
            out.extend(fp8(&format!("{p}.self_attn.indexer.wk"), 128, h, None));
            out.push(t(format!("{p}.self_attn.indexer.weights_proj.weight"), "BF16", &[32, h]));
            out.push(t(format!("{p}.self_attn.indexer.k_norm.weight"), "BF16", &[128]));
            out.push(t(format!("{p}.self_attn.indexer.k_norm.bias"), "BF16", &[128]));
            out.extend(fp8(&format!("{p}.mlp.gate_proj"), 12288, h, None));
            out.extend(fp8(&format!("{p}.mlp.up_proj"), 12288, h, None));
            out.extend(fp8(&format!("{p}.mlp.down_proj"), h, 12288, None));
        } else {
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[256, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.gate_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.up_proj"), 2048, h, None));
            out.extend(fp8(&format!("{p}.mlp.shared_experts.down_proj"), h, 2048, None));
            for (proj, n, k) in [("gate_proj", 2048, h), ("up_proj", 2048, h), ("down_proj", h, 2048)] {
                out.extend(expert(&format!("{p}.mlp.experts.0.{proj}"), n, k));
            }
        }
    }
    out
}

/// Compact, constructor-valid GLM weight geometry for CPU allocation tests.
/// Payloads remain sparse zeros until a test explicitly fills them.
pub fn glm5_compact_weights() -> (Value, Vec<Tensor>) {
    let mut config = glm5_config();
    for (key, value) in [("hidden_size", 256), ("num_attention_heads", 2),
        ("q_lora_rank", 256), ("kv_lora_rank", 128), ("qk_nope_head_dim", 64),
        ("v_head_dim", 128), ("index_n_heads", 2), ("intermediate_size", 512),
        ("n_routed_experts", 2), ("num_experts_per_tok", 2), ("moe_intermediate_size", 256)] {
        config[key] = json!(value);
    }
    let mut tensors = vec![t("lm_head.weight", "BF16", &[64, 256]),
        t("model.embed_tokens.weight", "BF16", &[64, 256]), t("model.norm.weight", "BF16", &[256])];
    for layer in 0..2 {
        let root = format!("model.layers.{layer}");
        for (leaf, width) in [("input_layernorm.weight", 256), ("post_attention_layernorm.weight", 256),
            ("self_attn.q_a_layernorm.weight", 256), ("self_attn.kv_a_layernorm.weight", 128)] {
            tensors.push(t(format!("{root}.{leaf}"), "BF16", &[width]));
        }
        for (leaf, n, k) in [("q_a_proj", 256, 256), ("kv_a_proj_with_mqa", 192, 256),
            ("q_b_proj", 256, 256), ("kv_b_proj", 384, 128), ("o_proj", 256, 256)] {
            tensors.extend(fp8(&format!("{root}.self_attn.{leaf}"), n, k, None));
        }
        if layer == 0 {
            tensors.extend(fp8(&format!("{root}.self_attn.indexer.wq_b"), 256, 256, None));
            tensors.extend(fp8(&format!("{root}.self_attn.indexer.wk"), 128, 256, None));
            tensors.push(t(format!("{root}.self_attn.indexer.weights_proj.weight"), "BF16", &[2, 256]));
            for leaf in ["weight", "bias"] {
                tensors.push(t(format!("{root}.self_attn.indexer.k_norm.{leaf}"), "BF16", &[128]));
            }
        } else {
            tensors.push(t(format!("{root}.mlp.gate.weight"), "BF16", &[2, 256]));
            tensors.push(t(format!("{root}.mlp.gate.e_score_correction_bias"), "F32", &[2]));
        }
        let (mlp, intermediate) = if layer == 0 { ("mlp", 512) } else { ("mlp.shared_experts", 256) };
        for (leaf, n, k) in [("gate_proj", intermediate, 256), ("up_proj", intermediate, 256),
            ("down_proj", 256, intermediate)] {
            tensors.extend(fp8(&format!("{root}.{mlp}.{leaf}"), n, k, None));
        }
        if layer == 1 {
            for expert in 0..2 {
                for leaf in ["gate_proj", "up_proj", "down_proj"] {
                    tensors.extend(fp8(&format!("{root}.mlp.experts.{expert}.{leaf}"), 256, 256, None));
                }
            }
        }
    }
    (config, tensors)
}

/// PROGRAMS.json entries (256-byte scratch each) for a GLM 5.3 native plan: the context split's
/// programs and the decode/prefill producers, attention, o_proj and dense/MoE FFNs of both shares.
pub fn glm5_native_programs() -> Value {
    use crate::placement::families::glm5 as glm;
    let mut names = glm::CONTEXT_PROGRAMS.iter().map(|name| format!("glm_{name}"))
        .chain(["glm_paged_staging_gather_kv".to_string()]).collect::<Vec<_>>();
    for (cap, mode) in [("m64", "decode"), ("m4096", "prefill")] {
        names.extend([format!("glm_index_producer_{cap}"), format!("glm_index_topk_{mode}_{cap}")]);
        for (prefix, moe, dense) in [("glm", 2048, 12288), ("glm2", 1024, 6144)] {
            names.extend([format!("{prefix}_producer_{cap}"), format!("{prefix}_sparse_mla_{mode}_{cap}"),
                format!("{prefix}_o_{cap}"), format!("{prefix}_ffn_i{moe}_{cap}"),
                format!("{prefix}_ffn_i{dense}_{cap}")]);
        }
    }
    names.extend(["glm_sparse_mla_partial_h0_s2_m64".into(), "glm_sparse_mla_partial_h32_s2_m64".into()]);
    json!({"programs": names.into_iter().map(|name|
        json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}})).collect::<Vec<_>>()})
}

/// A native K6 package manifest for `core`: one row policy and its three
/// dense_trellis_k6 programs per weight geometry, plus the stage programs each
/// variant's admission checks (GLM's `glm{,2}_stage_*`; Mistral Large 4's
/// `ml4_*`, its `ml42_*` head-split share and its context-split extras).
pub fn glm_k6_programs(cfg: &crate::families::glm5::GlmDsaConfig, core: &crate::families::glm5::core::CoreInventory)
    -> anyhow::Result<Value> {
    use anyhow::Context as _;
    use crate::formats::{dense_trellis::TrellisSide, trellis_core::CoreWeightLayout};
    let mut weights = Vec::new();
    for ranks in [1, 2] { for owner in if ranks == 1 { vec![None] } else { vec![None, Some(0), Some(1)] } {
        for layer in 0..cfg.layers { weights.extend(core.layer_weights(cfg, layer, ranks, owner)?.into_iter()
            .flat_map(std::collections::BTreeMap::into_values)); }
    } }
    if let Some(head) = core.get_weight(cfg.head()) {
        weights.push(CoreWeightLayout::new(head, TrellisSide::Output, 0, 1)?);
    }
    let mut policies = std::collections::BTreeMap::new();
    let mut programs = std::collections::BTreeMap::new();
    for w in weights {
        let [n, k] = w.shape;
        let side = if w.side == TrellisSide::Input { 2 } else { 1 };
        let book = w.codebook.marker();
        let bits = w.bits;
        let shape = format!("k{k}_n{n}_s{side}_{book}_b{bits}");
        let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
        policies.insert(shape.clone(), json!({"shape":shape,"input_features":k,"output_features":n,
            "sharded_side":side,"codebook":book,"bits":bits,"native_input":routes[0],"native_program":routes[1],
            "output_program":routes[2]}));
        let output = if w.stem == cfg.head() { "f32" } else { "bf16" };
        let geometries = [json!({"features":k,"input_dtype":"bf16","max_rows":4096}),
            json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,
                "sharded_side":side,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                "splits":k.div_ceil(1024),"ctas_per_sm":4}),
            json!({"features":n,"output_dtype":output,"max_rows":4096})];
        let pointers = [vec!["input", "suh", "rotated", "input_block_scales"],
            vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
            vec!["input", "svh", "output"]];
        for i in 0..3 {
            let name = format!("dense_trellis_k6_{}", routes[i]);
            programs.insert(name.clone(), json!({"name":name,"capacity_rows":4096,"geometry":geometries[i],
                "pointers":pointers[i].iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
                "scalars":vec![json!({"type":"int32"}); if i == 1 { 3 } else { 2 }],
                "scratch_bytes_at_capacity":if i == 1 { json!({"partial":4096*k.div_ceil(1024)*n*4}) } else { json!({}) }}));
        }
    }
    for ranks in [1, 2] { for owner in if ranks == 1 { vec![None] } else { vec![None, Some(0), Some(1)] } {
        for layer in 0..cfg.layers {
            for layouts in core.layer_native(cfg, layer, ranks, owner)? {
                for layout in layouts.into_values() {
                    use cuteafd_ffi::draft_projection::ProjectionOutput;
                    let [n, k] = layout.shape;
                    let output = crate::families::glm5::core::native_output(&layout);
                    for stage in if layout.fp8 { &[64, 4096][..] } else { &[4096][..] } {
                        let entry = if layout.fp8 {
                            let suffix = if output == ProjectionOutput::F32 { "_f32" } else { "" };
                            json!({"name":format!("native_attention_n{n}_k{k}_m{stage}{suffix}"),"capacity_rows":stage,
                                "pointers":[{"name":"x"},{"name":"weight"},{"name":"scales"},{"name":"out"},{"name":"scratch"}],
                                "scalars":[{"type":"int32"}],"scratch_bytes_at_capacity":{"scratch":256},
                                "geometry":{"input_features":k,"output_features":n,"output_dtype":output.torch_dtype(),
                                    "max_rows":stage,"decode_rows":64,"scale_block":128,"storage":"row_major_e4m3",
                                    "reduction":"canonical_fp8_gemv64_w8a16"}})
                        } else {
                            json!({"name":output.program_name(k,n),"capacity_rows":stage,
                                "pointers":[{"name":"x"},{"name":"w"},{"name":"out"}],"scalars":[{"type":"int32"}],
                                "scratch_bytes_at_capacity":{},"geometry":{"width":k,"outputs":n,
                                    "output_dtype":output.torch_dtype(),"reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]}})
                        };
                        programs.insert(entry["name"].as_str().unwrap().to_owned(), entry);
                    }
                }
            }
        }
    } }
    for (prefix, ranks) in [("glm", 1), ("glm2", 2)] {
        for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
            let name = format!("{prefix}_stage_swiglu_i{inter}");
            programs.insert(name.clone(), json!({"name":name}));
        }
        for cap in ["m64", "m4096"] { for stage in ["rank_pack", "absorb_bf16", "query_rope", "values_bf16",
            "absorb_bf16_context", "query_rope_context"] {
            let name = format!("{prefix}_stage_{stage}_{cap}");
            programs.insert(name.clone(), json!({"name":name}));
        } }
    }
    if cfg.variant.ml4().is_some() {
        // export_b12x_dsv4_aot --geometry ml4: whole-attention stages and their
        // 32-head share under a head split (`ml42_*`).
        let split = cfg.split_program_family().context("Mistral Large 4 head split family")?;
        let mut names = vec!["ml4_index_kw".to_string(), "ml4_norm".into(), "ml4_router_scores".into(),
            "ml4_expert_input_quant".into(), "ml4_index_topk_decode_m64".into(), "ml4_index_topk_prefill_m4096".into(),
            "ml4_sparse_mla_decode_m64".into(), "ml4_sparse_mla_nope_decode_m64".into(),
            "ml4_sparse_mla_prefill_m4096".into(), "ml4_sparse_mla_nope_prefill_m4096".into()];
        for ranks in [1, 2] {
            for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
                names.push(format!("ml4_swiglu_i{inter}"));
            }
        }
        for cap in ["m64", "m4096"] {
            names.extend([format!("ml4_values_{cap}"), format!("ml4_index_query_scale_{cap}"),
                format!("ml4_index_layer_norm_{cap}"), format!("ml4_index_q_{cap}"), format!("{split}_values_{cap}")]);
            for tag in ["", "_nope"] {
                for stage in ["query_scale", "rank_pack", "absorb", "index_post"] {
                    names.push(format!("ml4_{stage}{tag}_{cap}"));
                }
                names.extend([format!("{split}_query_scale{tag}_{cap}"), format!("{split}_absorb{tag}_{cap}")]);
            }
        }
        for name in names { programs.insert(name.clone(), json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}})); }
    }
    Ok(json!({"families":{"dense_trellis_k6":{"abi_version":1,
        "row_policies":policies.into_values().collect::<Vec<_>>()}},"programs":programs.into_values().collect::<Vec<_>>()}))
}


/// GLM 5.3 Flash's config with `layers` layers (KDA / MLA alternating, the
/// first dense).
pub fn glm5_flash_config(layers: usize) -> Value {
    json!({
        "architectures": ["Glm5NextForConditionalGeneration"], "model_type": "glm5_next",
        "quantization_config": FP8_BLOCK.clone(), "text_config": {
            "model_type": "glm5_next_text", "vocab_size": 64, "hidden_size": 4096, "num_hidden_layers": layers,
            "max_position_embeddings": 1048576,
            "layer_types": (0..layers).map(|l| if l % 2 == 1 { "deepseek_sparse_attention" } else { "linear_attention" })
                .collect::<Vec<_>>(),
            "mlp_layer_types": (0..layers).map(|l| if l == 0 { "dense" } else { "sparse" }).collect::<Vec<_>>(),
            "intermediate_size": 12288, "n_routed_experts": 288, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "rms_norm_eps": 1e-5,
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "mla_use_nope": true, "qk_rope_head_dim": 0,
            "num_attention_heads": 64, "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256,
            "v_head_dim": 256, "index_topk": 2048, "index_kpool": 4, "index_kpool_always_select_tail": true,
            "eos_token_id": [154820],
            "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
                                   "gate_lower_bound": -5.0}}
    })
}

/// Complete bundled GLM Flash tower headers for cross-crate admission tests.
pub fn glm5_flash_vision_tensors() -> Vec<Tensor> {
    super::families::glm::glm_flash_vision_tensors().into_iter()
        .map(|(name, shape)| t(format!("model.visual.{name}"), "BF16", &shape)).collect()
}

/// Minimal executable FP8 Flash package and step exports for admission fixtures.
pub fn write_glm5_flash_workspaces(root: &Path) -> std::path::PathBuf {
    let share = root.join("share");
    let package = root.join("lib/fp8/fp8-glmf");
    fs::create_dir_all(&share).unwrap();
    fs::create_dir_all(&package).unwrap();
    let layout = json!({"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":4096}]});
    fs::write(package.join("manifest.json"), json!({"layouts":{"tp1":layout,"tp2":layout}}).to_string()).unwrap();
    let programs: Vec<_> = ["mhc_post_pre", "kda", "kda_s16", "kda_s16t", "kda_w8",
        "kda_w8_s16", "kda_w8_s16t", "mla_producer", "o", "ffn_i2048",
        "ffn_i12288", "index_producer"].into_iter().flat_map(|name|
            ["m64", "m4096"].map(move |cap| format!("glmf_{name}_{cap}")))
        .chain(["glmf_mhc_pre", "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_prefill_m4096",
            "glmf_index_topk_decode_m64", "glmf_index_topk_prefill_m4096",
            "glmf2_kda_w8_norm_m64", "glmf2_kda_output_rows_m64",
            "glmf2_kda_w8_norm_m4096", "glmf2_kda_output_rows_m4096",
            "glmf2_kda_w8_norm_expanded_m4096", "glmf2_kda_output_rows_expanded_m4096",
            "glmf2_kda_w8_m64", "glmf2_kda_w8_m4096",
            "glmf2_kda_w8_expanded_m4096"].map(str::to_string))
        .map(|name| json!({"name":name,"scratch_bytes_at_capacity":{"scratch":4096}})).collect();
    let path = share.join("PROGRAMS.json");
    fs::write(&path, json!({"capacities":{"max_context":131072},"programs":programs}).to_string()).unwrap();
    path
}

/// Complete coordinator headers plus one expert per routed layer; payloads stay sparse.
pub fn glm5_flash_tensors(config: &Value) -> Vec<Tensor> {
    use crate::families::glm5_flash::{GlmNextAttention, GlmNextConfig};
    let cfg = GlmNextConfig::from_hf(config).unwrap();
    let h = cfg.hidden;
    let mut out = vec![t("model.language_model.embed_tokens.weight", "BF16", &[cfg.vocab_size, h]),
        t("model.language_model.norm.weight", "BF16", &[h]), t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
    for layer in 0..cfg.layers {
        let p = format!("model.language_model.layers.{layer}");
        for site in ["attn", "ffn"] { for suffix in ["fn", "scale", "base"] {
            out.push(t(format!("{p}.hc_{site}_{suffix}"), "F32", &[4]));
        } }
        for norm in ["input_layernorm", "post_attention_layernorm"] { out.push(t(format!("{p}.{norm}.weight"), "BF16", &[h])); }
        let a = format!("{p}.self_attn");
        if cfg.attention[layer] == GlmNextAttention::Kda {
            for proj in ["q_proj", "k_proj", "v_proj", "f_a_proj", "g_a_proj", "b_proj", "o_proj", "f_b_proj", "g_b_proj"] {
                out.push(t(format!("{a}.{proj}.weight"), "BF16", &[h, h]));
            }
            for proj in ["q", "k", "v"] { out.push(t(format!("{a}.{proj}_conv1d.weight"), "F32", &[h, 4])); }
            for suffix in ["A_log", "dt_bias"] { out.push(t(format!("{a}.{suffix}"), "F32", &[cfg.kda_heads])); }
            out.push(t(format!("{a}.o_norm.weight"), "BF16", &[cfg.kda_head_dim]));
        } else {
            for suffix in ["q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.wq_b.weight", "indexer.wk.weight", "indexer.weights_proj.weight", "indexer.index_kpool_compress_gate", "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.index_kpool_compress_ape"] {
                out.push(t(format!("{a}.{suffix}"), "BF16", &[128]));
            }
            for (proj, n, k) in [("q_a_proj", cfg.q_lora_rank, h), ("kv_a_proj_with_mqa", cfg.kv_lora_rank, h),
                ("q_b_proj", cfg.heads * cfg.qk_nope_dim, cfg.q_lora_rank), ("o_proj", h, cfg.heads * cfg.v_head_dim)] {
                out.extend(fp8(&format!("{a}.{proj}"), n, k, None));
            }
        }
        let mlp = if cfg.dense[layer] { format!("{p}.mlp") } else { format!("{p}.mlp.shared_experts") };
        let width = if cfg.dense[layer] { cfg.dense_intermediate } else { cfg.moe_intermediate };
        for proj in ["gate_proj", "up_proj"] { out.extend(fp8(&format!("{mlp}.{proj}"), width, h, None)); }
        out.extend(fp8(&format!("{mlp}.down_proj"), h, width, None));
        if !cfg.dense[layer] {
            out.push(t(format!("{p}.mlp.gate.weight"), "BF16", &[cfg.experts, h]));
            out.push(t(format!("{p}.mlp.gate.e_score_correction_bias"), "F32", &[cfg.experts]));
            for proj in ["gate_proj", "up_proj"] { out.extend(fp8(&format!("{p}.mlp.experts.0.{proj}"), cfg.moe_intermediate, h, None)); }
            out.extend(fp8(&format!("{p}.mlp.experts.0.down_proj"), h, cfg.moe_intermediate, None));
        }
    }
    out
}

/// Qwen 3.8 Flash Next's config with `layers` layers (every fourth full attention).
pub fn qwen4_config(layers: usize) -> Value {
    json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
        "quantization_config": exl3_compact(4), "text_config": {
            "model_type": "qwen4_exp_text", "vocab_size": 64, "hidden_size": 2560, "num_hidden_layers": layers,
            "max_position_embeddings": 262144,
            "layer_types": (0..layers).map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
                .collect::<Vec<_>>(),
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640, "rms_norm_eps": 1e-6, "hc_count": 4, "hc_lowrank": 320,
            "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4, "eos_token_id": 248044, "output_gate_type": "sigmoid",
            "mtp_num_hidden_layers": 0}
    })
}

/// Qwen's coordinator headers for `layers` target layers (and one native MTP
/// layer with `mtp`): the HF source tensors the serve-qwen4 loader reads, at
/// their real shapes, so a fixture's plan charges the loader's own arena
/// layouts (`weight_layout::coordinator_arenas`) and its resident inventory.
pub fn qwen4_coordinator(config: &Value, mtp: bool) -> Vec<Tensor> {
    use crate::families::qwen4::{Qwen4Attention, Qwen4Config};
    let cfg = Qwen4Config::from_hf(config).unwrap();
    let h = cfg.hidden;
    // The stream width hyper-connections mix over, and their low rank.
    let (stream, rank) = (cfg.hc_width(), cfg.hc_lowrank);
    let lm = "model.language_model";
    let mut out = vec![t(format!("{lm}.embed_tokens.weight"), "BF16", &[cfg.vocab_size, h]),
        t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
    // A hyper-connection site, at the installed checkpoint's shapes: norm over
    // the stream, low-rank down (row-joined with the block injection), up.
    let hyper = |out: &mut Vec<Tensor>, p: &str, inject: bool| {
        out.extend([t(format!("{p}.hc_norm.weight"), "BF16", &[stream]),
            t(format!("{p}.input_mix_weight_down.weight"), "BF16", &[rank, stream]),
            t(format!("{p}.input_mix_weight_up.weight"), "BF16", &[stream, rank])]);
        if inject { out.push(t(format!("{p}.block_inject_weight.weight"), "BF16", &[cfg.hc_count, stream])); }
    };
    let layer = |out: &mut Vec<Tensor>, p: String, attention: Qwen4Attention, ple: bool| {
        hyper(out, &format!("{p}.attn_hyper_connection"), true);
        hyper(out, &format!("{p}.mlp_hyper_connection"), true);
        match attention {
            Qwen4Attention::Gdn => {
                let a = format!("{p}.linear_attn");
                // [q; k; v] conv channels, then z, b and a: rows sum to layer_projections' w_in.
                out.extend([t(format!("{a}.in_proj_qkv.weight"), "BF16", &[cfg.gdn_conv_width(), h]),
                    t(format!("{a}.in_proj_z.weight"), "BF16", &[cfg.gdn_value_width(), h]),
                    t(format!("{a}.in_proj_b.weight"), "BF16", &[cfg.gdn_value_heads, h]),
                    t(format!("{a}.in_proj_a.weight"), "BF16", &[cfg.gdn_value_heads, h]),
                    t(format!("{a}.out_proj.weight"), "BF16", &[h, cfg.gdn_value_width()]),
                    t(format!("{a}.conv1d.weight"), "BF16", &[cfg.gdn_conv_width(), 1, cfg.conv_kernel]),
                    t(format!("{a}.A_log"), "BF16", &[cfg.gdn_value_heads]),
                    t(format!("{a}.dt_bias"), "BF16", &[cfg.gdn_value_heads]),
                    t(format!("{a}.norm.weight"), "BF16", &[cfg.gdn_head_dim])]);
            }
            Qwen4Attention::Full => {
                let a = format!("{p}.self_attn");
                let (hd, ihd) = (cfg.head_dim, cfg.index_head_dim);
                // Gated q, k, v and the indexer q/k: rows sum to layer_projections' w_in.
                out.extend([t(format!("{a}.q_proj.weight"), "BF16", &[2 * cfg.heads * hd, h]),
                    t(format!("{a}.k_proj.weight"), "BF16", &[cfg.kv_heads * hd, h]),
                    t(format!("{a}.v_proj.weight"), "BF16", &[cfg.kv_heads * hd, h]),
                    t(format!("{a}.indexer.index_qk_proj.weight"), "BF16", &[(cfg.index_heads + 1) * ihd, h]),
                    t(format!("{a}.o_proj.weight"), "BF16", &[h, cfg.heads * hd]),
                    t(format!("{a}.q_norm.weight"), "BF16", &[hd]),
                    t(format!("{a}.k_norm.weight"), "BF16", &[hd]),
                    t(format!("{a}.indexer.q_layernorm.weight"), "BF16", &[ihd]),
                    t(format!("{a}.indexer.k_layernorm.weight"), "BF16", &[ihd])]);
            }
        }
        let s = cfg.shared_intermediate;
        out.extend([t(format!("{p}.mlp.gate.weight"), "BF16", &[cfg.experts, h]),
            t(format!("{p}.mlp.shared_expert.gate_proj.weight"), "BF16", &[s, h]),
            t(format!("{p}.mlp.shared_expert.up_proj.weight"), "BF16", &[s, h]),
            t(format!("{p}.mlp.shared_expert_gate.weight"), "BF16", &[1, h]),
            t(format!("{p}.mlp.shared_expert.down_proj.weight"), "BF16", &[h, s])]);
        if ple {
            // Installed shapes: key/norms/conv over the stream, value over hidden;
            // key and value share columns, as their row concatenation requires.
            let e = format!("{p}.ple");
            out.extend([t(format!("{e}.key_proj.weight"), "BF16", &[stream, h]),
                t(format!("{e}.value_proj.weight"), "BF16", &[h, h]),
                t(format!("{e}.norm_key.weight"), "BF16", &[stream]),
                t(format!("{e}.norm_query.weight"), "BF16", &[stream]),
                t(format!("{e}.norm_conv.weight"), "BF16", &[stream]),
                t(format!("{e}.conv1d.weight"), "BF16", &[stream, 1, cfg.conv_kernel])]);
        }
    };
    hyper(&mut out, &format!("{lm}.hyper_connection_mixer"), false);
    for l in 0..cfg.layers {
        layer(&mut out, format!("{lm}.layers.{l}"), cfg.attention[l], cfg.ple_layers.contains(&l));
    }
    if mtp {
        layer(&mut out, "mtp.layers.0".into(), Qwen4Attention::Full, false);
        hyper(&mut out, "mtp.hyper_connection_mixer", false);
        out.extend([t("mtp.pre_fc_norm_hidden.weight", "BF16", &[cfg.hc_width()]),
            t("mtp.pre_fc_norm_embedding.weight", "BF16", &[h]),
            t("mtp.fc_hidden.weight", "BF16", &[h, h]),
            t("mtp.fc_embedding.weight", "BF16", &[h, h])]);
    }
    out
}

/// TP1 EXL3 capacity manifests in the installed lib tree; returns PROGRAMS.json.
pub fn write_qwen4_exl3_capacities(dir: &Path, tiers: &str) -> std::path::PathBuf {
    let share = dir.join("share");
    for capacity in crate::placement::inventory::exl3_capacities(4096) {
        let path = dir.join("lib/exl3").join(format!("exl3-qwen4-k{tiers}")).join(format!("rtx-tp1/m{capacity}"));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
            "capacity": capacity, "hidden": 2560, "experts": 512, "intermediate": 640, "top_k": 10,
            "output_dtype": "fp32", "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 8, "zero_on_create": false}}
        })).unwrap()).unwrap();
    }
    let programs = share.join("PROGRAMS.json");
    fs::create_dir_all(&share).unwrap();
    fs::write(&programs, b"{}").unwrap();
    programs
}

/// The coordinator EXL3 capacity manifests Muse onboarding reads (rtx-tp1 and
/// rtx-tp2 of `exl3-muse-k45`, F32 out) under `share/exl3`, beside a
/// PROGRAMS.json the fixture writes too; returns that PROGRAMS.json.
pub fn write_muse_exl3_capacities(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    for (layout, intermediate) in [("rtx-tp1", 4096), ("rtx-tp2", 2048)] {
        for capacity in crate::placement::inventory::exl3_capacities(4096) {
            let path = share.join("exl3/exl3-muse-k45").join(format!("{layout}/m{capacity}"));
            fs::create_dir_all(&path).unwrap();
            fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
                "capacity": capacity, "hidden": 4096, "experts": 256, "intermediate": intermediate, "top_k": 8,
                "bits": [4, 5], "output_dtype": "fp32", "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32},
                "buffers": {"scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 4096 * 8,
                    "zero_on_create": false}}
            })).unwrap()).unwrap();
        }
    }
    let programs = share.join("PROGRAMS.json");
    if !programs.exists() { fs::write(&programs, b"{}").unwrap(); }
    programs
}

/// Every Qwen routed expert of every layer as complete EXL3 projections at
/// `bits`, a BF16 router per layer, and the storage map.
pub fn qwen4_exl3(layers: usize, bits: usize) -> (Vec<Tensor>, Value) {
    let mut out = Vec::new();
    let mut projections = Vec::new();
    for layer in 0..layers {
        out.push(t(format!("model.language_model.layers.{layer}.mlp.gate.weight"), "BF16", &[512, 2560]));
        for expert in 0..512 {
            for (proj, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}");
                out.extend(exl3(&name, n, k, bits));
                projections.push((name, bits, k, n));
            }
        }
    }
    (out, exl3_manifest(&exl3_compact(bits), &projections))
}

/// HF block-FP8 quantization (`quant_method: fp8`, 128x128 blocks).
pub static FP8_BLOCK: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    json!({"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]})
});

/// The compact `quantization_config` of a GPTQModel EXL3 publication.
pub fn exl3_compact(bits: usize) -> Value {
    json!({"bits": bits as f64, "checkpoint_format": "exl3", "codebook": "mcg", "desc_act": false, "format": "exl3",
           "group_size": -1, "method": "exl3", "out_scales": "auto", "pack_dtype": "int32", "quant_method": "exl3"})
}

/// `quantize_config.json`: the compact fields plus the storage map of every
/// projection (name, bits, input K, output N).
pub fn exl3_manifest(compact: &Value, projections: &[(String, usize, usize, usize)]) -> Value {
    let marker = compact["codebook"].as_str().unwrap_or("mcg");
    let mut manifest = compact.clone();
    let storage: serde_json::Map<String, Value> = projections
        .iter()
        .map(|(name, bits, k, n)| {
            // FITQ t2p5 (#631, width key 25) declares 2.5 over its 40-int16 tile.
            let bits_per_weight = if *bits == crate::formats::exl3_storage::FITQ_T2P5 {
                json!(crate::formats::exl3_storage::bits_per_weight(*bits))
            } else { json!(bits) };
            let mut entry = json!({"quant_format": "exl3", "bits_per_weight": bits_per_weight, "stored_tensors": {
                format!("{name}.trellis"): {"torch_dtype": "int16", "shape": [k / 16, n / 16,
                    crate::formats::exl3_storage::trellis_width(*bits)]},
                format!("{name}.suh"): {"torch_dtype": "float16", "shape": [k]},
                format!("{name}.svh"): {"torch_dtype": "float16", "shape": [n]},
                format!("{name}.{marker}"): {"torch_dtype": "int32", "shape": []}}});
            // FITQ entries name their width's code and store the per-output row scale.
            if marker == "fitq" {
                entry["codebook"] = json!(crate::Exl3Codebook::Fitq.native_name(*bits));
                entry["stored_tensors"][format!("{name}.fitq_srow")] = json!({"torch_dtype": "float16", "shape": [n]});
            }
            (name.clone(), entry)
        })
        .collect();
    manifest["tensor_storage"] = Value::Object(storage);
    manifest
}

pub fn write_quantize_config(dir: &Path, manifest: &Value) {
    fs::write(dir.join("quantize_config.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
}

pub fn write_v4_snapshot(path: &Path) {
    write_v4_snapshot_with_dspark(path, 0);
}

pub fn write_v4_snapshot_with_dspark(path: &Path, stages: usize) {
    write_v4_snapshot_format(path, stages, false, false);
}

pub fn write_v4_pro_exl3_snapshot(path: &Path) {
    write_v4_snapshot_format(path, 0, true, true);
}

pub fn write_v4_pro_mxfp4_snapshot(path: &Path) {
    write_v4_snapshot_format(path, 0, true, false);
}

fn write_v4_snapshot_format(path: &Path, stages: usize, pro: bool, exl3_experts: bool) {
    // serve-dsv4 reads inference/config.json when the snapshot has one; so does the plan.
    let mut hf = json!({"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "max_position_embeddings": 1048576});
    let mut ratios = vec![0, 0];
    ratios.extend([4, 128, 4]);
    let mut args = json!({
        "vocab_size": 64, "dim": 4096, "moe_inter_dim": 2048, "n_layers": 4, "n_hash_layers": 1, "n_heads": 64,
        "n_routed_experts": 256, "n_shared_experts": 1, "n_activated_experts": 6, "score_func": "sqrtsoftplus",
        "route_scale": 1.5, "swiglu_limit": 10.0, "q_lora_rank": 1024, "head_dim": 512, "rope_head_dim": 64,
        "o_groups": 8, "o_lora_rank": 1024, "window_size": 128, "original_seq_len": 65536, "rope_theta": 10000,
        "rope_factor": 16, "beta_fast": 32, "beta_slow": 1, "index_n_heads": 64, "index_head_dim": 128,
        "index_topk": 512, "hc_mult": 4, "hc_sinkhorn_iters": 20, "compress_rope_theta": 160000,
        "compress_ratios": ratios[1..].to_vec(), "dspark_block_size": if stages > 0 { 5 } else { 0 },
        "dspark_target_layer_ids": [1, 2, 3], "dspark_markov_rank": 256
    });
    if pro {
        args["dim"] = json!(7168);
        args["moe_inter_dim"] = json!(3072);
        args["n_routed_experts"] = json!(384);
    }
    if exl3_experts { hf["quantization_config"] = exl3_compact(2); }
    let cfg = crate::families::deepseek_v4::DeepseekV4Config::from_model_args(&args, stages).unwrap();
    let mut tensors = vec![t("embed.weight", "BF16", &[cfg.vocab_size, cfg.dim]),
        t("head.weight", "BF16", &[cfg.vocab_size, cfg.dim]),
        t("hc_head_fn", "F32", &[4, 4 * cfg.dim]), t("hc_head_scale", "F32", &[1]),
        t("hc_head_base", "F32", &[4]), t("norm.weight", "BF16", &[cfg.dim])];
    for layer in 0..cfg.n_layers {
        tensors.extend(v4_block(&cfg, &format!("layers.{layer}"), cfg.compress_ratios[layer], cfg.is_hash_layer(layer)));
    }
    for stage in 0..stages { tensors.extend(v4_block(&cfg, &format!("mtp.{stage}"), 0, false)); }
    if stages > 0 {
        let last = stages - 1;
        tensors.extend([
            t("mtp.0.main_proj.weight", "F8_E4M3", &[cfg.dim, 3 * cfg.dim]),
            t("mtp.0.main_proj.scale", "F8_E8M0", &[cfg.dim / 128, 3 * cfg.dim / 128]),
            t("mtp.0.main_norm.weight", "BF16", &[cfg.dim]),
            t(format!("mtp.{last}.hc_head_fn"), "F32", &[4, 4 * cfg.dim]),
            t(format!("mtp.{last}.hc_head_scale"), "F32", &[1]),
            t(format!("mtp.{last}.hc_head_base"), "F32", &[4]),
            t(format!("mtp.{last}.norm.weight"), "BF16", &[cfg.dim]),
            t(format!("mtp.{last}.markov_head.markov_w1.weight"), "BF16", &[cfg.vocab_size, 256]),
            t(format!("mtp.{last}.markov_head.markov_w2.weight"), "BF16", &[cfg.vocab_size, 256]),
        ]);
    }
    for layer in 0..4 {
        for expert in 0..cfg.n_routed_experts {
            for (projection, rows, cols) in [("w1", cfg.moe_inter_dim, cfg.dim),
                ("w2", cfg.dim, cfg.moe_inter_dim), ("w3", cfg.moe_inter_dim, cfg.dim)] {
                let name = format!("layers.{layer}.ffn.experts.{expert}.{projection}");
                if exl3_experts {
                    tensors.extend(exl3(&name, rows, cols, 2));
                } else {
                    tensors.push(t(format!("{name}.weight"), "I8", &[rows, cols / 2]));
                    tensors.push(t(format!("{name}.scale"), "F8_E8M0", &[rows, cols / 32]));
                }
            }
        }
    }
    for stage in 0..stages {
        for expert in 0..256 {
            for (projection, rows, cols) in [("w1", 2048, 4096), ("w2", 4096, 2048), ("w3", 2048, 4096)] {
                let name = format!("mtp.{stage}.ffn.experts.{expert}.{projection}");
                tensors.push(t(format!("{name}.weight"), "I8", &[rows, cols / 2]));
                tensors.push(t(format!("{name}.scale"), "F8_E8M0", &[rows, cols / 32]));
            }
        }
    }
    write_snapshot(path, &hf, &tensors, None);
    std::fs::create_dir_all(path.join("inference")).unwrap();
    std::fs::write(path.join("inference/config.json"), serde_json::to_vec(&args).unwrap()).unwrap();
    if !exl3_experts {
        std::fs::create_dir_all(path.join("share")).unwrap();
        std::fs::write(path.join("share/PROGRAMS.json"), serde_json::to_vec(&json!({
            "programs":native_segment_programs()})).unwrap()).unwrap();
    }
}

/// Complete native coordinator operands; routed experts are added separately.
fn v4_block(cfg: &crate::families::deepseek_v4::DeepseekV4Config, prefix: &str, ratio: usize, hash: bool)
    -> Vec<Tensor> {
    let (h, q, heads, groups, rank, inter) =
        (cfg.dim, cfg.q_lora_rank, cfg.n_heads, cfg.o_groups, cfg.o_lora_rank, cfg.moe_inter_dim);
    let mut out = Vec::new();
    for site in ["attn", "ffn"] {
        out.extend([t(format!("{prefix}.hc_{site}_fn"), "F32", &[24, 4 * h]),
            t(format!("{prefix}.hc_{site}_scale"), "F32", &[3]),
            t(format!("{prefix}.hc_{site}_base"), "F32", &[24]),
            t(format!("{prefix}.{site}_norm.weight"), "BF16", &[h])]);
    }
    for (name, n, k) in [("attn.wq_a", q, h), ("attn.wkv", 512, h), ("attn.wq_b", heads * 512, q),
        ("attn.wo_a", groups * rank, heads * 512 / groups), ("attn.wo_b", h, groups * rank),
        ("ffn.shared_experts.w1", inter, h), ("ffn.shared_experts.w3", inter, h),
        ("ffn.shared_experts.w2", h, inter)] {
        out.extend([t(format!("{prefix}.{name}.weight"), "F8_E4M3", &[n, k]),
            t(format!("{prefix}.{name}.scale"), "F8_E8M0", &[n / 128, k / 128])]);
    }
    out.extend([t(format!("{prefix}.attn.q_norm.weight"), "BF16", &[q]),
        t(format!("{prefix}.attn.kv_norm.weight"), "BF16", &[512]),
        t(format!("{prefix}.attn.attn_sink"), "F32", &[heads]),
        t(format!("{prefix}.ffn.gate.weight"), "BF16", &[cfg.n_routed_experts, h])]);
    out.push(if hash { t(format!("{prefix}.ffn.gate.tid2eid"), "I64", &[cfg.vocab_size, cfg.n_activated_experts]) }
        else { t(format!("{prefix}.ffn.gate.bias"), "F32", &[cfg.n_routed_experts]) });
    if ratio > 0 {
        let width = if ratio == 4 { 1024 } else { 512 };
        for projection in ["wkv", "wgate"] {
            out.push(t(format!("{prefix}.attn.compressor.{projection}.weight"), "BF16", &[width, h]));
        }
        out.extend([t(format!("{prefix}.attn.compressor.ape"), "F32", &[ratio, width]),
            t(format!("{prefix}.attn.compressor.norm.weight"), "BF16", &[512])]);
    }
    if ratio == 4 {
        for projection in ["wkv", "wgate"] {
            out.push(t(format!("{prefix}.attn.indexer.compressor.{projection}.weight"), "BF16", &[256, h]));
        }
        let n = cfg.index_n_heads * cfg.index_head_dim;
        out.extend([t(format!("{prefix}.attn.indexer.compressor.ape"), "F32", &[4, 256]),
            t(format!("{prefix}.attn.indexer.compressor.norm.weight"), "BF16", &[cfg.index_head_dim]),
            t(format!("{prefix}.attn.indexer.wq_b.weight"), "F8_E4M3", &[n, q]),
            t(format!("{prefix}.attn.indexer.wq_b.scale"), "F8_E8M0", &[n / 128, q / 128]),
            t(format!("{prefix}.attn.indexer.weights_proj.weight"), "BF16", &[cfg.index_n_heads, h])]);
    }
    out
}

/// The fixed official V4.1 header contract over sparse payloads, split into its
/// 48 required shard names. This never reads HF_HOME or allocates tensor data.
pub fn write_v41_snapshot(dir: &Path) {
    write_v41_snapshot_format(dir, false, None);
}

/// ModelOpt's calibrated W4A4 expert headers with the official non-expert tensors.
pub fn write_v41_nvfp4_snapshot(dir: &Path) {
    write_v41_snapshot_format(dir, true, None);
}

/// Raw routed-only EXL3 publication, with source-precision draft experts.
pub fn write_v41_exl3_snapshot(dir: &Path, bits: usize) {
    assert!((2..=5).contains(&bits));
    write_v41_snapshot_format(dir, false, Some(bits));
}

/// Manifest-only native segment inventory for synthetic planner snapshots.
pub fn native_segment_programs() -> Vec<Value> {
    let mut segment_programs = Vec::new();
    for (family, geometry) in [("v41", cuteafd_core::ExpertGeometry::DEEPSEEK_V41),
        ("dsv4f", cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH), ("dsv4p", cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO)] {
        let mut widths = std::collections::BTreeSet::new();
        for world in 2..=8 {
            widths.extend(cuteafd_core::tp_units::native_spark_artifacts(geometry.hidden as usize,
                geometry.intermediate as usize, world).unwrap().into_iter().map(|a| a.logical));
        }
        for width in widths {
            segment_programs.push(json!({"name":format!("native_experts_{family}_w{width}_segments"),
                "capacity_rows":8192,"pointers":[],"scalars":[{"type":"int32"}],
                "geometry":{"max_rows":8192,"row_addresses":true,"hidden":geometry.hidden,
                    "intermediate":width,"experts":geometry.experts,"topk":geometry.topk},
                "scratch_bytes_at_capacity":{"meta":4096,"pair_row":196608,"pair_pos":196608,
                    "act":width*128,"grouped_routing":196608,"grouped_route":196608,
                    "partial":8192u64*u64::from(geometry.topk)*u64::from(geometry.hidden)*4}}));
        }
    }
    segment_programs
}

pub fn append_native_segment_programs(manifest: &mut Value) {
    let object = manifest.as_object_mut().expect("fixture manifest object");
    let programs = object.entry("programs").or_insert_with(|| json!([])).as_array_mut().unwrap();
    for entry in native_segment_programs() {
        if !programs.iter().any(|old| old["name"] == entry["name"]) { programs.push(entry); }
    }
}

/// Bounded synthetic published allocation inputs, not performance estimates.
pub fn write_v41_workspaces(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    fs::create_dir_all(share.join("V41_EXPERT_WORKSPACES")).unwrap();
    let programs = share.join("PROGRAMS.json");
    fs::write(&programs, serde_json::to_vec(&json!({"programs":native_segment_programs()})).unwrap()).unwrap();
    for ranks in [1, 2] {
        let role = if ranks == 1 { "rtx_backbone" } else { "rtx_tp2" };
        for format in ["mxfp4", "nvfp4"] {
            let manifest = json!({"role":role, "decode_capacities":[1,16,64], "geometry":{"hidden":5120,
                "intermediate":2304/ranks,"kernel_intermediate":2304/ranks,
                "experts":384,"topk":6}, "variants":([1,16,64,256,1024,4096].map(|c|
                    json!({"capacity_rows":c,"core_scratch_nbytes":if c==16 {99999}else{c*7}})))});
            fs::write(share.join("V41_EXPERT_WORKSPACES").join(format!("{format}_{role}.json")),
                serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
    }
    let matrices = [(5120,1152),(1152,5120),(5120,1280),(1280,32768),
        (32768,8192),(8192,5120),(5120,2304),(2304,5120),(5120,512),
        (1280,4096),(6144,25600),(15360,5120)];
    let mut variants = Vec::new();
    for (k, n) in matrices {
        let narrow = k == 5120 && matches!(n, 1280 | 512);
        for c in [1,16,64,80,256,1024,4096] {
            let single_decode = narrow && matches!(c, 1 | 16 | 80);
            variants.push(json!({"capacity":c,"input_dim":k,
                "output_dim":n,"label":format!("matrix_{k}_{n}_m{c}"),"scratch_bytes":c+1,
                "expected_m":if single_decode || (!narrow && c<=80) {16} else {c},
                "split_k_slices":if single_decode {4} else {1},
                "all_rows":single_decode || (!narrow && c<=80), "decode_only":false}));
            if narrow && matches!(c, 64 | 256) {
                variants.push(json!({"capacity":c,"input_dim":k,
                    "output_dim":n,"label":format!("matrix_{k}_{n}_m{c}_decode"),"scratch_bytes":c+257,
                    "expected_m":16,"split_k_slices":4,"all_rows":true,"decode_only":true}));
            }
        }
    }
    fs::write(share.join("V41_FP8_AOT.json"), serde_json::to_vec(&json!({"variants":variants})).unwrap()).unwrap();
    fs::write(share.join("V41_EXPERT_AOT.json"), serde_json::to_vec(&json!({
        "role":"coordinator","input_format":"bf16","geometry":{"hidden":5120,
            "intermediate":2304,"kernel_intermediate":2304,"experts":128,"topk":3},
        "variants":([16,40,80,256].map(|c|json!({"capacity_rows":c,"core_scratch_nbytes":c*7})))
    })).unwrap()).unwrap();
    programs
}

fn write_v41_snapshot_format(dir: &Path, nvfp4: bool, exl3_bits: Option<usize>) {
    let key = format!("v41-headers-v1-{nvfp4}-{exl3_bits:?}");
    header_templates::snapshot(dir, &key, |root| write_v41_snapshot_uncached(root, nvfp4, exl3_bits));
}

fn write_v41_snapshot_uncached(dir: &Path, nvfp4: bool, exl3_bits: Option<usize>) {
    let mut config: Value = serde_json::from_str(include_str!(
        "../families/deepseek_v41/official-v41-config.json")).unwrap();
    if nvfp4 {
        let layers: serde_json::Map<String, Value> = (0..40).map(|layer|
            (format!("layers.{layer}.ffn.experts"), json!({"group_size":16,"quant_algo":"NVFP4"}))).collect();
        config["quantization_config"] = json!({
            "quant_method":"fp8", "quant_algo":"MIXED_PRECISION", "moe_quant_algo":"NVFP4",
            "expert_dtype":"fp4", "activation_scheme":"dynamic", "group_size":16,
            "scale_fmt":"ue8m0", "weight_block_size":[32,32], "kv_cache_quant_algo":null,
            "ignore":["*.attn.*","*.ffn.shared_experts.*","head","mtp.*"],
            "producer":{"name":"modelopt","version":"fixture"}, "quantized_layers":layers,
            "config_groups":{"group_0":{"targets":["Linear"],
                "weights":{"dynamic":false,"group_size":16,"num_bits":4,"type":"float"},
                "input_activations":{"dynamic":false,"group_size":16,"num_bits":4,"type":"float"}}}
        });
    }
    if let Some(bits) = exl3_bits {
        let native = config["quantization_config"].clone();
        config["quantization_config"] = json!({"quant_method":"exl3","bits":bits,
            "codebook":"mcg","mtp_experts":"source","mtp_experts_start_layer":40,
            "weight_block_size":[32,32],"non_routed_quantization":{
                "quant_method":"deepseek_v4_fp8","fmt":"e4m3",
                "activation_scheme":native["activation_scheme"],"scale_fmt":native["scale_fmt"],
                "weight_block_size":native["weight_block_size"],"expert_dtype":"fp4"}});
    }
    let templates: Vec<Value> = serde_json::from_str(include_str!(
        "../families/deepseek_v41/official-v41-tensors.json")).unwrap();
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let mut shards: Vec<Vec<Tensor>> = vec![vec![]; 48];
    let mut weight_map = serde_json::Map::new();
    let mut index = 0;
    for template in templates {
        let mut names = vec![template["pattern"].as_str().unwrap().to_owned()];
        for axis in template["axes"].as_array().unwrap() {
            names = names.into_iter().flat_map(|name| axis.as_array().unwrap().iter()
                .map(move |i| name.replacen("{}", &i.to_string(), 1))).collect();
        }
        let dtype = match template["dtype"].as_str().unwrap() {
            "BF16" => "BF16", "F32" => "F32", "I8" => "I8",
            "F8_E4M3" => "F8_E4M3", "F8_E8M0" => "F8_E8M0",
            other => panic!("unexpected official dtype {other}"),
        };
        let shape = template["shape"].as_array().unwrap().iter()
            .map(|n| n.as_u64().unwrap() as usize).collect::<Vec<_>>();
        for name in names {
            let tensors = if let Some(bits) = exl3_bits.filter(|_| name.starts_with("layers.") && name.contains(".ffn.experts.")) {
                if name.ends_with(".scale") { continue; }
                let prefix = name.strip_suffix(".weight").expect("official expert weight");
                let (n,k) = if prefix.ends_with(".w2") { (5120,2304) } else { (2304,5120) };
                exl3(prefix,n,k,bits)
            } else if nvfp4 && name.starts_with("layers.") && name.contains(".ffn.experts.") {
                if name.ends_with(".scale") { continue; }
                let prefix = name.strip_suffix(".weight").expect("official expert weight");
                let (n,k) = if prefix.ends_with(".w2") { (5120,2304) } else { (2304,5120) };
                self::nvfp4(prefix,n,k)
            } else { vec![(name,dtype,shape.clone())] };
            for tensor in tensors {
                let shard = index % 48;
                weight_map.insert(tensor.0.clone(), json!(format!("model-{:05}-of-00048.safetensors", shard + 1)));
                shards[shard].push(tensor);
                index += 1;
            }
        }
    }
    assert_eq!(index, 96085 + if nvfp4 || exl3_bits.is_some() { 40*384*3*2 } else { 0 });
    for (shard, tensors) in shards.iter().enumerate() {
        write_safetensors(&dir.join(format!("model-{:05}-of-00048.safetensors", shard + 1)), tensors);
    }
    fs::write(dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":weight_map})).unwrap()).unwrap();
}

/// Kimi K3's release `config.json` (vision and tokenizer fields elided).
pub fn kimi_k3_config() -> Value {
    let full: Vec<usize> = (1..=23).map(|i| 4 * i).chain([93]).collect();
    let kda: Vec<usize> = (1..=93).filter(|l| !full.contains(l)).collect();
    let linear = json!({"full_attn_layers": full, "kda_layers": kda, "gate_lower_bound": -5.0,
        "head_dim": 128, "num_heads": 96, "short_conv_kernel_size": 4, "use_full_rank_gate": true});
    let mut text = json!({
        "model_type": "kimi_linear", "architectures": ["KimiLinearForCausalLM"],
        "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0, "attn_res_block_size": 12,
        "first_k_dense_replace": 1, "hidden_act": "situ", "hidden_size": 7168, "intermediate_size": 33792,
        "kv_lora_rank": 512, "latent_moe_use_norm": true, "max_position_embeddings": 1048576,
        "mla_use_nope": true, "mla_use_output_gate": true, "moe_intermediate_size": 3072, "moe_layer_freq": 1,
        "moe_renormalize": true, "moe_router_activation_func": "sigmoid", "num_attention_heads": 96,
    });
    let more = json!({
        "num_expert_group": 1, "num_experts": 896, "num_experts_per_token": 16, "num_hidden_layers": 93,
        "num_key_value_heads": 96, "num_nextn_predict_layers": 0, "num_shared_experts": 2, "q_lora_rank": 1536,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "rms_norm_eps": 1e-5, "routed_expert_hidden_size": 3584,
        "routed_scaling_factor": 1.0, "tie_word_embeddings": false, "topk_group": 1, "topk_method": "noaux_tc",
        "use_grouped_topk": true, "v_head_dim": 128, "vocab_size": 163840, "eos_token_id": 163586,
    });
    for (key, value) in more.as_object().unwrap() { text[key] = value.clone(); }
    text["linear_attn_config"] = linear;
    json!({
        "architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3",
        "tie_word_embeddings": false,
        "quantization_config": {"bits": 2.0, "checkpoint_format": "exl3", "format": "exl3", "quant_method": "exl3"},
        "text_config": text,
        "vision_config": {
            "vt_hidden_size":1024,"vt_num_hidden_layers":27,"vt_num_attention_heads":12,
            "qkv_hidden_size":1536,"vt_intermediate_size":4096,"patch_size":14,
            "init_pos_emb_height":64,"init_pos_emb_width":64,"init_pos_emb_time":4,
            "mm_hidden_size":1024,"text_hidden_size":7168,"activation_func":"gelu_pytorch_tanh",
            "norm_type":"rmsnorm","mlp_type":"mlp2","pos_emb_type":"divided_fixed",
            "pos_emb_interpolation_mode":"bilinear","merge_type":"sd2_tpool",
            "mm_projector_type":"patchmergerv2","projector_hidden_act":"gelu",
            "attn_bias":false,"linear_bias":false,"patch_embed_proj_bias":false,
            "merge_kernel_size":[2,2],"projector_ln_eps":1e-5},
    })
}

/// Release tensor headers. Only routed layer 1 includes experts unless `all`.
pub fn kimi_k3_tensors(all: bool) -> Vec<Tensor> {
    use crate::families::kimi_k3::config::{KimiAttention, KimiK3Config};
    let cfg = KimiK3Config::from_hf(&kimi_k3_config()).unwrap();
    let mut out = Vec::new();
    let p = "language_model.model.";
    out.push(t(format!("{p}embed_tokens.weight"), "BF16", &[163840, 7168]));
    out.push(t("language_model.lm_head.weight", "BF16", &[163840, 7168]));
    for name in ["norm", "output_attn_res_norm"] { out.push(t(format!("{p}{name}.weight"), "BF16", &[7168])); }
    out.push(t(format!("{p}output_attn_res_proj.weight"), "BF16", &[1, 7168]));
    for layer in 0..93 {
        let b = format!("{p}layers.{layer}");
        for n in ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"] {
            out.push(t(format!("{b}.{n}.weight"), "BF16", &[7168]));
        }
        for n in ["self_attention_res_proj", "mlp_res_proj"] { out.push(t(format!("{b}.{n}.weight"), "BF16", &[1, 7168])); }
        let a = format!("{b}.self_attn");
        out.push(t(format!("{a}.g_proj.weight"), "BF16", &[12288, 7168]));
        out.push(t(format!("{a}.o_proj.weight"), "BF16", &[7168, 12288]));
        if cfg.attention[layer] == KimiAttention::Kda {
            for proj in ["q", "k", "v"] {
                out.push(t(format!("{a}.{proj}_proj.weight"), "BF16", &[12288, 7168]));
                out.push(t(format!("{a}.{proj}_conv1d.weight"), "F32", &[12288, 1, 4]));
            }
            out.push(t(format!("{a}.f_a_proj.weight"), "BF16", &[128, 7168]));
            out.push(t(format!("{a}.f_b_proj.weight"), "BF16", &[12288, 128]));
            out.push(t(format!("{a}.b_proj.weight"), "BF16", &[96, 7168]));
            out.push(t(format!("{a}.A_log"), "F32", &[128]));
            out.push(t(format!("{a}.dt_bias"), "F32", &[12288]));
            out.push(t(format!("{a}.o_norm.weight"), "F32", &[128]));
        } else {
            out.push(t(format!("{a}.q_a_proj.weight"), "BF16", &[1536, 7168]));
            out.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[1536]));
            out.push(t(format!("{a}.q_b_proj.weight"), "BF16", &[18432, 1536]));
            out.push(t(format!("{a}.kv_a_proj_with_mqa.weight"), "BF16", &[576, 7168]));
            out.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[512]));
            out.push(t(format!("{a}.kv_b_proj.weight"), "BF16", &[24576, 512]));
        }
        if layer == 0 {
            for (proj, n, k) in [("gate", 33792, 7168), ("up", 33792, 7168), ("down", 7168, 33792)] {
                out.push(t(format!("{b}.mlp.{proj}_proj.weight"), "BF16", &[n, k]));
            }
            continue;
        }
        let m = format!("{b}.block_sparse_moe");
        out.push(t(format!("{m}.gate.weight"), "BF16", &[896, 7168]));
        out.push(t(format!("{m}.gate.e_score_correction_bias"), "F32", &[896]));
        out.push(t(format!("{m}.routed_expert_down_proj.weight"), "BF16", &[3584, 7168]));
        out.push(t(format!("{m}.routed_expert_up_proj.weight"), "BF16", &[7168, 3584]));
        out.push(t(format!("{m}.routed_expert_norm.weight"), "BF16", &[3584]));
        for (proj, n, k) in [("gate", 6144, 7168), ("up", 6144, 7168), ("down", 7168, 6144)] {
            out.push(t(format!("{m}.shared_experts.{proj}_proj.weight"), "BF16", &[n, k]));
        }
        if all || layer == 1 {
            for e in 0..896 {
                for (w, n, k) in [("w1", 3072, 3584), ("w3", 3072, 3584), ("w2", 3584, 3072)] {
                    out.extend(exl3(&format!("{m}.experts.{e}.{w}"), n, k, 2));
                }
            }
        }
    }
    out.extend(crate::families::kimi_k3::vision::VisionContract::from_config(&kimi_k3_config()).unwrap()
        .tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)));
    out
}

/// CPU-only installed package fixture; no native objects are executed.
pub fn write_kimi_installed_inventory(root: &std::path::Path, spark: bool) -> std::path::PathBuf {
    use serde_json::json;
    let lock: serde_json::Value = serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"),
        "/../../../third_party/sparkinfer.lock.json"))).unwrap();
    let revision = lock["revision"].as_str().unwrap();
    let mut programs = Vec::new();
    for (name, geometry) in [
        ("kimik3_router_scores", json!({"hidden":7168,"experts":896,"top_k":16})),
        ("kimik3_expert_input_quant", json!({"hidden":3584})),
        ("kimik3_latent_down", json!({"width":7168,"outputs":3584})),
        ("kimik3_latent_up", json!({"width":3584,"outputs":7168})),
        ("kimik3_rmsnorm_h3584", json!({"hidden":3584})),
    ] {
        if !spark { programs.push(json!({"name":name,"geometry":geometry,"object_sha256":"b".repeat(64)})); }
    }
    if !spark {
        for (name, bytes) in [("kimik3_kda_m64", 8_673_280), ("kimik3_kda_m4096", 629_464_064),
            ("kda_fused_h96_m64", 17_330_176), ("kda_fused_h96_m4096", 1_182_153_728)] {
            programs.push(json!({"name":name,"scratch_bytes_at_capacity":{"scratch":bytes}}));
        }
        for name in ["kda_output_h96", "kda_commit_h96", "kda_commit_h96_m128"] {
            programs.push(json!({"name":name,"scratch_bytes_at_capacity":{}}));
        }
        for (heads, suffix, producer, output, attention) in [(48,"",92_798_976,100_663_296,50_528_256),
            (96,"_h96",168_296_448,201_326_592,101_056_512)] {
            for rows in [64,4096] {
                programs.push(json!({"name":format!("kimik3_mla_stock_query_h{heads}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":producer}}));
                programs.push(json!({"name":format!("kimik3_mla_output{suffix}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":output}}));
            }
            for (mode, rows, bytes) in [("decode",64,attention),("verify",64,attention),("extend",4096,0)] {
                programs.push(json!({"name":format!("kimik3_dense_mla_{mode}{suffix}_m{rows}"),
                    "scratch_bytes_at_capacity":{"scratch":bytes}}));
            }
        }
    }
    std::fs::create_dir_all(root.join("share")).unwrap();
    let path = root.join("share/PROGRAMS.json");
    std::fs::write(&path, json!({"schema":1,"sparkinfer_revision":revision,"programs":programs}).to_string()).unwrap();
    let package = root.join("lib/exl3/exl3-kimik3-k23");
    let layouts = if spark {
        crate::plan::experts::spark_worlds("kimik3:exl3-k23", 3072).into_iter().flat_map(|world| {
            let recipe = crate::plan::experts::spark_recipe("kimik3:exl3-k23", 3072, world).unwrap();
            recipe.required_layouts.into_iter().zip(recipe.widths)
        }).collect::<Vec<_>>()
    } else { vec![("rtx-tp1".into(), 3072), ("rtx-tp2".into(), 1536)] };
    let mut variants = Vec::new();
    for (layout, intermediate) in layouts {
        for capacity in [1, 80, 128, 256, 1024, 2048, 2752, 4096] {
            let directory = format!("{layout}/m{capacity}");
            let meta = json!({"directory":directory,"capacity":capacity,"intermediate":intermediate,
                "experts":896,"top_k":16,"bits":[2,3],"output_dtype":if spark {"bf16"} else {"fp32"},
                "hidden":3584,"activation":"situ","descriptor_bits":10,"sparkinfer_revision":revision,
                "descriptor_rows":if layout.contains("-compact-") {7} else {3},
                "native_info_version":if layout.contains("-compact-") {3} else {2},
                "trellis_lut":{"bytes":4096},"buffers":{"scratch":{"allocation":"scratch",
                    "bytes":capacity * 4096,"dtype":"f32","zero_on_create":false}}});
            let target = package.join(&directory);
            std::fs::create_dir_all(target.join("routes")).unwrap();
            std::fs::write(target.join("v41_exl3.json"), meta.to_string()).unwrap();
            for file in ["libcuteafd_exl3.so", "routes/libv41_exl3_routes.so", "trellis_lut.bin"] {
                std::fs::write(target.join(file), []).unwrap();
            }
            variants.push(meta);
        }
    }
    std::fs::write(package.join("manifest.json"), json!({"schema":"cuteafd.exl3-package.v1",
        "geometry":"kimik3","role":if spark {"spark"} else {"coordinator"},
        "sparkinfer_revision":revision,"variants":variants}).to_string()).unwrap();
    path
}

/// Muse Spark Open 816B-A42B `config.json` (meta-models rev 0fb02478) as an
/// EXL3 K4 + Core-K6 publication declares it; towers trimmed to their types.
pub fn muse_spark_config() -> Value {
    let layers = 62;
    let full = |l: usize| (layers - 1 - l) % 4 == 0;
    let text = json!({
        "model_type": "muse_spark_text", "attention_bias": false, "attention_dropout": 0.0,
        "bos_token_id": 200000, "eos_token_id": 200001, "pad_token_id": 200018,
        "final_logit_softcapping": 20.0, "head_dim": 64, "hidden_act": "silu", "hidden_size": 8192,
        "initializer_range": 0.02, "intermediate_size": 16384,
        "layer_rope_theta": (0..layers).map(|l| if full(l) { json!(0) } else { json!(500000.0) }).collect::<Vec<_>>(),
        "layer_types": (0..layers).map(|l| if full(l) { "full_attention" } else { "sliding_attention" }).collect::<Vec<_>>(),
        "max_position_embeddings": 1048576, "mlp_layer_types": vec!["sparse"; layers],
        "moe_hidden_size": 4096, "moe_intermediate_size": 4096, "num_attention_heads": 128,
        "num_experts_per_tok": 8, "num_hidden_layers": layers, "num_key_value_heads": 16,
        "num_local_experts": 256, "num_shared_experts": 0, "output_multiplier": 0.17677669529663687,
        "post_norm_eps": 1e-8, "qk_scale_factor": 5.4730064863875, "residual_gate_temperature": 0.3,
        "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "routed_scaling_factor": 1.0, "sliding_window": 2048, "tie_word_embeddings": false,
        "use_cache": true, "vocab_size": 202048,
    });
    json!({
        "architectures": ["MuseSparkForConditionalGeneration"], "model_type": "muse_spark",
        "audio_token_id": 200038, "image_token_id": 200092, "video_token_id": 200091, "dtype": "bfloat16",
        "quantization_config": {"bits": 4.0, "core_bits": 6.0, "head_bits": 6.0, "checkpoint_format": "exl3",
            "codebook": "mcg", "format": "exl3", "method": "exl3", "quant_method": "exl3", "lm_head": true,
            "per_module_metadata": "quantize_config.json:tensor_storage"},
        "text_config": text,
        "vision_config": {"model_type": "muse_spark_vision", "hidden_size": 1536, "num_hidden_layers": 50},
        "audio_config": {"model_type": "muse_spark_audio", "out_hidden_size": 8192},
    })
}

/// Muse Spark EXL3 K4 + Core-K6 headers: K6 attention q/k/v/o, pre/post expert
/// projections and head; BF16 norms, residual gates, output gate, embedding;
/// FP32 router. Routed experts (K4, split per expert) only on `expert_layers`.
pub fn muse_spark_tensors(expert_layers: &[usize]) -> (Vec<Tensor>, Vec<(String, usize, usize, usize)>) {
    let (h, q, kv, e, v) = (8192, 8192, 1024, 4096, 202048);
    let p = "model.language_model";
    let mut out = vec![t(format!("{p}.embed_tokens.weight"), "BF16", &[v, h]),
        t(format!("{p}.norm.weight"), "BF16", &[h])];
    // The K6 head is stored at whole 128-row blocks: 202,112 rows for 202,048 logical.
    let stored = v.next_multiple_of(128);
    let mut projections = vec![("lm_head".to_string(), 6, h, stored)];
    out.extend(exl3("lm_head", stored, h, 6));
    for layer in 0..62 {
        let b = format!("{p}.layers.{layer}");
        for norm in ["input_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            out.push(t(format!("{b}.{norm}.weight"), "BF16", &[h]));
        }
        for gate in ["post_attention_residual_gate", "post_feedforward_residual_gate"] {
            out.push(t(format!("{b}.{gate}.gate"), "BF16", &[h]));
        }
        out.push(t(format!("{b}.self_attn.gate_proj.weight"), "BF16", &[q, h]));
        for (proj, n, k) in [("q_proj", q, h), ("k_proj", kv, h), ("v_proj", kv, h), ("o_proj", h, q)] {
            let name = format!("{b}.self_attn.{proj}");
            out.extend(exl3(&name, n, k, 6));
            projections.push((name, 6, k, n));
        }
        for (proj, n, k) in [("pre_expert_proj", e, h), ("post_expert_proj", h, e)] {
            let name = format!("{b}.mlp.{proj}");
            out.extend(exl3(&name, n, k, 6));
            projections.push((name, 6, k, n));
        }
        out.push(t(format!("{b}.mlp.pre_expert_norm.weight"), "BF16", &[e]));
        out.push(t(format!("{b}.mlp.experts.post_expert_norm.weight"), "BF16", &[e]));
        out.push(t(format!("{b}.mlp.gate.weight"), "F32", &[256, h]));
        out.push(t(format!("{b}.mlp.gate.e_score_correction_bias"), "F32", &[256]));
        if expert_layers.contains(&layer) {
            for expert in 0..256 {
                for (proj, n, k) in [("gate_proj", 4096, e), ("up_proj", 4096, e), ("down_proj", e, 4096)] {
                    let name = format!("{b}.mlp.experts.{expert}.{proj}");
                    out.extend(exl3(&name, n, k, 4));
                    projections.push((name, 4, k, n));
                }
            }
        }
    }
    out.push(t("model.vision_tower.patch_embedder.patch_embedding.weight", "BF16", &[1536, 3, 2, 14, 14]));
    out.push(t("model.vision_projection.weight", "BF16", &[8192, 4096]));
    out.push(t("model.audio_tower.proj.weight", "BF16", &[8192, 2048]));
    (out, projections)
}

/// One shard per layer (the 15K-entry expert headers of a layer stay below the
/// header bound), the index, `config.json` and `quantize_config.json`.
/// Routed experts are written for `expert_layers` only; the index still names
/// every layer's experts so the inventory is complete.
pub fn write_muse_spark_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, false, false);
}

pub fn write_muse_vision_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, true, false);
}

pub fn write_muse_media_snapshot(dir: &Path, expert_layers: &[usize]) {
    write_muse_snapshot(dir, expert_layers, true, true);
}

fn write_muse_snapshot(dir: &Path, expert_layers: &[usize], vision: bool, audio: bool) {
    let key = format!("muse-headers-v1-{expert_layers:?}-{vision}-{audio}");
    header_templates::snapshot(dir, &key, |root| write_muse_snapshot_uncached(root, expert_layers, vision, audio));
}

fn write_muse_snapshot_uncached(dir: &Path, expert_layers: &[usize], vision: bool, audio: bool) {
    let (mut tensors, mut projections) = muse_spark_tensors(expert_layers);
    tensors.retain(|tensor| !crate::media::muse_vision::is_tensor(&tensor.0)
        && !tensor.0.starts_with("model.audio_tower."));
    if vision {
        tensors.extend(crate::media::muse_vision::tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)));
    }
    if audio {
        tensors.retain(|tensor| !tensor.0.starts_with("model.audio_tower."));
        tensors.extend(crate::media::pcm_audio::tensor_shapes().into_iter()
            .map(|(name, shape)| t(format!("model.audio_tower.{name}"), "BF16", &shape)));
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.split(".layers.").nth(1).and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in &shards {
        let file = format!("model-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), tensors);
        for (name, ..) in tensors { weight_map.insert(name.clone(), Value::String(file.clone())); }
    }
    // Absent shards: experts of the other layers, indexed but not local.
    for layer in (0..62).filter(|layer| !expert_layers.contains(layer)) {
        let file = format!("model-experts-{layer:05}.safetensors");
        for expert in 0..256 {
            for (proj, n, k) in [("gate_proj", 4096, 4096), ("up_proj", 4096, 4096), ("down_proj", 4096, 4096)] {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}");
                for (tensor, ..) in exl3(&name, n, k, 4) { weight_map.insert(tensor, Value::String(file.clone())); }
                projections.push((name, 4, k, n));
            }
        }
    }
    // Text/admission fixtures carry classification sentinels, not bundled towers.
    let mut config = muse_spark_config();
    if audio {
        config["audio_config"] = json!({"model_type":"muse_spark_audio",
            "hidden_sizes":crate::media::pcm_audio::WIDTHS, "patch_sizes":crate::media::pcm_audio::PATCHES,
            "depths":[2,2,2,2], "num_hidden_layers":4, "conv_kernel_size":7,
            "mlp_ratio":4, "rms_norm_eps":1e-6, "hidden_act":"gelu", "out_hidden_size":8192});
        config["audio_token_id"] = json!(200038);
        fs::write(dir.join("processor_config.json"), json!({"feature_extractor":{"sampling_rate":24000,
            "samples_per_token":1920, "feature_size":1, "padding_value":0, "padding_side":"right"}}).to_string()).unwrap();
    } else { config.as_object_mut().unwrap().remove("audio_config"); }
    if vision {
        config["out_hidden_size"] = json!(6144);
        config["projector_hidden_size"] = json!(4096);
        config["projector_hidden_act"] = json!("gelu");
        config["vision_config"] = json!({"hidden_size":1536, "intermediate_size":8960,
            "num_attention_heads":16, "num_hidden_layers":50, "patch_size":14, "patch_temporal":2,
            "merge_size":2, "pos_emb_height":32, "pos_emb_width":32, "hidden_act":"gelu",
            "layer_norm_eps":1e-5, "rope_parameters":{"rope_type":"axial", "rope_theta":10000.0},
            "layer_types":vec!["window_attention";50]});
    } else { config.as_object_mut().unwrap().remove("vision_config"); }
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map": weight_map}).to_string()).unwrap();
    let mut compact = exl3_compact(4);
    for key in ["core_bits", "head_bits"] { compact[key] = json!(6.0); }
    compact["lm_head"] = json!(true);
    let mut manifest = exl3_manifest(&compact, &projections);
    // The quantizer records the head's logical and N128-padded stored extents.
    manifest["tensor_storage"]["lm_head"]["out_features"] = json!(202048);
    manifest["tensor_storage"]["lm_head"]["stored_out_features"] = json!(202112);
    manifest["tensor_storage"]["lm_head"]["in_features"] = json!(8192);
    write_quantize_config(dir, &manifest);
}

/// Official Step-5 geometry as sparse headers for shared planner/runtime tests.
pub fn step5_fixture(kind: &str) -> (Value, Vec<Tensor>) {
    let source: Value = serde_json::from_str(include_str!("families/step5/fixtures/official-fp8.json")).unwrap();
    let mut config = source["config"].clone();
    if kind == "nvfp4" {
        config = serde_json::from_str(include_str!("families/step5/fixtures/official-nvfp4-config.json")).unwrap();
    } else if kind == "bf16" {
        config.as_object_mut().unwrap().remove("quantization_config");
    }
    let mut tensors = Vec::new();
    for (name, value) in source["tensors"].as_object().unwrap() {
        let dtype = value[0].as_str().unwrap();
        let shape: Vec<usize> = value[1].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
        let dtype = match dtype { "BF16" => "BF16", "F32" => "F32", "F8_E4M3" => "F8_E4M3", _ => panic!("{dtype}") };
        if kind == "bf16" && name.ends_with("weight_scale_inv") { continue; }
        if kind == "nvfp4" && name.ends_with("weight_scale_inv") { continue; }
        if dtype == "F8_E4M3" && kind == "nvfp4" {
            let stem = name.strip_suffix(".weight").unwrap();
            let [e,n,k]: [usize;3] = shape.try_into().unwrap();
            tensors.push(t(name, "U8", &[e,n,k/2]));
            tensors.push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[e,n,k/16]));
            tensors.push(t(format!("{stem}.weight_scale_2"), "F32", &[e]));
            tensors.push(t(format!("{stem}.input_scale"), "F32", &[e]));
        } else { tensors.push((name.clone(), if kind == "bf16" { "BF16" } else { dtype }, shape)); }
    }
    // Only originally quantized expert matrices widen in the BF16 root;
    // all release FP32 norms/router/index weights stay FP32.
    if kind == "bf16" {
        for (name,dtype,_) in &mut tensors {
            if source["tensors"][name.as_str()][0] == "F32" { *dtype = "F32"; }
        }
    }
    (config,tensors)
}

/// Published K4 expert/K6 core headers, shared by loader and daemon regressions.
pub fn write_step5_exl3_snapshot(dir: &Path) {
    write_step5_exl3_snapshot_layers(dir, &(3..91).collect::<Vec<_>>());
}

/// Preserve the full core geometry while including only requested routed layers.
pub fn write_step5_exl3_snapshot_layers(dir: &Path, expert_layers: &[usize]) {
    let key = format!("step5-headers-v1-{expert_layers:?}");
    header_templates::snapshot(dir, &key, |root| write_step5_exl3_snapshot_uncached(root, expert_layers));
}

fn write_step5_exl3_snapshot_uncached(dir: &Path, expert_layers: &[usize]) {
    fs::create_dir_all(dir).unwrap();
    let (mut config, tensors) = step5_fixture("bf16");
    let declaration = serde_json::json!({"quant_method": "exl3", "format": "exl3", "checkpoint_format": "exl3",
        "bits": 4.0, "core_bits": 6.0, "mtp_bits": 4.0, "head_bits": 6.0, "codebook": "mcg",
        "mcg_multiplier": 0xCBAC1FEDu64, "out_scales": "auto", "expert_bits": 4.0,
        "expert_bits_by_layer": {"88": 6.0, "89": 6.0, "90": 6.0},
        "per_module_metadata": "quantize_config.json:tensor_storage"});
    config["quantization_config"] = declaration.clone();
    let core = |name: &str| -> Option<usize> {
        if name == "lm_head.weight" { return Some(6); }
        let rest = name.strip_prefix("model.layers.")?;
        let (layer, leaf) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let quantized = matches!(leaf, "self_attn.q_proj.weight" | "self_attn.k_proj.weight"
            | "self_attn.v_proj.weight" | "self_attn.o_proj.weight")
            || leaf.starts_with("share_expert.") || leaf.starts_with("mlp.")
            || leaf == "eh_proj.weight" || leaf == "transformer.shared_head.output.weight";
        quantized.then_some(if layer >= 92 { 4 } else { 6 })
    };
    let mut out: Vec<Tensor> = Vec::new();
    let mut storage = serde_json::Map::new();
    let mut module = |out: &mut Vec<Tensor>, stem: &str, n: usize, k: usize, bits: usize| {
        out.extend(exl3(stem, n, k, bits));
        storage.insert(stem.to_owned(), serde_json::json!({"quant_format": "exl3", "bits_per_weight": bits,
            "mcg_multiplier": 0xCBAC1FEDu64, "in_features": k, "out_features": n, "stored_out_features": n,
            "stored_tensors": {
                format!("{stem}.trellis"): {"shape": [k / 16, n / 16, 16 * bits], "torch_dtype": "int16"},
                format!("{stem}.suh"): {"shape": [k], "torch_dtype": "float16"},
                format!("{stem}.svh"): {"shape": [n], "torch_dtype": "float16"},
                format!("{stem}.mcg"): {"shape": [], "torch_dtype": "int32"}}}));
    };
    for (name, dtype, shape) in tensors {
        if let Some(stem) = name.strip_suffix(".weight").filter(|_| shape.len() == 3 && name.contains(".moe.")) {
            let layer: usize = stem.split('.').nth(2).unwrap().parse().unwrap();
            if !expert_layers.contains(&layer) { continue; }
            let bits = if layer >= 88 { 6 } else { 4 };
            let (base, proj) = stem.rsplit_once('.').unwrap();
            for expert in 0..shape[0] {
                module(&mut out, &format!("{base}.experts.{expert}.{proj}"), shape[1], shape[2], bits);
            }
        } else if let Some(bits) = core(&name) {
            module(&mut out, name.strip_suffix(".weight").unwrap(), shape[0], shape[1], bits);
        } else {
            out.push((name, dtype, shape));
        }
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in out {
        let shard = tensor.0.strip_prefix("model.layers.").and_then(|r| r.split('.').next())
            .and_then(|l| l.parse::<usize>().ok()).map_or(96, |l| l + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("model-{index:05}-of-00096.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::write(dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({"weight_map": weight_map})).unwrap()).unwrap();
    let mut manifest = declaration.as_object().unwrap().clone();
    for (key, value) in [("method", Value::from("exl3")), ("group_size", Value::from(-1)),
        ("desc_act", Value::from(false)), ("sym", Value::from(true)), ("lm_head", Value::from(true)),
        ("tensor_storage", Value::Object(storage)), ("kept_tensors", serde_json::json!({})),
        ("module_include", serde_json::json!([])), ("calibration", serde_json::json!({})),
        ("meta", serde_json::json!({}))] {
        manifest.insert(key.into(), value);
    }
    std::fs::write(dir.join("quantize_config.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
}

/// Installed native and expert package metadata for the Step-5 header fixture.
pub fn step5_native_manifest(dir: &std::path::Path) -> std::path::PathBuf {
    let ops = ["hidden_norm", "final_norm", "residual_bf16", "residual_f32", "swa_attention",
        "csa_attention", "region_compress", "region_scores", "region_selection", "region_commit",
        "sliding_commit", "attn_q", "attn_kv", "attn_gate", "attn_out", "router",
        "dense_gate_up", "dense_down", "shared_gate_up", "shared_down"];
    let programs = ["step5", "step52"].iter().flat_map(|prefix| ops.iter().map(move |op|
        serde_json::json!({"name": format!("{prefix}_{op}"), "capacity_rows": 4096}))).collect::<Vec<_>>();
    let path = dir.join("PROGRAMS.json");
    std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"programs": programs,
        "capacities": {"max_context": 1048576}})).unwrap()).unwrap();
    install_step5_rtx_expert_packages(&path);
    path
}

/// The coordinator RTX expert packages every Step format onboards through:
/// fp8moe (FP8, NVFP4 W4A4, BF16 tails) TP1/TP2 scratch tables and the EXL3
/// rtx-tp1/rtx-tp2 trees, beside the program manifest as a WIP share holds them.
fn install_step5_rtx_expert_packages(manifest: &std::path::Path) {
    let root = manifest.parent().unwrap();
    for name in ["fp8-step5", "fp8-step5-nvfp4a4", "fp8-step5-bf16-weights"] {
        let package = root.join("fp8").join(name);
        for tp in ["tp1", "tp2"] { std::fs::create_dir_all(package.join(tp)).unwrap(); }
        let capacities = |scale: u64| [1u64, 16, 80, 256, 1024, 4096].map(|capacity|
            serde_json::json!({"capacity": capacity, "scratch_bytes": capacity * scale}));
        std::fs::write(package.join("manifest.json"), serde_json::to_vec(&serde_json::json!({"layouts": {
            "tp1": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": capacities(65536)}, "tp2": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": capacities(32768)}}})).unwrap()).unwrap();
    }
    install_step5_exl3_rtx_package(manifest);
}

pub fn install_step5_exl3_rtx_package(manifest: &std::path::Path) {
    for (tp, intermediate) in [(1, 1536), (2, 768)] {
    let root = manifest.parent().unwrap().join(format!("exl3/exl3-step5-k46/rtx-tp{tp}"));
    for capacity in crate::placement::inventory::exl3_capacities(4096) {
        let path = root.join(format!("m{capacity}"));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "capacity": capacity, "hidden": 4096, "experts": 352, "intermediate": intermediate, "top_k": 8,
            "bits": [4, 6], "activation": "silu_post_clamp", "swiglu_limit": 7.0,
            "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false}}
        })).unwrap()).unwrap();
    }
    }
}

/// Mistral Large 4's real header inventory (the official FP8 release @f12dabdc,
/// 56,563 tensors) from the checked-in templates, keeping the routed experts of
/// `expert_layers` only (`None`: every layer). `quantized`: the K4 experts + K6 core
/// publication form instead (wq, wkv_a padded to 640, wo, shared expert,
/// dense FFN and output at K6; wkv_b, indexer wk/weights_proj, norms, router,
/// embeddings, drafter and vision byte for byte; indexer wq_b kept FP8).
pub fn mistral_large4_tensors(expert_layers: Option<&[usize]>, quantized: bool) -> Vec<Tensor> {
    #[derive(serde::Deserialize)]
    struct Template { pattern: String, axes: Vec<Vec<usize>>, dtype: String, shape: Vec<usize> }
    let templates: Vec<Template> = serde_json::from_str(include_str!("../families/mistral_large4/official-tensors.json")).unwrap();
    let dtype = |d: &str| -> &'static str { match d { "BF16" => "BF16", "F32" => "F32", "F8_E4M3" => "F8_E4M3", other => panic!("{other}") } };
    let mut out = Vec::new();
    for template in templates {
        let mut names = vec![template.pattern.clone()];
        for axis in &template.axes {
            names = names.into_iter().flat_map(|name| axis.iter().map(move |i| name.replacen("{}", &i.to_string(), 1))).collect();
        }
        for name in names {
            if let Some((layer, _)) = name.strip_prefix("layers.").and_then(|r| r.split_once(".experts."))
                .and_then(|(l, rest)| Some((l.parse::<usize>().ok()?, rest))) {
                if expert_layers.is_some_and(|keep| !keep.contains(&layer)) { continue; }
            }
            out.push(t(name, dtype(&template.dtype), &template.shape));
        }
    }
    if !quantized { return out; }
    let core = |stem: &str| -> Option<bool> {
        if stem == "output" { return Some(false); }
        let rest = stem.strip_prefix("layers.")?.split_once('.')?.1;
        match rest {
            "attention.wq" | "attention.wo" | "shared_experts.w1" | "shared_experts.w2" | "shared_experts.w3"
            | "feed_forward.w1" | "feed_forward.w2" | "feed_forward.w3" => Some(false),
            "attention.wkv_a_with_mqa" => Some(true),
            _ if rest.starts_with("experts.") => Some(false),
            _ => None,
        }
    };
    let mut quantized = Vec::new();
    let mut shapes = std::collections::BTreeMap::new();
    for tensor in &out {
        if let Some(stem) = tensor.0.strip_suffix(".weight") { shapes.insert(stem.to_owned(), tensor.2.clone()); }
    }
    for tensor in out {
        let (stem, suffix) = crate::plan::format::split_stem(&tensor.0);
        let Some(pad) = core(stem) else { quantized.push(tensor); continue };
        if suffix == "qscale_weight" { continue; }
        let shape = &shapes[stem];
        let bits = if stem.contains(".experts.") { 4 } else { 6 };
        let n = if pad { shape[0].next_multiple_of(128) } else { shape[0] };
        quantized.extend(exl3(stem, n, shape[1], bits));
    }
    quantized
}

/// The compact and full EXL3 K4 + Core-K6 metadata of a Mistral Large 4
/// publication (GLM 5.3 K4-Core-K6 contract).
pub fn mistral_large4_exl3_config(tensors: &[Tensor]) -> (Value, Value) {
    let compact = json!({"bits": 4.0, "checkpoint_format": "exl3", "core_bits": 6.0, "format": "exl3",
        "head_bits": 6.0, "per_module_metadata": "quantize_config.json:tensor_storage", "quant_method": "exl3",
        "native_quantization_config": mistral_large4_config()["quantization_config"]});
    let mut full = compact.clone();
    full.as_object_mut().unwrap().extend(json!({"codebook": "mcg", "desc_act": false, "group_size": -1,
        "lm_head": true, "method": "exl3", "out_scales": "auto", "sym": true}).as_object().unwrap().clone());
    let projections: Vec<(String, usize, usize, usize)> = tensors.iter().filter_map(|(name, _, shape)| {
        let stem = name.strip_suffix(".trellis")?;
        Some((stem.to_owned(), shape[2] / 16, shape[0] * 16, shape[1] * 16))
    }).collect();
    (compact, exl3_manifest(&full, &projections))
}

/// A Mistral Large 4 header snapshot in the release's own layout: config.json,
/// `consolidated-NNNNN.safetensors` shards (one per layer, sparse payloads)
/// and the index config.json's `transformers_weights` names.
/// Mistral Large 4's release config.json (@f12dabdc).
pub fn mistral_large4_config() -> Value {
    serde_json::from_str(include_str!("../families/mistral_large4/official-config.json")).unwrap()
}

pub fn write_mistral_large4_snapshot(dir: &Path, expert_layers: Option<&[usize]>, quantized: bool) {
    let tensors = mistral_large4_tensors(expert_layers, quantized);
    let mut config: Value = serde_json::from_str(include_str!("../families/mistral_large4/official-config.json")).unwrap();
    if quantized {
        let (compact, manifest) = mistral_large4_exl3_config(&tensors);
        config["quantization_config"] = compact;
        write_quantize_config(dir, &manifest);
    }
    let mut shards = std::collections::BTreeMap::<usize, Vec<Tensor>>::new();
    for tensor in tensors {
        let shard = tensor.0.strip_prefix("layers.").and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()).map_or(0, |layer| layer + 1);
        shards.entry(shard).or_default().push(tensor);
    }
    let mut weight_map = serde_json::Map::new();
    for (index, tensors) in shards {
        let file = format!("consolidated-{index:05}.safetensors");
        write_safetensors(&dir.join(&file), &tensors);
        for (name, ..) in tensors { weight_map.insert(name, Value::String(file.clone())); }
    }
    fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    fs::write(dir.join("consolidated.safetensors.index.json"), json!({"weight_map": weight_map}).to_string()).unwrap();
    // The release's Mistral-format params.json: its mtp block describes the bundled drafter.
    fs::write(dir.join("params.json"), json!({"softmax_tanh_gating": 30.0, "mtp": {"n_layers": 3, "depth": 3,
        "ragged_attention": "2048,2048,2048", "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
        "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}},
        // The release's vision_encoder block (@f12dabdc), which names the image markers.
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048, "num_channels": 3,
            "image_size": 1540, "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true, "adapter_bias": false}}).to_string()).unwrap();
    fs::write(dir.join("processor_config.json"),
        include_str!("../families/mistral_large4/official-processor-config.json")).unwrap();
}

/// Three complete indexed core views with private core shards and one shared backing.
pub fn write_mc_snapshot(dir: &Path, config: &Value, tensors: &[Tensor],
    shapes: &std::collections::BTreeMap<String, Vec<usize>>) {
    write_mc_snapshot_with_mtp(dir, config, tensors, shapes, &Default::default());
}

/// Repaired #2207 layout: BF16 original MTP core, unchanged shared K4 MTP
/// in both compact views. Routed experts remain outside the core inventory.
pub fn write_mc_snapshot_with_mtp(dir: &Path, config: &Value, tensors: &[Tensor],
    target: &std::collections::BTreeMap<String, Vec<usize>>,
    mtp: &std::collections::BTreeMap<String, Vec<usize>>) {
    write_mc_views(dir, config, tensors, target, mtp, &[], &[]);
}

// The drafter experts in #718 change both their names and their packing across
// views. They cannot be represented by the one-to-one dense-core conversion.
fn write_mc_views(dir: &Path, config: &Value, tensors: &[Tensor],
    target: &std::collections::BTreeMap<String, Vec<usize>>,
    mtp: &std::collections::BTreeMap<String, Vec<usize>>,
    native_draft: &[Tensor], compact_draft: &[Tensor]) {
    use sha2::{Digest, Sha256};
    use std::collections::{BTreeMap, BTreeSet};
    let shapes = target.iter().chain(mtp).map(|(name, shape)| (name.clone(), shape.clone())).collect::<BTreeMap<_, _>>();
    fs::create_dir_all(dir).unwrap();
    let core_stems = shapes.keys().map(|n| n.strip_suffix(".weight").unwrap_or(n)).collect::<BTreeSet<_>>();
    let mtp_stems = mtp.keys().map(|n| n.strip_suffix(".weight").unwrap_or(n)).collect::<BTreeSet<_>>();
    // A member is an exact dotted prefix, not an arbitrary string prefix.
    // This preserves the shared/private inventory without a tensor x core cross-product.
    let has_member_prefix = |stems: &BTreeSet<&str>, name: &str|
        name.match_indices('.').any(|(i, _)| stems.contains(&name[..i]));
    let shared = tensors.iter().filter(|(name, ..)|
        !core_stems.contains(name.as_str()) && !has_member_prefix(&core_stems, name))
        .cloned().collect::<Vec<_>>();
    let shard = "shared-and-core.safetensors";
    let mut h = Sha256::new();
    let shared_names = shared.iter().map(|(name, ..)| name.as_str()).collect::<BTreeSet<_>>();
    for name in shared_names { h.update(format!("{name}\0{shard}\n")); }
    let shared_digest = format!("{:x}", h.finalize());
    let draft_names = compact_draft.iter().map(|t| t.0.as_str()).collect::<BTreeSet<_>>();
    let mut variants = Vec::new();
    let codebook = config.get("quantization_config")
        .and_then(|q| q.get("codebook"))
        .and_then(Value::as_str).unwrap_or("mcg");
    for (view, bits, suffix) in [("original", 16, ""), ("k6-compact", 6, ".k6"), ("k8-compact", 8, ".k8")] {
        let index_name = format!("model{suffix}.safetensors.index.json");
        let config_name = format!("config{suffix}.json");
        let quant_name = format!("quantize_config{suffix}.json");
        let mut generated_core = Vec::new();
        let mut core = Vec::new();
        for (name, shape) in &shapes {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let target_bits = if mtp.contains_key(name) { 4 } else { bits };
            let generated = if bits == 16 { vec![t(name, "BF16", shape)] }
                else { exl3_codebook(&format!("{stem}{suffix}"), shape[0].next_multiple_of(128), shape[1], target_bits,
                    codebook) };
            for mut tensor in generated {
                // Views select the canonical module names but use private shards
                // for alternate payloads that share tensor names.
                tensor.0 = tensor.0.replace(&format!("{stem}{suffix}."), &format!("{stem}."));
                core.push(tensor.0.clone());
                generated_core.push(tensor);
            }
        }
        let draft = if bits == 16 { native_draft } else { compact_draft };
        core.extend(draft.iter().map(|t| t.0.clone()));
        generated_core.extend_from_slice(draft);
        // The view needs the same ordered shared and private descriptors;
        // it does not need three owned copies of the shared expert inventory.
        let active = || shared.iter().chain(generated_core.iter());
        let core_shard = format!("core{suffix}.safetensors");
        let core_set = core.iter().collect::<std::collections::BTreeSet<_>>();
        let compact_mtp = |name: &str| bits != 16 && (has_member_prefix(&mtp_stems, name)
            || draft_names.contains(name));
        write_safetensors(&dir.join(&core_shard), &active().filter(|t|
            core_set.contains(&t.0) && !compact_mtp(&t.0)).cloned().collect::<Vec<_>>());
        if (bits != 16 && !mtp.is_empty()) || (bits == 8 && !compact_draft.is_empty()) {
            write_safetensors(&dir.join("compact-mtp.safetensors"), &active()
                .filter(|t| compact_mtp(&t.0)).cloned().collect::<Vec<_>>());
        }
        let weights: BTreeMap<_, _> = active().map(|(name, ..)| (name.clone(),
            if compact_mtp(name) { "compact-mtp.safetensors" }
            else if core_set.contains(name) { core_shard.as_str() } else { shard })).collect();
        // The width key of each trellis: 16 x K, or FITQ t2p5's 40 (key 25, #631).
        let key = |width: usize| if width == crate::formats::exl3_storage::trellis_width(crate::formats::exl3_storage::FITQ_T2P5)
            && codebook == "fitq" { crate::formats::exl3_storage::FITQ_T2P5 } else { width / 16 };
        let projections = active().filter_map(|(name, _, shape)| name.strip_suffix(".trellis")
            .map(|stem| (stem.to_owned(), key(shape[2]), shape[0]*16, shape[1]*16))).collect::<Vec<_>>();
        let mut cfg = config.clone();
        let mut compact = exl3_compact(4);
        if let Some(source) = config.get("quantization_config").and_then(Value::as_object) {
            compact.as_object_mut().unwrap().extend(source.clone());
        }
        compact["per_module_metadata"] = json!(format!("{quant_name}:tensor_storage"));
        if bits == 16 && !mtp.is_empty() { compact.as_object_mut().unwrap().remove("mtp_bits"); }
        cfg["quantization_config"] = compact.clone();
        cfg["transformers_weights"] = json!(index_name);
        let mut quant = exl3_manifest(&compact, &projections);
        if bits == 16 && !native_draft.is_empty() {
            // A retained-native manifest is exhaustive. Include every native header
            // in the selected view, not just the two original MTP stacks.
            let modules = projections.iter().map(|(stem, ..)| stem.as_str()).collect::<BTreeSet<_>>();
            for (name, dtype, shape) in active() {
                if !name.rsplit_once('.').is_some_and(|(stem, _)| modules.contains(stem)) {
                    quant["retained_native_tensors"][name] = json!({"dtype":dtype, "shape":shape});
                }
            }
        } else if !compact_draft.is_empty() {
            for (stem, _, k, n) in projections.iter().filter(|(stem, ..)| stem.starts_with("mtp.")) {
                quant["tensor_storage"][stem]["in_features"] = json!(k);
                quant["tensor_storage"][stem]["out_features"] = json!(n);
            }
        }
        let mut hashes = BTreeMap::new();
        for (name, value) in [(&config_name, cfg), (&quant_name, quant), (&index_name, json!({"weight_map":weights}))] {
            let bytes = serde_json::to_vec(&value).unwrap();
            hashes.insert(name.clone(), format!("{:x}", Sha256::digest(&bytes)));
            fs::write(dir.join(name), bytes).unwrap();
        }
        core.sort();
        let mut h = Sha256::new();
        h.update(format!("cuteafd-mc-view-v1\0{view}\0{shared_digest}\0"));
        for (name, digest) in &hashes { h.update(format!("{name}\0{digest}\n")); }
        variants.push(json!({"name":view, "index":index_name, "config":config_name, "quantize":quant_name,
            "core_bits":bits, "core_tensors":core, "metadata_sha256":hashes, "fingerprint":format!("{:x}", h.finalize())}));
    }
    let all: BTreeMap<String, Tensor> = shared.into_iter().map(|t| (t.0.clone(), t)).collect();
    write_safetensors(&dir.join(shard), &all.into_values().collect::<Vec<_>>());
    fs::write(dir.join("cuteafd-mc.json"), json!({"schema":"cuteafd-mc-v1",
        "source":{"repo":"test/source", "revision":"0123456789012345678901234567890123456789"},
        "original_core_dtype":"BF16", "shared_inventory_sha256":shared_digest, "variants":variants}).to_string()).unwrap();
}


/// Complete headers and sparse zero payloads, privately cloned from a gate template.
pub fn write_muse_spark_complete_headers(dir: &Path) {
    write_muse_spark_snapshot(dir, &(0..62).collect::<Vec<_>>());
}

/// Full publication headers, with sparse payloads instead of real model resources.
pub fn write_kimi_complete_headers(dir: &Path) { write_kimi_snapshot(dir, true); }

pub fn write_step5_complete_headers(dir: &Path) { write_step5_exl3_snapshot(dir); }

/// Official `Amazon-FMR/Ergo` (MXFP4) configuration.
pub fn ergo_config() -> Value {
    json!({
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": null,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "max_position_embeddings": 1048576,
        "model_flavor": "55b",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": true,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "quantization_config": {"quant_method": "mxfp4"},
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "source_tp_size": 1,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "vocab_size": 262144
    })
}

/// Shared non-routed Ergo tensors (F32 embeddings/norms/gates, BF16 attention/L0/shared/head).
pub fn ergo_common_and_core_tensors() -> Vec<Tensor> {
    let (h, v, d, q, kv, e, i0, is) = (8192, 262144, 128, 8192, 1024, 256, 32768, 8192);
    let mut out = vec![
        t("tok_embeddings.weight", "F32", &[v, h]),
        t("norm.weight", "F32", &[h]),
        t("output.weight", "BF16", &[v, h]),
    ];
    for layer in 0..64 {
        let b = format!("layers.{layer}");
        for norm in ["attention_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm"] {
            out.push(t(format!("{b}.{norm}.weight"), "F32", &[h]));
        }
        for gate in ["post_attention_residual", "post_ffn_residual"] {
            out.push(t(format!("{b}.{gate}.scale"), "F32", &[h]));
        }
        out.push(t(format!("{b}.attention.q_norm.weight"), "F32", &[d]));
        out.push(t(format!("{b}.attention.k_norm.weight"), "F32", &[d]));
        out.push(t(format!("{b}.attention.wqkv.weight"), "BF16", &[q + 2 * kv, h]));
        out.push(t(format!("{b}.attention.wo.weight"), "BF16", &[h, q]));
        if layer == 0 {
            out.push(t(format!("{b}.feed_forward.up.weight"), "BF16", &[i0, h]));
            out.push(t(format!("{b}.feed_forward.down.weight"), "BF16", &[h, i0]));
        } else {
            out.push(t(format!("{b}.feed_forward.gate_kernel"), "BF16", &[h, e]));
            out.push(t(format!("{b}.feed_forward.router_bias"), "F32", &[e]));
            out.push(t(format!("{b}.feed_forward.shared_up_proj"), "BF16", &[h, is]));
            out.push(t(format!("{b}.feed_forward.shared_down_proj"), "BF16", &[is, h]));
            out.push(t(format!("{b}.feed_forward.shared_expert_output_norm.scale"), "F32", &[h]));
            out.push(t(format!("{b}.feed_forward.expert_output_norm.scale"), "F32", &[e, h]));
        }
    }
    out
}

/// Complete official `Amazon-FMR/Ergo` header snapshot (stacked 3D MXFP4 on layers 1..63).
pub fn write_ergo_mxfp4_snapshot(dir: &Path) {
    header_templates::snapshot(dir, "ergo-mxfp4-headers-v1", write_ergo_mxfp4_snapshot_uncached);
}

fn write_ergo_mxfp4_snapshot_uncached(dir: &Path) {
    let mut all = ergo_common_and_core_tensors();
    for layer in 1..64 {
        let b = format!("layers.{layer}.feed_forward");
        all.push(t(format!("{b}.up_proj"), "U8", &[256, 4096, 4096]));
        all.push(t(format!("{b}.up_proj_scale"), "U8", &[256, 4096, 256]));
        all.push(t(format!("{b}.down_proj"), "U8", &[256, 8192, 2048]));
        all.push(t(format!("{b}.down_proj_scale"), "U8", &[256, 8192, 128]));
    }
    write_snapshot(dir, &ergo_config(), &all, Some(1));
}

/// Complete EXL3-K4-MC multi-view Ergo header snapshot (`original`, `k6-compact`, `k8-compact`, `fp8-compact`).
pub fn write_ergo_mc_snapshot(dir: &Path) {
    header_templates::snapshot(dir, "ergo-exl3-mc-headers-v1", write_ergo_mc_snapshot_uncached);
}

fn write_ergo_mc_snapshot_uncached(dir: &Path) {
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    fs::create_dir_all(dir).unwrap();
    let cfg = crate::families::ergo::ErgoConfig::from_hf(&ergo_config()).unwrap();
    let core_shapes = crate::families::ergo::core::expected(&cfg);
    let core_stems: BTreeMap<String, Vec<usize>> = core_shapes.clone();
    let mut non_core = ergo_common_and_core_tensors()
        .into_iter()
        .filter(|(name, ..)| {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            !core_stems.keys().any(|k| k.strip_suffix(".weight").unwrap_or(k) == stem)
        })
        .collect::<Vec<_>>();
    let mut expert_shards: BTreeMap<usize, Vec<Tensor>> = BTreeMap::new();
    let mut expert_projections = Vec::new();
    for layer in 1..64 {
        let mut layer_tensors = Vec::new();
        for expert in 0..256 {
            for (proj, n, k) in [("up_proj", 4096, 8192), ("down_proj", 8192, 4096)] {
                let name = format!("layers.{layer}.feed_forward.experts.{expert}.{proj}");
                layer_tensors.extend(exl3_mul1(&name, n, k, 4));
                expert_projections.push((name, 4, k, n));
            }
        }
        expert_shards.insert(layer, layer_tensors);
    }
    non_core.sort_by(|a, b| a.0.cmp(&b.0));
    let shared_shard = "shared.safetensors";
    write_safetensors(&dir.join(shared_shard), &non_core);
    let mut shared_map: BTreeMap<String, String> = non_core
        .iter()
        .map(|(name, ..)| (name.clone(), shared_shard.into()))
        .collect();
    for (layer, tensors) in &expert_shards {
        let file = format!("experts-{layer:05}.safetensors");
        write_safetensors(&dir.join(&file), tensors);
        for (name, ..) in tensors {
            shared_map.insert(name.clone(), file.clone());
        }
    }
    let mut h = Sha256::new();
    for (name, shard) in &shared_map {
        h.update(format!("{name}\0{shard}\n"));
    }
    let shared_digest = format!("{:x}", h.finalize());

    let mut base_compact = exl3_compact(4);
    base_compact["codebook"] = json!("mul1");
    let mut base_config = ergo_config();
    base_config["quantization_config"] = base_compact.clone();

    let mut variants = Vec::new();
    for (view, bits, suffix) in [
        ("original", 16, ""),
        ("k6-compact", 6, ".k6"),
        ("k8-compact", 8, ".k8"),
    ] {
        let index_name = format!("model{suffix}.safetensors.index.json");
        let config_name = format!("config{suffix}.json");
        let quant_name = format!("quantize_config{suffix}.json");
        let mut core_tensors = Vec::new();
        let mut core_projections = expert_projections.clone();
        for (name, shape) in &core_shapes {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            if bits == 16 {
                core_tensors.push(t(
                    name,
                    "BF16",
                    &crate::families::ergo::core::checkpoint_shape(stem, [shape[0], shape[1]]),
                ));
            } else {
                core_tensors.extend(exl3_mul1(stem, shape[0], shape[1], bits));
                core_projections.push((stem.to_owned(), bits, shape[1], shape[0]));
            }
        }
        let core_shard = format!("core{suffix}.safetensors");
        write_safetensors(&dir.join(&core_shard), &core_tensors);
        let mut weights = shared_map.clone();
        for (name, ..) in &core_tensors {
            weights.insert(name.clone(), core_shard.clone());
        }
        let mut cfg_val = base_config.clone();
        let mut qcfg = base_compact.clone();
        qcfg["per_module_metadata"] = json!(format!("{quant_name}:tensor_storage"));
        if bits != 16 {
            qcfg["core_bits"] = json!(bits as f64);
            qcfg["head_bits"] = json!(bits as f64);
            qcfg["lm_head"] = json!(true);
        } else {
            qcfg["lm_head"] = json!(false);
        }
        cfg_val["quantization_config"] = qcfg.clone();
        cfg_val["transformers_weights"] = json!(index_name);
        let quant = exl3_manifest(&qcfg, &core_projections);
        let mut hashes = BTreeMap::new();
        for (name, value) in [
            (&config_name, cfg_val),
            (&quant_name, quant),
            (&index_name, json!({"weight_map": weights})),
        ] {
            let bytes = serde_json::to_vec(&value).unwrap();
            hashes.insert(name.clone(), format!("{:x}", Sha256::digest(&bytes)));
            fs::write(dir.join(name), bytes).unwrap();
        }
        let mut core_names: Vec<String> = core_tensors.into_iter().map(|t| t.0).collect();
        core_names.sort();
        let mut vh = Sha256::new();
        vh.update(format!("cuteafd-mc-view-v1\0{view}\0{shared_digest}\0"));
        for (name, digest) in &hashes {
            vh.update(format!("{name}\0{digest}\n"));
        }
        variants.push(json!({
            "name": view,
            "index": index_name,
            "config": config_name,
            "quantize": quant_name,
            "core_bits": bits,
            "core_tensors": core_names,
            "metadata_sha256": hashes,
            "fingerprint": format!("{:x}", vh.finalize()),
        }));
    }
    fs::write(
        dir.join("cuteafd-mc.json"),
        json!({
            "schema": "cuteafd-mc-v1",
            "source": {"repo": "test/ergo-mc", "revision": "0123456789012345678901234567890123456789"},
            "original_core_dtype": "BF16",
            "shared_inventory_sha256": shared_digest,
            "variants": variants,
        })
        .to_string(),
    )
    .unwrap();
}

/// Derived real native AOT declarations in `share/PROGRAMS.json` for Ergo
/// placement tests; the linked registry replaces legacy local packages.
pub fn write_ergo_installed_inventory(dir: &Path) -> std::path::PathBuf {
    let share = dir.join("share");
    fs::create_dir_all(&share).unwrap();
    // Header-only records taken from the CPU SM120 static core export. The
    // checkpoint/AOT contract test compares every retained field to the producer.
    let mut programs: Vec<serde_json::Value> = serde_json::from_str(
        include_str!("fixtures/ergo-sm120-static-projections.json")).unwrap();
    // The compact native FP8 path must use the actual CPU-exported fixed
    // W8A16 route, not an invented live-row-tiled declaration.
    programs.extend(serde_json::from_str::<Vec<serde_json::Value>>(
        include_str!("fixtures/ergo-sm120-static-fp8.json")).unwrap());
    // Exact E2 CPU SM120 W4A4 BF16 local partial declarations from
    // combined descriptor receipt at ec101ea80e69d9.
    let partials: Vec<serde_json::Value> = serde_json::from_str(
        include_str!("fixtures/ergo-sm120-mxfp4-partials.json")).unwrap();
    // The exporter writes an `ergo_mxfp4_a8_*` twin of each W4A4 record for
    // ERGO_EXPERT_ACTIVATIONS (default a8): the same ABI and geometry with
    // `activations: a8` and the A8 scratch.
    let a8: Vec<serde_json::Value> = partials.iter().map(|record| {
        let mut twin = record.clone();
        let slice = record["geometry"]["slice"].as_u64().unwrap() as usize;
        let capacity = record["capacity_rows"].as_u64().unwrap() as usize;
        twin["name"] = json!(record["name"].as_str().unwrap().replacen("ergo_mxfp4_", "ergo_mxfp4_a8_", 1));
        twin["geometry"]["activations"] = json!("a8");
        twin["params"]["activations"] = json!("a8");
        twin["scratch_bytes_at_capacity"]["scratch"] = json!(cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(
            slice, capacity, cuteafd_ffi::ergo::ExpertActivations::A8).unwrap());
        for receipt in ["prior_header_sha256", "prior_object_sha256", "prior_capacity"] {
            twin.as_object_mut().unwrap().remove(receipt);
        }
        twin
    }).collect();
    programs.extend(partials);
    programs.extend(a8);
    // Actual #4752 SM120 grouped K4 MUL1 AOT receipt, not legacy package claims.
    programs.extend(serde_json::from_str::<Vec<serde_json::Value>>(
        include_str!("fixtures/ergo-sm120-exl3-grouped.json")).unwrap());
    let trellis: serde_json::Value = serde_json::from_str(
        include_str!("fixtures/ergo-sm120-static-trellis.json")).unwrap();
    programs.extend(trellis["programs"].as_array().unwrap().iter().cloned());
    let manifest = share.join("PROGRAMS.json");
    fs::write(
        &manifest,
        serde_json::to_vec(&json!({
            "programs": programs,
            "families": trellis["families"],
            "capacities": {"max_context": 1048576}
        }))
        .unwrap(),
    )
    .unwrap();
    manifest
}

/// Write a header-complete Qwen4-35B-A3B-FP8 snapshot (with bundled 2048-width vision tower)
/// and sealed union `ProgramKit` sidecar beside `PROGRAMS.json`, returning the manifest path.
#[cfg(any(test, feature = "test-support"))]
pub fn write_qwen4_moe_fixture(
    snapshot_dir: &Path,
    kit_dir: &Path,
    attach_spark: bool,
) -> anyhow::Result<std::path::PathBuf> {
    use crate::placement::families::qwen4::moe_plan::fixture::{
        build_union_program_kit, synthetic_qwen4_moe_checkpoint,
    };
    use cuteafd_core::DType;
    let ckpt = synthetic_qwen4_moe_checkpoint()?;
    let tensors: Vec<_> = ckpt
        .tensors
        .iter()
        .map(|entry| {
            let dtype = match &entry.meta.dtype {
                DType::Bf16 => "BF16",
                DType::F32 => "F32",
                DType::F8E4M3 => "F8_E4M3",
                DType::I64 => "I64",
                other => panic!("unexpected Qwen4 MoE dtype {other:?}"),
            };
            t(entry.meta.name.clone(), dtype, &entry.meta.shape)
        })
        .collect();
    write_snapshot(snapshot_dir, &ckpt.config, &tensors, None);
    fs::create_dir_all(kit_dir)?;
    let (manifest_path, _lib_path) = build_union_program_kit(kit_dir, attach_spark)?;
    Ok(manifest_path)
}


#[cfg(test)]
mod template_measurements {
    use super::*;

    #[test]
    #[ignore = "explicit fixture-generation vs planner phase measurement"]
    fn complete_header_template_clones_preserve_plans_and_private_mutations() {
        for (name, build, options) in [
            ("muse", write_muse_spark_complete_headers as fn(&Path),
                SimCluster::two_rtx_256g_host(6).plan_options()),
            ("step5", write_step5_complete_headers as fn(&Path),
                SimCluster::rtx_pro(2, 6).host_gib(128, 128).plan_options()),
            ("kimi", write_kimi_complete_headers as fn(&Path),
                SimCluster::two_rtx_256g_host(6).plan_options()),
        ] {
            let first = tempfile::tempdir().unwrap();
            let second = tempfile::tempdir().unwrap();
            let started = std::time::Instant::now();
            build(first.path());
            let generated = started.elapsed();
            let started = std::time::Instant::now();
            build(second.path());
            let cloned = started.elapsed();
            assert_eq!(std::fs::read(first.path().join("config.json")).unwrap(),
                std::fs::read(second.path().join("config.json")).unwrap());
            let started = std::time::Instant::now();
            let input = BudgetedPlanInput::open(first.path()).unwrap();
            let open = started.elapsed();
            assert!(input.checkpoint().missing_shards.is_empty());
            let mut options = options;
            if name == "muse" {
                options.layout.as_mut().unwrap().workspace_manifest = Some(write_muse_exl3_capacities(&first.path().join("image")));
            } else if name == "step5" {
                let manifest = step5_native_manifest(first.path());
                install_step5_exl3_rtx_package(&manifest);
                options.layout.as_mut().unwrap().workspace_manifest = Some(manifest);
            } else {
                options.layout.as_mut().unwrap().workspace_manifest = Some(write_kimi_installed_inventory(first.path(), false));
            }
            let started = std::time::Instant::now();
            let report = input.plan(&options).unwrap();
            let plan = started.elapsed();
            assert!(report.missing_shards.is_empty());
            eprintln!("complete-header-fixture {name}: initial={generated:?} clone={cloned:?} open={open:?} plan={plan:?}");
            std::fs::write(first.path().join("config.json"), "changed").unwrap();
            assert!(serde_json::from_slice::<Value>(&std::fs::read(second.path().join("config.json")).unwrap()).is_ok());
        }
    }
}

/// The official Qwen4-35B-A3B `config.json` (7e689cc8) with an MC EXL3 declaration in place
/// of its FP8 `quantization_config`, as MCQ writes the original view (`codebook`: mcg, mul1
/// or fitq; routed `bits`). The BF16 source and FP8 configs are identical apart from that section.
pub fn qwen4_moe_mc_config(codebook: &str, bits: usize) -> Value {
    let mut config: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen4_moe_text_config.json"))
        .expect("qwen4_moe text config fixture");
    let excerpt: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen4_moe_fp8_first_expert.json"))
        .expect("qwen4_moe FP8 excerpt fixture");
    config["vision_config"] = excerpt["vision_config"].clone();
    // FITQ t2p5 (width key 25, #631) declares its 2.5 bits per weight.
    let declared = if bits == crate::formats::exl3_storage::FITQ_T2P5 {
        json!(crate::formats::exl3_storage::bits_per_weight(bits))
    } else { json!(bits) };
    let mut declaration = json!({"quant_method": "exl3", "format": "exl3", "checkpoint_format": "exl3", "bits": declared,
        "codebook": codebook});
    if let Some(multiplier) = match codebook { "mul1" => Some(0x83DC_D12Du64), _ => None } {
        declaration["codebook_multiplier"] = json!(multiplier);
    }
    config["quantization_config"] = declaration;
    config
}

/// One EXL3 projection `[n, k]` at `bits` in `codebook` (mcg, mul1 or fitq: FITQ's
/// `.fitq` marker plus its `fitq_srow` F16 `[n]` row scale).
pub fn exl3_codebook(name: &str, n: usize, k: usize, bits: usize, codebook: &str) -> Vec<Tensor> {
    match codebook {
        "mcg" => exl3(name, n, k, bits),
        "mul1" => exl3_mul1(name, n, k, bits),
        "fitq" => vec![
            t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, crate::formats::exl3_storage::trellis_width(bits)]),
            t(format!("{name}.suh"), "F16", &[k]),
            t(format!("{name}.svh"), "F16", &[n]),
            t(format!("{name}.fitq_srow"), "F16", &[n]),
            t(format!("{name}.fitq"), "I32", &[]),
        ],
        other => panic!("unknown EXL3 codebook {other}"),
    }
}

/// A complete synthetic MC checkpoint of Qwen4-35B-A3B in the #607 contract (section 5):
/// every tensor of the official publication at its exact header, with the target layers'
/// routed experts as per-expert uniform K`bits` EXL3 in `codebook`, the MTP module in source
/// BF16 with its routed experts as the two fused HF stacks every published MC quant keeps
/// (`mtp.layers.0.mlp.experts.gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I]), the PLE
/// table as 128 unscaled E4M3 shards plus one BF16 scale, and three core views (BF16
/// original, K6/K8 trellis over the keep-list). Headers only: payloads are sparse holes.
pub fn write_qwen4_moe_mc_snapshot(dir: &Path, codebook: &'static str, bits: usize) {
    header_templates::snapshot(dir, &format!("qwen4-moe-mc-{codebook}-k{bits}-v2"), |dir| {
        write_qwen4_moe_mc_snapshot_uncached(dir, codebook, bits, None)
    });
}

/// MCQ #718: retain the two BF16 stacks in original and index one packed
/// expert shard from both compact views at the target package's routed width.
pub fn write_qwen4_moe_mc_snapshot_with_drafter(dir: &Path, codebook: &'static str, bits: usize) {
    header_templates::snapshot(dir, &format!("qwen4-moe-mc-{codebook}-k{bits}-drafter-v2"), |dir| {
        write_qwen4_moe_mc_snapshot_uncached(dir, codebook, bits, Some(bits))
    });
}

pub(crate) fn write_qwen4_moe_mc_snapshot_uncached(dir: &Path, codebook: &str, bits: usize, draft_bits: Option<usize>) {
    let drafter = draft_bits.is_some();
    let mut native_draft = Vec::new();
    let mut compact_draft = Vec::new();
    use crate::families::qwen4::{Qwen4Attention, Qwen4Config};
    let config = qwen4_moe_mc_config(codebook, bits);
    let cfg = Qwen4Config::from_moe_hf(&config).expect("qwen4_moe geometry");
    let (h, i, hc, shared) = (cfg.hidden, cfg.moe_intermediate, cfg.hc_width(), cfg.shared_intermediate);
    let mut tensors = vec![t("lm_head.weight", "BF16", &[cfg.vocab_size, h]),
        t("model.language_model.embed_tokens.weight", "BF16", &[cfg.vocab_size, h])];
    let mut core = std::collections::BTreeMap::new();
    let mixer = |tensors: &mut Vec<Tensor>, root: &str, inject: bool| {
        tensors.push(t(format!("{root}.hc_norm.weight"), "BF16", &[hc]));
        tensors.push(t(format!("{root}.input_mix_weight_down.weight"), "BF16", &[cfg.hc_lowrank, hc]));
        tensors.push(t(format!("{root}.input_mix_weight_up.weight"), "BF16", &[hc, cfg.hc_lowrank]));
        if inject { tensors.push(t(format!("{root}.block_inject_weight.weight"), "BF16", &[cfg.hc_count, hc])); }
    };
    for (root, count) in [("model.language_model", cfg.layers), ("mtp", cfg.mtp_layers)] {
        mixer(&mut tensors, &format!("{root}.hyper_connection_mixer"), false);
        for layer in 0..count {
            let stem = format!("{root}.layers.{layer}");
            let mut dense = vec![(format!("{stem}.mlp.gate.weight"), vec![cfg.experts, h]),
                (format!("{stem}.mlp.shared_expert.gate_proj.weight"), vec![shared, h]),
                (format!("{stem}.mlp.shared_expert.up_proj.weight"), vec![shared, h]),
                (format!("{stem}.mlp.shared_expert.down_proj.weight"), vec![h, shared]),
                (format!("{stem}.mlp.shared_expert_gate.weight"), vec![1, h])];
            for site in ["attn_hyper_connection", "mlp_hyper_connection"] { mixer(&mut tensors, &format!("{stem}.{site}"), true); }
            if root == "mtp" || cfg.attention[layer] == Qwen4Attention::Full {
                let (q, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
                let a = format!("{stem}.self_attn");
                dense.extend([(format!("{a}.q_proj.weight"), vec![2 * q, h]), (format!("{a}.k_proj.weight"), vec![kv, h]),
                    (format!("{a}.v_proj.weight"), vec![kv, h]), (format!("{a}.o_proj.weight"), vec![h, q]),
                    (format!("{a}.q_norm.weight"), vec![cfg.head_dim]), (format!("{a}.k_norm.weight"), vec![cfg.head_dim]),
                    (format!("{a}.indexer.index_qk_proj.weight"), vec![(cfg.index_heads + 1) * cfg.index_head_dim, h]),
                    (format!("{a}.indexer.k_layernorm.weight"), vec![cfg.index_head_dim]),
                    (format!("{a}.indexer.q_layernorm.weight"), vec![cfg.index_head_dim])]);
            } else {
                let a = format!("{stem}.linear_attn");
                let (v, c, out) = (cfg.gdn_value_heads, cfg.gdn_conv_width(), cfg.gdn_value_width());
                dense.extend([(format!("{a}.A_log"), vec![v]), (format!("{a}.dt_bias"), vec![v]),
                    (format!("{a}.conv1d.weight"), vec![c, 1, cfg.conv_kernel]), (format!("{a}.in_proj_a.weight"), vec![v, h]),
                    (format!("{a}.in_proj_b.weight"), vec![v, h]), (format!("{a}.in_proj_qkv.weight"), vec![c, h]),
                    (format!("{a}.in_proj_z.weight"), vec![out, h]), (format!("{a}.norm.weight"), vec![cfg.gdn_head_dim]),
                    (format!("{a}.out_proj.weight"), vec![h, out])]);
            }
            for (name, shape) in dense {
                let stem = name.strip_suffix(".weight").unwrap_or(&name);
                if root != "mtp" && crate::families::qwen4::core::compact_core_shape(&cfg, stem).is_some() {
                    core.insert(name.clone(), shape.clone());
                }
                tensors.push(t(name, "BF16", &shape));
            }
            let bits = if root == "mtp" { draft_bits.unwrap_or(bits) } else { bits };
            let routed = if root == "mtp" {
                let original = if drafter { &mut native_draft } else { &mut tensors };
                original.push(t(format!("{stem}.mlp.experts.gate_up_proj"), "BF16", &[cfg.experts, 2 * i, h]));
                original.push(t(format!("{stem}.mlp.experts.down_proj"), "BF16", &[cfg.experts, h, i]));
                if !drafter { continue; }
                &mut compact_draft
            } else { &mut tensors };
            for expert in 0..cfg.experts {
                for (proj, n, k) in [("gate", i, h), ("up", i, h), ("down", h, i)] {
                    routed.extend(exl3_codebook(&format!("{stem}.mlp.experts.{expert}.{proj}_proj"), n, k, bits,
                        codebook));
                }
            }
        }
    }
    core.insert("lm_head.weight".into(), vec![cfg.vocab_size, h]);
    for (name, shape) in [("fc_embedding.weight", vec![h, h]), ("fc_hidden.weight", vec![h, h]),
        ("pre_fc_norm_embedding.weight", vec![h]), ("pre_fc_norm_hidden.weight", vec![hc])] {
        tensors.push(t(format!("mtp.{name}"), "BF16", &shape));
    }
    let ple = format!("model.language_model.layers.{}.ple", cfg.ple_layers[0]);
    for (name, shape) in [("conv1d.weight", vec![hc, 1, cfg.ple_conv]), ("key_proj.weight", vec![hc, h]),
        ("norm_key.weight", vec![hc]), ("norm_query.weight", vec![hc]), ("norm_conv.weight", vec![hc]),
        ("value_proj.weight", vec![h, h])] {
        tensors.push(t(format!("{ple}.{name}"), "BF16", &shape));
    }
    for (name, size) in [("layer_multipliers", cfg.ngram_size), ("ngram_heads_offsets", cfg.ple_rows()),
        ("ngram_heads_vocab_sizes", cfg.ple_rows())] {
        tensors.push(t(format!("{ple}.ple_embedding.{name}"), "I64", &[size]));
    }
    let rows = (crate::families::qwen4::NgramHasher::from_config(cfg.vocab_size, 10_000_000, cfg.ngram_size,
        cfg.heads_per_ngram, 0, 1234, cfg.eos).rows() as usize).next_multiple_of(512);
    for shard in 0..128 {
        tensors.push(t(format!("{ple}.ple_embedding.ngram_embedding.shard_{shard}.weight"), "F8_E4M3",
            &[rows / 128, cfg.ple_dim / cfg.ple_rows()]));
    }
    tensors.push(t(format!("{ple}.ple_embedding.ngram_embedding.weight_scale"), "BF16", &[1]));
    for (name, shape) in [("patch_embed.proj.weight", vec![1152, 3, 2, 16, 16]), ("patch_embed.proj.bias", vec![1152]),
        ("pos_embed.weight", vec![2304, 1152]), ("merger.norm.weight", vec![1152]), ("merger.norm.bias", vec![1152]),
        ("merger.linear_fc1.weight", vec![4608, 4608]), ("merger.linear_fc1.bias", vec![4608]),
        ("merger.linear_fc2.weight", vec![h, 4608]), ("merger.linear_fc2.bias", vec![h])] {
        tensors.push(t(format!("model.visual.{name}"), "BF16", &shape));
    }
    for block in 0..27 {
        let root = format!("model.visual.blocks.{block}");
        for (proj, n, k) in [("attn.qkv", 3456, 1152), ("attn.proj", 1152, 1152), ("mlp.linear_fc1", 4304, 1152),
            ("mlp.linear_fc2", 1152, 4304)] {
            tensors.push(t(format!("{root}.{proj}.weight"), "BF16", &[n, k]));
            tensors.push(t(format!("{root}.{proj}.bias"), "BF16", &[n]));
        }
        for norm in ["norm1", "norm2"] {
            tensors.push(t(format!("{root}.{norm}.weight"), "BF16", &[1152]));
            tensors.push(t(format!("{root}.{norm}.bias"), "BF16", &[1152]));
        }
    }
    write_mc_views(dir, &config, &tensors, &core, &Default::default(), &native_draft, &compact_draft);
    // The manifest's codebook declaration (#607 contract 5.1): MCG/MUL1 name their multiplier,
    // FITQ requires its feature and declares none.
    let path = dir.join(super::checkpoint::mc::MC_MANIFEST);
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    match codebook {
        "fitq" => manifest["required_features"] = json!([super::checkpoint::mc::FITQ_FEATURE]),
        "mcg" => manifest["exl3_codebook"] = json!({"name": "mcg", "multiplier": 0xCBAC_1FEDu64}),
        _ => manifest["exl3_codebook"] = json!({"name": "mul1", "multiplier": 0x83DC_D12Du64}),
    }
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
}

/// The dense_trellis_k6 row policies and their input/core/output programs for every whole
/// projection of a Qwen4 MoE compact core (`core`, the view's keep-list): one per
/// `(K, N, codebook, width)`, the LM head with F32 output. Merged into a test PROGRAMS.json
/// beside the qwen4moe kit (#610).
pub fn qwen4_moe_compact_programs(
    core: &std::collections::BTreeMap<String, crate::formats::trellis_core::CoreProjection>) -> Value {
    let mut policies = std::collections::BTreeMap::new();
    let mut programs = Vec::new();
    for (stem, projection) in core {
        let [n, k] = projection.shape;
        let bits = projection.bits;
        let book = projection.codebook.native_name(bits);
        let output = if stem == "lm_head" { "f32" } else { "bf16" };
        let shape = format!("qwen4moe_k{k}_n{n}_{book}_b{bits}_{output}");
        if policies.contains_key(&shape) { continue; }
        let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
        policies.insert(shape.clone(), json!({"shape":shape,"input_features":k,"output_features":n,
            "sharded_side":1,"codebook":book,"bits":bits,"native_input":routes[0],"native_program":routes[1],
            "output_program":routes[2]}));
        let geometries = [json!({"features":k,"input_dtype":"bf16","max_rows":4096}),
            json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,
                "sharded_side":1,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                "splits":k.div_ceil(1024),"ctas_per_sm":4}),
            json!({"features":n,"output_dtype":output,"max_rows":4096})];
        let pointers = [vec!["input", "suh", "rotated", "input_block_scales"],
            vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
            vec!["input", "svh", "output"]];
        for i in 0..3 {
            programs.push(json!({"name":format!("dense_trellis_k6_{}", routes[i]),"capacity_rows":4096,
                "geometry":geometries[i],
                "pointers":pointers[i].iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
                "scalars":vec![json!({"type":"int32"}); if i == 1 { 3 } else { 2 }],
                "scratch_bytes_at_capacity":if i == 1 { json!({"partial":4096*k.div_ceil(1024)*n*4}) } else { json!({}) }}));
        }
    }
    json!({"families":{"dense_trellis_k6":{"abi_version":1,
        "row_policies":policies.into_values().collect::<Vec<_>>()}},"programs":programs})
}

/// The shared native block-FP8 projections (`native_attention_*`) an fp8-compact Qwen4 MoE
/// core binds (`core`, the converted keep-list): per `(K, N)` the decode GEMV stage (`m64`, and
/// `m128` with `wide`) and the prefill `m4096` stage in BF16, and the vocabulary head's F32
/// decode stages, each in the shared ABI with its one 256-byte scratch plane (#613).
pub fn qwen4_moe_fp8_programs(core: &std::collections::BTreeMap<String, [usize; 2]>, wide: bool) -> Value {
    use cuteafd_ffi::draft_projection::ProjectionOutput;
    let mut programs = std::collections::BTreeMap::new();
    for (stem, &[n, k]) in core {
        let head = stem == "lm_head";
        let output = if head { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
        let mut stages = vec![(64usize, 64usize)];
        if wide { stages.push((128, 128)); }
        if !head { stages.push((4096, 64)); }
        for (capacity, decode_rows) in stages {
            let name = format!("native_attention_n{n}_k{k}_m{capacity}{}", if head { "_f32" } else { "" });
            let pointers = ["x", "weight", "scales", "out", "scratch"].map(|name| json!({"name": name}));
            programs.insert(name.clone(), json!({"name": name, "capacity_rows": capacity,
                "pointers": pointers,
                "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": {"input_features": k, "output_features": n, "output_dtype": output.torch_dtype(),
                    "max_rows": capacity, "decode_rows": decode_rows, "scale_block": 128,
                    "storage": "row_major_e4m3", "reduction": format!("canonical_fp8_gemv{decode_rows}_w8a16")}}));
        }
    }
    json!({"families": {"native_attention": {"scale_block": 128, "decode_rows": 64}},
        "programs": programs.into_values().collect::<Vec<_>>()})
}

/// The installed `exl3-qwen4moe-k<tiers>[-mul1|-fitq]` RTX package beside `manifest`
/// (PROGRAMS.json): `rtx-tp1` (I512) and `rtx-tp2` (I256) BF16-input FP32-sum exports at every
/// capacity, plus `m<capacity>-a8` prefill siblings above the decode capacities exactly for the
/// FITQ tier sets whose packages the packager ships with A8 programs: split t4/t6 and SyAv t2/t3
/// (#629). Any other FITQ tier set (t2p5, #631, cooperative A16 only) gets none, so the A16
/// fallback is what a test of it exercises.
pub fn install_qwen4_moe_exl3_rtx_package(manifest: &Path, codebook: &str, bits: [usize; 2]) {
    use crate::formats::exl3_storage::{FITQ_SPLIT_TIERS, FITQ_SYAV_TIERS};
    let book = crate::Exl3Codebook::from_marker(codebook).expect("EXL3 codebook");
    let package = book.package_name("qwen4moe", &bits);
    let a8 = book == crate::Exl3Codebook::Fitq && (bits == FITQ_SPLIT_TIERS || bits == FITQ_SYAV_TIERS);
    for (tp, intermediate) in [(1u64, 512u64), (2, 256)] {
        let root = manifest.parent().unwrap().join(format!("exl3/{package}/rtx-tp{tp}"));
        for capacity in crate::placement::inventory::exl3_capacities(4096) {
            let mut exports = vec![(format!("m{capacity}"), None)];
            if a8 && capacity > u64::from(super::fitq_prefill::ROUTED_DECODE_ROWS) {
                exports.push((format!("m{capacity}-a8"), Some("a8")));
            }
            for (directory, activations) in exports {
                let path = root.join(directory);
                fs::create_dir_all(&path).unwrap();
                let mut value = json!({"capacity": capacity, "hidden": 2048, "experts": 256,
                    "intermediate": intermediate, "top_k": 8, "bits": bits, "output_dtype": "fp32",
                    "trellis_lut": {"bytes": 32}, "buffers": {"scratch": {"allocation": "scratch", "dtype": "f32",
                        "bytes": capacity * intermediate * if activations.is_some() { 3 } else { 2 },
                        "zero_on_create": false}}});
                if codebook != "mcg" { value["codebook"] = json!(codebook); }
                if let Some(activations) = activations { value["activations"] = json!(activations); }
                fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&value).unwrap()).unwrap();
            }
        }
    }
}
