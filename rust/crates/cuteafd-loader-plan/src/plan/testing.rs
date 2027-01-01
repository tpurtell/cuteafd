//! Plan-layer checkpoint & simulated-host fixtures (Layer 1C).
pub use cuteafd_loader_placement::plan::testing::*;
pub use env::SimCluster;
use std::fs;
use std::path::Path;

pub mod env;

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
            gpu_count: 2, gpu_bytes: cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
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
pub fn injected_host_memory() -> anyhow::Result<Option<(u64, u64)>> {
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


/// Combined CPU-time budget for [`BudgetedPlanInput::plan`], which charges first-use checkpoint
/// open together with catalog, report, layout and admission work on the calling thread.
pub const FULL_PLAN_CPU_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);


/// Shared full-plan CPU budget, including first-use metadata rather than only a warm report.
pub struct BudgetedPlanInput {
    input: super::PlanInput,
    host: SimulatedHost,
    open_cpu: std::time::Duration,
    open_cpu_charged: std::sync::atomic::AtomicBool,
}


impl BudgetedPlanInput {
    pub fn open_with_families(snapshot: &Path, families: &'static [&'static dyn super::Family]) -> anyhow::Result<Self> {
        Self::open_on_with_families(snapshot, SimulatedHost::raptor(), families)
    }

    pub fn open_on_with_families(snapshot: &Path, host: SimulatedHost, families: &'static [&'static dyn super::Family]) -> anyhow::Result<Self> {
        let before = thread_cpu_time();
        let input = super::PlanInput::open_with_families(snapshot, families)?;
        let open_cpu = thread_cpu_time().saturating_sub(before);
        Ok(Self { input, host, open_cpu, open_cpu_charged: std::sync::atomic::AtomicBool::new(false) })
    }

    pub fn open_view_with_families(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, families: &'static [&'static dyn super::Family]) -> anyhow::Result<Self> {
        let before = thread_cpu_time();
        let input = super::PlanInput::open_view_with_families(view, families)?;
        let open_cpu = thread_cpu_time().saturating_sub(before);
        Ok(Self { input, host: SimulatedHost::raptor(), open_cpu, open_cpu_charged: std::sync::atomic::AtomicBool::new(false) })
    }

    pub fn from_checkpoint_with_families(checkpoint: super::Checkpoint, families: &'static [&'static dyn super::Family]) -> Self {
        Self {
            input: super::PlanInput::from_checkpoint_with_families(checkpoint, families),
            host: SimulatedHost::raptor(),
            open_cpu: std::time::Duration::ZERO,
            open_cpu_charged: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn raw(&self) -> &super::PlanInput { &self.input }

    pub fn checkpoint(&self) -> &super::Checkpoint { self.input.checkpoint() }

    pub fn expert_catalog(&self) -> anyhow::Result<&cuteafd_loader_placement::OfficialV41Catalog> { self.input.expert_catalog() }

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
    pub fn plan_with_cpu_limit(&self, options: &super::PlanOptions, limit: std::time::Duration)
        -> Result<super::PlanReport, super::PlanError> {
        let mut options = options.clone();
        #[cfg(any(test, feature = "test-support"))]
        {
            options.inventory_host_memory.get_or_insert_with(|| self.host.host_ram);
            let manifest = self.checkpoint().snapshot.join("share/PROGRAMS.json");
            if matches!(self.checkpoint().config["model_type"].as_str(), Some("deepseek_v4" | "deepseek_v41"))
                && manifest.is_file() { options.inventory_workspace_manifest = Some(manifest); }
        }
        if let Some(layout) = &mut options.layout {
            // Synthetic worlds 7/8 repeat an explicitly measured serving-host capacity;
            // production's serving pool remains the six RoCE hosts.
            if options.placement.spark_ranks() > 6 && layout.spark_rank_bytes.len() == 6 {
                layout.spark_rank_bytes.extend([cuteafd_loader_placement::serving_capacity::spark_memory::measured_bytes("ostrich").unwrap(); 2]);
                if layout.spark_rank_parts.len() == 6 {
                    layout.spark_rank_parts.extend([cuteafd_loader_placement::serving_capacity::spark_memory::census_parts("ostrich").unwrap(); 2]);
                }
            }
            layout.host_memory.get_or_insert_with(|| self.host.host_ram);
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


/// A GLM 5.3 DFlash2 drafter snapshot: `glm5_dflash2_config` and its BF16
/// `model.safetensors` (every tensor the loader requires, sparse payload).
pub fn write_glm5_dflash2_drafter(dir: &Path) {
    let config = glm5_dflash2_config();
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let shapes = crate::draft_physical::GlmDflashConfig::from_value(&config).unwrap().tensor_shapes();
    write_safetensors(&dir.join("model.safetensors"),
        &shapes.iter().map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
}



pub fn plan_with_families(snapshot: &Path, options: &super::PlanOptions,
    families: &'static [&'static dyn super::Family]) -> Result<super::PlanReport, super::PlanError> {
    #[cfg(any(test, feature = "test-support"))]
    let options = {
        let mut options = options.clone();
        options.inventory_host_memory.get_or_insert_with(|| SimulatedHost::raptor().host_ram);
        if let Some(layout) = &mut options.layout {
            layout.host_memory.get_or_insert_with(|| SimulatedHost::raptor().host_ram);
        }
        options
    };
    #[cfg(any(test, feature = "test-support"))]
    let options = &options;
    within_cpu_limit(PLAN_CPU_LIMIT, "plan", || super::PlanInput::open_with_families(snapshot, families)
        .map_err(|error| error.context(format!("reading checkpoint at {}", snapshot.display())))?
        .plan(options))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{
        layout::{planner_host_memory, HostMemorySample, LayoutOptions},
        spec::{Component, ModelSpec, TensorRole},
        ConfigError, ExpertPlacement, Family, FamilyModel, Hint, PlanInput, PlanOptions,
        PlanReport, RuntimeStatus,
    };
    use cuteafd_core::memory_layout::MemoryLayout;
    use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
    use std::sync::Mutex;

    static OBSERVED_HOST_MEMORY: Mutex<Option<(u64, u64)>> = Mutex::new(None);
    static PROBE_FAMILY: ProbeFamily = ProbeFamily;
    static PROBE_FAMILIES: &[&dyn Family] = &[&PROBE_FAMILY];

    struct ProbeFamily;
    struct ProbeModel(ModelSpec);

    impl FamilyModel for ProbeModel {
        fn spec(&self) -> &ModelSpec { &self.0 }
        fn contract_admission(&self) -> bool { true }
        fn placement(
            &self,
            _input: &PlanInput,
            _report: &mut PlanReport,
            options: &mut LayoutOptions,
            _requested: ExpertPlacement,
        ) -> Option<anyhow::Result<MemoryLayout>> {
            let observed = planner_host_memory(options.host_memory, HostMemorySample::Raw);
            match observed {
                Ok(memory) => {
                    *OBSERVED_HOST_MEMORY.lock().unwrap() = Some(memory);
                    Some(Ok(MemoryLayout {
                        devices: Vec::new(),
                        pool_tokens: 0,
                        waste: Vec::new(),
                        notes: Vec::new(),
                    }))
                }
                Err(error) => Some(Err(error)),
            }
        }
    }

    impl Family for ProbeFamily {
        fn id(&self) -> &'static str { "qwen3_5" }
        fn detect(&self, _checkpoint: &Checkpoint) -> bool { true }
        fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Planned }
        fn open(&self, _checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            Ok(Box::new(ProbeModel(ModelSpec {
                family: "qwen3_5",
                architecture: "ProbeForCausalLM".into(),
                hidden: 64,
                vocab: 128,
                layers: Vec::new(),
                moe: None,
                speculator: None,
                tables: Vec::new(),
                vision: false,
                notes: Vec::new(),
            })))
        }
        fn classify(&self, _spec: &ModelSpec, _name: &str) -> Option<TensorRole> { None }
        fn component_hint(&self, _component: Component) -> Option<Hint> { None }
    }

    #[test]
    fn plan_with_families_injects_raptor_ram_by_default_and_honors_explicit_overrides() {
        let dir = tempfile::tempdir().unwrap();
        write_snapshot(dir.path(), &serde_json::json!({"model_type": "probe"}), &[], None);
        let raptor = SimulatedHost::raptor().host_ram;

        // 1. Inventory-only PlanOptions::default() gets synthetic raptor RAM.
        *OBSERVED_HOST_MEMORY.lock().unwrap() = None;
        plan_with_families(dir.path(), &PlanOptions::default(), PROBE_FAMILIES).unwrap();
        assert_eq!(*OBSERVED_HOST_MEMORY.lock().unwrap(), Some(raptor));

        // 2. Explicit layout with host_memory: None (what external crates get from
        //    LayoutOptions::default()) gets synthetic raptor RAM.
        *OBSERVED_HOST_MEMORY.lock().unwrap() = None;
        let opts_none = PlanOptions {
            layout: Some(LayoutOptions { host_memory: None, ..Default::default() }),
            ..Default::default()
        };
        plan_with_families(dir.path(), &opts_none, PROBE_FAMILIES).unwrap();
        assert_eq!(*OBSERVED_HOST_MEMORY.lock().unwrap(), Some(raptor));

        // 3. Explicit layout.host_memory override is preserved (e.g. tight-host tests).
        let tight = (16 << 30, 8 << 30);
        *OBSERVED_HOST_MEMORY.lock().unwrap() = None;
        let opts_tight = PlanOptions {
            layout: Some(LayoutOptions { host_memory: Some(tight), ..Default::default() }),
            ..Default::default()
        };
        plan_with_families(dir.path(), &opts_tight, PROBE_FAMILIES).unwrap();
        assert_eq!(*OBSERVED_HOST_MEMORY.lock().unwrap(), Some(tight));

        // 4. Explicit inventory_host_memory override is preserved in both plan_with_families
        //    and BudgetedPlanInput.
        let custom_inventory = (24 << 30, 12 << 30);
        *OBSERVED_HOST_MEMORY.lock().unwrap() = None;
        let opts_inventory = PlanOptions {
            inventory_host_memory: Some(custom_inventory),
            ..Default::default()
        };
        plan_with_families(dir.path(), &opts_inventory, PROBE_FAMILIES).unwrap();
        assert_eq!(*OBSERVED_HOST_MEMORY.lock().unwrap(), Some(custom_inventory));

        *OBSERVED_HOST_MEMORY.lock().unwrap() = None;
        BudgetedPlanInput::open_with_families(dir.path(), PROBE_FAMILIES)
            .unwrap()
            .plan(&opts_inventory)
            .unwrap();
        assert_eq!(*OBSERVED_HOST_MEMORY.lock().unwrap(), Some(custom_inventory));
    }
}
