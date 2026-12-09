//! The prefix cache's serving knobs and host tier setup, shared by every generic family
//! (`cuteafd_engine::prefix` does the work; each family implements `PrefixFamily`).
use anyhow::Result;
use cuteafd_engine::prefix::{FamilyLayout, PointPolicy};
use cuteafd_ffi::CuteafdDeviceBuffer;

#[path = "prefix/budget.rs"]
pub(crate) mod budget;
pub(crate) use budget::HostBudget;
pub(crate) mod cuda_copy;
pub(crate) mod copy_stream;
pub(crate) mod host_copy;
pub(crate) mod remote_copy;
pub(crate) use copy_stream::{PrefixCopies, Reader};
pub(crate) use cuda_copy::CudaCopyEngine;
pub(crate) use host_copy::{HostCopyEngine, HostTier, SparkKvTierSpec};

/// CPU-only registration oracle using the same Regions::check as the W32
/// CUDA/remote CopyEngines. Callers supply address extents only; no memory
/// is allocated, read, dereferenced or copied by this helper.
#[cfg(test)]
pub(crate) fn check_snapshot_registration_for_test(
    owners: &[CuteafdDeviceBuffer],
    ranges: &[cuteafd_hostcache::copy::DeviceRange],
) -> Result<()> {
    let regions = cuda_copy::Regions::new(owners)?;
    ranges.iter().try_for_each(|&range| regions.check(range))
}


/// The prefix cache's knobs.
#[derive(Debug, Clone, clap::Args)]
pub(crate) struct PrefixArgs {
    /// Experimental MiMo DFlash context in positional prefix marks (default off; qualification: https://github.com/tpurtell/cuteafd/issues/41).
    #[arg(long, env = "CUTEAFD_MIMO_PREFIX_DRAFT", default_value_t = false)]
    pub mimo_prefix_draft: bool,
    #[arg(skip)]
    pub scoring_host_bytes: u64,
    /// Device snapshots per bank; the host tier is limited only by --host-cache-bytes.
    #[arg(long, env = "CUTEAFD_PREFIX_CACHE_ENTRIES", default_value_t = cuteafd_core::concurrency::AUTO_ENTRIES)]
    pub prefix_cache_entries: usize,
    /// Device mark budget in MiB. With host retention, two staging marks are reserved;
    /// host-off retains the legacy entry/budget count with two per decoding sequence plus two.
    #[arg(long, env = "CUTEAFD_PREFIX_CACHE_MARK_MIB", default_value_t = 2048)]
    pub prefix_cache_mark_mib: usize,
    /// Shortest prompt or turn worth a snapshot.
    #[arg(long, default_value_t = 64)]
    pub prefix_cache_min_tokens: usize,
    /// Pinned retained-prefix memory: auto sizes full-context KV for concurrency + 4,
    /// capped at min(32GiB, 25% of host RAM);
    /// a byte count fixes the quota (e.g. 64GiB), and 0 disables the host tier.
    #[arg(long, default_value_t = HostBudget::DEFAULT)]
    pub host_cache_bytes: HostBudget,
    /// Retained-prefix host tier placement (`auto`, `local`, or `spark`).
    /// `auto` and `local` are accepted on every family (`auto` stays local until hardware G2-G6
    /// qualification completes); `spark` attaches 2 MiB-striped Spark `remote-arena/kv` arenas via
    /// GPUDirect RDMA and is supported for DeepSeek V4.1 only (rejected fail-closed elsewhere).
    #[arg(long, env = "CUTEAFD_HOST_CACHE_PLACEMENT", value_enum, default_value_t = HostCachePlacementArg::Auto)]
    pub host_cache_placement: HostCachePlacementArg,
    /// KV tokens to keep free after host pressure eviction (0 disables batching).
    #[arg(long, default_value_t = cuteafd_core::prefix::DEFAULT_HOST_CACHE_EVICT_TOKENS)]
    pub host_cache_evict_tokens: u64,
    /// RAM kept outside an automatic pinned prefix pool, at least 10% of total RAM.
    #[arg(long, default_value_t = cuteafd_loader::placement::reserve::DEFAULT_HOST_FLOOR, value_parser = parse_bytes)]
    pub host_cache_headroom_bytes: u64,
    /// Shortest snapshot the host tier keeps. Families with positional marks clamp it to
    /// --prefix-cache-min-tokens: with the host tier on, their marks are staged and live on the host.
    #[arg(long, default_value_t = cuteafd_core::prefix::DEFAULT_HOST_CACHE_MIN_TOKENS)]
    pub host_cache_min_tokens: u32,
    /// Intermediate snapshot points (off by default; agentic sessions hit prompt-end and
    /// turn-end snapshots): one every N prefilled tokens at a chunk end (0 = none, e.g. 8192).
    #[arg(long, env = "CUTEAFD_PREFIX_POINT_GAP", default_value_t = 0)]
    pub prefix_point_gap: usize,
    /// Intermediate snapshot points at the last N message boundaries of the rendered prompt
    /// (before the generation prompt, before the last message, ...; 0 = none, e.g. 2).
    #[arg(long, env = "CUTEAFD_PREFIX_POINT_BOUNDARIES", default_value_t = 0)]
    pub prefix_point_boundaries: usize,
    /// Most intermediate points per prompt (the deepest are kept).
    #[arg(long, env = "CUTEAFD_PREFIX_POINTS_PER_REQUEST", default_value_t = 4)]
    pub prefix_points_per_request: usize,
    /// Partial reuse: MiMo replays the SWA window before the aligned common prefix
    /// (approximate); GLM 5.3 resumes at the last common page (exact: its pages are its whole
    /// state). Off: exact snapshot frontiers only. GLM 5.3 Flash has none (recurrent state).
    #[arg(long, env = "CUTEAFD_PREFIX_PARTIAL", value_enum, default_value_t = Toggle::Off)]
    pub prefix_partial: Toggle,
    /// Output limit and KV decode reservation (`--max-output-tokens`, `--kv-*`).
    #[command(flatten)]
    pub reserve: crate::shared::kv_reserve::ReserveArgs,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum HostCachePlacementArg {
    #[default]
    Auto,
    Local,
    Spark,
}

impl HostCachePlacementArg {
    pub(crate) const fn into_mode(self) -> cuteafd_core::remote_arena::HostCachePlacementMode {
        match self {
            Self::Auto => cuteafd_core::remote_arena::HostCachePlacementMode::Auto,
            Self::Local => cuteafd_core::remote_arena::HostCachePlacementMode::Local,
            Self::Spark => cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Toggle {
    On,
    Off,
}

/// The device mark arena's knobs for `lanes` decoding sequences ([`PrefixArgs::mark_rule`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkRule {
    pub lanes: usize,
    pub entries: usize,
    /// `--prefix-cache-mark-mib`, in bytes.
    pub budget_bytes: u64,
    pub host: bool,
}

impl MarkRule {
    /// Slots of the arena for marks of `mark_bytes` (every rank's part): what the runtime
    /// allocates (`MarkArena::slots_for`) and what its planner reserves
    /// ([`cuteafd_core::prefix::mark_slots_with_host`]). The budget holds whole marks, so the count
    /// depends on the exact mark bytes: size both sides from the same mark.
    pub fn slots(self, mark_bytes: usize) -> usize {
        cuteafd_core::prefix::mark_slots_with_host(self.lanes as u64, self.entries as u64, mark_bytes as u64,
            self.budget_bytes, self.host) as usize
    }
}

impl PrefixArgs {
    pub fn resolve_entries(&mut self, concurrency: usize) {
        if self.prefix_cache_entries == cuteafd_core::concurrency::AUTO_ENTRIES {
            self.prefix_cache_entries = cuteafd_core::concurrency::prefix_entries(concurrency as u64) as usize;
        }
        cuteafd_bench::context::set_resolved("prefix-cache-entries", &self.prefix_cache_entries.to_string());
    }

    pub fn with_scoring(&self, rows: usize, lane_rows: usize, vocab: usize) -> Result<Self> {
        let mut args = self.clone();
        args.scoring_host_bytes = cuteafd_core::memory_layout::host_logits_bytes(rows as u64, lane_rows as u64, vocab as u64)
            .ok_or_else(|| anyhow::anyhow!("host logits reservation overflow"))?;
        Ok(args)
    }

    /// The device mark arena's knobs for `lanes` decoding sequences.
    pub fn mark_rule(&self, lanes: usize) -> MarkRule {
        MarkRule { lanes, entries: if self.prefix_cache_entries == cuteafd_core::concurrency::AUTO_ENTRIES { cuteafd_core::concurrency::prefix_entries(lanes as u64) as usize } else { self.prefix_cache_entries },
            budget_bytes: (self.prefix_cache_mark_mib as u64).saturating_mul(1 << 20), host: self.host_cache_bytes.enabled() }
    }

    pub fn points(&self) -> PointPolicy {
        PointPolicy { gap: self.prefix_point_gap, boundaries: self.prefix_point_boundaries,
            per_request: self.prefix_points_per_request }
    }

    /// Carve embedding-cache bytes in addition to the usual host-prefix headroom.
    pub fn with_media_headroom(&self, requested: Option<u64>) -> Result<(Self, usize)> {
        self.media_headroom(requested, budget::host_memory()?)
    }

    fn media_headroom(&self, requested: Option<u64>, memory: budget::HostMemory) -> Result<(Self, usize)> {
        let bytes = requested.unwrap_or((8u64 << 30).min(memory.total / 20));
        let base = cuteafd_loader::placement::reserve::host(memory.total, self.host_cache_headroom_bytes);
        let headroom = base.checked_add(bytes).ok_or_else(|| anyhow::anyhow!("media host headroom overflow"))?;
        let fixed = match self.host_cache_bytes { HostBudget::Bytes(bytes) => bytes, HostBudget::Auto => 0 };
        anyhow::ensure!(memory.available >= headroom.checked_add(fixed).ok_or_else(|| anyhow::anyhow!("media and prefix host quota overflow"))?,
            "host RAM cannot admit embedding cache {bytes} bytes plus prefix quota {fixed} and headroom {base}");
        let mut prefix = self.clone();
        prefix.host_cache_headroom_bytes = headroom;
        Ok((prefix, usize::try_from(bytes)?))
    }

    /// Resolve and admit a host quota when no other future host consumers need
    /// joint admission. Call only when this family's copy engine restores every
    /// rank exactly; these bytes are not active device KV capacity.
    pub fn host_config(&self, layout: FamilyLayout, max_context: usize, concurrency: usize)
        -> Result<Option<cuteafd_hostcache::config::Config>> {
        let config = self.resolve_host_config(layout, max_context, concurrency)?;
        if let Some(config) = &config {
            budget::admit(config.bytes, self.scoring_host_bytes, self.host_cache_headroom_bytes)?;
        }
        Ok(config)
    }

    /// Resolve and validate the host quota without admission or allocation.
    /// Pass the returned quota alongside every future table to one complete
    /// `memory::budget::admit_host_memory` call, then retain this exact config.
    pub fn resolve_host_config(&self, layout: FamilyLayout, max_context: usize, concurrency: usize)
        -> Result<Option<cuteafd_hostcache::config::Config>> {
        self.resolve_host_config_with(layout, max_context, concurrency, budget::host_memory)
    }

    /// Fail closed when `--host-cache-placement spark` / `CUTEAFD_HOST_CACHE_PLACEMENT=spark` is
    /// passed to a family or helper that only wires coordinator-local pinned RAM.
    pub fn reject_spark_placement(&self, context: &str) -> Result<()> {
        anyhow::ensure!(
            self.host_cache_placement != HostCachePlacementArg::Spark,
            "HOST_CACHE_PLACEMENT=spark (--host-cache-placement spark) is only supported for \
             DeepSeek V4.1 ({context} supports auto or local only)"
        );
        Ok(())
    }

    /// [`Self::resolve_host_config`] over the host inventory `memory` reports (sampled only
    /// for an automatic quota); tests pass a fixed one.
    pub(crate) fn resolve_host_config_with(&self, layout: FamilyLayout, max_context: usize, concurrency: usize,
        memory: impl FnOnce() -> Result<budget::HostMemory>) -> Result<Option<cuteafd_hostcache::config::Config>> {
        self.reject_spark_placement("local-only retained-prefix host tier")?;
        if self.prefix_cache_entries == 0 || !self.host_cache_bytes.enabled() {
            return Ok(None);
        }
        let chunk = Self::host_chunk_bytes(layout);
        let bytes = match self.host_cache_bytes {
            HostBudget::Bytes(bytes) => bytes,
            HostBudget::Auto => {
                let memory = memory()?;
                let required = budget::retained_bytes(layout, concurrency, max_context, chunk)?;
                let bytes = budget::resolve_bytes(layout, None, concurrency, max_context, chunk, memory)?;
                tracing::info!(required_bytes = required, resolved_bytes = bytes, available_bytes = memory.available,
                    total_bytes = memory.total, headroom_bytes = self.host_cache_headroom_bytes,
                    "automatic retained-prefix host budget (does not add active KV capacity)");
                bytes
            }
        };
        let config = self.host_config_for(layout, max_context, bytes)?;
        let geometry = layout.host_geometry();
        let conversations_max_context = geometry.conversations(bytes, max_context as u64, config.chunk_bytes);
        let conversations_50k = geometry.conversations(bytes, 50_000, config.chunk_bytes);
        tracing::info!(mark_bytes = layout.mark_bytes, host_bytes = bytes, conversations_max_context,
            conversations_50k, "retained-prefix conversation capacity (two marks per conversation)");
        if conversations_50k < concurrency as u64 + 4 {
            tracing::warn!(conversations_50k, desired = concurrency + 4,
                "host prefix quota holds fewer 50K conversations than concurrency plus four");
        }
        Ok(Some(config))
    }

    /// The host tier's configuration for a quota of `bytes` another admission already resolved
    /// for a local-only family (rejects `--host-cache-placement spark` fail-closed).
    pub fn host_config_for(&self, layout: FamilyLayout, max_context: usize, bytes: u64)
        -> Result<cuteafd_hostcache::config::Config> {
        self.host_config_for_placement(layout, max_context, bytes, false)
    }

    /// The host tier's configuration for a quota of `bytes` another admission already resolved
    /// (V4.1 passes `allow_spark = true` when sizing `HOST_CACHE_PLACEMENT=spark` jointly with its
    /// other owners): these flags' limits and the layout's chunk and eviction geometry.
    pub fn host_config_for_placement(
        &self,
        layout: FamilyLayout,
        max_context: usize,
        bytes: u64,
        allow_spark: bool,
    ) -> Result<cuteafd_hostcache::config::Config> {
        if !allow_spark {
            self.reject_spark_placement("local-only retained-prefix host tier")?;
        }
        anyhow::ensure!(bytes > 0,
            "host prefix quota resolves to zero; provide a positive quota or disable it explicitly for device retention");
        let config = cuteafd_hostcache::config::Config {
            bytes,
            eviction_headroom: budget::eviction_headroom(layout, self.host_cache_evict_tokens)?,
            chunk_bytes: Self::host_chunk_bytes(layout).min(bytes),
            min_tokens: self.host_cache_min_tokens,
            max_tokens: u32::try_from(max_context)?,
            ..Default::default()
        };
        config.validate()?;
        Ok(config)
    }

    /// The host tier's pinned allocation granularity for `layout`.
    pub fn host_chunk_bytes(layout: FamilyLayout) -> u64 {
        layout.host_geometry().chunk_bytes()
    }
}

/// Explicit added-token message boundaries from the checkpoint's native tokenizer.
pub(crate) fn marker_ids(snapshot: &std::path::Path, markers: &[&str]) -> Result<Vec<u32>> {
    Ok(cuteafd_loader::cached_tokenizer(snapshot)?.added_token_ids(markers))
}

/// Positions of any of `markers` in `tokens` (message boundaries, in order).
pub(crate) fn boundaries(tokens: &[u32], markers: &[u32]) -> Vec<usize> {
    tokens.iter().enumerate().filter(|(_, t)| markers.contains(t)).map(|(i, _)| i).collect()
}

/// `123`, `512MiB`, `64GiB`, `1.5GB`.
pub(crate) fn parse_bytes(text: &str) -> std::result::Result<u64, String> {
    let text = text.trim();
    let split = text.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(text.len());
    let (number, unit) = text.split_at(split);
    let scale: f64 = match unit {
        "" | "B" => 1.0,
        "KB" => 1e3,
        "MB" => 1e6,
        "GB" => 1e9,
        "KiB" => 1024.0,
        "MiB" => 1024.0 * 1024.0,
        "GiB" => 1024.0 * 1024.0 * 1024.0,
        other => return Err(format!("unknown byte unit {other:?}")),
    };
    let value: f64 = number.parse().map_err(|e| format!("{text:?}: {e}"))?;
    if !value.is_finite() || value < 0.0 || value * scale >= u64::MAX as f64 {
        return Err(format!("{text:?} is not a finite nonnegative byte count that fits u64"));
    }
    Ok((value * scale) as u64)
}

/// A byte range inside `buffer` (bounds-checked; pointer arithmetic only).
pub(crate) fn view(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    anyhow::ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "view {offset}+{bytes} past a {}-byte buffer", buffer.bytes);
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        prefix: PrefixArgs,
    }

    #[test]
    fn runtime_mark_rule_matches_shared_planner_and_arena_with_or_without_host() {
        for host in ["0", "auto", "32GiB"] {
            for entries in [0, 1, 20] {
                let cli = Cli::parse_from(["serve", "--host-cache-bytes", host,
                    "--prefix-cache-entries", &entries.to_string()]);
                for lanes in [1, 16, 64] {
                    // Paged MLA (no positional mark), dense/recurrent state, and SWA marks.
                    for bytes in [0, 37_500_000, 147_619_840, 256 << 20] {
                        let rule = cli.prefix.mark_rule(lanes);
                        let planned = cuteafd_core::prefix::mark_slots_with_host(lanes as u64, entries,
                            bytes as u64, rule.budget_bytes, host != "0") as usize;
                        let arena = cuteafd_engine::prefix::MarkArena::slots_for(lanes, entries as usize, bytes,
                            rule.budget_bytes as usize, host != "0");
                        assert_eq!((rule.slots(bytes), arena), (planned, planned));
                    }
                }
            }
        }
    }

    #[test]
    fn media_quota_is_carved_before_auto_prefix_sizing() {
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "auto"]).prefix;
        let memory = budget::HostMemory { total: 100 << 30, available: 80 << 30 };
        let (carved, bytes) = prefix.media_headroom(None, memory).unwrap();
        assert_eq!(bytes, 5usize << 30);
        assert_eq!(carved.host_cache_headroom_bytes, 15 << 30);
        assert_eq!(prefix.host_cache_headroom_bytes, 8 << 30);
        assert_eq!(carved.host_cache_bytes, HostBudget::Auto);
        let fixed = Cli::parse_from(["serve", "--host-cache-bytes", "64GiB"]).prefix;
        assert!(fixed.media_headroom(Some(8 << 30), memory).is_err());
        let (carved, _) = prefix.media_headroom(Some(8 << 30), memory).unwrap();
        assert_eq!(carved.host_cache_headroom_bytes, 18 << 30);
        assert!(prefix.media_headroom(Some(u64::MAX), memory).is_err());
    }

    #[test]
    fn every_media_cache_capability_matches_admitted_plan_and_runtime() -> Result<()> {
        use cuteafd_loader::plan::{self, encoder::EncoderKind, family, layout::LayoutOptions,
            testing, ExpertPlacement, Family, MediaMode, PlanOptions};
        use anyhow::Context;
        use serde_json::json;
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "0"]).prefix;
        let memory = budget::HostMemory { total: 256 << 30, available: 256 << 30 };
        let mut covered = std::collections::BTreeSet::new();
        for adapter in family::registry().iter().filter(|family| family.media_cache_headroom()) {
            let dir = tempfile::tempdir()?;
            let mut options = LayoutOptions { host_memory: Some((memory.total, memory.available)),
                host_cache_bytes: Some(0), pool_tokens: Some(32768), target_pool_tokens: Some(32768),
                ..Default::default() };
            let mut placement = ExpertPlacement::Local;
            match adapter.id() {
                "mimo_v2" => {
                    // An explicit pool below the selected context is a typed refusal.
                    options.context_tokens = 32768;
                    let mut config = testing::mimo_flash_config();
                    config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
                        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
                        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
                    let mut tensors = testing::mimo_flash_tensors();
                    tensors.push(testing::t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
                    testing::write_snapshot(dir.path(), &config, &tensors, None);
                    let package = dir.path().join("mimo-experts.json");
                    std::fs::write(&package, serde_json::to_vec(&json!({"layouts":{"tp1":{
                        "input":"bf16", "tp":1, "hidden":4096, "experts":256,
                        "top_k":8, "intermediate":2048, "slice":2048, "weights":"fp8",
                        "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"capacities":[{"capacity":4096,"scratch_bytes":671_354_880}]
                    }}}))?)?;
                    options.mimo_expert_manifest = Some(package);
                }
                "qwen4" => {
                    let mut config = testing::qwen4_config(1);
                    config["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
                        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
                        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
                        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
                    let tensors = [testing::t("model.visual.patch_embed.proj.weight", "BF16", &[1152,3,2,16,16]),
                        testing::t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
                        testing::t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
                        testing::t("model.visual.blocks.0.norm1.bias", "BF16", &[1152])];
                    testing::write_snapshot(dir.path(), &config, &tensors, None);
                }
                "qwen4_moe" => {
                    let kit_dir = dir.path().join("kit");
                    options.workspace_manifest = Some(testing::write_qwen4_moe_fixture(dir.path(), &kit_dir, false)?);
                    options.context_tokens = 32768;
                    options.prefill_rows = 128;
                    options.native_mtp_layers = 0;
                }
                "glm5_flash" => {
                    let mut config = testing::glm5_flash_config(2);
                    config["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
                        "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
                        "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
                        "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
                    let mut tensors = testing::glm5_flash_tensors(&config);
                    tensors.extend(testing::glm5_flash_vision_tensors());
                    testing::write_snapshot(dir.path(), &config, &tensors, Some(4));
                    options.workspace_manifest = Some(testing::write_glm5_flash_workspaces(dir.path()));
                    options.drafter_bytes = 256 << 20;
                    options.context_tokens = 32768;
                }
                "muse_spark" => {
                    // This fixture pins a 32K diagnostic pool; the shared
                    // contract correctly refuses a larger compiled context.
                    options.context_tokens = 32768;
                    testing::write_muse_vision_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
                    let path = testing::write_muse_exl3_capacities(&dir.path().join("image"));
                    let programs = crate::families::muse_spark::programs::required(2)?.into_iter()
                        .map(|(name, _)| name)
                        .chain([crate::families::muse_spark::programs::ROPE_TABLES.to_string()])
                        .map(|name| json!({"name":name,"capacity_rows":4096})).collect::<Vec<_>>();
                    std::fs::write(&path, serde_json::to_vec(&json!({"schema":1,"programs":programs}))?)?;
                    options.workspace_manifest = Some(path);
                    options.rtx_bytes = vec![cuteafd_loader::placement::inventory::PRO_TOTAL_BYTES; 2];
                    options.head_split = true;
                    placement = ExpertPlacement::from_spark_ranks(6);
                }
                id => panic!("add an admitted media fixture for capability-enabled family {id}"),
            }
            let input = testing::BudgetedPlanInput::open(dir.path())?;
            assert_eq!(family::detect(input.checkpoint()).unwrap().id(), adapter.id());
            // Every capable family still reconciles a nonzero cache with
            // actual admission. Exercise the automatic and disabled cases
            // on representative families instead of multiplying full plans.
            let mut cases = vec![(Some(123_456_789), MediaMode::Rtx(Some(0)))];
            if adapter.id() == "qwen4" {
                cases.push((None, MediaMode::Rtx(Some(0))));
                cases.push((None, MediaMode::Off));
            }
            for (quota, vision) in cases {
                options.media_cache_bytes = quota;
                let report = input.plan(&PlanOptions { placement, vision, audio: MediaMode::Off,
                    layout: Some(options.clone()), ..Default::default() })?;
                let admitted = report.encoder.as_ref().context("admitted encoder record")?;
                assert_eq!(admitted.kind != EncoderKind::Off, vision != MediaMode::Off,
                    "{}: {:?}", adapter.id(), report.hints);
                let runtime = if admitted.kind == EncoderKind::Off { 0 } else {
                    let (_, bytes) = prefix.media_headroom(quota, memory)?;
                    assert_eq!(cuteafd_engine::media::EmbeddingCache::new(bytes).capacity(), bytes);
                    bytes as u64
                };
                let planned = if matches!(adapter.id(), "glm5_flash" | "qwen4_moe") {
                    use cuteafd_loader::placement::planner::{Location, Phase};
                    let ledger = report.phase_ledger.as_ref().context("joint physical ledger")?;
                    let host = ledger.budgets.iter().find(|budget| budget.locations.contains(&Location::HOST))
                        .context("physical host budget")?;
                    let owned = |phase| ledger.phases.iter().find(|row|
                        row.budget == host.id && row.phase == phase).unwrap().owned;
                    let zero = input.plan(&PlanOptions { placement, vision, audio: MediaMode::Off,
                        layout: Some(LayoutOptions { media_cache_bytes: Some(0), ..options.clone() }),
                        ..Default::default() })?;
                    let zero_ledger = zero.phase_ledger.as_ref().context("zero-cache physical ledger")?;
                    let zero_owned = |phase| zero_ledger.phases.iter().find(|row|
                        row.budget == host.id && row.phase == phase).unwrap().owned;
                    if adapter.id() == "glm5_flash" {
                        assert_eq!(owned(Phase::PostTargetKv), zero_owned(Phase::PostTargetKv),
                            "media cache must not exist before Warmup");
                        for phase in [Phase::Warmup, Phase::Ready, Phase::Growth] {
                            assert_eq!(owned(phase) - zero_owned(phase), runtime);
                        }
                    } else {
                        // `QwenEncoders::extend` prices `qwen.encoder.*.media` at `Lifetime::TARGET`
                        // (`PostTargetKv..Growth`), absent at `Phase::Load` and identical in `host_ledger`.
                        assert_eq!(owned(Phase::Load), zero_owned(Phase::Load),
                            "media cache must not exist during Load");
                        for phase in [Phase::PostTargetKv, Phase::Warmup, Phase::Ready, Phase::Growth] {
                            assert_eq!(owned(phase) - zero_owned(phase), runtime);
                        }
                        let host_items = report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                            .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>();
                        assert_eq!(host_items, runtime, "qwen4_moe host_ledger and phase_ledger must agree");
                    }
                    owned(Phase::Ready) - zero_owned(Phase::Ready)
                } else {
                    report.host_ledger.as_ref().context("host media ledger")?.items.iter()
                        .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum::<u64>()
                };
                assert_eq!(planned, runtime, "{}: vision={vision:?}, quota={quota:?}", adapter.id());
            }
            covered.insert(adapter.id());
        }
        assert_eq!(covered, std::collections::BTreeSet::from(["glm5_flash", "mimo_v2", "muse_spark", "qwen4", "qwen4_moe"]));
        assert!(!plan::families::deepseek::DEEPSEEK_V41.media_cache_headroom());
        Ok(())
    }

    #[test]
    fn prefix_knobs_default_on_with_the_automatic_host_tier() {
        let mut cli = Cli::parse_from(["serve"]);
        cli.prefix.resolve_entries(16);
        assert_eq!((cli.prefix.prefix_cache_entries, cli.prefix.host_cache_bytes), (20, HostBudget::Auto));
        assert_eq!(cli.prefix.host_cache_evict_tokens, 16 * 1024);
        assert_eq!(Cli::parse_from(["serve", "--host-cache-evict-tokens", "0"]).prefix.host_cache_evict_tokens, 0);
        assert_eq!(cli.prefix.prefix_partial, Toggle::Off);
        assert_eq!(cli.prefix.points(), PointPolicy { gap: 0, boundaries: 0, per_request: 4 });
        let cli = Cli::parse_from(["serve", "--prefix-partial", "on", "--prefix-point-gap", "8192",
            "--prefix-point-boundaries", "2"]);
        assert_eq!(cli.prefix.points(), PointPolicy { gap: 8192, boundaries: 2, per_request: 4 });
        assert_eq!(cli.prefix.prefix_partial, Toggle::On);
        let cli = Cli::parse_from(["serve", "--prefix-cache-entries", "0", "--host-cache-bytes", "64GiB"]);
        assert_eq!((cli.prefix.prefix_cache_entries, cli.prefix.host_cache_bytes), (0, HostBudget::Bytes(64 << 30)));
        assert_eq!(parse_bytes("512MiB"), Ok(512 << 20));
        assert_eq!(parse_bytes("1.5GB"), Ok(1_500_000_000));
        assert_eq!(parse_bytes("123"), Ok(123));
        assert!(parse_bytes("12 parsecs").is_err() && parse_bytes("-1").is_err());
        assert!(parse_bytes("NaN").is_err() && parse_bytes("inf").is_err());
    }

    #[test]
    fn resolve_host_config_defers_admission_but_still_validates_geometry() {
        let prefix = Cli::parse_from(["serve", "--host-cache-bytes", "1MiB"]).prefix;
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let mut impossible = prefix.clone();
        impossible.scoring_host_bytes = u64::MAX;
        let config = impossible.resolve_host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!((config.bytes, config.max_tokens), (1 << 20, 32768));
        assert!(impossible.host_config(layout, 32768, 1).is_err());
        let admitted = prefix.host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!(config, admitted);
        assert!(impossible.resolve_host_config(layout, 0, 1).is_err());
        impossible.prefix_cache_entries = 0;
        assert!(impossible.resolve_host_config(layout, 0, 1).unwrap().is_none());
    }

    #[test]
    fn auto_parses_and_disabled_retention_does_not_resolve_or_allocate() {
        let cli = Cli::try_parse_from(["serve", "--host-cache-bytes", "auto", "--prefix-cache-entries", "0"])
            .unwrap();
        assert_eq!(cli.prefix.host_cache_bytes, HostBudget::Auto);
        let invalid = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 0, pages: 0, page_bytes: 0, mark_bytes: 0,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        assert!(cli.prefix.host_config(invalid, 0, 1).unwrap().is_none());
        let cli = Cli::parse_from(["serve", "--host-cache-bytes", "1MiB", "--host-cache-headroom-bytes", "0"]);
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 1024, page_bytes: 65536, mark_bytes: 4096,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let config = cli.prefix.host_config(layout, 32768, 1).unwrap().unwrap();
        assert_eq!((config.bytes, config.max_tokens), (1 << 20, 32768));
    }

    /// Review #1298 I4: `--host-cache-placement spark` MUST fail closed in local-only `PrefixArgs`
    /// helpers (`resolve_host_config`, `host_config`, `host_config_for`) — even when
    /// `host_cache_bytes=0` or `prefix_cache_entries=0` — while `host_config_for_placement(..., true)`
    /// (V4.1) accepts it cleanly.
    #[test]
    fn spark_host_cache_placement_fails_closed_for_local_only_helpers() {
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: 64,
            pages: 1024,
            page_bytes: 65536,
            mark_bytes: 4096,
            draft_bytes: 0,
            rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(),
            page_owners: Default::default(),
            draft_page_bytes: 0,
        };
        for argv in [
            vec!["serve", "--host-cache-placement", "spark", "--host-cache-bytes", "1MiB"],
            vec!["serve", "--host-cache-placement", "spark", "--host-cache-bytes", "0"],
            vec!["serve", "--host-cache-placement", "spark", "--prefix-cache-entries", "0"],
        ] {
            let cli = Cli::parse_from(argv);
            let err = cli.prefix.resolve_host_config(layout, 32768, 1).unwrap_err();
            assert!(err.to_string().contains("only supported for DeepSeek V4.1"), "{err:#}");
            let err = cli.prefix.host_config(layout, 32768, 1).unwrap_err();
            assert!(err.to_string().contains("only supported for DeepSeek V4.1"), "{err:#}");
            let err = cli.prefix.host_config_for(layout, 32768, 1 << 20).unwrap_err();
            assert!(err.to_string().contains("only supported for DeepSeek V4.1"), "{err:#}");
            // V4.1 Spark-capable path succeeds!
            let ok = cli
                .prefix
                .host_config_for_placement(layout, 32768, 1 << 20, true)
                .unwrap();
            assert_eq!(ok.bytes, 1 << 20);
        }
        for mode in ["auto", "local"] {
            let cli = Cli::parse_from([
                "serve",
                "--host-cache-placement",
                mode,
                "--host-cache-bytes",
                "1MiB",
            ]);
            assert!(cli.prefix.resolve_host_config(layout, 32768, 1).unwrap().is_some());
            assert!(cli.prefix.host_config_for(layout, 32768, 1 << 20).is_ok());
        }
    }
}
