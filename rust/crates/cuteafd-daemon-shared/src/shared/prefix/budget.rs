//! Startup-only pinned prefix sizing. GPU KV capacity and active request
//! admission are separate: these bytes store exact inactive snapshots.
use super::parse_bytes;
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::FamilyLayout;
use cuteafd_hostcache::pool::Class;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostBudget {
    Auto,
    Bytes(u64),
}

impl FromStr for HostBudget {
    type Err = String;
    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        match text.trim() {
            "auto" => Ok(Self::Auto),
            value => parse_bytes(value).map(Self::Bytes),
        }
    }
}

impl std::fmt::Display for HostBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { Self::Auto => f.write_str("auto"), Self::Bytes(bytes) => write!(f, "{bytes}") }
    }
}

impl HostBudget {
    /// Shared default for plan and serve. NemoChonk overrides both to zero because
    /// the host tier changes how many prefix marks stay on each device.
    pub const DEFAULT: Self = Self::Auto;

    pub fn explicit_bytes(self) -> u64 {
        match self { Self::Auto => 0, Self::Bytes(bytes) => bytes }
    }

    pub fn enabled(self) -> bool {
        !matches!(self, Self::Bytes(0))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HostMemory {
    pub total: u64,
    pub available: u64,
}

/// Shared MemAvailable/cgroup working-set inventory for prefix admission.
pub fn host_memory() -> Result<HostMemory> {
    let (total, available) = cuteafd_loader_io::formats::mapped_preload::host_memory()?;
    Ok(HostMemory { total, available })
}

/// Host RAM total for host-side caches sized from it (`EmbeddingCache::default_budget`).
pub fn host_total() -> Result<u64> { Ok(host_memory()?.total) }

/// Full-context KV for max concurrency plus four; independent of device retention counts.
pub fn retained_bytes(layout: FamilyLayout, concurrency: usize, max_context: usize, chunk: u64) -> Result<u64> {
    layout.host_geometry().required_bytes(max_context as u64, concurrency as u64, chunk)
        .context("invalid geometry or overflow for automatic host prefix budget")
}

pub fn resolve_bytes(layout: FamilyLayout, explicit: Option<u64>, concurrency: usize,
    max_context: usize, chunk: u64, memory: HostMemory) -> Result<u64> {
    Ok(layout.host_geometry().resolve(explicit, max_context as u64, concurrency as u64, memory.total, chunk)?)
}

/// Pressure headroom of each host slab class: the four generic classes, and no scores row
/// (V4.1 sizes its own).
pub fn eviction_headroom(layout: FamilyLayout, tokens: u64) -> Result<[u64; Class::ALL.len()]> {
    let [pages, marks, draft, draft_pages] = layout.host_geometry().eviction_headroom_bytes(tokens)
        .context("host eviction headroom overflow")?;
    Ok(Class::ALL.map(|class| match class {
        Class::Page => pages,
        Class::Tail => marks,
        Class::Draft => draft,
        Class::DraftPage => draft_pages,
        Class::Scores => 0,
    }))
}

/// Resident pinned bytes are attribution only; the host cache, deferred scoring
/// and reserve use the same admission ledger as future named host tables.
pub fn admit(bytes: u64, deferred: u64, headroom: u64) -> Result<cuteafd_core::memory_layout::HostLayout> {
    crate::shared::memory::budget::admit_host_memory(bytes, &[], deferred, headroom)
}

/// Pinned host weight mirror for one elastic VMM sidecar (`Space::Pinned`, tagged
/// `sidecar/<id>/host-weights`). Explicitly admitted against host RAM BEFORE sizing the primary
/// host prefix cache so sidecar mirrors (~6.15 GiB for LFM3+ASR+TTS) never silently overcommit.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SidecarHostMirror {
    pub sidecar_id: String,
    pub bytes: u64,
}

impl SidecarHostMirror {
    pub fn owner(&self) -> String {
        sidecar_host_weights_owner(&self.sidecar_id)
    }
}

/// Canonical `Space::Pinned` ledger owner label for an elastic sidecar's pinned host weights.
pub fn sidecar_host_weights_owner(sidecar_id: &str) -> String {
    format!("sidecar/{sidecar_id}/host-weights")
}

/// Checked total pinned host RAM required by `mirrors`.
pub fn total_sidecar_host_mirror_bytes(mirrors: &[SidecarHostMirror]) -> Result<u64> {
    mirrors.iter().try_fold(0u64, |acc, m| {
        acc.checked_add(m.bytes)
            .context("sidecar pinned host weight mirror byte sum overflow")
    })
}

/// Admit sidecar pinned host weight mirrors FIRST against `memory` + host reserve, then size the
/// primary host prefix cache on the remaining host RAM. Returns `(primary_prefix_bytes, total_mirror_bytes)`.
pub fn resolve_bytes_with_sidecar_mirrors(
    layout: FamilyLayout,
    explicit: Option<u64>,
    concurrency: usize,
    max_context: usize,
    chunk: u64,
    memory: HostMemory,
    sidecar_mirrors: &[SidecarHostMirror],
    headroom: u64,
) -> Result<(u64, u64)> {
    let total_mirrors = total_sidecar_host_mirror_bytes(sidecar_mirrors)?;
    let reserve = cuteafd_loader_placement::placement::reserve::host(memory.total, headroom);
    let required_for_mirrors = total_mirrors
        .checked_add(reserve)
        .context("sidecar host mirror + reserve overflow")?;
    ensure!(
        memory.available >= required_for_mirrors && memory.total >= required_for_mirrors,
        "insufficient host RAM for elastic sidecar pinned weight mirrors ({total_mirrors} B) + host reserve ({reserve} B): available={} B, total={} B",
        memory.available,
        memory.total
    );

    let remaining_memory = HostMemory {
        total: memory.total.checked_sub(total_mirrors).context("host total underflow")?,
        available: memory.available.checked_sub(total_mirrors).context("host available underflow")?,
    };
    let mut prefix_bytes = resolve_bytes(layout, explicit, concurrency, max_context, chunk, remaining_memory)?;
    let max_fit = remaining_memory.available.saturating_sub(reserve);
    if let Some(explicit_bytes) = explicit {
        ensure!(
            explicit_bytes <= max_fit,
            "explicit host prefix budget ({explicit_bytes} B) + sidecar pinned mirrors ({total_mirrors} B) + reserve ({reserve} B) exceeds available host RAM ({} B)",
            memory.available
        );
    } else if chunk > 0 && prefix_bytes > max_fit {
        prefix_bytes = (max_fit / chunk) * chunk;
        match layout.host_geometry().min_bytes(chunk) {
            Some(min) if prefix_bytes >= min => {}
            _ => prefix_bytes = 0,
        }
    }
    Ok((prefix_bytes, total_mirrors))
}

/// Admit the primary host prefix cache AND every named `sidecar/<id>/host-weights` pinned mirror
/// together in one complete `HostLayout` working set.
pub fn admit_with_sidecar_mirrors(
    prefix_bytes: u64,
    sidecar_mirrors: &[SidecarHostMirror],
    deferred: u64,
    headroom: u64,
) -> Result<cuteafd_core::memory_layout::HostLayout> {
    let owned_labels: Vec<(String, u64)> = sidecar_mirrors
        .iter()
        .filter(|m| m.bytes > 0)
        .map(|m| (m.owner(), m.bytes))
        .collect();
    let table_refs: Vec<(&str, u64)> = owned_labels
        .iter()
        .map(|(label, bytes)| (label.as_str(), *bytes))
        .collect();
    crate::shared::memory::budget::admit_host_memory(prefix_bytes, &table_refs, deferred, headroom)
}

/// Pure host-memory admission helper over an explicit `(total, available)` sample (used for
/// startup dry-run validation and CPU unit testing without touching host `/proc/meminfo`).
pub fn admit_with_sidecar_mirrors_for_memory(
    memory: HostMemory,
    resident_items: Vec<cuteafd_core::memory_layout::Item>,
    prefix_bytes: u64,
    sidecar_mirrors: &[SidecarHostMirror],
    deferred: u64,
    headroom: u64,
) -> Result<cuteafd_core::memory_layout::HostLayout> {
    use cuteafd_core::memory_layout::{Basis, Category, HostLayout, Item, ItemLifetime};
    let mut items = resident_items;
    for mirror in sidecar_mirrors.iter().filter(|m| m.bytes > 0) {
        items.push(
            Item::new(
                Category::Weights,
                mirror.owner(),
                "pinned",
                mirror.bytes,
                Basis::Exact,
            )
            .with_lifetime(ItemLifetime::PostReadyReserve),
        );
    }
    items.push(
        Item::new(
            Category::Workspace,
            "scoring/full-logits",
            "FP32",
            deferred,
            Basis::Formula,
        )
        .with_lifetime(ItemLifetime::PostReadyReserve),
    );
    let reserve = cuteafd_loader_placement::placement::reserve::host(memory.total, headroom);
    let layout = HostLayout::new(memory.total, memory.available, reserve, prefix_bytes, items)
        .context("host admission byte count overflow")?;
    ensure!(
        layout.shortfall_bytes == 0,
        "coordinator host memory cannot admit host cache {} plus sidecar pinned mirrors & deferred {} and reserve {}: available {}, total {}, resident {}, shortfall {} bytes",
        layout.host_budget_bytes,
        layout.deferred_bytes,
        layout.reserve_bytes,
        layout.available_bytes,
        layout.total_bytes,
        layout.resident_bytes,
        layout.shortfall_bytes
    );
    Ok(layout)
}

/// `/v1/stats` host accounting JSON snippet for elastic sidecar pinned host weight mirrors.
pub fn sidecar_host_mirrors_stats_json(mirrors: &[SidecarHostMirror]) -> serde_json::Value {
    let total_bytes = total_sidecar_host_mirror_bytes(mirrors).unwrap_or(u64::MAX);
    let owners: Vec<serde_json::Value> = mirrors
        .iter()
        .filter(|m| m.bytes > 0)
        .map(|m| {
            serde_json::json!({
                "owner": m.owner(),
                "space": "pinned",
                "bytes": m.bytes,
            })
        })
        .collect();
    serde_json::json!({
        "space": "pinned",
        "total_bytes": total_bytes,
        "owners": owners,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;

    #[test]
    fn shared_resolver_charges_two_marks_per_conversation() -> Result<()> {
        // Full-context pages and two marks per conversation, one coordinator, C16,
        // 128 GiB effective RAM, 256 MiB chunks. Default KV representations:
        // V4.1 native+dSpark, MiMo Pro INT8/full + BF16/SWA + warm DFlash,
        // Qwen FP8+MTP+PLE, GLM FP8, V4 Flash native+three dSpark stages.
        // The 4K extent also checks uncapped arithmetic for the large families.
        let fixtures = [
            ("v41-dspark", 512, 455_680, 2_922_816, 1_048_576),
            ("mimo-dflash", 64, 1_843_200, 60_293_128, 1_048_576),
            ("qwen-mtp", 256, 3_674_112, 115_652_560, 262_144),
            ("glm", 64, 3_452_160, 0, 1_048_576),
            ("v4-dspark", 256, 998_208, 27_850_752, 1_048_576),
        ];
        let memory = HostMemory { total: 128 * GIB, available: 128 * GIB };
        let chunk = 256u64 << 20;
        for (family, page_rows, page_bytes, mark_bytes, context) in fixtures {
            let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows, pages: 8192, page_bytes, mark_bytes,
                draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
                mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
            for context in [context, 4096] {
                let class = |count: u64, bytes: u64| {
                    count.div_ceil(chunk / bytes) * chunk
                };
                let required = class((context as u64).div_ceil(page_rows as u64) * 20, page_bytes as u64)
                    + class(40, mark_bytes.max(1) as u64);
                let expected = required.min(32 * GIB);
                assert_eq!(resolve_bytes(layout, None, 16, context, chunk, memory)?, expected, "{family}, {context}");
            }
        }
        Ok(())
    }

    #[test]
    fn planner_matches_runtime_for_bf16_qwen_with_native_mtp() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::PlanInput, plan::PlanOptions, plan::MediaMode};
        use cuteafd_loader_qwen4::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
        use cuteafd_core::GqaRowServingLayout;
        let dir = tempfile::tempdir()?;
        let mut config = testing::qwen4_config(4);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        testing::write_snapshot(dir.path(), &config, &testing::qwen4_coordinator(&config, true), None);
        let cfg = Qwen4Config::from_hf(&config)?;
        let input = cuteafd_loader::plan::open(dir.path())?;
        let memory = HostMemory { total: 128 * GIB, available: 128 * GIB };
        let context = 1 << 18;
        let concurrency = 1;
        let mut quotas = Vec::new();
        for (mtp, kv) in [(false, GqaRowServingLayout::Fp8), (true, GqaRowServingLayout::Fp8), (true, GqaRowServingLayout::Bf16)] {
            let options = LayoutOptions { host_memory: Some((memory.total, memory.available)),
                host_cache_bytes: None, context_tokens: context, concurrency,
                native_mtp_layers: usize::from(mtp), qwen_kv: kv, ..Default::default() };
            let report = input.plan(&PlanOptions { layout: Some(options), vision: MediaMode::Off,
                ..Default::default() })?;
            let full = cfg.attention.iter().filter(|&&a| a == Qwen4Attention::Full).count();
            // The runtime allocates these owner-local GDN regions and paged
            // buffers; MTP adds its full-attention pool, and to each mark its
            // layer's index tail and the pending hidden row (snapshot_regions).
            let gdn = crate::shared::qwen::GdnLayout::new(cfg.gdn_geometry())?;
            let tail = cuteafd_loader_qwen4::serving_capacity::QWEN_INDEX_TAIL_BYTES as usize;
            let marks = (cfg.layers - full) * (gdn.conv_slot_bytes + gdn.state_slot_bytes)
                + if cfg.ple_layers.is_empty() { 0 } else { 9 * cfg.hc_count * cfg.hidden * 2 }
                + full * tail + usize::from(mtp) * (cfg.hc_width() * 2 + tail);
            let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 256, pages: 4096,
                page_bytes: (full + usize::from(mtp)) * (256 * kv.record_bytes(cfg.kv_heads, cfg.head_dim) + 64 * 256),
                mark_bytes: marks, draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
                mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
            let runtime = resolve_bytes(layout, None, concurrency as usize, context as usize, 256 << 20, memory)?;
            assert_eq!(report.host_budget_bytes, runtime, "MTP={mtp}, KV={kv:?}, report={report:?}");
            quotas.push(runtime);
        }
        assert!(quotas[0] < quotas[1] && quotas[1] < quotas[2], "geometry must not be hidden by the cap: {quotas:?}");
        Ok(())
    }

    #[test]
    fn auto_is_a_fixed_fraction_capped_at_32_gib_and_respects_cgroup_total() -> Result<()> {
        assert_eq!(cuteafd_core::prefix::default_host_cache_bytes(183 * GIB), 32 * GIB);
        assert_eq!(cuteafd_core::prefix::default_host_cache_bytes(64 * GIB), 16 * GIB);
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 1, pages: 1, page_bytes: GIB as usize, mark_bytes: 0,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        let resolve = |memory| resolve_bytes(layout, None, 16, 200, GIB, memory).unwrap();
        assert_eq!(resolve(HostMemory { total: 128 * GIB, available: 96 * GIB }), 32 * GIB);
        assert_eq!(resolve(HostMemory { total: 64 * GIB, available: 24 * GIB }), 16 * GIB);
        assert_eq!(resolve(HostMemory { total: 48 * GIB, available: 4 * GIB }), 12 * GIB);
        Ok(())
    }

    /// Full-context draft pages are the fourth slab: the automatic quota charges `context / 64`
    /// of them per conversation in their own chunks, and pressure headroom lands in the
    /// draft-page class, never in the scores row V4.1 alone sizes.
    #[test]
    fn draft_pages_take_their_own_quota_and_headroom_class() -> Result<()> {
        let target = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 100, page_bytes: 512, mark_bytes: 140,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(),
            page_owners: Default::default(), draft_page_bytes: 0 };
        let drafted = FamilyLayout { draft_page_bytes: 256, ..target };
        assert_eq!(drafted.host_layout().draft_page, 256);
        // Six conversations of 65 rows: twelve pages (six chunks), twelve marks (two chunks)
        // and twelve 256 B draft pages (three chunks of four).
        assert_eq!(retained_bytes(target, 2, 65, 1024)?, 8 * 1024);
        assert_eq!(retained_bytes(drafted, 2, 65, 1024)?, 11 * 1024);
        let memory = HostMemory { total: 1 << 20, available: 1 << 20 };
        assert_eq!(resolve_bytes(drafted, None, 2, 65, 1024, memory)?, 11 * 1024);
        assert_eq!(resolve_bytes(drafted, Some(4096), 2, 65, 1024, memory)?, 4096);
        let index = |class: Class| Class::ALL.iter().position(|&c| c == class).unwrap();
        let headroom = eviction_headroom(drafted, 129)?;
        assert_eq!(headroom[index(Class::Page)], 3 * 512);
        assert_eq!(headroom[index(Class::Tail)], 140);
        assert_eq!(headroom[index(Class::DraftPage)], 3 * 256);
        assert_eq!(headroom[index(Class::Draft)], 0);
        assert_eq!(headroom[index(Class::Scores)], 0);
        assert_eq!(eviction_headroom(target, 129)?[index(Class::DraftPage)], 0);
        assert_eq!(eviction_headroom(drafted, 0)?, [0; Class::ALL.len()]);
        Ok(())
    }

    #[test]
    fn auto_never_allocates_more_than_full_retention_or_a_fractional_chunk() -> Result<()> {
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 100, page_bytes: 512, mark_bytes: 140,
            draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: Default::default(), page_owners: Default::default(), draft_page_bytes: 0 };
        // Six conversations: twelve pages in six chunks and twelve marks in two.
        assert_eq!(retained_bytes(layout, 2, 65, 1024)?, 8 * 1024);
        let memory = HostMemory { total: 32768, available: 32000 };
        assert_eq!(resolve_bytes(layout, None, 1, 65, 1024, memory)?, 7 * 1024);
        assert_eq!(resolve_bytes(layout, None, 16, 4096, 1024, memory)?, 8 * 1024);
        assert!(retained_bytes(layout, usize::MAX, usize::MAX, 1024).is_err());
        Ok(())
    }

    #[test]
    fn sidecar_mirror_tight_ram_clamp_disables_host_prefix_when_below_geometry_minimum() -> Result<()> {
        let chunk = 256u64 << 20; // 256 MiB
        // Geometry needs both a page chunk and a mark chunk, so min_bytes(chunk) == 2 * chunk (512 MiB).
        let layout = FamilyLayout {
            open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: 64,
            pages: 4096,
            page_bytes: 1 << 20,
            mark_bytes: 1 << 20,
            draft_bytes: 0,
            rule: cuteafd_core::prefix::ReuseRule::EXACT,
            mark_store: Default::default(),
            page_owners: Default::default(),
            draft_page_bytes: 0,
        };
        assert_eq!(layout.host_geometry().min_bytes(chunk), Some(2 * chunk));
        assert!(layout.host_geometry().validate_quota(chunk, chunk).is_err());

        let mirrors = vec![SidecarHostMirror {
            sidecar_id: "lfm3".into(),
            bytes: 6 * GIB,
        }];
        let total = 64 * GIB;
        let reserve = cuteafd_loader_placement::placement::reserve::host(total, 0);
        // Leave exactly 1 chunk + 128 MiB above mirrors + reserve: clamped value would be 1 chunk
        // (< min_bytes = 2 chunks), so auto mode MUST disable cleanly by returning 0!
        let available = 6 * GIB + reserve + chunk + (128 << 20);
        let memory = HostMemory { total, available };
        let (prefix_bytes, total_mirrors) = resolve_bytes_with_sidecar_mirrors(
            layout, None, 8, 65_536, chunk, memory, &mirrors, 0,
        )?;
        assert_eq!(total_mirrors, 6 * GIB);
        assert_eq!(
            prefix_bytes, 0,
            "clamped sub-minimum auto quota must disable host prefix tier cleanly instead of returning an unusable 1-chunk quota"
        );
        layout.host_geometry().validate_quota(prefix_bytes, chunk)?;

        // With >= 2 chunks available above mirrors + reserve, auto mode retains >= min_bytes!
        let memory_ok = HostMemory {
            total,
            available: 6 * GIB + reserve + 2 * chunk,
        };
        let (prefix_ok, _) = resolve_bytes_with_sidecar_mirrors(
            layout, None, 8, 65_536, chunk, memory_ok, &mirrors, 0,
        )?;
        assert_eq!(prefix_ok, 2 * chunk);
        layout.host_geometry().validate_quota(prefix_ok, chunk)?;
        Ok(())
    }
}
