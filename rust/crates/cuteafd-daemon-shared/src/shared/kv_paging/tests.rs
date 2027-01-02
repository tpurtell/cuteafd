//! Full `#1521` Landing 1 CPU Unit Gate Suite (`design.md` §7.1, zero GPU required).

use super::*;
use crate::shared::memory::device::{Device, Stream as DeviceStream};
use crate::shared::prefix::remote_copy::{
    tests::make_mock_cluster_with_retained, ProducerReady, VaultLimits, VaultStatus,
};
use cuteafd_core::prefix::{OpenPageRows, ReuseRule, SnapshotKind};
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout, REMOTE_ARENA_THP_BYTES};
use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
use cuteafd_core::BmsPageLayout;
use cuteafd_engine::prefix::{
    After, BoxError, FamilyLayout, MarkStore, PageOwners, PrefixCache, PrefixConfig,
    PrefixFamily, RestoreCandidate, RestoreContext, RestorePlan, TailCopy,
};
use cuteafd_engine::reserve::{Demand, KvReserve, ReserveConfig};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream, StubCopyEngine};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use cuteafd_transport::remote_arena::port_budget::{Class, Credit, Limits, PortBudget, TURN_AFTER};
use cuteafd_transport::remote_arena::{SharedPortPressure, SharedPortState};
use cuteafd_transport::wait_policy::HostWait;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn test_family_layout(page_rows: usize, pages: usize) -> FamilyLayout {
    FamilyLayout {
        open_page: OpenPageRows::NoBmsPages,
        page_rows,
        pages,
        page_bytes: page_rows * 64,
        mark_bytes: 0,
        draft_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: PageOwners::Uniform,
        draft_page_bytes: 0,
    }
}

// ============================================================================
// Minimal CPU-only `PrefixFamily` fixture for real `PrefixCache` + `KvReserve`
// ============================================================================

struct CpuTestFamily {
    layout: FamilyLayout,
    override_commit: Option<usize>,
    fail_copy: Cell<bool>,
    fail_drain: Cell<bool>,
}

impl CpuTestFamily {
    fn new(page_rows: usize, pages: usize) -> Self {
        Self {
            layout: test_family_layout(page_rows, pages),
            override_commit: None,
            fail_copy: Cell::new(false),
            fail_drain: Cell::new(false),
        }
    }

    fn with_commit_point(mut self, commit_rows: usize) -> Self {
        self.override_commit = Some(commit_rows);
        self
    }
}

#[derive(Clone, Debug)]
struct CpuPlacement {
    pages: Vec<u32>,
}

impl PrefixFamily<()> for CpuTestFamily {
    type Placement = CpuPlacement;

    fn layout(&self) -> FamilyLayout {
        self.layout
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::test_only(
            "test_cpu_kv_paging",
            self.layout.page_rows,
            self.layout.mark_bytes > 0,
            self.layout.page_owners == PageOwners::Parity,
            self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
        )
    }
    fn pages<'a>(&self, placement: &'a Self::Placement) -> &'a [u32] {
        &placement.pages
    }
    fn commit_point(&self, placement: &Self::Placement) -> usize {
        self.override_commit
            .unwrap_or(placement.pages.len() * self.layout.page_rows)
    }
    fn copy_rows(&self, _copy: TailCopy) -> Result<(), BoxError> {
        if self.fail_copy.get() {
            return Err("injected CpuTestFamily copy_rows failure".into());
        }
        Ok(())
    }
    fn bind(&self, _placement: &mut Self::Placement) -> Result<(), BoxError> {
        Ok(())
    }
    fn capture(
        &self,
        _slot: cuteafd_engine::prefix::MarkSlot,
        _placement: &Self::Placement,
        _len: usize,
    ) -> Result<(), BoxError> {
        Ok(())
    }
    fn restore(
        &self,
        _slot: Option<cuteafd_engine::prefix::MarkSlot>,
        _placement: &mut Self::Placement,
        _len: usize,
    ) -> Result<(), BoxError> {
        Ok(())
    }
    fn plan_restore(&self, candidate: RestoreCandidate<'_>) -> RestorePlan {
        RestorePlan::under(self.layout.reuse(), candidate)
    }
    fn restore_with(
        &self,
        _mark: Option<&cuteafd_engine::prefix::Mark>,
        _meta: Option<&()>,
        _placement: &mut Self::Placement,
        _plan: &RestorePlan,
        _context: &RestoreContext<'_>,
    ) -> Result<(), BoxError> {
        Ok(())
    }
    fn drain(&self) -> Result<(), BoxError> {
        if self.fail_drain.get() {
            return Err("injected CpuTestFamily drain failure".into());
        }
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        vec![DeviceRange {
            addr: u64::from(page) * self.layout.page_bytes as u64,
            bytes: self.layout.page_bytes,
        }]
    }
    fn mark_segments(&self, _slot: cuteafd_engine::prefix::MarkSlot) -> Vec<DeviceRange> {
        Vec::new()
    }
    fn host_tail(&self) -> Vec<DeviceRange> {
        vec![DeviceRange { addr: 0, bytes: 1 }]
    }
}

struct NoopCopy(StubCopyEngine);
impl NoopCopy {
    fn new() -> Self {
        Self(StubCopyEngine::new(Default::default(), 1 << 20, 0))
    }
}
impl PinnedMemory for NoopCopy {
    fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> {
        self.0.allocate_chunk(bytes)
    }
    fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> {
        self.0.release_chunk(chunk)
    }
}
impl CopyEngine for NoopCopy {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> {
        self.0.d2h(stream, src, dst)
    }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> {
        self.0.h2d(stream, src, dst)
    }
    fn record(&mut self, stream: Stream) -> anyhow::Result<Event> {
        self.0.record(stream)
    }
    fn completed(&mut self, event: Event) -> anyhow::Result<bool> {
        self.0.completed(event)
    }
    fn wait(&mut self, event: Event, budget_ns: u64) -> anyhow::Result<bool> {
        self.0.wait(event, budget_ns)
    }
    fn now_ns(&self) -> u64 {
        self.0.now_ns()
    }
}

fn seq_tokens(base: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| base + i as u32).collect()
}

fn plain_page(records: u64, width: u64) -> KvBankPage {
    KvBankPage {
        page_bytes: records * width,
        records_per_page: records,
        record_bytes: width,
        format_version: 1,
        bms: None,
    }
}

// ============================================================================
// §7.1.1 — Net complete-bundle RACT admission & `#1520` handoff reconciliation
// ============================================================================

#[test]
fn gross_capacity_at_min_with_nonzero_reserves_declines_fail_closed() {
    let spec = FamilyKvTierSpec::glm54_fp8(0);
    // 100 hot units (6,400 tok) + 100 vault units (6,400 tok) = 12,800 gross tokens == kv_min_tokens.
    let base_req = RactPartitionRequest {
        spec: spec.clone(),
        tier: BackingTier::SparkRdma,
        topology: "1x4".into(),
        ranks: 4,
        grant_per_rank: 512 << 20,
        prefix_per_rank: 0,
        hot_card_units: 100,
        reserved_hot_units: 0,
        kv_min_tokens: 12_800,
        kv_target_tokens: 12_800,
        hardware_verified: true,
    };

    // With 0 reserves: gross == net == 12,800 == min -> Admitted.
    let ok = evaluate_explicit_vault_bundles(&base_req, &[100, 100]).unwrap();
    assert_eq!(ok.admitted().unwrap().net_logical_tokens, 12_800);

    // Nonzero reserved hot frames -> net = 12,736 < 12,800 -> DeclinedAndReleased!
    let mut req_hot_reserve = base_req.clone();
    req_hot_reserve.reserved_hot_units = 1;
    let declined_hot = evaluate_explicit_vault_bundles(&req_hot_reserve, &[100, 100]).unwrap();
    assert!(matches!(
        declined_hot,
        RactAdmissionOutcome::DeclinedAndReleased {
            net_logical_tokens: 12_736,
            kv_min_tokens: 12_800,
            ..
        }
    ));

    // Nonzero reserved vault slots on ONE component (index) -> net = 12,736 < 12,800 -> DeclinedAndReleased!
    let mut req_vault_reserve = base_req;
    req_vault_reserve.spec.components[1].reserved_slots = 1;
    let declined_vault = evaluate_explicit_vault_bundles(&req_vault_reserve, &[100, 100]).unwrap();
    assert!(matches!(
        declined_vault,
        RactAdmissionOutcome::DeclinedAndReleased {
            net_logical_tokens: 12_736,
            kv_min_tokens: 12_800,
            ..
        }
    ));
}

#[test]
fn scarcest_component_bundle_limit_glm54_k3_and_glm53_flash_compact_vs_full() {
    // 1. Exact byte/token formulas matching R2.1 §2 & §7 and `glmf_cache.rs:257`.
    let glm54_fp8 = FamilyKvTierSpec::glm54_fp8(0);
    assert_eq!(glm54_fp8.bytes_per_token().unwrap(), 53_940);
    let glm54_bf16 = FamilyKvTierSpec::glm54_bf16(0);
    assert_eq!(glm54_bf16.bytes_per_token().unwrap(), 78 * 1152 + 21 * 132);
    let glm54_bms = FamilyKvTierSpec::glm54_bms("i4m", BmsPageLayout::new(64, 416, 272), 0);
    assert!(glm54_bms.validate().is_ok());

    let glmf_compact = FamilyKvTierSpec::glm53_flash_fp8(false, 0);
    let glmf_full = FamilyKvTierSpec::glm53_flash_fp8(true, 0);
    assert_eq!(glmf_compact.native_unit_rows, 256);
    assert_eq!(glmf_full.native_unit_rows, 256);
    assert_eq!(glmf_compact.bytes_per_token().unwrap(), 6_171);
    assert_eq!(glmf_full.bytes_per_token().unwrap(), 11_803);

    // 2. Scarcest component governs complete bundles (abundant latent, scarce index/pool-keys).
    let req_asym = RactPartitionRequest {
        spec: glmf_full.clone(),
        tier: BackingTier::SparkRdma,
        topology: "1x2".into(),
        ranks: 2,
        grant_per_rank: 4 << 30,
        prefix_per_rank: 0,
        hot_card_units: 10,
        reserved_hot_units: 2,
        kv_min_tokens: 256 * (8 + 5),
        kv_target_tokens: 2_000_000,
        hardware_verified: true,
    };
    // latent: 400 slots -> 100 units; pool_keys: 50 slots -> 50 units; full_index_keys: 23 slots -> 5 complete units!
    let asym = evaluate_explicit_vault_bundles(&req_asym, &[400, 50, 23])
        .unwrap()
        .admitted()
        .unwrap()
        .clone();
    assert_eq!(asym.scarcest_component, "full_index_keys");
    assert_eq!(asym.net_vault_units, 5);
    assert_eq!(asym.net_hot_units, 8);
    assert_eq!(asym.net_logical_tokens, (8 + 5) * 256);

    // 3. GLM-5.4 K3 `1x2` (`~9 GB` free per Spark -> `~0.3M` net tokens on Sparks!).
    let k3_req = RactPartitionRequest {
        spec: glm54_fp8.clone(),
        tier: BackingTier::SparkRdma,
        topology: "1x2".into(),
        ranks: 2,
        grant_per_rank: 9_000_000_000 / (REMOTE_ARENA_THP_BYTES as u64) * (REMOTE_ARENA_THP_BYTES as u64),
        prefix_per_rank: 64 << 20,
        hot_card_units: 0,
        reserved_hot_units: 0,
        kv_min_tokens: 250_000,
        kv_target_tokens: 2_000_000,
        hardware_verified: true,
    };
    let k3_plan = plan_ract_bundles(&k3_req).unwrap().admitted().unwrap().clone();
    assert!(
        (300_000..=360_000).contains(&k3_plan.net_vault_tokens),
        "expected ~0.3M tok on GLM-5.4 K3 1x2 (~9 GB/Spark), got {}",
        k3_plan.net_vault_tokens
    );
    assert!(k3_plan.prefix_per_rank + k3_plan.total_vault_per_rank <= k3_plan.grant_per_rank);

    // 4. Compact vs full index under the same 8 GiB/rank RACT grant on GLM-5.3-Flash 1x2.
    let glmf_compact_plan = plan_ract_bundles(&RactPartitionRequest {
        spec: glmf_compact,
        tier: BackingTier::SparkRdma,
        topology: "1x2".into(),
        ranks: 2,
        grant_per_rank: 8 << 30,
        prefix_per_rank: 256 << 20,
        hot_card_units: 0,
        reserved_hot_units: 0,
        kv_min_tokens: 1_000_000,
        kv_target_tokens: 2_000_000,
        hardware_verified: true,
    })
    .unwrap()
    .admitted()
    .unwrap()
    .clone();
    let glmf_full_plan = plan_ract_bundles(&RactPartitionRequest {
        spec: glmf_full,
        tier: BackingTier::SparkRdma,
        topology: "1x2".into(),
        ranks: 2,
        grant_per_rank: 8 << 30,
        prefix_per_rank: 256 << 20,
        hot_card_units: 0,
        reserved_hot_units: 0,
        kv_min_tokens: 1_000_000,
        kv_target_tokens: 2_000_000,
        hardware_verified: true,
    })
    .unwrap()
    .admitted()
    .unwrap()
    .clone();
    // Full index (`11,803 B/tok`) fits ~52.3% of compact (`6,171 B/tok`) in the exact same grant.
    assert!(glmf_compact_plan.net_vault_tokens > glmf_full_plan.net_vault_tokens * 18 / 10);

    // 5. Prefix + vault exceeding observed RACT grant fails closed.
    let overflow_partition = evaluate_explicit_vault_bundles(
        &RactPartitionRequest {
            spec: glm54_fp8,
            tier: BackingTier::SparkRdma,
            topology: "1x2".into(),
            ranks: 2,
            grant_per_rank: 64 << 20,
            prefix_per_rank: 60 << 20,
            hot_card_units: 100,
            reserved_hot_units: 0,
            kv_min_tokens: 64,
            kv_target_tokens: 64,
            hardware_verified: true,
        },
        &[100, 100],
    )
    .unwrap();
    assert!(matches!(
        overflow_partition,
        RactAdmissionOutcome::DeclinedAndReleased { .. }
    ));

    // 6. Spark leftover deduction includes #1518 8 MiB export ring + 4 KiB registration.
    let leftover = compute_spark_per_rank_leftover(SparkLeftoverInput {
        rank_usable_bytes: 120 << 30,
        routed_expert_bytes: 80 << 30,
        sm121_pte_bytes: 1 << 30,
        spark_worker_process_resident_bytes: 1_600_000_000,
        spark_io_and_workspace_bytes: 2 << 30,
        vision_tower_bytes: 1 << 30,
        expert_pull_export_ring_bytes: SPARK_EXPERT_PULL_EXPORT_RING_BYTES,
        expert_pull_registration_bytes: SPARK_EXPERT_PULL_REG_OVERHEAD_BYTES,
    })
    .unwrap();
    assert_eq!(
        leftover,
        (120u64 << 30)
            - (80u64 << 30)
            - (1u64 << 30)
            - 1_600_000_000
            - (2u64 << 30)
            - (1u64 << 30)
            - SPARK_EXPERT_PULL_EXPORT_RING_BYTES
            - SPARK_EXPERT_PULL_REG_OVERHEAD_BYTES
    );
}

#[test]
fn reduced_ract_grant_recomputes_net_cap_before_expert_handoff_and_warns_unqualified() {
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    #[derive(Default)]
    struct Rec(Arc<Mutex<Vec<(String, BTreeMap<String, String>)>>>);
    struct V<'a>(&'a mut BTreeMap<String, String>);
    impl Visit for V<'_> {
        fn record_str(&mut self, f: &Field, v: &str) {
            self.0.insert(f.name().into(), v.into());
        }
        fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
            self.0.insert(f.name().into(), format!("{v:?}"));
        }
    }
    impl Subscriber for Rec {
        fn enabled(&self, _: &Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, ev: &Event<'_>) {
            let mut map = BTreeMap::new();
            ev.record(&mut V(&mut map));
            assert_eq!(*ev.metadata().level(), Level::WARN);
            self.0.lock().unwrap().push((ev.metadata().target().into(), map));
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    let spec = FamilyKvTierSpec::glm54_fp8(2);
    let card_unit_bytes = spec.native_unit_bytes().unwrap();
    // Static v10 card KV holds 16,000 units (~1.024M tok, ~55.2 GB).
    let static_v10_kv_bytes = 16_000 * card_unit_bytes;

    let mk_req = |grant_per_rank: u64, verified: bool| ExpertHandoffRequest {
        ract: RactPartitionRequest {
            spec: spec.clone(),
            tier: BackingTier::SparkRdma,
            topology: "1x4".into(),
            ranks: 4,
            grant_per_rank,
            prefix_per_rank: 256 << 20,
            hot_card_units: 0,
            reserved_hot_units: 4,
            kv_min_tokens: 1_500_000,
            kv_target_tokens: 2_000_000,
            hardware_verified: verified,
        },
        static_v10_kv_bytes,
        card_bytes_per_native_unit: card_unit_bytes,
        min_stepping_hot_units: 4_000, // 256K tok active stepping floor
        max_expert_handoff_bytes: 40 << 30,
        residual_vram_after_experts_bytes: 500 * card_unit_bytes,
    };

    // 1. Generous RACT grant (28 GiB/rank × 4 = 112 GiB -> >2M vault tokens):
    //    frees full card headroom down to `min_stepping_hot_units`, hands freed VRAM to #1520,
    //    then expands hot KV upward with Step 4 residual VRAM, and emits `[UNQUALIFIED_WORK]`!
    let captured = Arc::new(Mutex::new(Vec::new()));
    let generous = tracing::subscriber::with_default(Rec(Arc::clone(&captured)), || {
        reconcile_ract_then_handoff_to_experts(&mk_req(28 << 30, false)).unwrap()
    });
    let (generous_handed, generous_final_hot) = match generous {
        ExpertHandoffResult::Reconciled {
            admission,
            handed_to_experts_bytes,
            final_hot_card_units,
            final_net_logical_tokens,
            ..
        } => {
            assert!(admission.unqualified_warning.is_some());
            assert!(final_net_logical_tokens >= 2_000_000);
            assert!(handed_to_experts_bytes > 0);
            assert!(final_hot_card_units >= 4_500, "Step 4 expanded hot pool with residual VRAM");
            (handed_to_experts_bytes, final_hot_card_units)
        }
        other => panic!("expected Reconciled, got {other:?}"),
    };
    let events = captured.lock().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].0, UNQUALIFIED_WORK_TARGET);
    assert_eq!(events[0].1.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
    assert_eq!(events[0].1.get("area").map(String::as_str), Some(SPARSE_KV_PAGING_AREA));
    assert_eq!(events[0].1.get("family").map(String::as_str), Some("glm54"));
    drop(events);

    // 2. Reduced RACT grant (12 GiB/rank × 4 = 48 GiB -> ~930K vault tokens):
    //    Recomputes net capacity BEFORE #1520 handoff -> keeps more card hot KV, hands strictly
    //    LESS VRAM to #1520 so `net >= KV_MIN_TOKENS` (1.5M) holds!
    let reduced = reconcile_ract_then_handoff_to_experts(&mk_req(12 << 30, true)).unwrap();
    match reduced {
        ExpertHandoffResult::Reconciled {
            handed_to_experts_bytes,
            final_hot_card_units,
            final_net_logical_tokens,
            ..
        } => {
            assert!(final_net_logical_tokens >= 1_500_000);
            assert!(
                handed_to_experts_bytes < generous_handed,
                "reduced RACT grant must shrink #1520 handoff BEFORE expert allocation"
            );
            assert!(final_hot_card_units > generous_final_hot);
        }
        other => panic!("expected Reconciled with smaller handoff, got {other:?}"),
    }

    // 3. Severely reduced RACT grant (4 GiB/rank × 4 = 16 GiB -> ~300K vault tok + 1.024M max card
    //    < 1.5M KV_MIN_TOKENS): MUST decline fail-closed BEFORE handing any VRAM to #1520!
    let declined = reconcile_ract_then_handoff_to_experts(&mk_req(4 << 30, true)).unwrap();
    assert!(matches!(
        declined,
        ExpertHandoffResult::DeclinedAndReleased {
            kv_min_tokens: 1_500_000,
            ..
        }
    ));
}

#[test]
fn plan_ract_bundles_glm54_fp8_single_rank_6mib_vault_fits_one_bundle() {
    // OCR #2 exact repro: GLM-5.4 FP8, 1 rank, 6 MiB vault budget (`4 MiB` latent + `2 MiB` index,
    // `0` reserves). `hi_bound == 1`, so probing 0 as a binary-search sentinel previously failed!
    let req = RactPartitionRequest {
        spec: FamilyKvTierSpec::glm54_fp8(0),
        tier: BackingTier::SparkRdma,
        topology: "1x1".into(),
        ranks: 1,
        grant_per_rank: 6 << 20,
        prefix_per_rank: 0,
        hot_card_units: 0,
        reserved_hot_units: 0,
        kv_min_tokens: 64,
        kv_target_tokens: 64,
        hardware_verified: true,
    };
    let plan = plan_ract_bundles(&req)
        .unwrap()
        .admitted()
        .expect("1 complete GLM-5.4 FP8 bundle (4 MiB latent + 2 MiB index) MUST fit in 6 MiB")
        .clone();
    assert_eq!(plan.net_vault_units, 1);
    assert_eq!(plan.net_vault_tokens, 64);
    assert_eq!(plan.total_vault_per_rank, 6 << 20);
    assert_eq!(plan.components[0].per_rank_reservation_bytes, 4 << 20);
    assert_eq!(plan.components[1].per_rank_reservation_bytes, 2 << 20);

    // With 4 MiB (< 6 MiB needed for latent+index THP rounding), 1 bundle does NOT fit -> declined.
    let mut req_4mib = req.clone();
    req_4mib.grant_per_rank = 4 << 20;
    assert!(matches!(
        plan_ract_bundles(&req_4mib).unwrap(),
        RactAdmissionOutcome::DeclinedAndReleased { .. }
    ));

    // Reserve-only (`net_units == 0`) fallback still works cleanly when `reserved_slots > 0`
    // and hot card units alone satisfy `kv_min_tokens`.
    let req_reserve_only = RactPartitionRequest {
        spec: FamilyKvTierSpec::glm54_fp8(1),
        tier: BackingTier::SparkRdma,
        topology: "1x1".into(),
        ranks: 1,
        grant_per_rank: 6 << 20, // fits 1 reserved slot per component (4 MiB + 2 MiB), 0 net bundles
        prefix_per_rank: 0,
        hot_card_units: 2,
        reserved_hot_units: 0,
        kv_min_tokens: 128,
        kv_target_tokens: 128,
        hardware_verified: true,
    };
    let reserve_plan = plan_ract_bundles(&req_reserve_only)
        .unwrap()
        .admitted()
        .expect("reserve-only fallback should succeed when hot card alone meets kv_min_tokens")
        .clone();
    assert_eq!(reserve_plan.net_vault_units, 0);
    assert_eq!(reserve_plan.net_hot_units, 2);
    assert_eq!(reserve_plan.net_logical_tokens, 128);
    assert!(reserve_plan.components[0].layout.is_some());
    assert!(reserve_plan.components[1].layout.is_some());
}

#[test]
fn zero_bundle_fallback_with_zero_reserves_admits_hot_only_without_empty_layout() {
    // Review #5336 I1: 4 MiB single-rank grant + 0 GLM-5.4 FP8 reserves cannot fit 1 vault bundle
    // (6 MiB needed), but 2 hot units (128 usable hot tokens) satisfy `kv_min_tokens == 128`.
    // Must admit cleanly with 0-slot components (`layout == None`, 0 vault bytes) instead of
    // rejecting because `KvVaultLayout::new(0, ...)` is invalid.
    let req_zero_reserves = RactPartitionRequest {
        spec: FamilyKvTierSpec::glm54_fp8(0),
        tier: BackingTier::SparkRdma,
        topology: "1x1".into(),
        ranks: 1,
        grant_per_rank: 4 << 20,
        prefix_per_rank: 0,
        hot_card_units: 2,
        reserved_hot_units: 0,
        kv_min_tokens: 128,
        kv_target_tokens: 128,
        hardware_verified: true,
    };
    let plan = plan_ract_bundles(&req_zero_reserves)
        .unwrap()
        .admitted()
        .expect("hot-only zero-bundle fallback with zero reserves must admit when hot meets min")
        .clone();
    assert_eq!(plan.net_vault_units, 0);
    assert_eq!(plan.net_vault_tokens, 0);
    assert_eq!(plan.net_hot_units, 2);
    assert_eq!(plan.net_logical_tokens, 128);
    assert_eq!(plan.total_vault_per_rank, 0);
    assert_eq!(plan.slab_pool_cluster_bytes, 4 << 20);
    assert_eq!(plan.components.len(), 2);
    for comp in &plan.components {
        assert!(comp.layout.is_none(), "0-slot component must construct no empty layout");
        assert_eq!(comp.gross_slots, 0);
        assert_eq!(comp.per_rank_reservation_bytes, 0);
        assert_eq!(comp.net_complete_units, 0);
    }

    // Same 4 MiB grant + 0 reserves with insufficient hot capacity (64 < 128) still declines!
    let mut req_short_hot = req_zero_reserves.clone();
    req_short_hot.hot_card_units = 1;
    assert!(matches!(
        plan_ract_bundles(&req_short_hot).unwrap(),
        RactAdmissionOutcome::DeclinedAndReleased {
            net_logical_tokens: 64,
            kv_min_tokens: 128,
            ..
        }
    ));

    // Mixed reserves: latent requires 1 reserved slot (4 MiB), index has 0 reserved slots (0 B).
    // 4 MiB grant fits latent's reserved slot + 0-slot index component without empty layout!
    let mut mixed_spec = FamilyKvTierSpec::glm54_fp8(0);
    mixed_spec.components[0].reserved_slots = 1;
    let req_mixed = RactPartitionRequest {
        spec: mixed_spec,
        ..req_zero_reserves
    };
    let mixed_plan = plan_ract_bundles(&req_mixed)
        .unwrap()
        .admitted()
        .expect("mixed reserve-only + zero-reserve component zero-bundle plan must admit")
        .clone();
    assert_eq!(mixed_plan.net_vault_units, 0);
    assert_eq!(mixed_plan.total_vault_per_rank, 4 << 20);
    assert_eq!(mixed_plan.slab_pool_cluster_bytes, 0);
    assert!(mixed_plan.components[0].layout.is_some());
    assert!(mixed_plan.components[1].layout.is_none());
}

#[test]
fn slab_pool_cluster_bytes_uses_actual_post_vault_remainder_not_prefix_floor() {
    // Review #5336 I2: explicit layout reserving 6 MiB/rank (`4 MiB` latent + `2 MiB` index)
    // on a single rank inside an 8 MiB/rank grant with `prefix_per_rank == 0` leaves 2 MiB/rank
    // for SlabPool (must NOT clamp to `req.prefix_per_rank == 0`).
    let spec = FamilyKvTierSpec::glm54_fp8(0);
    let req_1x1 = RactPartitionRequest {
        spec: spec.clone(),
        tier: BackingTier::SparkRdma,
        topology: "1x1".into(),
        ranks: 1,
        grant_per_rank: 8 << 20,
        prefix_per_rank: 0,
        hot_card_units: 0,
        reserved_hot_units: 0,
        kv_min_tokens: 64,
        kv_target_tokens: 64,
        hardware_verified: true,
    };
    let plan_1x1 = evaluate_explicit_vault_bundles(&req_1x1, &[1, 1])
        .unwrap()
        .admitted()
        .expect("explicit 1-slot bundles must fit inside 8 MiB on 1 rank")
        .clone();
    assert_eq!(plan_1x1.total_vault_per_rank, 6 << 20);
    assert_eq!(
        plan_1x1.slab_pool_cluster_bytes,
        2 << 20,
        "slab_pool_cluster_bytes must report actual post-vault THP remainder (ranks * (grant - vault))"
    );

    // Multi-rank (`1x2`, slot 0 co-locates all group banks on rank 0 -> 4 MiB latent + 2 MiB index
    // = 6 MiB/rank vault):
    // - 9 MiB/rank grant with `prefix_per_rank == 0` leaves 3 MiB/rank -> floors to 2 MiB/rank -> 4 MiB cluster.
    // - 10 MiB/rank grant with `prefix_per_rank == 2 MiB` leaves 4 MiB/rank -> 8 MiB cluster (not clamped to 2 MiB/rank).
    let req_1x2 = RactPartitionRequest {
        spec,
        topology: "1x2".into(),
        ranks: 2,
        grant_per_rank: 9 << 20,
        prefix_per_rank: 0,
        ..req_1x1
    };
    let plan_unaligned = evaluate_explicit_vault_bundles(&req_1x2, &[1, 1])
        .unwrap()
        .admitted()
        .unwrap()
        .clone();
    assert_eq!(plan_unaligned.total_vault_per_rank, 6 << 20);
    assert_eq!(plan_unaligned.slab_pool_cluster_bytes, 2 * (2 << 20));

    let req_with_floor = RactPartitionRequest {
        grant_per_rank: 10 << 20,
        prefix_per_rank: 2 << 20,
        ..req_1x2
    };
    let plan_with_floor = evaluate_explicit_vault_bundles(&req_with_floor, &[1, 1])
        .unwrap()
        .admitted()
        .unwrap()
        .clone();
    assert_eq!(plan_with_floor.total_vault_per_rank, 6 << 20);
    assert_eq!(plan_with_floor.slab_pool_cluster_bytes, 2 * (4 << 20));
}

#[test]
fn expert_handoff_step4_does_not_double_count_unabsorbed_freed_bytes_when_cap_binds() {
    // Review #5336 I4: when `max_expert_handoff_bytes` binds, the measured post-`#1520` residual
    // `residual_vram_after_experts_bytes` ALREADY includes freed KV bytes the experts did not
    // absorb. Step 4 must NOT add `freed_bytes - handed_to_experts_bytes` a second time!
    let spec = FamilyKvTierSpec::glm54_fp8(2);
    let unit_bytes = spec.native_unit_bytes().unwrap();
    let static_v10_units = 16_000u64;
    let static_v10_kv_bytes = static_v10_units * unit_bytes;
    let min_stepping_hot_units = 4_000u64;
    let expert_cap_units = 3_000u64; // binds well below freed 12,000 units!
    let extra_card_slack_units = 500u64;
    let total_available_vram_bytes = (static_v10_units + extra_card_slack_units) * unit_bytes;

    // Step 2 reserves 4,000 hot units -> frees 12,000 units; Step 3 hands capped 3,000 units to
    // `#1520`; measured post-`#1520` residual is (12,000 - 3,000 + 500) = 9,500 units.
    let measured_residual_bytes =
        ((static_v10_units - min_stepping_hot_units - expert_cap_units) + extra_card_slack_units)
            * unit_bytes;

    let req = ExpertHandoffRequest {
        ract: RactPartitionRequest {
            spec: spec.clone(),
            tier: BackingTier::SparkRdma,
            topology: "1x4".into(),
            ranks: 4,
            grant_per_rank: 28 << 30,
            prefix_per_rank: 256 << 20,
            hot_card_units: 0,
            reserved_hot_units: 4,
            kv_min_tokens: 1_500_000,
            kv_target_tokens: 2_000_000,
            hardware_verified: true,
        },
        static_v10_kv_bytes,
        card_bytes_per_native_unit: unit_bytes,
        min_stepping_hot_units,
        max_expert_handoff_bytes: expert_cap_units * unit_bytes,
        residual_vram_after_experts_bytes: measured_residual_bytes,
    };

    match reconcile_ract_then_handoff_to_experts(&req).unwrap() {
        ExpertHandoffResult::Reconciled {
            step2_hot_card_bytes,
            handed_to_experts_bytes,
            final_hot_card_units,
            ..
        } => {
            assert_eq!(step2_hot_card_bytes, min_stepping_hot_units * unit_bytes);
            assert_eq!(handed_to_experts_bytes, expert_cap_units * unit_bytes);
            assert_eq!(
                final_hot_card_units,
                static_v10_units + extra_card_slack_units - expert_cap_units,
                "Step 4 must expand strictly by measured residual without double-counting unabsorbed bytes"
            );
            let total_allocated = final_hot_card_units * unit_bytes + handed_to_experts_bytes;
            assert!(
                total_allocated <= total_available_vram_bytes,
                "hot ({}) + experts ({}) = {total_allocated} must never exceed available VRAM ({total_available_vram_bytes})",
                final_hot_card_units * unit_bytes,
                handed_to_experts_bytes
            );
        }
        other => panic!("expected Reconciled, got {other:?}"),
    }

    // Exact Codex #51207 minimal arithmetic case: static 10 units, step2 hot 4 units (frees 6),
    // expert cap 2 units (hands 2, leaving 4 unabsorbed), measured residual 4 units ->
    // final hot MUST be 4 + 4 = 8 units (hot 8 + experts 2 = 10 == static 10, NEVER hot 12 + experts 2!).
    let req_small = ExpertHandoffRequest {
        ract: RactPartitionRequest {
            spec: FamilyKvTierSpec::glm54_fp8(0),
            tier: BackingTier::SparkRdma,
            topology: "1x1".into(),
            ranks: 1,
            grant_per_rank: 64 << 20, // enough vault bundles for target/min so step2 = min_stepping_hot_units = 4
            prefix_per_rank: 0,
            hot_card_units: 0,
            reserved_hot_units: 0,
            kv_min_tokens: 640,
            kv_target_tokens: 640,
            hardware_verified: true,
        },
        static_v10_kv_bytes: 10 * unit_bytes,
        card_bytes_per_native_unit: unit_bytes,
        min_stepping_hot_units: 4,
        max_expert_handoff_bytes: 2 * unit_bytes,
        residual_vram_after_experts_bytes: 4 * unit_bytes,
    };
    match reconcile_ract_then_handoff_to_experts(&req_small).unwrap() {
        ExpertHandoffResult::Reconciled {
            step2_hot_card_bytes,
            handed_to_experts_bytes,
            final_hot_card_units,
            ..
        } => {
            assert_eq!(step2_hot_card_bytes, 4 * unit_bytes);
            assert_eq!(handed_to_experts_bytes, 2 * unit_bytes);
            assert_eq!(
                final_hot_card_units, 8,
                "static=10, step2=4, expert_cap=2, residual=4 must yield final_hot=8 (never 12)"
            );
            assert_eq!(
                final_hot_card_units * unit_bytes + handed_to_experts_bytes,
                10 * unit_bytes
            );
        }
        other => panic!("expected Reconciled for exact Codex #51207 case, got {other:?}"),
    }

    // Even when `max_expert_handoff_bytes` binds and measured residual is 0 (another owner used
    // the remaining VRAM), Step 4 must keep `final_hot_card_units == min_stepping_hot_units`.
    let req_zero_residual = ExpertHandoffRequest {
        residual_vram_after_experts_bytes: 0,
        ..req
    };
    match reconcile_ract_then_handoff_to_experts(&req_zero_residual).unwrap() {
        ExpertHandoffResult::Reconciled {
            handed_to_experts_bytes,
            final_hot_card_units,
            ..
        } => {
            assert_eq!(handed_to_experts_bytes, expert_cap_units * unit_bytes);
            assert_eq!(final_hot_card_units, min_stepping_hot_units);
        }
        other => panic!("expected Reconciled with 0 residual, got {other:?}"),
    }
}

// ============================================================================
// §7.1.2 & §7.1.4 — BackingVault, MigrationTx, PortBudget & ProgressDriver
// ============================================================================

#[test]
fn migration_tx_late_index_rejection_after_latent_success_keeps_source_valid_and_drains() {
    let layouts = [
        KvVaultLayout::new(4, 2, plain_page(64, 64), 1).unwrap(),
        KvVaultLayout::new(4, 1, plain_page(64, 16), 1).unwrap(),
    ];
    let leg_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];

    // Case A: Latent leg submits cleanly (delayed 2 drives), late index leg rejects at submit.
    // Source stays valid; latent leg MUST be drained to completion and its slot freed!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut fences = FrameFenceTracker::new();
        vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 2 });
        vault.push_fault(HostVaultFault::RejectNextSubmit {
            vault_id: 1,
            reason: "injected late index vault rejection".into(),
        });

        let mut tx = MigrationTx::reserve_store(
            1, 64, 64, vec![(10, 1)], &leg_specs, vec![0xABCD], &mut vault, &mut fences,
        )
        .unwrap();
        let reqs = [
            VaultStoreReq {
                vault_id: 0, slot: tx.legs[0].slot, generation: tx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }, DeviceRange { addr: 4096, bytes: 4096 }],
                producer_ready_token: 0, device_id: 0,
            },
            VaultStoreReq {
                vault_id: 1, slot: tx.legs[1].slot, generation: tx.legs[1].generation,
                bank_ranges: vec![DeviceRange { addr: 8192, bytes: 1024 }],
                producer_ready_token: 0, device_id: 0,
            },
        ];
        tx.submit_store(&reqs, &mut vault).unwrap();
        assert!(matches!(tx.state, MigrationTxState::RollingBack { .. }));
        assert_eq!(tx.legs[0].outcome, LegOutcome::Pending, "submitted latent leg must still drain");
        assert_eq!(tx.legs[1].outcome, LegOutcome::Failed { quiescent: true });
        assert_eq!(vault.vault_free_slots(1).unwrap(), 4, "unsubmitted index slot released immediately");
        assert_eq!(vault.vault_free_slots(0).unwrap(), 3, "submitted latent slot still pinned until drained");
        assert!(!fences.is_recyclable(10, 1), "source frame pinned while latent leg drains");

        // Drive until latent leg drains cleanly.
        for _ in 0..5 {
            tx.poll(&mut vault, &mut fences).unwrap();
        }
        assert!(matches!(tx.state, MigrationTxState::RolledBack { quarantined: false, .. }));
        assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
        assert_eq!(vault.vault_free_slots(0).unwrap(), 4, "drained latent slot released after rollback");
        assert!(fences.is_recyclable(10, 1), "source frame stays valid & unpinned after quiescent drain");
    }

    // Case B: Late index rejection AND the already-submitted latent leg fails unproven
    // (`quiescent = false`): MUST quarantine leg, card frame, AND landing buffer permanently!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts).unwrap();
        let mut fences = FrameFenceTracker::new();
        vault.push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 1,
            quiescent: false,
            reason: "unproven QP drain on latent leg".into(),
        });
        vault.push_fault(HostVaultFault::RejectNextSubmit {
            vault_id: 1,
            reason: "late index rejection".into(),
        });

        let mut tx = MigrationTx::reserve_store(
            2, 64, 64, vec![(11, 1)], &leg_specs, vec![0xBEEF], &mut vault, &mut fences,
        )
        .unwrap();
        let reqs = [
            VaultStoreReq {
                vault_id: 0, slot: tx.legs[0].slot, generation: tx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }, DeviceRange { addr: 4096, bytes: 4096 }],
                producer_ready_token: 0, device_id: 0,
            },
            VaultStoreReq {
                vault_id: 1, slot: tx.legs[1].slot, generation: tx.legs[1].generation,
                bank_ranges: vec![DeviceRange { addr: 8192, bytes: 1024 }],
                producer_ready_token: 0, device_id: 0,
            },
        ];
        tx.submit_store(&reqs, &mut vault).unwrap();
        for _ in 0..4 {
            tx.poll(&mut vault, &mut fences).unwrap();
        }
        assert!(matches!(tx.state, MigrationTxState::RolledBack { quarantined: true, .. }));
        assert_eq!(tx.legs[0].outcome, LegOutcome::Quarantined);
        assert!(fences.is_quarantined(11, 1));
        assert!(fences.is_buffer_quarantined(0xBEEF));
        assert!(!fences.is_recyclable(11, 1));
        assert!(!vault.health().is_active());
    }
}


#[test]
fn migration_tx_delayed_tp_sibling_and_destructive_poll_ticket_retention() {
    let layouts = [
        KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap(),
        KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap(),
    ];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut fences = FrameFenceTracker::new();
    // TP rank 0 (vault 0) completes immediately; TP sibling rank 1 (vault 1) is delayed 3 drives.
    vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 1, drives: 3 });

    let leg_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 1, format_tag: 1, subpage_rows: 64 },
    ];
    let mut tx = MigrationTx::reserve_store(
        10, 64, 64, vec![(20, 1), (21, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
    )
    .unwrap();
    let reqs = [
        VaultStoreReq {
            vault_id: 0, slot: tx.legs[0].slot, generation: tx.legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0, device_id: 0,
        },
        VaultStoreReq {
            vault_id: 1, slot: tx.legs[1].slot, generation: tx.legs[1].generation,
            bank_ranges: vec![DeviceRange { addr: 4096, bytes: 4096 }],
            producer_ready_token: 0, device_id: 1,
        },
    ];
    tx.submit_store(&reqs, &mut vault).unwrap();

    // Drive 1: rank 0 finishes (destructive poll returns Sealed); rank 1 is still Pending!
    tx.poll(&mut vault, &mut fences).unwrap();
    assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
    assert_eq!(tx.legs[1].outcome, LegOutcome::Pending);
    assert_eq!(tx.state, MigrationTxState::Submitted, "must NOT commit before TP sibling finishes");
    // Prove the underlying `poll_ticket` WAS destructive: re-polling leg 0 directly returns Closed!
    assert_eq!(vault.poll_ticket(tx.legs[0].ticket.unwrap()), VaultStatus::Closed);

    // Drives 2..3: rank 1 still pending, leg 0's retained Sealed outcome stays intact!
    tx.poll(&mut vault, &mut fences).unwrap();
    tx.poll(&mut vault, &mut fences).unwrap();
    assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
    assert_eq!(tx.legs[1].outcome, LegOutcome::Pending);
    assert!(!tx.is_committed());

    // Drive 4: rank 1 finishes -> tx commits atomically!
    tx.poll(&mut vault, &mut fences).unwrap();
    assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
    assert_eq!(tx.legs[1].outcome, LegOutcome::Sealed);
    assert_eq!(tx.state, MigrationTxState::Committed);
    assert!(fences.is_recyclable(20, 1) && fences.is_recyclable(21, 1));
}


#[test]
fn migration_tx_cancellation_and_store_commit_respect_open_frame_pin_set_and_transport_fences() {
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];

    // 1. Non-cancelled store with open GPU `FramePinSet` consumer event: transport finishes first,
    //    tx MUST stay in `WaitingConsumerFences` until the CUDA consumer event retires!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut fences = FrameFenceTracker::new();
        fences
            .pin_step(FramePinSet {
                step_id: 1,
                lane: 0,
                frames: vec![(30, 1)],
                consumer_event: ConsumerEventId(101),
            })
            .unwrap();

        let mut tx = MigrationTx::reserve_store(
            1, 64, 64, vec![(30, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap();
        tx.submit_store(
            &[VaultStoreReq {
                vault_id: 0, slot: tx.legs[0].slot, generation: tx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0, device_id: 0,
            }],
            &mut vault,
        )
        .unwrap();

        tx.poll(&mut vault, &mut fences).unwrap();
        assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
        assert_eq!(
            tx.state,
            MigrationTxState::WaitingConsumerFences,
            "DMA drain alone must NEVER retire a frame with live GPU consumers"
        );
        assert!(!fences.is_recyclable(30, 1));

        // Now retire GPU consumer event -> frame becomes recyclable and tx commits!
        let freed = fences.retire_consumer_event(ConsumerEventId(101));
        assert_eq!(freed, vec![(30, 1)]);
        tx.poll(&mut vault, &mut fences).unwrap();
        assert_eq!(tx.state, MigrationTxState::Committed);
        assert!(fences.is_recyclable(30, 1));
    }

    // 2. Cancellation with BOTH open `FramePinSet` and open transport fence:
    //    keeps frame pinned until BOTH transport AND consumer fences retire!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut fences = FrameFenceTracker::new();
        vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 2 });
        fences
            .pin_step(FramePinSet {
                step_id: 2,
                lane: 1,
                frames: vec![(31, 1)],
                consumer_event: ConsumerEventId(102),
            })
            .unwrap();

        let mut tx = MigrationTx::reserve_store(
            2, 64, 64, vec![(31, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap();
        tx.submit_store(
            &[VaultStoreReq {
                vault_id: 0, slot: tx.legs[0].slot, generation: tx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0, device_id: 0,
            }],
            &mut vault,
        )
        .unwrap();
        tx.cancel("client cancelled request");
        tx.poll(&mut vault, &mut fences).unwrap();
        assert!(matches!(tx.state, MigrationTxState::RollingBack { .. }));
        assert!(!fences.is_recyclable(31, 1));

        // Finish draining transport: tx reaches RolledBack, vault slot released, BUT frame 31 is
        // STILL non-recyclable because GPU consumer event 102 is open!
        tx.poll(&mut vault, &mut fences).unwrap();
        tx.poll(&mut vault, &mut fences).unwrap();
        assert!(matches!(tx.state, MigrationTxState::RolledBack { quarantined: false, .. }));
        assert_eq!(vault.vault_free_slots(0).unwrap(), 4);
        assert_eq!(fences.transport_pin_count(31, 1), 0);
        assert_eq!(fences.consumer_pin_count(31, 1), 1);
        assert!(!fences.is_recyclable(31, 1));

        // Retire GPU consumer event -> now frame 31 is finally recyclable.
        assert_eq!(fences.retire_consumer_event(ConsumerEventId(102)), vec![(31, 1)]);
        assert!(fences.is_recyclable(31, 1));
    }
}


#[test]
fn migration_tx_native_unit_boundaries_64_255_256_compact_and_full_index() {
    // GLM-5.3-Flash: 256-token native unit = 4×64-tok latent + 1 pool-key + (optional) 4×64 full-index.
    for full_index in [false, true] {
        let mut layouts = vec![
            KvVaultLayout::new(8, 2, plain_page(64, 64), 1).unwrap(), // latent (4 subpages per 256-tok unit)
            KvVaultLayout::new(4, 2, plain_page(64, 16), 1).unwrap(), // pool keys (1 per 256-tok unit)
        ];
        if full_index {
            layouts.push(KvVaultLayout::new(8, 2, plain_page(64, 32), 1).unwrap()); // full index (4 subpages)
        }
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 512 << 10]));
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
        // Explicitly declare sub-sampled 4-tok pool-key geometry on vault 1 (64 records × 4 = 256 rows/slot).
        vault
            .set_vault_geometry(1, VaultComponentGeometry::subsampled(256, None))
            .unwrap();
        let mut fences = FrameFenceTracker::new();

        let mut leg_specs = vec![
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        if full_index {
            for _ in 0..4 {
                leg_specs.push(tx::StoreLegSpec {
                    vault_id: 2,
                    owner_rank: 0,
                    format_tag: 3,
                    subpage_rows: 64,
                });
            }
        }

        // 1. A single 64-token sealed subpage OR 255 tokens MUST NEVER free a 256-token unit!
        for incomplete in [64u16, 128, 255] {
            let err = MigrationTx::reserve_store(
                1, 256, incomplete, vec![(0, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
            )
            .unwrap_err();
            assert_eq!(
                err,
                KvPagingError::IncompleteNativeUnit {
                    sealed_rows: incomplete,
                    native_unit_rows: 256
                }
            );
            assert_eq!(vault.vault_free_slots(0).unwrap(), 8, "zero slots reserved on reject");
            assert_eq!(vault.vault_free_slots(1).unwrap(), 4);
        }

        // 2. Complete 256-token native unit commits atomically and restores byte-for-byte!
        {
            let mut mem = dev_mem.lock().unwrap();
            for (i, b) in mem[..65536].iter_mut().enumerate() {
                *b = ((i * 17 + 5) & 0xFF) as u8;
            }
        }
        let mut tx = MigrationTx::reserve_store(
            2, 256, 256, vec![(0, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap();
        let mut store_reqs = Vec::new();
        let mut cursor = 0u64;
        for leg in &tx.legs {
            let page_bytes = match leg.vault_id {
                0 => 64 * 64,
                1 => 64 * 16,
                2 => 64 * 32,
                _ => unreachable!(),
            };
            store_reqs.push(VaultStoreReq {
                vault_id: leg.vault_id,
                slot: leg.slot,
                generation: leg.generation,
                bank_ranges: vec![
                    DeviceRange { addr: cursor, bytes: page_bytes },
                    DeviceRange { addr: cursor + page_bytes as u64, bytes: page_bytes },
                ],
                producer_ready_token: 0,
                device_id: 0,
            });
            cursor += (2 * page_bytes) as u64;
        }
        let total_unit_bytes = cursor as usize;
        tx.submit_store(&store_reqs, &mut vault).unwrap();
        tx.poll(&mut vault, &mut fences).unwrap();
        assert_eq!(tx.state, MigrationTxState::Committed);
        assert_eq!(vault.vault_free_slots(0).unwrap(), 4);
        assert_eq!(vault.vault_free_slots(1).unwrap(), 3);
        if full_index {
            assert_eq!(vault.vault_free_slots(2).unwrap(), 4);
        }

        // Restore into a fresh destination offset and verify byte-exact equality + exclusive vault
        // slot deletion after `CompleteGpuVisible`!
        let restore_specs: Vec<tx::RestoreLegSpec> = tx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            3, 256, vec![(1, 1)], &restore_specs, Vec::new(), &vault, &mut fences,
        )
        .unwrap();
        let dst_base = 128_000u64;
        let mut dst_cursor = dst_base;
        let mut fetch_reqs = Vec::new();
        for leg in &rtx.legs {
            let page_bytes = match leg.vault_id {
                0 => 64 * 64,
                1 => 64 * 16,
                2 => 64 * 32,
                _ => unreachable!(),
            };
            fetch_reqs.push(VaultFetchReq {
                vault_id: leg.vault_id,
                slot: leg.slot,
                generation: leg.generation,
                dst_ranges: vec![
                    (0, DeviceRange { addr: dst_cursor, bytes: page_bytes }),
                    (1, DeviceRange { addr: dst_cursor + page_bytes as u64, bytes: page_bytes }),
                ],
                device_id: 0,
            });
            dst_cursor += (2 * page_bytes) as u64;
        }
        rtx.submit_restore(&fetch_reqs, &mut vault).unwrap();
        rtx.poll(&mut vault, &mut fences).unwrap();
        assert_eq!(rtx.state, MigrationTxState::Committed);
        // Vault copies deleted after CompleteGpuVisible!
        assert_eq!(vault.vault_free_slots(0).unwrap(), 8);
        assert_eq!(vault.vault_free_slots(1).unwrap(), 4);
        if full_index {
            assert_eq!(vault.vault_free_slots(2).unwrap(), 8);
        }
        let mem = dev_mem.lock().unwrap();
        assert_eq!(
            &mem[dst_base as usize..dst_base as usize + total_unit_bytes],
            &mem[..total_unit_bytes],
            "restored 256-tok unit (full_index={full_index}) must be byte-exact"
        );
    }
}


#[test]
fn spark_rdma_vault_real_1519_multi_vault_migration_tx_and_zero_byte_prefix_seam() -> anyhow::Result<()> {
    const SRC_BASE: u64 = 0x5000_0000;
    const DST_BASE: u64 = 0x6000_0000;

    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let mut producer = ProducerReady::new(device)?;

    let (mut engine, shared, failures) = make_mock_cluster_with_retained(
        2,
        8 << 20,
        &[
            (SRC_BASE, 256 << 10, 0, true),
            (DST_BASE, 256 << 10, 0, false),
        ],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    engine.set_owner_landing_verified_for_test(true);

    let latent_page = plain_page(64, 656); // 41,984 B (GLM-5.4 FP8 latent)
    let index_page = plain_page(64, 132); // 8,448 B (GLM-5.4 index)
    let layouts = [
        KvVaultLayout::new(4, 2, latent_page, 2)?,
        KvVaultLayout::new(4, 1, index_page, 2)?,
    ];
    let limits = VaultLimits {
        tickets: 4,
        ops_per_ticket: 64,
        timeout: Duration::from_secs(2),
    };

    // Fallible #1519 port attachment check: missing physical RDMA port fails cleanly!
    assert!(SparkVaultRegistry::reserve_on_engine(&mut engine, &layouts, limits).is_err());
    assert!(!engine.has_vault());

    static PORT_SEQ: AtomicU64 = AtomicU64::new(1);
    let nic = format!("test-kv-paging-1519-{}", PORT_SEQ.fetch_add(1, Ordering::Relaxed));
    for r in 0..2 {
        engine.rank_engine_mut(r).backend_mut().set_rdma_port(&nic, 1);
    }
    let mut registry = SparkVaultRegistry::reserve_on_engine(&mut engine, &layouts, limits)?;
    assert!(engine.has_vault());

    // Retain `RemoteArenaCopyEngine` inside `PrefixCache` with BOTH `bytes == 0` AND `entries == 0`!
    let mut cache: PrefixCache<crate::shared::prefix::remote_copy::RemoteArenaCopyEngine<'_, _>> = PrefixCache::new(
        test_family_layout(64, 8),
        PrefixConfig {
            entries: 0,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        Some((
            cuteafd_hostcache::config::Config {
                bytes: 4 << 20,
                chunk_bytes: 2 << 20,
                ..Default::default()
            },
            engine,
        )),
    )?;
    assert!(cache.host_engine_mut().is_some(), "vault-attached engine retained even with entries == 0");
    assert!(cache.host_config().is_none(), "prefix SlabPool forced disabled");
    assert!(cache.stats().host.is_none());

    // Write deterministic source bytes for 2 latent banks + 1 index bank.
    let latent_bytes = latent_page.page_bytes as usize;
    let index_bytes = index_page.page_bytes as usize;
    let src_latent: Vec<u8> = (0..latent_bytes * 2).map(|i| (i * 29 + 3) as u8).collect();
    let src_index: Vec<u8> = (0..index_bytes).map(|i| (i * 13 + 7) as u8).collect();
    shared.write(0, 0, &src_latent);
    shared.write(0, latent_bytes * 2, &src_index);

    producer.record(&stream)?;
    let producers = [producer];
    let mut fences = FrameFenceTracker::new();

    // Run 5-step atomic `MigrationTx` Store across BOTH real #1519 vaults via `PrefixCache::host_engine_mut`!
    let leg_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];
    let restored_legs = {
        let remote = cache.host_engine_mut().unwrap();
        let mut spark_vault = SparkRdmaVault::new(remote, &mut registry, &producers);
        let mut tx = MigrationTx::reserve_store(
            1, 64, 64, vec![(0, 1)], &leg_specs, Vec::new(), &mut spark_vault, &mut fences,
        )?;
        let reqs = [
            VaultStoreReq {
                vault_id: 0,
                slot: tx.legs[0].slot,
                generation: tx.legs[0].generation,
                bank_ranges: vec![
                    DeviceRange { addr: SRC_BASE, bytes: latent_bytes },
                    DeviceRange { addr: SRC_BASE + latent_bytes as u64, bytes: latent_bytes },
                ],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: 1,
                slot: tx.legs[1].slot,
                generation: tx.legs[1].generation,
                bank_ranges: vec![DeviceRange {
                    addr: SRC_BASE + (latent_bytes * 2) as u64,
                    bytes: index_bytes,
                }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ];
        tx.submit_store(&reqs, &mut spark_vault)?;
        for _ in 0..64 {
            tx.poll(&mut spark_vault, &mut fences)?;
            if tx.is_final() {
                break;
            }
        }
        assert_eq!(tx.state, MigrationTxState::Committed);
        assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
        assert_eq!(tx.legs[1].outcome, LegOutcome::Sealed);
        tx.legs
    };

    // Now run 5-step atomic `MigrationTx` Restore back into `DST_BASE` and verify byte-exact data!
    {
        let remote = cache.host_engine_mut().unwrap();
        let mut spark_vault = SparkRdmaVault::new(remote, &mut registry, &producers);
        let restore_specs: Vec<tx::RestoreLegSpec> = restored_legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            2, 64, vec![(1, 1)], &restore_specs, Vec::new(), &spark_vault, &mut fences,
        )?;
        let fetch_reqs = [
            VaultFetchReq {
                vault_id: 0,
                slot: rtx.legs[0].slot,
                generation: rtx.legs[0].generation,
                dst_ranges: vec![
                    (0, DeviceRange { addr: DST_BASE, bytes: latent_bytes }),
                    (1, DeviceRange { addr: DST_BASE + latent_bytes as u64, bytes: latent_bytes }),
                ],
                device_id: 0,
            },
            VaultFetchReq {
                vault_id: 1,
                slot: rtx.legs[1].slot,
                generation: rtx.legs[1].generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: DST_BASE + (latent_bytes * 2) as u64,
                        bytes: index_bytes,
                    },
                )],
                device_id: 0,
            },
        ];
        rtx.submit_restore(&fetch_reqs, &mut spark_vault)?;
        for _ in 0..64 {
            rtx.poll(&mut spark_vault, &mut fences)?;
            if rtx.is_final() {
                break;
            }
        }
        assert_eq!(rtx.state, MigrationTxState::Committed);
        assert_eq!(rtx.legs[0].outcome, LegOutcome::CompleteGpuVisible);
        assert_eq!(rtx.legs[1].outcome, LegOutcome::CompleteGpuVisible);
        assert_eq!(spark_vault.vault_free_slots(0)?, 4, "vault copy deleted after restore");
        assert_eq!(spark_vault.vault_free_slots(1)?, 4, "vault copy deleted after restore");
    }

    assert_eq!(shared.read(2, 0, latent_bytes * 2), src_latent);
    assert_eq!(shared.read(2, latent_bytes * 2, index_bytes), src_index);
    assert!(failures.lock().unwrap().is_empty());
    Ok(())
}


#[test]
fn port_budget_49110_pull_floor_prefix_writes_shared_active_producer_ready_and_unproven() {
    let port = PortBudget::new(Limits::IDLE);
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    vault.attach_port_budget(Arc::clone(&port));

    // 1. Unsignaled `producer_ready` MUST NOT hold `Waiting` in `PortBudget`!
    vault.set_producer_ready(7, false);
    let (slot, gen) = vault.reserve_slot(0).unwrap();
    let ticket = vault
        .submit_seal(&VaultStoreReq {
            vault_id: 0,
            slot,
            generation: gen,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 7,
            device_id: 0,
        })
        .unwrap();
    assert!(!vault.ticket_holds_waiting(ticket));
    vault.drive().unwrap();
    vault.drive().unwrap();
    assert!(
        !vault.ticket_holds_waiting(ticket),
        "CUDA producer_ready wait is NOT ready work and must not hold Waiting"
    );
    assert_eq!(vault.poll_ticket(ticket), VaultStatus::Pending);

    // Block Class::Prefix writes behind an active Miss waiter, then signal `producer_ready`:
    // now `Waiting` registers and holds cleanly until Miss clears!
    let miss_wait = port.waiting(Class::Miss, 0);
    let active_miss = port.try_read(Class::Miss, 0, 0, 4096).unwrap();
    vault.set_producer_ready(7, true);
    vault.drive().unwrap();
    assert!(vault.ticket_holds_waiting(ticket), "once producer signals, save registers Waiting");
    assert_eq!(vault.poll_ticket(ticket), VaultStatus::Pending, "paced under Class::Prefix behind Miss");
    drop((active_miss, miss_wait));
    vault.drive().unwrap();
    assert_eq!(vault.poll_ticket(ticket), VaultStatus::Sealed);

    // 2. Guaranteed `Pull` floor under steady `Miss` (public `TURN_AFTER` aging) + cancellation
    //    on withdrawal/drain.
    let miss_steady = port.waiting(Class::Miss, 0);
    let pull_wait = port.waiting(Class::Pull, 0);
    assert!(port.try_read(Class::Pull, 0, 0, 4096).is_none());
    std::thread::sleep(TURN_AFTER + Duration::from_millis(5));
    let pull_turn = port
        .try_read(Class::Pull, 0, 0, 4096)
        .expect("Pull must receive its guaranteed aged floor turn under steady Miss");
    drop((pull_turn, pull_wait, miss_steady));

    // Ready read blocked only by another destination card stays registered and cancels on drain.
    let card1_read = port.try_read(Class::Prefix, 0, 1, 512 << 10).unwrap();
    let card0_wait = port.waiting(Class::Miss, 0);
    assert!(port.try_read(Class::Miss, 0, 0, 4096).is_none());
    assert!(port.drain(0));
    drop(card0_wait);
    drop(card1_read);
    port.resume(0);

    // 3. `SharedActive` shrinks limits mid-transfer (3 ranks / 4 MiB -> 1 rank / 256 KiB / 128 KiB).
    let pressure = Arc::new(SharedPortPressure::new(SharedPortState::Dedicated));
    port.watch(Arc::clone(&pressure));
    let out: Vec<_> = (0..3)
        .map(|r| port.try_read(Class::Prefix, r, 0, 512 << 10).unwrap())
        .collect();
    pressure.set(SharedPortState::SharedActive);
    assert_eq!(port.limits().ranks, 1);
    assert_eq!(port.limits().read_bytes, 256 << 10);
    assert_eq!(port.limits().chunk_bytes, 128 << 10);
    assert!(port.try_read(Class::Prefix, 0, 0, 128 << 10).is_none());
    drop(out);
    let narrowed = port.try_read(Class::Prefix, 0, 0, 128 << 10).unwrap();
    assert!(port.try_read(Class::Prefix, 1, 0, 128 << 10).is_none(), "capped at 1 rank");
    drop(narrowed);
    pressure.set(SharedPortState::Dedicated);

    // 4. Unproven read closes the port and blocks ALL further reads until quiet/restart!
    vault.push_fault(HostVaultFault::FailNextTicket {
        vault_id: 0,
        after_drives: 0,
        quiescent: false,
        reason: "unproven read drain".into(),
    });
    let fetch_ticket = vault
        .submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot,
            generation: gen,
            dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
            device_id: 0,
        })
        .unwrap();
    vault.drive().unwrap();
    assert!(matches!(
        vault.poll_ticket(fetch_ticket),
        VaultStatus::Failed { quiescent: false, .. }
    ));
    assert!(port.closed(), "unproven read MUST close PortBudget");
    assert!(port.try_read(Class::Miss, 0, 0, 4096).is_none());
    assert!(port.try_read(Class::Prefix, 0, 1, 4096).is_none());
    assert!(port.try_read(Class::Pull, 0, 1, 4096).is_none());
}


#[test]
fn condvar_progress_driver_advances_opposite_gpu_pull_and_vault_with_zero_submissions() {
    /// Opposite-GPU `#1518`-style `Pull` participant holding a `PortBudget` credit on GPU 1 until
    /// `release_at` passes — driven solely by the Condvar progress thread with ZERO compute submits!
    struct DelayedOppositeGpuPull {
        credit: Option<Credit>,
        release_at: Instant,
        completed: Arc<AtomicBool>,
        wake: WakeSignal,
    }
    impl ProgressParticipant for DelayedOppositeGpuPull {
        fn name(&self) -> &str {
            "expert_pull_gpu1"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            if self.credit.is_some() && Instant::now() >= self.release_at {
                self.credit = None; // returns GPU 1 credit to shared `PortBudget`!
                self.completed.store(true, Ordering::Release);
                self.wake.notify();
                return Ok(true);
            }
            Ok(false)
        }
        fn has_work_or_credits(&self) -> bool {
            self.credit.is_some()
        }
    }

    /// GPU 0 KV vault restore participant waiting behind GPU 1's `Pull` credit on the same
    /// `PortBudget`, advancing with ZERO new compute submissions!
    struct VaultRestoreParticipant {
        vault: HostDdr5Vault,
        ticket: Option<BackingTicket>,
        finished: Arc<AtomicBool>,
    }
    impl ProgressParticipant for VaultRestoreParticipant {
        fn name(&self) -> &str {
            "kv_vault_gpu0"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            let Some(ticket) = self.ticket else {
                return Ok(false);
            };
            self.vault.drive()?;
            match self.vault.poll_ticket(ticket) {
                VaultStatus::Pending => Ok(false),
                VaultStatus::CompleteGpuVisible => {
                    self.ticket = None;
                    self.finished.store(true, Ordering::Release);
                    Ok(true)
                }
                other => Err(KvPagingError::Transport {
                    quiescent: true,
                    reason: format!("unexpected status {other:?}"),
                }),
            }
        }
        fn has_work_or_credits(&self) -> bool {
            self.ticket.is_some()
        }
    }

    // Must work identically via real OS `Condvar::wait_timeout` under BOTH `HostWait::Block` AND
    // `HostWait::Spin` (NEVER `wait_policy::Backoff`!).
    for host_wait in [HostWait::Block, HostWait::Spin] {
        let port = PortBudget::new(Limits::IDLE);
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 32 << 10]));
        dev_mem.lock().unwrap()[..4096].fill(0x7E);

        let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
        let (slot, gen) = vault.reserve_slot(0).unwrap();
        let seal_ticket = vault
            .submit_seal(&VaultStoreReq {
                vault_id: 0,
                slot,
                generation: gen,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            })
            .unwrap();
        vault.drive().unwrap();
        assert_eq!(vault.poll_ticket(seal_ticket), VaultStatus::Sealed);

        // Attach shared PortBudget and let opposite-GPU (GPU 1) `#1518` Pull hold the port!
        vault.attach_port_budget(Arc::clone(&port));
        let pull_credit = port
            .try_read(Class::Pull, 0, 1, 512 << 10)
            .expect("GPU 1 Pull takes port");

        // Submit GPU 0 vault restore while GPU 1 holds the port -> blocked on PortBudget!
        let restore_ticket = vault
            .submit_fetch(&VaultFetchReq {
                vault_id: 0,
                slot,
                generation: gen,
                dst_ranges: vec![(0, DeviceRange { addr: 8192, bytes: 4096 })],
                device_id: 0,
            })
            .unwrap();

        let wake = WakeSignal::new();
        let pull_done = Arc::new(AtomicBool::new(false));
        let vault_done = Arc::new(AtomicBool::new(false));

        let participants: Vec<Box<dyn ProgressParticipant>> = vec![
            Box::new(DelayedOppositeGpuPull {
                credit: Some(pull_credit),
                release_at: Instant::now() + Duration::from_millis(15),
                completed: Arc::clone(&pull_done),
                wake: wake.clone(),
            }),
            Box::new(VaultRestoreParticipant {
                vault,
                ticket: Some(restore_ticket),
                finished: Arc::clone(&vault_done),
            }),
        ];

        // Spawn real OS Condvar driver thread with ZERO new compute submissions!
        let handle = ProgressDriverHandle::spawn(
            wake,
            participants,
            host_wait,
            Duration::from_millis(2),
        )
        .unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        while !(pull_done.load(Ordering::Acquire) && vault_done.load(Ordering::Acquire)) {
            assert!(
                Instant::now() < deadline,
                "Condvar driver failed to progress under {host_wait:?} with zero submissions"
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        let stats = handle.shutdown_and_join().unwrap();
        assert!(
            stats.condvar_waits >= 1,
            "driver MUST use real Condvar::wait_timeout even under {host_wait:?} (got {:?})",
            stats
        );
        assert!(stats.progress_events >= 2);
        assert!(
            dev_mem.lock().unwrap()[8192..8192 + 4096]
                .iter()
                .all(|&b| b == 0x7E),
            "GPU 0 vault restore must complete byte-exact after opposite-GPU Pull retires"
        );
    }
}


#[test]
fn progress_driver_shutdown_clean_drain_and_bounded_non_quiescent_timeout() {
    struct DelayedFinish {
        ready_at: Instant,
        done: bool,
    }
    impl ProgressParticipant for DelayedFinish {
        fn name(&self) -> &str {
            "delayed_clean"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            if !self.done && Instant::now() >= self.ready_at {
                self.done = true;
                return Ok(true);
            }
            Ok(false)
        }
        fn has_work_or_credits(&self) -> bool {
            !self.done
        }
    }

    struct PermanentlyStuck;
    impl ProgressParticipant for PermanentlyStuck {
        fn name(&self) -> &str {
            "stuck_engine"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            Ok(false)
        }
        fn has_work_or_credits(&self) -> bool {
            true
        }
    }

    // 1. Clean shutdown drains pending work within `shutdown_timeout` and returns `Ok(stats)`.
    {
        let wake = WakeSignal::new();
        let participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(DelayedFinish {
            ready_at: Instant::now() + Duration::from_millis(20),
            done: false,
        })];
        let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake,
            participants,
            HostWait::Spin,
            Duration::from_millis(3),
            Duration::from_millis(500),
        )
        .unwrap();
        let stats = handle.shutdown_and_join().unwrap();
        assert!(stats.condvar_waits >= 1);
        assert_eq!(stats.progress_events, 1);
    }

    // 2. Stuck participant MUST NOT tight-spin or hang: returns explicit
    //    `DriverShutdownError::TimedOutNonQuiescent` with paced Condvar waits!
    {
        let wake = WakeSignal::new();
        let participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(PermanentlyStuck)];
        let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake,
            participants,
            HostWait::Block,
            Duration::from_millis(5),
            Duration::from_millis(40),
        )
        .unwrap();
        let started = Instant::now();
        let err = handle.shutdown_and_join().unwrap_err();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "bounded shutdown must finish promptly (took {elapsed:?})"
        );
        match err {
            DriverShutdownError::TimedOutNonQuiescent {
                pending_participants,
                stats,
                ..
            } => {
                assert_eq!(pending_participants, vec!["stuck_engine".to_string()]);
                assert!(
                    stats.condvar_waits >= 2,
                    "shutdown drain must pace via Condvar::wait_timeout (got {stats:?})"
                );
                assert!(
                    stats.drive_rounds < 500,
                    "paced shutdown drain must NOT tight-spin (got {} rounds in {elapsed:?})",
                    stats.drive_rounds
                );
            }
            other => panic!("expected TimedOutNonQuiescent, got {other:?}"),
        }
    }

    // 3. `Drop` on a handle with a stuck participant completes within bounded `shutdown_timeout`
    //    instead of hanging forever!
    {
        let wake = WakeSignal::new();
        let participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(PermanentlyStuck)];
        let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake,
            participants,
            HostWait::Block,
            Duration::from_millis(5),
            Duration::from_millis(30),
        )
        .unwrap();
        let started = Instant::now();
        drop(handle);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "Drop must use bounded drain and never hang"
        );
    }

    // 4. `ProgressDriver::run_until_quiescent` NEVER falsely returns `Ok` when `wake.shutdown()`
    //    fires while work is still pending!
    {
        let wake = WakeSignal::new();
        wake.shutdown_with_timeout(Duration::from_millis(20));
        let driver = ProgressDriver::new(wake, Duration::from_millis(4));
        let mut participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(PermanentlyStuck)];
        let err = driver
            .run_until_quiescent(&mut participants, HostWait::Spin, Duration::from_secs(2))
            .unwrap_err();
        assert!(
            matches!(err, KvPagingError::Transport { quiescent: false, .. }),
            "run_until_quiescent must return non-quiescent error on shutdown with pending work, got {err:?}"
        );
    }
}


#[test]
fn migration_tx_store_commit_waits_for_concurrent_transport_pin_via_is_recyclable() {
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut fences = FrameFenceTracker::new();
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];

    // Two concurrent transport pins on frame (42, 1): tx 1 (store) and tx 99 (another live transport)!
    fences.pin_transport(99, &[(42, 1)]).unwrap();
    let mut tx = MigrationTx::reserve_store(
        1,
        64,
        64,
        vec![(42, 1)],
        &leg_specs,
        Vec::new(),
        &mut vault,
        &mut fences,
    )
    .unwrap();
    assert_eq!(fences.transport_pin_count(42, 1), 2);
    tx.submit_store(
        &[VaultStoreReq {
            vault_id: 0,
            slot: tx.legs[0].slot,
            generation: tx.legs[0].generation,
            bank_ranges: vec![DeviceRange {
                addr: 0,
                bytes: 4096,
            }],
            producer_ready_token: 0,
            device_id: 0,
        }],
        &mut vault,
    )
    .unwrap();

    // Poll tx 1: its leg seals and tx 1 retires its own transport pin (count 2 -> 1),
    // BUT tx 99's transport pin is STILL live (consumer_pins == 0, transport_pins == 1)!
    // MUST NOT commit/release frame (42, 1) while tx 99 holds a transport pin!
    tx.poll(&mut vault, &mut fences).unwrap();
    assert_eq!(tx.legs[0].outcome, LegOutcome::Sealed);
    assert_eq!(fences.consumer_pin_count(42, 1), 0);
    assert_eq!(fences.transport_pin_count(42, 1), 1);
    assert!(!fences.is_recyclable(42, 1));
    assert_eq!(
        tx.state,
        MigrationTxState::WaitingConsumerFences,
        "store commit must gate on is_recyclable (all transport + GPU pins == 0), never GPU pins alone"
    );

    // Retire tx 99's transport pin -> now `is_recyclable(42, 1) == true` -> tx 1 commits!
    let _ = fences.retire_transport(99, true, &[]);
    assert!(fences.is_recyclable(42, 1));
    tx.poll(&mut vault, &mut fences).unwrap();
    assert_eq!(tx.state, MigrationTxState::Committed);
}


#[test]
fn vault_seal_and_fetch_validate_slot_bounds_reservation_generation_and_exact_banks() -> anyhow::Result<()> {
    // 1. HostDdr5Vault validation (out-of-range slot, unreserved slot, stale generation after reuse,
    //    missing bank, duplicate bank, overlapping dst ranges).
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(2, 2, plain_page(64, 64), 1)?];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
    let valid_banks = vec![
        DeviceRange { addr: 0, bytes: 4096 },
        DeviceRange { addr: 4096, bytes: 4096 },
    ];

    // Out-of-range slot (slot 9 >= capacity 2) MUST reject BEFORE enqueueing (never panic in drive!).
    assert!(matches!(
        vault.submit_seal(&VaultStoreReq {
            vault_id: 0,
            slot: 9,
            generation: 1,
            bank_ranges: valid_banks.clone(),
            producer_ready_token: 0,
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    // Unreserved slot (slot 0, in_use == false) MUST reject BEFORE enqueueing!
    assert!(matches!(
        vault.submit_seal(&VaultStoreReq {
            vault_id: 0,
            slot: 0,
            generation: 1,
            bank_ranges: valid_banks.clone(),
            producer_ready_token: 0,
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));

    // Reserve slot 0 (gen 1), release it, re-reserve (gen 2) -> stale gen 1 MUST reject!
    let (slot0, gen1) = vault.reserve_slot(0)?;
    assert_eq!((slot0, gen1), (0, 1));
    vault.release_slot(0, slot0, gen1)?;
    let (slot1, _) = vault.reserve_slot(0)?;
    assert_eq!(slot1, 1);
    let (slot0_reused, gen2) = vault.reserve_slot(0)?;
    assert_eq!((slot0_reused, gen2), (0, 2));
    assert!(matches!(
        vault.submit_seal(&VaultStoreReq {
            vault_id: 0,
            slot: slot0_reused,
            generation: gen1, // stale!
            bank_ranges: valid_banks.clone(),
            producer_ready_token: 0,
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));

    // Valid seal at live gen 2 succeeds.
    let seal_t = vault.submit_seal(&VaultStoreReq {
        vault_id: 0,
        slot: slot0_reused,
        generation: gen2,
        bank_ranges: valid_banks,
        producer_ready_token: 0,
        device_id: 0,
    })?;
    vault.drive()?;
    assert_eq!(vault.poll_ticket(seal_t), VaultStatus::Sealed);

    // Fetch missing bank 1 (only 1 of 2 banks) MUST reject BEFORE enqueueing!
    assert!(matches!(
        vault.submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot: slot0_reused,
            generation: gen2,
            dst_ranges: vec![(0, DeviceRange { addr: 8192, bytes: 4096 })],
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    // Fetch duplicate bank 0 (2 entries, both bank 0 -> bank 1 missing!) MUST reject BEFORE enqueueing!
    assert!(matches!(
        vault.submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot: slot0_reused,
            generation: gen2,
            dst_ranges: vec![
                (0, DeviceRange { addr: 8192, bytes: 4096 }),
                (0, DeviceRange { addr: 12288, bytes: 4096 }),
            ],
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    // Fetch overlapping dst ranges across bank 0 and bank 1 MUST reject BEFORE enqueueing!
    assert!(matches!(
        vault.submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot: slot0_reused,
            generation: gen2,
            dst_ranges: vec![
                (0, DeviceRange { addr: 8192, bytes: 4096 }),
                (1, DeviceRange { addr: 10240, bytes: 4096 }),
            ],
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    // Valid fetch covering BOTH banks 0 and 1 exactly once with disjoint destinations succeeds!
    let fetch_t = vault.submit_fetch(&VaultFetchReq {
        vault_id: 0,
        slot: slot0_reused,
        generation: gen2,
        dst_ranges: vec![
            (1, DeviceRange { addr: 12288, bytes: 4096 }),
            (0, DeviceRange { addr: 8192, bytes: 4096 }),
        ],
        device_id: 0,
    })?;
    vault.drive()?;
    assert_eq!(vault.poll_ticket(fetch_t), VaultStatus::CompleteGpuVisible);

    // 2. Identical validation enforced on real `#1519` SparkRdmaVault!
    const SRC_BASE: u64 = 0x5100_0000;
    const DST_BASE: u64 = 0x6100_0000;
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let mut producer = ProducerReady::new(device)?;
    producer.record(&stream)?;
    let producers = [producer];

    let (mut engine, _shared, _failures) = make_mock_cluster_with_retained(
        1,
        8 << 20,
        &[(SRC_BASE, 64 << 10, 0, true), (DST_BASE, 64 << 10, 0, false)],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    engine.set_owner_landing_verified_for_test(true);
    engine.rank_engine_mut(0).backend_mut().set_rdma_port("test-vault-val-nic", 1);
    let spark_layouts = [KvVaultLayout::new(2, 2, plain_page(64, 64), 1)?];
    let mut registry = SparkVaultRegistry::reserve_on_engine(
        &mut engine,
        &spark_layouts,
        VaultLimits { tickets: 4, ops_per_ticket: 32, timeout: Duration::from_secs(2) },
    )?;
    let mut spark = SparkRdmaVault::new(&mut engine, &mut registry, &producers);

    // Unreserved / out-of-range seal rejected on Spark!
    assert!(matches!(
        spark.submit_seal(&VaultStoreReq {
            vault_id: 0,
            slot: 5,
            generation: 1,
            bank_ranges: vec![
                DeviceRange { addr: SRC_BASE, bytes: 4096 },
                DeviceRange { addr: SRC_BASE + 4096, bytes: 4096 },
            ],
            producer_ready_token: 0,
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    let (sp_slot, sp_gen) = spark.reserve_slot(0)?;
    let sp_seal = spark.submit_seal(&VaultStoreReq {
        vault_id: 0,
        slot: sp_slot,
        generation: sp_gen,
        bank_ranges: vec![
            DeviceRange { addr: SRC_BASE, bytes: 4096 },
            DeviceRange { addr: SRC_BASE + 4096, bytes: 4096 },
        ],
        producer_ready_token: 0,
        device_id: 0,
    })?;
    for _ in 0..32 {
        spark.drive()?;
        if spark.poll_ticket(sp_seal) == VaultStatus::Sealed {
            break;
        }
    }
    // Missing bank & duplicate bank rejected on Spark BEFORE posting!
    assert!(matches!(
        spark.submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot: sp_slot,
            generation: sp_gen,
            dst_ranges: vec![(0, DeviceRange { addr: DST_BASE, bytes: 4096 })],
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    assert!(matches!(
        spark.submit_fetch(&VaultFetchReq {
            vault_id: 0,
            slot: sp_slot,
            generation: sp_gen,
            dst_ranges: vec![
                (0, DeviceRange { addr: DST_BASE, bytes: 4096 }),
                (0, DeviceRange { addr: DST_BASE + 4096, bytes: 4096 }),
            ],
            device_id: 0,
        }),
        Err(KvPagingError::Rejected(_))
    ));
    // A partially validated request must not poison the next plan. Reuse the
    // same scratch for a second fetch while the first ticket is still queued.
    let fetch = |addr| VaultFetchReq {
        vault_id: 0,
        slot: sp_slot,
        generation: sp_gen,
        dst_ranges: vec![
            (1, DeviceRange { addr: addr + 4096, bytes: 4096 }),
            (0, DeviceRange { addr, bytes: 4096 }),
        ],
        device_id: 0,
    };
    let first = spark.submit_fetch(&fetch(DST_BASE))?;
    let second = spark.submit_fetch(&fetch(DST_BASE + 8192))?;
    for ticket in [first, second] {
        let mut status = VaultStatus::Pending;
        for _ in 0..32 {
            spark.drive()?;
            status = spark.poll_ticket(ticket);
            if status != VaultStatus::Pending {
                break;
            }
        }
        assert_eq!(status, VaultStatus::CompleteGpuVisible);
    }
    Ok(())
}


#[test]
fn migration_tx_rejects_incomplete_64_row_leg_for_256_row_unit_on_host_and_spark() -> anyhow::Result<()> {
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(64, 64), 1)?, // latent (4x64 per 256-tok unit)
        KvVaultLayout::new(4, 1, plain_page(64, 16), 1)?, // pool_keys (1x256 per 256-tok unit)
    ];

    // 1. HostDdr5Vault: reject single 64-row leg for a 256-row native unit AND reject missing vault 1!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
        vault.set_vault_geometry(1, VaultComponentGeometry::subsampled(256, None))?;
        let mut fences = FrameFenceTracker::new();

        // Single 64-row leg claiming to represent a 256-row unit MUST fail closed!
        let incomplete_leg = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        let err = MigrationTx::reserve_store(
            1, 256, 256, vec![(0, 1)], &incomplete_leg, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap_err();
        assert_eq!(
            err,
            KvPagingError::IncompleteNativeUnit {
                sealed_rows: 64,
                native_unit_rows: 256
            }
        );
        assert_eq!(vault.vault_free_slots(0)?, 8, "zero slots reserved on rejection");
        assert_eq!(vault.vault_free_slots(1)?, 4);

        // 4x64-row latent legs ONLY (omitting required pool-key vault 1!) MUST fail closed!
        let missing_vault1 = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        ];
        let err_missing = MigrationTx::reserve_store(
            2, 256, 256, vec![(0, 1)], &missing_vault1, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap_err();
        assert!(matches!(err_missing, KvPagingError::Rejected(_)));
        assert_eq!(vault.vault_free_slots(0)?, 8);

        // Same check on `prepare_restore`!
        let bad_restore = [
            tx::RestoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, slot: 0, generation: 1, subpage_rows: 64 },
            tx::RestoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, slot: 0, generation: 1, subpage_rows: 256 },
        ];
        assert_eq!(
            MigrationTx::prepare_restore(
                3, 256, vec![(1, 1)], &bad_restore, Vec::new(), &vault, &mut fences,
            )
            .unwrap_err(),
            KvPagingError::IncompleteNativeUnit {
                sealed_rows: 64,
                native_unit_rows: 256
            }
        );
    }

    // 2. Real `#1519` SparkRdmaVault: exact same fail-closed rejection!
    {
        const SRC_BASE: u64 = 0x5200_0000;
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = DeviceStream::new(device)?;
        let mut producer = ProducerReady::new(device)?;
        producer.record(&stream)?;
        let producers = [producer];
        let (mut engine, _shared, _failures) = make_mock_cluster_with_retained(
            1,
            8 << 20,
            &[(SRC_BASE, 64 << 10, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine.set_owner_landing_verified_for_test(true);
        engine.rank_engine_mut(0).backend_mut().set_rdma_port("test-256-cov-nic", 1);
        let mut registry = SparkVaultRegistry::reserve_on_engine(
            &mut engine,
            &layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 32, timeout: Duration::from_secs(2) },
        )?;
        registry.set_vault_geometry(1, VaultComponentGeometry::subsampled(256, None))?;
        let mut spark = SparkRdmaVault::new(&mut engine, &mut registry, &producers);
        let mut fences = FrameFenceTracker::new();

        let incomplete_leg = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        assert_eq!(
            MigrationTx::reserve_store(
                1, 256, 256, vec![(0, 1)], &incomplete_leg, Vec::new(), &mut spark, &mut fences,
            )
            .unwrap_err(),
            KvPagingError::IncompleteNativeUnit {
                sealed_rows: 64,
                native_unit_rows: 256
            }
        );
        assert_eq!(spark.vault_free_slots(0)?, 8);
        assert_eq!(spark.vault_free_slots(1)?, 4);
    }

    Ok(())
}


#[test]
fn host_ddr5_vault_fails_closed_without_device_mem_or_backing_storage() {
    let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
    assert!(matches!(
        HostDdr5Vault::new(&layouts, true, None),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(matches!(
        HostDdr5Vault::new(&layouts, false, None),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(matches!(
        HostDdr5Vault::with_tier(BackingTier::SparkRdma, &layouts, true, None),
        Err(KvPagingError::InvalidConfig(_))
    ));
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 8192]));
    assert!(matches!(
        HostDdr5Vault::new(&layouts, false, Some(dev_mem)),
        Err(KvPagingError::InvalidConfig(_))
    ));
}


/// Codex #49520 Blocker #1: replacing four 64-row GLM-5.3-Flash latent legs with ONE leg
/// claiming `subpage_rows: 256` (keeping the pool-key leg) MUST FAIL validation BEFORE reserving
/// any slot or posting any transfer on BOTH HostDdr5Vault AND real `#1519` SparkRdmaVault!
#[test]
fn migration_tx_rejects_inflated_256_row_latent_leg_and_owner_mismatch_on_host_and_spark() -> anyhow::Result<()> {
    let flash_spec = FamilyKvTierSpec::glm53_flash_fp8(false, 0);
    let layouts = [
        KvVaultLayout::new(8, 11, flash_spec.components[0].page, 1)?, // latent (4x64 per 256-tok unit)
        KvVaultLayout::new(4, 11, flash_spec.components[1].page, 1)?, // pool_keys (1x256 per 256-tok unit)
    ];

    // 1. HostDdr5Vault (configured directly from independent `FamilyKvTierSpec::glm53_flash_fp8`).
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
        vault.apply_family_spec(&flash_spec)?;
        let mut fences = FrameFenceTracker::new();

        // Adversarial attack: replace 4×64 latent legs with ONE leg claiming `subpage_rows: 256`!
        let inflated_store = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 256 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        let err = MigrationTx::reserve_store(
            1, 256, 256, vec![(0, 1)], &inflated_store, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap_err();
        assert!(
            matches!(err, KvPagingError::Rejected(_)),
            "inflated 256-row latent leg MUST fail closed on Host, got {err:?}"
        );
        assert_eq!(vault.vault_free_slots(0)?, 8, "zero latent slots reserved");
        assert_eq!(vault.vault_free_slots(1)?, 4, "zero pool-key slots reserved");
        assert_eq!(vault.total_writes_submitted, 0);

        // Same adversarial attack on `prepare_restore`!
        let inflated_restore = [
            tx::RestoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, slot: 0, generation: 1, subpage_rows: 256 },
            tx::RestoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, slot: 0, generation: 1, subpage_rows: 256 },
        ];
        assert!(matches!(
            MigrationTx::prepare_restore(
                2, 256, vec![(1, 1)], &inflated_restore, Vec::new(), &vault, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));

        // Unconfigured default full-density vault 1 ALSO rejects `subpage_rows: 256`!
        let mut unconfigured = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
        let valid_flash_store = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        assert!(matches!(
            MigrationTx::reserve_store(
                3, 256, 256, vec![(0, 1)], &valid_flash_store, Vec::new(), &mut unconfigured, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));

        // Configured vault accepts exact 4×64 latent + 1×256 pool_keys!
        let ok_tx = MigrationTx::reserve_store(
            4, 256, 256, vec![(0, 1)], &valid_flash_store, Vec::new(), &mut vault, &mut fences,
        )?;
        assert_eq!(ok_tx.legs.len(), 5);
        assert_eq!(vault.vault_free_slots(0)?, 4);
        assert_eq!(vault.vault_free_slots(1)?, 3);

        // Required owner-rank enforcement: TP2 vault requiring ranks [0, 1] rejects missing rank 1
        // and rejects unlisted rank 2 BEFORE reserving any slot!
        let single_layout = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?];
        let mut owner_vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &single_layout)?;
        owner_vault.set_vault_geometry(0, VaultComponentGeometry::subsampled(64, Some(vec![0, 1])))?;
        let missing_rank1 = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
        assert!(matches!(
            MigrationTx::reserve_store(
                5, 64, 64, vec![(2, 1)], &missing_rank1, Vec::new(), &mut owner_vault, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        let bogus_rank2 = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 2, format_tag: 1, subpage_rows: 64 },
        ];
        assert!(matches!(
            MigrationTx::reserve_store(
                6, 64, 64, vec![(2, 1)], &bogus_rank2, Vec::new(), &mut owner_vault, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(owner_vault.vault_free_slots(0)?, 4);
    }

    // 2. Real `#1519` SparkRdmaVault: exact same fail-closed rejection BEFORE posting!
    {
        const SRC_BASE: u64 = 0x5600_0000;
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = DeviceStream::new(device)?;
        let mut producer = ProducerReady::new(device)?;
        producer.record(&stream)?;
        let producers = [producer];

        let (mut engine, _shared, _failures) = make_mock_cluster_with_retained(
            1,
            16 << 20,
            &[(SRC_BASE, 512 << 10, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine.set_owner_landing_verified_for_test(true);
        engine.rank_engine_mut(0).backend_mut().set_rdma_port("test-inflated-256-nic", 1);
        let mut registry = SparkVaultRegistry::reserve_on_engine(
            &mut engine,
            &layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 64, timeout: Duration::from_secs(2) },
        )?;
        registry.apply_family_spec(&flash_spec)?;
        let mut spark = SparkRdmaVault::new(&mut engine, &mut registry, &producers);
        let mut fences = FrameFenceTracker::new();

        let inflated_store = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 256 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        assert!(matches!(
            MigrationTx::reserve_store(
                10, 256, 256, vec![(0, 1)], &inflated_store, Vec::new(), &mut spark, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(spark.vault_free_slots(0)?, 8, "zero Spark latent slots reserved");
        assert_eq!(spark.vault_free_slots(1)?, 4, "zero Spark pool-key slots reserved");
        assert!(!spark.has_pending_work());

        let inflated_restore = [
            tx::RestoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, slot: 0, generation: 1, subpage_rows: 256 },
            tx::RestoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, slot: 0, generation: 1, subpage_rows: 256 },
        ];
        assert!(matches!(
            MigrationTx::prepare_restore(
                11, 256, vec![(1, 1)], &inflated_restore, Vec::new(), &spark, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));
    }

    Ok(())
}


/// OCR #5258 Important #2: during shutdown, a mock participant returning `progressed = true` and
/// `still_pending = true` on every drive call MUST be paced via `Condvar::wait_timeout` (zero
/// busy-spinning!) and return `TimedOutNonQuiescent` cleanly with bounded drive call count.
#[test]
fn progress_driver_shutdown_paces_continuously_progressing_participant_without_spinning() {
    struct AlwaysProgressing {
        wake: WakeSignal,
        post_shutdown_drives: Arc<AtomicU64>,
        notify_on_drive: bool,
        started: Option<std::sync::mpsc::SyncSender<()>>,
    }
    impl ProgressParticipant for AlwaysProgressing {
        fn name(&self) -> &str {
            "always_progressing"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            if let Some(tx) = self.started.take() {
                let _ = tx.send(());
            }
            if self.wake.is_shutdown() {
                self.post_shutdown_drives.fetch_add(1, Ordering::Relaxed);
            } else {
                // Yield pre-shutdown so high CPU contention never starves the main thread
                // before `shutdown_and_join()` installs the shutdown deadline; once shutdown is
                // active, run at full speed so any missing wait immediately trips the bound.
                std::thread::yield_now();
            }
            if self.notify_on_drive {
                self.wake.notify();
            }
            Ok(true)
        }
        fn has_work_or_credits(&self) -> bool {
            true
        }
    }

    // 1. Background `ProgressDriverHandle` shutdown with silent & self-notifying chatty participants.
    for self_notify in [false, true] {
        let wake = WakeSignal::new();
        let post_shutdown_drives = Arc::new(AtomicU64::new(0));
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let shutdown_timeout = Duration::from_millis(80);
        let participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(AlwaysProgressing {
            wake: wake.clone(),
            post_shutdown_drives: Arc::clone(&post_shutdown_drives),
            notify_on_drive: self_notify,
            started: Some(started_tx),
        })];
        let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake,
            participants,
            HostWait::Spin,
            Duration::from_millis(5),
            shutdown_timeout,
        )
        .unwrap();
        // Wait until the worker thread is actually scheduled before starting the shutdown
        // deadline so OS thread-spawn latency under heavy CPU load cannot consume the entire
        // timeout window before the first condvar wait, while pre-shutdown scheduling jitter
        // before `shutdown_and_join()` cannot inflate `post_shutdown_drives`.
        started_rx.recv().unwrap();
        let err = handle.shutdown_and_join().unwrap_err();
        let post_drives = post_shutdown_drives.load(Ordering::Relaxed);
        match err {
            DriverShutdownError::TimedOutNonQuiescent {
                pending_participants,
                stats,
                ..
            } => {
                assert_eq!(pending_participants, vec!["always_progressing".to_string()]);
                assert!(
                    stats.condvar_waits >= 1,
                    "self_notify={self_notify}: shutdown must pace via Condvar::wait_timeout (got {stats:?})"
                );
                assert!(
                    post_drives >= stats.condvar_waits && post_drives <= stats.condvar_waits + 1,
                    "self_notify={self_notify}: every post-shutdown round before timeout must wait on condvar (post_drives={post_drives}, stats={stats:?})"
                );
                assert!(
                    post_drives < 100,
                    "self_notify={self_notify}: shutdown must NOT busy-spin (got {post_drives} post-shutdown drive calls, stats={stats:?})"
                );
            }
            other => panic!("expected TimedOutNonQuiescent, got {other:?}"),
        }
    }

    // 2. Foreground `ProgressDriver::run_until_quiescent` under shutdown also paces without spinning.
    for self_notify in [false, true] {
        let wake = WakeSignal::new();
        wake.shutdown_with_timeout(Duration::from_millis(35));
        let post_shutdown_drives = Arc::new(AtomicU64::new(0));
        let driver = ProgressDriver::new(wake.clone(), Duration::from_millis(5));
        let mut participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(AlwaysProgressing {
            wake,
            post_shutdown_drives: Arc::clone(&post_shutdown_drives),
            notify_on_drive: self_notify,
            started: None,
        })];
        let err = driver
            .run_until_quiescent(&mut participants, HostWait::Spin, Duration::from_secs(2))
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Transport { quiescent: false, .. }));
        let post_drives = post_shutdown_drives.load(Ordering::Relaxed);
        assert!(
            post_drives < 100,
            "self_notify={self_notify}: run_until_quiescent during shutdown must not busy-spin (got {post_drives} drives)"
        );
    }
}


/// Codex #49522 Blocker #4: `MigrationTx::submit_restore` MUST enforce transaction-wide
/// per-device disjoint destination spans across ALL legs and ALL banks BEFORE posting any fetch!
#[test]
fn migration_tx_submit_restore_rejects_cross_leg_destination_overlap_before_posting() -> anyhow::Result<()> {
    // 1. HostDdr5Vault: 4-leg 256-tok restore (as in `restore_uses_explicit_pages_per_unit_stride`).
    {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
        let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1)?];
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
        let mut fences = FrameFenceTracker::new();

        let leg_specs = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        ];
        for k in 0..4usize {
            dev_mem.lock().unwrap()[k * 4096..(k + 1) * 4096].fill(0x50 + k as u8);
        }
        let mut stx = MigrationTx::reserve_store(
            1, 256, 256, vec![(0, 1), (1, 1), (2, 1), (3, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
        )?;
        let store_reqs: Vec<VaultStoreReq> = stx
            .legs
            .iter()
            .enumerate()
            .map(|(k, l)| VaultStoreReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                bank_ranges: vec![DeviceRange { addr: (k * 4096) as u64, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            })
            .collect();
        stx.submit_store(&store_reqs, &mut vault)?;
        stx.poll(&mut vault, &mut fences)?;
        assert!(stx.is_committed());

        let restore_specs: Vec<tx::RestoreLegSpec> = stx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            2, 256, vec![(4, 1), (5, 1), (6, 1), (7, 1)], &restore_specs, Vec::new(), &vault, &mut fences,
        )?;

        // Case A: ALL 4 fetch legs pointed to the SAME destination address (0x8000)!
        let all_same_dst: Vec<VaultFetchReq> = rtx
            .legs
            .iter()
            .map(|l| VaultFetchReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                dst_ranges: vec![(0, DeviceRange { addr: 0x8000, bytes: 4096 })],
                device_id: 0,
            })
            .collect();
        assert!(matches!(
            rtx.submit_restore(&all_same_dst, &mut vault),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(vault.total_reads_submitted, 0, "MUST reject BEFORE posting any fetch");
        assert!(!vault.has_pending_work());
        assert_eq!(rtx.state, MigrationTxState::Reserved);

        // Case B: Two legs partially overlapping ([0x8000..0x9000) vs [0x8800..0x9800))!
        let partial_overlap: Vec<VaultFetchReq> = rtx
            .legs
            .iter()
            .enumerate()
            .map(|(k, l)| VaultFetchReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: if k == 1 { 0x8800 } else { 0x8000 + (k as u64) * 4096 },
                        bytes: 4096,
                    },
                )],
                device_id: 0,
            })
            .collect();
        assert!(matches!(
            rtx.submit_restore(&partial_overlap, &mut vault),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(vault.total_reads_submitted, 0);

        // Case C: Attempt to spoof disjointness by changing `device_id` on same `owner_rank`!
        let spoofed_dev: Vec<VaultFetchReq> = rtx
            .legs
            .iter()
            .enumerate()
            .map(|(k, l)| VaultFetchReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                dst_ranges: vec![(0, DeviceRange { addr: 0x8000, bytes: 4096 })],
                device_id: k as i32,
            })
            .collect();
        assert!(matches!(
            rtx.submit_restore(&spoofed_dev, &mut vault),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(vault.total_reads_submitted, 0);

        // Case D: Valid disjoint spans across all 4 legs succeed byte-exact!
        let valid_reqs: Vec<VaultFetchReq> = rtx
            .legs
            .iter()
            .enumerate()
            .map(|(k, l)| VaultFetchReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                dst_ranges: vec![(0, DeviceRange { addr: (4 + k) as u64 * 4096, bytes: 4096 })],
                device_id: 0,
            })
            .collect();
        rtx.submit_restore(&valid_reqs, &mut vault)?;
        rtx.poll(&mut vault, &mut fences)?;
        assert!(rtx.is_committed());
        let mem = dev_mem.lock().unwrap();
        for k in 0..4usize {
            assert!(mem[(4 + k) * 4096..(5 + k) * 4096].iter().all(|&b| b == 0x50 + k as u8));
        }
    }

    // 2a. Byte-backed SHARED `device_mem` `HostDdr5Vault`: sealing different payloads from
    //     separate offsets, then fetching into the SAME offset for ranks 0 and 1 with device IDs
    //     0 and 1 MUST FAIL CLOSED BEFORE POSTING (zero overwrite!), because both devices share
    //     one underlying destination address space (`0`).
    {
        let shared_mem = Arc::new(Mutex::new(vec![0u8; 32 << 10]));
        {
            let mut mem = shared_mem.lock().unwrap();
            mem[0..4096].fill(0xA1);
            mem[4096..8192].fill(0xB2);
            mem[8192..12288].fill(0xEE); // poison destination to prove zero overwrite
        }
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
        ];
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&shared_mem)))?;
        assert_eq!(vault.destination_address_space(0), 0);
        assert_eq!(vault.destination_address_space(1), 0);

        let mut fences = FrameFenceTracker::new();
        let store_specs = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 1, format_tag: 1, subpage_rows: 64 },
        ];
        let mut stx = MigrationTx::reserve_store(
            10, 64, 64, vec![(0, 1), (1, 1)], &store_specs, Vec::new(), &mut vault, &mut fences,
        )?;
        stx.submit_store(
            &[
                VaultStoreReq {
                    vault_id: 0, slot: stx.legs[0].slot, generation: stx.legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 0,
                },
                VaultStoreReq {
                    vault_id: 1, slot: stx.legs[1].slot, generation: stx.legs[1].generation,
                    bank_ranges: vec![DeviceRange { addr: 4096, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 1,
                },
            ],
            &mut vault,
        )?;
        stx.poll(&mut vault, &mut fences)?;
        assert!(stx.is_committed());

        let rspecs: Vec<tx::RestoreLegSpec> = stx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            11, 64, vec![(2, 1), (3, 1)], &rspecs, Vec::new(), &vault, &mut fences,
        )?;
        // Equal offset (8192) across distinct device_id 0 & 1 on a SHARED backing buffer MUST
        // FAIL CLOSED before posting any read!
        assert!(matches!(
            rtx.submit_restore(
                &[
                    VaultFetchReq {
                        vault_id: 0, slot: rtx.legs[0].slot, generation: rtx.legs[0].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: 8192, bytes: 4096 })],
                        device_id: 0,
                    },
                    VaultFetchReq {
                        vault_id: 1, slot: rtx.legs[1].slot, generation: rtx.legs[1].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: 8192, bytes: 4096 })],
                        device_id: 1,
                    },
                ],
                &mut vault,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(vault.total_reads_submitted, 0, "MUST reject before posting on shared device_mem");
        assert!(!vault.has_pending_work());
        assert_eq!(rtx.state, MigrationTxState::Reserved);
        assert!(
            shared_mem.lock().unwrap()[8192..12288].iter().all(|&b| b == 0xEE),
            "destination bytes must remain completely untouched (zero overwrite)"
        );

        // Disjoint offsets (8192 and 12288) on the same shared buffer succeed byte-exact!
        rtx.submit_restore(
            &[
                VaultFetchReq {
                    vault_id: 0, slot: rtx.legs[0].slot, generation: rtx.legs[0].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: 8192, bytes: 4096 })],
                    device_id: 0,
                },
                VaultFetchReq {
                    vault_id: 1, slot: rtx.legs[1].slot, generation: rtx.legs[1].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: 12288, bytes: 4096 })],
                    device_id: 1,
                },
            ],
            &mut vault,
        )?;
        rtx.poll(&mut vault, &mut fences)?;
        assert!(rtx.is_committed());
        let mem = shared_mem.lock().unwrap();
        assert!(mem[8192..12288].iter().all(|&b| b == 0xA1));
        assert!(mem[12288..16384].iter().all(|&b| b == 0xB2));
    }

    // 2b. Byte-backed INDEPENDENT per-device buffers (`HostDdr5Vault::with_per_device_mem`):
    //     equal offset `0` on device 0 and device 1 MUST succeed AND each device buffer must
    //     receive its own exact sealed payload! Aliased `Arc`s still collide and fail closed.
    {
        let dev0_mem = Arc::new(Mutex::new(vec![0xC3u8; 8192]));
        let dev1_mem = Arc::new(Mutex::new(vec![0xD4u8; 8192]));
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
        ];
        let mut per_dev = BTreeMap::new();
        per_dev.insert(0u32, Arc::clone(&dev0_mem));
        per_dev.insert(1u32, Arc::clone(&dev1_mem));
        let mut vault = HostDdr5Vault::with_per_device_mem(&layouts, per_dev)?;
        assert_ne!(
            vault.destination_address_space(0),
            vault.destination_address_space(1),
            "independently backed devices must expose distinct destination address spaces"
        );
        assert_ne!(vault.destination_address_space(0), 0);
        assert_ne!(vault.destination_address_space(1), 0);

        let mut fences = FrameFenceTracker::new();
        let store_specs = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 1, format_tag: 1, subpage_rows: 64 },
        ];
        let mut stx = MigrationTx::reserve_store(
            20, 64, 64, vec![(0, 1), (1, 1)], &store_specs, Vec::new(), &mut vault, &mut fences,
        )?;
        stx.submit_store(
            &[
                VaultStoreReq {
                    vault_id: 0, slot: stx.legs[0].slot, generation: stx.legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 0,
                },
                VaultStoreReq {
                    vault_id: 1, slot: stx.legs[1].slot, generation: stx.legs[1].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 1,
                },
            ],
            &mut vault,
        )?;
        stx.poll(&mut vault, &mut fences)?;
        assert!(stx.is_committed());

        // Poison both independent device buffers before restore so only real per-device fetches
        // can repopulate them!
        dev0_mem.lock().unwrap()[0..4096].fill(0x00);
        dev1_mem.lock().unwrap()[0..4096].fill(0x00);

        let rspecs: Vec<tx::RestoreLegSpec> = stx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            21, 64, vec![(2, 1), (3, 1)], &rspecs, Vec::new(), &vault, &mut fences,
        )?;
        rtx.submit_restore(
            &[
                VaultFetchReq {
                    vault_id: 0, slot: rtx.legs[0].slot, generation: rtx.legs[0].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
                    device_id: 0,
                },
                VaultFetchReq {
                    vault_id: 1, slot: rtx.legs[1].slot, generation: rtx.legs[1].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
                    device_id: 1,
                },
            ],
            &mut vault,
        )?;
        rtx.poll(&mut vault, &mut fences)?;
        assert!(rtx.is_committed());
        assert!(
            dev0_mem.lock().unwrap()[0..4096].iter().all(|&b| b == 0xC3),
            "device 0 buffer must receive exact rank 0 payload"
        );
        assert!(
            dev1_mem.lock().unwrap()[0..4096].iter().all(|&b| b == 0xD4),
            "device 1 buffer must receive exact rank 1 payload"
        );

        // Aliased `Arc` passed under two device IDs MUST still report the same address space and
        // reject equal destination offsets fail-closed before posting!
        let aliased = Arc::new(Mutex::new(vec![0x55u8; 8192]));
        let mut aliased_map = BTreeMap::new();
        aliased_map.insert(0u32, Arc::clone(&aliased));
        aliased_map.insert(1u32, Arc::clone(&aliased));
        let mut aliased_vault = HostDdr5Vault::with_per_device_mem(&layouts, aliased_map)?;
        assert_eq!(
            aliased_vault.destination_address_space(0),
            aliased_vault.destination_address_space(1),
            "aliased Arc backing must collide as one shared address space"
        );
        let mut astx = MigrationTx::reserve_store(
            22, 64, 64, vec![(4, 1), (5, 1)], &store_specs, Vec::new(), &mut aliased_vault, &mut fences,
        )?;
        astx.submit_store(
            &[
                VaultStoreReq {
                    vault_id: 0, slot: astx.legs[0].slot, generation: astx.legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 0,
                },
                VaultStoreReq {
                    vault_id: 1, slot: astx.legs[1].slot, generation: astx.legs[1].generation,
                    bank_ranges: vec![DeviceRange { addr: 4096, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 1,
                },
            ],
            &mut aliased_vault,
        )?;
        astx.poll(&mut aliased_vault, &mut fences)?;
        assert!(astx.is_committed());
        let arspecs: Vec<tx::RestoreLegSpec> = astx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut artx = MigrationTx::prepare_restore(
            23, 64, vec![(6, 1), (7, 1)], &arspecs, Vec::new(), &aliased_vault, &mut fences,
        )?;
        assert!(matches!(
            artx.submit_restore(
                &[
                    VaultFetchReq {
                        vault_id: 0, slot: artx.legs[0].slot, generation: artx.legs[0].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
                        device_id: 0,
                    },
                    VaultFetchReq {
                        vault_id: 1, slot: artx.legs[1].slot, generation: artx.legs[1].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
                        device_id: 1,
                    },
                ],
                &mut aliased_vault,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(aliased_vault.total_reads_submitted, 0);
    }

    // 2c. Real `#1519` SparkRdmaVault (unified 64-bit CUDA UVA `Regions`): colliding UVA dst
    //     across device IDs 0 and 1 MUST fail closed before posting, while disjoint UVA ranges
    //     on GPUs 0 and 1 succeed byte-exact!
    {
        const DEV0_BASE: u64 = 0x5700_0000;
        const DEV1_BASE: u64 = 0x6700_0000;
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let dev0 = Device { library: &library, id: 0 };
        let dev1 = Device { library: &library, id: 1 };
        let s0 = DeviceStream::new(dev0)?;
        let s1 = DeviceStream::new(dev1)?;
        let mut p0 = ProducerReady::new(dev0)?;
        let mut p1 = ProducerReady::new(dev1)?;
        p0.record(&s0)?;
        p1.record(&s1)?;
        let producers = [p0, p1];

        let (mut engine, shared, _failures) = make_mock_cluster_with_retained(
            1,
            8 << 20,
            &[
                (DEV0_BASE, 64 << 10, 0, true),
                (DEV1_BASE, 64 << 10, 1, true),
            ],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine.set_owner_landing_verified_for_test(true);
        engine.rank_engine_mut(0).backend_mut().set_rdma_port("test-uva-nic", 1);
        shared.write(0, 0, &vec![0x71u8; 4096]);
        shared.write(2, 0, &vec![0x82u8; 4096]);
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?,
        ];
        let mut registry = SparkVaultRegistry::reserve_on_engine(
            &mut engine,
            &layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 32, timeout: Duration::from_secs(2) },
        )?;
        let mut spark = SparkRdmaVault::new(&mut engine, &mut registry, &producers);
        assert_eq!(spark.destination_address_space(0), 0);
        assert_eq!(spark.destination_address_space(1), 0);

        let mut fences = FrameFenceTracker::new();
        let store_specs = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 1, format_tag: 1, subpage_rows: 64 },
        ];
        let mut stx = MigrationTx::reserve_store(
            30, 64, 64, vec![(0, 1), (1, 1)], &store_specs, Vec::new(), &mut spark, &mut fences,
        )?;
        stx.submit_store(
            &[
                VaultStoreReq {
                    vault_id: 0, slot: stx.legs[0].slot, generation: stx.legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: DEV0_BASE, bytes: 4096 }],
                    producer_ready_token: 0, device_id: 0,
                },
                VaultStoreReq {
                    vault_id: 1, slot: stx.legs[1].slot, generation: stx.legs[1].generation,
                    bank_ranges: vec![DeviceRange { addr: DEV1_BASE, bytes: 4096 }],
                    producer_ready_token: 1, device_id: 1,
                },
            ],
            &mut spark,
        )?;
        for _ in 0..32 {
            stx.poll(&mut spark, &mut fences)?;
            if stx.is_final() {
                break;
            }
        }
        assert!(stx.is_committed());

        let rspecs: Vec<tx::RestoreLegSpec> = stx
            .legs
            .iter()
            .map(|l| tx::RestoreLegSpec {
                vault_id: l.vault_id,
                owner_rank: l.owner_rank,
                format_tag: l.format_tag,
                slot: l.slot,
                generation: l.generation,
                subpage_rows: l.subpage_rows,
            })
            .collect();
        let mut rtx = MigrationTx::prepare_restore(
            31, 64, vec![(2, 1), (3, 1)], &rspecs, Vec::new(), &spark, &mut fences,
        )?;
        // Same UVA address under device_id 0 and 1 MUST fail closed before posting!
        assert!(matches!(
            rtx.submit_restore(
                &[
                    VaultFetchReq {
                        vault_id: 0, slot: rtx.legs[0].slot, generation: rtx.legs[0].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: DEV0_BASE + 4096, bytes: 4096 })],
                        device_id: 0,
                    },
                    VaultFetchReq {
                        vault_id: 1, slot: rtx.legs[1].slot, generation: rtx.legs[1].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: DEV0_BASE + 4096, bytes: 4096 })],
                        device_id: 1,
                    },
                ],
                &mut spark,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert!(!spark.has_pending_work());

        // Disjoint UVA ranges across GPU 0 and GPU 1 succeed byte-exact!
        rtx.submit_restore(
            &[
                VaultFetchReq {
                    vault_id: 0, slot: rtx.legs[0].slot, generation: rtx.legs[0].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: DEV0_BASE + 4096, bytes: 4096 })],
                    device_id: 0,
                },
                VaultFetchReq {
                    vault_id: 1, slot: rtx.legs[1].slot, generation: rtx.legs[1].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: DEV1_BASE + 4096, bytes: 4096 })],
                    device_id: 1,
                },
            ],
            &mut spark,
        )?;
        for _ in 0..32 {
            rtx.poll(&mut spark, &mut fences)?;
            if rtx.is_final() {
                break;
            }
        }
        assert!(rtx.is_committed());
        let got0 = shared.read(0, 4096, 4096);
        let got1 = shared.read(2, 4096, 4096);
        assert!(got0.iter().all(|&b| b == 0x71));
        assert!(got1.iter().all(|&b| b == 0x82));
    }

    Ok(())
}


/// Codex #5260 Important #1: `apply_family_spec` MUST validate the complete component `KvBankPage`
/// (`page_bytes`, `records_per_page`, `record_bytes`, `format_version`, `bms`) AND `group_banks`
/// atomically BEFORE installing geometry, AND MUST preserve existing `required_owner_ranks` when
/// reapplied (on BOTH `HostDdr5Vault` AND `SparkVaultRegistry`).
#[test]
fn apply_family_spec_validates_complete_layout_and_preserves_required_owner_ranks() -> anyhow::Result<()> {
    let flash_spec = FamilyKvTierSpec::glm53_flash_fp8(false, 0);
    // Reversed GLM-5.3-Flash layouts: vault 0 is pool_keys (64×132) and vault 1 is latent (64×528).
    // Both have 64 records and 11 banks, so divisibility alone would wrongly accept them!
    let reversed_layouts = [
        KvVaultLayout::new(4, 11, flash_spec.components[1].page, 1)?,
        KvVaultLayout::new(8, 11, flash_spec.components[0].page, 1)?,
    ];
    // Wrong group_banks on vault 1 (1 instead of 11): must fail atomically without mutating vault 0!
    let wrong_banks_layouts = [
        KvVaultLayout::new(8, 11, flash_spec.components[0].page, 1)?,
        KvVaultLayout::new(4, 1, flash_spec.components[1].page, 1)?,
    ];
    let valid_layouts = [
        KvVaultLayout::new(8, 11, flash_spec.components[0].page, 1)?,
        KvVaultLayout::new(4, 11, flash_spec.components[1].page, 1)?,
    ];

    // 1. HostDdr5Vault: reversed layouts + wrong group_banks fail closed; reapplication preserves
    //    `required_owner_ranks`!
    {
        let mut reversed_vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &reversed_layouts)?;
        assert!(matches!(
            reversed_vault.apply_family_spec(&flash_spec),
            Err(KvPagingError::InvalidConfig(_))
        ));
        // Neither vault received pool_keys 256-row geometry!
        assert_eq!(reversed_vault.vault_geometry(0)?.rows_per_slot, 64);
        assert_eq!(reversed_vault.vault_geometry(1)?.rows_per_slot, 64);

        let mut bad_banks_vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &wrong_banks_layouts)?;
        bad_banks_vault.set_vault_geometry(0, VaultComponentGeometry::subsampled(64, Some(vec![0, 1])))?;
        assert!(matches!(
            bad_banks_vault.apply_family_spec(&flash_spec),
            Err(KvPagingError::InvalidConfig(_))
        ));
        assert_eq!(
            bad_banks_vault.vault_geometry(0)?.required_owner_ranks,
            Some(vec![0, 1]),
            "failed apply_family_spec must leave existing geometry and owner ranks untouched"
        );
        assert_eq!(bad_banks_vault.vault_geometry(1)?.rows_per_slot, 64);

        // Valid layouts: configure required_owner_ranks = [0, 1], then reapply `apply_family_spec`
        // -> owner constraints MUST survive intact!
        let mut vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &valid_layouts)?;
        vault.apply_family_spec_with_owner_ranks(
            &flash_spec,
            &[Some(vec![0, 1]), Some(vec![0, 1])],
        )?;
        assert_eq!(vault.vault_geometry(0)?.rows_per_slot, 64);
        assert_eq!(vault.vault_geometry(1)?.rows_per_slot, 256);
        assert_eq!(vault.vault_geometry(0)?.required_owner_ranks, Some(vec![0, 1]));
        assert_eq!(vault.vault_geometry(1)?.required_owner_ranks, Some(vec![0, 1]));

        // Reapplying `apply_family_spec` MUST preserve existing `required_owner_ranks`!
        vault.apply_family_spec(&flash_spec)?;
        assert_eq!(vault.vault_geometry(0)?.rows_per_slot, 64);
        assert_eq!(vault.vault_geometry(1)?.rows_per_slot, 256);
        assert_eq!(vault.vault_geometry(0)?.required_owner_ranks, Some(vec![0, 1]));
        assert_eq!(vault.vault_geometry(1)?.required_owner_ranks, Some(vec![0, 1]));

        // Verify `MigrationTx::reserve_store` still enforces preserved owner ranks [0, 1]!
        let mut fences = FrameFenceTracker::new();
        let rank0_only = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 256 },
        ];
        assert!(matches!(
            MigrationTx::reserve_store(
                1, 256, 256, vec![(0, 1)], &rank0_only, Vec::new(), &mut vault, &mut fences,
            ),
            Err(KvPagingError::Rejected(_))
        ));
        assert_eq!(vault.vault_free_slots(0)?, 8);
        assert_eq!(vault.vault_free_slots(1)?, 4);
    }

    // 2. Real `#1519` SparkVaultRegistry: identical complete layout validation & rank preservation!
    {
        const SRC_BASE: u64 = 0x5800_0000;
        let (mut engine, _shared, _failures) = make_mock_cluster_with_retained(
            1,
            16 << 20,
            &[(SRC_BASE, 512 << 10, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine.set_owner_landing_verified_for_test(true);
        engine.rank_engine_mut(0).backend_mut().set_rdma_port("test-spec-nic", 1);

        let mut rev_reg = SparkVaultRegistry::reserve_on_engine(
            &mut engine,
            &reversed_layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 64, timeout: Duration::from_secs(2) },
        )?;
        assert!(matches!(
            rev_reg.apply_family_spec(&flash_spec),
            Err(KvPagingError::InvalidConfig(_))
        ));
        assert_eq!(rev_reg.geometry(0)?.rows_per_slot, 64);
        assert_eq!(rev_reg.geometry(1)?.rows_per_slot, 64);

        let (mut engine2, _s2, _f2) = make_mock_cluster_with_retained(
            1,
            16 << 20,
            &[(SRC_BASE, 512 << 10, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine2.set_owner_landing_verified_for_test(true);
        engine2.rank_engine_mut(0).backend_mut().set_rdma_port("test-spec-nic2", 1);
        let mut bad_banks_reg = SparkVaultRegistry::reserve_on_engine(
            &mut engine2,
            &wrong_banks_layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 64, timeout: Duration::from_secs(2) },
        )?;
        assert!(matches!(
            bad_banks_reg.apply_family_spec(&flash_spec),
            Err(KvPagingError::InvalidConfig(_))
        ));
        assert_eq!(bad_banks_reg.geometry(1)?.rows_per_slot, 64);

        let (mut engine3, _s3, _f3) = make_mock_cluster_with_retained(
            1,
            16 << 20,
            &[(SRC_BASE, 512 << 10, 0, true)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        engine3.set_owner_landing_verified_for_test(true);
        engine3.rank_engine_mut(0).backend_mut().set_rdma_port("test-spec-nic3", 1);
        let mut valid_reg = SparkVaultRegistry::reserve_on_engine(
            &mut engine3,
            &valid_layouts,
            VaultLimits { tickets: 4, ops_per_ticket: 64, timeout: Duration::from_secs(2) },
        )?;
        valid_reg.set_vault_geometry(0, VaultComponentGeometry::subsampled(64, Some(vec![0, 1])))?;
        valid_reg.set_vault_geometry(1, VaultComponentGeometry::subsampled(64, Some(vec![0, 1])))?;
        valid_reg.apply_family_spec(&flash_spec)?;
        assert_eq!(valid_reg.geometry(0)?.rows_per_slot, 64);
        assert_eq!(valid_reg.geometry(1)?.rows_per_slot, 256);
        assert_eq!(valid_reg.geometry(0)?.required_owner_ranks, Some(vec![0, 1]));
        assert_eq!(valid_reg.geometry(1)?.required_owner_ranks, Some(vec![0, 1]));
    }

    Ok(())
}


/// Codex #5260 Important #2: direct public `MigrationTx` methods (`submit_store`, `submit_restore`,
/// `poll`) MUST validate `vault.tier() == self.tier()` UP FRONT before mutating state or releasing
/// any slot! Reproduces the exact Codex scenario: reserve Host store slot `(0, 1)`, cancel before
/// submission, poll with Spark holding identical slot `(0, 1)` -> fails closed, BOTH reservations
/// survive intact, and subsequent Host rollback succeeds cleanly!
#[test]
fn migration_tx_direct_methods_reject_mismatched_tier_preserving_both_reservations() -> anyhow::Result<()> {
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1)?];
    let mut host_vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
    let mut spark_vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts)?;
    let mut fences = FrameFenceTracker::new();

    // Reserve identical slot `(0, 1)` on Spark first!
    let (spark_slot, spark_gen) = spark_vault.reserve_slot(0)?;
    assert_eq!((spark_slot, spark_gen), (0, 1));
    assert_eq!(spark_vault.vault_free_slots(0)?, 3);

    // Reserve Host store slot `(0, 1)` via `MigrationTx::reserve_store`.
    let store_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mut stx = MigrationTx::reserve_store(
        100,
        64,
        64,
        vec![(0, 1)],
        &store_specs,
        Vec::new(),
        &mut host_vault,
        &mut fences,
    )?;
    assert_eq!(stx.tier(), BackingTier::HostDdr5);
    assert_eq!((stx.legs[0].slot, stx.legs[0].generation), (0, 1));
    assert_eq!(host_vault.vault_free_slots(0)?, 3);
    assert_eq!(fences.transport_pin_count(0, 1), 1);

    // 1. Mismatched `submit_store` with Spark MUST fail closed up front without mutating state!
    let store_reqs = [VaultStoreReq {
        vault_id: 0,
        slot: 0,
        generation: 1,
        bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
        producer_ready_token: 0,
        device_id: 0,
    }];
    assert!(matches!(
        stx.submit_store(&store_reqs, &mut spark_vault),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert_eq!(stx.state, MigrationTxState::Reserved);
    assert_eq!(spark_vault.total_writes_submitted, 0);
    assert_eq!(spark_vault.vault_free_slots(0)?, 3);
    assert_eq!(host_vault.vault_free_slots(0)?, 3);

    // 2. Cancel BEFORE submission, then poll with Spark holding `(0, 1)`: MUST fail closed,
    //    preserving BOTH Spark `(0, 1)` and Host `(0, 1)` reservations!
    stx.cancel("cancelled before submission");
    assert!(matches!(stx.state, MigrationTxState::RollingBack { .. }));
    assert!(matches!(
        stx.poll(&mut spark_vault, &mut fences),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(
        matches!(stx.state, MigrationTxState::RollingBack { .. }),
        "mismatched poll must not transition tx state"
    );
    assert_eq!(
        spark_vault.vault_free_slots(0)?,
        3,
        "Spark slot (0, 1) MUST survive mismatched poll intact"
    );
    assert_eq!(
        host_vault.vault_free_slots(0)?,
        3,
        "Host slot (0, 1) MUST remain reserved until correct-tier rollback"
    );
    assert_eq!(fences.transport_pin_count(0, 1), 1);

    // 3. Correct-tier Host rollback succeeds cleanly while Spark's reservation remains intact!
    let final_state = stx.poll(&mut host_vault, &mut fences)?.clone();
    assert!(matches!(
        final_state,
        MigrationTxState::RolledBack {
            quarantined: false,
            ..
        }
    ));
    assert_eq!(host_vault.vault_free_slots(0)?, 4, "Host slot cleanly released");
    assert!(fences.is_recyclable(0, 1), "Host transport pin cleanly retired");
    assert_eq!(
        spark_vault.vault_free_slots(0)?,
        3,
        "Spark slot (0, 1) MUST remain untouched after Host rollback"
    );
    // Prove Spark's `(0, 1)` reservation is genuinely still live and releasable by Spark!
    spark_vault.release_slot(0, spark_slot, spark_gen)?;
    assert_eq!(spark_vault.vault_free_slots(0)?, 4);

    // 4. Restore `MigrationTx`: mismatched `submit_restore` and mismatched `poll` also fail closed!
    let mut sealed_tx = MigrationTx::reserve_store(
        101,
        64,
        64,
        vec![(1, 1)],
        &store_specs,
        Vec::new(),
        &mut host_vault,
        &mut fences,
    )?;
    let sealed_req = [VaultStoreReq {
        vault_id: 0,
        slot: sealed_tx.legs[0].slot,
        generation: sealed_tx.legs[0].generation,
        bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
        producer_ready_token: 0,
        device_id: 0,
    }];
    sealed_tx.submit_store(&sealed_req, &mut host_vault)?;
    sealed_tx.poll(&mut host_vault, &mut fences)?;
    assert!(sealed_tx.is_committed());

    let rspec = [tx::RestoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        slot: sealed_tx.legs[0].slot,
        generation: sealed_tx.legs[0].generation,
        subpage_rows: 64,
    }];
    let mut rtx = MigrationTx::prepare_restore(
        102,
        64,
        vec![(2, 1)],
        &rspec,
        Vec::new(),
        &host_vault,
        &mut fences,
    )?;
    assert_eq!(rtx.tier(), BackingTier::HostDdr5);
    let fetch_req = [VaultFetchReq {
        vault_id: 0,
        slot: rspec[0].slot,
        generation: rspec[0].generation,
        dst_ranges: vec![(0, DeviceRange { addr: 0, bytes: 4096 })],
        device_id: 0,
    }];
    assert!(matches!(
        rtx.submit_restore(&fetch_req, &mut spark_vault),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert_eq!(rtx.state, MigrationTxState::Reserved);
    assert_eq!(spark_vault.total_reads_submitted, 0);

    rtx.cancel("cancel restore");
    assert!(matches!(
        rtx.poll(&mut spark_vault, &mut fences),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(matches!(rtx.state, MigrationTxState::RollingBack { .. }));
    assert_eq!(fences.transport_pin_count(2, 1), 1);

    let r_final = rtx.poll(&mut host_vault, &mut fences)?.clone();
    assert!(matches!(
        r_final,
        MigrationTxState::RolledBack {
            quarantined: false,
            ..
        }
    ));
    assert!(fences.is_recyclable(2, 1));
    assert_eq!(host_vault.vault_free_slots(0)?, 3, "sealed Host slot remains intact on restore cancel");

    Ok(())
}

/// Review #5342 I1: `MigrationTx::submit_restore` MUST validate during preflight that every bank ID
/// is in `0..group_banks` AND occurs exactly once across ALL legs BEFORE submitting any fetch.
/// A malformed second leg (duplicate bank IDs with disjoint ranges, or out-of-range bank ID) must
/// fail closed with `total_reads_submitted == 0` and leave `MigrationTx` cleanly retryable!
#[test]
fn migration_tx_submit_restore_preflight_rejects_duplicate_and_oob_bank_ids_before_posting() -> anyhow::Result<()> {
    let page = plain_page(64, 64); // 4,096 B
    let layouts = [
        KvVaultLayout::new(4, 1, page, 1)?, // vault 0: 1 bank (bank 0)
        KvVaultLayout::new(4, 2, page, 1)?, // vault 1: 2 banks (banks 0 and 1)
    ];
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 * 1024]));
    {
        let mut mem = dev_mem.lock().unwrap();
        mem[0..4096].fill(0x11);
        mem[4096..8192].fill(0x22);
        mem[8192..12288].fill(0x33);
    }
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
    let mut fences = FrameFenceTracker::new();

    // Seal a valid 2-vault unit (vault 0: 1 bank; vault 1: 2 banks).
    let store_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];
    let mut stx = MigrationTx::reserve_store(
        200,
        64,
        64,
        vec![(0, 1)],
        &store_specs,
        Vec::new(),
        &mut vault,
        &mut fences,
    )?;
    let store_reqs = [
        VaultStoreReq {
            vault_id: 0,
            slot: stx.legs[0].slot,
            generation: stx.legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        },
        VaultStoreReq {
            vault_id: 1,
            slot: stx.legs[1].slot,
            generation: stx.legs[1].generation,
            bank_ranges: vec![
                DeviceRange { addr: 4096, bytes: 4096 },
                DeviceRange { addr: 8192, bytes: 4096 },
            ],
            producer_ready_token: 0,
            device_id: 0,
        },
    ];
    stx.submit_store(&store_reqs, &mut vault)?;
    stx.poll(&mut vault, &mut fences)?;
    assert!(stx.is_committed());

    let rspecs: Vec<tx::RestoreLegSpec> = stx
        .legs
        .iter()
        .map(|l| tx::RestoreLegSpec {
            vault_id: l.vault_id,
            owner_rank: l.owner_rank,
            format_tag: l.format_tag,
            slot: l.slot,
            generation: l.generation,
            subpage_rows: l.subpage_rows,
        })
        .collect();
    let mut rtx = MigrationTx::prepare_restore(
        201,
        64,
        vec![(1, 1)],
        &rspecs,
        Vec::new(),
        &vault,
        &mut fences,
    )?;

    // 1. Valid leg 0 + malformed leg 1 with DUPLICATE bank IDs (0, 0) and DISJOINT ranges!
    //    Preflight MUST reject BEFORE posting leg 0 -> `total_reads_submitted == 0`!
    let dup_bank_reqs = [
        VaultFetchReq {
            vault_id: 0,
            slot: rtx.legs[0].slot,
            generation: rtx.legs[0].generation,
            dst_ranges: vec![(0, DeviceRange { addr: 16384, bytes: 4096 })],
            device_id: 0,
        },
        VaultFetchReq {
            vault_id: 1,
            slot: rtx.legs[1].slot,
            generation: rtx.legs[1].generation,
            dst_ranges: vec![
                (0, DeviceRange { addr: 20480, bytes: 4096 }),
                (0, DeviceRange { addr: 24576, bytes: 4096 }),
            ],
            device_id: 0,
        },
    ];
    assert!(matches!(
        rtx.submit_restore(&dup_bank_reqs, &mut vault),
        Err(KvPagingError::Rejected(_))
    ));
    assert_eq!(
        vault.total_reads_submitted, 0,
        "malformed duplicate-bank second leg must submit ZERO reads on earlier legs"
    );
    assert!(!vault.has_pending_work());
    assert_eq!(rtx.state, MigrationTxState::Reserved);

    // 2. Valid leg 0 + malformed leg 1 with OUT-OF-RANGE bank ID (bank 2 >= group_banks 2)!
    let oob_bank_reqs = [
        VaultFetchReq {
            vault_id: 0,
            slot: rtx.legs[0].slot,
            generation: rtx.legs[0].generation,
            dst_ranges: vec![(0, DeviceRange { addr: 16384, bytes: 4096 })],
            device_id: 0,
        },
        VaultFetchReq {
            vault_id: 1,
            slot: rtx.legs[1].slot,
            generation: rtx.legs[1].generation,
            dst_ranges: vec![
                (0, DeviceRange { addr: 20480, bytes: 4096 }),
                (2, DeviceRange { addr: 24576, bytes: 4096 }),
            ],
            device_id: 0,
        },
    ];
    assert!(matches!(
        rtx.submit_restore(&oob_bank_reqs, &mut vault),
        Err(KvPagingError::Rejected(_))
    ));
    assert_eq!(
        vault.total_reads_submitted, 0,
        "malformed OOB-bank second leg must submit ZERO reads on earlier legs"
    );
    assert!(!vault.has_pending_work());
    assert_eq!(rtx.state, MigrationTxState::Reserved);

    // 3. Corrected retry with exact banks (0) and (0, 1) succeeds byte-exact!
    let valid_reqs = [
        VaultFetchReq {
            vault_id: 0,
            slot: rtx.legs[0].slot,
            generation: rtx.legs[0].generation,
            dst_ranges: vec![(0, DeviceRange { addr: 16384, bytes: 4096 })],
            device_id: 0,
        },
        VaultFetchReq {
            vault_id: 1,
            slot: rtx.legs[1].slot,
            generation: rtx.legs[1].generation,
            dst_ranges: vec![
                (0, DeviceRange { addr: 20480, bytes: 4096 }),
                (1, DeviceRange { addr: 24576, bytes: 4096 }),
            ],
            device_id: 0,
        },
    ];
    rtx.submit_restore(&valid_reqs, &mut vault)?;
    rtx.poll(&mut vault, &mut fences)?;
    assert!(rtx.is_committed());
    assert_eq!(vault.total_reads_submitted, 2);
    {
        let mem = dev_mem.lock().unwrap();
        assert!(mem[16384..20480].iter().all(|&b| b == 0x11));
        assert!(mem[20480..24576].iter().all(|&b| b == 0x22));
        assert!(mem[24576..28672].iter().all(|&b| b == 0x33));
    }
    Ok(())
}

/// Review #5342 I2: `ProgressDriver` and `ProgressDriverHandle` MUST use checked deadline
/// arithmetic, reject `Duration::MAX` (and any unrepresentable timeout) cleanly at spawn and
/// `run_until_quiescent`, and never panic when `Duration::MAX` is passed to explicit shutdown or
/// `WakeSignal::shutdown_with_timeout` (notifying and joining the worker cleanly).
#[test]
fn progress_driver_rejects_unrepresentable_timeouts_without_panicking() {
    struct IdleParticipant;
    impl ProgressParticipant for IdleParticipant {
        fn name(&self) -> &str {
            "idle"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            Ok(false)
        }
        fn has_work_or_credits(&self) -> bool {
            false
        }
    }

    // 1. `spawn_with_shutdown_timeout(..., Duration::MAX)` fails closed BEFORE spawning a worker.
    let wake_spawn = WakeSignal::new();
    let spawn_err = ProgressDriverHandle::spawn_with_shutdown_timeout(
        wake_spawn,
        vec![Box::new(IdleParticipant)],
        HostWait::Block,
        Duration::from_millis(5),
        Duration::MAX,
    )
    .err()
    .expect("Duration::MAX must be rejected before spawning");
    assert!(matches!(spawn_err, KvPagingError::InvalidConfig(_)));

    // 2. `ProgressDriver::run_until_quiescent(..., Duration::MAX)` fails closed without panicking.
    let driver = ProgressDriver::new(WakeSignal::new(), Duration::from_millis(5));
    let mut parts: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(IdleParticipant)];
    assert!(matches!(
        driver.run_until_quiescent(&mut parts, HostWait::Spin, Duration::MAX),
        Err(KvPagingError::InvalidConfig(_))
    ));

    // 3. `WakeSignal::try_shutdown_with_timeout(Duration::MAX)` fails closed without installing
    //    shutdown; infallible `shutdown_with_timeout(Duration::MAX)` clamps safely without panic.
    let wake_sig = WakeSignal::new();
    assert!(matches!(
        wake_sig.try_shutdown_with_timeout(Duration::MAX),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(!wake_sig.is_shutdown());
    wake_sig.shutdown_with_timeout(Duration::MAX);
    assert!(wake_sig.is_shutdown());
    assert!(wake_sig.shutdown_deadline().is_some());

    // 4. Explicit `shutdown_and_join_timeout(Duration::MAX)` on a live handle MUST NOT panic,
    //    MUST still notify and join the worker thread cleanly, and returns `InvalidTimeout`.
    let wake_explicit = WakeSignal::new();
    let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
        wake_explicit.clone(),
        vec![Box::new(IdleParticipant)],
        HostWait::Block,
        Duration::from_millis(2),
        Duration::from_millis(100),
    )
    .unwrap();
    let shutdown_res = handle.shutdown_and_join_timeout(Duration::MAX);
    assert_eq!(
        shutdown_res,
        Err(DriverShutdownError::InvalidTimeout {
            timeout: Duration::MAX,
        })
    );
    assert!(
        wake_explicit.is_shutdown(),
        "worker must be notified and joined even when explicit timeout is unrepresentable"
    );
}

/// Review #5342 I3: `SparkVaultRegistry::reserve_on_engine` MUST perform all fallible `u32`
/// capacity conversions and `SlotPool` allocations BEFORE mutating `engine` via
/// `engine.reserve_vaults`, so any local construction failure leaves `engine` completely
/// unreserved (same prefix capacity, `!has_vault()`, no port budget attached) and a subsequent
/// valid retry succeeds!
#[test]
fn spark_vault_registry_failed_local_setup_leaves_engine_unreserved_for_retry() -> anyhow::Result<()> {
    const BASE: u64 = 0x5800_0000;
    let (mut engine, _shared, _failures) = make_mock_cluster_with_retained(
        1,
        16 << 20,
        &[(BASE, 64 << 10, 0, true)],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    engine.set_owner_landing_verified_for_test(true);
    static PORT_SEQ: AtomicU64 = AtomicU64::new(500);
    let nic = format!(
        "test-vault-reserve-order-{}",
        PORT_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    engine.rank_engine_mut(0).backend_mut().set_rdma_port(&nic, 1);

    let orig_prefix = engine.prefix_rank_bytes();
    let limits = VaultLimits {
        tickets: 4,
        ops_per_ticket: 32,
        timeout: Duration::from_secs(2),
    };

    // 1. Overflowing `u32` slot count MUST fail with `Overflow("spark_vault_slots_u32")` BEFORE
    //    calling `engine.reserve_vaults` (never returning `Rejected("reserve_vaults failed: ...")`
    //    and never mutating `engine`)!
    let oversized_layout = [KvVaultLayout::new(
        u64::from(u32::MAX) + 1,
        1,
        plain_page(1, 64),
        1,
    )?];
    let err_u32 = SparkVaultRegistry::reserve_on_engine(&mut engine, &oversized_layout, limits)
        .expect_err("u32 slot overflow must fail before reserve_vaults");
    assert_eq!(err_u32, KvPagingError::Overflow("spark_vault_slots_u32"));
    assert!(!engine.has_vault());
    assert_eq!(engine.prefix_rank_bytes(), orig_prefix);
    assert!(engine.port_budget().is_none());

    // 2. Even with completely valid layouts that WOULD succeed in `engine.reserve_vaults`, a local
    //    `SlotPool` allocation failure on vault 1 MUST happen BEFORE `engine.reserve_vaults` so
    //    `engine` remains completely untouched!
    let valid_layouts = [
        KvVaultLayout::new(4, 1, plain_page(64, 656), 1)?,
        KvVaultLayout::new(4, 1, plain_page(64, 132), 1)?,
    ];
    let err_pool = SparkVaultRegistry::reserve_on_engine_failing_pool_for_test(
        &mut engine,
        &valid_layouts,
        limits,
        1,
    )
    .expect_err("injected SlotPool failure must abort before reserve_vaults");
    assert_eq!(
        err_pool,
        KvPagingError::Overflow("injected_slot_pool_alloc_failure")
    );
    assert!(
        !engine.has_vault(),
        "failed local SlotPool allocation must NOT leave engine reserved"
    );
    assert_eq!(
        engine.prefix_rank_bytes(),
        orig_prefix,
        "failed local SlotPool allocation must NOT reduce prefix capacity"
    );
    assert!(engine.port_budget().is_none());

    // 3. Corrected retry with the exact same valid layouts on the SAME engine succeeds cleanly!
    let registry = SparkVaultRegistry::reserve_on_engine(&mut engine, &valid_layouts, limits)?;
    assert!(engine.has_vault());
    assert_eq!(registry.vault_count(), 2);
    assert_eq!(registry.vault_capacity(0)?, 4);
    assert_eq!(registry.vault_capacity(1)?, 4);
    assert!(engine.prefix_rank_bytes() < orig_prefix);
    Ok(())
}

// ============================================================================
// §7.1.3 & §7.1.5 — KvTierCoordinator, KvReserve, PrefixCache & End-to-End
// ============================================================================

#[test]
fn exclusive_accounting_zero_copy_out_when_fits_and_hot_plus_vault_at_full_seal() {
    let family = CpuTestFamily::new(64, 8);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();

    // Two homogeneous vaults: vault 0 = latent (2 banks * 4096 B), vault 1 = index (1 bank * 1024 B).
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 256 << 10]));
    let layouts = [
        KvVaultLayout::new(4, 2, plain_page(64, 64), 1).unwrap(),
        KvVaultLayout::new(4, 1, plain_page(64, 16), 1).unwrap(),
    ];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();

    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // 1. Workload fits on card (2 active/retained 64-tok snapshots inside 8-page card pool):
    //    ZERO copy-out, ZERO vault writes!
    let p1 = cache
        .admit(&family, &seq_tokens(100, 64), 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Prompt, &seq_tokens(100, 64), &p1, After::default())
        .unwrap());
    cache.release(&family, &p1.pages).unwrap();

    let p2 = cache
        .admit(&family, &seq_tokens(200, 64), 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &seq_tokens(200, 64), &p2, After::default())
        .unwrap());
    cache.release(&family, &p2.pages).unwrap();

    let acc_fit = coord.refresh_accounting(cache.pool().capacity() - cache.pool().free()).unwrap();
    assert_eq!(acc_fit.hot_card_units, 2);
    assert_eq!(acc_fit.exclusive_vault_units, 0);
    assert_eq!(acc_fit.hot_card_tokens, 128);
    assert_eq!(acc_fit.exclusive_vault_tokens, 0);
    assert_eq!(acc_fit.total_unique_tokens, 128);
    assert_eq!(acc_fit.vault_writes_submitted, 0);
    assert_eq!(vault.total_writes_submitted, 0);
    assert_eq!(vault.total_bytes_written, 0);

    // Populate unique device bytes for page `p1.pages[0]`.
    {
        let mut mem = dev_mem.lock().unwrap();
        let page0 = p1.pages[0] as usize;
        let base = page0 * 16384;
        mem[base..base + 4096].fill(0xA1);
        mem[base + 4096..base + 8192].fill(0xA2);
        mem[base + 8192..base + 9216].fill(0xB3);
    }

    // 2. Prefix-only card pressure: move LRU inactive snapshot (`p1`) exclusively to vault.
    let leg_specs = [
        tx::StoreLegSpec {
            vault_id: 0,
            owner_rank: 0,
            format_tag: 0x11,
            subpage_rows: 64,
        },
        tx::StoreLegSpec {
            vault_id: 1,
            owner_rank: 0,
            format_tag: 0x22,
            subpage_rows: 64,
        },
    ];
    let outcome = coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                let base = u64::from(pages[0]) * 16384;
                vec![
                    VaultStoreReq {
                        vault_id: legs[0].vault_id,
                        slot: legs[0].slot,
                        generation: legs[0].generation,
                        bank_ranges: vec![
                            DeviceRange { addr: base, bytes: 4096 },
                            DeviceRange { addr: base + 4096, bytes: 4096 },
                        ],
                        producer_ready_token: 0,
                        device_id: 0,
                    },
                    VaultStoreReq {
                        vault_id: legs[1].vault_id,
                        slot: legs[1].slot,
                        generation: legs[1].generation,
                        bank_ranges: vec![DeviceRange { addr: base + 8192, bytes: 1024 }],
                        producer_ready_token: 0,
                        device_id: 0,
                    },
                ]
            },
            16,
        )
        .unwrap();
    assert!(matches!(
        outcome,
        EvictOutcome::MovedToVault {
            units_moved: 1,
            vault_lru_dropped: 0,
            ..
        }
    ));

    // Exclusive single-copy accounting: 1 hot on card (64 tok) + 1 exclusively in vault (64 tok)
    // == 128 unique tokens (card frame freed immediately after seal commit!).
    let acc_after = coord.refresh_accounting(cache.pool().capacity() - cache.pool().free()).unwrap();
    assert_eq!(acc_after.hot_card_units, 1);
    assert_eq!(acc_after.exclusive_vault_units, 1);
    assert_eq!(acc_after.hot_card_tokens, 64);
    assert_eq!(acc_after.exclusive_vault_tokens, 64);
    assert_eq!(acc_after.total_unique_tokens, 128);
    assert_eq!(vault.vault_free_slots(0).unwrap(), 3);
    assert_eq!(vault.vault_free_slots(1).unwrap(), 3);
}


#[test]
fn full_card_full_vault_drops_lru_vault_snapshot_then_clean_drop_without_touching_running() {
    let family = CpuTestFamily::new(64, 4);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    // Vault capacity = 1 slot per component -> immediately full after 1 vaulted snapshot!
    let layouts = [
        KvVaultLayout::new(1, 1, plain_page(64, 64), 1).unwrap(),
        KvVaultLayout::new(1, 1, plain_page(64, 16), 1).unwrap(),
    ];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::Spark,
        native_unit_rows: 64,
        max_restore_units_per_step: 2,
        max_evict_units_per_step: 2,
    });

    // Keep 1 running request active on card (1 page pinned).
    let running = cache
        .admit(&family, &seq_tokens(1, 64), 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    // Capture 3 inactive snapshots filling remaining 3 card pages.
    for base in [100u32, 200, 300] {
        let p = cache
            .admit(&family, &seq_tokens(base, 64), 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Prompt, &seq_tokens(base, 64), &p, After::default())
            .unwrap());
        cache.release(&family, &p.pages).unwrap();
    }
    assert_eq!(cache.pool().free(), 0, "card is 100% full");

    let leg_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];
    let mk_reqs = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![
            VaultStoreReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                bank_ranges: vec![DeviceRange { addr: 4096, bytes: 1024 }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ]
    };

    // 1. First eviction fills the 1-slot vault.
    let first = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    let first_snap_id = match first {
        EvictOutcome::MovedToVault { snapshot_id, vault_lru_dropped: 0, .. } => snapshot_id,
        other => panic!("expected MovedToVault, got {other:?}"),
    };
    assert_eq!(vault.vault_free_slots(0).unwrap(), 0, "vault is now 100% full");

    // 2. Second eviction under full-card + full-vault: drops LRU vault snapshot (`first_snap_id`)
    //    and moves the newly evicted snapshot into the vault (zero jam!).
    let second = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    let second_snap_id = match second {
        EvictOutcome::MovedToVault { snapshot_id, vault_lru_dropped: 1, .. } => snapshot_id,
        other => panic!("expected MovedToVault with 1 LRU drop, got {other:?}"),
    };
    assert!(!coord.vaulted_snapshots().contains_key(&first_snap_id));
    assert!(coord.vaulted_snapshots().contains_key(&second_snap_id));
    assert_eq!(coord.accounting().vault_lru_drops, 1);

    // 3. Pin the sole vaulted snapshot (simulating active restore -> NO droppable vault snapshot).
    //    Third eviction MUST drop the evicted inactive card snapshot cleanly (never jam, never
    //    touch the running request!).
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
    let lease = reserve.lease(64, 64, 1, 256).unwrap();
    let admit = coord
        .admit_returning_restore(
            &mut reserve,
            cache.target_room(),
            &[],
            &lease,
            None,
            false,
            77,
            second_snap_id,
            vec![(0, 1)],
        )
        .unwrap();
    assert!(matches!(admit, RestoreAdmission::Admitted { .. }));

    let third = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(third, EvictOutcome::DroppedCleanly { .. }));
    assert_eq!(coord.accounting().card_clean_drops, 1);

    // 4. Only the running request remains on card: NO further evictable victims exist!
    let fourth = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert_eq!(fourth, EvictOutcome::NoEvictableVictim);
    assert_eq!(cache.pool().refs(running.pages[0]), 1, "running request page never evicted");
    cache.release(&family, &running.pages).unwrap();
}


#[test]
fn running_request_forked_from_snapshot_paused_between_steps_never_evicted() {
    let family = CpuTestFamily::new(64, 6);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::Spark,
        native_unit_rows: 64,
        ..Default::default()
    });

    // Capture snapshot `S` (128 tokens = 2 pages) and release its original builder placement.
    let s_tokens = seq_tokens(1000, 128);
    let p_s = cache
        .admit(&family, &s_tokens, 128, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Prompt, &s_tokens, &p_s, After::default())
        .unwrap());
    cache.release(&family, &p_s.pages).unwrap();

    // Admit running request `R` forked from `S` (now paused between steps — holds live RefPagePool
    // refs to `S`'s pages!).
    let mut r_prompt = s_tokens.clone();
    r_prompt.extend_from_slice(&seq_tokens(5000, 16));
    let admitted_r = cache
        .admit(&family, &r_prompt, 192, false, |pages| CpuPlacement { pages })
        .unwrap();
    assert_eq!(admitted_r.resume, 128, "R forked from snapshot S");
    let r_placement = admitted_r.placement;

    // Also capture an unrelated inactive snapshot `I` (64 tokens = 1 page, zero running refs).
    let i_tokens = seq_tokens(2000, 64);
    let p_i = cache
        .admit(&family, &i_tokens, 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &i_tokens, &p_i, After::default())
        .unwrap());
    cache.release(&family, &p_i.pages).unwrap();

    // `freeing_victim_snapshot` MUST select `I` (NOT older `S`, because `R` holds live refs on `S`!).
    let victim1 = cache.freeing_victim_snapshot(None).unwrap();
    assert_eq!(victim1.tokens, i_tokens, "must select inactive snapshot I, never S");

    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
    let moved = coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |_pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap();
    assert!(matches!(moved, EvictOutcome::MovedToVault { units_moved: 1, .. }));

    // With only `S` left (shared with paused running request `R`), `freeing_victim` MUST return
    // None and NEVER evict `S` beneath `R`!
    assert!(cache.freeing_victim_snapshot(None).is_none());
    let second = coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |_pages, _| Vec::new(),
            8,
        )
        .unwrap();
    assert_eq!(second, EvictOutcome::NoEvictableVictim);
    for &page in &r_placement.pages[..2] {
        assert_eq!(cache.pool().refs(page), 2, "S + R both retain refs on shared pages");
    }
    cache.release(&family, &r_placement.pages).unwrap();
}


#[test]
fn two_sixty_percent_returning_conversations_admitted_atomically_via_kv_reserve_no_deadlock() {
    let family = CpuTestFamily::new(64, 10); // 10-page card pool (640 rows)
    let cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 640).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::Spark,
        native_unit_rows: 64,
        ..Default::default()
    });

    // Two vaulted conversations, each needing 6 pages (384 rows = 60% of the 10-page card pool!).
    for id in [1u64, 2] {
        coord
            .record_vaulted_snapshot(VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: id,
                kind: SnapshotKind::Turn,
                last_use: id,
                tokens: seq_tokens(id as u32 * 1000, 320),
                tier: BackingTier::SparkRdma,
                units: (0..5)
                    .map(|u| VaultedUnit {
                        logical_unit_idx: u,
                        native_unit_rows: 64,
                        tier: BackingTier::SparkRdma,
                        legs: vec![VaultSlotBinding {
                            vault_id: 0,
                            owner_rank: 0,
                            format_tag: 1,
                            slot: (id as u32 - 1) * 5 + u as u32,
                            generation: 1,
                            subpage_rows: 64,
                        }],
                    })
                    .collect(),
                pinned_by_restore: false,
            })
            .unwrap();
    }

    // Each returning conversation needs 5 prompt pages + 63 output + 1 step row = 384 rows = 6 pages (60% of 10).
    let lease1 = reserve.lease(320, 63, 1, 640).unwrap();
    let lease2 = reserve.lease(320, 63, 1, 640).unwrap();
    let full_room = cache.target_room();
    assert_eq!(full_room.total(), 10);

    // 1. First returning conversation is admitted atomically via ONE `KvReserve::admit` call.
    let admit1 = coord
        .admit_returning_restore(
            &mut reserve,
            full_room,
            &[],
            &lease1,
            None,
            false,
            101,
            1,
            (0..6).map(|f| (f, 1)).collect(),
        )
        .unwrap();
    let held1 = match admit1 {
        RestoreAdmission::Admitted { pages } => pages,
        RestoreAdmission::Waiting => panic!("first 60% conversation must be admitted"),
    };
    assert_eq!(held1, 6);

    // 2. Second 60% returning conversation attempts admission while `C1` holds 6 of 10 pages:
    //    `KvReserve::admit` MUST return `Waiting` (holding ZERO frames -> ZERO piecemeal deadlock!).
    let remaining_room = cuteafd_engine::reserve::Room::uniform(10 - held1);
    let demand1 = Demand {
        lease: lease1,
        held: held1,
        pages: &[],
        committed: 320,
        produced: 0,
        decoding: true,
        draft: None,
    };
    let admit2 = coord
        .admit_returning_restore(
            &mut reserve,
            remaining_room,
            &[demand1],
            &lease2,
            None,
            false,
            102,
            2,
            Vec::new(),
        )
        .unwrap();
    assert_eq!(admit2, RestoreAdmission::Waiting);
    assert_eq!(reserve.stats().admission_waits, 1);
    assert!(!coord.restoring_conversations().contains_key(&102));

    // 3. Once `C1` finishes and releases its 6 pages, `C2` is atomically admitted cleanly!
    let admit2_after = coord
        .admit_returning_restore(
            &mut reserve,
            full_room,
            &[],
            &lease2,
            None,
            false,
            102,
            2,
            (0..6).map(|f| (f, 2)).collect(),
        )
        .unwrap();
    assert_eq!(admit2_after, RestoreAdmission::Admitted { pages: 6 });

    // Also verify Landing 1 single-context bound declines oversized requests fail-closed.
    assert_eq!(
        coord.check_single_context_fits_card(1024, 640),
        Err(KvPagingError::OversizedContext {
            requested_tokens: 1024,
            hot_card_tokens: 640
        })
    );
}


#[test]
fn tier_failure_quiescent_false_permanent_quarantine_vs_quiescent_true_clean_recycle() {
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];

    // Case A: `Failed { quiescent: true }` -> drops all vaulted snapshots & restoring conversations,
    // marks Spark tier Down, recycles card frames strictly AFTER `FramePinSet` GPU events retire!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::Spark,
            native_unit_rows: 64,
            ..Default::default()
        });
        coord
            .record_vaulted_snapshot(VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: 1,
                kind: SnapshotKind::Prompt,
                last_use: 1,
                tokens: seq_tokens(1, 64),
                tier: BackingTier::SparkRdma,
                units: Vec::new(),
                pinned_by_restore: false,
            })
            .unwrap();
        coord
            .fences_mut()
            .pin_step(FramePinSet {
                step_id: 1,
                lane: 0,
                frames: vec![(40, 1)],
                consumer_event: ConsumerEventId(501),
            })
            .unwrap();

        let report = coord.on_tier_failure(
            BackingTier::SparkRdma,
            true,
            "Spark rank 2 cleanly drained (#408)",
            &mut vault,
            &[(40, 1)],
            &[0x1000],
        );
        assert!(report.quiescent);
        assert_eq!(report.dropped_vaulted_snapshots, 1);
        assert_eq!(report.quarantined_frames, 0);
        assert_eq!(report.quarantined_buffers, 0);
        assert!(!coord.tier_health(BackingTier::SparkRdma).is_active());
        assert!(!vault.health().is_active());
        assert!(coord.vaulted_snapshots().is_empty());
        // Still pinned by GPU consumer event 501!
        assert!(!coord.fences().is_recyclable(40, 1));
        assert_eq!(coord.fences_mut().retire_consumer_event(ConsumerEventId(501)), vec![(40, 1)]);
        assert!(coord.fences().is_recyclable(40, 1));
    }

    // Case B: `Failed { quiescent: false }` -> marks Spark tier Down, drops all vaulted snapshots,
    // AND permanently quarantines affected frames AND landing buffers until restart!
    {
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::Spark,
            native_unit_rows: 64,
            ..Default::default()
        });
        coord
            .record_vaulted_snapshot(VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: 2,
                kind: SnapshotKind::Turn,
                last_use: 2,
                tokens: seq_tokens(2, 64),
                tier: BackingTier::SparkRdma,
                units: Vec::new(),
                pinned_by_restore: false,
            })
            .unwrap();
        coord
            .fences_mut()
            .pin_step(FramePinSet {
                step_id: 2,
                lane: 0,
                frames: vec![(41, 1)],
                consumer_event: ConsumerEventId(502),
            })
            .unwrap();

        let report = coord.on_tier_failure(
            BackingTier::SparkRdma,
            false,
            "unproven Spark rank loss",
            &mut vault,
            &[(41, 1)],
            &[0xDEAD_BEEF],
        );
        assert!(!report.quiescent);
        assert_eq!(report.dropped_vaulted_snapshots, 1);
        assert_eq!(report.quarantined_frames, 1);
        assert_eq!(report.quarantined_buffers, 1);
        assert!(coord.fences().is_quarantined(41, 1));
        assert!(coord.fences().is_buffer_quarantined(0xDEAD_BEEF));

        // Even after GPU consumer event completes, frame 41 MUST NEVER recycle!
        assert!(coord.fences_mut().retire_consumer_event(ConsumerEventId(502)).is_empty());
        assert!(!coord.fences().is_recyclable(41, 1));
        assert!(matches!(
            coord.fences_mut().pin_step(FramePinSet {
                step_id: 3,
                lane: 0,
                frames: vec![(41, 1)],
                consumer_event: ConsumerEventId(503),
            }),
            Err(KvPagingError::FrameQuarantined { frame: 41, frame_gen: 1 })
        ));
    }
}


#[test]
fn fork_step_restores_vaulted_units_before_forking_and_deletes_vault_copies() {
    let family = CpuTestFamily::new(64, 8);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 256 << 10]));
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // Capture a 2-page (128-token) snapshot and write recognizable bytes to its card pages.
    let tokens = seq_tokens(300, 128);
    let p = cache
        .admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    {
        let mut mem = dev_mem.lock().unwrap();
        let b0 = p.pages[0] as usize * 4096;
        let b1 = p.pages[1] as usize * 4096;
        mem[b0..b0 + 4096].fill(0x5A);
        mem[b1..b1 + 4096].fill(0xA5);
    }
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    // Evict exclusively to vault -> card becomes 100% free (8/8), vault holds 2 units!
    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: u64::from(pages[0]) * 4096,
                        bytes: 4096,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            16,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
        other => panic!("expected 2 units moved to vault, got {other:?}"),
    };
    assert_eq!(cache.pool().free(), 8);
    assert_eq!(vault.vault_free_slots(0).unwrap(), 6);

    // Zero out original card bytes so restore must genuinely bring them back from vault.
    dev_mem.lock().unwrap()[..8 * 4096].fill(0);

    // Restore vaulted boundary units before executing `PrefixCache::fork_step(128 -> 192)`.
    let lease = reserve.lease(128, 64, 1, 512).unwrap();
    let forked = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            55,
            snap_id,
            128,
            192,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_unit_idx, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            },
            16,
        )
        .unwrap()
        .expect("fork_step must succeed after restoring vaulted units");

    assert_eq!(forked.len(), 3, "2 restored pages + 1 newly appended page");
    assert_eq!(vault.vault_free_slots(0).unwrap(), 8, "all vault copies deleted after restore");
    assert!(coord.vaulted_snapshots().is_empty());
    assert_eq!(coord.accounting().vault_copies_deleted_after_restore, 2);
    {
        let mem = dev_mem.lock().unwrap();
        let r0 = forked[0] as usize * 4096;
        let r1 = forked[1] as usize * 4096;
        assert!(mem[r0..r0 + 4096].iter().all(|&b| b == 0x5A));
        assert!(mem[r1..r1 + 4096].iter().all(|&b| b == 0xA5));
    }
    cache.release(&family, &forked).unwrap();
}


#[test]
fn nonblocking_restore_lets_active_requests_keep_stepping_uninterrupted() {
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut fences = FrameFenceTracker::new();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1, // paced: at most 1 unit per decode step
        max_evict_units_per_step: 1,
    });

    // Seal 3 units into vault with distinct byte patterns (0x11, 0x22, 0x33).
    let mut vaulted_units = Vec::new();
    for u in 0..3usize {
        {
            let mut mem = dev_mem.lock().unwrap();
            mem[u * 4096..(u + 1) * 4096].fill((u as u8 + 1) * 0x11);
        }
        let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
        let mut stx = MigrationTx::reserve_store(
            u as u64 + 1, 64, 64, vec![(u as u32, 1)], &leg_specs, Vec::new(), &mut vault, &mut fences,
        )
        .unwrap();
        stx.submit_store(
            &[VaultStoreReq {
                vault_id: 0, slot: stx.legs[0].slot, generation: stx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: (u * 4096) as u64, bytes: 4096 }],
                producer_ready_token: 0, device_id: 0,
            }],
            &mut vault,
        )
        .unwrap();
        stx.poll(&mut vault, &mut fences).unwrap();
        assert!(stx.is_committed());
        vaulted_units.push(VaultedUnit {
            logical_unit_idx: u,
            native_unit_rows: 64,
            tier: BackingTier::HostDdr5,
            legs: vec![VaultSlotBinding {
                vault_id: 0,
                owner_rank: 0,
                format_tag: 1,
                slot: stx.legs[0].slot,
                generation: stx.legs[0].generation,
                subpage_rows: 64,
            }],
        });
    }

    let snap_id = coord
        .record_vaulted_snapshot(VaultedSnapshot {
            shared_prefix: None,
            snapshot_id: 9,
            kind: SnapshotKind::Turn,
            last_use: 1,
            tokens: seq_tokens(1, 192),
            tier: BackingTier::HostDdr5,
            units: vaulted_units,
            pinned_by_restore: false,
        })
        .unwrap();

    // Inject 2-drive latency on each of the 3 restored units so restore spans multiple decode steps.
    for _ in 0..3 {
        vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 2 });
    }

    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let lease = reserve.lease(192, 63, 1, 512).unwrap();
    let dest_frames = vec![(10, 1), (11, 1), (12, 1)];
    assert_eq!(
        coord
            .admit_returning_restore(
                &mut reserve,
                cuteafd_engine::reserve::Room::uniform(8),
                &[],
                &lease,
                None,
                false,
                88,
                snap_id,
                dest_frames,
            )
            .unwrap(),
        RestoreAdmission::Admitted { pages: 4 }
    );

    // Simulate active requests stepping EVERY single tick without pausing while returning
    // conversation 88 restores incrementally across decode gaps.
    let mut active_steps_run = 0usize;
    let mut steps_while_restoring = 0usize;
    for _step in 0..20 {
        active_steps_run += 1; // active GPU requests step uninterrupted!
        let state = coord
            .step_restore_nonblocking(88, &mut vault, |_unit_idx, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            })
            .unwrap();
        match state {
            RestoreState::Restoring => steps_while_restoring += 1,
            RestoreState::Ready => break,
            RestoreState::Failed { reason, .. } => panic!("unexpected restore failure: {reason}"),
        }
    }
    assert!(
        steps_while_restoring >= 6,
        "restore must span multiple paced steps without blocking active stepping (saw {steps_while_restoring})"
    );
    assert_eq!(active_steps_run, steps_while_restoring + 1);
    assert_eq!(vault.vault_free_slots(0).unwrap(), 8, "all 3 vault copies deleted after restore");
    assert!(coord.vaulted_snapshots().is_empty());
    let mem = dev_mem.lock().unwrap();
    for u in 0..3usize {
        let base = (10 + u) * 4096;
        assert!(mem[base..base + 4096].iter().all(|&b| b == (u as u8 + 1) * 0x11));
    }
}


#[test]
fn kv_tier_default_off_is_exact_noop() {
    let default_cfg = KvTierConfig::default();
    assert_eq!(default_cfg.mode, KvTierMode::Off);
    assert!(!default_cfg.mode.is_enabled());
    assert_eq!(default_cfg.mode.backing_tier(), None);

    let family = CpuTestFamily::new(64, 4);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 4,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let p = cache
        .admit(&family, &seq_tokens(1, 64), 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Prompt, &seq_tokens(1, 64), &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(default_cfg);
    assert!(!coord.is_enabled());
    let outcome = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &[], |_, _| Vec::new(), 4)
        .unwrap();
    assert_eq!(outcome, EvictOutcome::Disabled);
    assert_eq!(cache.retained_entry_count(), 1, "v10 prefix cache untouched when KV_TIER=off");
    assert_eq!(vault.total_writes_submitted, 0);
}


#[test]
fn cancel_and_timeout_restore_with_stuck_fetch_keeps_pages_pinned_until_poll_cleanup() {
    let family = CpuTestFamily::new(64, 6);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 384).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1,
        max_evict_units_per_step: 4,
    });

    // Capture & evict a 1-unit (64-token) snapshot to vault.
    let tokens = seq_tokens(400, 64);
    let p = cache
        .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    dev_mem.lock().unwrap()[p.pages[0] as usize * 4096..(p.pages[0] as usize + 1) * 4096]
        .fill(0xCD);
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: u64::from(pages[0]) * 4096,
                        bytes: 4096,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, .. } => snapshot_id,
        other => panic!("expected MovedToVault, got {other:?}"),
    };
    assert_eq!(cache.pool().free(), 6);

    // Inject a slow/stuck fetch taking 4 drives while `restore_then_fork_step` has `max_steps = 1`.
    vault.push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 4,
    });
    let lease = reserve.lease(64, 64, 1, 384).unwrap();
    let err = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            901,
            snap_id,
            64,
            128,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_unit_idx, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            },
            1,
        )
        .unwrap_err();

    // MUST NOT report `quiescent: true`, MUST NOT release destination page back to PrefixCache!
    assert!(
        matches!(err, KvPagingError::Transport { quiescent: false, .. }),
        "poll-budget exhaustion on stuck fetch must report quiescent=false, got {err:?}"
    );
    assert_eq!(
        cache.pool().free(),
        5,
        "destination page MUST stay pinned/unreleased while fetch is still in flight"
    );
    assert_eq!(coord.pending_cleanup_count(), 1);
    let held_pages = coord.pending_cleanup_held_pages();
    assert_eq!(held_pages.len(), 1);
    assert_eq!(cache.pool().refs(held_pages[0]), 1);
    assert!(
        coord.vaulted_snapshots()[&snap_id].pinned_by_restore,
        "vault snapshot must stay pinned while cancelled fetch still reads it"
    );

    // Subsequent `poll_cleanup` drives the stuck fetch without releasing prematurely.
    let rep1 = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
    assert_eq!(rep1.remaining, 1);
    assert!(rep1.released_pages.is_empty());
    assert_eq!(cache.pool().free(), 5);

    let rep2 = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
    assert_eq!(rep2.remaining, 1);
    assert!(rep2.released_pages.is_empty());

    // Final drive retires the fetch cleanly -> `poll_cleanup` releases the page & unpins snapshot!
    let rep3 = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
    assert_eq!(rep3.drained_clean, 1);
    assert_eq!(rep3.remaining, 0);
    assert_eq!(rep3.released_pages, held_pages);
    assert_eq!(cache.pool().free(), 6, "page safely returned to PrefixCache after drain");
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
    assert_eq!(vault.vault_free_slots(0).unwrap(), 3, "vault slot still intact after clean cancel");
}


#[test]
fn cancel_and_fail_restore_with_unproven_dma_permanently_quarantines_never_releases() {
    let family = CpuTestFamily::new(64, 6);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::with_tier(BackingTier::SparkRdma, &layouts, true, Some(Arc::clone(&dev_mem)))
            .unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 384).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::Spark,
        native_unit_rows: 64,
        max_restore_units_per_step: 1,
        max_evict_units_per_step: 4,
    });

    // Capture & evict two 1-unit snapshots (one for cancel-quarantine, one for direct fail-quarantine).
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mut snap_ids = Vec::new();
    for base in [100u32, 200] {
        let tokens = seq_tokens(base, 64);
        let p = cache
            .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())
            .unwrap());
        cache.release(&family, &p.pages).unwrap();
        let snap_id = match coord
            .evict_inactive_snapshot_to_vault(
                &mut cache,
                &family,
                &mut vault,
                None,
                &leg_specs,
                |pages, legs| {
                    vec![VaultStoreReq {
                        vault_id: legs[0].vault_id,
                        slot: legs[0].slot,
                        generation: legs[0].generation,
                        bank_ranges: vec![DeviceRange {
                            addr: u64::from(pages[0]) * 4096,
                            bytes: 4096,
                        }],
                        producer_ready_token: 0,
                        device_id: 0,
                    }]
                },
                8,
            )
            .unwrap()
        {
            EvictOutcome::MovedToVault { snapshot_id, .. } => snapshot_id,
            other => panic!("expected MovedToVault, got {other:?}"),
        };
        snap_ids.push(snap_id);
    }
    assert_eq!(cache.pool().free(), 6);

    // Case A: Cancel while fetch later hits `Failed { quiescent: false }` during `poll_cleanup`.
    vault.push_fault(HostVaultFault::FailNextTicket {
        vault_id: 0,
        after_drives: 3,
        quiescent: false,
        reason: "unproven RDMA fetch drain on cancel".into(),
    });
    let lease = reserve.lease(64, 64, 1, 384).unwrap();
    let err = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            910,
            snap_ids[0],
            64,
            128,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_u, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            },
            1,
        )
        .unwrap_err();
    assert!(matches!(err, KvPagingError::Transport { quiescent: false, .. }));
    assert_eq!(coord.pending_cleanup_count(), 1);
    let quarantined_page = coord.pending_cleanup_held_pages()[0];
    let quarantined_gen = u64::from(cache.pool().generation(quarantined_page));
    assert_eq!(cache.pool().free(), 5);

    // Drive pending cleanup until the unproven fault triggers:
    let mut final_rep = CleanupPollReport::default();
    for _ in 0..4 {
        final_rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
        if final_rep.remaining == 0 {
            break;
        }
    }
    assert_eq!(final_rep.quarantined, 1);
    assert_eq!(final_rep.drained_clean, 0);
    assert!(
        final_rep.released_pages.is_empty(),
        "quarantined page MUST NEVER be returned to PrefixCache"
    );
    assert_eq!(
        cache.pool().free(),
        5,
        "PrefixCache free count must stay reduced (quarantined page never released)"
    );
    assert!(coord.fences().is_quarantined(quarantined_page, quarantined_gen));
    assert!(!coord.fences().is_recyclable(quarantined_page, quarantined_gen));
    assert!(!coord.vaulted_snapshots().contains_key(&snap_ids[0]));

    // Case B: Direct `RestoreState::Failed { quiescent: false }` inside `restore_then_fork_step`
    // also permanently quarantines the allocated destination page and NEVER releases it!
    let mut vault2 =
        HostDdr5Vault::with_tier(BackingTier::HostDdr5, &layouts, true, Some(Arc::clone(&dev_mem)))
            .unwrap();
    let mut coord2 = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        ..Default::default()
    });
    let tokens_b = seq_tokens(300, 64);
    let pb = cache
        .admit(&family, &tokens_b, 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens_b, &pb, After::default())
        .unwrap());
    cache.release(&family, &pb.pages).unwrap();
    let snap_b = match coord2
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault2,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: u64::from(pages[0]) * 4096,
                        bytes: 4096,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, .. } => snapshot_id,
        other => panic!("expected MovedToVault, got {other:?}"),
    };
    let free_before_b = cache.pool().free();
    vault2.push_fault(HostVaultFault::FailNextTicket {
        vault_id: 0,
        after_drives: 0,
        quiescent: false,
        reason: "immediate unproven fetch failure".into(),
    });
    let err_b = coord2
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            911,
            snap_b,
            64,
            128,
            &mut vault2,
            |pages| CpuPlacement { pages },
            |_u, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            },
            4,
        )
        .unwrap_err();
    assert!(matches!(err_b, KvPagingError::Transport { quiescent: false, .. }));
    assert_eq!(
        cache.pool().free(),
        free_before_b - 1,
        "direct Failed{{quiescent:false}} must NEVER release destination page back to PrefixCache"
    );
    assert_eq!(coord2.fences().quarantined_frame_count(), 1);
}


#[test]
fn failed_quiescent_restore_with_live_gpu_consumer_pin_holds_pages_in_pending_cleanup() {
    let family = CpuTestFamily::new(64, 4);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 32 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        ..Default::default()
    });

    // Vault 1 unit.
    let tokens = seq_tokens(500, 64);
    let p = cache
        .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: u64::from(pages[0]) * 4096,
                        bytes: 4096,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, .. } => snapshot_id,
        other => panic!("expected MovedToVault, got {other:?}"),
    };

    // Allocate a destination page and pin it via an open GPU consumer event (777).
    let admitted = cache
        .admit_cold(&family, 64, 64, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    let dst_page = admitted.pages[0];
    let dst_gen = u64::from(cache.pool().generation(dst_page));
    coord
        .fences_mut()
        .pin_step(FramePinSet {
            step_id: 99,
            lane: 0,
            frames: vec![(dst_page, dst_gen)],
            consumer_event: ConsumerEventId(777),
        })
        .unwrap();

    let lease = reserve.lease(64, 64, 1, 256).unwrap();
    assert!(matches!(
        coord
            .admit_returning_restore(
                &mut reserve,
                cache.target_room(),
                &[],
                &lease,
                None,
                false,
                920,
                snap_id,
                vec![(dst_page, dst_gen)],
            )
            .unwrap(),
        RestoreAdmission::Admitted { .. }
    ));
    let free_while_held = cache.pool().free();

    // Cancel restore while GPU consumer event 777 is still open: MUST NOT release `dst_page` yet!
    let cancel_out = coord
        .cancel_restore_with_cache(920, &mut cache, &family, vec![dst_page], &mut vault, 4)
        .unwrap();
    assert_eq!(
        cancel_out,
        CancelOutcome::PendingCleanup { remaining_txs: 1 }
    );
    assert_eq!(cache.pool().free(), free_while_held);
    let rep_still = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
    assert_eq!(rep_still.remaining, 1);
    assert_eq!(cache.pool().free(), free_while_held);

    // Retire GPU consumer event 777 -> `poll_cleanup` now safely releases `dst_page`!
    coord.fences_mut().retire_consumer_event(ConsumerEventId(777));
    let rep_done = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
    assert_eq!(rep_done.drained_clean, 1);
    assert_eq!(rep_done.remaining, 0);
    assert_eq!(rep_done.released_pages, vec![dst_page]);
    assert_eq!(cache.pool().free(), free_while_held + 1);
}


#[test]
fn eviction_poll_budget_exhaustion_retains_tx_in_pending_cleanup_and_retires_cleanly() {
    let family = CpuTestFamily::new(64, 4);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        ..Default::default()
    });

    let tokens = seq_tokens(1, 64);
    let p = cache
        .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    let src_page = p.pages[0];
    let src_gen = u64::from(cache.pool().generation(src_page));
    assert!(cache
        .capture(&family, SnapshotKind::Prompt, &tokens, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    // Delay store ticket by 12 drives (> default 8 polls): with poll budget = 1, the store MUST
    // park on `ActiveEviction { inflight_tx: Some(_) }` and return `InProgress` (NOT roll back!).
    // Then explicit cancellation (`cancel_active_eviction`) with poll budget = 1 reports
    // `PendingCleanup` (never `DrainedClean`) while keeping source frame pinned & vault slot held!
    vault.push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 12,
    });
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_reqs = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange {
                addr: 0,
                bytes: 4096,
            }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };
    let out = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 1)
        .unwrap();

    assert!(
        matches!(
            out,
            EvictOutcome::InProgress {
                units_moved_this_step: 0,
                units_moved_total: 0,
                total_units: 1,
                ..
            }
        ),
        "delayed store exceeding per-step poll budget MUST park and return InProgress, got {out:?}"
    );
    assert!(
        coord
            .active_eviction()
            .is_some_and(|a| a.inflight_tx.is_some()),
        "in-flight eviction tx must be parked on ActiveEviction"
    );
    assert_eq!(coord.accounting().vault_writes_submitted, 1);
    assert_eq!(coord.pending_cleanup_count(), 0);
    assert_eq!(
        cache.retained_entry_count(),
        1,
        "source snapshot must remain valid on card"
    );
    assert!(
        !coord.fences().is_recyclable(src_page, src_gen),
        "source frame transport pin must remain live while parked store tx is in flight"
    );
    assert_eq!(
        vault.vault_free_slots(0).unwrap(),
        1,
        "vault slot stays reserved while parked store tx is in flight"
    );

    // Resuming with poll budget = 1 advances the SAME parked tx (no resubmit / no restart from 0!).
    let out2 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 1)
        .unwrap();
    assert!(matches!(out2, EvictOutcome::InProgress { .. }));
    assert_eq!(
        coord.accounting().vault_writes_submitted,
        1,
        "resuming parked store MUST NOT resubmit or restart from unit 0"
    );

    // Explicit cancellation while delayed store is still in flight MUST report PendingCleanup!
    let cancel_out = coord.cancel_active_eviction(&mut vault, 1).unwrap();
    assert!(
        matches!(cancel_out, CancelOutcome::PendingCleanup { remaining_txs: 1 }),
        "cancelling unfinished store MUST report PendingCleanup (never quarantined: false), got {cancel_out:?}"
    );
    assert_eq!(coord.pending_cleanup_count(), 1);
    assert!(
        !coord.fences().is_recyclable(src_page, src_gen),
        "source frame transport pin must remain live while tx drains in pending_cleanup"
    );
    assert_eq!(
        vault.vault_free_slots(0).unwrap(),
        1,
        "vault slot stays reserved until pending leg finishes draining"
    );

    // Poll cleanup until the delayed store ticket drains cleanly -> pin & slot both released!
    for _ in 0..16 {
        let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
        if rep.remaining == 0 {
            assert_eq!(rep.drained_clean, 1);
            break;
        }
    }
    assert_eq!(coord.pending_cleanup_count(), 0);
    assert!(coord.fences().is_recyclable(src_page, src_gen));
    assert_eq!(vault.vault_free_slots(0).unwrap(), 2);

    // Also verify a delayed store (> 8 polls, e.g. 12 drives with poll budget = 8) parks on tick 1
    // and completes cleanly on tick 2 without restarting or resubmitting!
    vault.push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 12,
    });
    let writes_before = coord.accounting().vault_writes_submitted;
    let tick1 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(tick1, EvictOutcome::InProgress { .. }));
    assert!(coord.active_eviction().is_some_and(|a| a.inflight_tx.is_some()));
    assert_eq!(coord.accounting().vault_writes_submitted, writes_before + 1);
    let tick2 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(
        matches!(tick2, EvictOutcome::MovedToVault { units_moved: 1, .. }),
        "tick 2 must complete parked store without restarting, got {tick2:?}"
    );
    assert_eq!(
        coord.accounting().vault_writes_submitted,
        writes_before + 1,
        "completed multi-tick delayed store must submit exactly once"
    );
    assert_eq!(cache.retained_entry_count(), 0);
    assert_eq!(coord.vaulted_snapshots().len(), 1);
}


#[test]
fn evict_inactive_snapshot_bounded_by_max_evict_units_per_step_and_cancellable() {
    let family = CpuTestFamily::new(64, 10);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 2,
        max_evict_units_per_step: 2, // strictly at most 2 units per step!
    });

    // Capture a 5-unit (320-token) snapshot.
    let tokens = seq_tokens(1000, 320);
    let p = cache
        .admit(&family, &tokens, 320, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_reqs = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange {
                addr: 0,
                bytes: 4096,
            }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // Call 1: processes at most 2 units -> `InProgress`, card snapshot NOT evicted yet!
    let s1 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(
        s1,
        EvictOutcome::InProgress {
            units_moved_this_step: 2,
            units_moved_total: 2,
            total_units: 5,
            ..
        }
    ));
    assert_eq!(cache.retained_entry_count(), 1);
    assert!(coord.vaulted_snapshots().is_empty(), "partial snapshot must not be published");
    assert_eq!(vault.vault_free_slots(0).unwrap(), 6);

    // Call 2: processes next 2 units -> `InProgress` (4 of 5).
    let s2 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(
        s2,
        EvictOutcome::InProgress {
            units_moved_this_step: 2,
            units_moved_total: 4,
            total_units: 5,
            ..
        }
    ));
    assert_eq!(vault.vault_free_slots(0).unwrap(), 4);

    // Call 3: processes final 1 unit -> atomically publishes snapshot & evicts from card!
    let s3 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(
        s3,
        EvictOutcome::MovedToVault {
            units_moved: 5,
            ..
        }
    ));
    assert_eq!(cache.retained_entry_count(), 0);
    assert_eq!(cache.pool().free(), 10);
    assert_eq!(coord.vaulted_snapshots().len(), 1);
    assert_eq!(vault.vault_free_slots(0).unwrap(), 3);

    // Mid-eviction cancellation cleans up earlier moved units without leaking vault slots!
    let tokens2 = seq_tokens(2000, 192); // 3 units
    let p2 = cache
        .admit(&family, &tokens2, 192, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens2, &p2, After::default())
        .unwrap());
    cache.release(&family, &p2.pages).unwrap();
    let s_part = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(
        s_part,
        EvictOutcome::InProgress {
            units_moved_this_step: 2,
            total_units: 3,
            ..
        }
    ));
    assert_eq!(vault.vault_free_slots(0).unwrap(), 1);
    assert_eq!(
        coord.cancel_active_eviction(&mut vault, 4).unwrap(),
        CancelOutcome::DrainedClean
    );
    assert!(coord.active_eviction().is_none());
    assert_eq!(
        vault.vault_free_slots(0).unwrap(),
        3,
        "cancelled active eviction must release already-moved units cleanly"
    );
    assert_eq!(
        cache.retained_entry_count(),
        1,
        "card snapshot remains valid after mid-eviction cancellation"
    );
}


#[test]
fn partial_multi_unit_restore_failure_invalidates_snapshot_and_reclaims_slots_safely() {
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let lease = reserve.lease(128, 64, 1, 512).unwrap();

    let mut vault2 = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut fences2 = FrameFenceTracker::new();
    let mut coord2 = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1,
        max_evict_units_per_step: 4,
    });
    let mut units2 = Vec::new();
    for u in 0..2usize {
        dev_mem.lock().unwrap()[u * 4096..(u + 1) * 4096].fill(0x20 + u as u8);
        let leg_specs = [tx::StoreLegSpec {
            vault_id: 0,
            owner_rank: 0,
            format_tag: 1,
            subpage_rows: 64,
        }];
        let mut stx = MigrationTx::reserve_store(
            u as u64 + 10,
            64,
            64,
            vec![(u as u32, 1)],
            &leg_specs,
            Vec::new(),
            &mut vault2,
            &mut fences2,
        )
        .unwrap();
        stx.submit_store(
            &[VaultStoreReq {
                vault_id: 0,
                slot: stx.legs[0].slot,
                generation: stx.legs[0].generation,
                bank_ranges: vec![DeviceRange {
                    addr: (u * 4096) as u64,
                    bytes: 4096,
                }],
                producer_ready_token: 0,
                device_id: 0,
            }],
            &mut vault2,
        )
        .unwrap();
        stx.poll(&mut vault2, &mut fences2).unwrap();
        units2.push(VaultedUnit {
            logical_unit_idx: u,
            native_unit_rows: 64,
            tier: BackingTier::HostDdr5,
            legs: vec![VaultSlotBinding {
                vault_id: 0,
                owner_rank: 0,
                format_tag: 1,
                slot: stx.legs[0].slot,
                generation: stx.legs[0].generation,
                subpage_rows: 64,
            }],
        });
    }
    let snap2 = coord2
        .record_vaulted_snapshot(VaultedSnapshot {
            shared_prefix: None,
            snapshot_id: 43,
            kind: SnapshotKind::Turn,
            last_use: 1,
            tokens: seq_tokens(1, 128),
            tier: BackingTier::HostDdr5,
            units: units2,
            pinned_by_restore: false,
        })
        .unwrap();
    assert!(matches!(
        coord2
            .admit_returning_restore(
                &mut reserve,
                cuteafd_engine::reserve::Room::uniform(8),
                &[],
                &lease,
                None,
                false,
                402,
                snap2,
                vec![(6, 1), (7, 1)],
            )
            .unwrap(),
        RestoreAdmission::Admitted { .. }
    ));

    let mk_fetch = |_unit_idx: usize, frames: &[(u32, u64)], legs: &[ComponentLeg]| {
        vec![VaultFetchReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            dst_ranges: vec![(
                0,
                DeviceRange {
                    addr: u64::from(frames[0].0) * 4096,
                    bytes: 4096,
                },
            )],
            device_id: 0,
        }]
    };

    // Step 1: unit 0 succeeds! Vault slots remain reserved until full commit.
    assert_eq!(
        coord2
            .step_restore_nonblocking(402, &mut vault2, mk_fetch)
            .unwrap(),
        RestoreState::Restoring
    );
    assert_eq!(coord2.restoring_conversations()[&402].restored_units, 1);
    assert_eq!(
        vault2.vault_free_slots(0).unwrap(),
        2,
        "vault slots held until ALL units commit"
    );

    // Step 2: unit 1 fails quiescently!
    vault2.push_fault(HostVaultFault::FailNextTicket {
        vault_id: 0,
        after_drives: 0,
        quiescent: true,
        reason: "injected unit-1 fetch failure".into(),
    });
    let st2 = coord2
        .step_restore_nonblocking(402, &mut vault2, mk_fetch)
        .unwrap();
    assert!(matches!(
        st2,
        RestoreState::Failed {
            quiescent: true,
            ..
        }
    ));

    // Snapshot MUST be invalidated and ALL vault slots cleanly reclaimed (zero leaks, zero
    // possibility of a subsequent restore reading freed/reused slots!).
    assert!(
        !coord2.vaulted_snapshots().contains_key(&snap2),
        "partial multi-unit restore failure MUST invalidate snapshot"
    );
    assert_eq!(
        vault2.vault_free_slots(0).unwrap(),
        4,
        "all vault slots must be cleanly reclaimed on partial failure"
    );
    // Subsequent restore attempt for `snap2` MUST fail cleanly!
    let retry_err = coord2
        .admit_returning_restore(
            &mut reserve,
            cuteafd_engine::reserve::Room::uniform(8),
            &[],
            &lease,
            None,
            false,
            403,
            snap2,
            vec![(6, 2), (7, 2)],
        )
        .unwrap_err();
    assert!(matches!(retry_err, KvPagingError::Rejected(_)));
}


#[test]
fn restore_uses_explicit_pages_per_unit_stride_with_extra_frontier_pages_no_shift() {
    // 1. 256-token native units on 64-token cache pages (`pages_per_unit = 4`):
    //    2 vaulted units (8 pages) restored into 10 destination frames (2 extra frontier/output
    //    pages!). Old formula `10 / 2 = 5` shifted unit 1 to frame 5 instead of frame 4!
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 256 << 10]));
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut fences = FrameFenceTracker::new();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 256,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // Seal 2 complete 256-tok units (4x64-tok legs each) with unique byte patterns per 64-tok page!
    let mut units = Vec::new();
    for u in 0..2usize {
        let leg_specs = [
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
            tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        ];
        let src_frames: Vec<(u32, u64)> = (0..4).map(|k| ((u * 4 + k) as u32, 1)).collect();
        for k in 0..4usize {
            let page = u * 4 + k;
            dev_mem.lock().unwrap()[page * 4096..(page + 1) * 4096].fill(0x40 + page as u8);
        }
        let mut stx = MigrationTx::reserve_store(
            u as u64 + 1,
            256,
            256,
            src_frames,
            &leg_specs,
            Vec::new(),
            &mut vault,
            &mut fences,
        )
        .unwrap();
        let reqs: Vec<VaultStoreReq> = stx
            .legs
            .iter()
            .enumerate()
            .map(|(k, l)| VaultStoreReq {
                vault_id: l.vault_id,
                slot: l.slot,
                generation: l.generation,
                bank_ranges: vec![DeviceRange {
                    addr: ((u * 4 + k) * 4096) as u64,
                    bytes: 4096,
                }],
                producer_ready_token: 0,
                device_id: 0,
            })
            .collect();
        stx.submit_store(&reqs, &mut vault).unwrap();
        stx.poll(&mut vault, &mut fences).unwrap();
        assert!(stx.is_committed());
        units.push(VaultedUnit {
            logical_unit_idx: u,
            native_unit_rows: 256,
            tier: BackingTier::HostDdr5,
            legs: stx
                .legs
                .iter()
                .map(|l| VaultSlotBinding {
                    vault_id: l.vault_id,
                    owner_rank: l.owner_rank,
                    format_tag: l.format_tag,
                    slot: l.slot,
                    generation: l.generation,
                    subpage_rows: l.subpage_rows,
                })
                .collect(),
        });
    }

    let snap_id = coord
        .record_vaulted_snapshot(VaultedSnapshot {
            shared_prefix: None,
            snapshot_id: 70,
            kind: SnapshotKind::Turn,
            last_use: 1,
            tokens: seq_tokens(1, 512),
            tier: BackingTier::HostDdr5,
            units,
            pinned_by_restore: false,
        })
        .unwrap();

    // Reserve with cache_page_rows = 64 -> pages_per_unit = 256 / 64 = 4!
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), 64);
    let lease = reserve.lease(512, 128, 1, 1024).unwrap();

    // Insufficient destination frames (7 < 2 * 4 = 8) MUST be rejected before posting any fetch!
    let too_few = coord
        .admit_returning_restore(
            &mut reserve,
            cuteafd_engine::reserve::Room::uniform(12),
            &[],
            &lease,
            None,
            false,
            700,
            snap_id,
            (10..17).map(|f| (f, 1)).collect(),
        )
        .unwrap_err();
    assert!(matches!(too_few, KvPagingError::InvalidConfig(_)));
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);

    // Allocate 10 destination frames (pages 10..20): 8 vaulted pages + 2 EXTRA frontier pages!
    let dst_frames: Vec<(u32, u64)> = (10..20).map(|f| (f, 1)).collect();
    // Sentinel-fill all 10 destination pages with 0xEE so we verify extra frontier pages stay untouched!
    dev_mem.lock().unwrap()[10 * 4096..20 * 4096].fill(0xEE);

    assert!(matches!(
        coord
            .admit_returning_restore(
                &mut reserve,
                cuteafd_engine::reserve::Room::uniform(12),
                &[],
                &lease,
                None,
                false,
                701,
                snap_id,
                dst_frames,
            )
            .unwrap(),
        RestoreAdmission::Admitted { .. }
    ));

    // Two four-page units are staged. An unrelated occupied unit stays hot.
    let staged = coord.refresh_accounting(3).unwrap();
    assert_eq!((staged.hot_card_units, staged.exclusive_vault_units), (1, 2));
    assert_eq!(staged.total_unique_tokens, 3 * 256);
    assert!(matches!(coord.refresh_accounting(1), Err(KvPagingError::InvalidConfig(_))));
    assert_eq!(coord.accounting(), staged, "underflow must leave the last valid counts intact");

    let mut observed_frame_slices: Vec<(usize, Vec<u32>)> = Vec::new();
    let state = coord
        .step_restore_nonblocking(701, &mut vault, |unit_idx, frames, legs| {
            observed_frame_slices.push((unit_idx, frames.iter().map(|&(f, _)| f).collect()));
            assert_eq!(frames.len(), 4, "each 256-tok unit must map to exactly 4 64-tok pages");
            legs.iter()
                .enumerate()
                .map(|(k, l)| VaultFetchReq {
                    vault_id: l.vault_id,
                    slot: l.slot,
                    generation: l.generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[k].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                })
                .collect()
        })
        .unwrap();
    assert_eq!(state, RestoreState::Ready);
    let ready = coord.refresh_accounting(3).unwrap();
    assert_eq!((ready.hot_card_units, ready.exclusive_vault_units), (3, 0));
    assert_eq!(ready.total_unique_tokens, staged.total_unique_tokens);
    assert_eq!(
        observed_frame_slices,
        vec![(0, vec![10, 11, 12, 13]), (1, vec![14, 15, 16, 17])]
    );

    let mem = dev_mem.lock().unwrap();
    for logical_page in 0..8usize {
        let dst = (10 + logical_page) * 4096;
        assert!(
            mem[dst..dst + 4096]
                .iter()
                .all(|&b| b == 0x40 + logical_page as u8),
            "page {logical_page} must land at exact frame {} without shifting",
            10 + logical_page
        );
    }
    // Extra frontier pages 18 and 19 MUST remain completely untouched (0xEE)!
    assert!(mem[18 * 4096..20 * 4096].iter().all(|&b| b == 0xEE));
}


#[test]
fn restore_admission_rejects_duplicate_conversation_id_and_concurrent_snapshot_pin() {
    let family = CpuTestFamily::new(64, 8);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        ..Default::default()
    });

    for id in [1u64, 2] {
        coord
            .record_vaulted_snapshot(VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: id,
                kind: SnapshotKind::Turn,
                last_use: id,
                tokens: seq_tokens(id as u32 * 100, 64),
                tier: BackingTier::HostDdr5,
                units: vec![VaultedUnit {
                    logical_unit_idx: 0,
                    native_unit_rows: 64,
                    tier: BackingTier::HostDdr5,
                    legs: vec![VaultSlotBinding {
                        vault_id: 0,
                        owner_rank: 0,
                        format_tag: 1,
                        slot: id as u32 - 1,
                        generation: 1,
                        subpage_rows: 64,
                    }],
                }],
                pinned_by_restore: false,
            })
            .unwrap();
    }

    let lease = reserve.lease(64, 64, 1, 512).unwrap();
    let room = cache.target_room();
    assert!(matches!(
        coord
            .admit_returning_restore(
                &mut reserve,
                room,
                &[],
                &lease,
                None,
                false,
                501,
                1,
                vec![(0, 1)],
            )
            .unwrap(),
        RestoreAdmission::Admitted { .. }
    ));

    // 1. Duplicate `conversation_id` (501) on a different snapshot (2): MUST be rejected BEFORE
    //    touching `KvReserve` or setting pin on snapshot 2!
    let waits_before = reserve.stats().admission_waits;
    let dup_conv = coord
        .admit_returning_restore(
            &mut reserve,
            room,
            &[],
            &lease,
            None,
            false,
            501,
            2,
            vec![(1, 1)],
        )
        .unwrap_err();
    assert!(matches!(dup_conv, KvPagingError::Rejected(_)));
    assert_eq!(reserve.stats().admission_waits, waits_before);
    assert!(!coord.vaulted_snapshots()[&2].pinned_by_restore);

    // 2. Concurrent restore of the SAME `snapshot_id` (1) with a new conversation (502):
    //    MUST be rejected BEFORE touching `KvReserve`!
    let dup_snap = coord
        .admit_returning_restore(
            &mut reserve,
            room,
            &[],
            &lease,
            None,
            false,
            502,
            1,
            vec![(2, 1)],
        )
        .unwrap_err();
    assert!(matches!(dup_snap, KvPagingError::Rejected(_)));
    assert!(!coord.restoring_conversations().contains_key(&502));

    // 3. Same checks enforced in `restore_then_fork_step` BEFORE touching `KvReserve` or `PrefixCache`!
    let free_before = cache.pool().free();
    let fork_dup_conv = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            501,
            2,
            64,
            128,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_, _, _| Vec::new(),
            4,
        )
        .unwrap_err();
    assert!(matches!(fork_dup_conv, KvPagingError::Rejected(_)));
    assert_eq!(cache.pool().free(), free_before);
    assert!(!coord.vaulted_snapshots()[&2].pinned_by_restore);

    let fork_dup_snap = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            503,
            1,
            64,
            128,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_, _, _| Vec::new(),
            4,
        )
        .unwrap_err();
    assert!(matches!(fork_dup_snap, KvPagingError::Rejected(_)));
    assert_eq!(cache.pool().free(), free_before);
    assert!(!coord.restoring_conversations().contains_key(&503));
}


#[test]
fn evict_two_inactive_snapshots_sharing_prefix_drops_older_cleanly_then_vaults_sole_owner() {
    let family = CpuTestFamily::new(64, 6);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault =
        HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // S1: 128 tokens (2 pages), inactive.
    let s1_tokens = seq_tokens(100, 128);
    let p1 = cache
        .admit(&family, &s1_tokens, 128, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert!(cache
        .capture(&family, SnapshotKind::Prompt, &s1_tokens, &p1, After::default())
        .unwrap());
    cache.release(&family, &p1.pages).unwrap();

    // S2: 192 tokens (3 pages), forked from S1 (shares pages [p0, p1] with S1!), also inactive.
    let mut s2_tokens = s1_tokens.clone();
    s2_tokens.extend_from_slice(&seq_tokens(500, 64));
    let p2 = cache
        .admit(&family, &s2_tokens, 192, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    assert_eq!(&p2.pages[..2], &p1.pages[..2], "S2 must share S1's prefix pages");
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &s2_tokens, &p2, After::default())
        .unwrap());
    cache.release(&family, &p2.pages).unwrap();

    // Verify S1's pages have refcount 2 (shared between S1 and S2).
    assert_eq!(cache.pool().refs(p1.pages[0]), 2);
    assert_eq!(cache.pool().refs(p1.pages[1]), 2);
    assert_eq!(cache.pool().refs(p2.pages[2]), 1);
    assert_eq!(cache.pool().free(), 3);

    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_reqs = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // 1. First eviction picks S1 (LRU): because S1's pages are shared with S2, MUST drop S1
    //    cleanly with ZERO vault copies while keeping S2's 3 card pages intact!
    let ev1 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(ev1, EvictOutcome::DroppedCleanly { .. }));
    assert!(coord.vaulted_snapshots().is_empty(), "shared pages must NOT be duplicated in vault");
    assert_eq!(vault.total_writes_submitted, 0);
    assert_eq!(cache.pool().refs(p2.pages[0]), 1, "S2 still validly holds shared page 0");
    assert_eq!(cache.pool().refs(p2.pages[1]), 1, "S2 still validly holds shared page 1");
    assert_eq!(cache.pool().refs(p2.pages[2]), 1);
    assert_eq!(cache.pool().free(), 3);

    // 2. Second eviction picks S2: S2 is now SOLE owner of all 3 pages -> moves all 3 units
    //    exclusively to vault and frees ALL 3 card pages!
    let ev2 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_reqs, 8)
        .unwrap();
    assert!(matches!(ev2, EvictOutcome::MovedToVault { units_moved: 3, .. }));
    assert_eq!(cache.pool().free(), 6, "all 3 card pages freed after sole owner vaulted");
    let acc = coord.refresh_accounting(0).unwrap();
    assert_eq!(acc.hot_card_units, 0);
    assert_eq!(acc.exclusive_vault_units, 3);
    assert_eq!(acc.total_unique_tokens, 192);
}


#[test]
fn coordinator_with_spark_prefix_vault_and_remote_arena_engine_end_to_end() -> anyhow::Result<()> {
    run_spark_snapshot_read(SparkReadCase::Restore)?;
    run_spark_snapshot_read(SparkReadCase::RestoreBms)
}

#[test]
fn leased_spark_record_failure_recycles_only_after_proven_drain() -> anyhow::Result<()> {
    run_spark_snapshot_read(SparkReadCase::Failed { unproven: false })?;
    run_spark_snapshot_read(SparkReadCase::Failed { unproven: true })
}

#[test]
fn abandoned_spark_record_read_denies_reuse_eviction_and_restore() -> anyhow::Result<()> {
    run_spark_snapshot_read(SparkReadCase::DropPending)?;
    run_spark_snapshot_read(SparkReadCase::DropVisible)
}

#[derive(Clone, Copy)]
enum SparkReadCase {
    Restore,
    RestoreBms,
    Failed { unproven: bool },
    DropPending,
    DropVisible,
}

fn run_spark_snapshot_read(case: SparkReadCase) -> anyhow::Result<()> {
    // Real end-to-end integration proving ZERO `&mut PrefixCache` borrow conflict when
    // `KvTierCoordinator` operates directly on a `PrefixCache<RemoteArenaCopyEngine>` via
    // `SparkPrefixVault`!
    const DEV_BASE: u64 = 0x5500_0000;
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let mut producer = ProducerReady::new(device)?;
    producer.record(&stream)?;
    let producers = [producer];

    let latent_page = if matches!(case, SparkReadCase::RestoreBms) {
        FamilyKvTierSpec::glm54_bms("i4m", BmsPageLayout::new(64, 416, 272), 0).components[0].page
    } else {
        plain_page(64, 656)
    };
    let index_page = plain_page(64, 132);  //  8,448 B
    let latent_bytes = latent_page.page_bytes as usize;
    let index_bytes = index_page.page_bytes as usize;
    let page_stride = latent_bytes + index_bytes; // 50,432 B per card page

    let dev_buf_bytes = (8 * page_stride).div_ceil(4096) * 4096;
    let (mut engine, shared, failures) = make_mock_cluster_with_retained(
        2,
        16 << 20,
        &[(DEV_BASE, dev_buf_bytes, 0, true)],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    engine.set_owner_landing_verified_for_test(true);
    static PORT_SEQ: AtomicU64 = AtomicU64::new(100);
    let nic = format!("test-spark-coord-e2e-{}", PORT_SEQ.fetch_add(1, Ordering::Relaxed));
    for r in 0..2 {
        engine.rank_engine_mut(r).backend_mut().set_rdma_port(&nic, 1);
    }

    let layouts = [
        KvVaultLayout::new(4, 1, latent_page, 2)?,
        KvVaultLayout::new(4, 1, index_page, 2)?,
    ];
    let mut registry = SparkVaultRegistry::reserve_on_engine(
        &mut engine,
        &layouts,
        VaultLimits {
            tickets: 4,
            ops_per_ticket: 32,
            timeout: Duration::from_secs(2),
        },
    )?;

    // Place `RemoteArenaCopyEngine` INSIDE `PrefixCache` (zero SlabPool bytes, entries enabled).
    let family = CpuTestFamily::new(64, 6);
    let mut cache = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        Some((
            cuteafd_hostcache::config::Config {
                bytes: 0,
                ..Default::default()
            },
            engine,
        )),
    )?;
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 384).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::Spark,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // Capture a 2-unit (128-token) snapshot and write distinct device bytes per page!
    let tokens = seq_tokens(777, 128);
    let p = cache
        .admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages })?
        .placement;
    let p0_latent: Vec<u8> = (0..latent_bytes).map(|i| (i * 7 + 1) as u8).collect();
    let p0_index: Vec<u8> = (0..index_bytes).map(|i| (i * 11 + 2) as u8).collect();
    let p1_latent: Vec<u8> = (0..latent_bytes).map(|i| (i * 13 + 3) as u8).collect();
    let p1_index: Vec<u8> = (0..index_bytes).map(|i| (i * 17 + 4) as u8).collect();
    shared.write(0, p.pages[0] as usize * page_stride, &p0_latent);
    shared.write(0, p.pages[0] as usize * page_stride + latent_bytes, &p0_index);
    shared.write(0, p.pages[1] as usize * page_stride, &p1_latent);
    shared.write(0, p.pages[1] as usize * page_stride + latent_bytes, &p1_index);
    assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
    cache.release(&family, &p.pages)?;

    // Construct borrow-split `SparkPrefixVault` (holds ZERO borrow of `cache`!) and run BOTH
    // eviction AND `restore_then_fork_step` through `KvTierCoordinator`!
    let mut spark_vault = SparkPrefixVault::new(&mut registry, &producers);
    let leg_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];
    let snap_id = match coord.evict_inactive_snapshot_to_vault(
        &mut cache,
        &family,
        &mut spark_vault,
        None,
        &leg_specs,
        |pages, legs| {
            let base = DEV_BASE + (pages[0] as usize * page_stride) as u64;
            vec![
                VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: base, bytes: latent_bytes }],
                    producer_ready_token: 0,
                    device_id: 0,
                },
                VaultStoreReq {
                    vault_id: legs[1].vault_id,
                    slot: legs[1].slot,
                    generation: legs[1].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: base + latent_bytes as u64,
                        bytes: index_bytes,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                },
            ]
        },
        64,
    )? {
        EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
        other => panic!("expected MovedToVault(2), got {other:?}"),
    };
    assert_eq!(cache.pool().free(), 6);
    assert_eq!(spark_vault.registry().vault_free_slots(0)?, 2);
    assert_eq!(spark_vault.registry().vault_free_slots(1)?, 2);

    // Zero all device pages so restore must genuinely fetch from the `#1519` Spark vaults!
    shared.write(0, 0, &vec![0u8; 6 * page_stride]);

    // Two step selections over the committed directory. Staging lives beyond
    // all six hot frames. Never make a partial chunk visible to a consumer.
    use records::{RecordRead, RecordScratch, RecordSelection};
    let saved = coord.vaulted_snapshots()[&snap_id].clone();
    let selection = |i: usize, rows: &'static [u64]| RecordSelection {
        logical_unit: saved.units[i].logical_unit_idx,
        binding: saved.units[i].legs[0],
        bank: 0,
        rows,
    };
    let selections = [selection(1, &[63, 0, 63]), selection(0, &[7])];
    let width = latent_page.record_bytes as usize;
    let staging = DeviceRange {
        addr: DEV_BASE + (6 * page_stride) as u64,
        bytes: 4 * width + latent_page.bms.map_or(0, |b| 3 * b.header),
    };
    let mut scratch = RecordScratch::new(0, leg_specs[0], latent_page, staging, 4);
    let event = ConsumerEventId(123);
    let rank = layouts[0].bank_location(u64::from(selections[0].binding.slot), 0)?.0;
    if let SparkReadCase::Failed { unproven } = case {
        use cuteafd_transport::remote_arena::MockFault;
        let backend = cache.host_engine_mut().unwrap().rank_engine_mut(rank).backend_mut();
        for qp_idx in 0..4 {
            backend.push_fault(MockFault::PartialPost { qp_idx, posted: 1 });
            if unproven {
                backend.push_fault(MockFault::FailDrainQp { qp_idx });
            }
        }
        {
            let mut read = RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut scratch, &selections, event)?;
            assert_eq!(read.poll(&mut cache)?, None);
            assert!(matches!(read.poll(&mut cache),
                Err(KvPagingError::Transport { quiescent, .. }) if quiescent != unproven));
            assert!(read.retire(event).is_err());
        }
        assert_eq!(scratch.available(), !unproven);
        assert_eq!(coord.fences().is_buffer_quarantined(staging.addr), unproven);
        assert_eq!(coord.vaulted_snapshots()[&snap_id].pinned_by_restore, unproven);
        assert!(!spark_vault.registry().health().is_active());
        return Ok(());
    }
    // No ticket or consumer exists before the first poll. Drop releases both pins.
    drop(RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut scratch, &selections, event)?);
    assert!(scratch.available());
    assert_eq!(coord.vaulted_snapshots()[&snap_id], saved);
    assert!(!coord.fences().is_buffer_quarantined(staging.addr));

    if matches!(case, SparkReadCase::DropPending | SparkReadCase::DropVisible) {
        {
            let mut read = RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut scratch, &selections, event)?;
            if matches!(case, SparkReadCase::DropPending) {
                cache.host_engine_mut().unwrap().rank_engine_mut(rank).backend_mut().auto_execute_on_post = false;
                assert_eq!(read.poll(&mut cache)?, None);
                assert_eq!(read.poll(&mut cache)?, None);
                assert!(cache.host_engine_mut().unwrap().rank_engine(rank).in_flight_read_bytes() > 0);
            } else {
                let mut result = None;
                for _ in 0..64 {
                    result = read.poll(&mut cache)?;
                    if result.is_some() { break; }
                }
                assert_eq!(result, Some(staging));
            }
        }
        assert!(!scratch.available());
        assert!(coord.fences().is_buffer_quarantined(staging.addr));
        assert!(coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
        // Fresh token at the same address must fail before attempting another snapshot pin.
        let mut alias = RecordScratch::new(0, leg_specs[0], latent_page, staging, 4);
        assert!(matches!(
            RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut alias, &selections, event),
            Err(KvPagingError::Rejected(reason)) if reason.contains("unavailable")
        ));
        assert_eq!(spark_vault.with_vault(&mut cache, |v| coord.drop_lru_vault_snapshot(v))?, None);
        let lease = reserve.lease(128, 64, 1, 384).unwrap();
        assert!(matches!(
            coord.admit_returning_restore(&mut reserve, cache.target_room(), &[], &lease, None,
                false, 888, snap_id, vec![(0, 1), (1, 1)]),
            Err(KvPagingError::Rejected(reason)) if reason.contains("already pinned")
        ));
        assert_eq!(spark_vault.registry().vault_free_slots(0)?, 2);
        assert_eq!(spark_vault.registry().vault_free_slots(1)?, 2);
        return Ok(());
    }

    let mut stale = selections;
    stale[1].binding.generation += 1;
    assert!(RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut scratch, &stale, event).is_err());

    let mut short = staging;
    short.bytes -= 1;
    let mut invalid = selections;
    invalid[1].rows = &[64];
    let mut bad_bank = selections;
    bad_bank[1].bank = layouts[0].group_banks();
    for (device, requests, range) in [
        (1, &selections, staging), (0, &invalid, staging), (0, &selections, short), (0, &bad_bank, staging),
    ] {
        let mut rejected = RecordScratch::new(device, leg_specs[0], latent_page, range, 4);
        {
            let mut read = RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut rejected, requests, event)?;
            // Even malformed later chunks are rejected before posting chunk zero.
            assert!(matches!(read.poll(&mut cache), Err(KvPagingError::Rejected(_))));
            assert!(read.poll(&mut cache).is_err());
        }
        assert!(rejected.available());
        assert_eq!(coord.vaulted_snapshots()[&snap_id], saved);
    }

    {
        let mut read = RecordRead::begin(&mut coord, &mut spark_vault, snap_id, &mut scratch, &selections, event)?;
        assert!(read.retire(event).is_err());
        cache.host_engine_mut().unwrap().rank_engine_mut(rank).backend_mut().auto_execute_on_post = false;
        assert_eq!(read.poll(&mut cache)?, None);
        for _ in 0..3 {
            assert_eq!(read.poll(&mut cache)?, None);
            assert!(read.retire(event).is_err());
            assert!(cache.host_engine_mut().unwrap().rank_engine(rank).in_flight_read_bytes() > 0);
        }
        let backend = cache.host_engine_mut().unwrap().rank_engine_mut(rank).backend_mut();
        for qp in 0..4 {
            backend.complete_qp(qp, false);
        }
        backend.auto_execute_on_post = true;
        let mut ready = None;
        for _ in 0..64 {
            ready = read.poll(&mut cache)?;
            if ready.is_some() { break; }
        }
        assert_eq!(ready, Some(staging));
        assert_eq!(read.poll(&mut cache)?, ready);
        let mut expected = Vec::new();
        for (source, rows, blocks) in [
            (&p1_latent, &[63, 0, 63][..], &[0, 3][..]),
            (&p0_latent, &[7][..], &[0][..]),
        ] {
            for &row in rows {
                expected.extend_from_slice(&source[row * width..(row + 1) * width]);
            }
            if let Some(bms) = latent_page.bms {
                for &block in blocks {
                    let offset = bms.header_offset(block);
                    expected.extend_from_slice(&source[offset..offset + bms.header]);
                }
            }
        }
        assert_eq!(shared.read(0, 6 * page_stride, staging.bytes), expected);
        assert!(read.retire(ConsumerEventId(124)).is_err());
        read.retire(event)?;
        assert!(read.retire(event).is_err());
        assert!(read.poll(&mut cache).is_err());
    }
    assert!(scratch.available());
    assert_eq!(coord.vaulted_snapshots()[&snap_id], saved);
    assert_eq!(cache.pool().free(), 6);
    assert_eq!(spark_vault.registry().vault_free_slots(0)?, 2);
    assert!(!cache.host_engine_mut().unwrap().has_pending_vault_work());

    let lease = reserve.lease(128, 64, 1, 384).unwrap();
    let forked = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            888,
            snap_id,
            128,
            192,
            &mut spark_vault,
            |pages| CpuPlacement { pages },
            |_u, frames, legs| {
                let base = DEV_BASE + (frames[0].0 as usize * page_stride) as u64;
                vec![
                    VaultFetchReq {
                        vault_id: legs[0].vault_id,
                        slot: legs[0].slot,
                        generation: legs[0].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: base, bytes: latent_bytes })],
                        device_id: 0,
                    },
                    VaultFetchReq {
                        vault_id: legs[1].vault_id,
                        slot: legs[1].slot,
                        generation: legs[1].generation,
                        dst_ranges: vec![(
                            0,
                            DeviceRange {
                                addr: base + latent_bytes as u64,
                                bytes: index_bytes,
                            },
                        )],
                        device_id: 0,
                    },
                ]
            },
            64,
        )?
        .expect("Spark restore_then_fork_step must succeed");

    assert_eq!(forked.len(), 3);
    assert_eq!(spark_vault.registry().vault_free_slots(0)?, 4, "all Spark vault slots freed");
    assert_eq!(spark_vault.registry().vault_free_slots(1)?, 4);
    assert!(coord.vaulted_snapshots().is_empty());

    let r0 = forked[0] as usize * page_stride;
    let r1 = forked[1] as usize * page_stride;
    assert_eq!(shared.read(0, r0, latent_bytes), p0_latent);
    assert_eq!(shared.read(0, r0 + latent_bytes, index_bytes), p0_index);
    assert_eq!(shared.read(0, r1, latent_bytes), p1_latent);
    assert_eq!(shared.read(0, r1 + latent_bytes, index_bytes), p1_index);
    cache.release(&family, &forked)?;
    assert!(failures.lock().unwrap().is_empty());
    Ok(())
}


#[test]
fn fork_step_rejects_stale_frontier_past_truncated_vaulted_prefix_and_accepts_truncated_frontier() {
    let family = CpuTestFamily::new(64, 8).with_commit_point(150);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            min_tokens: 64,
            mark_slots: 0,
            keep_logits: false,
        },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        ..Default::default()
    });

    // Capture a 150-token snapshot (2 complete 64-tok units + 22-tok partial tail!).
    let tokens_150 = seq_tokens(900, 150);
    let p = cache
        .admit(&family, &tokens_150, 192, false, |pages| CpuPlacement { pages })
        .unwrap()
        .placement;
    {
        let mut mem = dev_mem.lock().unwrap();
        mem[p.pages[0] as usize * 4096..(p.pages[0] as usize + 1) * 4096].fill(0x31);
        mem[p.pages[1] as usize * 4096..(p.pages[1] as usize + 1) * 4096].fill(0x32);
    }
    assert!(cache
        .capture(&family, SnapshotKind::Turn, &tokens_150, &p, After::default())
        .unwrap());
    cache.release(&family, &p.pages).unwrap();

    // Evict to vault: truncates partial tail from 150 -> 128 tokens (2 complete units)!
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange {
                        addr: u64::from(pages[0]) * 4096,
                        bytes: 4096,
                    }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            16,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
        other => panic!("expected MovedToVault(2), got {other:?}"),
    };
    assert_eq!(coord.vaulted_snapshots()[&snap_id].tokens.len(), 128);
    dev_mem.lock().unwrap()[..8 * 4096].fill(0);

    // 1. Stale pre-truncation `frontier = 150 > 128` MUST be rejected fail-closed BEFORE touching
    //    `KvReserve` or `PrefixCache` (never forking uninitialized tail rows 128..150!).
    let lease = reserve.lease(128, 64, 1, 512).unwrap();
    let stale_err = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            950,
            snap_id,
            150,
            192,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_, _, _| Vec::new(),
            8,
        )
        .unwrap_err();
    assert!(
        matches!(stale_err, KvPagingError::Rejected(_)),
        "frontier past truncated vaulted prefix must fail closed, got {stale_err:?}"
    );
    assert_eq!(cache.pool().free(), 8);
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);

    // 2. Consistent post-truncation `frontier = 128, end = 192` restores exact 128-tok prefix and
    //    forks cleanly so tokens 128..150 are recomputed!
    let forked = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            951,
            snap_id,
            128,
            192,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_u, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(
                        0,
                        DeviceRange {
                            addr: u64::from(frames[0].0) * 4096,
                            bytes: 4096,
                        },
                    )],
                    device_id: 0,
                }]
            },
            16,
        )
        .unwrap()
        .expect("truncated frontier 128 must succeed");
    assert_eq!(forked.len(), 3);
    let mem = dev_mem.lock().unwrap();
    assert!(mem[forked[0] as usize * 4096..(forked[0] as usize + 1) * 4096]
        .iter()
        .all(|&b| b == 0x31));
    assert!(mem[forked[1] as usize * 4096..(forked[1] as usize + 1) * 4096]
        .iter()
        .all(|&b| b == 0x32));
    cache.release(&family, &forked).unwrap();
}


/// Codex #49520 Blocker #2: pending stores queued into `pending_cleanup` hold explicit
/// `PrefixCache` DMA page references so neither (a) forced cache pressure dropping/evicting
/// snapshots nor (b) immediate full-vault retry can recycle source pages while store DMA is live
/// (and non-quiescent failure permanently retains them unrecycled).
#[test]
fn pending_store_in_pending_cleanup_holds_dma_refs_against_cache_pressure_and_full_vault_retry() {
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_store = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // (a1) Forced cache pressure evicts snapshot while store is pending -> source page stays
    //      pinned/non-recyclable until store reaches quiescent completion!
    {
        let family = CpuTestFamily::new(64, 3);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            ..Default::default()
        });

        let tokens = seq_tokens(100, 64);
        let p = cache
            .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        let src_page = p.pages[0];
        let src_gen = cache.pool().generation(src_page);
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();

        vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 5 });
        let ev = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(ev, EvictOutcome::InProgress { .. }));
        assert!(coord.active_eviction().is_some_and(|a| a.inflight_tx.is_some()));
        assert_eq!(cache.pool().refs(src_page), 2, "snapshot + parked store DMA ref");

        // Force cache pressure: evict ALL snapshots via `clear` while store DMA is parked, and try
        // to allocate all 3 pages!
        cache.clear(&family).unwrap();
        assert_eq!(cache.retained_entry_count(), 0);
        assert_eq!(
            cache.pool().refs(src_page),
            1,
            "parked store DMA ref MUST keep source page allocated after snapshot eviction"
        );
        assert_eq!(cache.pool().generation(src_page), src_gen, "generation must not bump");
        assert_eq!(cache.pool().free(), 2, "source page MUST NOT return to RefPagePool free list");
        assert!(
            cache.admit_cold(&family, 192, 192, |pages| CpuPlacement { pages }).is_err(),
            "RefPagePool must not recycle source page while store DMA is live"
        );

        // Next eviction step sees snapshot vanished -> cancels cleanly into `pending_cleanup`
        // while continuing to pin `src_page` until DMA drains!
        let ev_cancel = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(
            ev_cancel,
            EvictOutcome::RolledBack {
                outcome: CancelOutcome::PendingCleanup { remaining_txs: 1 },
                ..
            }
        ));
        assert_eq!(coord.pending_cleanup_held_pages(), vec![src_page]);
        assert_eq!(cache.pool().refs(src_page), 1);

        // Drain store to quiescent completion -> NOW source page is cleanly released!
        for _ in 0..8 {
            let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
            if rep.remaining == 0 {
                assert_eq!(rep.drained_clean, 1);
                assert_eq!(rep.released_pages, vec![src_page]);
                break;
            }
        }
        assert_eq!(cache.pool().refs(src_page), 0);
        assert_eq!(cache.pool().free(), 3);
        assert_ne!(cache.pool().generation(src_page), src_gen);
    }

    // (a2) Forced cache pressure + `Failed { quiescent: false }` -> source page stays
    //      PERMANENTLY unrecycled (refcount >= 1 + quarantined in fences)!
    {
        let family = CpuTestFamily::new(64, 3);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::Spark,
            native_unit_rows: 64,
            ..Default::default()
        });

        let tokens = seq_tokens(200, 64);
        let p = cache
            .admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        let src_page = p.pages[0];
        let src_gen = u64::from(cache.pool().generation(src_page));
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();

        vault.push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 4,
            quiescent: false,
            reason: "unproven store DMA failure".into(),
        });
        let ev = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(ev, EvictOutcome::InProgress { .. }));
        cache.clear(&family).unwrap();
        assert_eq!(cache.pool().refs(src_page), 1);

        let ev_cancel = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(
            ev_cancel,
            EvictOutcome::RolledBack {
                outcome: CancelOutcome::PendingCleanup { remaining_txs: 1 },
                ..
            }
        ));

        let mut final_rep = CleanupPollReport::default();
        for _ in 0..8 {
            final_rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
            if final_rep.remaining == 0 {
                break;
            }
        }
        assert_eq!(final_rep.quarantined, 1);
        assert!(final_rep.released_pages.is_empty());
        assert_eq!(
            cache.pool().refs(src_page),
            1,
            "unproven store failure MUST permanently retain DMA ref so RefPagePool never recycles page"
        );
        assert_eq!(cache.pool().free(), 2);
        assert!(coord.fences().is_quarantined(src_page, src_gen));
    }

    // (b) Immediate full-vault retry while a cancelled store is pending in `pending_cleanup`!
    //     Use a 96-token snapshot (1 complete 64-tok unit on `src_page` + 32-tok partial tail on
    //     `tail_page`) against a 1-slot vault so:
    //     1. Unit 0 (`src_page`) starts async store (`InProgress`) and then cancels into
    //        `pending_cleanup`, occupying the ONLY vault slot (`free=0`).
    //     2. Immediate retry sees `tail_page` still snapshot-only, picks the snapshot, and drops
    //        it cleanly (`DroppedCleanly` -> `cache.evict_snapshot`)!
    //     3. `tail_page` (no DMA) frees cleanly, while `src_page` (LIVE STORE DMA!) STAYS PINNED
    //        at `refs == 1` until `poll_cleanup` drains the store!
    {
        let family = CpuTestFamily::new(64, 4).with_commit_point(96);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let layouts = [KvVaultLayout::new(1, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            ..Default::default()
        });

        let tokens = seq_tokens(300, 96);
        let p = cache
            .admit(&family, &tokens, 96, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert_eq!(p.pages.len(), 2);
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();
        // Partial tail page was COW-copied into the snapshot; inspect the snapshot's actual pages!
        let victim_pages = cache.freeing_victim_snapshot(None).unwrap().pages;
        assert_eq!(victim_pages.len(), 2);
        let src_page = victim_pages[0];
        let tail_page = victim_pages[1];
        let src_gen = cache.pool().generation(src_page);

        vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 6 });
        let ev1 = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(ev1, EvictOutcome::InProgress { .. }));
        let cancel_ev1 = coord.cancel_active_eviction(&mut vault, 1).unwrap();
        assert!(matches!(
            cancel_ev1,
            CancelOutcome::PendingCleanup { remaining_txs: 1 }
        ));
        assert_eq!(vault.vault_free_slots(0).unwrap(), 0, "vault is now full");
        assert_eq!(cache.pool().refs(src_page), 2);
        assert_eq!(cache.pool().refs(tail_page), 1);

        // Immediate full-vault retry while unit 0's store is STILL pending!
        let ev2 = coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 1)
            .unwrap();
        assert!(matches!(ev2, EvictOutcome::DroppedCleanly { .. }));
        assert_eq!(cache.retained_entry_count(), 0);
        assert_eq!(cache.pool().refs(tail_page), 0, "non-DMA tail page freed cleanly");
        assert_eq!(
            cache.pool().refs(src_page),
            1,
            "source page under live store DMA MUST NOT recycle during immediate full-vault retry!"
        );
        assert_eq!(cache.pool().generation(src_page), src_gen);
        assert_eq!(cache.pool().free(), 3);

        // Drain pending store -> `src_page` and vault slot both cleanly released!
        for _ in 0..8 {
            let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
            if rep.remaining == 0 {
                assert_eq!(rep.drained_clean, 1);
                assert_eq!(rep.released_pages, vec![src_page]);
                break;
            }
        }
        assert_eq!(cache.pool().refs(src_page), 0);
        assert_eq!(cache.pool().free(), 4);
        assert_eq!(vault.vault_free_slots(0).unwrap(), 1);
    }
}


/// Codex #49517 Important: `restore_then_fork_step` properly accounts for `admit_cold`
/// `card_pages` when `PrefixCache::fork_step` fails:
/// (a) proven-safe out-of-room failure cleanly returns `card_pages` (zero capacity leak!),
/// (b) failed-drain failure permanently retains/quarantines `card_pages` without releasing them!
#[test]
fn restore_then_fork_step_out_of_room_reclaims_pages_and_failed_drain_quarantines() {
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_store = |pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: u64::from(pages[0]) * 4096, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };
    let mk_fetch = |_u: usize, frames: &[(u32, u64)], legs: &[ComponentLeg]| {
        vec![VaultFetchReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            dst_ranges: vec![(0, DeviceRange { addr: u64::from(frames[0].0) * 4096, bytes: 4096 })],
            device_id: 0,
        }]
    };

    // Case (a): Out-of-room `fork_step` failure cleanly returns original `admit_cold` pages!
    {
        let family = CpuTestFamily::new(64, 4);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
        let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            ..Default::default()
        });

        let tokens = seq_tokens(100, 128); // 2 units
        let p = cache.admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages }).unwrap().placement;
        assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();
        let snap_id = match coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 8)
            .unwrap()
        {
            EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
            other => panic!("expected MovedToVault(2), got {other:?}"),
        };
        assert_eq!(cache.pool().free(), 4);

        // Lease covers 128 tokens (2 pages) so `reserve.admit` succeeds; `admit_cold` takes 2
        // pages (leaving 2 free); then `fork_step(128 -> 320)` needs 3 fresh pages -> PoolExhausted!
        let lease = reserve.lease(128, 64, 1, 512).unwrap();
        let err = coord
            .restore_then_fork_step(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                false,
                601,
                snap_id,
                128,
                320,
                &mut vault,
                |pages| CpuPlacement { pages },
                mk_fetch,
                8,
            )
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Prefix(_)), "expected Prefix error, got {err:?}");
        assert_eq!(
            cache.pool().free(),
            4,
            "out-of-room fork_step failure MUST return all admit_cold card_pages (zero capacity leak!)"
        );
        assert_eq!(coord.fences().quarantined_frame_count(), 0);
        assert_eq!(coord.pending_cleanup_count(), 0);
        assert!(coord.restoring_conversations().is_empty());
    }

    // Case (b): Failed-drain `fork_step` failure permanently retains/quarantines original
    // `admit_cold` pages without returning them to `PrefixCache`!
    {
        let family = CpuTestFamily::new(64, 8);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
        let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            ..Default::default()
        });

        let tokens = seq_tokens(200, 128); // 2 units
        let p = cache.admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages }).unwrap().placement;
        assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();
        let snap_id = match coord
            .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut vault, None, &leg_specs, mk_store, 8)
            .unwrap()
        {
            EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
            other => panic!("expected MovedToVault(2), got {other:?}"),
        };
        assert_eq!(cache.pool().free(), 8);

        // Fail `family.drain()` during partial-tail `fork_step(96 -> 128)` (enqueues TailCopy
        // reading `card_pages[1]` and then fails drain -> PrefixError::Drain!).
        family.fail_drain.set(true);
        let mut captured_frames = Vec::new();
        let lease = reserve.lease(128, 64, 1, 512).unwrap();
        let err = coord
            .restore_then_fork_step(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                false,
                602,
                snap_id,
                96,
                128,
                &mut vault,
                |pages| CpuPlacement { pages },
                |_u, frames, legs| {
                    captured_frames.extend_from_slice(frames);
                    vec![VaultFetchReq {
                        vault_id: legs[0].vault_id,
                        slot: legs[0].slot,
                        generation: legs[0].generation,
                        dst_ranges: vec![(0, DeviceRange { addr: u64::from(frames[0].0) * 4096, bytes: 4096 })],
                        device_id: 0,
                    }]
                },
                8,
            )
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Prefix(_)), "expected Prefix drain error, got {err:?}");
        assert_eq!(cache.stats().quarantined, 1);
        assert_eq!(captured_frames.len(), 2);
        // BOTH original `admit_cold` source pages MUST remain permanently quarantined and unreleased!
        for &(page, gen) in &captured_frames {
            assert!(
                coord.fences().is_quarantined(page, gen),
                "source page ({page}, {gen}) must be permanently quarantined on failed fork_step drain"
            );
            assert!(
                cache.pool().refs(page) >= 1,
                "source page {page} must NEVER be released to PrefixCache after unproven fork_step drain"
            );
        }
        // 2 original `admit_cold` pages + 1 quarantined COW tail page = 3 pages held (5 free of 8).
        assert_eq!(cache.pool().free(), 5);
    }
}


/// Codex #49522 Blocker #3: cancelling/timing out conversation `901` into `pending_cleanup`
/// removes it from runnable `restoring` so BOTH `step_restore_nonblocking(901)` AND a second
/// `cancel_restore*(901)` fail closed before drain!
#[test]
fn parked_cancelled_restore_rejects_restep_and_duplicate_cancel_before_drain() {
    let family = CpuTestFamily::new(64, 6);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
        None,
    )
    .unwrap();
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 << 10]));
    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem))).unwrap();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 384).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1,
        max_evict_units_per_step: 4,
    });

    let tokens = seq_tokens(400, 64);
    let p = cache.admit(&family, &tokens, 64, false, |pages| CpuPlacement { pages }).unwrap().placement;
    assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default()).unwrap());
    cache.release(&family, &p.pages).unwrap();

    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: u64::from(pages[0]) * 4096, bytes: 4096 }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, .. } => snapshot_id,
        other => panic!("expected MovedToVault, got {other:?}"),
    };

    // Timeout conversation 901 into `pending_cleanup`.
    vault.push_fault(HostVaultFault::DelayNextTicket { vault_id: 0, drives: 5 });
    let lease = reserve.lease(64, 64, 1, 384).unwrap();
    let err = coord
        .restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            901,
            snap_id,
            64,
            128,
            &mut vault,
            |pages| CpuPlacement { pages },
            |_u, frames, legs| {
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: u64::from(frames[0].0) * 4096, bytes: 4096 })],
                    device_id: 0,
                }]
            },
            1,
        )
        .unwrap_err();
    assert!(matches!(err, KvPagingError::Transport { quiescent: false, .. }));
    assert_eq!(coord.pending_cleanup_count(), 1);
    assert!(!coord.restoring_conversations().contains_key(&901));
    let reads_before = vault.total_reads_submitted;
    assert_eq!(reads_before, 1);

    // Before drain: BOTH `step_restore_nonblocking(901)` AND repeated `cancel_restore*(901)`
    // MUST fail closed with `KvPagingError::Rejected` and post ZERO extra fetches!
    assert!(matches!(
        coord.step_restore_nonblocking(901, &mut vault, |_u, frames, legs| {
            vec![VaultFetchReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                dst_ranges: vec![(0, DeviceRange { addr: u64::from(frames[0].0) * 4096, bytes: 4096 })],
                device_id: 0,
            }]
        }),
        Err(KvPagingError::Rejected(_))
    ));
    assert!(matches!(
        coord.cancel_restore_detached(901, &mut vault, 4),
        Err(KvPagingError::Rejected(_))
    ));
    assert!(matches!(
        coord.cancel_restore_with_cache(901, &mut cache, &family, Vec::new(), &mut vault, 4),
        Err(KvPagingError::Rejected(_))
    ));
    assert_eq!(vault.total_reads_submitted, reads_before, "zero resubmitted fetches while parked");
    assert_eq!(cache.pool().free(), 5, "destination page remains pinned until cleanup drains");
    assert!(coord.vaulted_snapshots()[&snap_id].pinned_by_restore);

    // Drain cleanly via `poll_cleanup` -> releases page & unpins snapshot!
    for _ in 0..8 {
        let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
        if rep.remaining == 0 {
            assert_eq!(rep.drained_clean, 1);
            assert_eq!(rep.released_pages.len(), 1);
            break;
        }
    }
    assert_eq!(cache.pool().free(), 6);
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
}


/// Codex #49522 Important #4: passing a mismatched-tier vault to evict/cancel/restore/step MUST
/// fail closed UP FRONT with zero state mutation and zero wrong-tier slot release!
#[test]
fn mismatched_tier_vault_rejected_upfront_without_state_mutation_or_slot_release() {
    let family = CpuTestFamily::new(64, 8);
    let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
        None,
    )
    .unwrap();
    let layouts = [KvVaultLayout::new(6, 1, plain_page(64, 64), 1).unwrap()];
    let mut host_vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut spark_vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::SparkRdma, &layouts).unwrap();
    // Reserve slot (0, gen=1) on `spark_vault` to verify ZERO wrong-tier slot release!
    let (sp_slot, sp_gen) = spark_vault.reserve_slot(0).unwrap();
    assert_eq!((sp_slot, sp_gen), (0, 1));
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);

    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1,
        max_evict_units_per_step: 1,
    });
    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
    let mk_store = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // 1. Start a 2-unit eviction on `host_vault` (1 of 2 units moved -> ActiveEviction on HostDdr5).
    let tokens = seq_tokens(100, 128);
    let p = cache.admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages }).unwrap().placement;
    assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default()).unwrap());
    cache.release(&family, &p.pages).unwrap();
    let ev1 = coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut host_vault, None, &leg_specs, mk_store, 8)
        .unwrap();
    assert!(matches!(ev1, EvictOutcome::InProgress { units_moved_total: 1, total_units: 2, .. }));
    assert_eq!(host_vault.vault_free_slots(0).unwrap(), 5);

    // Passing `spark_vault` to `evict_inactive_snapshot_to_vault` OR `cancel_active_eviction` MUST
    // fail closed UP FRONT without mutating `active_eviction` or releasing `spark_vault`'s slot 0!
    assert!(matches!(
        coord.evict_inactive_snapshot_to_vault(&mut cache, &family, &mut spark_vault, None, &leg_specs, mk_store, 8),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(coord.active_eviction().is_some(), "active_eviction must stay intact on tier mismatch");
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5, "zero wrong-tier slot release");

    assert!(matches!(
        coord.cancel_active_eviction(&mut spark_vault, 4),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(coord.active_eviction().is_some());
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);

    // Finish eviction on matching `host_vault` -> succeeds!
    let snap_id = match coord
        .evict_inactive_snapshot_to_vault(&mut cache, &family, &mut host_vault, None, &leg_specs, mk_store, 8)
        .unwrap()
    {
        EvictOutcome::MovedToVault { snapshot_id, units_moved: 2, .. } => snapshot_id,
        other => panic!("expected MovedToVault(2), got {other:?}"),
    };
    assert_eq!(host_vault.vault_free_slots(0).unwrap(), 4);

    // 2. Passing `spark_vault` to `restore_then_fork_step` for a HostDdr5 snapshot MUST fail UP FRONT
    //    with zero KvReserve/PrefixCache mutation and without pinning snapshot!
    let lease = reserve.lease(128, 64, 1, 512).unwrap();
    let free_before = cache.pool().free();
    assert!(matches!(
        coord.restore_then_fork_step(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            false,
            801,
            snap_id,
            128,
            192,
            &mut spark_vault,
            |pages| CpuPlacement { pages },
            |_, _, _| Vec::new(),
            8,
        ),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert_eq!(cache.pool().free(), free_before);
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);

    // 3. Admit restore on HostDdr5, then pass `spark_vault` to `step_restore_nonblocking` AND
    //    `cancel_restore_detached` -> BOTH MUST fail closed with zero state mutation!
    assert!(matches!(
        coord
            .admit_returning_restore(
                &mut reserve,
                cache.target_room(),
                &[],
                &lease,
                None,
                false,
                802,
                snap_id,
                vec![(0, 1), (1, 1)],
            )
            .unwrap(),
        RestoreAdmission::Admitted { .. }
    ));
    assert!(matches!(
        coord.step_restore_nonblocking(802, &mut spark_vault, |_, _, _| Vec::new()),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert_eq!(coord.restoring_conversations()[&802].restored_units, 0);
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);

    assert!(matches!(
        coord.cancel_restore_detached(802, &mut spark_vault, 4),
        Err(KvPagingError::InvalidConfig(_))
    ));
    assert!(coord.restoring_conversations().contains_key(&802));
    assert!(coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);

    // Cancel cleanly on matching `host_vault` -> succeeds!
    assert_eq!(
        coord.cancel_restore_detached(802, &mut host_vault, 4).unwrap(),
        CancelOutcome::DrainedClean
    );
    assert!(!coord.vaulted_snapshots()[&snap_id].pinned_by_restore);
    assert_eq!(spark_vault.vault_free_slots(0).unwrap(), 5);
}


/// Codex #49522 Important #5: when `PrefixCache::evict_snapshot` fails with `EvictDecision::Held`
/// right before final eviction commit, NO vaulted binding may be published and ALL staged vault
/// slots MUST be cleanly reclaimed!
#[test]
fn evict_snapshot_held_failure_publishes_no_vault_binding_and_reclaims_staged_slots() {
    struct HeldBarrierCopy(StubCopyEngine);
    impl PinnedMemory for HeldBarrierCopy {
        fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> {
            self.0.allocate_chunk(bytes)
        }
        fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> {
            self.0.release_chunk(chunk)
        }
    }
    impl CopyEngine for HeldBarrierCopy {
        fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> {
            self.0.d2h(stream, src, dst)
        }
        fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> {
            self.0.h2d(stream, src, dst)
        }
        fn record(&mut self, stream: Stream) -> anyhow::Result<Event> {
            self.0.record(stream)
        }
        fn completed(&mut self, _event: Event) -> anyhow::Result<bool> {
            Ok(false)
        }
        fn wait(&mut self, _event: Event, _budget_ns: u64) -> anyhow::Result<bool> {
            Ok(false)
        }
        fn release_barrier(&mut self, stream: Stream) -> anyhow::Result<()> {
            if stream == Stream::Store {
                anyhow::bail!("injected held store release barrier");
            }
            self.0.release_barrier(stream)
        }
        fn now_ns(&self) -> u64 {
            self.0.now_ns()
        }
    }

    let family = CpuTestFamily::new(64, 6);
    let host_cfg = cuteafd_hostcache::config::Config {
        bytes: 1 << 20,
        chunk_bytes: 1 << 16,
        min_tokens: 1,
        ..Default::default()
    };
    let copy_engine = HeldBarrierCopy(StubCopyEngine::new(Default::default(), 1 << 20, 1 << 20));
    let mut cache = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
        Some((host_cfg, copy_engine)),
    )
    .unwrap();

    let layouts = [KvVaultLayout::new(4, 1, plain_page(64, 64), 1).unwrap()];
    let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });

    // Capture a 2-unit (128-token) snapshot: `HostCache` issues a pending store ticket that will
    // return `EvictDecision::Held` when `cache.evict_snapshot` runs!
    let tokens = seq_tokens(700, 128);
    let p = cache.admit(&family, &tokens, 128, false, |pages| CpuPlacement { pages }).unwrap().placement;
    assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default()).unwrap());
    cache.release(&family, &p.pages).unwrap();
    assert_eq!(cache.retained_entry_count(), 1);
    assert_eq!(
        cache.stats().host.unwrap().stores_issued,
        1,
        "HostCache must hold an in-flight store ticket so evict_snapshot hits EvictDecision::Held"
    );
    assert_eq!(vault.vault_free_slots(0).unwrap(), 4);

    let leg_specs = [tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 }];
    let err = coord
        .evict_inactive_snapshot_to_vault(
            &mut cache,
            &family,
            &mut vault,
            None,
            &leg_specs,
            |_pages, legs| {
                vec![VaultStoreReq {
                    vault_id: legs[0].vault_id,
                    slot: legs[0].slot,
                    generation: legs[0].generation,
                    bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                    producer_ready_token: 0,
                    device_id: 0,
                }]
            },
            8,
        )
        .unwrap_err();
    assert!(
        matches!(&err, KvPagingError::Prefix(msg) if msg.contains("did not drain")),
        "expected Held eviction failure from PrefixCache, got {err:?}"
    );
    assert!(
        coord.vaulted_snapshots().is_empty(),
        "NO vaulted snapshot binding may be published when evict_snapshot fails with Held"
    );
    assert_eq!(
        vault.vault_free_slots(0).unwrap(),
        4,
        "ALL staged vault slots must be cleanly reclaimed when evict_snapshot fails"
    );
    assert_eq!(
        cache.retained_entry_count(),
        1,
        "card snapshot must remain safely retained (strict single-copy invariant)"
    );
}


/// Codex #5260 Important #3: when `PrefixCache::release` / `release_dma_pages` fails a dirty
/// `family.drain()` before decrementing pool refs:
/// 1. `poll_cleanup` with TWO ready cleanup batches MUST NOT drop the failed batch OR the second
///    ready batch; once drain recovers, BOTH drain cleanly with zero leaked refs or pins!
/// 2. Explicit quarantine (`quarantine_pending_cleanup`) when drain never recovers permanently
///    quarantines held frames without returning pages to `PrefixCache`, and reclaims quiescent
///    staged vault slots!
/// 3. Eviction unit completion hitting a failing dirty `release_dma_pages` MUST NOT leak prior OR
///    current staged vault slots OR unreleased DMA page refs!
#[test]
fn failed_dirty_family_drain_preserves_cleanup_batches_and_reclaims_eviction_staged_slots() {
    let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_store = |_pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // --- Part 1: Two ready cleanup batches hitting a failing dirty family drain, then recovery ---
    {
        let family = CpuTestFamily::new(64, 10);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let mut vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
        });

        // Vault two independent 1-unit snapshots `snap_a` and `snap_b`.
        let mut snap_ids = Vec::new();
        for base in [100u32, 200u32] {
            let tok = seq_tokens(base, 64);
            let p = cache
                .admit(&family, &tok, 64, false, |pages| CpuPlacement { pages })
                .unwrap()
                .placement;
            assert!(cache
                .capture(&family, SnapshotKind::Turn, &tok, &p, After::default())
                .unwrap());
            cache.release(&family, &p.pages).unwrap();
            match coord
                .evict_inactive_snapshot_to_vault(
                    &mut cache,
                    &family,
                    &mut vault,
                    None,
                    &leg_specs,
                    mk_store,
                    8,
                )
                .unwrap()
            {
                EvictOutcome::MovedToVault { snapshot_id, .. } => snap_ids.push(snapshot_id),
                other => panic!("expected MovedToVault, got {other:?}"),
            }
        }
        let (snap_a, snap_b) = (snap_ids[0], snap_ids[1]);
        assert_eq!(vault.vault_free_slots(0).unwrap(), 6);

        // Allocate two destination pages `p_a` and `p_b`, admit restores for `conv 1` and `conv 2`,
        // pin GPU consumer events so cancellation parks BOTH batches into `pending_cleanup`!
        let adm_a = cache
            .admit_cold(&family, 64, 64, |pages| CpuPlacement { pages })
            .unwrap();
        let adm_b = cache
            .admit_cold(&family, 64, 64, |pages| CpuPlacement { pages })
            .unwrap();
        let p_a = adm_a.placement.pages[0];
        let p_b = adm_b.placement.pages[0];
        let g_a = u64::from(cache.pool().generation(p_a));
        let g_b = u64::from(cache.pool().generation(p_b));

        let lease = reserve.lease(64, 64, 1, 512).unwrap();
        assert!(matches!(
            coord
                .admit_returning_restore(
                    &mut reserve,
                    cache.target_room(),
                    &[],
                    &lease,
                    None,
                    false,
                    1,
                    snap_a,
                    vec![(p_a, g_a)],
                )
                .unwrap(),
            RestoreAdmission::Admitted { .. }
        ));
        assert!(matches!(
            coord
                .admit_returning_restore(
                    &mut reserve,
                    cache.target_room(),
                    &[],
                    &lease,
                    None,
                    false,
                    2,
                    snap_b,
                    vec![(p_b, g_b)],
                )
                .unwrap(),
            RestoreAdmission::Admitted { .. }
        ));

        let ev_a = ConsumerEventId(11);
        let ev_b = ConsumerEventId(12);
        coord
            .fences_mut()
            .pin_step(FramePinSet {
                step_id: 1,
                lane: 0,
                frames: vec![(p_a, g_a)],
                consumer_event: ev_a,
            })
            .unwrap();
        coord
            .fences_mut()
            .pin_step(FramePinSet {
                step_id: 2,
                lane: 0,
                frames: vec![(p_b, g_b)],
                consumer_event: ev_b,
            })
            .unwrap();

        assert!(matches!(
            coord
                .cancel_restore_with_cache(1, &mut cache, &family, vec![p_a], &mut vault, 4)
                .unwrap(),
            CancelOutcome::PendingCleanup { remaining_txs: 1 }
        ));
        assert!(matches!(
            coord
                .cancel_restore_with_cache(2, &mut cache, &family, vec![p_b], &mut vault, 4)
                .unwrap(),
            CancelOutcome::PendingCleanup { remaining_txs: 2 }
        ));
        assert_eq!(coord.pending_cleanup_count(), 2);

        // Retire BOTH GPU consumer fences so BOTH cleanup batches are now READY to release!
        coord.fences_mut().retire_consumer_event(ev_a);
        coord.fences_mut().retire_consumer_event(ev_b);

        // Make `cache` dirty (via `capture` without `release`) and inject failing `family.drain`!
        let dirty_tok = seq_tokens(300, 64);
        let dirty_p = cache
            .admit(&family, &dirty_tok, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Turn, &dirty_tok, &dirty_p, After::default())
            .unwrap());
        family.fail_drain.set(true);

        let err = coord
            .poll_cleanup(&mut cache, &family, &mut vault)
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Prefix(_)));

        // BOTH the failed first batch AND the unvisited second batch MUST remain in `pending_cleanup`!
        assert_eq!(
            coord.pending_cleanup_count(),
            2,
            "failed release must NOT drop the failed batch or any remaining ready batch"
        );
        let held = coord.pending_cleanup_held_pages();
        assert!(held.contains(&p_a), "first batch page must remain owned in pending_cleanup");
        assert!(held.contains(&p_b), "second batch page must remain owned in pending_cleanup");
        assert!(coord.vaulted_snapshots()[&snap_a].pinned_by_restore);
        assert!(coord.vaulted_snapshots()[&snap_b].pinned_by_restore);
        assert_eq!(cache.pool().refs(p_a), 1);
        assert_eq!(cache.pool().refs(p_b), 1);

        // Recover `family.drain`: BOTH batches drain cleanly with zero leaked refs or pins!
        family.fail_drain.set(false);
        let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
        assert_eq!(rep.drained_clean, 2);
        assert_eq!(rep.remaining, 0);
        assert!(rep.released_pages.contains(&p_a));
        assert!(rep.released_pages.contains(&p_b));
        assert_eq!(coord.pending_cleanup_count(), 0);
        assert!(!coord.vaulted_snapshots()[&snap_a].pinned_by_restore);
        assert!(!coord.vaulted_snapshots()[&snap_b].pinned_by_restore);
        assert_eq!(cache.pool().refs(p_a), 0, "first batch page cleanly released");
        assert_eq!(cache.pool().refs(p_b), 0, "second batch page cleanly released");

        // Clean up unrelated request page.
        cache.release(&family, &dirty_p.pages).unwrap();
    }

    // --- Part 2: Explicit quarantine when failing dirty family drain never recovers ---
    {
        let family = CpuTestFamily::new(64, 10);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let mut vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
        });

        let mut snap_ids = Vec::new();
        for base in [400u32, 500u32] {
            let tok = seq_tokens(base, 64);
            let p = cache
                .admit(&family, &tok, 64, false, |pages| CpuPlacement { pages })
                .unwrap()
                .placement;
            assert!(cache
                .capture(&family, SnapshotKind::Turn, &tok, &p, After::default())
                .unwrap());
            cache.release(&family, &p.pages).unwrap();
            match coord
                .evict_inactive_snapshot_to_vault(
                    &mut cache,
                    &family,
                    &mut vault,
                    None,
                    &leg_specs,
                    mk_store,
                    8,
                )
                .unwrap()
            {
                EvictOutcome::MovedToVault { snapshot_id, .. } => snap_ids.push(snapshot_id),
                other => panic!("expected MovedToVault, got {other:?}"),
            }
        }
        assert_eq!(vault.vault_free_slots(0).unwrap(), 6);

        let adm_a = cache
            .admit_cold(&family, 64, 64, |pages| CpuPlacement { pages })
            .unwrap();
        let adm_b = cache
            .admit_cold(&family, 64, 64, |pages| CpuPlacement { pages })
            .unwrap();
        let (p_a, p_b) = (adm_a.placement.pages[0], adm_b.placement.pages[0]);
        let (g_a, g_b) = (
            u64::from(cache.pool().generation(p_a)),
            u64::from(cache.pool().generation(p_b)),
        );
        let lease = reserve.lease(64, 64, 1, 512).unwrap();
        coord
            .admit_returning_restore(
                &mut reserve,
                cache.target_room(),
                &[],
                &lease,
                None,
                false,
                10,
                snap_ids[0],
                vec![(p_a, g_a)],
            )
            .unwrap();
        coord
            .admit_returning_restore(
                &mut reserve,
                cache.target_room(),
                &[],
                &lease,
                None,
                false,
                11,
                snap_ids[1],
                vec![(p_b, g_b)],
            )
            .unwrap();

        // Make `cache` dirty & break `family.drain` BEFORE cancelling -> even direct
        // `cancel_restore_with_cache` parks ownership instead of dropping pages!
        let dirty_tok = seq_tokens(600, 64);
        let dirty_p = cache
            .admit(&family, &dirty_tok, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Turn, &dirty_tok, &dirty_p, After::default())
            .unwrap());
        family.fail_drain.set(true);

        assert!(matches!(
            coord.cancel_restore_with_cache(10, &mut cache, &family, vec![p_a], &mut vault, 4),
            Err(KvPagingError::Prefix(_))
        ));
        assert!(matches!(
            coord.cancel_restore_with_cache(11, &mut cache, &family, vec![p_b], &mut vault, 4),
            Err(KvPagingError::Prefix(_))
        ));
        assert_eq!(coord.pending_cleanup_count(), 2);

        // Drain never recovers: explicit quarantine permanently quarantines both frames, keeps
        // their `PrefixCache` refs unreturned, and reclaims all quiescent staged vault slots!
        let qrep = coord.quarantine_pending_cleanup(&mut vault);
        assert_eq!(qrep.quarantined, 2);
        assert_eq!(qrep.remaining, 0);
        assert!(coord.fences().is_quarantined(p_a, g_a));
        assert!(coord.fences().is_quarantined(p_b, g_b));
        assert_eq!(cache.pool().refs(p_a), 1, "quarantined page must NEVER return to PrefixCache");
        assert_eq!(cache.pool().refs(p_b), 1, "quarantined page must NEVER return to PrefixCache");
        assert_eq!(
            vault.vault_free_slots(0).unwrap(),
            8,
            "quiescent staged vault slots MUST be reclaimed on explicit quarantine"
        );
        assert!(coord.vaulted_snapshots().is_empty());
    }

    // --- Part 3: Multi-unit eviction unit completion hitting failing dirty `release_dma_pages` ---
    {
        let family = CpuTestFamily::new(64, 8);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let mut vault =
            HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts).unwrap();
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 1,
        });

        // Capture a 2-unit (128-token) snapshot and release its live refs so it is evictable.
        let tok2 = seq_tokens(800, 128);
        let p2 = cache
            .admit(&family, &tok2, 128, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Turn, &tok2, &p2, After::default())
            .unwrap());
        cache.release(&family, &p2.pages).unwrap();
        let unit1_page = p2.pages[1];

        // Step 1: move unit 0 cleanly -> 1 staged vault slot held on `active_eviction`.
        let step1 = coord
            .evict_inactive_snapshot_to_vault(
                &mut cache,
                &family,
                &mut vault,
                None,
                &leg_specs,
                mk_store,
                8,
            )
            .unwrap();
        assert!(matches!(
            step1,
            EvictOutcome::InProgress {
                units_moved_total: 1,
                total_units: 2,
                ..
            }
        ));
        assert_eq!(vault.vault_free_slots(0).unwrap(), 7);

        // Between step 1 and step 2, an unrelated live request captures (setting `cache.dirty`)
        // and `family.drain()` begins failing!
        let live_tok = seq_tokens(900, 64);
        let live_p = cache
            .admit(&family, &live_tok, 64, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        assert!(cache
            .capture(&family, SnapshotKind::Turn, &live_tok, &live_p, After::default())
            .unwrap());
        family.fail_drain.set(true);

        // Step 2: unit 1 commits to vault, then `release_dma_pages` hits failing dirty drain!
        // MUST reclaim BOTH prior unit 0 AND current unit 1 staged vault slots AND retain unit 1's
        // unreleased DMA page in `pending_cleanup`!
        let err = coord
            .evict_inactive_snapshot_to_vault(
                &mut cache,
                &family,
                &mut vault,
                None,
                &leg_specs,
                mk_store,
                8,
            )
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Prefix(_)));
        assert_eq!(
            vault.vault_free_slots(0).unwrap(),
            8,
            "BOTH prior unit 0 AND current unit 1 staged vault slots MUST be reclaimed on failed release_dma_pages"
        );
        assert!(coord.active_eviction().is_none());
        assert!(coord.vaulted_snapshots().is_empty());
        assert_eq!(coord.pending_cleanup_count(), 1);
        assert_eq!(coord.pending_cleanup_held_pages(), vec![unit1_page]);
        assert_eq!(
            cache.pool().refs(unit1_page),
            2,
            "snapshot ref + unreleased DMA ref must both still be accounted for"
        );

        // Recover drain: `poll_cleanup` releases the parked DMA ref cleanly, and retrying eviction
        // of the 2-unit snapshot succeeds end-to-end with zero leaked slots or refs!
        family.fail_drain.set(false);
        let rep = coord.poll_cleanup(&mut cache, &family, &mut vault).unwrap();
        assert_eq!(rep.drained_clean, 1);
        assert_eq!(rep.remaining, 0);
        assert_eq!(rep.released_pages, vec![unit1_page]);
        assert_eq!(cache.pool().refs(unit1_page), 1);

        // Step 1 + Step 2 retry completes cleanly.
        let r1 = coord
            .evict_inactive_snapshot_to_vault(
                &mut cache,
                &family,
                &mut vault,
                None,
                &leg_specs,
                mk_store,
                8,
            )
            .unwrap();
        assert!(matches!(r1, EvictOutcome::InProgress { units_moved_total: 1, total_units: 2, .. }));
        let r2 = coord
            .evict_inactive_snapshot_to_vault(
                &mut cache,
                &family,
                &mut vault,
                None,
                &leg_specs,
                mk_store,
                8,
            )
            .unwrap();
        assert!(matches!(r2, EvictOutcome::MovedToVault { units_moved: 2, .. }));
        assert_eq!(vault.vault_free_slots(0).unwrap(), 6);
        cache.release(&family, &live_p.pages).unwrap();
    }
}

/// Review #5354 I1: `KvTierCoordinator::record_vaulted_snapshot` MUST reject duplicate
/// `snapshot_id`s with a typed error WITHOUT mutating or replacing any existing binding (both
/// while unpinned AND while pinned by an active multi-unit restore, preventing mixed KV reads and
/// orphaned vault slots).
#[test]
fn record_vaulted_snapshot_rejects_duplicate_id_preserving_pinned_restore_and_slots() -> anyhow::Result<()> {
    let page = plain_page(64, 64); // 4,096 B
    let layouts = [KvVaultLayout::new(8, 1, page, 1)?];
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 * 1024]));
    {
        let mut mem = dev_mem.lock().unwrap();
        mem[0..4096].fill(0xAA); // original unit 0
        mem[4096..8192].fill(0xBB); // original unit 1
        mem[8192..12288].fill(0xEE); // rogue replacement unit
    }
    let mut vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
    let mut fences = FrameFenceTracker::new();

    // Seal 3 distinct slots: slots 0 & 1 belong to original snapshot 77; slot 2 is a rogue unit.
    let mut sealed_slots = Vec::new();
    for unit_idx in 0u64..3 {
        let mut stx = MigrationTx::reserve_store(
            900 + unit_idx,
            64,
            64,
            vec![(unit_idx as u32, 1)],
            &[tx::StoreLegSpec {
                vault_id: 0,
                owner_rank: 0,
                format_tag: 1,
                subpage_rows: 64,
            }],
            Vec::new(),
            &mut vault,
            &mut fences,
        )?;
        stx.submit_store(
            &[VaultStoreReq {
                vault_id: 0,
                slot: stx.legs[0].slot,
                generation: stx.legs[0].generation,
                bank_ranges: vec![DeviceRange {
                    addr: unit_idx * 4096,
                    bytes: 4096,
                }],
                producer_ready_token: 0,
                device_id: 0,
            }],
            &mut vault,
        )?;
        stx.poll(&mut vault, &mut fences)?;
        assert!(stx.is_committed());
        sealed_slots.push((stx.legs[0].slot, stx.legs[0].generation));
    }

    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 1, // 1 unit per step so restore stays pinned mid-flight!
        max_evict_units_per_step: 4,
    });
    let orig_tokens = seq_tokens(100, 128);
    let orig_id = coord.record_vaulted_snapshot(VaultedSnapshot {
        shared_prefix: None,
        snapshot_id: 77,
        kind: SnapshotKind::Turn,
        last_use: 1,
        tokens: orig_tokens.clone(),
        tier: BackingTier::HostDdr5,
        units: (0..2)
            .map(|u| VaultedUnit {
                logical_unit_idx: u,
                native_unit_rows: 64,
                tier: BackingTier::HostDdr5,
                legs: vec![VaultSlotBinding {
                    vault_id: 0,
                    owner_rank: 0,
                    format_tag: 1,
                    slot: sealed_slots[u].0,
                    generation: sealed_slots[u].1,
                    subpage_rows: 64,
                }],
            })
            .collect(),
        pinned_by_restore: false,
    })?;
    assert_eq!(orig_id, 77);

    let rogue = |snap_id: u64| VaultedSnapshot {
        shared_prefix: None,
        snapshot_id: snap_id,
        kind: SnapshotKind::Prompt,
        last_use: 99,
        tokens: seq_tokens(999, 128),
        tier: BackingTier::HostDdr5,
        units: (0..2)
            .map(|u| VaultedUnit {
                logical_unit_idx: u,
                native_unit_rows: 64,
                tier: BackingTier::HostDdr5,
                legs: vec![VaultSlotBinding {
                    vault_id: 0,
                    owner_rank: 0,
                    format_tag: 1,
                    slot: sealed_slots[2].0,
                    generation: sealed_slots[2].1,
                    subpage_rows: 64,
                }],
            })
            .collect(),
        pinned_by_restore: false,
    };

    // 1. Duplicate registration while unpinned MUST fail closed AND return the untouched rejected
    //    snapshot (with its slot bindings intact) without replacing snapshot 77!
    let expected_rogue = rogue(77);
    let (err_unpinned, returned_unpinned) = coord
        .record_vaulted_snapshot(expected_rogue.clone())
        .expect_err("duplicate unpinned snapshot_id must be rejected")
        .into_parts();
    assert!(matches!(err_unpinned, KvPagingError::Rejected(_)));
    assert_eq!(returned_unpinned, expected_rogue);
    assert_eq!(coord.vaulted_snapshots()[&77].tokens, orig_tokens);
    assert_eq!(coord.vaulted_snapshots()[&77].units[0].legs[0].slot, sealed_slots[0].0);
    assert_eq!(coord.vaulted_snapshots()[&77].units[1].legs[0].slot, sealed_slots[1].0);

    // Overflowing explicit `snapshot_id == u64::MAX` MUST ALSO return the untouched snapshot!
    let expected_overflow = rogue(u64::MAX);
    let (err_overflow, returned_overflow) = coord
        .record_vaulted_snapshot(expected_overflow.clone())
        .expect_err("u64::MAX snapshot_id overflow must return rejected snapshot")
        .into_parts();
    assert_eq!(err_overflow, KvPagingError::Overflow("vaulted_snapshot_id"));
    assert_eq!(returned_overflow, expected_overflow);

    // 2. Admit a 2-unit restore (1 unit/step) -> snapshot 77 is now pinned mid-restore!
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let lease = reserve.lease(128, 64, 1, 512).unwrap();
    assert!(matches!(
        coord.admit_returning_restore(
            &mut reserve,
            cuteafd_engine::reserve::Room::uniform(8),
            &[],
            &lease,
            None,
            false,
            501,
            77,
            vec![(4, 1), (5, 1)],
        )?,
        RestoreAdmission::Admitted { .. }
    ));

    // Step 1 restores unit 0 (`0xAA`) into frame 4 (offset 16384); snapshot 77 stays pinned!
    let mk_fetch = |_u: usize, frames: &[(u32, u64)], legs: &[ComponentLeg]| {
        vec![VaultFetchReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            dst_ranges: vec![(
                0,
                DeviceRange {
                    addr: u64::from(frames[0].0) * 4096,
                    bytes: 4096,
                },
            )],
            device_id: 0,
        }]
    };
    assert_eq!(
        coord.step_restore_nonblocking(501, &mut vault, mk_fetch)?,
        RestoreState::Restoring
    );
    assert!(coord.vaulted_snapshots()[&77].pinned_by_restore);

    // Duplicate registration WHILE PINNED mid-restore MUST fail closed, preserve original slots,
    // AND return the rejected snapshot so the caller can release its rogue slot with zero leak!
    let (err_pinned, returned_pinned) = coord
        .record_vaulted_snapshot(expected_rogue.clone())
        .expect_err("duplicate pinned snapshot_id must be rejected")
        .into_parts();
    assert!(matches!(err_pinned, KvPagingError::Rejected(_)));
    assert_eq!(returned_pinned, expected_rogue);
    assert!(coord.vaulted_snapshots()[&77].pinned_by_restore);
    assert_eq!(coord.vaulted_snapshots()[&77].tokens, orig_tokens);

    // Step 2 restores original unit 1 (`0xBB`, NEVER rogue `0xEE`!) and releases BOTH original slots!
    assert_eq!(
        coord.step_restore_nonblocking(501, &mut vault, mk_fetch)?,
        RestoreState::Ready
    );
    assert!(coord.vaulted_snapshots().is_empty());
    // 8 total slots - 1 rogue slot still sealed = 7 free slots (both original slots released!).
    assert_eq!(vault.vault_free_slots(0)?, 7);
    {
        let mem = dev_mem.lock().unwrap();
        assert!(mem[16384..20480].iter().all(|&b| b == 0xAA), "unit 0 must be original 0xAA");
        assert!(mem[20480..24576].iter().all(|&b| b == 0xBB), "unit 1 must be original 0xBB, never mixed rogue 0xEE");
    }

    // Caller uses the returned rejected snapshot's intact binding to release the rogue slot cleanly
    // back to the vault -> 0 leaked vault capacity (8/8 free slots restored)!
    let rogue_leg = returned_pinned.units[0].legs[0];
    assert_eq!((rogue_leg.slot, rogue_leg.generation), sealed_slots[2]);
    vault.release_slot(rogue_leg.vault_id, rogue_leg.slot, rogue_leg.generation)?;
    assert_eq!(vault.vault_free_slots(0)?, 8, "all 8 vault slots reclaimed with zero leak");
    Ok(())
}

/// Review #5354 I2: when releasing a multi-leg vaulted snapshot hits a `BackingVault::release_slot`
/// error on leg 0:
/// 1. Leg 1 MUST still be released (never skipped by an early `?` return).
/// 2. Snapshot is detached from restorable lookup so no new restore binds it, while failed leg 0
///    remains owned inside `unreleased_vault_slots` (not silently orphaned).
/// 3. Detached restore MUST NOT report `RestoreState::Ready` on the initial or subsequent calls
///    while unreleased legs remain.
/// 4. Once the vault release error clears, retry cleanly releases leg 0, empties
///    `unreleased_vault_slots`, and completes the restore as `RestoreState::Ready`!
#[test]
fn restore_release_slot_error_releases_sibling_legs_tracks_failed_leg_and_retries_cleanly() -> anyhow::Result<()> {
    struct ReleaseFaultVault {
        inner: HostDdr5Vault,
        fail_release_vault_id: u32,
        remaining_failures: u32,
    }

    impl BackingVault for ReleaseFaultVault {
        fn tier(&self) -> BackingTier {
            self.inner.tier()
        }
        fn health(&self) -> &TierHealth {
            self.inner.health()
        }
        fn vault_count(&self) -> usize {
            self.inner.vault_count()
        }
        fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
            self.inner.vault_layout(vault_id)
        }
        fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
            self.inner.vault_geometry(vault_id)
        }
        fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.inner.vault_capacity(vault_id)
        }
        fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.inner.vault_free_slots(vault_id)
        }
        fn destination_address_space(&self, device_id: u32) -> u64 {
            self.inner.destination_address_space(device_id)
        }
        fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
            self.inner.reserve_slot(vault_id)
        }
        fn release_slot(
            &mut self,
            vault_id: u32,
            slot: u32,
            generation: u64,
        ) -> Result<(), KvPagingError> {
            if vault_id == self.fail_release_vault_id && self.remaining_failures > 0 {
                self.remaining_failures -= 1;
                return Err(KvPagingError::Rejected(format!(
                    "injected transient release_slot failure on vault {vault_id} slot {slot}"
                )));
            }
            self.inner.release_slot(vault_id, slot, generation)
        }
        fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
            self.inner.submit_seal(req)
        }
        fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
            self.inner.submit_fetch(req)
        }
        fn drive(&mut self) -> Result<(), KvPagingError> {
            self.inner.drive()
        }
        fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
            self.inner.poll_ticket(ticket)
        }
        fn has_pending_work(&self) -> bool {
            self.inner.has_pending_work()
        }
        fn mark_down(&mut self, quiescent: bool, reason: String) {
            self.inner.mark_down(quiescent, reason);
        }
    }

    let page = plain_page(64, 64); // 4,096 B
    let layouts = [
        KvVaultLayout::new(4, 1, page, 1)?, // vault 0 (leg 0 — will fail release twice!)
        KvVaultLayout::new(4, 1, page, 1)?, // vault 1 (leg 1 — MUST still be released!)
    ];
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 64 * 1024]));
    {
        let mut mem = dev_mem.lock().unwrap();
        mem[0..4096].fill(0x5A);
        mem[4096..8192].fill(0xA5);
    }
    let mut vault = ReleaseFaultVault {
        inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?,
        fail_release_vault_id: 0,
        remaining_failures: 0,
    };
    let mut fences = FrameFenceTracker::new();

    // Seal a 2-leg native unit across vault 0 and vault 1.
    let store_specs = [
        tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
        tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
    ];
    let mut stx = MigrationTx::reserve_store(
        950,
        64,
        64,
        vec![(0, 1)],
        &store_specs,
        Vec::new(),
        &mut vault,
        &mut fences,
    )?;
    stx.submit_store(
        &[
            VaultStoreReq {
                vault_id: 0,
                slot: stx.legs[0].slot,
                generation: stx.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: 1,
                slot: stx.legs[1].slot,
                generation: stx.legs[1].generation,
                bank_ranges: vec![DeviceRange { addr: 4096, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ],
        &mut vault,
    )?;
    stx.poll(&mut vault, &mut fences)?;
    assert!(stx.is_committed());
    assert_eq!(vault.vault_free_slots(0)?, 3);
    assert_eq!(vault.vault_free_slots(1)?, 3);

    let mut coord = KvTierCoordinator::new(KvTierConfig {
        mode: KvTierMode::HostDdr5,
        native_unit_rows: 64,
        max_restore_units_per_step: 4,
        max_evict_units_per_step: 4,
    });
    let snap_id = coord.record_vaulted_snapshot(VaultedSnapshot {
        shared_prefix: None,
        snapshot_id: 88,
        kind: SnapshotKind::Turn,
        last_use: 1,
        tokens: seq_tokens(200, 64),
        tier: BackingTier::HostDdr5,
        units: vec![VaultedUnit {
            logical_unit_idx: 0,
            native_unit_rows: 64,
            tier: BackingTier::HostDdr5,
            legs: stx
                .legs
                .iter()
                .map(|l| VaultSlotBinding {
                    vault_id: l.vault_id,
                    owner_rank: l.owner_rank,
                    format_tag: l.format_tag,
                    slot: l.slot,
                    generation: l.generation,
                    subpage_rows: l.subpage_rows,
                })
                .collect(),
        }],
        pinned_by_restore: false,
    })?;

    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
    let lease = reserve.lease(64, 64, 1, 512).unwrap();
    assert!(matches!(
        coord.admit_returning_restore(
            &mut reserve,
            cuteafd_engine::reserve::Room::uniform(8),
            &[],
            &lease,
            None,
            false,
            601,
            snap_id,
            vec![(2, 1)],
        )?,
        RestoreAdmission::Admitted { .. }
    ));

    // Arm 2 consecutive release_slot failures on leg 0 (vault 0)!
    vault.remaining_failures = 2;
    let mk_fetch = |_u: usize, _frames: &[(u32, u64)], legs: &[ComponentLeg]| {
        vec![
            VaultFetchReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                dst_ranges: vec![(0, DeviceRange { addr: 16384, bytes: 4096 })],
                device_id: 0,
            },
            VaultFetchReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                dst_ranges: vec![(0, DeviceRange { addr: 20480, bytes: 4096 })],
                device_id: 0,
            },
        ]
    };

    // 1. First step: fetch succeeds on both legs, leg 0 release fails, leg 1 MUST STILL BE RELEASED!
    assert!(matches!(
        coord.step_restore_nonblocking(601, &mut vault, mk_fetch),
        Err(KvPagingError::Rejected(_))
    ));
    assert!(
        coord.vaulted_snapshots().is_empty(),
        "snapshot must be detached from restorable lookup once completion starts"
    );
    assert_eq!(
        vault.vault_free_slots(1)?,
        4,
        "leg 1 MUST still be released even when leg 0 fails"
    );
    assert_eq!(
        vault.vault_free_slots(0)?,
        3,
        "failed leg 0 remains held on vault 0 until retry"
    );
    assert_eq!(
        coord.unreleased_vault_slots(),
        &[UnreleasedVaultSlot {
            tier: BackingTier::HostDdr5,
            snapshot_id: Some(snap_id),
            conversation_id: Some(601),
            vault_id: 0,
            slot: stx.legs[0].slot,
            generation: stx.legs[0].generation,
        }]
    );
    assert_eq!(
        coord.restoring_conversations()[&601].state,
        RestoreState::Restoring,
        "conversation must NOT transition to Ready while unreleased slots remain"
    );
    assert_eq!(coord.accounting().restores_completed, 0);
    assert_eq!(coord.accounting().vault_copies_deleted_after_restore, 0);

    // Duplicate registration of detached snapshot_id 88 while its leg is unreleased MUST fail
    // and return the rejected snapshot intact!
    let detached_dup = coord
        .record_vaulted_snapshot(VaultedSnapshot {
            shared_prefix: None,
            snapshot_id: snap_id,
            kind: SnapshotKind::Turn,
            last_use: 2,
            tokens: seq_tokens(300, 64),
            tier: BackingTier::HostDdr5,
            units: Vec::new(),
            pinned_by_restore: false,
        })
        .expect_err("duplicate detached snapshot_id with unreleased slots must be rejected");
    assert!(matches!(detached_dup.error, KvPagingError::Rejected(_)));
    assert_eq!(detached_dup.snapshot.snapshot_id, snap_id);

    // 2. Second step while 2nd failure is still armed: MUST NOT falsely report Ready!
    assert!(matches!(
        coord.step_restore_nonblocking(601, &mut vault, mk_fetch),
        Err(KvPagingError::Rejected(_))
    ));
    assert_eq!(coord.unreleased_vault_slot_count(), 1);
    assert_eq!(
        coord.restoring_conversations()[&601].state,
        RestoreState::Restoring
    );
    assert_eq!(vault.remaining_failures, 0);

    // 3. Fault cleared -> retry releases leg 0 cleanly, empties tracker, and completes as Ready!
    assert_eq!(
        coord.step_restore_nonblocking(601, &mut vault, mk_fetch)?,
        RestoreState::Ready
    );
    assert_eq!(coord.unreleased_vault_slot_count(), 0);
    assert_eq!(vault.vault_free_slots(0)?, 4);
    assert_eq!(vault.vault_free_slots(1)?, 4);
    assert_eq!(coord.accounting().restores_completed, 1);
    assert_eq!(coord.accounting().vault_copies_deleted_after_restore, 1);

    // Also verify explicit `retry_unreleased_vault_slots` works on a detached LRU-drop failure!
    let mut stx2 = MigrationTx::reserve_store(
        951,
        64,
        64,
        vec![(0, 1)],
        &store_specs,
        Vec::new(),
        &mut vault,
        &mut fences,
    )?;
    stx2.submit_store(
        &[
            VaultStoreReq {
                vault_id: 0,
                slot: stx2.legs[0].slot,
                generation: stx2.legs[0].generation,
                bank_ranges: vec![DeviceRange { addr: 0, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: 1,
                slot: stx2.legs[1].slot,
                generation: stx2.legs[1].generation,
                bank_ranges: vec![DeviceRange { addr: 4096, bytes: 4096 }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ],
        &mut vault,
    )?;
    stx2.poll(&mut vault, &mut fences)?;
    assert!(stx2.is_committed());
    let snap2 = coord.record_vaulted_snapshot(VaultedSnapshot {
        shared_prefix: None,
        snapshot_id: 89,
        kind: SnapshotKind::Prompt,
        last_use: 1,
        tokens: seq_tokens(400, 64),
        tier: BackingTier::HostDdr5,
        units: vec![VaultedUnit {
            logical_unit_idx: 0,
            native_unit_rows: 64,
            tier: BackingTier::HostDdr5,
            legs: stx2
                .legs
                .iter()
                .map(|l| VaultSlotBinding {
                    vault_id: l.vault_id,
                    owner_rank: l.owner_rank,
                    format_tag: l.format_tag,
                    slot: l.slot,
                    generation: l.generation,
                    subpage_rows: l.subpage_rows,
                })
                .collect(),
        }],
        pinned_by_restore: false,
    })?;
    vault.remaining_failures = 1;
    assert_eq!(coord.drop_lru_vault_snapshot(&mut vault)?, Some(snap2));
    assert_eq!(vault.vault_free_slots(1)?, 4, "sibling leg 1 released during LRU drop");
    assert_eq!(vault.vault_free_slots(0)?, 3, "failed leg 0 retained during LRU drop");
    assert_eq!(coord.unreleased_vault_slot_count(), 1);
    assert_eq!(coord.retry_unreleased_vault_slots(&mut vault)?, 1);
    assert_eq!(coord.unreleased_vault_slot_count(), 0);
    assert_eq!(vault.vault_free_slots(0)?, 4);
    Ok(())
}

/// `#53410` `[IMPORTANT] #3` + `[NIT] #10`:
/// Claude `#53988` `[IMPORTANT] #2` & OCR `#5593` #4 + `[NIT] #5`:
/// - Under BOTH `ReuseRule::EXACT` AND `ReuseRule::paged(64)`, a Turn sharing pages with its
///   retained Prompt NEVER retires the Prompt (because Landing 1's vault only matches whole
///   vaulted snapshots — retiring the Prompt would force regenerates and branches at the Prompt
///   to miss cold!).
/// - Once the Prompt is no longer sharing (e.g. replaced/evicted from the Prompt bank), the sole-
///   owner Turn vaults cleanly across multi-step eviction, and a mid-eviction third-party fork
///   rolls back cleanly without losing either snapshot.
#[test]
fn shared_prompt_is_preserved_across_all_reuse_rules_and_sole_turn_vaults_cleanly()
-> Result<(), KvPagingError> {
    let leg_specs = [tx::StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: 64,
    }];
    let mk_store = |pages: &[u32], legs: &[ComponentLeg]| {
        vec![VaultStoreReq {
            vault_id: legs[0].vault_id,
            slot: legs[0].slot,
            generation: legs[0].generation,
            bank_ranges: vec![DeviceRange {
                addr: u64::from(pages[0]) * 4096,
                bytes: 4096,
            }],
            producer_ready_token: 0,
            device_id: 0,
        }]
    };

    // Case 1 & 2: Under BOTH `ReuseRule::EXACT` and `ReuseRule::paged(64)`, evicting a Turn that
    // shares pages with its Prompt MUST keep the Prompt intact so exact regenerate (with retained
    // `After` logits!) AND branch at the Prompt both hit 100% of the Prompt.
    for rule in [
        cuteafd_core::prefix::ReuseRule::EXACT,
        cuteafd_core::prefix::ReuseRule::paged(64),
    ] {
        let mut family = CpuTestFamily::new(64, 8);
        family.layout.rule = rule;
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: true },
            None,
        )
        .unwrap();
        let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            ..Default::default()
        });

        let prompt = seq_tokens(10, 64);
        let mut turn = prompt.clone();
        turn.extend(seq_tokens(11, 64));
        let p = cache
            .admit(&family, &turn, 128, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        family.override_commit = Some(64);
        assert!(
            cache
                .capture(
                    &family,
                    SnapshotKind::Prompt,
                    &prompt,
                    &p,
                    After { logits: Some(std::sync::Arc::from([0.5f32, 1.5])), greedy: Some(7) },
                )
                .unwrap()
        );
        family.override_commit = Some(128);
        assert!(cache.capture(&family, SnapshotKind::Turn, &turn, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();

        // Evict strictly from Turn bank: Prompt MUST NOT be dropped!
        let anchor = cache.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
        let turn_id = cache.oldest_entry_in_bank(SnapshotKind::Turn, None).unwrap();
        assert_eq!((cache.pool().free(), cache.pool().refs(p.pages[0])), (6, 2));
        let ev = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Turn),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        let EvictOutcome::MovedToVault {
            snapshot_id, evicted_entry, units_moved: 1, vault_lru_dropped: 0,
        } = ev else {
            panic!("expected one private Turn unit to move, got {ev:?}");
        };
        assert_eq!(evicted_entry, turn_id);
        let snap = &coord.vaulted_snapshots()[&snapshot_id];
        assert_eq!(snap.kind, SnapshotKind::Turn);
        assert_eq!(snap.tokens, turn);
        assert_eq!(snap.binding(), Some((anchor, 1)));
        assert_eq!(snap.units.len(), 1);
        assert_eq!(snap.units[0].logical_unit_idx, 1);
        assert_eq!(vault.total_writes_submitted, 1);
        assert_eq!(coord.accounting().card_clean_drops, 0);
        assert_eq!(cache.pool().free(), 7);
        assert_eq!(cache.pool().refs(p.pages[0]), 1);
        assert_eq!(cache.pool().refs(p.pages[1]), 0);
        assert_eq!(cache.oldest_entry_in_bank(SnapshotKind::Prompt, None), Some(anchor));
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 0);
        assert_eq!(
            cache.retained_bank_entries(SnapshotKind::Prompt),
            1,
            "rule {rule:?}: Prompt must remain intact when Turn shares its pages"
        );
        // Exact regenerate of Prompt hits all 64 tokens (with retained logits!).
        assert_eq!(cache.peek(&prompt, false), 64);
        assert_eq!(cache.peek(&prompt, true), 64);
        // Branch at Prompt hits all 64 tokens!
        let mut branch = prompt.clone();
        branch.push(999);
        assert_eq!(cache.peek(&branch, false), 64);
        let fork = cache.admit(&family, &branch, 128, false, |pages| CpuPlacement { pages }).unwrap();
        assert_eq!(fork.resume, 64);
        assert_eq!(fork.placement.pages[0], p.pages[0]);
        cache.release(&family, &fork.placement.pages).unwrap();
        assert_eq!(coord.drop_lru_vault_snapshot(&mut vault)?, Some(snapshot_id));
        assert_eq!(vault.vault_free_slots(0)?, 8);
        assert_eq!(cache.peek(&branch, false), 64, "dropping the Turn cannot retire its Prompt");

        // Without a private page, an exact Turn cannot be vaulted or replace its Prompt.
        family.override_commit = Some(64);
        let p = cache.admit(&family, &branch, 128, false, |pages| CpuPlacement { pages }).unwrap().placement;
        assert!(cache.capture(&family, SnapshotKind::Turn, &prompt, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();
        let ev = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache, &family, &mut vault, Some(SnapshotKind::Turn), None, &leg_specs, mk_store, 8,
        )?;
        assert!(matches!(ev, EvictOutcome::DroppedCleanly { .. }));
        assert_eq!(cache.oldest_entry_in_bank(SnapshotKind::Prompt, None), Some(anchor));
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 0);
        assert_eq!(vault.total_writes_submitted, 1);
        assert_eq!(cache.peek(&branch, false), 64);
        // Now the surviving Prompt is sole owner of its page and can vault cleanly under pressure!
        let ev_prompt = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Prompt),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        assert!(matches!(ev_prompt, EvictOutcome::MovedToVault { units_moved: 1, .. }));
        assert_eq!(cache.pool().free(), 8);
    }

    // Paged reuse keeps both Prompt frontiers. Only the final private unit moves,
    // and a subsequent fork has to reclaim card room without losing its anchor.
    {
        let mut family = CpuTestFamily::new(64, 6);
        family.layout.rule = cuteafd_core::prefix::ReuseRule::paged(64);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        ).unwrap();
        let layouts = [KvVaultLayout::new(2, 1, plain_page(64, 64), 1).unwrap()];
        let mem = Arc::new(Mutex::new(vec![0xA5; 6 * 4096]));
        let mut vault = HostDdr5Vault::new(&layouts, true, Some(mem))?;
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5, native_unit_rows: 64, max_evict_units_per_step: 1,
            ..Default::default()
        });
        let turn = seq_tokens(150, 192);
        let build = |pages| CpuPlacement { pages };
        let p = cache.admit_cold(&family, 192, 192, build).unwrap().placement;
        for (len, kind) in [(64, SnapshotKind::Prompt), (128, SnapshotKind::Prompt), (192, SnapshotKind::Turn)] {
            family.override_commit = Some(len);
            assert!(cache.capture(&family, kind, &turn[..len], &p, After::default()).unwrap());
        }
        let system = cache.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
        let anchor = cache.oldest_entry_in_bank(SnapshotKind::Prompt, Some(system)).unwrap();
        cache.release(&family, &p.pages).unwrap();
        let ev = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache, &family, &mut vault, Some(SnapshotKind::Turn), Some(anchor), &leg_specs, mk_store, 8,
        )?;
        let EvictOutcome::MovedToVault { snapshot_id, units_moved: 1, .. } = ev else { panic!("{ev:?}") };
        assert_eq!(coord.vaulted_snapshots()[&snapshot_id].binding(), Some((anchor, 2)));
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Prompt), 2);
        assert_eq!(cache.pool().free(), 4);

        let fill = seq_tokens(900, 256);
        let p2 = cache.admit_cold(&family, 256, 256, build).unwrap().placement;
        family.override_commit = Some(256);
        assert!(cache.capture(&family, SnapshotKind::Prompt, &fill, &p2, After::default()).unwrap());
        cache.release(&family, &p2.pages).unwrap();
        assert_eq!(cache.pool().free(), 0);
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 512).unwrap(), 64);
        let lease = reserve.lease(192, 64, 1, 384).unwrap();
        let forked = coord.restore_then_fork_step(
            &mut cache, &family, &mut reserve, &[], &lease, false, 212, snapshot_id,
            192, 256, &mut vault, build,
            |logical, frames, legs| {
                assert_eq!(logical, 2);
                vec![VaultFetchReq {
                    vault_id: legs[0].vault_id, slot: legs[0].slot, generation: legs[0].generation,
                    dst_ranges: vec![(0, DeviceRange { addr: u64::from(frames[0].0) * 4096, bytes: 4096 })],
                    device_id: 0,
                }]
            }, 8,
        )?.expect("reclaim filler for suffix");
        assert_eq!(&forked[..2], &p.pages[..2]);
        assert_eq!(forked.len(), 4);
        assert!(cache.has_vault_prefix(anchor, 2));
        cache.release(&family, &forked).unwrap();
        assert_eq!(cache.pool().free(), 4);
    }

    // Case 3: Sole-owner Turn (after Prompt bank replaces/evicts its Prompt) vaults cleanly across
    // multi-step eviction, rolling back cleanly on a mid-eviction fork and completing infallibly.
    {
        let mut family = CpuTestFamily::new(64, 8);
        family.layout.rule = cuteafd_core::prefix::ReuseRule::paged(64);
        let mut cache: PrefixCache<NoopCopy> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, min_tokens: 64, mark_slots: 0, keep_logits: false },
            None,
        )
        .unwrap();
        let layouts = [KvVaultLayout::new(8, 1, plain_page(64, 64), 1).unwrap()];
        let mut vault = HostDdr5Vault::new_metadata_only_for_test(BackingTier::HostDdr5, &layouts)?;
        let mut coord = KvTierCoordinator::new(KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: 64,
            max_evict_units_per_step: 1, // 2-unit Turn takes 2 steps!
            ..Default::default()
        });

        let turn = seq_tokens(30, 128);
        let p = cache
            .admit(&family, &turn, 128, false, |pages| CpuPlacement { pages })
            .unwrap()
            .placement;
        family.override_commit = Some(128);
        assert!(cache.capture(&family, SnapshotKind::Turn, &turn, &p, After::default()).unwrap());
        cache.release(&family, &p.pages).unwrap();

        let ev1 = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Turn),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        assert!(matches!(ev1, EvictOutcome::InProgress { units_moved_total: 1, .. }));

        // Third-party request forks unit 0 -> Step 2 MUST roll back keeping Turn on card!
        let mut fork_q = turn[..64].to_vec();
        fork_q.push(999);
        let fork = cache
            .admit(&family, &fork_q, 128, false, |pages| CpuPlacement { pages })
            .unwrap();
        let ev2 = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Turn),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        assert!(matches!(ev2, EvictOutcome::RolledBack { .. }));
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 1);
        cache.release(&family, &fork.placement.pages).unwrap();

        // Complete cleanly across 2 steps.
        let ev3 = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Turn),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        assert!(matches!(ev3, EvictOutcome::InProgress { units_moved_total: 1, .. }));
        let ev4 = coord.evict_inactive_snapshot_to_vault_in_bank(
            &mut cache,
            &family,
            &mut vault,
            Some(SnapshotKind::Turn),
            None,
            &leg_specs,
            mk_store,
            8,
        )?;
        assert!(matches!(ev4, EvictOutcome::MovedToVault { units_moved: 2, .. }));
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 0);
        assert_eq!(cache.pool().free(), 8, "all pages freed cleanly at final flip");
    }
    Ok(())
}
