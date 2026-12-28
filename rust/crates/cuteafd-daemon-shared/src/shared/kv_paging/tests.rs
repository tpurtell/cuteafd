//! `#1521` Landing 1 CPU Unit Gate Suite (`design.md` §7.1, zero GPU required).
//!
//! PR 1/3 + PR 2/3 slices: RACT net complete-bundle admission, `BackingVault` (`HostDdr5Vault` /
//! `SparkRdmaVault` over `#1519`), atomic `MigrationTx`, dual-fence `FrameFenceTracker`,
//! `PortBudget` pacing, and OS/condvar `ProgressDriver`.

use super::*;
use crate::shared::memory::device::{Device, Stream as DeviceStream};
use crate::shared::prefix::remote_copy::{
    tests::make_mock_cluster_with_retained, ProducerReady, VaultLimits, VaultStatus,
};
use cuteafd_core::prefix::{OpenPageRows, ReuseRule};
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout, REMOTE_ARENA_THP_BYTES};
use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
use cuteafd_core::BmsPageLayout;
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners, PrefixCache, PrefixConfig};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_transport::remote_arena::port_budget::{Class, Credit, Limits, PortBudget, TURN_AFTER};
use cuteafd_transport::remote_arena::{SharedPortPressure, SharedPortState};
use cuteafd_transport::wait_policy::HostWait;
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
        drives: Arc<AtomicU64>,
        notify_on_drive: Option<WakeSignal>,
    }
    impl ProgressParticipant for AlwaysProgressing {
        fn name(&self) -> &str {
            "always_progressing"
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            self.drives.fetch_add(1, Ordering::Relaxed);
            if let Some(ref wake) = self.notify_on_drive {
                wake.notify();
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
        let drives = Arc::new(AtomicU64::new(0));
        let participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(AlwaysProgressing {
            drives: Arc::clone(&drives),
            notify_on_drive: self_notify.then(|| wake.clone()),
        })];
        let handle = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake,
            participants,
            HostWait::Spin,
            Duration::from_millis(5),
            Duration::from_millis(40),
        )
        .unwrap();
        let err = handle.shutdown_and_join().unwrap_err();
        let total_drives = drives.load(Ordering::Relaxed);
        match err {
            DriverShutdownError::TimedOutNonQuiescent {
                pending_participants,
                stats,
                ..
            } => {
                assert_eq!(pending_participants, vec!["always_progressing".to_string()]);
                assert!(
                    stats.condvar_waits >= 2,
                    "self_notify={self_notify}: shutdown must pace via Condvar::wait_timeout (got {stats:?})"
                );
                assert!(
                    total_drives < 100,
                    "self_notify={self_notify}: shutdown must NOT busy-spin (got {total_drives} drive calls)"
                );
                assert!(
                    stats.drive_rounds < 100,
                    "self_notify={self_notify}: bounded rounds expected (got {})",
                    stats.drive_rounds
                );
            }
            other => panic!("expected TimedOutNonQuiescent, got {other:?}"),
        }
    }

    // 2. Foreground `ProgressDriver::run_until_quiescent` under shutdown also paces without spinning.
    {
        let wake = WakeSignal::new();
        wake.shutdown_with_timeout(Duration::from_millis(35));
        let drives = Arc::new(AtomicU64::new(0));
        let driver = ProgressDriver::new(wake, Duration::from_millis(5));
        let mut participants: Vec<Box<dyn ProgressParticipant>> = vec![Box::new(AlwaysProgressing {
            drives: Arc::clone(&drives),
            notify_on_drive: None,
        })];
        let err = driver
            .run_until_quiescent(&mut participants, HostWait::Spin, Duration::from_secs(2))
            .unwrap_err();
        assert!(matches!(err, KvPagingError::Transport { quiescent: false, .. }));
        assert!(
            drives.load(Ordering::Relaxed) < 100,
            "run_until_quiescent during shutdown must not busy-spin (got {} drives)",
            drives.load(Ordering::Relaxed)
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
