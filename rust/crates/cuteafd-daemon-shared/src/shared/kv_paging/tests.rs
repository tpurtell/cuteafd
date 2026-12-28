//! `#1521` Landing 1 CPU Unit Gate Suite (`design.md` §7.1, zero GPU required).
//!
//! PR 1/3 slice: RACT net complete-bundle admission, scarcest-component capacity bounds,
//! `#1518` Spark leftover accounting, and unified card-VRAM handoff to `#1520`.

use super::*;
use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
use cuteafd_core::BmsPageLayout;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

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
}
