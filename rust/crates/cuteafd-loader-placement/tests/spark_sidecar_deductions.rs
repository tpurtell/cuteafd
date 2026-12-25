//! Isolated integration test: `LIVE` and `SIDECAR_DEDUCTIONS` are process-wide `OnceLock`s.
use cuteafd_core::memory_policy::MemoryPolicy;
use cuteafd_loader_placement::serving_capacity::spark_memory::{
    census_parts, install_samples, install_sidecar_deductions, live_bytes, live_bytes_for,
    live_parts, live_parts_for, runtime_bytes, runtime_parts, runtime_physical_bytes,
    set_carveout_enabled, sidecar_deduction_for_rank,
};

#[test]
fn process_wide_sidecar_deductions_apply_once_across_all_runtime_entrypoints() -> anyhow::Result<()> {
    let hosts = vec!["ostrich".to_owned(), "dodo".to_owned()];
    let ord0 = 100u64 << 30;
    let ord1 = 110u64 << 30;
    let ord2 = 115u64 << 30;
    let carv0 = 4u64 << 20;
    let carv1 = 2u64 << 20;
    let carv2 = 2u64 << 20;
    let samples = format!(
        r#"[{{"bytes":{ord0},"boot_id":"a","age_seconds":0,"carveout_bytes":{carv0}}},
            {{"bytes":{ord1},"boot_id":"b","age_seconds":0,"carveout_bytes":{carv1}}},
            {{"bytes":{ord2},"boot_id":"c","age_seconds":0,"carveout_bytes":{carv2}}}]"#
    );

    // Before installation: deductions are 0 and census/runtime behavior is unchanged.
    assert_eq!(sidecar_deduction_for_rank(0), 0);
    assert_eq!(sidecar_deduction_for_rank(2), 0);
    let census0 = census_parts("ostrich")?;
    let census1 = census_parts("dodo")?;
    assert_eq!(runtime_parts(&hosts)?, vec![census0, census1]);

    // Install deductions: rank 0 = ASR (~2.74 GiB), rank 1 = 0, rank 2 = TTS (~2.90 GiB).
    let d0 = 2_941_000_000u64;
    let d2 = 3_116_000_000u64;
    install_sidecar_deductions(&[d0, 0, d2])?;
    // Idempotent reinstall succeeds; mismatch fails closed.
    install_sidecar_deductions(&[d0, 0, d2])?;
    assert!(install_sidecar_deductions(&[d0, 1, d2]).is_err());
    assert_eq!(sidecar_deduction_for_rank(0), d0);
    assert_eq!(sidecar_deduction_for_rank(1), 0);
    assert_eq!(sidecar_deduction_for_rank(2), d2);
    assert_eq!(sidecar_deduction_for_rank(3), 0);

    // 1. Census fallback path (before `install_samples`): deducts strictly from `available`,
    //    preserving `carveout` untouched and leaving pure `census_parts` unmodified.
    assert_eq!(census_parts("ostrich")?, census0);
    assert_eq!(
        runtime_parts(&hosts)?,
        vec![(census0.0 - d0, census0.1), census1]
    );
    assert_eq!(
        runtime_bytes(&hosts)?,
        vec![(census0.0 - d0) + census0.1, census1.0 + census1.1]
    );
    assert_eq!(
        runtime_physical_bytes(&hosts, 2)?,
        vec![(census0.0 - d0) + census0.1, census1.0 + census1.1]
    );

    // 2. Live sample path (after `install_samples`): deducts EXACTLY ONCE across
    //    `live_parts*`, `live_bytes*`, `runtime_parts`, `runtime_bytes`, `runtime_physical_bytes`.
    install_samples(&samples)?;
    set_carveout_enabled(true);
    assert_eq!(
        live_parts(2)?,
        Some(vec![(ord0 - d0, carv0), (ord1, carv1)])
    );
    assert_eq!(
        live_bytes(2)?,
        Some(vec![(ord0 - d0) + carv0, ord1 + carv1])
    );
    assert_eq!(
        live_parts_for(3, 2)?,
        Some(vec![(ord0 - d0, carv0), (ord1, carv1), (ord2 - d2, 0)])
    );
    assert_eq!(
        live_bytes_for(3, 2)?,
        Some(vec![(ord0 - d0) + carv0, ord1 + carv1, ord2 - d2])
    );
    assert_eq!(
        runtime_parts(&hosts)?,
        vec![(ord0 - d0, carv0), (ord1, carv1)]
    );
    assert_eq!(
        runtime_bytes(&hosts)?,
        vec![(ord0 - d0) + carv0, ord1 + carv1]
    );
    assert_eq!(
        runtime_physical_bytes(&hosts, 3)?,
        vec![(ord0 - d0) + carv0, ord1 + carv1, ord2 - d2]
    );

    // 3. Explicit `SPARK_MEMORY_CAP`: deducts ONCE from cap and fails closed when deduction > cap.
    let cap = 64u64 << 30;
    MemoryPolicy { spark_cap: Some(cap), ..Default::default() }.scoped(|| {
        assert_eq!(runtime_parts(&hosts)?, vec![(cap - d0, 0), (cap, 0)]);
        assert_eq!(runtime_bytes(&hosts)?, vec![cap - d0, cap]);
        assert_eq!(runtime_physical_bytes(&hosts, 3)?, vec![cap - d0, cap, cap - d2]);
        anyhow::Ok(())
    })?;
    let too_small_cap = d0 - 1;
    MemoryPolicy { spark_cap: Some(too_small_cap), ..Default::default() }.scoped(|| {
        assert!(runtime_parts(&hosts).is_err());
        assert!(runtime_bytes(&hosts).is_err());
        assert!(runtime_physical_bytes(&hosts, 3).is_err());
    });

    Ok(())
}
