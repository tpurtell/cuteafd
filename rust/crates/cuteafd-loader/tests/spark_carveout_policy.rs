//! Isolated integration test: the CLI live samples and carveout policy are process-wide.
use cuteafd_core::memory_policy::MemoryPolicy;
use cuteafd_loader::serving_capacity::spark_memory::{
    census_parts, install_samples, live_bytes_for, live_parts_for, runtime_bytes,
    runtime_parts, runtime_physical_bytes, sample_bytes_for, sample_parts, sample_parts_for,
    serving_parts_for, set_carveout_enabled,
};

#[test]
fn live_capacity_obeys_the_resolved_carveout_policy() -> anyhow::Result<()> {
    let hosts = vec!["ostrich".to_owned(), "dodo".to_owned()];
    let samples = r#"[{"bytes":1073741824,"boot_id":"first","age_seconds":0,"carveout_bytes":4194304},
                      {"bytes":2147483648,"boot_id":"second","age_seconds":0,"carveout_bytes":2097152}]"#;
    let ordinary = [1 << 30, 2 << 30];
    let both_experts = [(1 << 30) + (4 << 20), (2 << 30) + (2 << 20)];
    let expert_and_media = [both_experts[0], ordinary[1]];

    install_samples(samples)?;
    set_carveout_enabled(false);
    assert_eq!(runtime_bytes(&hosts)?, ordinary);
    assert_eq!(runtime_parts(&hosts)?, [(ordinary[0], 0), (ordinary[1], 0)]);
    assert_eq!(runtime_physical_bytes(&hosts[..1], 2)?, ordinary);
    assert_eq!(sample_bytes_for(samples, 2)?, ordinary);
    assert_eq!(sample_parts_for(samples, 2)?, [(ordinary[0], 0), (ordinary[1], 0)]);
    assert_eq!(sample_parts(samples)?, [(ordinary[0], 0), (ordinary[1], 0)]);
    assert_eq!(live_parts_for(2, 2)?, Some(vec![(ordinary[0], 0), (ordinary[1], 0)]));
    assert_eq!(census_parts("dodo")?.1, 0);
    assert!(serving_parts_for(6).iter().all(|&(_, carveout)| carveout == 0));
    install_samples(samples)?;

    set_carveout_enabled(true);
    assert_eq!(runtime_bytes(&hosts)?, both_experts);
    assert_eq!(runtime_parts(&hosts)?, [(ordinary[0], 4 << 20), (ordinary[1], 2 << 20)]);
    assert_eq!(runtime_physical_bytes(&hosts[..1], 2)?, expert_and_media);
    assert_eq!(sample_bytes_for(samples, 1)?, expert_and_media);
    assert_eq!(sample_parts_for(samples, 1)?, [(ordinary[0], 4 << 20), (ordinary[1], 0)]);
    assert_eq!(live_bytes_for(2, 0)?, Some(ordinary.to_vec()));
    assert_eq!(live_parts_for(2, 1)?, Some(vec![(ordinary[0], 4 << 20), (ordinary[1], 0)]));
    assert_eq!(census_parts("dodo")?.1, 2_143_289_344);
    MemoryPolicy { spark_cap: Some(512 << 20), ..Default::default() }.scoped(|| {
        assert_eq!(runtime_bytes(&hosts)?, [512 << 20; 2]);
        // Zero double credit: explicit SPARK_MEMORY_CAP zeroes carveout even when carveout is enabled.
        assert_eq!(runtime_parts(&hosts)?, [(512 << 20, 0); 2]);
        anyhow::Ok(())
    })?;
    Ok(())
}
