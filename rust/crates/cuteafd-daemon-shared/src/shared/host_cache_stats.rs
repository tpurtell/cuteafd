/// The host prefix tier's counters and effective config at the top level of `/v1/stats`, in the
/// V4.1 shape, shared by every family that serves a host prefix tier (`host_cache`, `host_cache_config`; both `null` without a host tier).
pub fn add_host_cache(stats: &mut serde_json::Value, prefix: &cuteafd_engine::prefix::PrefixStats,
    config: Option<&cuteafd_hostcache::config::Config>) {
    stats["host_cache"] = serde_json::json!(prefix.host);
    stats["host_cache_config"] = serde_json::json!(config);
}

#[cfg(test)]
mod host_cache_stats_tests {
    #[test]
    fn host_tier_counters_publish_at_the_top_level_like_v41_for_every_family() {
        let mut stats = serde_json::json!({"prefix_cache": {}});
        super::add_host_cache(&mut stats, &Default::default(), None);
        assert!(stats["host_cache"].is_null() && stats["host_cache_config"].is_null(), "{stats}");
        let host = cuteafd_hostcache::metrics::Snapshot { stores_completed: 3, store_bytes: 4096, restores: 2,
            restore_bytes: 2048, host_hits: 2, device_evictions: 5, ..Default::default() };
        let prefix = cuteafd_engine::prefix::PrefixStats { host: Some(host), ..Default::default() };
        let config = cuteafd_hostcache::config::Config::default();
        super::add_host_cache(&mut stats, &prefix, Some(&config));
        for (key, value) in [("stores_completed", 3), ("store_bytes", 4096), ("restores", 2), ("restore_bytes", 2048),
            ("host_hits", 2), ("device_evictions", 5)] {
            assert_eq!(stats["host_cache"][key], value, "{key}");
        }
        assert_eq!(stats["host_cache_config"], serde_json::to_value(&config).unwrap());
        assert!(stats["prefix_cache"].is_object());
    }
}
