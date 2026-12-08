//! CPU-only coverage of the #317 admission geometry and named per-rank owner.
use super::*;
use crate::placement::planner::{Context, Location, Phase};
use crate::plan::testing::{write_v4_pro_exl3_snapshot, write_v4_pro_mxfp4_snapshot};
use crate::serving_capacity::decode_graph_buckets::BucketsMode;
use cuteafd_core::attention::AttentionPrecision;

const EXACT: [u64; 2] = [1_454_204_160; 2];
const BUCKETED: [u64; 2] = [788 << 20, 740 << 20];

fn pro_inputs() -> V4Inputs {
    let dir = tempfile::tempdir().unwrap();
    write_v4_pro_exl3_snapshot(dir.path());
    let catalog = crate::read_expert_catalog(dir.path()).unwrap();
    let mut cfg = DeepseekV4Config::read(dir.path(), 0).unwrap();
    // Repeat the generated fixture's layer costs at the census geometry.
    let full = expert_costs(&catalog, 0).unwrap().0[0];
    let half = expert_half_costs(&catalog).unwrap()[0];
    cfg.n_layers = 61;
    cfg.n_mtp_layers = 3;
    cfg.n_heads = 128;
    cfg.compress_ratios = (0..61).map(|i| if i < 2 { 0 } else if i % 2 == 0 { 4 } else { 128 }).collect();
    V4Inputs {
        bucket_census_programs: bucket_census_programs(&catalog, AttentionPrecision::Bf16, [188, 188].into_iter()),
        serving_context: Context::pinned(1_048_576), max_context: 1_048_576, requested_pool: None,
        attention: Some(AttentionPlacement::Context), context: Some(V4Context::default()),
        prefill_rows: 2752, sequences: 16, cache_stages: 3,
        experts: vec![full; 61], draft: vec![full; 3], experts_half: vec![half; 61], draft_half: vec![half; 3],
        onboard: Onboard::Layers(16), ..super::default_tests::plan_inputs(&cfg)
    }
}

fn check(input: &V4Inputs, expected: [u64; 2], fallback: Option<[u64; 2]>) -> u64 {
    let admitted = prepare(input).unwrap().admit(production_request(input)).unwrap();
    assert_eq!(admitted.graph_policies.iter().map(|p| p.bytes).collect::<Vec<_>>(), expected);
    assert_eq!(admitted.exact_graph_fallback.as_deref(), fallback.as_ref().map(|r| r.as_slice()));
    for (rank, bytes) in expected.into_iter().enumerate() {
        let items = admitted.solved.items_at(Location::coordinator(rank as u8), Phase::Growth).unwrap();
        let priced: Vec<_> = items.iter().filter(|item| item.group.starts_with("graph reserve")).map(|i| i.bytes).collect();
        assert_eq!(priced, [bytes], "solver graph charge on rank {rank}");
    }
    admitted.solved.pool_tokens
}

#[test]
fn pro_bucket_reserve_prices_each_onboard_choice_before_sizing_kv() {
    let mut input = pro_inputs();
    for count in [15, 16, 17] {
        input.onboard = Onboard::Layers(count);
        input.decode_graph_buckets = BucketsMode::Off;
        let exact_pool = check(&input, EXACT, None);
        for mode in [BucketsMode::Auto, BucketsMode::On] {
            input.decode_graph_buckets = mode;
            let pool = if count == 16 { check(&input, BUCKETED, Some(EXACT)) } else { check(&input, EXACT, None) };
            if count == 16 { assert!(pool > exact_pool); } else { assert_eq!(pool, exact_pool); }
        }
    }
}

#[test]
fn pro_bucket_reserve_requires_the_measured_topology() {
    let input = pro_inputs();
    for unmeasured in [
        V4Inputs { bucket_census_programs: false, ..input.clone() },
        V4Inputs { sequences: 8, ..input.clone() },
        V4Inputs { spark_ranks: 4, ..input.clone() },
        V4Inputs { attention: Some(AttentionPlacement::Heads), ..input.clone() },
        V4Inputs { prefill_waves: 1, ..input.clone() },
    ] {
        check(&unmeasured, EXACT, None);
    }
    for (decode_graphs, decode_rows) in [(false, 64), (true, 129)] {
        let forced = V4Inputs { decode_graph_buckets: BucketsMode::On, decode_graphs, decode_rows, ..input.clone() };
        let error = prepare(&forced).err().expect("unsupported forced buckets").to_string();
        assert!(error.contains("requires decode graphs and at most 128"), "{error}");
    }
    let wide = V4Inputs { decode_graph_buckets: BucketsMode::On, decode_rows: 128, spark_decode_rows: 128, ..input.clone() };
    let wide_expected: [u64; 2] = crate::serving_capacity::v4_graphs::v4_reserves_for_rows(2, true, true, 128)
        .unwrap()
        .try_into()
        .unwrap();
    assert!(wide_expected[0] > EXACT[0] && wide_expected[1] > EXACT[1],
        "wide m128 reserve must scale above m64 exact reserve: {wide_expected:?} vs {EXACT:?}");
    check(&wide, wide_expected, None);
    let wide_auto = V4Inputs { decode_graph_buckets: BucketsMode::Auto, decode_rows: 128, spark_decode_rows: 128, ..input.clone() };
    check(&wide_auto, wide_expected, None);
}

#[test]
fn pro_bucket_reserve_checks_selected_programs_on_each_gpu() {
    let dir = tempfile::tempdir().unwrap();
    write_v4_pro_exl3_snapshot(dir.path());
    let catalog = crate::read_expert_catalog(dir.path()).unwrap();
    let check = |sms: &[u32], precision| bucket_census_programs(&catalog, precision, sms.iter().copied());
    assert!(check(&[188, 188], AttentionPrecision::Bf16));
    for sms in [&[188][..], &[170, 188], &[188, 170], &[188, 188, 188]] {
        assert!(!check(sms, AttentionPrecision::Bf16));
    }
    assert!(!check(&[188, 188], AttentionPrecision::Fp8));
    let native = tempfile::tempdir().unwrap();
    write_v4_pro_mxfp4_snapshot(native.path());
    let catalog = crate::read_expert_catalog(native.path()).unwrap();
    assert!(!bucket_census_programs(&catalog, AttentionPrecision::Bf16, [188, 188].into_iter()));
}

#[test]
fn pro_bucket_reserve_honors_rank_overrides_including_exact_fallback() {
    const CHILD: &str = "CUTEAFD_V4_PRO_BUCKET_OVERRIDE_TEST";
    let cases = [
        ("66MiB", [66 << 20; 2], [66 << 20; 2]),
        ("gpu0=66MiB,gpu1=77MiB", [66 << 20, 77 << 20], [66 << 20, 77 << 20]),
        ("gpu0=66MiB", [66 << 20, BUCKETED[1]], [66 << 20, EXACT[1]]),
        ("gpu1=77MiB", [BUCKETED[0], 77 << 20], [EXACT[0], 77 << 20]),
    ];
    if let Ok(value) = std::env::var(CHILD) {
        let (_, bucketed, exact) = cases.into_iter().find(|(text, _, _)| *text == value).unwrap();
        let mut input = pro_inputs();
        input.decode_graph_buckets = BucketsMode::Off;
        check(&input, exact, None);
        for mode in [BucketsMode::Auto, BucketsMode::On] {
            input.decode_graph_buckets = mode;
            check(&input, bucketed, (bucketed != exact).then_some(exact));
        }
        return;
    }
    let test = std::thread::current().name().unwrap().to_owned();
    for (value, _, _) in cases {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test]).env(CHILD, value).env("CUTEAFD_GPU_GRAPH_RESERVE", value)
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA").env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP")
            .output().unwrap();
        assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{value}: {} {}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    }
}
