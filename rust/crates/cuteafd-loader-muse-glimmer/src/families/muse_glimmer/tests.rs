use super::testing::{config, fixture};
use super::*;
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout;
use std::path::Path;

#[test]
fn decode_width_obeys_verify_demand() -> Result<()> {
    use cuteafd_loader_plan::plan::{decode_rows::DecodeRowsRequest, resolve_decode_rows};

    let resolve = |requested| {
        resolve_decode_rows(
            "muse_glimmer",
            DecodeRowsRequest {
                requested,
                concurrency: 16,
                decode_lanes: 1,
                rtx_gpus: 1,
                draft_length: None,
            },
        )
    };
    assert_eq!(resolve(None)?, 64);
    assert!(resolve(Some(128)).is_err());
    assert!(resolve(Some(129)).is_err());
    assert!(resolve(Some(15)).is_err());
    Ok(())
}

#[test]
fn validates_rotary_schedule_and_cache_records() -> Result<()> {
    let mut root = config();
    let cfg = Config::parse(&root)?;
    let mut wrong_base = root.clone();
    wrong_base["text_config"]["rope_parameters"]["rope_theta"] = 10_000.into();
    assert!(Config::parse(&wrong_base).is_err());
    root["text_config"]["layer_rope_theta"][3] = 500000.into();
    assert!(Config::parse(&root).is_err());
    let mixed = KvLayout::new(
        &cfg,
        2,
        MuseKvFormats {
            full: GqaRowServingLayout::I8,
            sliding: GqaRowServingLayout::Fp8,
        },
        64,
    )?;
    assert_eq!(mixed.ring.rows, 2112);
    assert_eq!(mixed.sliding_record_bytes, 272);
    assert_eq!(mixed.geometry.ranks[0].retained_mark_bytes, 39 * 2048 * 272);
    assert_eq!(
        mixed.geometry.ranks[0].persistent_unit_bytes,
        13 * 64 * mixed.record_bytes
    );
    for format in [
        GqaRowServingLayout::Bf16,
        GqaRowServingLayout::Fp8,
        GqaRowServingLayout::I8,
    ] {
        for ranks in [1, 2] {
            let kv = KvLayout::new(
                &cfg,
                ranks,
                MuseKvFormats {
                    full: format,
                    sliding: format,
                },
                128,
            )?;
            let bytes = if format == GqaRowServingLayout::Fp8 && ranks == 2 {
                272
            } else {
                format.record_bytes(2 / ranks, 128).next_multiple_of(16) as u64
            };
            assert_eq!(kv.geometry.ranks.len(), ranks);
            let r = &kv.geometry.ranks[0];
            assert_eq!(r.persistent_unit_bytes, 13 * 64 * bytes);
            assert_eq!(r.active_state_per_sequence_bytes, 39 * 2176 * bytes);
            assert_eq!(r.retained_mark_bytes, 39 * 2048 * bytes);
        }
    }
    Ok(())
}
#[test]
fn dense_fitq2_k6() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    deployment(dir.path(), true)?;
    for ranks in [1, 2] {
        let weights = ck.weights(ranks - 1, ranks)?;
        assert_eq!(weights.dense.len(), 52 * 8);
        assert_eq!(weights.slices.len(), 52 * 4 + 3);
        assert_eq!(weights.vision.is_some(), ranks == 1);
        assert_eq!(weights.slices["lm_head.weight"].rows.len(), 202048 / ranks);
    }
    Ok(())
}
#[test]
#[ignore = "requires cached meta-models/Muse-Glimmer-1.5-30B snapshot"]
fn native_bf16() -> Result<()> {
    deployment(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?), false)?;
    let ck = Checkpoint::open(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?))?;
    let one = ck.weights(0, 1)?;
    let a = ck.weights(0, 2)?;
    let b = ck.weights(1, 2)?;
    assert_eq!(one.arena.bytes(), 55_709_561_856);
    assert_eq!(a.arena.bytes(), b.arena.bytes());
    assert_eq!(one.vision.as_ref().unwrap().bytes(), 3_843_691_616);
    assert_eq!(one.vision.unwrap().bytes(), a.vision.unwrap().bytes());
    assert!(b.vision.is_none());
    assert_eq!(
        one.arena.bytes() + 2 * 6656 * (202048 + 4 * 52 + 1),
        a.arena.bytes() * 2
    );
    Ok(())
}

fn deployment(path: &Path, fitq: bool) -> Result<()> {
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        testing::{env::SimCluster, BudgetedPlanInput},
    };
    let input = BudgetedPlanInput::open_with_families(path, crate::FAMILIES)?;
    for ranks in [1, 2] {
        let mut opts = SimCluster::zero_spark(ranks).plan_options();
        opts.decode_rows = Some(64);
        let report = input.plan(&opts)?;
        assert!(
            report.executable(),
            "{:?} {:?} {:?}",
            report.config_error,
            report.hints,
            report.unclassified
        );
        let options = DeploymentOptions {
            rtx_gpus: ranks,
            speculator: "off".into(),
            ..Default::default()
        };
        let deployment = DeploymentSpec::from_report(&report, &options)?;
        assert_eq!(deployment.spark_ranks, 0);
        assert_eq!(deployment.decode_rows, 64);
        assert_eq!(deployment.family, "muse_glimmer");
        assert_eq!(deployment.prefill_unit_rows, 4096);
        assert!(report.host_budget_bytes > 0);
        assert!(report.encoder.as_ref().unwrap().vision_on());
        assert_eq!(report.fitq2.is_some(), fitq);
        if let Some(inventory) = report.fitq2 {
            assert_eq!(inventory.routed_bytes, 0);
            assert_eq!(inventory.resident_accounting.unwrap().other_bytes, 0);
        }
        let layout = report.memory_layout.unwrap();
        assert_eq!(layout.devices.len(), ranks);
        assert!(layout.pool_tokens > 0);
        for device in layout.devices {
            assert!(device.used_bytes() <= device.capacity_bytes);
            let bytes = |group: &str| {
                device
                    .items
                    .iter()
                    .filter(|i| i.group.starts_with(group))
                    .map(|i| i.bytes)
                    .sum::<u64>()
            };
            assert_eq!(bytes("cuBLAS handles"), 0);
            assert_eq!(bytes("BLAS device initialization"), 0);
            assert_eq!(bytes("shared/blas/linear"), 0);
            assert_eq!(bytes("Glimmer vision AOT modules"), 0);
            assert_eq!(
                bytes("CUDA modules"),
                if device.index == 0 {
                    84 << 20
                } else {
                    82 << 20
                }
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built cuteafd CLI"]
fn cli_dense_fitq_deployment() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let binary = std::env::var("CUTEAFD_BIN")?;
    for gpus in ["1", "2"] {
        let output = std::process::Command::new(&binary)
            .arg("plan")
            .arg(dir.path())
            .args([
                "--rtx",
                gpus,
                "--spark-ranks",
                "0",
                "--no-speculator",
                "--vision",
                "auto",
                "--audio",
                "off",
                "--layout",
                "--deployment",
                "--require-ready",
            ])
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(plan["family"], "muse_glimmer");
        assert_eq!(plan["rtx_gpus"], gpus.parse::<u64>()?);
    }
    Ok(())
}

#[test]
fn admission_respects_capacity_and_optional_owners() -> Result<()> {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    use cuteafd_loader_plan::plan::{
        testing::{BudgetedPlanInput, SimCluster},
        MediaMode,
    };
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let mut opts = SimCluster::zero_spark(1).context(32768).plan_options();
    opts.vision = MediaMode::Off;
    let layout = opts.layout.as_mut().unwrap();
    layout.host_cache_bytes = Some(0);
    layout.glimmer_kv = MuseKvFormats {
        full: GqaRowServingLayout::Fp8,
        sliding: GqaRowServingLayout::I8,
    };
    let report = input.plan(&opts)?;
    assert!(report.executable(), "{:?}", report.hints);
    assert_eq!(report.decode_rows, 64);
    assert_eq!(report.host_budget_bytes, 0);
    let graph_owners = |report: &cuteafd_loader_plan::plan::PlanReport| {
        report.memory_layout.as_ref().unwrap().devices[0]
            .items
            .iter()
            .filter(|item| {
                cuteafd_loader_placement::placement::graph_reserve::is_source(&item.group)
            })
            .map(|item| (item.group.clone(), item.bytes))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        graph_owners(&report),
        vec![("graph reserve: glimmer.graphs.0".into(), 4 << 20)]
    );
    opts.layout.as_mut().unwrap().decode_graphs = false;
    assert!(graph_owners(&input.plan(&opts)?).is_empty());
    opts.layout.as_mut().unwrap().decode_graphs = true;
    assert_eq!(report.phase_ledger.unwrap().served_context_tokens, 32768);
    assert!(!report.encoder.unwrap().vision_on());
    let device = &report.memory_layout.as_ref().unwrap().devices[0];
    assert!(!device
        .items
        .iter()
        .any(|i| i.group == "Glimmer vision AOT modules"));
    assert!(device
        .items
        .iter()
        .any(|i| i.group == "CUDA modules" && i.bytes == 82 << 20));
    let weights = Checkpoint::open(dir.path())?.weights(0, 1)?;
    let accounting = report.fitq2.unwrap().resident_accounting.unwrap();
    assert_eq!(
        accounting.total_resident_bytes,
        weights.arena.bytes() as u64
    );
    assert_eq!(
        accounting.dense_arena_alignment_bytes,
        weights.arena.padding_bytes() as u64
    );
    opts.layout.as_mut().unwrap().glimmer_kv.full = GqaRowServingLayout::I4mr;
    let rotated = input.plan(&opts)?;
    assert!(rotated.executable(), "{:?}", rotated.hints);
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
    assert!(!input.plan(&opts)?.executable());
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Auto;
    opts.layout.as_mut().unwrap().rtx_bytes = vec![16 << 30];
    assert!(!input.plan(&opts)?.executable());
    Ok(())
}

#[test]
fn full_low_bit_geometry_preserves_sliding_and_open_pages() -> Result<()> {
    use GqaRowServingLayout::*;
    let cfg = Config::parse(&config())?;
    for full in [I4, I8I4, I4m, I8I4m, I4mr, I8I4mr] {
        let mixed = matches!(full, I8I4 | I8I4m | I8I4mr);
        let rotated = matches!(full, I4mr | I8I4mr);
        let planes = match full {
            I4m | I4mr => 2,
            I8I4m | I8I4mr => 1,
            _ => 0,
        };
        let mut digest = None;
        for ranks in [1, 2] {
            let kv = KvLayout::new(&cfg, ranks, MuseKvFormats { full, sliding: Fp8 }, 128)?;
            let heads = 2 / ranks as u64;
            let stride = (heads * if mixed { 203u64 } else { 138u64 }).next_multiple_of(16);
            let header = (heads * 66).next_multiple_of(16) * planes;
            assert_eq!(kv.record_bytes, stride);
            assert_eq!(kv.page_bytes, 64 * stride + 4 * header);
            let segment = 13 * 64 * 2 * heads * 128 * planes;
            assert_eq!(kv.open_page.map_or(0, |s| s.bytes() as u64), segment);
            let rank = &kv.geometry.ranks[0];
            assert_eq!(rank.persistent_unit_bytes, 13 * kv.page_bytes);
            assert_eq!(
                rank.active_state_per_sequence_bytes,
                39 * 2176 * kv.sliding_record_bytes + segment
            );
            assert_eq!(
                rank.retained_mark_bytes,
                39 * 2048 * kv.sliding_record_bytes + segment
            );
            assert_eq!(
                kv.signs.total_bytes(),
                if rotated {
                    13 * 256 * planes as usize
                } else {
                    0
                }
            );
            assert_eq!(kv.digest.is_some(), rotated);
            if rotated {
                assert_ne!(digest, kv.digest);
            }
            digest = kv.digest;
            assert!(KvLayout::new(
                &cfg,
                ranks,
                MuseKvFormats {
                    full,
                    sliding: full
                },
                64
            )
            .is_err());
        }
    }
    Ok(())
}

#[test]
fn vision_owner_matches_tp2_admission() -> Result<()> {
    use crate::plan::admission::vision_owner;
    use cuteafd_loader_plan::plan::{
        encoder::EncoderKind,
        testing::{BudgetedPlanInput, SimCluster},
        MediaMode,
    };

    let second = MediaMode::Rtx(Some(1));
    assert!(vision_owner(second, 1, 1).is_err());
    assert!(vision_owner(second, 2, 2).is_err());
    assert!(vision_owner(MediaMode::Rtx(Some(2)), 1, 2).is_err());
    assert_eq!(vision_owner(MediaMode::Off, 1, 2)?, None);

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let mut opts = SimCluster::zero_spark(2).context(32768).plan_options();
    let checkpoint = Checkpoint::open(dir.path())?;
    for owner in [0, 1] {
        opts.vision = MediaMode::Rtx(Some(owner));
        let report = input.plan(&opts)?;
        assert!(report.executable(), "{:?}", report.hints);
        let encoder = report.encoder.unwrap();
        assert_eq!(encoder.kind, EncoderKind::Rtx { gpu: owner });
        assert_eq!(encoder.weights, 3_843_691_616);
        assert_eq!(encoder.scratch, 991_499_520);
        for device in report.memory_layout.unwrap().devices {
            let rank = device.index as usize;
            let selected = rank == owner;
            let bytes = |group: &str| {
                device
                    .items
                    .iter()
                    .filter(|i| i.group == group)
                    .map(|i| i.bytes)
                    .sum::<u64>()
            };
            let text = checkpoint.weights(rank, 2)?.arena.bytes() as u64;
            assert_eq!(
                bytes("weight arena"),
                text + if selected { encoder.weights } else { 0 }
            );
            assert_eq!(
                bytes("vision scratch"),
                if selected { encoder.scratch } else { 0 }
            );
            assert_eq!(
                bytes("CUDA modules"),
                if selected { 84 << 20 } else { 82 << 20 }
            );
        }
    }
    Ok(())
}

use super::testing::GLIMMER_EXPORT_SHAPES;

fn glimmer_manifest(with_a8: bool, srow_bytes: u64, fitq2_input: bool) -> serde_json::Value {
    use serde_json::json;
    let mut policies = Vec::new();
    let mut programs = Vec::new();
    let mut seen_in = std::collections::BTreeSet::new();
    let mut seen_out = std::collections::BTreeSet::new();
    for &(name, k, n, side, out_dtype) in GLIMMER_EXPORT_SHAPES {
        let native = format!("trellis_{name}_fitq_q4k6");
        let input = if fitq2_input {
            format!("trellis_input_k{k}_bf16_fitq2")
        } else {
            format!("trellis_input_k{k}_bf16")
        };
        let output = format!("trellis_output_n{n}_{out_dtype}");
        let mut policy = json!({
            "shape": name,
            "input_features": k,
            "output_features": n,
            "sharded_side": side,
            "codebook": "fitq_q4k6",
            "native_program": native,
            "native_input": input,
            "output_program": output,
        });
        programs.push(json!({
            "name": format!("dense_trellis_k6_{native}"),
            "capacity_rows": 4096,
            "pointers": [
                {"name": "rotated_inputs"}, {"name": "payload"},
                {"name": "input_block_scales"}, {"name": "partial"}, {"name": "output"}
            ],
            "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
            "geometry": {
                "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                "max_rows": 4096, "split_k_blocks": 8, "splits": k.div_ceil(1024),
                "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_srow_bytes": srow_bytes
            }
        }));
        if with_a8 {
            let a8 = format!("{native}_a8");
            policy["a8_program"] = json!(a8);
            let scratch = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k).unwrap();
            programs.push(json!({
                "name": format!("dense_trellis_k6_{a8}"),
                "capacity_rows": 4096,
                "pointers": [
                    {"name": "x"}, {"name": "suh"}, {"name": "payload"},
                    {"name": "scratch"}, {"name": "output"}
                ],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": scratch},
                "geometry": {
                    "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                    "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                    "activation_precision": "int8_k128", "fused_h128_ingress": true,
                    "max_rows": 4096, "exact_row_cap": 4096,
                    "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_srow_bytes": srow_bytes
                }
            }));
        }
        if seen_in.insert(k) {
            let mut in_geom =
                json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if fitq2_input {
                in_geom["k_order"] = json!("fitq2");
            }
            programs.push(json!({
                "name": format!("dense_trellis_k6_{input}"),
                "capacity_rows": 4096,
                "pointers": [
                    {"name": "input"}, {"name": "suh"},
                    {"name": "rotated"}, {"name": "input_block_scales"}
                ],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": in_geom
            }));
        }
        if seen_out.insert((n, out_dtype)) {
            programs.push(json!({
                "name": format!("dense_trellis_k6_{output}"),
                "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": out_dtype, "max_rows": 4096}
            }));
        }
        policies.push(policy);
    }
    json!({
        "families": {
            "dense_trellis_k6": {
                "abi_version": 1,
                "fitq_srow_bytes": srow_bytes,
                "row_policies": policies,
            }
        },
        "programs": programs,
    })
}

#[test]
fn glimmer_a8_compiled_rows_and_export_shapes_match_python_exporter() -> Result<()> {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..");
    let exporter_path = repo_root.join("python/tools/aot/export_b12x_dense_trellis_k6_aot.py");
    let source = std::fs::read_to_string(&exporter_path)?;

    let a8_rows = source
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("FITQ_A8_MAX_ROWS = ")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .expect("FITQ_A8_MAX_ROWS definition in dense trellis exporter");
    assert_eq!(crate::plan::admission::FITQ_A8_COMPILED_ROWS, a8_rows);

    let f32_line = source
        .lines()
        .find(|line| line.trim_start().starts_with("F32_GEOMETRIES ="))
        .expect("F32_GEOMETRIES definition in dense trellis exporter");
    let mut exporter_shapes = Vec::new();
    let mut in_block = false;
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed == "GLIMMER_SHAPES = (" {
            in_block = true;
            continue;
        }
        if in_block {
            if trimmed == ")" {
                break;
            }
            let inner = trimmed
                .trim_end_matches(',')
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .expect("GLIMMER_SHAPES tuple entry");
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            assert_eq!(parts.len(), 4, "unexpected GLIMMER_SHAPES tuple: {trimmed}");
            let name = parts[0].trim_matches('"').to_owned();
            let k: usize = parts[1].parse()?;
            let n: usize = parts[2].parse()?;
            let side: usize = parts[3].parse()?;
            let out_dtype = if f32_line.contains(&format!("({k}, {n}, {side})")) {
                "f32"
            } else {
                "bf16"
            };
            exporter_shapes.push((name, k, n, side, out_dtype));
        }
    }
    let rust_shapes: Vec<(String, usize, usize, usize, &str)> = GLIMMER_EXPORT_SHAPES
        .iter()
        .map(|&(name, k, n, side, dt)| (name.to_owned(), k, n, side, dt))
        .collect();
    assert_eq!(rust_shapes, exporter_shapes);
    Ok(())
}

#[test]
fn fitq2_dense_staging_geometries_match_glimmer_exports_for_tp1_and_tp2() -> Result<()> {
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    let expected_tp1: std::collections::BTreeSet<_> = GLIMMER_EXPORT_SHAPES
        .iter()
        .filter(|&&(name, ..)| !name.ends_with("_tp2"))
        .map(|&(_, k, n, side, _)| (k, n, side))
        .collect();
    let expected_tp2: std::collections::BTreeSet<_> = GLIMMER_EXPORT_SHAPES
        .iter()
        .filter(|&&(name, ..)| name.ends_with("_tp2"))
        .map(|&(_, k, n, side, _)| (k, n, side))
        .collect();
    let tp1 = ck.weights(0, 1)?;
    let tp1_geoms: std::collections::BTreeSet<_> = tp1
        .dense
        .iter()
        .map(|d| {
            let [n, k] = d.local_shape;
            let side = if d.side == TrellisSide::Input { 2 } else { 1 };
            (k, n, side)
        })
        .collect();
    assert_eq!(tp1_geoms, expected_tp1);
    for rank in 0..2 {
        let tp2 = ck.weights(rank, 2)?;
        let tp2_geoms: std::collections::BTreeSet<_> = tp2
            .dense
            .iter()
            .map(|d| {
                let [n, k] = d.local_shape;
                let side = if d.side == TrellisSide::Input { 2 } else { 1 };
                (k, n, side)
            })
            .collect();
        assert_eq!(tp2_geoms, expected_tp2);
    }
    Ok(())
}

#[test]
fn exl3_prefill_exact_and_int8_admission_accounting_and_fail_closed_manifest() -> Result<()> {
    use crate::plan::admission::{dense_scratch_layout, fitq_prefill_policy};
    use cuteafd_loader_placement::{
        formats::trellis_core::ROTATED_ALIGN,
        plan::fitq_prefill::{Mode, Policy, Request},
    };
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;

    // Policy resolution on FITQ2-K6: auto defaults to Policy::Int8 (qualified on M5 F32 golden);
    // explicit int8 and core:int8 also resolve to Policy::Int8; explicit exact and core:exact
    // opt back into Policy::Exact; routed int8 is refused; decode_rows > 128 stays Exact under
    // auto and refuses explicit int8.
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Auto, 64)?, Policy::Int8);
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Exact, 64)?, Policy::Exact);
    assert_eq!(
        fitq_prefill_policy(
            &ck.source,
            Request::Parts { core: Mode::Exact, routed: Mode::Auto },
            64
        )?,
        Policy::Exact
    );
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Int8, 64)?, Policy::Int8);
    assert_eq!(
        fitq_prefill_policy(
            &ck.source,
            Request::Parts { core: Mode::Int8, routed: Mode::Auto },
            64
        )?,
        Policy::Int8
    );
    assert_eq!(
        fitq_prefill_policy(
            &ck.source,
            Request::Parts { core: Mode::Int8, routed: Mode::Exact },
            64
        )?,
        Policy::Int8
    );
    assert!(fitq_prefill_policy(
        &ck.source,
        Request::Parts { core: Mode::Auto, routed: Mode::Int8 },
        64
    )
    .is_err());
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Auto, 256)?, Policy::Exact);
    assert!(fitq_prefill_policy(&ck.source, Request::Int8, 256).is_err());

    // BF16 checkpoints stay on Policy::Exact under auto/exact and refuse explicit int8/core:int8.
    let bf16_source = cuteafd_loader_placement::plan::checkpoint::Checkpoint {
        view: None,
        snapshot: dir.path().to_path_buf(),
        config: super::testing::config(),
        quantize_config: None,
        weight_map: Default::default(),
        tensors: Vec::new(),
        missing_shards: Vec::new(),
        shard_bytes: 0,
    };
    assert_eq!(fitq_prefill_policy(&bf16_source, Request::Auto, 64)?, Policy::Exact);
    assert_eq!(fitq_prefill_policy(&bf16_source, Request::Exact, 64)?, Policy::Exact);
    assert!(fitq_prefill_policy(&bf16_source, Request::Int8, 64).is_err());
    assert!(fitq_prefill_policy(
        &bf16_source,
        Request::Parts { core: Mode::Int8, routed: Mode::Auto },
        64
    )
    .is_err());

    let with_a8 = glimmer_manifest(true, 4, true);
    let without_a8 = glimmer_manifest(false, 4, true);
    let wrong_srow = glimmer_manifest(true, 2, true);
    let natural_input = glimmer_manifest(true, 4, false);
    let a8_path = dir.path().join("PROGRAMS_a8.json");
    let no_a8_path = dir.path().join("PROGRAMS_no_a8.json");
    let natural_path = dir.path().join("PROGRAMS_natural.json");
    std::fs::write(&a8_path, serde_json::to_vec(&with_a8)?)?;
    std::fs::write(&no_a8_path, serde_json::to_vec(&without_a8)?)?;
    std::fs::write(&natural_path, serde_json::to_vec(&natural_input)?)?;

    for (ranks, max_k, max_n, max_partial_row) in [
        (1usize, 19968usize, 19968usize, 6656usize.div_ceil(1024) * 19968 * 4),
        (2, 9984, 9984, 6656usize.div_ceil(1024) * 9984 * 4),
    ] {
        let weights = ck.weights(0, ranks)?;
        let decode_width = 64usize;
        let capacity = 4096usize;
        let exact = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            Some(&with_a8),
        )?
        .expect("exact scratch");
        let int8 = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            Some(&with_a8),
        )?
        .expect("int8 scratch");
        // Offline (manifest=None) must agree byte-for-byte with the 4096-capacity manifest.
        assert_eq!(
            exact,
            dense_scratch_layout(&weights.dense, decode_width, capacity, Policy::Exact, None)?
                .unwrap()
        );
        assert_eq!(
            int8,
            dense_scratch_layout(&weights.dense, decode_width, capacity, Policy::Int8, None)?
                .unwrap()
        );
        assert!(!exact.extents.contains_key("a8"));
        let expected_a8 = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(capacity, max_k)?;
        assert_eq!(int8.rows, capacity);
        // Under Policy::Int8, decode-only exact scratch (`rotated` and `partial`) is sized
        // strictly to `decode_width` (64 rows — NOT 4096 rotated rows and NOT flat 129 partial
        // rows!), while `accumulator` and `a8` stay sized at prefill `capacity` (4096).
        assert_eq!(int8.extents["rotated"], decode_width * max_k * 2);
        assert_eq!(int8.extents["partial"], decode_width * max_partial_row);
        assert_eq!(int8.extents["accumulator"], capacity * max_n * 4);
        assert_eq!(int8.extents.get("a8").copied(), Some(expected_a8));
        assert_eq!(int8.extents["table"], 8);
        assert_eq!(int8.extents["scales"], max_k / 128 * 2);

        let expected_int8_bytes = (decode_width * max_k * 2 + ROTATED_ALIGN)
            + 8
            + (max_k / 128 * 2)
            + (decode_width * max_partial_row)
            + (capacity * max_n * 4)
            + expected_a8;
        assert_eq!(int8.bytes()?, expected_int8_bytes);

        // Verify exact savings (~188.2 MiB/rank on TP1, ~94.1 MiB/rank on TP2) compared to
        // over-charging rotated at 4096 rows and partial at flat 129 rows.
        let overcharged_bytes = (capacity * max_k * 2 + ROTATED_ALIGN)
            + 8
            + (max_k / 128 * 2)
            + (129 * max_partial_row)
            + (capacity * max_n * 4)
            + expected_a8;
        let saved_vs_overcharged = overcharged_bytes - int8.bytes()?;
        assert_eq!(
            saved_vs_overcharged,
            (capacity - decode_width) * max_k * 2 + (129 - decode_width) * max_partial_row
        );
        if ranks == 1 {
            assert_eq!(saved_vs_overcharged, 197_363_712); // 188.22 MiB returned to KV pool
        } else {
            assert_eq!(saved_vs_overcharged, 98_681_856); // 94.11 MiB/rank returned to KV pool
        }

        // Verify dynamic scaling with decode_width (32 rows -> 32-row rotated & partial).
        let int8_d32 = dense_scratch_layout(
            &weights.dense,
            32,
            capacity,
            Policy::Int8,
            Some(&with_a8),
        )?
        .expect("int8 d32 scratch");
        assert_eq!(int8_d32.extents["rotated"], 32 * max_k * 2);
        assert_eq!(int8_d32.extents["partial"], 32 * max_partial_row);
        assert_eq!(int8_d32.extents["accumulator"], capacity * max_n * 4);
        assert_eq!(int8_d32.extents["a8"], expected_a8);

        // Natural-order trellis_input (missing k_order == "fitq2") MUST fail closed (#1158).
        for policy in [Policy::Exact, Policy::Int8] {
            let err = dense_scratch_layout(
                &weights.dense,
                decode_width,
                capacity,
                policy,
                Some(&natural_input),
            )
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("k_order"), "ranks={ranks} policy={policy}: {msg}");
        }

        // Missing A8 programs: exact passes, int8 fails closed naming EXL3_PREFILL=exact.
        dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            Some(&without_a8),
        )?;
        let err = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            Some(&without_a8),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("EXL3_PREFILL=exact") && err.contains("A8"), "{err}");

        // Mismatched fitq_srow_bytes (2 vs FITQ2's 4) fails closed on both exact and int8.
        assert!(dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            Some(&wrong_srow),
        )
        .is_err());
        assert!(dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            Some(&wrong_srow),
        )
        .is_err());

        // Full offline planner check with manifest: exact vs int8 owner bytes and other_bytes == 0.
        let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let mut opts = SimCluster::zero_spark(ranks).plan_options();
        opts.decode_rows = Some(64);
        opts.layout.as_mut().unwrap().workspace_manifest = Some(a8_path.clone());

        opts.fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        let auto_report = input.plan(&opts)?;
        assert!(auto_report.executable(), "{:?}", auto_report.hints);
        let fitq_bytes = |report: &cuteafd_loader_plan::plan::PlanReport| -> u64 {
            report.memory_layout.as_ref().unwrap().devices[0]
                .items
                .iter()
                .filter(|i| i.group == "FITQ projection")
                .map(|i| i.bytes)
                .sum()
        };
        assert_eq!(fitq_bytes(&auto_report), expected_int8_bytes as u64);
        assert_eq!(
            auto_report
                .fitq2
                .as_ref()
                .unwrap()
                .resident_accounting
                .as_ref()
                .unwrap()
                .other_bytes,
            0
        );

        opts.fitq_prefill = Request::Exact;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let exact_report = input.plan(&opts)?;
        assert!(exact_report.executable(), "{:?}", exact_report.hints);
        assert_eq!(fitq_bytes(&exact_report), exact.bytes()? as u64);

        opts.fitq_prefill = Request::Int8;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Int8;
        let int8_report = input.plan(&opts)?;
        assert!(int8_report.executable(), "{:?}", int8_report.hints);
        assert_eq!(fitq_bytes(&int8_report), expected_int8_bytes as u64);
        assert_eq!(
            auto_report.memory_layout.as_ref().unwrap().pool_tokens,
            int8_report.memory_layout.as_ref().unwrap().pool_tokens
        );
        assert_eq!(
            int8_report
                .fitq2
                .as_ref()
                .unwrap()
                .resident_accounting
                .as_ref()
                .unwrap()
                .other_bytes,
            0
        );
        // Smaller FITQ projection scratch leaves at least as large a KV pool.
        assert!(
            int8_report.memory_layout.as_ref().unwrap().pool_tokens
                >= exact_report.memory_layout.as_ref().unwrap().pool_tokens
        );

        // Manifest lacking A8 programs refuses EXL3_PREFILL=auto (which defaults to int8) and
        // EXL3_PREFILL=int8 at planning time, while explicit EXL3_PREFILL=exact still admits.
        opts.layout.as_mut().unwrap().workspace_manifest = Some(no_a8_path.clone());
        let refused_int8 = input.plan(&opts)?;
        assert!(!refused_int8.executable(), "expected refusal for int8 when A8 programs are absent");
        opts.fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        let refused_auto = input.plan(&opts)?;
        assert!(!refused_auto.executable(), "expected refusal for auto when A8 programs are absent");
        opts.fitq_prefill = Request::Exact;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let exact_without_a8 = input.plan(&opts)?;
        assert!(exact_without_a8.executable(), "{:?}", exact_without_a8.hints);

        // Manifest with natural-order trellis_input refuses planning for both Exact and Int8.
        opts.layout.as_mut().unwrap().workspace_manifest = Some(natural_path.clone());
        opts.fitq_prefill = Request::Exact;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let refused_natural = input.plan(&opts)?;
        assert!(!refused_natural.executable(), "expected refusal on natural-order trellis_input");
    }
    Ok(())
}
