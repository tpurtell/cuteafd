use super::testing::{config, fixture};
use super::*;
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout;
use std::path::Path;

#[test]
fn decode_width_obeys_verify_demand() -> Result<()> {
    use cuteafd_loader_plan::plan::{decode_rows::DecodeRowsRequest, resolve_decode_rows};

    let resolve = |requested, concurrency, draft_length| {
        resolve_decode_rows(
            "muse_glimmer",
            DecodeRowsRequest {
                requested,
                concurrency,
                decode_lanes: 1,
                rtx_gpus: 1,
                draft_length,
            },
        )
    };
    assert_eq!(resolve(None, 1, None)?, 64);
    assert_eq!(resolve(None, 8, None)?, 64);
    assert_eq!(resolve(None, 16, None)?, 128);
    assert_eq!(resolve(None, 32, None)?, 256);
    assert_eq!(resolve(None, 64, None)?, 512);
    assert_eq!(resolve(None, 64, Some(0))?, 64);
    assert_eq!(resolve(Some(64), 16, None)?, 64);
    assert_eq!(resolve(Some(128), 16, None)?, 128);
    assert_eq!(resolve(Some(512), 64, None)?, 512);
    assert_eq!(resolve(Some(256), 16, Some(15))?, 256);
    assert!(resolve(Some(256), 16, None).is_err());
    assert!(resolve(Some(128), 4, None).is_err());
    assert!(resolve(Some(128), 16, Some(0)).is_err());
    assert!(resolve(Some(513), 64, None).is_err());
    assert!(resolve(Some(15), 16, None).is_err());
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
fn dense_activation_blocks_limit_prefill_and_decode() -> Result<()> {
    use crate::plan::admission::{fitq_decode_decision, fitq_prefill_policy};
    use cuteafd_loader_placement::plan::{fitq_decode::Decode, fitq_prefill::Policy};

    for (block, allowed) in [
        (None, true),
        (Some(Some(128)), true),
        (Some(Some(64)), false),
        (Some(None), false),
    ] {
        let dir = tempfile::tempdir()?;
        super::testing::fixture_with_block(dir.path(), block)?;
        let ck = Checkpoint::open(dir.path())?;
        let prefill = |mode: &str| fitq_prefill_policy(&ck.source, mode.parse().unwrap(), 64);
        let decode = |mode: &str| fitq_decode_decision(&ck.source, mode.parse().unwrap(), 64);
        let expected = if allowed { Policy::Int8 } else { Policy::Exact };
        assert_eq!(prefill("auto")?, expected);
        let (policy, decision) = decode("auto")?;
        assert_eq!(policy, expected);
        if !allowed {
            let decision = decision.unwrap();
            assert_eq!(decision.decode, Decode::EXACT);
            assert!(decision.why_exact.unwrap().contains("a8_block_size=128"));
        }
        assert_eq!(prefill("exact")?, Policy::Exact);
        assert_eq!(decode("exact")?.0, Policy::Exact);
        for mode in ["int8", "core:int8"] {
            for result in [prefill(mode), decode(mode).map(|d| d.0)] {
                match result {
                    Ok(policy) => assert!(allowed && policy == Policy::Int8),
                    Err(error) => assert!(
                        !allowed && error.to_string().contains("a8_block_size=128"),
                        "{error:#}"
                    ),
                }
            }
        }
    }
    Ok(())
}

#[test]
fn mixed_dense_fitq_codes_preserve_native_extents_and_require_each_program() -> Result<()> {
    use crate::plan::admission::dense_scratch_layout;
    use cuteafd_loader_io::formats::exl3_storage::{core_width, FITQ_DENSE_WIDTHS};
    use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
    use std::collections::BTreeSet;

    let codes = [
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
        "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8",
    ];
    let dir = tempfile::tempdir()?;
    super::testing::fixture_with_codes(dir.path(), None, |layer, stem| {
        if stem.ends_with(".q_proj") || stem.ends_with(".down_proj") {
            codes[layer as usize % codes.len()]
        } else {
            "fq6"
        }
    })?;
    let ck = Checkpoint::open(dir.path())?;
    deployment(dir.path(), true, &["fitq_fq0p75", "fitq_plain8"])?;
    let fq6_only = glimmer_manifest(true, true, 1, true);
    for (rank, ranks) in [(0, 1), (0, 2), (1, 2)] {
        let layout = ck.weights(rank, ranks)?;
        for suffix in [".q_proj", ".down_proj"] {
            let mut widths = BTreeSet::new();
            for d in layout.dense.iter().filter(|d| d.stem.ends_with(suffix)) {
                widths.insert(core_width(d.marker as usize));
                let [n, k] = d.local_shape;
                let bits_x4 = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32];
                let layer: usize = d.stem.split('.').nth(3).unwrap().parse()?;
                let tiles = n * k * bits_x4[layer % codes.len()] / 32;
                assert_eq!(d.resident_bytes, tiles + 4 * n + 2 * (k + n));
            }
            assert_eq!(widths, FITQ_DENSE_WIDTHS.iter().copied().collect::<BTreeSet<_>>());
        }
        let scratch = |manifest| dense_scratch_layout(
            &layout.dense, 64, 4096, fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8, manifest,
        );
        assert!(scratch(None)?.is_some());
        let error = scratch(Some(&fq6_only)).err().expect("missing mixed-code program");
        assert!(error.to_string().contains("fitq_t4"), "{error:#}");
    }
    Ok(())
}

#[test]
fn dense_fitq2_k6() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    deployment(dir.path(), true, &[])?;
    for ranks in [1, 2] {
        let weights = ck.weights(ranks - 1, ranks)?;
        assert_eq!(weights.dense.len(), 52 * 8);
        // The fixture assigns a distinct input-sign record to each projection.
        assert!(crate::plan::admission::attention_stack(&weights.dense).is_none());
        assert_eq!(weights.slices.len(), 52 * 4 + 3);
        assert_eq!(weights.vision.is_some(), ranks == 1);
        assert_eq!(weights.slices["lm_head.weight"].rows.len(), 202048 / ranks);
    }
    Ok(())
}

#[test]
#[ignore = "requires cached Muse-Glimmer-1.5-30B-FITQ2-K6 snapshot"]
fn planar_attention_checkpoint_signs_and_striped_scratch() -> Result<()> {
    use crate::plan::admission::{attention_stack, dense_scratch_layout};
    use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
    let ck = Checkpoint::open(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?))?;
    for (rank, ranks) in [(0, 1), (0, 2), (1, 2)] {
        let mut dense = ck.weights(rank, ranks)?.dense;
        let key = attention_stack(&dense).expect("shared Q/K/V/gate signs");
        let widths = [4096, 256, 256, 4096].map(|w| w / ranks);
        assert_eq!(key.widths(), widths);
        let bytes = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, key.input(), key.output())?;
        for rows in [1, 64, 96, 128] {
            let mut layout = dense_scratch_layout(
                &dense, rows, rows, fitq_prefill::Policy::Int8, fitq_decode::Policy::Int8, None,
            )?.unwrap();
            let before = layout.clone();
            layout.cover_a8_decode_stack(rows.min(64), key.output(), bytes)?;
            assert_eq!(layout, before);
        }
        dense.iter_mut().find(|d| d.stem.ends_with(".self_attn.k_proj")).unwrap()
            .in_signs_part.byte_offset += 16;
        assert!(attention_stack(&dense).is_none());
    }
    Ok(())
}

#[test]
fn vision_manifest_needs_only_the_bf16_index() -> Result<()> {
    use cuteafd_loader_plan::plan::files::{manifest_with_families, ReadRole};
    let dir = tempfile::tempdir()?;
    let root = config();
    let cfg = Config::parse(&root)?;
    std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&root)?)?;
    let mut names = weights::inventory(&cfg)
        .into_keys()
        .map(|name| {
            let shard = if cuteafd_loader_io::media::muse_vision::is_tensor(&name) {
                "vision.safetensors"
            } else {
                "text.safetensors"
            };
            (name, shard)
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let index = dir.path().join("model.safetensors.index.json");
    let manifest = || manifest_with_families(crate::FAMILIES, dir.path(), ReadRole::Vision);
    std::fs::write(
        &index,
        serde_json::to_vec(&serde_json::json!({"weight_map": names}))?,
    )?;
    let files = manifest()?.files;
    assert!(files
        .iter()
        .any(|f| f.path == "vision.safetensors" && f.bytes.is_none()));
    assert!(!files.iter().any(|f| f.path == "text.safetensors"));
    assert!(Checkpoint::open(dir.path()).is_err());
    names.remove("model.vision_projection.weight");
    std::fs::write(
        &index,
        serde_json::to_vec(&serde_json::json!({"weight_map": names}))?,
    )?;
    assert!(manifest().is_err());
    Ok(())
}

#[test]
#[ignore = "requires cached meta-models/Muse-Glimmer-1.5-30B snapshot"]
fn native_bf16() -> Result<()> {
    use cuteafd_loader_plan::plan::files::{open_role_with_families, ReadRole};
    let tower = open_role_with_families(
        crate::FAMILIES,
        Path::new(&std::env::var("GLIMMER_SNAPSHOT")?),
        ReadRole::Vision,
    )?;
    assert_eq!(tower.tensors.len(), 809);
    assert!(tower
        .tensors
        .iter()
        .all(|t| cuteafd_loader_io::media::muse_vision::is_tensor(&t.meta.name)));
    deployment(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?), false, &[])?;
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

#[test]
fn uniform_unqualified_dense_codes_warn_without_mixed_projections() -> Result<()> {
    for (code, book) in [("plain8", "fitq_plain8"), ("fq4", "fitq_t4")] {
        let dir = tempfile::tempdir()?;
        super::testing::fixture_with_codes(dir.path(), None, |_, _| code)?;
        deployment(dir.path(), true, &[book])?;
    }
    Ok(())
}

fn deployment(path: &Path, fitq: bool, expected_books: &[&str]) -> Result<()> {
    let dir = tempfile::tempdir()?;
    crate::plan::admission::with_default_manifest_for_tests(&dir.path().join("absent.json"), || {
        check_deployment(path, fitq, expected_books)
    })
}

fn check_deployment(path: &Path, fitq: bool, expected_books: &[&str]) -> Result<()> {
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        testing::{env::SimCluster, BudgetedPlanInput},
    };
    let input = BudgetedPlanInput::open_with_families(path, crate::FAMILIES)?;
    if !expected_books.is_empty() {
        let mut opts = SimCluster::zero_spark(1).plan_options();
        opts.layout = None;
        let inventory = input.plan(&opts)?;
        assert!(inventory.memory_layout.is_none());
        assert!(inventory.unqualified_work_warnings.iter().all(|w| w.area != "fitq_dense"));
    }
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
        let mut warnings = report.unqualified_work_warnings.iter().filter(|w| w.area == "fitq_dense");
        let notes = &report.memory_layout.as_ref().unwrap().notes;
        let mut warnings_in_notes = notes.iter().filter(|note| note.contains("area=fitq_dense "));
        if !expected_books.is_empty() {
            let warning = warnings.next().expect("unqualified Glimmer dense codes");
            assert_eq!(warning.family, "muse_glimmer");
            assert!(warning.cell.starts_with(&format!("tp={ranks},codes=")));
            for &book in expected_books {
                assert!(warning.cell.contains(book), "{}", warning.cell);
            }
            assert_eq!(warnings_in_notes.next(), Some(&warning.format()));
        }
        assert!(warnings.next().is_none());
        assert!(warnings_in_notes.next().is_none());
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
                if device.index as usize == ranks - 1 {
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
    // Default `BucketsMode::Auto` resolves bucketed now that `BUCKETS_QUALIFIED` is true:
    // FITQ2-K6 D64 uses the calibrated 158 MiB working-set reserve (W1=46 MiB, soft=142 MiB, +16 MiB headroom).
    assert_eq!(
        graph_owners(&report),
        vec![("graph reserve: glimmer.graphs.0".into(), 158 << 20)]
    );
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Off;
    assert_eq!(
        graph_owners(&input.plan(&opts)?),
        vec![("graph reserve: glimmer.graphs.0".into(), 16 << 20)]
    );
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Auto;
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
    let bucketed = input.plan(&opts)?;
    assert!(bucketed.executable(), "{:?}", bucketed.hints);
    assert_eq!(
        graph_owners(&bucketed),
        vec![("graph reserve: glimmer.graphs.0".into(), 158 << 20)]
    );
    opts.layout.as_mut().unwrap().decode_graphs = false;
    assert!(!input.plan(&opts)?.executable());
    opts.layout.as_mut().unwrap().decode_graphs = true;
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

    for world in [1, 2] {
        if world == 1 {
            assert_eq!(
                vision_owner(MediaMode::Auto, 1, world, 0)?,
                EncoderKind::Rtx { gpu: 0 }
            );
        } else {
            assert!(vision_owner(MediaMode::Auto, 1, world, 0).is_err());
        }
        for mode in [
            MediaMode::Auto,
            MediaMode::Spark(None),
            MediaMode::Spark(Some(0)),
        ] {
            assert_eq!(
                vision_owner(mode, 1, world, 1)?,
                EncoderKind::Spark { rank: 0 }
            );
            assert!(vision_owner(mode, 1, world, 2).is_err());
            assert!(vision_owner(mode, 2, world, 1).is_err());
        }
        for mode in [
            MediaMode::Rtx(None),
            MediaMode::Off,
            MediaMode::Spark(Some(1)),
        ] {
            assert!(vision_owner(mode, 1, world, 1).is_err());
        }
        assert!(vision_owner(MediaMode::Spark(None), 1, world, 0).is_err());
    }
    let second = MediaMode::Rtx(Some(1));
    assert!(vision_owner(second, 1, 1, 0).is_err());
    assert!(vision_owner(second, 2, 2, 0).is_err());
    assert!(vision_owner(MediaMode::Rtx(Some(2)), 1, 2, 0).is_err());
    assert_eq!(vision_owner(MediaMode::Off, 1, 2, 0)?, EncoderKind::Off);

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let mut opts = SimCluster::zero_spark(2).context(32768).plan_options();
    let checkpoint = Checkpoint::open(dir.path())?;
    let mut pools = [0; 2];
    for owner in [0, 1] {
        opts.vision = MediaMode::Rtx(Some(owner));
        let report = input.plan(&opts)?;
        assert!(report.executable(), "{:?}", report.hints);
        pools[owner] = report.memory_layout.as_ref().unwrap().pool_tokens;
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
            // The Muse AOT tower (native selector 5) has no BLAS workspace.
            assert!(!device.items.iter().any(|i| i.group.starts_with("cuBLAS handles")));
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
    assert!(pools[1] > pools[0], "{pools:?}");
    for mode in [MediaMode::Auto, MediaMode::Rtx(None)] {
        opts.vision = mode;
        let report = input.plan(&opts)?;
        assert_eq!(report.encoder.unwrap().kind, EncoderKind::Rtx { gpu: 1 });
        assert_eq!(report.memory_layout.unwrap().pool_tokens, pools[1]);
    }
    // A small free-memory lead must not override the asymmetric text
    // footprint, even when the requested pool fits on either rank.
    let layout = opts.layout.as_mut().unwrap();
    layout.pool_tokens = Some(2_097_152);
    layout.rtx_bytes[1] -= 12 << 20;
    let report = input.plan(&opts)?;
    assert_eq!(report.encoder.unwrap().kind, EncoderKind::Rtx { gpu: 1 });
    opts.layout.as_mut().unwrap().rtx_bytes[1] -= 12 << 30;
    let report = input.plan(&opts)?;
    assert_eq!(report.encoder.unwrap().kind, EncoderKind::Rtx { gpu: 0 });
    Ok(())
}

use super::testing::GLIMMER_EXPORT_SHAPES;

fn glimmer_manifest(
    with_a8: bool,
    with_a8_decode: bool,
    abi: u64,
    fitq2_input: bool,
) -> serde_json::Value {
    glimmer_manifest_with_a8_decode_live(with_a8, with_a8_decode, with_a8_decode, abi, fitq2_input)
}

fn glimmer_manifest_with_a8_decode_live(
    with_a8: bool,
    with_a8_decode: bool,
    with_a8_decode_live: bool,
    abi: u64,
    fitq2_input: bool,
) -> serde_json::Value {
    use serde_json::json;
    let mut policies = Vec::new();
    let mut programs = Vec::new();
    let mut seen_in = std::collections::BTreeSet::new();
    let mut seen_out = std::collections::BTreeSet::new();
    let mut seen_a8d_in = std::collections::BTreeSet::new();
    let mut a8d_owners = std::collections::BTreeMap::<usize, usize>::new();
    for &(_, k, n, _, _) in GLIMMER_EXPORT_SHAPES {
        a8d_owners.entry(k).and_modify(|v| *v = (*v).max(n)).or_insert(n);
    }
    let push_with_live = |programs: &mut Vec<serde_json::Value>,
                          spec: serde_json::Value,
                          with_live: bool| {
        if with_live {
            let mut live = spec.clone();
            let base = spec["name"].as_str().unwrap();
            live["name"] = json!(cuteafd_ffi::live_program_name(base));
            live["pointers"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name": cuteafd_ffi::LIVE_ROWS_POINTER}));
            live["geometry"]["live_rows"] = json!(true);
            programs.push(live);
        }
        programs.push(spec);
    };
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
        push_with_live(
            &mut programs,
            json!({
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
                    "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_abi": abi
                }
            }),
            true,
        );
        if with_a8 {
            let a8 = format!("{native}_a8");
            policy["a8_program"] = json!(a8);
            let scratch = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k).unwrap();
            push_with_live(
                &mut programs,
                json!({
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
                        "input_dtype": "bf16", "ctas_per_sm": 4, "fitq_abi": abi
                    }
                }),
                false,
            );
        }
        if with_a8_decode {
            let a8d_in = format!("trellis_input_k{k}_fitq_q4k6_a8_decode");
            let a8d = format!("{native}_a8_decode");
            let owner = a8d_owners[&k];
            let counter_owner = n == owner;
            policy["a8_decode_input"] = json!(a8d_in);
            policy["a8_decode_program"] = json!(a8d);
            if seen_a8d_in.insert(k) {
                let in_scratch =
                    cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, k, owner).unwrap();
                push_with_live(
                    &mut programs,
                    json!({
                        "name": format!("dense_trellis_k6_{a8d_in}"),
                        "capacity_rows": 64,
                        "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                        "scalars": [{"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"scratch": in_scratch},
                        "geometry": {
                            "input_features": k, "output_features": owner, "codebook": "fitq_q4k6",
                            "max_rows": 64, "exact_row_cap": 64, "activation_precision": "int8_k128"
                        }
                    }),
                    with_a8_decode_live,
                );
            }
            let core_scratch = cuteafd_ffi::dense_trellis::fitq_a8_decode_core_scratch_bytes(
                64,
                k,
                n,
                counter_owner,
            )
            .unwrap();
            push_with_live(
                &mut programs,
                json!({
                    "name": format!("dense_trellis_k6_{a8d}"),
                    "capacity_rows": 64,
                    "pointers": [{"name": "payload"}, {"name": "scratch"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": core_scratch},
                    "geometry": {
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 6,
                        "codebook": "fitq_q4k6", "sharded_side": side, "rotation_count": 1,
                        "activation_precision": "int8_k128", "prequant_input": true,
                        "counter_owner": counter_owner,
                        "max_rows": 64, "exact_row_cap": 64,
                        "decode_route_thresholds": [],
                        "input_dtype": "bf16", "fitq_abi": abi
                    }
                }),
                with_a8_decode_live,
            );
        }
        if seen_in.insert(k) {
            let mut in_geom =
                json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if fitq2_input {
                in_geom["k_order"] = json!("fitq2");
            }
            push_with_live(
                &mut programs,
                json!({
                    "name": format!("dense_trellis_k6_{input}"),
                    "capacity_rows": 4096,
                    "pointers": [
                        {"name": "input"}, {"name": "suh"},
                        {"name": "rotated"}, {"name": "input_block_scales"}
                    ],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": in_geom
                }),
                true,
            );
        }
        if seen_out.insert((n, out_dtype)) {
            push_with_live(
                &mut programs,
                json!({
                    "name": format!("dense_trellis_k6_{output}"),
                    "capacity_rows": 4096,
                    "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"features": n, "output_dtype": out_dtype, "max_rows": 4096}
                }),
                true,
            );
        }
        policies.push(policy);
    }
    let mut seen_attn = std::collections::BTreeSet::new();
    for world in [1usize, 2] {
        for full in [
            GqaRowServingLayout::Bf16,
            GqaRowServingLayout::Fp8,
            GqaRowServingLayout::I8,
            GqaRowServingLayout::I8I4,
            GqaRowServingLayout::I4,
            GqaRowServingLayout::I8I4m,
            GqaRowServingLayout::I4m,
            GqaRowServingLayout::I8I4mr,
            GqaRowServingLayout::I4mr,
        ] {
            for sliding in [
                GqaRowServingLayout::Bf16,
                GqaRowServingLayout::Fp8,
                GqaRowServingLayout::I8,
            ] {
                for ring_rows in [2112u64, 2176, 2560] {
                    let names = AttentionProgramNames::for_config(
                        world,
                        MuseKvFormats { full, sliding },
                        ring_rows,
                    )
                    .unwrap();
                    for name in names.exact_names() {
                        if seen_attn.insert(name.to_owned()) {
                            programs.push(json!({
                                "name": name,
                                "capacity_rows": 4096,
                                "pointers": [],
                                "scalars": [],
                                "scratch_bytes_at_capacity": {},
                                "geometry": {}
                            }));
                        }
                    }
                    for name in names.live_names() {
                        if seen_attn.insert(name.clone()) {
                            programs.push(json!({
                                "name": name,
                                "capacity_rows": 512,
                                "pointers": [],
                                "scalars": [],
                                "scratch_bytes_at_capacity": {},
                                "geometry": {"live_rows": true}
                            }));
                        }
                    }
                }
            }
        }
    }
    json!({
        "families": {
            "dense_trellis_k6": {
                "abi_version": 1,
                "fitq_abi": abi,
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

    let a8_decode_rows = source
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("FITQ_A8_DECODE_MAX_ROWS = ")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .expect("FITQ_A8_DECODE_MAX_ROWS definition in dense trellis exporter");
    assert_eq!(
        crate::plan::admission::FITQ_A8_DECODE_COMPILED_ROWS,
        a8_decode_rows
    );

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
    use crate::plan::admission::{
        dense_scratch_layout, fitq_decode_decision, fitq_decode_decision_with_manifest,
        fitq_decode_policy, fitq_decode_policy_with_manifest, fitq_prefill_policy,
        fitq_prefill_policy_with_manifest,
    };
    use cuteafd_loader_placement::{
        formats::trellis_core::ROTATED_ALIGN,
        plan::{
            fitq_decode,
            fitq_prefill::{Mode, Policy, Request},
        },
    };
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;

    // Policy resolution without manifest (offline planning): auto selects Policy::Int8 on
    // FITQ2-K6 for prefill; explicit exact selects Policy::Exact; routed int8 is refused.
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
    // Muse-Glimmer prefill and decode dispatch independently, so FITQ A8 prefill stays active
    // across 1..=512 decode rows (and clamps/refuses only above 512).
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Auto, 256)?, Policy::Int8);
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Int8, 256)?, Policy::Int8);
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Auto, 512)?, Policy::Int8);
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Int8, 512)?, Policy::Int8);
    assert_eq!(fitq_prefill_policy(&ck.source, Request::Auto, 513)?, Policy::Exact);
    assert!(fitq_prefill_policy(&ck.source, Request::Int8, 513).is_err());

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

    // Offline (manifest=None) decode policy: FITQ2-K6 auto prices Int8 up to 128 rows without
    // publishing a resolved Decision (so manifest-less plans never rewrite auto -> explicit int8
    // for launchers), and falls back cleanly to Exact with a reason above 128; explicit exact
    // forces Exact; explicit int8 / core:int8 select Int8 with a Decision up to 128 and fail
    // closed above 128; BF16 stays Exact with no planner decision and refuses explicit int8.
    assert_eq!(
        fitq_decode_decision(&ck.source, fitq_decode::Request::AUTO, 64)?,
        (fitq_decode::Policy::Int8, None)
    );
    assert_eq!(
        fitq_decode_decision(&ck.source, fitq_decode::Request::INT8, 64)?,
        (
            fitq_decode::Policy::Int8,
            Some(fitq_decode::Decision {
                decode: fitq_decode::Decode {
                    core: fitq_decode::Policy::Int8,
                    routed: fitq_decode::Policy::Int8,
                },
                why_exact: None,
            })
        )
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::AUTO, 128)?,
        fitq_decode::Policy::Int8
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::AUTO, 512)?,
        fitq_decode::Policy::Int8
    );
    let (auto_513_pol, auto_513_dec) =
        fitq_decode_decision(&ck.source, fitq_decode::Request::AUTO, 513)?;
    assert_eq!(auto_513_pol, fitq_decode::Policy::Exact);
    assert!(auto_513_dec
        .as_ref()
        .and_then(|d| d.why_exact.as_deref())
        .is_some_and(|why| why.contains("513") && why.contains("512")));
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::EXACT, 64)?,
        fitq_decode::Policy::Exact
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::EXACT, 513)?,
        fitq_decode::Policy::Exact
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::INT8, 64)?,
        fitq_decode::Policy::Int8
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::CORE_INT8, 64)?,
        fitq_decode::Policy::Int8
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::INT8, 128)?,
        fitq_decode::Policy::Int8
    );
    assert_eq!(
        fitq_decode_policy(&ck.source, fitq_decode::Request::INT8, 512)?,
        fitq_decode::Policy::Int8
    );
    assert!(fitq_decode_policy(&ck.source, fitq_decode::Request::INT8, 513).is_err());
    assert!(fitq_decode_policy(&bf16_source, fitq_decode::Request::INT8, 64).is_err());
    assert_eq!(
        fitq_decode_decision(&bf16_source, fitq_decode::Request::AUTO, 64)?,
        (fitq_decode::Policy::Exact, None)
    );
    assert_eq!(
        fitq_decode_decision(&bf16_source, fitq_decode::Request::EXACT, 64)?,
        (fitq_decode::Policy::Exact, None)
    );

    let with_both = glimmer_manifest(true, true, 1, true);
    let with_a8_only = glimmer_manifest(true, false, 1, true);
    let without_a8 = glimmer_manifest(false, false, 1, true);
    let wrong_abi = glimmer_manifest(true, true, 2, true);
    let natural_input = glimmer_manifest(true, true, 1, false);
    let both_path = dir.path().join("PROGRAMS_both.json");
    let a8_only_path = dir.path().join("PROGRAMS_a8_only.json");
    let no_a8_path = dir.path().join("PROGRAMS_no_a8.json");
    let natural_path = dir.path().join("PROGRAMS_natural.json");
    std::fs::write(&both_path, serde_json::to_vec(&with_both)?)?;
    std::fs::write(&a8_only_path, serde_json::to_vec(&with_a8_only)?)?;
    std::fs::write(&no_a8_path, serde_json::to_vec(&without_a8)?)?;
    std::fs::write(&natural_path, serde_json::to_vec(&natural_input)?)?;

    for (ranks, max_k, max_n, max_partial_row, max_a8d_k, max_a8d_n) in [
        (1usize, 19968usize, 19968usize, 6656usize.div_ceil(1024) * 19968 * 4, 6656usize, 19968usize),
        (2, 9984, 9984, 6656usize.div_ceil(1024) * 9984 * 4, 6656, 19968),
    ] {
        let weights = ck.weights(0, ranks)?;
        // Manifest-aware prefill resolution: Auto and Int8 select Int8 when present and fail
        // closed when absent (no 16-bit fallback); Exact always selects Exact.
        assert_eq!(
            fitq_prefill_policy_with_manifest(
                &ck.source,
                Request::Auto,
                64,
                Some(&weights.dense),
                Some(&with_both),
                4096
            )?,
            Policy::Int8
        );
        assert!(fitq_prefill_policy_with_manifest(
            &ck.source,
            Request::Auto,
            64,
            Some(&weights.dense),
            Some(&without_a8),
            4096
        )
        .is_err());
        assert_eq!(
            fitq_prefill_policy_with_manifest(
                &ck.source,
                Request::Exact,
                64,
                Some(&weights.dense),
                Some(&without_a8),
                4096
            )?,
            Policy::Exact
        );
        assert!(fitq_prefill_policy_with_manifest(
            &ck.source,
            Request::Int8,
            64,
            Some(&weights.dense),
            Some(&without_a8),
            4096
        )
        .is_err());

        // Manifest-aware decode resolution:
        // - Complete INT8 bank: auto/core:auto/int8/core:int8 select Int8; exact forces Exact.
        // - Empty INT8 bank (a8_only): auto falls back cleanly to Exact with explicit reason;
        //   int8/core:int8 fail closed; exact stays Exact.
        // - Partial INT8 bank: auto and int8 BOTH fail closed naming the missing program; exact works.
        assert_eq!(
            fitq_decode_decision_with_manifest(
                &ck.source,
                fitq_decode::Request::AUTO,
                64,
                Some(&weights.dense),
                Some(&with_both),
            )?,
            (
                fitq_decode::Policy::Int8,
                Some(fitq_decode::Decision {
                    decode: fitq_decode::Decode {
                        core: fitq_decode::Policy::Int8,
                        routed: fitq_decode::Policy::Int8,
                    },
                    why_exact: None,
                })
            )
        );
        assert_eq!(
            fitq_decode_decision_with_manifest(
                &ck.source,
                fitq_decode::Request {
                    core: Mode::Auto,
                    routed: Mode::Exact,
                },
                64,
                Some(&weights.dense),
                Some(&with_both),
            )?,
            (
                fitq_decode::Policy::Int8,
                Some(fitq_decode::Decision {
                    decode: fitq_decode::Decode {
                        core: fitq_decode::Policy::Int8,
                        routed: fitq_decode::Policy::Exact,
                    },
                    why_exact: None,
                })
            )
        );
        assert_eq!(
            fitq_decode_decision_with_manifest(
                &ck.source,
                fitq_decode::Request {
                    core: Mode::Exact,
                    routed: Mode::Auto,
                },
                64,
                Some(&weights.dense),
                Some(&with_both),
            )?
            .0,
            fitq_decode::Policy::Exact
        );
        assert_eq!(
            fitq_decode_policy_with_manifest(
                &ck.source,
                fitq_decode::Request::EXACT,
                64,
                Some(&weights.dense),
                Some(&with_both),
            )?,
            fitq_decode::Policy::Exact
        );
        assert_eq!(
            fitq_decode_policy_with_manifest(
                &ck.source,
                fitq_decode::Request::EXACT,
                64,
                Some(&weights.dense),
                Some(&with_a8_only),
            )?,
            fitq_decode::Policy::Exact
        );
        let (absent_pol, absent_dec) = fitq_decode_decision_with_manifest(
            &ck.source,
            fitq_decode::Request::AUTO,
            64,
            Some(&weights.dense),
            Some(&with_a8_only),
        )?;
        assert_eq!(absent_pol, fitq_decode::Policy::Exact);
        assert!(absent_dec
            .as_ref()
            .and_then(|d| d.why_exact.as_deref())
            .is_some_and(|w| w.contains("no FITQ INT8 decode programs")));
        assert_eq!(
            fitq_decode_policy_with_manifest(
                &ck.source,
                fitq_decode::Request::INT8,
                64,
                Some(&weights.dense),
                Some(&with_both),
            )?,
            fitq_decode::Policy::Int8
        );
        assert!(fitq_decode_policy_with_manifest(
            &ck.source,
            fitq_decode::Request::INT8,
            64,
            Some(&weights.dense),
            Some(&with_a8_only),
        )
        .is_err());

        // Partial exact bank (a): strip a8_decode_* from one required row policy -> auto & int8 refuse
        // naming the missing program; exact still succeeds.
        let target_shape = if ranks == 1 { "glimmer_q" } else { "glimmer_q_tp2" };
        let mut partial_prefill = with_both.clone();
        let row = partial_prefill["families"]["dense_trellis_k6"]["row_policies"]
            .as_array_mut().unwrap().iter_mut().find(|p| p["shape"] == target_shape).unwrap();
        let removed = row.as_object_mut().unwrap().remove("a8_program").unwrap();
        let prefill = |req| fitq_prefill_policy_with_manifest(
            &ck.source, req, 64, Some(&weights.dense), Some(&partial_prefill), 4096,
        );
        for req in [Request::Auto, Request::Int8] {
            let err = prefill(req).unwrap_err().to_string();
            assert!(err.contains(removed.as_str().unwrap()) && err.contains("only some"), "{err}");
        }
        assert_eq!(prefill(Request::Exact)?, Policy::Exact);

        let expected_prog = format!("trellis_{target_shape}_fitq_q4k6_a8_decode");
        let mut partial_policy = with_both.clone();
        for p in partial_policy["families"]["dense_trellis_k6"]["row_policies"]
            .as_array_mut()
            .unwrap()
        {
            if p["shape"] == target_shape {
                p.as_object_mut()
                    .unwrap()
                    .retain(|k, _| !k.starts_with("a8_decode"));
            }
        }
        for req in [fitq_decode::Request::AUTO, fitq_decode::Request::INT8] {
            let err = fitq_decode_decision_with_manifest(
                &ck.source,
                req,
                64,
                Some(&weights.dense),
                Some(&partial_policy),
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains(&expected_prog) && err.contains("partial A8 decode"),
                "ranks={ranks} req={req}: {err}"
            );
        }
        assert_eq!(
            fitq_decode_policy_with_manifest(
                &ck.source,
                fitq_decode::Request::EXACT,
                64,
                Some(&weights.dense),
                Some(&partial_policy),
            )?,
            fitq_decode::Policy::Exact
        );

        // Partial exact bank (b): complete row_policies, but drop one core or input entry from programs[].
        for drop_name in [
            format!("dense_trellis_k6_{expected_prog}"),
            "dense_trellis_k6_trellis_input_k6656_fitq_q4k6_a8_decode".to_owned(),
        ] {
            let mut missing_prog = with_both.clone();
            missing_prog["programs"]
                .as_array_mut()
                .unwrap()
                .retain(|p| p["name"].as_str() != Some(drop_name.as_str()));
            for req in [fitq_decode::Request::AUTO, fitq_decode::Request::INT8] {
                let err = format!(
                    "{:#}",
                    fitq_decode_decision_with_manifest(
                        &ck.source,
                        req,
                        64,
                        Some(&weights.dense),
                        Some(&missing_prog),
                    )
                    .unwrap_err()
                );
                assert!(
                    err.contains(&drop_name),
                    "ranks={ranks} req={req} drop={drop_name}: {err}"
                );
            }
            assert_eq!(
                fitq_decode_policy_with_manifest(
                    &ck.source,
                    fitq_decode::Request::EXACT,
                    64,
                    Some(&weights.dense),
                    Some(&missing_prog),
                )?,
                fitq_decode::Policy::Exact
            );
        }

        // Stray a8_decode program in programs[] while 0/5 row_policies declare a8_decode -> fail closed.
        let mut stray = with_a8_only.clone();
        stray["programs"].as_array_mut().unwrap().push(serde_json::json!({
            "name": format!("dense_trellis_k6_{expected_prog}"),
            "capacity_rows": 64, "pointers": [], "scalars": [], "scratch_bytes_at_capacity": {}, "geometry": {}
        }));
        let stray_err = fitq_decode_decision_with_manifest(
            &ck.source,
            fitq_decode::Request::AUTO,
            64,
            Some(&weights.dense),
            Some(&stray),
        )
        .unwrap_err()
        .to_string();
        assert!(stray_err.contains(&expected_prog), "ranks={ranks}: {stray_err}");

        let decode_width = 64usize;
        let capacity = 4096usize;
        let exact = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            fitq_decode::Policy::Exact,
            Some(&with_both),
        )?
        .expect("exact scratch");
        let exact_pre_i8_dec = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            fitq_decode::Policy::Int8,
            Some(&with_both),
        )?
        .expect("exact prefill + int8 decode scratch");
        let i8_pre_exact_dec = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Exact,
            Some(&with_both),
        )?
        .expect("int8 prefill + exact decode scratch");
        let i8_both_d64 = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&with_both),
        )?
        .expect("int8 prefill + int8 decode d64 scratch");
        let i8_pre_exact_dec_d128 = dense_scratch_layout(
            &weights.dense,
            128,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Exact,
            Some(&with_both),
        )?
        .expect("int8 prefill + exact decode d128 scratch");
        let i8_both_d128 = dense_scratch_layout(
            &weights.dense,
            128,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&with_both),
        )?
        .expect("int8 prefill + int8 decode d128 scratch");

        // Offline (manifest=None) must agree byte-for-byte with the exported manifest across all 4 modes.
        for (pre, dec, expected_layout) in [
            (Policy::Exact, fitq_decode::Policy::Exact, &exact),
            (Policy::Exact, fitq_decode::Policy::Int8, &exact_pre_i8_dec),
            (Policy::Int8, fitq_decode::Policy::Exact, &i8_pre_exact_dec),
            (Policy::Int8, fitq_decode::Policy::Int8, &i8_both_d64),
        ] {
            assert_eq!(
                expected_layout,
                &dense_scratch_layout(&weights.dense, decode_width, capacity, pre, dec, None)?
                    .unwrap()
            );
        }
        assert_eq!(
            i8_both_d128,
            dense_scratch_layout(
                &weights.dense,
                128,
                capacity,
                Policy::Int8,
                fitq_decode::Policy::Int8,
                None
            )?
            .unwrap()
        );

        let expected_a8 = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(capacity, max_k)?;
        let expected_a8d =
            cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, max_a8d_k, max_a8d_n)?;
        assert!(!exact.extents.contains_key("a8"));
        assert!(!exact.extents.contains_key("a8_decode"));
        // (exact prefill, int8 decode): a8_decode shares route arena with partial4096 -> +0 B delta!
        assert_eq!(exact_pre_i8_dec.bytes()?, exact.bytes()?);

        // (int8 prefill, exact decode) at D64:
        assert_eq!(i8_pre_exact_dec.extents["rotated"], decode_width * max_k * 2);
        assert_eq!(i8_pre_exact_dec.extents["partial"], decode_width * max_partial_row);
        assert_eq!(i8_pre_exact_dec.extents["accumulator"], capacity * max_n * 4);
        assert_eq!(i8_pre_exact_dec.extents.get("a8").copied(), Some(expected_a8));
        assert!(!i8_pre_exact_dec.extents.contains_key("a8_decode"));

        // (int8 prefill, int8 decode) at D64 & D128: exact same physical scratch because 2-stripe
        // D128 reuses 64-row `rotated` and `a8_decode` serially!
        assert_eq!(i8_both_d64, i8_both_d128);
        assert_eq!(i8_both_d64.extents["rotated"], 64 * max_k * 2);
        assert_eq!(i8_both_d64.extents["a8_decode"], expected_a8d);
        assert_eq!(i8_both_d64.extents["a8"], expected_a8);
        assert_eq!(i8_both_d64.extents["accumulator"], capacity * max_n * 4);
        let expected_both_bytes = (64 * max_k * 2 + ROTATED_ALIGN)
            + 8
            + (max_k / 128 * 2)
            + expected_a8d
            + (capacity * max_n * 4)
            + expected_a8;
        assert_eq!(i8_both_d64.bytes()?, expected_both_bytes);

        // Verify exact measured scratch byte deltas vs (int8 prefill, exact decode):
        let delta_d64 = i8_both_d64.bytes()? as i64 - i8_pre_exact_dec.bytes()? as i64;
        let delta_d128 = i8_both_d128.bytes()? as i64 - i8_pre_exact_dec_d128.bytes()? as i64;
        if ranks == 1 {
            assert_eq!(delta_d64, 448_768);
            assert_eq!(delta_d128, -37_889_792);
        } else {
            // TP2 shares K=6656's #1111 input step compiled for owner N=19968 (36,231,424 B).
            assert_eq!(delta_d64, 18_340_096);
            assert_eq!(delta_d128, -829_184);
        }

        // Verify dynamic scaling with decode_width < 64 (32 rows -> 32-row rotated, 64-row compiled a8_decode).
        let int8_d32 = dense_scratch_layout(
            &weights.dense,
            32,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&with_both),
        )?
        .expect("int8 d32 scratch");
        assert_eq!(int8_d32.extents["rotated"], 32 * max_k * 2);
        assert_eq!(int8_d32.extents["partial"], 32 * max_partial_row);
        assert_eq!(int8_d32.extents["a8_decode"], expected_a8d);
        assert_eq!(int8_d32.extents["accumulator"], capacity * max_n * 4);
        assert_eq!(int8_d32.extents["a8"], expected_a8);

        // Natural-order trellis_input (missing k_order == "fitq2") MUST fail closed (#1158).
        for (pre, dec) in [
            (Policy::Exact, fitq_decode::Policy::Exact),
            (Policy::Int8, fitq_decode::Policy::Int8),
        ] {
            let err = dense_scratch_layout(
                &weights.dense,
                decode_width,
                capacity,
                pre,
                dec,
                Some(&natural_input),
            )
            .unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("k_order"), "ranks={ranks} pre={pre} dec={dec}: {msg}");
        }

        // Missing A8 / A8 decode programs fail closed when requested.
        dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            fitq_decode::Policy::Exact,
            Some(&without_a8),
        )?;
        let err = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Exact,
            Some(&without_a8),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("EXL3_PREFILL=exact") && err.contains("A8"), "{err}");
        let err_dec = dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&with_a8_only),
        )
        .unwrap_err()
        .to_string();
        assert!(err_dec.contains("EXL3_DECODE=exact") && err_dec.contains("A8 decode"), "{err_dec}");

        // Mismatched fitq_abi (2 vs 1) fails closed on both exact and int8.
        assert!(dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Exact,
            fitq_decode::Policy::Exact,
            Some(&wrong_abi),
        )
        .is_err());
        assert!(dense_scratch_layout(
            &weights.dense,
            decode_width,
            capacity,
            Policy::Int8,
            fitq_decode::Policy::Int8,
            Some(&wrong_abi),
        )
        .is_err());

        // Full offline planner check with manifest: auto (now Int8+Int8), exact, int8+exact, and other_bytes == 0.
        let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let mut opts = SimCluster::zero_spark(ranks).plan_options();
        opts.decode_rows = Some(64);
        opts.layout.as_mut().unwrap().workspace_manifest = Some(both_path.clone());

        let fitq_bytes = |report: &cuteafd_loader_plan::plan::PlanReport| -> u64 {
            report.memory_layout.as_ref().unwrap().devices[0]
                .items
                .iter()
                .filter(|i| i.group == "FITQ projection")
                .map(|i| i.bytes)
                .sum()
        };
        // Default (EXL3_PREFILL=auto, EXL3_DECODE=auto) on full manifest resolves to
        // (Int8 prefill, Int8 decode), matching explicit EXL3_DECODE=int8 byte-for-byte.
        opts.fitq_prefill = Request::Auto;
        opts.fitq_decode = fitq_decode::Request::AUTO;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::AUTO;
        let auto_report = input.plan(&opts)?;
        assert!(auto_report.executable(), "{:?}", auto_report.hints);
        assert_eq!(fitq_bytes(&auto_report), expected_both_bytes as u64);
        assert_eq!(
            auto_report.exl3_decode,
            Some(fitq_decode::Decision {
                decode: fitq_decode::Decode {
                    core: fitq_decode::Policy::Int8,
                    routed: fitq_decode::Policy::Int8,
                },
                why_exact: None,
            })
        );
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

        // Explicit EXL3_DECODE=int8 + EXL3_PREFILL=auto matches auto byte-for-byte.
        opts.fitq_prefill = Request::Auto;
        opts.fitq_decode = fitq_decode::Request::INT8;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::INT8;
        let both_report = input.plan(&opts)?;
        assert!(both_report.executable(), "{:?}", both_report.hints);
        assert_eq!(fitq_bytes(&both_report), expected_both_bytes as u64);
        assert_eq!(
            both_report.memory_layout.as_ref().unwrap().pool_tokens,
            auto_report.memory_layout.as_ref().unwrap().pool_tokens
        );

        // Explicit Exact prefill + Exact decode.
        opts.fitq_prefill = Request::Exact;
        opts.fitq_decode = fitq_decode::Request::EXACT;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::EXACT;
        let exact_report = input.plan(&opts)?;
        assert!(exact_report.executable(), "{:?}", exact_report.hints);
        assert_eq!(fitq_bytes(&exact_report), exact.bytes()? as u64);
        assert_eq!(
            exact_report.exl3_decode,
            Some(fitq_decode::Decision {
                decode: fitq_decode::Decode::EXACT,
                why_exact: None,
            })
        );

        // Explicit Int8 prefill + Exact decode.
        opts.fitq_prefill = Request::Int8;
        opts.fitq_decode = fitq_decode::Request::EXACT;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Int8;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::EXACT;
        let i8_pre_report = input.plan(&opts)?;
        assert!(i8_pre_report.executable(), "{:?}", i8_pre_report.hints);
        assert_eq!(fitq_bytes(&i8_pre_report), i8_pre_exact_dec.bytes()? as u64);
        assert!(
            auto_report.memory_layout.as_ref().unwrap().pool_tokens
                >= exact_report.memory_layout.as_ref().unwrap().pool_tokens
        );

        // Empty INT8 decode bank (a8_only manifest): EXL3_DECODE=auto cleanly falls back to
        // (Int8 prefill, Exact decode) with an explicit reason and note (NOT refused), while
        // explicit EXL3_DECODE=int8 refuses at planning time.
        opts.layout.as_mut().unwrap().workspace_manifest = Some(a8_only_path.clone());
        opts.fitq_prefill = Request::Auto;
        opts.fitq_decode = fitq_decode::Request::AUTO;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::AUTO;
        let a8_only_auto = input.plan(&opts)?;
        assert!(a8_only_auto.executable(), "{:?}", a8_only_auto.hints);
        assert_eq!(fitq_bytes(&a8_only_auto), i8_pre_exact_dec.bytes()? as u64);
        assert_eq!(
            a8_only_auto.exl3_decode.as_ref().map(|d| d.decode),
            Some(fitq_decode::Decode::EXACT)
        );
        assert!(a8_only_auto
            .exl3_decode
            .as_ref()
            .and_then(|d| d.why_exact.as_deref())
            .is_some_and(|w| w.contains("no FITQ INT8 decode programs")));
        assert!(a8_only_auto
            .memory_layout
            .as_ref()
            .unwrap()
            .notes
            .iter()
            .any(|n| n.contains("EXL3_DECODE=auto resolved to 16-bit decode")));

        opts.fitq_decode = fitq_decode::Request::INT8;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::INT8;
        assert!(
            !input.plan(&opts)?.executable(),
            "expected refusal when A8 decode programs are absent"
        );

        // Partial exact INT8 decode manifest refuses EXL3_DECODE=auto at planning time naming
        // the missing program, while EXL3_DECODE=exact still admits cleanly.
        let partial_path = dir.path().join(format!("PROGRAMS_partial_r{ranks}.json"));
        std::fs::write(&partial_path, serde_json::to_vec(&partial_policy)?)?;
        opts.layout.as_mut().unwrap().workspace_manifest = Some(partial_path);
        opts.fitq_prefill = Request::Auto;
        opts.fitq_decode = fitq_decode::Request::AUTO;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::AUTO;
        let refused_partial_auto = input.plan(&opts)?;
        assert!(
            !refused_partial_auto.executable(),
            "expected refusal for auto on partial A8 decode manifest"
        );
        let partial_err = format!(
            "{:?} {:?}",
            refused_partial_auto.config_error, refused_partial_auto.hints
        );
        assert!(partial_err.contains(&expected_prog), "{partial_err}");
        opts.fitq_decode = fitq_decode::Request::EXACT;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::EXACT;
        assert!(
            input.plan(&opts)?.executable(),
            "EXL3_DECODE=exact must still admit on partial A8 decode manifest"
        );

        // Manifest lacking A8 prefill programs refuses EXL3_PREFILL=auto and int8 at planning time,
        // while explicit EXL3_PREFILL=exact still admits.
        opts.layout.as_mut().unwrap().workspace_manifest = Some(no_a8_path.clone());
        opts.fitq_prefill = Request::Int8;
        opts.fitq_decode = fitq_decode::Request::EXACT;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Int8;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::EXACT;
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
        opts.fitq_decode = fitq_decode::Request::EXACT;
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        opts.layout.as_mut().unwrap().fitq_decode = fitq_decode::Request::EXACT;
        let refused_natural = input.plan(&opts)?;
        assert!(!refused_natural.executable(), "expected refusal on natural-order trellis_input");
    }
    Ok(())
}

fn synthetic_glimmer_drafter_config(nvfp4: bool) -> serde_json::Value {
    let mut raw = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048,
        "sliding_window": 2048,
        "layer_types": vec!["sliding_attention"; 5],
        "is_causal": false,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16
        }
    });
    if nvfp4 {
        raw["quantization_config"] = serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": null,
            "exclude_modules": [
                "candidate_selector*",
                "*attention_conv*",
                "*mlp_conv*",
                "*embed_tokens*",
                "*lm_head*"
            ]
        });
    }
    raw
}

fn write_synthetic_glimmer_drafter(dir: &Path, raw: &serde_json::Value, nvfp4: bool) -> Result<()> {
    use cuteafd_loader_plan::{
        draft_physical::{gqa_weight_recipe_with_kind, GlmDflashConfig},
        draft_representation::{gqa_matrix_storage, GlmDraftRepresentation, GqaMatrixStorage},
        plan::testing::{t, write_safetensors},
    };
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(raw)?)?;
    let cfg = GlmDflashConfig::from_value(raw)?;
    let repr = if nvfp4 {
        GlmDraftRepresentation::Nvfp4W4a16
    } else {
        GlmDraftRepresentation::Bf16Only
    };
    let specs = std::cell::RefCell::new(Vec::new());
    gqa_weight_recipe_with_kind(
        &cfg,
        0,
        1,
        |name, shape| {
            specs.borrow_mut().push(("BF16", name.to_owned(), shape.to_vec()));
            Ok(())
        },
        |parts, cols, _axis, kind| {
            match gqa_matrix_storage(repr, kind) {
                GqaMatrixStorage::Bf16 => {
                    for &(name, rows) in parts {
                        specs.borrow_mut().push(("BF16", name.to_owned(), vec![rows, cols]));
                    }
                }
                GqaMatrixStorage::Nvfp4W4a16 => {
                    for &(name, rows) in parts {
                        let stem = name.strip_suffix(".weight").unwrap();
                        specs.borrow_mut().push(("U8", name.to_owned(), vec![rows, cols / 2]));
                        specs
                            .borrow_mut()
                            .push(("F8_E4M3", format!("{stem}.weight_scale"), vec![rows, cols / 16]));
                        specs
                            .borrow_mut()
                            .push(("F32", format!("{stem}.weight_scale_2"), vec![]));
                    }
                }
                GqaMatrixStorage::Fp8 => unreachable!(),
            }
            Ok(())
        },
    )?;
    let tensors: Vec<_> = specs
        .into_inner()
        .into_iter()
        .map(|(dt, name, shape)| t(&name, dt, &shape))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &tensors);
    Ok(())
}

fn manifest_with_glimmer_draft(base: serde_json::Value, include_nvfp4: bool, omit_bf16: Option<&str>) -> serde_json::Value {
    let mut manifest = base;
    let programs = manifest["programs"].as_array_mut().unwrap();
    if include_nvfp4 {
        programs.push(serde_json::json!({"name": "nvfp4_w4a16_linear_bf16"}));
    }
    for (k, n) in [
        (6656usize, 1664usize),
        (6656, 256),
        (6656, 39936),
        (19968, 6656),
        (33280, 6656),
        (6656, 6144),
        (6656, 2048),
        (4096, 6656),
        (6656, 19968),
        (9984, 6656),
        (6656, 3072),
        (6656, 1024),
        (2048, 6656),
    ] {
        let name = format!("draft_bf16_k{k}_n{n}");
        if omit_bf16 != Some(name.as_str()) {
            programs.push(serde_json::json!({"name": name}));
        }
    }
    manifest
}

#[test]
fn drafter_contract_validates_nvfp4_bf16_softcap_and_manifest() -> Result<()> {
    use crate::plan::drafter::GlimmerDrafter;
    use cuteafd_core::WindowedPlaneKvLayout;
    use cuteafd_loader_plan::{
        draft_representation::GlmDraftRepresentation,
        plan::testing::{BudgetedPlanInput, SimCluster},
    };

    let dir = tempfile::tempdir()?;
    let target_dir = dir.path().join("target");
    std::fs::create_dir_all(&target_dir)?;
    fixture(&target_dir)?;
    let cfg = Config::parse(&config())?;

    let nvfp4_dir = dir.path().join("drafter-nvfp4");
    write_synthetic_glimmer_drafter(&nvfp4_dir, &synthetic_glimmer_drafter_config(true), true)?;
    let bf16_dir = dir.path().join("drafter-bf16");
    write_synthetic_glimmer_drafter(&bf16_dir, &synthetic_glimmer_drafter_config(false), false)?;

    // Exact per-rank arena bytes for NVFP4 (TP1 + TP2) and BF16 compatibility.
    // Default draft block is 8 (1 anchor + 7 masks) on block-16 checkpoints (#1117).
    let nvfp4_tp1 = GlimmerDrafter::inspect(&cfg, &nvfp4_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false)?;
    assert_eq!(nvfp4_tp1.representation, GlmDraftRepresentation::Nvfp4W4a16);
    assert_eq!(nvfp4_tp1.block, 8);
    assert_eq!(nvfp4_tp1.config.block, 8);
    assert_eq!(nvfp4_tp1.config.drafts(), 7);
    assert_eq!(nvfp4_tp1.arena(0, 0)?.bytes(), 1_870_212_864);
    assert_eq!(nvfp4_tp1.required_bf16_shapes()?, vec![(6656, 1664), (6656, 256)]);

    // Explicit draft block override (16 vs default 8) scales all runtime workspaces/reductions 2x
    // while keeping the immutable weight arena identical, and fails closed outside 2..=checkpoint_block.
    let nvfp4_tp1_b16 = GlimmerDrafter::inspect_with_block(
        &cfg, &nvfp4_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false, Some(16),
    )?;
    assert_eq!(nvfp4_tp1_b16.block, 16);
    assert_eq!(nvfp4_tp1_b16.config.block, 16);
    assert_eq!(nvfp4_tp1_b16.config.drafts(), 15);
    assert_eq!(nvfp4_tp1_b16.arena(0, 0)?.bytes(), nvfp4_tp1.arena(0, 0)?.bytes());
    assert_eq!(
        nvfp4_tp1.ranks[0].owner_bytes("workspace.h")? * 2,
        nvfp4_tp1_b16.ranks[0].owner_bytes("workspace.h")?,
    );
    assert_eq!(
        nvfp4_tp1.ranks[0].owner_bytes("workspace.logits")? * 2,
        nvfp4_tp1_b16.ranks[0].owner_bytes("workspace.logits")?,
    );
    assert_eq!(nvfp4_tp1.reduce_bytes()? * 2, nvfp4_tp1_b16.reduce_bytes()?);
    assert_eq!(crate::plan::drafter::resolve_draft_block(4, None)?, 4);
    for invalid_block in [0usize, 1, 17] {
        assert!(
            GlimmerDrafter::inspect_with_block(
                &cfg, &nvfp4_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false, Some(invalid_block),
            )
            .is_err(),
            "expected block={invalid_block} to fail closed"
        );
    }

    let nvfp4_tp2 = GlimmerDrafter::inspect(&cfg, &nvfp4_dir, 16, 16, &[188, 188], WindowedPlaneKvLayout::Fp8, true)?;
    assert_eq!(nvfp4_tp2.arena(0, 0)?.bytes(), 1_213_665_024);
    assert_eq!(nvfp4_tp2.arena(1, 1)?.bytes(), 1_003_360_000);
    assert!(nvfp4_tp2.peer_exchange.is_some());

    let bf16_tp1 = GlimmerDrafter::inspect(&cfg, &bf16_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false)?;
    assert_eq!(bf16_tp1.representation, GlmDraftRepresentation::Bf16Only);
    assert_eq!(bf16_tp1.required_bf16_shapes()?.len(), 8);

    // Manifest fail-closed validation.
    let full_manifest = manifest_with_glimmer_draft(glimmer_manifest(true, true, 1, true), true, None);
    nvfp4_tp1.validate_manifest(&full_manifest)?;
    nvfp4_tp2.validate_manifest(&full_manifest)?;
    bf16_tp1.validate_manifest(&full_manifest)?;

    let no_nvfp4 = manifest_with_glimmer_draft(glimmer_manifest(true, true, 1, true), false, None);
    assert!(nvfp4_tp1.validate_manifest(&no_nvfp4).is_err());
    bf16_tp1.validate_manifest(&no_nvfp4)?;

    let no_conv = manifest_with_glimmer_draft(glimmer_manifest(true, true, 1, true), true, Some("draft_bf16_k6656_n1664"));
    assert!(nvfp4_tp1.validate_manifest(&no_conv).is_err());
    assert!(bf16_tp1.validate_manifest(&no_conv).is_err());

    // RFC §3.4: optional final_logit_softcapping & output_multiplier match target when present,
    // allowed absent, fail closed when mismatched.
    let mut matching_meta = synthetic_glimmer_drafter_config(true);
    matching_meta["dflash_config"]["final_logit_softcapping"] = serde_json::json!(cfg.final_logit_softcapping);
    matching_meta["dflash_config"]["output_multiplier"] = serde_json::json!(cfg.output_multiplier);
    let match_dir = dir.path().join("drafter-match-meta");
    write_synthetic_glimmer_drafter(&match_dir, &matching_meta, true)?;
    GlimmerDrafter::inspect(&cfg, &match_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false)?;

    let mut bad_softcap = matching_meta.clone();
    bad_softcap["dflash_config"]["final_logit_softcapping"] = serde_json::json!(30.0);
    let bad_dir = dir.path().join("drafter-bad-softcap");
    write_synthetic_glimmer_drafter(&bad_dir, &bad_softcap, true)?;
    assert!(GlimmerDrafter::inspect(&cfg, &bad_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false).is_err());

    let mut bad_mult = matching_meta;
    bad_mult["dflash_config"]["output_multiplier"] = serde_json::json!(1.0);
    let bad_mult_dir = dir.path().join("drafter-bad-mult");
    write_synthetic_glimmer_drafter(&bad_mult_dir, &bad_mult, true)?;
    assert!(GlimmerDrafter::inspect(&cfg, &bad_mult_dir, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false).is_err());

    // Refusal checks for mismatched hidden size, vocab size, target_layer_ids, and sliding_window.
    let assert_refused = |label: &str, mut raw: serde_json::Value, needle: &str| -> Result<()> {
        let bad_case = dir.path().join(format!("drafter-refuse-{label}"));
        std::fs::create_dir_all(&bad_case)?;
        std::fs::write(bad_case.join("config.json"), serde_json::to_vec(&raw)?)?;
        let err = GlimmerDrafter::inspect(&cfg, &bad_case, 16, 16, &[188], WindowedPlaneKvLayout::Fp8, false)
            .expect_err(&format!("expected refusal for {label}"));
        let msg = format!("{err:#}");
        assert!(msg.contains(needle), "{label}: expected {needle:?} in {msg:?}");
        raw.take();
        Ok(())
    };
    {
        let mut wrong_hidden = synthetic_glimmer_drafter_config(true);
        wrong_hidden["hidden_size"] = serde_json::json!(4096);
        assert_refused("wrong-hidden", wrong_hidden, "do not match target")?;

        let mut wrong_vocab = synthetic_glimmer_drafter_config(true);
        wrong_vocab["vocab_size"] = serde_json::json!(128_000);
        assert_refused("wrong-vocab", wrong_vocab, "do not match target")?;

        let mut wrong_window = synthetic_glimmer_drafter_config(true);
        wrong_window["sliding_window"] = serde_json::json!(1024);
        assert_refused("wrong-window", wrong_window, "sliding_window")?;

        let mut missing_window = synthetic_glimmer_drafter_config(true);
        missing_window.as_object_mut().unwrap().remove("sliding_window");
        assert_refused("missing-window", missing_window, "sliding_window")?;

        let mut empty_taps = synthetic_glimmer_drafter_config(true);
        empty_taps["dflash_config"]["target_layer_ids"] = serde_json::json!([]);
        assert_refused("empty-taps", empty_taps, "target_layer_ids")?;

        let mut dup_taps = synthetic_glimmer_drafter_config(true);
        dup_taps["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 13, 13, 37, 49]);
        assert_refused("duplicate-taps", dup_taps, "target_layer_ids")?;

        let mut oob_taps = synthetic_glimmer_drafter_config(true);
        oob_taps["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 13, 25, 37, 52]);
        assert_refused("oob-taps", oob_taps, "target_layer_ids")?;

        let mut neg_taps = synthetic_glimmer_drafter_config(true);
        neg_taps["dflash_config"]["target_layer_ids"] = serde_json::json!([-1, 13, 25, 37, 49]);
        assert_refused("negative-taps", neg_taps, "nonnegative integers")?;
    }

    // End-to-end admission with NVFP4 drafter (TP1, TP2 whole, TP2 split), BF16 drafter,
    // and SPECULATOR=off; plus TP2_DFLASH rejected on TP1 or without drafter.
    let manifest_path = dir.path().join("PROGRAMS_full.json");
    std::fs::write(&manifest_path, serde_json::to_vec(&full_manifest)?)?;
    let input = BudgetedPlanInput::open_with_families(&target_dir, crate::FAMILIES)?;

    for (ranks, tp2_dflash, draft_dir) in [
        (1usize, false, Some(nvfp4_dir.as_path())),
        (2, false, Some(nvfp4_dir.as_path())),
        (2, true, Some(nvfp4_dir.as_path())),
        (1, false, Some(bf16_dir.as_path())),
        (1, false, None),
    ] {
        let mut opts = SimCluster::zero_spark(ranks).plan_options();
        opts.decode_rows = Some(64);
        let layout = opts.layout.as_mut().unwrap();
        layout.workspace_manifest = Some(manifest_path.clone());
        layout.glimmer_drafter_snapshot = draft_dir.map(Path::to_path_buf);
        layout.tp2_dflash = tp2_dflash;
        let report = input.plan(&opts)?;
        assert!(
            report.executable(),
            "ranks={ranks} tp2_dflash={tp2_dflash} draft={draft_dir:?}: {:?} {:?}",
            report.config_error,
            report.hints
        );
        assert_eq!(
            report
                .fitq2
                .as_ref()
                .unwrap()
                .resident_accounting
                .as_ref()
                .unwrap()
                .other_bytes,
            0
        );
        assert_eq!(
            report.exl3_decode,
            Some(cuteafd_loader_placement::plan::fitq_decode::Decision {
                decode: cuteafd_loader_placement::plan::fitq_decode::Decode {
                    core: cuteafd_loader_placement::plan::fitq_decode::Policy::Int8,
                    routed: cuteafd_loader_placement::plan::fitq_decode::Policy::Int8,
                },
                why_exact: None,
            })
        );
    }

    // TP2_DFLASH refused on TP1 and when SPECULATOR=off.
    let mut bad_tp1 = SimCluster::zero_spark(1).plan_options();
    bad_tp1.layout.as_mut().unwrap().glimmer_drafter_snapshot = Some(nvfp4_dir.clone());
    bad_tp1.layout.as_mut().unwrap().tp2_dflash = true;
    assert!(!input.plan(&bad_tp1)?.executable());

    let mut bad_off = SimCluster::zero_spark(2).plan_options();
    bad_off.layout.as_mut().unwrap().tp2_dflash = true;
    assert!(!input.plan(&bad_off)?.executable());
    Ok(())
}

#[test]
#[ignore = "requires cached Muse-Glimmer / NVFP4-assistant snapshots (set CUTEAFD_DEPLOYMENT_TEST_HF_HOME)"]
fn real_checkpoint_dflash2_admission_and_memory_breakdown() -> Result<()> {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};

    let hf_home = std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("/mnt/sparknest/hf-home"));
    let hub = hf_home.join("hub");
    let bf16 = hub.join(
        "models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    );
    let fitq = hub.join(
        "models--wrldsuksgo2mars--Muse-Glimmer-1.5-30B-FITQ2-K6/snapshots/dddc184f6f81df09d9f4a95923267e6333ba10c9",
    );
    let drafter = hub.join(
        "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43",
    );
    anyhow::ensure!(
        bf16.join("config.json").is_file()
            && fitq.join("config.json").is_file()
            && drafter.join("model.safetensors").is_file(),
        "missing cached Muse-Glimmer / NVFP4-assistant snapshots under {}",
        hub.display()
    );

    for (label, target_path, is_fitq) in [
        ("BF16", bf16.as_path(), false),
        ("FITQ2-K6", fitq.as_path(), true),
    ] {
        let input = BudgetedPlanInput::open_with_families(target_path, crate::FAMILIES)?;
        for (mode, ranks, tp2_dflash, with_drafter) in [
            ("TP1+DFlash2", 1usize, false, true),
            ("TP2+DFlash2-whole", 2, false, true),
            ("TP2+DFlash2-split", 2, true, true),
            ("TP1+off", 1, false, false),
        ] {
            let mut opts = SimCluster::zero_spark(ranks).plan_options();
            opts.decode_rows = Some(64);
            let layout_opts = opts.layout.as_mut().unwrap();
            layout_opts.glimmer_drafter_snapshot = with_drafter.then(|| drafter.clone());
            layout_opts.tp2_dflash = tp2_dflash;
            let report = input.plan(&opts)?;
            assert!(
                report.executable(),
                "{label} {mode}: {:?} {:?}",
                report.config_error,
                report.hints
            );
            if is_fitq {
                assert_eq!(
                    report
                        .fitq2
                        .as_ref()
                        .unwrap()
                        .resident_accounting
                        .as_ref()
                        .unwrap()
                        .other_bytes,
                    0
                );
            }
            let ml = report.memory_layout.as_ref().unwrap();
            let served_ctx = report.phase_ledger.as_ref().unwrap().served_context_tokens;
            println!(
                "=== {label} {mode} (served_ctx={served_ctx}, pool_tokens={}, host_prefix_bytes={}) ===",
                ml.pool_tokens, report.host_budget_bytes
            );
            for dev in &ml.devices {
                let drafter_bytes: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Drafter)
                    .map(|i| i.bytes)
                    .sum();
                let drafter_arena_bytes: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Drafter && i.group == "weight arena")
                    .map(|i| i.bytes)
                    .sum();
                let transport_bytes: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Transport)
                    .map(|i| i.bytes)
                    .sum();
                let target_weight_bytes: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Weights)
                    .map(|i| i.bytes)
                    .sum();
                let kv_bytes: u64 = dev
                    .items
                    .iter()
                    .filter(|i| i.category == Category::Kv)
                    .map(|i| i.bytes)
                    .sum();
                let expected_drafter_arena = match (with_drafter, tp2_dflash, dev.index) {
                    (false, _, _) => 0,
                    (true, false, 0) => 1_870_212_864,
                    (true, false, _) => 0,
                    (true, true, 0) => 1_213_665_024,
                    (true, true, 1) => 1_003_360_000,
                    _ => unreachable!(),
                };
                assert_eq!(
                    drafter_arena_bytes, expected_drafter_arena,
                    "{label} {mode} r{} drafter arena bytes",
                    dev.index
                );
                assert_eq!(transport_bytes > 0, tp2_dflash);
                println!(
                    "  r{}: used={:.2} GiB / {:.2} GiB | weights={} B | drafter_total={} B (arena={} B) | transport={} B | kv={} B",
                    dev.index,
                    dev.used_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    dev.capacity_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    target_weight_bytes,
                    drafter_bytes,
                    drafter_arena_bytes,
                    transport_bytes,
                    kv_bytes,
                );
            }
        }
    }
    Ok(())
}

#[test]
fn bucketed_decode_graphs_admission_reserves_and_tp_parity() -> Result<()> {
    use crate::plan::admission::{
        decode_graph_rungs, graph_keys_per_rung, graph_policy, min_graph_reserve_bytes,
        resolve_buckets, resolve_graph_plan_with, BUCKETS_QUALIFIED,
    };
    use cuteafd_loader_placement::{
        placement::graph_reserve, serving_capacity::decode_graph_buckets::BucketsMode,
    };
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};

    assert!(BUCKETS_QUALIFIED);
    // TP1: Auto -> on; TP2: Auto -> off until TP2 golden & census clear (#1086); On stays explicit.
    assert!(!resolve_buckets(BucketsMode::Off, 1, true, 64)?);
    assert!(!resolve_buckets(BucketsMode::Off, 2, true, 64)?);
    assert!(!resolve_buckets(BucketsMode::Off, 1, false, 64)?);
    assert!(resolve_buckets(BucketsMode::Auto, 1, true, 64)?);
    assert!(!resolve_buckets(BucketsMode::Auto, 2, true, 64)?);
    assert!(!resolve_buckets(BucketsMode::Auto, 1, false, 64)?);
    assert!(resolve_buckets(BucketsMode::On, 1, true, 64)?);
    assert!(resolve_buckets(BucketsMode::On, 2, true, 64)?);
    assert!(resolve_buckets(BucketsMode::On, 1, false, 64).is_err());
    assert!(resolve_buckets(BucketsMode::On, 2, false, 64).is_err());
    assert!(resolve_buckets(BucketsMode::On, 1, true, 0).is_err());

    // Plan-time explicit GPU_GRAPH_RESERVE validation against measured multi-rung/single-graph needs:
    // 1. Old 4 MiB reserve on BF16 TP1: fits single-graph (min 2 MiB) but below 7-rung 14 MiB ->
    //    `auto` drops cleanly to single-graph with a note; `on` fails closed naming 14 MiB.
    assert_eq!(min_graph_reserve_bytes(1, 52, true, 64, false, 96 << 30)?, 14 << 20);
    assert_eq!(min_graph_reserve_bytes(1, 52, false, 64, false, 96 << 30)?, 2 << 20);
    assert_eq!(min_graph_reserve_bytes(1, 52, true, 64, true, 96 << 30)?, 46 << 20);
    assert_eq!(min_graph_reserve_bytes(1, 52, false, 64, true, 96 << 30)?, 8 << 20);
    let bf16_4m_auto = resolve_graph_plan_with(
        Some("4MiB"),
        None,
        None,
        BucketsMode::Auto,
        1,
        52,
        true,
        64,
        false,
        &[96 << 30],
    )?;
    assert!(!bf16_4m_auto.bucketed);
    assert_eq!(bf16_4m_auto.rungs, vec![64]);
    assert_eq!(bf16_4m_auto.policies[0].0.bytes, 4 << 20);
    assert!(bf16_4m_auto
        .fallback_note
        .as_deref()
        .is_some_and(|n| n.contains("14 MiB")));
    let bf16_4m_on_err = resolve_graph_plan_with(
        Some("4MiB"),
        None,
        None,
        BucketsMode::On,
        1,
        52,
        true,
        64,
        false,
        &[96 << 30],
    )
    .unwrap_err()
    .to_string();
    assert!(bf16_4m_on_err.contains("14 MiB"), "{bf16_4m_on_err}");

    // 2. Old 4 MiB reserve on FITQ2 TP1: below both 46 MiB bucketed and 8 MiB single-graph ->
    //    both `auto` and `on` refuse at plan time naming the required sizes.
    let fitq_4m_auto_err = resolve_graph_plan_with(
        Some("4MiB"),
        None,
        None,
        BucketsMode::Auto,
        1,
        52,
        true,
        64,
        true,
        &[96 << 30],
    )
    .unwrap_err()
    .to_string();
    assert!(
        fitq_4m_auto_err.contains("8 MiB") && fitq_4m_auto_err.contains("46 MiB"),
        "{fitq_4m_auto_err}"
    );
    let fitq_4m_on_err = resolve_graph_plan_with(
        Some("4MiB"),
        None,
        None,
        BucketsMode::On,
        1,
        52,
        true,
        64,
        true,
        &[96 << 30],
    )
    .unwrap_err()
    .to_string();
    assert!(fitq_4m_on_err.contains("46 MiB"), "{fitq_4m_on_err}");

    // 3. Explicit 16 MiB on FITQ2 TP1: fits single-graph (8 MiB) but below 46 MiB -> `auto` drops to
    //    1-graph cleanly, `on` refuses naming 46 MiB. Explicit 46 MiB enables buckets for both.
    let fitq_16m_auto = resolve_graph_plan_with(
        Some("16MiB"),
        None,
        None,
        BucketsMode::Auto,
        1,
        52,
        true,
        64,
        true,
        &[96 << 30],
    )?;
    assert!(!fitq_16m_auto.bucketed);
    assert_eq!(fitq_16m_auto.policies[0].0.bytes, 16 << 20);
    for mode in [BucketsMode::Auto, BucketsMode::On] {
        let ok = resolve_graph_plan_with(
            Some("46MiB"),
            None,
            None,
            mode,
            1,
            52,
            true,
            64,
            true,
            &[96 << 30],
        )?;
        assert!(ok.bucketed && ok.rungs.len() == 7 && ok.fallback_note.is_none());
    }
    // 4. Explicit 14 MiB on BF16 TP1 enables 7-rung buckets cleanly.
    for mode in [BucketsMode::Auto, BucketsMode::On] {
        let ok = resolve_graph_plan_with(
            Some("14MiB"),
            None,
            None,
            mode,
            1,
            52,
            true,
            64,
            false,
            &[96 << 30],
        )?;
        assert!(ok.bucketed && ok.rungs.len() == 7 && ok.fallback_note.is_none());
    }
    // 5. Explicit 0 disables buckets under auto and fails closed under on naming required MiB.
    let zero_auto = resolve_graph_plan_with(
        Some("0"),
        None,
        None,
        BucketsMode::Auto,
        1,
        52,
        true,
        64,
        false,
        &[96 << 30],
    )?;
    assert!(!zero_auto.bucketed && zero_auto.policies[0].0.bytes == 0);
    let zero_on_err = resolve_graph_plan_with(
        Some("0"),
        None,
        None,
        BucketsMode::On,
        1,
        52,
        true,
        64,
        false,
        &[96 << 30],
    )
    .unwrap_err()
    .to_string();
    assert!(zero_on_err.contains("14 MiB"), "{zero_on_err}");

    assert_eq!(decode_graph_rungs(64, false), vec![64]);
    assert_eq!(decode_graph_rungs(64, true), vec![1, 4, 8, 16, 32, 48, 64]);
    assert_eq!(
        decode_graph_rungs(128, true),
        vec![1, 4, 8, 16, 32, 48, 64, 96, 128]
    );
    assert_eq!(decode_graph_rungs(24, true), vec![1, 4, 8, 16, 24]);
    assert_eq!(decode_graph_rungs(1, true), vec![1]);
    assert_eq!(graph_keys_per_rung(1, 52), 1);
    assert_eq!(graph_keys_per_rung(2, 52), 104);

    // Reserve pricing under default memory policy (no env override).
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
        let (tp1_off, a_off) = graph_policy(1, 0, 52, false, false, 64, false, 96 << 30)?;
        assert_eq!((tp1_off.bytes, a_off), (0, false));

        // TP1 unbucketed: BF16 keeps measured 4 MiB (#1073); FITQ2 uses 16 MiB @ D64 / 32 MiB @ D128.
        let (tp1_fixed_bf16, a_fixed_bf16) = graph_policy(1, 0, 52, true, false, 64, false, 96 << 30)?;
        assert_eq!((tp1_fixed_bf16.bytes, a_fixed_bf16), (4 << 20, false));
        let (tp1_fixed_fitq, a_fixed_fitq) = graph_policy(1, 0, 52, true, false, 64, true, 96 << 30)?;
        assert_eq!((tp1_fixed_fitq.bytes, a_fixed_fitq), (16 << 20, true));
        let (tp1_fixed_fitq128, _) = graph_policy(1, 0, 52, true, false, 128, true, 96 << 30)?;
        assert_eq!(tp1_fixed_fitq128.bytes, 32 << 20);

        // TP1 bucketed (measured SM120 working sets via resolve_working_set):
        // BF16 (#31921: W1=14 MiB -> soft 110 MiB, hard 114 MiB @ D64; 128 MiB @ D128)
        let (tp1_bf16_b64, a_bf16_b64) = graph_policy(1, 0, 52, true, true, 64, false, 96 << 30)?;
        assert_eq!((tp1_bf16_b64.base_bytes, tp1_bf16_b64.bytes, a_bf16_b64), (110 << 20, 114 << 20, false));
        let (tp1_bf16_b128, a_bf16_b128) = graph_policy(1, 0, 52, true, true, 128, false, 96 << 30)?;
        assert_eq!((tp1_bf16_b128.base_bytes, tp1_bf16_b128.bytes, a_bf16_b128), (124 << 20, 128 << 20, true));

        // FITQ2-K6 (#31912: W1=46 MiB -> soft 142 MiB, hard 158 MiB @ D64; 204 MiB @ D128)
        let (tp1_fitq_b64, a_fitq_b64) = graph_policy(1, 0, 52, true, true, 64, true, 96 << 30)?;
        assert_eq!((tp1_fitq_b64.base_bytes, tp1_fitq_b64.bytes, a_fitq_b64), (142 << 20, 158 << 20, false));
        let (tp1_fitq_b128, a_fitq_b128) = graph_policy(1, 0, 52, true, true, 128, true, 96 << 30)?;
        assert_eq!((tp1_fitq_b128.base_bytes, tp1_fitq_b128.bytes, a_fitq_b128), (188 << 20, 204 << 20, true));

        // TP2 unbucketed (16 MiB) and bucketed (192 MiB BF16, 158 MiB FITQ2 floor @ D64), symmetric across ranks.
        let (tp2_fixed0, a2_fixed0) = graph_policy(2, 0, 52, true, false, 64, false, 96 << 30)?;
        let (tp2_fixed1, a2_fixed1) = graph_policy(2, 1, 52, true, false, 64, false, 96 << 30)?;
        assert_eq!((tp2_fixed0.bytes, a2_fixed0), (16 << 20, true));
        assert_eq!((tp2_fixed1.bytes, a2_fixed1), (16 << 20, true));

        let (tp2_b0, a2_b0) = graph_policy(2, 0, 52, true, true, 64, false, 96 << 30)?;
        let (tp2_b1, a2_b1) = graph_policy(2, 1, 52, true, true, 64, false, 96 << 30)?;
        assert_eq!((tp2_b0.bytes, a2_b0), (192 << 20, false));
        assert_eq!((tp2_b1.bytes, a2_b1), (192 << 20, false));

        assert_eq!(tp2_b0.base_bytes, 184 << 20);
        assert_eq!(tp2_b1.growth_headroom, Some(8 << 20));
        for (rank, d64) in [tp2_b0, tp2_b1].iter().enumerate() {
            let (wide, assumed) = graph_policy(2, rank, 52, true, true, 128, false, 96 << 30)?;
            assert!(wide.bytes >= d64.bytes);
            assert_eq!((wide.bytes, assumed), (280 << 20, true));
        }
        let wide_override = |total| {
            resolve_graph_plan_with(
                Some(total), None, None, BucketsMode::On, 2, 52, true, 128, false, &[96 << 30; 2],
            )
        };
        assert!(wide_override("gpu1=132MiB").is_err());
        let wide = wide_override("gpu1=134MiB")?;
        let (default, default_assumed) = wide.policies[0];
        let (explicit, explicit_assumed) = wide.policies[1];
        assert_eq!((default.bytes, default_assumed), (280 << 20, true));
        assert_eq!((explicit.bytes, explicit_assumed), (134 << 20, false));
        for (total, accepted) in [("88MiB", false), ("104MiB", true)] {
            let plan = resolve_graph_plan_with(
                Some(total), None, None, BucketsMode::On, 2, 52, true, 64, false, &[96 << 30; 2],
            );
            assert_eq!(plan.is_ok(), accepted, "{total}");
        }

        let (tp2_fitq0, a2_fitq0) = graph_policy(2, 0, 52, true, true, 64, true, 96 << 30)?;
        assert_eq!((tp2_fitq0.bytes, a2_fitq0), (158 << 20, true));
        Ok(())
    })?;

    // Full planner integration across TP1 and TP2 with canonical graph reserve owners and other_bytes == 0.
    // Fixture is FITQ2-K6: TP1 Auto resolves to bucketed graphs (158 MiB), while TP2 Auto stays
    // unbucketed (16 MiB) until live TP2 golden & census clear (#1086); explicit On stays 158 MiB.
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    for (ranks, expected_fixed, expected_auto, expected_on) in [
        (1usize, 16u64 << 20, 158u64 << 20, 158u64 << 20),
        (2usize, 16u64 << 20, 16u64 << 20, 158u64 << 20),
    ] {
        for (mode, expected_reserve) in [
            (BucketsMode::Off, expected_fixed),
            (BucketsMode::Auto, expected_auto),
            (BucketsMode::On, expected_on),
        ] {
            let mut opts = SimCluster::zero_spark(ranks).context(32768).plan_options();
            opts.layout.as_mut().unwrap().decode_graph_buckets = mode;
            let report = input.plan(&opts)?;
            assert!(report.executable(), "ranks={ranks} mode={mode:?}: {:?}", report.hints);
            assert_eq!(
                report
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap()
                    .other_bytes,
                0
            );
            let layout = report.memory_layout.as_ref().unwrap();
            assert_eq!(layout.devices.len(), ranks);
            for (rank, device) in layout.devices.iter().enumerate() {
                let owners: Vec<_> = device
                    .items
                    .iter()
                    .filter(|i| graph_reserve::is_source(&i.group))
                    .map(|i| (i.group.as_str(), i.bytes))
                    .collect();
                assert_eq!(
                    owners,
                    vec![(graph_reserve::source(&format!("glimmer.graphs.{rank}")).as_str(), expected_reserve)],
                    "ranks={ranks} rank={rank} mode={mode:?}"
                );
            }
        }
        // DECODE_GRAPH_BUCKETS=on with DECODE_GRAPHS=off fails closed on both TP1 and TP2.
        let mut opts = SimCluster::zero_spark(ranks).context(32768).plan_options();
        opts.layout.as_mut().unwrap().decode_graphs = false;
        opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
        assert!(!input.plan(&opts)?.executable(), "ranks={ranks}");
    }
    Ok(())
}

#[test]
fn stage_b_attention_and_bms_workspace_admission_matches_tp1_tp2_and_zero_other_bytes() -> Result<()> {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};
    use GqaRowServingLayout::{Bf16, I4mr, I8, I8I4m};

    // Exact split-K attention scratch formulas match SparkInfer muse_glimmer.attention_scratch_bytes.
    assert_eq!(attention_scratch_bytes(32, 64, 32)?, 33_816_576);
    assert_eq!(attention_scratch_bytes(32, 128, 32)?, 67_633_152);
    assert_eq!(attention_scratch_bytes(16, 64, 32)?, 16_908_288);
    assert_eq!(attention_scratch_bytes(16, 128, 32)?, 33_816_576);
    assert_eq!(attention_scratch_bytes(32, 64, 1)?, 1024);

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let cfg = Config::parse(&config())?;

    for world in [1usize, 2] {
        for (full, sliding) in [(Bf16, Bf16), (I8, I8), (I8I4m, I8), (I4mr, I8)] {
            let formats = MuseKvFormats { full, sliding };
            let mut opts = SimCluster::zero_spark(world).context(32768).plan_options();
            opts.decode_rows = Some(64);
            opts.layout.as_mut().unwrap().glimmer_kv = formats;
            let report = input.plan(&opts)?;
            assert!(
                report.executable(),
                "world={world} {formats:?}: {:?}",
                report.hints
            );
            assert_eq!(
                report
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap()
                    .other_bytes,
                0
            );
            let kv = KvLayout::new(&cfg, world, formats, 64)?;
            let ws = RankWorkspace::new(&cfg, &kv, world, 64, 4096, 16, 32768)?;
            let device = &report.memory_layout.as_ref().unwrap().devices[0];
            let group_bytes = |group: &str| -> u64 {
                device
                    .items
                    .iter()
                    .filter(|i| i.group == group)
                    .map(|i| i.bytes)
                    .sum()
            };
            assert_eq!(group_bytes("attention split-K scratch"), ws.attn_scratch_bytes as u64);
            assert_eq!(group_bytes("sliding step KV records"), ws.kv_step_bytes as u64);
            assert_eq!(group_bytes("step rotary cos/sin"), (ws.rope_cos_bytes + ws.rope_sin_bytes) as u64);
            assert_eq!(group_bytes("row descriptors"), ws.metadata_bytes as u64);
            assert_eq!(group_bytes("full KV page table"), ws.pages_bytes as u64);
            assert_eq!(group_bytes("decode live-rows header"), ws.step_header_bytes as u64);
            if let Some(bms) = ws.bms {
                assert_eq!(
                    group_bytes(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER),
                    bms.launch_rows_bytes as u64
                );
                assert_eq!(
                    group_bytes(cuteafd_core::KV_BMS_SEAL_LIST_OWNER),
                    bms.seal_banks.bytes()?
                );
                assert_eq!(group_bytes("bms staging slots"), bms.staging_slots_bytes as u64);
            } else {
                assert_eq!(group_bytes(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER), 0);
                assert_eq!(group_bytes(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), 0);
                assert_eq!(group_bytes("bms staging slots"), 0);
            }
            // Verify pinned ordered upload mirror totals match RankWorkspace byte-for-byte.
            let host = report.host_ledger.as_ref().unwrap();
            let pinned_uploads: u64 = host
                .items
                .iter()
                .filter(|i| {
                    i.group == "ordered text uploads"
                        || i.group == cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER
                })
                .map(|i| i.bytes)
                .sum();
            assert_eq!(
                pinned_uploads,
                (world * ws.total_pinned_upload_bytes()) as u64,
                "world={world} {formats:?}"
            );
        }
    }

    // Manifest missing glimmer/glimmer2 attention programs fails closed during solve.
    let empty_manifest = dir.path().join("no_attn_PROGRAMS.json");
    std::fs::write(&empty_manifest, br#"{"families":{},"programs":[]}"#)?;
    let mut opts = SimCluster::zero_spark(1).context(32768).plan_options();
    opts.layout.as_mut().unwrap().workspace_manifest = Some(empty_manifest);
    let bad = input.plan(&opts)?;
    assert!(!bad.executable(), "manifest lacking glimmer attention must fail closed");

    // Bucketed mode requires *_live twins when manifest is provided.
    let exact_only = dir.path().join("exact_only_PROGRAMS.json");
    let mut m = glimmer_manifest(true, true, 1, true);
    m["programs"]
        .as_array_mut()
        .unwrap()
        .retain(|p| !p["name"].as_str().unwrap_or("").ends_with("_live"));
    std::fs::write(&exact_only, serde_json::to_vec(&m)?)?;
    let mut opts = SimCluster::zero_spark(1).context(32768).plan_options();
    opts.layout.as_mut().unwrap().workspace_manifest = Some(exact_only);
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Off;
    assert!(input.plan(&opts)?.executable(), "exact-only manifest passes when buckets=off");
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
    assert!(!input.plan(&opts)?.executable(), "exact-only manifest must fail closed when buckets=on");

    // 1. Pre-#1147 manifest (exact A16 *_live + exact a8_decode, NO *_a8_decode_live):
    //    EXL3_DECODE=exact passes when buckets=on; EXL3_DECODE=auto and int8 BOTH fail closed
    //    under buckets=on (naming the missing *_a8_decode_live twin), pass under buckets=off, and
    //    drop cleanly to single fixed-width graph under buckets=auto.
    //    By contrast, a genuine no-INT8 manifest (0/5 exact a8_decode, A16 *_live present) lets
    //    EXL3_DECODE=auto fall back cleanly to 16-bit with buckets=on.
    let no_int8_live = dir.path().join("no_int8_live_PROGRAMS.json");
    let no_int8_m = glimmer_manifest_with_a8_decode_live(true, false, false, 1, true);
    std::fs::write(&no_int8_live, serde_json::to_vec(&no_int8_m)?)?;
    opts.layout.as_mut().unwrap().workspace_manifest = Some(no_int8_live);
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
    let no_int8_auto = input.plan(&opts)?;
    assert!(
        no_int8_auto.executable(),
        "EXL3_DECODE=auto on no-INT8 manifest must fall back cleanly to 16-bit with buckets=on: {:?}",
        no_int8_auto.hints
    );
    assert_eq!(
        no_int8_auto.exl3_decode.as_ref().map(|d| d.decode),
        Some(cuteafd_loader_placement::plan::fitq_decode::Decode::EXACT)
    );

    let pre1147_live = dir.path().join("pre1147_live_PROGRAMS.json");
    let pre1147_m = glimmer_manifest_with_a8_decode_live(true, true, false, 1, true);
    std::fs::write(&pre1147_live, serde_json::to_vec(&pre1147_m)?)?;
    opts.layout.as_mut().unwrap().workspace_manifest = Some(pre1147_live.clone());
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
    let pre1147_auto_on = input.plan(&opts)?;
    assert!(
        !pre1147_auto_on.executable(),
        "DECODE_GRAPH_BUCKETS=on + EXL3_DECODE=auto must fail closed when exact a8_decode exists without *_a8_decode_live"
    );
    let pre1147_auto_err = format!("{:?} {:?}", pre1147_auto_on.config_error, pre1147_auto_on.hints);
    assert!(pre1147_auto_err.contains("_a8_decode_live"), "{pre1147_auto_err}");
    opts.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
    opts.layout.as_mut().unwrap().fitq_decode =
        cuteafd_loader_placement::plan::fitq_decode::Request::EXACT;
    assert!(
        input.plan(&opts)?.executable(),
        "EXL3_DECODE=exact on full A16 live manifest passes when buckets=on"
    );

    let fitq_dir = tempfile::tempdir()?;
    fixture(fitq_dir.path())?;
    let fitq_input = BudgetedPlanInput::open_with_families(fitq_dir.path(), crate::FAMILIES)?;
    for req in [
        cuteafd_loader_placement::plan::fitq_decode::Request::AUTO,
        cuteafd_loader_placement::plan::fitq_decode::Request::INT8,
    ] {
        let mut fitq_opts = SimCluster::zero_spark(1).context(32768).plan_options();
        fitq_opts.layout.as_mut().unwrap().workspace_manifest = Some(pre1147_live.clone());
        fitq_opts.fitq_decode = req;
        fitq_opts.layout.as_mut().unwrap().fitq_decode = req;
        fitq_opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
        assert!(
            !fitq_input.plan(&fitq_opts)?.executable(),
            "DECODE_GRAPH_BUCKETS=on + EXL3_DECODE={req} must fail closed when manifest lacks *_a8_decode_live twins"
        );
        fitq_opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Auto;
        let i8_auto_pre1147 = fitq_input.plan(&fitq_opts)?;
        assert!(
            i8_auto_pre1147.executable(),
            "DECODE_GRAPH_BUCKETS=auto + EXL3_DECODE={req} must drop cleanly to exact-row graph without *_a8_decode_live: {:?}",
            i8_auto_pre1147.hints
        );
        fitq_opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Off;
        assert!(
            fitq_input.plan(&fitq_opts)?.executable(),
            "DECODE_GRAPH_BUCKETS=off + EXL3_DECODE={req} must pass without *_a8_decode_live"
        );
    }

    // 2. #1147 manifest WITH complete *_a8_decode_live twins:
    //    EXL3_DECODE=auto and int8 + DECODE_GRAPH_BUCKETS=on, auto, and off all pass across TP1 & TP2 and D64/D128/D512.
    let drafter_dir = dir.path().join("drafter-1147-nvfp4");
    write_synthetic_glimmer_drafter(&drafter_dir, &synthetic_glimmer_drafter_config(true), true)?;
    let full_live = dir.path().join("full_live_1147_PROGRAMS.json");
    let full_m = manifest_with_glimmer_draft(
        glimmer_manifest_with_a8_decode_live(true, true, true, 1, true),
        true,
        None,
    );
    std::fs::write(&full_live, serde_json::to_vec(&full_m)?)?;
    for req in [
        cuteafd_loader_placement::plan::fitq_decode::Request::AUTO,
        cuteafd_loader_placement::plan::fitq_decode::Request::INT8,
    ] {
        for world in [1usize, 2] {
            for (concurrency, decode_rows) in [(16u64, 64u32), (16, 128), (64, 512)] {
                for mode in [BucketsMode::On, BucketsMode::Auto, BucketsMode::Off] {
                    let mut o = SimCluster::zero_spark(world).context(32768).plan_options();
                    o.decode_rows = Some(decode_rows);
                    o.fitq_decode = req;
                    let lay = o.layout.as_mut().unwrap();
                    lay.concurrency = concurrency;
                    lay.glimmer_drafter_snapshot = (decode_rows > 64).then(|| drafter_dir.clone());
                    lay.workspace_manifest = Some(full_live.clone());
                    lay.fitq_decode = req;
                    lay.decode_graph_buckets = mode;
                    let report = fitq_input.plan(&o)?;
                    assert!(
                        report.executable(),
                        "req={req} world={world} c={concurrency} d={decode_rows} mode={mode:?} must accept INT8 with #1147 *_live twins: {:?}",
                        report.hints
                    );
                    assert_eq!(
                        report.exl3_decode.as_ref().map(|d| d.decode),
                        Some(cuteafd_loader_placement::plan::fitq_decode::Decode {
                            core: cuteafd_loader_placement::plan::fitq_decode::Policy::Int8,
                            routed: cuteafd_loader_placement::plan::fitq_decode::Policy::Int8,
                        }),
                        "req={req} world={world} c={concurrency} d={decode_rows} mode={mode:?}"
                    );
                }
            }
        }
    }

    // Automatic DECODE_ROWS = max(64, requests * 8) with default block 8 on FITQ2-K6 keeps
    // EXL3_PREFILL=int8 and calibrated 214 MiB SM120 graph reserve at C64/D512 (#1117).
    for (concurrency, expected_rows, expected_graph_mib) in [(16u64, 128u32, 204u64), (64, 512, 214)] {
        let mut o = SimCluster::zero_spark(1).context(32768).plan_options();
        let lay = o.layout.as_mut().unwrap();
        lay.concurrency = concurrency;
        lay.glimmer_drafter_snapshot = Some(drafter_dir.clone());
        lay.workspace_manifest = Some(full_live.clone());
        let report = fitq_input.plan(&o)?;
        assert!(report.executable(), "auto C{concurrency}: {:?}", report.hints);
        assert_eq!(report.decode_rows, expected_rows, "auto C{concurrency}");
        let graph_bytes: u64 = report.memory_layout.as_ref().unwrap().devices[0]
            .items
            .iter()
            .filter(|i| cuteafd_loader_placement::placement::graph_reserve::is_source(&i.group))
            .map(|i| i.bytes)
            .sum();
        assert_eq!(graph_bytes, expected_graph_mib << 20, "graph reserve C{concurrency}");
    }

    // 3. Partial *_a8_decode_live manifest (drop one core twin, one input twin, or one output twin)
    //    fails closed under BOTH on and auto for BOTH EXL3_DECODE=auto and int8 naming the missing twin,
    //    while buckets=off and EXL3_DECODE=exact still succeed.
    for (tag, drop_name) in [
        ("core_live", "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode_live"),
        ("input_live", "dense_trellis_k6_trellis_input_k6656_fitq_q4k6_a8_decode_live"),
        ("output_live", "dense_trellis_k6_trellis_output_n4096_bf16_live"),
    ] {
        let partial_live = dir.path().join(format!("partial_live_{tag}_PROGRAMS.json"));
        let mut partial_m = full_m.clone();
        partial_m["programs"]
            .as_array_mut()
            .unwrap()
            .retain(|p| p["name"].as_str() != Some(drop_name));
        std::fs::write(&partial_live, serde_json::to_vec(&partial_m)?)?;
        for req in [
            cuteafd_loader_placement::plan::fitq_decode::Request::AUTO,
            cuteafd_loader_placement::plan::fitq_decode::Request::INT8,
        ] {
            for mode in [BucketsMode::On, BucketsMode::Auto] {
                let mut o = SimCluster::zero_spark(1).context(32768).plan_options();
                o.fitq_decode = req;
                let lay = o.layout.as_mut().unwrap();
                lay.workspace_manifest = Some(partial_live.clone());
                lay.fitq_decode = req;
                lay.decode_graph_buckets = mode;
                let report = fitq_input.plan(&o)?;
                assert!(
                    !report.executable(),
                    "partial {tag} manifest must fail closed under req={req} mode={mode:?}"
                );
                let err_text = format!("{:?} {:?}", report.config_error, report.hints);
                assert!(
                    err_text.contains(drop_name),
                    "partial {tag} req={req} mode={mode:?} must name {drop_name}: {err_text}"
                );
            }
            let mut o_off = SimCluster::zero_spark(1).context(32768).plan_options();
            o_off.fitq_decode = req;
            let lay = o_off.layout.as_mut().unwrap();
            lay.workspace_manifest = Some(partial_live.clone());
            lay.fitq_decode = req;
            lay.decode_graph_buckets = BucketsMode::Off;
            assert!(
                fitq_input.plan(&o_off)?.executable(),
                "partial {tag} must still admit under buckets=off req={req}"
            );
        }
    }

    // 4. Shared input-only *_a8_decode_live twins (e.g. CUTEAFD_LIVE_ROW_FAMILIES=qwen4moe without
    //    glimmer: K2048/K4096 input twins exist while Glimmer's core twins are all absent):
    //    auto treats this as "no twins" and drops cleanly to single fixed-width graphs (16 MiB),
    //    while explicit on fails closed naming the missing Glimmer program and DECODE_GRAPH_BUCKETS=off.
    let shared_input_only = dir.path().join("shared_input_only_1147_PROGRAMS.json");
    let mut input_only_m = full_m.clone();
    input_only_m["programs"].as_array_mut().unwrap().retain(|p| {
        let name = p["name"].as_str().unwrap_or("");
        if !name.ends_with("_a8_decode_live") {
            return true;
        }
        matches!(
            name,
            "dense_trellis_k6_trellis_input_k2048_fitq_q4k6_a8_decode_live"
                | "dense_trellis_k6_trellis_input_k4096_fitq_q4k6_a8_decode_live"
        )
    });
    std::fs::write(&shared_input_only, serde_json::to_vec(&input_only_m)?)?;
    for world in [1usize, 2] {
        let mut o_auto = SimCluster::zero_spark(world).context(32768).plan_options();
        o_auto.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::INT8;
        let lay = o_auto.layout.as_mut().unwrap();
        lay.workspace_manifest = Some(shared_input_only.clone());
        lay.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::INT8;
        lay.decode_graph_buckets = BucketsMode::Auto;
        let report_auto = fitq_input.plan(&o_auto)?;
        assert!(
            report_auto.executable(),
            "world={world} shared input-only *_a8_decode_live must drop cleanly to exact-row under auto: {:?} {:?}",
            report_auto.config_error,
            report_auto.hints
        );
        let graph_bytes: u64 = report_auto
            .memory_layout
            .as_ref()
            .unwrap()
            .devices[0]
            .items
            .iter()
            .filter(|i| cuteafd_loader_placement::placement::graph_reserve::is_source(&i.group))
            .map(|i| i.bytes)
            .sum();
        assert_eq!(graph_bytes, 16u64 << 20, "world={world} auto fallback must charge exact-row reserve");

        let mut o_on = SimCluster::zero_spark(world).context(32768).plan_options();
        o_on.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::INT8;
        let lay_on = o_on.layout.as_mut().unwrap();
        lay_on.workspace_manifest = Some(shared_input_only.clone());
        lay_on.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::INT8;
        lay_on.decode_graph_buckets = BucketsMode::On;
        let report_on = fitq_input.plan(&o_on)?;
        assert!(
            !report_on.executable(),
            "world={world} shared input-only *_a8_decode_live must fail closed under on"
        );
        let err_text = format!("{:?} {:?}", report_on.config_error, report_on.hints);
        assert!(
            err_text.contains("_a8_decode_live") && err_text.contains("DECODE_GRAPH_BUCKETS=off"),
            "world={world} explicit on error must name missing program and DECODE_GRAPH_BUCKETS=off: {err_text}"
        );
    }
    Ok(())
}

#[test]
fn default_installed_manifest_drives_exl3_decode_auto_when_workspace_manifest_is_none() -> Result<()> {
    use crate::plan::admission::{
        dense_scratch_layout, resolve_manifest_path, with_default_manifest_for_tests,
    };
    use cuteafd_loader_placement::{
        plan::{
            fitq_decode::{Decode, Policy as DecodePolicy, Request as DecodeRequest},
            fitq_prefill::Policy as PrefillPolicy,
        },
        serving_capacity::decode_graph_buckets::BucketsMode,
    };
    use cuteafd_loader_plan::plan::testing::{BudgetedPlanInput, SimCluster};

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;

    let complete_path = dir.path().join("installed_complete.json");
    let no_int8_path = dir.path().join("installed_no_int8.json");
    let partial_exact_path = dir.path().join("installed_partial_exact.json");
    let partial_live_path = dir.path().join("installed_partial_live.json");
    let absent_path = dir.path().join("absent_PROGRAMS.json");

    let complete = glimmer_manifest_with_a8_decode_live(true, true, true, 1, true);
    let no_int8 = glimmer_manifest_with_a8_decode_live(true, false, false, 1, true);
    let mut partial_exact = complete.clone();
    for p in partial_exact["families"]["dense_trellis_k6"]["row_policies"]
        .as_array_mut()
        .unwrap()
    {
        if p["shape"] == "glimmer_q" || p["shape"] == "glimmer_q_tp2" {
            p.as_object_mut()
                .unwrap()
                .retain(|k, _| !k.starts_with("a8_decode"));
        }
    }
    let mut partial_live = complete.clone();
    partial_live["programs"].as_array_mut().unwrap().retain(|p| {
        !matches!(
            p["name"].as_str(),
            Some("dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_a8_decode_live")
                | Some("dense_trellis_k6_trellis_glimmer_q_tp2_fitq_q4k6_a8_decode_live")
        )
    });

    std::fs::write(&complete_path, serde_json::to_vec(&complete)?)?;
    std::fs::write(&no_int8_path, serde_json::to_vec(&no_int8)?)?;
    std::fs::write(&partial_exact_path, serde_json::to_vec(&partial_exact)?)?;
    std::fs::write(&partial_live_path, serde_json::to_vec(&partial_live)?)?;

    // resolve_manifest_path precedence: explicit always wins; absent default yields None.
    assert_eq!(
        resolve_manifest_path(Some(&no_int8_path), &complete_path),
        Some(no_int8_path.as_path())
    );
    assert_eq!(
        resolve_manifest_path(None, &complete_path),
        Some(complete_path.as_path())
    );
    assert_eq!(resolve_manifest_path(None, &absent_path), None);

    let fitq_bytes = |report: &cuteafd_loader_plan::plan::PlanReport| -> u64 {
        report.memory_layout.as_ref().unwrap().devices[0]
            .items
            .iter()
            .filter(|i| i.group == "FITQ projection")
            .map(|i| i.bytes)
            .sum()
    };

    for world in [1usize, 2] {
        let weights = ck.weights(0, world)?;
        let expected_int8 = dense_scratch_layout(
            &weights.dense,
            64,
            4096,
            PrefillPolicy::Int8,
            DecodePolicy::Int8,
            Some(&complete),
        )?
        .unwrap()
        .bytes()? as u64;
        let expected_exact = dense_scratch_layout(
            &weights.dense,
            64,
            4096,
            PrefillPolicy::Int8,
            DecodePolicy::Exact,
            Some(&no_int8),
        )?
        .unwrap()
        .bytes()? as u64;
        let expected_shape = if world == 1 { "glimmer_q" } else { "glimmer_q_tp2" };

        let plan_no_workspace_manifest = |decode: DecodeRequest, buckets: BucketsMode| {
            let mut opts = SimCluster::zero_spark(world).plan_options();
            opts.decode_rows = Some(64);
            opts.fitq_decode = decode;
            let lay = opts.layout.as_mut().unwrap();
            lay.workspace_manifest = None;
            lay.fitq_decode = decode;
            lay.decode_graph_buckets = buckets;
            input.plan(&opts)
        };

        // 1. Complete image manifest + workspace_manifest=None -> auto selects Int8 and publishes Decision.
        with_default_manifest_for_tests(&complete_path, || -> Result<()> {
            let report = plan_no_workspace_manifest(DecodeRequest::AUTO, BucketsMode::Auto)?;
            assert!(report.executable(), "world={world}: {:?}", report.hints);
            assert_eq!(fitq_bytes(&report), expected_int8, "world={world}");
            assert_eq!(
                report.exl3_decode,
                Some(cuteafd_loader_placement::plan::fitq_decode::Decision {
                    decode: Decode {
                        core: DecodePolicy::Int8,
                        routed: DecodePolicy::Int8,
                    },
                    why_exact: None,
                }),
                "world={world}"
            );
            assert_eq!(
                report
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .as_ref()
                    .unwrap()
                    .other_bytes,
                0
            );
            Ok(())
        })?;

        // 2. INT8-less image manifest + workspace_manifest=None -> auto falls back to Exact with why_exact,
        //    so run-family.sh passes CUTEAFD_EXL3_DECODE=exact instead of refusing; explicit int8 still refuses.
        with_default_manifest_for_tests(&no_int8_path, || -> Result<()> {
            let report = plan_no_workspace_manifest(DecodeRequest::AUTO, BucketsMode::Auto)?;
            assert!(report.executable(), "world={world}: {:?}", report.hints);
            assert_eq!(fitq_bytes(&report), expected_exact, "world={world}");
            let decision = report
                .exl3_decode
                .as_ref()
                .expect("INT8-less image manifest must publish exact decision with reason");
            assert_eq!(decision.decode, Decode::EXACT, "world={world}");
            assert!(
                decision
                    .why_exact
                    .as_deref()
                    .is_some_and(|w| w.contains("no FITQ INT8 decode programs")),
                "world={world}: {:?}",
                decision.why_exact
            );
            assert!(
                !plan_no_workspace_manifest(DecodeRequest::INT8, BucketsMode::Auto)?.executable(),
                "world={world}: explicit int8 must refuse INT8-less image manifest"
            );
            Ok(())
        })?;

        // 3. Partial exact image manifest + workspace_manifest=None -> auto refuses fail-closed naming the
        //    missing program; explicit exact still admits cleanly.
        with_default_manifest_for_tests(&partial_exact_path, || -> Result<()> {
            let refused = plan_no_workspace_manifest(DecodeRequest::AUTO, BucketsMode::Auto)?;
            assert!(!refused.executable(), "world={world}: partial exact image manifest must fail closed");
            let err_text = format!("{:?} {:?}", refused.config_error, refused.hints);
            let want = format!("trellis_{expected_shape}_fitq_q4k6_a8_decode");
            assert!(err_text.contains(&want), "world={world}: expected {want} in {err_text}");

            let exact = plan_no_workspace_manifest(DecodeRequest::EXACT, BucketsMode::Auto)?;
            assert!(exact.executable(), "world={world}: exact must admit on partial image manifest");
            assert_eq!(exact.exl3_decode.as_ref().map(|d| d.decode), Some(Decode::EXACT));
            Ok(())
        })?;

        // 4. Partial live image manifest + workspace_manifest=None -> auto refuses fail-closed
        //    under both buckets=auto and buckets=on, naming the missing *_a8_decode_live twin.
        with_default_manifest_for_tests(&partial_live_path, || -> Result<()> {
            let want = format!("trellis_{expected_shape}_fitq_q4k6_a8_decode_live");
            for buckets in [BucketsMode::Auto, BucketsMode::On] {
                let refused = plan_no_workspace_manifest(DecodeRequest::AUTO, buckets)?;
                assert!(
                    !refused.executable(),
                    "world={world} buckets={buckets:?}: partial live image manifest must fail closed"
                );
                let err_text = format!("{:?} {:?}", refused.config_error, refused.hints);
                assert!(
                    err_text.contains(&want),
                    "world={world} buckets={buckets:?}: expected {want} in {err_text}"
                );
            }
            Ok(())
        })?;

        // 4b. Explicit workspace_manifest always overrides the default installed image manifest.
        with_default_manifest_for_tests(&complete_path, || -> Result<()> {
            let mut opts = SimCluster::zero_spark(world).plan_options();
            opts.decode_rows = Some(64);
            opts.fitq_decode = DecodeRequest::AUTO;
            let lay = opts.layout.as_mut().unwrap();
            lay.workspace_manifest = Some(no_int8_path.clone());
            lay.fitq_decode = DecodeRequest::AUTO;
            let report = input.plan(&opts)?;
            assert!(report.executable(), "world={world}: {:?}", report.hints);
            assert_eq!(fitq_bytes(&report), expected_exact, "world={world}");
            assert_eq!(
                report.exl3_decode.as_ref().map(|d| d.decode),
                Some(Decode::EXACT),
                "world={world}: explicit workspace_manifest must override default installed manifest"
            );
            Ok(())
        })?;

        // 5. No manifest anywhere (workspace_manifest=None and default installed manifest absent) ->
        //    offline forecast sizes default SM120 INT8 scratch cleanly, AND leaves report.exl3_decode=None
        //    for auto so launchers never rewrite auto -> explicit int8 without inspecting a manifest.
        //    Explicit exact and int8 still publish their Decision.
        with_default_manifest_for_tests(&absent_path, || -> Result<()> {
            let auto_report = plan_no_workspace_manifest(DecodeRequest::AUTO, BucketsMode::Auto)?;
            assert!(auto_report.executable(), "world={world}: {:?}", auto_report.hints);
            assert_eq!(fitq_bytes(&auto_report), expected_int8, "world={world}");
            assert_eq!(
                auto_report.exl3_decode, None,
                "world={world}: manifest-less auto plan must not publish an unverified exl3_decode override"
            );

            let exact_report = plan_no_workspace_manifest(DecodeRequest::EXACT, BucketsMode::Auto)?;
            assert!(exact_report.executable(), "world={world}: {:?}", exact_report.hints);
            assert_eq!(fitq_bytes(&exact_report), expected_exact, "world={world}");
            assert_eq!(
                exact_report.exl3_decode.as_ref().map(|d| d.decode),
                Some(Decode::EXACT)
            );

            let int8_report = plan_no_workspace_manifest(DecodeRequest::INT8, BucketsMode::Auto)?;
            assert!(int8_report.executable(), "world={world}: {:?}", int8_report.hints);
            assert_eq!(fitq_bytes(&int8_report), expected_int8, "world={world}");
            assert_eq!(
                int8_report.exl3_decode.as_ref().map(|d| d.decode),
                Some(Decode {
                    core: DecodePolicy::Int8,
                    routed: DecodePolicy::Int8,
                })
            );
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn spark_vision_is_an_independent_worker_without_experts() -> Result<()> {
    use cuteafd_core::{
        memory_layout::{Category, DeviceKind},
        memory_policy::MemoryPolicy,
    };
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        encoder::EncoderKind,
        testing::{env::SimCluster, BudgetedPlanInput},
        MediaMode,
    };
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let reserve = 7 << 20;
    let policy = MemoryPolicy {
        spark_cap: Some(12 << 30),
        spark_reserve: Some(reserve),
        ..Default::default()
    };
    for ranks in [1, 2] {
        let mut opts = SimCluster::rtx_pro(ranks, 1).plan_options();
        opts.vision = if ranks == 1 {
            MediaMode::Auto
        } else {
            MediaMode::Spark(Some(0))
        };
        let report = policy.scoped(|| input.plan(&opts))?;
        assert!(report.executable(), "{:?}", report.hints);
        assert_eq!(report.placement.spark_ranks(), 1);
        assert_eq!(report.spark_expert_world(), 0);
        assert!(report.spark_expert_layers().is_empty());
        let options = DeploymentOptions {
            rtx_gpus: ranks,
            speculator: "off".into(),
            ..Default::default()
        };
        let deployment = DeploymentSpec::from_report(&report, &options)?;
        assert_eq!(
            (deployment.spark_ranks, deployment.spark_expert_world),
            (1, 0)
        );
        assert!(deployment.peers.is_empty() && deployment.roles.is_empty());
        let role = &deployment.spark_roles[0];
        assert!(!role.experts && role.layers.is_empty());
        let tower = role.encoder.as_ref().unwrap();
        assert_eq!(tower.kind, EncoderKind::Spark { rank: 0 });
        let weights = Checkpoint::open(dir.path())?.weights(0, ranks)?;
        assert_eq!(tower.weights, weights.vision.unwrap().bytes() as u64);
        assert_eq!(
            report
                .fitq2
                .as_ref()
                .unwrap()
                .resident_accounting
                .as_ref()
                .unwrap()
                .total_resident_bytes,
            weights.arena.bytes() as u64
        );
        let devices = &report.memory_layout.as_ref().unwrap().devices;
        assert_eq!(devices.len(), ranks + 1);
        for gpu in &devices[..ranks] {
            assert!(gpu.items.iter().all(|i| i.group != "vision scratch"));
            assert!(gpu
                .items
                .iter()
                .any(|i| i.group == "CUDA modules" && i.bytes == 82 << 20));
        }
        let spark = &devices[ranks];
        assert_eq!((spark.kind, spark.kv_tokens), (DeviceKind::Spark, 0));
        assert_eq!(spark.worker_budget_bytes, 12 << 30);
        let charges = spark.by_category();
        assert_eq!(charges[&Category::Weights], tower.weights);
        assert_eq!(charges[&Category::Workspace], tower.scratch);
        assert_eq!(charges[&Category::Reserved], reserve);
        assert_eq!(
            spark.used_bytes(),
            tower.admitted_bytes()
                + reserve
                + cuteafd_core::serving_capacity::SM121_CUDA_CONTEXT_BYTES
                + (2 << 20)
        );
        let ledger = report.phase_ledger.as_ref().unwrap();
        assert_eq!(ledger.budgets.last().unwrap().headroom, reserve);
        assert_eq!(
            ledger
                .phases
                .iter()
                .filter(|p| p.budget == "spark0")
                .map(|p| p.owned)
                .max(),
            Some(tower.admitted_bytes())
        );
        let mut fits = |bytes| {
            opts.layout.as_mut().unwrap().spark_allocation_budget_bytes = Some(bytes);
            policy.scoped(|| input.plan(&opts)).map(|r| r.executable())
        };
        assert!(fits(spark.used_bytes())?);
        assert!(!fits(spark.used_bytes() - 1)?);

        // An uncapped inventory includes the display carveout in total bytes.
        // An encoder has no expert arena, so that memory cannot cover a shortfall.
        let uncapped = MemoryPolicy {
            spark_reserve: Some(reserve),
            ..Default::default()
        };
        let mut with_carveout = |available| {
            let layout = opts.layout.as_mut().unwrap();
            layout.spark_allocation_budget_bytes = None;
            layout.spark_rank_bytes = vec![available + (1 << 30)];
            layout.spark_rank_parts = vec![(available, 1 << 30)];
            uncapped.scoped(|| input.plan(&opts))
        };
        let admitted = with_carveout(spark.used_bytes())?;
        assert!(admitted.executable(), "{:?}", admitted.hints);
        let worker = &admitted.memory_layout.as_ref().unwrap().devices[ranks];
        assert_eq!(worker.capacity_bytes, spark.used_bytes());
        assert_eq!(worker.worker_budget_bytes, spark.used_bytes());
        assert!(!with_carveout(spark.used_bytes() - 1)?.executable());
    }
    let mut opts = SimCluster::rtx_pro(1, 2).plan_options();
    let auto = input.plan_spark_count(&opts, 2, None)?;
    assert!(auto.executable());
    assert_eq!(auto.spark_ranks, 1);
    assert!(!input.plan_spark_count(&opts, 2, Some(2))?.executable());
    opts.vision = MediaMode::Off;
    assert!(!input.plan_spark_count(&opts, 1, Some(1))?.executable());
    let local = input.plan_spark_count(&opts, 2, None)?;
    assert!(local.executable());
    assert_eq!(local.spark_ranks, 0);
    assert_eq!(local.encoder.unwrap().kind, EncoderKind::Off);
    opts.vision = MediaMode::Spark(Some(1));
    assert!(!input.plan_spark_count(&opts, 1, Some(1))?.executable());
    opts.vision = MediaMode::Spark(None);
    assert!(!input.plan_spark_count(&opts, 0, Some(0))?.executable());
    opts.layout.as_mut().unwrap().vision_replicas = 2;
    assert!(!input.plan_spark_count(&opts, 1, Some(1))?.executable());
    Ok(())
}

#[test]
fn spark_vision_preserves_default_dflash2_on_tp1_and_tp2() -> Result<()> {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        encoder::EncoderKind,
        testing::{BudgetedPlanInput, SimCluster},
        MediaMode,
    };

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let draft = dir.path().join("drafter");
    write_synthetic_glimmer_drafter(&draft, &synthetic_glimmer_drafter_config(true), true)?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;

    for ranks in [1, 2] {
        // Glimmer defaults to the whole NVFP4 assistant on RTX0 even for a TP2 target.
        let plan = |sparks, vision| {
            let mut opts = SimCluster::rtx_pro(ranks, sparks).plan_options();
            opts.vision = vision;
            opts.decode_rows = Some(64);
            let layout = opts.layout.as_mut().unwrap();
            layout.glimmer_drafter_snapshot = Some(draft.clone());
            layout.tp2_dflash = false;
            input.plan(&opts)
        };
        let text = plan(0, MediaMode::Off)?;
        let remote = plan(1, MediaMode::Auto)?;
        for report in [&text, &remote] {
            assert!(report.executable(), "TP{ranks}: {:?}", report.hints);
        }
        let options = DeploymentOptions {
            rtx_gpus: ranks,
            speculator: "dflash2".into(),
            ..Default::default()
        };
        let deployment = DeploymentSpec::from_report(&remote, &options)?;
        assert_eq!(deployment.speculator, "dflash2");
        assert_eq!((deployment.spark_ranks, deployment.spark_expert_world), (1, 0));
        let tower = deployment.spark_roles[0].encoder.as_ref().unwrap();
        assert_eq!(tower.kind, EncoderKind::Spark { rank: 0 });
        assert!(tower.weights > 0 && tower.scratch > 0);

        let baseline = &text.memory_layout.as_ref().unwrap().devices;
        let devices = &remote.memory_layout.as_ref().unwrap().devices;
        assert_eq!(baseline.len(), ranks);
        assert_eq!(devices.len(), ranks + 1);
        for (rank, gpu) in devices[..ranks].iter().enumerate() {
            let before = baseline[rank].by_category();
            let after = gpu.by_category();
            let draft_bytes = before.get(&Category::Drafter).copied().unwrap_or(0);
            assert_eq!(draft_bytes > 0, rank == 0);
            assert_eq!(after.get(&Category::Drafter), before.get(&Category::Drafter));
            assert_eq!(after[&Category::Weights], before[&Category::Weights]);
            assert!(gpu.items.iter().all(|i| i.group != "vision scratch"));
            assert!(gpu
                .items
                .iter()
                .any(|i| i.group == "CUDA modules" && i.bytes == 82 << 20));
        }
        let spark = &devices[ranks];
        assert_eq!(spark.kind, DeviceKind::Spark);
        let charges = spark.by_category();
        assert_eq!(charges[&Category::Weights], tower.weights);
        assert_eq!(charges[&Category::Workspace], tower.scratch);
        assert!(!charges.contains_key(&Category::Drafter));
    }
    Ok(())
}
