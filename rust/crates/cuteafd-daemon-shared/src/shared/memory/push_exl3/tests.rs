use super::*;
use cuteafd_core::SparkSlice;

#[test]
fn changed_worker_placement_is_rejected_before_plan_upload() -> Result<()> {
    let slice = SparkSlice { unit_map: Some("balanced-units".into()), layer: 3, first: 0,
        width: 256, stored_width: 256, tiers: vec![3, 4], projection_counts: vec![[1; 3]; 2] };
    let assignment = cuteafd_loader_placement::placement::SparkAssignment { rank: 1, resident_bytes: 4096,
        slices: vec![slice.clone().into()], io: Default::default() };
    let expected = vec![Placement { slice: slice.into(), fingerprint: "source-layout-seal".into() }];
    let good = Offer { rank: 1, host: "rank-one".into(), arena_bytes: 4100, placement: expected.clone() };
    validate_offer(&good, 1, &assignment, &expected, 4100)?;
    for field in 0..6 {
        let mut bad = good.clone();
        match field {
            0 => bad.rank = 0,
            1 => bad.arena_bytes += 256,
            2 => bad.placement[0].slice.unit_map = Some("different-balanced-units".into()),
            3 => bad.placement[0].slice.first = 128,
            4 => bad.placement[0].fingerprint = "different-destination-pitch".into(),
            _ => bad.placement.reverse(),
        }
        if field == 5 { bad.placement.clear(); }
        assert!(validate_offer(&bad, 1, &assignment, &expected, 4100).is_err());
    }
    Ok(())
}

#[test]
fn rendezvous_rejects_changed_worker_placement_for_the_complete_group() -> Result<()> {
    use cuteafd_transport::worker_selection::push;
    use std::{net::{TcpListener, TcpStream}, thread, time::Duration};
    let slice = SparkSlice { unit_map: Some("balanced-units".into()), layer: 3, first: 0,
        width: 256, stored_width: 256, tiers: vec![3, 4], projection_counts: vec![[1; 3]; 2] };
    let expected = vec![Placement { slice: slice.clone().into(), fingerprint: "layout-seal".into() }];
    let mut clients = Vec::new();
    let mut jobs = Vec::new();
    for rank in 0..2 {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let client = TcpStream::connect(listener.local_addr()?)?;
        let (mut worker, _) = listener.accept()?;
        for stream in [&client, &worker] {
            stream.set_read_timeout(Some(Duration::from_secs(30)))?;
            stream.set_write_timeout(Some(Duration::from_secs(30)))?;
        }
        clients.push(client);
        let mut placement = expected.clone();
        if rank == 1 { placement[0].slice.unit_map = Some("different-source-units".into()); }
        jobs.push(thread::spawn(move || -> Result<()> {
            assert!(push::offer(&mut worker, Some(Offer { rank, host: format!("rank-{rank}"),
                arena_bytes: 4100, placement }))?.credentials().is_none(), "mismatched group joined push");
            Ok(())
        }));
    }
    let mut checked = 0;
    push::coordinate(&mut clients, |offers| {
        for (rank, offer) in offers.iter().enumerate() {
            checked += 1;
            let assignment = cuteafd_loader_placement::placement::SparkAssignment { rank: rank as u32,
                resident_bytes: 4096, slices: vec![slice.clone().into()], io: Default::default() };
            validate_offer(offer, rank, &assignment, &expected, 4100)?;
        }
        anyhow::bail!("fixture must reject before creating or uploading a push group")
    })?;
    assert_eq!(checked, 2, "rendezvous did not validate the changed worker report");
    for job in jobs { job.join().unwrap()?; }
    Ok(())
}

#[test]
#[ignore = "requires an installed EXL3 checkpoint selected by CUTEAFD_PUSH_EXL3"]
fn installed_exl3_complete_rank_plans_fit_admission_and_control_frames() -> Result<()> {
    check_installed_rank_plans(&[2, 4, 6])
}

#[test]
#[ignore = "requires installed Step-5 EXL3 selected by CUTEAFD_PUSH_EXL3"]
fn installed_step5_tp3_checked_rank_plans() -> Result<()> {
    check_installed_rank_plans(&[3])
}

fn check_installed_rank_plans(worlds: &[usize]) -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PUSH_EXL3")
        .expect("set CUTEAFD_PUSH_EXL3 to the installed snapshot"));
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    let shape = catalog.routed_experts();
    let layers: Vec<_> = (shape.first_layer..shape.layers).collect();
    // Header-only validation also works before the trial namespace exposes
    // ADR-064; production activation still requires that attribute.
    let root = cuteafd_loader_placement::push_load::namespace(&snapshot).map(|(root, _)| root)
        .unwrap_or_else(|_| snapshot.clone());
    for &world in worlds {
        if world == 3 {
            assert_eq!(shape.geometry()?, cuteafd_core::ExpertGeometry::STEP5);
        }
        for rank in 0..world {
            let plan = RankPlan::new(&catalog, &layers, world, rank, usize::MAX)?;
            let admitted = plan.residencies.iter().map(|r| r.device_arena_layout().map(|(_, n)| n))
                .collect::<Result<Vec<_>, _>>()?.into_iter().sum::<usize>();
            assert_eq!(plan.layout.bytes(), admitted);
            let offer = Offer { rank, host: "rank-host".into(),
                arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement.clone() };
            let frame = serde_json::to_vec(&serde_json::json!({"message":"offer", "offer":offer}))?;
            assert!(frame.len() + 1 <= 64 * 1024, "complete rank offer exceeds control bound");
            let checked = plan.checked(&catalog, &root, world, rank)?;
            if world == 2 {
                let mut payload = 0u64;
                for (region, &layer) in layers.iter().enumerate() {
                    let range = plan.layout.region(region)?;
                    let bytes = checked.plan.entries.iter().filter(|entry|
                        entry.dst_base >= range.start as u64 && entry.dst_base < range.end as u64)
                        .map(|entry| checked.plan.patterns[entry.pattern as usize].check()
                            .map(|extent| extent.bytes).map_err(anyhow::Error::msg))
                        .collect::<Result<Vec<_>>>()?.into_iter().sum::<u64>();
                    payload += bytes;
                    eprintln!("EXL3 TP{world} rank {rank} layer {layer}: device={}..{}, payload={bytes}, cumulative_payload={payload}",
                        range.start, range.end);
                }
            }
            eprintln!("EXL3 TP{world} rank {rank}: {} layers, {} device bytes, {} validation bytes, {} entries, {} offer bytes",
                layers.len(), admitted, plan.validation.bytes(), checked.plan.entries.len(), frame.len() + 1);
        }
    }
    Ok(())
}

#[test]
fn reported_rank_plans_match_balanced_layout_and_checked_sources() -> Result<()> {
    use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
    let directory = tempfile::tempdir()?;
    let (tensors, _) = qwen4_exl3(1, 4);
    let tensors: Vec<_> = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
        || tensor.0.contains(".experts.0.")).collect();
    let mut config = qwen4_config(1);
    config["text_config"]["num_experts"] = serde_json::json!(1);
    config["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
    write_snapshot(directory.path(), &config, &tensors, None);
    let catalog = cuteafd_loader::read_expert_catalog(directory.path())?;
    for world in [2, 4, 5] {
        let mut assignments = Vec::new();
        let mut offers = Vec::new();
        let mut serial = Builder::new(directory.path(), vec![u64::MAX; world]);
        for rank in 0..world {
            let plan = RankPlan::new(&catalog, &[0], world, rank, usize::MAX)?;
            let mounted = catalog.exl3().unwrap()
                .balanced_residency(V41Exl3Layer::Backbone(0), world, rank)?;
            assert_eq!(serde_json::to_value(&mounted)?, serde_json::to_value(&plan.residencies[0])?);
            assert_eq!(mounted.unit_map.as_ref().map(|m| m.fingerprint()), plan.placement[0].slice.unit_map);
            let checked = plan.checked(&catalog, directory.path(), world, rank)?;
            assert!(!checked.plan.entries.is_empty());
            assert_eq!(checked.arenas[rank], plan.layout.logical_bytes() as u64);
            assignments.push(cuteafd_loader_placement::placement::SparkAssignment { rank: rank as u32,
                resident_bytes: plan.layout.bytes() as u64,
                slices: plan.placement.iter().map(|p| p.slice.clone()).collect(), io: Default::default() });
            offers.push(Offer { rank, host: format!("rank-{rank}"),
                arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement.clone() });
            plan.append(&mut serial, &catalog, rank as u32)?;
        }
        let mut parallel = Builder::new(directory.path(), vec![u64::MAX; world]);
        for (rank, plan) in rank_plans(&catalog, &[0], &assignments, &offers)?.iter().enumerate() {
            assert_eq!(plan.placement, offers[rank].placement);
            plan.append(&mut parallel, &catalog, rank as u32)?;
        }
        assert_eq!(serde_json::to_vec(&serial.finish()?.plan)?, serde_json::to_vec(&parallel.finish()?.plan)?);
        offers[world - 1].placement[0].fingerprint.push('x');
        assert!(rank_plans(&catalog, &[0], &assignments, &offers).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires an installed EXL3 checkpoint selected by CUTEAFD_PUSH_EXL3"]
fn installed_exl3_tp6_prepare_serial_parallel_equivalence_and_timing() -> Result<()> {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PUSH_EXL3")
        .expect("set CUTEAFD_PUSH_EXL3 to the installed snapshot"));
    let opened = std::time::Instant::now();
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    eprintln!("catalog_ms={}", opened.elapsed().as_millis());
    let shape = catalog.routed_experts();
    let layers: Vec<_> = (shape.first_layer..shape.layers).collect();
    let root = cuteafd_loader_placement::push_load::namespace(&snapshot).map(|(root, _)| root)
        .unwrap_or_else(|_| snapshot.clone());
    let mut assignments = Vec::new();
    let mut offers = Vec::new();
    let started = std::time::Instant::now();
    let serial = (0..6).map(|rank| RankPlan::new(&catalog, &layers, 6, rank, usize::MAX))
        .collect::<Result<Vec<_>>>()?;
    let serial_rank_ms = started.elapsed().as_millis();
    for (rank, plan) in serial.iter().enumerate() {
        assignments.push(cuteafd_loader_placement::placement::SparkAssignment { rank: rank as u32,
            resident_bytes: plan.layout.bytes() as u64,
            slices: plan.placement.iter().map(|p| p.slice.clone()).collect(), io: Default::default() });
        offers.push(Offer { rank, host: format!("rank-{rank}"),
            arena_bytes: plan.layout.logical_bytes() as u64, placement: plan.placement.clone() });
    }
    let mut expected = None;
    for (name, plans, rank_ms) in [("serial", serial, serial_rank_ms), ("parallel", {
        let started = std::time::Instant::now();
        let plans = rank_plans(&catalog, &layers, &assignments, &offers)?;
        eprintln!("parallel_rank_ms={}", started.elapsed().as_millis());
        plans
    }, 0)] {
        let started = std::time::Instant::now();
        let mut builder = Builder::new(&root, offers.iter().map(|o| o.arena_bytes).collect());
        for (rank, plan) in plans.iter().enumerate() { plan.append(&mut builder, &catalog, rank as u32)?; }
        let appended = started.elapsed();
        let checked = builder.finish()?;
        let check_ms = (started.elapsed() - appended).as_millis();
        let seal = format!("{:x}", Sha256::digest(serde_json::to_vec(&checked.plan)?));
        eprintln!("{name}: rank_ms={rank_ms}, append_ms={}, check_ms={check_ms}, entries={}, seal={seal}",
            appended.as_millis(), checked.plan.entries.len());
        if let Some(expected) = &expected { assert_eq!(&seal, expected); } else { expected = Some(seal); }
    }
    Ok(())
}

/// Exercise each production group builder with and without a coordinator suffix.
pub fn coordinator_suffix(
    root: &Path, catalog: &OfficialV41Catalog,
    plans: &[(u64, Vec<Placement>, CheckedPlan)],
    build: impl Fn(&[cuteafd_loader_placement::placement::SparkAssignment], &[Offer], Option<&CoordinatorRanks>) -> Result<CheckedPlan>,
) -> Result<()> {
    use cuteafd_loader_placement::push_load::builder::Source;
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    let sparks = plans.len();
    let assignments = plans.iter().enumerate().map(|(rank, (resident, placement, _))|
        cuteafd_loader_placement::placement::SparkAssignment { rank: rank as u32, resident_bytes: *resident,
            slices: placement.iter().map(|p| p.slice.clone()).collect(), io: Default::default() }).collect::<Vec<_>>();
    let mut offers = plans.iter().enumerate().map(|(rank, (_, placement, checked))| Offer {
        rank, host: format!("spark-{rank}"), arena_bytes: checked.arenas[rank], placement: placement.clone(),
    }).collect::<Vec<_>>();
    let plain = build(&assignments, &offers, None)?;
    // Compare the complete Spark group with independently checked rank plans.
    let records = |checked: &CheckedPlan, rank: usize| checked.plan.entries.iter()
        .filter(|e| e.rank as usize == rank).map(|e| serde_json::to_vec(&(
            &checked.plan.files[e.file as usize], &checked.plan.patterns[e.pattern as usize],
            e.src_base, e.dst_base, e.rank))).collect::<std::result::Result<Vec<_>, _>>();
    for (rank, (_, _, checked)) in plans.iter().enumerate() {
        assert_eq!(records(&plain, rank)?, records(checked, rank)?);
    }
    // Reuse a source header so installed-checkpoint proofs remain read-only.
    let source = root.join(&plain.plan.files[0]);
    let source_bytes = plain.file_sizes[0];
    assert!(source_bytes >= 16);
    for gpu in 0..2 {
        offers.push(Offer { rank: sparks + gpu, host: "coordinator".into(), arena_bytes: 16, placement: vec![] });
    }
    let suffix = offers[sparks..].to_vec();
    let snapshot = catalog.snapshot().to_path_buf();
    let calls = Arc::new(AtomicUsize::new(0));
    let appended = calls.clone();
    let coordinator = CoordinatorRanks { ranks: 2, append: Box::new(move |builder, seen_catalog, offers| {
        assert_eq!(seen_catalog.expect("Spark groups pass their catalog").snapshot(), snapshot);
        assert_eq!(serde_json::to_vec(offers)?, serde_json::to_vec(&suffix)?);
        appended.fetch_add(1, Ordering::SeqCst);
        for offer in offers {
            builder.contiguous(&Source { path: source.clone(), offset: 0, bytes: source_bytes }, 0, 16,
                Destination { rank: offer.rank as u32, offset: 0, bytes: 16 })?;
        }
        Ok(())
    }) };
    let joined = build(&assignments, &offers, Some(&coordinator))?;
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let n = plain.plan.entries.len();
    assert_eq!(&joined.plan.entries[..n], plain.plan.entries);
    assert_eq!(&joined.plan.patterns[..plain.plan.patterns.len()], plain.plan.patterns);
    assert_eq!(&joined.plan.files[..plain.plan.files.len()], plain.plan.files);
    assert_eq!(&joined.arenas[..sparks], plain.arenas);
    assert_eq!(joined.plan.entries[n..].iter().map(|e| e.rank).collect::<Vec<_>>(),
        [sparks as u32, sparks as u32 + 1]);
    assert!(build(&assignments, &offers, None).is_err(), "unclaimed suffix rejected");
    assert!(build(&assignments, &offers[..sparks + 1], Some(&coordinator)).is_err(), "missing suffix rejected");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "bad worlds fail before append");
    Ok(())
}

#[test]
fn fitq2_rank_plan_seals_exact_arena_and_rejects_tampering_or_oversize() -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_custom_checkpoint};
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, plan_routed_layer_staging, plan_routed_layer_staging_ep},
        plan::checkpoint::{CheckpointView, CoreView},
    };

    let lin = |record_name: &str, layer: i64, role: &str, shape: [usize; 2], code: &str, sign_in: &str| {
        FixtureLinearSpec {
            record_name: record_name.into(),
            layer,
            role: role.into(),
            shape,
            code: code.into(),
            sign_in: sign_in.into(),
            shard: 0,
        }
    };
    let dir = tempfile::tempdir()?;
    let signs = [
        ("L0.in", 256usize, 0i64, 0usize),
        ("L0.e0.d", 512, 0, 0),
        ("L0.e1.d", 512, 0, 0),
        ("L0.e2.d", 512, 0, 0),
        ("L0.e3.d", 512, 0, 0),
        ("L1.in", 256, 1, 0),
        ("L1.e0.d", 512, 1, 0),
        ("L1.e1.d", 512, 1, 0),
        ("L1.e2.d", 512, 1, 0),
        ("L1.e3.d", 512, 1, 0),
        ("L2.in", 256, 2, 0),
        ("L2.e0.d", 256, 2, 0),
        ("L2.e1.d", 256, 2, 0),
    ];
    let linears = vec![
        // Layer 0: gated fq4+fq6 (4 experts, I=512 -> supports TP2, TP4, and EP2xTP4)
        lin("model.layers.0.mlp.experts.0.gate_proj.weight", 0, "gate", [512, 256], "fq4", "L0.in"),
        lin("model.layers.0.mlp.experts.0.up_proj.weight", 0, "up", [512, 256], "fq4", "L0.in"),
        lin("model.layers.0.mlp.experts.0.down_proj.weight", 0, "down", [256, 512], "fq4", "L0.e0.d"),
        lin("model.layers.0.mlp.experts.1.gate_proj.weight", 0, "gate", [512, 256], "fq6", "L0.in"),
        lin("model.layers.0.mlp.experts.1.up_proj.weight", 0, "up", [512, 256], "fq6", "L0.in"),
        lin("model.layers.0.mlp.experts.1.down_proj.weight", 0, "down", [256, 512], "fq6", "L0.e1.d"),
        lin("model.layers.0.mlp.experts.2.gate_proj.weight", 0, "gate", [512, 256], "fq4", "L0.in"),
        lin("model.layers.0.mlp.experts.2.up_proj.weight", 0, "up", [512, 256], "fq4", "L0.in"),
        lin("model.layers.0.mlp.experts.2.down_proj.weight", 0, "down", [256, 512], "fq4", "L0.e2.d"),
        lin("model.layers.0.mlp.experts.3.gate_proj.weight", 0, "gate", [512, 256], "fq6", "L0.in"),
        lin("model.layers.0.mlp.experts.3.up_proj.weight", 0, "up", [512, 256], "fq6", "L0.in"),
        lin("model.layers.0.mlp.experts.3.down_proj.weight", 0, "down", [256, 512], "fq6", "L0.e3.d"),
        // Layer 1: matching gated fq4+fq6 (for multi-layer & swapped-layer tests)
        lin("model.layers.1.mlp.experts.0.gate_proj.weight", 1, "gate", [512, 256], "fq4", "L1.in"),
        lin("model.layers.1.mlp.experts.0.up_proj.weight", 1, "up", [512, 256], "fq4", "L1.in"),
        lin("model.layers.1.mlp.experts.0.down_proj.weight", 1, "down", [256, 512], "fq4", "L1.e0.d"),
        lin("model.layers.1.mlp.experts.1.gate_proj.weight", 1, "gate", [512, 256], "fq6", "L1.in"),
        lin("model.layers.1.mlp.experts.1.up_proj.weight", 1, "up", [512, 256], "fq6", "L1.in"),
        lin("model.layers.1.mlp.experts.1.down_proj.weight", 1, "down", [256, 512], "fq6", "L1.e1.d"),
        lin("model.layers.1.mlp.experts.2.gate_proj.weight", 1, "gate", [512, 256], "fq4", "L1.in"),
        lin("model.layers.1.mlp.experts.2.up_proj.weight", 1, "up", [512, 256], "fq4", "L1.in"),
        lin("model.layers.1.mlp.experts.2.down_proj.weight", 1, "down", [256, 512], "fq4", "L1.e2.d"),
        lin("model.layers.1.mlp.experts.3.gate_proj.weight", 1, "gate", [512, 256], "fq6", "L1.in"),
        lin("model.layers.1.mlp.experts.3.up_proj.weight", 1, "up", [512, 256], "fq6", "L1.in"),
        lin("model.layers.1.mlp.experts.3.down_proj.weight", 1, "down", [256, 512], "fq6", "L1.e3.d"),
        // Layer 2: ungated fq2p5+fq3p5
        lin("layers.2.experts.0.up_proj.weight", 2, "up", [256, 256], "fq2p5", "L2.in"),
        lin("layers.2.experts.0.down_proj.weight", 2, "down", [256, 256], "fq2p5", "L2.e0.d"),
        lin("layers.2.experts.1.up_proj.weight", 2, "up", [256, 256], "fq3p5", "L2.in"),
        lin("layers.2.experts.1.down_proj.weight", 2, "down", [256, 256], "fq3p5", "L2.e1.d"),
    ];
    generate_custom_checkpoint(dir.path(), 1, 3, Some(Some(128)), &signs, &linears, &[]);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;

    for (layer, prefix, ungated, total_experts, expected_width) in [
        (0usize, "model.layers.0.mlp", false, 4usize, 256u32),
        (2usize, "layers.2", true, 2usize, 128u32),
    ] {
        // BLOCKER 1: Spark plans MUST carry spark=true; spark=false fails closed!
        let p_rtx = plan_routed_layer_staging(&view, prefix, 2, 0, false, true, ExpertTileOrder::InputMajor)?;
        assert!(
            Fitq2RankPlan::new(&[(layer, &p_rtx)], 2, 0, total_experts, usize::MAX).is_err(),
            "Fitq2RankPlan::new must reject spark=false plans fail-closed"
        );

        let p_in = plan_routed_layer_staging(&view, prefix, 2, 0, true, true, ExpertTileOrder::InputMajor)?;
        let p_n64 = plan_routed_layer_staging(&view, prefix, 2, 0, true, true, ExpertTileOrder::N64Major)?;
        let rp_in = Fitq2RankPlan::new(&[(layer, &p_in)], 2, 0, total_experts, usize::MAX)?;
        let rp_n64 = Fitq2RankPlan::new(&[(layer, &p_n64)], 2, 0, total_experts, usize::MAX)?;
        assert_eq!((rp_in.routed_tp, rp_in.ep_groups), (2, 1));

        // Same byte footprint (zero resident growth for N64Major), distinct seal fingerprints!
        assert_eq!(rp_in.resident_bytes, rp_n64.resident_bytes);
        assert_eq!(rp_in.resident_bytes, p_in.arena_bytes);
        assert_ne!(rp_in.placement[0].fingerprint, rp_n64.placement[0].fingerprint);

        let slice = &rp_in.placement[0].slice;
        assert_eq!(slice.layer, layer as u32);
        assert_eq!(slice.width, expected_width);
        if ungated {
            assert!(slice.projection_counts.iter().all(|c| c[0] == 0));
        } else {
            assert_eq!(slice.projection_counts, vec![[2, 2, 2], [2, 2, 2]]);
        }

        let assignment = rp_in.spark_assignment(0, Default::default())?;
        let offer = Offer {
            rank: 0,
            host: "spark-0".into(),
            arena_bytes: rp_in.resident_bytes,
            placement: rp_in.placement.clone(),
        };
        validate_offer(&offer, 0, &assignment, &rp_in.placement, rp_in.resident_bytes)?;
        // Mismatched tile-order placement fails offer validation immediately.
        assert!(validate_offer(&offer, 0, &assignment, &rp_n64.placement, rp_n64.resident_bytes).is_err());
        // Undersized budget fails closed.
        assert!(
            Fitq2RankPlan::new(&[(layer, &p_in)], 2, 0, total_experts, rp_in.arena.bytes() - 1)
                .is_err()
        );
        // Wrong rank fails closed.
        assert!(Fitq2RankPlan::new(&[(layer, &p_in)], 2, 1, total_experts, usize::MAX).is_err());
        // Review #3804 NIT: mismatched expected_total_experts (zero, too small, or uniformly short plan) fails closed!
        for bad_total in [0usize, total_experts - 1, total_experts + 1, total_experts * 2] {
            assert!(
                Fitq2RankPlan::new(&[(layer, &p_in)], 2, 0, bad_total, usize::MAX).is_err(),
                "Fitq2RankPlan::new must reject total_experts={bad_total} when plan covers {total_experts}"
            );
        }
    }

    // IMPORTANT 3: Swapping layer 0 and layer 1 plans while keeping outer layer IDs MUST fail closed!
    let p_l0 = plan_routed_layer_staging(&view, "model.layers.0.mlp", 2, 0, true, true, ExpertTileOrder::InputMajor)?;
    let p_l1 = plan_routed_layer_staging(&view, "model.layers.1.mlp", 2, 0, true, true, ExpertTileOrder::InputMajor)?;
    assert!(Fitq2RankPlan::new(&[(0, &p_l0), (1, &p_l1)], 2, 0, 4, usize::MAX).is_ok());
    // Uniformly short multi-layer plan set (checkpoint expects 8 experts while every layer only covers 4) fails closed!
    assert!(
        Fitq2RankPlan::new(&[(0, &p_l0), (1, &p_l1)], 2, 0, 8, usize::MAX).is_err(),
        "Fitq2RankPlan::new must reject uniformly short multi-layer plan set fail-closed"
    );
    assert!(
        Fitq2RankPlan::new(&[(0, &p_l1), (1, &p_l0)], 2, 0, 4, usize::MAX).is_err(),
        "Fitq2RankPlan::new must reject swapped layer 0 / layer 1 plans fail-closed"
    );

    // IMPORTANT 2: EP2 x TP4 (`world=8, routed_tp=4, ep_groups=2`) admits all 8 ranks,
    // produces distinct seals across EP groups, and rejects non-divisor routed_tp / wrong tp_rank.
    let mut ep_fingerprints = Vec::new();
    for spark_rank in 0..8usize {
        let ep_rank = spark_rank / 4;
        let tp_rank = spark_rank % 4;
        let p_ep = plan_routed_layer_staging_ep(
            &view,
            "model.layers.0.mlp",
            4,
            tp_rank,
            2,
            ep_rank,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let rp = Fitq2RankPlan::new(&[(0, &p_ep)], 8, spark_rank, 4, usize::MAX)?;
        assert_eq!((rp.routed_tp, rp.ep_groups), (4, 2));
        assert_eq!(rp.residencies[0].experts, 2);
        assert_eq!(rp.residencies[0].intermediate, 128);
        assert_eq!(rp.residencies[0].intermediate_start, tp_rank * 128);
        ep_fingerprints.push(rp.placement[0].fingerprint.clone());
        // Review #3804 NIT + #1505: EP x TP cross-check rejects mismatched expected_total_experts!
        // Note: under contiguous EP2, group 0 holds {0, 1} with compiled=2, which is identical to
        // total=3's group 0 (`div_ceil(3, 2) = 2`); group 1 ({2, 3}) rejects total=3 because
        // group_size(3, 2, 1) == 1 != 2.
        let bad_totals: &[usize] = if ep_rank == 0 {
            &[0, 1, 2, 5, 6, 8]
        } else {
            &[0, 1, 2, 3, 5, 6, 8]
        };
        for &bad_total in bad_totals {
            assert!(
                Fitq2RankPlan::new(&[(0, &p_ep)], 8, spark_rank, bad_total, usize::MAX).is_err(),
                "Fitq2RankPlan::new EP2xTP4 ep_rank={ep_rank} must reject expected_total_experts={bad_total}"
            );
        }
        // Non-divisor world (world=6 with routed_tp=4) fails closed!
        assert!(Fitq2RankPlan::new(&[(0, &p_ep)], 6, spark_rank % 6, 4, usize::MAX).is_err());
        // Wrong spark_rank for tp_rank fails closed!
        assert!(Fitq2RankPlan::new(&[(0, &p_ep)], 8, (spark_rank + 1) % 8, 4, usize::MAX).is_err());
        // Swapped EP group (same tp_rank, opposite ep_rank) MUST fail closed!
        let swapped_ep_rank = (spark_rank + 4) % 8;
        assert!(
            Fitq2RankPlan::new(&[(0, &p_ep)], 8, swapped_ep_rank, 4, usize::MAX).is_err(),
            "Fitq2RankPlan::new must reject swapped EP group plan on spark_rank {swapped_ep_rank}"
        );
        // Permuted local-to-global expert mapping (`proj.expert` swapped) MUST fail closed!
        let mut permuted = p_ep.clone();
        for proj in &mut permuted.projections {
            proj.expert = 1 - proj.expert;
        }
        assert!(
            Fitq2RankPlan::new(&[(0, &permuted)], 8, spark_rank, 4, usize::MAX).is_err(),
            "Fitq2RankPlan::new must reject permuted local-to-global expert mapping"
        );
    }
    // Same tp_rank in different EP groups (rank 0 vs rank 4) have distinct seals!
    assert_ne!(ep_fingerprints[0], ep_fingerprints[4]);

    Ok(())
}

/// #1053 (a3): a Spark rank prices the slot ABI's per-layer slots (layers of 3, 2 and 1 codes on one
/// rank), one rotation set and `3 x E` descriptors per layer.
#[test]
fn fitq2_rank_plan_prices_per_layer_slots() -> Result<()> {
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{
                ExpertTileOrder, Fitq2RoutedAbi, RoutedLayerStaging, plan_routed_staging,
                resident_accounting,
            },
            fitq2_writer_fixture::materialize_fitq2_writer_3code,
        },
        plan::checkpoint::{CheckpointView, CoreView},
    };
    let dir = tempfile::tempdir()?;
    materialize_fitq2_writer_3code(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    for world in [1, 2] {
        let slots = plan_routed_staging(&view, world, 0, true, false, ExpertTileOrder::InputMajor)?;
        fn layers(plans: &std::collections::BTreeMap<String, RoutedLayerStaging>) -> Vec<(usize, &RoutedLayerStaging)> {
            (0..3).map(|layer| (layer, &plans[&format!("model.layers.{layer}.mlp")])).collect()
        }
        let rank = Fitq2RankPlan::new(&layers(&slots), world, 0, 4, usize::MAX)?;
        assert_eq!(rank.residencies.iter().map(|r| r.tiers.len()).collect::<Vec<_>>(), [3, 2, 1]);
        assert!(rank.residencies.iter().all(|r| r.fitq2_abi == Fitq2RoutedAbi::Slots));
        let s = resident_accounting(&[], &[], &slots.values().collect::<Vec<_>>())?;
        assert_eq!(rank.arena.payload_bytes() as u64, s.total_resident_bytes - s.routed_arena_alignment_bytes);
        assert_eq!(rank.resident_bytes, rank.arena.bytes() as u64);
        assert_eq!(s.routed_replicated_rotation_bytes, 0);
    }
    Ok(())
}

/// #1505 DESIGN §6 (f): uneven EP5 rank plan on 7 experts (sizes 2, 2, 1, 1, 1; compiled = 2)
/// proves exact zero-other accounting, Method C short-group descriptors (no repeated entry,
/// trailing -1 in global_to_combined), bijective global-expert coverage across all 5 ranks,
/// distinct seals, and fail-closed rejection on swapped groups / tampered global_to_combined / bad totals.
#[test]
fn fitq2_rank_plan_uneven_ep5_and_short_group_accounting_and_refusals() -> Result<()> {
    use cuteafd_core::tp_units;
    use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_custom_checkpoint};
    use cuteafd_loader_placement::{
        formats::fitq2::{
            fitq2_plan_global_experts, plan_routed_layer_staging_ep, ExpertTileOrder,
            Fitq2RoutedAbi,
        },
        plan::checkpoint::{CheckpointView, CoreView},
    };
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir()?;
    let total_experts = 7usize;
    let mut signs: Vec<(String, usize, i64, usize)> = vec![("L0.in".into(), 256, 0, 0)];
    let mut linears = Vec::new();
    for e in 0..total_experts {
        let code = if e % 2 == 0 { "fq2p5" } else { "fq3p5" };
        let down_sign = format!("L0.e{e}.d");
        signs.push((down_sign.clone(), 256, 0, 0));
        linears.push(FixtureLinearSpec {
            record_name: format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
            layer: 0,
            role: "gate".into(),
            shape: [256, 256],
            code: code.into(),
            sign_in: "L0.in".into(),
            shard: 0,
        });
        linears.push(FixtureLinearSpec {
            record_name: format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
            layer: 0,
            role: "up".into(),
            shape: [256, 256],
            code: code.into(),
            sign_in: "L0.in".into(),
            shard: 0,
        });
        linears.push(FixtureLinearSpec {
            record_name: format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
            layer: 0,
            role: "down".into(),
            shape: [256, 256],
            code: code.into(),
            sign_in: down_sign,
            shard: 0,
        });
    }
    let sign_refs: Vec<(&str, usize, i64, usize)> =
        signs.iter().map(|(n, l, ly, s)| (n.as_str(), *l, *ly, *s)).collect();
    generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &sign_refs, &linears, &[]);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;

    let compiled = tp_units::fitq_ep_compiled_experts(total_experts, 5)?;
    assert_eq!(compiled, 2);
    let mut all_globals = BTreeSet::new();
    let mut seals = BTreeSet::new();
    let mut plans = Vec::new();
    for rank in 0..5usize {
        let real = tp_units::fitq_ep_group_size(total_experts, 5, rank)?;
        assert_eq!(real, if rank < 2 { 2 } else { 1 });
        let staged = plan_routed_layer_staging_ep(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            5,
            rank,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(staged.experts, real);
        assert_eq!(staged.descriptor_map.len(), 3 * real);
        assert_eq!(staged.global_to_combined.len(), compiled);
        if real < compiled {
            assert_eq!(staged.global_to_combined, vec![0, -1]);
        } else {
            assert_eq!(staged.global_to_combined, vec![0, 1]);
        }
        let rp = Fitq2RankPlan::new(&[(0, &staged)], 5, rank, total_experts, usize::MAX)?;
        assert_eq!((rp.routed_tp, rp.ep_groups), (1, 5));
        assert_eq!(rp.residencies[0].experts, real);
        assert_eq!(rp.residencies[0].fitq2_abi, Fitq2RoutedAbi::Slots);
        let globals = fitq2_plan_global_experts(&staged)?;
        for g in globals {
            assert!(all_globals.insert(g), "duplicate global expert {g} on EP5 rank {rank}");
        }
        assert!(seals.insert(rp.placement[0].fingerprint.clone()), "duplicate seal on rank {rank}");
        plans.push(staged);
    }
    assert_eq!(all_globals, (0..total_experts).collect::<BTreeSet<_>>());
    // Fail-closed: swapped full vs short EP group, wrong expected total, tampered short trailing -1.
    assert!(Fitq2RankPlan::new(&[(0, &plans[0])], 5, 2, total_experts, usize::MAX).is_err());
    assert!(Fitq2RankPlan::new(&[(0, &plans[2])], 5, 0, total_experts, usize::MAX).is_err());
    assert!(Fitq2RankPlan::new(&[(0, &plans[1])], 5, 1, 6, usize::MAX).is_err());
    assert!(Fitq2RankPlan::new(&[(0, &plans[2])], 5, 2, 8, usize::MAX).is_err());
    let mut bad_short = plans[2].clone();
    bad_short.global_to_combined = vec![0, 0];
    assert!(Fitq2RankPlan::new(&[(0, &bad_short)], 5, 2, total_experts, usize::MAX).is_err());
    Ok(())
}
