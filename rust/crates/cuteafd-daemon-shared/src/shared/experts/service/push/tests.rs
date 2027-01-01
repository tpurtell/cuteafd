use super::*;
use anyhow::Context;
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot, push_load::builder::Builder, push_load::proto::Event, push_load::proto::Request, push_load::slot, push_load::Listener};
use std::{fs::File, os::unix::fs::FileExt, time::Duration};

#[test]
fn independent_ring_peak_rejects_short_memory_validation_and_overflow() -> Result<()> {
    let ring = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES;
    let peak = 4096 + ring + 128 + 1024;
    assert_eq!(load_peak(4096, 128, 128, 1024)?, peak);
    super::super::check_worker_peaks(0, LoadPath::Push, peak, 0, peak)?;
    assert!(super::super::check_worker_peaks(0, LoadPath::Push, peak, 0, peak - 1).is_err());
    assert!(load_peak(4096, 128, 127, 1024).is_err());
    assert!(load_peak(usize::MAX, 0, 0, 0).is_err());
    assert!(load_peak(0, usize::MAX, usize::MAX, 0).is_err());
    assert!(load_peak(0, 0, 0, usize::MAX).is_err());
    Ok(())
}

/// RFC #573 C6 (review #2651 findings 2 and 8): a worker that fits the weights but not the
/// reply-direction derivation after them is refused on both load paths, before it allocates.
#[test]
fn reply_direction_owners_are_admitted_on_both_load_paths() -> Result<()> {
    use cuteafd_loader_ergo::{families::ergo::{replies::{ErgoPartialPolicy, ReplyInputs}, NativeSparkFormat},
        placement::families::ergo::ReplyRefOwners};
    use cuteafd_core::spark_reply::{SparkReplyFormats, SparkReplyTransform};
    let phases = |transform| ErgoPartialPolicy::resolve(ReplyInputs { transform: Some(transform), sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Ready, spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
        experts: NativeSparkFormat::Exl3, formats: SparkReplyFormats { prefill: None, decode: None } });
    assert_eq!(ReplyRefOwners::worker(phases(SparkReplyTransform::Off)?, 6)?, None);
    let owners = ReplyRefOwners::worker(phases(SparkReplyTransform::Mean)?, 6)?.context("mean owners")?;
    // 63 layers: 252 MiB of directions, the same again in the arena, 47.25 MiB of means.
    let (q, load) = (owners.q(63)? as usize, owners.spark_load(63)? as usize);
    assert_eq!((q, load), (252 << 20, (504 << 20) + 63 * 256 * 768 * 4));
    // The derivation's own buffers do not shrink with the layer count.
    assert_eq!(owners.mean_slice(1)?, owners.mean_slice(2)?);
    assert!(owners.mean_slice(1)? > 256 * 768 * 4);

    let (resident, headroom) = (90 << 30, 1 << 30);
    let plain = || SparkAdmissionBudget { exchange: 0, row_indices: 0, endpoint_staging: 0, rings: 0, headroom,
        serve_owners: 1 << 20, startup_owners: 0, load_peak: resident + headroom + (64 << 20),
        serve_peak: resident + headroom + (1 << 20) };
    let off = plain().with_reply_ref(resident, 0, 0, 0)?;
    assert_eq!((off.load_peak, off.serve_peak), (plain().load_peak, plain().serve_peak), "transform off is unchanged");
    let arena = owners.arena(63)? as usize;
    let on = plain().with_reply_ref(resident, q, load, arena)?;
    assert_eq!(on.load_peak, resident + headroom + load);
    assert_eq!(on.serve_peak, plain().serve_peak + q);
    assert_eq!(on.serve_peak_for(resident, headroom)?, on.serve_peak);
    assert_eq!(on.startup_peak_for(resident, headroom)?, on.load_peak);
    for path in [LoadPath::Mount, LoadPath::Push] {
        super::super::check_worker_peaks(0, path, on.load_peak, on.serve_peak, on.load_peak)?;
        assert!(super::super::check_worker_peaks(0, path, on.load_peak, on.serve_peak, on.load_peak - 1).is_err());
    }

    // Review #3020 I3: the arena stays pinned next to every serving owner until the coordinator
    // has read it, so with large serving owners the bootstrap sets the peak, not the derivation.
    let serving = 1 << 30;
    let wide = SparkAdmissionBudget { serve_owners: serving, serve_peak: resident + headroom + serving, ..plain() }
        .with_reply_ref(resident, q, load, arena)?;
    assert_eq!(wide.serve_peak, resident + headroom + serving + q);
    assert_eq!(wide.load_peak, wide.serve_peak + arena);
    // Push prices its own, larger resident arena with the same owners.
    assert_eq!(wide.startup_peak_for(resident + 4096, headroom)?, wide.load_peak + 4096);
    for path in [LoadPath::Mount, LoadPath::Push] {
        super::super::check_worker_peaks(0, path, wide.load_peak, wide.serve_peak, wide.load_peak)?;
        // Serving alone would fit here.
        assert!(super::super::check_worker_peaks(0, path, wide.load_peak, wide.serve_peak, wide.load_peak - 1).is_err());
    }
    // Review #3020 I4: a load of few layers is charged at least the upload window of `q`.
    for layers in [1, 8, 63] {
        assert!(owners.mean_slice(layers)? >= owners.q(layers)?.min(cuteafd_ffi::SYNC_H2D_CHUNK_BYTES as u64));
    }
    Ok(())
}

fn installed_tp6_admission() -> Result<usize> {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_PUSH_EXL3")
        .context("set CUTEAFD_PUSH_EXL3 to the installed EXL3 snapshot")?);
    let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
    let shape = catalog.routed_experts();
    let layers: Vec<_> = (shape.first_layer..shape.layers).collect();
    let mut largest_pinned = 0;
    for rank in 0..6 {
        let budgets = layers.iter().map(|&layer| Exl3Weights::plan(&catalog,
            crate::shared::experts::layer::ExpertLayer::BackboneExl3Tp { layer, rank, world: 6 }))
            .collect::<Result<Vec<_>>>()?;
        let resident = budgets.iter().map(|budget| budget.resident_bytes).sum();
        let pinned = budgets.iter().map(|budget| budget.pinned_host_bytes).max().unwrap();
        let scratch = budgets.iter().map(|budget| budget.read_scratch_bytes).max().unwrap();
        let plan = RankPlan::new(&catalog, &layers, 6, rank, resident)?;
        let headroom = usize::try_from(cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(plan.layout.bytes() as u64))?;
        let peak = plan.layout.bytes() + DEFAULT_SLOTS * DEFAULT_SLOT_BYTES + plan.validation.bytes() + headroom;
        crate::shared::experts::service::assert_push_peak(plan.layout.bytes(), plan.validation.bytes(),
            scratch, headroom, peak)?;
        eprintln!("EXL3 TP6 rank {rank}: resident={resident}, mount_pinned={pinned}, push_ring={}, validation={}, push_peak={peak}",
            DEFAULT_SLOTS * DEFAULT_SLOT_BYTES, plan.validation.bytes());
        largest_pinned = largest_pinned.max(pinned);
    }
    Ok(largest_pinned)
}

#[test]
#[ignore = "requires an installed EXL3 checkpoint selected by CUTEAFD_PUSH_EXL3"]
fn installed_exl3_tp6_admits_ring_independently_from_mount_staging() -> Result<()> {
    installed_tp6_admission()?;
    Ok(())
}

#[test]
#[ignore = "requires installed GLM K4 headers selected by CUTEAFD_PUSH_EXL3"]
fn installed_glm_k4_tp6_admits_ring_larger_than_mount_staging() -> Result<()> {
    let pinned = installed_tp6_admission()?;
    assert_eq!(pinned, 114_499_584, "select the GLM K4 checkpoint headers");
    assert!(pinned < DEFAULT_SLOTS * DEFAULT_SLOT_BYTES);
    Ok(())
}

pub(in super::super) fn control_pair() -> Result<(TcpStream, TcpStream)> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let client = TcpStream::connect(listener.local_addr()?)?;
    let (worker, _) = listener.accept()?;
    for stream in [&client, &worker] {
        stream.set_read_timeout(Some(Duration::from_secs(30)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    }
    Ok((client, worker))
}

#[test]
fn namespace_access_failure_declines_all_spark_ranks_before_typed_startup_error() -> Result<()> {
    use crate::shared::experts::rtx::push::PushStartupError;
    let root = tempfile::tempdir()?;
    let (first_driver, mut first) = control_pair()?;
    let (second_driver, mut second) = control_pair()?;
    let driver = std::thread::spawn(move || {
        cuteafd_transport::worker_selection::push::coordinate(&mut [first_driver, second_driver], |_| {
            anyhow::bail!("a declined namespace must not open a push group")
        })
    });
    let peer = std::thread::spawn(move || -> Result<()> {
        let planned = Ok((std::path::PathBuf::from("/fixture"), "spark".into()));
        let error = plan_offer_namespace(std::path::Path::new("/fixture"), &mut second, planned,
            |_, host| Ok(((), Offer { rank: 1, host: host.into(), arena_bytes: 1, placement: vec![] })))
            .unwrap_err();
        // The rank names the coordinator's own cause, not only "did not commit".
        assert!(matches!(error.downcast_ref::<PushStartupError>(), Some(PushStartupError::Uncommitted(Some(cause)))
            if cause.starts_with("rank 0: no push offer: cannot discover SparkNest namespace")
                && cause.ends_with("(os error 13)")), "{error:#}");
        Ok(())
    });
    let error = plan_offer_namespace::<()>(root.path(), &mut first,
        Err(std::io::Error::from_raw_os_error(libc::EACCES)),
        |_, _| panic!("namespace discovery must fail before planning"))
        .unwrap_err();
    match error.downcast_ref::<PushStartupError>() {
        Some(PushStartupError::Namespace { source, .. }) => assert_eq!(source.raw_os_error(), Some(libc::EACCES)),
        other => panic!("expected typed namespace error, got {other:?}"),
    }
    peer.join().map_err(|_| anyhow::anyhow!("peer panicked"))??;
    driver.join().map_err(|_| anyhow::anyhow!("driver panicked"))??;
    Ok(())
}

#[test]
fn planning_panic_declines_before_typed_rejection_and_releases_peer() -> Result<()> {
    use cuteafd_transport::worker_selection::{push::coordinate_outcome, WorkerSelectionRejected};
    let (first_driver, mut first) = control_pair()?;
    let (second_driver, mut second) = control_pair()?;
    let driver = std::thread::spawn(move || -> Result<()> {
        let mut streams = [first_driver, second_driver];
        let outcome = coordinate_outcome(&mut streams, |_| panic!("declined plan must not prepare"))?;
        let cuteafd_core::push_outcome::Outcome::Fallback { failures, .. } = outcome else {
            panic!("panicked rank must decline");
        };
        assert!(failures[0].1.contains("fixture planning panic"));
        // Read through the same typed decoder used during coordinator admission.
        let error = push::offer_with(&mut streams[0], Err("unused".into())).unwrap_err();
        let rejected = error.downcast_ref::<WorkerSelectionRejected>().context("typed worker rejection")?;
        assert!(rejected.reason.contains("Spark push planning panicked: fixture planning panic"));
        Ok(())
    });
    let peer = std::thread::spawn(move || -> Result<()> {
        assert!(push::offer_with(&mut second, Ok(Offer { rank: 1, host: "peer".into(), arena_bytes: 1,
            placement: vec![] }))?.credentials().is_none());
        Ok(())
    });
    let error = plan_offer_namespace::<()>(std::path::Path::new("/fixture"), &mut first,
        Ok(("/fixture".into(), "spark".into())), |_, _| panic!("fixture planning panic")).unwrap_err();
    assert!(error.downcast_ref::<StartupPanic>().is_some());
    cuteafd_transport::worker_selection::reject_worker_selection(&mut first, &error)?;
    peer.join().map_err(|_| anyhow::anyhow!("peer panicked"))??;
    driver.join().map_err(|_| anyhow::anyhow!("driver panicked"))??;
    Ok(())
}

#[test]
fn loading_panic_becomes_typed_bootstrap_rejection() -> Result<()> {
    let (mut driver, mut worker) = control_pair()?;
    let error = catch_startup::<()>("weight loading", || panic!("fixture loading panic")).unwrap_err();
    assert!(error.downcast_ref::<StartupPanic>().is_some());
    cuteafd_transport::worker_selection::reject_worker_selection(&mut worker, &error)?;
    let error = push::offer_with(&mut driver, Err("unused".into())).unwrap_err();
    let rejected = error.downcast_ref::<cuteafd_transport::worker_selection::WorkerSelectionRejected>()
        .context("typed coordinator rejection")?;
    assert_eq!(rejected.reason, "Spark weight loading panicked: fixture loading panic");
    Ok(())
}

#[test]
fn required_receive_reports_failure_only_after_the_peer_drain_barrier() -> Result<()> {
    use crate::shared::experts::rtx::push::PushStartupError;
    let (mut driver, mut worker) = control_pair()?;
    let rank = std::thread::spawn(move || -> Result<()> {
        assert!(!push::completed_with(&mut worker, Err("injected delivery failure".into()))?);
        push::drained(&mut worker)?;
        let error = required_receive::<()>(Ok(None)).unwrap_err();
        assert!(matches!(error.downcast_ref::<PushStartupError>(), Some(PushStartupError::Uncommitted(None))));
        Ok(())
    });
    let completed: serde_json::Value = read_control(&driver)?;
    assert_eq!(completed["message"], "completed");
    assert_eq!(completed["success"], false);
    write_control(&mut driver, &serde_json::json!({"message":"commit","success":false}))?;
    let drained: serde_json::Value = read_control(&driver)?;
    assert_eq!(drained["message"], "drained");
    write_control(&mut driver, &serde_json::json!({"message":"mount"}))?;
    rank.join().map_err(|_| anyhow::anyhow!("rank panicked"))??;
    Ok(())
}

#[test]
#[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
fn spark_exl3_ring_to_shared_owner_is_mount_exact_and_drops_before_retry() -> Result<()> {
    let fixture = Fixture::build()?;
    let library = fixture.load()?;
    std::fs::write(fixture.directory().join("events"), b"")?;
    let root = tempfile::tempdir_in(fixture.directory())?;
    let (tensors, _) = qwen4_exl3(2, 4);
    let tensors: Vec<_> = tensors.into_iter().filter(|tensor| !tensor.0.contains(".experts.")
        || tensor.0.contains(".experts.0.")).collect();
    let mut config = qwen4_config(2);
    config["text_config"]["num_experts"] = serde_json::json!(1);
    config["text_config"]["num_experts_per_tok"] = serde_json::json!(1);
    write_snapshot(root.path(), &config, &tensors, None);
    let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
    // Nonzero checkpoint data makes a misdirected pitch/rank visible. Rotations
    // remain finite and each projection carries its calibrated MCG prefix.
    for tensor in catalog.tensors().iter().filter(|t| t.metadata.name.contains(".experts.")) {
        let source = Builder::v41_source(&catalog, &tensor.metadata.name)?;
        let image = if tensor.metadata.name.ends_with(".mcg") { 0xcbac1fedu32.to_le_bytes().to_vec() }
            else if tensor.metadata.name.ends_with(".trellis") {
                (0..source.bytes).map(|i| (i.wrapping_mul(17) >> 3) as u8).collect()
            } else { [0u8, 0x38].into_iter().cycle().take(source.bytes as usize).collect() };
        File::options().write(true).open(source.path)?.write_all_at(&image, source.offset)?;
    }
    for fail in [false, true] {
        let plan = RankPlan::new(&catalog, &[0, 1], 2, 1, usize::MAX)?;
        let budgets = (0..2).map(|layer| Exl3Weights::plan(&catalog,
            crate::shared::experts::layer::ExpertLayer::BackboneExl3Tp { layer, rank: 1, world: 2 }))
            .collect::<Result<Vec<_>>>()?;
        let checked = plan.checked(&catalog, root.path(), 2, 1)?;
        // Independent mount staging reference, not another Pattern walker.
        let mut expected = Vec::new();
        for residency in &plan.residencies {
            let mut image: Vec<Vec<u8>> = residency.buffers.iter().map(|b| vec![0; b.bytes.max(16)]).collect();
            for (index, load) in residency.loads.iter().enumerate() {
                let mut bytes = vec![0; load.bytes];
                let mut scratch = vec![0; residency.scratch_bytes(&catalog)?];
                residency.read_into(&catalog, index, &mut bytes, &mut scratch)?;
                for &(buffer, offset) in &load.destinations {
                    image[buffer][offset..offset + load.bytes].copy_from_slice(&bytes);
                }
            }
            for (buffer, spec) in image.iter_mut().zip(&residency.buffers) {
                for (dst, word) in buffer.chunks_exact_mut(4).zip(&spec.initial_words) {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
            }
            expected.push(image);
        }
        let socket = root.path().join(if fail { "failed.sock" } else { "good.sock" }).to_string_lossy().into_owned();
        let listener = Listener::bind(&socket)?;
        let sources = checked.plan.files.iter().map(|name| std::fs::read(root.path().join(name)))
            .collect::<std::io::Result<Vec<_>>>()?;
        let mut packed = Vec::new();
        let mut packer = slot::Packer::new(vec![0; DEFAULT_SLOT_BYTES]);
        for entry in &checked.plan.entries {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (src, dst) in pattern.runs() {
                let mut bytes = &sources[entry.file as usize][(entry.src_base + src) as usize
                    ..(entry.src_base + src + u64::from(pattern.run)) as usize];
                let mut destination = entry.dst_base + dst;
                while !bytes.is_empty() {
                    let n = packer.push(destination, bytes);
                    if n == 0 { packed.push(packer.finish().0); packer = slot::Packer::new(vec![0; DEFAULT_SLOT_BYTES]); }
                    destination += n as u64;
                    bytes = &bytes[n..];
                }
            }
        }
        if !packer.is_empty() { packed.push(packer.finish().0); }
        let (mut coordinator, mut worker) = control_pair()?;
        let server_socket = socket.clone();
        let server = std::thread::spawn(move || -> Result<()> {
            let conn = crate::shared::memory::push_testing::accept_within(&listener, &server_socket, Duration::from_secs(120))?;
            conn.set_timeout(Some(Duration::from_secs(10)))?;
            let (request, fd) = conn.next_request()?.context("rank did not join")?;
            let Request::Join { slots, slot_bytes, rank, .. } = request else { anyhow::bail!("expected rank Join") };
            assert_eq!(rank, 1);
            let file = File::from(fd.context("rank ring fd absent")?);
            conn.send_event(&Event::Joined)?;
            let joined: serde_json::Value = read_control(&coordinator)?;
            assert_eq!(joined["message"], "joined");
            for (index, bytes) in packed.into_iter().enumerate() {
                let index = index % slots as usize;
                file.write_all_at(&bytes, index as u64 * u64::from(slot_bytes))?;
                conn.send_event(&Event::Filled { slot: index as u32, len: bytes.len() as u32 })?;
                let (release, _) = conn.next_request()?.context("missing slot release")?;
                assert!(matches!(release, Request::Release { slot } if slot == index as u32));
            }
            conn.send_event(&Event::Done)?;
            let completed: serde_json::Value = read_control(&coordinator)?;
            assert_eq!(completed["success"], true);
            write_control(&mut coordinator, &serde_json::json!({"message":"commit", "success":!fail}))?;
            if fail {
                let drained: serde_json::Value = read_control(&coordinator)?;
                assert_eq!(drained["message"], "drained");
                write_control(&mut coordinator, &serde_json::json!({"message":"mount"}))?;
            }
            Ok(())
        });
        let client = PushClient::at(socket, Duration::from_secs(10))?;
        let before = fixture.events()?;
        let weights = receive(&library, plan, &checked, &budgets, 1, &client, &mut worker,
            cuteafd_loader_placement::push_load::Credentials { group: 7, token: 11, rank: 1 })?;
        server.join().map_err(|_| anyhow::anyhow!("fake SparkNest panicked"))??;
        if fail {
            assert!(weights.is_none());
            assert!(fixture.events()?[before.len()..].contains('d'), "retry retained failed arena");
        } else {
            let mut weights = weights.context("successful push fell back")?;
            assert_eq!(weights.len(), 2);
            for (weight, image) in weights.iter().zip(expected) {
                for (spec, expected) in weight.layout.buffers.iter().zip(image) {
                    let mut actual = vec![0; expected.len()];
                    library.copy_d2h_quiescent(&mut actual, weight.buffer(&spec.name)?)?;
                    assert_eq!(actual, expected, "{}", spec.name);
                }
            }
            assert!(!fixture.events()?[before.len()..].contains('d'), "published views lost rank owner");
            drop(weights.pop());
            assert!(!fixture.events()?[before.len()..].contains('d'), "first layer drop freed shared arena");
            drop(weights);
            assert_eq!(fixture.events()?[before.len()..].matches('d').count(), 1);
        }
    }
    Ok(())
}

pub(in super::super) fn read_control<T: serde::de::DeserializeOwned>(stream: &TcpStream) -> Result<T> {
    use std::io::{BufRead, BufReader};
    let mut line = String::new();
    BufReader::with_capacity(1, stream).read_line(&mut line)?;
    Ok(serde_json::from_str(&line)?)
}
pub(in super::super) fn write_control(stream: &mut TcpStream, value: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    serde_json::to_writer(&mut *stream, value)?;
    stream.write_all(b"\n")?;
    Ok(())
}

#[test]
fn candidate_diagnostic_keeps_local_causes_and_stops_at_the_socket() {
    let local = anyhow::anyhow!("push closed before Done").context("receiving").context("after join");
    assert_eq!(candidate_diagnostic(&local), "after join: receiving: push closed before Done");
    let socket = std::io::Error::new(std::io::ErrorKind::InvalidData, "private frame");
    let error = anyhow::Error::new(socket).context("receiving");
    assert_eq!(candidate_diagnostic(&error), "receiving: push I/O InvalidData");
}

#[test]
fn receive_host_arena_commits_handles_empty_selection_and_drains_on_abort() -> Result<()> {
    use crate::shared::memory::push_host_arena::HostArenaBacking;

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let slot_bytes = 4096usize;
    let slots = 4usize;

    // Exercise the drain barrier on both coordinator abort and worker rejection.
    for (name, payload_len, commit) in [
        ("commit", 528usize, true),
        ("empty", 0usize, true),
        ("abort", 528usize, false),
        ("failed", 528usize, false),
        ("refused", 528usize, false),
    ] {
        // Abstract names are independent of the CPU gate's deep NVMe TMPDIR.
        let socket = format!("@cuteafd-host-push-{}-{name}", std::process::id());
        let listener = crate::shared::memory::push_testing::bind(&socket)?;
        let expected_bytes: Vec<u8> = (0..payload_len)
            .map(|i| ((i * 29 + 13) % 251) as u8)
            .collect();
        let expected = if payload_len == 0 {
            ExpectedCoverage::default()
        } else {
            ExpectedCoverage::spans(&[(0, payload_len as u64)])
        };
        let mut packed = Vec::new();
        if payload_len > 0 {
            let mut packer = slot::Packer::new(vec![0u8; slot_bytes]);
            assert_eq!(packer.push(0, &expected_bytes), payload_len);
            packed.push(packer.finish().0);
        }

        let packed_len: usize = packed.iter().map(|slot| slot.len()).sum();
        let (mut coordinator, mut worker) = control_pair()?;
        let server_socket = socket.clone();
        let server = std::thread::spawn(move || -> Result<()> {
            let conn = crate::shared::memory::push_testing::accept_within(
                &listener,
                &server_socket,
                Duration::from_secs(30),
            )?;
            conn.set_timeout(Some(Duration::from_secs(30)))?;
            let (request, fd) = conn.next_request()?.context("rank did not join")?;
            let Request::Join {
                slots: ring_slots,
                slot_bytes: ring_slot_bytes,
                rank,
                ..
            } = request
            else {
                anyhow::bail!("expected rank Join");
            };
            assert_eq!(rank, 0);
            let file = File::from(fd.context("rank ring fd absent")?);
            conn.send_event(&Event::Joined)?;
            let joined: serde_json::Value = read_control(&coordinator)?;
            assert_eq!(joined["message"], "joined");
            for (index, bytes) in packed.into_iter().enumerate() {
                let index = index % ring_slots as usize;
                file.write_all_at(&bytes, index as u64 * u64::from(ring_slot_bytes))?;
                conn.send_event(&Event::Filled {
                    slot: index as u32,
                    len: bytes.len() as u32,
                })?;
                let (release, _) = conn.next_request()?.context("missing slot release")?;
                assert!(matches!(release, Request::Release { slot } if slot == index as u32));
            }
            let failure = "private peer payload";
            let end = match name {
                "failed" => Event::Failed { reason: failure.into(), missing: vec![] },
                "refused" => Event::Refused(failure.into()),
                _ => Event::Done,
            };
            conn.send_event(&end)?;
            let completed: serde_json::Value = read_control(&coordinator)?;
            let success = matches!(end, Event::Done);
            assert_eq!(completed["success"], success);
            if !success {
                assert!(completed.to_string().contains(failure));
            }
            write_control(
                &mut coordinator,
                &serde_json::json!({"message": "commit", "success": commit}),
            )?;
            if !commit {
                let drained: serde_json::Value = read_control(&coordinator)?;
                assert_eq!(drained["message"], "drained");
                write_control(&mut coordinator, &serde_json::json!({"message": "mount"}))?;
            }
            Ok(())
        });

        let client = PushClient::at(socket, Duration::from_secs(5))?;
        let log = tempfile::tempfile()?;
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(log.try_clone()?)
            .finish();
        let delivered = cuteafd_core::test_tracing::with_default(subscriber, || receive_host_arena_with_ring(
            &library,
            HostArenaBacking::from_owned(vec![0u8; 1024]),
            expected,
            0,
            &client,
            &mut worker,
            cuteafd_loader_placement::push_load::Credentials {
                group: 42,
                token: 99,
                rank: 0,
            },
            slots,
            slot_bytes,
        ))?;
        server.join().map_err(|_| anyhow::anyhow!("fake host-push server panicked"))??;
        if matches!(name, "failed" | "refused") {
            let mut bytes = vec![0; log.metadata()?.len() as usize];
            log.read_exact_at(&mut bytes, 0)?;
            let output = String::from_utf8(bytes)?;
            let warning = output.lines().find(|line| line.contains("Spark host-arena push candidate rejected"))
                .context("missing worker rejection")?;
            assert!(warning.contains("group=42") && warning.contains("rank=0"), "{warning}");
            assert!(warning.contains(&format!("after 1 slots ({} B) delivered", packed_len)), "{warning}");
            assert!(warning.contains(&format!("SparkNest push {name}")), "{warning}");
            assert!(!output.contains("private peer payload"));
        }

        if commit {
            let arena = delivered.context("committed host push returned None")?;
            assert_eq!(arena.delivered_bytes(), payload_len as u64);
            assert_eq!(&arena.as_slice()[..payload_len], &expected_bytes[..]);
        } else {
            assert!(delivered.is_none(), "aborted host push must return None");
        }
    }
    Ok(())
}

#[test]
fn spark_remote_engram_host_arena_tolerates_fragmented_collapse_and_fails_closed_on_misconfig()
-> Result<()> {
    let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
    use cuteafd_core::remote_arena::{
        registration_overhead_bytes_for_backing, RemoteArenaOwner, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_ffi::memory_ledger;
    use cuteafd_ffi::thp_arena::{CollapseOutcome, ThpArenaError, ThpSystem};
    use std::collections::BTreeSet;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct PushSparkThpSystem {
        enabled: String,
        meminfo: String,
        memlock: Option<u64>,
        uncollapsible_pmds: BTreeSet<usize>,
        arena_base: AtomicUsize,
        collapsed_pmds: Mutex<BTreeSet<usize>>,
    }

    impl PushSparkThpSystem {
        fn fragmented(uncollapsible_pmds: impl IntoIterator<Item = usize>) -> Self {
            Self {
                enabled: "always [madvise] never\n".into(),
                meminfo: "\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:    200000000 kB\n\
Committed_AS:     1000000 kB\n"
                    .into(),
                memlock: None,
                uncollapsible_pmds: uncollapsible_pmds.into_iter().collect(),
                arena_base: AtomicUsize::new(0),
                collapsed_pmds: Mutex::new(BTreeSet::new()),
            }
        }
    }

    impl ThpSystem for PushSparkThpSystem {
        fn base_page_size(&self) -> std::result::Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> std::result::Result<String, ThpArenaError> {
            Ok(self.enabled.clone())
        }
        fn read_hpage_pmd_size(&self) -> std::result::Result<u64, ThpArenaError> {
            Ok(REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> std::result::Result<String, ThpArenaError> {
            Ok(self.meminfo.clone())
        }
        fn read_zoneinfo(&self) -> std::result::Result<String, ThpArenaError> {
            Ok("Node 0, zone Normal\n  pages free 20000000\n  low 2000\n  high 4000\n".into())
        }
        fn read_overcommit_memory(&self) -> std::result::Result<i32, ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, ThpArenaError> {
            Ok(self.memlock)
        }
        fn read_self_status(&self) -> std::result::Result<Option<String>, ThpArenaError> {
            Ok(Some("VmLck:\t       0 kB\nVmPin:\t       0 kB\n".into()))
        }
        fn read_self_smaps(&self) -> std::result::Result<String, ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(
            &self,
            start: usize,
            bytes: usize,
        ) -> std::result::Result<String, ThpArenaError> {
            self.arena_base.store(start, Ordering::Release);
            let total_pmds = bytes / REMOTE_ARENA_THP_BYTES;
            let kib = (bytes / 1024) as u64;
            let huge_pmds = self
                .collapsed_pmds
                .lock()
                .unwrap()
                .iter()
                .filter(|&&idx| idx < total_pmds)
                .count() as u64;
            let anon_huge_kib = huge_pmds * (REMOTE_ARENA_THP_BYTES as u64 / 1024);
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {kib} kB\n\
AnonHugePages:      {anon_huge_kib} kB\n\
VmFlags: rd wr mr mw me ac hg\n",
                start + bytes
            ))
        }
        unsafe fn collapse_huge_pages(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> std::result::Result<(), ThpArenaError> {
            match unsafe { self.collapse_huge_pages_chunk(ptr, bytes)? } {
                CollapseOutcome::Collapsed | CollapseOutcome::Unsupported => Ok(()),
                CollapseOutcome::NoContiguousMemory => Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: "Cannot allocate memory (os error 12)".into(),
                }),
            }
        }
        unsafe fn collapse_huge_pages_chunk(
            &self,
            ptr: *mut c_void,
            bytes: usize,
        ) -> std::result::Result<CollapseOutcome, ThpArenaError> {
            let base = self.arena_base.load(Ordering::Acquire);
            let offset = (ptr as usize).saturating_sub(base);
            let first_pmd = offset / REMOTE_ARENA_THP_BYTES;
            let pmd_count = bytes / REMOTE_ARENA_THP_BYTES;
            let mut collapsed = self.collapsed_pmds.lock().unwrap();
            for pmd in first_pmd..first_pmd + pmd_count {
                if self.uncollapsible_pmds.contains(&pmd) {
                    return Ok(CollapseOutcome::NoContiguousMemory);
                }
                collapsed.insert(pmd);
            }
            Ok(CollapseOutcome::Collapsed)
        }
    }

    let bytes = 3 * REMOTE_ARENA_THP_BYTES; // 6 MiB

    // 1. THP [never] MUST still fail closed on Spark Remote Engram push allocation.
    let mut disabled = PushSparkThpSystem::fragmented([]);
    disabled.enabled = "always madvise [never]\n".into();
    let err = allocate_remote_engram_host_arena_with_system(bytes, &disabled)
        .err()
        .expect("THP [never] must fail closed on Remote Engram push allocation");
    assert!(
        err.downcast_ref::<ThpArenaError>()
            .is_some_and(|e| matches!(e, ThpArenaError::ThpUnavailable { .. })),
        "expected ThpUnavailable, got {err:#}"
    );

    // 2. Insufficient RLIMIT_MEMLOCK MUST still fail closed.
    let mut low_memlock = PushSparkThpSystem::fragmented([]);
    low_memlock.memlock = Some(REMOTE_ARENA_THP_BYTES as u64);
    let err = allocate_remote_engram_host_arena_with_system(bytes, &low_memlock)
        .err()
        .expect("insufficient RLIMIT_MEMLOCK must fail closed");
    assert!(
        err.downcast_ref::<ThpArenaError>()
            .is_some_and(|e| matches!(e, ThpArenaError::MemlockInsufficient { .. })),
        "expected MemlockInsufficient, got {err:#}"
    );

    // 3. Insufficient MemAvailable MUST still fail closed.
    let mut low_mem = PushSparkThpSystem::fragmented([]);
    low_mem.meminfo = "\
MemTotal:       10000 kB\n\
MemFree:         1000 kB\n\
MemAvailable:    1000 kB\n\
Inactive(file):  1000 kB\n\
CommitLimit:    10000 kB\n\
Committed_AS:    1000 kB\n"
        .into();
    let err = allocate_remote_engram_host_arena_with_system(bytes, &low_mem)
        .err()
        .expect("insufficient MemAvailable must fail closed");
    assert!(
        err.downcast_ref::<ThpArenaError>()
            .is_some_and(|e| matches!(e, ThpArenaError::InsufficientHeadroom { .. })),
        "expected InsufficientHeadroom, got {err:#}"
    );

    // 4. Fragmented Spark host (PMD 1 returns ENOMEM, PMDs 0 and 2 collapse):
    //    allocation succeeds, records exact `remote-arena/engram` ledger charge + smaps,
    //    accepts SparkNest host-arena push delivery cleanly, and retires ledger on drop.
    let fragmented = PushSparkThpSystem::fragmented([1]);
    let backing = allocate_remote_engram_host_arena_with_system(bytes, &fragmented)
        .context("fragmented Spark host must allocate Remote Engram push backing")?;
    assert!(backing.is_thp());
    assert_eq!(backing.len(), bytes);
    let ptr = backing.as_slice().as_ptr() as usize;
    assert_eq!(ptr % REMOTE_ARENA_THP_BYTES, 0);
    assert_eq!(memory_ledger::tag_of(ptr), Some(RemoteArenaOwner::Engram.tag()));

    // Deliver a real host-push pass directly into this partially-THP backing.
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    let slot_bytes = 4096usize;
    let slots = 4usize;
    let payload_len = 792usize;
    let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let mut packer = slot::Packer::new(vec![0u8; slot_bytes]);
    assert_eq!(packer.push(0, &payload), payload_len);
    let packed = packer.finish().0;

    let socket = format!("@cuteafd-host-push-frag-{}", std::process::id());
    let listener = crate::shared::memory::push_testing::bind(&socket)?;
    let (mut coordinator, mut worker) = control_pair()?;
    let server_socket = socket.clone();
    let server = std::thread::spawn(move || -> Result<()> {
        let conn = crate::shared::memory::push_testing::accept_within(
            &listener,
            &server_socket,
            Duration::from_secs(30),
        )?;
        conn.set_timeout(Some(Duration::from_secs(30)))?;
        let (request, fd) = conn.next_request()?.context("rank did not join")?;
        let Request::Join { slot_bytes: ring_slot_bytes, .. } = request else {
            anyhow::bail!("expected rank Join");
        };
        let file = File::from(fd.context("rank ring fd absent")?);
        conn.send_event(&Event::Joined)?;
        let joined: serde_json::Value = read_control(&coordinator)?;
        assert_eq!(joined["message"], "joined");
        let _ = ring_slot_bytes;
        file.write_all_at(&packed, 0)?;
        conn.send_event(&Event::Filled {
            slot: 0,
            len: packed.len() as u32,
        })?;
        let (release, _) = conn.next_request()?.context("missing slot release")?;
        assert!(matches!(release, Request::Release { slot: 0 }));
        conn.send_event(&Event::Done)?;
        let completed: serde_json::Value = read_control(&coordinator)?;
        assert_eq!(completed["success"], true);
        write_control(
            &mut coordinator,
            &serde_json::json!({"message": "commit", "success": true}),
        )?;
        Ok(())
    });

    let client = PushClient::at(socket, Duration::from_secs(5))?;
    let delivered = receive_host_arena_with_ring(
        &library,
        backing,
        ExpectedCoverage::spans(&[(0, payload_len as u64)]),
        0,
        &client,
        &mut worker,
        cuteafd_loader_placement::push_load::Credentials {
            group: 77,
            token: 88,
            rank: 0,
        },
        slots,
        slot_bytes,
    )?
    .context("committed fragmented THP host push returned None")?;
    server.join().map_err(|_| anyhow::anyhow!("fake host-push server panicked"))??;

    assert_eq!(delivered.delivered_bytes(), payload_len as u64);
    assert_eq!(&delivered.as_slice()[..payload_len], &payload[..]);
    let thp = delivered.into_backing().into_thp()?;
    assert!(!thp.is_thp_backed());
    assert!(!thp.smaps_check().nohuge_flag);
    assert_eq!(thp.smaps_check().rss_kib, (bytes / 1024) as u64);
    assert_eq!(
        thp.smaps_check().anon_huge_kib,
        (2 * REMOTE_ARENA_THP_BYTES / 1024) as u64
    );
    assert_eq!(
        thp.admission().registration_estimate_bytes,
        registration_overhead_bytes_for_backing(
            bytes as u64,
            (2 * REMOTE_ARENA_THP_BYTES) as u64,
            4096,
        )?
    );
    assert_eq!(thp.admission().registration_estimate_bytes, 73_728);
    drop(thp);
    assert_eq!(memory_ledger::tag_of(ptr), None);
    Ok(())
}
