//! Run the capped worker against the checked coordinator plan over the real
//! control socket, rank protocol and registered ring, using the CPU device.
use super::{
    super::{
        push::tests::{control_pair, read_control, write_control},
        push_fitq2,
    },
    Experts, LoadedRank, NativeExpertServiceConfig, Push, VerifiedRank, WorkerSelection,
};
use crate::shared::{
    experts::rtx::push::PushStartupError,
    fitq2_staging::{stage_spark_pool, HostArenaSink},
    memory::push_testing,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    memory_ledger, native_library_lifetime_fixture::Fixture, push_ring::DEFAULT_SLOT_BYTES,
    NativeLibrary,
};
use cuteafd_loader_placement::push_load::{
    builder::{test_helpers::land, CheckedPlan},
    proto::{Event, Request},
    slot, PushClient,
};
use cuteafd_transport::worker_selection::{
    receive_worker_start, CoordinatorGone, PreweightMemorySample, WorkerStart,
};
use serde_json::{json, Value};
use std::{
    fs::File,
    net::{Shutdown, TcpStream},
    os::unix::fs::FileExt,
    time::Duration,
};

const OWNER: &str = "experts/spark1/fitq2-pool";
const TIMEOUT: Duration = Duration::from_secs(30);

fn rows() -> Vec<memory_ledger::AllocationRecord> {
    memory_ledger::allocations()
        .into_iter()
        .filter(|row| row.key.owner == Some(OWNER))
        .collect()
}

fn start(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
) -> Result<(TcpStream, TcpStream, VerifiedRank)> {
    let (mut driver, worker) = control_pair()?;
    write_control(
        &mut driver,
        &json!({
            "message": "worker_selection_start", "selection": selection,
            "digest": selection.digest()?, "rank": config.rank, "admission_timeout_ms": 30000,
        }),
    )?;
    let start = receive_worker_start(
        &worker,
        config.rank,
        config.world,
        Some(12),
        TIMEOUT,
        None::<fn() -> Result<PreweightMemorySample>>,
        |selection| experts.verify_pool_selection(config, selection, 12),
    )?;
    let WorkerStart::Pool(rank) = start else {
        anyhow::bail!("compact rank reached the complete loader")
    };
    Ok((driver, worker, rank))
}

/// Check every bound view, including empty tier guards, against the Nano
/// checkpoint and the admission mask for its absolute layer.
fn check_views(
    loaded: &LoadedRank<'_>,
    selection: &WorkerSelection,
    fixture: &Fixture,
    library: &NativeLibrary,
    oracle: &HostArenaSink,
) -> Result<()> {
    let super::Weights::Exl3(weights) = &loaded.weights else {
        anyhow::bail!("expected bound FITQ slot weights")
    };
    let layout = oracle.layout();
    let live = rows();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].key.scope, "experts/weights");
    assert_eq!(live[0].key.tag, push_fitq2::tag().tag());
    assert_eq!(live[0].bytes, layout.bytes());
    assert_eq!(fixture.device_bytes(library, 0)?, layout.bytes());
    let layers = selection.layers();
    let cold = selection.pool_card_only()?;
    assert_eq!(weights.len(), layers.len());
    assert_eq!(
        weights.iter().map(|w| w.resident_bytes()).sum::<usize>(),
        layout.bytes()
    );
    assert_eq!(
        weights
            .iter()
            .map(|w| w.layout.buffers.len())
            .sum::<usize>(),
        layout.views().len()
    );
    let e = cuteafd_core::ExpertGeometry::NEMOCHONK_NANO.experts as usize;
    for (weight, id) in weights.iter().zip(layers) {
        let plan = &loaded.verified.resident.layers()[&id];
        let data = &weight.layout;
        assert!(matches!(data.layer, super::V41Exl3Layer::Backbone(n) if n == id));
        assert_eq!(data.experts, e);
        assert_eq!((data.rank, data.world), (1, 2));
        let partial = cold.iter().any(|&(layer, _)| layer == id);
        assert_eq!(data.partial_residency, partial);
        assert_eq!(data.resident_bitset, partial.then(|| plan.resident()));
        assert_eq!(weight.fitq2_is_spark(), Some(true));
        assert_eq!(weight.fitq2_tile_order(), Some(plan.mount().tile_order()));
        assert_eq!(
            weight.fitq2_global_intermediate(),
            Some(plan.mount().global_intermediate())
        );
        for spec in &data.buffers {
            let key = format!("layers.{id}.{}", spec.name);
            let view = layout.view(&key).context("unplanned weight view")?;
            let buffer = weight.buffer(&spec.name)?;
            assert_eq!(
                buffer.ptr as usize,
                live[0].address + view.offset(),
                "{key}"
            );
            assert_eq!(buffer.bytes, view.bytes());
            let mut actual = vec![0; buffer.bytes];
            library.copy_d2h_quiescent(&mut actual, buffer)?;
            ensure!(
                actual == oracle.view_bytes(&key)?,
                "{key} differs from mount"
            );
            for (word, bytes) in spec.initial_words.iter().zip(actual.chunks_exact(4)) {
                assert_eq!(bytes, word.to_le_bytes(), "{key}");
            }
        }
        let words = |name: &str| {
            data.buffers
                .iter()
                .find(|b| b.name == name)
                .unwrap()
                .initial_words
                .as_slice()
        };
        let descriptor = words("descriptor_map");
        assert_eq!(descriptor.len(), 3 * e);
        assert_eq!(descriptor, plan.descriptor_map());
        assert!(words("global_to_combined").iter().copied().eq(0..e as i32));
        // The fixture alternates fq2p5 and fq3p5. Reconstruct each physical
        // index from logical membership, restarting both tier counts per layer.
        let mut counts = [[0usize; 3]; 2];
        for expert in 0..e {
            assert_eq!(descriptor[expert], -1);
            let tier = expert % 2;
            let expected = if cold.contains(&(id, expert)) {
                -1
            } else {
                let local = counts[tier][1];
                counts[tier][1] += 1;
                counts[tier][2] += 1;
                ((tier << 9) | local) as i32
            };
            for row in [e, 2 * e] {
                assert_eq!(
                    descriptor[row + expert],
                    expected,
                    "layer {id} expert {expert}"
                );
            }
        }
        assert_eq!(data.projection_counts, counts);
        if counts.contains(&[0, 0, 0]) {
            // A pool's empty tiers must never be accepted by the ordinary EP path.
            let err = crate::shared::experts::exl3::execution::validate_slot_layer(
                data,
                false,
                descriptor,
                true,
                data.resident_bitset.as_deref(),
            )
            .unwrap_err();
            assert!(err.to_string().contains("counts"), "{err:#}");
        }
    }
    Ok(())
}

/// Load the compact rank with a single borrowed slice. A malformed native
/// tail must release the attempted mapping before falling back to device RAM.
pub(super) fn carveout(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
    fixture: &Fixture,
    library: &NativeLibrary,
) -> Result<()> {
    use cuteafd_ffi::{attic, memory_ledger::Space};
    use std::os::unix::net::UnixStream;

    let slice = usize::try_from(attic::SLICE_BYTES)?;
    let before = library.cuda_physical_memory_info()?;
    assert_eq!(fixture.carveout_stats(library)?, (0, 0, 0, 0, 0));
    // Run fallback first so the recorded map and release cannot be stale.
    for bad_tail in [true, false] {
        let (driver, mut worker, rank) = start(experts, config, selection)?;
        let resident = rank.resident_bytes();
        let range = usize::try_from(super::WeightArenaLayout::spark_backing_bytes(
            resident.try_into()?,
        )?)?;
        assert!(range > resident && resident > slice);
        fixture.configure_carveout(library, 0, 0, bad_tail)?;
        // The fixture only retains the connection. No attic RPC runs here.
        let (socket, _peer) = UnixStream::pair()?;
        let client =
            attic::Client::from_socket(socket.into(), "attic_0123456789abcdef01234567".into())?;
        let backing = File::open("/dev/null")?;
        attic::install(attic::lease_for_test(
            client,
            "0.1.7",
            vec![(backing.into(), attic::SLICE_BYTES)],
        ));
        let loaded = rank.load(library, &mut worker, &PushClient::default())?;
        assert_eq!(attic::pending_bytes(), 0);
        let (mapped, lent, tail, freed, live) = fixture.carveout_stats(library)?;
        assert_eq!((mapped, lent, tail), (range, slice, range - slice));
        let ledger = rows();
        let device = ledger
            .iter()
            .find(|r| r.key.space == Space::Device)
            .context("missing Spark device backing")?;
        assert_eq!(device.key.tag, push_fitq2::tag().tag());
        if bad_tail {
            assert_eq!((freed, live), (range, 0));
            assert_eq!(ledger.len(), 1);
            assert_eq!(device.bytes, resident);
            assert_eq!(fixture.device_bytes(library, 0)?, resident);
        } else {
            assert_eq!(live, 1);
            assert_eq!(ledger.len(), 2);
            let borrowed = ledger
                .iter()
                .find(|r| r.key.space == Space::Carveout)
                .context("missing borrowed slice")?;
            assert_eq!(borrowed.bytes, slice);
            assert_eq!(device.address, borrowed.address + slice);
            assert_eq!(device.bytes, tail);
        }
        // The physical sample includes the tail of a split mapping as well
        // as ordinary allocations. The borrowed slice is outside this pool.
        let (free, _) = library.cuda_physical_memory_info()?;
        assert_eq!(free + device.bytes, before.0);
        reject(loaded, &driver, &mut worker)?;
        assert_eq!(library.cuda_physical_memory_info()?, before);
        assert_eq!(fixture.device_bytes(library, 0)?, 0);
        assert_eq!(
            fixture.carveout_stats(library)?,
            (range, slice, range - slice, range, 0)
        );
    }
    Ok(())
}

/// A stale rank owner must prevent binding a second otherwise valid mount.
pub(super) fn duplicate_backing(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
    fixture: &Fixture,
    library: &NativeLibrary,
) -> Result<()> {
    let client = PushClient::default();
    let (driver, mut worker, rank) = start(experts, config, selection)?;
    let first = rank.load(library, &mut worker, &client)?;
    let retained = rows();
    assert_eq!(retained.len(), 1);

    let (_other_driver, mut other_worker, rank) = start(experts, config, selection)?;
    let err = rank
        .load(library, &mut other_worker, &client)
        .err()
        .context("bound two backings for the same Spark pool rank")?;
    assert!(
        err.to_string().contains("Spark pool retained allocation"),
        "{err:#}"
    );
    assert_eq!(rows(), retained);
    assert_eq!(
        fixture.device_bytes(library, 0)?,
        first.verified.resident_bytes()
    );
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    reject(first, &driver, &mut worker)?;
    assert_eq!(fixture.device_bytes(library, 0)?, 0);
    Ok(())
}

/// The package passed Start. Changing just the last installed capacity
/// afterwards must be caught by the resident check inside the actual load.
pub(super) fn incompatible_program(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
    fixture: &Fixture,
    library: &NativeLibrary,
    directory: &std::path::Path,
) -> Result<()> {
    let (driver, mut worker, rank) = start(experts, config, selection)?;
    let path = directory.join("v41_exl3.json");
    let original = std::fs::read(&path)?;
    let mut manifest: Value = serde_json::from_slice(&original)?;
    let width = cuteafd_core::ExpertGeometry::NEMOCHONK_NANO.intermediate;
    assert_eq!(manifest["intermediate"], width / 2);
    manifest["intermediate"] = json!(width); // TP1 export for a TP2 rank
    std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
    let result = rank.load(library, &mut worker, &PushClient::default());
    std::fs::write(&path, original)?;
    let error = result
        .err()
        .context("loaded TP2 weights against a TP1 program")?;
    let error = LoadedRank::reject(Err(error), &mut worker);
    let reply: Value = read_control(&driver)?;
    assert_eq!(reply["message"], "protocol_v2_bootstrap_error");
    assert_eq!(reply["error"], format!("{error:#}"));
    assert!(
        error
            .to_string()
            .contains("EXL3 export/residency geometry mismatch"),
        "{error:#}"
    );
    assert!(rows().is_empty());
    assert_eq!(fixture.device_bytes(library, 0)?, 0);
    Ok(())
}

pub(super) fn mount(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
    expected: &super::SparkPoolLayout,
    fixture: &Fixture,
    library: &NativeLibrary,
    modules: Option<&[NativeLibrary]>,
) -> Result<()> {
    let (driver, mut worker, rank) = start(experts, config, selection)?;
    let mut loaded = rank.load(library, &mut worker, &PushClient::default())?;
    assert_eq!(&loaded.verified.resident, expected);
    assert!(library.sync_h2d_staging_buffer()?.is_none());
    let mut oracle = HostArenaSink::new(expected.arena().clone());
    stage_spark_pool(expected, &mut oracle)?;
    oracle.verify_complete()?;
    check_views(&loaded, selection, fixture, library, &oracle)?;
    if let Some(modules) = modules {
        super::dispatch::check(&mut loaded, fixture, &worker, modules)?;
    }
    reject(loaded, &driver, &mut worker)?;
    assert_eq!(fixture.device_bytes(library, 0)?, 0);
    Ok(())
}

fn reject(loaded: LoadedRank<'_>, driver: &TcpStream, worker: &mut TcpStream) -> Result<()> {
    let error = LoadedRank::reject(Ok(loaded), worker);
    let reply: Value = read_control(driver)?;
    assert_eq!(reply["message"], "protocol_v2_bootstrap_error");
    assert_eq!(reply["error"], "capped Spark pool admission is disabled");
    assert_eq!(reply["error"], error.to_string());
    assert!(rows().is_empty());
    Ok(())
}

pub(super) fn cancel_and_decline(
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    mount: &WorkerSelection,
    push: &WorkerSelection,
    library: &NativeLibrary,
) -> Result<()> {
    for selection in [mount, push] {
        let (driver, mut worker, rank) = start(experts, config, selection)?;
        driver.shutdown(Shutdown::Write)?;
        assert_eq!(worker.peek(&mut [0])?, 0);
        let loaded = rank.load(library, &mut worker, &PushClient::default());
        let error = LoadedRank::reject(loaded, &mut worker);
        assert!(error.is::<CoordinatorGone>(), "{error:#}");
        assert!(rows().is_empty());
        super::load_watch::check()?;
    }

    // Missing namespace while planning. The first reply must be a declined
    // offer, so sibling workers do not wait for a nonexistent group.
    let (driver, mut worker, rank) = start(experts, config, push)?;
    let coordinator = std::thread::spawn(move || {
        cuteafd_transport::worker_selection::push::coordinate(&mut [driver], |_| {
            panic!("opened a group without a SparkNest root")
        })
    });
    let result = rank.load(library, &mut worker, &PushClient::default());
    coordinator.join().expect("coordinator panicked")?;
    let error = result.err().context("published unplanned push")?;
    assert!(
        matches!(
            error.downcast_ref::<PushStartupError>(),
            Some(PushStartupError::Uncommitted(Some(_)))
        ),
        "{error:#}"
    );
    assert!(rows().is_empty());
    Ok(())
}

pub(super) fn decline(plan: Push<'_>, library: &NativeLibrary, cause: &str) -> Result<()> {
    let (driver, mut worker) = control_pair()?;
    let coordinator = std::thread::spawn(move || {
        cuteafd_transport::worker_selection::push::coordinate(&mut [driver], |_| {
            panic!("a declined worker must not open a group")
        })
    });
    let _owner = memory_ledger::owner(OWNER);
    let result = plan.load_with(library, &mut worker, &PushClient::default());
    coordinator.join().expect("coordinator panicked")?;
    let err = result.err().context("accepted invalid push")?;
    ensure!(err.to_string().contains(cause), "{err:#}");
    assert!(rows().is_empty());
    Ok(())
}

// Pack only checked runs. The sparse fixture's full checkpoint is much larger
// than the resident image, and holes must never acquire delivery credit.
fn slots(plan: &Push<'_>, checked: &CheckedPlan) -> Vec<Vec<u8>> {
    let rank = plan.verified.rank;
    let image = land(checked, &plan.root).swap_remove(rank);
    let new_slot = || slot::Packer::new(vec![0; DEFAULT_SLOT_BYTES]);
    let mut packer = new_slot();
    let mut packed = Vec::new();
    for entry in checked
        .plan
        .entries
        .iter()
        .filter(|e| e.rank as usize == rank)
    {
        let pattern = &checked.plan.patterns[entry.pattern as usize];
        for (_, dst) in pattern.runs() {
            let mut cursor = (entry.dst_base + dst) as usize;
            let end = cursor + pattern.run as usize;
            while cursor < end {
                let n = packer.push(cursor as u64, &image[cursor..end]);
                if n == 0 {
                    assert!(!packer.is_empty());
                    packed.push(packer.finish().0);
                    packer = new_slot();
                }
                cursor += n;
            }
        }
    }
    if !packer.is_empty() {
        packed.push(packer.finish().0);
    }
    packed
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Commit,
    Abort,
    Incomplete,
    Disconnect,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn transactions(
    plan: Push<'_>,
    checked: &CheckedPlan,
    fixture: &Fixture,
    library: &NativeLibrary,
    experts: &Experts,
    config: &NativeExpertServiceConfig,
    selection: &WorkerSelection,
    modules: &[NativeLibrary],
) -> Result<()> {
    let packed = slots(&plan, checked);
    let verified = plan.verified;
    let layout = verified.resident.arena();
    let mut oracle = HostArenaSink::new(layout.clone());
    stage_spark_pool(&verified.resident, &mut oracle)?;
    oracle.verify_complete()?;
    let expected = serde_json::to_value(&plan.offer)?;
    drop(plan);
    for outcome in [
        Outcome::Commit,
        Outcome::Abort,
        Outcome::Incomplete,
        Outcome::Disconnect,
    ] {
        if outcome == Outcome::Incomplete && packed.is_empty() {
            continue;
        }
        let rank = verified.rank;
        let socket = format!("@cuteafd-pool-{}-{outcome:?}", std::process::id());
        let listener = push_testing::bind(&socket)?;
        let client = PushClient::at(socket.clone(), TIMEOUT)?;
        let (mut driver, mut worker, received) = start(experts, config, selection)?;
        let commit = outcome == Outcome::Commit;
        let count = packed.len() - usize::from(outcome == Outcome::Incomplete);
        let result = std::thread::scope(|scope| -> Result<_> {
            let server = scope.spawn(|| -> Result<()> {
                let offer: Value = read_control(&driver)?;
                assert_eq!(offer["message"], "offer");
                assert_eq!(offer["offer"], expected);
                write_control(
                    &mut driver,
                    &json!({"message":"begin","credentials":{"group":7,"token":11,"rank":rank}}),
                )?;
                let conn = push_testing::accept_within(&listener, &socket, TIMEOUT)?;
                conn.set_timeout(Some(TIMEOUT))?;
                let (request, fd) = conn.next_request()?.context("missing rank join")?;
                let Request::Join {
                    rank: member,
                    slot_bytes,
                    ..
                } = request
                else {
                    anyhow::bail!("expected Join")
                };
                assert_eq!(member as usize, rank);
                assert_eq!(slot_bytes as usize, DEFAULT_SLOT_BYTES);
                let file = File::from(fd.context("missing registered ring")?);
                conn.send_event(&Event::Joined)?;
                let joined: Value = read_control(&driver)?;
                assert_eq!(joined["message"], "joined");
                assert_eq!(joined["success"], true);
                assert!(rows()
                    .iter()
                    .any(|r| r.key.tag.owner == "experts/spark-push-ring"));
                for bytes in &packed[..count] {
                    file.write_all_at(bytes, 0)?;
                    conn.send_event(&Event::Filled {
                        slot: 0,
                        len: slot_bytes,
                    })?;
                    let (release, _) = conn.next_request()?.context("missing slot release")?;
                    assert!(matches!(release, Request::Release { slot: 0 }));
                }
                conn.send_event(&Event::Done)?;
                let completed: Value = read_control(&driver)?;
                assert_eq!(completed["message"], "completed");
                assert_eq!(
                    completed["success"],
                    outcome != Outcome::Incomplete,
                    "{completed}"
                );
                if outcome == Outcome::Incomplete {
                    assert!(completed
                        .to_string()
                        .contains("before all planned bytes completed"));
                } else {
                    // Initialization finished but publication is still forbidden.
                    assert_eq!(rows().len(), 1);
                    assert_eq!(fixture.device_bytes(library, 0)?, layout.bytes());
                }
                if outcome == Outcome::Disconnect {
                    driver.shutdown(Shutdown::Write)?;
                    return Ok(());
                }
                write_control(&mut driver, &json!({"message":"commit","success":commit}))?;
                if !commit {
                    let drained: Value = read_control(&driver)?;
                    assert_eq!(drained["message"], "drained");
                    assert_eq!(fixture.device_bytes(library, 0)?, 0);
                    assert!(rows().is_empty());
                    write_control(&mut driver, &json!({"message":"mount"}))?;
                }
                Ok(())
            });
            let result = received.load(library, &mut worker, &client);
            server.join().expect("push server panicked")?;
            Ok(result)
        })?;
        if commit {
            let mut loaded = result?;
            assert_eq!(loaded.verified.resident, verified.resident);
            check_views(&loaded, selection, fixture, library, &oracle)?;
            super::dispatch::check(&mut loaded, fixture, &worker, modules)?;
            reject(loaded, &driver, &mut worker)?;
        } else if outcome == Outcome::Disconnect {
            let err = result.err().context("published without group commit")?;
            assert!(
                matches!(
                    err.downcast_ref::<PushStartupError>(),
                    Some(PushStartupError::Delivery(_))
                ),
                "{err:#}"
            );
        } else {
            let err = result.err().context("published aborted push")?;
            assert!(
                matches!(
                    err.downcast_ref::<PushStartupError>(),
                    Some(PushStartupError::Uncommitted(None))
                ),
                "{err:#}"
            );
        }
        assert_eq!(fixture.device_bytes(library, 0)?, 0);
        assert!(rows().is_empty());
    }
    Ok(())
}
