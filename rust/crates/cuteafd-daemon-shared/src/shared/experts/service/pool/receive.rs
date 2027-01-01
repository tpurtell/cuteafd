//! Run the capped worker against the checked coordinator plan over the real
//! control socket, rank protocol and registered ring, using the CPU device.
use super::{
    super::{
        push::tests::{control_pair, read_control, write_control},
        push_fitq2,
    },
    Push, Staging,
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
use serde_json::{json, Value};
use std::{fs::File, os::unix::fs::FileExt, time::Duration};

const OWNER: &str = "test/capped-spark-receive";
const TIMEOUT: Duration = Duration::from_secs(30);

fn rows() -> Vec<memory_ledger::AllocationRecord> {
    memory_ledger::allocations()
        .into_iter()
        .filter(|row| row.key.owner == Some(OWNER))
        .collect()
}

pub(super) fn decline(plan: Push<'_>, library: &NativeLibrary, cause: &str) -> Result<()> {
    let (driver, mut worker) = control_pair()?;
    let coordinator = std::thread::spawn(move || {
        cuteafd_transport::worker_selection::push::coordinate(&mut [driver], |_| {
            panic!("a declined worker must not open a group")
        })
    });
    let _owner = memory_ledger::owner(OWNER);
    let result = plan.load(library, &mut worker);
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
}

pub(super) fn transactions(
    plan: Push<'_>,
    checked: &CheckedPlan,
    fixture: &Fixture,
    library: &NativeLibrary,
) -> Result<()> {
    let packed = slots(&plan, checked);
    let verified = plan.verified;
    let layout = verified.resident.arena();
    let mut oracle = HostArenaSink::new(layout.clone());
    stage_spark_pool(&verified.resident, &mut oracle)?;
    oracle.verify_complete()?;
    let mut initial = Some(plan);
    for outcome in [Outcome::Commit, Outcome::Abort, Outcome::Incomplete] {
        if outcome == Outcome::Incomplete && packed.is_empty() {
            continue;
        }
        let plan = match initial.take() {
            Some(plan) => plan,
            None => {
                let Staging::Push(plan) = verified.plan_staging()? else {
                    anyhow::bail!("expected push")
                };
                *plan
            }
        };
        let expected = serde_json::to_value(&plan.offer)?;
        let rank = verified.rank;
        let socket = format!("@cuteafd-pool-{}-{outcome:?}", std::process::id());
        let listener = push_testing::bind(&socket)?;
        let client = PushClient::at(socket.clone(), TIMEOUT)?;
        let (mut driver, mut worker) = control_pair()?;
        let commit = outcome == Outcome::Commit;
        let count = packed.len() - usize::from(outcome == Outcome::Incomplete);
        let _owner = memory_ledger::owner(OWNER);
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
            let result = plan.load_with(library, &mut worker, &client);
            server.join().expect("push server panicked")?;
            Ok(result)
        })?;
        if commit {
            let mut arena = result?;
            let owner = arena.unpublished_owner()?;
            let live = rows();
            assert_eq!(live.len(), 1);
            assert_eq!(live[0].address, owner.raw_buffer().ptr as usize);
            assert_eq!(live[0].key.scope, "experts/weights");
            assert_eq!(live[0].key.tag, push_fitq2::tag().tag());
            assert_eq!(live[0].bytes, layout.bytes());
            let mut actual = vec![0; oracle.backing().len()];
            library.copy_d2h_quiescent(&mut actual, owner.buffer)?;
            ensure!(
                actual == oracle.backing(),
                "Spark pool push differs from mount"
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
