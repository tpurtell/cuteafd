//! Exercise the real sender and both native ring receivers. The local hub
//! reads the uploaded plan directly from the SparkNest protocol socket.
use super::{super::push::tests::control_pair, RankLayout, Staging, VerifiedRank, WorkerSelection};
use crate::shared::{
    experts::{
        rtx::push::{tests::serve_alone, PushStartupError},
        service::drive_pool_push,
    },
    fitq2_staging::{stage_spark_pool, HostArenaSink},
    memory::push_testing,
    placement::preweight::{tests::sample, SparkPreweight},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{memory_ledger, native_library_lifetime_fixture::Fixture};
use cuteafd_loader_placement::{
    plan::checkpoint::CheckpointView,
    push_load::{namespace, PushClient},
};
use cuteafd_transport::worker_selection::pool::PoolPush;
use std::{net::TcpStream, time::Duration};

const OWNER: &str = "test/capped-spark-group";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Commit,
    LostHub,
    Restarted,
}

fn receive(
    verified: &VerifiedRank,
    mut stream: TcpStream,
    client: &PushClient,
    case: Case,
) -> Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    let _owner = memory_ledger::owner(OWNER);
    let Staging::Push(plan) = verified.plan_staging()? else {
        anyhow::bail!("expected push")
    };
    let result = plan.load_with(&library, &mut stream, client);
    if case == Case::Commit {
        let mut arena = result?;
        let mut oracle = HostArenaSink::new(verified.resident.arena().clone());
        stage_spark_pool(&verified.resident, &mut oracle)?;
        oracle.verify_complete()?;
        let mut actual = vec![0; oracle.backing().len()];
        library.copy_d2h_quiescent(&mut actual, arena.unpublished_owner()?.buffer)?;
        ensure!(
            actual == oracle.backing(),
            "rank {} differs from mount",
            verified.rank
        );
    } else {
        let error = result.err().context("rank published an aborted owner")?;
        let Some(PushStartupError::Uncommitted(reason)) = error.downcast_ref() else {
            anyhow::bail!("unexpected worker error: {error:#}");
        };
        // LostHub fails after both joins and needs the whole-group drain.
        assert_eq!(reason.is_some(), case == Case::Restarted);
    }
    assert_eq!(fixture.device_bytes(&library, 0)?, 0);
    Ok(())
}

pub(super) fn transactions(
    view: &CheckpointView,
    selection: &WorkerSelection,
    ranks: &[RankLayout<'_>],
    workers: [&VerifiedRank; 2],
) -> Result<()> {
    for case in [Case::Commit, Case::LostHub, Case::Restarted] {
        let sessions = SparkPreweight::from_samples(vec![
            sample(0, 2, 11, (12, 1)),
            sample(1, 2, if case == Case::Restarted { 13 } else { 12 }, (12, 1)),
        ])?;
        let socket = format!("@cuteafd-pool-send-{}-{case:?}", std::process::id());
        let client = PushClient::at(socket.clone(), Duration::from_secs(30))?;
        let (root, _) = namespace(view.snapshot())?;
        let (first, a) = control_pair()?;
        let (second, b) = control_pair()?;
        std::thread::scope(|scope| -> Result<()> {
            // No endpoint exists for a changed worker session. Both ranks
            // must receive the session rejection before any group is created.
            let hub = if case == Case::Restarted {
                None
            } else {
                let listener = push_testing::bind(&socket)?;
                let payload = workers.map(|worker| {
                    worker
                        .resident
                        .layers()
                        .values()
                        .any(|layer| !layer.mount().projections().is_empty())
                });
                Some(scope.spawn(move || {
                    let mut filled = [false; 2];
                    let served = serve_alone(
                        listener,
                        socket,
                        root,
                        2,
                        |rank, _| {
                            filled[rank as usize] = true;
                            Ok(())
                        },
                        || {
                            ensure!(
                                case != Case::LostHub,
                                "lost hub after both rank Done events"
                            );
                            Ok(())
                        },
                    );
                    assert_eq!(filled, payload);
                    served
                }))
            };
            let left = scope.spawn(|| receive(workers[0], a, &client, case));
            let right = scope.spawn(|| receive(workers[1], b, &client, case));
            let mut streams = [first, second];
            let (pending, cancelled) = PoolPush::for_test(selection, &mut streams)?;
            let result = drive_pool_push(pending, view, ranks, &sessions, &client);
            assert_eq!(
                cancelled(),
                case != Case::Commit,
                "parent admission after {case:?}"
            );
            left.join().expect("rank zero panicked")?;
            right.join().expect("rank one panicked")?;
            if let Some(hub) = hub {
                let served = hub.join().expect("hub panicked");
                if case == Case::LostHub {
                    assert!(served
                        .unwrap_err()
                        .to_string()
                        .contains("lost hub after both"));
                } else {
                    served?;
                }
            }
            if case == Case::Commit {
                result?;
            } else {
                let error = result.unwrap_err();
                let Some(PushStartupError::Uncommitted(Some(reason))) = error.downcast_ref() else {
                    anyhow::bail!("unexpected sender error: {error:#}");
                };
                let expected = if case == Case::Restarted {
                    "session_id mismatch"
                } else {
                    "delivery:"
                };
                assert!(reason.contains(expected), "{reason}");
            }
            Ok(())
        })?;
        assert!(!memory_ledger::allocations()
            .iter()
            .any(|r| r.key.owner == Some(OWNER)));
    }
    Ok(())
}
