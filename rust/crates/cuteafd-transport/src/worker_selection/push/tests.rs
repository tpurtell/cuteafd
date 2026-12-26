use super::*;
use anyhow::Context;
use cuteafd_loader_placement::{push_load::plan::Dim, push_load::plan::Entry, push_load::plan::Pattern, push_load::plan::Plan, push_load::plan::Steps, push_load::proto, push_load::proto::Event, push_load::proto::Forecast, push_load::proto::Request, push_load::Conn, push_load::JoinArgs, push_load::Listener, push_load::PushClient};
use std::os::fd::AsRawFd;
use std::{sync::{Arc, atomic::{AtomicUsize, Ordering}}, thread, time::Duration};

fn pair() -> Result<(TcpStream, TcpStream)> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let client = TcpStream::connect(listener.local_addr()?)?;
    let (server, _) = listener.accept()?;
    for stream in [&client, &server] {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    }
    Ok((client, server))
}
fn specs(offers: &[Offer]) -> Vec<proto::RankSpec> {
    offers.iter().map(|offer| proto::RankSpec { rank: offer.rank as u32, host: offer.host.clone(),
        arena_bytes: offer.arena_bytes }).collect()
}
fn empty_plan() -> Plan {
    Plan { files: vec![], patterns: vec![], entries: vec![] }
}
fn rank_offer(rank: usize) -> Offer {
    Offer { rank, host: format!("rank-{rank}"), arena_bytes: 4096, placement: vec![] }
}
fn request(conn: &Conn) -> Result<Request> {
    let mut bytes = Vec::new();
    ensure!(conn.recv(&mut bytes)?.is_some(), "push hub closed");
    Ok(proto::decode(&bytes)?)
}

#[test]
fn absent_rank_or_rejected_plan_uses_mount_without_joining() -> Result<()> {
    for missing in [true, false] {
        let pairs = (0..2).map(|_| pair()).collect::<Result<Vec<_>>>()?;
        let (mut clients, servers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let jobs = servers.into_iter().enumerate().map(|(rank, mut stream)| thread::spawn(move || -> Result<()> {
            let begin = offer(&mut stream, if missing && rank == 1 { None } else { Some(rank_offer(rank)) })?;
            let Begin::Declined(cause) = begin else { panic!("rank {rank} joined a declined group") };
            let want = if missing { "rank 1: no push offer: unavailable" } else { "push setup: fixture plan rejected" };
            assert_eq!(cause, want);
            Ok(())
        })).collect::<Vec<_>>();
        coordinate(&mut clients, |_| anyhow::bail!("fixture plan rejected"))?;
        for job in jobs { job.join().unwrap()?; }
    }
    Ok(())
}

#[test]
fn fallback_records_every_failing_rank_and_its_own_cause() -> Result<()> {
    let pairs = (0..3).map(|_| pair()).collect::<Result<Vec<_>>>()?;
    let (mut clients, servers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let jobs = servers.into_iter().enumerate().map(|(rank, mut stream)| thread::spawn(move || -> Result<()> {
        let offered = if rank == 0 { Ok(rank_offer(rank)) } else { Err(format!("fixture cause {rank}")) };
        assert_eq!(offer_with(&mut stream, offered)?, Begin::Declined(
            "rank 1: no push offer: fixture cause 1; rank 2: no push offer: fixture cause 2".into()));
        Ok(())
    })).collect::<Vec<_>>();
    let outcome = coordinate_outcome(&mut clients, |_| unreachable!("an absent offer never prepares"))?;
    for job in jobs { job.join().unwrap()?; }
    let cuteafd_core::push_outcome::Outcome::Fallback { group: None, failures } = outcome
        else { panic!("fallback not reported: {outcome:?}") };
    assert_eq!(failures, [(Some(1), "no push offer: fixture cause 1".to_string()),
        (Some(2), "no push offer: fixture cause 2".to_string())]);
    Ok(())
}

#[test]
fn commit_waits_for_every_initialized_rank_and_retry_waits_for_owner_drops() -> Result<()> {
    for failure in 0..4 {
        // /tmp, not temp_dir(): Unix socket paths cap at 107 bytes (SUN_LEN) and a deep TMPDIR exceeds it.
        let directory = tempfile::Builder::new().prefix("ws-").tempdir_in("/tmp")?;
        let socket = directory.path().join("push.sock").to_string_lossy().into_owned();
        let listener = Listener::bind(&socket)?;
        let hub = thread::spawn(move || -> Result<()> {
            let conn = listener.accept()?;
            conn.set_timeout(Some(Duration::from_secs(5)))?;
            assert!(matches!(request(&conn)?, Request::Create { .. }));
            conn.send_event(&Event::Created { group: 7, token: 11 })?;
            if failure != 1 {
                assert!(matches!(request(&conn)?, Request::Start));
                if failure == 2 { conn.send_event(&Event::Refused("fixture start failure".into()))?; }
                else {
                    conn.send_event(&Event::Planned(Forecast::default()))?;
                    conn.send_event(&Event::Done)?;
                }
            }
            // The coordinator must close the hub before releasing fallback.
            assert!(conn.event()?.is_none());
            Ok(())
        });
        let pairs = (0..2).map(|_| pair()).collect::<Result<Vec<_>>>()?;
        let (mut clients, servers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let live = Arc::new(AtomicUsize::new(2));
        let initialized = Arc::new(AtomicUsize::new(0));
        let jobs = servers.into_iter().enumerate().map(|(rank, mut stream)| {
            let live = live.clone(); let initialized = initialized.clone();
            thread::spawn(move || -> Result<()> {
                assert_eq!(offer(&mut stream, Some(rank_offer(rank)))?,
                    Begin::Join(Credentials { group: 7, token: 11, rank: rank as u32 }));
                joined(&mut stream, !(failure == 1 && rank == 1))?;
                initialized.fetch_add(1, Ordering::SeqCst);
                let committed = completed(&mut stream, !(failure != 0 && rank == 1))?;
                assert_eq!(committed, failure == 0);
                assert_eq!(initialized.load(Ordering::SeqCst), 2);
                if !committed {
                    live.fetch_sub(1, Ordering::SeqCst);
                    drained(&mut stream)?;
                    assert_eq!(live.load(Ordering::SeqCst), 0, "mount overlapped another push owner");
                }
                Ok(())
            })
        }).collect::<Vec<_>>();
        let client = PushClient::at(socket, Duration::from_secs(5))?;
        coordinate(&mut clients, |offers| Ok(client.create(specs(offers), &empty_plan())?))?;
        for job in jobs { job.join().unwrap()?; }
        hub.join().unwrap()?;
    }
    Ok(())
}

// The default fixture follows ADR-063: rank Join succeeds before hub Start.
fn socket_join_transaction(reject_before_start: bool) -> Result<()> {
    let directory = tempfile::Builder::new().prefix("ws-").tempdir_in("/tmp")?;
    let socket = directory.path().join("join.sock").to_string_lossy().into_owned();
    let listener = Listener::bind(&socket)?;
    let hub = thread::spawn(move || -> Result<()> {
        let conn = listener.accept()?;
        conn.set_timeout(Some(Duration::from_secs(5)))?;
        assert!(matches!(request(&conn)?, Request::Create { ranks, .. } if ranks.len() == 2));
        conn.send_event(&Event::Created { group: 17, token: 19 })?;
        let mut ranks = Vec::new();
        let mut seen = [false; 2];
        for _ in 0..2 {
            let rank_conn = listener.accept()?;
            rank_conn.set_timeout(Some(Duration::from_secs(5)))?;
            let (request, fd) = rank_conn.next_request()?.expect("missing Join");
            let Request::Join { group, token, rank, .. } = request else { anyhow::bail!("expected Join before Start") };
            assert_eq!((group, token), (17, 19));
            assert!(!seen[rank as usize]);
            seen[rank as usize] = true;
            assert!(fd.is_some(), "Join must pass a ring fd");
            if reject_before_start {
                rank_conn.send_event(&Event::Refused("invalid argument: this host does not expect that rank".into()))?;
            } else {
                rank_conn.send_event(&Event::Joined)?;
                ranks.push(rank_conn);
            }
        }
        if !reject_before_start {
            assert!(matches!(request(&conn)?, Request::Start));
            conn.send_event(&Event::Planned(Forecast::default()))?;
            for rank in ranks { rank.send_event(&Event::Done)?; }
            conn.send_event(&Event::Done)?;
        }
        // A refused Join must cancel the hub without sending Start.
        assert!(conn.event()?.is_none());
        Ok(())
    });
    let pairs = (0..2).map(|_| pair()).collect::<Result<Vec<_>>>()?;
    let (mut clients, servers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let live = Arc::new(AtomicUsize::new(2));
    let mounted = Arc::new(AtomicUsize::new(0));
    let jobs = servers.into_iter().enumerate().map(|(rank, mut stream)| {
        let socket = socket.clone(); let live = live.clone(); let mounted = mounted.clone();
        thread::spawn(move || -> Result<()> {
            let credentials = offer(&mut stream, Some(rank_offer(rank)))?.credentials().expect("group missing");
            assert_eq!(credentials.rank, rank as u32, "one hub group keeps group-wide ranks");
            let Credentials { group, token, rank: member } = credentials;
            let client = PushClient::at(socket, Duration::from_secs(5))?;
            let ring = tempfile::tempfile()?;
            ring.set_len(4096)?;
            let consumer = client.join(JoinArgs { group, token, rank: member,
                ring_fd: ring.as_raw_fd(), slots: 1, slot_bytes: 4096 });
            joined(&mut stream, consumer.is_ok())?;
            let initialized = match consumer {
                Ok(consumer) => { assert!(matches!(consumer.next()?, Event::Done)); true },
                Err(error) => {
                    assert!(reject_before_start);
                    assert!(error.to_string().contains("this host does not expect that rank"));
                    false
                },
            };
            assert_eq!(completed(&mut stream, initialized)?, !reject_before_start);
            drop(ring);
            live.fetch_sub(1, Ordering::SeqCst);
            if reject_before_start {
                drained(&mut stream)?;
                assert_eq!(live.load(Ordering::SeqCst), 0, "mount overlapped a push owner");
                mounted.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        })
    }).collect::<Vec<_>>();
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    coordinate(&mut clients, |offers| Ok(client.create(specs(offers), &empty_plan())?))?;
    for job in jobs { job.join().unwrap()?; }
    hub.join().unwrap()?;
    assert_eq!(mounted.load(Ordering::SeqCst), if reject_before_start { 2 } else { 0 });
    Ok(())
}

#[test]
fn adr_join_before_start_commits_every_rank() -> Result<()> {
    socket_join_transaction(false)
}

#[test]
fn server_rejecting_join_before_start_falls_back_for_whole_group() -> Result<()> {
    socket_join_transaction(true)
}

/// An Ergo-sized manifest (one 150-byte namespace path per expert shard): the
/// whole group's Create request is past both the hub's 128 KiB message buffer
/// and a default 208 KiB socket send buffer (EMSGSIZE, os error 90).
fn large_manifest(ranks: u32, files_per_rank: u32) -> Plan {
    let patterns = (0..2).map(|run| Pattern { run: 64 + run, dims: vec![Dim {
        steps: Steps::Count(4), src_stride: 4096, dst_stride: 128 }] }).collect();
    let mut files = Vec::new();
    let mut entries = Vec::new();
    for rank in 0..ranks {
        for shard in 0..files_per_rank {
            entries.push(Entry { file: files.len() as u32, pattern: shard % 2, src_base: 4096,
                dst_base: u64::from(shard) * 512, rank });
            files.push(format!("hf-home/hub/models--org--Model-EXL3-K4-MC/snapshots/{:040x}/\
                shared-layer-{:03}-experts-{:03}-{:03}-0001.safetensors", 0x6e3b_u64, shard / 32, rank, shard % 32));
        }
    }
    Plan { files, patterns, entries }
}

/// Each hub group as a fake hub received it: its rank conns until Start,
/// then its ranks and plan.
type Parts = std::collections::BTreeMap<u64, (Vec<Conn>, Option<(Vec<proto::RankSpec>, Plan)>)>;

/// Run `plan` over `ranks` ranks through a fake hub that, like sparknestd,
/// reads each request as one message under the limit and takes `Files`
/// after `Create`. The outcome, each rank's credentials and the hub groups.
fn split_load(plan: &Plan, ranks: usize) -> Result<(Outcome, Vec<Credentials>, Parts)> {
    let directory = tempfile::Builder::new().prefix("ws-").tempdir_in("/tmp")?;
    let socket = directory.path().join("push.sock").to_string_lossy().into_owned();
    let listener = Listener::bind(&socket)?;
    let parts: Arc<std::sync::Mutex<Parts>> = Arc::default();
    let hub = {
        let parts = parts.clone();
        thread::spawn(move || -> Result<()> {
            let mut handlers = Vec::new();
            for _ in 0..2 * ranks {
                let conn = listener.accept()?;
                conn.set_timeout(Some(Duration::from_secs(5)))?;
                let parts = parts.clone();
                handlers.push(thread::spawn(move || -> Result<()> {
                    // A larger message would fail `recv` as truncated, as in sparknestd.
                    match request(&conn)? {
                        Request::Create { ranks, files, .. } => {
                            let group = {
                                let mut parts = parts.lock().unwrap();
                                let group = 100 + parts.len() as u64;
                                parts.insert(group, (Vec::new(), None));
                                group
                            };
                            conn.send_event(&Event::Created { group, token: group + 1000 })?;
                            let mut plan = Plan { files, patterns: vec![], entries: vec![] };
                            loop {
                                match request(&conn)? {
                                    Request::Files(batch) => plan.files.extend(batch),
                                    Request::Patterns(batch) => plan.patterns.extend(batch),
                                    Request::Entries(batch) => plan.entries.extend(batch),
                                    Request::Start => break,
                                    other => anyhow::bail!("unexpected setup request {other:?}"),
                                }
                            }
                            conn.send_event(&Event::Planned(Forecast::default()))?;
                            // Every rank joined before the coordinator started.
                            let rank_conns = {
                                let mut parts = parts.lock().unwrap();
                                let part = parts.get_mut(&group).unwrap();
                                ensure!(part.0.len() == ranks.len(), "Start before every part rank joined");
                                part.1 = Some((ranks, plan));
                                std::mem::take(&mut part.0)
                            };
                            for rank in &rank_conns { rank.send_event(&Event::Done)?; }
                            conn.send_event(&Event::Progress { done: 1, total: 1 })?;
                            conn.send_event(&Event::Done)?;
                            ensure!(conn.event()?.is_none(), "coordinator kept the group open");
                        }
                        Request::Join { group, token, .. } => {
                            ensure!(token == group + 1000, "rank joined with another group's token");
                            // Recorded before Joined: the coordinator starts once every rank reports it.
                            let mut parts = parts.lock().unwrap();
                            let part = parts.get_mut(&group).context("unknown group")?;
                            conn.send_event(&Event::Joined)?;
                            part.0.push(conn);
                        }
                        other => anyhow::bail!("unexpected first request {other:?}"),
                    }
                    Ok(())
                }));
            }
            for handler in handlers { handler.join().unwrap()?; }
            Ok(())
        })
    };
    let pairs = (0..ranks).map(|_| pair()).collect::<Result<Vec<_>>>()?;
    let (mut clients, servers): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    let jobs = servers.into_iter().enumerate().map(|(rank, mut stream)| {
        let socket = socket.clone();
        thread::spawn(move || -> Result<Credentials> {
            let credentials = offer(&mut stream, Some(rank_offer(rank)))?.credentials().context("group missing")?;
            let ring = tempfile::tempfile()?;
            ring.set_len(4096)?;
            let consumer = PushClient::at(socket, Duration::from_secs(5))?.join(JoinArgs {
                group: credentials.group, token: credentials.token, rank: credentials.rank,
                ring_fd: ring.as_raw_fd(), slots: 1, slot_bytes: 4096 })?;
            joined(&mut stream, true)?;
            ensure!(matches!(consumer.next()?, Event::Done), "rank part not done");
            ensure!(completed(&mut stream, true)?, "group did not commit");
            Ok(credentials)
        })
    }).collect::<Vec<_>>();
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    let outcome = coordinate_outcome(&mut clients, |offers| Ok(client.create(specs(offers), plan)?))?;
    let credentials = jobs.into_iter().map(|job| job.join().unwrap()).collect::<Result<Vec<_>>>()?;
    hub.join().unwrap()?;
    let parts = std::mem::take(&mut *parts.lock().unwrap());
    Ok((outcome, credentials, parts))
}

/// Each rank's part, as the hub received it, carries exactly that rank's
/// planned entries; the part's ranks and the Create request size.
fn assert_one_part_per_rank(plan: &Plan, credentials: &[Credentials], parts: &Parts) -> Result<Vec<usize>> {
    assert_eq!(parts.len(), credentials.len());
    let mut received = Vec::new();
    let mut sizes = Vec::new();
    for (rank, credentials) in credentials.iter().enumerate() {
        assert_eq!(credentials.rank, 0, "rank {rank} is the first rank of its own part");
        let (specs, part) = parts[&credentials.group].1.clone().context("part never started")?;
        assert_eq!(specs, vec![proto::RankSpec { rank: 0, ..specs_for(rank) }]);
        sizes.push(proto::encode(&Request::Create { version: proto::VERSION, ranks: specs, files: part.files.clone() })
            .len());
        received.extend(part.entries.iter().map(|entry| (rank as u32, part.files[entry.file as usize].clone(),
            part.patterns[entry.pattern as usize].clone(), entry.src_base, entry.dst_base)));
    }
    let mut sent = plan.entries.iter().map(|entry| (entry.rank, plan.files[entry.file as usize].clone(),
        plan.patterns[entry.pattern as usize].clone(), entry.src_base, entry.dst_base)).collect::<Vec<_>>();
    received.sort_by(|a, b| (a.0, &a.1, a.4).cmp(&(b.0, &b.1, b.4)));
    sent.sort_by(|a, b| (a.0, &a.1, a.4).cmp(&(b.0, &b.1, b.4)));
    assert!(received == sent, "split parts must deliver exactly the planned entries");
    Ok(sizes)
}

#[test]
fn large_manifest_setup_splits_into_hub_groups_that_each_fit_and_commits() -> Result<()> {
    const RANKS: usize = 3;
    let plan = large_manifest(RANKS as u32, 600);
    let whole = proto::encode(&Request::Create { version: proto::VERSION,
        ranks: specs(&(0..RANKS).map(rank_offer).collect::<Vec<_>>()), files: plan.files.clone() }).len();
    assert!(whole > 212_992 && whole > proto::MAX_MSG, "fixture manifest is {whole} bytes");
    let (outcome, credentials, parts) = split_load(&plan, RANKS)?;
    assert!(matches!(outcome, Outcome::Committed { group: 100, ranks: RANKS }), "{outcome:?}");
    // Any two ranks' manifests are past the limit: one hub group per rank.
    for bytes in assert_one_part_per_rank(&plan, &credentials, &parts)? {
        assert!(bytes <= proto::MAX_MSG, "{bytes}");
    }
    Ok(())
}

fn specs_for(rank: usize) -> proto::RankSpec {
    specs(&[rank_offer(rank)]).remove(0)
}

/// The Ergo witness (issue 240): one rank's 1600 files make a 248 KB Create
/// request. That rank's part sends its manifest after Create in Files
/// batches, and the whole group still commits once, every rank together.
#[test]
fn a_rank_manifest_past_the_limit_goes_in_files_batches_and_commits() -> Result<()> {
    const RANKS: usize = 2;
    let plan = large_manifest(RANKS as u32, 1600);
    let (outcome, credentials, parts) = split_load(&plan, RANKS)?;
    assert!(matches!(outcome, Outcome::Committed { group: 100, ranks: RANKS }), "{outcome:?}");
    for bytes in assert_one_part_per_rank(&plan, &credentials, &parts)? {
        assert!(bytes > 200_000 && bytes > proto::MAX_MSG, "{bytes}");
    }
    Ok(())
}

#[test]
fn oversized_offer_selects_mount_without_corrupting_admission() -> Result<()> {
    let (client, mut worker) = pair()?;
    let job = thread::spawn(move || -> Result<()> {
        let mut reported = rank_offer(0);
        reported.host = "x".repeat(super::super::CONTROL_LIMIT);
        assert_eq!(offer(&mut worker, Some(reported))?,
            Begin::Declined("rank 0: no push offer: push offer exceeds the control frame limit".into()));
        write(&mut worker, &Frame::Drained)?;
        Ok(())
    });
    let mut clients = [client];
    coordinate(&mut clients, |_| unreachable!("oversized offer must not prepare a group"))?;
    assert!(matches!(read::<Frame>(&clients[0])?, Frame::Drained));
    job.join().unwrap()?;
    Ok(())
}

#[test]
fn disconnected_rank_aborts_other_control_reads() -> Result<()> {
    let (client, mut worker) = pair()?;
    let (failed, lost) = pair()?;
    drop(lost);
    let job = thread::spawn(move || offer(&mut worker, Some(rank_offer(0))));
    assert!(coordinate(&mut [client, failed], |_| unreachable!()).is_err());
    assert!(job.join().unwrap().is_err());
    Ok(())
}

#[test]
fn delayed_begin_uses_coordinator_admission_bound_not_selection_timeout() -> Result<()> {
    let (mut coordinator, mut worker) = pair()?;
    let selection = super::super::tests::admission_selection().with_push_weights();
    let digest = selection.digest()?;
    super::super::write(&mut coordinator, &super::super::Start {
        message: "worker_selection_start".into(), rank: 0, selection,
        digest, admission_timeout_ms: 2000,
    })?;
    let received = super::super::receive_worker_selection(&worker, 0, Duration::from_millis(20))?;
    assert!(received.push_weights());
    assert_eq!(worker.read_timeout()?, Some(Duration::from_secs(2)));
    assert_eq!(worker.write_timeout()?, Some(Duration::from_secs(2)));
    let job = thread::spawn(move || offer(&mut worker, Some(rank_offer(0))));
    assert!(matches!(read::<Frame>(&coordinator)?, Frame::Offer { .. }));
    thread::sleep(Duration::from_millis(150));
    write(&mut coordinator, &Frame::Begin { credentials: None, reason: None })?;
    assert!(job.join().unwrap()?.credentials().is_none());
    Ok(())
}

#[test]
fn begin_wait_is_bounded_by_coordinator_admission_timeout() -> Result<()> {
    let (mut coordinator, mut worker) = pair()?;
    let selection = super::super::tests::admission_selection().with_push_weights();
    let digest = selection.digest()?;
    super::super::write(&mut coordinator, &super::super::Start {
        message: "worker_selection_start".into(), rank: 0, selection,
        digest, admission_timeout_ms: 30,
    })?;
    super::super::receive_worker_selection(&worker, 0, Duration::from_secs(1))?;
    let started = std::time::Instant::now();
    let job = thread::spawn(move || offer(&mut worker, Some(rank_offer(0))));
    assert!(matches!(read::<Frame>(&coordinator)?, Frame::Offer { .. }));
    assert!(job.join().unwrap().is_err());
    // The 30 ms coordinator timeout, not an unbounded wait, ends it; the
    // bound only absorbs descheduling under parallel gates.
    assert!(started.elapsed() < Duration::from_secs(20));
    Ok(())
}

#[test]
fn zero_admission_timeout_is_rejected_before_push() -> Result<()> {
    let (mut coordinator, worker) = pair()?;
    let selection = super::super::tests::admission_selection().with_push_weights();
    let digest = selection.digest()?;
    super::super::write(&mut coordinator, &super::super::Start {
        message: "worker_selection_start".into(), rank: 0, selection,
        digest, admission_timeout_ms: 0,
    })?;
    assert!(super::super::receive_worker_selection(&worker, 0, Duration::from_secs(1))
        .unwrap_err().to_string().contains("invalid coordinator admission timeout"));
    Ok(())
}

// The hub and TCP control streams are independent. A completed write in
// the worker does not order arrival of its newline before the hub progress.
// Only start the progress event when the whole reply is visible to the driver.
fn await_completion(stream: &TcpStream, reply: &Frame) -> Result<()> {
    use rustix::net::{recv, RecvFlags};
    let mut expected = serde_json::to_vec(reply)?;
    expected.push(b'\n');
    let mut buf = vec![0; expected.len()];
    let (_, len) = recv(stream, &mut buf[..], RecvFlags::PEEK | RecvFlags::WAITALL)?;
    assert_eq!(&buf[..len], expected);
    Ok(())
}

#[test]
fn rejected_rank_cancels_a_still_progressing_hub_before_waiting_for_siblings() -> Result<()> {
    // #16672: rank 1 rejected its candidate, but progress from the remaining
    // ranks kept the hub alive at 25%. A sibling only finishes on cancellation.
    let socket = format!("@cuteafd-push-reject-{}", std::process::id());
    let listener = Listener::bind(&socket)?;
    let (first, mut waiting) = pair()?;
    let (second, mut failed) = pair()?;
    let observed = second.try_clone()?;
    let (closed, cancelled) = std::sync::mpsc::channel();
    let hub = thread::spawn(move || -> Result<()> {
        let conn = listener.accept()?;
        conn.set_timeout(Some(Duration::from_secs(5)))?;
        assert!(matches!(request(&conn)?, Request::Create { .. }));
        conn.send_event(&Event::Created { group: 17, token: 19 })?;
        assert!(matches!(request(&conn)?, Request::Start));
        conn.send_event(&Event::Planned(Forecast::default()))?;
        await_completion(&observed, &Frame::Completed { success: false, reason: Some("candidate rejected".into()) })?;
        conn.send_event(&Event::Progress { done: 204634362744, total: 819007135744 })?;
        // Never send Done. No rank can be retried against this connection.
        assert!(conn.event()?.is_none());
        closed.send(())?;
        Ok(())
    });
    let sibling = thread::spawn(move || -> Result<()> {
        assert!(offer(&mut waiting, Some(rank_offer(0)))?.credentials().is_some());
        joined(&mut waiting, true)?;
        cancelled.recv_timeout(Duration::from_secs(5))?;
        assert!(!completed_with(&mut waiting, Err("hub cancelled".into()))?);
        drained(&mut waiting)
    });
    let worker = thread::spawn(move || -> Result<()> {
        assert!(offer(&mut failed, Some(rank_offer(1)))?.credentials().is_some());
        joined(&mut failed, true)?;
        write(&mut failed, &Frame::Completed { success: false, reason: Some("candidate rejected".into()) })?;
        assert!(matches!(read::<Frame>(&failed)?, Frame::Commit { success: false }));
        drained(&mut failed)
    });
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    let outcome = coordinate_outcome(&mut [first, second], |offers|
        Ok(client.create(specs(offers), &empty_plan())?))?;
    for job in [hub, sibling, worker] { job.join().unwrap()?; }
    let Outcome::Fallback { group: Some(17), failures } = outcome else { panic!("{outcome:?}") };
    assert_eq!(failures, [(Some(0), "initialize: hub cancelled".into()),
        (Some(1), "initialize: candidate rejected".into())]);
    Ok(())
}

#[test]
fn incomplete_and_positive_completions_do_not_cancel_or_consume_control_frames() -> Result<()> {
    use std::io::Write;
    let (client, mut worker) = pair()?;
    let streams = [client];
    let mut buf = vec![0; super::super::CONTROL_LIMIT];
    let line = serde_json::to_vec(&Frame::Completed { success: true, reason: None })?;
    worker.write_all(&line)?;
    assert_eq!(pending_rejection(&streams, &mut buf)?, None);
    worker.write_all(b"\n")?;
    assert_eq!(pending_rejection(&streams, &mut buf)?, None);
    assert!(matches!(read::<Frame>(&streams[0])?, Frame::Completed { success: true, .. }));
    Ok(())
}

#[test]
fn failed_candidate_refuses_contradictory_commit() -> Result<()> {
    let (mut client, mut worker) = pair()?;
    write(&mut client, &Frame::Commit { success: true })?;
    let error = completed_with(&mut worker, Err("cannot initialize".into())).unwrap_err();
    assert!(error.to_string().contains("committed a rejected push candidate"));
    assert!(matches!(read::<Frame>(&client)?, Frame::Completed { success: false, .. }));
    Ok(())
}

#[test]
fn positive_rank_completion_cannot_replace_hub_done() -> Result<()> {
    let socket = format!("@cuteafd-push-no-done-{}", std::process::id());
    let listener = Listener::bind(&socket)?;
    let (stream, mut worker) = pair()?;
    let observed = stream.try_clone()?;
    let hub = thread::spawn(move || -> Result<()> {
        let conn = listener.accept()?;
        conn.set_timeout(Some(Duration::from_secs(5)))?;
        assert!(matches!(request(&conn)?, Request::Create { .. }));
        conn.send_event(&Event::Created { group: 18, token: 19 })?;
        assert!(matches!(request(&conn)?, Request::Start));
        conn.send_event(&Event::Planned(Forecast::default()))?;
        await_completion(&observed, &Frame::Completed { success: true, reason: None })?;
        conn.send_event(&Event::Progress { done: 1, total: 1 })?;
        conn.send_event(&Event::Failed { reason: "hub rejected delivery".into(), missing: vec![] })?;
        assert!(conn.event()?.is_none());
        Ok(())
    });
    let job = thread::spawn(move || -> Result<()> {
        assert!(offer(&mut worker, Some(rank_offer(0)))?.credentials().is_some());
        joined(&mut worker, true)?;
        write(&mut worker, &Frame::Completed { success: true, reason: None })?;
        assert!(matches!(read::<Frame>(&worker)?, Frame::Commit { success: false }));
        drained(&mut worker)
    });
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    let outcome = coordinate_outcome(&mut [stream], |offers|
        Ok(client.create(specs(offers), &empty_plan())?))?;
    job.join().unwrap()?;
    hub.join().unwrap()?;
    let Outcome::Fallback { group: Some(18), failures } = outcome else { panic!("{outcome:?}") };
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].0, None);
    assert!(failures[0].1.contains("hub rejected delivery"));
    Ok(())
}

// Only the test driver thread can arm this one-shot fault. Half-close the
// real socket immediately before the selected write, without racing TCP.
thread_local! {
    static FAIL_COMMIT: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
}

pub(super) fn inject_commit_failure(phase: &str, rank: usize, stream: &TcpStream) -> Result<()> {
    if rank == 1 && FAIL_COMMIT.get() == Some(phase) {
        FAIL_COMMIT.set(None);
        stream.shutdown(std::net::Shutdown::Write)?;
    }
    Ok(())
}

#[test]
fn partial_commit_body_failure_discards_every_candidate() -> Result<()> {
    partial_commit_failure("body")
}

#[test]
fn partial_commit_delimiter_failure_retires_committed_worker_before_ready() -> Result<()> {
    partial_commit_failure("delimiter")
}

fn partial_commit_failure(phase: &'static str) -> Result<()> {
    let socket = format!("@cuteafd-push-partial-{phase}-{}", std::process::id());
    let hub = committed_hub(&socket)?;
    // One admitted Spark followed by two in-process coordinator ranks.
    let selection = super::super::tests::admission_selection().with_push_weights();
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let peer = listener.local_addr()?;
    let mut pending = super::super::start_model_admission(&[peer], &selection, Duration::from_secs(5))?;
    let (spark, _) = listener.accept()?;
    assert_eq!(super::super::receive_worker_selection(&spark, 0, Duration::from_secs(5))?, selection);
    let (first, local_a) = pair()?;
    let (second, local_b) = pair()?;
    let mut jobs = Vec::new();
    for (rank, mut stream) in [spark, local_a, local_b].into_iter().enumerate() {
        let selection = selection.clone();
        jobs.push(thread::spawn(move || -> Result<_> {
            assert!(offer(&mut stream, Some(rank_offer(rank)))?.credentials().is_some());
            joined(&mut stream, true)?;
            let candidate = std::sync::Arc::new(tempfile::tempfile()?);
            let owner = std::sync::Arc::downgrade(&candidate);
            let committed = match completed(&mut stream, true) {
                Ok(true) => {
                    assert_eq!((rank, phase), (0, "delimiter"));
                    // Order the driver's FIN before Ready. The Spark service
                    // owns weights locally until installed.acknowledge succeeds.
                    assert_eq!(stream.peek(&mut [0u8])?, 0);
                    let startup = move || -> Result<_> {
                        let report = super::super::tests::admission_report(&selection);
                        let installed = super::super::InstalledModelAdmission::new(
                            rank, selection, Some(report))?.with_session_id(71)?;
                        installed.acknowledge(&mut stream)?;
                        Ok((installed, candidate))
                    };
                    let error = startup().err().context("entered serving with a cancelled push")?;
                    assert!(error.to_string().contains("coordinator disconnected before Ready"),
                        "{error:#}");
                    true
                }
                Ok(false) => anyhow::bail!("mount fallback after a broken control stream"),
                Err(error) => {
                    assert_eq!(error.downcast_ref::<std::io::Error>().map(|e| e.kind()),
                        Some(std::io::ErrorKind::UnexpectedEof), "rank {rank}: {error:#}");
                    drop(candidate);
                    false
                }
            };
            assert!(owner.upgrade().is_none(), "rank {rank} still owns its push candidate");
            Ok(committed)
        }));
    }
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    FAIL_COMMIT.set(Some(phase));
    let err = pending.push_weights(vec![first, second], |offers|
        Ok(client.create(specs(offers), &empty_plan())?)).unwrap_err();
    assert_eq!(FAIL_COMMIT.take(), None);
    assert!(err.to_string().contains(&format!("push group 23 rank 1 commit decision {phase}")), "{err:#}");
    assert!(pending.wait().unwrap_err().is::<super::super::AdmissionCancelled>());
    assert!(super::super::peer_selection_digest(peer)?.is_none());
    hub.join().unwrap()?;
    for (rank, job) in jobs.into_iter().enumerate() {
        assert_eq!(job.join().unwrap()?, rank == 0 && phase == "delimiter");
    }
    Ok(())
}

#[test]
fn push_ready_requires_an_open_driver_even_if_writes_still_succeed() -> Result<()> {
    let selection = super::super::tests::admission_selection().with_push_weights();
    let report = super::super::tests::admission_report(&selection);
    let installed = super::super::InstalledModelAdmission::new(0, selection, Some(report))?
        .with_session_id(71)?;
    let (driver, mut worker) = pair()?;
    // FIN is already visible but TCP still accepts every worker write.
    driver.shutdown(std::net::Shutdown::Write)?;
    assert_eq!(worker.peek(&mut [0u8])?, 0);
    let err = installed.acknowledge(&mut worker).expect_err("Ready accepted a closed push session");
    assert!(err.to_string().contains("coordinator disconnected before Ready"), "{err:#}");
    drop(worker);
    assert_eq!(driver.peek(&mut [0u8])?, 0, "Ready bytes escaped after FIN");

    // A live driver has no inbound request queued while waiting for Ready.
    let (driver, mut worker) = pair()?;
    installed.acknowledge(&mut worker)?;
    let ready: super::super::Ready = read(&driver)?;
    assert_eq!(ready.worker_session_id, Some(71));
    Ok(())
}

fn committed_hub(socket: &str) -> Result<thread::JoinHandle<Result<()>>> {
    let listener = Listener::bind(socket)?;
    let hub = thread::spawn(move || -> Result<()> {
        let conn = listener.accept()?;
        conn.set_timeout(Some(Duration::from_secs(5)))?;
        assert!(matches!(request(&conn)?, Request::Create { .. }));
        conn.send_event(&Event::Created { group: 23, token: 29 })?;
        assert!(matches!(request(&conn)?, Request::Start));
        conn.send_event(&Event::Planned(Forecast::default()))?;
        conn.send_event(&Event::Done)?;
        assert!(conn.event()?.is_none());
        Ok(())
    });
    Ok(hub)
}

#[test]
fn engram_only_push_ready_rejects_fin_after_host_commit() -> Result<()> {
    let selection = super::super::tests::admission_selection().with_remote_engram(
        super::super::RemoteEngramSelection { row_bytes: 264, push_host_arena: true })?;
    assert!(!selection.push_weights());
    let socket = format!("@cuteafd-engram-ready-{}", std::process::id());
    let hub = committed_hub(&socket)?;
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let peer = listener.local_addr()?;
    let mut pending = super::super::start_model_admission(&[peer], &selection, Duration::from_secs(5))?;
    let (mut worker, _) = listener.accept()?;
    let received = super::super::receive_worker_selection(&worker, 0, Duration::from_secs(5))?;
    assert_eq!(received, selection);
    let job = thread::spawn(move || -> Result<_> {
        assert!(offer(&mut worker, Some(rank_offer(0)))?.credentials().is_some());
        joined(&mut worker, true)?;
        assert!(completed(&mut worker, true)?);
        Ok(worker)
    });
    let client = PushClient::at(socket, Duration::from_secs(5))?;
    let outcome = pending.push_host_arena_pass(|offers|
        Ok(client.create(specs(offers), &empty_plan())?))?;
    assert!(matches!(outcome, Outcome::Committed { ranks: 1, .. }));
    hub.join().unwrap()?;
    let mut worker = job.join().unwrap()?;
    let report = super::super::tests::admission_report(&received);
    let installed = super::super::InstalledModelAdmission::new(0, received, Some(report))?
        .with_session_id(73)?;
    let driver = &pending.streams[0];
    driver.shutdown(std::net::Shutdown::Write)?;
    assert_eq!(worker.peek(&mut [0u8])?, 0);
    let err = installed.acknowledge(&mut worker).expect_err("Engram Ready accepted a closed driver");
    assert_eq!(err.downcast_ref::<std::io::Error>().map(|error| error.kind()),
        Some(std::io::ErrorKind::BrokenPipe));
    assert!(err.to_string().contains("coordinator disconnected before Ready"), "{err:#}");
    drop(worker);
    assert_eq!(driver.peek(&mut [0u8])?, 0);
    assert!(super::super::peer_selection_digest(peer)?.is_none());
    Ok(())
}

#[test]
fn engram_live_push_and_mount_only_ready_preserve_session() -> Result<()> {
    for push_host_arena in [true, false] {
        let selection = super::super::tests::admission_selection().with_remote_engram(
            super::super::RemoteEngramSelection { row_bytes: 264, push_host_arena })?;
        assert!(!selection.push_weights());
        let report = super::super::tests::admission_report(&selection);
        let installed = super::super::InstalledModelAdmission::new(0, selection.clone(), Some(report))?
            .with_session_id(73)?;
        // Pushed or mounted: nobody waits behind a closed connection.
        let (gone, mut worker) = pair()?;
        gone.shutdown(std::net::Shutdown::Write)?;
        assert_eq!(worker.peek(&mut [0u8])?, 0);
        assert!(super::super::is_disconnect(&installed.acknowledge(&mut worker).unwrap_err()));
        let (driver, mut worker) = pair()?;
        installed.acknowledge(&mut worker)?;
        let ready: super::super::Ready = read(&driver)?;
        assert_eq!(ready.worker_session_id, Some(73));
        assert_eq!(ready.selection, selection);
        let start = serde_json::to_value(super::super::Start {
            message: "worker_selection_start".into(), rank: 0, digest: selection.digest()?,
            selection, admission_timeout_ms: 5000,
        })?;
        // A cancelled repeat stays benign and cannot retire the installed session.
        let (lost, mut stale) = pair()?;
        lost.shutdown(std::net::Shutdown::Write)?;
        assert_eq!(stale.peek(&mut [0u8])?, 0);
        installed.acknowledge_repeat(&mut stale, start.clone())?;
        drop(stale);
        assert_eq!(lost.peek(&mut [0u8])?, 0);
        let (retry, mut stream) = pair()?;
        installed.acknowledge_repeat(&mut stream, start)?;
        assert_eq!(read::<super::super::Ready>(&retry)?.worker_session_id, Some(73));
    }
    Ok(())
}
