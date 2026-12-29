//! The Sparks' side of a start, as far as it runs without a card: the plan and the admission of every layout, and the
//! start beside the cards' load against workers on loopback sockets. Those speak the worker's side of the admission with
//! the functions a real worker uses; they load nothing.
use super::{tests::{machine, Fixture}, *};
use crate::families::ling33::experts::tests::class;
use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
use crate::shared::memory::{DeviceAllocation, TEST};
use cuteafd_core::{ModelAdmissionResponse, RemoteEngramAdmissionOutcome, RuntimeSample, SparkRuntimeInventory};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture as Library;
use cuteafd_loader_ling33::families::ling33::{launch::Bank, routed::{classes_for_layers, ep_tp, ActivationClass}, testing};
use cuteafd_transport::{expert::SparkWorld, worker_selection::{acknowledge_model_admission, receive_worker_selection, reject_worker_selection,
    WorkerIdentity, WorkerSelection}};
use std::{cell::Cell, io::{BufRead, BufReader, Read, Write}, net::{TcpListener, TcpStream}, sync::mpsc, time::{Duration, Instant}};

/// Longer than anything here takes; a test that would hang ends with an error instead.
const GUARD: Duration = Duration::from_secs(60);

fn addresses(sparks: usize) -> String {
    (1..=sparks).map(|n| format!("192.0.2.{n}:19441")).collect::<Vec<_>>().join(",")
}

type Code = fn(usize) -> &'static str;
const BPW4: Code = testing::expert_code_4bpw;
const BPW2: Code = testing::expert_code_2bpw;

fn on(cards: usize, sparks: usize, code: Code, flags: &[&str]) -> Result<Fixture> {
    Fixture::on(cards, code, &[&["--peers", &addresses(sparks)], flags].concat())
}

/// The Sparks' programs of both packages as the exporter writes them, where the build of `planned` has them.
fn export_sparks(planned: &Planned) -> Result<()> {
    let bank = planned.launch.bank.fitq().unwrap();
    let (groups, halves) = ep_tp(bank.sparks)?;
    for rank in 0..bank.sparks {
        for held in ActivationClass::ALL {
            for capacity in bank.programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(routed::GEOMETRY), bank.rows)? {
                let mut record = slot_export_manifest(held.geometry(), halves, groups, class(bank.routed), bank.programs.slot_kernel(capacity),
                    Default::default(), [12, 1], "bf16", capacity);
                // The fixture writes every gated activation as plain SiLU.
                if held == ActivationClass::Clamp10 { record["activation"] = "silu_post_clamp".into(); }
                let directory = bank.spark_dir(held, rank).join(bank.programs.export(capacity));
                std::fs::create_dir_all(&directory)?;
                std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&record)?)?;
            }
        }
    }
    Ok(())
}

/// The admission of the plan's Sparks, with their programs installed here or, as on a coordinator's build, only there.
fn admitted(planned: &mut Planned, peers: &[SocketAddr], installed: bool) -> Result<SparkAdmission> {
    if installed { export_sparks(planned)?; }
    let Bank::Fitq(bank) = &mut planned.launch.bank else { unreachable!() };
    bank.sparks_installed = installed;
    let admission = planned.admit_sparks(peers)?.context("no admission")?;
    ensure!(admission.execution_owners_are_upper_bounds() != installed, "the admission of installed programs is exact");
    Ok(admission)
}

/// A test of its own for each layout and way to load, so that they run at the same time. Each has a package of its own, where
/// the Sparks' programs are written.
macro_rules! layouts {
    ($($name:ident: $cards:literal, $sparks:literal, $code:ident, $flags:expr, $pushed:literal;)*) => { $(
        #[test]
        fn $name() -> Result<()> { is_planned_and_admitted($cards, $sparks, $code, &$flags, $pushed) }
    )* };
}

// One Spark has room for the experts of the 2 bpw package only, and two cards hold all of those unless told otherwise.
layouts! {
    one_card_and_one_spark_mounted: 1, 1, BPW2, [], false;
    one_card_and_one_spark_pushed: 1, 1, BPW2, [], true;
    one_card_and_two_sparks_mounted: 1, 2, BPW4, [], false;
    one_card_and_two_sparks_pushed: 1, 2, BPW4, [], true;
    one_card_and_four_sparks_mounted: 1, 4, BPW4, [], false;
    one_card_and_four_sparks_pushed: 1, 4, BPW4, [], true;
    two_cards_and_one_spark_mounted: 2, 1, BPW2, ["--rtx-expert-layers", "40"], false;
    two_cards_and_one_spark_pushed: 2, 1, BPW2, ["--rtx-expert-layers", "40"], true;
    two_cards_and_two_sparks_mounted: 2, 2, BPW4, [], false;
    two_cards_and_two_sparks_pushed: 2, 2, BPW4, [], true;
    two_cards_and_four_sparks_mounted: 2, 4, BPW4, [], false;
    two_cards_and_four_sparks_pushed: 2, 4, BPW4, [], true;
}

/// The plan gives the cards the layers from 4 upwards and the Sparks the rest, and the admission asks every Spark for exactly
/// what the plan charged it.
fn is_planned_and_admitted(cards: usize, sparks: usize, code: Code, flags: &[&str], pushed: bool) -> Result<()> {
    let case = format!("{cards} cards, {sparks} Sparks, {}", if pushed { "pushed" } else { "mounted" });
    let fixture = on(cards, sparks, code, flags)?;
    if pushed { fixture.in_sparknest(true)?; }
    let mut planned = fixture.planned().with_context(|| case.clone())?;
    let receivers = match &planned.transfer { None => 0, Some(Transfer::Single(_)) => 1, Some(Transfer::Pair(_)) => 2 };
    assert_eq!((planned.launch.bank.sparks(), receivers), (sparks, if pushed { cards } else { 0 }), "{case}");
    let (held, remote) = (planned.on_cards(), planned.on_sparks());
    assert_eq!(held.iter().chain(&remote).copied().collect::<Vec<_>>(), (4..72).collect::<Vec<_>>(), "{case}");
    assert!(!remote.is_empty() && planned.inputs.links.len() == 1, "{case}: {} layers on the cards", held.len());
    // A push has its receiver on every Spark, and a mounted package what the serving owners cover.
    assert!(planned.inputs.spark_experts[held.len()].iter().all(|charge| (charge.load > 0) == pushed), "{case}");

    let classes = classes_for_layers(&planned.launch.catalog.cfg, &remote);
    let model = planned.spark_model()?;
    assert_eq!(model.capacity() as usize, planned.launch.shape.most_rows(), "{case}");
    let budgets = budget::available(&planned.admitted.solved, "spark", sparks)?;
    for installed in [true, false] {
        let admission = admitted(&mut planned, &fixture.args.peers, installed).with_context(|| case.clone())?;
        let (layers, assignments) = admission.admitted();
        assert_eq!((layers, assignments.len()), (remote.clone(), sparks), "{case}");
        let owners = admission.execution_owners().context("the admission keeps no workspace")?;
        for (rank, assignment) in assignments.iter().enumerate() {
            let workspace = planned.launch.bank.fitq().unwrap().spark_workspace_for(rank, &model.executions, &classes)?;
            assert_eq!((assignment.rank as usize, owners[rank]), (rank, workspace), "{case}, Spark {rank}");
            let charge = &planned.inputs.spark_experts[held.len()][rank];
            assert_eq!(charge.experts, assignment.resident_bytes, "{case}, Spark {rank}");
            let io = assignment.io;
            assert!(io.intake > 0 && workspace.device_bytes >= io.intake);
            assert_eq!(charge.owners, workspace.device_bytes + workspace.pinned_bytes
                + io.host_exchange + io.row_indices + io.mapped_rings + io.endpoint_staging, "{case}, Spark {rank}");
            let serve = assignment.resident_bytes + assignment.io.serve_owners(owners[rank])?;
            assert!(assignment.resident_bytes > 0 && serve <= budgets[rank] as u64, "{case}, Spark {rank}: {serve} of {}", budgets[rank]);
            // Within each EP group, TP peers hold identical resident bytes; different EP groups
            // can differ when interleaved even/odd experts carry different bitrates (#1505).
            let tp = cuteafd_core::tp_units::fitq_spark_split(sparks, 1280)?.tp;
            let group_lead = (rank / tp) * tp;
            assert_eq!(assignment.resident_bytes, assignments[group_lead].resident_bytes, "{case}, Spark {rank}");
        }
        if installed {
            println!("{case}: {} layers on the cards, {} on the Sparks, {:.1} GiB of experts and {:.2} GiB of workspace a Spark, budget {:.1} GiB",
                held.len(), remote.len(), assignments[0].resident_bytes as f64 / (1u64 << 30) as f64,
                owners[0].total().unwrap_or(0) as f64 / (1u64 << 30) as f64, budgets[0] as f64 / (1u64 << 30) as f64);
        }
    }
    Ok(())
}

/// The first start with Sparks is one card and two Sparks. With the 4 bpw package the card takes what it has room for and
/// the Sparks hold layers of both packages; with the 2 bpw package they can hold every layer. Mounted and pushed.
#[test]
fn one_card_and_two_sparks_hold_layers_of_both_packages() -> Result<()> {
    let both = [ActivationClass::Unclamped, ActivationClass::Clamp10];
    for (code, flags, all) in [(BPW4, &[][..], false), (BPW2, &["--rtx-expert-layers", "0"], true)] {
        let mut plans = Vec::new();
        for pushed in [false, true] {
            let fixture = on(1, 2, code, flags)?;
            if pushed { fixture.in_sparknest(true)?; }
            let mut planned = fixture.planned()?;
            let (held, remote) = (planned.on_cards(), planned.on_sparks());
            assert_eq!((held.is_empty(), remote.last()), (all, Some(&71)));
            assert_eq!(classes_for_layers(&planned.launch.catalog.cfg, &remote), both);
            assert_eq!(matches!(planned.transfer, Some(Transfer::Single(_))), pushed);
            let admission = admitted(&mut planned, &fixture.args.peers, true)?;
            let (layers, assignments) = admission.admitted();
            assert_eq!((layers, assignments.len()), (remote.clone(), 2));
            // A half of every expert of these layers each.
            assert_eq!(assignments[0].resident_bytes, assignments[1].resident_bytes);
            assert_eq!(assignments[0].slices.len(), remote.len());
            plans.push((held, planned.admitted.solved.pool_tokens, assignments[0].resident_bytes));
        }
        // The push changes how the weights arrive and nothing of where they are.
        assert_eq!(plans[0], plans[1]);
    }
    Ok(())
}

/// Where the Sparks' packages change, on two cards, which have room for 60 layers of the 2 bpw package: the last plain
/// layer with the clamped ones needs both packages, the clamped ones alone need one, and less workspace.
#[test]
fn sparks_with_the_clamped_layers_alone_bind_one_package() -> Result<()> {
    let both = [ActivationClass::Unclamped, ActivationClass::Clamp10];
    let mut bytes = Vec::new();
    for (on_cards, classes) in [(59, &both[..]), (60, &both[1..])] {
        let fixture = on(2, 2, BPW2, &["--rtx-expert-layers", &on_cards.to_string()])?;
        let mut planned = fixture.planned().with_context(|| format!("{on_cards} layers on the cards"))?;
        assert_eq!((planned.on_cards(), planned.on_sparks()), ((4..4 + on_cards).collect(), (4 + on_cards..72).collect()));
        assert_eq!(classes_for_layers(&planned.launch.catalog.cfg, &planned.on_sparks()), classes, "{on_cards} layers on the cards");
        let admission = admitted(&mut planned, &fixture.args.peers, true)?;
        let owners = admission.execution_owners().context("the admission keeps no workspace")?;
        bytes.push((owners[0].total().context("overflow")?, admission.admitted().1[0].resident_bytes));
    }
    assert!(bytes[0].0 > bytes[1].0 && bytes[0].1 > bytes[1].1, "{bytes:?}");
    Ok(())
}

/// A Spark with too little memory: the plan gives the cards more layers while it can, and is refused with the Spark's
/// name and a remedy when it can't. An admission is never larger than the budget of its Spark.
#[test]
fn a_spark_with_too_little_memory_holds_less_or_is_refused() -> Result<()> {
    let uneven = |fixture: &Fixture, bytes: u64| Machine { sparks: vec![115 << 30, bytes], ..machine(&fixture.args) };
    let one = on(1, 2, BPW4, &[])?;
    let error = format!("{:#}", one.planned_on(uneven(&one, 4 << 30)).err().context("planned with a Spark of 4 GiB")?);
    assert!(error.contains("Ling-3.3 does not fit") && error.contains("spark1 lacks") && error.contains("Use more Sparks (up to 8)"), "{error}");

    // Halves are equal, so the smaller Spark decides: the cards take more layers if they have the room.
    let two = on(2, 2, BPW4, &[])?;
    let even = two.planned()?.on_cards().len();
    match two.planned_on(uneven(&two, 30 << 30)) {
        Ok(less) => {
            println!("a Spark of 30 GiB: {} layers on two cards, {even} with 115 GiB", less.on_cards().len());
            assert!(less.on_cards().len() > even);
        }
        Err(error) => {
            println!("a Spark of 30 GiB beside two cards is refused: {error:#}");
            assert!(format!("{error:#}").contains("spark1 lacks"), "{error:#}");
        }
    }

    let planned = one.planned()?;
    export_sparks(&planned)?;
    let working = SparkWorkingSet { rtx_layers: planned.on_cards(), spark_layers: planned.on_sparks(), spark_ranks: 2, prefill_lanes: 1 };
    let launch = &planned.launch;
    let error = experts::admit_sparks(&launch.view, &launch.catalog.cfg, launch.bank.fitq().unwrap(), &working, planned.spark_model()?, &[110 << 30, 4 << 30])
        .err().context("admitted on 4 GiB")?;
    assert!(format!("{error:#}").contains("rank 1"), "{error:#}");
    Ok(())
}

/// Sparks that a launch names and the plan has no layer for are not asked for anything, and layers without Sparks are
/// refused by name.
#[test]
fn sparks_without_a_layer_are_not_admitted() -> Result<()> {
    let fixture = on(2, 2, BPW2, &["--rtx-expert-layers", "all"])?;
    let planned = fixture.planned()?;
    assert_eq!((planned.launch.bank.sparks(), planned.on_sparks()), (0, Vec::new()), "two cards hold the 2 bpw package");
    assert!(planned.admit_sparks(&fixture.args.peers)?.is_none());
    let with = on(1, 2, BPW4, &[])?.planned()?;
    let error = with.admit_sparks(&[]).err().context("admitted no Sparks")?.to_string();
    assert!(error.contains("to Sparks that this launch does not have"), "{error}");
    Ok(())
}

/// Listeners where the workers of a launch would be.
struct Workers {
    listeners: Vec<TcpListener>,
    peers: Vec<SocketAddr>,
}

impl Workers {
    fn bind(sparks: usize) -> Result<Self> {
        let listeners = (0..sparks).map(|_| TcpListener::bind("127.0.0.1:0")).collect::<std::io::Result<Vec<_>>>()?;
        let peers = listeners.iter().map(TcpListener::local_addr).collect::<std::io::Result<_>>()?;
        Ok(Self { listeners, peers })
    }
}

fn accept(listener: &TcpListener) -> Result<TcpStream> {
    listener.set_nonblocking(true)?;
    let until = Instant::now() + GUARD;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                stream.set_read_timeout(Some(GUARD))?;
                return Ok(stream);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => std::thread::sleep(Duration::from_millis(5)),
            Err(error) => return Err(error.into()),
        }
    }
}

/// What a worker does with the coordinator's request: it takes it only if its own copy of the package gives the same
/// identity.
fn requested(listener: &TcpListener, rank: usize, world: usize, own: &CheckpointView) -> Result<(TcpStream, WorkerSelection)> {
    let mut stream = accept(listener)?;
    let selection = receive_worker_selection(&stream, rank, GUARD)?;
    let identity = WorkerIdentity::from_view(own, routed::GEOMETRY, SparkWorld::canonical(world)?)?;
    if let Err(error) = selection.validate_for(&identity) {
        reject_worker_selection(&mut stream, &error)?;
        return Err(error);
    }
    Ok((stream, selection))
}

/// Whether writing failed because the coordinator has closed its end.
fn hung_up(error: &anyhow::Error) -> bool {
    // A frame's writer reports the socket's error as its own.
    error.chain().filter_map(|cause| cause.downcast_ref::<std::io::Error>().map(std::io::Error::kind)
        .or_else(|| cause.downcast_ref::<serde_json::Error>().and_then(serde_json::Error::io_error_kind)))
        .any(|kind| matches!(kind, std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe))
}

/// Whether the coordinator has closed its end.
fn closed(stream: &mut TcpStream) -> bool {
    match stream.read(&mut [0u8]) {
        Ok(0) => true,
        Err(error) => matches!(error.kind(), std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe),
        Ok(_) => false,
    }
}

/// What Spark `rank` reports once it has loaded what `admission` asks of it.
fn report(admission: &SparkAdmission, rank: usize) -> Result<ModelAdmissionResponse> {
    let (_, assignments) = admission.admitted();
    let (assignment, workspace) = (&assignments[rank], admission.execution_owners().context("no workspace")?[rank]);
    Ok(ModelAdmissionResponse {
        rank: rank as u32,
        resident_bytes: assignment.resident_bytes,
        slices: assignment.slices.clone(),
        runtime: SparkRuntimeInventory {
            detail: Default::default(),
            sample: RuntimeSample { device: 0, total_bytes: 121 << 30, free_bytes: 100 << 30, context_bytes: 1 << 30, module_bytes: 0, sms: 48,
                arch: "sm_121".into(), driver: "test".into() },
            workspace_bytes: workspace.device_bytes,
            pinned_workspace_bytes: workspace.pinned_bytes,
        },
        mapped_ring_bytes: assignment.io.mapped_rings,
        host_exchange_bytes: assignment.io.host_exchange,
        row_indices_bytes: assignment.io.row_indices,
        remote_engram: RemoteEngramAdmissionOutcome::NotRequested,
    })
}

/// A launch on one card with two Sparks, their admission, and what each of them would report.
struct Start {
    fixture: Fixture,
    planned: Planned,
    reports: Vec<ModelAdmissionResponse>,
}

impl Start {
    fn new() -> Result<Self> {
        let fixture = on(1, 2, BPW4, &[])?;
        let mut planned = fixture.planned()?;
        let admission = admitted(&mut planned, &fixture.args.peers, true)?;
        let reports = (0..2).map(|rank| report(&admission, rank)).collect::<Result<_>>()?;
        Ok(Self { fixture, planned, reports })
    }

    fn admission(&self) -> Result<SparkAdmission> { self.planned.admit_sparks(&self.fixture.args.peers)?.context("no admission") }

    /// A worker that loads and reports as planned, and then waits for the coordinator to close.
    fn good(&self, listener: &TcpListener, rank: usize) -> Result<bool> {
        let (mut stream, selection) = requested(listener, rank, 2, &self.fixture.view()?)?;
        ensure!(selection.layers() == self.planned.on_sparks(), "Spark {rank} is asked for layers {:?}", selection.layers());
        // A coordinator that has given up may be gone before this report is written.
        match acknowledge_model_admission(&mut stream, rank, &selection, Some(&self.reports[rank])) {
            Ok(()) => Ok(closed(&mut stream)),
            Err(error) if hung_up(&error) => Ok(true),
            Err(error) => Err(error),
        }
    }
}

/// A device of the CPU stand-in, for what a card would have loaded.
struct Card {
    fixture: Library,
    library: NativeLibrary,
}

impl Card {
    fn new() -> Result<Self> {
        let fixture = Library::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        Ok(Self { fixture, library })
    }

    fn load(&self) -> Result<DeviceAllocation<'_>> { DeviceAllocation::new(&self.library, 1 << 20, TEST) }

    fn holds(&self, address: usize) -> Result<bool> { Ok(self.fixture.device_extent(&self.library, address)?.is_some()) }
}

/// Both Sparks load and report what was planned while the card loads: the card's weights are handed on.
#[test]
fn the_card_loads_while_both_sparks_load_and_report() -> Result<()> {
    let (start, workers, card) = (Start::new()?, Workers::bind(2)?, Card::new()?);
    std::thread::scope(|scope| {
        let sparks = workers.listeners.iter().enumerate().map(|(rank, listener)| { let start = &start; scope.spawn(move || start.good(listener, rank)) })
            .collect::<Vec<_>>();
        let loaded = mounted_with_sparks(Some(start.admission()?), &workers.peers, || card.load())?;
        assert!(card.holds(loaded.buffer.ptr as usize)?);
        drop(loaded);
        for spark in sparks { spark.join().expect("a worker")?; }
        Ok(())
    })
}

/// A Spark that nobody answers for ends the start before the card loads. The message names it and says what is loaded.
#[test]
fn a_spark_that_cannot_be_reached_ends_the_start_before_the_card_loads() -> Result<()> {
    for sparks in [1, 2] {
        let fixture = on(1, sparks, if sparks == 1 { BPW2 } else { BPW4 }, &[])?;
        let mut planned = fixture.planned()?;
        let mut workers = Workers::bind(sparks)?;
        // The last Spark's port is closed again: nothing listens there.
        let gone = workers.peers[sparks - 1];
        drop(workers.listeners.pop());
        let ran = Cell::new(false);
        let admission = admitted(&mut planned, &fixture.args.peers, false)?;
        let error = mounted_with_sparks(Some(admission), &workers.peers, || { ran.set(true); Ok(()) }).err().context("started without a Spark")?;
        let error = format!("{error:#}");
        assert!(!ran.get() && error.contains(&gone.to_string()) && error.contains("The cards have not started loading the text model"), "{error}");
        assert!(error.contains("no Spark goes on loading for this start"), "{error}");
        // The Spark that was reached got no request, so it has nothing to load. The Sparks are connected at the same time, and
        // the one that refuses ends the others' attempts: the first may not have been connected at all. The start has ended,
        // so no connection comes later.
        if let Some(listener) = workers.listeners.first() {
            listener.set_nonblocking(true)?;
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(GUARD))?;
                    assert!(closed(&mut stream), "the first Spark got a request");
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}

/// Runs a start in which Spark 1 answers with `second`, and the card loads when `load` says so. Returns the error, and
/// whether the first Spark, which did everything right, saw the coordinator close.
fn failed_start(start: &Start, second: impl FnOnce(&TcpListener) -> Result<()> + Send, card: &Card, fail_card: bool) -> Result<(String, Result<bool>)> {
    let workers = Workers::bind(2)?;
    let address = Cell::new(0);
    let (error, first) = std::thread::scope(|scope| -> Result<_> {
        let first = scope.spawn(|| start.good(&workers.listeners[0], 0));
        let other = scope.spawn(|| second(&workers.listeners[1]));
        let outcome = mounted_with_sparks(Some(start.admission()?), &workers.peers, || {
            let loaded = card.load()?;
            address.set(loaded.buffer.ptr as usize);
            ensure!(!fail_card, "the card's shard is unreadable");
            Ok(loaded)
        });
        let error = format!("{:#}", outcome.err().context("the start went through")?);
        other.join().expect("the second worker")?;
        Ok((error, first.join().expect("the first worker")))
    })?;
    assert!(address.get() != 0 && !card.holds(address.get())?, "the card keeps what it loaded: {error}");
    Ok((error, first))
}

/// A worker of another build answers with another version of the admission: refused by name, the card's weights are
/// released and the other Spark's request is closed.
#[test]
fn a_worker_of_another_version_is_refused_and_nothing_stays_on_the_card() -> Result<()> {
    let (start, card) = (Start::new()?, Card::new()?);
    let older = |listener: &TcpListener| -> Result<()> {
        let mut stream = accept(listener)?;
        let mut line = String::new();
        BufReader::new(stream.try_clone()?).read_line(&mut line)?;
        let mut frame: serde_json::Value = serde_json::from_str(&line)?;
        let version = frame["selection"]["version"].as_u64().context("the request has no version")?;
        frame["selection"]["version"] = (version - 1).into();
        frame["message"] = "worker_selection_ready".into();
        stream.write_all(format!("{frame}\n").as_bytes())?;
        ensure!(closed(&mut stream), "the coordinator kept the older worker's request open");
        Ok(())
    };
    let (error, first) = failed_start(&start, older, &card, false)?;
    assert!(error.contains("rebuild coordinator and workers together") && error.contains("The cards are released"), "{error}");
    assert!(first?, "the first Spark's request stayed open");
    Ok(())
}

/// A worker whose own copy is another package refuses the request, and one that fails while it loads says why.
#[test]
fn a_worker_that_refuses_or_fails_while_loading_ends_the_start() -> Result<()> {
    let (start, card) = (Start::new()?, Card::new()?);
    let other = on(1, 2, BPW2, &[])?;
    let another_package = |listener: &TcpListener| -> Result<()> {
        ensure!(requested(listener, 1, 2, &other.view()?).is_err(), "a worker with another package took the request");
        Ok(())
    };
    let (error, first) = failed_start(&start, another_package, &card, false)?;
    assert!(error.contains("identity mismatch") && error.contains("The cards are released"), "{error}");
    assert!(first?, "the first Spark's request stayed open");

    let out_of_memory = |listener: &TcpListener| -> Result<()> {
        let (mut stream, _) = requested(listener, 1, 2, &start.fixture.view()?)?;
        reject_worker_selection(&mut stream, &anyhow::anyhow!("out of memory in layer 64"))?;
        ensure!(closed(&mut stream), "the coordinator kept the failed worker's request open");
        Ok(())
    };
    let (error, first) = failed_start(&start, out_of_memory, &card, false)?;
    assert!(error.contains("out of memory in layer 64") && error.contains("one that was ready keeps its layers until it is stopped (./stop.sh)"), "{error}");
    assert!(first?, "the first Spark's request stayed open");
    Ok(())
}

/// The card fails while the Sparks load: nobody waits for them, and both see their request closed.
#[test]
fn a_card_that_fails_while_the_sparks_load_closes_their_requests() -> Result<()> {
    let (start, card) = (Start::new()?, Card::new()?);
    let (told, hears) = mpsc::channel();
    let slow = |listener: &TcpListener| -> Result<()> {
        // Still loading: it has taken the request and answers nothing.
        let (mut stream, _) = requested(listener, 1, 2, &start.fixture.view()?)?;
        told.send(closed(&mut stream)).map_err(|_| anyhow::anyhow!("nobody listens"))
    };
    let workers = Workers::bind(2)?;
    let error = std::thread::scope(|scope| -> Result<_> {
        let first = scope.spawn(|| -> Result<bool> {
            let (mut stream, _) = requested(&workers.listeners[0], 0, 2, &start.fixture.view()?)?;
            Ok(closed(&mut stream))
        });
        let second = scope.spawn(|| slow(&workers.listeners[1]));
        let outcome = mounted_with_sparks(Some(start.admission()?), &workers.peers, || -> Result<()> {
            let loaded = card.load()?;
            anyhow::bail!("the card's shard at {:p} is unreadable", loaded.buffer.ptr)
        });
        assert!(first.join().expect("the first worker")?, "the first Spark's request stayed open");
        second.join().expect("the second worker")?;
        Ok(format!("{:#}", outcome.err().context("the start went through")?))
    })?;
    assert!(hears.recv_timeout(GUARD)?, "the second Spark's request stayed open");
    assert!(error.contains("is unreadable") && error.contains("The cards are released"), "{error}");
    Ok(())
}
