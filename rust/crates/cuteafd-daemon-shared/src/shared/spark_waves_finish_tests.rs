//! When card and Sparks were done, as the real worker finds out (#1667). The test plays the card's stream and the
//! Sparks. A loaded machine can take the worker off its core at any time, which must cost a time and never the order.
use super::*;
use crate::shared::experts::cache::{finish::Told, WaveRouteObserver};
use cuteafd_core::expert_balance::{Finish, Observation};

const MS: Duration = Duration::from_millis(1);

struct Engine<'a> { world: &'a World, jobs: mpsc::Sender<Command>, uses: Vec<u32> }

impl Engine<'_> {
    /// The card hands wave `sequence` over; its slot's previous wave is consumed.
    fn send(&mut self, sequence: u32, wave: Option<DecodeWave>) -> usize {
        let slot = sequence.wrapping_sub(1) as usize % self.uses.len();
        self.world.store(Counter::Consumed(slot), self.uses[slot]);
        if let Some(wave) = wave { self.world.decode.lock().unwrap().insert(sequence, wave); }
        self.world.store(Counter::Staged(slot), sequence);
        self.jobs.send(Command::Wave(job(sequence, slot, self.uses[slot]))).unwrap();
        self.uses[slot] += 1;
        while !self.world.posted.lock().unwrap().iter().any(|posted| posted.0 == sequence) { std::thread::yield_now(); }
        slot
    }
    fn card_done(&self, sequence: u32, slot: usize, card: usize) { self.world.store(Counter::CardDone { slot, card }, sequence); }
    fn hold(&self, hold: bool) { self.world.hold.store(hold, Ordering::Release); }
    fn count(&self) -> usize { self.world.finished.lock().unwrap().len() }
    /// The `count`th observation.
    fn finished(&self, count: usize) -> Finished {
        let started = Instant::now();
        while self.count() < count {
            assert!(started.elapsed() < HANG, "observation {count} never came");
            std::thread::yield_now();
        }
        self.world.finished.lock().unwrap()[count - 1]
    }
}

/// Runs `engine` against the worker, which it leaves by closing the channel, and returns the worker's result.
fn with_worker(world: Arc<World>, engine: impl FnOnce(&mut Engine)) -> (Result<Stop>, Vec<Finished>) {
    let (jobs, inbox) = mpsc::channel();
    let result = std::thread::scope(|scope| {
        let mut backend = Fake { world: world.clone(), last: 0 };
        let worker = scope.spawn(move || run_worker(&mut backend, &inbox, HANG, false));
        let mut driver = Engine { world: &world, jobs, uses: vec![0; world.slots] };
        engine(&mut driver);
        drop(driver);
        worker.join().unwrap().0
    });
    let finished = std::mem::take(&mut *world.finished.lock().unwrap());
    (result, finished)
}

fn wave(card_experts: usize, spark_experts: usize) -> Option<DecodeWave> {
    Some(DecodeWave { layer: 0, rows: 1, card_experts, spark_experts, cards: 1 })
}

/// Every wave is a step's last one: nothing is queued behind it, so the worker goes to sleep after the landing.
#[test]
fn the_side_that_is_last_is_told_also_in_the_last_layer() {
    let mut known = [0; 2];
    let (result, _) = with_worker(World::new(2), |engine| {
        for sequence in 1..=40 {
            let card_last = sequence % 2 == 0;
            engine.hold(true);
            let slot = engine.send(sequence, wave(3, 4));
            if !card_last { engine.card_done(sequence, slot, 0); }
            std::thread::sleep(3 * MS);
            engine.hold(false);
            wait(engine.world, Counter::Landed, sequence).unwrap();
            if card_last {
                std::thread::sleep(MS / 4);
                engine.card_done(sequence, slot, 0);
            }
            let closed = engine.finished(sequence as usize);
            match closed.wave.finish {
                Finish::Both { card_ns, spark_ns } if closed.told != Told::Tied => {
                    assert_eq!(card_ns > spark_ns, card_last, "wave {sequence}: card {card_ns}, Sparks {spark_ns}");
                    assert!(spark_ns > 2_000_000);
                    known[usize::from(card_last)] += 1;
                }
                // Overdue: the test itself was off its core before it let the card finish.
                _ => assert!(matches!(closed.told, Told::Tied | Told::Unordered | Told::Overdue), "{closed:?}"),
            }
        }
    });
    result.unwrap();
    eprintln!("known of 20 each: Sparks last {}, card last {}", known[0], known[1]);
    assert!(known[0] > 0 && known[1] > 0, "{known:?}");
}

/// After a step's last landing the worker looks without a sleep, then with sleeps, and not at all once the card is done.
#[test]
fn the_worker_lingers_for_the_last_card_and_then_sleeps() {
    let (mut lingering, mut sleeping, mut done) = (0, usize::MAX, usize::MAX);
    let (result, _) = with_worker(World::new(2), |engine| {
        let looks = |engine: &Engine, after: Duration, long: Duration| {
            let spin = |time: Duration| { let from = Instant::now(); while from.elapsed() < time { std::hint::spin_loop(); } };
            spin(after);
            let before = engine.world.looks.load(Ordering::Relaxed);
            spin(long);
            engine.world.looks.load(Ordering::Relaxed) - before
        };
        let us = Duration::from_micros;
        // The best of many: a loaded machine can disturb any one.
        for sequence in 1..=2_000 {
            let slot = engine.send(sequence, wave(3, 4));
            wait(engine.world, Counter::Landed, sequence).unwrap();
            lingering = lingering.max(looks(engine, us(50), us(100)));
            sleeping = sleeping.min(looks(engine, us(300), us(500)));
            engine.card_done(sequence, slot, 0);
            engine.finished(sequence as usize);
            done = done.min(looks(engine, us(200), us(200)));
            if lingering > 20 && sleeping <= 50 && done == 0 { break; }
        }
    });
    result.unwrap();
    eprintln!("looks: lingering {lingering} in 100 us, sleeping {sleeping} in 500 us, done {done}");
    // Sleeps of 10 us allow at most 10 looks in 100 us.
    assert!(lingering > 20 && sleeping <= 50 && done == 0);
}

#[test]
fn a_worker_off_its_core_while_both_finish_reports_no_order() {
    let (result, finished) = with_worker(World::new(1), |engine| {
        engine.hold(true);
        engine.send(1, wave(3, 4));
        std::thread::sleep(MS);
        engine.world.stall_ms.store(30, Ordering::Release);
        while engine.world.stall_ms.load(Ordering::Acquire) != 0 { std::thread::yield_now(); }
        engine.card_done(1, 0, 0);
        engine.hold(false);
        engine.finished(1);
    });
    result.unwrap();
    assert_eq!((finished[0].wave.finish, finished[0].told), (Finish::Missing, Told::Unordered));
}

/// The card was done before the worker even posted the wave, and the worker was off its core while a card that was last
/// finished: the times are only bounds, the order is certain.
#[test]
fn a_late_worker_still_tells_a_certain_order() {
    let mut bounded = [0; 2];
    let (result, _) = with_worker(World::new(2), |engine| {
        // A loaded machine can spoil a round, but no round may tell a wrong order.
        for round in 0..200 {
            let first = round * 4 + 1;
            engine.hold(true);
            let slot = (first as usize - 1) % 2;
            engine.card_done(first, slot, 0);
            engine.send(first, wave(3, 4));
            std::thread::sleep(2 * MS);
            engine.hold(false);
            let early = engine.finished(2 * round as usize + 1);
            let slot = engine.send(first + 1, wave(3, 4));
            wait(engine.world, Counter::Landed, first + 1).unwrap();
            // Another wave is out, in whose poll the worker loses its core.
            engine.hold(true);
            engine.send(first + 2, None);
            engine.world.stall_ms.store(20, Ordering::Release);
            while engine.world.stall_ms.load(Ordering::Acquire) != 0 { std::thread::yield_now(); }
            engine.card_done(first + 1, slot, 0);
            let late = engine.finished(2 * round as usize + 2);
            engine.hold(false);
            engine.send(first + 3, None);
            wait(engine.world, Counter::Landed, first + 3).unwrap();
            for (closed, card_last) in [(early, false), (late, true)] {
                match closed.wave.finish {
                    Finish::Both { card_ns, spark_ns } if card_ns != spark_ns => assert_eq!(card_ns > spark_ns, card_last, "{closed:?}"),
                    _ => {}
                }
                bounded[usize::from(card_last)] += usize::from(closed.told == Told::Bounded);
            }
            if bounded[0] > 0 && bounded[1] > 0 { break; }
        }
    });
    result.unwrap();
    assert!(bounded[0] > 0 && bounded[1] > 0, "{bounded:?}");
}

/// The worker loses its core between publishing the landing and reading the clock.
#[test]
fn a_worker_off_its_core_after_a_publication_tells_no_wrong_time_or_order() {
    let (mut sparks_last, mut unordered) = (0, 0);
    let (result, _) = with_worker(World::new(1), |engine| {
        // A loaded machine can spoil a round, but no round may tell a wrong order or a time after the landing.
        for round in 0..200 {
            let sequence = 2 * round + 1;
            let started = Instant::now();
            engine.hold(true);
            engine.send(sequence, wave(3, 4));
            engine.card_done(sequence, 0, 0);
            std::thread::sleep(2 * MS);
            engine.world.publish_ms.store(20, Ordering::Release);
            engine.hold(false);
            wait(engine.world, Counter::Landed, sequence).unwrap();
            let visible = started.elapsed().as_nanos() as u64;
            let closed = engine.finished(sequence as usize);
            if let Finish::Both { card_ns, spark_ns } = closed.wave.finish {
                assert!(card_ns <= spark_ns && (closed.told == Told::Tied || spark_ns <= visible), "visible after {visible}: {closed:?}");
            }
            sparks_last += usize::from(closed.told == Told::Bounded);

            engine.hold(true);
            engine.send(sequence + 1, wave(3, 4));
            std::thread::sleep(2 * MS);
            engine.world.publish_ms.store(20, Ordering::Release);
            engine.hold(false);
            wait(engine.world, Counter::Landed, sequence + 1).unwrap();
            engine.card_done(sequence + 1, 0, 0);
            let closed = engine.finished(sequence as usize + 1);
            if let Finish::Both { card_ns, spark_ns } = closed.wave.finish { assert!(card_ns >= spark_ns, "{closed:?}"); }
            unordered += usize::from(closed.told == Told::Unordered);
            if sparks_last > 0 && unordered > 0 { break; }
        }
    });
    result.unwrap();
    assert!(sparks_last > 0 && unordered > 0, "Sparks last {sparks_last}, unordered {unordered}");
}

/// The slot's word still holds an older sequence, or gets it late, also across the wraparound.
#[test]
fn an_old_waves_word_is_never_taken_for_the_slots_new_wave() {
    for slots in [1, 2] {
        let world = World::new(slots);
        let first = u32::MAX - 4;
        world.store(Counter::Landed, first.wrapping_sub(1));
        for slot in 0..slots { world.store(Counter::CardDone { slot, card: 0 }, first.wrapping_sub(1)); }
        let (result, finished) = with_worker(world, |engine| {
            for index in 0..10usize {
                let sequence = first.wrapping_add(index as u32);
                // No Spark route: the card's word alone would close the wave.
                engine.hold(true);
                let slot = engine.send(sequence, wave(3, 0));
                engine.card_done(sequence.wrapping_sub(slots as u32), slot, 0);
                std::thread::sleep(2 * MS);
                assert_eq!(engine.count(), index, "wave {sequence} closed by an older word");
                let consumed = engine.world.load(Counter::Consumed(slot));
                engine.card_done(sequence, slot, 0);
                assert_eq!(engine.finished(index + 1).sequence, sequence);
                assert_eq!(engine.world.load(Counter::Consumed(slot)), consumed);
                engine.hold(false);
                wait(engine.world, Counter::Landed, sequence).unwrap();
            }
        });
        result.unwrap();
        for closed in finished {
            assert!(matches!(closed.wave.finish, Finish::Missing | Finish::NoSparkRoute { card_ns: 1_500_000.. }), "{closed:?}");
        }
    }
}

#[test]
fn with_two_cards_the_later_one_counts_and_one_alone_is_not_enough() {
    let (result, finished) = with_worker(World::new(1), |engine| {
        for (index, first) in [0, 1].into_iter().enumerate() {
            let sequence = index as u32 + 1;
            engine.hold(true);
            engine.send(sequence, Some(DecodeWave { cards: 2, ..wave(3, 0).unwrap() }));
            engine.card_done(sequence, 0, first);
            std::thread::sleep(2 * MS);
            assert_eq!(engine.count(), index);
            engine.card_done(sequence, 0, 1 - first);
            engine.finished(index + 1);
            engine.hold(false);
            wait(engine.world, Counter::Landed, sequence).unwrap();
        }
        // The second card's word never comes.
        engine.send(3, Some(DecodeWave { cards: 2, ..wave(3, 4).unwrap() }));
        engine.card_done(3, 0, 0);
        engine.finished(3);
    });
    result.unwrap();
    for closed in &finished[..2] {
        assert!(matches!(closed.wave.finish, Finish::Missing | Finish::NoSparkRoute { card_ns: 1_500_000.. }), "{closed:?}");
    }
    assert_eq!((finished[2].wave.finish, finished[2].told), (Finish::Missing, Told::Overdue));
}

/// Whatever ends the worker, a wave still open is reported without a time, and once. A wave that isn't watched
/// (prefill, or a link without an observer) is never reported.
#[test]
fn an_open_wave_ends_without_a_time_when_the_worker_does() {
    for end in ["cancel", "fault"] {
        let mut world = World::new(2);
        if end == "fault" { Arc::get_mut(&mut world).unwrap().fail_poll = Some(2); }
        let (result, finished) = with_worker(world, |engine| {
            engine.hold(true);
            engine.send(1, wave(3, 4));
            engine.send(2, wave(3, 4));
            if end == "cancel" { engine.jobs.send(Command::Cancel).unwrap(); } else { engine.hold(false); }
            engine.finished(2);
            // The released waits let the card run on.
            engine.card_done(1, 0, 0);
            engine.card_done(2, 1, 0);
        });
        assert_eq!(result.is_err(), end == "fault");
        assert_eq!(finished.iter().map(|closed| (closed.sequence, closed.wave.finish)).collect::<Vec<_>>(),
            [(1, Finish::Missing), (2, Finish::Missing)], "{end}");
    }
    let (result, finished) = with_worker(World::new(1), |engine| {
        let slot = engine.send(1, None);
        engine.card_done(1, slot, 0);
        wait(engine.world, Counter::Landed, 1).unwrap();
    });
    result.unwrap();
    assert!(finished.is_empty());
}

/// The cards' words lie on lines only cards write, and the block is as large as the plan says without them.
#[test]
fn the_cards_words_need_no_room_and_overlap_nothing() {
    use cuteafd_loader_placement::placement::{planner::Lifetime, SparkWaveOwners, SparkWaveStaging};
    for slots in 1..=4 {
        let mut counters = vec![Counter::Landed];
        counters.extend((0..MAX_INTAKE_RANKS).map(Counter::Arrived));
        counters.extend((0..slots).flat_map(|slot| [Counter::Staged(slot), Counter::Consumed(slot), Counter::ReplyFormat(slot)]));
        let lines = counters.iter().map(|counter| counter.offset(slots) / LINE).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(lines.len(), counters.len(), "one line per counter");
        counters.extend((0..slots).flat_map(|slot| (0..MAX_CARDS).map(move |card| Counter::CardDone { slot, card })));
        let offsets = counters.iter().map(|counter| counter.offset(slots)).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(offsets.len(), counters.len(), "one word per counter");
        assert!(offsets.iter().all(|offset| offset % 4 == 0 && offset + 4 <= Counter::words(slots) * LINE));
        for slot in 0..slots {
            for card in 0..MAX_CARDS {
                assert_eq!(Counter::CardDone { slot, card }.offset(slots) / LINE, Counter::Consumed(slot).offset(slots) / LINE);
            }
        }
        let owners = SparkWaveOwners { ranks: 2, waves: slots, pinned: 0, staging: SparkWaveStaging::Standalone { slot_bytes: 256 } };
        let planned = owners.allocations("link", Lifetime::TARGET).unwrap();
        let control = planned.iter().find(|owner| owner.id == "link.control").unwrap();
        assert_eq!(control.bytes, (Counter::words(slots) * LINE) as u64);
    }
}

/// The whole path on the real exchange: the card writes only for a link whose observer times the waves (`on`), and only
/// decode waves are reported, with the experts on either side. One that only counts (`static`) sees the same experts.
#[test]
fn only_an_observed_link_writes_and_only_decode_is_reported() -> Result<()> {
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};
    const ROWS: usize = 2;
    let _ = cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let (hidden, topk) = (geometry.hidden as usize, geometry.topk as usize);
    let (wire_row, reply_row) = (hidden * 2, geometry.reply_row_bytes().context("reply row")?);
    let fixture = Fixture::build_for_tests()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.immediate_copies(&library)?;
    fixture.configure_device_flags(&library, 0)?;
    let buffer = |bytes: Vec<u8>| -> Result<crate::shared::memory::DeviceAllocation<'_>> {
        let buffer = crate::shared::memory::DeviceAllocation::new(&library, bytes.len(), crate::shared::memory::TEST)?;
        library.copy_h2d(buffer.buffer, &bytes)?;
        Ok(buffer)
    };
    // Row 0 has expert 1 on the card, row 1 experts 2 and 3; expert 0 fills the rest and is on the Sparks.
    let ids: Vec<u32> = (0..ROWS * topk).map(|route| match route { 0 => 1, r if r == topk => 2, r if r == topk + 1 => 3, _ => 0 }).collect();
    let all = (1u32 << topk) - 1;
    let bytes = |words: &[u32]| words.iter().flat_map(|word| word.to_ne_bytes()).collect::<Vec<_>>();
    let (ids, weights) = (buffer(bytes(&ids))?, buffer(vec![0; ROWS * topk * 4])?);
    let (wire, masks) = (buffer(vec![0; ROWS * wire_row])?, buffer(bytes(&[all & !1, all & !3]))?);
    let stream = library.cuda_stream_create()?;
    let layout = RouteStaging::with_masks(ROWS, topk, wire_row)?;
    for (attached, observed) in [(false, false), (true, false), (true, true)] {
        let observer = WaveRouteObserver::new(vec![5, 9], geometry.experts as usize)?;
        let observer = Arc::new(if attached && !observed { observer.counting_only() } else { observer });
        if observed { observer.enable_prefill()?; }
        let finishes = observer.finish_times(8)?;
        assert!(observer.finish_times(8).is_err(), "one reader");
        let mut mock = test_support::MockExchange::new_observed(&library, 0, 2, ROWS, reply_row, topk, wire_row, true, false, None,
            attached.then(|| observer.clone()))?;
        for (sequence, kind) in [(1, ExpertV2SourceKind::Prefill), (2, ExpertV2SourceKind::Decode)] {
            let build: BuildRequest = Box::new(move |routes, wire| {
                let rows = (0..ROWS as u32).map(|row| ExpertProtocolV2RowDescriptor { row_id: row.into(), source_kind: kind,
                    source_request_id: 1, token_position: row.into(), route_offset: row * topk as u32, route_count: topk as u32 }).collect();
                let mut request = ExpertProtocolV2Request::new_bytes(sequence.into(), 1, 9, hidden as u32, ExpertV2Dtype::Bf16, rows, routes, wire)?;
                request.header.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                Ok(request)
            });
            let combined = single_reply_eligible(ROWS, kind);
            // SAFETY: live buffers of the layout's extents; the fixture copies at once.
            let ticket = unsafe { mock.waves.send_masked(ROWS, ROWS * reply_row, layout, [ids.buffer, weights.buffer, wire.buffer],
                masks.buffer, stream, combined, build)? };
            assert_eq!(ticket.is_timed(), observed);
            assert!(mock.waves.card_done(&ticket, MAX_CARDS, stream).is_err());
            let slot = ticket.slot();
            let words = mock.waves.words();
            let word = |card| words.load(Counter::CardDone { slot, card });
            assert_eq!((word(0), word(1)), (0, 0));
            // The fixture's stream waits for nothing, and a mock closed over an open wave ends the process's health.
            mock.wait_landed(&ticket)?;
            mock.waves.land(ticket, stream)?;
            assert_eq!((word(0), word(1)), (if observed { sequence } else { 0 }, 0));
            assert_eq!(words.load(Counter::Consumed(slot)), 0, "its neighbour stays as it was");
            mock.waves.consumed(slot, stream)?;
            assert_eq!((words.load(Counter::Consumed(slot)), word(0)), (1, if observed { sequence } else { 0 }));
        }
        if observed {
            let (_, wave) = finishes.recv_timeout(HANG)?;
            assert_eq!(Observation { finish: Finish::Missing, ..wave },
                Observation { layer: 1, rows: ROWS, card_experts: 3, spark_experts: 1, finish: Finish::Missing });
        }
        drop(mock);
        assert!(finishes.try_recv().is_err(), "prefill waves and unobserved links report nothing");
        // The decode wave alone, and of its experts those on the card too.
        assert_eq!([0, 1, 2, 3, 4].map(|expert| observer.buffered(9, expert)), if attached { [1, 1, 1, 1, 0] } else { [0; 5] });
        assert_eq!(observer.totals().2, u64::from(attached));
    }
    // SAFETY: created above; nothing uses it any more.
    unsafe { library.cuda_stream_destroy(stream) }
}

/// Behind any wait the word would tell when the Sparks were done.
#[test]
fn the_card_writes_before_every_wait_of_a_landing() {
    let source = include_str!("spark_waves.rs");
    let land = &source[source.find("    pub fn land(&mut self").unwrap()..];
    let write = land.find("self.card_done(&ticket, 0, stream)?").unwrap();
    assert!(write < land.find("self.pull(").unwrap() && write < land.find("cuda_stream_wait_value32").unwrap());
}

/// The cards' words share a line with `consumed`: a real card's 32-bit write must leave every other byte of it alone.
#[test]
#[ignore = "requires a CUDA GPU and CUTEAFD_PLANE_UPLOAD_LIBRARY"]
fn gpu_a_cards_word_leaves_the_rest_of_its_line_alone() -> Result<()> {
    // SAFETY: the opt-in path names the matching built native library.
    let library = unsafe { NativeLibrary::load(&library_path()?)? };
    let stream = crate::shared::spark_intake::WarmStream::new(&library)?;
    let mut control = HostAllocation::new(&library, Counter::words(2) * LINE, crate::shared::memory::TEST)?;
    control.bytes_mut().fill(0xa5);
    let words = Words { base: control.buffer.ptr as usize, slots: 2 };
    let mut expected = control.bytes().to_vec();
    for (index, (slot, card)) in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 0)].into_iter().enumerate() {
        let (counter, value) = (Counter::CardDone { slot, card }, u32::MAX - index as u32);
        // SAFETY: a word of the live mapped block, and a live stream that is synchronized below.
        unsafe {
            library.cuda_stream_write_value32(stream.raw(), words.ptr(counter), value)?;
            library.cuda_stream_synchronize(stream.raw())?;
        }
        expected[counter.offset(2)..][..4].copy_from_slice(&value.to_ne_bytes());
        ensure!(control.bytes() == expected, "the write for slot {slot}, card {card} changed other bytes");
    }
    stream.finish()
}
