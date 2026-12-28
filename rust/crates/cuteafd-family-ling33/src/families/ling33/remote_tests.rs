//! Experts with the Sparks, on the fixture: which calls the host sends, when their replies land, and what each GPU does
//! with one. Covers both [`Recorded`] scheduling checks and real [`crate::shared::spark_waves::Waves`]
//! GPUDirect `send_from` vs host-staged `send` equivalence on CPU.
use super::*;
use crate::families::ling33::{engine::{ExpertCall, StepHost}, host::{Call, Exchange, Job}};
use crate::shared::spark_waves::{
    test_support::{bind_reply_reduce, reply_reduce_manifest_entry, CapturedWave, MockExchange},
    IN_PLACE_MIN_BYTES,
};
use std::sync::Arc;

/// The experts of layer 1 are on the GPUs, those of 2 and 3 with the Sparks.
const REMOTE: &[usize] = &[2, 3];

fn with_sparks(gpus: usize, waves: usize) -> Setup { Setup { gpus, waves, plan: |_, planned| planned, marks: MARKS, sparks: REMOTE, kv: cuteafd_core::MlaKvLayout::Fp8 } }

/// What the link was asked since the last time.
fn exchanged(rig: &Rig<'_>) -> Vec<Exchange> {
    rig.backend.host().recorded.as_ref().map(|recorded| std::mem::take(&mut *recorded.borrow_mut())).unwrap_or_default()
}

/// A call and its reply, with `plane` (`Some(wire_ptr)` for prefill send, `None` for decode).
fn round(layer: usize, rows: usize, decode: bool, packed: bool, plane: Option<usize>) -> [Exchange; 2] {
    [
        Exchange { landed: false, layer, rows, decode, packed, request_plane: plane },
        Exchange { landed: true, layer, rows, decode, packed, request_plane: None },
    ]
}

fn rounds(units: &[usize], decode: bool, packed: bool, plane: Option<usize>) -> Vec<Exchange> {
    units.iter().flat_map(|&rows| REMOTE.iter().flat_map(move |&layer| round(layer, rows, decode, packed, plane))).collect()
}

/// On one GPU and on two, the first of which talks to the Sparks: every unit and every step sends each remote layer's rows
/// once, and has the reply before it sends the next layer's. Prefill selects its slot's registered `RequestPlane`;
/// decode stays host-staged (`None`). The layer on the GPUs never goes out.
#[test]
fn every_remote_layer_is_sent_once_and_lands_before_the_next() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 1), |mut rig| {
            {
                let host = rig.backend.host();
                assert!(host.on_card(1) && REMOTE.iter().all(|&layer| !host.on_card(layer)));
                assert_eq!(host.prefill_planes().len(), 1);
            }
            let slot0_wire = rig.address(1, Buf::Wire)?;
            let mut request = rig.request(0, 700)?;
            rig.prefill(&mut request, &text(600))?;
            assert_eq!(exchanged(&rig), rounds(&[256, 256, 88], false, false, Some(slot0_wire)), "{gpus} GPUs, a prompt of three units");
            rig.step(&mut request, &[7], false)?;
            assert_eq!(exchanged(&rig), rounds(&[1], true, false, None), "{gpus} GPUs, a step of one row");
            rig.accept(&mut request, 600, &[7], Some(1), false, false)?;

            // Several requests in one step are one call of all their rows (decode: still host-staged).
            let mut other = rig.request(1, 100)?;
            rig.prefill(&mut other, &text(40))?;
            exchanged(&rig);
            rig.step_in(&rig.pages, &[(&mut request, &[8, 9][..]), (&mut other, &[5, 6, 7][..])], true)?;
            assert_eq!(exchanged(&rig), rounds(&[5], true, false, None), "{gpus} GPUs, a step of two requests");
            Ok(())
        })?;
    }
    Ok(())
}

/// Prompts that share a unit go out as one call, marked as rows of several requests, using the prefill slot's `RequestPlane`.
#[test]
fn prompts_in_one_unit_are_one_call_of_several_requests() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 1), |mut rig| {
            let slot0_wire = rig.address(1, Buf::Wire)?;
            let lengths = [30, 70, 37];
            let prompts = lengths.map(text);
            let mut requests = (0..3).map(|slot| rig.request(slot, lengths[slot])).collect::<Result<Vec<_>>>()?;
            let mut sequences = requests.iter_mut().zip(&prompts).map(|(request, prompt)| (request, &prompt[..])).collect::<Vec<_>>();
            rig.backend.prefill(&mut sequences, 1, Vec::new(), &rig.pages)?;
            assert_eq!(exchanged(&rig), rounds(&[137], false, true, Some(slot0_wire)), "{gpus} GPUs");
            Ok(())
        })?;
    }
    Ok(())
}

/// With two units in flight a second call may be out before the first reply is in, and never a third: the link has as
/// many return slots as the launch has units in flight. Each slot uses its own disjoint `RequestPlane` wire pointer,
/// and replies land in the order of their calls.
#[test]
fn units_in_flight_have_as_many_calls_out_as_the_link_has_slots() -> Result<()> {
    for gpus in [1, 2] {
        on_cards(with_sparks(gpus, 2), |mut rig| {
            let (fixture, library) = rig.fixture();
            rig.backend.engine.drain()?;
            fixture.forget_peer_operations(library)?;
            let wires = [rig.address(1, Buf::Wire)?, rig.address(2, Buf::Wire)?];
            assert_ne!(wires[0], wires[1]);
            let mut request = rig.request(0, 700)?;
            rig.prefill(&mut request, &text(600))?;
            let log = exchanged(&rig);
            let mut sorted = log.clone();
            sorted.sort_by_key(|exchange| (exchange.layer, exchange.landed));
            let mut expected = rounds(&[256, 256, 88], false, false, Some(wires[0]));
            expected.sort_by_key(|exchange| (exchange.layer, exchange.landed));
            assert_eq!(sorted.iter().map(|e| (e.layer, e.landed)).collect::<Vec<_>>(), expected.iter().map(|e| (e.layer, e.landed)).collect::<Vec<_>>());
            let (mut out, mut most) = (std::collections::VecDeque::new(), 0);
            let mut seen_planes = BTreeSet::new();
            for exchange in &log {
                if exchange.landed {
                    assert_eq!(exchange.request_plane, None);
                    assert_eq!(out.pop_front(), Some((exchange.layer, exchange.rows)), "{gpus} GPUs: a reply out of turn in {log:?}");
                } else {
                    let plane = exchange.request_plane.expect("prefill send must select a RequestPlane");
                    assert!(wires.contains(&plane), "{gpus} GPUs: unexpected plane {plane:#x}");
                    seen_planes.insert(plane);
                    out.push_back((exchange.layer, exchange.rows));
                    most = most.max(out.len());
                }
            }
            assert!(out.is_empty() && most == 2, "{gpus} GPUs: {most} calls out at once in {log:?}");
            assert_eq!(seen_planes.len(), 2, "{gpus} GPUs: both prefill slots must be used");

            if gpus == 2 {
                // Each remote join pushes GPU 1's own wave directly, including the short tail.
                // A copy-engine transfer publishes a separate zero-byte signal with the same source.
                let pushes = fixture.peer_operations(library)?;
                for (slot, wire) in wires.into_iter().enumerate() {
                    let shared = rig.address_on(1, slot + 1, Buf::Shared)?;
                    let bytes = pushes.iter().filter(|op| op.bytes > 0 && op.src == shared).map(|op| op.bytes).collect::<Vec<_>>();
                    let expected = log.iter().filter(|call| call.request_plane == Some(wire)).map(|call| call.rows * rig.cfg().hidden * 2);
                    assert_eq!(bytes, expected.collect::<Vec<_>>());
                }
            }

            // The self-test's run of one unit after the other has one call out at a time in the same launch (slot 0 only).
            let mut other = rig.request(1, 700)?;
            rig.backend.prefill_alone(&mut other, &text(600), &rig.pages)?;
            assert_eq!((other.len, exchanged(&rig)), (600, rounds(&[256, 256, 88], false, false, Some(wires[0]))), "{gpus} GPUs, one unit after the other");
            Ok(())
        })?;
    }
    Ok(())
}

/// What the host refuses: a second call while one is out, a reply of other rows than the call's, and a reply to nothing.
/// The second GPU sends nothing and takes its part of the shared expert as its sum, which the first adds the reply to.
#[test]
fn the_host_keeps_one_call_per_step_and_the_second_gpu_leaves_half_untouched() -> Result<()> {
    on_cards(with_sparks(2, 1), |rig| {
        let engine = &rig.backend.engine;
        let call = |gpu: usize, layer: usize, rows: usize| -> Result<ExpertCall> {
            let buffer = |buf| engine.buffer(gpu, 0, buf);
            Ok(ExpertCall { gpu, wave: 0, layer, rows, input: buffer(Buf::Wire)?, bf16: Some(buffer(Buf::Input)?), route_ids: buffer(Buf::RouteIds)?, route_weights: buffer(Buf::RouteWeights)?,
                scratch: buffer(Buf::RouterLogits)?, shared: buffer(Buf::Shared)?, out: buffer(Buf::Half)? })
        };
        let streams = [0, 1].map(|gpu| engine.gpus[gpu].stream.raw);
        let mut job = Job { decode: true, warm_up: true, ..Default::default() };
        {
            let mut host = rig.backend.host();
            let mut step = Call { engine, host: &mut *host, job: &mut job };
            let refused = |result: Result<()>, message: &str| {
                let error = result.expect_err(message).to_string();
                assert!(error.contains(message), "{error}");
            };
            refused(step.land(call(0, 2, 4)?, streams[0]), "no Ling-3.3 experts were sent");
            step.send(call(0, 2, 4)?, streams[0])?;
            refused(step.send(call(0, 3, 4)?, streams[0]), "already waits for experts");
            refused(step.land(call(0, 2, 5)?, streams[0]), "experts of 4 rows land in a step of 5");
            // Prefill job on decode wave 0 must fail closed.
            let mut bad_job = Job { decode: false, warm_up: true, ..Default::default() };
            let mut bad_step = Call { engine, host: &mut *host, job: &mut bad_job };
            refused(bad_step.send(call(0, 2, 4)?, streams[0]), "disagrees with wave");
            // The layer on the GPUs is no call, and the second GPU's side of a remote one is none either.
            let mut step = Call { engine, host: &mut *host, job: &mut job };
            step.send(call(0, 1, 4)?, streams[0])?;
            step.send(call(1, 2, 4)?, streams[1])?;
        }
        assert_eq!(exchanged(&rig), [Exchange { landed: false, layer: 2, rows: 4, decode: true, packed: false, request_plane: None }]);

        let second = call(1, 2, 4)?;
        let bytes = 4 * rig.cfg().hidden * 2;
        let part = (0..bytes).map(|n| (n % 251) as u8).collect::<Vec<_>>();
        let (_, library) = rig.fixture();
        engine.gpus[1].stream.device.run(|| {
            library.copy_h2d(view(second.shared, 0, bytes)?, &part)?;
            Ok(library.copy_h2d(view(second.out, 0, bytes)?, &vec![0; bytes])?)
        })?;
        {
            let mut host = rig.backend.host();
            Call { engine, host: &mut *host, job: &mut job }.land(second, streams[1])?;
        }
        let mut half = vec![0xff; bytes];
        rig.backend.read(1, view(second.out, 0, bytes)?, &mut half)?;
        assert!(half.iter().all(|&byte| byte == 0), "GPU 1 copied its shared expert before the join");
        assert!(exchanged(&rig).is_empty());
        Ok(())
    })
}

/// Real `Waves` end-to-end CPU verification on Ling-3.3 across TP1 and TP2, 0-Spark,
/// multi-slot prefill (`waves = 2`, `prefill_rows = 4096` -> `1,081,344 B >= IN_PLACE_MIN_BYTES`),
/// packed multi-prompt prefill (`[2000, 2000]` with `ReplyOrigins` -> `1,056,000 B >= IN_PLACE_MIN_BYTES`),
/// sub-threshold tail prefill (`300` rows), and decode (`1` and `5` rows):
/// - Compares `sends_device = true` (`Waves::send_from`) vs `sends_device = false` (`Waves::send`)
///   wave-by-wave to prove identical headers, `ReplyOrigins`, `combined_reply`, routes, and wire bytes;
/// - Proves `>= 1 MiB` prefill waves go in place from each slot's exact `Buf::Wire` with zero host
///   wire staging, while decode waves ALWAYS stay host-staged (`device_payload == None`).
#[test]
fn prefill_uses_gpu_direct_send_from_decode_stays_staged_and_matches_packed_origins_both_ways() -> Result<()> {
    const PREFILL_ROWS: usize = 4096;
    const WAVES: usize = 2;
    const LARGE_CONTEXT: usize = 12_288;
    const LARGE_PAGES: usize = 256;

    for gpus in [1usize, 2] {
        let small = Ling33Config { heads: 8 * gpus, vocab: if gpus == 2 { 384 } else { 256 }, ..config() };
        let package = if gpus == 1 { package_of(small, BPW4, |name| !name.contains(".experts.")) } else { package_of(small, BPW2, |_| false) };
        let cfg = package.cfg.clone();
        let wire_row = cfg.hidden + cfg.hidden / 32;
        assert!(PREFILL_ROWS * wire_row >= IN_PLACE_MIN_BYTES, "Ling-3.3 prefill unit must exceed 1 MiB");
        assert!(4000 * wire_row >= IN_PLACE_MIN_BYTES, "packed [2000, 2000] unit must exceed 1 MiB");

        let shapes = (0..gpus)
            .map(|gpu| StepShape { gpus, gpu, owners: MlaOwners::ByTurns, decode_rows: DECODE, prefill_rows: PREFILL_ROWS, waves: WAVES, context: LARGE_CONTEXT, sequences: SLOTS })
            .collect::<Vec<_>>();
        let states = (0..gpus)
            .map(|gpu| StateLayout::new(&cfg, gpus, MlaOwners::ByTurns, gpu, MlaKvLayout::Fp8, KdaState::F32, SLOTS, MARKS, DECODE))
            .collect::<Result<Vec<_>>>()?;
        let mut manifest = dense_programs_of(&cfg, true);
        let entries = manifest["programs"].as_array_mut().context("programs")?;
        for entry in entries.iter_mut() {
            for key in ["pointers", "scalars"] { if entry.get(key).is_none() { entry[key] = json!([]); } }
        }
        for (gpu, st) in states.iter().enumerate() {
            for entry in step_programs(&cfg, rank(gpus, gpu), st.kda.replay_layer_bytes(st.decode_capacity)?)? {
                if !entries.iter().any(|known| known["name"] == entry["name"]) { entries.push(entry); }
            }
        }
        entries.push(reply_reduce_manifest_entry(PREFILL_ROWS));
        let entries = entries.clone();

        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        for gpu in 0..gpus { fixture.configure_memory(&library, gpu as i32, 8 << 30)?; }
        fixture.configure_device_identity(&library, 188, 12, 0, "")?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;

        let devices = (0..gpus).map(|gpu| Device { library: &library, id: gpu as i32 }).collect::<Vec<_>>();
        let programs = devices[0].run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
        let planned = (0..gpus).map(|gpu| dense_plan(&package, gpu, gpus, MlaOwners::ByTurns)).collect::<Vec<_>>();
        let arenas = planned.iter().zip(&devices).map(|(p, &dev)| DeviceWeightArena::new(dev, p.arena.clone(), TEST_ARENA)).collect::<Result<Vec<_>>>()?;
        let precision = DensePrecision { prefill: Policy::Exact, decode: Policy::Exact };
        let dense = planned.iter().zip(&shapes).map(|(p, shape)| dense_card(&manifest, p, shape, precision)).collect::<Result<Vec<_>>>()?;
        let step_programs_meta = StepPrograms { names: BTreeSet::new(), binaries: Vec::new(), scratch: SCRATCH };
        let mut parts = Vec::new();
        for (gpu, st) in states.into_iter().enumerate() {
            let card = planned[gpu].card(&package);
            let weights = Weights::load(devices[gpu], &card, &arenas[gpu], mount_host_bytes(&card)?)?;
            parts.push(Part { device: devices[gpu], weights, card: &dense[gpu], step: shapes[gpu].layout(&cfg)?,
                cache: CacheLayout::new(&cfg, gpus, MlaOwners::ByTurns, gpu, MlaKvLayout::Fp8, LARGE_PAGES, SLOTS)?, states: st });
        }
        let plan = Plan { precision, programs: &step_programs_meta,
            kda_state: KdaState::F32, decode_rows: DECODE, prefill_rows: PREFILL_ROWS, logit_rows: DECODE, context: LARGE_CONTEXT };
        let engine = Engine::new(&programs, cfg.clone(), parts, plan, &[])?;

        // 0-Spark check: all routed layers on card, `prefill_planes` registered cleanly with zero Spark sends.
        {
            let zero_host = Host::on_fixture(&programs, &engine, &dense[0], DECODE, &[])?;
            assert_eq!(zero_host.prefill_planes().len(), WAVES);
            assert!(REMOTE.iter().all(|&layer| zero_host.on_card(layer)));
        }

        let host = Host::on_fixture(&programs, &engine, &dense[0], DECODE, REMOTE)?;
        let table = engine.index_table()?;
        let sizes = Sizes { slots: SLOTS, decode_rows: DECODE, context: LARGE_CONTEXT,
            prefill: prefill::Limits { rows: PREFILL_ROWS, waves: WAVES, logit_rows: DECODE }, marks: MARKS, host_bytes: 0 };
        let media = RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden };
        let backend = Backend::new(engine, host, table, media, Keep, sizes,
            Memory { plan: empty_plan(), devices: (0..gpus as i32).collect() }, PackingMode::default());

        // Stamp distinct sentinel bytes in GPU 0's decode wire, prefill slot 0 wire, prefill slot 1 wire, and routes.
        let decode_wire = backend.engine().buffer(0, 0, Buf::Wire)?;
        let slot_wires = [backend.engine().buffer(0, 1, Buf::Wire)?, backend.engine().buffer(0, 2, Buf::Wire)?];
        let decode_sentinel = vec![0x77u8; decode_wire.bytes];
        let slot_sentinels = [vec![0x31u8; slot_wires[0].bytes], vec![0x32u8; slot_wires[1].bytes]];
        devices[0].run(|| {
            library.copy_h2d(decode_wire, &decode_sentinel)?;
            for (buf, bytes) in slot_wires.iter().zip(&slot_sentinels) { library.copy_h2d(*buf, bytes)?; }
            for wave in 0..=WAVES {
                let ids_buf = backend.engine().buffer(0, wave, Buf::RouteIds)?;
                let w_buf = backend.engine().buffer(0, wave, Buf::RouteWeights)?;
                let ids: Vec<u8> = (0..(ids_buf.bytes / 4) as u32).map(|i| (wave as u32 * 7 + i) % cfg.experts as u32).flat_map(u32::to_ne_bytes).collect();
                let weights: Vec<u8> = (0..(w_buf.bytes / 4)).map(|i| 0.25f32 + (i % 4) as f32 * 0.1).flat_map(f32::to_ne_bytes).collect();
                library.copy_h2d(ids_buf, &ids)?;
                library.copy_h2d(w_buf, &weights)?;
            }
            Ok(())
        })?;

        let run_scenario = |sends_device: bool| -> Result<(Vec<CapturedWave>, Vec<CapturedWave>, Vec<CapturedWave>)> {
            let reduce = bind_reply_reduce(&programs)?;
            let mock = MockExchange::new(
                &library, 0, WAVES, PREFILL_ROWS, cfg.hidden * 2, cfg.topk, wire_row, sends_device, Some(reduce),
            )?;
            {
                let mut host = backend.host();
                host.recorded = None;
                host.test_exchange = Some(mock);
            }
            let mut pages = RefPagePool::new(LARGE_PAGES / UNIT_PAGES, UNIT_ROWS);
            let alloc = |pool: &mut RefPagePool, slot: usize, tokens: usize| -> Result<Placement> {
                let units = pool.alloc(pools::units(tokens)).map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok(scheduler::Backend::placement(&backend, units, slot as i32))
            };

            // 1) Multi-unit prefill across 2 slots: 4096 (>=1 MiB slot 0) + 4096 (>=1 MiB slot 1) + 300 (<1 MiB slot 0).
            backend.host().test_exchange.as_ref().unwrap().zero_staging();
            let mut req0 = alloc(&mut pages, 0, 8600)?;
            backend.prefill(&mut [(&mut req0, &text(8492))], 1, Vec::new(), &pages)?;
            let multi_unit = backend.host().test_exchange.as_ref().unwrap().take_captured();

            // 2) Packed multi-prompt prefill: [2000, 2000] = 4000 rows (>= 1 MiB) with ReplyOrigins.
            backend.host().test_exchange.as_ref().unwrap().zero_staging();
            let mut p1 = alloc(&mut pages, 1, 2048)?;
            let mut p2 = alloc(&mut pages, 2, 2048)?;
            let t1 = text(2000);
            let t2 = text(2000);
            backend.prefill(&mut [(&mut p1, &t1), (&mut p2, &t2)], 1, Vec::new(), &pages)?;
            if sends_device {
                let layout = crate::shared::experts::staging::RouteStaging::new(4000, cfg.topk, wire_row)?;
                let mock = backend.host();
                let ex = mock.test_exchange.as_ref().unwrap();
                for s in 0..WAVES {
                    let host_wire = ex.staging_bytes(s, 2 * layout.route_bytes, 32)?;
                    assert!(host_wire.iter().all(|&b| b == 0), "gpus={gpus} slot={s}: in-place packed prefill staged wire to host");
                }
            }
            let packed = backend.host().test_exchange.as_ref().unwrap().take_captured();

            // 3) Decode steps (1 row and 5 rows): ALWAYS host-staged.
            backend.step(&[(&mut req0, &[7])], &pages, false, false)?;
            backend.step(&[(&mut req0, &[8, 9]), (&mut p1, &[5, 6, 7])], &pages, false, false)?;
            let decode = backend.host().test_exchange.as_ref().unwrap().take_captured();

            backend.host().test_exchange = None;
            Ok((multi_unit, packed, decode))
        };

        let (ip_multi, ip_packed, ip_decode) = run_scenario(true)?;
        let (st_multi, st_packed, st_decode) = run_scenario(false)?;

        // Exact wave-by-wave equivalence between `send_from` and `send` for every phase!
        let compare_waves = |phase: &str, ip: &[CapturedWave], st: &[CapturedWave]| {
            assert_eq!(ip.len(), st.len(), "gpus={gpus} {phase} wave count");
            for (i, (a, b)) in ip.iter().zip(st).enumerate() {
                assert_eq!(a.header.layer_id, b.header.layer_id, "gpus={gpus} {phase}[{i}] layer_id");
                assert_eq!(a.header.row_count, b.header.row_count, "gpus={gpus} {phase}[{i}] row_count");
                assert_eq!(a.header.hidden_dim, b.header.hidden_dim, "gpus={gpus} {phase}[{i}] hidden_dim");
                assert_eq!(a.header.hidden_dtype, b.header.hidden_dtype, "gpus={gpus} {phase}[{i}] hidden_dtype");
                assert_eq!(a.header.hidden_row_stride_bytes, b.header.hidden_row_stride_bytes, "gpus={gpus} {phase}[{i}] hidden_row_stride_bytes");
                assert_eq!(a.header.route_count, b.header.route_count, "gpus={gpus} {phase}[{i}] route_count");
                assert_eq!(a.header.hidden_payload_bytes, b.header.hidden_payload_bytes, "gpus={gpus} {phase}[{i}] hidden_payload_bytes");
                assert_eq!(a.header.flags, b.header.flags, "gpus={gpus} {phase}[{i}] flags");
                assert_eq!(a.rows, b.rows, "gpus={gpus} {phase}[{i}] rows/ReplyOrigins");
                assert_eq!(a.routes, b.routes, "gpus={gpus} {phase}[{i}] routes");
                assert_eq!(b.device_payload, None, "gpus={gpus} {phase}[{i}] staged arm must not set device_payload");
            }
        };
        compare_waves("multi_unit", &ip_multi, &st_multi);
        compare_waves("packed", &ip_packed, &st_packed);
        compare_waves("decode", &ip_decode, &st_decode);

        // Multi-unit prefill: 3 units x 2 remote layers = 6 waves.
        // Every 4096-row wave went in place via `send_from` on its slot's `Buf::Wire` (both slot 0 and slot 1 seen);
        // every 300-row tail fell back to staging from slot 0's `Buf::Wire` (`0x31`).
        assert_eq!(ip_multi.len(), 6);
        let mut used_planes = BTreeSet::new();
        for (a, b) in ip_multi.iter().zip(&st_multi) {
            let rows = a.header.row_count as usize;
            if rows == PREFILL_ROWS {
                let p = a.device_payload.context("4096-row prefill wave must use GPUDirect DevicePayload")?;
                let slot = slot_wires.iter().position(|w| w.ptr as u64 == p.plane())
                    .with_context(|| format!("DevicePayload plane {:#x} not in Ling-3.3 prefill slots", p.plane()))?;
                assert_eq!((p.plane_bytes(), p.offset(), p.bytes()), (slot_wires[slot].bytes, 0, rows * wire_row));
                assert_eq!(b.hidden_payload, slot_sentinels[slot][..rows * wire_row]);
                used_planes.insert(slot);
            } else {
                assert_eq!(rows, 300);
                assert_eq!(a.device_payload, None, "sub-1MiB tail must stage");
                assert_eq!(a.hidden_payload, slot_sentinels[0][..rows * wire_row]);
                assert_eq!(b.hidden_payload, slot_sentinels[0][..rows * wire_row]);
            }
        }
        assert_eq!(used_planes, BTreeSet::from([0, 1]), "gpus={gpus}: multi-wave prefill must use both slots");

        // Packed prefill [2000, 2000]: 2 remote layers, BOTH >= 1 MiB -> in place via slot 0 `Buf::Wire`,
        // with packed ReplyOrigins (`source_request_id = 1` for rows 0..2000, `2` for rows 2000..4000).
        assert_eq!(ip_packed.len(), REMOTE.len());
        for (a, b) in ip_packed.iter().zip(&st_packed) {
            let p = a.device_payload.context("4000-row packed prefill must use GPUDirect DevicePayload")?;
            assert_eq!((p.plane(), p.plane_bytes(), p.offset(), p.bytes()), (slot_wires[0].ptr as u64, slot_wires[0].bytes, 0, 4000 * wire_row));
            assert_eq!(a.rows[0].source_request_id, 1);
            assert_eq!(a.rows[1999].source_request_id, 1);
            assert_eq!(a.rows[2000].source_request_id, 2);
            assert_eq!(a.rows[3999].source_request_id, 2);
            assert_eq!(b.hidden_payload, slot_sentinels[0][..4000 * wire_row]);
        }

        // Decode steps (1 row + 5 rows = 4 remote calls): ALWAYS host-staged (`device_payload == None`).
        assert_eq!(ip_decode.len(), 2 * REMOTE.len());
        for (a, b) in ip_decode.iter().zip(&st_decode) {
            let rows = a.header.row_count as usize;
            assert_eq!(a.device_payload, None, "gpus={gpus}: decode must stay host-staged");
            assert_eq!(a.hidden_payload, decode_sentinel[..rows * wire_row]);
            assert_eq!(b.hidden_payload, decode_sentinel[..rows * wire_row]);
        }
    }
    Ok(())
}

/// Drop/teardown & wiring contract: `Host` routes Spark sends through shared `PrefillRequestPlanes::send`,
/// `Backend` declares `host` before `engine`, and `Backend::terminate` quiesces QPs -> drains streams ->
/// `fatal_drain` -> drains copies & releases RDMA MRs -> `fatal_drain` -> drops `spark` before `engine` drops.
#[test]
fn teardown_quiesces_drains_and_releases_spark_before_engine_drops_waves() {
    let host = include_str!("host.rs");
    let send = host.split("fn send(&mut self,").nth(1).unwrap().split("fn land(&mut self,").next().unwrap();
    assert!(send.contains("planes.send("), "Ling-3.3 Call::send must dispatch via shared PrefillRequestPlanes::send");
    assert!(!send.contains("waves.send("), "Ling-3.3 Call::send must not bypass PrefillRequestPlanes with raw waves.send");
    let host_struct = host.split("pub struct Host").nth(1).unwrap().split("\n}\n").next().unwrap();
    assert!(
        host_struct.find("pub spark:").unwrap() < host_struct.find("prefill_planes:").unwrap(),
        "Host must drop spark before prefill_planes"
    );

    let scheduler = include_str!("scheduler.rs");
    let backend = scheduler.split("pub struct Backend").nth(1).unwrap().split("\n}\n").next().unwrap();
    assert!(
        backend.find("host:").unwrap() < backend.find("engine:").unwrap(),
        "Backend must declare host before engine so SparkLink drops before Engine frees gpu.waves"
    );
    let term = scheduler.split("fn terminate(&self)").nth(1).unwrap().split("\n    }\n").next().unwrap();
    let quiesce = term.find("terminal_quiesce()").unwrap();
    let first_fatal = term.find("fatal_drain(drained").unwrap();
    let drain_copies = term.find("terminal_drain_copies()?").unwrap();
    let release = term.find("terminal_release()").unwrap();
    let second_fatal = term.find("fatal_drain(released").unwrap();
    let drop_spark = term.find("drop(spark)").unwrap();
    assert!(quiesce < first_fatal && first_fatal < drain_copies && drain_copies < release && release < second_fatal && second_fatal < drop_spark,
        "Ling-3.3 terminate must quiesce -> drain/fatal_drain -> drain_copies -> release -> fatal_drain -> drop(spark)");
}
