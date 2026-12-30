//! Real `Waves` end-to-end CPU verification of GLM-5.4's Spark prefill GPUDirect
//! `RequestPlane` + `Waves::send_from` path vs host-staged decode (`Waves::send`),
//! covering TP1/TP2, multi-slot waves, looped physical layers, packed `ReplyOrigins`,
//! `combined_reply`, 0-Spark, and Drop/teardown ordering.
use super::*;
use crate::families::glm54::schedule::Buf;
use crate::shared::{
    experts::staging::RouteStaging,
    prefill_packing::PackingMode,
    spark_waves::{
        test_support::{bind_reply_reduce, reply_reduce_manifest_entry, CapturedWave, MockExchange},
        IN_PLACE_MIN_BYTES,
    },
};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use std::sync::Arc;

/// Physical layers 1..=3 stay on the card(s); physical layers 4..=8 go to the Sparks
/// (including looped physical layers 4 and 5, which are called twice per unit/step!).
const ON_CARD: [usize; 3] = [1, 2, 3];
const REMOTE: [usize; 5] = [4, 5, 6, 7, 8];

/// End-to-end GLM-5.4 Spark exchange test on both TP1 and TP2 with `waves = 2` and
/// `prefill_rows = 256` (`256 * 6336 = 1,622,016 B >= IN_PLACE_MIN_BYTES`):
/// - Multi-unit prefill (`256 + 256 + 64 = 576` tokens across 2 wave slots): 256-row units
///   send in place via `Waves::send_from` from each slot's exact `Buf::Wire` with zero host
///   wire staging; the 64-row tail (`405,504 B < 1 MiB`) stages from slot 0's `Buf::Wire`.
/// - Packed multi-prompt prefill (`[100, 100]` = `200` rows -> `1,267,200 B >= 1 MiB`) with
///   `ReplyOrigins`: sends in place from slot 0's `Buf::Wire` with packed origins preserved.
/// - Decode steps (`1` row and `5` rows): ALWAYS stay host-staged (`device_payload == None`).
/// - Wave-by-wave comparison between `sends_device = true` (`send_from`) and
///   `sends_device = false` (`send`) proves identical headers, packed `ReplyOrigins`,
///   `combined_reply`, routes, and effective wire bytes, including looped layers.
#[test]
fn prefill_uses_gpu_direct_send_from_decode_stays_staged_and_matches_packed_origins_both_ways() -> Result<()> {
    const WAVES: usize = 2;
    const PREFILL_ROWS: usize = 256;

    for gpus in [1usize, 2] {
        let deployment = Deployment::with(
            gpus,
            MediaMode::Off,
            |_| false,
            &["--prefill-waves", "2", "--prefill-rows", "256"],
        )?;
        let (launch, inputs) = (&deployment.planned.launch, &deployment.planned.inputs);
        let cfg = &launch.catalog.cfg;
        let wire_row = cfg.hidden + cfg.hidden / 32;
        assert!(PREFILL_ROWS * wire_row >= IN_PLACE_MIN_BYTES, "GLM-5.4 256-row unit must exceed 1 MiB");
        assert!(200 * wire_row >= IN_PLACE_MIN_BYTES, "GLM-5.4 packed 200-row unit must exceed 1 MiB");

        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        fixture.enable_f32_add_event(&library)?;
        let ids = deployment.args.devices();
        for &id in &ids { fixture.configure_memory(&library, id, 96 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        let mut manifest = deployment.manifest.clone();
        manifest["programs"]
            .as_array_mut()
            .context("programs")?
            .push(reply_reduce_manifest_entry(PREFILL_ROWS));
        fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
        fixture.accept_program_launches(&library)?;

        let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
        let programs = devices[0].run(|| library.programs()?.with_manifest_value(manifest))?;
        let engine = Engine::open(&programs, &devices, launch, deployment.planned.pages()?, &[])?;
        assert_eq!(engine.waves(), WAVES);

        // 0-Spark check: all routed layers on card, `prefill_planes` registered cleanly.
        {
            let all_onboard = inputs.routed.iter().copied().collect::<BTreeSet<_>>();
            let halves = if gpus == 2 {
                Some([
                    Box::new(Stub::new(devices[0], 0, inputs)?) as Box<dyn RtxExpertLayer>,
                    Box::new(Stub::new(devices[1], 1, inputs)?) as Box<dyn RtxExpertLayer>,
                ])
            } else {
                None
            };
            let zero_host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], all_onboard, halves, true)?;
            assert_eq!(zero_host.prefill_planes().len(), WAVES);
            assert!(REMOTE.iter().all(|&layer| zero_host.on_card(layer)));
        }

        // Hybrid card + Spark placement: layers 1..=3 on card, layers 4..=8 on Sparks.
        let onboard: BTreeSet<usize> = ON_CARD.into_iter().collect();
        let halves = if gpus == 2 {
            let mut s0 = Stub::new(devices[0], 0, inputs)?;
            let mut s1 = Stub::new(devices[1], 1, inputs)?;
            s0.layers = ON_CARD.to_vec();
            s1.layers = ON_CARD.to_vec();
            Some([Box::new(s0) as Box<dyn RtxExpertLayer>, Box::new(s1) as Box<dyn RtxExpertLayer>])
        } else {
            None
        };
        let host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], onboard, halves, true)?;
        assert_eq!(host.prefill_planes().len(), WAVES);

        // Prefill job on decode wave 0 must fail closed.
        {
            let call = ExpertCall {
                gpu: 0,
                wave: 0,
                logical: 4,
                physical: 4,
                rows: 4,
                input: engine.buffer(0, 0, Buf::Wire)?,
                route_ids: engine.buffer(0, 0, Buf::RouteIds)?,
                route_weights: engine.buffer(0, 0, Buf::RouteWeights)?,
                scratch: engine.buffer(0, 0, Buf::RouterLogits)?,
                shared: engine.buffer(0, 0, Buf::Shared)?,
                out: engine.buffer(0, 0, if gpus == 2 { Buf::Half } else { Buf::Delta })?,
            };
            let mut tmp_host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], ON_CARD.into_iter().collect(), None, false)?;
            let mut bad_job = Job { decode: false, warm_up: true, ..Default::default() };
            let err = Call { engine: &engine, host: &mut tmp_host, job: &mut bad_job }
                .send(call, engine.lead().stream.raw)
                .expect_err("prefill job on decode wave 0 must fail closed");
            assert!(err.to_string().contains("disagrees with wave"), "{err:#}");
        }

        let peer_shared = if gpus == 2 {
            (0..=WAVES).map(|wave| engine.buffer(1, wave, Buf::Shared)).collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let decode_wire = engine.buffer(0, 0, Buf::Wire)?;
        let slot_wires = [engine.buffer(0, 1, Buf::Wire)?, engine.buffer(0, 2, Buf::Wire)?];
        let decode_sentinel = vec![0x66u8; decode_wire.bytes];
        let slot_sentinels = [vec![0x41u8; slot_wires[0].bytes], vec![0x42u8; slot_wires[1].bytes]];
        devices[0].run(|| {
            library.copy_h2d(decode_wire, &decode_sentinel)?;
            for (buf, bytes) in slot_wires.iter().zip(&slot_sentinels) { library.copy_h2d(*buf, bytes)?; }
            for wave in 0..=WAVES {
                let ids_buf = engine.buffer(0, wave, Buf::RouteIds)?;
                let w_buf = engine.buffer(0, wave, Buf::RouteWeights)?;
                let ids: Vec<u8> = (0..(ids_buf.bytes / 4) as u32)
                    .map(|i| (wave as u32 * 11 + i) % cfg.experts as u32)
                    .flat_map(u32::to_ne_bytes)
                    .collect();
                let weights: Vec<u8> = (0..(w_buf.bytes / 4))
                    .map(|i| 0.125f32 + (i % 8) as f32 * 0.05)
                    .flat_map(f32::to_ne_bytes)
                    .collect();
                library.copy_h2d(ids_buf, &ids)?;
                library.copy_h2d(w_buf, &weights)?;
            }
            Ok(())
        })?;

        let window = engine.window_pool(4)?;
        let sizes = deployment.planned.sizes()?;
        let media = super::super::media_tests::images();
        let memory = Memory { plan: deployment.planned.admitted.solved.clone(), devices: ids.clone() };
        let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());

        // Count how many logical layers in GLM-5.4's schedule hit remote physical layers `4..=8`
        // (looped physical layers 4 and 5 each run twice -> 2 + 2 + 1 + 1 + 1 = 7 remote calls per unit/step!).
        let remote_logical_layers: Vec<usize> = LayerPlan::new(cfg)
            .layers
            .iter()
            .filter(|l| REMOTE.contains(&l.physical))
            .map(|l| l.physical)
            .collect();
        assert_eq!(remote_logical_layers, vec![4, 5, 4, 5, 6, 7, 8]);

        let run_scenario = |sends_device: bool| -> Result<(Vec<CapturedWave>, Vec<CapturedWave>, Vec<CapturedWave>)> {
            let reduce = bind_reply_reduce(&programs)?;
            let mock = MockExchange::new(
                &library, ids[0], WAVES, PREFILL_ROWS, cfg.hidden * 2, cfg.topk, wire_row, sends_device, Some(reduce),
            )?;
            backend.host().test_exchange = Some(mock);
            backend.host().test_exchange.as_ref().unwrap().zero_staging();
            let mut pool = RefPagePool::new(deployment.planned.pages()? * gpus, PAGE_ROWS);
            let alloc = |pool: &mut RefPagePool, slot: usize, tokens: usize| -> Result<Placement> {
                // On 2 GPUs GLM-5.4 alternates logical pages across GPUs by physical page parity.
                let pages = pool.alloc(tokens.div_ceil(PAGE_ROWS).next_multiple_of(gpus)).map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok(backend.placement(pages, slot as i32))
            };

            let before = fixture.peer_operations(&library)?.len();
            // 1) Multi-unit prefill across 2 slots: 256 (>=1 MiB slot 0) + 256 (>=1 MiB slot 1) + 64 (<1 MiB slot 0).
            let mut req0 = alloc(&mut pool, 0, 700)?;
            let prompt = vec![9u32; 576];
            backend.prefill_device(&mut req0, &prompt, 1, &pool)?;
            let multi_unit = backend.host().test_exchange.as_ref().unwrap().take_captured();

            // 2) Packed multi-prompt prefill: [100, 100] = 200 rows (>= 1 MiB) with ReplyOrigins.
            backend.host().test_exchange.as_ref().unwrap().zero_staging();
            let mut p1 = alloc(&mut pool, 1, 200)?;
            let mut p2 = alloc(&mut pool, 2, 200)?;
            let t1 = vec![11u32; 100];
            let t2 = vec![13u32; 100];
            let mut d1 = super::super::backend::DraftState::default();
            let mut d2 = super::super::backend::DraftState::default();
            let mut seqs = [
                crate::shared::qwen::scheduler::PrefillSeq { placement: &mut p1, draft: &mut d1, start: 0, tokens: &t1, next: None, neural: false },
                crate::shared::qwen::scheduler::PrefillSeq { placement: &mut p2, draft: &mut d2, start: 0, tokens: &t2, next: None, neural: false },
            ];
            let outcomes = backend.prefill_packed(&mut seqs, &pool, &mut |_, _| Ok(Ok(())))?;
            assert!(outcomes.iter().all(Result::is_ok));
            if sends_device {
                let layout = RouteStaging::new(200, cfg.topk, wire_row)?;
                let host = backend.host();
                let ex = host.test_exchange.as_ref().unwrap();
                for s in 0..WAVES {
                    let host_wire = ex.staging_bytes(s, 2 * layout.route_bytes, 32)?;
                    assert!(host_wire.iter().all(|&b| b == 0), "gpus={gpus} slot={s}: in-place packed prefill staged wire to host");
                }
            }
            let packed = backend.host().test_exchange.as_ref().unwrap().take_captured();

            // 3) Decode steps (1 row and 5 rows): ALWAYS host-staged.
            backend.score_device(&mut [(&mut req0, &[7])], &pool)?;
            backend.score_device(&mut [(&mut req0, &[8, 9][..]), (&mut p1, &[5, 6, 7][..])], &pool)?;
            let decode = backend.host().test_exchange.as_ref().unwrap().take_captured();
            if gpus == 2 {
                // GPU 1 pushes Shared once per remote logical layer. Wave 0 is decode,
                // wave 1 also gets the short tail and the packed unit. Ignore zero-byte signals.
                let pushes = fixture.peer_operations(&library)?;
                let rows_by_wave: [&[usize]; 3] = [&[1, 5], &[PREFILL_ROWS, 64, 200], &[PREFILL_ROWS]];
                for (wave, shared) in peer_shared.iter().enumerate() {
                    let bytes = pushes[before..].iter().filter(|op| op.bytes > 0 && op.src == shared.ptr as usize).map(|op| op.bytes).collect::<Vec<_>>();
                    let expected = rows_by_wave[wave].iter().flat_map(|&rows| std::iter::repeat_n(rows * cfg.hidden * 2, remote_logical_layers.len()));
                    assert_eq!(bytes, expected.collect::<Vec<_>>(), "wave {wave}, sends_device={sends_device}");
                }
            }

            backend.host().test_exchange = None;
            Ok((multi_unit, packed, decode))
        };

        let (ip_multi, ip_packed, ip_decode) = run_scenario(true)?;
        let (st_multi, st_packed, st_decode) = run_scenario(false)?;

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

        // Multi-unit prefill: 3 units x 7 remote logical calls (incl. looped layers 4 & 5 twice) = 21 waves.
        assert_eq!(ip_multi.len(), 3 * remote_logical_layers.len());
        let mut used_planes = BTreeSet::new();
        for (a, b) in ip_multi.iter().zip(&st_multi) {
            let rows = a.header.row_count as usize;
            if rows == PREFILL_ROWS {
                let p = a.device_payload.context("256-row prefill wave must use GPUDirect DevicePayload")?;
                let slot = slot_wires.iter().position(|w| w.ptr as u64 == p.plane())
                    .with_context(|| format!("DevicePayload plane {:#x} not in GLM-5.4 prefill slots", p.plane()))?;
                assert_eq!((p.plane_bytes(), p.offset(), p.bytes()), (slot_wires[slot].bytes, 0, rows * wire_row));
                assert_eq!(b.hidden_payload, slot_sentinels[slot][..rows * wire_row]);
                used_planes.insert(slot);
            } else {
                assert_eq!(rows, 64);
                assert_eq!(a.device_payload, None, "64-row tail (<1 MiB) must stage");
                assert_eq!(a.hidden_payload, slot_sentinels[0][..rows * wire_row]);
                assert_eq!(b.hidden_payload, slot_sentinels[0][..rows * wire_row]);
            }
        }
        assert_eq!(used_planes, BTreeSet::from([0, 1]), "gpus={gpus}: multi-wave prefill must use both slots");

        // Packed prefill [100, 100]: 7 remote logical calls (incl. looped layers 4 & 5 twice), ALL >= 1 MiB -> in place via slot 0.
        assert_eq!(ip_packed.len(), remote_logical_layers.len());
        assert_eq!(
            ip_packed.iter().map(|w| w.header.layer_id as usize).collect::<Vec<_>>(),
            remote_logical_layers
        );
        for (a, b) in ip_packed.iter().zip(&st_packed) {
            let p = a.device_payload.context("200-row packed prefill must use GPUDirect DevicePayload")?;
            assert_eq!((p.plane(), p.plane_bytes(), p.offset(), p.bytes()), (slot_wires[0].ptr as u64, slot_wires[0].bytes, 0, 200 * wire_row));
            assert_eq!(a.rows[0].source_request_id, 1);
            assert_eq!(a.rows[99].source_request_id, 1);
            assert_eq!(a.rows[100].source_request_id, 2);
            assert_eq!(a.rows[199].source_request_id, 2);
            assert_eq!(b.hidden_payload, slot_sentinels[0][..200 * wire_row]);
        }

        // Decode steps (1 row + 5 rows = 14 remote calls): ALWAYS host-staged (`device_payload == None`).
        assert_eq!(ip_decode.len(), 2 * remote_logical_layers.len());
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
/// `fatal_drain_checked` -> drains copies & releases RDMA MRs -> `fatal_drain` -> drops `spark` before `engine` drops.
#[test]
fn teardown_quiesces_drains_and_releases_spark_before_engine_drops_waves() {
    let host = include_str!("host.rs");
    let send = host.split("fn send(&mut self,").nth(1).unwrap().split("fn land(&mut self,").next().unwrap();
    assert!(send.contains("planes.send("), "GLM-5.4 Call::send must dispatch via shared PrefillRequestPlanes::send");
    assert!(!send.contains("waves.send("), "GLM-5.4 Call::send must not bypass PrefillRequestPlanes with raw waves.send");
    let host_struct = host.split("pub struct Host").nth(1).unwrap().split("\n}\n").next().unwrap();
    assert!(
        host_struct.find("pub spark:").unwrap() < host_struct.find("prefill_planes:").unwrap(),
        "Host must drop spark before prefill_planes"
    );

    let backend_src = include_str!("backend.rs");
    let backend = backend_src.split("pub struct Backend").nth(1).unwrap().split("\n}\n").next().unwrap();
    assert!(
        backend.find("host:").unwrap() < backend.find("engine:").unwrap(),
        "Backend must declare host before engine so SparkLink drops before Engine frees gpu.waves"
    );
    let term = backend_src.split("fn terminate(&self)").nth(1).unwrap().split("\n    }\n").next().unwrap();
    let quiesce = term.find("terminal_quiesce()").unwrap();
    let first_fatal = term.find("fatal_drain_checked(drained").unwrap();
    let drain_copies = term.find("terminal_drain_copies()?").unwrap();
    let release = term.find("terminal_release()").unwrap();
    let second_fatal = term.find("fatal_drain(released").unwrap();
    let drop_spark = term.find("drop(spark)").unwrap();
    assert!(quiesce < first_fatal && first_fatal < drain_copies && drain_copies < release && release < second_fatal && second_fatal < drop_spark,
        "GLM-5.4 terminate must quiesce -> drain/fatal_drain_checked -> drain_copies -> release -> fatal_drain -> drop(spark)");
}
