//! Layers of the expert cache whose every expert is on the card (#1775): all steps of a small Qwen4 MoE engine run them as they
//! run layers pinned with `--rtx-expert-layers`. The programs are those of the stub library and compute nothing.

use super::*;
use crate::families::qwen4::{expert_cache::PartialExpertCache, speculate::MtpSeq};
use crate::shared::{decode_graph::{sections::testing::{Trace, GRAPHS}, DecodeGraphBuckets},
    experts::{cache::test_pull_harness::build_single_card_driver, rtx::{pair::Whole, ExpertInput, PartialDtype, Routes, RtxExpertLayer, RtxShard}},
    memory::{device::Stream, TEST}, qwen::scheduler::PrefillSeq, spark_intake::SparkLink,
    spark_waves::test_support::{bind_reply_reduce, MockExchange}, token_io::{EmbedPlacement, EmbedSource}};
use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture};
use cuteafd_loader_placement::serving_capacity::PrefillShape;
use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{qwen4_moe_resolve_reserve_for_cut, QwenGraphShapeKey};
use std::collections::BTreeMap;

const LAYERS: [usize; 4] = [0, 1, 2, 3];
const UNIT: usize = 512;
/// Two full units and a short one that takes the first one's slot again.
const CALL: usize = 2 * UNIT + 44;

/// What the experts on the card were asked for: layer, rows, phase, and whether the routes and rows are the step's own.
type Launch = (usize, usize, String, String, String);

/// A lane that writes down what it launches.
struct Recorder<'a> { layers: Vec<usize>, output: Allocation<'a>, ran: Rc<RefCell<Vec<(usize, usize, UsagePhase, [usize; 3])>>> }

impl RtxExpertLayer for Recorder<'_> {
    fn shard(&self) -> RtxShard { RtxShard::Whole }
    fn partial(&self) -> PartialDtype { PartialDtype::F32 }
    fn uses_fp8_input(&self) -> bool { false }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        anyhow::bail!("a launch without its phase")
    }
    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput, routes: Routes, _: *mut c_void,
        _: &mut dyn FnMut()) -> Result<()> {
        let ExpertInput::Bf16(input) = input else { anyhow::bail!("BF16 rows") };
        self.ran.borrow_mut().push((layer, rows, phase, [input as usize, routes.ids as usize, routes.weights as usize]));
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct Step {
    name: &'static str,
    /// Requests to the Sparks: layer, rows, and whether the card computes some of their routes.
    sent: Vec<(usize, usize, bool)>,
    card: Vec<Launch>,
    /// The step's own programs by their number, with those of its graphs, and how many graphs it recorded.
    own: Vec<u32>,
    graphs: usize,
}

/// Where the experts of a start are: the layers pinned whole, and those of the cache with whether all their experts are on
/// the card. Every other layer is with the Sparks alone.
struct Start { pinned: &'static [usize], cached: &'static [(usize, bool)] }

/// Runs every kind of step of one start: first without graphs, then decode steps that record them.
fn steps(start: &Start, online: bool, buckets: DecodeGraphBuckets) -> Result<Vec<Step>> {
    let mut cfg = qwen4_moe_test_config()?;
    cfg.ple_layers.clear();
    let manifest = qwen4_moe_head_split_manifest(&cfg, true, true)?;
    let entries = manifest["programs"].as_array().context("programs")?;
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, entries)?;
    fixture.accept_program_launches(&library)?;
    let device = Device { library: &library, id: 0 };
    let programs = device.run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
    let snapshot = tempfile::tempdir()?;
    let (driver, _stream) = online.then(|| build_single_card_driver(&library, snapshot.path(), "qwen4_moe")).transpose()?
        .map(|(driver, stream, _)| (driver, stream)).unzip();

    let one = || Allocation::new(device, 16 << 20, TEST);
    let weights = Qwen4Weights { layers: cfg.attention.iter().map(|&attention| Qwen4Layer::stand_in(device, attention, false)).collect::<Result<_>>()?,
        peer_layers: Vec::new(), mixer: [one()?, one()?, one()?], head: Qwen4Head::Bf16(one()?), mtp: None };
    let path = snapshot.path().join("embedding.bin");
    std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
    let source = EmbedSource { path, offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embedding".into() };
    let (embedding, ()) = device.run(|| TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(())))?;
    let units = (4 * UNIT).div_ceil(UNIT_ROWS) as u32;
    let mut engine = Qwen4Engine::new_placed_with_decode_rows(&library, cfg.clone(), weights, None, &[0; LAYERS.len()],
        &[(device, &programs, Rc::new(Stream::new(device)?))], 4 * UNIT, 4 * UNIT, Some(PrefillShape { unit_rows: UNIT as u64, waves: 2 }),
        (units as usize + 2) * UNIT_PAGES, 3, DECODE_ROWS, cuteafd_core::GqaRowServingLayout::Fp8, embedding)?;
    engine.spark_bf16 = true;
    engine.target_head_override = Some(crate::shared::target_head::TargetHead::Exact);

    let ran = Rc::new(RefCell::new(Vec::new()));
    let mut on_card = start.pinned.iter().copied().chain(start.cached.iter().map(|&(layer, _)| layer)).collect::<Vec<_>>();
    on_card.sort_unstable();
    let lane = Recorder { layers: on_card, output: Allocation::new(device, UNIT * cfg.hidden * 4, TEST)?, ran: ran.clone() };
    let stride = cuteafd_core::expert_cache::resident_bitset_words(cfg.experts) * 8;
    let layers = start.cached.iter().enumerate().map(|(at, &(layer, whole))| (layer, (at * stride, whole))).collect::<BTreeMap<_, _>>();
    let partial = (!layers.is_empty()).then(|| PartialExpertCache::for_test(device, layers, DECODE_ROWS * cfg.hidden * 2, driver)).transpose()?;
    let mut names = BTreeMap::new();
    if let Some(partial) = &partial { names.insert(partial.rtx_ids_buffer().ptr as usize, "the card's routes".to_string()); }
    let mock = MockExchange::new_with_masks(&library, 0, 2, UNIT, cfg.hidden * 2, cfg.topk, cfg.hidden * 2, true, false, Some(bind_reply_reduce(&programs)?))?;
    engine.set_experts(Experts::Hybrid(HybridExperts { partial: partial.map(RefCell::new),
        local: Some(LocalRouted::Whole(Whole::on_host(&library, 0, Box::new(lane), cfg.hidden, UNIT)?)), local_layers: start.pinned.to_vec(),
        transport: vec![RefCell::new(SparkLink::over_mock(&library, mock, UNIT, cfg.hidden * 2)?)], mtp: None, terminal: None }));
    // Every step has to read by itself what the card holds.
    let forget = |engine: &Qwen4Engine<'_>| drop(engine.card_layers.replace(CardLayers::new(start.pinned.iter().copied().collect(), None)));

    engine.prepare_serving_workspaces()?;
    for (name, slot) in [("decode", &engine.decode_workspace), ("prefill", &engine.workspace)] {
        let w = slot.borrow();
        let w = w.as_ref().context("no workspace")?;
        for (kind, buffer) in [("rows", &w.x), ("routes", &w.route_ids), ("weights", &w.route_weights)] {
            names.insert(buffer.buffer.ptr as usize, format!("{kind} of {name}"));
        }
        library.copy_h2d(w.route_ids.buffer, &(0..w.route_ids.buffer.bytes / 4).flat_map(|n| ((n * 3) as u32 % cfg.experts as u32).to_ne_bytes()).collect::<Vec<u8>>())?;
    }
    let request = |units, slot| Qwen4Placement::new(units, slot, NgramHistory(vec![1; 2]));
    let mut requests = [request((0..units).collect(), 0), request(vec![units], 1), request(vec![units + 1], 2)];
    let mut trace = Trace::new(&fixture, &library);
    fixture.trace_program_launches(&library)?;
    fixture.configure_capture_nodes(&library, 3)?;
    let mut out = Vec::new();
    for name in ["prefill", "packed prefill", "scoring", "decode", "decode of two", "decode with graphs", "decode with the same graphs"] {
        if name == "decode with graphs" {
            engine.use_graphs = true;
            engine.configure_buckets(buckets, true, None)?;
            engine.moe_graph_reserves = Some(vec![qwen4_moe_resolve_reserve_for_cut(QwenGraphShapeKey::SingleSparks, 0, None).map_err(anyhow::Error::msg)?]);
            engine.configure_graph_cache()?;
            engine.graph_warmed.set(true);
        }
        ran.borrow_mut().clear();
        forget(&engine);
        let [long, short, other] = &mut requests;
        let ([own, _], graphs) = trace.of(|| {
            match name {
                "prefill" => drop(engine.prefill_device(long, &[0; CALL], None, None, 1)?),
                "packed prefill" => {
                    let mut drafts = [MtpSeq::default(), MtpSeq::default()];
                    let [first, second] = &mut drafts;
                    let seq = |placement, draft| PrefillSeq { placement, tokens: &[0; 90][..], start: 0, next: None, draft, neural: false };
                    let done = engine.prefill_packed(&mut [seq(short, first), seq(other, second)], &mut |_, _| Ok(Ok(())))?;
                    ensure!(done.iter().all(Result::is_ok), "a packed prompt failed");
                }
                "scoring" => {
                    let scoring = crate::shared::probe::ScoringRows { consumer: &None, position: 0 };
                    drop(engine.prefill_consumer(short, &[0; 20], None, None, 20, scoring)?);
                }
                "decode of two" => drop(engine.verify_device(&mut [(long, &[0; 2][..]), (other, &[0; 3])], false)?),
                _ => drop(engine.verify_device(&mut [(long, &[0][..])], false)?),
            }
            engine.drain_state()
        }).with_context(|| name)?;
        let sent = engine.spark_link(0).context("no Sparks")?.borrow().mock.as_ref().unwrap().take_captured().iter()
            .map(|wave| (wave.header.layer_id as usize, wave.header.row_count as usize, wave.route_masks.is_some())).collect();
        let called = |ptr: usize| names.get(&ptr).cloned().unwrap_or_else(|| "a part of the step's rows".into());
        let card = ran.borrow().iter().map(|&(layer, rows, phase, [input, ids, weights])| {
            (layer, rows, format!("{phase:?}"), called(ids), format!("{}, {}", called(input), called(weights)))
        }).collect();
        out.push(Step { name, sent, card, own: own.iter().map(|launch| launch.index).collect(), graphs });
    }
    Ok(out)
}

#[test]
fn complete_layers_run_like_pinned_ones() -> Result<()> {
    const CHILD: &str = "CUTEAFD_QWEN4_COMPLETE_LAYER_CHILD";
    const RAN: &str = "Qwen4 MoE ran its complete layers";
    // The expert geometry belongs to the process, so the test runs in its own.
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::qwen4::engine::complete_layer_tests::complete_layers_run_like_pinned_ones", "--nocapture"])
            .env(CHILD, "1").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::QWEN4_MOE).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    // Layer 1 is partly on the card, layer 2 is whole there, and the others are with the Sparks alone. Then the first and the last
    // are whole around a partial one. At last all are whole, by the cache alone or beside pinned ones.
    for (whole, filled, pinned) in [
        (&[2][..], Start { pinned: &[], cached: &[(1, false), (2, true)] }, Start { pinned: &[2], cached: &[(1, false)] }),
        (&[0, 3], Start { pinned: &[], cached: &[(0, true), (1, false), (3, true)] }, Start { pinned: &[0, 3], cached: &[(1, false)] }),
        (&LAYERS, Start { pinned: &[], cached: &[(0, true), (1, true), (2, true), (3, true)] }, Start { pinned: &LAYERS, cached: &[] }),
        (&LAYERS, Start { pinned: &[0, 1], cached: &[(2, true), (3, true)] }, Start { pinned: &LAYERS, cached: &[] }),
    ] {
        let partly = filled.cached.iter().filter(|(_, whole)| !whole).map(|(layer, _)| *layer).collect::<Vec<_>>();
        for (online, buckets) in [(false, DecodeGraphBuckets::Off), (false, DecodeGraphBuckets::On), (true, DecodeGraphBuckets::Off), (true, DecodeGraphBuckets::On)] {
            // Without a partial layer nothing swaps, and a start has no driver.
            if online && partly.is_empty() { continue; }
            let label = format!("{whole:?} whole, online {online}, graphs of row counts {buckets:?}");
            let filled = steps(&filled, online, buckets).with_context(|| label.clone())?;
            let pinned = steps(&pinned, online, buckets).with_context(|| format!("{label}: pinned"))?;
            for step in &filled {
                let label = format!("{label}: {}", step.name);
                let decodes = step.name.starts_with("decode");
                let units = if step.name == "prefill" { 3 } else { 1 };
                assert_eq!(step.sent.len(), units * (LAYERS.len() - whole.len()), "{label}: {:?}", step.sent);
                assert!(step.sent.iter().all(|&(layer, _, masked)| !whole.contains(&layer) && masked == (decodes && partly.contains(&layer))),
                    "{label}: {:?}", step.sent);
                // A whole layer runs on the card with the step's own routes, in a graph of exactly these rows within the graph.
                for layer in LAYERS {
                    let own = step.card.iter().filter(|launch| launch.0 == layer).collect::<Vec<_>>();
                    let (whole, masked) = (whole.contains(&layer), decodes && partly.contains(&layer));
                    let replayed = whole && buckets == DecodeGraphBuckets::Off && step.name == "decode with the same graphs";
                    assert_eq!(own.len(), if (whole || masked) && !replayed { units } else { 0 }, "{label}: layer {layer}: {own:?}");
                    assert!(own.iter().all(|launch| (launch.3 == "the card's routes") == masked), "{label}: layer {layer}: {own:?}");
                }
                assert_eq!(step.graphs > 0, step.name == "decode with graphs", "{label}: {}", step.graphs);
            }
            assert_eq!(filled, pinned, "{label}");
        }
    }
    println!("{RAN}");
    Ok(())
}
