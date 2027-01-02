//! Layers of the expert cache whose every expert is on the card (#1775): all steps of a small engine run them as they run
//! layers pinned with `--rtx-expert-layers`. The programs are those of the stub library and compute nothing.

use super::{prime_tests::{shaped_engine, Shape}, *};
use crate::shared::{decode_graph::sections::testing::{Trace, GRAPHS},
    experts::cache::{test_pull_harness::build_single_card_driver, CardLayers}, memory::{device::{Allocation, Device}, TEST},
    placement::layers::{BackendLayers, ExpertRouting}, spark_intake::SparkLink,
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange}};
use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture};
use cuteafd_loader_glm5_flash::{placement::families::glm5_flash::admission::GlmfGraphs, serving_capacity::glmf_graphs};
use cuteafd_loader_placement::placement::{graph_reserve, ExpertHome, LayerAssignment, LayerMode, FfnMode};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// Layers with experts. The first layer is dense.
const LAYERS: [usize; 3] = [1, 2, 3];
const UNIT: usize = 512;
/// Two full units and a short one that takes the first one's slot again.
const CALL: usize = 2 * UNIT + 44;

/// What the experts on the card were asked for: layer, rows, phase, and whether the routes and rows are the step's own.
type Launch = (usize, usize, String, String, String);

/// A lane that writes down what it launches.
struct Recorder<'a> { layers: Vec<usize>, output: Allocation<'a>, ran: Rc<RefCell<Vec<(usize, usize, UsagePhase, [usize; 3])>>> }

impl RtxExpertLayer for Recorder<'_> {
    fn shard(&self) -> RtxShard { RtxShard::Whole }
    fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
    fn uses_fp8_input(&self) -> bool { true }
    fn layers(&self) -> &[usize] { &self.layers }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        anyhow::bail!("a launch without its phase")
    }
    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput, routes: Routes, _: *mut c_void,
        _: &mut dyn FnMut()) -> Result<()> {
        let ExpertInput::Fp8K32(input) = input else { anyhow::bail!("FP8 rows") };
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

fn manifest() -> Vec<serde_json::Value> {
    let program = |name: &str, pointers: &[&str], scalars: usize| json!({"name": format!("glmf_{name}"), "capacity_rows": 4096,
        "geometry": {}, "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
        "scalars": vec![json!({"type": "int32"}); scalars], "scratch_bytes_at_capacity": {}});
    let site = ["fn", "scale", "base", "norm"];
    let ffn = ["x", "w_gate_up_fp8", "w_gate_up_scale", "w_down_fp8", "w_down_scale", "out", "scratch"];
    let kda = ["x", "w_in", "w_in_fp8", "w_in_scale", "w_fg", "conv_w", "a_log", "dt_bias", "o_norm", "w_o", "w_o_fp8", "w_o_scale",
        "conv_state", "state", "slots", "seq_first", "out"];
    let mut entries = vec![program("router_scores", &["x", "w", "logits"], 1),
        program("expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], 2),
        program("add", &["a", "b", "out"], 1),
        program("head", &["streams", "weight", "out"], 1),
        program("head_fp8", &["x", "w_fp8", "scale", "logits"], 1),
        program("mhc_pre", &[&["residual"], &site[..], &["post", "comb", "y", "scratch"]].concat(), 1),
        program("mhc_post", &["x", "residual", "prev_post", "prev_comb", "out"], 1)];
    for (cap, mode) in [("m64", "decode"), ("m4096", "prefill")] {
        entries.push(program(&format!("mhc_post_pre_{cap}"), &[&["x", "residual", "prev_post", "prev_comb"], &site[..],
            &["residual_out", "post", "comb", "y", "scratch"]].concat(), 1));
        // Decode has scales by row and keeps a record of its rows.
        let prefill = kda.map(|name| match name { "w_in_scale" => "w_in_kscale", "w_o_scale" => "w_o_kscale", name => name });
        entries.push(if mode == "decode" { program("kda_m64", &[&kda[..], &["replay", "scratch"]].concat(), 3) }
            else { program("kda_m4096", &[&prefill[..], &["scratch"]].concat(), 2) });
        for inter in [2048, 12288] { entries.push(program(&format!("ffn_i{inter}_{cap}"), &ffn, 2)); }
        for name in ["mla_producer", "o", "index_producer"] { entries.push(program(&format!("{name}_{cap}"), &[], 0)); }
        for name in ["sparse_mla", "index_topk"] { entries.push(program(&format!("{name}_{mode}_{cap}"), &[], 0)); }
    }
    // Graphs of a row count hold the programs that read from the card how many rows count.
    entries.extend(entries.clone().into_iter().map(|mut entry| {
        entry["name"] = format!("{}_live", entry["name"].as_str().unwrap()).into();
        entry["pointers"].as_array_mut().unwrap().push(json!({"name": "live_rows_ptr"}));
        entry
    }));
    entries.push(reply_reduce_manifest_entry(UNIT));
    entries
}

/// Runs every kind of step of one start: first without graphs, then decode steps that record them.
fn steps(start: &Start, online: bool) -> Result<Vec<Step>> {
    let fixture = Fixture::build_with_live_rows()?;
    let library = std::sync::Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    let entries = manifest();
    fixture.register_programs(&library, &entries)?;
    fixture.accept_program_launches(&library)?;
    let programs = library.programs()?.with_manifest_value(json!({"families": {}, "programs": entries}))?;
    let device = Device { library: &library, id: 0 };
    let snapshot = tempfile::tempdir()?;
    let (driver, _stream) = online.then(|| build_single_card_driver(&library, snapshot.path(), "glm5_flash")).transpose()?
        .map(|(driver, stream, _)| (driver, stream)).unzip();

    let mut engine = shaped_engine(&library, &programs, Shape { layers: 1 + LAYERS.len(), context: 4 * UNIT, unit_rows: UNIT, waves: 2,
        page_units: (4 * UNIT).div_ceil(UNIT_ROWS) + 2, slots: 3,
        experts: StepExperts { local_fp8: false, spark: true, tp2: false } })?;
    let (hidden, topk, experts) = (engine.cfg.hidden, engine.cfg.topk, engine.cfg.experts);
    // The stub library has no BF16 head.
    let operand = |bytes| Ok::<_, anyhow::Error>(DeviceAllocation::from_allocation(Allocation::new(device, bytes, TEST)?));
    engine.weights.head = GlmfHead::Fp8 { values: operand(engine.cfg.vocab_size * hidden)?, scales: operand(engine.cfg.vocab_size * (hidden / 128) * 4)? };
    let ran = Rc::new(RefCell::new(Vec::new()));
    let mut on_card = start.pinned.iter().copied().chain(start.cached.iter().map(|&(layer, _)| layer)).collect::<Vec<_>>();
    on_card.sort_unstable();
    // SAFETY: every operand of the sums is the fixture's host memory.
    let lane = Rc::new(LocalLane { combine: unsafe { FusedCombine::from_host_kernels_for_tests(&library, ExchangeDtype::Bf16) },
        experts: RefCell::new(Box::new(Recorder { layers: on_card, output: Allocation::new(device, UNIT * hidden * 4, TEST)?, ran: ran.clone() })) });
    let small = |bytes| Dev::new(&library, bytes, TEST);
    if !start.cached.is_empty() {
        let stride = cuteafd_core::expert_cache::resident_bitset_words(experts) * 8;
        engine.static_partial = Some(StaticPartialCache {
            online: driver.map(RefCell::new), fixed_use: None,
            whole: Experts::LocalNative(Rc::clone(&lane)), lane: Rc::clone(&lane), bitsets: small(stride * start.cached.len())?,
            layers: start.cached.iter().enumerate().map(|(at, &(layer, whole))| (layer, (at * stride, whole))).collect(),
            first_layer: start.cached[0].0, max_rows: DECODE_ROWS, rtx_ids: small(DECODE_ROWS * topk * 4)?, cold_masks: small(DECODE_ROWS * 4)?,
            hot_plus_shared: small(DECODE_ROWS * hidden * 2)?, trace: None });
    }
    if !start.pinned.is_empty() { engine.local = Some((start.pinned.to_vec(), Experts::LocalNative(lane))); }
    let on_sparks = LAYERS.into_iter().filter(|layer| !start.pinned.contains(layer)).collect::<Vec<_>>();
    let mock = MockExchange::new_with_masks(&library, 0, 2, UNIT, hidden * 2, topk, hidden + hidden / 32, true, false, Some(bind_reply_reduce(&programs)?))?;
    engine.experts = Some(Experts::Spark { transport: RefCell::new(SparkLink::over_mock(&library, mock, UNIT, hidden * 2)?), decode_handoff: DECODE_ROWS });
    let homes = (0..=LAYERS.len()).map(|layer| LayerAssignment { mode: LayerMode::Whole { gpu: 0, ffn: FfnMode::Split },
        experts: if layer == 0 { ExpertHome::Dense } else if start.pinned.contains(&layer) { ExpertHome::RtxWhole { gpu: 0 } } else { ExpertHome::Spark } })
        .collect::<Vec<_>>();
    let dense = engine.weights.layers.iter().map(|layer| layer.dense).collect::<Vec<_>>();
    engine.expert_routing = Some(ExpertRouting::bind(&homes, &dense, &[BackendLayers { home: ExpertHome::RtxWhole { gpu: 0 }, layers: start.pinned },
        BackendLayers { home: ExpertHome::Spark, layers: &on_sparks }])?);
    let pinned = start.pinned.iter().copied().collect::<BTreeSet<_>>();
    // Every step has to read by itself what the card holds.
    let forget = |engine: &GlmfEngine<'_>| drop(engine.card_layers.replace(CardLayers::new(pinned.clone(), None)));

    let mut names = BTreeMap::new();
    if let Some(partial) = &engine.static_partial { names.insert(partial.rtx_ids.buffer.ptr as usize, "the card's routes".to_string()); }
    {
        let (decode, lanes) = (engine.decode_workspace_of(0)?, engine.prefill_slots_of(0, 2)?);
        for (name, w) in decode.iter().map(|w| ("decode".to_string(), w)).chain(lanes.iter().enumerate().map(|(at, w)| (format!("unit {at}"), w))) {
            for (kind, buffer) in [("wire", &w.wire), ("routes", &w.route_ids), ("weights", &w.route_weights)] {
                names.insert(buffer.buffer.ptr as usize, format!("{kind} of {name}"));
            }
            library.copy_h2d(w.route_ids.buffer, &(0..w.route_ids.buffer.bytes / 4).flat_map(|n| ((n * 3) as u32 % experts as u32).to_ne_bytes()).collect::<Vec<u8>>())?;
        }
    }
    let mut allocator = Allocator::new(engine.pages, engine.slots);
    let mut requests = [allocator.admit(4 * UNIT)?, allocator.admit(UNIT_ROWS)?, allocator.admit(UNIT_ROWS)?];
    let mut trace = Trace::new(&fixture, &library);
    fixture.trace_program_launches(&library)?;
    fixture.configure_capture_nodes(&library, 3)?;
    let mut out = Vec::new();
    for name in ["prefill", "packed prefill", "scoring", "decode", "decode of two", "decode with graphs", "decode with the same graphs"] {
        if name == "decode with graphs" {
            let policy = graph_reserve::current_working_set(0, glmf_graphs::working_set_for_rows(1, false, 0, DECODE_ROWS as u64))?;
            engine.configure_graph_cache(&GlmfGraphs { policies: vec![policy], executables: vec![1], bootstraps: vec![glmf_graphs::bootstrap_bytes(1, true, 0)] })?;
            engine.decode_buckets_active.set(true);
        }
        ran.borrow_mut().clear();
        forget(&engine);
        let [long, short, other] = &mut requests;
        let ([own, _], graphs) = trace.of(|| {
            match name {
                "prefill" => drop(engine.prefill_device(long, &[0; CALL])?),
                "packed prefill" => {
                    let (_, done) = engine.prefill_packed(&mut [(short, &[0; 90][..]), (other, &[0; 90][..])], &mut |_, _| Ok(Ok(())))?;
                    ensure!(done.iter().all(Result::is_ok), "a packed prompt failed");
                }
                "scoring" => drop(engine.prefill_forced(short, &[0; 20], None, None, true)?),
                "decode of two" => drop(engine.decode_step(&mut [(long, 2), (other, 3)], &[0; 5], None, false, None, None, false)?),
                _ => drop(engine.decode_step(&mut [(long, 1)], &[0], None, false, None, None, false)?),
            }
            engine.synchronize()
        }).with_context(|| name)?;
        let Some(Experts::Spark { transport, .. }) = &engine.experts else { unreachable!() };
        let sent = transport.borrow().mock.as_ref().unwrap().take_captured().iter()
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
    const CHILD: &str = "CUTEAFD_GLMF_COMPLETE_LAYER_CHILD";
    const RAN: &str = "GLM-5.3-Flash ran its complete layers";
    // The expert geometry belongs to the process, so the test runs in its own.
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::glm5_flash::engine::complete_layer_tests::complete_layers_run_like_pinned_ones", "--nocapture"])
            .env(CHILD, "1").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    // Layer 1 is partly on the card, layer 2 is whole there, and layer 3 is with the Sparks alone. Then the first and the last
    // are whole around a partial one. At last all are whole, by the cache alone or beside pinned ones.
    for (whole, filled, pinned) in [
        (&[2][..], Start { pinned: &[], cached: &[(1, false), (2, true)] }, Start { pinned: &[2], cached: &[(1, false)] }),
        (&[1, 3], Start { pinned: &[], cached: &[(1, true), (2, false), (3, true)] }, Start { pinned: &[1, 3], cached: &[(2, false)] }),
        (&LAYERS, Start { pinned: &[], cached: &[(1, true), (2, true), (3, true)] }, Start { pinned: &LAYERS, cached: &[] }),
        (&LAYERS, Start { pinned: &[1, 2], cached: &[(3, true)] }, Start { pinned: &LAYERS, cached: &[] }),
    ] {
        let partly = filled.cached.iter().filter(|(_, whole)| !whole).map(|(layer, _)| *layer).collect::<Vec<_>>();
        for online in [false, true] {
            // Without a partial layer nothing swaps, and a start has no driver.
            if online && partly.is_empty() { continue; }
            let label = format!("{whole:?} whole, online {online}");
            let filled = steps(&filled, online).with_context(|| label.clone())?;
            let pinned = steps(&pinned, online).with_context(|| format!("{label}: pinned"))?;
            for step in &filled {
                let label = format!("{label}: {}", step.name);
                let decodes = step.name.starts_with("decode");
                let units = if step.name == "prefill" { 3 } else { 1 };
                assert_eq!(step.sent.len(), units * (LAYERS.len() - whole.len()), "{label}: {:?}", step.sent);
                assert!(step.sent.iter().all(|&(layer, _, masked)| !whole.contains(&layer) && masked == (decodes && partly.contains(&layer))),
                    "{label}: {:?}", step.sent);
                // A whole layer runs on the card with the step's own routes. A graph runs its experts where it was recorded.
                for layer in LAYERS {
                    let own = step.card.iter().filter(|launch| launch.0 == layer).collect::<Vec<_>>();
                    let (whole, masked) = (whole.contains(&layer), decodes && partly.contains(&layer));
                    let replayed = whole && step.name == "decode with the same graphs";
                    assert_eq!(own.len(), if (whole || masked) && !replayed { units } else { 0 }, "{label}: layer {layer}: {own:?}");
                    assert!(own.iter().all(|launch| (launch.3 == "the card's routes") == masked), "{label}: layer {layer}: {own:?}");
                }
                // One graph for every layer and the head.
                assert_eq!(step.graphs, if step.name == "decode with graphs" { 2 + LAYERS.len() } else { 0 }, "{label}");
            }
            assert_eq!(filled, pinned, "{label}");
        }
    }
    println!("{RAN}");
    Ok(())
}
