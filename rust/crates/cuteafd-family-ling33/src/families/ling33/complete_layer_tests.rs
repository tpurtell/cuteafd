//! Layers of the expert cache whose every expert is on the card (#1775): all steps of the small Ling-3.3-flash run them as they
//! run layers pinned with `--rtx-expert-layers`. The expert programs are real ones that compute nothing.
use super::{experts::OnCards, layers::Buf, scheduler::fixture::{on_cards_drafting, Extra, Rig, Setup, MARKS},
    split_prefill_tests::{mount, UNIT}};
use crate::shared::{
    decode_graph::sections::testing::GRAPHS,
    experts::{cache::CardLayers, rtx::RtxExpertLayer as _},
    draft::state::DraftState,
    qwen::scheduler::{Backend as _, PrefillSeq},
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use std::{collections::{BTreeMap, BTreeSet}, ops::Range};

/// Two units of 256 rows and a short one.
const CALL: usize = 2 * UNIT + 44;
const LAYERS: [usize; 3] = [1, 2, 3];

/// What one step did. Operands of the experts' programs go by the step's buffers, which lie elsewhere in every start.
#[derive(Debug, PartialEq)]
struct Step {
    name: &'static str,
    /// Requests to the Sparks: layer, rows, and whether the card computes some of their routes.
    sent: Vec<(usize, usize, bool)>,
    /// What the experts' programs on the card launched: the program, the kind of launch, its rows, the layer and the operands.
    card: Vec<(usize, char, usize, Option<usize>, BTreeSet<String>)>,
    /// The step's own programs.
    own: Vec<u32>,
}

/// Who has the experts of a start: the layers pinned whole, and how many experts the cache has of its layers. Every other layer
/// is with the Sparks alone.
struct Start { pinned: &'static [usize], cached: fn(usize) -> Vec<(usize, usize)> }

/// Runs every kind of step of one start, first without graphs and then a decode step with them. The launches that the graphs
/// were cut from come with it.
fn steps(start: &Start, online: bool, split: bool) -> Result<(Vec<Step>, Vec<Range<usize>>)> {
    let setup = Setup { gpus: 1, waves: 2, plan: |_, planned| planned, marks: MARKS, sparks: &LAYERS, kv: MlaKvLayout::Fp8 };
    let mut out = Vec::new();
    let mut sections = Vec::new();
    on_cards_drafting(setup, Extra { programs: vec![reply_reduce_manifest_entry(UNIT)], ..Default::default() }, |mut rig| {
        let (fixture, library) = rig.fixture();
        let (experts, topk, hidden, layers) = (rig.cfg().experts, rig.cfg().topk, rig.cfg().hidden, rig.backend.engine().list.layers.iter()
            .filter(|layer| layer.routed).map(|layer| layer.layer).collect::<Vec<_>>());
        assert_eq!(layers, LAYERS);
        let cached = (start.cached)(experts);
        let mounted = mount(&rig, start.pinned, &cached, split, online)?;
        let (modules, lane, partial) = (mounted.modules, mounted.lane, mounted.partial);

        let on_card = start.pinned.iter().copied().chain(cached.iter().map(|(layer, _)| *layer)).collect::<Vec<_>>();
        let maps = on_card.iter().map(|&layer| Ok((lane.fitq2_swap_target(layer)?.context("no slots")?.descriptor_map.ptr as usize, layer)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut names = BTreeMap::new();
        if let Some(partial) = &partial {
            names.insert(partial.rtx_ids().buffer.ptr as usize, "the card's routes".to_string());
            names.insert(partial.hot_plus_shared().buffer.ptr as usize, "the card's sum".into());
            if let Some(split) = partial.prefill_split() {
                names.insert(split.planes(0).next().context("no route ids")?.1.buffer.ptr as usize, "the card's routes".into());
            }
        }
        let engine = rig.backend.engine();
        for wave in 0..3 {
            for buf in [Buf::Wire, Buf::RouteIds, Buf::RouteWeights, Buf::Shared, Buf::Delta] {
                names.insert(engine.buffer(0, wave, buf)?.ptr as usize, format!("{buf:?} {wave}"));
            }
            let ids = engine.buffer(0, wave, Buf::RouteIds)?;
            library.copy_h2d(ids, &(0..ids.bytes / 4).flat_map(|n| ((n * 3 + wave) as u32 % experts as u32).to_ne_bytes()).collect::<Vec<u8>>())?;
        }
        let exchange = MockExchange::new_with_masks(rig.library_arc, engine.lead().stream.device.id, engine.waves(), UNIT, hidden * 2, topk,
            hidden + hidden / 32, true, false, Some(bind_reply_reduce(rig.programs)?))?;
        rig.backend.host().put_experts(engine, OnCards::Fitq(vec![lane]))?;
        rig.backend.host().recorded = None;
        rig.backend.host().test_exchange = Some(exchange);
        if let Some(partial) = partial { rig.backend.host().install_test_partial_cache(partial); }
        let pinned = start.pinned.iter().copied().collect::<BTreeSet<_>>();
        // Every step has to read by itself what the card holds.
        let forget = |rig: &Rig<'_>| rig.backend.host().onboard = CardLayers::new(pinned.clone(), None);

        let mut requests = [rig.request(0, CALL + 300)?, rig.request(1, 200)?, rig.request(2, 200)?];
        let mut run = |rig: &Rig<'_>, name: &'static str| -> Result<()> {
            rig.backend.engine().drain()?;
            modules.iter().try_for_each(|module| Fixture::take_exl3_launches(module).map(drop))?;
            rig.backend.host().test_exchange.as_ref().unwrap().take_captured();
            rig.record()?;
            forget(rig);
            let pool = &rig.pages;
            let [long, short, other] = &mut requests;
            match name {
                "prefill" => drop(rig.backend.prefill_device(long, &[10; CALL], 1, pool)?),
                "packed prefill" => {
                    let mut drafts = [DraftState::default(), DraftState::default()];
                    let [first, second] = &mut drafts;
                    let mut sequences = [(short, first), (other, second)].map(|(placement, draft)| PrefillSeq { placement, draft, start: 0, tokens: &[11; 90],
                        next: None, neural: false });
                    let done = rig.backend.prefill_packed(&mut sequences, pool, &mut |_, _| Ok(Ok(())))?;
                    ensure!(done.iter().all(Result::is_ok), "a packed prompt failed");
                }
                "prefill alone" => rig.backend.prefill_alone(other, &[12; 30], pool)?,
                "scoring" => drop(rig.backend.prefill_device(short, &[12; 20], 20, pool)?),
                "decode of two" => drop(rig.backend.score_device(&mut [(long, &[14, 15]), (other, &[16; 3])], pool)?),
                _ => drop(rig.backend.score_device(&mut [(long, &[13])], pool)?),
            }
            rig.backend.engine().drain()?;
            let sent = rig.backend.host().test_exchange.as_ref().unwrap().take_captured().iter()
                .map(|wave| (wave.header.layer_id as usize, wave.header.row_count as usize, wave.route_masks.is_some())).collect();
            let mut card = Vec::new();
            for (program, module) in modules.iter().enumerate() {
                card.extend(Fixture::take_exl3_launches(module)?.into_iter().map(|launch| (program, launch.kind, launch.rows,
                    launch.ptrs.iter().find_map(|ptr| maps.get(ptr)).copied(), launch.ptrs.iter().filter_map(|ptr| names.get(ptr)).cloned().collect())));
            }
            out.push(Step { name, sent, card, own: fixture.program_launches(library)?.iter().map(|launch| launch.index).collect() });
            Ok(())
        };
        for name in ["prefill", "packed prefill", "prefill alone", "scoring", "decode", "decode of two"] {
            run(&rig, name).with_context(|| name)?;
        }
        // The start makes the graphs, before which it runs a step.
        fixture.trace_program_launches(library)?;
        fixture.configure_capture_nodes(library, 3)?;
        forget(&rig);
        rig = rig.with_graphs()?;
        sections = rig.backend.engine().graphs.as_ref().context("no graphs")?.sections.iter().map(|section| section.ops.clone()).collect();
        run(&rig, "decode with graphs")
    })?;
    Ok((out, sections))
}

#[test]
fn complete_layers_run_like_pinned_ones() -> Result<()> {
    // The expert geometry belongs to the process, so the test runs in its own.
    const CHILD: &str = "CUTEAFD_LING33_COMPLETE_LAYER_CHILD";
    const RAN: &str = "Ling-3.3 ran its complete layers";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::ling33::complete_layer_tests::complete_layers_run_like_pinned_ones", "--nocapture"])
            .env(CHILD, "1").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    // Layer 1 is partly on the card, layer 2 is whole there, and layer 3 is with the Sparks alone.
    let some = (vec![2], [Start { pinned: &[], cached: |experts| vec![(1, experts / 2), (2, experts)] },
        Start { pinned: &[2], cached: |experts| vec![(1, experts / 2)] }]);
    // The first and the last layer are whole, and only the one between them needs the Sparks.
    let most = (vec![1, 3], [Start { pinned: &[], cached: |experts| vec![(1, experts), (2, experts - 3), (3, experts)] },
        Start { pinned: &[1, 3], cached: |experts| vec![(2, experts - 3)] }]);
    // The cache completes every layer, or the last one beside pinned ones, and then no step needs a Spark.
    let all = (LAYERS.to_vec(), [Start { pinned: &[], cached: |experts| LAYERS.map(|layer| (layer, experts)).to_vec() }, Start { pinned: &LAYERS, cached: |_| Vec::new() }]);
    let last = (LAYERS.to_vec(), [Start { pinned: &[1, 2], cached: |experts| vec![(3, experts)] }, Start { pinned: &LAYERS, cached: |_| Vec::new() }]);
    for (whole, [filled, pinned]) in [some, most, all, last] {
        // With a split the card also computes its experts of the other layers in prefill.
        for (online, split) in [(false, false), (true, false), (false, true), (true, true)] {
            let label = format!("{whole:?} whole, online {online}, split {split}");
            if whole.len() == LAYERS.len() && split { continue; }
            let cached = (filled.cached)(16).into_iter().map(|(layer, _)| layer).filter(|layer| !whole.contains(layer)).collect::<Vec<_>>();
            let (filled, cut) = steps(&filled, online, split).with_context(|| label.clone())?;
            let (pinned, cut_pinned) = steps(&pinned, online, split).with_context(|| format!("{label}: pinned"))?;
            for step in &filled {
                let label = format!("{label}: {}", step.name);
                let masked = |layer: usize| cached.contains(&layer) && (split || step.name.starts_with("decode"));
                let units = if step.name == "prefill" { 3 } else { 1 };
                assert_eq!(step.sent.len(), units * (LAYERS.len() - whole.len()), "{label}");
                assert!(step.sent.iter().all(|&(layer, _, mask)| !whole.contains(&layer) && mask == masked(layer)), "{label}: {:?}", step.sent);
                // A whole layer runs on the card with the step's own routes, and writes what the step goes on with.
                let cores = step.card.iter().filter(|launch| launch.1 == 'c').collect::<Vec<_>>();
                for layer in LAYERS {
                    let own = cores.iter().filter(|launch| launch.3 == Some(layer)).collect::<Vec<_>>();
                    assert_eq!(own.len(), if whole.contains(&layer) || masked(layer) { units } else { 0 }, "{label}: layer {layer}");
                    assert!(own.iter().all(|launch| launch.4.contains("the card's routes") == masked(layer)), "{label}: layer {layer}: {own:?}");
                }
            }
            assert_eq!(filled, pinned, "{label}");
            assert_eq!(cut, cut_pinned, "{label}: graphs");
        }
    }
    println!("{RAN}");
    Ok(())
}
