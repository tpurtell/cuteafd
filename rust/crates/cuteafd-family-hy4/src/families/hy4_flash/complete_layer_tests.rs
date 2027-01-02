//! Layers of the expert cache whose every expert is on the card (#1775): all steps of a Hy4-flash engine of five layers run them
//! as they run layers pinned with `--rtx-expert-layers`. The programs are those of the stub library and compute nothing.

use super::*;
use crate::shared::{decode_graph::sections::testing::{Trace, GRAPHS}, experts::cache::test_pull_harness::build_single_card_driver, memory::TEST,
    prefill_pipeline::sequence_units, spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange}};
use cuteafd_core::{ExpertGeometry, MlaKvLayout};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_hy4::{families::hy4_flash::engram_remote::test_fixture::write_fp8_engram_part, plan::families::hy4_flash::tests::concurrency_matrix_snapshot, serving_capacity::hy4_graphs::Hy4GraphLayout};
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use serde_json::json;
use std::sync::Arc;

/// Layers with experts. The first layer is dense.
const LAYERS: [usize; 4] = [1, 2, 3, 4];
const UNIT: usize = 512;
/// Two full units and a short one that takes the first one's slot again.
const CALL: usize = 2 * UNIT + 44;
const DECODE: usize = 64;

/// What the experts on the card were asked for: layer, rows, phase, and whether the routes and rows are the step's own.
type Launch = (usize, usize, String, [String; 3]);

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
    let shaped = |name: &str, pointers: &[&str], scalars: &[&str], geometry: serde_json::Value| json!({"name": format!("hy4f_{name}"),
        "capacity_rows": 4096, "geometry": geometry, "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
        "scalars": scalars.iter().map(|kind| json!({"type": kind})).collect::<Vec<_>>(), "scratch_bytes_at_capacity": {}});
    let program = |name: &str, pointers: &[&str], scalars: usize| shaped(name, pointers, &vec!["int32"; scalars], json!({}));
    let site = ["fn", "scale", "base", "norm"];
    let mut entries = vec![
        program("ihc_pre", &[&["residual"], &site[..], &["post_out", "y_out"]].concat(), 1),
        program("ihc_post", &["delta", "residual", "prev_post", "out"], 1),
        program("ihc_post_pre", &[&["delta", "residual", "prev_post"], &site[..], &["residual_out", "post_out", "y_out"]].concat(), 1),
        program("hc_head", &[&["residual"], &site[..], &["collapsed", "out"]].concat(), 1),
        program("engram_head_norm", &["raw", "weights", "out"], 1),
        program("engram_gate_add", &["residual", "keys", "key_bias", "value", "value_bias", "norm_key", "norm_query", "pre_gamma", "hc_scales", "masked"], 1),
        shaped("mla_rank_norm_pack_fp8", &["q_a", "kv_a", "q_norm", "kv_norm", "slots", "positions", "inv_freq", "q_resid", "kv_cache"], &["int32"],
            json!({"kv_cache": "fp8"})),
        program("indexer_query_rope", &["q_raw", "w_raw", "positions", "inv_freq", "q_out", "w_out"], 1),
        program("indexer_pool_group", &["tokens", "w_kv", "w_kg", "ape", "key_norm", "group_positions", "group_slots", "inv_freq", "group_cache"], 1),
        program("indexer_score_groups", &["q_rot", "weights", "group_cache", "page_table", "group_limits", "scores_out"], 3),
        program("indexer_topk_expand", &["scores", "positions", "page_table", "slots_out", "lengths_out"], 3),
        program("route_weights", &["logits", "bias", "ids", "out"], 1),
        program("expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], 2),
        shaped("router", &["x", "w", "logits"], &["int32"], json!({"hidden": 3072, "experts": 512, "skinny_max_rows": 64, "exact_row_cap": 64})),
        reply_reduce_manifest_entry(UNIT)];
    let attention = ["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"];
    for (name, heads, splits, context) in [("dsa_decode", 32, 16, 2048), ("swa_decode", 64, 8, 512), ("swa_extend", 64, 1, 262_144)] {
        entries.push(shaped(&format!("mla_{name}_fp8"), &attention, &["int32", "int32", "int64", "int32"],
            json!({"kv_cache": "fp8", "heads": heads, "num_splits": splits, "max_context": context})));
    }
    for kind in ["dsa", "swa"] {
        entries.push(program(&format!("mla_q_absorb_{kind}"), &["q_raw", "w_uk", "positions", "inv_freq", "query"], 1));
        entries.push(program(&format!("mla_sink_gate_uv_{kind}"), &["attn", "w_uv", "gate", "lse", "sink", "out"], 1));
        for name in ["q_b", "linear_gate", "o_proj"] { entries.push(program(&format!("{name}_{kind}"), &["x", "w", "out"], 1)); }
    }
    for width in ["3072", "128"] { entries.push(program(&format!("rms_norm_{width}"), &["x", "weight", "bias", "cos", "sin", "positions", "out"], 1)); }
    for kind in ["dense", "shared"] {
        entries.push(program(&format!("post_silu_split_{kind}"), &["gate", "up", "out"], 1));
        for name in ["gate_up", "down"] { entries.push(program(&format!("{kind}_{name}"), &["x", "w", "out"], 1)); }
    }
    for name in ["q_a", "kv_a", "indexer_wq_b", "indexer_wk", "indexer_weights", "engram_value", "engram_key", "latent_down", "latent_up"] {
        entries.push(program(name, &["x", "w", "out"], 1));
    }
    entries
}

/// One prefill unit or decode step: `(request, rows)` of every request in it, whose tokens go on from `start`.
fn unit(members: &[(usize, usize, usize)], layers: usize) -> Unit {
    let mut first = 0;
    let segments = members.iter().map(|&(sequence, start, rows)| {
        first += rows;
        UnitSegment { sequence, rows: first - rows..first, tokens: start..start + rows, prompt_end: true, snapshot: false, head: false }
    }).collect();
    Unit { index: 0, sequence: 0, segments, rows: 0..first, layers: 0..layers, slot: 0, barrier: false }
}

/// Runs every kind of step of one start: first without graphs, then decode steps that record them.
fn steps(checkpoint: &Checkpoint, start: &Start, online: bool) -> Result<Vec<Step>> {
    let mut cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
    cfg.layers = 1 + LAYERS.len();
    cfg.sparse_layer.truncate(cfg.layers);
    cfg.dense_layer.truncate(cfg.layers);
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 40)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;
    let entries = manifest();
    fixture.register_programs(&library, &entries)?;
    fixture.accept_program_launches(&library)?;
    let programs = library.programs()?.with_manifest_value(json!({"families": {}, "programs": entries}))?;
    let device = Device { library: &library, id: 0 };
    let dir = tempfile::tempdir()?;
    let (driver, _stream) = online.then(|| build_single_card_driver(&library, dir.path(), "hy4_flash")).transpose()?
        .map(|(driver, stream, _)| (driver, stream)).unzip();

    let mut on_card = start.pinned.iter().copied().chain(start.cached.iter().map(|&(layer, _)| layer)).collect::<Vec<_>>();
    on_card.sort_unstable();
    let (lane, ran) = Exl3Tp2::recording_for_test(device, ExpertGeometry::HY4_FLASH, on_card, UNIT)?;
    let pages = (4 * UNIT).div_ceil(PAGE_ROWS);
    let formats = KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 };
    let mut engine = Hy4Engine::new_multi_golden(&[device], &programs, None, checkpoint, cfg, formats, AttentionPlacement::Heads, UNIT, DECODE, 2,
        pages + 4, 3, 4 * UNIT, 4 * UNIT, 0, false, vec![Some(lane)], 0, Default::default(), None)?;
    // From here on work waits for the events of other streams, as in a server. The load above goes without.
    fixture.peer_ordering_model(&library)?;
    let mock = MockExchange::new_with_masks(&library, 0, 2, UNIT, LATENT_H * 2, TOPK, LATENT_H + LATENT_H / 32, true, false, Some(bind_reply_reduce(&programs)?))?;
    engine.attach_spark(SparkLink::over_mock(&library, mock, UNIT, LATENT_H * 2)?, start.pinned.iter().copied());
    if !start.cached.is_empty() {
        let stride = cuteafd_core::expert_cache::resident_bitset_words(EXPERTS) * 8;
        let layers = start.cached.iter().enumerate().map(|(at, &(layer, whole))| (layer, (at * stride, whole))).collect();
        engine.attach_partial_cache(PartialExpertCache::for_test(device, layers, DECODE, LATENT_H * 2, driver)?)?;
    }
    let shared = &engine.ranks[0].shared;
    let mut names = BTreeMap::from([(shared.wire_in.buffer.ptr as usize, "the step's rows"), (shared.route_ids.buffer.ptr as usize, "the step's routes"),
        (shared.route_weights.buffer.ptr as usize, "the step's weights")]);
    if let Some(partial) = &engine.partial_cache { names.insert(partial.split_buffers(1, TOPK, LATENT_H)?.0.ptr as usize, "the card's routes"); }
    library.copy_h2d(shared.route_ids.buffer, &(0..shared.route_ids.buffer.bytes / 4).flat_map(|n| ((n * 3) as u32 % EXPERTS as u32).to_ne_bytes()).collect::<Vec<u8>>())?;

    let (layers, pad) = (engine.cfg.layers, engine.cfg.engram_pad_id);
    let request = |units, slot| Hy4Placement::new(units, slot, pad);
    let mut requests = [request((0..pages as u32).collect(), 0), request(vec![pages as u32, pages as u32 + 1], 1),
        request(vec![pages as u32 + 2, pages as u32 + 3], 2)];
    let mut trace = Trace::new(&fixture, &library);
    fixture.trace_program_launches(&library)?;
    fixture.configure_capture_nodes(&library, 3)?;
    let mut out = Vec::new();
    // The first decode step with graphs runs without them, as their programs are new.
    for name in ["prefill", "packed prefill", "scoring", "decode", "decode of two", "decode before graphs", "decode with graphs", "decode with the same graphs"] {
        if name == "decode before graphs" { engine.configure_graphs(Hy4GraphLayout::resolve(1, 2), true, false)?; }
        ran.borrow_mut().clear();
        // Every step has to read by itself what the card holds.
        engine.card_layers = CardLayers::new(start.pinned.iter().copied().collect(), None);
        let at = |request: usize| requests[request].len;
        let (units, priority) = match name {
            "prefill" => {
                let mut units = sequence_units(CALL, UNIT, 2, layers)?;
                for part in &mut units {
                    part.segments = vec![UnitSegment { sequence: 0, rows: 0..part.rows.len(), tokens: part.rows.clone(), prompt_end: part.rows.end == CALL,
                        snapshot: false, head: false }];
                }
                (units, ReadPriority::Prefill)
            }
            "packed prefill" => (vec![unit(&[(1, 0, 90), (2, 0, 90)], layers)], ReadPriority::Prefill),
            "scoring" => (vec![unit(&[(1, at(1), 20)], layers)], ReadPriority::Prefill),
            "decode of two" => (vec![unit(&[(0, at(0), 2), (2, at(2), 3)], layers)], ReadPriority::Decode),
            _ => (vec![unit(&[(0, at(0), 1)], layers)], ReadPriority::Decode),
        };
        let tokens = (0..3).map(|request| vec![10; units.iter().flat_map(|unit| &unit.segments).filter(|part| part.sequence == request)
            .map(|part| part.tokens.len()).sum()]).collect::<Vec<Vec<u32>>>();
        let sources = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let scores = name == "scoring";
        let mut scored = 0;
        let ([own, _], graphs) = trace.of(|| {
            engine.run_units(&mut requests, &sources, &units, priority, |_| if scores { HeadMode::Suffix(0) } else { HeadMode::None },
                &mut |_, _, logits| { scored += logits.rows; Ok(()) })?;
            engine.drain()
        }).with_context(|| name)?;
        assert_eq!(scored, if scores { 20 } else { 0 }, "{name}");
        let sent = engine.spark.as_ref().unwrap().mock.as_ref().unwrap().take_captured().iter()
            .map(|wave| (wave.header.layer_id as usize, wave.header.row_count as usize, wave.route_masks.is_some())).collect();
        let card = ran.borrow().iter().map(|&(layer, rows, phase, operands)| (layer, rows, format!("{phase:?}"),
            operands.map(|ptr| names.get(&ptr).copied().unwrap_or("something else").to_string()))).collect();
        out.push(Step { name, sent, card, own: own.iter().map(|launch| launch.index).collect(), graphs });
    }
    Ok(out)
}

#[test]
fn complete_layers_run_like_pinned_ones() -> Result<()> {
    const CHILD: &str = "CUTEAFD_HY4_FLASH_COMPLETE_LAYER_CHILD";
    const RAN: &str = "Hy4-flash ran its complete layers";
    // The expert geometry belongs to the process, so the test runs in its own. The stub library has no tensor head.
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::hy4_flash::execution::complete_layer_tests::complete_layers_run_like_pinned_ones", "--nocapture"])
            .env(CHILD, "1").env("CUTEAFD_TARGET_HEAD", "exact").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(ExpertGeometry::HY4_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let _one = GRAPHS.lock().unwrap_or_else(|error| error.into_inner());
    let (snapshot, _) = concurrency_matrix_snapshot();
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(snapshot.path(), CoreView::Original)?)?;
    // The planner's snapshot names the Engram tables without having them.
    let cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
    for &layer in &cfg.engram_layers {
        let rows = cfg.engram_rows(layer).context("no table")?;
        write_fp8_engram_part(&snapshot.path().join(format!("engram-fp8-layer-{layer:02}-part-00000.safetensors")),
            &format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.strided_00000"), 0, rows as u64, &vec![0; rows as usize * 100])?;
    }
    // Layer 1 is partly on the card, layer 2 is whole there, and the others are with the Sparks alone. Then the first and the last
    // are whole around a partial one. At last all are whole, by the cache alone or beside pinned ones.
    for (whole, filled, pinned) in [
        (&[2][..], Start { pinned: &[], cached: &[(1, false), (2, true)] }, Start { pinned: &[2], cached: &[(1, false)] }),
        (&[1, 4], Start { pinned: &[], cached: &[(1, true), (2, false), (4, true)] }, Start { pinned: &[1, 4], cached: &[(2, false)] }),
        (&LAYERS, Start { pinned: &[], cached: &[(1, true), (2, true), (3, true), (4, true)] }, Start { pinned: &LAYERS, cached: &[] }),
        (&LAYERS, Start { pinned: &[1, 2], cached: &[(3, true), (4, true)] }, Start { pinned: &LAYERS, cached: &[] }),
    ] {
        let partly = filled.cached.iter().filter(|(_, whole)| !whole).map(|(layer, _)| *layer).collect::<Vec<_>>();
        for online in [false, true] {
            // Without a partial layer nothing swaps, and a start has no driver.
            if online && partly.is_empty() { continue; }
            let label = format!("{whole:?} whole, online {online}");
            let filled = steps(&checkpoint, &filled, online).with_context(|| label.clone())?;
            let pinned = steps(&checkpoint, &pinned, online).with_context(|| format!("{label}: pinned"))?;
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
                    let routes = if masked { "the card's routes" } else { "the step's routes" };
                    assert!(own.iter().all(|launch| launch.3 == ["the step's rows", routes, "the step's weights"]), "{label}: layer {layer}: {own:?}");
                }
                assert_eq!(step.graphs > 0, step.name == "decode with graphs", "{label}: {}", step.graphs);
            }
            assert_eq!(filled, pinned, "{label}");
        }
    }
    println!("{RAN}");
    Ok(())
}
