use super::*;
use crate::families::ling33::memory::{check, spare, wanted};
use cuteafd_loader_ling33::families::ling33::{cache::PAGE_ROWS, step::StepShape, testing::official_config};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use std::collections::{BTreeMap, BTreeSet};

const EXTENT: Extent = Extent { decode_rows: 128, prefill_rows: 2752, logit_rows: 128, sequences: 16, context: 1 << 20 };

/// The loader's arenas of one GPU of the official model, with what the engine uses in each.
fn planned_for(cfg: &Ling33Config, gpus: usize, gpu: usize, extent: &Extent) -> Vec<(Space, WeightArenaLayout, BTreeMap<&'static str, usize>)> {
    let shape = StepShape { gpus, gpu, decode_rows: extent.decode_rows, prefill_rows: extent.prefill_rows, waves: 3, context: extent.context,
        sequences: extent.sequences };
    assert_eq!(shape.logit_rows(), extent.logit_rows);
    let layout = shape.layout(cfg).unwrap();
    let bufs = operands(&Schedule::new(cfg, gpus, &[]), gpu, gpus);
    std::iter::once((Space::Step, layout.step)).chain(layout.waves.into_iter().enumerate()
        .map(|(wave, (_, arena))| (if wave == 0 { Space::Decode } else { Space::Unit }, arena)))
        .map(|(space, arena)| (space, arena, wanted(cfg, &bufs, gpus, gpu, extent, space).unwrap())).collect()
}

fn planned(cfg: &Ling33Config, gpus: usize, gpu: usize) -> Vec<(Space, WeightArenaLayout, BTreeMap<&'static str, usize>)> {
    planned_for(cfg, gpus, gpu, &EXTENT)
}

/// A context is whatever the user sets: the tables of its longest sequence fit the plan's at any length.
#[test]
fn a_context_that_ends_inside_a_page_is_planned_and_bound() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    for context in [3, 257, 100_000, 131_072] {
        let extent = Extent { context, ..EXTENT };
        for (gpus, gpu) in [(1, 0), (2, 1)] {
            for (space, arena, wanted) in planned_for(&cfg, gpus, gpu, &extent) {
                check(&arena, &wanted, |name| spare(name, gpus, gpu, space)).unwrap();
            }
        }
        // The widest tables that a step or a unit writes, against the bytes bound for them.
        let wave = &planned_for(&cfg, 1, 0, &extent)[1].2;
        let pages = (0..context.div_ceil(PAGE_ROWS) as u32).collect::<Vec<_>>();
        let layout = Layout { history_pages: pages.len(), index_pages: pages.len(), context, decode_rows: extent.decode_rows };
        let positions = tables::text_positions(context - 1, 1);
        let last = Span { slot: 0, pages: &pages, index_pages: &pages, start: context - 1, rows: 1, positions: &positions };
        let step = StepTables::decode(&layout, &[last; 128], 128, false).unwrap();
        assert!(step.page_table.len() * 4 <= wave["page_table"] && step.pool_table.len() * 4 <= wave["pool_table"], "context {context}");
        let unit = &planned_for(&cfg, 1, 0, &extent)[2].2;
        let prompts = StepTables::prefill(&layout, &[last; 16]).unwrap();
        assert!(prompts.page_table.len() * 4 <= unit["page_table"] && prompts.pool_table.len() * 4 <= unit["pool_table"], "context {context}");
    }
}

fn fields(arena: &WeightArenaLayout) -> Vec<(String, usize)> {
    arena.views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect()
}

fn refusal(arena: &WeightArenaLayout, fields: Vec<(String, usize)>, wanted: &BTreeMap<&'static str, usize>) -> String {
    let changed = WeightArenaLayout::new(arena.id().to_owned(), fields).unwrap();
    check(&changed, wanted, |_| false).expect_err("a plan that is not the engine's").to_string()
}

/// The plan has every buffer the engine uses with exactly its bytes, and nothing else but what is listed as spare.
#[test]
fn the_plan_and_the_engine_agree_on_every_buffer() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    let mut left_alone = BTreeSet::new();
    for (gpus, gpu) in [(1, 0), (2, 0), (2, 1)] {
        for (space, arena, wanted) in planned(&cfg, gpus, gpu) {
            check(&arena, &wanted, |name| spare(name, gpus, gpu, space)).unwrap();
            left_alone.extend(arena.views().iter().filter(|(name, _)| !wanted.contains_key(name.as_str()))
                .map(|(name, _)| (name.clone(), gpus, gpu, space == Space::Unit)));
        }
    }
    // When the loader drops one of these, it goes from `spare` too.
    let name = |name: &str, gpus, gpu, unit| (name.to_owned(), gpus, gpu, unit);
    assert_eq!(left_alone, BTreeSet::from([name("half", 1, 0, false), name("ids", 2, 1, false), name("ids", 2, 1, true),
        name("select", 2, 1, false), name("select", 2, 1, true), name("step_header", 1, 0, true), name("step_header", 2, 0, true),
        name("step_header", 2, 1, true)]));
}

/// The MLP's gate under the name of the KDA layer's is the larger buffer: it would be bound without an error.
#[test]
fn a_buffer_under_the_name_of_another_is_refused_by_name() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    for (gpus, gpu) in [(1, 0), (2, 0), (2, 1)] {
        for (_, arena, wanted) in planned(&cfg, gpus, gpu) {
            let used = fields(&arena).into_iter().filter(|(name, _)| wanted.contains_key(name.as_str())).collect::<Vec<_>>();
            assert_eq!(used.len(), wanted.len());
            // Any two of them that differ in size.
            for a in 0..used.len() {
                for b in a + 1..used.len() {
                    if used[a].1 == used[b].1 { continue; }
                    let mut swapped = used.clone();
                    (swapped[a].1, swapped[b].1) = (used[b].1, used[a].1);
                    let error = refusal(&arena, swapped, &wanted);
// The first of the two in the order of the names is the one reported.
                    assert!([(a, b), (b, a)].iter().any(|&(at, other)| error.ends_with(&format!(": {} has {} bytes in the plan, Ling-3.3's rows take {}",
                        used[at].0, used[other].1, used[at].1))), "{error}");
                }
            }
        }
    }
    let (_, step, wanted) = planned(&cfg, 1, 0).remove(0);
    let used = fields(&step).into_iter().filter(|(name, _)| wanted.contains_key(name.as_str())).collect::<Vec<_>>();
    let bytes = |wanted: &str| used.iter().find(|(name, _)| name == wanted).unwrap().1;
    let with = |change: &dyn Fn(&str, usize) -> Option<(String, usize)>| used.iter().filter_map(|(name, bytes)| change(name, *bytes)).collect::<Vec<_>>();
    let (kda, mlp) = (bytes("kda_gate"), bytes("gate"));
    assert!(kda < mlp);
    let swapped = with(&|name, bytes| Some((name.to_owned(), match name { "kda_gate" => mlp, "gate" => kda, _ => bytes })));
    assert_eq!(refusal(&step, swapped, &wanted), format!("ling33.step.0: gate has {kda} bytes in the plan, Ling-3.3's rows take {mlp}"));
    let larger = with(&|name, bytes| Some((name.to_owned(), bytes + if name == "kda_gate" { 64 } else { 0 })));
    assert_eq!(refusal(&step, larger, &wanted), format!("ling33.step.0: kda_gate has {} bytes in the plan, Ling-3.3's rows take {kda}", kda + 64));
    let old = with(&|name, bytes| Some((if name == "gate" { "ffn_gate" } else { name }.to_owned(), bytes)));
    assert_eq!(refusal(&step, old, &wanted), "ling33.step.0 has no buffer gate");
    let more = used.iter().cloned().chain([("ffn_gate".to_owned(), mlp)]).collect();
    assert_eq!(refusal(&step, more, &wanted), "ling33.step.0: nothing of Ling-3.3 uses the planned ffn_gate");
    let less = with(&|name, bytes| (name != "kda_v").then(|| (name.to_owned(), bytes)));
    assert_eq!(refusal(&step, less, &wanted), "ling33.step.0 has no buffer kda_v");
}

/// States and open blocks are found by the number of a layer among its kind, on the GPU that has it.
#[test]
fn every_gpu_finds_the_states_of_its_own_layers() {
    let cfg = Ling33Config::from_hf(&official_config()).unwrap();
    for gpus in [1, 2] {
        let schedule = Schedule::new(&cfg, gpus, &[]);
        for gpu in 0..gpus {
            let cache = CacheLayout::new(&cfg, gpus, gpu, cuteafd_core::MlaKvLayout::Fp8, 64, 4).unwrap();
            let states = StateLayout::new(&cfg, gpus, gpu, cuteafd_core::MlaKvLayout::Fp8, KdaState::F32, 4, 0, 64).unwrap();
            let mla = cfg.mla_layers();
            for buf in operands(&schedule, gpu, gpus) {
                match buf {
                    Buf::Records(n) | Buf::IndexKeys(n) => assert!(cache.local_bank(n).is_some(), "MLA layer {n} on GPU {gpu} of {gpus}"),
                    Buf::Tails(n) | Buf::IndexReplay(n) => assert!(states.owned_mla_layers.contains(&mla[n]), "MLA layer {n} on GPU {gpu} of {gpus}"),
                    Buf::KdaState(n) | Buf::KdaConv(n) | Buf::KdaReplay(n) => assert!(n < states.kda.layers),
                    _ => {}
                }
            }
            assert_eq!(states.tail(states.mla_layers - 1, 3).end, states.tails_bytes().unwrap());
        }
    }
}
