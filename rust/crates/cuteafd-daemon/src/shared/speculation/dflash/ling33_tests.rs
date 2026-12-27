//! Ling-3.3-flash's dSpark drafter on the CPU stand-in for the library: the programs it launches for a context update
//! and for a draft round of 1 to 64 requests, their scalars, and which buffer and which weight each operand is. The
//! stand-in's kernels compute nothing; allocations, copies and the staged tables are real.
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::speculation::dflash::*;
use crate::shared::speculation::weights;
use crate::shared::token_io::TokenEmbedding;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_daemon_shared::shared::speculation::dflash::physical_tests::assert_arena_bindings;
use cuteafd_ffi::native_library_lifetime_fixture::{Fixture, RecordedProgramLaunch};
use cuteafd_ffi::{ling33_draft as programs, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_plan::draft_representation::GlmDraftCapacity;
use cuteafd_loader_plan::formats::{dflash::MlaDraftRuntimeLayout, ling33_dspark::Ling33DsparkConfig};
use std::{collections::BTreeMap, ffi::c_void};

/// The programs by their place in `cuteafd_ffi::ling33_draft::names`, which is the order they are registered in.
const FUSE: u32 = 0;
const FUSE_PREFILL: u32 = 1;
const CONTEXT_KV: u32 = 2;
const CONTEXT_KV_PREFILL: u32 = 3;
const PRODUCER: u32 = 4;
const ATTENTION: u32 = 5;
const OUTPUT: u32 = 6;
const ADD_NORM: u32 = 7;
const ROUTER: u32 = 8;
const MOE: u32 = 9;
const SHARED_FFN: u32 = 10;
const MARKOV: u32 = 11;
const CONFIDENCE: u32 = 12;

const HIDDEN_ROW: usize = programs::HIDDEN * 2;
/// Rows of a request's ring: the window, a block, and the rest of the last page.
const RING: usize = 2112;

fn config() -> Result<Ling33DsparkConfig> {
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader/tests/fixtures/launch-families.json"))?;
    let raw = cases.into_iter().find(|case| case["name"].as_str().is_some_and(|name| name.starts_with("Ling-3.3-flash-dspark @")))
        .context("the launch fixtures have no Ling-3.3 drafter")?["config"].take();
    Ling33DsparkConfig::from_hf(&raw)
}

/// What the test knows of a loaded drafter: the address of every weight by its owner's name, and of the buffers the
/// drafter names itself.
struct Loaded<'t, 'a> {
    fixture: &'t Fixture,
    library: &'t NativeLibrary,
    drafter: &'t DflashDrafter<'a>,
    stream: *mut c_void,
    weights: BTreeMap<String, usize>,
    buffers: BTreeMap<String, CuteafdDeviceBuffer>,
}

impl Loaded<'_, '_> {
    fn weight(&self, name: &str) -> usize { *self.weights.get(&format!("weight.{name}")).unwrap_or_else(|| panic!("no weight {name}")) }
    fn buffer(&self, name: &str) -> CuteafdDeviceBuffer { *self.buffers.get(name).unwrap_or_else(|| panic!("no buffer {name}")) }
    fn at(&self, name: &str) -> usize { self.buffer(name).ptr as usize }

    fn words<const N: usize, T>(&self, name: &str, count: usize, read: fn([u8; N]) -> T) -> Result<Vec<T>> {
        let buffer = self.buffer(name);
        let mut bytes = vec![0u8; count * N];
        ensure!(bytes.len() <= buffer.bytes, "{name} holds {} bytes, not {}", buffer.bytes, bytes.len());
        // SAFETY: a live buffer of the drafter on its own drained stream; the stand-in copies at once.
        unsafe { self.library.copy_d2h(&mut bytes, CuteafdDeviceBuffer { bytes: count * N, ..buffer }, self.stream)?; }
        Ok(bytes.chunks_exact(N).map(|word| read(word.try_into().unwrap())).collect())
    }

    /// What was launched while `work` ran.
    fn launches(&self, work: impl FnOnce() -> Result<()>) -> Result<Vec<RecordedProgramLaunch>> {
        self.fixture.record_program_launches(self.library)?;
        work()?;
        self.fixture.program_launches(self.library)
    }
}

/// Loads the drafter with the checkpoint's real geometry on memory that exists, from a sparse file with the
/// checkpoint's header; the weights are bound and recorded, not filled.
fn with_ling33(slots: usize, sequences: usize, format: MlaKvLayout, verify: impl FnOnce(&Loaded<'_, '_>) -> Result<()>) -> Result<()> {
    with_ling33_at(8192, slots, sequences, format, verify)
}

/// [`with_ling33`] for requests of at most `context` tokens.
fn with_ling33_at(context: usize, slots: usize, sequences: usize, format: MlaKvLayout,
    verify: impl FnOnce(&Loaded<'_, '_>) -> Result<()>) -> Result<()> {
    use crate::shared::memory::{device::Stream, weight_arena::DeviceWeightArena};
    use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors, serving_capacity::WeightArenaLayout};
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.quiet_events(&library, true)?;
    fixture.configure_memory(&library, 1, 96usize << 30)?;
    let device = Device { library: &library, id: 1 };
    let root = tempfile::tempdir_in(fixture.directory())?;
    let cfg = config()?;
    let path = root.path().join("draft_model.safetensors");
    write_safetensors(&path, &cfg.checkpoint_tensors().iter().map(|(name, dtype, shape)|
        t(name, if *dtype == cuteafd_core::DType::F32 { "F32" } else { "BF16" }, shape)).collect::<Vec<_>>());
    let source = weights::Source::open_file(&path)?;
    let layout = MlaDraftRuntimeLayout::ling33(&cfg, GlmDraftCapacity::new(slots, sequences, cfg.block_size)?,
        context, 16384, library.sm_count()?, format)?;
    let entries = programs::manifest_entries(format, 4096)?;
    fixture.register_programs(&library, &entries)?;
    let manifest = root.path().join("programs.json");
    std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs": entries}))?)?;
    let programs = library.programs()?.with_manifest(&manifest)?;
    // The arena is planned from the layout's own requests, the one recipe there is; its views are exact.
    let requests = layout.immutable_arena_requests();
    let planned = WeightArenaLayout::new("ling33/draft/1", requests.clone())?;
    let arena = DeviceWeightArena::new(device, planned.clone(), crate::shared::memory::TEST_ARENA)?;
    let base = arena.view(&requests[0].0, requests[0].1)?.buffer.ptr as usize;
    let stream = Stream::new(device)?;
    let mut bound = Vec::new();
    let (drafter, records) = device.run(|| crate::shared::experts::rtx::dense::recording(||
        DflashDrafter::load_ling33_with(&library, &programs, TargetProjection::Native, &cfg, stream.raw, layout.clone(),
            &|name, shape, dtype| source.native_rect(name, shape, dtype),
            |physical, name, bytes| {
                assert_eq!(physical, 1);
                let view = arena.view(name, bytes)?;
                bound.push((name.to_owned(), view.buffer.ptr as usize - base, view.buffer.bytes));
                Ok(view)
            })))?;
    // Every weight of the layout is bound once, in its order, and every tensor of the checkpoint is read once.
    assert_arena_bindings(&planned, &requests, &bound);
    let read = records.operands.iter().flat_map(|operand| operand.lands.iter().map(|(rect, _)| rect.name.clone()))
        .chain(records.steps.iter().flat_map(|step| step.rects.iter().map(|rect| rect.name.clone())))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(read.len(), cfg.checkpoint_tensors().len(), "tensors read from the checkpoint");
    let loaded = Loaded { fixture: &fixture, library: &library, drafter: &drafter, stream: stream.raw,
        weights: bound.iter().map(|(name, offset, _)| (name.clone(), base + offset)).collect(),
        buffers: drafter.replay_write_ranges().into_iter().map(|(name, buffer)|
            (name.trim_start_matches("drafter/").trim_start_matches("step/").to_owned(), buffer)).collect() };
    device.run(|| {
        fixture.accept_program_launches(&library)?;
        drafter.prepare_workspace()?;
        verify(&loaded)
    })?;
    stream.drain()?;
    drop(arena);
    drop(drafter);
    fixture.finish_ordered_uploads(&library)?;
    assert_eq!(fixture.mapped_bytes(&library)?, 0);
    Ok(())
}

fn draft(loaded: &Loaded<'_, '_>, sequences: &[DraftSeq], shifts: Option<&[i64]>) -> Result<Vec<Draft>> {
    let (library, vocab) = (loaded.library, loaded.drafter.cfg.vocab);
    let input = |_: &[u32], output: CuteafdDeviceBuffer, stream: *mut c_void| {
        // SAFETY: the admitted draft workspace owns every output byte.
        unsafe { library.cuda_zero_bytes_async(output, output.bytes, stream) }
    };
    let head = move |_: *const c_void, output: *mut f32, rows: usize, stream: *mut c_void| {
        let bytes = rows * vocab * 4;
        // SAFETY: the head's rows lie in the admitted logits.
        unsafe { library.cuda_zero_bytes_async(CuteafdDeviceBuffer { ptr: output.cast(), bytes, ..Default::default() }, bytes, stream) }
    };
    match shifts {
        Some(shifts) => loaded.drafter.draft_device_with_rotary(sequences, shifts, &input, TargetHead::Launch(Box::new(head))),
        None => loaded.drafter.draft_device_with(sequences, &input, TargetHead::Launch(Box::new(head))),
    }
}

fn bits(value: f32) -> u64 { u64::from(value.to_bits()) }

/// The launches of one draft round, in order: for each layer its chunks of at most twelve whole blocks, then the two
/// heads. `keys` are each request's keys, its visible context and its block; a launch's page tables are as wide as
/// its longest request needs.
fn expected_round(keys: &[usize]) -> Vec<(u32, Vec<u64>)> {
    let scale = bits((192f64.sqrt().recip()) as f32);
    let requests = keys.len();
    let mut expected = Vec::new();
    for layer in 0..3 {
        for first in (0..requests).step_by(12) {
            let count = (requests - first).min(12);
            let rows = (count * 5) as u64;
            let pages = keys[first..first + count].iter().map(|keys| keys.div_ceil(64)).max().unwrap() as u64;
            if layer == 0 { expected.push((ADD_NORM, vec![rows, 0])); }
            expected.extend([(PRODUCER, vec![rows, bits(1.0)]),
                // rows, requests, entries of a request's page table, parts (16 whatever the lengths), scale
                (ATTENTION, vec![rows, count as u64, pages, 16, scale]),
                (OUTPUT, vec![rows]), (ADD_NORM, vec![rows, 1]), (ROUTER, vec![rows]), (MOE, vec![rows]),
                (SHARED_FFN, vec![rows]), (ADD_NORM, vec![rows, 2])]);
        }
    }
    expected.extend([(MARKOV, vec![requests as u64]), (CONFIDENCE, vec![requests as u64])]);
    expected
}

/// Every operand of a round's launches against the buffer or the weight it must be.
fn check_round_operands(loaded: &Loaded<'_, '_>, launches: &[RecordedProgramLaunch], requests: usize) {
    let layer_weight = |layer: usize, leaf: &str| loaded.weight(&format!("layers.{layer}.{leaf}"));
    let mut at = 0;
    for layer in 0..3 {
        for first in (0..requests).step_by(12) {
            let offset = first * 5 * HIDDEN_ROW;
            let (h, n, delta) = (loaded.at("h") + offset, loaded.at("n") + offset, loaded.at("delta") + offset);
            let label = format!("{requests} requests, layer {layer}, chunk at request {first}");
            let mut next = |program: u32| { at += 1; assert_eq!(launches[at - 1].index, program, "{label}"); &launches[at - 1].ptrs };
            if layer == 0 {
                let p = next(ADD_NORM);
                assert_eq!((p[0], p[3], p[4]), (h, layer_weight(0, "input_layernorm.weight"), n), "{label}: first norm");
            }
            let p = next(PRODUCER);
            let (gate_logits, cache) = (p[13], loaded.at(&format!("layer{layer}/cache")));
            assert_eq!(p[..], [n, loaded.at("native_slots"), loaded.at("native_positions"), p[3],
                layer_weight(layer, "attention.qkv_a"), layer_weight(layer, "attention.q_a_layernorm.weight"),
                layer_weight(layer, "attention.kv_a_layernorm.weight"), layer_weight(layer, "attention.q_b_proj.weight"),
                layer_weight(layer, "attention.kv_b_proj.weight.uk"), layer_weight(layer, "attention.g_proj.weight"),
                cache, loaded.at("query"), loaded.at("q_residual"), gate_logits, loaded.at("native_scratch")], "{label}: producer");
            let p = next(ATTENTION);
            assert_eq!(p[..], [loaded.at("query"), cache, loaded.at(&format!("layer{layer}/page_table")), loaded.at("lengths"),
                loaded.at("query_offsets"), loaded.at("attention"), loaded.at("lse"), loaded.at("native_scratch")], "{label}: attention");
            let p = next(OUTPUT);
            assert_eq!(p[..], [loaded.at("attention"), gate_logits, layer_weight(layer, "attention.kv_b_proj.weight.uv"),
                layer_weight(layer, "attention.dense.weight"), delta, loaded.at("native_scratch")], "{label}: output");
            let p = next(ADD_NORM);
            assert_eq!((p[0], p[1], p[3], p[4]), (h, delta, layer_weight(layer, "post_attention_layernorm.weight"), n), "{label}: second norm");
            let p = next(ROUTER);
            let (ids, route_weights) = (p[3], p[4]);
            assert_eq!(p[..3], [n, layer_weight(layer, "mlp.gate.weight"), layer_weight(layer, "mlp.gate.expert_bias")], "{label}: router");
            assert_eq!(p[5], loaded.at("native_scratch"), "{label}: router scratch");
            let p = next(MOE);
            let routed = p[9];
            // The grouped program: gate, up and down stacks, each followed by the scales BF16 experts do not have.
            assert_eq!(p[..], [n, ids, route_weights, layer_weight(layer, "mlp.experts.gate"), 0, layer_weight(layer, "mlp.experts.up"), 0,
                layer_weight(layer, "mlp.experts.down"), 0, routed, loaded.at("act")], "{label}: routed experts");
            assert!(![h, n, delta].contains(&routed), "{label}: the routed sum has its own rows");
            let p = next(SHARED_FFN);
            assert_eq!(p[..], [n, layer_weight(layer, "mlp.shared_experts.gate_up"), layer_weight(layer, "mlp.shared_experts.down_proj.weight"),
                delta, loaded.at("gate_up")], "{label}: shared expert");
            let p = next(ADD_NORM);
            let norm = if layer == 2 { loaded.weight("final_layernorm.weight") } else { layer_weight(layer + 1, "input_layernorm.weight") };
            assert_eq!(p[..], [h, routed, delta, norm, n], "{label}: last norm");
        }
    }
    let p = &launches[at].ptrs;
    assert_eq!(p[..], [loaded.at("logits"), loaded.weight("markov_head.markov_w1.weight"), loaded.weight("markov_head.markov_w2.weight"),
        loaded.at("anchors"), loaded.at("tokens"), loaded.at("native_scratch")], "{requests} requests: Markov");
    let p = &launches[at + 1].ptrs;
    assert_eq!(p[..6], [loaded.at("n"), loaded.weight("markov_head.markov_w1.weight"), loaded.weight("confidence_head.proj.weight"),
        loaded.weight("confidence_head.proj.bias"), loaded.at("anchors"), loaded.at("tokens")], "{requests} requests: confidence");
    assert!(p[6] != p[7], "{requests} requests: scores and raw scores are two buffers");
    assert_eq!(at + 2, launches.len());
}

/// Rows of context each request gets before its round: no two alike among the requests of a launch, so that lengths
/// cannot be mixed up, and all of them together within one update's 2,048 tapped rows.
fn context_rows(slot: usize) -> usize { 2 + slot * 7 % 31 }

#[test]
fn ling33_draft_rounds_launch_whole_blocks_with_their_own_operands() -> Result<()> {
    with_ling33(64, 64, MlaKvLayout::Fp8, |loaded| {
        let drafter = loaded.drafter;
        let mask = drafter.cfg.mask_token;
        assert_eq!((drafter.cfg.block, drafter.cfg.drafts(), mask), (5, 5, 156_894));
        assert_eq!(drafter.score_source(), cuteafd_core::HeadScore::Probability);
        for requests in [1usize, 12, 13, 16, 25, 26, 64] {
            for slot in 0..64 { drafter.reset_context(slot, 0)?; }
            // One update for all requests: tapped rows in request order.
            let mut rows = Vec::new();
            for slot in 0..requests {
                for position in 0..context_rows(slot) { rows.push(ContextRow { tap_row: rows.len(), slot, position }); }
            }
            let update = loaded.launches(|| drafter.update(&rows))?;
            let n = rows.len();
            let (fuse, context_kv) = if n > 64 { (FUSE_PREFILL, CONTEXT_KV_PREFILL) } else { (FUSE, CONTEXT_KV) };
            assert_eq!(update.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(),
                [vec![(fuse, vec![n as u64])], vec![(context_kv, vec![n as u64, bits(1.0)]); 3]].concat(), "{requests} requests: update");
            assert_eq!(update[0].ptrs[..], [loaded.at("taps"), loaded.weight("target_proj.weight"), loaded.weight("target_norm.weight"),
                loaded.at("fused_norm"), loaded.at("fused")], "{requests} requests: fuse");
            for (layer, launch) in update[1..].iter().enumerate() {
                // The kv_a rows of the packed q_a|kv_a matrix: behind its 1,536 q_a rows.
                assert_eq!(launch.ptrs[..5], [loaded.at("fused_norm"),
                    loaded.weight(&format!("layers.{layer}.attention.qkv_a")) + 1536 * HIDDEN_ROW,
                    loaded.weight(&format!("layers.{layer}.attention.kv_a_layernorm.weight")),
                    loaded.at("context_slots"), loaded.at("context_positions")], "{requests} requests: context of layer {layer}");
                assert_eq!(launch.ptrs[6..], [loaded.at(&format!("layer{layer}/cache")), loaded.at("native_scratch")]);
            }
            // The rows' places in their sequences, on all three axes.
            let staged = loaded.words("context_positions", n * 3, i64::from_le_bytes)?;
            for (row, axes) in rows.iter().zip(staged.chunks_exact(3)) { assert_eq!(axes, [row.position as i64; 3]); }

            let sequences = (0..requests).map(|slot| DraftSeq { slot, anchor: mask, position: context_rows(slot), valid_from: 0 })
                .collect::<Vec<_>>();
            let mut drafts = Vec::new();
            let round = loaded.launches(|| { drafts = draft(loaded, &sequences, None)?; Ok(()) })?;
            assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(),
                expected_round(&(0..requests).map(|slot| context_rows(slot) + 5).collect::<Vec<_>>()), "{requests} requests");
            assert!(round.iter().all(|launch| launch.device == 1));
            // No launch of the block programs has a row count that splits a block or passes 64.
            for launch in &round[..round.len() - 2] {
                assert!(launch.scalars[0] % 5 == 0 && launch.scalars[0] <= 60, "{requests} requests: {} rows", launch.scalars[0]);
            }
            check_round_operands(loaded, &round, requests);
            // Five tokens and five scores a request.
            assert_eq!(drafts.len(), requests);
            for draft in &drafts { assert_eq!((draft.tokens.len(), draft.confidence.len(), draft.features.len()), (5, 5, 0)); }

            // The tables of the last launch are still staged: the last chunk's requests.
            let first = (requests - 1) / 12 * 12;
            let count = requests - first;
            let lengths = loaded.words("lengths", count, i32::from_le_bytes)?;
            // A request's keys: its context and its block of five.
            assert_eq!(lengths, (first..requests).map(|slot| (context_rows(slot) + 5) as i32).collect::<Vec<_>>(), "{requests} requests: lengths");
            assert_eq!(loaded.words("query_offsets", count + 1, i32::from_le_bytes)?, (0..=count as i32).map(|i| i * 5).collect::<Vec<_>>());
            let positions = loaded.words("native_positions", count * 15, i64::from_le_bytes)?;
            let ring_rows = loaded.words("native_slots", count * 5, i64::from_le_bytes)?;
            for (index, slot) in (first..requests).enumerate() {
                for row in 0..5 {
                    let place = (context_rows(slot) + row) as i64;
                    assert_eq!(positions[(index * 5 + row) * 3..][..3], [place; 3], "{requests} requests: position of slot {slot}");
                    assert_eq!(ring_rows[index * 5 + row], (slot * RING) as i64 + place, "{requests} requests: ring row of slot {slot}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn ling33_rotary_shift_and_window_reach_the_staged_tables() -> Result<()> {
    with_ling33(4, 4, MlaKvLayout::Bf16, |loaded| {
        let drafter = loaded.drafter;
        let mask = drafter.cfg.mask_token;
        // Slot 0 has more context than the window holds; slot 1 has an image behind it, slot 2 is plain text.
        for slot in 0..4 { drafter.reset_context(slot, 0)?; }
        for first in [0usize, 2048] {
            let rows = (0..if first == 0 { 2048 } else { 100 }).map(|row| ContextRow { tap_row: row, slot: 0, position: first + row })
                .collect::<Vec<_>>();
            let update = loaded.launches(|| drafter.update(&rows))?;
            assert_eq!(update.iter().map(|launch| launch.index).collect::<Vec<_>>(),
                if rows.len() > 64 { [FUSE_PREFILL, CONTEXT_KV_PREFILL, CONTEXT_KV_PREFILL, CONTEXT_KV_PREFILL] }
                else { [FUSE, CONTEXT_KV, CONTEXT_KV, CONTEXT_KV] });
        }
        // Ten rows of slot 1, the last four behind an image that moved the rotary position 30 ahead on time and
        // gave height and width of their own; the ring rows are the places in the sequence.
        let rows = (0..10).map(|row| ContextRow { tap_row: row, slot: 1, position: row }).collect::<Vec<_>>();
        let rotary = (0..10i64).map(|row| if row < 6 { [row; 3] } else { [row + 30, row - 6, 2 * (row - 6)] }).collect::<Vec<_>>();
        drafter.update_rotary(&rows, &rotary)?;
        assert_eq!(loaded.words("context_positions", 30, i64::from_le_bytes)?, rotary.concat());
        assert_eq!(loaded.words("context_slots", 10, i64::from_le_bytes)?, (0..10).map(|row| (RING + row) as i64).collect::<Vec<_>>());
        let text = (0..3).map(|row| ContextRow { tap_row: row, slot: 2, position: row }).collect::<Vec<_>>();
        drafter.update(&text)?;

        // Slot 0 at row 2,148: its window starts at row 100, in the page that starts at row 64. The keys are counted
        // from that page's start, to the end of the block; the program's window of 2,048 leaves the first 36 out.
        const WINDOWED: usize = 2148 - 64 + 5;
        let sequences = [DraftSeq { slot: 0, anchor: mask, position: 2148, valid_from: 0 },
            DraftSeq { slot: 1, anchor: mask, position: 10, valid_from: 0 },
            DraftSeq { slot: 2, anchor: mask, position: 3, valid_from: 0 }];
        let tables = |shifts: Option<&[i64]>| -> Result<(Vec<i32>, Vec<i64>, Vec<i64>)> {
            let round = loaded.launches(|| draft(loaded, &sequences, shifts).map(|_| ()))?;
            assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(), expected_round(&[WINDOWED, 10 + 5, 3 + 5]));
            Ok((loaded.words("lengths", 3, i32::from_le_bytes)?, loaded.words("native_positions", 45, i64::from_le_bytes)?,
                loaded.words("native_slots", 15, i64::from_le_bytes)?))
        };
        let (lengths, positions, ring_rows) = tables(None)?;
        // A short context whole and the block. Sixteen parts either way (the scalars above).
        assert_eq!(lengths, [WINDOWED as i32, 10 + 5, 3 + 5]);
        for (index, place) in [2148i64, 10, 3].into_iter().enumerate() {
            for row in 0..5 { assert_eq!(positions[(index * 5 + row) * 3..][..3], [place + row as i64; 3]); }
        }
        // With the image's shift on slot 1: its block rows' rotary positions move on all three axes, and nothing else
        // does: not the other requests, not the lengths, and no ring row.
        let (shifted_lengths, shifted, shifted_rows) = tables(Some(&[0, 30, 0]))?;
        assert_eq!((shifted_lengths, &shifted_rows), (lengths, &ring_rows));
        for (index, (plain, moved)) in positions.chunks_exact(3).zip(shifted.chunks_exact(3)).enumerate() {
            let shift = if (5..10).contains(&index) { 30 } else { 0 };
            assert_eq!(moved, [plain[0] + shift, plain[1] + shift, plain[2] + shift], "block row {index}");
        }
        for (index, slot) in [0usize, 1, 2].into_iter().enumerate() {
            let rows = &ring_rows[index * 5..][..5];
            assert!(rows.iter().all(|&row| (slot * RING..(slot + 1) * RING).contains(&(row as usize))), "ring rows of slot {slot}");
            let place = sequences[index].position;
            for (row, &ring_row) in rows.iter().enumerate() {
                assert_eq!(ring_row as usize, slot * RING + (place + row) % RING, "ring row of slot {slot}");
            }
        }
        Ok(())
    })
}

/// A context shorter than 16 pages: the launch still passes 16 parts, and the layout has the scratch for them, so the
/// round's checks pass and the round launches.
#[test]
fn ling33_drafts_with_a_short_compiled_context() -> Result<()> {
    with_ling33_at(512, 1, 1, MlaKvLayout::Fp8, |loaded| {
        let drafter = loaded.drafter;
        assert_eq!(loaded.buffer("native_scratch").bytes, 67_371_008);
        drafter.reset_context(0, 0)?;
        drafter.update(&(0..20).map(|row| ContextRow { tap_row: row, slot: 0, position: row }).collect::<Vec<_>>())?;
        let sequences = [DraftSeq { slot: 0, anchor: drafter.cfg.mask_token, position: 20, valid_from: 0 }];
        let mut drafts = Vec::new();
        let round = loaded.launches(|| { drafts = draft(loaded, &sequences, None)?; Ok(()) })?;
        assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(), expected_round(&[25]));
        check_round_operands(loaded, &round, 1);
        assert_eq!(loaded.words("lengths", 1, i32::from_le_bytes)?, [25]);
        assert_eq!(drafts[0].tokens.len(), 5);
        Ok(())
    })
}

/// The smallest context the plan accepts is one block, with no row before it; one more row is the smallest that holds
/// a row of context. The start primes both, and a request drafts its first block with no context at all.
#[test]
fn ling33_starts_and_drafts_at_the_smallest_planned_contexts() -> Result<()> {
    for context in [5usize, 6] {
        with_ling33_at(context, 1, 1, MlaKvLayout::Fp8, |loaded| {
            let drafter = loaded.drafter;
            drafter.reset_context(0, 0)?;
            let sequences = [DraftSeq { slot: 0, anchor: drafter.cfg.mask_token, position: 0, valid_from: 0 }];
            let round = loaded.launches(|| draft(loaded, &sequences, None).map(|_| ()))?;
            assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(), expected_round(&[5]),
                "context {context}");
            assert_eq!(loaded.words("lengths", 1, i32::from_le_bytes)?, [5]);
            // Behind one row of context a block ends at row 6: inside a context of 6, outside one of 5.
            drafter.update(&[ContextRow { tap_row: 0, slot: 0, position: 0 }])?;
            // There the request goes on without drafts, and nothing is launched for it (#1471).
            let mut behind = Vec::new();
            let round = loaded.launches(|| { behind = draft(loaded, &[DraftSeq { position: 1, ..sequences[0] }], None)?; Ok(()) })?;
            assert_eq!(behind.len(), 1, "context {context}");
            if context == 6 {
                assert_eq!(behind[0].tokens.len(), 5);
                assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(), expected_round(&[6]));
                assert_eq!(loaded.words("lengths", 1, i32::from_le_bytes)?, [6]);
            } else {
                assert!(behind[0].tokens.is_empty(), "a block past the end of the context drafted {:?}", behind[0].tokens);
                assert!(round.is_empty(), "a request without drafts launched {} programs", round.len());
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The rotary calls keep to whole blocks too, and a sequence that stays in the batch keeps its own shift (#1471).
#[test]
fn ling33_rotary_drafts_at_the_end_of_the_context() -> Result<()> {
    let calls = |loaded: &Loaded<'_, '_>, verify: &dyn Fn(&str, &dyn Fn(&[DraftSeq], &[i64]) -> Result<Vec<Draft>>) -> Result<()>| {
        let device = Device { library: loaded.library, id: loaded.library.cuda_get_device()? };
        let table = Allocation::new(device, programs::VOCAB * HIDDEN_ROW, crate::shared::memory::TEST)?;
        let embedding = TokenEmbedding::pushed_bf16(programs::VOCAB, programs::HIDDEN, table)?;
        verify("draft_device_with_rotary", &|sequences, shifts| draft(loaded, sequences, Some(shifts)))?;
        verify("draft_device_rotary", &|sequences, shifts| {
            let head = |_: *const c_void, output: *mut f32, rows: usize, stream: *mut c_void| {
                let bytes = rows * programs::VOCAB * 4;
                // SAFETY: the head's rows lie in the admitted logits.
                unsafe { loaded.library.cuda_zero_bytes_async(CuteafdDeviceBuffer { ptr: output.cast(), bytes, ..Default::default() }, bytes, stream) }
            };
            loaded.drafter.draft_device_rotary(sequences, shifts, &embedding, TargetHead::Launch(Box::new(head)))
        })
    };
    // Alone: behind one row a block ends at row 6 of a context of 5.
    with_ling33_at(5, 1, 1, MlaKvLayout::Fp8, |loaded| {
        loaded.drafter.reset_context(0, 0)?;
        loaded.drafter.update(&[ContextRow { tap_row: 0, slot: 0, position: 0 }])?;
        let end = [DraftSeq { slot: 0, anchor: loaded.drafter.cfg.mask_token, position: 1, valid_from: 0 }];
        calls(loaded, &|call, draft| {
            let mut drafts = Vec::new();
            let round = loaded.launches(|| { drafts = draft(&end, &[7])?; Ok(()) })?;
            assert_eq!(drafts.iter().map(|draft| draft.tokens.len()).collect::<Vec<_>>(), [0], "{call}");
            assert!(round.is_empty(), "{call} launched {} programs for a request without drafts", round.len());
            assert!(draft(&end, &[7, 7]).is_err(), "{call} took two shifts for one request");
            Ok(())
        })
    })?;
    // In a batch, in either order: slot 0 ends past the context of 16, slot 1 has room.
    with_ling33_at(16, 2, 2, MlaKvLayout::Fp8, |loaded| {
        let drafter = loaded.drafter;
        let sequence = |slot, position| DraftSeq { slot, anchor: drafter.cfg.mask_token, position, valid_from: 0 };
        let (end, room) = (sequence(0, 12), sequence(1, 3));
        for seq in [end, room] {
            drafter.reset_context(seq.slot, 0)?;
            drafter.update(&(0..seq.position).map(|row| ContextRow { tap_row: row, slot: seq.slot, position: row }).collect::<Vec<_>>())?;
        }
        calls(loaded, &|call, draft| {
            for (sequences, shifts, drafted, shift) in [([end, room], [7, 30], [0, 5], 30), ([room, end], [40, 9], [5, 0], 40)] {
                let mut drafts = Vec::new();
                let round = loaded.launches(|| { drafts = draft(&sequences, &shifts)?; Ok(()) })?;
                assert_eq!(drafts.iter().map(|draft| draft.tokens.len()).collect::<Vec<_>>(), drafted, "{call}, shifts {shifts:?}");
                assert_eq!(round.iter().map(|launch| (launch.index, launch.scalars.clone())).collect::<Vec<_>>(), expected_round(&[3 + 5]),
                    "{call}, shifts {shifts:?}");
                assert_eq!(loaded.words("lengths", 1, i32::from_le_bytes)?, [3 + 5]);
                assert_eq!(loaded.words("native_positions", 15, i64::from_le_bytes)?,
                    (0..5).flat_map(|row| [3 + row + shift; 3]).collect::<Vec<i64>>(), "{call}, shifts {shifts:?}");
            }
            Ok(())
        })
    })
}

#[test]
fn ling33_refuses_what_its_programs_do_not_take() -> Result<()> {
    with_ling33(2, 2, MlaKvLayout::I8, |loaded| {
        let drafter = loaded.drafter;
        drafter.reset_context(0, 0)?;
        drafter.update(&(0..9).map(|row| ContextRow { tap_row: row, slot: 0, position: row }).collect::<Vec<_>>())?;
        // A request that goes on from a row its ring does not hold is refused before anything is launched.
        let stale = [DraftSeq { slot: 0, anchor: 0, position: 12, valid_from: 0 }];
        let launches = loaded.launches(|| { assert!(draft(loaded, &stale, None).is_err()); Ok(()) })?;
        assert!(launches.is_empty(), "a refused round launched {} programs", launches.len());
        // More requests than admitted.
        let many = (0..3).map(|slot| DraftSeq { slot, anchor: 0, position: 9, valid_from: 0 }).collect::<Vec<_>>();
        assert!(draft(loaded, &many, None).is_err());
        // And it still drafts.
        let good = [DraftSeq { slot: 0, anchor: 0, position: 9, valid_from: 0 }];
        assert_eq!(draft(loaded, &good, None)?[0].tokens.len(), 5);
        Ok(())
    })
}
