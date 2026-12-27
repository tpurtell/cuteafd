//! Shared allocation-only MLA draft arena test fixtures.
use super::*;

pub fn assert_arena_bindings(layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    requests: &[(String, usize)], bound: &[(String, usize, usize)]) {
    let mut end = 0usize;
    let mut names = std::collections::BTreeSet::new();
    assert_eq!(requests.len(), bound.len());
    assert_eq!(requests.len(), layout.views().len());
    for ((name, bytes), (actual, offset, extent)) in requests.iter().zip(bound) {
        let aligned = end.div_ceil(256) * 256;
        assert!(names.insert(name));
        assert_eq!((actual, *offset, *extent), (name, aligned, *bytes));
        let view = layout.view(name).expect("planned view");
        assert_eq!((view.offset(), view.bytes()), (aligned, *bytes));
        assert!(*offset >= end && *offset - end < 256, "only alignment gaps are allowed");
        end = offset + extent;
    }
    assert_eq!(end, layout.bytes(), "no unexplained trailing gap");
}

/// Drafts for `sequences`, to `depths` if given, with an input of zeros and a head that prefers another token in every row.
pub fn draft_fixed(library: &NativeLibrary, drafter: &DflashDrafter<'_>, sequences: &[DraftSeq], depths: Option<&[usize]>)
    -> Result<Vec<Draft>> {
    let vocab = drafter.cfg.vocab;
    let input = |_: &[u32], output: CuteafdDeviceBuffer, stream| {
        // SAFETY: the admitted draft workspace owns every output byte.
        unsafe { library.cuda_zero_bytes_async(output, output.bytes, stream) }
    };
    let head = |_: *const c_void, output: *mut f32, rows: usize, _| {
        let logits = (0..rows * vocab).flat_map(|at| f32::from(u8::from(at % vocab == (at / vocab * 37 + 5) % vocab)).to_le_bytes())
            .collect::<Vec<_>>();
        library.copy_h2d(CuteafdDeviceBuffer { ptr: output.cast(), bytes: logits.len(), device_id: library.cuda_get_device()?,
            ..Default::default() }, &logits)
    };
    let head = TargetHead::Launch(Box::new(head));
    match depths {
        Some(depths) => drafter.draft_device_with_depths(sequences, depths, &input, head),
        None => drafter.draft_device_with(sequences, &input, head),
    }
}

/// Commits rows until slot 0 has `left` rows before the end of `drafter`'s context, for every `left` from more than a
/// block down to one, with slot 1 far from the end. Each time `check` gets both sequences and `left`.
/// `drafter` is on the current device, with memory that exists.
pub fn at_the_end_of_the_context(fixture: &cuteafd_ffi::native_library_lifetime_fixture::Fixture, library: &NativeLibrary,
    drafter: &DflashDrafter<'_>, mut check: impl FnMut(&[DraftSeq; 2], usize) -> Result<()>) -> Result<()> {
    let DraftContext::Mla(mla) = &drafter.context else { anyhow::bail!("only an MLA drafter's context has an end") };
    let (context, block) = (mla.layout.cache().layers[0].context(), drafter.cfg.block);
    fixture.accept_program_launches(library)?;
    fixture.accept_fp8_linear(library)?;
    drafter.prepare_workspace()?;
    for slot in 0..2 { drafter.reset_context(slot, 0)?; }
    let commit = |slot: usize, rows: std::ops::Range<usize>| rows.clone().step_by(TAP_ROWS).try_for_each(|start|
        drafter.update(&(start..rows.end.min(start + TAP_ROWS)).enumerate()
            .map(|(tap_row, position)| ContextRow { tap_row, slot, position }).collect::<Vec<_>>()));
    commit(0, 0..context - block - 2)?;
    commit(1, 0..69)?;
    let sequence = |slot, position| DraftSeq { slot, anchor: drafter.cfg.mask_token, position, valid_from: 0 };
    for left in (1..=block + 1).rev() {
        let end = context - left;
        commit(0, end - 1..end)?;
        check(&[sequence(0, end), sequence(1, 69)], left)?;
        for (slot, position) in [(0, end), (1, 69)] { ensure!(drafter.mla_frontier(slot)? == (0, position), "a draft moved slot {slot}"); }
    }
    Ok(())
}

/// A sequence with less than a block's rows left before the end of the context goes on without drafts, alone and in a
/// batch, and the other sequence of the batch keeps the drafts it gets alone, each to its own depth (#1471).
pub fn only_whole_blocks_are_drafted(fixture: &cuteafd_ffi::native_library_lifetime_fixture::Fixture, library: &NativeLibrary,
    drafter: &DflashDrafter<'_>) -> Result<()> {
    drafter.set_selector_readback(true, true);
    at_the_end_of_the_context(fixture, library, drafter, |&[end, far], left| {
        let (all, fits) = (drafter.cfg.drafts(), left >= drafter.cfg.block);
        let draft = |sequences: &[DraftSeq], depths: Option<&[usize]>| -> Result<Vec<_>> {
            Ok(draft_fixed(library, drafter, sequences, depths).with_context(|| format!("{left} rows before the end"))?
                .into_iter().map(|draft| (draft.tokens, draft.features, draft.confidence)).collect())
        };
        assert!(draft(&[end], Some(&[1, 1])).is_err(), "two depths for one sequence, {left} rows left");
        // Full depth, and then another depth for each; the one at the end has the larger.
        for depths in [None, Some([all, all / 2])] {
            let [end_depth, far_depth] = depths.unwrap_or([all; 2]);
            let one = |sequence, depth| draft(&[sequence], depths.map(|_| [depth]).as_ref().map(|depth| &depth[..]));
            let (end_alone, far_alone) = (one(end, end_depth)?.remove(0), one(far, far_depth)?.remove(0));
            assert_eq!(end_alone.0.len(), if fits { end_depth } else { 0 }, "alone, {left} rows left");
            assert_eq!(far_alone.0.len(), far_depth, "alone, far from the end");
            for swap in [false, true] {
                let (mut sequences, mut pair) = ([end, far], [end_depth, far_depth]);
                if swap { sequences.reverse(); pair.reverse(); }
                let mut drafts = draft(&sequences, depths.map(|_| &pair[..]))?;
                if swap { drafts.reverse(); }
                assert_eq!(drafts.iter().map(|draft| draft.0.len()).collect::<Vec<_>>(), [end_alone.0.len(), far_depth],
                    "{left} rows left, depths {depths:?}, swapped {swap}");
                if !fits { assert_eq!(drafts, [end_alone.clone(), far_alone.clone()], "{left} rows left, depths {depths:?}, swapped {swap}"); }
            }
        }
        Ok(())
    })
}

/// Full production MLA geometry, sparse checkpoint and allocation-only DSO.
/// Exercises the real loader, not a second test-only traversal or numerical oracle.
pub fn with_mla_arena_fixture(verify: impl FnMut(&DflashDrafter<'_>,
    &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    &cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Result<()>) -> Result<()> {
    with_mla_arena_fixture_precision(false, verify)
}

pub fn with_mla_arena_fixture_precision(complete: bool, verify: impl FnMut(&DflashDrafter<'_>,
    &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    &cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Result<()>) -> Result<()> {
    with_mla_arena_fixture_config(complete, false, verify)
}

pub fn with_mla_arena_fixture_config(complete: bool, windows_only: bool, mut verify: impl FnMut(&DflashDrafter<'_>,
    &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    &cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Result<()>) -> Result<()> {
    with_mla_fixture(complete, windows_only, false, |_, _, drafter, layout, planned| verify(drafter, layout, planned))
}

/// [`with_mla_arena_fixture_config`], and with `real` on memory that exists: the copies are done and the fixture's own
/// kernels compute, so the drafter can run, with two sequences in a batch. `verify` also gets the fixture and its library.
pub fn with_mla_fixture(complete: bool, windows_only: bool, real: bool,
    mut verify: impl FnMut(&cuteafd_ffi::native_library_lifetime_fixture::Fixture, &NativeLibrary, &DflashDrafter<'_>,
        &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        &cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Result<()>) -> Result<()> {
    use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors, serving_capacity::WeightArenaLayout};
    use cuteafd_loader_plan::formats::dflash::MlaDflashConfig;
    use crate::shared::memory::{device::Stream, weight_arena::DeviceWeightArena};
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    if real { fixture.immediate_copies(&library)?; } else { fixture.extent_only(&library)?; }
    fixture.quiet_events(&library, true)?;
    fixture.configure_memory(&library, 1, 96usize << 30)?;
    let device = Device { library: &library, id: 1 };
    let root = tempfile::tempdir_in(fixture.directory())?;
    let snapshot = root.path();
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&serde_json::json!({
        "architectures":["DFlash2DraftModel"], "hidden_size":7168,
        "intermediate_size":128, "num_hidden_layers":2, "num_attention_heads":64,
        "num_key_value_heads":64, "q_lora_rank":1536, "kv_lora_rank":512,
        "qk_nope_head_dim":128, "qk_rope_head_dim":64, "v_head_dim":128,
        "rms_norm_eps":1e-5, "vocab_size":256, "draft_vocab_size":256,
        "max_position_embeddings":65536, "num_target_layers":93,
        "layer_types":if windows_only { vec!["sliding_attention"; 2] } else { vec!["sliding_attention","full_attention"] }, "sliding_window":4096,
        "use_sliding_window":true, "is_causal":false, "mla_use_output_gate":false,
        "attention_bias":false, "hidden_act":"silu", "fc_norm":false,
        "rope_parameters":{"rope_type":"yarn", "rope_theta":50000., "factor":32.,
            "original_max_position_embeddings":32768, "beta_fast":32, "beta_slow":1,
            "mscale":1., "mscale_all_dim":1.},
        "dflash_config":{"attention_mode":"mla", "block_size":8,
            "conv_kernel_size":2, "conv_group_size":16, "selector_rank":256,
            "selector_top_k":16, "target_layer_ids":[0,1], "mask_token_id":0}
    }))?)?;
    let cfg = MlaDflashConfig::read(snapshot)?;
    write_safetensors(&snapshot.join("model.safetensors"), &cfg.tensor_shapes().iter()
        .map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
    for cache in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
        for representation in [GlmDraftRepresentation::Bf16Only, GlmDraftRepresentation::Fp8Only] {
            if complete && representation != GlmDraftRepresentation::Fp8Only { continue; }
            let layout = if complete {
                cfg.complete_fp8_runtime_layout(GlmDraftCapacity::new(2,1,8)?,8192,16384,library.sm_count()?,0,cache)?
            } else { cfg.runtime_layout(representation, GlmDraftCapacity::new(2, if real { 2 } else { 1 }, 8)?,
                8192, 16384, library.sm_count()?, fp8_linear::Fp8Rows::W8a16.code() as u8, cache)? };
            let p = layout.program();
            let shapes = [(7168, 256), (128, 7168), (14336, 7168), (7168, 1792), (7168, 256)]
                .into_iter().collect::<std::collections::BTreeSet<_>>();
            let mut entries = shapes.into_iter().map(|(k,n)| serde_json::json!({
                "name":format!("draft_bf16_k{k}_n{n}"), "pointers":[{"name":"x"},{"name":"w"},{"name":"out"}],
                "scalars":[{"name":"rows","type":"int32"}], "scratch_bytes_at_capacity":{},
                "capacity_rows":TAP_ROWS, "geometry":{"width":k,"outputs":n,
                    "output_dtype":"torch.bfloat16", "reduction":"ordered_k16", "tiles_by_rows":[[16,1,4,16,64,6]]}
            })).collect::<Vec<_>>();
            for (index, suffix, pointers, scalars, window) in [
                (0,"producer",vec!["x","kv_slots","positions","inv_freq","w_qkv_a","q_a_norm","kv_a_norm",
                    "w_q_b","w_uk","kv_cache","query","q_resid","scratch"],"fi",None),
                (1,"attention_full",vec!["query","kv_cache","page_table","cache_seqlens","cu_seqlens_q","attn","lse","scratch"],"iilif",None),
                (1,"attention_w4096",vec!["query","kv_cache","page_table","cache_seqlens","cu_seqlens_q","attn","lse","scratch"],"iilif",Some(4096)),
                (2,"output",vec!["attn","w_uv","w_o","out","scratch"],"i",None),
            ] {
                let mut geometry = serde_json::json!({"name":"mla_block_draft", "heads":64,"hidden":7168,
                    "q_lora_rank":1536,"kv_lora_rank":512,"qk_nope_dim":128,"qk_rope_dim":64,
                    "v_head_dim":128,"page_rows":64,"norm_eps":1e-5,"window_size":window,"kv_cache":cache.label()});
                match index {
                    0 => { geometry["rotary_style"] = "interleaved".into(); geometry["rotary_dim"] = 64.into(); }
                    1 => {
                        for (key,value) in [("max_context",p.context),("num_splits",p.splits),
                            ("chunks_per_split",p.chunks_per_split),("partial_output_bytes",p.partial_output_bytes),
                            ("partial_lse_bytes",p.partial_lse_bytes),("scratch_bytes",p.scratch[1])] { geometry[key] = value.into(); }
                        geometry["noncausal_block"] = true.into();
                    }
                    _ => geometry["output_gate"] = false.into(),
                }
                let (suffix, pointers) = if complete && index != 1 {
                    geometry["weight_dtype"] = "fp8".into();
                    geometry["projection_scale_k"] = 128.into();
                    geometry["batched_scale_k"] = 64.into();
                    if index == 0 {
                        ("producer_fp8_weights", vec!["x","kv_slots","positions","inv_freq","w_qkv_a","s_qkv_a",
                            "q_a_norm","kv_a_norm","w_q_b","s_q_b","w_uk","s_uk","kv_cache","query","q_resid","scratch"])
                    } else { ("output_fp8_weights", vec!["attn","w_uv","s_uv","w_o","s_o","out","scratch"]) }
                } else { (suffix, pointers) };
                let cache_suffix = if index == 2 { "" } else { cache.program_suffix() };
                entries.push(serde_json::json!({"name":format!("kimik3_mla_draft_{suffix}{cache_suffix}_m64"),
                    "pointers":pointers.iter().map(|name| serde_json::json!({"name":name})).collect::<Vec<_>>(),
                    "scalars":scalars.bytes().enumerate().map(|(i,kind)| serde_json::json!({"name":format!("s{i}"),
                        "type":match kind { b'i'=>"int32", b'l'=>"int64", _=>"float32" }})).collect::<Vec<_>>(),
                    "capacity_rows":64,"geometry":geometry,"scratch_bytes_at_capacity":{"scratch":p.scratch[index]}}));
            }
            fixture.register_programs(&library, &entries)?;
            let manifest = snapshot.join("programs.json");
            std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"programs":entries}))?)?;
            let programs = library.programs()?.with_manifest(&manifest)?;
            let requests = if complete {
                std::collections::BTreeMap::from([(1, cuteafd_loader_plan::draft_physical::mla_complete_fp8_arena_requests(&cfg)?)])
            } else { DflashDrafter::mla_arena_requests(snapshot, representation, 1)? };
            assert_eq!(layout.weight_arena_requests(), requests[&1]);
            if !complete { assert_eq!(cuteafd_loader_plan::draft_physical::mla_arena_requests(
                &cfg, representation)?, requests[&1]); }
            let planned = WeightArenaLayout::new("kimi/draft/1", requests[&1].clone())?;
            assert_eq!(planned.payload_bytes() as u64, layout.weights().resident_bytes()?);
            assert_eq!(planned.padding_bytes(), 0);
            let arena = DeviceWeightArena::new(device, planned.clone(), crate::shared::memory::TEST_ARENA)?;
            let base = arena.view(&requests[&1][0].0, requests[&1][0].1)?.buffer.ptr as usize;
            let stream = Stream::new(device)?;
            let mut bound = Vec::new();
            let (drafter, records) = device.run(|| crate::shared::experts::rtx::dense::recording(||
                DflashDrafter::load_mla_with(&library, &programs, crate::shared::speculation::dflash::TargetProjection::Native, "kimik3", snapshot, stream.raw,
                    layout.clone(), representation, fp8_linear::Fp8Scales::Amax, fp8_linear::Fp8Rows::W8a16, None,
                    |physical, name, bytes| {
                        assert_eq!(physical, 1);
                        let view = arena.view(name, bytes)?;
                        bound.push((name.to_owned(), view.buffer.ptr as usize - base, view.buffer.bytes));
                        Ok(view)
                    })))?;
            assert!(!records.operands.is_empty());
            if complete {
                let mut names = std::collections::BTreeSet::new();
                assert_eq!(bound.len(), planned.views().len());
                for (name, offset, bytes) in &bound {
                    assert!(names.insert(name));
                    let view = planned.view(name).context("complete MLA binder requested an unplanned owner")?;
                    assert_eq!((*offset,*bytes),(view.offset(),view.bytes()));
                }
                assert!(records.steps.iter().any(|step| step.jobs.iter().any(|job|
                    matches!(job,crate::shared::experts::rtx::dense::Job::AbsorbQuant { .. }))));
                assert!(records.steps.iter().all(|step|step.bytes()<=crate::shared::experts::rtx::dense::STEP_BYTES));
            } else { assert_arena_bindings(&planned, &requests[&1], &bound); }
            // A drafter that runs needs its weights; the checks of the allocations are made after the arena is gone.
            if real { device.run(|| verify(&fixture, &library, &drafter, &layout, &planned))?; }
            drop(arena);
            if !real { device.run(|| verify(&fixture, &library, &drafter, &layout, &planned))?; }
            stream.drain()?;
            drop(drafter);
            fixture.finish_ordered_uploads(&library)?;
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
        }
    }
    let tensors = cfg.tensor_shapes();
    write_safetensors(&snapshot.join("model.safetensors"), &tensors.iter().skip(1)
        .map(|(name, shape)| t(name, "BF16", shape)).collect::<Vec<_>>());
    assert!(DflashDrafter::mla_arena_requests(snapshot, GlmDraftRepresentation::Bf16Only, 1).is_err());
    write_safetensors(&snapshot.join("model.safetensors"), &tensors.iter()
        .map(|(name, shape)| t(name, "F32", shape)).collect::<Vec<_>>());
    assert!(DflashDrafter::mla_arena_requests(snapshot, GlmDraftRepresentation::Bf16Only, 1).is_err());
    Ok(())
}
