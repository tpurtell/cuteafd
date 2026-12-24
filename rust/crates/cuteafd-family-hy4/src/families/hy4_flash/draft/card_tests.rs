//! The drafter alone on one card: its BF16 weights, embedding and LM head from the vendor's checkpoint, and the target's
//! side (KV records, hidden row) from files, as `Drafter::dump_inputs` or the F32 reference write them.
use super::*;
use crate::shared::{memory::device::Device, target_head::{self, TargetHead}, token_io::{EmbedPlacement, EmbedSource}};
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use std::{env, path::{Path, PathBuf}};

/// Proposes for every directory in `CUTEAFD_DRAFT_INPUTS`, one by one and in one batch, and puts the drafts into its
/// `request.json`; `dfly_replay.py` compares them with the reference.
#[test]
#[ignore = "requires SM120, CUTEAFD_NATIVE_LIB, CUTEAFD_DEPLOYMENT_TEST_PROGRAMS, the vendor's CUTEAFD_SNAPSHOT and CUTEAFD_DRAFT_INPUTS"]
fn drafts_from_recorded_inputs() -> Result<()> {
    let checkpoint = Checkpoint::open_view(&CheckpointView::select(Path::new(&env::var("CUTEAFD_SNAPSHOT")?), CoreView::Original)?)?;
    let text = Hy4FlashConfig::from_hf(&checkpoint.config)?;
    let cfg = Hy4DflyConfig::from_hf(&checkpoint.config, &text)?.context("no drafter")?;
    let mut dirs = std::fs::read_dir(env::var("CUTEAFD_DRAFT_INPUTS")?)?.map(|entry| Ok(entry?.path())).collect::<Result<Vec<PathBuf>>>()?;
    dirs.sort();
    ensure!(dirs.len() > 9 && dirs.len() <= MAX_BATCH, "{} recorded proposals; one batch needs 10 to {MAX_BATCH}", dirs.len());
    let requests = dirs.iter().map(|dir| Ok(serde_json::from_slice(&std::fs::read(dir.join("request.json"))?)?))
        .collect::<Result<Vec<serde_json::Value>>>()?;

    // SAFETY: operator-supplied linked build for this family.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load_for_experts(env::var("CUTEAFD_NATIVE_LIB")?, cuteafd_core::ExpertGeometry::HY4_FLASH)? };
    library.cuda_set_device(0)?;
    let device = Device { library: &library, id: 0 };
    let programs = library.programs()?.with_manifest_value_for_sms(
        serde_json::from_slice(&std::fs::read(env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?)?, library.sm_count()?)?;
    let stream = Stream::new(device)?;
    let upload = |bytes: &[u8]| -> Result<Allocation<'_>> {
        let plane = Allocation::new(device, bytes.len(), Tag::workspace("test/hy4f-draft"))?;
        library.copy_h2d(plane.buffer, bytes)?;
        Ok(plane)
    };

    let format = MlaKvLayout::Bf16;
    let admission = Admission::new_tp_with_context(&checkpoint, &text, &cfg, &BTreeMap::new(), format, dirs.len(), 64, 1, false)?;
    let drafter = Drafter::new(&[device], &programs, &checkpoint, &text, cfg.clone(), admission, format, dirs.len(), 64)?;
    let tensor = checkpoint.tensors.iter().find(|tensor| tensor.meta.name == "model.embed_tokens.weight").context("no embedding")?;
    let source = EmbedSource::new(&checkpoint.snapshot, &tensor.shard, &tensor.meta, H)?;
    let (embedding, ()) = TokenEmbedding::load(&library, source, EmbedPlacement::Gpu, || Ok(()))?;
    let head_weight = upload(&read_tensor_bytes(&checkpoint, "lm_head.weight")?.0)?;
    let head_workspace = Allocation::new(device, cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE, Tag::workspace("test/hy4f-draft-head"))?;
    // SAFETY: the workspace outlives the head.
    let head = unsafe { library.vocabulary_head_rows(head_workspace.buffer.ptr, H as u32, HEAD_ROWS as u32, text.vocab_size as u32,
        TargetHead::configured().native_mode())? };
    let logits = Allocation::new(device, HEAD_ROWS * text.vocab_size * 4, Tag::workspace("test/hy4f-draft-logits"))?;
    let rope = upload(&super::super::weights::inv_freq_bytes(text.qk_rope_dim, text.sparse_rope_theta))?;

    // One pool a layer with every request's records behind each other; the recall lists point at them.
    let record = format.record_bytes();
    let mut pools = BTreeMap::new();
    for (stage, &layer) in cfg.target_kv_layers.iter().enumerate() {
        let mut pool = Vec::new();
        for (slot, dir) in dirs.iter().enumerate() {
            let first = pool.len() / record;
            pool.extend(std::fs::read(dir.join(format!("records.{stage}.bf16")))?);
            let mut recall: Vec<i32> = (first as i32..(pool.len() / record) as i32).collect();
            ensure!(recall.len() == TOPK.min(requests[slot]["position"].as_u64().context("position")? as usize), "{}: records", dir.display());
            recall.resize(TOPK, -1);
            library.copy_h2d(drafter.ranks[0].recall(cfg.layers, false, slot, stage)?, &words(&recall))?;
        }
        pools.insert(layer, upload(&pool)?);
    }
    let mut members = Vec::new();
    for (slot, (dir, request)) in dirs.iter().zip(&requests).enumerate() {
        let number = |name: &str| request[name].as_i64().with_context(|| format!("{}: {name}", dir.display()));
        library.copy_h2d(drafter.ranks[0].hidden(false, slot)?, &std::fs::read(dir.join("hidden.bf16"))?)?;
        let pos = number("position")? as usize;
        drafter.publish(slot, pos);
        members.push(Member { slot, pos, bonus: number("bonus")? as u32, depth: cfg.num_speculative_tokens, rope_delta: number("rope_delta")? as _ });
    }
    let propose = |members: &[Member]| drafter.propose(&[&stream], &embedding, members, None, &[rope.buffer], None, false,
        |_, layer| Ok(pools[&layer].buffer),
        |hidden, rows| {
            // SAFETY: live planes of the head's shape; the drafter drains the stream.
            unsafe { target_head::launch(TargetHead::configured(), &head, hidden.ptr, head_weight.buffer.ptr, logits.buffer.ptr.cast(), rows, stream.raw)? };
            Ok(DeviceLogits { ptr: logits.buffer.ptr, rows, vocab: text.vocab_size, stride: text.vocab_size, stream: stream.raw, greedy: None })
        });
    let single = members.iter().map(|member| Ok(propose(std::slice::from_ref(member))?.remove(0))).collect::<Result<Vec<_>>>()?;
    ensure!(single.iter().all(|drafts| drafts.len() == cfg.num_speculative_tokens), "a proposal ended early: {single:?}");
    ensure!(propose(&members)? == single, "a batch of {} drafts other tokens than single requests", members.len());
    for ((dir, mut request), drafts) in dirs.iter().zip(requests).zip(single) {
        request["drafts"] = drafts.into();
        std::fs::write(dir.join("request.json"), request.to_string())?;
    }
    Ok(())
}
