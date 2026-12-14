use anyhow::{Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_daemon_shared::shared::experts::rtx::push::tests::receive_pushed;

#[test]
fn packed_head_push_delivers_transient_source_before_arena_pack() -> Result<()> {
    use crate::families::deepseek_v41::v41_tensors::{Fp8Head, HeadCopy, VocabularyShard};
    use crate::shared::experts::rtx::dense::{Recorder, Rect};
    use crate::shared::memory::{Tag, device::Device, weight_arena::DeviceWeightArena};
    use cuteafd_loader::plan::testing::{t, write_snapshot};

    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let root = tempfile::tempdir_in(fixture.directory())?;
    let rows = 16;
    write_snapshot(root.path(), &serde_json::json!({}), &[t("head.weight", "BF16", &[rows, 5120])], None);
    let checkpoint = cuteafd_loader::plan::Checkpoint::open(root.path())?;
    let whole = Rect::tensor(&checkpoint, "head.weight", None, None)?;
    let layout = cuteafd_core::packed_head::PackedHeadLayout::new(rows, 5120)?;
    let arena = DeviceWeightArena::new(
        Device { library: &library, id: 0 },
        cuteafd_loader::serving_capacity::WeightArenaLayout::new(
            "v41/push/head",
            [("head.packed12".into(), layout.total_bytes())],
        )?,
        ArenaTag::weights("v41/target"),
    )?;
    let shard_path = whole.path.clone();
    let saved = shard_path.with_extension("held");
    std::fs::rename(&shard_path, &saved)?;
    let recorder = Recorder::start(true)?.context("push recorder")?;
    let shard = VocabularyShard::load_recipe(&library, whole, Some(&arena), Fp8Head::Packed)?;
    let records = recorder.finish();
    std::fs::rename(saved, shard_path)?;
    assert_eq!(records.operands.len(), 1);
    assert!(records.steps.is_empty());
    let source = records.operands[0].buffer;
    assert_eq!(source.bytes, rows * 10240);
    assert_eq!(cuteafd_ffi::memory_ledger::tag_of(source.ptr as usize), Some(Tag::staging("v41/head.bf16")));
    assert!(shard.weight().is_none());
    let head = shard.packed_head().context("packed destination")?;
    assert_eq!(head.bytes(), layout.total_bytes());
    // Projection borrowers can exist before delivery without exposing BF16.
    assert!(matches!(shard.copy(), Some(HeadCopy::Packed(_))));
    // Native fixture paths exceed the Unix socket limit under a task Cargo target.
    let sockets = tempfile::tempdir()?;
    receive_pushed(Device { library: &library, id: 0 }, None, root.path(), sockets.path(), &records, None, 0, 0)?;
    shard.finish_push()?;
    assert!(!shard.has_pending_push());
    assert_eq!(cuteafd_ffi::memory_ledger::tag_of(source.ptr as usize), None);
    let mut buffers = Vec::new();
    head.visit("", &mut |_, buffer| buffers.push(buffer));
    assert_eq!(buffers[0].ptr, arena.view("head.packed12", layout.total_bytes())?.buffer.ptr);
    // Completion is idempotent; the verified immutable destination is not repacked.
    shard.finish_push()?;
    Ok(())
}
