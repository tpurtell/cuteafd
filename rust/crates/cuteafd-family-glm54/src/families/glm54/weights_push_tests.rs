use super::*;
use crate::shared::fitq2_staging::HostArenaSink;
use cuteafd_loader_glm54::families::glm54::{Purpose, launch::LaunchRequest, testing};
use cuteafd_loader_io::formats::fitq2::fixture::patterned_bytes;
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill};
use rustix::fs::{XattrFlags, setxattr};
use std::{os::unix::fs::FileExt, path::Path};

#[test]
fn pushed_dense_matches_mounted() -> Result<()> {
    let model = tempfile::tempdir()?;
    let installed = tempfile::tempdir()?;
    // Keep every layer and operand but shrink the matrices for the CPU fixture.
    let cfg = GlmLoopConfig {
        hidden: 512,
        heads: 4,
        q_lora_rank: 256,
        kv_lora_rank: 256,
        index_heads: 4,
        dense_intermediate: 512,
        moe_intermediate: 512,
        experts: 16,
        ..testing::small()
    };
    let root = model.path();
    testing::write_core(&cfg, root, |_| false);
    let view = CheckpointView::select(root, CoreView::Original)?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(root.join("model.safetensors"))?;
    // write_core leaves exact tensors, embedding codes and the head sparse.
    for (name, record) in &view.fitq2().unwrap().records {
        for (field, part) in &record.parts {
            if field == "data" || field == "u8" || name == catalog::HEAD {
                let dtype = match part.dtype {
                    cuteafd_core::DType::F32 => "F32",
                    cuteafd_core::DType::Bf16 => "BF16",
                    _ => "U8",
                };
                let data = patterned_bytes(part.byte_offset, dtype, part.byte_length as usize);
                file.write_all_at(&data, part.byte_offset)?;
            }
        }
    }
    setxattr(
        root,
        "user.sparknest.cluster",
        br#"{"me":"test"}"#,
        XattrFlags::empty(),
    )?;
    setxattr(
        root.join("model.safetensors"),
        "user.sparknest.hosts",
        br#"["test"]"#,
        XattrFlags::empty(),
    )?;
    let view = CheckpointView::select(root, CoreView::Original)?;
    let catalog = testing::open(cfg, &view)?;
    let programs = testing::install(
        installed.path(),
        &catalog.cfg,
        catalog.routed_programs(&view)?,
        |_| 1 << 20,
    );
    check::<1>(&view, &catalog, &programs)?;
    check::<2>(&view, &catalog, &programs)
}

fn check<const N: usize>(view: &CheckpointView, catalog: &Catalog, programs: &Path) -> Result<()> {
    // Exercise a nonzero RoPE initializer offset and a short last block.
    let context = (1 << 16) + 128;
    let launch = Launch::open(
        view,
        catalog.clone().into(),
        &LaunchRequest {
            purpose: Purpose::Plan,
            programs,
            sms: &[188; N],
            sparks: 0,
            decode_rows: 64,
            prefill_rows: 256,
            waves: 1,
            context,
            sequences: 4,
            prefill: fitq_prefill::Request::Auto,
            decode: fitq_decode::Request::AUTO,
        },
    )?;
    let group = Group::<N>::new(&launch)?;
    let budgets = group.demand()?.map(|d| d.staging.bytes().unwrap());
    push_fitq2_dense::check_dense_landing(
        view,
        group.layouts(),
        group.contract(&|view, rank, projections| group.selection(view, rank, projections)),
        budgets,
        |rank, projections| {
            let card = &launch.dense.cards[rank];
            ensure!(
                projections == card.staging,
                "dense projections differ on rank {rank}/{N}"
            );
            let mut sink = HostArenaSink::new(card.arena.clone());
            let plan = fills(catalog, view, card, rank, N)?;
            stage(view, &catalog.cfg, &plan, context, &mut sink)?;
            stage_dense_projections(view.snapshot(), &card.staging, &mut sink)?;
            Ok(sink)
        },
    )
}
