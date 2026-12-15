use super::cache::KvFormats;
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use anyhow::{ensure, Context, Result};
/// One pinned source per stable destination and stream, retained by NativeLibrary.
pub const ORDERED_UPLOADS: [&str; 10] = [
    "tokens",
    "positions",
    "full_slots",
    "ring_slots",
    "step_slots",
    "state_slots",
    "first",
    "pages",
    "probabilities",
    STEP_HEADER_PLANE,
];

/// The 16-byte `DecodeStepHeader` (`cuteafd_decode_step.h`) whose first word is
/// the `*d_live_rows` every zero-waste kernel of a bucketed decode graph reads
/// (#322). Uploaded on the rank stream with the step tables, at a stable
/// address the graphs capture.
pub const STEP_HEADER_PLANE: &str = "step_header";
pub const STEP_HEADER_BYTES: usize = 16;

/// The one owner ID of a rank's workspace arena, admitted and retained alike.
pub fn workspace_id(rank: usize) -> String {
    format!("lfm3.r{rank}.workspace")
}

/// The workspace arena of logical rank `rank`, named by [`workspace_id`].
pub fn workspace_layout(
    rank: usize,
    ranks: usize,
    rows: usize,
    context: usize,
    head_rows: usize,
    formats: KvFormats,
    scratch: usize,
) -> Result<WeightArenaLayout> {
    let bms = formats.full.bms_layout().is_some();
    if bms {
        cuteafd_ffi::lfm3::BmsFullLayout::new(formats.full, ranks)?;
    }
    workspace_layout_inner(
        rank, ranks, rows, context, head_rows, formats, scratch, bms,
    )
}

/// Candidate-only layout: one stable metadata view in the existing workspace
/// owner, with a separate ordered pinned mirror reserved for that view.
pub fn bms_candidate_workspace_layout(
    rank: usize,
    ranks: usize,
    rows: usize,
    context: usize,
    head_rows: usize,
    formats: KvFormats,
    scratch: usize,
) -> Result<WeightArenaLayout> {
    cuteafd_ffi::lfm3::BmsFullLayout::new(formats.full, ranks)?;
    workspace_layout_inner(
        rank, ranks, rows, context, head_rows, formats, scratch, true,
    )
}

pub const BMS_STAGING_SLOTS: &str = "bms_staging_slots";

#[allow(clippy::too_many_arguments)]
fn workspace_layout_inner(
    rank: usize,
    ranks: usize,
    rows: usize,
    context: usize,
    head_rows: usize,
    formats: KvFormats,
    scratch: usize,
    bms: bool,
) -> Result<WeightArenaLayout> {
    ensure!(
        matches!(ranks, 1 | 2)
            && rank < ranks
            && rows > 0
            && head_rows > 0
            && head_rows <= rows
            && context > 0
            && context <= 262144
            && scratch > 0,
        "invalid LFM3 workspace geometry"
    );
    let bytes = |rows: usize, width: usize, element: usize| {
        rows.checked_mul(width)
            .and_then(|n| n.checked_mul(element))
            .context("LFM3 workspace extent overflow")
    };
    let (channels, heads, kv_heads) = (2048 / ranks, 16 / ranks, 4 / ranks);
    let h = bytes(rows, 2048, 2)?;
    let table = bytes(context, 64, 2)?;
    let i32s = bytes(rows, 1, 4)?;
    let i64s = bytes(rows, 1, 8)?;
    let mut views = vec![
        ("hidden", h),
        ("norm", h),
        ("projection", bytes(rows, 3 * channels, 2)?),
        ("operator", bytes(rows, channels, 2)?),
        ("delta", h),
        ("gate", bytes(rows, heads, 2)?),
        (
            "step",
            bytes(rows, formats.sliding().record_bytes(kv_heads, 128), 1)?,
        ),
        ("scratch", scratch),
        ("expert_ids", i32s),
        ("probabilities", i32s),
        ("global_cos", table),
        ("global_sin", table),
        ("sliding_cos", table),
        ("sliding_sin", table),
        ("tokens", i32s),
        ("positions", i64s),
        ("full_slots", i64s),
        ("ring_slots", i64s),
        ("state_slots", i32s),
        ("first", i32s),
        ("pages", bytes(rows, context.div_ceil(64), 4)?),
        ("step_slots", i64s),
        ("logits", bytes(head_rows, 128000 / ranks, 2)?),
        (STEP_HEADER_PLANE, STEP_HEADER_BYTES),
    ];
    if bms {
        views.push((BMS_STAGING_SLOTS, i32s));
    }
    WeightArenaLayout::new(
        workspace_id(rank),
        views.into_iter().map(|(name, n)| (name.to_owned(), n)),
    )
}
