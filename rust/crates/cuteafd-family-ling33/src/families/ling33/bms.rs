//! BMS records (`i4m`, `i4m:i8`): while a page of 64 rows is still filling up, its rows also lie next to the records in BF16.
//! Once it is full, a seal launch turns them into the records that stay, with a header per quarter of the page.
//!
//! Prefill seals its own pages around the attention of each MLA layer. The pages that a decode step completes are sealed
//! after `accept`, so a rejected row is in no header; its place in the open page is written again by the row that takes it.
//! On two GPUs each has the open pages of its own MLA layers and seals them on its own stream.
//!
//! As for GLM-5.4: no graphs, one prefill unit at a time, and no step crosses the end of a page.
use super::{pools::UNIT_ROWS, tables::Span};
use crate::shared::{
    bms_mla::open_pages::{unit_seals, unit_slots, CardPages, Part, Setup},
    bms_seal::PrefillSealer,
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaBmsNames, MlaSealOwner};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_ling33::families::ling33::cache::{CacheLayout, PAGE_ROWS};
use std::ffi::c_void;

/// The rows that a deployment runs at a time.
pub struct Rows {
    pub sequences: usize,
    pub decode: usize,
    pub unit: usize,
}

/// The open pages and seals of one GPU, whose MLA layers have the records `banks` in the order of `layout`.
///
/// # Safety
/// As [`CardPages::new`].
pub unsafe fn card<'a>(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, layout: &CacheLayout, banks: Vec<Buffer>, rows: &Rows) -> Result<CardPages<'a>> {
    let owner = MlaSealOwner::new(layout.kv_cache, true).with_context(|| format!("Ling-3.3's {} KV has no seals", layout.kv_cache))?;
    let names = owner.names("ling33", MlaBmsNames::Tag);
    let setup = Setup { family: "Ling-3.3", id: "ling33", names: &names, owner, page_bytes: layout.page_bytes, pool_rows: UNIT_ROWS,
        sequences: rows.sequences, decode_rows: rows.decode, unit_rows: rows.unit };
    // SAFETY: the caller's contract.
    unsafe { CardPages::new(device, stream, programs, &setup, vec![("seal.history", banks)]) }
}

/// The slot of the open page for every row of a decode step.
pub fn step(spans: &[Span<'_>]) -> Result<Vec<i32>> {
    for span in spans {
        ensure!(span.start % PAGE_ROWS + span.rows <= PAGE_ROWS, "Ling-3.3 decodes {} rows from {} on, past the end of a page", span.rows, span.start);
    }
    Ok(spans.iter().flat_map(|span| std::iter::repeat_n(span.slot as i32, span.rows)).collect())
}

/// The slot of the open page for every row of a prefill unit, -1 for the rows of pages that are complete at once, and its
/// seals. `ends`: where the call ends for each of `spans`.
pub fn unit(spans: &[Span<'_>], ends: &[usize]) -> Result<(Vec<i32>, PrefillSealer)> {
    ensure!(spans.len() == ends.len(), "{} ends of {} sequences", ends.len(), spans.len());
    let parts = spans.iter().zip(ends).map(|(span, &end)| Part { slot: span.slot, pages: span.units, rows: span.start..span.start + span.rows, end }).collect::<Vec<_>>();
    Ok((unit_slots(&parts)?, unit_seals(&parts, UNIT_ROWS, |n| spans[n].units)?))
}
