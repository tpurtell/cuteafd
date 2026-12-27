//! The rings of a window-ring MLA drafter in a prefix snapshot. One mark is a header and one request's rings, on the
//! drafter's card. The header has the row at which the rings ended, or says that they did not hold the whole sequence:
//! a request that goes on from the snapshot then drafts with the context of the one that wrote it, or starts its rings
//! empty at that row. The family owns the marks' memory, counts it in its plan and lists it for the host copies.
use super::glm_drafter::GlmDrafter;
use crate::shared::{decode_graph::fatal_drain, memory::{device::{Device, Event}, HostAllocation, Tag}, prefix::view};
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, CuteafdHostBuffer};
use cuteafd_loader_plan::formats::dflash::WINDOW_MARK_HEADER as HEADER;
use std::{cell::RefCell, ffi::c_void};

/// In a header whose rings are no part of the mark.
const COLD: u64 = u64::MAX;

pub struct WindowMarks<'a> {
    /// Pinned, for the one header that is on its way.
    header: RefCell<HostAllocation<'a>>,
    landed: Event<'a>,
    /// The drafter's, which its context updates and its drafts are ordered on.
    stream: *mut c_void,
    /// Bytes of one request's rings.
    windows: usize,
}

impl<'a> WindowMarks<'a> {
    /// For `drafter`, whose every layer keeps a window ring. A drafter on the target's first card works on `lead`'s
    /// stream `stream`.
    pub fn new(drafter: &GlmDrafter<'a>, lead: Device<'a>, stream: *mut c_void, tag: Tag) -> Result<Self> {
        ensure!(drafter.mla_windows_only(), "a snapshot keeps the rings of a drafter whose whole context is its rings");
        let windows = drafter.mla_window_segments(0)?.iter().map(|window| window.bytes).sum();
        let device = drafter.device().unwrap_or(lead);
        device.run(|| Ok(Self { header: RefCell::new(HostAllocation::new(lead.library, HEADER, tag)?), landed: Event::new(device)?,
            stream: drafter.stream().unwrap_or(stream), windows }))
    }

    /// The card that the marks are on.
    pub fn device(&self) -> Device<'a> { self.landed.device }

    /// Bytes of one mark.
    pub fn bytes(&self) -> usize { HEADER + self.windows }

    /// The pinned header, as the family's plan counts it.
    pub fn header(&self) -> CuteafdHostBuffer { self.header.borrow().buffer }

    /// `mark` gets the rings of `rings`, a slot and the row its sequence ends at, if they hold every row the drafter
    /// reads up to there. Else, and without a slot that drafts, it says that it has none. The mark is whole when this
    /// returns.
    pub fn capture(&self, drafter: &GlmDrafter<'a>, mark: Buffer, rings: Option<(usize, usize)>) -> Result<()> {
        let warm = match rings {
            Some((slot, len)) if drafter.mla_frontier(slot)? == (0, len) => Some((slot, len)),
            _ => None,
        };
        let library = self.landed.device.library;
        self.transfer(mark, |header, device, stream| {
            if let Some((slot, _)) = warm { self.copy(drafter, mark, slot, true)?; }
            header.bytes_mut()[..8].copy_from_slice(&warm.map_or(COLD, |(_, len)| len as u64).to_le_bytes());
            // SAFETY: the pinned source and the mark stay until the event has landed.
            unsafe { library.copy_h2d_async(device, header.bytes(), stream) }
        }, |_| ())
    }

    /// The rings of `slot` for a request that goes on at row `len`: those of `mark` if it has them up to that row,
    /// else empty from there on. Returns whether they are the mark's.
    pub fn restore(&self, drafter: &GlmDrafter<'a>, mark: Option<Buffer>, slot: usize, len: usize) -> Result<bool> {
        let library = self.landed.device.library;
        let warm = match mark {
            Some(mark) => self.transfer(mark, |header, device, stream| {
                // SAFETY: nobody reads the pinned header before the event has landed.
                unsafe { library.copy_d2h_host_buffer_async(header.buffer, device, HEADER, stream) }
            }, |header| u64::from_le_bytes(header.bytes()[..8].try_into().unwrap()) == len as u64)?,
            None => false,
        };
        match mark.filter(|_| warm) {
            Some(mark) => {
                self.copy(drafter, mark, slot, false)?;
                drafter.restore_mla_windows(slot, len)?;
            }
            None => drafter.reset_context(slot, len)?,
        }
        Ok(warm)
    }

    /// Between the rings of `slot` and their place behind the header of `mark`.
    fn copy(&self, drafter: &GlmDrafter<'a>, mark: Buffer, slot: usize, capture: bool) -> Result<()> {
        let mut offset = HEADER;
        let parts = drafter.mla_window_segments(slot)?.iter().map(|window| {
            let part = view(mark, offset, window.bytes)?;
            offset += window.bytes;
            Ok(part)
        }).collect::<Result<Vec<_>>>()?;
        ensure!(offset == self.bytes() && mark.bytes == offset, "a mark of {} bytes for rings and a header of {offset}", mark.bytes);
        drafter.copy_mla_windows(slot, &parts, capture)
    }

    /// Runs `transfer` between the pinned header and the one of `mark` on the drafter's stream and waits for it, since
    /// the cache publishes and reads a mark at once. `finish` reads the pinned header afterwards.
    fn transfer<T>(&self, mark: Buffer, transfer: impl FnOnce(&mut HostAllocation<'a>, Buffer, *mut c_void) -> Result<()>,
        finish: impl FnOnce(&HostAllocation<'a>) -> T) -> Result<T> {
        let (device, stream) = (self.landed.device, self.stream);
        let on_card = view(mark, 0, HEADER)?;
        device.run(|| {
            let mut header = self.header.borrow_mut();
            let submitted = transfer(&mut header, on_card, stream);
            // SAFETY: both allocations outlive the event, and the stream is one of this card.
            let joined = unsafe { device.library.cuda_event_record(self.landed.raw, stream)
                .and_then(|()| device.library.cuda_event_synchronize(self.landed.raw)) };
            if joined.is_err() {
                // SAFETY: the cache must not use a mark again while a copy is on its way.
                fatal_drain(unsafe { device.library.cuda_stream_synchronize(stream) }, "draft mark header");
            }
            submitted.and(joined)?;
            Ok(finish(&header))
        })
    }
}
