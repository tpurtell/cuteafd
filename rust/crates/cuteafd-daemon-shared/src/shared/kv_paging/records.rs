//! Read sealed Spark records into already admitted, registered compact staging.
//! A read retains the whole directory entry through the last owner consumer.
//! There is deliberately no frame binding, restore commit or serving policy here.

use super::tx::StoreLegSpec;
use super::{
    BackingTicket, BackingTier, BackingVault, ConsumerEventId, KvPagingError, KvTierCoordinator,
    VaultHandle, VaultSlotBinding,
};
use crate::shared::prefix::remote_copy::{VaultRecordFetch, VaultStatus};
use cuteafd_core::{remote_arena::KvBankPage, KV_BMS_BLOCK_ROWS};
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange};
use std::{cell::Cell, rc::Rc};

/// One page-local selection from the step's directory view. Revalidate the
/// entire binding, including its generation, before posting each chunk.
#[derive(Clone, Copy)]
pub struct RecordSelection<'a> {
    pub logical_unit: usize,
    pub binding: VaultSlotBinding,
    pub bank: u32,
    pub rows: &'a [u64],
}

/// Construct and retain on the scheduler owner thread. The handoff shares
/// only the lane's busy bit with the owner-thread runtime. The driver thread
/// receives a wake flag, never a scratch token.
///
/// One exclusive lane allocation. The placement owner supplies a disjoint
/// registered span, its uniform component geometry and admitted row capacity.
/// Keep this token with the allocation, including after a failed read.
pub struct RecordScratch {
    device: i32,
    component: StoreLegSpec,
    page: KvBankPage,
    range: DeviceRange,
    capacity: usize,
    busy: Rc<Cell<bool>>,
}

impl RecordScratch {
    pub fn new(
        device: i32,
        component: StoreLegSpec,
        page: KvBankPage,
        range: DeviceRange,
        capacity: usize,
    ) -> Self {
        Self {
            device,
            component,
            page,
            range,
            capacity,
            busy: Rc::new(Cell::new(false)),
        }
    }

    pub fn available(&self) -> bool {
        !self.busy.get()
    }
}

/// Only the directory lease can manufacture a request. Each chunk consumes
/// one ticket and the transport validates its actual fragmented op count.
pub struct LeasedRecords<'a> {
    binding: VaultSlotBinding,
    device: i32,
    fetch: VaultRecordFetch<'a>,
}

impl LeasedRecords<'_> {
    // carve checked the complete span, including its base offset.
    fn compact_bytes(&self) -> usize {
        self.fetch.dst.bytes + self.fetch.header_dst.map_or(0, |r| r.bytes)
    }

    pub(super) fn parts(&self) -> (VaultSlotBinding, i32, &VaultRecordFetch<'_>) {
        (self.binding, self.device, &self.fetch)
    }
}

fn rejected(msg: &str) -> KvPagingError {
    KvPagingError::Rejected(msg.into())
}

/// Compact order is selection order, each row list immediately followed by
/// its distinct BMS block headers in ascending block order. This layout is
/// input to owner scatter, never directly usable as a native attention page.
fn carve<'a>(
    scratch: &RecordScratch,
    offset: usize,
    selection: RecordSelection<'a>,
) -> Result<LeasedRecords<'a>, KvPagingError> {
    let page = scratch.page;
    let RecordSelection {
        rows,
        bank,
        binding,
        ..
    } = selection;
    if rows.is_empty() || rows.iter().any(|&r| r >= page.records_per_page) {
        return Err(rejected("empty or out-of-page record selection"));
    }
    let bytes = usize::try_from(page.record_bytes)
        .ok()
        .and_then(|n| n.checked_mul(rows.len()))
        .ok_or(KvPagingError::Overflow("record_bytes"))?;
    let header_bytes = if let Some(bms) = page.bms {
        // Vault geometry uses u16 rows per slot. Count blocks in linear
        // time even for repeated rows without allocating per selection.
        const WORDS: usize = (u16::MAX as usize + 1).div_ceil(KV_BMS_BLOCK_ROWS * 64);
        let mut seen = [0_u64; WORDS];
        let mut count = 0_usize;
        for &row in rows {
            let block = usize::from(u16::try_from(row).map_err(|_| rejected("invalid BMS row"))?)
                / KV_BMS_BLOCK_ROWS;
            let mask = 1_u64 << (block % 64);
            let word = &mut seen[block / 64];
            count += usize::from(*word & mask == 0);
            *word |= mask;
        }
        count
            .checked_mul(bms.header)
            .ok_or(KvPagingError::Overflow("record_headers"))?
    } else {
        0
    };
    let end = offset
        .checked_add(bytes)
        .and_then(|n| n.checked_add(header_bytes))
        .ok_or(KvPagingError::Overflow("record_staging"))?;
    if end > scratch.range.bytes || scratch.range.addr.checked_add(end as u64).is_none() {
        return Err(rejected("record chunk exceeds admitted staging"));
    }
    let addr = scratch.range.addr + offset as u64;
    Ok(LeasedRecords {
        binding,
        device: scratch.device,
        fetch: VaultRecordFetch {
            slot: u64::from(binding.slot),
            generation: binding.generation,
            bank,
            rows,
            dst: DeviceRange { addr, bytes },
            header_dst: (header_bytes != 0).then_some(DeviceRange {
                addr: addr + bytes as u64,
                bytes: header_bytes,
            }),
        },
    })
}

/// Only a terminal ticket can establish quiescence after a drive failure.
fn record_progress(
    drive: Result<(), KvPagingError>,
    status: VaultStatus,
) -> Result<bool, KvPagingError> {
    match status {
        VaultStatus::Pending if drive.is_ok() => Ok(false),
        VaultStatus::CompleteGpuVisible => drive.map(|()| true),
        VaultStatus::Failed { quiescent, reason } => {
            Err(KvPagingError::Transport { quiescent, reason })
        }
        VaultStatus::Pending | VaultStatus::Closed | VaultStatus::Sealed => {
            let reason = match drive {
                Ok(()) => "record ticket lost without drain proof".to_owned(),
                Err(e) => format!("record ticket not retired after drive failure: {e}"),
            };
            Err(KvPagingError::Transport {
                quiescent: false,
                reason,
            })
        }
    }
}

#[test]
fn drive_failure_cannot_retire_an_outstanding_record_ticket() {
    let drive = Err(KvPagingError::Transport {
        quiescent: true,
        reason: "drive failed".into(),
    });
    assert!(matches!(
        record_progress(drive, VaultStatus::Pending),
        Err(KvPagingError::Transport {
            quiescent: false,
            ..
        })
    ));
}

#[derive(Clone, Copy)]
enum State {
    Next,
    Pending(BackingTicket),
    Visible,
    Finished,
}

/// After the async owner future returns or is cancelled no borrowed
/// selections are needed. A pending ticket owns its descriptors. A visible
/// result remains pinned until the matching GPU step retires.
pub(super) struct RecordHold {
    snapshot: u64,
    addr: u64,
    busy: Rc<Cell<bool>>,
    pub(super) fence: RecordFence,
}

#[derive(Clone, Copy)]
pub(super) enum RecordFence {
    Cancelled(BackingTicket),
    Consumer(ConsumerEventId),
}

impl RecordHold {
    pub(super) fn release(self, coordinator: &mut KvTierCoordinator) {
        coordinator.unpin_vaulted_snapshot(self.snapshot);
        self.busy.set(false);
    }

    pub(super) fn quarantine(self, coordinator: &mut KvTierCoordinator) {
        coordinator
            .fences_mut()
            .quarantine_permanently(&[], &[self.addr]);
    }
}

pub(super) fn poll_record_ticket(
    vault: &mut dyn BackingVault,
    ticket: BackingTicket,
) -> Result<bool, KvPagingError> {
    // Even a failed drive requires the destructive poll to retire the ticket.
    let progress = record_progress(vault.drive(), vault.poll_ticket(ticket));
    if let Err(KvPagingError::Transport {
        quiescent: false,
        reason,
    }) = &progress
    {
        vault.mark_down(false, reason.clone());
    }
    progress
}

/// Sequential chunks bound the number of live tickets to one. A later
/// rejection therefore has no earlier outstanding DMA to roll back.
///
/// Cancellation must retain this read in the scheduler cleanup queue and
/// continue polling to a terminal result. Retire any visible result only
/// after the owner fence completes. Dropping a pending read quarantines
/// storage but cannot poll the engine and leaves its ticket occupied.
#[must_use = "drive to completion and retire the owner fence before reuse"]
pub struct RecordRead<'a, V> {
    vault: &'a mut V,
    coordinator: &'a mut KvTierCoordinator,
    snapshot: u64,
    scratch: &'a mut RecordScratch,
    remaining: &'a [RecordSelection<'a>],
    consumer: ConsumerEventId,
    bytes: usize,
    state: State,
    handoff: Option<&'a mut Option<RecordHold>>,
}

impl<'a, V> RecordRead<'a, V> {
    pub fn begin(
        coordinator: &'a mut KvTierCoordinator,
        vault: &'a mut V,
        snapshot: u64,
        scratch: &'a mut RecordScratch,
        selections: &'a [RecordSelection<'a>],
        consumer: ConsumerEventId,
    ) -> Result<Self, KvPagingError> {
        let Some(source) = coordinator.vaulted_snapshots().get(&snapshot) else {
            return Err(rejected("missing record source"));
        };
        if scratch.busy.get()
            || coordinator
                .fences()
                .is_buffer_quarantined(scratch.range.addr)
            || selections.is_empty()
            || source.tier != BackingTier::SparkRdma
            || !coordinator.tier_health(source.tier).is_active()
        {
            return Err(rejected("unavailable record source or staging"));
        }
        let mut budget = scratch.capacity;
        for s in selections {
            budget = budget
                .checked_sub(s.rows.len())
                .ok_or_else(|| rejected("record row admission exceeded"))?;
            // Eviction appends units in logical order. Look up the logical
            // index, since a vaulted suffix can follow a resident prefix.
            let unit = source
                .units
                .binary_search_by_key(&s.logical_unit, |u| u.logical_unit_idx)
                .ok()
                .map(|i| &source.units[i])
                .ok_or_else(|| rejected("unknown record unit"))?;
            if s.rows.is_empty()
                || unit.tier != source.tier
                || !unit.legs.contains(&s.binding)
                || s.binding.owner_rank != scratch.component.owner_rank
                || s.binding.vault_id != scratch.component.vault_id
                || s.binding.format_tag != scratch.component.format_tag
                || s.binding.subpage_rows != scratch.component.subpage_rows
            {
                return Err(rejected("stale or mismatched record binding"));
            }
        }
        if !coordinator.try_pin_vaulted_snapshot(snapshot) {
            return Err(rejected("record source already pinned"));
        }
        scratch.busy.set(true);
        Ok(Self {
            coordinator,
            vault,
            snapshot,
            scratch,
            remaining: selections,
            consumer,
            bytes: 0,
            state: State::Next,
            handoff: None,
        })
    }

    pub(super) fn handoff_on_drop(&mut self, slot: &'a mut Option<RecordHold>) {
        debug_assert!(slot.is_none());
        self.handoff = Some(slot);
    }

    fn advance(
        state: &mut State,
        remaining: &mut &[RecordSelection<'_>],
        scratch: &RecordScratch,
        bytes: &mut usize,
        vault: &mut dyn BackingVault,
    ) -> Result<(), KvPagingError> {
        match *state {
            State::Next => {
                let s = remaining[0];
                let layout = vault.vault_layout(s.binding.vault_id)?;
                if vault.tier() != BackingTier::SparkRdma
                    || layout.page() != scratch.page
                    || s.bank >= layout.group_banks()
                {
                    return Err(rejected("record vault layout mismatch"));
                }
                let batch = carve(scratch, *bytes, s)?;
                let next = *bytes + batch.compact_bytes();
                if *bytes == 0 {
                    // Reject a malformed tail before any traffic. Recompute
                    // offsets at submit to avoid retaining a descriptor list.
                    let mut end = next;
                    for &later in &remaining[1..] {
                        if later.bank >= layout.group_banks() {
                            return Err(rejected("record bank outside vault"));
                        }
                        end += carve(scratch, end, later)?.compact_bytes();
                    }
                }
                *state = State::Pending(vault.submit_records(&batch)?);
                *bytes = next;
                *remaining = &remaining[1..];
            }
            State::Pending(ticket) => {
                if poll_record_ticket(vault, ticket)? {
                    *state = if remaining.is_empty() {
                        State::Visible
                    } else {
                        State::Next
                    };
                }
            }
            State::Visible | State::Finished => unreachable!(),
        }
        Ok(())
    }

    /// Submit a ready chunk and drive it immediately. A terminal poll that
    /// advances to the next chunk needs no timer either. Park only when a
    /// drive pass actually leaves the same ticket pending.
    pub(super) fn poll_until_parked<E: CopyEngine, M>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
    ) -> Result<Option<DeviceRange>, KvPagingError>
    where
        V: VaultHandle<E, M>,
    {
        loop {
            let driving = matches!(self.state, State::Pending(_));
            let ready = self.poll(cache)?;
            if ready.is_some() || (driving && matches!(self.state, State::Pending(_))) {
                return Ok(ready);
            }
        }
    }

    /// One bounded submit or progress pass. Only the terminal success grants
    /// permission to enqueue a subsequent scatter on the owner GPU.
    pub fn poll<E: CopyEngine, M>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
    ) -> Result<Option<DeviceRange>, KvPagingError>
    where
        V: VaultHandle<E, M>,
    {
        if matches!(self.state, State::Finished) {
            return Err(rejected("record read already finished"));
        }
        if !matches!(self.state, State::Visible) {
            if let Err(err) = self.vault.with_vault(cache, |v| {
                Self::advance(
                    &mut self.state,
                    &mut self.remaining,
                    self.scratch,
                    &mut self.bytes,
                    v,
                )
            }) {
                if matches!(self.state, State::Next)
                    || matches!(
                        err,
                        KvPagingError::Transport {
                            quiescent: true,
                            ..
                        }
                    )
                {
                    self.release();
                } else {
                    self.quarantine();
                }
                self.state = State::Finished;
                return Err(err);
            }
        }
        Ok(matches!(self.state, State::Visible).then_some(DeviceRange {
            addr: self.scratch.range.addr,
            bytes: self.bytes,
        }))
    }

    fn quarantine(&mut self) {
        self.coordinator
            .fences_mut()
            .quarantine_permanently(&[], &[self.scratch.range.addr]);
    }

    fn release(&mut self) {
        self.coordinator.unpin_vaulted_snapshot(self.snapshot);
        self.scratch.busy.set(false);
    }

    /// Called only on completion of the last consumer event. Abandoning an
    /// in-flight or visible read deliberately leaves both resources pinned.
    pub fn retire(&mut self, completed: ConsumerEventId) -> Result<(), KvPagingError> {
        if !matches!(self.state, State::Visible) || completed != self.consumer {
            return Err(rejected("record consumer fence not retired"));
        }
        self.release();
        self.state = State::Finished;
        Ok(())
    }
}

impl<V> Drop for RecordRead<'_, V> {
    fn drop(&mut self) {
        match self.state {
            State::Next => self.release(),
            State::Pending(_) | State::Visible => {
                if let Some(slot) = self.handoff.take() {
                    *slot = Some(RecordHold {
                        snapshot: self.snapshot,
                        addr: self.scratch.range.addr,
                        busy: Rc::clone(&self.scratch.busy),
                        fence: match self.state {
                            State::Pending(ticket) => RecordFence::Cancelled(ticket),
                            _ => RecordFence::Consumer(self.consumer),
                        },
                    });
                } else {
                    self.quarantine();
                }
            }
            State::Finished => {}
        }
    }
}
