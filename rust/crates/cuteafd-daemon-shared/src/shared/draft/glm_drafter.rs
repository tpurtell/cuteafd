//! The single DFlash drafter copy of GLM 5.3, GLM-5.4 and Mistral Large 4 on its admitted GPU home.
//! GPU0 keeps the embedding and target head; a GPU1 home runs the same common
//! executor through the shared device-driven bridge (`shared::draft::remote_dflash`).
//! Every GPU-touching call runs on the drafter's own device; metadata reads
//! deref to the common executor.
use crate::shared::draft::remote_dflash::RemoteDflash;
use crate::shared::memory::device::{Device, Stream};
use crate::shared::speculation::dflash::{ContextRow, DflashDrafter, Draft, DraftGraphs, DraftInput, DraftSeq, Rotary, TargetHead};
use crate::shared::token_io::TokenEmbedding;
use anyhow::{ensure, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use std::ffi::c_void;

pub const IDENTITY: &str = "glm-remote-dflash:taps,input,hidden,logits";

pub enum GlmDrafter<'a> {
    Local(DflashDrafter<'a>),
    Remote(RemoteDflash<'a>),
}

impl<'a> std::ops::Deref for GlmDrafter<'a> {
    type Target = DflashDrafter<'a>;
    fn deref(&self) -> &DflashDrafter<'a> {
        match self { Self::Local(d) => d, Self::Remote(d) => &d.draft }
    }
}

impl<'a> GlmDrafter<'a> {
    fn on<T>(&self, work: impl FnOnce(&DflashDrafter<'a>) -> Result<T>) -> Result<T> {
        match self {
            Self::Local(d) => work(d),
            Self::Remote(d) => d.draft.device.run(|| work(&d.draft)),
        }
    }

    pub fn device(&self) -> Option<Device<'a>> {
        match self { Self::Local(_) => None, Self::Remote(d) => Some(d.draft.device) }
    }

    pub fn is_remote(&self) -> bool { matches!(self, Self::Remote(_)) }

    pub fn is_tp2(&self) -> bool {
        match self { Self::Local(d) => d.is_head_split(), Self::Remote(_) => false }
    }

    /// A GPU1 drafter's own stream (the bridge's draft side).
    pub fn stream(&self) -> Option<*mut c_void> {
        match self { Self::Local(_) => None, Self::Remote(d) => Some(d.draft_stream()) }
    }

    pub fn prepare_workspace(&self) -> Result<()> { self.on(|d| d.prepare_workspace()) }

    /// Bind a GPU1 drafter to the target: its context waits must follow the
    /// cooperative GPU1 target producer, and every target-side head width is
    /// primed before any peer wait exists. Local drafters primed at load.
    pub fn bind_target(&self, producer: crate::shared::peer_split::RankDevice,
        embedding: &TokenEmbedding<'_>, head: TargetHead<'_>) -> Result<()> {
        match self {
            Self::Local(_) => Ok(()),
            Self::Remote(d) => {
                d.validate_target_peer(producer)?;
                d.prime(embedding, head)
            }
        }
    }

    /// Taps write only GPU0 staging; the bridge publishes them at `update`.
    pub fn tap(&self, layer: usize, hidden: *const c_void, first: usize, n: usize) -> Result<()> {
        self.tap_at(layer, hidden, first, n, 0)
    }

    pub fn tap_at(&self, layer: usize, hidden: *const c_void, first: usize, n: usize, to: usize) -> Result<()> {
        match self {
            Self::Local(d) => d.tap_at(layer, hidden, first, n, to),
            Self::Remote(d) => d.tap_at(layer, hidden, first, n, to),
        }
    }

    pub fn update(&self, rows: &[ContextRow]) -> Result<()> {
        match self { Self::Local(d) => d.update(rows), Self::Remote(d) => d.update(rows) }
    }

    /// [`Self::update`] for rows whose rotary positions are not their places in the sequence.
    pub fn update_rotary(&self, rows: &[ContextRow], rotary: &[Rotary]) -> Result<()> {
        match self { Self::Local(d) => d.update_rotary(rows, rotary), Self::Remote(d) => d.update_rotary(rows, rotary) }
    }

    /// [`Self::draft_device`] for sequences whose block rows stand `shifts` ahead of their places in the sequence for
    /// the rotary embedding.
    pub fn draft_device_rotary(&self, sequences: &[DraftSeq], shifts: &[i64], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        match self {
            Self::Local(d) => d.draft_device_rotary(sequences, shifts, embedding, head),
            Self::Remote(d) => d.draft_device_rotary(sequences, shifts, embedding, head),
        }
    }

    pub fn put_taps(&self, rows: &[u8]) -> Result<()> {
        match self { Self::Local(d) => d.put_taps(rows), Self::Remote(d) => d.put_taps(rows) }
    }

    pub fn draft_device(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>, head: TargetHead<'_>)
        -> Result<Vec<Draft>> {
        match self {
            Self::Local(d) => d.draft_device(sequences, embedding, head),
            Self::Remote(d) => d.draft_device(sequences, embedding, head),
        }
    }

    /// Borrow exactly the stream this rank records and replays on.
    pub fn graph_stream<'s>(&'s self, lead: &'s Stream<'a>) -> &'s Stream<'a> {
        match self { Self::Local(_) => lead, Self::Remote(d) => d.graph_stream() }
    }

    pub fn draft_graphed(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>, head: TargetHead<'_>,
        graphs: &DraftGraphs<'a>, lead: &Stream<'a>) -> Result<Vec<Draft>> {
        match self {
            Self::Local(d) => d.draft_graphed(sequences, DraftInput::Table(embedding), head, graphs, lead),
            Self::Remote(d) => d.draft_device_from(sequences, None, embedding, head, true, Some(graphs)),
        }
    }

    pub fn draft_device_diagnostic(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        match self {
            Self::Local(d) => d.draft_device_diagnostic(sequences, embedding, head),
            Self::Remote(d) => d.draft_device_diagnostic(sequences, embedding, head),
        }
    }

    pub fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> { self.on(|d| d.last_hidden(sequences)) }

    /// A slot rebinding first retires the bridge's last context acknowledgement.
    pub fn reset_context(&self, slot: usize, origin: usize) -> Result<()> {
        self.finish_request()?;
        self.on(|d| d.reset_context(slot, origin))
    }

    pub fn discard_context(&self, slot: usize) -> Result<()> {
        self.finish_request()?;
        self.on(|d| d.discard_context(slot))
    }

    pub fn restore_mla_windows(&self, slot: usize, frontier: usize) -> Result<()> {
        self.finish_request()?;
        self.on(|d| d.restore_mla_windows(slot, frontier))
    }

    /// Window marks live on the drafter's device (they follow its home).
    pub fn copy_mla_windows(&self, slot: usize, marks: &[CuteafdDeviceBuffer], capture: bool) -> Result<()> {
        ensure!(marks.iter().all(|mark| self.device().is_none_or(|device| mark.device_id == device.id)),
            "GLM draft window marks are not on the drafter's device");
        self.on(|d| d.copy_mla_windows(slot, marks, capture))
    }

    pub fn require_live(&self) -> Result<()> {
        match self { Self::Local(d) => d.require_live(), Self::Remote(d) => d.require_live() }
    }

    pub fn publish_abort(&self) -> Result<()> {
        match self { Self::Local(d) => d.publish_abort_head_split(), Self::Remote(d) => d.publish_abort() }
    }

    pub fn finish_request(&self) -> Result<()> {
        match self { Self::Local(_) => Ok(()), Self::Remote(d) => d.finish_request() }
    }

    pub fn finish_terminal(&self, drained: bool) {
        if let Self::Remote(d) = self { d.finish_terminal(drained); }
    }

    pub fn synchronize(&self) -> Result<()> {
        match self { Self::Local(_) => Ok(()), Self::Remote(d) => d.synchronize() }
    }

    pub fn allocation_receipts(&self, devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>,
        prefix: &str) -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Phase, Receipt};
        let mut receipts = (**self).allocation_receipts(devices, prefix)?;
        // The shared contract covers push: its draft survives later Load work.
        let is_draft_arena = |id: &str| ["glm/draft/", "glm54/draft/", "ling33/draft/", "lfm3/draft/"].iter().any(|arena| id.starts_with(arena));
        for receipt in &mut receipts {
            let allocation = &mut receipt.allocation;
            if is_draft_arena(&allocation.id) || allocation.view.as_ref()
                .is_some_and(|view| is_draft_arena(&view.backing)) {
                allocation.lifetime = Lifetime::RESIDENT;
            }
        }
        if let Self::Remote(d) = self {
            let lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
            for (name, group, buffer) in d.bridge_target_owners() {
                ensure!(!buffer.ptr.is_null() && buffer.bytes > 0, "empty remote draft bridge buffer {name}");
                receipts.push(Receipt {
                    allocation: Allocation::buffer(format!("{prefix}.bridge.{name}"),
                        devices.location(buffer.device_id)?, buffer.bytes as u64,
                        lifetime, Category::Drafter, group),
                    address: buffer.ptr as u64,
                });
            }
            let mut exchange = crate::shared::memory::receipts::Inventory::new(devices,
                &format!("{prefix}.bridge.exchange"), lifetime, Category::Transport, "DFlash bridge exchange");
            for (rank, name, buffer) in d.bridge_exchange_buffers() {
                ensure!(devices.logical_rank(buffer.device_id)? as usize == rank,
                    "remote draft bridge exchange {name} is on the wrong logical GPU");
                let leaf = name.strip_prefix("peer.").unwrap_or(&name);
                exchange.device(&format!("{rank}.{leaf}"), buffer)?;
            }
            receipts.extend(exchange.receipts);
        }
        Ok(receipts)
    }
}

/// An engine's terminal path owns the waits of a GPU1 drafter's bridge like its own.
impl crate::shared::peer_split::TerminalOwner for GlmDrafter<'_> {
    fn publish_abort(&self) -> Result<()> { GlmDrafter::publish_abort(self) }
    fn drain_terminal(&self) -> Result<()> { self.synchronize() }
    fn finish_terminal(&self, drained: bool) { GlmDrafter::finish_terminal(self, drained) }
}

impl crate::shared::speculation::dflash::ReplayDrafter for GlmDrafter<'_> {
    fn block(&self) -> usize { self.cfg.block }
    fn sequences(&self) -> usize { self.max_batch_sequences() }
    fn resident_modes(&self) -> Vec<crate::shared::speculation::dflash::ReplayMode> { (**self).resident_modes() }
    fn context(&self, taps: &[u8], first: usize) -> Result<()> {
        match self { Self::Local(d) => d.context(taps, first), Self::Remote(d) => d.context(taps, first) }
    }
    fn draft_tokens(&self, sequences: &[(usize, u32, usize)], rows: &[u8], head: *const c_void) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::Local(d) => d.draft_tokens(sequences, rows, head),
            Self::Remote(d) => d.draft_tokens(sequences, rows, head),
        }
    }
    fn tap_rows(&self) -> usize { crate::shared::speculation::dflash::TAP_ROWS }
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> { GlmDrafter::last_hidden(self, sequences) }
}
