//! The trellis vocabulary head on 2 RTX: each card projects the final hidden rows to its half of the tokens and
//! picks its best one, and the head card joins both. The target's verify, the prompt's last row and every
//! drafter step run this one pass (`shared::distributed_head::HalfHeads`).
use super::{
    graphs::{split_head_key, JoinedGraphs},
    layers::project_head,
    programs::PhasePrograms,
    weights::RankWeights,
    workspace::Workspace,
};
use crate::shared::{
    distributed_head::{HalfHeads, HeadOutput},
    memory::device::Device,
    peer_split::PeerExchange,
    token_io::DeviceLogits,
};
use anyhow::Result;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use std::ffi::c_void;

/// Whose hidden rows a pass projects; each has its own fixed address, so its own graphs on the head card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadInput {
    Target,
    Draft,
}

/// What one card brings to the pass.
pub struct Side<'r, 'a> {
    pub device: Device<'a>,
    pub stream: *mut c_void,
    pub phase: &'r PhasePrograms<'a>,
    pub weights: &'r RankWeights<'a>,
    pub ws: &'r Workspace<'a>,
}

pub struct SplitHead<'r, 'a> {
    pub heads: &'r HalfHeads<'a>,
    pub peer: &'r PeerExchange<'a>,
    /// The decode lane's exchange slots for the hidden rows and the winners.
    pub slots: [usize; 2],
    pub sides: [Side<'r, 'a>; 2],
    /// Room for whole logits rows on the head card.
    pub logits: Buffer,
    pub graphs: Option<&'r JoinedGraphs<'a>>,
}

impl SplitHead<'_, '_> {
    /// Projects `rows` rows of `hidden` on the head card and selects greedily. The joined tokens and statuses go
    /// to `selection`, or to the target's own place without one.
    ///
    /// # Safety
    /// `hidden` and `selection` are live on the head card and ordered on its lane stream; the step that owns the
    /// decode lane's slots is over.
    pub unsafe fn run(
        &self,
        source: HeadInput,
        rows: usize,
        hidden: Buffer,
        selection: Option<[Buffer; 2]>,
    ) -> Result<DeviceLogits> {
        let [ids, statuses] = selection.map_or_else(|| self.heads.joined(rows), Ok)?;
        let half = |card: usize, input: Buffer| {
            let side = &self.sides[card];
            // SAFETY: the side's weights, programs and half workspace live on its card; `input` is `hidden` or
            // its received copy, ordered on this stream.
            unsafe {
                project_head(
                    side.phase,
                    side.weights,
                    side.ws,
                    rows,
                    side.weights.head()?,
                    input,
                    self.heads.logits(card, rows)?,
                    side.stream,
                )?;
                self.heads.pick(card, rows, side.stream)
            }
        };
        let out = HeadOutput { logits: self.logits, ids, statuses };
        let warming = self.graphs.is_some_and(JoinedGraphs::warming);
        // SAFETY: the caller's contract; the exchange runs on the two lane streams.
        unsafe {
            self.heads.run(self.peer, self.slots, self.sides[1].stream, rows, hidden, out, warming, |card, input| {
                match self.graphs {
                    None => self.sides[card].device.run(|| half(card, input)),
                    // SAFETY: one card's launches over addresses fixed by the key: the source's plane on the
                    // head card, the exchange slot on the other.
                    Some(graphs) => graphs.run(
                        card,
                        split_head_key(card, source, rows),
                        self.sides[card].stream,
                        &mut (),
                        |_| (),
                        |_| half(card, input),
                        |_, ()| (),
                    ),
                }
            })
        }
    }
}
