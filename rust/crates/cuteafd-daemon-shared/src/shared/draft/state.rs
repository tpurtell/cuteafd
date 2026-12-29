//! What a drafter with a context ring knows of a request, for a backend under the shared scheduler.
use crate::shared::qwen::scheduler;

#[derive(Default)]
pub struct DraftState {
    /// The token the next draft starts from.
    pub anchor: Option<u32>,
    /// The context has every row up to the request's end.
    pub ready: bool,
    /// Its context starts here: at a restored row, or before it if the snapshot kept what the drafter had read.
    pub valid_from: usize,
    /// The scores of the last proposal.
    pub confidence: Vec<f32>,
}

impl DraftState {
    /// The context has the rows `start..` now.
    pub fn extend(&mut self, start: usize, anchor: Option<u32>) {
        if start == 0 || !self.ready { self.valid_from = self.valid_from.min(start); }
        (self.ready, self.anchor) = (true, anchor);
    }
}

impl scheduler::DraftState for DraftState {
    fn pending_rows(&self) -> usize { usize::from(self.ready && self.anchor.is_some()) }
    fn close(&mut self, token: u32) { self.anchor = Some(token); }
    fn restored(&mut self, frontier: usize) { (self.ready, self.valid_from) = (false, frontier); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_restored_request_drafts_from_what_the_drafter_has_seen() {
        let mut draft = DraftState::default();
        scheduler::DraftState::restored(&mut draft, 500);
        assert_eq!(scheduler::DraftState::pending_rows(&draft), 0);
        draft.extend(500, None);
        draft.extend(700, Some(9));
        assert_eq!((draft.valid_from, scheduler::DraftState::pending_rows(&draft)), (500, 1));
    }
}
