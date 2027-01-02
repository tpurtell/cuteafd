//! The hold of a decode round on the expert map (`EXPERT_SWAP_BOUNDARY=on`), one for every way to run a round.
use super::*;
use crate::shared::experts::cache::{Boundary, Next};

/// From before the draft until after the commit or the discard the map stays as it is, so that a drafted row has the bits
/// of plain decode. However the round ends, the hold ends with it.
pub(super) struct ExpertRound<'t, 'a, P: VerificationTarget<'a>> {
    transport: &'t mut P::Transport,
    held: bool,
}

impl<'t, 'a, P: VerificationTarget<'a>> ExpertRound<'t, 'a, P> {
    pub(super) fn idle(transport: &'t mut P::Transport) -> Self {
        Self { transport, held: false }
    }
    pub(super) fn begin(transport: &'t mut P::Transport) -> Self {
        let mut round = Self::idle(transport);
        round.pin();
        round
    }
    pub(super) fn pin(&mut self) {
        debug_assert!(!self.held);
        P::begin_online_round(self.transport);
        self.held = true;
    }
    /// The lane's transport for the round's pass, once the transfers that ended during the draft have moved on.
    pub(super) fn pass_transport(&mut self) -> Result<&mut P::Transport> {
        P::pump_online_transfers(self.transport).map_err(|error| error.context(lanes::UnprovenDrain))?;
        Ok(self.transport)
    }
    /// Lets the map go. After a round that went well the swaps that are ready change it, and new ones are chosen.
    pub(super) fn finish<T>(mut self, round: Result<T>) -> Result<T> {
        self.release();
        let value = round?;
        self.tick()?;
        Ok(value)
    }
    fn tick(&mut self) -> Result<()> {
        P::tick_online_cache(self.transport).map_err(|error| error.context(lanes::UnprovenDrain))
    }
    pub(super) fn release(&mut self) {
        if std::mem::take(&mut self.held) { P::end_online_round(self.transport); }
    }
}

/// `at` on the expert map while no request is served. An error leaves no provable map: it ends the server, as one behind a round does.
pub(super) fn at_idle<'a, P: VerificationTarget<'a>>(transport: &mut P::Transport, at: Boundary) -> Result<Next> {
    P::experts(transport).at_expert_boundary(at).map_err(|error| error.context(lanes::UnprovenDrain))
}

impl<'a, P: VerificationTarget<'a>> ExpertRound<'_, 'a, P> {
    /// The golden separates release from publication. A failed comparison
    /// releases its pin but never advances the swap policy.
    pub(super) fn swaps(&mut self, commit: bool) -> Result<crate::shared::experts::cache::OnlineCacheTelemetry> {
        if commit {
            ensure!(!self.held, "cannot swap experts during a held round");
            self.tick()?;
        }
        let counters = P::experts(self.transport).partial_telemetry().context("--map-lossless: no online expert cache was admitted")?;
        ensure!(counters.active_map_pins == usize::from(self.held), "unexpected V4.1 expert map pin count");
        ensure!(!counters.transport_down, "V4.1 expert swap transport is down");
        Ok(counters)
    }
    /// For the golden's runs in which another part of the cached experts is computed on the card.
    pub(super) fn online(&mut self) -> Result<&mut crate::shared::experts::cache::OnlineStepDriver<'a>> { P::experts(self.transport).online_experts() }
    pub(super) fn map_verify(&mut self, requests: usize) -> Result<()> { P::experts(self.transport).map_verify(requests) }
}

impl<'a, P: VerificationTarget<'a>> Drop for ExpertRound<'_, 'a, P> {
    fn drop(&mut self) { self.release(); }
}
