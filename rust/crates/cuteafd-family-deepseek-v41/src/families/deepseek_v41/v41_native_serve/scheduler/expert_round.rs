//! The hold of a decode round on the expert map (`EXPERT_SWAP_BOUNDARY=on`), one for every way to run a round.
use super::*;

/// From before the draft until after the commit or the discard the map stays as it is, so that a drafted row has the bits
/// of plain decode. However the round ends, the hold ends with it.
pub(super) struct ExpertRound<'t, 'a, P: VerificationTarget<'a>> {
    transport: &'t mut P::Transport,
    held: bool,
}

impl<'t, 'a, P: VerificationTarget<'a>> ExpertRound<'t, 'a, P> {
    pub(super) fn begin(transport: &'t mut P::Transport) -> Self {
        P::begin_online_round(transport);
        Self { transport, held: true }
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
        P::tick_online_cache(self.transport).map_err(|error| error.context(lanes::UnprovenDrain))?;
        Ok(value)
    }
    fn release(&mut self) {
        if std::mem::take(&mut self.held) { P::end_online_round(self.transport); }
    }
}

impl<'a, P: VerificationTarget<'a>> Drop for ExpertRound<'_, 'a, P> {
    fn drop(&mut self) { self.release(); }
}
