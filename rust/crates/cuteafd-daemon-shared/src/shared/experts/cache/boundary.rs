//! What a step, a drafting round and a prefill do with the online expert map at their boundaries, once for all families.
//!
//! The shared scheduler decides when. A family only lends its [`OnlineStepDriver`], inside the guard that stops its engine
//! after an error: [`Backend::at_expert_boundary`](crate::shared::qwen::scheduler::Backend::at_expert_boundary).
use super::OnlineStepDriver;
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// A drafting round begins: the map stays as it is until [`release`].
    Hold,
    /// Between the steps of a round: transfers go on, and new ones are ordered. The map stays.
    Pump,
    /// A prefill has ended: finished moves are committed, and nothing else. No use is counted, no share decides and no move is
    /// ordered, as a prefill is no running time of decode.
    Land,
    /// A decode step has ended: what was used is counted, finished moves are committed, and new ones are chosen.
    Tick,
}

impl Boundary {
    /// `None` is a launch whose map does not change while it runs. Nothing here waits for a card or a transfer. While the map
    /// is held, commits wait for the first boundary after its release.
    pub fn run(self, map: Option<&mut OnlineStepDriver<'_>>) -> Result<()> {
        let Some(map) = map else { return Ok(()) };
        match self {
            Self::Hold => { map.begin_spec_round(); }
            Self::Pump => { map.pump_transfers()?; }
            Self::Land => { map.land_transfers()?; }
            Self::Tick => { map.tick()?; }
        }
        Ok(())
    }
}

/// Lets go of the map that [`Boundary::Hold`] holds, if it is held. It cannot fail, as a round that breaks off ends here too.
pub fn release(map: Option<&mut OnlineStepDriver<'_>>) {
    // The only error is a pin that is not held, and the driver hands out its own.
    if let Some(map) = map { let _ = map.end_spec_round(); }
}
