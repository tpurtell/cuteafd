//! What a step, a drafting round, a prefill and an idle server do with the online expert map at their boundaries, once for all
//! families.
//!
//! The shared scheduler decides when. A family only lends its [`OnlineStepDriver`], inside the guard that stops its engine
//! after an error: [`Backend::at_expert_boundary`](crate::shared::qwen::scheduler::Backend::at_expert_boundary).
//!
//! At every boundary whose map no round holds, the driver first takes over what was asked of its
//! [controller](super::control::ControllerHandle), and keeps to it. From its first boundary on the admin routes can steer the map.
use super::OnlineStepDriver;
use anyhow::Result;
use std::{sync::Arc, time::Duration};
use tokio::sync::Notify;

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
    /// No request is served: as [`Self::Land`], but the use of the last steps is counted once, and the [`Next`] says when to come
    /// back. The clock by which use fades stands still from here to the next boundary of a request.
    Idle,
    /// Behind [`Self::Idle`], if there is still no request: the moves that the use so far asks for are ordered, or those towards a goal
    /// of the controller, until there are none left. Its [`Next`] holds for landings and orders together, and replaces the one of
    /// [`Self::Idle`].
    Order,
}

/// What a scheduler that serves no request waits for besides the next one. Empty after every boundary but [`Boundary::Idle`] and [`Boundary::Order`],
/// and for a launch whose map does not change: then it waits for a request alone.
#[derive(Debug, Clone, Default)]
pub struct Next {
    /// Rings when a transfer has ended or something was asked of the map's controller, and keeps one ring for a wait that begins
    /// later.
    pub wake: Option<Arc<Notify>>,
    /// Come back after this time at the latest: something is under way whose end does not ring. `None` once nothing is.
    pub again: Option<Duration>,
}

impl Next {
    /// Only a request ends the wait.
    pub fn is_empty(&self) -> bool { self.wake.is_none() && self.again.is_none() }
}

impl Boundary {
    /// `None` is a launch whose map does not change while it runs. Nothing here waits for a card or a transfer. While the map
    /// is held, commits wait for the first boundary after its release.
    pub fn run(self, map: Option<&mut OnlineStepDriver<'_>>) -> Result<Next> {
        let Some(map) = map else { return Ok(Next::default()) };
        super::steering::SERVED.get_or_init(|| map.steering());
        match self {
            Self::Hold => { map.begin_spec_round(); }
            Self::Pump => { map.pump_transfers()?; }
            Self::Land => { map.land_transfers()?; }
            Self::Tick => { map.tick()?; }
            Self::Idle => return map.idle(),
            Self::Order => return map.order(),
        }
        Ok(Next::default())
    }
}

/// Lets go of the map that [`Boundary::Hold`] holds, if it is held. It cannot fail, as a round that breaks off ends here too.
pub fn release(map: Option<&mut OnlineStepDriver<'_>>) {
    // The only error is a pin that is not held, and the driver hands out its own.
    if let Some(map) = map { let _ = map.end_spec_round(); }
}
