//! Model-agnostic elastic VMM building blocks shared between `PrefixCache` and the
//! daemon elastic VMM coordinator (`#1290` Track 5).

pub mod launch_gate;
pub mod slab_map;
#[cfg(test)]
mod tests;

pub use launch_gate::{
    GatePhase, LaunchGate, LaunchGateError, LaunchGateRejected, LaunchGuard, LaunchKind,
};
pub use slab_map::{SlabMap, SlabMapError, SlabOwner, MIN_SLAB_BYTES};
