//! Layer-2 family crate `cuteafd-loader-nemochonk` (NemoChonk M3-Core, #962 / #967).
pub mod families;
pub mod placement;
pub mod plan;

/// All `Family` implementations owned by this crate.
pub const FAMILIES: &[&'static dyn cuteafd_loader_plan::plan::Family] =
    &[&crate::plan::families::nemochonk::NEMOCHONK];
