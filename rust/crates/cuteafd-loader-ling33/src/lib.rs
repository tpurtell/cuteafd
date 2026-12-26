//! Ling-3.3-flash checkpoint: configuration, tensor catalog and memory plan.
pub mod families {
    pub mod ling33;
}
pub mod plan;
pub const FAMILIES: &[&dyn cuteafd_loader_plan::plan::Family] = &[&plan::LING33];
