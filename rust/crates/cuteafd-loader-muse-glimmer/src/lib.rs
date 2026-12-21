//! Muse-Glimmer text and bundled vision checkpoint, cache and placement contracts.
pub mod families {
    pub mod muse_glimmer;
}
pub mod plan;
pub const FAMILIES: &[&dyn cuteafd_loader_plan::plan::Family] = &[&plan::MUSE_GLIMMER];
