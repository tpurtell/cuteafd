//! GLM-5.4 checkpoint, layer plan and tensor catalog.
pub mod families {
    pub mod glm54;
}
pub mod plan;
pub const FAMILIES: &[&dyn cuteafd_loader_plan::plan::Family] = &[&plan::GLM54];
