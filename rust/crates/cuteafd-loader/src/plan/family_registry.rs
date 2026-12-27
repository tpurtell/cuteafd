//! Multi-family registry (Layer 3 `cuteafd-loader`).
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_plan::plan::family::Family;

static REGISTRY: [&dyn Family; 27] = [
    &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41,
    &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V4,
    &cuteafd_loader_glm5::plan::families::glm::GLM5,
    &cuteafd_loader_glm5_flash::plan::families::glm5_flash::GLM5_FLASH,
    &cuteafd_loader_glm54::plan::GLM54,
    &cuteafd_loader_mimo_v2::plan::families::mimo::MIMO_V2,
    &cuteafd_loader_qwen4::plan::families::qwen::QWEN4,
    &cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE,
    &cuteafd_loader_qwen3_5::plan::families::qwen35::QWEN35,
    &cuteafd_loader_lfm3::plan::families::lfm3::LFM3,
    &cuteafd_loader_step5::plan::families::step5::STEP5,
    &cuteafd_loader_kimi_k3::plan::families::kimi::KIMI_K3,
    &cuteafd_loader_muse_glimmer::plan::MUSE_GLIMMER,
    &cuteafd_loader_muse_spark::plan::families::muse_spark::MUSE_SPARK,
    &cuteafd_loader_ergo::plan::families::ergo::ERGO,
    &cuteafd_loader_glm5::plan::families::mistral_large4::MISTRAL_LARGE4,
    &cuteafd_loader_minimax_m3::plan::families::minimax::MINIMAX_M3,
    &cuteafd_loader_inkling2::plan::families::inkling2::INKLING2,
    &cuteafd_loader_inkling2::plan::families::inkling2_mini::INKLING2_MINI,
    &cuteafd_loader_hy4::plan::families::hy4_flash::HY4_FLASH,
    &cuteafd_loader_hy4::plan::families::hy4::HY4,
    &cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::ERNIE55_FLASH,
    &cuteafd_loader_ling3::plan::families::ling3::LING3,
    &cuteafd_loader_ling33::plan::LING33,
    &cuteafd_loader_nemochonk::plan::families::nemochonk::NEMOCHONK,
    &cuteafd_loader_plan::plan::families::dflash::DFLASH2,
    &cuteafd_loader_plan::plan::families::dspark::DSPARK,
];

pub fn registry() -> &'static [&'static dyn Family] {
    &REGISTRY
}

pub fn detect(checkpoint: &Checkpoint) -> Option<&'static dyn Family> {
    registry().iter().copied().find(|family| family.detect(checkpoint))
}

pub fn by_id(id: &str) -> Option<&'static dyn Family> {
    registry().iter().copied().find(|family| family.id() == id)
}
