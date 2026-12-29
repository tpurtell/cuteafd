//! Re-exports every extracted model-family crate under the existing
//! `crate::families::<id>` namespace, and mounts the small set of cross-command
//! (`plan` / `commands::family`) tests at their exact original module paths.

pub(crate) use cuteafd_family_deepseek_v4::families::deepseek_v4;
pub(crate) use cuteafd_family_deepseek_v41::families::deepseek_v41;
pub(crate) use cuteafd_family_ernie55_flash::families::ernie55_flash;
pub(crate) use cuteafd_family_glm5::families::glm5;
pub(crate) use cuteafd_family_hy4::families::{hy4, hy4_common, hy4_flash};
pub(crate) use cuteafd_family_inkling2::families::{inkling2, inkling2_mini};
pub(crate) use cuteafd_family_lfm3::families::lfm3;
pub(crate) use cuteafd_family_mimo_v2::families::mimo_v2;
pub(crate) use cuteafd_family_minimax_m3::families::minimax_m3;
pub(crate) use cuteafd_family_muse_glimmer::families::muse_glimmer;
pub(crate) use cuteafd_family_muse_spark::families::muse_spark;
pub(crate) use cuteafd_family_nemochonk::families::nemochonk;
pub(crate) use cuteafd_family_qwen4::families::qwen4;

#[cfg(not(test))]
pub(crate) use cuteafd_family_ergo::families::ergo;
#[cfg(test)]
pub(crate) mod ergo {
    pub(crate) use cuteafd_family_ergo::families::ergo::*;
    pub(crate) mod golden {
        pub(crate) use cuteafd_family_ergo::families::ergo::golden::*;
        mod tests;
    }
}

pub(crate) use cuteafd_family_glm54::families::glm54;
pub(crate) use cuteafd_family_ling33::families::ling33;

#[cfg(not(test))]
pub(crate) use cuteafd_family_glm5_flash::families::glm5_flash;
#[cfg(test)]
pub(crate) mod glm5_flash {
    pub(crate) use cuteafd_family_glm5_flash::families::glm5_flash::*;
    mod draft_cli_tests;
}

#[cfg(not(test))]
pub(crate) use cuteafd_family_kimi_k3::families::kimi_k3;
#[cfg(test)]
pub(crate) mod kimi_k3 {
    pub(crate) use cuteafd_family_kimi_k3::families::kimi_k3::*;
    pub(crate) mod admission {
        pub(crate) use cuteafd_family_kimi_k3::families::kimi_k3::admission::*;
        mod tests;
    }
}

#[cfg(not(test))]
pub(crate) use cuteafd_family_ling3::families::ling3;
#[cfg(test)]
pub(crate) mod ling3 {
    pub(crate) use cuteafd_family_ling3::families::ling3::*;
    pub(crate) mod golden {
        pub(crate) use cuteafd_family_ling3::families::ling3::golden::*;
        mod tests;
    }
}

#[cfg(not(test))]
pub(crate) use cuteafd_family_qwen3_5::families::qwen3_5;
#[cfg(test)]
pub(crate) mod qwen3_5 {
    pub(crate) use cuteafd_family_qwen3_5::families::qwen3_5::*;
    pub(crate) mod serve {
        pub(crate) use cuteafd_family_qwen3_5::families::qwen3_5::serve::*;
        mod tests;
    }
}

#[cfg(not(test))]
pub(crate) use cuteafd_family_step5::families::step5;
#[cfg(test)]
pub(crate) mod step5 {
    pub(crate) use cuteafd_family_step5::families::step5::*;
    pub(crate) mod serve {
        pub(crate) use cuteafd_family_step5::families::step5::serve::*;
        mod tests;
    }
}

#[cfg(test)]
mod kv_tier_tests;
#[cfg(test)]
mod open_page_tests;
