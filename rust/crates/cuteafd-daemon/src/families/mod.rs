//! One directory per model family (long ids; short tags stay in C symbols,
//! AOT program prefixes and package directories).

pub(crate) mod deepseek_v4;
pub(crate) mod deepseek_v41;
pub(crate) mod glm5;
pub(crate) mod glm5_flash;
pub(crate) mod kimi_k3;
pub(crate) mod lfm3;
pub(crate) mod ling3;
pub(crate) mod mimo_v2;
pub(crate) mod qwen4;
pub(crate) mod qwen3_5;
pub(crate) mod step5;
pub(crate) mod muse_spark;
pub(crate) mod minimax_m3;
pub(crate) mod inkling2;
pub(crate) mod inkling2_mini;
pub(crate) mod hy4;
pub(crate) mod hy4_common;
pub(crate) mod hy4_flash;
pub(crate) mod ernie55_flash;
pub(crate) mod ergo;

#[cfg(test)]
mod open_page_tests;
