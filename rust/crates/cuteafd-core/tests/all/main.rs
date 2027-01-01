//! Integration tests for `cuteafd-core`, merged into one test binary.
//!
//! Each `mod` below was a top-level `tests/<stem>.rs` binary; keeping the old
//! file stem as the module name keeps ids readable (`<stem>::<test>`) while
//! linking once instead of once per file.

#[cfg(target_os = "linux")]
mod aot_lock;
#[cfg(target_os = "linux")]
mod aot_pin;
#[cfg(target_os = "linux")]
mod aot_publish;
#[cfg(target_os = "linux")]
mod aot_gc;
mod draft_history_bench;
mod draft_history_replay;
mod target_sampling_bench;
mod upstream_spec_acceptance;

mod aot_sources;
