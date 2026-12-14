//! Inkling 2 Mini (`inkling2_mini`) TP1 serving & golden family runtime (#2701).
//!
//! 24 physical layers unrolled into 48 visits (prelude 0..6, core 6..18 x 3 passes,
//! coda 18..24) with 48 distinct KV + short-conv cache slots, native W4A4 NVFP4
//! (0..20) + W8A8 MXFP8 (20..24) routed experts, bundled 3-layer recurrent dSpark
//! drafter, and bundled 23-layer PE-Lang vision tower on 1x RTX PRO 6000 (0 Sparks).
//!
//! Authoritative precision contract: reference commit `f1940f40eb`.
pub mod admission;
pub mod backend;
pub mod cache;
pub mod draft;
pub mod draft_taps;
pub mod engine;
pub mod experts;
pub mod golden;
pub mod graph_sites;
pub mod graphs;
pub mod head;
pub mod layers;
pub mod live;
pub mod owners;
pub mod prefill;
pub mod serve;
pub mod startup;
pub mod verify;
pub mod verify_target;
pub mod weights;
