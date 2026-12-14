//! V4.1's vocabulary width for the shared `ScoreRows`/`RetainedScores`.
pub use crate::shared::token_io::scores::{RetainedScores, ScoreRows};

pub const VOCAB: usize = 129_280;
pub const ROW_BYTES: usize = VOCAB * 4;
