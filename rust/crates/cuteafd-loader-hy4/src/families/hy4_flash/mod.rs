//! Hy4-flash (`hy_v4_flash`, `HYV4FlashForConditionalGeneration`) checkpoint facts,
//! FP8-only Engram mapped-table reader and multi-layer look-ahead, packed
//! coordinator weight arenas, and shared-contract execution layouts.
pub mod admission;
pub mod config;
pub mod draft;
pub mod engram;
pub mod engram_remote;
pub mod execution;
pub mod fitq2;
pub mod records;
pub mod second_source;
pub mod weight_layout;

pub use config::{DflyCorrection, Hy4DflyConfig, Hy4FlashConfig, Hy4VisionConfig};
pub use engram::{
    advance_tail, decode_fp8_row, decode_fp8_rows_to_bf16_bytes, EngramRows, Hy4EngramHasher,
    Hy4EngramHistory, Hy4EngramLookahead, Hy4EngramShape, Hy4EngramTable,
    ENGRAM_DECODED_TOKEN_BYTES, ENGRAM_EMBED_WIDTH, ENGRAM_FP8_ROW_BYTES, ENGRAM_HEADS,
    HY4_ENGRAM_DECODE_LANES,
};

