//! Shared MLA BMS staging, sealing, and slot pool used by GLM 5.x, GLM 5.3 Flash and Ling-3.3.
pub mod bms;
pub mod bms_slots;
pub mod bms_state;
pub mod open_pages;

/// Rows per MLA BMS pool page (single source of truth shared with `cuteafd-family-glm5`).
pub const PAGE_ROWS: usize = cuteafd_core::KV_BMS_SEAL_ROWS;
const _: () = assert!(PAGE_ROWS == cuteafd_loader_placement::serving_capacity::GLM_PAGE_ROWS);
