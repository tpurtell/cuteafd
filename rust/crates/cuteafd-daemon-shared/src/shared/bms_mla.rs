//! Shared MLA BMS staging, sealing, and slot pool used by GLM 5.x and GLM 5.3 Flash.
pub mod bms;
pub mod bms_slots;
pub mod bms_state;

/// Rows per MLA BMS pool page (single source of truth shared with `cuteafd-family-glm5`).
pub const PAGE_ROWS: usize = cuteafd_core::KV_BMS_SEAL_ROWS;
const _: () = assert!(PAGE_ROWS == cuteafd_loader::serving_capacity::GLM_PAGE_ROWS);
