mod allocator;
mod backing_store;
mod bms;
mod bms_header;
mod config;
mod format;
mod identity;
mod int_format;
mod program_record;
mod rht128;

pub use allocator::{
    KvCacheAllocator, KvCacheSnapshot, KvReservation, KvReservationState, KvWriteRecord,
    KvWriteState,
};
pub use backing_store::{KvBackedBlock, KvCacheBackingStore};
pub use config::{KvCacheConfig, KvCacheDType, KvLayout, MlaKvCacheRepresentation};
pub use format::{
    canonical_kv_value, parse_single_kv, resolve_active_mla_draft_kv, ResolvedMlaDrafter,
    DsparkRingKvLayout, GqaKvFormat, GqaPagePlaneKvLayout, GqaPlaneKvLayout, GqaPlaneServingLayout, WindowedPlaneKvLayout,
    GqaRowKvLayout, GqaRowServingLayout, KvFormatError, KvFormatSet, KvPrecision, MimoKvLayout, MimoServingKvLayout, MlaKvFormat, MlaKvLayout, PhysicalKvLayout,
    MLA_FP8_SCALE_GROUP, MLA_LATENT_DIMS, MLA_ROPE_DIMS, DSPARK_RING_DIMS, DSPARK_RING_SCALE_GROUP, K2_MLA_KV_SERVING, GLM_FLASH_K2_MLA_KV_SERVING, require_p3c_kv_serving,
    KIMI_K2_MLA_KV_SERVING, HY4_K2_MLA_KV_SERVING, HY4_FLASH_K2_MLA_KV_SERVING, require_p3d_row_serving, require_p3d_kv_serving,
};
pub use program_record::{check_installed_programs, InstalledProgramErrors, MlaProgramRecordError};
pub use identity::{geometry_fingerprint, DraftRecords, DraftSpecies, KvRecords, KvSplit, PrefixIdentity};
pub use bms::{
    mla_program_geometry as bms_mla_program_geometry,
    mla_rope_fmt as bms_mla_rope_fmt, mla_staging_slot as bms_mla_staging_slot,
    require_split_resume_sync as require_bms_split_resume_sync, BmsSplitResumeNotSynced, MlaBmsAbiError, MlaBmsNames,
    MlaBmsProgram, MlaSealOwner, committed_seals, max_verify_drafts, prefill_seal_rows, prefill_seals, prefill_stages,
    prefill_unit_end, require_exported as require_bms_exported, seal_abi as bms_seal_abi, seal_entry_matches as bms_seal_entry_matches, seal_from_name as bms_seal_from_name, seal_name as bms_seal_name, seal_names as bms_seal_names, seal_scalar_kinds as bms_seal_scalar_kinds, seal_page,
    write_frontier as bms_write_frontier, BmsError, BmsEngineNotWired, BmsKernelsNotExported, BmsLaunchRows, BmsMarkSegment, BmsPreparedSealBanks, BmsSealList,
    BmsStaging, PrefillSeals, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_MLA_CHANNELS, KV_BMS_SEAL_ENTRY_BYTES,
    KV_BMS_SEAL_FROM_MODE, KV_BMS_SEAL_FROM_POINTERS, KV_BMS_SEAL_FROM_SCALARS, KV_BMS_SEAL_FROM_STEM, KV_BMS_SEAL_LIST_OWNER, KV_BMS_SEAL_UPLOAD_OWNER, KV_BMS_PREPARED_SEAL_ENTRY_BYTES, KV_BMS_SEAL_MODE, KV_BMS_SEAL_POINTERS, KV_BMS_SEAL_SCALARS, KV_BMS_SEAL_STEM, KV_BMS_STAGING_OWNER, KV_BMS_STAGING_SLOTS_OWNER, KV_BMS_WRITER_POINTERS,
    KV_BMS_MLA_OPEN_WRITE_POINTERS, KV_BMS_MLA_OPEN_WRITE_SCALARS, KV_BMS_MLA_OPEN_WRITE_STEM, KV_BMS_MLA_SEAL_FROM_POINTERS,
    KV_BMS_MLA_SEAL_FROM_STEM, KV_BMS_MLA_SEAL_POINTERS, KV_BMS_MLA_SEAL_STEM, KV_BMS_MLA_SLOT_ELEMENTS,
};
pub use bms_header::{bms_block_mean, BmsHeaderPlane, GqaBmsHeader, SealKvI4};
pub use int_format::{
    BmsPageLayout, GqaBmsKvLayout, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS,
    KvByteRange, DraftIntKvLayout, DraftRing, GqaIntPlaneRecord, GqaIntRowRecord, GqaIntSection, GqaPlaneIntKvLayout,
    GqaRowIntKvLayout, KvIntCode, MlaIntKvLayout, MlaIntRecord, MlaIntRope, SwaIntKvLayout, KV_INT_GROUP,
    KV_INT_LAYOUT_VERSION, KV_INT_RECORD_ALIGN, KV_INT_ROPE_PAIR_ALIGN,
};
pub use rht128::{
    bms_rotates_k, bms_rotates_v, rht128_identity_digest, rht128_seed, rht128_sign_table_bytes,
    rht128_sign_words, rht128_sign_words_for_seed, Rht128ArenaIdentity, Rht128Error,
    Rht128LayerIdentity, Rht128LayerOffsets, Rht128LayerOwnership, Rht128LayerSpec, Rht128Role,
    Rht128TablePlan, RHT128_IDENTITY_DOMAIN, RHT128_SIGN_TABLES_OWNER, RHT128_SLICE_ALIGN,
    RHT128_UPSTREAM_OPERAND_ALIGN, RHT_BLOCK, RHT_LAYOUT_VERSION, RHT_SCALE_BITS, RHT_SEED_BASE,
    RHT_SEED_LAYER_STRIDE,
};
