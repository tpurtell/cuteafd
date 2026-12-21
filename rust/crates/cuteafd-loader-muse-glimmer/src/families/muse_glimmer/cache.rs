use super::{Config, Layer};
pub use cuteafd_loader_placement::family_options::{MuseKvFormats, GLIMMER_DEFAULT_KV};
use cuteafd_loader_placement::serving_capacity::{
    CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry,
};

pub const PAGE_ROWS: u64 = 64;

#[derive(Debug, Clone)]
pub struct KvLayout {
    pub record_bytes: u64,
    pub sliding_record_bytes: u64,
    pub page_bytes: u64,
    pub ring: cuteafd_core::prefix::AppendRing,
    pub geometry: FamilyCacheGeometry,
}

impl KvLayout {
    pub fn new(
        cfg: &Config,
        ranks: usize,
        formats: MuseKvFormats,
        decode_rows: u64,
    ) -> Result<Self, CacheGeometryError> {
        let invalid = |what| CacheGeometryError::Unsupported {
            family: "muse_glimmer",
            what,
        };
        if !matches!(ranks, 1 | 2)
            || cfg.num_key_value_heads % ranks != 0
            || !(1..=128).contains(&decode_rows)
        {
            return Err(invalid(
                "requires whole KV heads on TP1/TP2 and 1..128 decode rows",
            ));
        }
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8};
        if ![formats.full, formats.sliding]
            .into_iter()
            .all(|f| matches!(f, Bf16 | Fp8 | I8))
        {
            return Err(invalid(
                "Glimmer KV kernels support bf16, fp8 and i8 row records",
            ));
        }
        // FP8 TP2 stores 256 data bytes plus two F32 scales. Pad each
        // record to 272 bytes to preserve the kernels' 16-byte row stride.
        let heads = cfg.num_key_value_heads / ranks;
        let record_bytes = formats
            .full
            .record_bytes(heads, cfg.head_dim)
            .next_multiple_of(16) as u64;
        let sliding_record_bytes = formats
            .sliding
            .record_bytes(heads, cfg.head_dim)
            .next_multiple_of(16) as u64;
        // Prefill reads current-unit K/V from scratch before committing to the ring.
        // During verify, appends past the committed window must be reversible.
        let ring =
            cuteafd_core::prefix::swa_ring(cfg.sliding_window as u64, decode_rows, PAGE_ROWS)
                .ok_or_else(|| invalid("invalid sliding append ring"))?;
        let page_bytes = record_bytes * PAGE_ROWS;
        let full = cfg
            .layer_types
            .iter()
            .filter(|&&kind| kind == Layer::FullAttention)
            .count() as u64;
        let swa = (cfg.num_hidden_layers as u64 - full) * sliding_record_bytes;
        let rank = RankCacheGeometry {
            persistent_unit_bytes: page_bytes * full,
            active_state_per_sequence_bytes: swa * ring.rows,
            retained_mark_bytes: swa * ring.window,
            ..Default::default()
        };
        Ok(Self {
            record_bytes,
            sliding_record_bytes,
            page_bytes,
            ring,
            geometry: FamilyCacheGeometry {
                logical_unit_rows: PAGE_ROWS,
                placement: if ranks == 1 {
                    KvPlacement::SingleDevice
                } else {
                    KvPlacement::PartitionedHeads
                },
                ranks: vec![rank; ranks],
            },
        })
    }
}
