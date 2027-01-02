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
    pub open_page: Option<cuteafd_core::BmsMarkSegment>,
    pub signs: cuteafd_core::Rht128TablePlan,
    pub digest: Option<[u8; 32]>,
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
            || !(1..=512).contains(&decode_rows)
        {
            return Err(invalid(
                "requires whole KV heads on TP1/TP2 and 1..512 decode rows",
            ));
        }
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8};
        if cfg.head_dim != 128 || !matches!(formats.sliding, Bf16 | Fp8 | I8) {
            return Err(invalid(
                "Glimmer requires D128 and bf16, fp8 or i8 sliding records",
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
        // Prefill appends one decode-width strip before attending to its queries.
        // During verify, appends past the committed window must be reversible.
        // Exported SWA ring rungs are 2112 (<=64), 2176 (65..=128), and 2560 (129..=512).
        let ring_step = if decode_rows > 128 { 512 } else { decode_rows };
        let ring =
            cuteafd_core::prefix::swa_ring(cfg.sliding_window as u64, ring_step, PAGE_ROWS)
                .ok_or_else(|| invalid("invalid sliding append ring"))?;
        let bms = formats.full.bms_layout();
        let page_bytes = if bms.is_some() {
            formats
                .full
                .page_bytes(heads, cfg.head_dim, PAGE_ROWS as usize) as u64
        } else {
            record_bytes * PAGE_ROWS
        };
        let full = cfg
            .layer_types
            .iter()
            .filter(|&&kind| kind == Layer::FullAttention)
            .count() as u64;
        let swa = (cfg.num_hidden_layers as u64 - full) * sliding_record_bytes;
        let open_page = bms.map(|layout| cuteafd_core::BmsMarkSegment {
            layers: full as usize,
            channels: layout.channels(heads, cfg.head_dim, cfg.head_dim),
        });
        let staged = match open_page {
            Some(segment) => segment
                .checked_bytes()
                .ok_or_else(|| invalid("BMS staging overflow"))?
                as u64,
            None => 0,
        };
        // Slots and marks both hold one 64-row BF16 segment per full layer.
        // All window strides already satisfy the segment's 16-byte alignment.
        use cuteafd_core::{Rht128ArenaIdentity, Rht128LayerIdentity, Rht128TablePlan};
        let layers = cfg
            .layer_types
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                (
                    i,
                    if *kind == Layer::FullAttention {
                        bms
                    } else {
                        None
                    },
                    cfg.head_dim,
                    cfg.head_dim,
                )
            })
            .collect::<Vec<_>>();
        let bad_signs = |_| invalid("invalid Glimmer RHT-128 plan");
        let signs = Rht128TablePlan::from_bms_layers(&layers).map_err(bad_signs)?;
        let identities = (0..ranks)
            .map(|rank| {
                let owned = layers
                    .iter()
                    .map(|&(i, layout, k, v)| {
                        Rht128LayerIdentity::owned_from_bms_layout(i, layout, k, v, heads)
                    })
                    .collect();
                Rht128ArenaIdentity::from_plan(rank, ranks, layers.len(), owned, &signs)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(bad_signs)?;
        let digest = cuteafd_core::rht128_identity_digest(&identities).map_err(bad_signs)?;
        let rank = RankCacheGeometry {
            persistent_unit_bytes: page_bytes * full,
            active_state_per_sequence_bytes: swa * ring.rows + staged,
            retained_mark_bytes: swa * ring.window + staged,
            ..Default::default()
        };
        Ok(Self {
            record_bytes,
            sliding_record_bytes,
            page_bytes,
            open_page,
            signs,
            digest,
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
