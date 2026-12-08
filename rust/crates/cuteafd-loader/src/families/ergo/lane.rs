//! Coordinator lane planes, step metadata tables, and head output extents for Ergo.
use super::ErgoConfig;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepTables {
    pub rows: usize,
    pub decode_rows: usize,
    pub stride: usize,
    pub waves: usize,
}

pub const STEP_PLANES: [&str; 6] = [
    "positions",
    "ring_slots",
    "seq_first",
    "page_slots",
    "step_slots",
    "page_table",
];

impl StepTables {
    pub fn new(rows: usize, decode_rows: usize, context: u64, waves: usize) -> Result<Self> {
        ensure!(
            (1..=rows.min(MAX_DECODE_ROWS)).contains(&decode_rows) && context > 0 && (1..=4).contains(&waves),
            "Ergo step table geometry"
        );
        let stride = usize::try_from(context.div_ceil(super::cache::PAGE_ROWS))?;
        Ok(Self {
            rows,
            decode_rows,
            stride,
            waves,
        })
    }

    pub fn banks(&self) -> usize {
        self.waves + 1
    }

    pub fn decode_bank(&self) -> usize {
        self.waves
    }

    pub fn planes(&self, bank: usize) -> Vec<(&'static str, usize, usize)> {
        let decode = bank == self.decode_bank();
        let rows = if decode { self.decode_rows } else { self.rows };
        let table_rows = if decode { self.decode_rows } else { 1 };
        let extents = [
            rows * 8,
            rows * 8,
            rows * 4,
            rows * 8,
            rows * 8,
            table_rows * self.stride * 4,
        ];
        let mut at = 0;
        STEP_PLANES
            .iter()
            .zip(extents)
            .map(|(&name, bytes)| {
                let plane = (name, at, bytes);
                at += bytes.next_multiple_of(ALIGN);
                plane
            })
            .collect()
    }

    pub fn bank_bytes(&self, bank: usize) -> usize {
        self.planes(bank)
            .iter()
            .map(|(_, _, bytes)| bytes.next_multiple_of(ALIGN))
            .sum()
    }

    pub fn bank_offset(&self, bank: usize) -> usize {
        (0..bank).map(|b| self.bank_bytes(b)).sum()
    }

    pub fn bytes(&self) -> usize {
        self.bank_offset(self.banks())
    }

    /// One pinned ordered-upload source for every admitted plane in every bank.
    /// The device layout's alignment gaps are not copied or allocated in staging.
    pub fn ordered_upload_bytes(&self) -> usize {
        (0..self.banks()).flat_map(|bank|self.planes(bank)).map(|(_,_,bytes)|bytes).sum()
    }
}

pub const MAX_DECODE_ROWS: usize = 128;

/// Ergo `D=128` attention kernels (full and SWA) run with zero auxiliary scratch.
pub const ATTENTION_SCRATCH_BYTES: usize = 0;

pub fn head_planes_for_rows(rows: usize, stored: usize, vocab: usize) -> Result<(usize, usize)> {
    ensure!(
        (1..=MAX_DECODE_ROWS).contains(&rows),
        "Ergo head rows {rows} outside 1..={MAX_DECODE_ROWS}"
    );
    ensure!(stored >= vocab && vocab > 0, "Ergo head stored width below vocabulary");
    Ok((rows * stored * 4, if stored == vocab {0} else {rows * vocab * 4}))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanePlanes {
    pub rows: usize,
    pub waves: usize,
    pub planes: BTreeMap<&'static str, usize>,
}

pub const ALIGN: usize = 256;

impl LanePlanes {
    pub const SPAN: [&'static str; 5] = [
        "hidden",
        "residual",
        "route_ids",
        "route_weights",
        "expert_wire",
    ];

    pub fn new(cfg: &ErgoConfig, ranks: usize, rows: usize) -> Result<Self> {
        Self::with_sliding_format(cfg, ranks, rows, 1, super::cache::DEFAULT_KV)
    }

    pub fn with_sliding_format(
        cfg: &ErgoConfig,
        ranks: usize,
        rows: usize,
        waves: usize,
        format: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Self> {
        ensure!(
            !matches!(
                format,
                cuteafd_core::GqaRowServingLayout::I4 | cuteafd_core::GqaRowServingLayout::I8I4
            ),
            "Ergo sliding record may not contain i4"
        );
        ensure!(
            matches!(ranks, 1 | 2) && (1..=4096).contains(&rows) && (1..=4).contains(&waves),
            "Ergo lane geometry"
        );
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let q = cfg.heads * d / ranks;
        let qkv = (cfg.heads + 2 * cfg.kv_heads) * d / ranks;
        let k = cfg.topk;
        let wire = h + h / 32;
        let bf16 = |cols: usize| rows * cols * 2;
        let f32 = |cols: usize| rows * cols * 4;
        let mut planes = BTreeMap::from([
            ("hidden", f32(h)),
            ("normed", bf16(h)),
            ("residual", f32(h)),
            ("qkv", bf16(qkv)),
            ("q", bf16(q)),
            ("kv_step", rows * format.record_bytes(cfg.kv_heads / ranks, d)),
            ("attention", bf16(q)),
            ("attended", bf16(h)),
            ("router_logits", f32(cfg.experts)),
            ("route_ids", rows * k * 4),
            ("route_weights", f32(k)),
            ("expert_wire", rows * wire),
            // Reused by layer-0 dense FFN (I=32768) and layers 1..63 shared experts (I=8192).
            ("shared_up", bf16(cfg.dense_intermediate.max(cfg.shared_intermediate) / ranks)),
            ("shared_out", bf16(h)),
            ("routed_out", bf16(h)),
            ("moe", bf16(h)),
            ("token_ids", rows * 4),
        ]);
        if ranks == 2 {
            planes.insert("o_core", f32(h));
            planes.insert("o_reduced", f32(h));
            planes.insert("down_core", f32(h));
            planes.insert("down_reduced", f32(h));
        }
        for name in Self::SPAN {
            let unit = planes[name];
            planes.insert(name, unit.checked_mul(waves).context("Ergo span plane overflow")?);
        }
        let lane = Self {
            rows,
            waves,
            planes,
        };
        lane.bytes()?;
        Ok(lane)
    }

    pub fn bytes(&self) -> Result<usize> {
        self.planes
            .values()
            .try_fold(0usize, |n, b| n.checked_add(b.next_multiple_of(ALIGN)))
            .context("Ergo lane bytes overflow")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_up_intermediate_plane_covers_dense_and_shared_ffn_widths() {
        let cfg = ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        assert_eq!(cfg.dense_intermediate, 32768);
        assert_eq!(cfg.shared_intermediate, 8192);
        let rows = 1024;
        for ranks in [1, 2] {
            let planes = LanePlanes::new(&cfg, ranks, rows).unwrap();
            assert_eq!(
                planes.planes["shared_up"],
                rows * (cfg.dense_intermediate / ranks) * 2,
                "TP{ranks} shared_up must accommodate layer-0 dense FFN width"
            );
        }
    }

    #[test]
    fn decode_rows_admit_up_to_128_and_refuse_above() {
        assert_eq!(MAX_DECODE_ROWS, 128);
        for decode_rows in [1usize, 64, 65, 128] {
            let tables = StepTables::new(2752, decode_rows, 1 << 20, 3).unwrap();
            assert_eq!(tables.decode_rows, decode_rows);
            let (stored, trimmed) = head_planes_for_rows(decode_rows, 262_144, 262_144).unwrap();
            assert_eq!((stored, trimmed), (decode_rows * 262_144 * 4, 0));
        }
        assert!(StepTables::new(2752, 129, 1 << 20, 3).is_err());
        assert!(head_planes_for_rows(129, 262_144, 262_144).is_err());
    }
}
