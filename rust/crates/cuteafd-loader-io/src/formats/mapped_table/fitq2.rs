//! Page-cache-backed FITQ 2.0 mapped lookup tables (`int8row` and `packedrow (fq6)`).
//!
//! Unlike [`crate::formats::fitq2::Bf16Rows`] (which preloads small embedding/head scale tables
//! into host RAM), [`MappedFitq2Table`] maps both the quantized row payload (`u8` or `streams`)
//! and the 1-D `F16` per-row scale vector directly via [`MappedTable`] with `MADV_RANDOM` and
//! 64-bit offsets — zero eager table or scale preloads, suitable for hundreds-of-GiB lookup
//! tables such as DeepSeek V4.1 Engram (`384M x 256`).
use super::{MappedTable, RowFormat};
use crate::formats::fitq2::{
    packedrow_fq6_row_bytes, packedrow_fq6_row_words, validate_fitq2_table_f16_scale, Kind, Record,
    FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
};
#[cfg(any(test, feature = "test-support"))]
use crate::formats::fitq2::{decode_int8row_row, decode_packedrow_fq6_row};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use std::path::{Component, Path};

/// Wire/disk row encoding for a page-cache-backed FITQ 2.0 lookup table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fitq2MappedTableEncoding {
    /// `u8` (`U8 [R, cols]`, `cols` B/row) + `scale` (`F16 [R]`, `2` B/row).
    Int8Row { cols: usize },
    /// `streams` (`U32 [R, (cols/16)*3]`, `(cols/16)*12` B/row) + `scale` (`F16 [R]`, `2` B/row)
    /// + validated manifest FP32 `unit_bits`.
    PackedRowFq6 { cols: usize, unit_bits: u32 },
}

impl Fitq2MappedTableEncoding {
    pub const fn cols(self) -> usize {
        match self {
            Self::Int8Row { cols } | Self::PackedRowFq6 { cols, .. } => cols,
        }
    }

    pub const fn data_row_bytes(self) -> usize {
        match self {
            Self::Int8Row { cols } => cols,
            Self::PackedRowFq6 { cols, .. } => (cols / 16) * 12,
        }
    }

    pub const fn scale_row_bytes(self) -> usize {
        2
    }

    pub const fn packed_row_bytes(self) -> usize {
        self.data_row_bytes() + self.scale_row_bytes()
    }

    pub const fn bf16_row_bytes(self) -> usize {
        self.cols() * 2
    }
}

/// Paired page-cache-backed FITQ 2.0 table (`data` + 1-D `F16` `scales`) with zero eager reads.
pub struct MappedFitq2Table {
    name: String,
    encoding: Fitq2MappedTableEncoding,
    data: MappedTable,
    scales: MappedTable,
}

impl MappedFitq2Table {
    /// Map a FITQ 2.0 `Kind::Int8Row` or `Kind::PackedRow { marker: 1046 }` record without
    /// reading any table payload or scale bytes into host RAM.
    ///
    /// # Safety
    /// The underlying checkpoint shard file must remain immutable until this table (or any
    /// [`MappedTable`] extracted via [`Self::into_parts`]) is dropped.
    pub unsafe fn open_record(snapshot: &Path, name: &str, record: &Record) -> Result<Self> {
        let &[rows, cols] = record.shape.as_slice() else {
            bail!("{name}: mapped FITQ 2.0 table requires 2-D shape, found {:?}", record.shape);
        };
        ensure!(rows > 0 && cols > 0, "{name}: mapped FITQ 2.0 table dimensions must be positive");
        ensure!(
            !record.shard.is_empty()
                && Path::new(&record.shard)
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
            "{name}: invalid FITQ 2.0 shard path {:?}",
            record.shard
        );
        let shard_path = snapshot.join(&record.shard);
        let rows_u64 = u64::try_from(rows).context("mapped FITQ 2.0 table row count overflow")?;

        let scale_meta = record
            .parts
            .get("scale")
            .with_context(|| format!("{name}: missing FITQ 2.0 scale part"))?;
        ensure!(
            scale_meta.dtype == DType::F16 && scale_meta.shape == [rows],
            "{name}: invalid FITQ 2.0 scale metadata (dtype={:?}, shape={:?})",
            scale_meta.dtype,
            scale_meta.shape
        );
        let expected_scale_bytes = rows_u64
            .checked_mul(2)
            .context("mapped FITQ 2.0 scale byte length overflow")?;
        ensure!(
            scale_meta.byte_length == expected_scale_bytes,
            "{name}: FITQ 2.0 scale byte length {} != expected {expected_scale_bytes}",
            scale_meta.byte_length
        );

        let (encoding, data_meta, data_format) = match &record.kind {
            Kind::Int8Row => {
                let u8_meta = record
                    .parts
                    .get("u8")
                    .with_context(|| format!("{name}: missing FITQ 2.0 int8row u8 part"))?;
                ensure!(
                    u8_meta.dtype == DType::U8 && u8_meta.shape == [rows, cols],
                    "{name}: invalid FITQ 2.0 int8row u8 metadata (dtype={:?}, shape={:?})",
                    u8_meta.dtype,
                    u8_meta.shape
                );
                let expected_data_bytes = rows_u64
                    .checked_mul(cols as u64)
                    .context("mapped FITQ 2.0 int8row data byte length overflow")?;
                ensure!(
                    u8_meta.byte_length == expected_data_bytes,
                    "{name}: FITQ 2.0 int8row u8 byte length {} != expected {expected_data_bytes}",
                    u8_meta.byte_length
                );
                (
                    Fitq2MappedTableEncoding::Int8Row { cols },
                    u8_meta,
                    RowFormat::of(DType::U8, cols)?,
                )
            }
            Kind::PackedRow { marker, unit_bits } => {
                ensure!(
                    *marker == FITQ2_FQ6_MARKER,
                    "{name}: unsupported packedrow marker {marker} (expected {FITQ2_FQ6_MARKER} / fq6)"
                );
                ensure!(
                    *unit_bits == FITQ2_FQ6_UNIT_BITS,
                    "{name}: non-canonical packedrow fq6 unit 0x{unit_bits:08x} (expected 0x{FITQ2_FQ6_UNIT_BITS:08x})"
                );
                let row_words = packedrow_fq6_row_words(cols)?;
                let row_bytes = packedrow_fq6_row_bytes(cols)?;
                let streams_meta = record
                    .parts
                    .get("streams")
                    .with_context(|| format!("{name}: missing FITQ 2.0 packedrow streams part"))?;
                ensure!(
                    streams_meta.dtype == DType::Unknown("U32".to_owned())
                        && streams_meta.shape == [rows, row_words],
                    "{name}: invalid FITQ 2.0 packedrow streams metadata (dtype={:?}, shape={:?})",
                    streams_meta.dtype,
                    streams_meta.shape
                );
                let expected_data_bytes = rows_u64
                    .checked_mul(row_bytes as u64)
                    .context("mapped FITQ 2.0 packedrow data byte length overflow")?;
                ensure!(
                    streams_meta.byte_length == expected_data_bytes,
                    "{name}: FITQ 2.0 packedrow streams byte length {} != expected {expected_data_bytes}",
                    streams_meta.byte_length
                );
                // Packed stream words are mapped as opaque little-endian byte rows (192 B for d=256),
                // matching how NVFP4 maps packed rows as opaque U8.
                (
                    Fitq2MappedTableEncoding::PackedRowFq6 {
                        cols,
                        unit_bits: *unit_bits,
                    },
                    streams_meta,
                    RowFormat::of(DType::U8, row_bytes)?,
                )
            }
            other => bail!("{name}: record kind {other:?} is not a mapped FITQ 2.0 lookup table"),
        };

        // SAFETY: forwarded from this function's immutable-shard contract.
        let data = unsafe {
            MappedTable::single(&shard_path, data_meta.byte_offset, rows_u64, data_format)?
        };
        // SAFETY: forwarded from this function's immutable-shard contract.
        let scales = unsafe {
            MappedTable::single(
                &shard_path,
                scale_meta.byte_offset,
                rows_u64,
                RowFormat::of(DType::F16, 1)?,
            )?
        };
        Ok(Self {
            name: name.to_owned(),
            encoding,
            data,
            scales,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn encoding(&self) -> Fitq2MappedTableEncoding {
        self.encoding
    }

    pub fn rows(&self) -> u64 {
        self.data.rows()
    }

    pub fn cols(&self) -> usize {
        self.encoding.cols()
    }

    pub fn data(&self) -> &MappedTable {
        &self.data
    }

    pub fn scales(&self) -> &MappedTable {
        &self.scales
    }

    pub fn into_parts(self) -> (MappedTable, MappedTable, Fitq2MappedTableEncoding) {
        (self.data, self.scales, self.encoding)
    }

    /// Gather raw quantized row payload bytes and raw 2-byte F16 scales into caller buffers,
    /// validating each gathered row's F16 scale on demand (zero eager scale scans at load time).
    pub fn gather_raw_into(
        &self,
        rows: &[u64],
        data_out: &mut [u8],
        scales_out: &mut [u8],
    ) -> Result<()> {
        let data_bytes = rows
            .len()
            .checked_mul(self.encoding.data_row_bytes())
            .context("mapped FITQ 2.0 raw data length overflow")?;
        let scale_bytes = rows
            .len()
            .checked_mul(self.encoding.scale_row_bytes())
            .context("mapped FITQ 2.0 raw scale length overflow")?;
        ensure!(
            data_out.len() == data_bytes && scales_out.len() == scale_bytes,
            "{}: invalid raw gather buffers (data={} vs {data_bytes}, scales={} vs {scale_bytes})",
            self.name,
            data_out.len(),
            scales_out.len()
        );
        self.data.gather_into(rows, data_out)?;
        self.scales.gather_into(rows, scales_out)?;
        for (&row_id, scale_row) in rows.iter().zip(scales_out.chunks_exact(2)) {
            validate_fitq2_table_f16_scale(&self.name, row_id, scale_row)?;
        }
        Ok(())
    }

    /// TEST-ONLY CPU gather + BF16 reference decoder matching upstream FITQ 2.0 bit-for-bit.
    ///
    /// Production serving MUST NOT call this as a runtime fallback; rows remain quantized until
    /// GPU dequantization.
    #[cfg(any(test, feature = "test-support"))]
    pub fn gather_bf16_into(&self, rows: &[u64], out_bf16: &mut [u8]) -> Result<()> {
        let bf16_row = self.encoding.bf16_row_bytes();
        let expected_out = rows
            .len()
            .checked_mul(bf16_row)
            .context("mapped FITQ 2.0 BF16 output length overflow")?;
        ensure!(
            out_bf16.len() == expected_out,
            "{}: BF16 gather output {} != expected {expected_out}",
            self.name,
            out_bf16.len()
        );
        if rows.is_empty() {
            return Ok(());
        }
        let data_w = self.encoding.data_row_bytes();
        let scale_w = self.encoding.scale_row_bytes();
        let mut raw_data = vec![0u8; rows.len() * data_w];
        let mut raw_scales = vec![0u8; rows.len() * scale_w];
        self.gather_raw_into(rows, &mut raw_data, &mut raw_scales)?;
        for (((&row_id, data_row), scale_row), dst) in rows
            .iter()
            .zip(raw_data.chunks_exact(data_w))
            .zip(raw_scales.chunks_exact(scale_w))
            .zip(out_bf16.chunks_exact_mut(bf16_row))
        {
            match self.encoding {
                Fitq2MappedTableEncoding::Int8Row { .. } => {
                    decode_int8row_row(&self.name, row_id, scale_row, data_row, dst)
                        .with_context(|| format!("{}: row {row_id}", self.name))?;
                }
                Fitq2MappedTableEncoding::PackedRowFq6 { unit_bits, .. } => {
                    decode_packedrow_fq6_row(
                        &self.name,
                        row_id,
                        unit_bits,
                        scale_row,
                        data_row,
                        dst,
                    )
                    .with_context(|| format!("{}: row {row_id}", self.name))?;
                }
            }
        }
        Ok(())
    }
}
