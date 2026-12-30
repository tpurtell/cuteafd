//! Shared placement arithmetic and budget helpers promoted from family modules
//! so Layer-1 placement/plan and independent Layer-2 family crates have zero cross-family edges.
use anyhow::{ensure, Context, Result};

use super::{
    planner::{Baseline, Budget, Location},
    reserve,
};

pub const GLM_DECODE_ROWS: u64 = 64;
/// Wide decode capacity (`_m128` programs) unlocked by explicit `--decode-rows` > 64.
pub const GLM_WIDE_DECODE_ROWS: u64 = 128;

pub const QWEN4_MOE_FP8_PACKAGE: &str = "qwen4moe:fp8";

/// HOST and PINNED are one physical capacity, even when retention uses ordinary RAM.
pub fn host_budget(total: u64, available: u64) -> Budget {
    Budget {
        id: "host".into(),
        locations: vec![Location::HOST, Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        baseline: Baseline::Forecast {
            occupied: total.saturating_sub(available),
            source: "host MemAvailable before retained owners".into(),
            assumed: true,
        },
        headroom: reserve::host(total, reserve::DEFAULT_HOST_FLOOR),
    }
}

pub fn program_families(base: &str, split: bool) -> Vec<String> {
    std::iter::once(base.to_string())
        .chain(split.then(|| format!("{base}2")))
        .collect()
}

/// Bundled vision tower output width for Qwen4 MoE (`Qwen4-35B-A3B-FP8`).
pub const QWEN4_MOE_VISION_OUTPUT_WIDTH: usize = 2048;
/// Bundled vision tower output width for Qwen4 FlashNext (`qwen4_exp`).
pub const QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH: usize = 2560;

/// Exact packed Qwen BF16/F32 vision tower arena bytes for `output_width`
/// (`2048` for Qwen4 MoE, `2560` for Qwen4 FlashNext), matching `TowerSpec::qwen` and `vision_qwen.cuh`.
pub fn qwen_vision_weight_bytes(output_width: usize) -> u64 {
    let mut cursor = 0u64;
    let mut put = |bytes: u64| {
        cursor = (cursor + 255) & !255;
        cursor += bytes;
    };
    put(1152 * 1536 * 2);
    put(1152 * 4);
    put(2304 * 1152 * 2);
    for _ in 0..27 {
        put(3456 * 1152 * 2);
        put(3456 * 4);
        put(1152 * 1152 * 2);
        put(1152 * 4);
        put(4304 * 1152 * 2);
        put(4304 * 4);
        put(1152 * 4304 * 2);
        put(1152 * 4);
        put(1152 * 4);
        put(1152 * 4);
        put(1152 * 4);
        put(1152 * 4);
    }
    put(1152 * 4);
    put(1152 * 4);
    put(4608 * 4608 * 2);
    put(4608 * 4);
    put(output_width as u64 * 4608 * 2);
    put(output_width as u64 * 4);
    cursor = (cursor + 255) & !255;
    cursor + 18 * 4
}

/// Exact Qwen vision scratch bytes for `tokens` merged tokens and `output_width`
/// (`2048` for Qwen4 MoE, `2560` for FlashNext), matching `native/shared/cuda/vision_qwen.cuh::scratch_qwen`.
pub fn qwen_vision_scratch_bytes(tokens: u64, output_width: usize) -> u64 {
    let n = tokens * 4;
    let w = output_width as u64;
    [
        n * 1152 * 4,
        n * 1152 * 4,
        n * 1152 * 2,
        n * 1536 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        n * 1152 * 2,
        tokens * w * 2,
        4096 * 3456 * 4,
        4096 * 1152 * 4,
        4096 * 4304 * 4,
        4096 * 4304 * 2,
        4096 * 4608 * 4,
        4096 * 4608 * 2,
        4096 * w * 4,
        n * 16 * 16 * 3,
        3 * 256 * 4,
        n * 2 * 4,
        n * 4 * 4,
        n * 4 * 4,
        16384 * 16 * 4,
        2 * 4,
        4 << 20,
    ]
    .into_iter()
    .map(|b| b.div_ceil(256) * 256)
    .sum()
}

/// The native packer's four resident planes, independent of staging format.
/// NVFP4 scales remain the checkpoint's calibrated K16 planes and vectors.
pub fn v41_resident_planes(hidden: u64, stored: u64, nvfp4: bool) -> Result<[u64; 4]> {
    ensure!(
        hidden > 0 && hidden % 128 == 0 && stored > 0 && stored % 32 == 0,
        "invalid expert packed geometry"
    );
    let values = hidden
        .checked_mul(stored)
        .ok_or_else(|| anyhow::anyhow!("expert planes overflow"))?;
    if nvfp4 {
        let scale = |n: u64, k: u64| {
            n.div_ceil(128)
                .checked_mul(128)
                .and_then(|n| n.checked_mul((k / 16).div_ceil(4)))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("expert scale plane overflow"))
        };
        Ok([
            values,
            scale(
                stored
                    .checked_mul(2)
                    .ok_or_else(|| anyhow::anyhow!("expert gate width overflow"))?,
                hidden,
            )?,
            values / 2,
            scale(hidden, stored)?,
        ])
    } else {
        Ok([values, values / 16, values / 2, values / 32])
    }
}

pub fn v41_resident_bytes(hidden: u64, stored: u64, experts: u64, nvfp4: bool) -> Result<u64> {
    let planes = v41_resident_planes(hidden, stored, nvfp4)?;
    planes
        .into_iter()
        .try_fold(if nvfp4 { 16u64 } else { 0 }, |sum, bytes| {
            sum.checked_add(bytes)
                .context("expert resident extent overflow")
        })?
        .checked_mul(experts)
        .context("expert resident count overflow")
}

fn is_engram_embed_header(header: &cuteafd_loader_io::SafetensorsTensorMetadata) -> bool {
    header.name.contains(".engram.embed.") && matches!(header.shape.len(), 1 | 2)
}

fn is_engram_scale_header(header: &cuteafd_loader_io::SafetensorsTensorMetadata) -> bool {
    header.name.ends_with(".scale") || header.name.ends_with(".scales")
}

fn engram_tensor_row_bytes(header: &cuteafd_loader_io::SafetensorsTensorMetadata) -> Result<usize> {
    let (rows, row_elems) = match header.shape.as_slice() {
        &[rows] => (rows, 1usize),
        &[rows, cols] => (rows, cols),
        other => anyhow::bail!(
            "V4.1 Engram header `{}` requires 1-D or 2-D shape, found {other:?}",
            header.name
        ),
    };
    ensure!(
        rows > 0 && row_elems > 0,
        "V4.1 Engram header `{}` has empty dimension {:?}",
        header.name,
        header.shape
    );
    let elem_bytes = match &header.dtype {
        cuteafd_core::DType::F8E4M3
        | cuteafd_core::DType::F8E5M2
        | cuteafd_core::DType::F8E8M0
        | cuteafd_core::DType::I8
        | cuteafd_core::DType::U8 => Some(1usize),
        cuteafd_core::DType::Bf16
        | cuteafd_core::DType::F16
        | cuteafd_core::DType::I16 => Some(2usize),
        cuteafd_core::DType::F32 | cuteafd_core::DType::I32 => Some(4usize),
        cuteafd_core::DType::I64 => Some(8usize),
        cuteafd_core::DType::Unknown(s) => match s.as_str() {
            "U16" => Some(2usize),
            "U32" => Some(4usize),
            "U64" | "F64" => Some(8usize),
            _ => None,
        },
        cuteafd_core::DType::F4 => None,
    };
    let row_bytes = match elem_bytes {
        Some(eb) => {
            let expected = row_elems
                .checked_mul(eb)
                .context("V4.1 Engram row byte width overflow")?;
            if header.byte_length > 0 {
                let total = (rows as u64)
                    .checked_mul(expected as u64)
                    .context("V4.1 Engram tensor byte length overflow")?;
                ensure!(
                    header.byte_length == total,
                    "V4.1 Engram header `{}` byte_length {} != shape {:?} * {} B ({total})",
                    header.name,
                    header.byte_length,
                    header.shape,
                    eb
                );
            }
            expected
        }
        None => {
            ensure!(
                header.byte_length > 0 && header.byte_length % (rows as u64) == 0,
                "V4.1 Engram header `{}` has unknown dtype {:?} and non-divisible byte_length {}",
                header.name,
                header.dtype,
                header.byte_length
            );
            usize::try_from(header.byte_length / (rows as u64))
                .context("V4.1 Engram row byte width overflow")?
        }
    };
    ensure!(row_bytes > 0, "V4.1 Engram header `{}` row width is zero", header.name);
    Ok(row_bytes)
}

/// Extracts the packed Engram `[weight|scale]` row width in bytes from V4.1 checkpoint tensor
/// headers: `264` (FP8 / StridedPLE), `258` (FITQ 2.0 `int8row`), `194` (FITQ 2.0 `packedrow fq6`),
/// or `144` (NVFP4). Handles both 2-D weight/stream/scale planes and 1-D `F16 [R]` FITQ 2.0 scales.
pub fn engram_row_bytes_from_headers(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
) -> Result<usize> {
    let table_headers = headers
        .iter()
        .copied()
        .filter(|h| is_engram_embed_header(h))
        .collect::<Vec<_>>();
    ensure!(!table_headers.is_empty(), "V4.1 host contract requires Engram headers");

    let mut stems = Vec::new();
    for h in &table_headers {
        let stem = h.name.split_once(".engram.embed.").unwrap().0;
        if !stems.contains(&stem) {
            stems.push(stem);
        }
    }

    let mut expected_width = None;
    for stem in stems {
        let prefix = format!("{stem}.engram.embed.");
        let stem_headers: Vec<_> = table_headers
            .iter()
            .copied()
            .filter(|h| h.name.starts_with(&prefix))
            .collect();
        let has_strided = stem_headers
            .iter()
            .any(|h| h.name.contains(".engram.embed.strided_"));
        let width = if has_strided {
            let mut strided_width = None;
            for h in stem_headers
                .iter()
                .filter(|h| h.name.contains(".engram.embed.strided_"))
            {
                let part_width = engram_tensor_row_bytes(h)?;
                if let Some(prev) = strided_width {
                    ensure!(
                        prev == part_width,
                        "V4.1 strided Engram layer `{stem}` parts disagree on row width ({prev} vs {part_width})"
                    );
                } else {
                    strided_width = Some(part_width);
                }
            }
            strided_width.context("V4.1 strided Engram has no parts")?
        } else {
            let mut sum = 0usize;
            for h in &stem_headers {
                sum = sum
                    .checked_add(engram_tensor_row_bytes(h)?)
                    .context("V4.1 Engram row width overflow")?;
            }
            sum
        };
        ensure!(width > 0, "V4.1 Engram row width is zero for layer `{stem}`");
        if let Some(prev) = expected_width {
            ensure!(
                prev == width,
                "V4.1 Engram layers disagree on row width ({prev} vs {width} on `{stem}`)"
            );
        } else {
            expected_width = Some(width);
        }
    }
    expected_width.context("V4.1 host contract requires Engram headers")
}

/// Extracts the packed Engram `[weight|scale]` row width (`258` `int8row` or `194` `packedrow fq6`)
/// directly from a validated FITQ 2.0 manifest, independent of physical safetensors part names.
pub fn engram_row_bytes_from_fitq2_manifest(
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
) -> Result<usize> {
    use cuteafd_loader_io::formats::fitq2::{Kind, FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS};
    let mut expected_width = None;
    for (name, record) in &manifest.records {
        if !name.contains(".engram.embed.") {
            continue;
        }
        let &[rows, cols] = record.shape.as_slice() else {
            anyhow::bail!("{name}: V4.1 FITQ 2.0 Engram record requires 2-D shape");
        };
        ensure!(
            rows > 0 && cols == 256,
            "{name}: V4.1 FITQ 2.0 Engram record requires positive rows and width 256, found [{rows}, {cols}]"
        );
        let scale = record
            .parts
            .get("scale")
            .with_context(|| format!("{name}: missing FITQ 2.0 Engram scale part"))?;
        let scale_width = engram_tensor_row_bytes(scale)?;
        let (encoding, data_field) = match &record.kind {
            Kind::Int8Row => (crate::EngramEncoding::Int8Row, "u8"),
            Kind::PackedRow { marker, unit_bits } => {
                ensure!(
                    *marker == FITQ2_FQ6_MARKER && *unit_bits == FITQ2_FQ6_UNIT_BITS,
                    "{name}: unsupported FITQ 2.0 Engram packedrow (marker={marker}, unit=0x{unit_bits:08x})"
                );
                (crate::EngramEncoding::PackedRowFq6, "streams")
            }
            other => anyhow::bail!("{name}: unsupported FITQ 2.0 Engram record kind {other:?}"),
        };
        let data = record
            .parts
            .get(data_field)
            .with_context(|| format!("{name}: missing FITQ 2.0 Engram {data_field} part"))?;
        let data_width = engram_tensor_row_bytes(data)?;
        ensure!(
            data_width == encoding.weight_bytes() && scale_width == encoding.scale_bytes(),
            "{name}: FITQ 2.0 Engram part widths ({data_width}, {scale_width}) != expected ({}, {})",
            encoding.weight_bytes(),
            encoding.scale_bytes()
        );
        let width = encoding.row_bytes();
        if let Some(prev) = expected_width {
            ensure!(
                prev == width,
                "V4.1 FITQ 2.0 Engram layers disagree on row width ({prev} vs {width} on `{name}`)"
            );
        } else {
            expected_width = Some(width);
        }
    }
    expected_width.context("V4.1 FITQ 2.0 manifest has no Engram table records")
}

/// Resolves the packed Engram `[weight|scale]` row width using a validated FITQ 2.0 manifest when
/// present (independent of physical safetensors part names), falling back to checkpoint headers
/// only for non-FITQ checkpoints.
pub fn engram_row_bytes_for_checkpoint(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
) -> Result<usize> {
    match fitq2_manifest {
        Some(manifest) => engram_row_bytes_from_fitq2_manifest(manifest),
        None => engram_row_bytes_from_headers(headers),
    }
}

pub fn engram_mapped_placement(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    shape: crate::EngramStagingShape,
    host_budget: u64,
    host_total: u64,
    preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
) -> Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
    let row_bytes = engram_row_bytes_from_headers(headers)?;
    let table_headers = headers
        .iter()
        .copied()
        .filter(|h| is_engram_embed_header(h))
        .collect::<Vec<_>>();
    let scales = table_headers
        .iter()
        .filter(|h| is_engram_scale_header(h))
        .count();
    let scale_bytes = table_headers
        .iter()
        .filter(|h| is_engram_scale_header(h))
        .map(|h| h.byte_length)
        .sum();
    let table_bytes = table_headers.iter().map(|h| h.byte_length).sum();
    Ok(cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve_with_policy(
        table_headers.len(),
        scales,
        scale_bytes,
        preload_policy,
        shape.preload_budget(host_budget, row_bytes),
        host_total,
    )
    .admit_tables(table_bytes))
}

/// Computes `MappedPlacement` for V4.1 Engram tables directly from a validated FITQ 2.0 manifest
/// (works identically whether physical safetensors part keys are standard or opaque).
pub fn engram_mapped_placement_from_fitq2_manifest(
    manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
    shape: crate::EngramStagingShape,
    host_budget: u64,
    host_total: u64,
    preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
) -> Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
    let row_bytes = engram_row_bytes_from_fitq2_manifest(manifest)?;
    let mut tables = 0usize;
    let mut scales = 0usize;
    let mut scale_bytes = 0u64;
    let mut table_bytes = 0u64;
    for (name, record) in &manifest.records {
        if !name.contains(".engram.embed.") {
            continue;
        }
        for (field, meta) in &record.parts {
            tables += 1;
            table_bytes = table_bytes
                .checked_add(meta.byte_length)
                .context("FITQ 2.0 Engram table_bytes overflow")?;
            if field == "scale" {
                scales += 1;
                scale_bytes = scale_bytes
                    .checked_add(meta.byte_length)
                    .context("FITQ 2.0 Engram scale_bytes overflow")?;
            }
        }
    }
    Ok(cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve_with_policy(
        tables,
        scales,
        scale_bytes,
        preload_policy,
        shape.preload_budget(host_budget, row_bytes),
        host_total,
    )
    .admit_tables(table_bytes))
}

/// Computes `MappedPlacement` for V4.1 Engram tables using a validated FITQ 2.0 manifest when
/// present (independent of physical safetensors part names), falling back to checkpoint headers
/// only for non-FITQ checkpoints.
pub fn engram_mapped_placement_for_checkpoint(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    fitq2_manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
    shape: crate::EngramStagingShape,
    host_budget: u64,
    host_total: u64,
    preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
) -> Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
    match fitq2_manifest {
        Some(manifest) => engram_mapped_placement_from_fitq2_manifest(
            manifest,
            shape,
            host_budget,
            host_total,
            preload_policy,
        ),
        None => engram_mapped_placement(headers, shape, host_budget, host_total, preload_policy),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{DType, ENGRAM_ROWS};
    use cuteafd_loader_io::formats::fitq2::{
        Kind, Manifest, Record, FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
    };
    use cuteafd_loader_io::SafetensorsTensorMetadata;
    use std::collections::BTreeMap;

    fn meta(name: &str, dtype: DType, shape: Vec<usize>, byte_length: u64) -> SafetensorsTensorMetadata {
        SafetensorsTensorMetadata {
            name: name.into(),
            dtype,
            shape,
            byte_offset: 0,
            byte_length,
        }
    }

    #[test]
    fn engram_row_bytes_and_mapped_placement_cover_fp8_strided_nvfp4_int8row_and_fq6() -> Result<()> {
        let r0 = ENGRAM_ROWS[0];
        let r1 = ENGRAM_ROWS[1];
        let shape = crate::EngramStagingShape::new(2752, 3, 1)?;
        let budget = 256u64 << 30;

        // 1. FITQ 2.0 int8row (AdrienBrault 3.25bpw): U8 [R, 256] + 1-D F16 [R] -> 258 B/row.
        let int8_headers = vec![
            meta("layers.1.engram.embed.weight.q", DType::U8, vec![r0 as usize, 256], r0 * 256),
            meta("layers.1.engram.embed.weight.scales", DType::F16, vec![r0 as usize], r0 * 2),
            meta("layers.14.engram.embed.weight.q", DType::U8, vec![r1 as usize, 256], r1 * 256),
            meta("layers.14.engram.embed.weight.scales", DType::F16, vec![r1 as usize], r1 * 2),
        ];
        let int8_refs: Vec<_> = int8_headers.iter().collect();
        assert_eq!(engram_row_bytes_from_headers(&int8_refs)?, 258);
        let off = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0);
        let auto = cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::Auto;
        let int8_mp = engram_mapped_placement(&int8_refs, shape, budget, budget, off)?;
        assert_eq!(int8_mp.mapped, 4);
        assert_eq!(int8_mp.scale_bytes, (r0 + r1) * 2);
        assert_eq!(int8_mp.table_bytes, (r0 + r1) * 258);
        assert_eq!(int8_mp.host_budget_bytes, shape.preload_budget(budget, 258));
        // Under `auto`, hosts with MemTotal >= 60 GiB (64 GB installed, e.g. 60 / 62.5 / 63.9 GiB)
        // preload the ~1.43 GiB F16 scales only; 48 GiB / 59.9 GiB stay mapped.
        for below in [48u64 << 30, (60u64 << 30) - (100 << 20)] {
            let int8_auto_off = engram_mapped_placement(&int8_refs, shape, below, below, auto)?;
            assert_eq!((int8_auto_off.mapped, int8_auto_off.preloaded, int8_auto_off.preloaded_bytes), (4, 0, 0));
        }
        for at_or_above in [60u64 << 30, (62u64 << 30) + (512 << 20), (64u64 << 30) - (100 << 20)] {
            let int8_auto_on = engram_mapped_placement(&int8_refs, shape, 55u64 << 30, at_or_above, auto)?;
            assert_eq!(
                (int8_auto_on.mapped, int8_auto_on.preloaded, int8_auto_on.preloaded_bytes, int8_auto_on.cap_bytes),
                (2, 2, (r0 + r1) * 2, cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES)
            );
            assert!(!int8_auto_on.tables_preloaded());
        }

        // 2. FITQ 2.0 packedrow fq6 (Morrowmake 2.60bpw): U32 [R, 48] + 1-D F16 [R] -> 194 B/row.
        let fq6_headers = vec![
            meta("layers.1.engram.embed.weight.streams", DType::Unknown("U32".into()), vec![r0 as usize, 48], r0 * 192),
            meta("layers.1.engram.embed.weight.scales", DType::F16, vec![r0 as usize], r0 * 2),
            meta("layers.14.engram.embed.weight.streams", DType::Unknown("U32".into()), vec![r1 as usize, 48], r1 * 192),
            meta("layers.14.engram.embed.weight.scales", DType::F16, vec![r1 as usize], r1 * 2),
        ];
        let fq6_refs: Vec<_> = fq6_headers.iter().collect();
        assert_eq!(engram_row_bytes_from_headers(&fq6_refs)?, 194);
        let fq6_mp = engram_mapped_placement(&fq6_refs, shape, budget, budget, off)?;
        assert_eq!(fq6_mp.mapped, 4);
        assert_eq!(fq6_mp.scale_bytes, (r0 + r1) * 2);
        assert_eq!(fq6_mp.table_bytes, (r0 + r1) * 194);
        assert_eq!(fq6_mp.host_budget_bytes, shape.preload_budget(budget, 194));
        let fq6_auto_on = engram_mapped_placement(&fq6_refs, shape, 60u64 << 30, 64u64 << 30, auto)?;
        assert_eq!((fq6_auto_on.mapped, fq6_auto_on.preloaded, fq6_auto_on.preloaded_bytes), (2, 2, (r0 + r1) * 2));
        assert!(!fq6_auto_on.tables_preloaded());

        // 3. Official FP8 (264), StridedPLE (264), and NVFP4 (144) remain exact.
        let fp8_headers = vec![
            meta("layers.1.engram.embed.weight", DType::F8E4M3, vec![r0 as usize, 256], r0 * 256),
            meta("layers.1.engram.embed.scale", DType::F8E8M0, vec![r0 as usize, 8], r0 * 8),
        ];
        let fp8_refs: Vec<_> = fp8_headers.iter().collect();
        assert_eq!(engram_row_bytes_from_headers(&fp8_refs)?, 264);
        let fp8_auto_on = engram_mapped_placement(&fp8_refs, shape, 512u64 << 30, 512u64 << 30, auto)?;
        assert_eq!((fp8_auto_on.mapped, fp8_auto_on.preloaded, fp8_auto_on.preloaded_bytes), (1, 1, r0 * 8));
        assert!(!fp8_auto_on.tables_preloaded());
        let strided_headers = vec![
            meta("layers.1.engram.embed.strided_0", DType::U8, vec![1024, 264], 1024 * 264),
            meta("layers.1.engram.embed.strided_1", DType::U8, vec![2048, 264], 2048 * 264),
        ];
        let strided_refs: Vec<_> = strided_headers.iter().collect();
        assert_eq!(engram_row_bytes_from_headers(&strided_refs)?, 264);
        let strided_auto = engram_mapped_placement(&strided_refs, shape, 512u64 << 30, 512u64 << 30, auto)?;
        assert_eq!((strided_auto.mapped, strided_auto.preloaded, strided_auto.preloaded_bytes), (2, 0, 0));
        assert!(!strided_auto.tables_preloaded());
        let nvfp4_headers = vec![
            meta("layers.1.engram.embed.weight", DType::U8, vec![r0 as usize, 128], r0 * 128),
            meta("layers.1.engram.embed.scale", DType::F8E4M3, vec![r0 as usize, 16], r0 * 16),
        ];
        assert_eq!(engram_row_bytes_from_headers(&nvfp4_headers.iter().collect::<Vec<_>>())?, 144);

        // 4. Cross-layer width disagreement and byte_length corruption fail closed.
        let mixed = vec![
            meta("layers.1.engram.embed.weight.q", DType::U8, vec![r0 as usize, 256], r0 * 256),
            meta("layers.1.engram.embed.weight.scales", DType::F16, vec![r0 as usize], r0 * 2),
            meta("layers.14.engram.embed.weight.streams", DType::Unknown("U32".into()), vec![r1 as usize, 48], r1 * 192),
            meta("layers.14.engram.embed.weight.scales", DType::F16, vec![r1 as usize], r1 * 2),
        ];
        assert!(engram_row_bytes_from_headers(&mixed.iter().collect::<Vec<_>>()).is_err());
        let corrupt_len = vec![
            meta("layers.1.engram.embed.weight.streams", DType::Unknown("U32".into()), vec![r0 as usize, 48], r0 * 48),
            meta("layers.1.engram.embed.weight.scales", DType::F16, vec![r0 as usize], r0 * 2),
        ];
        assert!(engram_row_bytes_from_headers(&corrupt_len.iter().collect::<Vec<_>>()).is_err());

        // 5. Manifest-driven helpers work even when physical part names are opaque (`p0`, `p1`).
        for (kind, field, dtype, data_shape, data_w, expected_w) in [
            (Kind::Int8Row, "u8", DType::U8, vec![r0 as usize, 256], 256u64, 258usize),
            (
                Kind::PackedRow { marker: FITQ2_FQ6_MARKER, unit_bits: FITQ2_FQ6_UNIT_BITS },
                "streams",
                DType::Unknown("U32".into()),
                vec![r0 as usize, 48],
                192u64,
                194usize,
            ),
        ] {
            let mut records = BTreeMap::new();
            for (idx, (layer, rows)) in [(1i64, r0), (14i64, r1)].into_iter().enumerate() {
                let mut parts = BTreeMap::new();
                let mut shp = data_shape.clone();
                shp[0] = rows as usize;
                parts.insert(field.into(), meta(&format!("opaque_d{idx}"), dtype.clone(), shp, rows * data_w));
                parts.insert("scale".into(), meta(&format!("opaque_s{idx}"), DType::F16, vec![rows as usize], rows * 2));
                records.insert(
                    format!("layers.{layer}.engram.embed.weight"),
                    Record {
                        kind: kind.clone(),
                        shape: vec![rows as usize, 256],
                        layer,
                        role: "table".into(),
                        shard: format!("shard{idx}.safetensors"),
                        parts,
                    },
                );
            }
            let manifest = Manifest {
                records,
                shards: vec![],
                a8: cuteafd_loader_io::formats::fitq2::A8Block::Default,
                weights_sha256: "test".into(),
                addendum: None,
                names_layers: String::new(),
                names_experts: String::new(),
                ragged: None,
            };
            assert_eq!(engram_row_bytes_from_fitq2_manifest(&manifest)?, expected_w);
            let opaque_headers: Vec<_> = manifest
                .records
                .values()
                .flat_map(|r| r.parts.values())
                .collect();
            assert!(engram_row_bytes_for_checkpoint(&opaque_headers, None).is_err());
            assert_eq!(
                engram_row_bytes_for_checkpoint(&opaque_headers, Some(&manifest))?,
                expected_w
            );
            let mp = engram_mapped_placement_for_checkpoint(
                &opaque_headers,
                Some(&manifest),
                shape,
                budget,
                budget,
                off,
            )?;
            assert_eq!(mp.mapped, 4);
            assert_eq!(mp.scale_bytes, (r0 + r1) * 2);
            assert_eq!(mp.table_bytes, (r0 + r1) * expected_w as u64);
            assert_eq!(mp.host_budget_bytes, shape.preload_budget(budget, expected_w));
            let mp_auto = engram_mapped_placement_for_checkpoint(
                &opaque_headers,
                Some(&manifest),
                shape,
                budget,
                512u64 << 30,
                auto,
            )?;
            assert_eq!((mp_auto.mapped, mp_auto.preloaded, mp_auto.preloaded_bytes), (2, 2, (r0 + r1) * 2));
            assert!(!mp_auto.tables_preloaded());
        }
        Ok(())
    }
}
