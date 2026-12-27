//! Shared placement arithmetic and budget helpers promoted from family modules
//! so Layer-1 placement/plan and independent Layer-2 family crates have zero cross-family edges.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{OwnerBytes, OwnerExtent};

use super::{
    planner::{Baseline, Budget, Location},
    reserve,
};

pub const GLM_DECODE_ROWS: u64 = 64;
/// Wide decode capacity (`_m128` programs) unlocked by explicit `--decode-rows` > 64.
pub const GLM_WIDE_DECODE_ROWS: u64 = 128;

pub const QWEN4_MOE_FP8_PACKAGE: &str = "qwen4moe:fp8";
/// Ling-3.2-flash EXL3 K4 routed experts, served from the Spark class banks.
pub const LING3_EXL3_PACKAGE: &str = "ling3:exl3-k4";
/// Ling-3.2-flash official FP8 routed experts, served from the Spark class banks.
pub const LING3_FP8_PACKAGE: &str = "ling3:fp8";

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

pub fn engram_row_bytes_from_headers(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
) -> Result<usize> {
    let table_headers = headers
        .iter()
        .copied()
        .filter(|h| h.name.contains(".engram.embed.") && h.shape.len() == 2)
        .collect::<Vec<_>>();
    let first = table_headers
        .first()
        .context("V4.1 host contract requires Engram headers")?;
    let stem = first.name.split_once(".engram.embed.").unwrap().0;
    let row_bytes = if first.name.contains(".engram.embed.strided_") {
        first.shape[1]
    } else {
        table_headers
            .iter()
            .filter(|h| h.name.starts_with(&format!("{stem}.engram.embed.")))
            .map(|h| h.shape[1])
            .sum::<usize>()
    };
    ensure!(row_bytes > 0, "V4.1 Engram row width is zero");
    Ok(row_bytes)
}

pub fn engram_mapped_placement(
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata],
    shape: crate::EngramStagingShape,
    host_budget: u64,
    preload_cap: u64,
) -> Result<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
    let row_bytes = engram_row_bytes_from_headers(headers)?;
    let table_headers = headers
        .iter()
        .copied()
        .filter(|h| h.name.contains(".engram.embed.") && h.shape.len() == 2)
        .collect::<Vec<_>>();
    let scales = table_headers.iter().filter(|h| h.name.ends_with(".scale")).count();
    let scale_bytes = table_headers
        .iter()
        .filter(|h| h.name.ends_with(".scale"))
        .map(|h| h.byte_length)
        .sum();
    let table_bytes = table_headers.iter().map(|h| h.byte_length).sum();
    Ok(cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve(
        table_headers.len(),
        scales,
        scale_bytes,
        preload_cap,
        shape.preload_budget(host_budget, row_bytes),
    )
    .admit_tables(table_bytes))
}
