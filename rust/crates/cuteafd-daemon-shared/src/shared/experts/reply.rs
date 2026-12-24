//! Combined-reply producers: reduction and conversion into registered wire
//! output. Transport retains the packed destination through its unit fence.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{BoundProgram, Scalar}, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::ExpertV2Dtype;
use std::ffi::c_void;

/// The full-rotation EXL3 sum writes the compressed reply directly to the
/// registered slot, without materializing a BF16 token plane.
pub struct Exl3Reply<'a> {
    fp8: Option<BoundProgram<'a>>,
    nvfp4: Option<BoundProgram<'a>>,
}
impl<'a> Exl3Reply<'a> {
    pub fn load(library: &'a NativeLibrary) -> Result<Self> {
        let programs = library.programs()?;
        let geometry = cuteafd_core::expert_geometry();
        let program = |format| programs.reply_bound(
            &format!("expert_reply_exl3_h{}_k{}_{format}", geometry.hidden, geometry.topk),
            &["fc2_ptr", "output_ptr", "topk_weights_ptr", "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"], reply_format(format));
        Ok(Self { fp8: program(1)?, nvfp4: program(2)? })
    }

    /// Whether this worker can write `dtype` replies (the producer was admitted).
    pub fn produces(&self, dtype: ExpertV2Dtype) -> bool {
        match dtype {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 => self.fp8.is_some(),
            ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => self.nvfp4.is_some(),
            _ => false,
        }
    }

    /// Reduce `rows` whole combined rows into `dtype` reply rows. A merged
    /// wave's member passes its own rows of the wave's FC2, ids and weights
    /// (see [`super::exl3::execution::PartialSources::rows`]); a singleton
    /// passes its unit's.
    ///
    /// # Safety
    /// The core's FC2 workspace, layer weights and staged routes remain live on
    /// the current device until the worker's unit fence; output is exclusive
    /// registered reply storage retained by the transport through that fence.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(&self, dtype: ExpertV2Dtype,
        sources: super::exl3::execution::PartialSources, ids: CuteafdDeviceBuffer, weights: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize, stream: *mut c_void) -> Result<()> {
        let program = match dtype {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 => &self.fp8,
            ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => &self.nvfp4,
            _ => anyhow::bail!("fused EXL3 reply requires a compressed combined reply"),
        };
        let program = program.as_ref().context("compressed EXL3 reply producer was not admitted")?;
        let geometry = cuteafd_core::expert_geometry();
        let hidden = geometry.hidden as usize;
        let routes = rows.checked_mul(geometry.topk as usize).context("EXL3 reply routes overflow")?;
        ensure!(rows > 0, "fused EXL3 reply requires whole combined rows");
        ensure!(sources.fc2.bytes >= routes.checked_mul(hidden).and_then(|n| n.checked_mul(2))
                .context("EXL3 reply FC2 extent overflow")?
            && ids.bytes >= routes * 4 && weights.bytes >= routes * 4
            && output.bytes >= rows.checked_mul(dtype.row_bytes(hidden)?)
                .context("EXL3 reply output extent overflow")?, "fused EXL3 reply extent mismatch");
        let local_experts = sources.svh.bytes / (hidden * 2);
        ensure!(local_experts > 0 && sources.svh.bytes % (hidden * 2) == 0
            && sources.expert_map.bytes > 0 && sources.expert_map.bytes % 4 == 0,
            "fused EXL3 reply weight extent mismatch");
        // The export assumes 16-byte FC2, map, rotation and reply rows, and
        // 4-byte ids and weights (a member's routes start at any row).
        for (buffer, align) in [(sources.fc2, 16), (sources.svh, 16), (sources.expert_map, 16), (ids, 4),
            (weights, 4), (output, 16)] {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % align == 0
                && buffer.device_id == sources.fc2.device_id,
                "fused EXL3 reply buffer contract mismatch");
        }
        // SAFETY: caller retains every operand through the unit fence; runtime
        // counts bound the exact resident svh and expert-map allocations.
        unsafe { program.launch(&[sources.fc2.ptr, output.ptr, weights.ptr,
                ids.ptr, sources.expert_map.ptr, sources.svh.ptr],
            &[Scalar::I32(i32::try_from(local_experts)?),
                Scalar::I32(i32::try_from(sources.expert_map.bytes / 4)?),
                Scalar::I32(i32::try_from(rows)?)], stream) }
    }
}

/// Native source reduction and wire conversion share one launch. Programs are
/// bound before any request or graph capture and retained by the worker.
pub struct NativeReply<'a> {
    fp8: Option<BoundProgram<'a>>,
    nvfp4: Option<BoundProgram<'a>>,
}
impl<'a> NativeReply<'a> {
    pub fn load(library: &'a NativeLibrary) -> Result<Self> {
        let programs = library.programs()?;
        let hidden = cuteafd_core::expert_geometry().hidden;
        let program = |format| programs.reply_bound(
            &format!("expert_reply_native_h{hidden}_{format}"), &["source", "out"], reply_format(format));
        Ok(Self { fp8: program(1)?, nvfp4: program(2)? })
    }

    /// Whether this worker can write `dtype` replies (the producer was admitted).
    pub fn produces(&self, dtype: ExpertV2Dtype) -> bool {
        match dtype {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 => self.fp8.is_some(),
            ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => self.nvfp4.is_some(),
            _ => false,
        }
    }

    /// Reduce `rows` whole combined rows of `source` into `dtype` reply rows.
    /// A merged wave's member passes its own rows of the wave's route plane.
    ///
    /// # Safety
    /// Source is the native kernel's token or token-major route plane; source,
    /// destination and this program remain live through the owner unit fence.
    pub unsafe fn launch(&self, dtype: ExpertV2Dtype,
        kind: cuteafd_ffi::V41ExpertOutputKind, source: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, rows: usize, stream: *mut c_void) -> Result<()> {
        let program = match dtype {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 => &self.fp8,
            ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => &self.nvfp4,
            _ => anyhow::bail!("native fused reply requires a compressed combined reply"),
        };
        let program = program.as_ref().context("compressed native reply producer was not admitted")?;
        let geometry = cuteafd_core::expert_geometry();
        let (source_kind, routes, element_bytes) = match kind {
            cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens => (0, 1, 4),
            cuteafd_ffi::V41ExpertOutputKind::Fp32Routes => (1, geometry.topk as usize, 4),
            cuteafd_ffi::V41ExpertOutputKind::Bf16Routes => (2, geometry.topk as usize, 2),
        };
        ensure!(rows > 0, "native fused reply requires whole combined rows");
        let source_bytes = rows.checked_mul(geometry.hidden as usize)
            .and_then(|n| n.checked_mul(routes)).and_then(|n| n.checked_mul(element_bytes))
            .context("native reply source extent overflow")?;
        let output_bytes = rows.checked_mul(dtype.row_bytes(geometry.hidden as usize)?)
            .context("native reply output extent overflow")?;
        ensure!(source.bytes >= source_bytes && output.bytes >= output_bytes,
            "native fused reply extent mismatch");
        for buffer in [source, output] {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 16 == 0
                && buffer.device_id == source.device_id,
                "native fused reply buffer contract mismatch");
        }
        // SAFETY: caller retains the native plane and exclusive reply slot until
        // completion; checked dimensions bound all reads and writes.
        unsafe { program.launch(&[source.ptr, output.ptr],
            &[Scalar::I32(i32::try_from(rows)?), Scalar::I32(i32::try_from(geometry.topk)?),
                Scalar::I32(source_kind)], stream) }
    }
}

/// Shared FP8/MXFP4/NVFP4 producer epilogue over the original BF16 route plane.
#[derive(Default)]
pub struct Fp8Reply<'a> { programs: [Option<BoundProgram<'a>>; 4] }
impl<'a> Fp8Reply<'a> {
    pub fn load(library: &'a NativeLibrary) -> Result<Self> {
        let programs = library.programs()?;
        let geometry = cuteafd_core::expert_geometry();
        let bind = |format, segmented| programs.reply_bound(&format!("expert_reply_fp8_h{}_k{}_{format}{}",
            geometry.hidden, geometry.topk, if segmented { "_segmented" } else { "" }),
            &["y", "pair_pos", "weights", "out"], reply_format(format));
        Ok(Self { programs: [bind(1, false)?, bind(2, false)?, bind(1, true)?, bind(2, true)?] })
    }

    /// # Safety
    /// The owner retains sources/routes and every addressed output row until its
    /// unit fences. Descriptor copies precede this launch on the same stream.
    pub unsafe fn launch(&self, dtype: ExpertV2Dtype, sources: (CuteafdDeviceBuffer, CuteafdDeviceBuffer),
        weights: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, rows: usize, segmented: bool,
        stream: *mut c_void) -> Result<()> {
        let (index, stride) = match dtype {
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 => (0, cuteafd_core::expert_geometry().hidden as usize * 33 / 32),
            ExpertV2Dtype::Nvfp4E2m1Fp8E4m3 => (1, cuteafd_core::expert_geometry().hidden as usize * 9 / 16),
            _ => anyhow::bail!("FP8 fused reply requires compressed output"),
        };
        let routes = rows.checked_mul(cuteafd_core::expert_geometry().topk as usize)
            .and_then(|n| n.checked_mul(4)).context("FP8 reply routes overflow")?;
        ensure!(rows > 0 && sources.1.bytes >= routes && weights.bytes >= routes
            && output.bytes >= rows.checked_mul(if segmented { 8 } else { stride }).context("FP8 reply extent overflow")?,
            "FP8 fused reply extent mismatch");
        for buffer in [sources.0, sources.1, weights, output] {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 4 == 0
                && buffer.device_id == sources.0.device_id, "FP8 fused reply buffer mismatch");
        }
        // SAFETY: checked extents plus caller's retained row addresses and route-plane contract.
        unsafe { self.programs[index + if segmented { 2 } else { 0 }].as_ref()
            .context("compressed FP8 reply producer was not admitted")?.launch(
            &[sources.0.ptr, sources.1.ptr, weights.ptr, output.ptr], &[Scalar::I32(rows.try_into()?)], stream) }
    }
}

fn reply_format(format: usize) -> cuteafd_core::SparkReplyFormat {
    if format == 1 { cuteafd_core::SparkReplyFormat::Fp8 } else { cuteafd_core::SparkReplyFormat::Nvfp4 }
}

pub fn validate_exports(programs: &cuteafd_ffi::programs::Programs<'_>, kind: &str) -> Result<()> {
    let geometry = cuteafd_core::expert_geometry();
    admit_producers(cuteafd_core::spark_reply::requested(), kind, geometry.hidden, geometry.topk,
        |name| programs.contains(name))
}

fn admit_producers(requested: cuteafd_core::spark_reply::SparkReplyFormats, kind: &str,
    hidden: u32, topk: u32, present: impl Fn(&str) -> bool) -> Result<()> {
    // Muse's historical per-expert regions are not combined replies. Their
    // BF16/FP8/NVFP4 epilogues remain required in development as well as release.
    if kind == "partial" {
        for name in ["expert_partial_bf16", "expert_partial_nvfp4", "expert_partial_fp8"] {
            ensure!(present(name), "missing partial Spark reply export {name}");
        }
        return Ok(());
    }
    for format in [1, 2] {
        let codec = reply_format(format);
        if requested.prefill != Some(codec) && requested.decode != Some(codec) { continue; }
        let names = match kind {
            "exlr8" | "exlr8_glmf" => vec![format!("{kind}_a16_serving_core"),
                format!("{kind}_reply_{format}"), format!("{kind}_a16_grouped_reply{format}"),
                format!("{kind}_a8_grouped_reply{format}"), format!("{kind}_a16_grouped64_reply{format}")],
            "fp8" => ["", "_segmented"].map(|suffix| format!("expert_reply_fp8_h{hidden}_k{topk}_{format}{suffix}")).to_vec(),
            "exl3" => vec![format!("expert_reply_exl3_h{hidden}_k{topk}_{format}")],
            _ => vec![format!("expert_reply_native_h{hidden}_{format}")],
        };
        for name in names { cuteafd_ffi::programs::require_reply_export(&name, present(&name))?; }
    }
    Ok(())
}

/// Combined replies on the host, for the tests of the programs that write them (a Spark) and add them (the card).
#[cfg(test)]
pub(crate) mod host {
    use crate::shared::fp8_quant::{e4m3, e4m3_value, pow2_scale};
    use cuteafd_core::SparkReplyFormat::{self, Bf16, Fp8, Nvfp4};

    const GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

    /// The nearest BF16, ties to even.
    pub fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
    }

    fn widen(bits: u16) -> f32 { f32::from_bits(u32::from(bits) << 16) }

    /// `rows` of `hidden` values, each rounded to BF16 as `expert_reply_reduce` does.
    pub fn decode(format: SparkReplyFormat, wire: &[u8], hidden: usize) -> Vec<f32> {
        wire.chunks_exact(format.row_bytes(hidden).unwrap()).flat_map(|row| (0..hidden).map(move |at| match format {
            Bf16 => widen(u16::from_le_bytes([row[2 * at], row[2 * at + 1]])),
            Fp8 => {
                let code = row[hidden + at / 32];
                let scale = if code == 0 { 2f32.powi(-127) } else { f32::from_bits(u32::from(code) << 23) };
                widen(bf16(e4m3_value(row[at]) * scale))
            }
            Nvfp4 => {
                let code = row[at / 2] >> (at % 2 * 4) & 15;
                let value = GRID[usize::from(code & 7)] * e4m3_value(row[hidden / 2 + at / 16]);
                widen(bf16(if code & 8 == 0 { value } else { -value }))
            }
            _ => panic!("a combined reply has no format {format}"),
        })).collect()
    }

    /// What `format` keeps of `values`, with the scales `expert_reply_quantize` takes.
    pub fn encode(format: SparkReplyFormat, values: &[f32], hidden: usize) -> Vec<u8> {
        let amax = |block: &[f32]| block.iter().fold(0f32, |most, v| most.max(v.abs()));
        values.chunks_exact(hidden).flat_map(|row| match format {
            Bf16 => row.iter().flat_map(|&v| bf16(v).to_le_bytes()).collect::<Vec<u8>>(),
            Fp8 => {
                let scales: Vec<f32> = row.chunks_exact(32).map(|block| pow2_scale(amax(block))).collect();
                row.iter().enumerate().map(|(at, &v)| e4m3(v / scales[at / 32]))
                    .chain(scales.iter().map(|scale| (scale.to_bits() >> 23) as u8)).collect()
            }
            Nvfp4 => {
                let scales: Vec<u8> = row.chunks_exact(16).map(|block| match amax(block) {
                    0.0 => 0,
                    most => e4m3(most / 6.0).max(1),
                }).collect();
                let code = |at: usize| {
                    if scales[at / 16] == 0 { return 0; }
                    let value = row[at] / e4m3_value(scales[at / 16]);
                    let distance = |code: usize| (GRID[code] - value.abs().min(6.0)).abs();
                    // Ties go to the even code.
                    let best = (0..8).min_by(|&a, &b| distance(a).total_cmp(&distance(b)).then((a % 2).cmp(&(b % 2)))).unwrap();
                    best as u8 | u8::from(value.is_sign_negative()) << 3
                };
                (0..hidden / 2).map(|pair| code(2 * pair) | code(2 * pair + 1) << 4).chain(scales.iter().copied()).collect()
            }
            _ => panic!("a combined reply has no format {format}"),
        }).collect()
    }

    /// The ranks' replies added in order, as `expert_reply_reduce` adds them before it rounds to BF16.
    pub fn sum(format: SparkReplyFormat, ranks: &[Vec<u8>], hidden: usize) -> Vec<f32> {
        let mut ranks = ranks.iter().map(|wire| decode(format, wire, hidden));
        let mut sum = ranks.next().unwrap();
        for rank in ranks { for (sum, v) in sum.iter_mut().zip(rank) { *sum += v; } }
        sum
    }

    #[test]
    fn the_host_codec_keeps_what_its_formats_can_hold() {
        // Exact values survive; a block's largest value sets its scale, and no other row's.
        let mut row = vec![0f32; 64];
        for (at, v) in row.iter_mut().enumerate().take(32) { *v = GRID[at % 8] * if at % 3 == 0 { -1.0 } else { 1.0 }; }
        for format in [Bf16, Fp8, Nvfp4] {
            let large: Vec<f32> = row.iter().map(|v| v * 64.0).collect();
            let both = [row.clone(), large.clone()].concat();
            let wire = encode(format, &both, 64);
            assert_eq!(wire.len(), 2 * format.row_bytes(64).unwrap());
            assert_eq!(decode(format, &wire, 64), both, "{format}");
            assert_eq!(wire[..wire.len() / 2], encode(format, &row, 64)[..]);
            assert_eq!(sum(format, &[wire.clone(), wire], 64), both.iter().map(|v| 2.0 * v).collect::<Vec<_>>());
        }
        // NVFP4's scale ends at 448: larger values stop at 2688. FP8 has a scale for every size.
        assert_eq!(decode(Nvfp4, &encode(Nvfp4, &[6144.0; 64], 64), 64), [2688.0; 64]);
        assert_eq!(decode(Fp8, &encode(Fp8, &[6144.0; 64], 64), 64), [6144.0; 64]);
        assert_eq!([1.0f32, 1.00390625, 1.01171875, -2.5].map(bf16), [0x3f80, 0x3f80, 0x3f82, 0xc020]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{SparkReplyFormat as F, spark_reply::SparkReplyFormats};

    #[test]
    fn development_preserves_muse_partial_default_but_refuses_explicit_combined_compression() {
        use cuteafd_loader_muse_spark::{families::muse_spark::replies::Cutoff, families::muse_spark::replies::PartialFormat};
        let development = ["expert_partial_bf16", "expert_partial_nvfp4", "expert_partial_fp8",
            "expert_reply_quantize", "expert_reply_dequantize", "expert_reply_stage", "expert_reply_reduce"];
        let present = |name: &str| development.contains(&name);
        let omitted = SparkReplyFormats::default();
        let cutoff = Cutoff::with_formats(64, 64, omitted).unwrap();
        assert_eq!(cutoff.phase_format(64, true), PartialFormat::Bf16);
        assert_eq!(cutoff.phase_format(65, true), PartialFormat::Nvfp4);
        assert!(admit_producers(omitted, "partial", 4096, 8, present).is_ok());
        assert!(admit_producers(omitted, "exl3", 4096, 8, present).is_ok());
        for codec in [F::Fp8, F::Nvfp4] {
            for formats in [SparkReplyFormats { prefill: Some(codec), decode: None },
                SparkReplyFormats { prefill: None, decode: Some(codec) }] {
                assert!(admit_producers(formats, "partial", 4096, 8, present).is_ok());
                let error = admit_producers(formats, "exl3", 4096, 8, present).unwrap_err();
                assert!(error.downcast_ref::<cuteafd_ffi::programs::MissingReplyExport>().is_some());
                assert!(error.to_string().contains("expert_reply_exl3_h4096_k8_"));
                assert!(error.to_string().contains("release builds include"));
            }
        }
        assert!(admit_producers(omitted, "partial", 4096, 8,
            |name| present(name) && name != "expert_partial_bf16").is_err());
    }
}
