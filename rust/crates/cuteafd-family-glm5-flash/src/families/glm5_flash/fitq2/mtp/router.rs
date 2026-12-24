//! GLM's sigmoid top-k and the FP8 K32 input consumed by whole RTX experts.
use super::*;
use crate::shared::launch_grid::Fp8QuantizeGrid;
use cuteafd_ffi::programs::{Program, Scalar};

/// Logits retire at selection. Wire rows can overwrite them on this stream,
/// while the two route tables remain live for the expert bank.
struct Layout {
    logits: usize,
    wire: usize,
    routes: usize,
    bytes: usize,
}

impl Layout {
    fn new(rows: usize, hidden: usize, experts: usize, topk: usize) -> Result<Self> {
        ensure!(
            rows > 0 && hidden > 0 && hidden.is_multiple_of(32) && (1..=experts).contains(&topk),
            "invalid MTP routing geometry"
        );
        let words = rows.checked_mul(4).context("MTP route rows overflow")?;
        let logits = words.checked_mul(experts).context("MTP logits overflow")?;
        let routes = words.checked_mul(topk).context("MTP routes overflow")?;
        let wire = hidden
            .checked_add(hidden / 32)
            .and_then(|pitch| pitch.checked_mul(rows))
            .context("MTP wire overflow")?;
        let bytes = logits
            .max(wire)
            .checked_next_multiple_of(4)
            .context("MTP wire alignment overflow")?
            .checked_add(routes)
            .and_then(|n| n.checked_add(routes))
            .context("MTP router scratch overflow")?;
        Ok(Self {
            logits,
            wire,
            routes,
            bytes,
        })
    }

    fn views(&self, buffer: Buffer) -> Result<[Buffer; 4]> {
        let weights = self.bytes - self.routes;
        Ok([
            view(buffer, 0, self.logits)?,
            view(buffer, 0, self.wire)?,
            view(buffer, weights - self.routes, self.routes)?,
            view(buffer, weights, self.routes)?,
        ])
    }
}

pub(super) struct Router<'a> {
    scores: Program<'a>,
    quant: Program<'a>,
    grid: Fp8QuantizeGrid,
    experts: usize,
    topk: usize,
    scale: f32,
    pub(super) bytes: usize,
}

impl<'a> Router<'a> {
    pub(super) fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        cfg: &GlmNextConfig,
        rows: usize,
    ) -> Result<Self> {
        crate::shared::experts::service::glmf_fitq2::validate_geometry(cfg)?;
        let scale = cfg.routed_scale as f32;
        ensure!(scale.is_finite() && scale > 0., "invalid MTP routed scale");
        let layout = Layout::new(rows, cfg.hidden, cfg.experts, cfg.topk)?;
        device.run(|| {
            let scores = programs.program("glmf_router_scores", &["x", "w", "logits"])?;
            let spec = scores.spec();
            let g = &spec.geometry;
            ensure!(
                spec.capacity_rows as usize >= rows
                    && spec.scalar_kinds == [b'i']
                    && g["hidden"] == cfg.hidden
                    && g["experts"] == cfg.experts
                    && g["top_k"] == cfg.topk
                    && g["exact_row_cap"]
                        .as_u64()
                        .is_some_and(|n| n >= rows as u64),
                "incompatible MTP router scores"
            );
            let quant = programs.program(
                "glmf_expert_input_quant",
                &[
                    "source_ptr",
                    "values_ptr",
                    "scale_rows_ptr",
                    "scale_mma_ptr",
                ],
            )?;
            let spec = quant.spec();
            let g = &spec.geometry;
            ensure!(
                spec.capacity_rows as usize >= rows
                    && spec.scalar_kinds == [b'i', b'i']
                    && g["hidden"] == cfg.hidden
                    && g["row_bytes"] == layout.wire / rows
                    && g["amax_floor"].as_f64() == Some(1e-4)
                    && g["exact_row_cap"]
                        .as_u64()
                        .is_some_and(|n| n >= rows as u64),
                "incompatible MTP expert input quantization"
            );
            Ok(Self {
                scores,
                quant,
                grid: Fp8QuantizeGrid::new(device.library.sm_count()?, None)?,
                experts: cfg.experts,
                topk: cfg.topk,
                scale,
                bytes: layout.bytes,
            })
        })
    }

    // Caller runs inside the device guard, after shared down_proj retires scratch.
    pub(super) fn launch(
        &self,
        stream: &Stream<'a>,
        w: &InputWeights<'_, 'a>,
        rows: usize,
        x: Buffer,
        scratch: Buffer,
        unused_mma: Buffer,
    ) -> Result<[Buffer; 3]> {
        let layout = Layout::new(rows, w.hidden, self.experts, self.topk)?;
        ensure!(layout.bytes <= self.bytes, "MTP routing capacity exceeded");
        let [logits, wire, ids, weights] = layout.views(scratch)?;
        let count = Scalar::I32(rows.try_into()?);
        let grid = Scalar::I32(self.grid.blocks(rows, w.hidden).try_into()?);
        // SAFETY: mounted BF16 gate and F32 bias match the checked program and
        // normalized rows. Selection consumes all logits before quantization
        // overwrites them. The K32 scales follow each row's H payload bytes.
        unsafe {
            self.scores.launch(
                &[x.ptr, w.gate.buffer.ptr, logits.ptr],
                &[count],
                stream.raw,
            )?;
            stream.device.library.router_select(
                logits.ptr,
                w.bias.buffer.ptr,
                std::ptr::null(),
                std::ptr::null(),
                ids.ptr,
                weights.ptr,
                rows,
                self.experts,
                self.topk,
                self.scale,
                true,
                stream.raw,
            )?;
            self.quant.launch(
                &[
                    x.ptr,
                    wire.ptr,
                    wire.ptr.cast::<u8>().add(w.hidden).cast(),
                    unused_mma.ptr,
                ],
                &[count, grid],
                stream.raw,
            )?;
        }
        Ok([wire, ids, weights])
    }
}

#[cfg(test)]
pub(super) fn check_views(scratch: Buffer, cfg: &GlmNextConfig) -> Result<()> {
    assert!(Layout::new(usize::MAX, cfg.hidden, cfg.experts, cfg.topk).is_err());
    assert!(Layout::new(1, usize::MAX - 31, cfg.experts, cfg.topk).is_err());
    assert!(Layout::new(1, cfg.hidden, usize::MAX / 4, cfg.topk).is_err());
    assert!(Layout::new(1, cfg.hidden, cfg.experts, cfg.experts + 1).is_err());
    for rows in [1, 3] {
        let layout = Layout::new(rows, cfg.hidden, cfg.experts, cfg.topk)?;
        let [logits, wire, ids, weights] = layout.views(scratch)?;
        assert_eq!(logits.ptr, wire.ptr);
        assert_eq!(logits.bytes, rows * cfg.experts * 4);
        assert_eq!(wire.bytes, rows * (cfg.hidden + cfg.hidden / 32));
        assert_eq!(ids.bytes, rows * cfg.topk * 4);
        assert_eq!(weights.bytes, ids.bytes);
        assert!(wire.ptr as usize + wire.bytes.max(logits.bytes) <= ids.ptr as usize);
        assert_eq!(ids.ptr as usize + ids.bytes, weights.ptr as usize);
        assert_eq!(
            weights.ptr as usize + weights.bytes,
            scratch.ptr as usize + layout.bytes
        );
        assert!(layout.views(view(scratch, 0, layout.bytes - 1)?).is_err());
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn replay_bytes(cfg: &GlmNextConfig, rows: usize) -> Result<usize> {
    Ok(Layout::new(rows, cfg.hidden, cfg.experts, cfg.topk)?.bytes)
}
