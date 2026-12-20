//! Native HCA, mHC and latent-MoE producers shared by target layers and bundled draft stages.
use super::projections::ProjectionScratch;
use super::{StepPhase, forward::{FfnBuffers, HcaOutput, view}, native::NativeTarget, projections::RankProjections};
use crate::shared::{memory::device::{Device, Stream}};
use anyhow::{Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ernie55_flash::ErnieTargetOps, programs::{BoundProgram, Programs}};

pub(super) fn load_query<'a>(device: Device<'a>, programs: &Programs<'a>, ranks: usize, rows: usize) -> Result<BoundProgram<'a>> {
    let contract = cuteafd_loader_ernie55_flash::families::ernie55_flash::programs::hca_query_contract(ranks)?;
    contract.validate(programs.spec(&contract.name)?, rows, 0)?;
    device.run(|| programs.bound(&contract.name, contract.pointers))
}

/// Where local output group `local` reads its 4096 input columns and writes
/// its 1024 output columns. With one row both are already contiguous inside
/// `mixed` and `grouped`, so the group projects in place; with more rows the
/// columns are strided and go through the `group_in`/`group_out` scratch.
struct GroupViews {
    input: Buffer,
    output: Buffer,
    strided: bool,
}

fn group_views(rows: usize, count: usize, local: usize, b: &HcaOutput) -> Result<GroupViews> {
    ensure!(rows > 0 && local < count, "ERNIE HCA group view");
    if rows == 1 {
        return Ok(GroupViews {
            input: Buffer { bytes: 4096 * 2, ..view(b.mixed, local * 4096 * 2)? },
            output: Buffer { bytes: 1024 * 2, ..view(b.grouped, local * 1024 * 2)? },
            strided: false,
        });
    }
    Ok(GroupViews { input: b.group_in, output: b.group_out, strided: true })
}

/// The grouped HCA output projection: each local group's columns of `mixed`
/// projected into its columns of `grouped`. `copy(dst, dst_pitch, src,
/// src_pitch, width)` is a 2-D copy over all rows; `project(local, input,
/// output)` projects that group's contiguous rows. A single row needs no copy.
fn grouped_projection(rows: usize, count: usize, b: &HcaOutput,
    mut copy: impl FnMut(Buffer, usize, Buffer, usize, usize) -> Result<()>,
    mut project: impl FnMut(usize, Buffer, Buffer) -> Result<()>) -> Result<()> {
    for local in 0..count {
        let views = group_views(rows, count, local, b)?;
        if views.strided {
            copy(b.group_in, 8192, view(b.mixed, local * 8192)?, count * 8192, 8192)?;
        }
        project(local, views.input, views.output)?;
        if views.strided {
            copy(view(b.grouped, local * 2048)?, count * 2048, b.group_out, 2048, 2048)?;
        }
    }
    Ok(())
}

pub(super) fn mhc_weight_keys(namespace: &str, layer: usize, ffn: bool) -> (String, String) {
    let tag = if ffn {
        "mlp_hyper_connection"
    } else {
        "self_attention_hyper_connection"
    };
    let norm = if ffn {
        "post_attention_layernorm"
    } else {
        "input_layernorm"
    };
    (format!("{namespace}.{layer}.{tag}"), format!("{namespace}.{layer}.{norm}.weight"))
}

/// Live-row target-only query/rowwise binding. dSpark keeps the ordinary
/// path and never inherits target metadata; draft graph qualification is separate.
pub(super) struct LiveBlock<'a> {
    query: super::programs::LivePrograms<'a>,
    rowwise: std::cell::RefCell<Option<cuteafd_ffi::ernie55_flash::ErnieTargetOpsLive<'a>>>,
    header: std::cell::Cell<Option<Buffer>>,
}

impl<'a> LiveBlock<'a> {
    pub(super) fn new() -> Self {
        Self { query: super::programs::LivePrograms::new(), rowwise: Default::default(),
            header: std::cell::Cell::new(None) }
    }

    pub(super) fn missing_live(&self, programs: &Programs<'a>, ranks: usize) -> Vec<String> {
        let mut missing = match cuteafd_loader_ernie55_flash::families::ernie55_flash::programs::hca_query_contract(ranks) {
            Ok(contract) => super::programs::missing_live_variants(programs, [contract.name.as_str()]),
            Err(e) => vec![format!("ERNIE HCA query: {e:#}")],
        };
        if let Err(e) = programs.library().ernie_target_ops_live() {
            missing.push(format!("ERNIE native live rowwise ABI: {e:#}"));
        }
        missing
    }

    pub(super) fn bind(&self, programs: &Programs<'a>, ranks: usize) -> Result<()> {
        let contract = cuteafd_loader_ernie55_flash::families::ernie55_flash::programs::hca_query_contract(ranks)?;
        self.query.bind(programs, [contract.name.as_str()])?;
        *self.rowwise.borrow_mut() = Some(programs.library().ernie_target_ops_live()?);
        Ok(())
    }

    /// # Safety
    /// Header is a persistent device owner and uploaded before this launch.
    pub(super) unsafe fn scoped<T>(&self, header: Buffer, work: impl FnOnce() -> Result<T>) -> Result<T> {
        ensure!(self.header.get().is_none() && self.rowwise.borrow().is_some(),
            "ERNIE live block scope not admitted");
        struct Reset<'b>(&'b std::cell::Cell<Option<Buffer>>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) { self.0.set(None); }
        }
        self.header.set(Some(header));
        let _reset = Reset(&self.header);
        unsafe { self.query.scoped(header.ptr.cast::<u32>().cast_const(), work) }
    }
}

pub(super) struct BlockOps<'r, 'a> {
    pub weights: &'r RankProjections<'a>,
    pub native: &'r NativeTarget<'a>,
    pub device: Device<'a>,
    pub rowwise: &'r ErnieTargetOps<'a>,
    pub live: Option<&'r LiveBlock<'a>>,
    pub query: &'r BoundProgram<'a>,
    pub rank: usize,
    pub ranks: usize,
    pub rows: usize,
    pub phase: StepPhase,
    pub namespace: &'static str,
}
impl BlockOps<'_, '_> {
    /// # Safety
    /// Positions are within the supplied phase table and all rank-local planes are live on the stream.
    pub unsafe fn query(&self, layer: usize, rows: usize, context: usize, x: Buffer, down: Buffer,
        latent: Buffer, raw: Buffer, output: Buffer, positions: Buffer, phase: Buffer,
        scratch: Option<&ProjectionScratch<'_>>, stream: &Stream<'_>) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.rows
                && [x, down, latent, raw, output, positions, phase].iter().all(|b| b.device_id == self.device.id)
                && stream.device.id == self.device.id && x.bytes >= rows * 4096 * 2
                && down.bytes >= rows * 1024 * 2 && latent.bytes >= rows * 1024 * 2
                && raw.bytes >= rows * (64 / self.ranks) * 512 * 2
                && positions.bytes >= rows * 4 && phase.bytes >= context * 64 * 4
                && output.bytes >= rows * (64 / self.ranks) * 512 * 2,
            "ERNIE HCA query extent or device"
        );
        let a = format!("{}.{layer}.self_attn", self.namespace);
        let norm = self.weights.tensor(&format!("{a}.q_layernorm.weight"))?;
        ensure!(
            self.weights
                .layout(&format!("{a}.linear_q_down_proj"))?
                .shape
                == [1024, 4096],
            "HCA query down shape"
        );
        self.device.run(|| unsafe {
            self.weights.project(
                &format!("{a}.linear_q_down_proj"),
                rows,
                self.phase,
                x,
                down,
                scratch,
                stream,
            )?;
            self.device.library.cuda_ds4_rmsnorm_bf16_rne_async(
                down,
                norm,
                latent,
                rows as i32,
                1024,
                1e-6,
                stream.raw,
            )?;
            self.weights.project(
                &format!("{a}.linear_q_up_proj"),
                rows,
                self.phase,
                latent,
                raw,
                scratch,
                stream,
            )?;
            let operands = [raw.ptr, positions.ptr, phase.ptr, output.ptr];
            let scalars = [cuteafd_ffi::programs::Scalar::I32(i32::try_from(rows)?)];
            if let Some(live) = self.live {
                let name = format!("ernie55_hca_query_h{}", 64 / self.ranks);
                live.query.launch(&name, self.query, &operands, &scalars, stream.raw)?;
            } else {
                self.query.launch(&operands, &scalars, stream.raw)?;
            }
            Ok(())
        })
    }
    fn mhc_weight_keys(&self, layer: usize, ffn: bool) -> (String, String) {
        mhc_weight_keys(self.namespace, layer, ffn)
    }

    /// # Safety
    /// Caller retains admitted mHC buffers. Alpha weights are packed in the
    /// exact E2 order during arena loading, not recomputed per row.
    pub unsafe fn mhc_pre(
        &self,
        layer: usize,
        ffn: bool,
        rows: usize,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        y: Buffer,
        scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let (p, norm) = self.mhc_weight_keys(layer, ffn);
        self.device.run(|| unsafe {
            self.native.mhc_pre(
                [
                    residual,
                    self.weights.tensor(&format!("{p}.mapping_proj.weight"))?,
                    self.weights.tensor(&format!("{p}.scale"))?,
                    self.weights.tensor(&format!("{p}.bias"))?,
                    self.weights.tensor(&norm)?,
                    post,
                    comb,
                    y,
                    scratch,
                ],
                rows,
                stream,
            )
        })
    }

    /// Fused post-mix of a sublayer update into `residual -> out` plus next
    /// sublayer mHC-pre/RMSNorm into `(post, comb, y)`, updating `post`/`comb`
    /// in place.
    ///
    /// # Safety
    /// `residual` and `out` must be disjoint; all buffers and stream remain
    /// live through execution or graph replay.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mhc_post_pre(
        &self,
        layer: usize,
        ffn: bool,
        rows: usize,
        x: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        y: Buffer,
        scratch: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let (p, norm) = self.mhc_weight_keys(layer, ffn);
        self.device.run(|| unsafe {
            self.native.mhc_post_pre(
                [
                    x,
                    residual,
                    post,
                    comb,
                    self.weights.tensor(&format!("{p}.mapping_proj.weight"))?,
                    self.weights.tensor(&format!("{p}.scale"))?,
                    self.weights.tensor(&format!("{p}.bias"))?,
                    self.weights.tensor(&norm)?,
                    out,
                    post,
                    comb,
                    y,
                    scratch,
                ],
                rows,
                stream,
            )
        })
    }

    /// # Safety
    /// Ordinary complete output, not a partial rank output. The existing E2
    /// post mixer owns the residual combination arithmetic.
    pub unsafe fn mhc_post(
        &self,
        rows: usize,
        x: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        self.device.run(|| unsafe {
            self.native
                .mhc_post([x, residual, post, comb, out], rows, stream)
        })
    }

    /// # Safety
    /// The E2 low-rank output is F32 and remains owned through the TP2 meet.
    pub unsafe fn hca_vha_partial(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let u = self
            .weights
            .tensor(&format!("{namespace}.{layer}.self_attn.vha_postmix_U"))?;
        self.device
            .run(|| unsafe { self.native.vha_partial(false, o, u, z, rows, stream) })
    }

    /// # Safety
    /// `z` is complete across all heads, with phase and position views retained.
    pub unsafe fn hca_vha_apply(
        &self,
        layer: usize,
        rows: usize,
        o: Buffer,
        z: Buffer,
        positions: Buffer,
        phase: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let v = self
            .weights
            .tensor(&format!("{namespace}.{layer}.self_attn.vha_postmix_V"))?;
        self.device.run(|| unsafe {
            self.native
                .hca_vha_apply([o, v, z, positions, phase, out], rows, stream)
        })
    }

    /// # Safety
    /// `mixed` is the E2 HCA apply result with the complete FP32 VHA meet.
    /// Group planes are independent, nonaliasing scratch; input/output rows
    /// and lane storage survive until this stream drains.
    pub unsafe fn hca_output(
        &self,
        layer: usize,
        rows: usize,
        b: &HcaOutput,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let a = format!("{namespace}.{layer}.self_attn");
        let count = 8 / self.ranks;
        ensure!(
            rows > 0
                && rows <= 4096
                && stream.device.id == self.device.id
                && b.mixed.bytes >= rows * count * 4096 * 2
                && b.group_in.bytes >= rows * 4096 * 2
                && b.group_out.bytes >= rows * 1024 * 2
                && b.grouped.bytes >= rows * count * 1024 * 2,
            "ERNIE HCA group views"
        );
        self.device.run(|| unsafe {
            grouped_projection(rows, count, b,
                // SAFETY: retained strided views on this stream (caller contract).
                |dst, dst_pitch, src, src_pitch, width| self.device.library.copy_d2d_2d_async(
                    dst, dst_pitch, src, src_pitch, width, rows, stream.raw),
                |local, input, output| {
                    let g = self.rank * count + local;
                    let stem = format!("{a}.linear_o_group_proj.groups.{g}");
                    ensure!(
                        self.weights.layout(&stem)?.shape == [1024, 4096],
                        "HCA group geometry"
                    );
                    self.weights.project(&stem, rows, self.phase, input, output, scratch, stream)
                })?;
            self.weights.project(
                &format!("{a}.gate_proj"),
                rows,
                self.phase,
                b.q_latent,
                b.gate_logits,
                scratch,
                stream,
            )?;
            self.native
                .output_gate(false, [b.grouped, b.gate_logits, b.gated], rows, stream)?;
            self.weights.project(
                &format!("{a}.o_proj"),
                rows,
                self.phase,
                b.gated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// Scratch is lane-local and all views are retained; TP2 downstream
    /// completes the F32 partial and applies one egress before residual use.
    pub unsafe fn ffn(
        &self,
        layer: usize,
        shared: bool,
        rows: usize,
        x: Buffer,
        b: &FfnBuffers,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let (base, gate, up, down) = if shared {
            (
                format!("{namespace}.{layer}.block_sparse_moe.shared_experts"),
                "w1",
                "w3",
                "w2",
            )
        } else {
            (
                format!("{namespace}.{layer}.mlp"),
                "gate_proj",
                "up_proj",
                "down_proj",
            )
        };
        let width = self.weights.layout(&format!("{base}.{gate}"))?.shape[0];
        self.device.run(|| unsafe {
            self.weights
                .project(&format!("{base}.{gate}"), rows, self.phase, x, b.gate, scratch, stream)?;
            self.weights
                .project(&format!("{base}.{up}"), rows, self.phase, x, b.up, scratch, stream)?;
            if let Some((live, header)) = self.live.and_then(|live| live.header.get().map(|h| (live, h))) {
                live.rowwise.borrow().as_ref().ok_or_else(|| anyhow::anyhow!("ERNIE missing live rowwise binding"))?
                    .situ(b.gate, b.up, b.activated, rows, width, header, stream.raw)?;
            } else {
                self.rowwise.situ(b.gate, b.up, b.activated, rows, width, stream.raw)?;
            }
            self.weights.project(
                &format!("{base}.{down}"),
                rows,
                self.phase,
                b.activated,
                b.output,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// The expert execution owner consumes the retained BF16 latent and route
    /// views. Routing weights are F32 and only the E2 router selects IDs.
    pub unsafe fn latent_route(
        &self,
        layer: usize,
        rows: usize,
        x: Buffer,
        latent: Buffer,
        ids: Buffer,
        probs: Buffer,
        router_scratch: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let p = format!("{namespace}.{layer}.block_sparse_moe");
        self.device.run(|| unsafe {
            self.native.router(
                [
                    x,
                    self.weights.tensor(&format!("{p}.gate.weight"))?,
                    self.weights.tensor(&format!("{p}.gate.weight_1"))?,
                    self.weights
                        .tensor(&format!("{p}.e_score_correction_bias"))?,
                    self.weights
                        .tensor(&format!("{p}.gate.routed_scaling_factor_param"))?,
                    ids,
                    probs,
                    router_scratch,
                ],
                rows,
                stream,
            )?;
            self.weights.project(
                &format!("{p}.fc1_latent_proj"),
                rows,
                self.phase,
                x,
                latent,
                scratch,
                stream,
            )
        })
    }

    /// # Safety
    /// Both outputs are complete (shared K-split egress and replicated latent
    /// expansion), and all residual/mixing views remain live on this stream.
    /// The fused kernel preserves the BF16 round at the expert-output join.
    pub unsafe fn moe_post(
        &self,
        rows: usize,
        routed: Buffer,
        shared: Buffer,
        residual: Buffer,
        post: Buffer,
        comb: Buffer,
        out: Buffer,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            rows <= self.rows && out.device_id == self.device.id && stream.device.id == self.device.id,
            "ERNIE MoE post geometry"
        );
        self.device.run(|| unsafe {
            if let Some((live, header)) = self.live.and_then(|live| live.header.get().map(|h| (live, h))) {
                live.rowwise.borrow().as_ref().ok_or_else(|| anyhow::anyhow!("ERNIE missing live rowwise binding"))?
                    .moe_post(routed, shared, residual, post, comb, out, rows, header, stream.raw)
            } else {
                self.rowwise.moe_post(routed, shared, residual, post, comb, out, rows, stream.raw)
            }
        })
    }

    /// # Safety
    /// `routed_sum` is the complete F32 weighted sum across workers/devices.
    /// In particular no rank-local `latent_norm` is allowed before the meet.
    pub unsafe fn latent_finish(
        &self,
        layer: usize,
        rows: usize,
        routed_sum: Buffer,
        normalized: Buffer,
        output: Buffer,
        scratch: Option<&ProjectionScratch<'_>>,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let namespace = self.namespace;
        let p = format!("{namespace}.{layer}.block_sparse_moe");
        let weight = self.weights.tensor(&format!("{p}.latent_norm.weight"))?;
        self.device.run(|| unsafe {
            if let Some((live, header)) = self.live.and_then(|live| live.header.get().map(|h| (live, h))) {
                live.rowwise.borrow().as_ref().ok_or_else(|| anyhow::anyhow!("ERNIE missing live rowwise binding"))?
                    .latent_norm(routed_sum, weight, normalized, rows, header, stream.raw)?;
            } else {
                self.rowwise.latent_norm(routed_sum, weight, normalized, rows, stream.raw)?;
            }
            self.weights.project(
                &format!("{p}.fc2_latent_proj"),
                rows,
                self.phase,
                normalized,
                output,
                scratch,
                stream,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mhc_weight_keys_match_target_and_draft_checkpoint_contract() {
        assert_eq!(
            mhc_weight_keys("model.layers", 0, false),
            (
                "model.layers.0.self_attention_hyper_connection".into(),
                "model.layers.0.input_layernorm.weight".into()
            )
        );
        assert_eq!(
            mhc_weight_keys("model.layers", 0, true),
            (
                "model.layers.0.mlp_hyper_connection".into(),
                "model.layers.0.post_attention_layernorm.weight".into()
            )
        );
        assert_eq!(
            mhc_weight_keys("model.mtp", 2, true),
            (
                "model.mtp.2.mlp_hyper_connection".into(),
                "model.mtp.2.post_attention_layernorm.weight".into()
            )
        );
    }

    fn host(words: &mut [u16]) -> Buffer {
        Buffer { ptr: words.as_mut_ptr().cast(), bytes: words.len() * 2, device_id: 0, flags: 0 }
    }

    /// Host stand-in for one group's projection: each output column mixes
    /// low, middle and high input columns of its row, depending on the group.
    fn project(group: usize, input: &[u16]) -> Vec<u16> {
        (0..1024).map(|j| input[j].wrapping_mul(2 * group as u16 + 1)
            ^ input[(j * 4 + 3 + group) % 4096].rotate_left(3) ^ input[4095 - j]).collect()
    }

    /// The grouped projection over host memory, through the same plan the
    /// device path takes, against the definition (per row and group).
    #[test]
    fn single_row_groups_project_in_place_and_match_the_strided_path() -> Result<()> {
        for (rows, count) in [(1, 4), (1, 8), (2, 4), (3, 8), (7, 4)] {
            let mut mixed = (0..rows * count * 4096).map(|i| (i * 2654435761usize >> 7) as u16).collect::<Vec<_>>();
            let mut grouped = vec![0xdeadu16; rows * count * 1024];
            let mut group_in = vec![0u16; rows * 4096];
            let mut group_out = vec![0u16; rows * 1024];
            let b = HcaOutput { mixed: host(&mut mixed), q_latent: Buffer::default(), group_in: host(&mut group_in),
                group_out: host(&mut group_out), grouped: host(&mut grouped), gate_logits: Buffer::default(),
                gated: Buffer::default(), output: Buffer::default() };
            let mut copies = 0;
            let mut seen = Vec::new();
            grouped_projection(rows, count, &b, |dst, dst_pitch, src, src_pitch, width| {
                copies += 1;
                assert!(dst.bytes >= (rows - 1) * dst_pitch + width && src.bytes >= (rows - 1) * src_pitch + width);
                for r in 0..rows {
                    // SAFETY: extents checked above; the host planes are disjoint.
                    unsafe { std::ptr::copy_nonoverlapping(src.ptr.cast::<u8>().add(r * src_pitch),
                        dst.ptr.cast::<u8>().add(r * dst_pitch), width) };
                }
                Ok(())
            }, |local, input, output| {
                assert!(input.bytes >= rows * 8192 && output.bytes >= rows * 2048);
                seen.push((local, input.ptr as usize, output.ptr as usize));
                // SAFETY: extents checked above; input and output never alias.
                let x = unsafe { std::slice::from_raw_parts(input.ptr.cast::<u16>(), rows * 4096) }.to_vec();
                let y = unsafe { std::slice::from_raw_parts_mut(output.ptr.cast::<u16>(), rows * 1024) };
                for r in 0..rows { y[r * 1024..(r + 1) * 1024].copy_from_slice(&project(local, &x[r * 4096..(r + 1) * 4096])); }
                Ok(())
            })?;
            assert_eq!(copies, if rows == 1 { 0 } else { 2 * count });
            if rows == 1 {
                // In place: group g reads mixed[g * 4096..] and writes grouped[g * 1024..].
                for &(local, input, output) in &seen {
                    assert_eq!(input, b.mixed.ptr as usize + local * 8192);
                    assert_eq!(output, b.grouped.ptr as usize + local * 2048);
                }
            }
            for r in 0..rows {
                for g in 0..count {
                    let row = &mixed[(r * count + g) * 4096..][..4096];
                    assert_eq!(grouped[(r * count + g) * 1024..][..1024], project(g, row)[..], "rows {rows} group {g} row {r}");
                }
            }
        }
        Ok(())
    }
}
