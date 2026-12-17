//! Shared SM120 adaptive fused MUL1 dense decode runtime (`W4A16FusedMul1Decode`, ABI v16).
//!
//! Manages the 64 KiB-aligned `x_rot` + `partial` scratch backing, the separate zero-initialized
//! non-aliased `counters` backing, and bounded `<= 128`-row kernel launches for non-V4.1 families.
use super::CoreWeights;
use crate::shared::memory::{
    device::{Allocation, Device},
    receipts::Inventory,
    Tag,
};
use crate::shared::prefix;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::mul1_dense::{
    programs_has_mul1_decode, FUSED_DECODE_SCRATCH_ALIGN,
};
use cuteafd_ffi::programs::{BoundProgram, Programs, Scalar};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::formats::mul1_routes::{FusedDecodeScratchPlan, Mul1DenseMatrix};
use cuteafd_loader_placement::formats::trellis_core::{MUL1_FIXED_OWNER, MUL1_SCRATCH_OWNER};
use std::ffi::c_void;

/// Two-owner device scratch for an SM120 fused MUL1 dense decode binding:
/// - `scratch` (`mul1_scratch`): 64 KiB-aligned `x_rot` (offset 0) + `partial` (64 KiB-aligned offset).
/// - `fixed` (`mul1_fixed`): separate zero-initialized non-aliased `counters`.
pub struct Mul1DecodeScratch<'a> {
    device: Device<'a>,
    plan: FusedDecodeScratchPlan,
    scratch: Allocation<'a>,
    fixed: Allocation<'a>,
}

impl<'a> Mul1DecodeScratch<'a> {
    pub fn allocate(
        device: Device<'a>,
        matrix: Mul1DenseMatrix,
        rows: usize,
        tag: Tag,
    ) -> Result<Self> {
        let plan = matrix.fused_decode_scratch_plan(rows)?;
        let scratch = Allocation::aligned_64k(device, plan.scratch_logical_bytes, tag)?;
        ensure!(
            scratch.buffer.ptr as usize % FUSED_DECODE_SCRATCH_ALIGN == 0,
            "fused MUL1 decode scratch base {:p} is not 64 KiB-aligned",
            scratch.buffer.ptr
        );
        let fixed = Allocation::new(device, plan.fixed_bytes, tag)?;
        // ABI v16: `counters_zero_on_create = true`; last arriving CTA self-resets counters to zero.
        let zeros = vec![0u8; plan.fixed_bytes];
        device.run(|| device.library.copy_h2d(fixed.buffer, &zeros))?;
        Ok(Self {
            device,
            plan,
            scratch,
            fixed,
        })
    }

    pub fn plan(&self) -> FusedDecodeScratchPlan {
        self.plan
    }

    pub fn device(&self) -> Device<'a> {
        self.device
    }

    pub fn x_rot_view(&self, bytes: usize) -> Result<Buffer> {
        ensure!(
            bytes <= self.plan.x_rot_bytes,
            "fused MUL1 x_rot view ({bytes} B) exceeds admitted {} B",
            self.plan.x_rot_bytes
        );
        prefix::view(self.scratch.buffer, self.plan.x_rot_offset, bytes)
    }

    pub fn partial_view(&self, bytes: usize) -> Result<Buffer> {
        ensure!(
            bytes <= self.plan.partial_bytes,
            "fused MUL1 partial view ({bytes} B) exceeds admitted {} B",
            self.plan.partial_bytes
        );
        prefix::view(self.scratch.buffer, self.plan.partial_offset, bytes)
    }

    pub fn counters(&self) -> Buffer {
        self.fixed.buffer
    }

    /// Record exact physical receipts (`{prefix}.mul1_scratch` and `{prefix}.mul1_fixed`) for
    /// `memory_report::reconcile` (`other_bytes == 0`).
    pub fn inventory(&self, inventory: &mut Inventory<'_>, prefix_id: &str) -> Result<()> {
        self.scratch
            .inventory(inventory, &format!("{prefix_id}.{MUL1_SCRATCH_OWNER}"))?;
        self.fixed
            .inventory(inventory, &format!("{prefix_id}.{MUL1_FIXED_OWNER}"))?;
        Ok(())
    }
}

fn overlaps(a: Buffer, b: Buffer) -> bool {
    if a.device_id != b.device_id || a.bytes == 0 || b.bytes == 0 {
        return false;
    }
    let a_start = a.ptr as usize;
    let b_start = b.ptr as usize;
    let a_end = a_start.saturating_add(a.bytes);
    let b_end = b_start.saturating_add(b.bytes);
    a_start < b_end && b_start < a_end
}

/// Bound SM120 ABI v16 fused MUL1 dense decode program (`W4A16FusedMul1Decode`).
pub struct Mul1FusedDecode<'a> {
    matrix: Mul1DenseMatrix,
    program: BoundProgram<'a>,
    cta_limit: i32,
}

impl<'a> Mul1FusedDecode<'a> {
    pub fn load(programs: &'a Programs<'a>, matrix: Mul1DenseMatrix) -> Result<Self> {
        let full = programs_has_mul1_decode(
            programs,
            matrix.k,
            matrix.n,
            matrix.bits,
            matrix.side,
            matrix.output,
        )?
        .with_context(|| format!("{}: fused MUL1 decode program not in package", matrix.full_name()))?;
        let program = programs.bound(&full, matrix.output.pointers(false))?;
        let cta_limit = i32::try_from(
            programs
                .library()
                .sm_count()?
                .checked_mul(4)
                .context("fused MUL1 cta_limit overflow")?,
        )?;
        Ok(Self {
            matrix,
            program,
            cta_limit,
        })
    }

    pub fn matrix(&self) -> Mul1DenseMatrix {
        self.matrix
    }

    /// Launch fused MUL1 decode on `stream`, splitting `rows > scratch.plan().scratch_rows` into
    /// contiguous `<= 128`-row pieces over the admitted scratch.
    pub fn launch(
        &self,
        rows: usize,
        input: Buffer,
        weights: &CoreWeights<'_>,
        scratch: &Mul1DecodeScratch<'_>,
        output: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(rows > 0, "fused MUL1 decode requires positive rows");
        let m = self.matrix;
        let expected_side = if m.side == 2 {
            TrellisSide::Input
        } else {
            TrellisSide::Output
        };
        ensure!(
            weights.codebook == Exl3Codebook::Mul1
                && weights.rotation == 128
                && weights.width() == m.bits
                && weights.side == expected_side
                && weights.shape == [m.n, m.k],
            "fused MUL1 decode weight geometry mismatch for {:?}",
            m
        );
        let device_id = scratch.device.id;
        ensure!(
            input.device_id == device_id
                && output.device_id == device_id
                && weights.payload.buffer.device_id == device_id
                && weights.suh.buffer.device_id == device_id
                && (!m.output.has_svh() || weights.svh.buffer.device_id == device_id),
            "fused MUL1 decode operands lie on different GPUs"
        );
        let in_row_bytes = m
            .k
            .checked_mul(2)
            .context("fused MUL1 input row extent overflow")?;
        let out_row_bytes = m
            .n
            .checked_mul(m.output.elem_bytes())
            .context("fused MUL1 output row extent overflow")?;
        let need_in = rows
            .checked_mul(in_row_bytes)
            .context("fused MUL1 input extent overflow")?;
        let need_out = rows
            .checked_mul(out_row_bytes)
            .context("fused MUL1 output extent overflow")?;
        ensure!(
            input.bytes >= need_in && output.bytes >= need_out,
            "fused MUL1 decode operand extent too small (in {} < {}, out {} < {})",
            input.bytes,
            need_in,
            output.bytes,
            need_out
        );

        let policy = m.policy()?;
        let piece_cap = scratch.plan.scratch_rows;
        ensure!(piece_cap > 0, "fused MUL1 decode scratch capacity must be positive");
        let counters = scratch.counters();
        ensure!(
            counters.bytes >= policy.counter_bytes(cuteafd_ffi::mul1_dense::FUSED_DECODE_ROWS, m.n)?,
            "fused MUL1 counters buffer smaller than policy requirement"
        );

        for first in (0..rows).step_by(piece_cap) {
            let count = piece_cap.min(rows - first);
            let x_piece = prefix::view(input, first * in_row_bytes, count * in_row_bytes)?;
            let out_piece = prefix::view(output, first * out_row_bytes, count * out_row_bytes)?;
            let x_rot = scratch.x_rot_view(policy.x_rot_bytes(count, m.k)?)?;
            let partial = scratch.partial_view(policy.partial_bytes(count, m.n)?)?;
            ensure!(
                x_rot.ptr as usize % FUSED_DECODE_SCRATCH_ALIGN == 0
                    && partial.ptr as usize % FUSED_DECODE_SCRATCH_ALIGN == 0,
                "fused MUL1 decode scratch views must be 64 KiB-aligned"
            );
            ensure!(
                !overlaps(x_rot, partial)
                    && !overlaps(x_rot, counters)
                    && !overlaps(partial, counters)
                    && !overlaps(out_piece, x_rot)
                    && !overlaps(out_piece, partial)
                    && !overlaps(out_piece, counters)
                    && !overlaps(out_piece, x_piece),
                "fused MUL1 decode overlapping operand/scratch buffers"
            );
            let scalars = [
                Scalar::I32(i32::try_from(count)?),
                Scalar::I32(self.cta_limit),
            ];
            if m.output.has_svh() {
                let ptrs = [
                    x_piece.ptr,
                    weights.suh.buffer.ptr,
                    x_rot.ptr,
                    weights.payload.buffer.ptr,
                    weights.svh.buffer.ptr,
                    partial.ptr,
                    counters.ptr,
                    out_piece.ptr,
                ];
                // SAFETY: operands are checked non-overlapping, device-resident, 64 KiB-aligned for
                // scratch planes, and live on `stream` through completion; counters are zero-on-create.
                unsafe {
                    self.program.launch(&ptrs, &scalars, stream)?;
                }
            } else {
                let ptrs = [
                    x_piece.ptr,
                    weights.suh.buffer.ptr,
                    x_rot.ptr,
                    weights.payload.buffer.ptr,
                    partial.ptr,
                    counters.ptr,
                    out_piece.ptr,
                ];
                // SAFETY: same invariant as above with `raw_f32` (`svh` omitted at compile time).
                unsafe {
                    self.program.launch(&ptrs, &scalars, stream)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::dense_trellis::{CoreHead, CoreWeightLayout};
    use crate::shared::memory::TEST;
    use cuteafd_ffi::mul1_dense::{
        fused_decode_policy, Mul1Output, FUSED_DECODE_ABI_VERSION, FUSED_DECODE_POINTERS,
        FUSED_DECODE_ROWS, FUSED_DECODE_SCALARS,
    };
    use cuteafd_loader_io::formats::dense_trellis::{LoadedDenseTrellis, NativeTrellisShard};
    use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit};
    use serde_json::json;

    fn mul1_head_manifest(k: usize, n: usize, bits: usize) -> (serde_json::Value, Vec<serde_json::Value>) {
        let matrix = Mul1DenseMatrix { k, n, bits, side: 1, output: Mul1Output::F32 };
        let policy = fused_decode_policy(k, n, bits, 1, Mul1Output::F32).unwrap();
        let entry = json!({
            "name": matrix.full_name(),
            "capacity_rows": FUSED_DECODE_ROWS,
            "geometry": {
                "abi_version": FUSED_DECODE_ABI_VERSION,
                "v41_mul1_fused": true,
                "input_features": k,
                "output_features": n,
                "bits": bits,
                "codebook": "mul1",
                "sharded_side": 1,
                "output_dtype": "f32",
                "max_rows": FUSED_DECODE_ROWS,
                "exact_row_cap": FUSED_DECODE_ROWS,
                "splits": policy.splits,
                "k_granularity": policy.k_granularity,
                "pre_rot_thresh": policy.pre_rot_thresh,
                "par_red_thresh": policy.par_red_thresh,
                "mma_mode": policy.mma_mode,
                "x_rot_dtype": policy.x_rot_dtype(),
                "counters_zero_on_create": true,
                "decode_route_thresholds": [],
                "neighbour_fusion": null,
            },
            "pointers": FUSED_DECODE_POINTERS.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": FUSED_DECODE_SCALARS.iter().map(|s| json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
            "scratch_bytes_at_capacity": {
                "x_rot": policy.x_rot_bytes(FUSED_DECODE_ROWS, k).unwrap(),
                "partial": policy.partial_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                "counters": policy.counter_bytes(FUSED_DECODE_ROWS, n).unwrap(),
            },
        });
        let manifest = json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "mul1_programs": [matrix.stem()],
                }
            },
            "programs": [entry.clone()],
        });
        (manifest, vec![entry])
    }

    #[test]
    fn core_head_mul1_fused_launches_single_and_bounded_pieces_with_aligned_scratch() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 34)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        // Small representative LM head shape (n/128 >= 400 -> same policy as all 12 production heads).
        let (k, n, bits) = (2048usize, 51200usize, 6usize);
        let matrix = Mul1DenseMatrix { k, n, bits, side: 1, output: Mul1Output::F32 };
        let (manifest, entries) = mul1_head_manifest(k, n, bits);
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(manifest)?;

        let proj = CoreProjection {
            stem: "lm_head".into(),
            bits,
            codebook: Exl3Codebook::Mul1,
            shape: [n, k],
            stored_outputs: n,
            split: CoreSplit::Output,
            source_bytes: 0,
            rotation: 128,
        };
        let w_layout = CoreWeightLayout::new(&proj, TrellisSide::Output, 0, 1)?;
        let weights = w_layout.upload(
            device,
            LoadedDenseTrellis {
                codebook: Exl3Codebook::Mul1,
                shard: NativeTrellisShard {
                    shape: [n, k],
                    side: TrellisSide::Output,
                    payload: vec![0u8; w_layout.bytes - 2 * (k + n)],
                    suh: vec![0u8; k * 2],
                    svh: vec![0u8; n * 2],
                },
            },
        )?;

        // Admitted for 200 rows (e.g. drafter block > 128): scratch caps at 128 rows, launches in 128 + 72 pieces.
        let admitted = matrix.fused_decode_head_layout(200)?;
        let head = CoreHead::new(&programs, &weights, 200, device, std::ptr::null_mut(), &admitted, TEST)?;
        assert!(head.allocation_scratch().is_none());
        let scratch = head.mul1_scratch().context("mul1 scratch present")?;
        assert_eq!(scratch.plan().scratch_rows, 128);
        assert_eq!(scratch.x_rot_view(64 * k * 2)?.ptr as usize % FUSED_DECODE_SCRATCH_ALIGN, 0);
        assert_eq!(scratch.partial_view(4)?.ptr as usize % FUSED_DECODE_SCRATCH_ALIGN, 0);

        let input = Allocation::new(device, 200 * k * 2, TEST)?;
        let output = Allocation::new(device, 200 * n * 4, TEST)?;

        // Single launch for rows <= 128.
        fixture.record_program_launches(&library)?;
        head.launch(&weights, input.buffer, output.buffer, 64, std::ptr::null_mut())?;
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].ptrs[0], input.buffer.ptr as usize);
        assert_eq!(launches[0].ptrs[2] % FUSED_DECODE_SCRATCH_ALIGN, 0);
        assert_eq!(launches[0].ptrs[5] % FUSED_DECODE_SCRATCH_ALIGN, 0);
        assert_eq!(launches[0].ptrs[6], scratch.counters().ptr as usize);
        assert_eq!(launches[0].ptrs[7], output.buffer.ptr as usize);

        // Bounded two-piece launch for rows = 200 (128 + 72).
        fixture.record_program_launches(&library)?;
        head.launch(&weights, input.buffer, output.buffer, 200, std::ptr::null_mut())?;
        let pieces = fixture.program_launches(&library)?;
        assert_eq!(pieces.len(), 2);
        assert_eq!(pieces[0].ptrs[0], input.buffer.ptr as usize);
        assert_eq!(pieces[1].ptrs[0], input.buffer.ptr as usize + 128 * k * 2);
        assert_eq!(pieces[0].ptrs[7], output.buffer.ptr as usize);
        assert_eq!(pieces[1].ptrs[7], output.buffer.ptr as usize + 128 * n * 4);
        assert_eq!(pieces[0].ptrs[6], pieces[1].ptrs[6]);

        // Mismatched admitted extent fails closed.
        let bad_admitted = matrix.fused_decode_head_layout(64)?;
        assert!(CoreHead::new(&programs, &weights, 200, device, std::ptr::null_mut(), &bad_admitted, TEST).is_err());
        Ok(())
    }
}
