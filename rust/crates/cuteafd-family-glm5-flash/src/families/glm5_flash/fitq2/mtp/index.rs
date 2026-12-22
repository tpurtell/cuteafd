//! The family per-token producer keeps key | gate rows in logical order,
//! independent of the arbitrary physical slots used by the draft MLA reader.
use super::super::super::engine::{KEY_BYTES, KPOOL, PAGE_ROWS, UNIT_ROWS};
use super::*;
use cuteafd_ffi::programs::Program;

pub(super) const DIM: usize = 128;

pub(super) fn cache_bytes(capacity: usize) -> Result<[usize; 2]> {
    let keys = capacity
        .checked_mul(KEY_BYTES)
        .context("MTP token keys overflow")?;
    let pools = capacity
        .div_ceil(UNIT_ROWS)
        .checked_mul(PAGE_ROWS * (DIM + size_of::<f32>()))
        .context("MTP pool keys overflow")?;
    Ok([keys, pools])
}

// Keep one ordered upload for all three tables. A rejected suffix can
// invalidate a completed pool. Re-completing that pool rewrites its slot.
pub(super) fn tables(dst: &mut [i64], keep: usize, slots: &[i64]) {
    let (physical, rest) = dst.split_at_mut(slots.len());
    physical.copy_from_slice(slots);
    let (keys, pools) = rest.split_at_mut(slots.len());
    for (row, (key, pool)) in keys.iter_mut().zip(pools).enumerate() {
        let position = keep + row;
        *key = position as i64;
        *pool = if position % KPOOL == KPOOL - 1 {
            (position / KPOOL) as i64
        } else {
            -1
        };
    }
}

pub(super) fn outputs(latent: Buffer, rows: usize, heads: usize) -> Result<[Buffer; 2]> {
    let count = rows
        .checked_mul(heads)
        .context("MTP index head count overflow")?;
    let query = count.checked_mul(DIM).context("MTP index query overflow")?;
    Ok([
        view(latent, 0, query)?,
        view(latent, query, count * size_of::<f32>())?,
    ])
}

pub(super) struct Producer<'a> {
    pub selection: selection::Selection<'a>,
    pub program: Program<'a>,
    pub scratch: usize,
    pub slots: Vec<i64>,
}

impl<'a> Producer<'a> {
    pub fn load(
        programs: &'a Programs<'a>,
        cfg: &GlmNextConfig,
        weights: &InputWeights<'_, 'a>,
        rows: usize,
        capacity: usize,
        cap: &str,
    ) -> Result<Self> {
        Self::bind(
            programs,
            cfg,
            weights.input_norm.device,
            weights.index_heads,
            rows,
            capacity,
            cap,
        )
    }

    pub(super) fn bind(
        programs: &'a Programs<'a>,
        cfg: &GlmNextConfig,
        device: Device<'a>,
        heads: usize,
        rows: usize,
        capacity: usize,
        cap: &str,
    ) -> Result<Self> {
        let name = format!("glmf_stage_nextn_index_{cap}");
        let program = device.run(|| {
            programs.program(
                &name,
                &[
                    "x",
                    "q_resid",
                    "slots",
                    "pool_slots",
                    "w_iq",
                    "w_ik",
                    "k_norm_w",
                    "k_norm_b",
                    "ape",
                    "token_keys",
                    "index_cache",
                    "q_fp8",
                    "head_weights",
                    "scratch",
                ],
            )
        })?;
        let spec = program.spec();
        let g = &spec.geometry;
        // The fused export omits Q rank, head dimension and page size from
        // its geometry. These are baked into GLM53_FLASH and GlmfPoolKeys.
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == [b'i']
                && g["max_rows"] == spec.capacity_rows
                && g["compensated_wk"] == true
                && g["hidden"] == cfg.hidden
                && g["index_heads"] == heads
                && g["kpool"] == cfg.index_kpool
                && cfg.index_kpool == KPOOL
                && g["eps"].as_f64() == Some(1e-6)
                && cfg.q_lora_rank == 1536,
            "incompatible MTP {name} geometry"
        );
        let scratch = usize::try_from(
            *spec
                .scratch
                .get("scratch")
                .context("missing MTP index scratch")?,
        )?;
        // index_producer_scratch_bytes rounds both BF16 projections separately.
        let size = |width: usize| {
            rows.checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_next_multiple_of(1024))
        };
        let output = heads
            .checked_mul(DIM + size_of::<f32>())
            .context("MTP index output overflow")?;
        ensure!(
            cfg.heads
                .checked_mul(cfg.kv_lora_rank)
                .and_then(|n| n.checked_mul(2))
                .is_some_and(|n| n >= output),
            "short MTP index output plane"
        );
        let minimum = size(heads * DIM)
            .and_then(|q| q.checked_add(size(2 * DIM + heads)?))
            .context("MTP index scratch overflow")?;
        ensure!(scratch >= minimum, "short MTP index scratch");
        let selection =
            device.run(|| selection::Selection::load(programs, cfg, heads, rows, capacity, cap))?;
        Ok(Self {
            scratch: scratch.max(selection.bytes()),
            selection,
            program,
            slots: vec![0; rows * 3],
        })
    }
}

#[test]
fn glmf_fitq2_index_pool_rollback() -> Result<()> {
    let mut upload = [0; 9];
    tables(&mut upload, 254, &[66, 1, 79]);
    assert_eq!(upload, [66, 1, 79, 254, 255, 256, -1, 63, -1]);
    tables(&mut upload[..6], 255, &[70, 2]);
    assert_eq!(&upload[..6], &[70, 2, 255, 256, 63, -1]);
    assert_eq!(cache_bytes(256)?, [256 * KEY_BYTES, 8448]);
    assert_eq!(cache_bytes(320)?, [320 * KEY_BYTES, 2 * 8448]);
    assert!(cache_bytes(usize::MAX).is_err());
    Ok(())
}
