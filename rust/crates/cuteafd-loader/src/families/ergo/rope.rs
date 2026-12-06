//! Ergo RoPE tables: the F32 `[positions, head_dim / 2]` cos and sin planes that
//! `ergo_qkv_post` reads (`b12x/integration/cuteafd/ergo_attention.py`).
//!
//! The vendor `ErgoRotaryEmbedding` rotates the F32 residual dtype, so its
//! tables stay F32: `inv_freq` in F32, angles `position * inv_freq` in F64, then
//! cos/sin rounded once to F32. The shared BF16 table program does not fit this
//! kernel: reading its BF16 planes as F32 pairs two neighbouring entries into
//! one value, which corrupts every rotated position past 0.
use anyhow::{ensure, Context, Result};

/// Bytes per stored cos/sin value (`ergo_qkv_post` declares `float32`).
pub const ELEMENT_BYTES: usize = 4;
/// The allocator's minimum charge per plane.
const MIN_PLANE_BYTES: u64 = 256;

/// Sizing and contents of one rank's cos and sin planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeTables {
    pub positions: usize,
    pub pairs: usize,
    pub theta: f64,
}

impl RopeTables {
    pub fn new(head_dim: usize, theta: f64, positions: usize) -> Result<Self> {
        ensure!(head_dim > 0 && head_dim % 2 == 0, "Ergo RoPE requires an even head_dim");
        ensure!(theta.is_finite() && theta > 0.0, "Ergo rope_theta must be positive and finite");
        ensure!(positions > 0 && positions <= i32::MAX as usize, "invalid Ergo RoPE extent {positions}");
        Ok(Self { positions, pairs: head_dim / 2, theta })
    }

    /// One plane, charged at the allocator floor.
    pub fn plane_bytes(&self) -> Result<u64> {
        let bytes = (self.positions as u64)
            .checked_mul((self.pairs * ELEMENT_BYTES) as u64)
            .context("Ergo RoPE table size overflow")?;
        Ok(bytes.max(MIN_PLANE_BYTES))
    }

    /// The cos and sin planes together.
    pub fn allocation_bytes(&self) -> Result<u64> {
        self.plane_bytes()?.checked_mul(2).context("Ergo RoPE table size overflow")
    }

    /// The vendor's `1 / theta^(2j / head_dim)`: the power in F64 rounded to F32,
    /// then an F32 reciprocal. Torch's F32 power is not correctly rounded, so one
    /// Ergo frequency can sit 1 ULP from the vendor's (a 3e-5 rad angle at 1M).
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = (2 * self.pairs) as f32;
        (0..self.pairs)
            .map(|j| {
                let exponent = (2 * j) as f32 / dim;
                1.0f32 / (self.theta.powf(f64::from(exponent)) as f32)
            })
            .collect()
    }

    /// Little-endian F32 cos and sin planes, position-major, ready to upload.
    pub fn planes(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let bytes = usize::try_from(self.plane_bytes()?)?;
        let (mut cos, mut sin) = (vec![0u8; bytes], vec![0u8; bytes]);
        let inv: Vec<f64> = self.inv_freq().into_iter().map(f64::from).collect();
        let row = self.pairs * ELEMENT_BYTES;
        for position in 0..self.positions {
            let at = position * row;
            for (j, &f) in inv.iter().enumerate() {
                let angle = position as f64 * f;
                let k = at + j * ELEMENT_BYTES;
                cos[k..k + ELEMENT_BYTES].copy_from_slice(&(angle.cos() as f32).to_le_bytes());
                sin[k..k + ELEMENT_BYTES].copy_from_slice(&(angle.sin() as f32).to_le_bytes());
            }
        }
        Ok((cos, sin))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(plane: &[u8], tables: &RopeTables, position: usize, pair: usize) -> f32 {
        let k = (position * tables.pairs + pair) * ELEMENT_BYTES;
        f32::from_le_bytes(plane[k..k + ELEMENT_BYTES].try_into().unwrap())
    }

    #[test]
    fn planes_are_f32_rows_of_head_dim_pairs_at_the_allocator_floor() -> Result<()> {
        let tables = RopeTables::new(128, 1e6, 262_144)?;
        assert_eq!(tables.plane_bytes()?, 262_144 * 64 * 4);
        assert_eq!(tables.allocation_bytes()?, 2 * 262_144 * 64 * 4);
        assert_eq!(RopeTables::new(128, 1e6, 1)?.plane_bytes()?, 256);
        let (cos, sin) = RopeTables::new(128, 1e6, 3)?.planes()?;
        assert_eq!((cos.len(), sin.len()), (3 * 64 * 4, 3 * 64 * 4));
        assert!(RopeTables::new(127, 1e6, 8).is_err() && RopeTables::new(128, 1e6, 0).is_err());
        Ok(())
    }

    /// Torch's `1.0 / (1e6 ** (arange(0, 128, 2, dtype=float32) / 128))`, the vendor
    /// `ErgoRotaryEmbedding.inv_freq` for the official config (F32 bit patterns).
    const VENDOR_INV_FREQ: [u32; 64] = [
        0x3F80_0000, 0x3F4E_4BAD, 0x3F26_3DE0, 0x3F05_F6EF, 0x3ED7_E89B, 0x3EAD_FCFF, 0x3E8C_3504, 0x3E61_F835,
        0x3E36_1887, 0x3E12_BD91, 0x3DEC_7FD6, 0x3DBE_94C6, 0x3D99_940D, 0x3D77_8513, 0x3D47_763F, 0x3D20_BC1D,
        0x3D01_86E3, 0x3CD0_C1A8, 0x3CA8_398B, 0x3C87_9008, 0x3C5A_7BF2, 0x3C30_1052, 0x3C0D_E12D, 0x3BE4_AA46,
        0x3BB8_449C, 0x3B94_7DAE, 0x3B6F_520E, 0x3B40_DAC5, 0x3B1B_690D, 0x3AFA_78F0, 0x3AC9_D75C, 0x3AA2_A6F7,
        0x3A83_126F, 0x3A53_3F28, 0x3A2A_3B44, 0x3A09_2E02, 0x39DD_1725, 0x39B2_29FB, 0x398F_9272, 0x3967_6492,
        0x393A_7753, 0x3916_4324, 0x38F2_2CE2, 0x38C3_27B5, 0x389D_43A4, 0x387D_75D4, 0x384C_3FBE, 0x3824_97AB,
        0x3804_A2B2, 0x37D5_C441, 0x37AC_431D, 0x378A_D0ED, 0x375F_BA4F, 0x3734_4A0E, 0x3711_48E3, 0x36EA_2732,
        0x36BC_B0C1, 0x3698_0E02, 0x3675_1070, 0x3645_7BAB, 0x361F_23E4, 0x3600_3DEC, 0x35CE_AF79, 0x35A6_8E4C,
    ];

    /// The vendor's F32 frequencies and F64-angle cos/sin rounded once to F32. A
    /// BF16 table, or BF16 bytes read as F32, cannot produce these values:
    /// position 1 pair 0 is cos(1) and sin(1) to full F32 precision.
    #[test]
    fn values_match_the_vendor_formula_at_full_f32_precision() -> Result<()> {
        let tables = RopeTables::new(128, 1e6, 4096)?;
        let inv = tables.inv_freq();
        let ulps = inv.iter().zip(VENDOR_INV_FREQ).map(|(f, v)| f.to_bits().abs_diff(v)).collect::<Vec<_>>();
        assert!(ulps.iter().all(|&d| d <= 1), "{ulps:?}");
        let (cos, sin) = tables.planes()?;
        for pair in 0..64 {
            assert_eq!(value(&cos, &tables, 0, pair), 1.0);
            assert_eq!(value(&sin, &tables, 0, pair), 0.0);
        }
        assert_eq!(value(&cos, &tables, 1, 0), 1.0f64.cos() as f32);
        assert_eq!(value(&sin, &tables, 1, 0), 1.0f64.sin() as f32);
        assert_ne!(value(&cos, &tables, 1, 0), 0.5390625, "BF16-rounded cos(1)");
        for (position, pair) in [(1, 1), (7, 3), (511, 17), (4095, 63)] {
            let angle = position as f64 * f64::from(inv[pair]);
            assert_eq!(value(&cos, &tables, position, pair), angle.cos() as f32, "cos {position} {pair}");
            assert_eq!(value(&sin, &tables, position, pair), angle.sin() as f32, "sin {position} {pair}");
        }
        Ok(())
    }
}
