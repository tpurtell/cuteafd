//! Host RoPE operands of the ling3 MLA programs.
//!
//! `ling3_mla_rank_norm_pack_*` and `ling3_mla_q_absorb_fp8_*` read an
//! `inv_freq [32]` F32 buffer and signed `positions [rows, 3]` (T, H, W).
//! Frequency slot `k` rotates the interleaved pair `(2k, 2k + 1)` of the 64
//! RoPE dims by `positions[row, axis(k)] * inv_freq[k]`, where the
//! `video_rope` axis map sends slots `0..24` to H/W alternately and `24..32`
//! to T (`ling3_mla.py::_video_mrope_position`, reference `mrope_axes`). Text
//! rows carry `T == H == W`, so every slot reads the token position and the
//! buffer is the plain 1-D table in slot order, `inv_freq[k] = theta^(-2k/64)`
//! (reference `model.py::inv_freq`).
//!
//! [`Yarn`] is HF `_compute_yarn_parameters` for the long-context option. Its
//! `attention_factor` scales cos/sin: one F32 `rope_mscale` scalar that every
//! rope program (`rank_norm_pack` for k, `q_absorb` for q) takes from the one
//! [`Rope`] ([`Rope::mscale`]), so q and k never differ.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::families::ling3::Ling3Config;

/// Frequency slots of the 64 RoPE dims (one per interleaved pair).
pub(crate) const PAIRS: usize = cuteafd_ffi::ling3::QK_ROPE_DIM / 2;

/// `theta^(2k/dim)` as HF evaluates it in F32: the exponent `2k/dim` is exact in
/// F32, the power is taken in F64 and rounded once to F32.
fn position_frequency(theta: f64, dim: usize, pair: usize) -> f32 {
    let exponent = (2 * pair) as f32 / dim as f32;
    theta.powf(f64::from(exponent)) as f32
}

/// Default (unscaled) inverse frequencies in the kernels' slot order.
pub(crate) fn inv_freq(theta: f64) -> [f32; PAIRS] {
    std::array::from_fn(|pair| 1.0 / position_frequency(theta, 2 * PAIRS, pair))
}

/// The model's own `inv_freq [32]` operand.
pub(crate) fn ling3_inv_freq(cfg: &Ling3Config) -> Result<[f32; PAIRS]> {
    ensure!(cfg.qk_rope_dim == 2 * PAIRS && cfg.rope_theta.is_finite() && cfg.rope_theta > 1.0,
        "Ling RoPE needs {} rope dims and a theta above one", 2 * PAIRS);
    Ok(inv_freq(cfg.rope_theta))
}

/// HF YaRN parameters (`rope_type: yarn`, `truncate: true`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Yarn {
    pub factor: f64,
    /// `original_max_position_embeddings`.
    pub original: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    /// The cos/sin scale: `get_mscale(factor)`, since `mscale_all_dim` 0 is falsy in HF.
    pub attention_factor: f64,
}

/// Largest rope-mscale the programs admit; the smallest is above the F32 normal floor 2^-126.
pub(crate) const MAX_MSCALE: f32 = 4.0;

/// The RoPE one launch serves: the checkpoint's own, or the YaRN long-context option.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum Rope {
    #[default]
    Native,
    Yarn(Yarn),
}

impl Rope {
    /// The `inv_freq [32]` operand of every rope program.
    pub(crate) fn inv_freq(&self, cfg: &Ling3Config) -> Result<[f32; PAIRS]> {
        let native = ling3_inv_freq(cfg)?;
        match self {
            Self::Native => Ok(native),
            Self::Yarn(yarn) => yarn.inv_freq(cfg.rope_theta),
        }
    }

    /// The one rope-mscale scalar every rope program binds, so q and k never differ: 1 natively.
    pub(crate) fn mscale(&self) -> Result<f32> {
        match self {
            Self::Native => Ok(1.0),
            Self::Yarn(yarn) => yarn.mscale(),
        }
    }

    /// Prefix identity parts: none natively (the checkpoint's snapshots keep their
    /// identity); YaRN's `(factor, mscale)` bits, so KV written at one mscale is never
    /// restored at another.
    pub(crate) fn identity(&self) -> Result<Option<[u64; 2]>> {
        match self {
            Self::Native => Ok(None),
            Self::Yarn(yarn) => Ok(Some([yarn.factor.to_bits(), u64::from(yarn.mscale()?.to_bits())])),
        }
    }
}

/// HF `get_mscale`.
fn mscale(scale: f64) -> f64 {
    if scale <= 1.0 { 1.0 } else { 0.1 * scale.ln() + 1.0 }
}

impl Yarn {
    /// Ling-3.2-flash's 1M option: factor 4 over its 262,144-token window.
    pub(crate) fn ling3(cfg: &Ling3Config) -> Self {
        let factor = super::options::YARN_FACTOR as f64;
        Self { factor, original: cfg.max_position, beta_fast: 32.0, beta_slow: 1.0, attention_factor: mscale(factor) }
    }

    /// `attention_factor` as the F32 scalar the programs bind: finite and within (2^-126, 4].
    pub(crate) fn mscale(&self) -> Result<f32> {
        let mscale = self.attention_factor as f32;
        ensure!(mscale.is_finite() && mscale > f32::MIN_POSITIVE && mscale <= MAX_MSCALE,
            "YaRN rope-mscale {} is outside (2^-126, {MAX_MSCALE}]", self.attention_factor);
        Ok(mscale)
    }

    /// HF `find_correction_range` with `truncate`: the first and last slots of the ramp.
    pub(crate) fn correction_range(&self, theta: f64, dim: usize) -> (f64, f64) {
        let correction = |rotations: f64| (dim as f64
            * (self.original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * theta.ln());
        let low = correction(self.beta_fast).floor();
        let high = correction(self.beta_slow).ceil();
        (low.max(0.0), high.min(dim as f64 - 1.0))
    }

    /// The scaled `inv_freq [32]`, in F32 operation order of HF: interpolation
    /// `1/(factor * pos)`, extrapolation `1/pos`, blended by `1 - ramp(low, high)`.
    pub(crate) fn inv_freq(&self, theta: f64) -> Result<[f32; PAIRS]> {
        ensure!(self.factor > 1.0 && self.original > 0 && self.beta_fast > self.beta_slow && theta > 1.0,
            "invalid YaRN parameters {self:?} for theta {theta}");
        let dim = 2 * PAIRS;
        let (low, mut high) = self.correction_range(theta, dim);
        if low == high { high += 0.001; }
        let (low, span) = (low as f32, (high - low) as f32);
        let factor = self.factor as f32;
        Ok(std::array::from_fn(|pair| {
            let position = position_frequency(theta, dim, pair);
            let interpolation = 1.0 / (factor * position);
            let extrapolation = 1.0 / position;
            let ramp = ((pair as f32 - low) / span).clamp(0.0, 1.0);
            let extrapolate = 1.0 - ramp;
            interpolation * (1.0 - extrapolate) + extrapolation * extrapolate
        }))
    }
}

/// Text-row M-RoPE positions `[rows, 3]` (T, H, W all the token position), from `start`.
pub(crate) fn text_positions(start: usize, rows: usize) -> Result<Vec<i64>> {
    let end = start.checked_add(rows).context("Ling position range overflows")?;
    let end = i64::try_from(end).context("Ling position exceeds int64")?;
    let start = end - rows as i64;
    Ok((start..end).flat_map(|position| [position; 3]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const THETA: f64 = 6_000_000.0;

    fn ulps(a: f32, b: f32) -> u32 { a.to_bits().abs_diff(b.to_bits()) }

    #[test]
    fn default_inv_freq_is_the_plain_slot_ordered_table() {
        let cfg = super::super::options::tests::config();
        assert_eq!(cfg.rope_theta, THETA);
        let table = ling3_inv_freq(&cfg).unwrap();
        assert_eq!(table[0], 1.0);
        // theta^(-1/2) at slot 16, theta^(-31/32) at slot 31, by hand.
        assert!(ulps(table[16], (1.0 / THETA.sqrt()) as f32) <= 1, "{}", table[16]);
        assert!(ulps(table[31], THETA.powf(-31.0 / 32.0) as f32) <= 1, "{}", table[31]);
        assert!(ulps(table[1], THETA.powf(-1.0 / 32.0) as f32) <= 1);
        assert!(table.windows(2).all(|pair| pair[1] < pair[0]), "slots strictly decrease");
        let mut bad = cfg.clone();
        bad.qk_rope_dim = 128;
        assert!(ling3_inv_freq(&bad).is_err());
    }

    #[test]
    fn yarn_parameters_match_hf_by_hand() {
        let yarn = Yarn::ling3(&super::super::options::tests::config());
        assert_eq!((yarn.factor, yarn.original, yarn.beta_fast, yarn.beta_slow), (4.0, 262_144, 32.0, 1.0));
        // 0.1 * ln 4 + 1.
        assert!((yarn.attention_factor - 1.138_629_436_1).abs() < 1e-9);
        // 64 ln(262144 / (32 * 2 pi)) / (2 ln 6e6) = 14.707 -> 14; beta_slow 1: 21.81 -> 22.
        assert_eq!(yarn.correction_range(THETA, 64), (14.0, 22.0));
        let base = inv_freq(THETA);
        let scaled = yarn.inv_freq(THETA).unwrap();
        for pair in 0..PAIRS {
            let expected = match pair {
                // High frequencies extrapolate (unchanged); low ones interpolate by 1/4.
                0..=14 => base[pair],
                22.. => base[pair] / 4.0,
                // Linear ramp between: weight (pair - 14) / 8 on the interpolated value.
                _ => {
                    let ramp = (pair as f32 - 14.0) / 8.0;
                    base[pair] / 4.0 * ramp + base[pair] * (1.0 - ramp)
                }
            };
            assert!(ulps(scaled[pair], expected) <= 1, "slot {pair}: {} vs {expected}", scaled[pair]);
        }
        assert!(ulps(scaled[18], base[18] * 0.625) <= 1);
        assert!(Yarn { factor: 1.0, ..yarn }.inv_freq(THETA).is_err());
        assert_eq!(mscale(1.0), 1.0);
    }

    #[test]
    fn rope_mscale_is_one_validated_f32_scalar() {
        let yarn = Yarn::ling3(&super::super::options::tests::config());
        let hf = (0.1 * 4f64.ln() + 1.0) as f32;
        assert_eq!(Rope::Native.mscale().unwrap(), 1.0);
        assert_eq!(Rope::Yarn(yarn).mscale().unwrap(), hf);
        assert_eq!(Yarn { attention_factor: 4.0, ..yarn }.mscale().unwrap(), 4.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, f64::from(f32::MIN_POSITIVE), 1e-40,
            4.000_001, 1e40] {
            let error = Yarn { attention_factor: bad, ..yarn }.mscale().unwrap_err();
            assert!(error.to_string().contains("rope-mscale"), "{bad}: {error}");
            assert!(Rope::Yarn(Yarn { attention_factor: bad, ..yarn }).identity().is_err());
        }
        assert_eq!(Rope::Native.identity().unwrap(), None);
        let parts = Rope::Yarn(yarn).identity().unwrap().unwrap();
        assert_eq!(parts, [4f64.to_bits(), u64::from(hf.to_bits())]);
        assert_ne!(Rope::Yarn(Yarn { attention_factor: 1.0, ..yarn }).identity().unwrap(), Some(parts));
        assert_ne!(Rope::Yarn(Yarn { factor: 2.0, ..yarn }).identity().unwrap(), Some(parts));
    }

    /// Positions past the native 262,144 window, as the programs read them
    /// (`positions [rows, 3]` times the ramped `inv_freq`).
    #[test]
    fn yarn_angles_past_the_native_window_interpolate_the_low_frequencies() {
        let cfg = super::super::options::tests::config();
        let rope = Rope::Yarn(Yarn::ling3(&cfg));
        let (base, scaled) = (Rope::Native.inv_freq(&cfg).unwrap(), rope.inv_freq(&cfg).unwrap());
        assert_eq!(scaled, Yarn::ling3(&cfg).inv_freq(THETA).unwrap());
        let window = 262_144_i64;
        let rows = text_positions(window as usize, 5).unwrap().into_iter()
            .chain(text_positions(4 * window as usize - 3, 3).unwrap()).collect::<Vec<_>>();
        assert_eq!((rows[0], rows[rows.len() - 1]), (window, 4 * window - 1));
        for row in rows.chunks(3) {
            assert!(row.iter().all(|&axis| axis == row[0] && axis >= window));
            let position = row[0] as f32;
            for pair in 0..PAIRS {
                let angle = position * scaled[pair];
                match pair {
                    // Extrapolated high frequencies rotate exactly as natively.
                    0..=14 => assert_eq!(angle.to_bits(), (position * base[pair]).to_bits(), "slot {pair}"),
                    // Interpolated low frequencies: the native angle at a quarter of the position,
                    // inside the trained window.
                    22.. => {
                        assert_eq!(angle.to_bits(), ((position / 4.0) * base[pair]).to_bits(), "slot {pair}");
                        assert!(angle < window as f32 * base[pair], "slot {pair} leaves the trained range");
                    }
                    // The ramp lies strictly between.
                    _ => assert!(angle < position * base[pair] && angle > (position / 4.0) * base[pair],
                        "slot {pair}"),
                }
                assert!(angle.is_finite());
            }
        }
    }

    #[test]
    fn text_positions_repeat_the_token_position_on_every_axis() {
        assert_eq!(text_positions(5, 3).unwrap(), [5, 5, 5, 6, 6, 6, 7, 7, 7]);
        assert!(text_positions(0, 0).unwrap().is_empty());
        assert!(text_positions(usize::MAX, 1).is_err());
    }
}
