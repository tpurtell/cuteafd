//! Qwen3-TTS Base reference audio, matching extract_speaker_embedding at
//! QwenLM/Qwen3-TTS 022e286b98fb. Operates on decoded mono 24 kHz samples.
use std::{f32::consts::TAU, sync::Arc};

use anyhow::{ensure, Context, Result};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};

mod encoder;
pub use encoder::SpeakerEncoder;

const FFT: usize = 1024;
const HOP: usize = 256;
const PAD: usize = (FFT - HOP) / 2;
pub const MEL_BINS: usize = 128;

/// Bound the per-reference mel, BF16 workspace and F32 accumulator to
/// 2812 frames (9988 bytes per frame, under 27 MiB). Reject rather than trim.
pub const MAX_REFERENCE_SAMPLES: usize = 30 * 24_000;

fn buffer<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .context("allocating Base speaker buffer")?;
    data.resize(len, value);
    Ok(data)
}

struct Band {
    start: usize,
    weights: Vec<f32>,
}

/// Shared immutable CPU tables. The FFT scratch and frame storage are local to
/// one reference, independent of its duration.
pub struct SpeakerFrontend {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; FFT],
    bands: [Band; MEL_BINS],
}

impl Default for SpeakerFrontend {
    fn default() -> Self {
        // librosa.filters.mel defaults to Slaney spacing and area normalization.
        // Its triangular weights are rounded to f32 *before* scaling.
        let log_step = 6.4_f64.ln() / 27.;
        let max_mel = 15. + 12_f64.ln() / log_step;
        let edges: [f64; MEL_BINS + 2] = std::array::from_fn(|i| {
            let mel = max_mel * i as f64 / (MEL_BINS + 1) as f64;
            if mel < 15. {
                mel * (200. / 3.)
            } else {
                1000. * ((mel - 15.) * log_step).exp()
            }
        });
        let bin_hz = 24_000. / FFT as f64;
        let bands = std::array::from_fn(|i| {
            let (lo, mid, hi) = (edges[i], edges[i + 1], edges[i + 2]);
            let start = (lo / bin_hz).ceil() as usize;
            let end = ((hi / bin_hz).floor() as usize).min(FFT / 2);
            let weights = (start..=end)
                .map(|bin| {
                    let hz = bin as f64 * bin_hz;
                    let triangle =
                        ((hz - lo) / (mid - lo)).min((hi - hz) / (hi - mid)).max(0.) as f32;
                    (f64::from(triangle) * 2. / (hi - lo)) as f32
                })
                .collect();
            Band { start, weights }
        });
        Self {
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window: std::array::from_fn(|i| 0.5 - 0.5 * (i as f32 * (TAU / FFT as f32)).cos()),
            bands,
        }
    }
}

impl SpeakerFrontend {
    /// Frame-major log-magnitude mels before the encoder's BF16 cast.
    /// The longest reflected TDNN padding has dilation four, so the encoder
    /// needs at least five frames even though the STFT accepts shorter input.
    pub fn extract(&self, pcm: &[f32], sample_rate: u32) -> Result<Vec<[f32; MEL_BINS]>> {
        ensure!(sample_rate == 24_000, "speaker reference must be 24 kHz");
        ensure!(
            pcm.len() <= MAX_REFERENCE_SAMPLES,
            "speaker reference exceeds 30 seconds"
        );
        let frames = pcm.len() / HOP;
        ensure!(
            frames >= 5,
            "speaker reference must contain at least five frames"
        );
        ensure!(
            pcm.iter().all(|x| x.is_finite()),
            "non-finite speaker reference"
        );
        let mut output = Vec::new();
        output
            .try_reserve_exact(frames)
            .context("allocating Base speaker mel frames")?;
        let mut frame = [Complex32::default(); FFT];
        let mut scratch = buffer(self.fft.get_inplace_scratch_len(), Complex32::default())?;
        for t in 0..frames {
            // Reflect without duplicating endpoints, then center=false STFT.
            for (i, slot) in frame.iter_mut().enumerate() {
                let j = (t * HOP + i).abs_diff(PAD);
                let src = if j < pcm.len() {
                    j
                } else {
                    2 * (pcm.len() - 1) - j
                };
                *slot = Complex32::new(pcm[src] * self.window[i], 0.);
            }
            self.fft.process_with_scratch(&mut frame, &mut scratch);
            let mag: [f32; FFT / 2 + 1] =
                std::array::from_fn(|i| (frame[i].norm_sqr() + 1e-9).sqrt());
            ensure!(
                mag.iter().all(|x| x.is_finite()),
                "speaker spectrum overflow"
            );
            output.push(std::array::from_fn(|i| {
                let band = &self.bands[i];
                let energy: f32 = band
                    .weights
                    .iter()
                    .zip(&mag[band.start..])
                    .map(|(w, x)| w * x)
                    .sum();
                energy.max(1e-5).ln()
            }));
        }
        Ok(output)
    }
}
