//! One encoder per 24 kHz mono speech stream, shared by HTTP and realtime.
use std::{f64::consts::PI, sync::LazyLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G711 {
    Ulaw,
    Alaw,
}

impl G711 {
    fn encode(self, sample: i16) -> u8 {
        // Reduce to signed 14-bit (μ) or 13-bit (A) before taking magnitude.
        let negative = sample < 0;
        let (magnitude, mask) = match self {
            Self::Ulaw => (
                ((i32::from(sample) >> 2).abs() + 33).min(8191),
                if negative { 0x7f } else { 0xff },
            ),
            Self::Alaw => {
                let x = i32::from(sample) >> 3;
                (
                    if negative { !x } else { x },
                    if negative { 0x55 } else { 0xd5 },
                )
            }
        };
        let first_segment_bits = match self {
            Self::Ulaw => 5,
            Self::Alaw => 4,
        };
        let segment = magnitude.max(1).ilog2().saturating_sub(first_segment_bits);
        let mantissa_shift = match self {
            Self::Ulaw => segment + 1,
            Self::Alaw => segment.max(1),
        };
        mask ^ ((segment as u8) << 4 | ((magnitude >> mantissa_shift) as u8 & 15))
    }
}

// Blackman-windowed 3.6 kHz low-pass before 3:1 decimation. A centered
// window adds 2 ms lookahead and no offset to the transmitted waveform.
const HALF: usize = 48;
const TAPS: usize = 2 * HALF + 1;
static FILTER: LazyLock<[f64; TAPS]> = LazyLock::new(|| {
    let mut taps = std::array::from_fn(|i| {
        let x = (i as f64 - HALF as f64) * PI;
        let phase = x / HALF as f64;
        let window = 0.42 + 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos();
        window * if x == 0.0 { 0.3 } else { (0.3 * x).sin() / x }
    });
    let sum = taps.iter().sum::<f64>();
    taps.iter_mut().for_each(|v| *v /= sum);
    taps
});

pub struct SpeechEncoder {
    law: Option<G711>,
    pending: Vec<i16>,
}

impl SpeechEncoder {
    /// None preserves raw PCM16 at the native rate.
    pub fn new(law: Option<G711>) -> Self {
        Self {
            law,
            pending: if law.is_some() {
                vec![0; HALF]
            } else {
                Vec::new()
            },
        }
    }

    pub fn encode(&mut self, samples: &[i16]) -> Vec<u8> {
        let Some(law) = self.law else {
            return super::encode_raw_pcm16_le(samples);
        };
        self.pending.extend_from_slice(samples);
        let bytes: Vec<_> = self
            .pending
            .windows(TAPS)
            .step_by(3)
            .map(|frame| {
                let value = frame
                    .iter()
                    .zip(FILTER.iter())
                    .map(|(&s, w)| f64::from(s) * w)
                    .sum::<f64>();
                law.encode(value.round() as i16)
            })
            .collect();
        self.pending.drain(..bytes.len() * 3);
        bytes
    }

    /// Flush only at clean EOS, producing ceil(total input samples / 3) in all.
    pub fn finish(mut self) -> Vec<u8> {
        if self.law.is_some() {
            self.encode(&[0; HALF])
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g711_matches_python_audioop() {
        let samples = [
            i16::MIN,
            -16000,
            -1000,
            -16,
            -1,
            0,
            1,
            16,
            1000,
            16000,
            i16::MAX,
        ];
        assert_eq!(
            samples.map(|s| G711::Ulaw.encode(s)),
            [0x00, 0x10, 0x4e, 0x7d, 0x7e, 0xff, 0xff, 0xfd, 0xce, 0x90, 0x80]
        );
        assert_eq!(
            samples.map(|s| G711::Alaw.encode(s)),
            [0x2a, 0x3a, 0x7a, 0x55, 0x55, 0xd5, 0xd5, 0xd4, 0xfa, 0xba, 0xaa]
        );
    }

    #[test]
    fn g711_filters_aliases_and_keeps_phase_across_fragments() {
        for law in [G711::Ulaw, G711::Alaw] {
            for hz in [1000.0, 6000.0] {
                let input: Vec<_> = (0..2401)
                    .map(|i| (12000.0 * (2.0 * PI * hz * i as f64 / 24000.0).sin()).round() as i16)
                    .collect();
                let mut encoder = SpeechEncoder::new(Some(law));
                let mut whole = encoder.encode(&input);
                whole.extend(encoder.finish());
                assert_eq!(whole.len(), 801);
                for size in [1, 2, 17, 480] {
                    let mut encoder = SpeechEncoder::new(Some(law));
                    let mut bytes: Vec<_> = input
                        .chunks(size)
                        .flat_map(|chunk| encoder.encode(chunk))
                        .collect();
                    bytes.extend(encoder.finish());
                    assert_eq!(bytes, whole);
                }
                if hz == 1000.0 {
                    assert_eq!(whole[82], law.encode(12000));
                } else {
                    assert!(whole[16..785].iter().all(|b| *b == law.encode(0)));
                }
            }
        }
    }
}
