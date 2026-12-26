//! Pitch-preserving waveform similarity overlap-add for mono 24 kHz PCM.
//! One state per HTTP request. Track the ideal analysis position from the
//! absolute output clock so alignment corrections never accumulate as drift.
const HOP: usize = 240; // half of a 20 ms window
const SEARCH: usize = HOP / 2;
const LOOKAHEAD: usize = 4 * HOP; // enough input for one hop even at 4x

pub(super) struct Tempo {
    speed: f64,
    input: Vec<i16>,
    base: usize,
    emitted: usize,
    overlap: Vec<i16>,
}

impl Tempo {
    pub(super) fn new(speed: f64) -> Self {
        Self {
            speed,
            input: Vec::new(),
            base: 0,
            emitted: 0,
            overlap: Vec::new(),
        }
    }

    fn position(&self) -> usize {
        (self.emitted as f64 * self.speed).round() as usize
    }

    pub(super) async fn push(&mut self, samples: Vec<i16>, end: bool) -> Vec<i16> {
        if self.speed == 1.0 {
            return samples;
        }
        if self.input.is_empty() {
            self.input = samples;
        } else {
            self.input.extend(samples);
        }
        let received = self.base + self.input.len();
        let target =
            ((received as f64 / self.speed).round() as usize).max(usize::from(received != 0));
        let mut out = Vec::new();
        while self.emitted < target && (end || self.position() + LOOKAHEAD <= received) {
            let ideal = self.position() - self.base;
            let start = self.align(ideal.min(self.input.len().saturating_sub(2 * HOP)));
            let window = &self.input[start..];
            let n = HOP.min(target - self.emitted);
            for i in 0..n {
                // At EOF the final window may extend past the recording.
                let next = window.get(i).copied().unwrap_or_default();
                let sample = match self.overlap.get(i) {
                    Some(&prev) => {
                        let mix = i as f32 / HOP as f32;
                        (prev as f32 + mix * (next as f32 - prev as f32)).round() as i16
                    }
                    None => next,
                };
                out.push(sample);
            }
            self.overlap.clear();
            if window.len() > HOP {
                self.overlap
                    .extend_from_slice(&window[HOP..window.len().min(2 * HOP)]);
            }
            self.emitted += n;
            // Buffered WAV requests may span minutes. Stay cancellable and
            // share the executor with ongoing streaming requests.
            if self.emitted.is_multiple_of(16 * HOP) {
                tokio::task::yield_now().await;
            }
        }
        // At EOF the ideal position can move back two hops to fit the last
        // window. Keep the whole search radius behind that position too.
        let keep_from = self
            .position()
            .saturating_sub(2 * HOP + SEARCH)
            .min(received);
        self.input.drain(..keep_from - self.base);
        self.base = keep_from;
        out
    }

    // Minimise overlap error around the nominal position. Coarse search
    // followed by sample-level refinement bounds CPU work for long speech.
    fn align(&self, ideal: usize) -> usize {
        if self.overlap.len() < HOP || self.input.len() < 2 * HOP {
            return ideal;
        }
        let lo = ideal.saturating_sub(SEARCH);
        let hi = (ideal + SEARCH).min(self.input.len().saturating_sub(2 * HOP));

        let error = |pos: usize| -> i64 {
            self.input[pos..pos + HOP]
                .iter()
                .zip(&self.overlap)
                .step_by(4)
                .map(|(&a, &b)| (i64::from(a) - i64::from(b)).pow(2))
                .sum()
        };
        let mut best = ideal.min(hi);
        let mut score = error(best);
        for pos in (lo..=hi).step_by(4) {
            let e = error(pos);
            if e < score {
                best = pos;
                score = e;
            }
        }
        for pos in best.saturating_sub(3).max(lo)..=(best + 3).min(hi) {
            let e = error(pos);
            if e < score {
                best = pos;
                score = e;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::*;

    fn tone() -> Vec<i16> {
        (0..12017)
            .map(|i| (12000.0 * (std::f64::consts::TAU * i as f64 / 100.0).sin()).round() as i16)
            .collect()
    }

    #[tokio::test]
    async fn tempo_keeps_pitch_and_duration_across_irregular_chunks() {
        let input = tone();
        for speed in [0.25, 0.75, 0.9999995, 1.0, 1.0000005, 1.25, 2.8, 4.0] {
            let whole = Tempo::new(speed).push(input.clone(), true).await;
            assert_eq!(whole.len(), (input.len() as f64 / speed).round() as usize);
            if speed == 1.0 {
                assert_eq!(whole, input);
            }
            let crossings = whole.windows(2).filter(|w| w[0] < 0 && w[1] >= 0).count();
            assert!(
                crossings.abs_diff(whole.len() / 100) <= 2,
                "{speed}: {crossings}"
            );
            let mut tempo = Tempo::new(speed);
            let mut streamed = Vec::new();
            for chunk in input.chunks(137) {
                streamed.extend(tempo.push(chunk.to_vec(), false).await);
                assert!(tempo.input.len() <= LOOKAHEAD + 2 * HOP + SEARCH);
            }
            assert!(!streamed.is_empty());
            streamed.extend(tempo.push(Vec::new(), true).await);
            assert_eq!(whole, streamed);
        }
    }

    #[tokio::test]
    async fn short_tails_match_buffered_output_at_maximum_speed() {
        let input = tone();
        for n in [1, 3, 239, 960, 963, 977, 1101, 1925] {
            let samples = input[..n].to_vec();
            let expected = Tempo::new(4.0).push(samples.clone(), true).await;
            let mut tempo = Tempo::new(4.0);
            let mut streamed = tempo.push(samples, false).await;
            streamed.extend(tempo.push(Vec::new(), true).await);
            assert_eq!(streamed, expected);
            assert!(!streamed.is_empty());
        }
    }

    #[tokio::test]
    async fn http_speed_precedes_container_and_g711_encoding() {
        struct Audio;
        impl SpeechBackend for Audio {
            fn synthesize(&self, _: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(async {
                    Ok(SpeechOutput {
                        pcm_i16: tone(),
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 1,
                        codec_frames: 1,
                        hit_max_frames: false,
                    })
                })
            }
        }
        let state = SpeechState {
            model_id: "tts".into(),
            backend: Arc::new(Audio),
            health: HealthWitness(Arc::new(|| None)),
        };
        let pcm = Tempo::new(1.25).push(tone(), true).await;
        for format in [
            SpeechFormat::Pcm,
            SpeechFormat::Wav,
            SpeechFormat::G711(G711::Ulaw),
            SpeechFormat::G711(G711::Alaw),
        ] {
            let body = json!({"model":"tts","input":"Hello","speed":1.25,"response_format":format.as_str()});
            let response = handle_speech(
                State(state.clone()),
                HeaderMap::new(),
                None,
                Ok(body.to_string().into()),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()[header::CONTENT_TYPE],
                format.content_type()
            );
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .unwrap();
            let expected = match format {
                SpeechFormat::Wav => encode_wav_pcm16_mono(&pcm, SPEECH_SAMPLE_RATE),
                SpeechFormat::G711(law) => {
                    let mut encoder = SpeechEncoder::new(Some(law));
                    let mut result = encoder.encode(&pcm);
                    result.extend(encoder.finish());
                    result
                }
                _ => encode_raw_pcm16_le(&pcm),
            };
            assert_eq!(bytes, expected);
        }
    }
}
