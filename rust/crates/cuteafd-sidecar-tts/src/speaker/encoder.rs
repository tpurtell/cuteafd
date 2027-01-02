//! Single-reference ECAPA-TDNN. Keep checkpoint storage and layer boundaries
//! BF16, with F32 dot products and reductions. No expanded weight copies.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use half::bf16;

use super::{buffer, SpeakerFrontend, MEL_BINS};
use crate::weights::base::{
    build_speaker_plan, ConvOffsets, ResidualBlock, SpeakerLayout, SpeakerPlan,
};

const WIDTH: usize = 512;
const MFA: usize = 3 * WIDTH;
const ATTENTION: usize = 128;

pub struct SpeakerEncoder {
    frontend: SpeakerFrontend,
    layout: SpeakerLayout,
    weights: Vec<u8>,
}

impl SpeakerEncoder {
    pub fn load(snapshot: &Path) -> Result<Self> {
        Self::from_plan(build_speaker_plan(snapshot)?)
    }

    pub fn from_plan(plan: SpeakerPlan) -> Result<Self> {
        let mut weights = buffer(usize::try_from(plan.weight_bytes())?, 0)?;
        plan.pack_into(&mut weights)?;
        // The alignment padding is zero-filled. Reject corrupt values before
        // saturating nonlinearities can turn infinities into finite outputs.
        ensure!(
            weights
                .chunks_exact(2)
                .all(|b| bf16::from_le_bytes([b[0], b[1]]).is_finite()),
            "non-finite Base speaker weight"
        );
        Ok(Self {
            frontend: SpeakerFrontend::default(),
            layout: plan.layout,
            weights,
        })
    }

    /// Blocking CPU extraction for a decoded reference. One immutable weight
    /// arena can be shared across calls. Time is the inner activation dimension.
    pub fn extract(&self, pcm: &[f32], sample_rate: u32) -> Result<[bf16; 1024]> {
        let mel = self.frontend.extract(pcm, sample_rate)?;
        let t = mel.len();
        let elements = (3 * MFA + ATTENTION)
            .checked_mul(t)
            .context("Base speaker workspace overflow")?;
        let mut workspace = buffer(elements, bf16::ZERO)?;
        let mut conv = Convolution {
            weights: &self.weights,
            acc: &mut buffer(t, 0.)?,
        };
        // The aggregate output precedes its inputs so that attention can
        // immediately reuse all three residual blocks as context scratch.
        let (expanded, bottleneck) = workspace.split_at_mut(3 * MFA * t);
        let (x, context) = expanded.split_at_mut(MFA * t);
        let (states, tmp) = context.split_at_mut(4 * WIDTH * t);
        let (hidden, groups) = tmp.split_at_mut(WIDTH * t);
        let features = &mut hidden[..MEL_BINS * t];
        for (frame, row) in mel.iter().enumerate() {
            for (channel, &value) in row.iter().enumerate() {
                features[channel * t + frame] = bf16::from_f32(value);
            }
        }
        drop(mel);
        conv.run(
            &self.layout.input,
            features,
            &mut states[..WIDTH * t],
            5,
            1,
            true,
        );
        for (i, block) in self.layout.blocks.iter().enumerate() {
            let (done, next) = states.split_at_mut((i + 1) * WIDTH * t);
            conv.residual(
                block,
                i + 2,
                &done[i * WIDTH * t..],
                &mut next[..WIDTH * t],
                hidden,
                groups,
            );
        }

        // Exclude the initial TDNN output from multi-layer aggregation.
        conv.run(&self.layout.mfa, &states[WIDTH * t..], x, 1, 1, true);
        let mut stats = [bf16::ZERO; 2 * MFA];
        statistics(x, None, t, &mut stats);
        for (row, &v) in context.chunks_exact_mut(t).zip(&stats) {
            row.fill(v);
        }
        conv.run(
            &self.layout.attention_tdnn,
            expanded,
            bottleneck,
            1,
            1,
            true,
        );
        for v in bottleneck.iter_mut() {
            *v = bf16::from_f32(v.to_f32().tanh());
        }
        let (x, rest) = expanded.split_at_mut(MFA * t);
        let attention = &mut rest[..MFA * t];
        conv.run(&self.layout.attention, bottleneck, attention, 1, 1, false);
        for row in attention.chunks_exact_mut(t) {
            let max = row
                .iter()
                .map(|v| v.to_f32())
                .fold(f32::NEG_INFINITY, f32::max);
            for (a, v) in conv.acc.iter_mut().zip(row.iter()) {
                *a = (v.to_f32() - max).exp();
            }
            let sum: f32 = conv.acc.iter().sum();
            for (v, a) in row.iter_mut().zip(conv.acc.iter()) {
                *v = bf16::from_f32(a / sum);
            }
        }
        statistics(x, Some(attention), t, &mut stats);
        let mut embedding = [bf16::ZERO; 1024];
        conv.single()
            .run(&self.layout.fc, &stats, &mut embedding, 1, 1, false);
        ensure!(
            embedding.iter().all(|v| v.is_finite()),
            "non-finite Base speaker embedding"
        );
        Ok(embedding)
    }
}

fn statistics(x: &[bf16], weights: Option<&[bf16]>, t: usize, stats: &mut [bf16; 2 * MFA]) {
    let uniform = bf16::ONE / bf16::from_f32(t as f32);
    for (c, row) in x.chunks_exact(t).enumerate() {
        let weight = |i| weights.map_or(uniform, |m| m[c * t + i]);
        let mean = bf16::from_f32(
            row.iter()
                .enumerate()
                .map(|(i, &v)| (weight(i) * v).to_f32())
                .sum(),
        );
        let variance: f32 = row
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let delta = v - mean;
                (weight(i) * (delta * delta)).to_f32()
            })
            .sum();
        stats[c] = mean;
        stats[MFA + c] = bf16::from_f32(
            bf16::from_f32(variance)
                .to_f32()
                .clamp(1e-12, f32::INFINITY)
                .sqrt(),
        );
    }
}

struct Convolution<'a> {
    weights: &'a [u8],
    acc: &'a mut [f32],
}

impl Convolution<'_> {
    fn single(&mut self) -> Convolution<'_> {
        Convolution {
            weights: self.weights,
            acc: &mut self.acc[..1],
        }
    }

    fn run(
        &mut self,
        offsets: &ConvOffsets,
        src: &[bf16],
        dst: &mut [bf16],
        kernel: usize,
        dilation: usize,
        relu: bool,
    ) {
        let t = self.acc.len();
        let read = |pair: &[u8]| bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
        let mut weights = self.weights[offsets.weight as usize..].chunks_exact(2);
        let biases = self.weights[offsets.bias as usize..].chunks_exact(2);
        for (out, bias) in dst.chunks_exact_mut(t).zip(biases) {
            self.acc.fill(0.);
            for row in src.chunks_exact(t) {
                for k in 0..kernel {
                    let w = read(weights.next().unwrap());
                    // The unpadded interior is contiguous, including all 1x1 layers.
                    let shift = k * dilation;
                    let center = kernel / 2 * dilation;
                    let left = center.saturating_sub(shift);
                    let right = shift.saturating_sub(center);
                    for (a, v) in self.acc[left..t - right].iter_mut().zip(&row[right..]) {
                        *a += w * v.to_f32();
                    }
                    for j in 0..left {
                        self.acc[j] += w * row[left - j].to_f32();
                    }
                    for j in 0..right {
                        self.acc[t - right + j] += w * row[t - 2 - j].to_f32();
                    }
                }
            }
            let b = read(bias);
            for (v, &a) in out.iter_mut().zip(self.acc.iter()) {
                let y = a + b;
                *v = bf16::from_f32(if relu && y < 0. { 0. } else { y });
            }
        }
    }

    fn residual(
        &mut self,
        block: &ResidualBlock,
        dilation: usize,
        input: &[bf16],
        out: &mut [bf16],
        hidden: &mut [bf16],
        groups: &mut [bf16],
    ) {
        let t = self.acc.len();
        self.run(&block.tdnn1, input, hidden, 1, 1, true);
        let width = WIDTH / 8 * t;
        groups[..width].copy_from_slice(&hidden[..width]);
        for (i, layer) in block.res2net.iter().enumerate() {
            let split = (i + 1) * width;
            let group = &mut hidden[split..split + width];
            if i > 0 {
                for (v, prev) in group.iter_mut().zip(&groups[split - width..split]) {
                    *v += *prev;
                }
            }
            self.run(
                layer,
                group,
                &mut groups[split..split + width],
                3,
                dilation,
                true,
            );
        }
        self.run(&block.tdnn2, groups, out, 1, 1, true);
        let mut squeeze = [bf16::ZERO; WIDTH];
        for (v, row) in squeeze.iter_mut().zip(out.chunks_exact(t)) {
            *v = bf16::from_f32(row.iter().map(|x| x.to_f32()).sum::<f32>() / t as f32);
        }
        let mut reduced = [bf16::ZERO; 128];
        self.single()
            .run(&block.se_reduce, &squeeze, &mut reduced, 1, 1, true);
        self.single()
            .run(&block.se_expand, &reduced, &mut squeeze, 1, 1, false);
        for ((row, residual), scale) in out
            .chunks_exact_mut(t)
            .zip(input.chunks_exact(t))
            .zip(squeeze)
        {
            let gain = bf16::from_f32(1. / (1. + (-scale.to_f32()).exp()));
            for (v, &skip) in row.iter_mut().zip(residual) {
                *v = *v * gain + skip;
            }
        }
    }
}
