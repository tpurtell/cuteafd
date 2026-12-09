//! Qwen4 MoE's external DFlash2 drafter on the shared executor (`DflashDrafter`).
//!
//! Bring-up (#551 step 0): the tap convention over the target's four HC streams
//! is settled by replaying the drafter against the target's own greedy
//! continuation, once per candidate tap source.
use super::{engine::{Allocator, Qwen4Engine}, weights::Qwen4Head, GoldenArgs, Opened};
use crate::shared::speculation::dflash::{self, DflashConfig, DflashDrafter, TargetProjection};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// The layer id the bring-up probe reports layer `l + 1`'s mixed input under.
pub(super) const PREMIX_PROBE: usize = 1000;

fn bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
}

fn f32_of(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
}

fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).map_or(0, |(i, _)| i as u32)
}

#[derive(Clone, Copy, Debug)]
enum TapSource {
    /// Mean of the four streams after layer `tap + shift`.
    Mean { shift: isize },
    /// One stream after the tapped layer.
    Stream(usize),
    /// The next layer's mixed (HC pre) attention input.
    Premix,
}

/// Greedy-decodes `count` tokens after `prompt.txt`, keeping every candidate
/// tap source, then replays the drafter over the generated positions.
pub(super) fn tap_probe(args: &GoldenArgs, opened: &Opened, engine: &Qwen4Engine<'_>, count: usize) -> Result<()> {
    let snapshot = args.engine.draft.as_ref().context("--draft-replay needs --draft")?;
    let cfg = &opened.cfg;
    let (hidden, vocab) = (cfg.hidden, cfg.vocab_size);
    let draft_cfg = DflashConfig::read(snapshot)?;
    ensure!(draft_cfg.hidden == hidden && draft_cfg.vocab == vocab && (draft_cfg.mask_token as usize) < vocab
        && draft_cfg.taps.iter().all(|&tap| tap >= 1 && tap + 1 < cfg.layers), "DFlash2 drafter does not fit Qwen4");
    let text = std::fs::read_to_string(args.golden.join("prompt.txt"))?;
    let encoding = cuteafd_api::openai::chat::qwen4_moe::Qwen4MoeEncoding::from_snapshot(&args.engine.snapshot)?;
    let options = cuteafd_api::openai::chat::qwen4_moe::Options { enable_thinking: Some(false),
        add_generation_prompt: Some(true), ..Default::default() };
    let prompt = encoding.encode(&[serde_json::json!({"role": "user", "content": text})], &options)?;
    ensure!(!prompt.is_empty() && count > draft_cfg.block + 1, "tap probe needs a prompt and more than a block of tokens");
    let wanted: Vec<usize> = draft_cfg.taps.iter().flat_map(|&tap| [tap - 1, tap]).collect();
    let (row, stream_row) = (hidden * 2, hidden * 2 * 4);
    let mut streams: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut premix: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut hook = |layer: usize, bytes: &[u8]| -> Result<()> {
        if layer >= PREMIX_PROBE {
            if draft_cfg.taps.contains(&(layer - PREMIX_PROBE)) {
                premix.entry(layer - PREMIX_PROBE).or_default().extend_from_slice(bytes);
            }
        } else if wanted.contains(&layer) {
            streams.entry(layer).or_default().extend_from_slice(bytes);
        }
        Ok(())
    };
    let mut allocator = Allocator::new(engine.pages, engine.slots, cfg);
    let mut placement = allocator.admit(prompt.len() + count + 64)?;
    let mut logits = None;
    for chunk in prompt.chunks(engine.prefill_rows.min(4096)) {
        logits = engine.prefill_forced(&mut placement, chunk, Some(&mut hook), None, 1)?;
    }
    let mut tokens = prompt.clone();
    let mut next = argmax(&logits.context("tap probe needs every target layer")?);
    for _ in 0..count {
        tokens.push(next);
        let logits = engine.verify(&mut [(&mut placement, &[next])], Some(&mut hook))?
            .context("tap probe needs every target layer")?;
        next = argmax(&logits[logits.len() - vocab..]);
    }
    // greedy[p] is the target's pick after position p (exact from the prompt's last row on).
    let greedy: Vec<u32> = tokens[1..].iter().copied().chain([next]).collect();
    let n = tokens.len();
    ensure!(streams.len() == wanted.len() && streams.values().all(|rows| rows.len() == n * stream_row)
        && premix.len() == draft_cfg.taps.len() && premix.values().all(|rows| rows.len() == n * row),
        "tap probe captured the wrong extent");
    println!("tap probe: prompt {} tokens, generated {count}: {:?}", prompt.len(),
        encoding_preview(&tokens[prompt.len()..]));
    let Qwen4Head::Bf16(head) = &engine.weights.head else { anyhow::bail!("tap probe needs the BF16 target head") };
    let file = dflash::prefetch(snapshot).join().map_err(|_| anyhow::anyhow!("drafter read panicked"))??;
    let mask = engine.embedding.host_rows(&[draft_cfg.mask_token])?;
    let drafter = DflashDrafter::load(engine.library, engine.programs, TargetProjection::Bf16, snapshot, file,
        engine.stream, 1, 1, mask, true,
        cuteafd_loader::families::glm5::draft_representation::GlmDraftRepresentation::Bf16Only,
        crate::shared::fp8_linear::Fp8Scales::Amax, crate::shared::fp8_linear::Fp8Rows::W8a16,
        cuteafd_core::GqaPlaneKvLayout::Bf16)?;
    drafter.prepare_workspace()?;
    let candidates = [TapSource::Mean { shift: 0 }, TapSource::Stream(0), TapSource::Stream(1), TapSource::Stream(2),
        TapSource::Stream(3), TapSource::Premix, TapSource::Mean { shift: -1 }];
    for source in candidates {
        let taps = |first: usize, rows: usize| -> Result<Vec<u8>> {
            let mut out = vec![0u8; rows * draft_cfg.taps.len() * row];
            for (index, &tap) in draft_cfg.taps.iter().enumerate() {
                for r in 0..rows {
                    let dst = &mut out[(r * draft_cfg.taps.len() + index) * row..][..row];
                    match source {
                        TapSource::Mean { shift } => {
                            let src = &streams[&((tap as isize + shift) as usize)][(first + r) * stream_row..][..stream_row];
                            for h in 0..hidden {
                                let mean = (0..4).map(|s| f32_of(&src[(s * hidden + h) * 2..])).sum::<f32>() / 4.0;
                                dst[h * 2..h * 2 + 2].copy_from_slice(&bf16(mean));
                            }
                        }
                        TapSource::Stream(s) => dst.copy_from_slice(
                            &streams[&tap][(first + r) * stream_row + s * row..][..row]),
                        TapSource::Premix => dst.copy_from_slice(&premix[&tap][(first + r) * row..][..row]),
                    }
                }
            }
            Ok(out)
        };
        println!("tap probe candidate {source:?}:");
        dflash::replay(&drafter, &tokens, &greedy, &taps, &|t| engine.embedding.host_rows(t),
            head.buffer.ptr.cast_const(), prompt.len() - 1)?;
    }
    Ok(())
}

fn encoding_preview(tokens: &[u32]) -> Vec<u32> {
    tokens.iter().copied().take(24).collect()
}
