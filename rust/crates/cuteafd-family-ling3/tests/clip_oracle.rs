//! Use scripts/qualify/media/qualify-ling-clip.sh for fresh CUDA parity.
//! The CPU diagnostic failed grid 0 in #30525 (cosine 0.99790927, relative L2 0.06606093).
//! Set CUTEAFD_LING_VISION_SNAPSHOT to the official revision. For the device
//! test, reserve one SM120, expose it as device 0 and set CUTEAFD_VISION_LIBRARY
//! to the full native runtime with CUDA admission, paired encode and d72 attention.
use anyhow::{Result, ensure};
use cuteafd_family_ling3::{
    families::ling3::media::{EncodedClip, Positions, StillProcessor},
    shared::vision::{EncoderService, TowerSpec},
};

#[path = "clip/reference.rs"]
mod reference;
use reference::{Case, GRID, compare, run_native};

#[test]
#[ignore = "requires generated vendor clip and snapshot, CPU only"]
fn vendor_clip_contract() -> Result<()> {
    let case = Case::load(None)?;
    let r = &case.reference;
    let (tokens, positions) =
        case.processor
            .expand_video(&case.template, &r.timestamps, [3, 6, 8], r.tokens.len())?;
    r.check_prompt(&tokens, &positions)?;
    let (pair, tail) = case.features.split_at(GRID);
    compare(pair, pair)?;
    compare(tail, tail)?;
    ensure!(
        compare(pair, tail).is_err(),
        "reference cannot detect reordered grids"
    );
    Ok(())
}

#[test]
#[ignore = "requires one reserved SM120, full native runtime with paired vision and d72 attention, official snapshot and vendor clip"]
fn paired_clip_matches_vendor() -> Result<()> {
    let case = Case::load(None)?;
    ensure!(
        case.reference.backend == "cuda",
        "paired clip parity requires the SM120 CUDA BF16 eager vendor reference"
    );
    check_staging(case)
}

#[test]
#[ignore = "diagnostic only, CPU vendor parity failed grid 0 in #30525"]
fn paired_clip_cpu_diagnostic() -> Result<()> {
    let case = Case::load(None)?;
    ensure!(case.reference.backend == "cpu");
    check_staging(case)
}

fn check_staging(case: Case) -> Result<()> {
    let (r, encoded) = run_native(case)?;
    verify_staging(r, encoded)
}

fn verify_staging(r: reference::Reference, encoded: EncodedClip) -> Result<()> {
    // Keep the numerical gate above on native output. Also require byte-exact
    // staging into the same host chunk consumed by the prefill scatter.
    let projected: Vec<_> = encoded
        .grids()
        .flat_map(|(_, grid)| grid.iter().copied().flat_map(u16::to_le_bytes))
        .collect();
    let mut cache = cuteafd_engine::media::EmbeddingCache::new(0);
    let (tokens, positions, media) = encoded.into_prefill(&mut cache)?;
    r.check_prompt(&tokens, &positions)?;
    let mut chunk = cuteafd_engine::media::MediaChunk::default();
    media.write_chunk(0, tokens.len(), &mut chunk)?;
    assert_eq!(chunk.features, projected);
    assert!(
        chunk.indices.iter().copied().eq(tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| (id == r.video_token).then_some(i as u32)))
    );
    Ok(())
}

use cuteafd_family_ling3::families::ling3::media::SampledClip;
use std::{
    env, fs,
    path::PathBuf,
    time::{Duration, Instant},
};

fn pan() -> Result<SampledClip> {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(env::var("CUTEAFD_LING_PAN")?)?;
    let sampled = SampledClip::decode(
        bytes,
        &Default::default(),
        Instant::now() + Duration::from_secs(10),
    )?;
    let clip = sampled.clip()?;
    // Same pinned FFmpeg apple.jpg pan and OpenCV digest as ling_file_clip_matches_v1.
    assert_eq!(clip.frames_hw, [3, 192, 256]);
    assert_eq!(clip.timestamps, &[0., 0.5, 1.]);
    assert_eq!(
        format!("{:x}", Sha256::digest(clip.rgb)),
        "9625ad2f3600cd9c99748b4ffd2dd705a1b41665dcb6d9f63ead572909234f45"
    );
    Ok(sampled)
}

#[test]
#[ignore = "CPU preparation: write verified vendor input next to the MPEG4 pan"]
fn decode_file_pan() -> Result<()> {
    let file = PathBuf::from(env::var("CUTEAFD_LING_PAN")?);
    fs::write(file.with_extension("rgb"), pan()?.clip()?.rgb)?;
    Ok(())
}

#[test]
#[ignore = "requires one SM120, pinned MPEG4 pan, CUDA vendor reference and full native runtime"]
fn file_pan_matches_vendor() -> Result<()> {
    use cuteafd_ffi::vision::NativeVision;
    let sampled = pan()?;
    let dir = PathBuf::from(env::var("CUTEAFD_LING_CLIP_ORACLE")?);
    let r: reference::Reference = serde_json::from_slice(&fs::read(dir.join("clip.json"))?)?;
    ensure!(r.backend == "cuda" && r.revision == reference::REVISION);
    let clip = sampled.clip()?;
    ensure!(
        clip.frames_hw == r.frames_hw
            && clip.timestamps == r.timestamps
            && clip.rgb == fs::read(dir.join("clip.rgb"))?
    );
    let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
    ensure!(root.ends_with(reference::REVISION));
    let (processor, spec) = StillProcessor::load(&root, reference::REVISION, 120, 64)?;
    let template = cuteafd_loader_io::cached_tokenizer(&root)?.encode_ids(&r.prompt)?;
    let library = PathBuf::from(env::var("CUTEAFD_VISION_LIBRARY")?);
    let bytes = NativeVision::required(&library, &spec.native)?.total_bytes();
    let service = EncoderService::start(spec, library, 0, bytes)?;
    let encoded = sampled
        .submit(&processor, &service, &template, r.tokens.len())?
        .wait()?;
    let features = fs::read(dir.join("projected.bf16"))?;
    const ROWS: usize = 48;
    const BYTES: usize = ROWS * reference::WIDTH * 2;
    ensure!(features.len() == 2 * BYTES && encoded.grids().len() == 2);
    for ((span, actual), raw) in encoded.grids().zip(features.chunks_exact(BYTES)) {
        ensure!(span.len() == ROWS);
        let expected: Vec<_> = raw
            .chunks_exact(2)
            .map(|x| u16::from_le_bytes([x[0], x[1]]))
            .collect();
        compare(actual, &expected)?;
    }
    verify_staging(r, encoded)
}
