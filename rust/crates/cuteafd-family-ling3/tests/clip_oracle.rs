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
