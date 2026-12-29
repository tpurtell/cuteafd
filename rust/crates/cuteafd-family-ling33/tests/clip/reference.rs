use super::{EncodedClip, EncoderService, Positions, StillProcessor, TowerSpec};
use anyhow::{Result, ensure};
use cuteafd_ffi::vision::NativeVision;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub(super) const REVISION: &str = "dc830a57e4d00d675978946b7a48f33115a6af6c";
const WIDTH: usize = 4096;
pub(super) const GRID: usize = 12 * WIDTH;

#[derive(serde::Deserialize)]
pub(super) struct Reference {
    pub(super) revision: String,
    pub(super) backend: String,
    pub(super) prompt: String,
    pub(super) video_token: u32,
    pub(super) tokens: Vec<u32>,
    pub(super) positions: Vec<i64>,
    delta: i64,
    pub(super) timestamps: Vec<f64>,
    pub(super) frames_hw: [usize; 3],
}

pub(super) struct Case {
    pub(super) reference: Reference,
    rgb: Vec<u8>,
    pub(super) features: Vec<u16>,
    pub(super) template: Vec<u32>,
    pub(super) processor: StillProcessor,
    spec: TowerSpec,
}

pub(super) fn check_revision(revision: &str, root: &Path) -> Result<()> {
    ensure!(
        revision == REVISION && root.ends_with(REVISION),
        "Ling-3.3-flash clip oracle requires pinned revision {REVISION}, got {revision:?} at {}",
        root.display()
    );
    Ok(())
}

impl Case {
    pub(super) fn load(pinned_digest: Option<&str>) -> Result<Self> {
        let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let dir = PathBuf::from(env::var("CUTEAFD_LING_CLIP_ORACLE")?);
        let metadata = fs::read(dir.join("clip.json"))?;
        let reference: Reference = serde_json::from_slice(&metadata)?;
        check_revision(&reference.revision, &root)?;
        let (processor, spec) = StillProcessor::load(&root, REVISION, 120, 64)?;
        let template = cuteafd_loader_io::cached_tokenizer(&root)?.encode_ids(&reference.prompt)?;
        let rgb = fs::read(dir.join("clip.rgb"))?;
        ensure!(reference.frames_hw == [3, 96, 128] && rgb.len() == 3 * 96 * 128 * 3);
        let bytes = fs::read(dir.join("projected.bf16"))?;
        ensure!(bytes.len() == 2 * GRID * 2);
        if let Some(pin) = pinned_digest {
            use sha2::{Digest, Sha256};
            let digest = Sha256::new()
                .chain_update(&metadata)
                .chain_update(&rgb)
                .chain_update(&bytes)
                .finalize();
            ensure!(
                format!("{digest:x}") == pin,
                "Ling clip oracle digest mismatch"
            );
        }
        let features = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        Ok(Self {
            reference,
            rgb,
            features,
            template,
            processor,
            spec,
        })
    }
}

impl Reference {
    pub(super) fn check_prompt(&self, tokens: &[u32], positions: &Positions) -> Result<()> {
        assert_eq!(tokens, self.tokens);
        assert_eq!(positions.rows(0, tokens.len())?, self.positions);
        assert_eq!(
            positions.rows(tokens.len(), 1)?,
            [tokens.len() as i64 + self.delta; 3]
        );
        Ok(())
    }
}

// Per-grid checks keep a good first pair from hiding a bad repeating tail.
// Bound scale error as well as direction. Non-finite or zero norms fail closed.
pub(super) fn compare(actual: &[u16], expected: &[u16]) -> Result<()> {
    ensure!(!actual.is_empty() && actual.len() == expected.len());
    let value = |bits: u16| f32::from_bits(u32::from(bits) << 16) as f64;
    let (mut xx, mut yy, mut xy, mut error) = (0., 0., 0., 0.);
    for (&a, &b) in actual.iter().zip(expected) {
        let (x, y) = (value(a), value(b));
        xx += x * x;
        yy += y * y;
        xy += x * y;
        error += (x - y).powi(2);
    }
    let cosine = xy / (xx * yy).sqrt();
    let relative_l2 = (error / yy).sqrt();
    eprintln!("Ling clip cosine={cosine:.7} relative_l2={relative_l2:.7}");
    ensure!(
        cosine > 0.999 && relative_l2 < 0.05,
        "Ling projected grid differs from vendor"
    );
    Ok(())
}

pub(super) fn run_native(case: Case) -> Result<(Reference, EncodedClip)> {
    let library = PathBuf::from(env::var("CUTEAFD_VISION_LIBRARY")?);
    let bytes = NativeVision::required(&library, &case.spec.native)?.total_bytes();
    let service = EncoderService::start(case.spec, library, 0, bytes)?;
    let r = &case.reference;
    let encoded = case
        .processor
        .submit_video(
            &service,
            &case.template,
            case.rgb.into(),
            r.frames_hw,
            &r.timestamps,
            r.tokens.len(),
        )?
        .wait()?;
    let (tokens, positions) = encoded.prompt();
    r.check_prompt(tokens, positions)?;
    assert_eq!(encoded.grids().len(), 2);
    let expected_rows = r
        .tokens
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == r.video_token).then_some(i));
    assert!(encoded.grids().flat_map(|(span, _)| span).eq(expected_rows));
    for ((span, actual), expected) in encoded.grids().zip(case.features.chunks_exact(GRID)) {
        eprintln!("Ling projected rows {span:?}");
        assert_eq!(span.len(), 12);
        compare(actual, expected)?;
    }
    Ok((case.reference, encoded))
}
