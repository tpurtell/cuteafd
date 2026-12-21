//! Use scripts/qualify/media/qualify-ling-clip.sh for fresh CUDA parity.
//! The CPU diagnostic failed grid 0 in #30525 (cosine 0.99790927, relative L2 0.06606093).
//! Set CUTEAFD_LING_VISION_SNAPSHOT to the official revision. For the device
//! test, reserve one SM120, expose it as device 0 and set CUTEAFD_VISION_LIBRARY
//! to a matching library with the paired entry point and d72 attention.
use anyhow::{Result, ensure};
use cuteafd_family_ling3::{
    families::ling3::media::{DecodedClip, Positions, StillProcessor},
    shared::vision::{TowerSpec, VitRuntime},
};
use cuteafd_ffi::vision::NativeVision;
use std::{env, fs, path::PathBuf};

const REVISION: &str = "e3042e5f03c61d012b1574a0956bb03b16f464fc";
const WIDTH: usize = 4096;
const GRID: usize = 12 * WIDTH;

#[derive(serde::Deserialize)]
struct Reference {
    revision: String,
    backend: String,
    prompt: String,
    video_token: u32,
    tokens: Vec<u32>,
    positions: Vec<i64>,
    delta: i64,
    timestamps: Vec<f64>,
    frames_hw: [usize; 3],
}

struct Case {
    reference: Reference,
    rgb: Vec<u8>,
    features: Vec<u16>,
    template: Vec<u32>,
    processor: StillProcessor,
    spec: TowerSpec,
}

impl Case {
    fn load() -> Result<Self> {
        let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let dir = PathBuf::from(env::var("CUTEAFD_LING_CLIP_ORACLE")?);
        let reference: Reference = serde_json::from_slice(&fs::read(dir.join("clip.json"))?)?;
        ensure!(reference.revision == REVISION && root.ends_with(REVISION));
        let (processor, spec) = StillProcessor::load(&root, REVISION, 120, 64)?;
        let template = cuteafd_loader_io::cached_tokenizer(&root)?.encode_ids(&reference.prompt)?;
        let rgb = fs::read(dir.join("clip.rgb"))?;
        ensure!(reference.frames_hw == [3, 96, 128] && rgb.len() == 3 * 96 * 128 * 3);
        let bytes = fs::read(dir.join("projected.bf16"))?;
        ensure!(bytes.len() == 2 * GRID * 2);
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
    fn check_prompt(&self, tokens: &[u32], positions: &Positions) -> Result<()> {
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
fn compare(actual: &[u16], expected: &[u16]) -> Result<()> {
    ensure!(actual.len() == GRID && expected.len() == GRID);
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

#[test]
#[ignore = "requires generated vendor clip and snapshot, CPU only"]
fn vendor_clip_contract() -> Result<()> {
    let case = Case::load()?;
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
#[ignore = "requires one reserved SM120, paired vision library, official snapshot and vendor clip"]
fn paired_clip_matches_vendor() -> Result<()> {
    let case = Case::load()?;
    ensure!(
        case.reference.backend == "cuda",
        "paired clip parity requires the SM120 CUDA BF16 eager vendor reference"
    );
    run_native(case)
}

#[test]
#[ignore = "diagnostic only, CPU vendor parity failed grid 0 in #30525"]
fn paired_clip_cpu_diagnostic() -> Result<()> {
    let case = Case::load()?;
    ensure!(case.reference.backend == "cpu");
    run_native(case)
}

fn run_native(case: Case) -> Result<()> {
    let library = PathBuf::from(env::var("CUTEAFD_VISION_LIBRARY")?);
    let bytes = NativeVision::required(&library, &case.spec.native)?.total_bytes();
    let mut tower = VitRuntime::load(case.spec, &library, 0, bytes)?;
    let r = &case.reference;
    let clip = DecodedClip {
        rgb: &case.rgb,
        frames_hw: r.frames_hw,
        timestamps: &r.timestamps,
    };
    let encoded = case
        .processor
        .encode_video(&mut tower, &case.template, clip, r.tokens.len())?;
    r.check_prompt(&encoded.tokens, &encoded.positions)?;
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
    Ok(())
}
