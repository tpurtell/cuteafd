//! Private device qualification. Run alone on reserved SM120 device 0 with
//! the CUDA clip oracle's environment and CUTEAFD_NATIVE_LIB pointing at the
//! full Ling runtime (the vision-only library cannot execute scatter).
use super::{
    execution::Tables,
    media::{EncodedClip, Positions, StillProcessor},
    prefix::Placement,
    scatter::Scatter,
    workspace::Workspace,
};
use crate::shared::{
    memory::device::{Device, Stream},
    vision::{EncoderService, TowerSpec},
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{DType, memory_layout::Category};
use cuteafd_engine::media::EmbeddingCache;
use cuteafd_loader_ling3::families::ling3::{
    Ling3Config,
    cache::{KdaLayout, KdaState},
    weights::EMBEDDING,
    workspace::{IMAGE_UPLOAD_OWNER, Phase, RankStep, image_uploads},
};
use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location};
use std::{env, fs::File, os::unix::fs::FileExt, path::PathBuf};

#[path = "../../../tests/clip/reference.rs"]
mod reference;
use reference::{Case, WIDTH, run_native};

// #30689: clip.json || clip.rgb || projected.bf16, in that order.
const CUDA_ORACLE: &str = "7c7cfe0a7b46c55cc65ee928f27cbf30d8a92338488b4e55a5ef47d642a7f6f5";
const STRIDE: usize = 2 * WIDTH;

// Use the checkpoint's actual gather rows, including both wrappers and
// timestamp strings. Keep these independent of the unit-relative indices.
fn gathered(tokens: &[u32]) -> Result<Vec<u8>> {
    let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
    let shard = root.join("model-00001-of-00054.safetensors");
    let table = cuteafd_loader_io::read_safetensors_metadata(&shard)?
        .into_iter()
        .find(|t| t.name == EMBEDDING)
        .context("missing Ling token table")?;
    ensure!(table.dtype == DType::Bf16 && table.shape.len() == 2 && table.shape[1] == WIDTH);
    let file = File::open(shard)?;
    let mut rows = vec![0; tokens.len() * STRIDE];
    for (&id, row) in tokens.iter().zip(rows.chunks_exact_mut(STRIDE)) {
        ensure!((id as usize) < table.shape[0]);
        file.read_exact_at(row, table.byte_offset + u64::from(id) * STRIDE as u64)?;
    }
    Ok(rows)
}

#[test]
#[ignore = "CPU only, requires pinned Ling CUDA clip and official checkpoint"]
fn clip_scatter_inputs() -> Result<()> {
    let case = Case::load(Some(CUDA_ORACLE))?;
    ensure!(case.reference.backend == "cuda");
    let text = gathered(&case.reference.tokens)?;
    ensure!(text[..STRIDE] != text[text.len() - STRIDE..]);
    Ok(())
}

#[test]
#[ignore = "requires one reserved SM120, full Ling runtime and CUDA clip oracle"]
fn paired_clip_device_scatter() -> Result<()> {
    let case = Case::load(Some(CUDA_ORACLE))?;
    ensure!(case.reference.backend == "cuda");
    let root = PathBuf::from(env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
    let cfg = Ling3Config::from_hf(&cuteafd_loader_io::read_json_file(
        &root.join("config.json"),
    )?)?;
    ensure!(cfg.hidden == WIDTH);
    let geometry = cuteafd_loader_ling3::placement::families::ling3::geometry(&cfg);
    let native = env::var("CUTEAFD_NATIVE_LIB")?;
    // SAFETY: trusted local Ling build, retained until all device owners drop.
    let lib = unsafe { cuteafd_ffi::NativeLibrary::load_for_experts(native, geometry)? };
    let info = lib.cuda_device_info(0)?;
    ensure!(info.cuda_available != 0 && info.integrated == 0);
    ensure!((info.compute_capability_major, info.compute_capability_minor) == (12, 0));
    let device = Device {
        library: &lib,
        id: 0,
    };
    let projected_bytes = std::mem::size_of_val(case.features.as_slice());
    let (r, encoded) = run_native(case)?;
    let text = gathered(&r.tokens)?;
    let mut expected = text.clone();
    for (span, grid) in encoded.grids() {
        for (dst, word) in expected[span.start * STRIDE..span.end * STRIDE]
            .chunks_exact_mut(2)
            .zip(grid)
        {
            dst.copy_from_slice(&word.to_le_bytes());
        }
    }
    let mut cache = EmbeddingCache::new(0).with_ephemeral_limit(projected_bytes);
    let (tokens, positions, media) = encoded.into_prefill(&mut cache)?;
    r.check_prompt(&tokens, &positions)?;
    let mut p = Placement {
        pages: vec![0],
        ..Default::default()
    };
    p.bind(positions, media, tokens.len(), 0)?;

    let step = RankStep {
        cfg: &cfg,
        kda: KdaLayout::new(&cfg, 1, KdaState::F32)?,
        ranks: 1,
        mla: true,
        context: 262144,
        drafter: false,
    };
    let capacity = tokens.len();
    let ws = Workspace::allocate(device, 0, "unit.0", &step, Phase::NATIVE_PREFILL, capacity)?;
    let owner = Allocation::buffer(
        IMAGE_UPLOAD_OWNER,
        Location::PINNED,
        image_uploads(WIDTH, capacity as u64, 1)?.capacity_bytes()? as u64,
        Lifetime::TARGET,
        Category::Staging,
        "image upload",
    );
    let mut scatter = Scatter::new(device, &owner, WIDTH, capacity, 1)?;
    let stream = Stream::new_named(device, "test/ling-clip")?;
    let out = ws.rows("hidden", 0, capacity, WIDTH, 2)?;
    // Both grids straddle unit boundaries. Check the unused tail as well.
    for (start, end, count) in [(0, 15, 6), (15, 34, 11), (34, capacity, 7)] {
        let rows = end - start;
        let unit = Tables::for_unit(&p, start, rows)?;
        assert_eq!(unit.positions, r.positions[3 * start..3 * end]);
        let chunk = unit.image.context("missing split clip features")?;
        assert_eq!(chunk.indices.len(), count);
        let mut initial = text.clone();
        initial[..rows * STRIDE].copy_from_slice(&text[start * STRIDE..end * STRIDE]);
        device.run(|| lib.copy_h2d(out, &initial))?;
        let mut result = vec![0; out.bytes];
        let _guard = stream.cancellation_guard("Ling clip scatter");
        scatter.inject(&stream, &ws, &chunk, rows)?;
        stream.copy_d2h(&mut result, out)?;
        initial[..rows * STRIDE].copy_from_slice(&expected[start * STRIDE..end * STRIDE]);
        if let Some(i) = result.iter().zip(&initial).position(|(a, b)| a != b) {
            anyhow::bail!(
                "unit {start}..{end} local row {} byte {} differs",
                i / STRIDE,
                i % STRIDE
            );
        }
        eprintln!(
            "Ling clip scatter {start}..{end}: {} exact projected rows, text and tail unchanged",
            chunk.indices.len()
        );
    }
    Ok(())
}
