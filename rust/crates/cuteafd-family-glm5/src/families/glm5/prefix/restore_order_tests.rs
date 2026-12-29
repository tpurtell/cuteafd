//! A prefix restore's tail copy and the first gather after it, on a real two-GPU engine over the CPU
//! stand-in library (#1231): one dense layer, FP8 records, page-split KV.
use super::*;
use anyhow::Context as _;
use crate::shared::memory::device::{Allocation, Stream};
use crate::shared::peer_split::order::recorded::{Kind, Recorded};
use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
use crate::families::glm5::weights::{GlmHead, GlmLayer, GlmWeights};
use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_glm5::{families::glm5::GlmDsaConfig, placement::families::glm5::GlmContext};
use serde_json::json;
use std::rc::Rc;

/// The programs a serial prefill of one dense layer launches under context, by pointer and scalar count (names that
/// start with `#` are not compared), and those the engine only sizes or binds.
fn programs() -> Vec<serde_json::Value> {
    let program = |name: &str, pointers: usize, scalars: usize| json!({
        "name": name, "capacity_rows": 4096, "geometry": {}, "scratch_bytes_at_capacity": {"scratch": 4096},
        "pointers": (0..pointers).map(|i| json!({"name": format!("#{i}")})).collect::<Vec<_>>(),
        "scalars": (0..scalars).map(|i| json!({"name": format!("s{i}"), "type": "int32"})).collect::<Vec<_>>(),
    });
    [("glm_norm", 5, 2), ("glm_norm_head_split", 5, 2), ("glm2_producer_bf16_m4096", 13, 1),
        ("glm_index_producer_bf16_m4096", 13, 1), ("glm_index_topk_prefill_m4096", 7, 3), ("glm2_o_bf16_m4096", 5, 1),
        ("glm2_ffn_i6144_bf16_m4096", 5, 1), ("glm_paged_staging_gather_kv", 3, 3), ("glm_paged_staging_gather_index", 3, 3),
        ("glm_index_producer_m4096", 1, 0), ("glm2_producer_m4096", 1, 0), ("glm2_sparse_mla_prefill_m4096", 1, 0),
        ("glm2_o_m4096", 1, 0), ("glm2_ffn_i1024_m4096", 1, 0), ("glm2_ffn_i6144_m4096", 1, 0),
        ("glm_sparse_mla_partial_h0_s8_m64", 1, 0), ("glm_sparse_mla_partial_h32_s8_m64", 1, 0)]
        .into_iter().map(|(name, pointers, scalars)| program(name, pointers, scalars)).collect()
}

fn layer(device: Device<'_>) -> Result<GlmLayer<'_>> {
    GlmLayer::stand_in(|| Ok(DeviceAllocation::from_allocation(Allocation::new(device, 256, crate::shared::memory::TEST)?)))
}

/// The serial prefill path (short prompts, and every length without Sparks) has no wait of GPU 0 for GPU 1 before its
/// first gather. A restored prefix that ends inside a page of GPU 1 is copied there first, and GPU 0 must not gather
/// that page earlier: its rows are committed history, which no producer rewrites. Nor may a later copy start while the
/// other GPU still gathers.
#[test]
fn the_first_gather_of_a_serial_prefill_follows_the_restores_tail_copy() -> Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.peer_ordering_model(&library)?;
    for device in 0..2 { fixture.configure_memory(&library, device, 1 << 40)?; }
    let entries = programs();
    fixture.register_programs(&library, &entries)?;
    fixture.record_program_launches(&library)?;
    fixture.trace_program_launches(&library)?;
    fixture.accept_program_launches(&library)?;
    let manifest = json!({ "programs": entries });
    let programs = library.programs()?.with_manifest_value(manifest.clone())?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    let owned = |device: Device<'_>, bytes: usize| -> Result<_> {
        device.run(|| DeviceAllocation::new(&library, bytes, crate::shared::memory::TEST))
    };
    let (cfg, max_context) = (GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config())?, 512);
    let table = tempfile::NamedTempFile::new()?;
    table.as_file().set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
    let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource { path: table.path().to_owned(), offset: 0,
        vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embed".into() }, EmbedPlacement::Gpu, || Ok(()))?;
    let weights = GlmWeights { layers: vec![layer(devices[0])?], norm: owned(devices[0], 256)?,
        head: GlmHead::Bf16(owned(devices[0], 256)?), rope_alpha: None };
    let rope = max_context * cfg.qk_rope_head_dim * 4;
    let streams = [Rc::new(Stream::new(devices[0])?), Rc::new(Stream::new(devices[1])?)];
    library.cuda_set_device(0)?;
    let depth = crate::shared::prefill_depth::PrefillDepth { unit_rows: 64, waves: 1 };
    let context = GlmContext { selector_tile: None, topk_scratch: 4096, partial_scratch: 4096 };
    let mut engine = GlmEngine::new(&library, &programs, cfg, weights, streams[0].clone(), max_context, 64, 16, embedding, depth,
        Some(context), owned(devices[0], rope)?)?;
    engine.attach_peer(1, streams[1].clone(), vec![layer(devices[1])?], owned(devices[1], rope)?)?;
    engine.attach_context(max_context, &manifest)?;

    // Without a host cache; GLM 5.3 without a window drafter has no marks, so with one it would not drain either.
    let family = GlmPrefix::new(&engine, true, 0)?;
    let mut cache = PrefixCache::<crate::shared::prefix::CudaCopyEngine<'_>>::new(family.layout(),
        PrefixConfig { entries: 4, mark_slots: 0, keep_logits: false, min_tokens: 1 }, None)?;
    let placement = |pages| GlmPlacement { pages, len: 0, state_slot: 0, draft_slot: None, bms_slot: None, media_spans: Vec::new() };
    let (mut missing, mut gathered) = (Vec::new(), Vec::<usize>::new());
    // 100 rows end inside page 1 (GPU 1), 164 inside page 2 (GPU 0).
    for (token, len, owner) in [(1u32, 100usize, 1usize), (2, 164, 0), (3, 100, 1)] {
        let tokens = vec![token; len + 1];
        let mut source = cache.admit(&family, &tokens[..len], len + 64, false, placement)?.placement;
        source.len = len;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens[..len], &source, After::from_logits(&[1.0, 0.0], true))?);
        let mut restored = cache.admit(&family, &tokens, len + 64, false, placement)?;
        assert_eq!(restored.resume, len);
        assert_ne!(restored.placement.pages[len / PAGE_ROWS], source.pages[len / PAGE_ROWS], "the tail page is copied");
        let copies = family.copies.streams(owner).0;
        let before = Recorded::read(&fixture, &library, &[streams[0].raw, streams[1].raw])?;
        let landed = before.last_on(copies, before.steps.len()).context("the restore copied nothing")?;
        missing.extend(gathered.iter().filter(|&&gather| !before.follows(landed, gather))
            .map(|gather| format!("{len} rows: GPU {owner} may copy during an earlier gather (step {gather})")));

        engine.prefill_device(&mut restored.placement, &tokens[len..], None, 0)?;
        let run = Recorded::read(&fixture, &library, &[streams[0].raw, streams[1].raw])?;
        let pools: Vec<_> = engine.paged_buffers_on(owner).into_iter()
            .flat_map(|(records, index)| [records.map(|(buffer, _)| buffer), index]).flatten().collect();
        for reader in 0..2 {
            let gathers: Vec<_> = (before.steps.len()..run.steps.len()).filter(|&at| matches!(&run.steps[at].kind,
                Kind::Launch(launch) if launch.device == reader as i32 && launch.ptrs.len() == 3
                    && pools.iter().any(|pool| launch.ptrs[0] == pool.ptr as usize))).collect();
            assert_eq!(gathers.len(), 2, "GPU {reader} gathers the records and index keys of GPU {owner}");
            for gather in gathers {
                if !run.follows(gather, landed) {
                    missing.push(format!("{len} rows: GPU {reader} may gather the tail page before GPU {owner} has copied it"));
                }
                gathered.push(gather);
            }
        }
        cache.release(&family, &source.pages)?;
        cache.release(&family, &restored.placement.pages)?;
    }
    assert!(missing.is_empty(), "{missing:#?}");
    Ok(())
}
