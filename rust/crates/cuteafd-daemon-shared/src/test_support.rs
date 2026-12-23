//! Shared test fixtures for `cuteafd-daemon` unit tests.
use crate::shared::prefill_share::{Chunk, PrefillQueue};
use anyhow::Result;
use cuteafd_api::openai::{probe::{Probe, ProbeSpec}, NativeRequest};
use cuteafd_engine::prefix::{plan_points, PointPlan, PointPolicy};
use cuteafd_engine::reserve::{KvReserve, Lease, ReserveConfig};
use std::path::Path;

/// Seed a minimal synthetic native EXLR8 v4 Kimi K3.1 checkpoint skeleton
/// (`config.json`, `experts/exlr8-layer-001.index.safetensors`, and
/// `manifests/exlr8-manifest-k1p5.json`).
pub fn seed_synthetic_kimi_exlr8_v4(snapshot: &Path) -> Result<()> {
    use cuteafd_loader_placement::{plan::exlr8::pmul1x, plan::exlr8::v4};
    let mut cfg = cuteafd_loader_placement::plan::testing::kimi_k3_config();
    cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
    let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
    cfg["text_config"]["dsa_config"] = serde_json::json!({
        "dsa_layers": full_attn,
        "index_num_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    });
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&cfg)?)?;

    let experts_dir = snapshot.join("experts");
    std::fs::create_dir_all(&experts_dir)?;
    let header = serde_json::to_vec(&serde_json::json!({
        "__metadata__": {
            "format": v4::FORMAT,
            "scheme": v4::SCHEME,
            "model": v4::MODEL,
        }
    }))?;
    let mut index_bytes = Vec::with_capacity(8 + header.len());
    index_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    index_bytes.extend_from_slice(&header);
    std::fs::write(experts_dir.join("exlr8-layer-001.index.safetensors"), index_bytes)?;

    let manifests_dir = snapshot.join("manifests");
    std::fs::create_dir_all(&manifests_dir)?;
    let routed_row = vec![1.5f64; pmul1x::UNITS];
    let gate_up = vec![routed_row; pmul1x::EXPERTS];
    let down = vec![1.5f64; pmul1x::EXPERTS];
    let shared_gu = vec![2.0f64; v4::SHARED_UNITS];
    let mut layers = serde_json::Map::new();
    for layer in v4::FIRST_MOE_LAYER..v4::LAYERS {
        layers.insert(
            layer.to_string(),
            serde_json::json!({
                "gate": &gate_up,
                "up": &gate_up,
                "down": &down,
                "shared": { "gate": &shared_gu, "up": &shared_gu, "down": 2.0 },
            }),
        );
    }
    let manifest = serde_json::json!({
        "format": v4::MANIFEST_FORMAT,
        "name": "k1p5",
        "version": "1",
        "source": "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
        "requires": {
            "trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"],
            "stores": [],
            "mixing": "none",
        },
        "layers": layers,
    });
    std::fs::write(
        manifests_dir.join("exlr8-manifest-k1p5.json"),
        serde_json::to_vec(&manifest)?,
    )?;
    Ok(())
}

/// Checks the prefill steps a family's scheduler reports to each prompt's probe, without its engine.
/// `prompt` builds its queue member, `chunk` is the start and rows of a member's next packed chunk, and
/// `step(member, rows, step_rows)` ends a step of `step_rows` rows that ran the member's next `rows`.
pub fn check_reported_prefill_steps<P>(
    prompt: impl Fn(NativeRequest, Vec<u32>, usize, PointPlan, Lease) -> P,
    chunk: impl Fn(&P) -> Option<(usize, usize)>,
    step: impl Fn(&mut P, usize, usize) -> Chunk,
) {
    const CAP: usize = 1024;
    let run = |prompts: &[(usize, usize)]| -> Vec<Vec<usize>> {
        let mut queue = PrefillQueue::new(0.0);
        let (events, _open) = tokio::sync::mpsc::unbounded_channel();
        let probes = prompts.iter().map(|&(resume, len)| {
            let probe = Probe::new(ProbeSpec::default());
            let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(),
                prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(),
                prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(),
                max_tokens: 1, sampling: Default::default(), stop_token_ids: Vec::new(), events: events.clone(),
                usage: None, probe: Some(probe.clone()) };
            let plan = plan_points(resume, len, CAP, &[], 0, 0, PointPolicy { gap: 0, boundaries: 0, per_request: 0 });
            let lease = KvReserve::new(ReserveConfig::new(16_384, 0, -1, 1 << 20).unwrap(), 64)
                .lease(len, 1, 1, usize::MAX).unwrap();
            queue.push(prompt(job, vec![1; len], resume, plan, lease));
            probe
        }).collect::<Vec<_>>();
        while !queue.is_empty() {
            let finished = queue.round_packed(CAP, 8, |p| chunk(p).map(|(_, rows)| rows), |_, _| true, |group| {
                let rows = group.iter().map(|p| chunk(p).map_or(0, |(_, rows)| rows)).collect::<Vec<_>>();
                let step_rows = rows.iter().sum();
                group.iter_mut().zip(rows)
                    .map(|(p, rows)| Ok(if rows == 0 { Chunk::Done } else { step(p, rows, step_rows) })).collect()
            });
            assert!(finished.iter().all(|(_, result)| result.is_ok()));
        }
        probes.iter().map(|probe| probe.record().prefill_steps).collect()
    };
    assert_eq!(run(&[(0, 300)]), [[300]], "alone");
    assert_eq!(run(&[(0, 300), (0, 200)]), [[500], [500]], "packed");
    assert_eq!(run(&[(0, 2500)]), [[1024, 1024, 452]], "split");
    assert_eq!(run(&[(0, 1100), (0, 300)]), [vec![1024, 376], vec![376]], "split, its rest packed");
    assert_eq!(run(&[(1000, 1300), (0, 200)]), [[500], [500]], "after a restore, packed");
    assert_eq!(run(&[(1000, 1300)]), [[300]], "after a restore, alone");
    assert_eq!(run(&[(700, 700)]), [[0usize; 0]], "restored whole");
}
