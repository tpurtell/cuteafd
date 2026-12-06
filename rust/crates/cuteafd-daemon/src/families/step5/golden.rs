//! Target diagnostics. Cache publication is confined to the explicit prefix-state check.
use super::{
    cache::CacheRank,
    chain::TargetChain,
    head::{HeadPlan, TargetHeadOwner},
    prefix::{Frontier, Placement, Step5Prefix},
    transaction::{Staging, Step},
};
use crate::shared::{
    memory::{device::{Allocation, Device}, Tag},
    golden_scores::scored_nll,
    placement::{spark_rings, SparkAdmission},
    spark_intake::SparkLink,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, SparkEndpoint};
use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use cuteafd_hostcache::copy::StubCopyEngine;
use cuteafd_loader::{
    plan::{checkpoint::Checkpoint, families::step5::Config},
    serving_capacity::step5::Step5CacheLayout,
};
use cuteafd_transport::{
    expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
    worker_selection::ModelAdmission,
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind, TcpTransportConfig,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{cell::RefCell, net::SocketAddr, os::unix::fs::FileExt, path::PathBuf};

const H: usize = 4096;
const FP8_REVISION: &str = "364b3b03fed2477aa0953fe855a2c4c8c48ee3cc";
const NVFP4_REVISION: &str = "bc246cc2848e17b37f377eda8fd825c5b3018d1f";
/// wrldsuksgo2mars/Step-5-Preview-EXL3-K4-Core-K6, immutable published revision.
const EXL3_REVISION: &str = "83d47a384eabc07ea6fcfaac4779b0e5f013ce89";
const HQA_REVISION: &str = "61f9275e7f604cb11a5ae9a64a07ff1c600174b7";
/// wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC, immutable published revision and cuteafd-mc.json SHA-256.
const MC_REVISION: &str = "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4";
const MC_MANIFEST_SHA256: &str = "849bf2f08af90bcb68e26f2c8e6f0240ec4aaec284495a29d48e9b21429b04f1";
const BF16_REVISION: &str = "7734b7ffac118d70d8398bfa3eb0fab007eb45b1";

#[derive(Debug, Clone, clap::Args)]
pub(crate) struct GoldenArgs {
    #[command(flatten)]
    pub(crate) attention: crate::cli::CoreViewArgs,
    /// `GQA_KV_CACHE`: same immutable target KV storage as serving.
    #[arg(long = "gqa-kv-cache", default_value = "fp8")]
    kv_cache: cuteafd_core::GqaPlaneKvLayout,
    #[arg(long)]
    pub(crate) snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    native_lib: Option<PathBuf>,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    manifest: PathBuf,
    /// Pinned reference export, or a directory with only tokens.bin for self-comparison NLL.
    #[arg(long, required_unless_present = "graph_oracle")]
    golden: Option<PathBuf>,
    #[arg(long, required_unless_present_any = ["graph_oracle", "nll"])]
    window: Option<String>,
    /// Compare every target logit bit with eager, capture and replay from one restored prompt.
    #[arg(long, requires = "split_device", conflicts_with_all = ["golden", "window", "nll",
        "prefix_state", "fp8_diagnostic_reference", "compare_layers", "compare_final_norm",
        "save_logits", "dump_residuals", "dump_layers", "dump_layer0", "poison_scratch",
        "prefill", "prefill_units", "prefill_waves"])]
    graph_oracle: bool,
    /// `DECODE_GRAPH_BUCKETS` for `--graph-oracle`: `on` captures zero-waste
    /// section rungs and also replays them below the rung (3, 7, 33).
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto,
        requires = "graph_oracle")]
    decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[arg(long, value_delimiter = ',')]
    peers: Vec<SocketAddr>,
    /// Last target layer, inclusive; logits require the complete target through layer 91.
    #[arg(long, default_value_t = 87)]
    last_layer: usize,
    /// Cold prefix rows (one unit, or the admitted --prefill-units span).
    #[arg(long)]
    prefill: Option<usize>,
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// Shared native pipeline qualification on two distinct devices.
    #[arg(long, conflicts_with = "prefix_state")]
    split_device: Option<i32>,
    /// Poison reusable target scratch between layers; logits must remain byte-exact.
    #[arg(long, requires = "split_device")]
    poison_scratch: bool,
    /// Validate source, reference and routed-layer selection without CUDA.
    #[arg(long)]
    check_headers: bool,
    /// Score complete embedding-to-logits execution against the pinned BF16 reference.
    #[arg(long)]
    nll: bool,
    /// Isolate engine error with native FP8 arithmetic; BF16 remains the fidelity root.
    #[arg(long)]
    fp8_diagnostic_reference: bool,
    /// Compare retained outputs from the same cold target execution.
    #[arg(long, value_delimiter = ',', requires = "nll", conflicts_with = "prefix_state")]
    compare_layers: Vec<usize>,
    /// Compare the post-layer-91 BF16 final-norm plane to an explicit reference export.
    #[arg(long, requires = "nll", conflicts_with = "prefix_state")]
    compare_final_norm: bool,
    /// Save every input row's F32 logits and U32 tokens in the shared golden format.
    #[arg(long, requires = "nll", conflicts_with = "prefix_state")]
    save_logits: Option<PathBuf>,
    /// Save selected post-layer F32 rows and the final BF16 norm expanded to F32.
    #[arg(long, requires_all = ["nll", "dump_layers"], conflicts_with = "prefix_state")]
    dump_residuals: Option<PathBuf>,
    /// Increasing target layer IDs to dump; independent of reference hidden fixtures.
    #[arg(long, value_delimiter = ',', requires = "dump_residuals")]
    dump_layers: Vec<usize>,
    /// Compare real cold/shared-prefix canonical state and an identical continuation.
    #[arg(long, requires = "nll")]
    prefix_state: bool,
    /// Run the shared target as prefill units of these rows (PLAN "Prefill
    /// contract"); with --prefill-waves, N units in flight. Same cuts at
    /// N=1 and N=2 must give byte-identical logits.
    #[arg(long, requires = "split_device")]
    prefill_units: Option<usize>,
    #[arg(long, default_value_t = 1, requires = "prefill_units", value_parser = clap::value_parser!(u8).range(1..=4))]
    prefill_waves: u8,
    /// Worker-free layer-zero boundary diagnostic, without scoring or state publication.
    #[arg(long, conflicts_with_all = ["nll", "prefix_state", "save_logits", "dump_residuals", "compare_final_norm"])]
    dump_layer0: Option<PathBuf>,
}

fn diagnostic_selection(args: &GoldenArgs) -> Result<()> {

    ensure!(args.dump_layer0.is_none() || (args.last_layer == 0 && !args.nll
        && !args.prefix_state && args.peers.is_empty() && args.compare_layers.is_empty()
        && args.save_logits.is_none() && args.dump_residuals.is_none() && !args.compare_final_norm),
        "layer-zero dump requires --last-layer 0, no peers, scoring, or full-target diagnostics");
    ensure!(args.last_layer != 0 || args.dump_layer0.is_some(), "layer zero requires --dump-layer0");
    ensure!(args.split_device.is_none() || args.dump_layer0.is_some() || ((args.nll || args.graph_oracle) && args.last_layer == 91),
        "shared execution requires full NLL or layer-zero diagnostic");
    let writes = args.save_logits.is_some() || args.dump_residuals.is_some();
    ensure!(!writes || (args.nll && args.last_layer == 91 && !args.prefix_state),
        "Step-5 diagnostic outputs require complete cold NLL mode");
    ensure!(args.dump_residuals.is_some() != args.dump_layers.is_empty()
        && args.dump_layers.iter().all(|&layer| layer <= args.last_layer)
        && args.dump_layers.windows(2).all(|layers| layers[0] < layers[1]),
        "residual dump layers must be nonempty, increasing, executed, and paired with --dump-residuals");
    Ok(())
}

fn write_f32(path: PathBuf, values: &[f32], rows: usize, width: usize) -> Result<()> {
    ensure!(rows > 0 && width > 0 && rows.checked_mul(width) == Some(values.len())
        && values.iter().all(|v| v.is_finite()), "diagnostic F32 shape/finite mismatch");
    std::fs::write(path, values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_diagnostics(
    args: &GoldenArgs, view: &cuteafd_loader::plan::checkpoint::CheckpointView,
    tokens: &[u32], positions: &[usize], vocab: usize,
    logits: Option<&[f32]>, normalized: Option<&[f32]>,
    mut residual: impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<()> {
    diagnostic_selection(args)?;
    if args.save_logits.is_none() && args.dump_residuals.is_none() { return Ok(()); }
    ensure!(!tokens.is_empty() && tokens.iter().all(|&t| (t as usize) < vocab)
        && !positions.is_empty() && positions.iter().all(|&p| p > 0 && p < tokens.len())
        && positions.windows(2).all(|p| p[0] < p[1]), "diagnostic token/scored positions mismatch");
    let identity = serde_json::json!({
        "core_view": view.declared_view(), "view_fingerprint": view.fingerprint(),
    });
    let token_bytes = tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    if let Some(dir) = &args.save_logits {
        std::fs::create_dir_all(dir)?;
        let meta = dir.join("logits.meta.json");
        if meta.exists() { std::fs::remove_file(&meta)?; }
        if let Some(logits) = logits {
            write_f32(dir.join("logits.bin"), logits, tokens.len(), vocab)?;
        } else {
            ensure!(std::fs::metadata(dir.join("logits.bin"))?.len() == (tokens.len() * vocab * 4) as u64,
                "streamed Step-5 diagnostic logits incomplete");
        }
        std::fs::write(dir.join("tokens.bin"), &token_bytes)?;
        std::fs::write(meta, serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "cuteafd.step5.logits/1", "checkpoint": identity,
            "window": args.window, "kv_cache": args.kv_cache,
            "rows": tokens.len(), "width": vocab, "dtype": "F32", "byte_order": "little",
            "logits": "logits.bin", "tokens": "tokens.bin", "token_dtype": "U32",
            "scored_target_positions": positions, "logits_row_target_offset": 1, "complete": true
        }))?)?;
    }
    if let Some(dir) = &args.dump_residuals {
        let normalized = normalized.context("residual dump requires final normalized head input")?;
        std::fs::create_dir_all(dir)?;
        // Metadata is published last, so a failed dump is never marked complete.
        let meta = dir.join("meta.json");
        if meta.exists() { std::fs::remove_file(&meta)?; }
        for &layer in &args.dump_layers {
            write_f32(dir.join(format!("layer{layer:02}.bin")), &residual(layer)?, tokens.len(), H)?;
        }
        write_f32(dir.join("final_norm.bin"), normalized, tokens.len(), H)?;
        std::fs::write(dir.join("tokens.bin"), token_bytes)?;
        std::fs::write(dir.join("positions.bin"), (0..tokens.len() as u32)
            .flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
        std::fs::write(meta, serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "cuteafd.step5.residuals/1", "checkpoint": identity,
            "window": args.window, "kv_cache": args.kv_cache,
            "rows": tokens.len(), "width": H, "dtype": "F32", "byte_order": "little",
            "positions": "positions.bin", "position_dtype": "U32", "tokens": "tokens.bin",
            "layers": args.dump_layers, "layer_pattern": "layerNN.bin",
            "final_norm": "final_norm.bin", "final_norm_source_dtype": "BF16",
            "scored_target_positions": positions, "logits_row_target_offset": 1,
            "complete": true
        }))?)?;
    }
    Ok(())
}

fn selection(last: usize, peers: usize, hosted: &[usize], nll: bool) -> Result<()> {
    ensure!((3..=91).contains(&last), "Step-5 golden supports target layers 3..91");
    ensure!(peers > 0, "Step-5 golden needs real Spark experts");
    let final_routed = last.min(90);
    ensure!(hosted == (3..=final_routed).collect::<Vec<_>>(),
        "Step-5 golden hosted experts must exactly cover layers 3..{final_routed}");
    ensure!(!nll || last == 91, "NLL/KL requires complete target execution through dense layer 91");
    Ok(())
}

fn selected_layers() -> Result<Vec<usize>> {
    std::env::var("CUTEAFD_GOLDEN_EXPERT_LAYERS")
        .context("golden-run must select --expert-layers")?
        .split(',')
        .map(|s| s.parse().context("invalid hosted expert layer"))
        .collect()
}

pub(super) fn reference_identity(meta: &Value, fp8_diagnostic: bool) -> Result<()> {
    let (checkpoint, revision) = if fp8_diagnostic {
        ("stepfun-ai/Step-5-Preview", FP8_REVISION)
    } else {
        ("stepfun-ai/Step-5-Preview-BF16", BF16_REVISION)
    };
    ensure!(
        meta["schema"] == "cuteafd.fidelity.golden/2"
            && meta["family"] == "step5"
            && meta["checkpoint"] == checkpoint
            && meta["snapshot_identity"]["snapshot_revision"] == revision
            && meta["mtp"] == false,
        "Step-5 golden requires the explicitly selected pinned official target reference"
    );
    if fp8_diagnostic {
        ensure!(meta["diagnostic_only"] == true
            && meta["fidelity_root"] == "stepfun-ai/Step-5-Preview-BF16"
            && meta["expert_arithmetic"] == "official act_quant + block-scaled fp8_gemm"
            && meta["diagnostic_bf16_set_sha256"].as_str().is_some_and(|s|
                s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())),
            "native FP8 diagnostic provenance missing or mismatched");
    } else {
        ensure!(meta["diagnostic_only"] != true, "diagnostic reference cannot replace fidelity root");
    }
    let source = &meta["source_pin"];
    for (field, expected) in [
        ("revision", revision),
        (
            "model_sha256",
            "330a166878910b21e37f65669033a84fcaada3b58d7903fc16ef55c496cb1ea5",
        ),
        (
            "kernel_sha256",
            "2cd01d57d2d135397d2fd36c203684af7564b5e6c6f5d3853b3d35bedeb548be",
        ),
        (
            "vision_encoder_sha256",
            "8943ee555ffd2a32213f6f9f0a7146d1f49566c65c8b7691c37055208cdb6b53",
        ),
    ] {
        ensure!(
            source[field] == expected,
            "Step-5 reference source pin differs: {field}"
        );
    }
    for field in ["tokenizer_sha256", "config_sha256"] {
        ensure!(
            meta["snapshot_identity"][field]
                .as_str()
                .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())),
            "missing reference identity: {field}"
        );
    }
    let proof = &meta["prefix_qualification"];
    ensure!(
        proof["schema"] == "cuteafd.fidelity.prefix/1"
            && proof["family"] == "step5"
            && proof["set_sha256"] == meta["set_sha256"]
            && meta["set_sha256"].is_string()
            && proof["snapshot_identity"] == meta["snapshot_identity"]
            && proof["passed"] == true
            && proof["finite"] == true
            && proof["rows"] == 512
            && proof["different_rows"] == serde_json::json!([])
            && proof["argmax_disagreements"] == 0
            && proof["lengths"] == serde_json::json!([576, 640])
            && proof["score_from"] == 64
            && proof["fixed_rows"] == 128,
        "Step-5 reference prefix-invariance proof missing or mismatched"
    );
    Ok(())
}

struct Reference {
    tokens: Vec<u32>,
    expected: Vec<f32>,
    logits: Option<crate::shared::golden_scores::ReferenceRows>,
    positions: Vec<usize>,
    hidden: Vec<(usize, Vec<f32>)>,
    final_norm: Option<Vec<f32>>,
}

fn hidden_reference(folder: &std::path::Path, layer: usize, full_rows: usize, rows: usize) -> Result<Vec<f32>> {
    hidden_file(folder.join(format!("layer{layer:02}.bin")), full_rows, rows)
}

fn hidden_file(path: PathBuf, full_rows: usize, rows: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    ensure!(bytes.len() == full_rows * H * 4, "reference layer shape must cover every input row");
    let values: Vec<_> = bytes[..rows * H * 4].chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    ensure!(values.iter().all(|v| v.is_finite()), "nonfinite reference hidden payload");
    Ok(values)
}

fn hidden_metrics(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    ensure!(!actual.is_empty() && actual.len() == expected.len()
        && actual.iter().chain(expected).all(|v| v.is_finite()), "hidden comparison shape/finite mismatch");
    let (mut error, mut norm, mut dot, mut ours) = (0., 0., 0., 0.);
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (f64::from(a), f64::from(b));
        error += (a - b).powi(2);
        norm += b * b;
        dot += a * b;
        ours += a * a;
    }
    ensure!(norm > 0. && ours > 0., "zero hidden state norm");
    Ok((dot / (norm * ours).sqrt(), (error / norm).sqrt()))
}

fn token_only(args: &GoldenArgs) -> Result<bool> {
    let Some(golden) = &args.golden else { return Ok(false); };
    match std::fs::symlink_metadata(golden.join("meta.json")) {
        Ok(_) => Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(args.nll),
        Err(error) => Err(error.into()),
    }
}

fn reference(args: &GoldenArgs, vocab: usize) -> Result<Reference> {
    let golden = args.golden.as_ref().context("--golden required outside graph oracle")?;
    if token_only(args)? {
        ensure!(args.compare_layers.is_empty() && !args.compare_final_norm && !args.fp8_diagnostic_reference
            && !args.prefix_state, "token-only NLL cannot qualify reference-dependent diagnostics");
        let bytes = std::fs::read(golden.join("tokens.bin"))?;
        ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "invalid golden token extent");
        let mut tokens = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        let rows = args.prefill.unwrap_or(tokens.len());
        ensure!((2..=4096).contains(&rows) && rows <= tokens.len(), "token-only NLL requires 2..4096 rows");
        ensure!(tokens.iter().all(|&t| (t as usize) < vocab), "reference token outside vocabulary");
        tokens.truncate(rows);
        return Ok(Reference { positions: (1..rows).collect(), tokens, expected: vec![], logits: None, hidden: vec![], final_norm: None });
    }
    let window = args.window.as_deref().context("--window required for pinned reference")?;
    ensure!(
        !window.is_empty()
            && window.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(&c)),
        "invalid golden window id"
    );
    let meta: Value = serde_json::from_slice(&std::fs::read(golden.join("meta.json"))?)?;
    reference_identity(&meta, args.fp8_diagnostic_reference)?;
    let tokenizer = format!(
        "{:x}",
        Sha256::digest(std::fs::read(args.snapshot.join("tokenizer.json"))?)
    );
    ensure!(
        meta["snapshot_identity"]["tokenizer_sha256"] == tokenizer,
        "reference tokenizer differs from target"
    );
    let folder = golden.join("windows").join(&window);
    let entry = meta["windows"].as_array().context("golden windows")?
        .iter().find(|w| w["id"] == window && w["path"] == format!("windows/{}", window))
        .context("window missing from reference inventory")?;
    let bytes = std::fs::read(folder.join("tokens.bin"))?;
    ensure!(
        !bytes.is_empty() && bytes.len() % 4 == 0,
        "invalid golden token extent"
    );
    let mut tokens: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let rows = args.prefill.unwrap_or(tokens.len());
    let capacity = if let Some(unit) = args.prefill_units {
        use cuteafd_loader::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides};
        prefill_shape(args.peers.len(), cuteafd_loader::plan::Family::prefill_limits(&cuteafd_loader::plan::families::step5::STEP5), PrefillOverrides {
            unit_rows: Some(unit as u64), waves: Some(u64::from(args.prefill_waves)), span_rows: None, reserve_rows: None,
        })?.span_rows as usize
    } else { 4096 };
    ensure!((1..=capacity).contains(&rows) && rows <= tokens.len(),
        "cold Step-5 golden reference rows exceed admitted capacity {capacity}");
    ensure!(tokens.iter().all(|&t| (t as usize) < vocab), "reference token outside vocabulary");
    ensure!(args.compare_layers.iter().all(|&layer| layer <= args.last_layer)
        && args.compare_layers.windows(2).all(|layers| layers[0] < layers[1])
        && (args.compare_layers.is_empty() || (args.nll && !args.prefix_state)),
        "hidden comparison layers must be increasing, executed, and use cold NLL mode");
    let hidden = args.compare_layers.iter().map(|&layer|
        Ok((layer, hidden_reference(&folder, layer, tokens.len(), rows)?)))
        .collect::<Result<Vec<_>>>()?;
    ensure!(!args.compare_final_norm || (args.nll && !args.prefix_state),
        "final norm comparison requires cold NLL mode");
    let final_norm = args.compare_final_norm.then(||
        hidden_file(folder.join("final_norm.bin"), tokens.len(), rows)).transpose()?;
    if args.fp8_diagnostic_reference && (args.compare_final_norm || args.compare_layers.iter().any(|l| (88..=90).contains(l))) {
        let tail: Value = serde_json::from_slice(&std::fs::read(golden.join("tail-diagnostic.json"))?)?;
        let source_sha = format!("{:x}", Sha256::digest(std::fs::read(golden.join("meta.json"))?));
        ensure!(tail["schema"] == "cuteafd.step5.tail-diagnostic/1" && tail["diagnostic_only"] == true
            && tail["source_meta_sha256"] == source_sha && tail["original_layer91_byte_exact"] == true,
            "tail continuation provenance missing or mismatched");
        let files = args.compare_layers.iter().filter(|&l| (88..=90).contains(l))
            .map(|l| format!("layer{l:02}.bin"))
            .chain(args.compare_final_norm.then_some("final_norm.bin".into()));
        for file in files {
            let sha = format!("{:x}", Sha256::digest(std::fs::read(folder.join(&file))?));
            ensure!(tail["files"][format!("windows/{}/{file}", window)] == sha,
                "tail diagnostic payload digest differs: {file}");
        }
    }
    let mut logits = None;
    let (expected, positions) = if args.dump_layer0.is_some() {
        (vec![], vec![])
    } else if args.nll {
        ensure!(entry["vocab"].as_u64() == Some(vocab as u64), "reference vocabulary mismatch");
        let positions = entry["positions"].as_array().context("missing scored positions")?.iter()
            .map(|p| usize::try_from(p.as_u64().context("invalid scored position")?).map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;
        ensure!(!positions.is_empty() && positions.iter().all(|&p| p > 0 && p < tokens.len())
            && positions.windows(2).all(|p| p[0] < p[1]), "invalid scored positions");
        let reference = crate::shared::golden_scores::ReferenceRows::open(
            &folder.join("logits.bin"), positions.len(), vocab, false)?.unwrap();
        let scored = positions.partition_point(|&p| p < rows);
        ensure!(scored > 0, "selected prefix has no scored reference positions");
        for row in 0..scored { reference.row(row)?; }
        logits = Some(reference);
        (vec![], positions[..scored].to_vec())
    } else {
        (hidden_reference(&folder, args.last_layer, tokens.len(), rows)?, vec![])
    };
    ensure!(expected.iter().all(|v| v.is_finite()), "nonfinite reference payload");
    tokens.truncate(rows);
    Ok(Reference { tokens, expected, logits, positions, hidden, final_norm })
}

fn embedding_rows(checkpoint: &Checkpoint, tokens: &[u32], vocab: usize) -> Result<Vec<u8>> {
    let tensor = checkpoint
        .tensors
        .iter()
        .find(|t| t.meta.name == "model.embed_tokens.weight")
        .context("target embedding")?;
    ensure!(
        tensor.meta.dtype == cuteafd_core::DType::Bf16
            && tensor.meta.shape == [vocab, H]
            && tokens.iter().all(|&t| (t as usize) < vocab),
        "native embedding shape/dtype/token extent"
    );
    let file = std::fs::File::open(checkpoint.snapshot.join(&tensor.shard))?;
    let mut result = Vec::with_capacity(tokens.len() * H * 4);
    let mut row = vec![0; H * 2];
    // One cold golden input, not a serving embedding fallback or expert host hop.
    for &token in tokens {
        file.read_exact_at(
            &mut row,
            tensor.meta.byte_offset + u64::from(token) * (H * 2) as u64,
        )?;
        result.extend(row.chunks_exact(2).flat_map(|b| {
            (u32::from(u16::from_le_bytes(b.try_into().unwrap())) << 16).to_le_bytes()
        }));
    }
    Ok(result)
}

pub(super) fn request(
    layer: usize,
    rows: usize,
    dtype: ExpertV2Dtype,
    routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    let mut request = ExpertProtocolV2Request::new_bytes(
        layer as u64 + 1,
        17,
        layer as u32,
        H as u32,
        dtype,
        (0..rows as u32)
            .map(|row| ExpertProtocolV2RowDescriptor {
                row_id: row as u64,
                source_kind: ExpertV2SourceKind::Prefill,
                source_request_id: 1,
                token_position: row as u64,
                route_offset: row * 8,
                route_count: 8,
            })
            .collect(),
        routes,
        wire,
    )?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

fn expert_admission(args: &GoldenArgs, view: &cuteafd_loader::plan::checkpoint::CheckpointView,
    rows: usize, layers: &[usize])
    -> Result<(SparkAdmission, SparkWorld, TcpTransportConfig, super::experts::StepExperts)> {
    let world = SparkWorld::canonical(args.peers.len())?;
    let packages = PathBuf::from(std::env::var("CUTEAFD_GOLDEN_SPARK_PACKAGES")?);
    let catalog = cuteafd_loader::read_expert_catalog_view(view)?;
    let format = super::experts::StepExperts::from_catalog(&catalog)?;
    let metadata: Value = serde_json::from_slice(&std::fs::read(
        format.package_manifest(&packages.join("lib"))?)?)?;
    let exports = match &format {
        super::experts::StepExperts::Native(_) => {
            let layout = &metadata["layouts"][format!("tp{}", args.peers.len())];
            ensure!(
                layout["hidden"] == H
                    && layout["experts"] == 352
                    && layout["top_k"] == 8
                    && layout["intermediate"] == 1536
                    && layout["slice"] == 1536 / args.peers.len()
                    && layout["tp"] == args.peers.len(),
                "sealed Step-5 FP8 TP geometry"
            );
            super::serve::package_exports(&serde_json::json!({"layouts": {"tp": layout.clone()}}))?
        }
        super::experts::StepExperts::Exl3(..) => format.exports(&metadata)?,
    };
    let unit = args.prefill_units.unwrap_or(rows);
    let config = TcpTransportConfig::default();
    let admission = SparkAdmission::plan_view(
        view,
        ExpertGeometry::STEP5,
        Some(&catalog),
        &cuteafd_loader::placement::SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: layers.to_vec(),
            spark_ranks: args.peers.len(),
            prefill_lanes: 1,
        },
        args.peers.len(),
        super::serve::spark_model(&exports,
            SparkEndpoint { ring_depth: None, capacity: u32::try_from(unit)?, ingress: format.ingress(), partial_reply_bytes: None },
            u64::from(args.prefill_waves), 1, config.max_frame_bytes)?,
        None,
    )?;
    Ok((admission, world, config, format))
}

/// Goldens and serving join the same admitted Spark push group. The load
/// closure allocates/records final owners before membership; no mount retry.
fn load_with_experts<'a, T>(args: &GoldenArgs, checkpoint: &Checkpoint,
    devices: &[Device<'a>], rows: usize, layers: &[usize], load: impl FnOnce() -> Result<T>)
    -> Result<(T, SparkWorld, TcpTransportConfig, super::experts::StepExperts)> {
    use crate::shared::experts::rtx::{dense, push::{CoordinatorPush, PushPolicy}};
    let view = checkpoint.view.as_ref().context("Step-5 golden selected view")?;
    let (admission, world, config, format) = expert_admission(args, view, rows, layers)?;
    let policy = PushPolicy::for_snapshot(view.snapshot())?;
    let catalog = cuteafd_loader::read_expert_catalog_view(view)?;
    let mut load = Some(load);
    let planned = policy.plan(|| -> Result<_> {
        ensure!(admission.coordinator_pushes(), "Step-5 golden requires admitted coordinator push");
        let (owners, records) = dense::recording(load.take().context("golden load closure")?)?;
        let dense = dense::plan_records(view.snapshot(), records, devices, args.peers.len())?;
        let contract = cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract::from_checkpoint(checkpoint)?;
        let cfg = Config::parse(checkpoint)?;
        let (push, streams, ranks) = CoordinatorPush::prepare_view(view, Some(&catalog), devices.len(), None)?;
        Ok((owners, dense, push, (streams, ranks)))
    })?;
    let (loaded, pending) = match planned {
        Some((owners, dense, push, ranks)) => {
            let pending = admission.start_with(&args.peers, Some(ranks))?;
            let loaded = crate::shared::placement::load_while_admitting(Some(pending), || {
                let (received, ()) = push.receive_with(devices.to_vec(), Some(&catalog), args.peers.len(), Some(Ok(dense)), || ());
                policy.committed(received)?;
                Ok(owners)
            })?;
            (loaded, None)
        }
        None => (load.take().context("golden mount load closure")?()?, Some(admission.start(&args.peers)?)),
    };
    if let Some(pending) = pending { crate::shared::placement::load_while_admitting(Some(pending), || Ok(()))?; }
    cuteafd_transport::worker_selection::require_peer_clients(&args.peers,
        SparkEndpoint { ring_depth: None, capacity: args.prefill_units.unwrap_or(rows) as u32,
            ingress: format.ingress(), partial_reply_bytes: None }, 1)?;
    Ok((loaded, world, config, format))
}

fn load_embedding_rows(device: Device<'_>, checkpoint: &Checkpoint, tokens: &[u32],
    vocab: usize, input: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
    use crate::shared::experts::rtx::dense::{DenseLoad, Job, Rect, Step};
    ensure!(!tokens.is_empty() && tokens.iter().all(|&token| (token as usize) < vocab)
        && input.bytes >= tokens.len() * H * 4, "Step-5 golden embedding extent");
    let dense = DenseLoad::mount(device.library);
    for (row, &token) in tokens.iter().enumerate() {
        let source = Rect::tensor(checkpoint, "model.embed_tokens.weight",
            Some(token as usize..token as usize + 1), None)?;
        ensure!(source.bytes() == H * 2, "Step-5 golden BF16 embedding row");
        let dst = cuteafd_ffi::CuteafdDeviceBuffer { ptr: input.ptr.wrapping_byte_add(row * H * 4),
            bytes: H * 4, ..input };
        device.run(|| dense.step(Step { device: device.id, rects: vec![source],
            jobs: vec![Job::Widen { at: 0, bytes: H * 2, dst }] }, std::ptr::null_mut()))?;
    }
    Ok(())
}

const PREFIX_FRONTIERS: [usize; 5] = [63, 64, 65, 575, 576];

fn prefix_state_bytes(layout: &Step5CacheLayout, rows: usize) -> Result<u64> {
    ensure!(rows > 576, "Step-5 prefix state check needs at least 577 tokens");
    let pages = (rows as u64).div_ceil(64).checked_mul(4)
        .and_then(|n| n.checked_add(4)).context("prefix page capacity overflow")?;
    layout.ranks[0].bytes.checked_add(layout.ranks[0].mark_bytes).and_then(|bytes| bytes.checked_mul(3))
        .and_then(|n| n.checked_add(layout.geometry.ranks[0].persistent_unit_bytes.checked_mul(pages)?))
        .and_then(|n| n.checked_add(Staging::bytes(layout, 0).ok()? as u64))
        .context("prefix state admission overflow")
}

fn read_buffer(stream: &crate::shared::memory::device::Stream<'_>, buffer: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.bytes];
    stream.copy_d2h(&mut bytes, buffer)?;
    Ok(bytes)
}

#[derive(Debug, PartialEq, Eq)]
struct CanonicalState {
    mark: Vec<u8>,
    pages: Vec<Vec<u8>>,
}

fn canonical_state(cache: &RefCell<CacheRank<'_>>, placement: &Placement) -> Result<CanonicalState> {
    let mut owner = cache.borrow_mut();
    // Slot 2 is reserved for inspection, outside the shared pool's two slots.
    owner.capture(placement.sequence, 2, placement.committed as u64)?;
    let mark = read_buffer(&owner.stream, owner.mark_view(2)?)?;
    let mut pages = Vec::new();
    for (logical, &physical) in placement.pages.iter().take(placement.committed.div_ceil(64)).enumerate() {
        let live = (placement.committed - logical * 64).min(64);
        for (plane, visible) in owner.page_parts(physical, live as u64)? {
            let mut bytes = read_buffer(&owner.stream, plane)?;
            bytes.truncate(visible);
            pages.push(bytes);
        }
    }
    Ok(CanonicalState { mark, pages })
}

#[allow(clippy::too_many_arguments)]
fn committed_step<'a>(
    checkpoint: &Checkpoint, vocab: usize, tokens: &[u32], chain: &mut TargetChain<'a>,
    cache: &RefCell<CacheRank<'a>>, staging: &Staging<'a>,
    pool: &RefCell<PrefixCache<StubCopyEngine, Frontier>>, placement: &mut Placement,
    input: &Allocation<'a>, link: &RefCell<SparkLink<'a>>,
) -> Result<Vec<u8>> {
    let device = cache.borrow().stream.device;
    device.run(|| device.library.copy_h2d(input.buffer, &embedding_rows(checkpoint, tokens, vocab)?))?;
    let mut step = Step::begin(vec![cache], vec![staging], pool, placement, tokens.len())?;
    chain.enqueue_step(&mut step, 0, input, Some((link, request as super::routed::GateRequest)))?;
    cache.borrow().drain()?;
    crate::shared::spark_waves::healthy()?;
    step.publish(tokens.len())?;
    let mut output = chain.output(91)?;
    output.bytes = tokens.len() * H * 4;
    let hidden = read_buffer(&cache.borrow().stream, output)?;
    ensure!(hidden.chunks_exact(4).all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
        "nonfinite Step-5 prefix continuation");
    Ok(hidden)
}

#[allow(clippy::too_many_arguments)]
fn check_prefix_state<'a>(
    device: Device<'a>, programs: &'a cuteafd_ffi::programs::Programs<'a>,
    checkpoint: &Checkpoint, cfg: &Config, tokens: &[u32], chain: &mut TargetChain<'a>,
    kv_format: cuteafd_core::GqaPlaneKvLayout,
    input: &Allocation<'a>, link: &RefCell<SparkLink<'a>>, available: usize,
) -> Result<()> {
    let shape = Step5CacheLayout::new(cfg, 1, tokens.len() as u64, 0, tokens.len() as u64, tokens.len() as u64, kv_format)?;
    prefix_state_bytes(&shape, tokens.len())?;
    let pages = tokens.len().div_ceil(64) * 4 + 4;
    for frontier in PREFIX_FRONTIERS {
        let cache = RefCell::new(CacheRank::new(device, shape.clone(), 0, 3, 3, pages as u64, available)?);
        let staging = Staging::new(device, programs, &cache.borrow(), available)?;
        let family = Step5Prefix::new(vec![&cache])?;
        let pool = RefCell::new(PrefixCache::<StubCopyEngine, Frontier>::new(family.layout(),
            PrefixConfig { entries: 1, mark_slots: 2, keep_logits: false, min_tokens: 1 }, None)?);
        let mut source = pool.borrow_mut().admit_cold(&family, frontier, frontier + 1,
            |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?.placement;
        committed_step(checkpoint, cfg.vocab, &tokens[..frontier], chain, &cache, &staging,
            &pool, &mut source, input, link)?;
        let expected = canonical_state(&cache, &source)?;
        ensure!(pool.borrow_mut().capture(&family, SnapshotKind::Prompt, &tokens[..frontier], &source, After::default())?,
            "Step-5 diagnostic snapshot was not retained");
        let mut cold = pool.borrow_mut().admit_cold(&family, frontier, frontier + 1,
            |pages| Placement { media: None, pages, sequence: 1, committed: 0 })?.placement;
        committed_step(checkpoint, cfg.vocab, &tokens[..frontier], chain, &cache, &staging,
            &pool, &mut cold, input, link)?;
        ensure!(expected == canonical_state(&cache, &cold)?,
            "Step-5 independently cold state differs at {frontier}");
        let admitted = pool.borrow_mut().admit(&family, &tokens[..frontier + 1], frontier + 1, false,
            |pages| Placement { media: None, pages, sequence: 2, committed: 0 })?;
        ensure!(admitted.resume == frontier && admitted.source.as_ref().is_some_and(|s|
            !s.partial && s.frontier == frontier && s.plan.exact()),
            "Step-5 expected deepest exact prefix hit at {frontier}");
        let mut restored = admitted.placement;
        ensure!(expected == canonical_state(&cache, &restored)?,
            "Step-5 restored canonical mark or live CSA rows differ at {frontier}");
        let cold_hidden = committed_step(checkpoint, cfg.vocab, &tokens[frontier..frontier + 1],
            chain, &cache, &staging, &pool, &mut cold, input, link)?;
        let restored_hidden = committed_step(checkpoint, cfg.vocab, &tokens[frontier..frontier + 1],
            chain, &cache, &staging, &pool, &mut restored, input, link)?;
        ensure!(cold_hidden == restored_hidden, "Step-5 continuation hidden bytes differ at {frontier}");
        ensure!(canonical_state(&cache, &cold)? == canonical_state(&cache, &restored)?,
            "Step-5 continuation canonical state differs at {frontier}");
        ensure!(expected == canonical_state(&cache, &source)?,
            "Step-5 continuation mutated retained source at {frontier}");
        println!("Step-5 exact-prefix diagnostic frontier={frontier} canonical_mark_bytes={} live_csa_planes={} continuation_rows=1 byte_exact=true (no serving/lossless qualification)", expected.mark.len(), expected.pages.len());
        for placement in [&source, &cold, &restored] { pool.borrow_mut().release(&family, &placement.pages)?; }
        pool.borrow_mut().clear(&family)?;
    }
    Ok(())
}

pub(super) fn split_ownership(cfg: &Config, rows: usize) -> Result<cuteafd_loader::plan::families::step5::ownership::ExecutionOwnership> {
    split_ownership_lanes(cfg, rows, 1)
}

/// `rows` per hop (a unit) and one hop lane per unit in flight.
pub(super) fn split_ownership_lanes(cfg: &Config, rows: usize, lanes: u64)
    -> Result<cuteafd_loader::plan::families::step5::ownership::ExecutionOwnership> {
    use cuteafd_loader::placement::*;
    let modes = (0..cfg.layers).map(|layer| if cfg.full[layer] {
        LayerMode::Whole { gpu: ((layer / 4) % 2) as u8, ffn: FfnMode::Owner }
    } else { LayerMode::HeadSplit }).collect::<Vec<_>>();
    let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: (H * 4) as u64,
        rows: rows as u64, lanes, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
    let placement = cuteafd_loader::placement::Placement { pool_tokens: 0, pool_limits: PoolLimits(vec![]),
        attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![], peer_row_bytes: 0,
        onboard_layers: 0, max_pool_tokens_no_onboard: None, layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Spark }).collect(),
        movables: vec![], expert_ranges: vec![], residual: residual_homes(&modes, &spec)?,
        hops: plan_hops(&modes, &spec)?, tp2: None, draft_experts: None, items: vec![] };
    cuteafd_loader::plan::families::step5::ownership::ExecutionOwnership::new(cfg, 2, LayerExecutionPlan::new(&placement, spec)?)
}

fn shared_diagnostic_verdict(nll: f64, reference_nll: f64, kl: f64, max_kl: f64) -> Result<()> {
    let delta = nll - reference_nll;
    ensure!([nll, reference_nll, delta, kl, max_kl].into_iter().all(f64::is_finite),
        "Step-5 shared diagnostic produced nonfinite scores");
    ensure!(delta <= 0.01 && kl <= 0.03,
        "Step-5 shared diagnostic exceeds stop bar: delta_nll={delta:.12} (<=0.01), mean_kl={kl:.12} (<=0.03)");
    Ok(())
}

pub(super) fn dump_plane(directory: &std::path::Path, name: &str, stream: &crate::shared::memory::device::Stream<'_>,
    buffer: cuteafd_ffi::CuteafdDeviceBuffer, rows: usize, bf16: bool) -> Result<()> {
    let bytes = rows.checked_mul(H).and_then(|n| n.checked_mul(if bf16 { 2 } else { 4 }))
        .context("layer-zero dump extent overflow")?;
    ensure!(buffer.bytes >= bytes, "layer-zero dump buffer extent");
    let raw = read_buffer(stream, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..buffer })?;
    let values = if bf16 {
        raw.chunks_exact(2).map(|v| f32::from_bits((u16::from_le_bytes(v.try_into().unwrap()) as u32) << 16)).collect::<Vec<_>>()
    } else {
        raw.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>()
    };
    write_f32(directory.join(format!("{name}.bin")), &values, rows, H)
}

fn dump_layer0_tail(directory: &std::path::Path, prefix: &str, stream: &crate::shared::memory::device::Stream<'_>,
    attention: &super::swa::SwaLayer<'_>, ffn: &super::ffn::DenseFfn<'_>, rows: usize) -> Result<()> {
    for (name, (buffer, bf16)) in ["attention_output", "post_attention_residual"].into_iter()
        .zip(attention.diagnostic_attention()).chain(
            ["ffn_input", "ffn_normalized_input", "ffn_delta", "post_layer_residual"].into_iter().zip(ffn.diagnostic_planes())) {
        dump_plane(directory, &format!("{prefix}{name}"), stream, buffer, rows, bf16)?;
    }
    Ok(())
}

fn layer0_run(args: &GoldenArgs, checkpoint: &Checkpoint, cfg: &Config, reference: Reference) -> Result<()> {
    use super::execution::Execution;
    let directory = args.dump_layer0.as_ref().context("layer-zero dump directory")?;
    let rows = reference.tokens.len();
    if args.check_headers { println!("Step-5 layer-zero diagnostic headers validated: rows={rows}; no scoring or experts"); return Ok(()); }
    ensure!(args.device >= 0 && args.split_device.is_none_or(|peer| peer >= 0 && peer != args.device),
        "layer-zero device selection");
    std::fs::create_dir_all(directory)?;
    let metadata = directory.join("meta.json");
    if metadata.exists() { std::fs::remove_file(&metadata)?; }
    // SAFETY: sealed runner library outlives every program, stream and allocation.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load_for_experts(
        args.native_lib.as_ref().context("--native-lib required")?, ExpertGeometry::STEP5)? };
    library.cuda_set_device(args.device)?;
    crate::shared::inventory::preload_native_modules(&library)?;
    let programs = library.programs()?.with_manifest(&args.manifest)?;
    let pages = (rows as u64).div_ceil(64) + 1;
    let config = PrefixConfig { entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 1 };
    let shared = args.split_device.is_some();
    if let Some(peer) = args.split_device {
        let devices = [args.device, peer].map(|id| Device { library: &library, id });
        let ownership = split_ownership(cfg, rows)?;
        let layout = Step5CacheLayout::for_execution(cfg, &ownership, rows as u64, 0, rows as u64, rows as u64, args.kv_cache)?;
        let mut available = [0; 2];
        let mut reservations = [0; 2];
        let mut cache_bytes = [0; 2];
        let mut stage_bytes = [0; 2];
        for rank in 0..2 {
            available[rank] = devices[rank].run(|| {
                crate::shared::inventory::preload_native_modules(&library)?;
                library.cuda_memory_info()
            })?.0 as u64;
            cache_bytes[rank] = layout.ranks[rank].bytes + layout.geometry.ranks[rank].persistent_unit_bytes * pages;
            stage_bytes[rank] = Staging::bytes(&layout, rank)? as u64;
            let hops = cuteafd_loader::placement::hop_buffer_bytes(ownership.execution().hops(), &ownership.execution().spec(), 2)
                .context("layer-zero hop admission")?;
            reservations[rank] = cache_bytes[rank] + stage_bytes[rank] + hops[rank]
                + (9 * rows * H * 4) as u64 + (4u64 << 30);
            ensure!(Execution::required_bytes_count(&programs, checkpoint, &ownership, rank, rows, 1)?
                + reservations[rank] <= available[rank], "layer-zero rank allocation admission");
        }
        let caches = [RefCell::new(CacheRank::new(devices[0], layout.clone(), 0, 1, 0, pages, cache_bytes[0] as usize)?),
            RefCell::new(CacheRank::new(devices[1], layout, 1, 1, 0, pages, cache_bytes[1] as usize)?)];
        let stages = [Staging::new(devices[0], &programs, &caches[0].borrow(), stage_bytes[0] as usize)?,
            Staging::new(devices[1], &programs, &caches[1].borrow(), stage_bytes[1] as usize)?];
        let family = Step5Prefix::new(vec![&caches[0], &caches[1]])?;
        let pool = RefCell::new(PrefixCache::<StubCopyEngine, Frontier>::new(family.layout(), config, None)?);
        let mut placement = pool.borrow_mut().admit_cold(&family, 1, 1, |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?.placement;
        let execution = Execution::load_count(&programs, checkpoint, ownership, vec![&caches[0], &caches[1]],
            vec![&stages[0], &stages[1]], rows, available.to_vec(), reservations.to_vec(), None, 1, 17)?;
        let input = Allocation::new(devices[0], rows * H * 4, Tag::workspace("step5/golden-input"))?;
        devices[0].run(|| library.copy_h2d(input.buffer, &embedding_rows(checkpoint, &reference.tokens, cfg.vocab)?))?;
        let mut step = Step::begin(vec![&caches[0], &caches[1]], vec![&stages[0], &stages[1]], &pool, &mut placement, rows)?;
        execution.enqueue_layer0(&mut step, &input, directory)?;
        drop(step);
        ensure!(placement.committed == 0, "layer-zero diagnostic must not publish state");
        for rank in 0..2 {
            let (attention, ffn) = execution.diagnostic_layer0(rank)?;
            dump_layer0_tail(directory, &format!("rank{rank}-"), &stages[rank].stream, attention, ffn, rows)?;
        }
    } else {
        let device = Device { library: &library, id: args.device };
        let available = library.cuda_memory_info()?.0 as u64;
        let layout = Step5CacheLayout::new(cfg, 1, rows as u64, 0, rows as u64, rows as u64, args.kv_cache)?;
        let cache_bytes = layout.ranks[0].bytes + layout.geometry.ranks[0].persistent_unit_bytes * pages;
        let staging_bytes = Staging::bytes(&layout, 0)? as u64;
        let reserved = cache_bytes + staging_bytes + (rows * H * 4) as u64 + (4u64 << 30);
        ensure!(TargetChain::required_bytes(&programs, checkpoint, 1, rows)? + reserved <= available,
            "layer-zero old-path allocation admission");
        let cache = RefCell::new(CacheRank::new(device, layout, 0, 1, 0, pages, cache_bytes as usize)?);
        let staging = Staging::new(device, &programs, &cache.borrow(), staging_bytes as usize)?;
        let family = Step5Prefix::new(vec![&cache])?;
        let pool = RefCell::new(PrefixCache::<StubCopyEngine, Frontier>::new(family.layout(), config, None)?);
        let mut placement = pool.borrow_mut().admit_cold(&family, 1, 1, |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?.placement;
        let mut chain = TargetChain::load(device, &programs, checkpoint, 1, rows, available, &[reserved], args.kv_cache)?;
        let input = Allocation::new(device, rows * H * 4, Tag::workspace("step5/golden-input"))?;
        library.copy_h2d(input.buffer, &embedding_rows(checkpoint, &reference.tokens, cfg.vocab)?)?;
        let mut step = Step::begin(vec![&cache], vec![&staging], &pool, &mut placement, rows)?;
        chain.enqueue_step(&mut step, 0, &input, None)?;
        cache.borrow().drain()?;
        drop(step);
        ensure!(placement.committed == 0, "layer-zero diagnostic must not publish state");
        let attention = chain.diagnostic_layer0()?;
        let cache = cache.borrow();
        dump_plane(directory, "attention_input", &cache.stream, attention.diagnostic_norm(), rows, true)?;
        dump_layer0_tail(directory, "", &cache.stream, attention, attention.diagnostic_dense()?, rows)?;
    }
    std::fs::write(directory.join("positions.bin"), (0..rows as u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
    std::fs::write(directory.join("tokens.bin"), reference.tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    std::fs::write(metadata, serde_json::to_vec_pretty(&serde_json::json!({
        "schema": "cuteafd.step5.layer0/1", "rows": rows, "width": H, "dtype": "F32",
        "byte_order": "little", "positions": "positions.bin", "position_dtype": "U32",
        "tokens": "tokens.bin", "shared": shared, "window": args.window, "complete": true,
        "bf16_planes_expanded_losslessly": true, "attention_output": "rounded O projection delta",
        "ffn_delta": "rounded dense down projection before residual addition", "diagnostic_only": true
    }))?)?;
    println!("Step-5 layer-zero boundary diagnostic rows={rows} shared={shared}; no scoring or serving qualification");
    Ok(())
}

fn selected_programs(programs: &cuteafd_ffi::programs::Programs<'_>, checkpoint: &Checkpoint,
    cfg: &Config, ranks: usize, rows: usize, ownership: Option<&cuteafd_loader::plan::families::step5::ownership::ExecutionOwnership>,
    formats: cuteafd_loader::serving_capacity::step5::Step5KvFormats)
    -> Result<(cuteafd_loader::placement::ProgramSet, cuteafd_loader::plan::families::step5::native::NativeSelection)> {
    use cuteafd_loader::plan::families::step5::{coordinator::{CoordinatorContract, RankWeightLayout}, native};
    let contract = CoordinatorContract::from_checkpoint(checkpoint)?;
    let specs = programs.names().map(|name| programs.spec(name)).collect::<Result<Vec<_>>>()?;
    let manifest = cuteafd_loader::placement::inventory::ProgramsManifest::from_specs(specs.into_iter())?;
    let selection = native::NativeSelection::resolve(&contract, cfg, ranks, 0, rows, Some(&manifest))?;
    for rank in 0..ranks {
        let layout = RankWeightLayout::from_contract(&contract, cfg, rank, ranks, ownership)?;
        selection.validate_layout(&layout, rows)?;
    }
    let mut selected = cuteafd_loader::placement::ProgramSet::from_names(
        native::program_prefixes(ranks == 2),
        programs.names().filter(|name| formats.program_enabled(name)),
    );
    selection.augment_programs(&mut selected);
    Ok((selected, selection))
}

fn graph_oracle_policies(
    layout: Option<cuteafd_loader::serving_capacity::step5_graphs::Step5GraphLayout>,
    ranks: usize,
) -> Result<Vec<cuteafd_loader::placement::graph_reserve::Resolved>> {
    graph_oracle_policies_with(ranks, |rank| {
        cuteafd_loader::serving_capacity::step5_graphs::policy(layout, ranks, rank)
    })
}

fn graph_oracle_policies_with(
    ranks: usize,
    mut resolve: impl FnMut(usize) -> std::result::Result<
        cuteafd_loader::placement::graph_reserve::Resolved,
        cuteafd_loader::placement::graph_reserve::Error,
    >,
) -> Result<Vec<cuteafd_loader::placement::graph_reserve::Resolved>> {
    let mut policies = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let policy = resolve(rank)?;
        ensure!(
            policy.bytes > 0,
            "Step-5 graph oracle requires explicit nonzero graph reserve on rank {rank} (source={})",
            policy.source
        );
        policies.push(policy);
    }
    Ok(policies)
}

fn split_run(args: &GoldenArgs, checkpoint: &Checkpoint, cfg: &Config,
    catalog: &cuteafd_loader::OfficialV41Catalog, reference: Reference, layers: &[usize],
    format: &super::experts::StepExperts) -> Result<()> {
    use super::execution::Execution;
    use crate::shared::spark_intake::SparkLink;
    use std::sync::Arc;
    let peer_device = args.split_device.context("Step-5 split device")?;
    ensure!(args.device >= 0 && peer_device >= 0 && args.device != peer_device
        && (args.nll || args.graph_oracle) && args.last_layer == 91 && !args.prefix_state,
        "Step-5 shared golden requires distinct devices and complete cold target");
    let rows = reference.tokens.len();
    // Prefill units: units of `unit` rows, `waves` in flight; else one whole step.
    let (unit, waves) = match args.prefill_units {
        Some(unit) => (unit, usize::from(args.prefill_waves)),
        None => (rows, 1),
    };
    ensure!(unit > 0 && unit <= rows && (unit == rows || unit % 64 == 0), "Step-5 golden prefill units");
    if args.prefill_units.is_some() {
        use cuteafd_loader::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides};
        let shape = prefill_shape(args.peers.len(), cuteafd_loader::plan::Family::prefill_limits(&cuteafd_loader::plan::families::step5::STEP5), PrefillOverrides {
            unit_rows: Some(unit as u64), waves: Some(waves as u64), span_rows: None, reserve_rows: None,
        })?;
        ensure!(rows as u64 <= shape.span_rows, "Step-5 golden rows exceed the admitted unit span");
    }
    // Per-layer retention reads one whole-step output; units score logits only.
    ensure!(args.prefill_units.is_none() || (args.compare_layers.is_empty() && args.dump_layers.is_empty()
        && reference.hidden.is_empty()),
        "Step-5 golden prefill units compare logits, not retained per-layer hidden states");
    let ownership = split_ownership_lanes(cfg, unit, waves as u64)?;
    // Full summary stride exercises the production batched CSA attention graph ABI.
    let context = if args.graph_oracle { cfg.max_context } else { rows as u64 };
    let slots = u64::from(args.graph_oracle);
    let layout = Step5CacheLayout::for_execution(cfg, &ownership, context, 0, rows as u64, rows as u64, args.kv_cache)?;
    let contract = cuteafd_loader::plan::families::step5::coordinator::CoordinatorContract::from_checkpoint(checkpoint)?;
    let graph_layout = cuteafd_loader::serving_capacity::step5_graphs::Step5GraphLayout::resolve(
        catalog, &contract, 2, args.peers.len());
    let graph_policies = args.graph_oracle
        .then(|| graph_oracle_policies(graph_layout, 2))
        .transpose()?;
    if args.check_headers {
        if let Some(policies) = &graph_policies {
            println!(
                "Step-5 shared headers/reference validated: rows={rows} ranks=2 onboard_layers=0 \
                 graph_layout={graph_layout:?} graph_reserve=[rank0:bytes={},soft_cap={},source={:?}; \
                 rank1:bytes={},soft_cap={},source={:?}]; no CUDA or numerical qualification",
                policies[0].bytes, policies[0].base_bytes, policies[0].source,
                policies[1].bytes, policies[1].base_bytes, policies[1].source,
            );
        } else {
            println!(
                "Step-5 shared headers/reference validated: rows={rows} ranks=2 onboard_layers=0; \
                 no CUDA or numerical qualification"
            );
        }
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(ExpertGeometry::STEP5)
        .map_err(|_| anyhow::anyhow!("Step-5 golden requires an isolated process"))?;
    // SAFETY: sealed runner library outlives every allocation, transport and program.
    let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(args.native_lib.as_ref().context("--native-lib required")?)? });
    library.cuda_set_device(args.device)?;
    crate::shared::inventory::preload_native_modules(&library)?;
    let devices = [args.device, peer_device].map(|id| Device { library: &library, id });
    let programs = library.programs()?.with_manifest(&args.manifest)?;
    let (selected, _native_selection) = selected_programs(&programs, checkpoint, cfg, 2, unit, Some(&ownership), args.kv_cache.into())?;
    for device in &devices {
        device.run(|| {
            programs.load_matching(|name| selected.names.iter().any(|selected| selected == name))?;
            crate::shared::inventory::preload_native_modules(&library)
        })?;
    }
    let head_rank = ownership.execution().spec().head_gpu as usize;
    let pages = (rows as u64).div_ceil(64) + 1;
    let mut available = [0u64; 2];
    let mut chain_bytes = [0u64; 2];
    let mut cache_bytes = [0u64; 2];
    let mut staging_bytes = [0u64; 2];
    let mut reservations = [0u64; 2];
    for rank in 0..2 {
        available[rank] = devices[rank].run(|| {
                crate::shared::inventory::preload_native_modules(&library)?;
                library.cuda_memory_info()
            }).map(|(free, _)| free as u64)?;
        let admission = Execution::serving_admission(&programs, checkpoint, &ownership, rank, unit, rows, rows)?;
        chain_bytes[rank] = admission.check( u64::MAX, &[])?;
        cache_bytes[rank] = super::cache::Reservation::new(&layout, rank, 1, slots, pages, usize::MAX)?.total as u64;
        let graph_reserve = graph_policies.as_ref().map_or(0, |policies| policies[rank].bytes);
        let graph_soft_cap = graph_policies.as_ref().map_or(0, |policies| policies[rank].base_bytes);
        let graph_reserve_source = graph_policies.as_ref().map_or("disabled", |policies| policies[rank].source);
        staging_bytes[rank] = Staging::bytes(&layout, rank)? as u64;
        let pending = crate::shared::inventory::pending_code(&library, devices[rank].id, rank, true, "step5", &format.package_name(), &selected)?;
        let hops = cuteafd_loader::placement::hop_buffer_bytes(ownership.execution().hops(), &ownership.execution().spec(), 2)
            .context("Step-5 shared hop charge")?;
        // Eight peer receive slots, hop buffers/control, intake construction,
        // native code and independent headroom are charged before allocations.
        let peer = ((8 * unit * H * 4) as u64 + (2 << 20))
            .checked_add(hops[rank]).context("Step-5 private peer/hop overflow")?;
        let input = if rank == 0 { (rows * H * 6) as u64 } else { 0 };
        reservations[rank] = [cache_bytes[rank], staging_bytes[rank], peer, input, pending, graph_reserve,
            2u64 << 30, 2u64 << 30].into_iter().try_fold(0u64, |n, bytes| n.checked_add(bytes))
            .context("Step-5 shared reservation overflow")?;
        let total = chain_bytes[rank].checked_add(reservations[rank]).context("Step-5 shared admission overflow")?;
        ensure!(total <= available[rank], "Step-5 shared rank {rank} needs {total} bytes, available {}", available[rank]);
        tracing::info!(rank, rows, onboard_layers=0, ?graph_layout, graph_reserve, graph_soft_cap,
            graph_reserve_source, chain_bytes=chain_bytes[rank], cache_bytes=cache_bytes[rank],
            staging_bytes=staging_bytes[rank], peer, pending, total, available=available[rank],
            "Step-5 shared golden admission");
    }
    let started = std::time::Instant::now();
    let caches = [RefCell::new(CacheRank::new(devices[0], layout.clone(), 0, 1, slots, pages, cache_bytes[0] as usize)?),
        RefCell::new(CacheRank::new(devices[1], layout, 1, 1, slots, pages, cache_bytes[1] as usize)?)];
    let stages = [Staging::new_for_units(devices[0], &programs, &caches[0].borrow(), staging_bytes[0] as usize, 1, unit)?,
        Staging::new_for_units(devices[1], &programs, &caches[1].borrow(), staging_bytes[1] as usize, 1, unit)?];
    let ((native, input), world, config, format) = load_with_experts(args, checkpoint, &devices, rows, layers, || {
        let native = Execution::load_native(&programs, checkpoint, &ownership,
            &[&caches[0], &caches[1]], &[&stages[0], &stages[1]], unit, rows, rows,
            &available, &reservations, 92)?;
        let input = Allocation::new(devices[0], rows * H * 4, Tag::workspace("step5/golden-input"))?;
        load_embedding_rows(devices[0], checkpoint, &reference.tokens, cfg.vocab, input.buffer)?;
        Ok((native, input))
    })?;
    let transport = devices[0].own(|| {
        let mut link = SparkLink::new_waves(&library, world, &args.peers, unit as u32,
            config, H * 2, waves, unit as u32)?;
        link.enable_terminal_ownership(library.clone())?;
        link.bootstrap(&super::execution::bootstrap_shape(unit, &format)?)?;
        Ok(link)
    })?;
    let family = Step5Prefix::new(vec![&caches[0], &caches[1]])?;
    let pool = RefCell::new(PrefixCache::<StubCopyEngine, Frontier>::new(family.layout(), PrefixConfig {
        entries: 0, mark_slots: 0, keep_logits: false, min_tokens: 1 }, None)?);
    let mut placement = pool.borrow_mut().admit_cold(&family, 1, 1,
        |pages| Placement { media: None, pages, sequence: 0, committed: 0 })?.placement;
    let mut execution = Execution::bind_native(checkpoint, ownership, native,
        vec![&caches[0], &caches[1]], vec![&stages[0], &stages[1]], rows, Some(transport), 92, 17)?;
    if args.poison_scratch { execution.poison_scratch_between_layers(); }
    let retained_layers = reference.hidden.iter().map(|(layer, _)| *layer).chain(args.dump_layers.iter().copied())
        .collect::<Vec<_>>();
    execution.retain_diagnostic_outputs(&retained_layers)?;
    tracing::info!(seconds=started.elapsed().as_secs_f64(), "Step-5 shared readiness");
    if args.graph_oracle {
        execution.configure_graphs(true, args.decode_graph_buckets, graph_layout)?;
        graph_oracle(&execution, &caches, &stages, &pool, &mut placement, &input,
            checkpoint, cfg, &reference.tokens)?;
        pool.borrow_mut().release(&family, &placement.pages)?;
        return Ok(());
    }
    let mut step = Step::begin(vec![&caches[0], &caches[1]], vec![&stages[0], &stages[1]], &pool, &mut placement, rows)?;
    if args.prefill_units.is_some() {
        let units = crate::shared::prefill_pipeline::prefill_units(rows, unit, waves, 64)?.into_iter().enumerate()
            .map(|(index, rows)| crate::shared::prefill_pipeline::Unit { index, sequence: 0, segments: Vec::new(), rows,
                layers: 0..92, slot: index % waves, barrier: false }).collect::<Vec<_>>();
        println!("Step-5 shared prefill units rows={rows} unit={unit} waves={waves} sizes={:?}",
            units.iter().map(|unit| unit.rows.len()).collect::<Vec<_>>());
        execution.enqueue_units(&mut step, &input, ExpertV2SourceKind::Prefill, &units, waves)?;
    } else {
        execution.enqueue(&mut step, &input, ExpertV2SourceKind::Prefill)?;
    }
    drop(step);
    ensure!(placement.committed == 0, "Step-5 shared cold golden must not publish state");
    {
        let head = execution.head()?;
        for (layer, expected) in &reference.hidden {
            let actual = execution.diagnostic_output(*layer)?;
            let (cosine, relative_l2) = hidden_metrics(&actual, expected)?;
            println!("Step-5 shared hidden rows={rows} layer={layer} cosine={cosine:.9} relative_l2={relative_l2:.9}");
        }
        let (_, output) = execution.terminal_output()?;
        ensure!(output.device_id == devices[head_rank].id, "Step-5 shared final head owner");
        let metrics = score_head(head, output, args, &reference.tokens, &reference.positions,
            cfg.vocab, reference.logits.as_ref())?;
        let normalized = (args.dump_residuals.is_some() || reference.final_norm.is_some())
            .then(|| head.normalized()).transpose()?;
        save_diagnostics(args, checkpoint.view.as_ref().context("Step-5 golden requires its selected checkpoint view")?,
            &reference.tokens, &reference.positions, cfg.vocab,
            None, normalized.as_deref(), |layer| execution.diagnostic_output(layer))?;
        if let Some(expected) = &reference.final_norm {
            let (cosine, relative_l2) = hidden_metrics(normalized.as_deref().context("final norm inspection")?, &expected)?;
            println!("Step-5 shared hidden rows={rows} layer=final_norm cosine={cosine:.9} relative_l2={relative_l2:.9}");
        }
        let nll = metrics.nll / metrics.rows as f64;
        if reference.logits.is_none() {
            println!("Step-5 shared token-only rows={rows} scored={} engine_nll={nll:.12} (self-comparison only; no reference qualification)", metrics.rows);
        } else {
            let reference_nll = metrics.reference_nll / metrics.rows as f64;
            let (kl, max_kl) = (metrics.kl / metrics.rows as f64, metrics.max_kl);
            println!("Step-5 shared complete target rows={rows} scored={} engine_nll={nll:.12} reference_nll={reference_nll:.12} delta_nll={:.12} mean_kl={kl:.12} max_kl={max_kl:.12} (no serving/lossless/cache qualification)", metrics.rows, nll-reference_nll);
            // Engine-only stop bars do not measure quantization error against the BF16 root.
            if args.fp8_diagnostic_reference {
                shared_diagnostic_verdict(nll, reference_nll, kl, max_kl)?;
            }
        }
    }
    pool.borrow_mut().release(&family, &placement.pages)?;
    Ok(())
}

fn score_head(head: &TargetHeadOwner<'_>, output: cuteafd_ffi::CuteafdDeviceBuffer,
    args: &GoldenArgs, tokens: &[u32], positions: &[usize], vocab: usize,
    reference: Option<&crate::shared::golden_scores::ReferenceRows>)
    -> Result<crate::shared::golden_scores::DenseRowMetrics> {
    use std::io::Write;
    let mut saved = args.save_logits.as_ref().map(|dir| -> Result<_> {
        std::fs::create_dir_all(dir)?;
        let meta = dir.join("logits.meta.json");
        if meta.exists() { std::fs::remove_file(meta)?; }
        Ok(std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?))
    }).transpose()?;
    let mut raw = std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
        std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?;
    let mut metrics = crate::shared::golden_scores::DenseRowMetrics::default();
    let mut rows = 0;
    let consumer = crate::shared::probe::CallbackRows::new(|position, values: &[f32]| {
        ensure!(position == rows && values.len() == vocab && values.iter().all(|v| v.is_finite()),
            "Step-5 diagnostic row order/shape/finiteness differs");
        for writer in [&mut saved, &mut raw].into_iter().flatten() {
            for value in values { writer.write_all(&value.to_le_bytes())?; }
        }
        if let Ok(index) = positions.binary_search(&(position + 1)) {
            if let Some(reference) = reference {
                metrics.push(values, &reference.row(index)?, tokens[position + 1])?;
            } else {
                metrics.nll += scored_nll(values, &[tokens[position + 1]], vocab)?;
                metrics.rows += 1;
            }
        }
        rows += 1;
        Ok(())
    });
    head.logits_consumer(output, crate::shared::probe::ScoringRows { consumer: &consumer, position: 0 })?;
    drop(consumer);
    ensure!(rows == tokens.len() && metrics.rows == positions.len(), "Step-5 diagnostic row coverage differs");
    for writer in [&mut saved, &mut raw].into_iter().flatten() { writer.flush()?; }
    Ok(metrics)
}

fn same_logit_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)|
        a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OracleExpectation {
    Eager,
    WarmEager,
    Capture,
    Replay,
}

fn oracle_arms(warmed_per_rank: &[(i32, bool)]) -> &'static [&'static str] {
    if warmed_per_rank.iter().any(|&(_, warmed)| !warmed) {
        // At least one rank is cold for this row regime: run a first_touch arm so
        // cold ranks warm eagerly while already-warmed ranks capture immediately.
        &["eager", "first_touch", "capture", "replay"]
    } else {
        &["eager", "capture", "replay"]
    }
}

fn oracle_rank_expectation(arm: &str, rank_warmed_before: bool, any_cold: bool) -> OracleExpectation {
    match arm {
        "eager" => OracleExpectation::Eager,
        "first_touch" => if rank_warmed_before { OracleExpectation::Capture } else { OracleExpectation::WarmEager },
        "capture" => if any_cold && rank_warmed_before { OracleExpectation::Replay } else { OracleExpectation::Capture },
        "replay" => OracleExpectation::Replay,
        _ => unreachable!("unexpected Step-5 graph oracle arm: {arm}"),
    }
}

/// Every arm restores one committed page-aligned prompt into the same sequence
/// and mark slot. Continuations are never published, including capture first-touch.
#[allow(clippy::too_many_arguments)]
fn graph_oracle<'e, 'a>(execution: &super::execution::Execution<'e, 'a>,
    caches: &[RefCell<CacheRank<'a>>; 2], stages: &[Staging<'a>; 2],
    pool: &RefCell<PrefixCache<StubCopyEngine, Frontier>>, placement: &mut Placement,
    input: &Allocation<'a>, checkpoint: &Checkpoint, cfg: &Config, tokens: &[u32]) -> Result<()> {
    use crate::shared::decode_graph::device;
    const PROMPT: usize = 64;
    const MAX_ROWS: usize = 64;
    ensure!(tokens.len() >= PROMPT + MAX_ROWS, "Step-5 graph oracle token extent");
    let device = stages[0].stream.device;
    let upload = |tokens: &[u32]| -> Result<()> {
        let embeddings = embedding_rows(checkpoint, tokens, cfg.vocab)?;
        device.run(|| device.library.copy_h2d(input.buffer, &embeddings))
    };
    upload(&tokens[..PROMPT])?;
    let mut prompt = Step::begin(caches.iter().collect(), stages.iter().collect(), pool, placement, PROMPT)?;
    execution.without_graphs(|| execution.enqueue(&mut prompt, input, ExpertV2SourceKind::Prefill))?;
    prompt.publish(PROMPT)?;
    ensure!(placement.committed == PROMPT, "Step-5 graph oracle prompt publication");
    for cache in caches { cache.borrow_mut().capture(0, 0, PROMPT as u64)?; }
    let head_rank = execution.ownership().execution().spec().head_gpu as usize;
    let counters = |id, cycle| -> Result<device::Counters> {
        let snapshot = device::snapshots().into_iter().find(|snapshot| snapshot.device == id)
            .context("Step-5 graph oracle missing rank controller")?;
        ensure!(snapshot.reserve > 0 && snapshot.charged <= snapshot.reserve,
            "Step-5 graph oracle rank {id} exceeded its admitted reserve");
        Ok(snapshot.cycles.get(&cycle).copied().unwrap_or_default())
    };
    for (rows, kind, cycle) in graph_oracle_rows(execution.graph_buckets(), MAX_ROWS) {
        let mut outputs: Vec<Vec<f32>> = Vec::new();
        let mut captured = Vec::new();
        let warmed_before = execution.graph_capture_ready_per_rank(rows)?;
        let any_cold = warmed_before.iter().any(|&(_, warmed)| !warmed);
        // A narrower width on an already captured rung only replays it.
        let resident = execution.retained_graph_rows(rows)?.iter().all(|&(_, retained)| retained > 0);
        let arms: &[&str] = if resident { &["eager", "replay"] } else { oracle_arms(&warmed_before) };
        for &arm in arms {
            for cache in caches { cache.borrow_mut().restore(0, 0, PROMPT as u64)?; }
            upload(&tokens[PROMPT..PROMPT + rows])?;
            let before = execution.retained_graph_rows(rows)?.into_iter()
                .map(|(id, retained)| Ok((id, retained, counters(id, cycle)?)))
                .collect::<Result<Vec<_>>>()?;
            let mut step = Step::begin(caches.iter().collect(), stages.iter().collect(), pool, placement, rows)?;
            if arm == "eager" {
                execution.without_graphs(|| execution.enqueue(&mut step, input, kind))?;
            } else { execution.enqueue(&mut step, input, kind)?; }
            let (_, output) = execution.terminal_output()?;
            let logits = execution.head()?.device_logits_on(output, rows, &stages[head_rank].stream)?
                .to_host(device.library)?;
            ensure!(logits.len() == rows * cfg.vocab && logits.iter().all(|v| v.is_finite()),
                "Step-5 graph oracle invalid logits: {arm}, rows={rows}");
            drop(step);
            if arm != "eager" {
                execution.settle_graph_cycles()?;
            }
            ensure!(placement.committed == PROMPT, "Step-5 graph oracle continuation published state");
            if let Some(eager) = outputs.first() {
                ensure!(same_logit_bits(eager, &logits),
                    "Step-5 graph oracle every-row logits differ: {arm}, rows={rows}");
            }
            outputs.push(logits);
            let after = execution.retained_graph_rows(rows)?;
            ensure!(after.len() == warmed_before.len(), "Step-5 graph oracle rank count changed");
            for (((id, retained), (old_id, old_retained, old)), &(warm_id, rank_warmed_before)) in
                after.iter().zip(before).zip(&warmed_before)
            {
                ensure!(*id == old_id && *id == warm_id, "Step-5 graph oracle rank order changed");
                let now = counters(*id, cycle)?;
                match oracle_rank_expectation(arm, rank_warmed_before, any_cold) {
                    OracleExpectation::Eager => {}
                    OracleExpectation::WarmEager => {
                        ensure!(*retained == old_retained && now.captures == old.captures,
                            "Step-5 graph oracle cold first_touch must warm eagerly without capturing on rank {id}, rows={rows} (retained={retained} old_retained={old_retained} captures={} old_captures={})",
                            now.captures, old.captures);
                    }
                    OracleExpectation::Capture => {
                        ensure!(*retained > 0 && *retained > old_retained && now.captures > old.captures,
                            "Step-5 graph oracle did not retain native graphs on rank {id}, rows={rows}, arm={arm} (retained={retained} old_retained={old_retained} captures={} old_captures={} hits={} old_hits={})",
                            now.captures, old.captures, now.hits, old.hits);
                        captured.push((*id, *retained));
                    }
                    OracleExpectation::Replay => {
                        ensure!(*retained == old_retained && now.captures == old.captures
                            && now.hits.saturating_sub(old.hits) >= *retained as u64,
                            "Step-5 graph oracle did not replay every retained section on rank {id}, rows={rows}, arm={arm} (retained={retained} old_retained={old_retained} captures={} old_captures={} hits={} old_hits={})",
                            now.captures, old.captures, now.hits, old.hits);
                    }
                }
            }
        }
        println!("Step-5 graph oracle: rows={rows} cycle={cycle:?} warmed={warmed_before:?} ranks={captured:?}; every logit float-bit identical");
    }
    Ok(())
}

/// Oracle widths: exact rows 1, 2, 4 and `max_rows`; under zero-waste buckets
/// every rung of the ladder is captured at its own width and then replayed
/// below it at the narrowest width that keys it and one short of the rung
/// (4 then 2 and 3, 8 then 5 and 7, 16 then 9 and 15, ... 64 then 49 and 63),
/// each bit-compared with eager.
fn graph_oracle_rows(bucketed: Option<usize>, max_rows: usize)
    -> Vec<(usize, ExpertV2SourceKind, crate::shared::decode_graph::device::Cycle)> {
    use crate::shared::decode_graph::device::Cycle;
    let verify = |rows| (rows, ExpertV2SourceKind::MtpVerify, Cycle::Verify);
    let mut rows = vec![(1, ExpertV2SourceKind::Decode, Cycle::Decode)];
    let Some(width) = bucketed else {
        rows.extend([2, 4, max_rows].map(verify));
        return rows;
    };
    let mut below = 1;
    for rung in super::live_rows::ladder(width.min(max_rows)).into_iter().filter(|&rung| rung > 1) {
        rows.push(verify(rung));
        rows.push(verify(below + 1));
        if rung - 1 > below + 1 { rows.push(verify(rung - 1)); }
        below = rung;
    }
    rows
}

fn checkpoint_identity(
    view: &cuteafd_loader::plan::checkpoint::CheckpointView,
    format: &super::experts::StepExperts,
    fp8_diagnostic: bool,
) -> Result<()> {
    let revision = view.snapshot().file_name().and_then(|s| s.to_str());
    let mc_manifest_sha256 = view
        .is_mc()
        .then(|| view.metadata_sha256("cuteafd-mc.json"))
        .transpose()?;
    checkpoint_identity_parts(
        revision,
        view.mode(),
        mc_manifest_sha256.as_deref(),
        format,
        fp8_diagnostic,
    )
}

fn checkpoint_identity_parts(
    revision: Option<&str>,
    mode: cuteafd_loader::plan::checkpoint::CoreView,
    mc_manifest_sha256: Option<&str>,
    format: &super::experts::StepExperts,
    fp8_diagnostic: bool,
) -> Result<()> {
    use super::experts::StepExperts;
    use cuteafd_loader::formats::fp8_experts::ExpertFormat;
    use cuteafd_loader::plan::checkpoint::CoreView;
    let canonical_mc_view = matches!(mode, CoreView::Original | CoreView::K8Compact | CoreView::K6Compact);
    let pinned = match format {
        StepExperts::Native(ExpertFormat::Fp8Block128) => {
            revision == Some(FP8_REVISION) && mode == CoreView::Original && mc_manifest_sha256.is_none()
        }
        StepExperts::Native(ExpertFormat::Nvfp4) => {
            revision == Some(NVFP4_REVISION) && mode == CoreView::Original && mc_manifest_sha256.is_none()
        }
        StepExperts::Exl3(tiers, codebook) => {
            tiers == &[4, 6]
                && *codebook == cuteafd_loader::Exl3Codebook::Mcg
                && ((matches!(revision, Some(EXL3_REVISION | HQA_REVISION))
                    && mode == CoreView::Original
                    && mc_manifest_sha256.is_none())
                    || (revision == Some(MC_REVISION)
                        && canonical_mc_view
                        && mc_manifest_sha256 == Some(MC_MANIFEST_SHA256)))
        }
        StepExperts::Native(_) => false,
    };
    ensure!(
        pinned,
        "Step-5 golden requires a matching pinned FP8, NVFP4 or EXL3 K4/K6 (or K4-MC) revision, view, and expert headers"
    );
    ensure!(
        !fp8_diagnostic || format == &StepExperts::Native(ExpertFormat::Fp8Block128),
        "native-FP8 diagnostic reference cannot qualify an NVFP4 or EXL3 checkpoint; use the BF16 root"
    );
    Ok(())
}

pub(crate) async fn run_golden(args: GoldenArgs) -> Result<()> {
    on_engine_thread(move || run(args)).await
}

async fn on_engine_thread(work: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
    // Like serving, the golden owns its CUDA state and transport runtime on a blocking worker.
    tokio::task::spawn_blocking(work).await?
}

fn run(args: GoldenArgs) -> Result<()> {
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    args.attention.validate_view(&view)?;
    diagnostic_selection(&args)?;
    let layers = if args.dump_layer0.is_some() { vec![] } else { selected_layers()? };
    if args.dump_layer0.is_none() {
        selection(args.last_layer, args.peers.len(), &layers, args.nll)?;
        // The world comes from the planner's fit for this checkpoint, not a fixed list.
        cuteafd_loader::plan::families::step5::spark_world_admitted_view(&view, &args.manifest, args.peers.len())?;
    }
    let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
    let format = super::experts::StepExperts::from_catalog(&catalog)?;
    if !token_only(&args)? {
        checkpoint_identity(&view, &format, args.fp8_diagnostic_reference)?;
    }
    let checkpoint = Checkpoint::coordinator_view(&view, false, false)?;
    let cfg = Config::parse(&checkpoint)?;
    let reference = if args.graph_oracle {
        ensure!(cfg.vocab > 0, "Step-5 graph oracle empty vocabulary");
        Reference { tokens: (0..128).map(|n| ((n * 7919 + 17) % cfg.vocab) as u32).collect(),
            expected: vec![], logits: None, positions: vec![], hidden: vec![], final_norm: None }
    } else { reference(&args, cfg.vocab)? };
    if args.dump_layer0.is_some() { return layer0_run(&args, &checkpoint, &cfg, reference); }
    if args.split_device.is_some() { return split_run(&args, &checkpoint, &cfg, &catalog, reference, &layers, &format); }
    let Reference { tokens, expected, logits: reference_logits, positions, hidden, final_norm } = reference;
    let reference_kind = if args.fp8_diagnostic_reference { "native-FP8 diagnostic" } else { "BF16-root diagnostic" };
    let rows = tokens.len();
    ensure!(!args.prefix_state || (args.nll && args.last_layer == 91),
        "Step-5 prefix state check requires the complete target");
    let layout = Step5CacheLayout::new(&cfg, 1, rows as u64, 0, rows as u64, rows as u64, args.kv_cache)?;
    let intake = cuteafd_loader::placement::SparkIntakeCandidates::from_setting(
        &std::env::var("CUTEAFD_SPARK_INTAKE").unwrap_or_else(|_| "auto".into()),
    )?;
    if args.check_headers {
        println!("Step-5 headers/reference validated: rows={rows} layers=0..{} TP{}; no CUDA or numerical qualification", args.last_layer, args.peers.len());
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(ExpertGeometry::STEP5)
        .map_err(|_| anyhow::anyhow!("Step-5 golden requires an isolated process"))?;
    // SAFETY: runner supplies the sealed library; every program and device owner drops before it.
    let library = unsafe {
        cuteafd_ffi::NativeLibrary::load(
            args.native_lib.as_ref().context("--native-lib required")?,
        )?
    };
    library.cuda_set_device(args.device)?;
    crate::shared::inventory::preload_native_modules(&library)?;
    let device = Device {
        library: &library,
        id: args.device,
    };
    let programs = library.programs()?.with_manifest(&args.manifest)?;
    let (selected, _native_selection) = selected_programs(&programs, &checkpoint, &cfg, 1, rows, None, args.kv_cache.into())?;
    programs.load_matching(|name| selected.names.iter().any(|selected| selected == name))?;
    let pending = crate::shared::inventory::pending_code(
        &library,
        args.device,
        0,
        false,
        "step5",
        &format.package_name(),
        &selected,
    )?;
    let (free, _) = library.cuda_memory_info()?;
    let available = free as u64;
    let pages = (rows as u64).div_ceil(64) + 1;
    let prefix_bytes = if args.prefix_state {
        prefix_state_bytes(&layout, rows)?
    } else { 0 };
    let cache = super::cache::Reservation::new(&layout, 0, 1, 0, pages, usize::MAX)?;
    let cache_bytes = super::chain::physical_bytes(&[cache.active as u64, cache.pages as u64])?
        .checked_add(prefix_bytes).context("golden cache bytes")?;
    let staging_bytes = super::chain::physical_bytes(&[Staging::bytes(&layout, 0)? as u64])?;
    let input_bytes = super::chain::physical_bytes(&[(rows * H * 4) as u64])?;
    let chain_bytes = TargetChain::required_with_head(&programs, &checkpoint,
        args.last_layer + 1, rows, args.nll)?;
    let head_plan = args.nll.then(|| HeadPlan::prepare(&programs, &checkpoint, rows)).transpose()?;
    let head_bytes = head_plan.as_ref().map(HeadPlan::cold_workspace_bytes).transpose()?.unwrap_or(0);
    use cuteafd_loader::placement::{PreparedSparkLink, SparkEndpointOwners,
        planner::{Lifetime, Location}};
    let config = TcpTransportConfig::default();
    let link_layout = PreparedSparkLink::endpoint("step5.golden.spark", 0,
        SparkEndpointOwners { ranks: args.peers.len(), geometry: ExpertGeometry::STEP5,
            endpoint: SparkEndpoint { ring_depth: None, capacity: rows as u32,
                ingress: format.ingress(), partial_reply_bytes: None },
            rings: spark_rings(config.max_frame_bytes)? },
        1, true, true, intake,
        cuteafd_core::SparkReplyFormat::Bf16, Lifetime::TARGET)?;
    // Charge only physical device backings; endpoint rings and wave controls
    // are pinned host owners. The existing landing probe selects a candidate.
    let transport = link_layout.candidates().iter().map(|candidate| {
        let requests = candidate.owners.iter().filter(|owner|
            owner.view.is_none() && owner.location == Location::coordinator(0))
            .map(|owner| owner.bytes).collect::<Vec<_>>();
        super::chain::physical_bytes(&requests)
    }).collect::<Result<Vec<_>>>()?.into_iter().max().unwrap_or(0);
    // Recorded trellis transforms retain one bounded device scratch until
    // the dense receiver drops; BF16 cores do not allocate this owner.
    let rank_weights = cuteafd_loader::plan::families::step5::coordinator::RankWeightLayout::from_checkpoint(&checkpoint, 0, 1)?;
    let transform_bytes = if rank_weights.core.is_empty() { 0 } else {
        cuteafd_loader::shared::dense_read::trellis_device_staging(0, 1).bytes.at(1)?
    };
    let reserve = pending.checked_add(transport).and_then(|n| n.checked_add(transform_bytes))
        .context("golden reserve")?;
    let total = [
        chain_bytes,
        head_bytes,
        cache_bytes,
        staging_bytes,
        input_bytes,
        reserve,
    ]
    .into_iter()
    .try_fold(0u64, |a, b| a.checked_add(b))
    .context("golden admission overflow")?;
    tracing::info!(
        rows,
        last_layer = args.last_layer,
        chain_bytes,
        head_bytes,
        cache_bytes,
        staging_bytes,
        input_bytes,
        pending_code_bytes = pending,
        transport_bytes = transport,
        transform_bytes,
        reserve,
        total,
        available,
        "Step-5 cold prefix admission"
    );
    ensure!(total <= available, "Step-5 golden needs {total} bytes including weights/workspaces/cache/code/transport, available {available}");
    let started = std::time::Instant::now();
    let remaining = available as usize;
    let cache = RefCell::new(CacheRank::new(device, layout, 0, 1, 0, pages, remaining)?);
    let staging = Staging::new(device, &programs, &cache.borrow(), remaining)?;
    let family = Step5Prefix::new(vec![&cache])?;
    let pool = RefCell::new(PrefixCache::<StubCopyEngine, Frontier>::new(
        family.layout(),
        PrefixConfig {
            entries: 0,
            mark_slots: 0,
            keep_logits: false,
            min_tokens: 1,
        },
        None,
    )?);
    let mut placement = pool.borrow_mut()
        .admit_cold(&family, 1, 1, |pages| Placement { media: None,
            pages,
            sequence: 0,
            committed: 0,
        })?
        .placement;
    let ((mut chain, head, input), world, config, format) = load_with_experts(&args, &checkpoint,
        &[device], rows, &layers, || {
        let chain = TargetChain::load_with_head(device, &programs, &checkpoint, args.last_layer + 1, rows,
            available, &[head_bytes, cache_bytes, staging_bytes, input_bytes, reserve], args.kv_cache, args.nll)?;
        let head = head_plan.map(|plan| TargetHeadOwner::load_in(device, &programs, &checkpoint, plan,
            available, &[], None, Some(chain.weight_arena()))).transpose()?;
        let input = Allocation::new(device, rows * H * 4, Tag::workspace("step5/golden-input"))?;
        load_embedding_rows(device, &checkpoint, &tokens, cfg.vocab, input.buffer)?;
        Ok((chain, head, input))
    })?;
    let link = device.run(|| {
        let mut link = SparkLink::prepared(device.library, world, &args.peers, config, link_layout)?;
        link.bootstrap(&super::execution::bootstrap_shape(rows, &format)?)?;
        Ok(RefCell::new(link))
    })?;
    tracing::info!(
        seconds = started.elapsed().as_secs_f64(),
        "Step-5 cold prefix readiness"
    );
    if args.prefix_state {
        return check_prefix_state(device, &programs, &checkpoint, &cfg, &tokens,
            &mut chain, args.kv_cache, &input, &link, remaining);
    }
    let mut step = Step::begin(
        vec![&cache],
        vec![&staging],
        &pool,
        &mut placement,
        rows,
    )?;
    chain.enqueue_step(&mut step, 0, &input, Some((&link, request as super::routed::GateRequest)))?;
    cache.borrow().drain()?;
    crate::shared::spark_waves::healthy()?;
    drop(step);
    ensure!(
        placement.committed == 0,
        "cold qualification must not publish target state"
    );
    for (layer, expected) in hidden {
        let bytes = read_buffer(&cache.borrow().stream, chain.output(layer)?)?;
        let actual: Vec<_> = bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let (cosine, relative_l2) = hidden_metrics(&actual, &expected)?;
        println!("Step-5 hidden ladder rows={rows} layer={layer} cosine={cosine:.9} relative_l2={relative_l2:.9} reference={reference_kind}");
    }
    if let Some(head) = head {
        let metrics = score_head(&head, chain.output(91)?, &args, &tokens, &positions,
            cfg.vocab, reference_logits.as_ref())?;
        let normalized = (args.dump_residuals.is_some() || final_norm.is_some())
            .then(|| head.normalized()).transpose()?;
        save_diagnostics(&args, &view, &tokens, &positions, cfg.vocab, None,
            normalized.as_deref(), |layer| {
                Ok(read_buffer(&cache.borrow().stream, chain.output(layer)?)?.chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
            })?;
        if let Some(expected) = final_norm {
            let (cosine, relative_l2) = hidden_metrics(normalized.as_deref().context("final norm inspection")?, &expected)?;
            println!("Step-5 hidden ladder rows={rows} layer=final_norm cosine={cosine:.9} relative_l2={relative_l2:.9} reference={reference_kind}");
        }
        let nll = metrics.nll / metrics.rows as f64;
        if reference_logits.is_none() {
            println!("Step-5 token-only rows={rows} scored={} engine_nll={nll:.12} (self-comparison only; no reference qualification)", metrics.rows);
        } else {
            let reference_nll = metrics.reference_nll / metrics.rows as f64;
            let (kl, max_kl) = (metrics.kl / metrics.rows as f64, metrics.max_kl);
            println!("Step-5 complete target rows={rows} scored={} engine_nll={nll:.12} reference_nll={reference_nll:.12} delta_nll={:.12} mean_kl={kl:.12} max_kl={max_kl:.12} (pinned {reference_kind}; no serving/lossless/cache qualification)", metrics.rows, nll - reference_nll);
        }
        return Ok(());
    }
    let mut bytes = vec![0; rows * H * 4];
    cache.borrow().stream.copy_d2h(&mut bytes, chain.output(args.last_layer)?)?;
    let actual: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    ensure!(
        actual.iter().all(|v| v.is_finite()),
        "nonfinite Step-5 prefix result"
    );
    let (cosine, relative_l2) = hidden_metrics(&actual, &expected)?;
    println!("Step-5 prefix rows={rows} layer {}: cosine {cosine:.9} relative_l2 {relative_l2:.9} ({reference_kind} only; no NLL/KL/full-forward qualification)", args.last_layer);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::golden_scores::select_scored_rows;

    #[test]
    fn bucketed_graph_oracle_captures_each_rung_then_replays_below_it() {
        use super::super::live_rows::{graph_rows, ladder};
        let widths = |bucketed| graph_oracle_rows(bucketed, 64).into_iter().map(|(rows, ..)| rows).collect::<Vec<_>>();
        assert_eq!(widths(None), [1, 2, 4, 64]);
        let rows = widths(Some(64));
        assert_eq!(rows, [1, 4, 2, 3, 8, 5, 7, 16, 9, 15, 32, 17, 31, 48, 33, 47, 64, 49, 63]);
        // Each width either captures its rung at the rung's own width, or
        // replays a rung an earlier width already opened.
        let mut opened = Vec::new();
        let mut replayed = Vec::new();
        for &width in &rows {
            let key = graph_rows(Some(64), width);
            if opened.contains(&key) {
                assert!(width < key, "{width} replays rung {key} below it");
                replayed.push(key);
            } else {
                assert_eq!(width, key, "rung {key} is captured at its own width");
                opened.push(key);
            }
        }
        assert_eq!(opened, ladder(64));
        for rung in ladder(64).into_iter().filter(|&rung| rung > 1) {
            assert!(replayed.contains(&rung), "rung {rung} replays below it");
        }
        // A narrower decode width bounds the ladder.
        assert_eq!(widths(Some(16)), [1, 4, 2, 3, 8, 5, 7, 16, 9, 15]);
    }
    fn diagnostic_args(flags: &[&str]) -> Result<GoldenArgs> {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd", "step5-golden", "--snapshot", "/snapshot", "--golden", "/reference",
            "--window", "code-1", "--last-layer", "91",
        ].into_iter().chain(flags.iter().copied()))?;
        let crate::cli::Commands::Step5Golden(args) = cli.command else { unreachable!() };
        Ok(args)
    }

    #[test]
    fn token_only_nll_accepts_tokens_but_never_bypasses_present_reference_metadata() -> Result<()> {
        use clap::Parser;
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("tokens.bin"), [0u32, 1, 2].into_iter()
            .flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "step5-golden", "--snapshot", "/snapshot",
            "--golden", root.path().to_str().unwrap(), "--last-layer", "91", "--nll", "--save-logits", "/out"])?;
        let crate::cli::Commands::Step5Golden(mut args) = cli.command else { unreachable!() };
        diagnostic_selection(&args)?;
        assert!(args.window.is_none() && token_only(&args)?);
        let data = reference(&args, 3)?;
        assert_eq!(data.tokens, [0, 1, 2]);
        assert_eq!(data.positions, [1, 2]);
        assert!(data.expected.is_empty());
        assert!(reference(&args, 2).is_err());
        args.prefill = Some(1);
        assert!(reference(&args, 3).is_err());
        args.prefill = None;
        args.fp8_diagnostic_reference = true;
        assert!(reference(&args, 3).is_err());
        args.fp8_diagnostic_reference = false;
        std::fs::write(root.path().join("meta.json"), b"{}")?;
        assert!(!token_only(&args)?);
        assert!(reference(&args, 3).err().unwrap().to_string().contains("--window required"));
        args.window = Some("code-1".into());
        let error = reference(&args, 3).err().unwrap().to_string();
        assert!(error.contains("explicitly selected pinned official target reference"), "{error}");
        Ok(())
    }

    #[test]
    fn graph_oracle_cli_needs_no_ignored_reference_arguments() -> Result<()> {
        use clap::Parser;
        let base = ["cuteafd", "step5-golden", "--snapshot", "/snapshot", "--last-layer", "91"];
        for flags in [vec![], vec!["--golden", "/reference"], vec!["--window", "code-1"]] {
            assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(flags)).is_err());
        }
        let oracle = ["--graph-oracle", "--split-device", "1"];
        let cli = crate::cli::Cli::try_parse_from(base.into_iter().chain(oracle))?;
        let crate::cli::Commands::Step5Golden(args) = cli.command else { unreachable!() };
        assert!(args.graph_oracle && args.golden.is_none() && args.window.is_none());
        diagnostic_selection(&args)?;
        for ignored in [vec!["--golden", "/reference"], vec!["--window", "code-1"],
            vec!["--nll"], vec!["--prefill", "128"], vec!["--poison-scratch"]] {
            assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(oracle).chain(ignored)).is_err());
        }
        assert!(crate::cli::Cli::try_parse_from(base.into_iter().chain(["--graph-oracle"])).is_err());
        Ok(())
    }

    #[test]
    fn graph_oracle_compares_float_bits_and_rejects_nonfinite_rows() {
        assert!(same_logit_bits(&[0., -0., 3.], &[0., -0., 3.]));
        assert!(!same_logit_bits(&[0.], &[-0.]));
        assert!(!same_logit_bits(&[1.], &[f32::from_bits(1f32.to_bits() + 1)]));
        assert!(!same_logit_bits(&[f32::NAN], &[f32::NAN]));
        assert!(!same_logit_bits(&[f32::INFINITY], &[f32::INFINITY]));
        assert!(!same_logit_bits(&[1.], &[1., 2.]));
    }

    #[test]
    fn golden_retains_selected_view_through_fit_and_spark_admission() {
        let source = include_str!("golden.rs").split("#[cfg(test)]").next().unwrap();
        assert!(source.contains("Checkpoint::coordinator_view(&view"));
        assert!(source.contains("spark_world_admitted_view(&view"));
        assert!(source.contains("read_expert_catalog_view(&view)"));
        assert!(source.contains("SparkAdmission::plan_view("));
        assert!(!source.contains("Checkpoint::coordinator(&args.snapshot"));
        assert!(!source.contains("read_expert_catalog(&args.snapshot"));
        assert!(!source.contains("spark_world_admitted(&args.snapshot"));
    }

    #[test]
    fn golden_engine_thread_drives_its_transport_runtime_outside_async_command() -> Result<()> {
        for runtime in [
            tokio::runtime::Builder::new_current_thread().enable_all().build()?,
            tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build()?,
        ] {
            runtime.block_on(async {
                let command_thread = std::thread::current().id();
                on_engine_thread(move || {
                    assert_ne!(std::thread::current().id(), command_thread);
                    let transport = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
                    transport.block_on(async {
                        tokio::task::yield_now().await;
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    });
                    Ok(())
                }).await?;
                let error = on_engine_thread(|| anyhow::bail!("engine completion failed"))
                    .await.unwrap_err();
                assert_eq!(error.to_string(), "engine completion failed");
                Ok::<_, anyhow::Error>(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn diagnostic_flags_require_complete_cold_execution_and_ordered_layers() -> Result<()> {
        for split in [vec![], vec!["--split-device", "1"]] {
            let mut flags = vec!["--nll", "--save-logits", "/logits", "--dump-residuals", "/residuals",
                "--dump-layers", "0,3,10,30,60,87,91"];
            flags.extend(split);
            let args = diagnostic_args(&flags)?;
            diagnostic_selection(&args)?;
            assert_eq!(args.save_logits.as_deref(), Some(std::path::Path::new("/logits")));
            assert_eq!(args.dump_layers, [0, 3, 10, 30, 60, 87, 91]);
            assert!(args.compare_layers.is_empty());
        }
        diagnostic_selection(&diagnostic_args(&[])?)?;
        diagnostic_selection(&diagnostic_args(&["--nll", "--save-logits", "/logits"])?)?;
        for flags in [
            vec!["--save-logits", "/logits"],
            vec!["--nll", "--prefix-state", "--save-logits", "/logits"],
            vec!["--nll", "--dump-residuals", "/residuals"],
            vec!["--nll", "--dump-layers", "0"],
            vec!["--nll", "--prefix-state", "--dump-residuals", "/residuals", "--dump-layers", "0"],
        ] { assert!(diagnostic_args(&flags).is_err(), "{flags:?}"); }
        for layers in ["0,0", "3,0", "92", "18446744073709551615"] {
            let args = diagnostic_args(&["--nll", "--dump-residuals", "/residuals", "--dump-layers", layers])?;
            assert!(diagnostic_selection(&args).is_err(), "{layers}");
        }
        let mut args = diagnostic_args(&["--nll", "--save-logits", "/logits"])?;
        args.last_layer = 87;
        assert!(diagnostic_selection(&args).is_err());
        args.last_layer = 91;
        args.prefix_state = true;
        assert!(diagnostic_selection(&args).is_err());
        Ok(())
    }

    #[test]
    fn layer_zero_diagnostic_flags_refuse_scoring_peers_and_other_prefixes() -> Result<()> {
        for split in [None, Some(1)] {
            let mut args = diagnostic_args(&["--dump-layer0", "/boundary"])?;
            args.last_layer = 0;
            args.split_device = split;
            diagnostic_selection(&args)?;
            args.last_layer = 1;
            assert!(diagnostic_selection(&args).is_err());
            args.last_layer = 0;
            args.peers.push("127.0.0.1:1".parse()?);
            assert!(diagnostic_selection(&args).is_err());
            args.peers.clear();
            args.nll = true;
            assert!(diagnostic_selection(&args).is_err());
        }
        assert!(diagnostic_args(&["--dump-layer0", "/boundary", "--nll"]).is_err());
        let mut args = diagnostic_args(&[])?;
        args.last_layer = 0;
        assert!(diagnostic_selection(&args).is_err());
        args.last_layer = 91;
        args.split_device = Some(1);
        assert!(diagnostic_selection(&args).is_err());
        Ok(())
    }

    fn diagnostic_view(root: &std::path::Path, mode: cuteafd_loader::plan::checkpoint::CoreView)
        -> Result<cuteafd_loader::plan::checkpoint::CheckpointView> {
        cuteafd_loader::plan::testing::write_mc_snapshot(root, &serde_json::json!({}), &[],
            &std::collections::BTreeMap::from([("lm_head.weight".into(), vec![128,128])]));
        cuteafd_loader::plan::checkpoint::CheckpointView::select(root, mode)
    }

    #[test]
    fn diagnostic_files_preserve_full_rows_bits_positions_and_head_input() -> Result<()> {
        use cuteafd_loader::plan::checkpoint::CoreView;
        for (mode, format) in [CoreView::Original, CoreView::K6Compact].into_iter().flat_map(|mode|
            [cuteafd_core::GqaPlaneKvLayout::Bf16,
             cuteafd_core::GqaPlaneKvLayout::Fp8].map(|format| (mode, format))) {
            let root = tempfile::tempdir()?;
            let mut args = diagnostic_args(&["--nll", "--dump-residuals", "/unused", "--dump-layers", "0,91"])?;
            args.kv_cache = format;
            let view = diagnostic_view(root.path(), mode)?;
            let other_mode = if mode == CoreView::Original { CoreView::K6Compact } else { CoreView::Original };
            let other = diagnostic_view(root.path(), other_mode)?;
            assert_ne!(view.fingerprint(), other.fingerprint());
            // Diagnostics bind the frozen selection, not metadata reopened at write time.
            std::fs::remove_file(root.path().join("config.json"))?;
            std::fs::remove_file(root.path().join("config.k6.json"))?;
            let logits_dir = root.path().join("logits");
            let residual_dir = root.path().join("residuals");
            args.save_logits = Some(logits_dir.clone());
            args.dump_residuals = Some(residual_dir.clone());
            let tokens = [2u32, 0, 1];
            let positions = [1, 2];
            let logits = [-0.0f32, 1., -2., 3., 4., 5., 6., 7., 8.];
            let norm = vec![0.5f32; tokens.len() * H];
            let mut requested = vec![];
            save_diagnostics(&args, &view, &tokens, &positions, 3, Some(&logits), Some(&norm), |layer| {
                requested.push(layer);
                Ok(vec![layer as f32; tokens.len() * H])
            })?;
            assert_eq!(requested, [0, 91]);
            assert_eq!(std::fs::read(logits_dir.join("tokens.bin"))?,
                tokens.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>());
            assert_eq!(std::fs::read(logits_dir.join("logits.bin"))?,
                logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            assert_eq!(std::fs::read(residual_dir.join("positions.bin"))?,
                [0u32, 1, 2].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
            for (file, value) in [("layer00.bin", 0f32), ("layer91.bin", 91.), ("final_norm.bin", 0.5)] {
                assert_eq!(std::fs::read(residual_dir.join(file))?,
                    vec![value; tokens.len() * H].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
            }
            let identity = serde_json::json!({"core_view":mode, "view_fingerprint":view.fingerprint()});
            let logits_meta: Value = serde_json::from_slice(&std::fs::read(logits_dir.join("logits.meta.json"))?)?;
            assert_eq!(logits_meta, serde_json::json!({
                "schema":"cuteafd.step5.logits/1", "checkpoint":identity,
                "window":"code-1", "kv_cache":format.to_string(), "rows":3, "width":3,
                "dtype":"F32", "byte_order":"little", "tokens":"tokens.bin", "token_dtype":"U32",
                "logits":"logits.bin", "scored_target_positions":[1,2], "logits_row_target_offset":1, "complete":true
            }));
            let meta: Value = serde_json::from_slice(&std::fs::read(residual_dir.join("meta.json"))?)?;
            assert_eq!(meta, serde_json::json!({
                "schema":"cuteafd.step5.residuals/1", "checkpoint":identity,
                "window":"code-1", "kv_cache":format.to_string(), "rows":3, "width":H,
                "dtype":"F32", "byte_order":"little", "positions":"positions.bin", "position_dtype":"U32",
                "tokens":"tokens.bin", "layers":[0,91], "layer_pattern":"layerNN.bin",
                "final_norm":"final_norm.bin", "final_norm_source_dtype":"BF16",
                "scored_target_positions":[1,2], "logits_row_target_offset":1, "complete":true
            }));
            let scored = select_scored_rows(&logits, &positions, 3)?;
            assert_eq!(scored, logits[..6]);
            // Outputs survive the numerical rejection that follows writing in the shared path.
            assert!(shared_diagnostic_verdict(0.02, 0., 0.01, 0.1).is_err());
            assert!(logits_dir.join("logits.bin").is_file());
            assert!(residual_dir.join("meta.json").is_file());
        }
        Ok(())
    }

    #[test]
    fn diagnostic_writer_rejects_bad_payloads_without_complete_residual_metadata() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut args = diagnostic_args(&["--nll", "--dump-residuals", "/unused", "--dump-layers", "0"])?;
        args.dump_residuals = Some(root.path().into());
        let view = diagnostic_view(root.path(), cuteafd_loader::plan::checkpoint::CoreView::Original)?;
        let norm = vec![1f32; 2 * H];
        for bad in [vec![1.; H], vec![f32::NAN; 2 * H], vec![f32::INFINITY; 2 * H]] {
            std::fs::write(root.path().join("meta.json"), b"stale")?;
            assert!(save_diagnostics(&args, &view, &[0, 1], &[1], 2, Some(&[0.; 4]), Some(&norm),
                |_| Ok(bad.clone())).is_err());
            assert!(!root.path().join("meta.json").exists());
        }
        assert!(save_diagnostics(&args, &view, &[0, 1], &[1], 2, Some(&[0.; 4]), None,
            |_| Ok(norm.clone())).is_err());
        for positions in [vec![], vec![0], vec![2], vec![1, 1]] {
            assert!(save_diagnostics(&args, &view, &[0, 1], &positions, 2, Some(&[0.; 4]), Some(&norm),
                |_| Ok(norm.clone())).is_err());
        }
        args.dump_residuals = None;
        args.dump_layers.clear();
        args.save_logits = Some(root.path().join("logits"));
        for bad in [vec![0.; 3], vec![f32::NAN; 4]] {
            assert!(save_diagnostics(&args, &view, &[0, 1], &[1], 2, Some(&bad), None,
                |_| unreachable!()).is_err());
        }
        Ok(())
    }

    #[test]
    fn shared_diagnostic_enforces_finite_scores_and_inclusive_stop_bars() {
        assert!(shared_diagnostic_verdict(0.01, 0.0, 0.03, 0.7).is_ok());
        assert!(shared_diagnostic_verdict(2.493438096150, 2.492457464922,
            0.021612583211, 0.613037691297).is_ok());
        assert!(shared_diagnostic_verdict(0.01f64.next_up(), 0.0, 0.03, 0.7).is_err());
        assert!(shared_diagnostic_verdict(0.01, 0.0, 0.03f64.next_up(), 0.7).is_err());
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for index in 0..4 {
                let mut scores = [2.0, 2.0, 0.02, 0.7];
                scores[index] = value;
                assert!(shared_diagnostic_verdict(scores[0], scores[1], scores[2], scores[3]).is_err());
            }
        }
        assert!(shared_diagnostic_verdict(f64::MAX, -f64::MAX, 0.02, 0.7).is_err());
    }
    #[test]
    fn prefix_state_admits_three_sequences_three_marks_and_cow_pages() -> Result<()> {
        let layout = super::super::cache::tests::layout_at(640);
        assert_eq!(PREFIX_FRONTIERS, [63, 64, 65, 575, 576]);
        assert!(prefix_state_bytes(&layout, 576).is_err());
        assert_eq!(prefix_state_bytes(&layout, 640)?,
            (layout.ranks[0].bytes + layout.ranks[0].mark_bytes) * 3 + layout.geometry.ranks[0].persistent_unit_bytes * 44
                + Staging::bytes(&layout, 0)? as u64);
        Ok(())
    }
    #[test]
    fn prefix_scope_requires_exact_real_experts_and_refuses_logits_claims() {
        for world in [4, 6] {
            assert!(selection(87, world, &(3..=87).collect::<Vec<_>>(), false).is_ok());
        }
        for last in [0, 2, 92, usize::MAX] {
            assert!(selection(last, 6, &[], false).is_err());
        }
        for last in [88, 89, 90, 91] {
            assert!(selection(last, 6, &(3..=last.min(90)).collect::<Vec<_>>(), last == 91).is_ok());
        }
        assert!(selection(91, 6, &(3..=91).collect::<Vec<_>>(), true).is_err());
        assert!(selection(90, 6, &(3..=90).collect::<Vec<_>>(), true).is_err());
        assert!(selection(3, 6, &[3], false).is_ok());
        assert!(selection(3, 6, &[3, 4], false).is_err());
        assert!(selection(4, 6, &[4, 3], false).is_err());
        assert!(selection(3, 0, &[3], false).is_err());
        assert!(selection(3, 6, &[3], true).is_err());
    }
    fn reference_meta() -> Value {
        let identity = serde_json::json!({"snapshot_revision":BF16_REVISION,
            "tokenizer_sha256":format!("{:x}", Sha256::digest(b"tokenizer")), "config_sha256":"a".repeat(64)});
        serde_json::json!({"schema":"cuteafd.fidelity.golden/2", "family":"step5",
            "checkpoint":"stepfun-ai/Step-5-Preview-BF16", "snapshot_identity":identity,
            "mtp":false, "set_sha256":"b".repeat(64), "windows":[{"id":"code-1","path":"windows/code-1"}],
            "source_pin":{"revision":BF16_REVISION,
                "model_sha256":"330a166878910b21e37f65669033a84fcaada3b58d7903fc16ef55c496cb1ea5",
                "kernel_sha256":"2cd01d57d2d135397d2fd36c203684af7564b5e6c6f5d3853b3d35bedeb548be",
                "vision_encoder_sha256":"8943ee555ffd2a32213f6f9f0a7146d1f49566c65c8b7691c37055208cdb6b53"},
            "prefix_qualification":{"schema":"cuteafd.fidelity.prefix/1", "family":"step5",
                "set_sha256":"b".repeat(64), "snapshot_identity":identity, "passed":true, "finite":true,
                "rows":512, "different_rows":[], "argmax_disagreements":0,
                "lengths":[576,640], "score_from":64, "fixed_rows":128}})
    }
    #[test]
    fn reference_requires_pinned_source_and_prefix_proof() {
        let meta = reference_meta();
        reference_identity(&meta, false).unwrap();
        for pointer in [
            "/source_pin/model_sha256",
            "/snapshot_identity/config_sha256",
            "/prefix_qualification/passed",
            "/prefix_qualification/snapshot_identity/tokenizer_sha256",
            "/prefix_qualification/set_sha256",
            "/mtp",
        ] {
            let mut invalid = meta.clone();
            *invalid.pointer_mut(pointer).unwrap() = Value::Null;
            assert!(reference_identity(&invalid, false).is_err(), "{pointer}");
        }
    }
    #[test]
    fn native_fp8_reference_requires_explicit_diagnostic_provenance() {
        let mut meta = reference_meta();
        assert!(reference_identity(&meta, true).is_err());
        meta["checkpoint"] = "stepfun-ai/Step-5-Preview".into();
        meta["snapshot_identity"]["snapshot_revision"] = FP8_REVISION.into();
        meta["prefix_qualification"]["snapshot_identity"] = meta["snapshot_identity"].clone();
        meta["source_pin"]["revision"] = FP8_REVISION.into();
        meta["diagnostic_only"] = true.into();
        meta["fidelity_root"] = "stepfun-ai/Step-5-Preview-BF16".into();
        meta["expert_arithmetic"] = "official act_quant + block-scaled fp8_gemm".into();
        meta["diagnostic_bf16_set_sha256"] = "c".repeat(64).into();
        reference_identity(&meta, true).unwrap();
        assert!(reference_identity(&meta, false).is_err());
        for field in ["diagnostic_only", "fidelity_root", "expert_arithmetic", "diagnostic_bf16_set_sha256"] {
            let mut bad = meta.clone();
            bad[field] = Value::Null;
            assert!(reference_identity(&bad, true).is_err(), "{field}");
        }
        let mut bad = reference_meta();
        bad["diagnostic_only"] = true.into();
        assert!(reference_identity(&bad, false).is_err());
    }
    #[test]
    fn hidden_comparison_checks_geometry_finite_values_and_norms() -> Result<()> {
        assert_eq!(hidden_metrics(&[1., 2.], &[1., 2.])?, (1., 0.));
        assert_eq!(hidden_metrics(&[2., 4.], &[1., 2.])?, (1., 1.));
        assert!(hidden_metrics(&[], &[]).is_err());
        assert!(hidden_metrics(&[1.], &[1., 2.]).is_err());
        assert!(hidden_metrics(&[f32::NAN], &[1.]).is_err());
        assert!(hidden_metrics(&[1.], &[f32::INFINITY]).is_err());
        assert!(hidden_metrics(&[0.], &[1.]).is_err());
        assert!(hidden_metrics(&[1.], &[0.]).is_err());
        Ok(())
    }
    #[test]
    fn reference_reader_checks_extents_tokenizer_and_finite_rows() -> Result<()> {
        let root = tempfile::tempdir()?;
        let golden = root.path().join("golden");
        let folder = golden.join("windows/code-1");
        std::fs::create_dir_all(&folder)?;
        std::fs::write(root.path().join("tokenizer.json"), b"tokenizer")?;
        std::fs::write(
            golden.join("meta.json"),
            serde_json::to_vec(&reference_meta())?,
        )?;
        std::fs::write(
            folder.join("tokens.bin"),
            [1u32, 2]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?;
        let bytes = vec![1f32; 2 * H]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        std::fs::write(folder.join("layer87.bin"), &bytes)?;
        let mut args = GoldenArgs {
            attention: Default::default(),
            kv_cache: cuteafd_core::GqaPlaneKvLayout::Bf16,
            snapshot: root.path().into(),
            native_lib: None,
            manifest: PathBuf::new(),
            golden: Some(golden),
            window: Some("code-1".into()),
            graph_oracle: false,
            decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets::Auto,
            peers: vec![],
            last_layer: 87,
            prefill: Some(1),
            device: 0,
            split_device: None,
             poison_scratch: false,
            check_headers: true,
            nll: false,
            prefix_state: false,
            fp8_diagnostic_reference: false,
            compare_layers: vec![],
            compare_final_norm: false,
            save_logits: None,
            dump_residuals: None,
            dump_layers: vec![],
            dump_layer0: None,
            prefill_units: None,
            prefill_waves: 1,
        };
        let Reference { tokens, expected: hidden, .. } = reference(&args, 3)?;
        assert_eq!(tokens, [1]);
        assert_eq!(hidden, vec![1f32; H]);
        args.prefill = Some(3);
        assert!(reference(&args, 3).is_err());
        args.prefill = Some(1);
        args.window = Some("../code-1".into());
        assert!(reference(&args, 3).is_err());
        args.window = Some("code-1".into());
        std::fs::write(folder.join("layer87.bin"), &bytes[..bytes.len() - 4])?;
        assert!(reference(&args, 3).is_err());
        let mut nonfinite = bytes.clone();
        nonfinite[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(folder.join("layer87.bin"), nonfinite)?;
        assert!(reference(&args, 3).is_err());
        std::fs::write(folder.join("layer87.bin"), bytes)?;
        std::fs::write(root.path().join("tokenizer.json"), b"different")?;
        assert!(reference(&args, 3).is_err());
        Ok(())
    }
    #[test]
    fn full_target_scores_reference_positions_without_a_layer91_hidden_fixture() -> Result<()> {
        let root = tempfile::tempdir()?;
        let golden = root.path().join("golden");
        let folder = golden.join("windows/code-1");
        std::fs::create_dir_all(&folder)?;
        std::fs::write(root.path().join("tokenizer.json"), b"tokenizer")?;
        let mut meta = reference_meta();
        meta["windows"][0]["positions"] = serde_json::json!([1, 3]);
        meta["windows"][0]["vocab"] = 3.into();
        let write_meta = |meta: &Value| -> Result<()> {
            Ok(std::fs::write(golden.join("meta.json"), serde_json::to_vec(meta)?)?)
        };
        write_meta(&meta)?;
        std::fs::write(folder.join("tokens.bin"), [0u32, 1, 0, 2].into_iter()
            .flat_map(u32::to_le_bytes).collect::<Vec<_>>())?;
        let logits = [0f32, 5., 0., 0., 0., 5.].into_iter()
            .flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        std::fs::write(folder.join("logits.bin"), &logits)?;
        let mut args = GoldenArgs {
            attention: Default::default(),
            kv_cache: cuteafd_core::GqaPlaneKvLayout::Bf16, snapshot: root.path().into(), native_lib: None,
            manifest: PathBuf::new(), golden: Some(golden.clone()), window: Some("code-1".into()), graph_oracle: false, decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets::Auto,
            peers: vec![], last_layer: 91, prefill: None, device: 0, split_device: None,  poison_scratch: false, check_headers: true, nll: true, prefix_state: false,
            fp8_diagnostic_reference: false, compare_layers: vec![], compare_final_norm: false,
            save_logits: None, dump_residuals: None, dump_layers: vec![], dump_layer0: None,
            prefill_units: None, prefill_waves: 1 };
        let full = reference(&args, 3)?;
        assert_eq!(full.positions, [1, 3]);
        let targets = full.positions.iter().map(|&p| full.tokens[p]).collect::<Vec<_>>();
        assert_eq!(targets, [1, 2]);
        let expected = (0..full.positions.len()).map(|row| full.logits.as_ref().unwrap().row(row))
            .collect::<Result<Vec<_>>>()?.concat();
        assert!(scored_nll(&expected, &targets, 3)? < 0.02);
        std::fs::write(folder.join("layer03.bin"), vec![1f32; 4 * H].into_iter()
            .flat_map(f32::to_le_bytes).collect::<Vec<_>>())?;
        args.compare_layers = vec![3];
        let ladder = reference(&args, 3)?;
        assert_eq!(ladder.hidden[0], (3, vec![1.; 4 * H]));
        for invalid in [vec![3, 3], vec![4, 3], vec![92], vec![10]] {
            args.compare_layers = invalid;
            assert!(reference(&args, 3).is_err());
        }
        args.compare_layers = vec![3];
        args.prefill = Some(3);
        assert_eq!(reference(&args, 3)?.hidden[0].1.len(), 3 * H);
        args.compare_layers.clear();
        args.prefill = Some(3);
        let partial = reference(&args, 3)?;
        assert_eq!(partial.positions, [1]);
        assert_eq!(partial.logits.as_ref().unwrap().row(0)?, [0., 5., 0.]);
        args.prefill = Some(1);
        assert!(reference(&args, 3).is_err());
        args.prefill = None;
        for invalid in [serde_json::json!([0, 3]), serde_json::json!([3, 1]),
            serde_json::json!([1, 1]), serde_json::json!([1, 4]), serde_json::json!([])] {
            let mut bad = meta.clone();
            bad["windows"][0]["positions"] = invalid;
            write_meta(&bad)?;
            assert!(reference(&args, 3).is_err());
        }
        write_meta(&meta)?;
        assert!(reference(&args, 4).is_err());
        std::fs::write(folder.join("logits.bin"), &logits[..logits.len() - 4])?;
        assert!(reference(&args, 3).is_err());
        let mut bad = logits;
        bad[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(folder.join("logits.bin"), bad)?;
        assert!(reference(&args, 3).is_err());
        Ok(())
    }

    #[test]
    fn golden_checkpoint_revision_and_native_format_must_agree() -> Result<()> {
        use super::super::experts::StepExperts;
        use cuteafd_loader::formats::fp8_experts::ExpertFormat;
        use cuteafd_loader::plan::checkpoint::CoreView;
        let native = |format| StepExperts::Native(format);
        let exl3_k46 = || StepExperts::Exl3(vec![4, 6], cuteafd_loader::Exl3Codebook::Mcg);
        checkpoint_identity_parts(Some(FP8_REVISION), CoreView::Original, None, &native(ExpertFormat::Fp8Block128), false)?;
        checkpoint_identity_parts(Some(FP8_REVISION), CoreView::Original, None, &native(ExpertFormat::Fp8Block128), true)?;
        checkpoint_identity_parts(Some(NVFP4_REVISION), CoreView::Original, None, &native(ExpertFormat::Nvfp4), false)?;
        checkpoint_identity_parts(Some(EXL3_REVISION), CoreView::Original, None, &exl3_k46(), false)?;
        checkpoint_identity_parts(Some(HQA_REVISION), CoreView::Original, None, &exl3_k46(), false)?;
        // Published K4-MC checkpoint passes across all three stored canonical views when cuteafd-mc.json matches.
        for mode in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
            checkpoint_identity_parts(Some(MC_REVISION), mode, Some(MC_MANIFEST_SHA256), &exl3_k46(), false)?;
        }
        let tampered_manifest = "0000000000000000000000000000000000000000000000000000000000000000";
        for (revision, mode, manifest, format, diagnostic) in [
            (Some(FP8_REVISION), CoreView::Original, None, native(ExpertFormat::Nvfp4), false),
            (Some(NVFP4_REVISION), CoreView::Original, None, native(ExpertFormat::Fp8Block128), false),
            (Some(NVFP4_REVISION), CoreView::Original, None, native(ExpertFormat::Nvfp4), true),
            (Some(BF16_REVISION), CoreView::Original, None, native(ExpertFormat::Bf16), false),
            (Some("unpinned"), CoreView::Original, None, native(ExpertFormat::Nvfp4), false),
            (None, CoreView::Original, None, native(ExpertFormat::Fp8Block128), false),
            // Only the published revision and matching expert tiers qualify.
            (Some("0123456789abcdef0123456789abcdef01234567"), CoreView::Original, None, exl3_k46(), false),
            (Some(EXL3_REVISION), CoreView::Original, None, exl3_k46(), true),
            (Some(HQA_REVISION), CoreView::Original, None, exl3_k46(), true),
            (Some(HQA_REVISION), CoreView::Original, None, StepExperts::Exl3(vec![3, 4], cuteafd_loader::Exl3Codebook::Mcg), false),
            (Some(EXL3_REVISION), CoreView::Original, None, StepExperts::Exl3(vec![3, 4], cuteafd_loader::Exl3Codebook::Mcg), false),
            (Some(EXL3_REVISION), CoreView::Original, None, StepExperts::Exl3(vec![4, 6], cuteafd_loader::Exl3Codebook::Mul1), false),
            (Some(EXL3_REVISION), CoreView::K8Compact, None, exl3_k46(), false),
            (Some(EXL3_REVISION), CoreView::Original, Some(MC_MANIFEST_SHA256), exl3_k46(), false),
            (Some(FP8_REVISION), CoreView::Original, Some(MC_MANIFEST_SHA256), native(ExpertFormat::Fp8Block128), false),
            (None, CoreView::Original, None, exl3_k46(), false),
            // Fail-closed MC identity checks: missing/tampered manifest, wrong revision, derived fp8-compact,
            // wrong tiers/codebook, and fp8_diagnostic must all fail.
            (Some(MC_REVISION), CoreView::Original, None, exl3_k46(), false),
            (Some(MC_REVISION), CoreView::K8Compact, None, exl3_k46(), false),
            (Some(MC_REVISION), CoreView::K8Compact, Some(tampered_manifest), exl3_k46(), false),
            (Some("0123456789abcdef0123456789abcdef01234567"), CoreView::K8Compact, Some(MC_MANIFEST_SHA256), exl3_k46(), false),
            (Some(MC_REVISION), CoreView::Fp8Compact, Some(MC_MANIFEST_SHA256), exl3_k46(), false),
            (Some(MC_REVISION), CoreView::K8Compact, Some(MC_MANIFEST_SHA256), StepExperts::Exl3(vec![4], cuteafd_loader::Exl3Codebook::Mcg), false),
            (Some(MC_REVISION), CoreView::K8Compact, Some(MC_MANIFEST_SHA256), StepExperts::Exl3(vec![4, 6], cuteafd_loader::Exl3Codebook::Mul1), false),
            (Some(MC_REVISION), CoreView::K8Compact, Some(MC_MANIFEST_SHA256), exl3_k46(), true),
        ] {
            assert!(
                checkpoint_identity_parts(revision, mode, manifest, &format, diagnostic).is_err(),
                "expected rejection for rev={revision:?} mode={mode:?} manifest={manifest:?} format={format:?} diag={diagnostic}"
            );
        }
        Ok(())
    }

    #[test]
    fn graph_oracle_policies_derive_real_admission_reserves_and_fail_closed_on_zero() -> Result<()> {
        use cuteafd_loader::placement::graph_reserve::{self, WorkingSet};
        use cuteafd_loader::serving_capacity::step5_graphs::{self, Step5GraphLayout};

        // K8-compact / original 2xRTX+6Sparks (Exl3McMax): exact measured working-set reserves.
        let mc = graph_oracle_policies(Some(Step5GraphLayout::Exl3McMax), 2)?;
        assert_eq!(mc.len(), 2);
        assert_eq!(mc[0].bytes, 2_483_027_968);
        assert_eq!(mc[0].base_bytes, 2280 << 20);
        assert_eq!(mc[0].source, "working-set reserve");
        assert_eq!(mc[1].bytes, 2_208_301_056);
        assert_eq!(mc[1].base_bytes, 2026 << 20);
        assert_eq!(mc[1].source, "working-set reserve");

        // K6-compact 2xRTX+6Sparks (Exl3Max): traced reserve matches step5_graphs::reserve.
        let k6 = graph_oracle_policies(Some(Step5GraphLayout::Exl3Max), 2)?;
        assert_eq!(k6.len(), 2);
        for rank in 0..2 {
            let (base, tail) = step5_graphs::reserve(Some(Step5GraphLayout::Exl3Max), rank)
                .expect("Exl3Max traced reserve");
            assert_eq!(k6[rank].base_bytes, base + tail);
            assert_eq!(k6[rank].bytes, k6[rank].base_bytes + k6[rank].effective_extra_bytes);
            assert!(k6[rank].bytes > 0);
        }

        // Explicit CUTEAFD_GPU_GRAPH_RESERVE override is honored; explicit 0 fails closed.
        let measured = WorkingSet { w1: 1900 << 20, step_growth: 44 << 20, capture_growth: 44 << 20 };
        let overridden = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve_working_set(Some("512MiB"), None, None, rank, measured)
        })?;
        assert_eq!(overridden[0].bytes, 512 << 20);
        assert_eq!(overridden[1].bytes, 512 << 20);
        assert_eq!(overridden[0].source, "user total");

        let zero_ws = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve_working_set(Some("0"), None, None, rank, measured)
        });
        assert!(zero_ws.unwrap_err().to_string().contains("nonzero graph reserve"));

        let zero_traced = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve(Some("0"), rank, false, 64 << 20, 2 << 20)
        });
        assert!(zero_traced.unwrap_err().to_string().contains("nonzero graph reserve"));
        Ok(())
    }

    #[test]
    fn golden_subcommand_parses_runner_owned_flags() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from([
            "cuteafd",
            "step5-golden",
            "--snapshot",
            "/snapshot",
            "--golden",
            "/reference",
            "--window",
            "code-1",
            "--peers",
            "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4,127.0.0.1:5,127.0.0.1:6",
            "--native-lib",
            "/lib.so",
            "--manifest",
            "/PROGRAMS.json",
            "--last-layer",
            "87",
            "--prefill",
            "64",
            "--check-headers",
        ])
        .unwrap();
        let crate::cli::Commands::Step5Golden(args) = cli.command else {
            panic!("Step-5 golden");
        };
        assert_eq!(args.last_layer, 87);
        assert_eq!(args.peers.len(), 6);
    }

    #[test]
    fn graph_oracle_expectations_handle_cold_warmed_and_mixed_threshold_ranks() {
        use OracleExpectation::*;
        // Both ranks cold (e.g. rows=1 on startup): 4 arms, both warm eagerly then capture then replay.
        let both_cold = [(0, false), (1, false)];
        let arms = oracle_arms(&both_cold);
        assert_eq!(arms, &["eager", "first_touch", "capture", "replay"]);
        for &(_, warmed) in &both_cold {
            let seq: Vec<_> = arms.iter().map(|&arm| oracle_rank_expectation(arm, warmed, true)).collect();
            assert_eq!(seq, vec![Eager, WarmEager, Capture, Replay]);
        }

        // Both ranks already warmed (e.g. K8 single-regime at rows=2,4,64): 3 arms, immediate capture then replay.
        let both_warmed = [(0, true), (1, true)];
        let arms = oracle_arms(&both_warmed);
        assert_eq!(arms, &["eager", "capture", "replay"]);
        for &(_, warmed) in &both_warmed {
            let seq: Vec<_> = arms.iter().map(|&arm| oracle_rank_expectation(arm, warmed, false)).collect();
            assert_eq!(seq, vec![Eager, Capture, Replay]);
        }

        // Heterogeneous ranks (e.g. rank 0 single-regime warmed at rows=1; rank 1 has edge at 2, cold at rows=4):
        // 4 arms run so rank 1 warms during first_touch while rank 0 captures immediately in first_touch and
        // replays in capture + replay.
        let mixed = [(0, true), (1, false)];
        let arms = oracle_arms(&mixed);
        assert_eq!(arms, &["eager", "first_touch", "capture", "replay"]);
        let rank0: Vec<_> = arms.iter().map(|&arm| oracle_rank_expectation(arm, mixed[0].1, true)).collect();
        let rank1: Vec<_> = arms.iter().map(|&arm| oracle_rank_expectation(arm, mixed[1].1, true)).collect();
        assert_eq!(rank0, vec![Eager, Capture, Replay, Replay]);
        assert_eq!(rank1, vec![Eager, WarmEager, Capture, Replay]);

        // Verify graph_oracle settles async EventCycles after each non-eager arm before inspecting counters.
        let prod = include_str!("golden.rs").split("#[cfg(test)]").next().unwrap();
        let settle = prod.find("execution.settle_graph_cycles()?").expect("graph_oracle must settle cycles");
        let drop_step = prod[..settle].rfind("drop(step);").expect("settle after drop(step)");
        let read_after = prod[settle..].find("let now = counters(*id, cycle)?;").expect("settle before counters");
        assert!(drop_step < settle && read_after > 0);
    }

    #[test]
    fn split_graph_oracle_validates_nonzero_graph_reserve_before_check_headers() -> Result<()> {
        use cuteafd_loader::placement::graph_reserve;

        // Without a layout-derived reserve or explicit override, rank 0 fails closed.
        let err = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve(None, rank, false, 0, 0)
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("explicit nonzero graph reserve on rank 0"), "{err}");

        // Setting only rank 0 still fails closed on rank 1.
        let err = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve(Some("gpu0=1GB"), rank, false, 0, 0)
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("explicit nonzero graph reserve on rank 1"), "{err}");

        // Explicit nonzero reserve covering both ranks resolves cleanly CPU-only.
        let explicit = graph_oracle_policies_with(2, |rank| {
            graph_reserve::resolve(Some("1GB"), rank, false, 0, 0)
        })?;
        assert_eq!(explicit[0].bytes, 1_000_000_000);
        assert_eq!(explicit[1].bytes, 1_000_000_000);

        // Contract check: split_run resolves Step5GraphLayout and validates graph_oracle_policies
        // before the --check-headers early return, and run() validates CUTEAFD_SPARK_INTAKE
        // before its --check-headers early return.
        let source = include_str!("golden.rs");
        let split_fn = source
            .split("fn split_run(")
            .nth(1)
            .expect("split_run")
            .split("\n}\n")
            .next()
            .expect("split_run body");
        let layout_pos = split_fn
            .find("Step5GraphLayout::resolve(")
            .expect("Step5GraphLayout::resolve call");
        let policy_pos = split_fn
            .find("graph_oracle_policies(graph_layout, 2)")
            .expect("graph_oracle_policies call");
        let headers_pos = split_fn
            .find("if args.check_headers")
            .expect("split_run check_headers early return");
        assert!(
            layout_pos < policy_pos && policy_pos < headers_pos,
            "Step5GraphLayout and graph_oracle_policies must run before --check-headers returns"
        );

        let run_fn = source
            .split("fn run(args: GoldenArgs)")
            .nth(1)
            .expect("run")
            .split("\n}\n")
            .next()
            .expect("run body");
        let intake_pos = run_fn
            .find("SparkIntakeCandidates::from_setting(")
            .expect("SparkIntakeCandidates::from_setting call");
        let run_headers_pos = run_fn
            .find("if args.check_headers")
            .expect("run check_headers early return");
        assert!(
            intake_pos < run_headers_pos,
            "CUTEAFD_SPARK_INTAKE must be validated before --check-headers returns"
        );
        Ok(())
    }
}
