//! Score generated positions on an exact schema-2 vendor token window through the native target.
use super::{
    engine::{Capacity, Engine},
    prefix::Placement,
};
use crate::shared::golden_scores::{DenseRowMetrics, ReferenceRows};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{GqaKvFormat, KvPrecision};
use cuteafd_engine::prefix::PrefixFamily;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_lfm3::families::lfm3::cache::{KvFormats, PAGE_ROWS};
use cuteafd_loader_placement::plan::Checkpoint;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[arg(long)]
    snapshot: PathBuf,
    /// Private own-text-v2 set containing windows.json and full vendor logits.
    #[arg(long)]
    golden: PathBuf,
    #[arg(long)]
    window: String,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    manifest: PathBuf,
    #[arg(
        long,
        env = "CUTEAFD_NATIVE_LIB",
        default_value = "/opt/cuteafd/lib/libcuteafd_native.so"
    )]
    native_lib: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: i32,
    #[arg(long)]
    split_device: Option<i32>,
    /// One row exercises the cached decode route. Larger chunks exercise packed prefill.
    #[arg(long, default_value_t = 64)]
    prefill_chunk: usize,
    /// Compare the first native W4A4 FFN with a pinned CPU ModelOpt layer control and verify exact rebatching.
    #[arg(long)]
    ffn_control: Option<PathBuf>,
    /// Check that an independent restored slot and its copied partial page reproduce the source exactly.
    #[arg(long)]
    prefix_check_at: Option<usize>,
    /// Retained head capacity for the real-token prefix/verify qualification.
    /// Values above one require a prefix continuation and exercise multi-row
    /// heads and short SM peer reductions without changing default goldens.
    #[arg(long, default_value_t = 1)]
    head_rows: usize,
    /// Compare verify and mixed-context decode at every width through 128.
    /// With --check-decode-graphs, require prewarmed replay at every width.
    #[arg(long, requires = "prefix_check_at")]
    sweep_widths: bool,
    /// Replay the restored continuation through decode graphs and require real cache hits on every rank.
    #[arg(long, requires = "prefix_check_at")]
    check_decode_graphs: bool,
    /// Zero-waste `*d_live_rows` decode graph buckets (`auto`, `on`, `off`), as `serve-lfm3`:
    /// `on` replays the continuation through the `*_live` twins.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    #[arg(long, default_value = "fp8")]
    gqa_kv_cache: GqaKvFormat,
    #[arg(long, default_value = "fp8")]
    swa_kv_cache: KvPrecision,
    /// The DFlash2 drafter's snapshot: `--prefix-check-at` then checks the drafter's rings in the marks instead of the
    /// target's continuation (#1583).
    #[arg(long, requires = "prefix_check_at", conflicts_with_all = ["split_device", "sweep_widths", "check_decode_graphs"])]
    draft: Option<PathBuf>,
    /// The drafter's ring storage, as for `serve-lfm3`.
    #[arg(long, default_value = "fp8", requires = "draft")]
    draft_kv_cache: cuteafd_core::WindowedPlaneKvLayout,
}
#[derive(Deserialize)]
struct Set {
    family: String,
    checkpoint: String,
    reference_snapshot: Source,
    tokenizer_sha256: String,
    set_sha256: String,
    windows: Vec<Window>,
}
#[derive(Deserialize)]
struct Source {
    checkpoint: String,
    snapshot_revision: String,
    tokenizer_sha256: String,
}
#[derive(Deserialize)]
struct Window {
    id: String,
    tokens: Vec<u32>,
    roles: Vec<String>,
    score_from: usize,
}
#[derive(Deserialize)]
struct Meta {
    id: String,
    positions: Vec<usize>,
    vocab: usize,
}

fn scored(window: &Window, meta: &Meta) -> Result<Vec<(usize, usize)>> {
    ensure!(
        meta.id == window.id
            && meta.vocab == 128000
            && meta.positions.windows(2).all(|p| p[0] < p[1])
            && window.roles.len() == window.tokens.len()
            && window.tokens.iter().all(|&t| t < 128000)
            && window
                .roles
                .iter()
                .all(|s| matches!(s.as_str(), "gen" | "ctx"))
            && window.score_from > 0
            && window.score_from < window.tokens.len()
            && !meta.positions.is_empty()
            && meta
                .positions
                .iter()
                .all(|&pos| pos >= window.score_from && pos < window.tokens.len()),
        "invalid LFM3 window IDs, roles or predictor positions"
    );
    Ok(meta
        .positions
        .iter()
        .enumerate()
        .filter_map(|(row, &pos)| (window.roles[pos] == "gen").then_some((row, pos)))
        .collect())
}
fn read<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    Ok(serde_json::from_reader(
        std::fs::File::open(p).with_context(|| p.display().to_string())?,
    )?)
}

// Align workspace geometry only. Forward and score exactly the requested tokens.
fn unit_capacity(chunk: usize, control_rows: usize, compiled_rows: usize) -> Result<usize> {
    let rows = chunk
        .max(control_rows)
        .checked_next_multiple_of(PAGE_ROWS as usize)
        .context("LFM3 golden unit capacity overflow")?;
    ensure!(
        rows > 0 && rows <= compiled_rows,
        "LFM3 golden unit rows ({rows}) must be positive and within exported capacity {compiled_rows}"
    );
    Ok(rows)
}

fn check_head_capacity(rows: usize, compiled_heads: usize, graphs: bool, sweep: bool, bms: bool) -> Result<()> {
    ensure!(rows <= compiled_heads, "LFM3 head rows exceed the exported decode capacity {compiled_heads}");
    ensure!(!sweep || rows == 128, "LFM3 width sweep requires --head-rows 128");
    if rows > 64 {
        ensure!(
            compiled_heads == 128 && (!graphs || sweep) && !bms,
            "LFM3 wide qualification requires an M128 role, non-BMS KV and --sweep-widths for graphs"
        );
    }
    Ok(())
}

fn check_sweep_prewarm(ranks: usize) -> Result<()> {
    ensure!(
        crate::shared::decode_graph::sites::keeps(super::graphs::spans(ranks)),
        "LFM3 TP1 decode graph sweep requires GRAPH_PREWARM=on"
    );
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let graph_sweep = args.sweep_widths && args.check_decode_graphs;
    if graph_sweep {
        check_sweep_prewarm(1 + usize::from(args.split_device.is_some()))?;
    }
    ensure!(
        args.prefill_chunk > 0 && args.prefill_chunk <= 262144,
        "invalid LFM3 step size"
    );
    ensure!(
        args.head_rows > 0
            && args.head_rows <= 128
            && args.head_rows <= args.prefill_chunk
            && (args.head_rows == 1 || args.prefix_check_at.is_some()),
        "LFM3 multi-row head qualification requires --prefix-check-at and 1..=128 head rows within the prefill chunk"
    );
    ensure!(
        !args.window.is_empty()
            && args
                .window
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "invalid window ID"
    );
    let set: Set = read(&args.golden.join("windows.json"))?;
    ensure!(
        set.family == "lfm3"
            && set.checkpoint == "LiquidAI/LFM3-1.7B"
            && set.reference_snapshot.checkpoint == set.checkpoint
            && set.reference_snapshot.tokenizer_sha256 == set.tokenizer_sha256,
        "requires a labeled vendor BF16 reference"
    );
    let tokenizer = format!(
        "{:x}",
        Sha256::digest(std::fs::read(args.snapshot.join("tokenizer.json"))?)
    );
    ensure!(
        set.tokenizer_sha256 == tokenizer,
        "target tokenizer does not match the vendor window"
    );
    let win = set
        .windows
        .iter()
        .find(|w| w.id == args.window)
        .context("unknown LFM3 reference window")?;
    let control = args
        .ffn_control
        .as_deref()
        .map(|dir| super::ffn_control::Control::open(dir, &set.set_sha256, &win.id, &win.tokens))
        .transpose()?;
    let root = args.golden.join("golden/windows").join(&win.id);
    let meta: Meta = read(&root.join("meta.json"))?;
    let generated = scored(win, &meta)?;
    ensure!(
        !generated.is_empty(),
        "selected LFM3 window has no scored generated positions"
    );
    let raw = ReferenceRows::open(
        &root.join("logits.bin"),
        meta.positions.len(),
        meta.vocab,
        false,
    )?
    .context("missing LFM3 reference rows")?;
    let formats = KvFormats::resolve(Some(args.gqa_kv_cache), Some(args.swa_kv_cache))?;
    let checkpoint = Checkpoint::open(&args.snapshot)?;
    let manifest = super::programs::manifest(&args.manifest)?;
    let (compiled_rows, compiled_heads) = super::programs::capacities(&manifest["families"]["lfm3"])?;
    check_head_capacity(
        args.head_rows, compiled_heads, args.check_decode_graphs, args.sweep_widths,
        formats.full.bms_layout().is_some(),
    )?;
    // SAFETY: explicitly selected native coordinator library from the reviewed development build.
    let library = unsafe { NativeLibrary::load(&args.native_lib) }?;
    library.cuda_set_device(args.device)?;
    let programs = library.programs()?.with_manifest_value(manifest.clone())?;
    let mut devices = vec![args.device];
    devices.extend(args.split_device);
    let context = *meta.positions.last().unwrap();
    let chunk = args.prefill_chunk.min(context);
    ensure!(args.head_rows <= chunk, "LFM3 golden head rows exceed the reference window");
    let extra = if args.sweep_widths {
        let frontier = args.prefix_check_at.context("width sweep requires a prefix")?;
        ensure!(frontier > 0 && frontier <= context.saturating_sub(args.head_rows),
            "width sweep requires 128 continuation tokens");
        // Fully shared pages precede the private copy-on-write tail of each fork.
        args.head_rows * ((frontier + args.head_rows).div_ceil(64) - frontier / 64)
    } else {
        0
    };
    let sequences = if args.sweep_widths { 2 + args.head_rows } else if args.prefix_check_at.is_some() { 2 } else { 1 };
    let drafter = args.draft.as_deref().map(|snapshot| {
        use cuteafd_loader_lfm3::families::lfm3::draft::{batch_sequences, DraftRequest, Drafter, NO_BMS};
        ensure!(formats.full.bms_layout().is_none(), "{NO_BMS}");
        Drafter::open_at(&cuteafd_loader_lfm3::families::lfm3::Config::parse(&checkpoint)?, &args.snapshot, &DraftRequest {
            snapshot, ranks: devices.len(), context_slots: sequences, sequences: batch_sequences(sequences), fp8: None,
            kv_cache: args.draft_kv_cache, prefix_rings: true, sms: library.sm_count()? })
    }).transpose()?;
    // Short vendor windows still need the requested split workspace for
    // live attention. Only the allocation grows, never the input span.
    let workspace = if graph_sweep { args.prefill_chunk } else { chunk };
    let cap = Capacity {
        rows: unit_capacity(workspace, control.as_ref().map_or(0, |c| c.rows()), compiled_rows)?,
        pages: extra + context.div_ceil(64) * if args.prefix_check_at.is_some() { 2 } else { 1 },
        sequences,
        marks: if args.prefix_check_at.is_some() { 2 } else { 0 },
        mark_rings: drafter.as_ref().map_or(0, |drafter| drafter.mark_rings),
        context,
        head_rows: args.head_rows,
    };
    let policy = super::graphs::reserve(devices.len(), args.check_decode_graphs)?;
    ensure!(
        !args.check_decode_graphs || policy.iter().all(|p| p.bytes > 0),
        "graph qualification requires CUTEAFD_GPU_GRAPH_RESERVE on each admitted RTX"
    );
    let live = super::live_rows::resolve_launch(args.decode_graph_buckets,
        crate::shared::decode_graph::DecodeGraphState::effective(args.check_decode_graphs, policy.iter().copied()),
        &programs, devices.len(), formats, cap.rows, cap.head_rows)?;
    let mut engine = Engine::open(&programs, &checkpoint, &devices, formats, &cap, live)?;
    if let Some(drafter) = &drafter { engine.attach_drafter(&programs, drafter, live)?; }
    if args.check_decode_graphs { engine.enable_graphs(&policy)?; }
    let ffn = control.as_ref().map(|c| c.compare(&engine)).transpose()?;
    if let Some(result) = &ffn {
        eprintln!("LFM3 FFN control {result}");
    }
    if graph_sweep {
        engine.prewarm_with_verify_limit(cap.head_rows, cap.head_rows)?;
    }
    let prefix = engine.prefix()?;
    let prefix_check = args
        .prefix_check_at
        .map(|n| {
            if drafter.is_some() {
                return super::prefix_probe::rings::check(&engine, &prefix, &win.tokens[..context], n, chunk);
            }
            super::prefix_probe::check(
                &engine,
                &prefix,
                &win.tokens[..context],
                n,
                chunk,
                args.check_decode_graphs,
                args.sweep_widths,
            )
        })
        .transpose()?;
    let mut placement = Placement {
        pages: (0..context.div_ceil(64))
            .map(u32::try_from)
            .collect::<Result<_, _>>()?,
        slot: 0,
        len: 0,
    };
    prefix
        .bind(&mut placement)
        .map_err(anyhow::Error::from_boxed)?;
    let mut score = DenseRowMetrics::default();
    let mut wanted = generated.iter().copied().peekable();
    let mut host = vec![0u8; meta.vocab * 4];
    for range in super::prefix_probe::prefill_steps(
        engine.bms(),
        context,
        chunk,
        engine.ranks[0].work.capacity,
    )? {
        let (first, end) = (range.start, range.end);
        super::prefix_probe::append(&engine, &mut placement, &win.tokens[first..end])?;
        while let Some(&(raw_idx, pos)) = wanted.peek() {
            // Vendor rows predict the token at pos from the hidden state at pos-1.
            if pos > end {
                break;
            }
            ensure!(
                pos > first,
                "reference row does not belong to the current chunk"
            );
            let idx = pos - 1 - first;
            let out = engine.head(idx..idx + 1, end - first)?;
            let lead = &engine.ranks[0].stream;
            // SAFETY: out is the lead's F32 vocabulary row, ordered after its TP join and retained through the copy.
            lead.device
                .run(|| unsafe { library.copy_d2h(&mut host, out, lead.raw) })?;
            let ours = host
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>();
            score.push(&ours, &raw.row(raw_idx)?, win.tokens[pos]).with_context(|| {
                format!("LFM3 dense score at token {pos}, reference row {raw_idx}, first nonfinite native logit {:?}", ours.iter().position(|v| !v.is_finite()))
            })?;
            wanted.next();
        }
    }
    ensure!(
        score.rows == generated.len() && wanted.next().is_none(),
        "missing generated LFM3 score rows"
    );
    engine.drain()?;
    let n = score.rows as f64;
    println!(
        "{}",
        serde_json::json!({"window":win.id,"set_sha256":set.set_sha256,"reference":set.checkpoint,"reference_revision":set.reference_snapshot.snapshot_revision,
        "source":manifest["sparkinfer_revision"],"ffn_control":ffn,"prefix_check":prefix_check,"prefill_chunk":chunk,"workspace_rows":cap.rows,"head_rows":args.head_rows,"live_buckets":live,"ranks":devices.len(),"gqa_kv_cache":formats.full.label(),
        "swa_kv_cache":formats.sliding().label(),"generated_rows":score.rows,"full_vocab_kl":score.kl/n,
        "max_kl":score.max_kl,"top1":score.agree as f64/n,"nll":score.nll/n,"reference_nll":score.reference_nll/n})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_unit_alignment_keeps_logical_tail_and_singletons() -> Result<()> {
        use super::super::prefix_probe::prefill_steps;

        // Vendor window a00 ends at position 1870 within a 4096-row chunk.
        let rows = unit_capacity(1870, 0, 4096)?;
        assert_eq!(rows, 1920);
        assert_eq!(prefill_steps(false, 1870, 1870, rows)?, [0..1870]);
        let rows = unit_capacity(1, 0, 4096)?;
        assert_eq!(rows, 64);
        assert_eq!(prefill_steps(false, 3, 1, rows)?, [0..1, 1..2, 2..3]);
        assert_eq!(unit_capacity(1, 128, 128)?, 128);
        assert!(unit_capacity(65, 0, 96).is_err());
        assert!(unit_capacity(1, 129, 128).is_err());
        Ok(())
    }

    #[test]
    fn graph_sweep_requires_startup_capture() {
        let _off = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
        assert!(check_sweep_prewarm(1).is_err());
        assert!(check_sweep_prewarm(2).is_ok());
    }

    #[test]
    fn wide_verify_requires_matching_role_and_swept_graphs() -> Result<()> {
        check_head_capacity(64, 64, true, false, true)?;
        for rows in 65..=128 {
            check_head_capacity(rows, 128, false, false, false)?;
            assert!(check_head_capacity(rows, 64, false, false, false).is_err());
            assert!(check_head_capacity(rows, 128, true, false, false).is_err());
            assert!(check_head_capacity(rows, 128, false, false, true).is_err());
        }
        assert!(check_head_capacity(127, 128, true, true, false).is_err());
        check_head_capacity(128, 128, true, true, false)?;
        assert!(check_head_capacity(128, 128, true, true, true).is_err());
        assert!(check_head_capacity(129, 128, false, false, false).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the sealed target ModelOpt FFN fixture and vendor token window"]
    fn independent_ffn_control_matches_actual_vendor_ids() -> Result<()> {
        let dir = PathBuf::from(std::env::var("LFM3_TEST_FFN_CONTROL")?);
        let root = PathBuf::from(std::env::var("LFM3_TEST_REFERENCE")?);
        let set: Set = read(&root.join("windows.json"))?;
        let win = set
            .windows
            .iter()
            .find(|w| w.id == "a00")
            .context("missing control window")?;
        let open = |ids: &[u32]| {
            super::super::ffn_control::Control::open(&dir, &set.set_sha256, &win.id, ids)
        };
        ensure!(open(&win.tokens)?.rows() == 64, "incomplete real FFN panel");
        ensure!(
            open(&win.tokens[1..]).is_err(),
            "shifted coordinates accepted"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the sealed LFM3 vendor own-text set"]
    fn accepts_native_set_and_all_real_generated_coordinates() -> Result<()> {
        let root = PathBuf::from(std::env::var("LFM3_TEST_REFERENCE")?);
        let set: Set = read(&root.join("windows.json"))?;
        ensure!(
            set.reference_snapshot.snapshot_revision == "1da06bec6a819da10b54c67e5c90972b46d81871"
                && set.windows.len() == 64,
            "unexpected source"
        );
        let mut count = 0;
        for window in &set.windows {
            let meta: Meta = read(
                &root
                    .join("golden/windows")
                    .join(&window.id)
                    .join("meta.json"),
            )?;
            let positions = scored(window, &meta)?;
            count += positions.len();
            for (idx, pos) in positions {
                ensure!(
                    meta.positions[idx] == pos
                        && window.roles[pos] == "gen"
                        && pos > 0
                        && pos < window.tokens.len(),
                    "misaligned predicted-token role"
                );
            }
        }
        ensure!(
            count == 12163 + 11140,
            "incomplete generated reference positions: {count}"
        );
        Ok(())
    }
}
