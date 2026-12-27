//! `ling33-golden --dump-hidden`: the stream after every layer, the routed experts and the top logits of a few given
//! tokens, in numbers and in a file. The digests of the self-test say whether two runs of this engine differ; this can be
//! compared with another implementation, layer by layer.
//!
//! The states come from the launch list's own [`Op::Tap`](super::layers::Op::Tap), which a launch without a drafter does not
//! have: [`Backend::tap_every_layer`] puts one at the end of every layer once the launch is checked, and nothing else in the
//! list changes. A tap waits for GPU 0 and copies to the host, so nothing here is timed.
//!
//! With `--dump-image` the prompt has an image, which goes the server's way: its processor, the markers of its template
//! and its tower. The file then also has what the tower gave and the places of all rows.
use super::{
    host::{Rows as TapRows, Taps},
    layers::Buf,
    options::EngineArgs,
    pools::{self, UNIT_ROWS},
    prefill::MIN_ROWS,
    prefix::Keep,
    scheduler::{Backend, RequestProcessor, RowPositions},
    startup::{with_runtime, Planned, Runtime},
};
use crate::shared::{memory::device::Stream, memory_report::ready::hash_file, prefix::view, qwen::scheduler::{score_appended, Backend as _}, token_io::DeviceLogits};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{MediaPoll, MediaWaiter, RequestMedia}, prefix::RefPagePool};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use serde_json::{json, Map, Value};
use cuteafd_loader_io::media::{decode, ImageProcessor};
use std::{cell::RefCell, collections::BTreeMap, io::Write, path::{Path, PathBuf}, rc::Rc, sync::Arc, time::{Duration, Instant}};

/// Rows whose states are kept: the last ones.
const KEPT: usize = 8;
/// Logits kept of a row.
const TOP: usize = 1024;
/// More tokens than this could be two prefill units, and the routes are read from one.
const MOST: usize = 256;
const _: () = assert!(MOST <= MIN_ROWS);

#[derive(Debug, Clone, Default, clap::Args)]
pub struct DumpArgs {
    /// Instead of the checks, prefills the tokens of `--dump-tokens` in one unit and writes the hidden states after every
    /// layer, the routed experts and the top logits to this new safetensors file.
    #[arg(long, requires = "dump_tokens", conflicts_with_all = ["tokens", "prompt_rows", "report", "baseline"])]
    pub dump_hidden: Option<PathBuf>,
    /// The token ids for `--dump-hidden`, 8 to 256 of them: a JSON list, or an object that has it as `tokens`.
    #[arg(long, requires = "dump_hidden")]
    pub dump_tokens: Option<PathBuf>,
    /// The same tokens once more into this file, the last 8 decoded one by one behind a prefill of the others.
    #[arg(long, requires = "dump_hidden")]
    pub dump_decode: Option<PathBuf>,
    /// The image of the prompt, a PNG or JPEG. `--dump-tokens` is then an object that also has the prompt as the chat template
    /// writes it, as `rendered`: the server's processor has to make the given tokens of it. Needs the vision tower.
    #[arg(long, requires = "dump_hidden")]
    pub dump_image: Option<PathBuf>,
}

/// An image of the prompt as the server has it behind its tower: the features of its rows, and the places of all rows.
struct Seen {
    media: RequestMedia,
    positions: Rc<dyn RowPositions>,
}

/// Takes `png` the server's own way. `tokens` is what the reference made of `rendered` with the image.
fn see(runtime: &mut Runtime<'_, '_>, rendered: &str, png: &[u8], tokens: &[u32]) -> Result<Seen> {
    let preparer = runtime.preparer.clone().context("--dump-image needs the vision tower, which this launch has not loaded")?;
    let image = Arc::new(preparer.config().prepare_rgb(decode(png, Default::default())?, preparer.encoder())?);
    let ids = cuteafd_loader_io::cached_tokenizer(runtime.planned.launch.view.snapshot())?.encode_ids(rendered)?;
    let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(),
        finish_detail: Default::default(), literal_spans: Vec::new(), prompt: rendered.to_owned(), constraint: None, images: Vec::new(), media: vec![image],
        audio: Vec::new(), max_tokens: 1, sampling: Default::default(), stop_token_ids: Vec::new(), events: tokio::sync::mpsc::unbounded_channel().0, usage: None,
        probe: None };
    let (prompt, media, jobs) = runtime.backend.prepare(job, ids)?;
    ensure!(prompt.tokens == tokens, "the server makes {} tokens of the prompt and its image, and they are not the {} of --dump-tokens", prompt.tokens.len(), tokens.len());
    runtime.media.enqueue(MediaWaiter::new(prompt, media, jobs, 0)?).map_err(|(_, error)| error)?;
    let deadline = Instant::now() + Duration::from_secs(120);
    let ready = loop {
        match runtime.media.poll(|_| false) {
            MediaPoll::Ready(ready) => break ready,
            MediaPoll::Failed(_, error) => return Err(error).context("the tower did not encode the image"),
            _ => {
                ensure!(Instant::now() < deadline, "the tower did not encode the image in 120 s");
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    };
    let (prompt, media) = ready.reconcile(0).ok().context("the image was not encoded for the whole prompt")?.into_parts();
    let positions = runtime.backend.coordinates(&prompt.tokens, &prompt.job, &media)?.context("an image without places for its rows")?;
    Ok(Seen { media, positions })
}

/// What the tower gave for the rows of the images, BF16 widened, and T, H and W of all `rows` rows, one axis after the other.
fn tower(seen: &Seen, rows: usize) -> Result<(Vec<f32>, Vec<i32>)> {
    let mut projected = Vec::new();
    for span in 0..seen.media.spans().len() {
        projected.extend(seen.media.span_features(span).context("an image that the tower did not encode")?.chunks_exact(2).map(bf16));
    }
    let places = seen.positions.rows(0, rows)?;
    Ok((projected, (0..3).flat_map(|axis| places.chunks_exact(3).map(move |row| row[axis] as i32)).collect()))
}

/// What the taps of a run have read so far, in the order of the rows.
#[derive(Default)]
struct Recording {
    /// The routes of the call that runs, one buffer for all layers: a layer's stay there until the next layer routes.
    routes: Option<Buffer>,
    /// By layer.
    hidden: Vec<Vec<f32>>,
    experts: BTreeMap<usize, Vec<i32>>,
}

/// Stands where a drafter would, on the stream of GPU 0.
struct Recorder<'a> {
    stream: Rc<Stream<'a>>,
    /// Bytes of a row.
    row: usize,
    /// By layer, whether it routes.
    routed: Vec<bool>,
    recording: Rc<RefCell<Recording>>,
}

fn bf16(bytes: &[u8]) -> f32 { f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16) }

impl Taps for Recorder<'_> {
    /// The stream before layer `boundary` is the one after the layer before it.
    fn tap(&self, boundary: usize, hidden: Buffer, _: Option<Buffer>, rows: TapRows) -> Result<()> {
        let mut out = self.recording.borrow_mut();
        let layer = boundary.checked_sub(1).context("no layer ends before the first one")?;
        let read = |buffer: Buffer, first: usize, bytes: usize| -> Result<Vec<u8>> {
            let mut out = vec![0; bytes];
            self.stream.copy_d2h(&mut out, view(buffer, first, bytes)?)?;
            Ok(out)
        };
        let states = read(hidden, rows.first * self.row, rows.rows * self.row)?;
        out.hidden[layer].extend(states.chunks_exact(2).map(bf16));
        if self.routed[layer] {
            let routes = out.routes.context("a tap outside of a dump's own calls")?;
            let ids = read(routes, 0, routes.bytes)?;
            out.experts.entry(layer).or_default().extend(ids.chunks_exact(4).map(|id| i32::from_le_bytes([id[0], id[1], id[2], id[3]])));
        }
        Ok(())
    }
}

type Served<'a> = Backend<'a, RequestProcessor, Keep>;

/// The numbers of one file. Of every tensor the rows are the last ones of `tokens`.
struct Dump {
    tokens: Vec<u32>,
    /// By layer [`KEPT`] rows.
    hidden: Vec<Vec<f32>>,
    /// By routed layer the ids of all rows that ran as the file says: the prefilled ones, or the decoded ones.
    experts: BTreeMap<usize, Vec<i32>>,
    top_ids: Vec<i32>,
    top_values: Vec<f32>,
    /// With an image: [`tower`].
    vision: Option<(Vec<f32>, Vec<i32>)>,
    /// Experts of a row, and logits kept of one.
    topk: usize,
    kept: usize,
}

/// The highest logits of a row with their ids, highest first, the lower id first of equal ones.
fn top(row: &[f32]) -> (Vec<i32>, Vec<f32>) {
    let mut ids = (0..row.len()).collect::<Vec<_>>();
    ids.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    ids.truncate(TOP);
    (ids.iter().map(|&id| id as i32).collect(), ids.iter().map(|&id| row[id]).collect())
}

/// Lets `backend` record from now on. Everything it runs afterwards has to go through [`record`].
fn attach(backend: &mut Served<'_>) -> Rc<RefCell<Recording>> {
    let recording = Rc::new(RefCell::new(Recording::default()));
    let cfg = &backend.engine().cfg;
    let recorder = Recorder { stream: backend.engine().lead().stream.clone(), row: cfg.hidden * 2,
        routed: (0..cfg.layers).map(|layer| cfg.is_moe(layer)).collect(), recording: recording.clone() };
    backend.tap_every_layer(Box::new(recorder));
    recording
}

/// Runs `tokens` as one request without a cache: in one prefill unit, or with `decoded` the last [`KEPT`] in steps of one
/// row behind a prefill of the others. `seen`: the image among them.
fn record(backend: &Served<'_>, recording: &RefCell<Recording>, tokens: &[u32], decoded: bool, slot: usize, seen: Option<&Seen>) -> Result<Dump> {
    let (engine, sizes) = (backend.engine(), backend.sizes());
    let (cfg, rows) = (&engine.cfg, tokens.len());
    ensure!(rows <= sizes.prefill.rows.min(sizes.context), "{rows} tokens are more than one prefill unit of {} rows", sizes.prefill.rows);
    // The routes of the unit in the first flight slot, or of the decode step.
    let start = |wave: usize, rows: usize| -> Result<()> {
        recording.borrow_mut().routes = Some(view(engine.buffer(0, wave, Buf::RouteIds)?, 0, rows * cfg.topk * 4)?);
        Ok(())
    };
    *recording.borrow_mut() = Recording { hidden: vec![Vec::new(); cfg.layers], ..Default::default() };
    let mut pool = RefPagePool::new(engine.layout.units(), UNIT_ROWS);
    let pages = pool.alloc(pools::units(rows)).context("no units for the tokens")?;
    let mut request = backend.placement(pages, i32::try_from(slot)?);
    if let Some(seen) = seen { backend.bind_request(&mut request, Some(seen.positions.clone()), seen.media.clone(), tokens, 0)?; }
    let (mut top_ids, mut top_values) = (Vec::new(), Vec::new());
    let mut keep = |logits: DeviceLogits| -> Result<()> {
        for row in logits.to_host(backend.library())?.chunks_exact(logits.vocab) {
            let (ids, values) = top(row);
            top_ids.extend(ids);
            top_values.extend(values);
        }
        Ok(())
    };
    if decoded {
        let (before, last) = tokens.split_at(rows - KEPT);
        backend.prefill_device(&mut request, before, 0, &pool)?;
        for token in last.chunks(1) {
            start(0, 1)?;
            // With BMS records the row that completes a page is followed by its seal, as in a served request.
            keep(score_appended(backend, &mut request, token, &pool)?.context("a step without logits")?)?;
        }
    } else {
        start(1, rows)?;
        let taps = vec![TapRows { first: rows - KEPT, rows: KEPT, to: 0 }];
        keep(backend.prefill_tapped(&mut request, tokens, rows.min(sizes.prefill.logit_rows), taps, &pool)?)?;
    }
    let Recording { hidden, experts, .. } = recording.take();
    let routed = if decoded { KEPT } else { rows };
    // A layer that a tap missed or saw twice has another number of rows.
    for (layer, states) in hidden.iter().enumerate() {
        let ids = experts.get(&layer).map_or(0, Vec::len);
        ensure!(states.len() == KEPT * cfg.hidden && ids == if cfg.is_moe(layer) { routed * cfg.topk } else { 0 },
            "layer {layer} left {} numbers and {ids} routes", states.len());
    }
    let vision = seen.map(|seen| tower(seen, rows)).transpose()?;
    Ok(Dump { tokens: tokens.to_vec(), hidden, experts, top_ids, top_values, vision, topk: cfg.topk, kept: TOP.min(cfg.vocab) })
}

/// Writes a new safetensors file. The workspace reads such files and has no writer for several tensors outside of tests.
fn write(path: &Path, dump: &Dump, facts: &[(&str, String)]) -> Result<()> {
    let (mut header, mut data) = (Map::new(), Vec::<u8>::new());
    header.insert("__metadata__".into(), facts.iter().map(|(name, value)| (name.to_string(), json!(value))).collect::<Map<_, _>>().into());
    let mut add = |name: String, dtype: &str, columns: Option<usize>, values: &mut dyn Iterator<Item = [u8; 4]>| {
        let first = data.len();
        data.extend(values.flatten());
        let numbers = (data.len() - first) / 4;
        let shape = columns.map_or_else(|| vec![numbers], |columns| vec![numbers / columns, columns]);
        header.insert(name, json!({ "dtype": dtype, "shape": shape, "data_offsets": [first, data.len()] }));
    };
    add("tokens".into(), "I32", None, &mut dump.tokens.iter().map(|token| token.to_le_bytes()));
    if let Some((projected, positions)) = &dump.vision {
        // Named and shaped as in the reference's file of its tower.
        add("projected".into(), "F32", Some(dump.hidden[0].len() / KEPT), &mut projected.iter().map(|value| value.to_le_bytes()));
        add("positions".into(), "I32", Some(dump.tokens.len()), &mut positions.iter().map(|place| place.to_le_bytes()));
    }
    for (layer, states) in dump.hidden.iter().enumerate() {
        add(format!("layer.{layer}.hidden"), "F32", Some(states.len() / KEPT), &mut states.iter().map(|value| value.to_le_bytes()));
    }
    for (layer, ids) in &dump.experts {
        add(format!("layer.{layer}.experts"), "I32", Some(dump.topk), &mut ids.iter().map(|id| id.to_le_bytes()));
    }
    add("logits.top_ids".into(), "I32", Some(dump.kept), &mut dump.top_ids.iter().map(|id| id.to_le_bytes()));
    add("logits.top_values".into(), "F32", Some(dump.kept), &mut dump.top_values.iter().map(|value| value.to_le_bytes()));
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = std::fs::File::create_new(path).with_context(|| format!("creating {}", path.display()))?;
    for part in [&(header.len() as u64).to_le_bytes()[..], &header, &data] { file.write_all(part)?; }
    file.sync_all().with_context(|| format!("writing {}", path.display()))
}

/// The ids of `--dump-tokens`, refused before anything is loaded.
fn tokens(path: &Path, decoded: bool) -> Result<Vec<u32>> {
    let text = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    // The reference's case files have the ids beside the messages they were rendered from.
    let list = match serde_json::from_slice(&text)? { Value::Object(mut case) => case.remove("tokens").unwrap_or_default(), list => list };
    let tokens: Vec<u32> = serde_json::from_value(list).with_context(|| format!("{} has no JSON list of token ids, alone or as `tokens`", path.display()))?;
    // Something has to be there before the first decoded row.
    let least = KEPT + usize::from(decoded);
    ensure!((least..=MOST).contains(&tokens.len()), "--dump-tokens has {} ids, and a dump takes {least} to {MOST}", tokens.len());
    Ok(tokens)
}

/// The prompt of `--dump-tokens` as the chat template writes it, for `--dump-image`.
fn rendered(path: &Path) -> Result<String> {
    let case: Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
    case["rendered"].as_str().map(str::to_owned).with_context(|| format!("--dump-image needs the prompt's text as `rendered` in {}", path.display()))
}

/// What the numbers were made with.
fn facts(planned: &Planned, args: &EngineArgs) -> Result<Vec<(&'static str, String)>> {
    let (launch, build) = (&planned.launch, cuteafd_core::build_identity());
    let [(_, prefill), (_, decode)] = launch.activations();
    Ok(vec![("format", "ling33-hidden/1".into()), ("package", launch.view.snapshot().display().to_string()), ("prefill_activations", prefill.to_string()),
        ("decode_activations", decode.to_string()), ("programs_sha256", hash_file(&args.manifest)?), ("commit", build.commit().into()),
        ("dirty", build.dirty().into()), ("gpus", launch.shape.gpus.to_string()), ("kv_cache", launch.kv_cache.to_string()),
        ("kda_state", launch.kda_state.label().to_string()), ("hidden", "after the layer, before the next norm; BF16 widened to FP32".into())])
}

/// Runs the dump in place of the checks, on the launch that `args` describe.
pub(super) fn run(args: &EngineArgs, dump: &DumpArgs) -> Result<()> {
    let (hidden, list) = dump.dump_hidden.as_deref().zip(dump.dump_tokens.as_deref()).context("--dump-hidden and --dump-tokens go together")?;
    let tokens = tokens(list, dump.dump_decode.is_some())?;
    let image = dump.dump_image.as_deref().map(|png| -> Result<_> {
        Ok((rendered(list)?, std::fs::read(png).with_context(|| format!("reading {}", png.display()))?, hash_file(png)?))
    }).transpose()?;
    let files = [Some((hidden, false)), dump.dump_decode.as_deref().map(|path| (path, true))];
    let files = files.into_iter().flatten().collect::<Vec<_>>();
    for (path, _) in &files { ensure!(!path.exists(), "{} is there already", path.display()); }
    with_runtime(args, |mut runtime| {
        // On the list that is served.
        runtime.check_ready_alone(&args.prefix)?;
        let vocab = runtime.backend.engine().cfg.vocab;
        ensure!(tokens.iter().all(|&token| (token as usize) < vocab), "--dump-tokens has ids past the vocabulary of {vocab}");
        let mut facts = facts(runtime.planned, args)?;
        let seen = image.as_ref().map(|(rendered, png, _)| see(&mut runtime, rendered, png, &tokens)).transpose()?;
        if let Some((.., sha)) = &image { facts.push(("image_sha256", sha.clone())); }
        let recording = attach(&mut runtime.backend);
        for (n, &(path, decoded)) in files.iter().enumerate() {
            // Another slot, so that nothing the first run has left can reach the second.
            let numbers = record(&runtime.backend, &recording, &tokens, decoded, n % runtime.backend.sizes().slots, seen.as_ref())?;
            let mode = if decoded { "decode" } else { "prefill" };
            write(path, &numbers, &[&facts[..], &[("mode", mode.into())]].concat())?;
            println!("ling33-golden: {mode} of {} tokens, {} layers: {}", tokens.len(), numbers.hidden.len(), path.display());
        }
        Ok(())
    })
}

#[cfg(test)]
#[path = "dump_tests.rs"]
mod tests;
