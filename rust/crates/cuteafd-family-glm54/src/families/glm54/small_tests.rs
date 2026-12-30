//! A small GLM-5.4 with random weights on one card, compared with the reference of #1211 after every logical layer.
//! The kernels run at their real widths; the experts are a stand-in that both sides compute.
use super::{
    engine::{poison, Engine, Frame, ExpertCall, Part, Plan, StepHost},
    host::count_routes,
    host_cache_tests::{came_from, leave, on_card, Cache as HostCache, Forgetful, From, Lost},
    memory::row_bytes,
    prefix::{Placement, Prefix},
    record_tests::{self, KEY},
    schedule::{Buf, Op},
    tables::Span,
    weights::{Loaded, Weights},
    window::WindowPool,
};
use crate::shared::{bms_seal::commit_seals, memory::{device::{Allocation, Device}, weight_arena::DeviceWeightArena, TEST}, prefix::{budget::HostBudget, view, PrefixArgs}, vision::still};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_usage::{Geometry, Reader}, memory_layout::ArenaTag, MlaKvLayout as Kv};
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsageDevice, UsagePhase, UsageStorage}, native_library_lifetime_fixture::Fixture, programs::Programs, test_support::CudaStreamGate, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{catalog, dense::{DenseCore, DensePrecision}, routed, testing, CacheLayout, ContextLayout, Catalog, GlmLoopConfig, StepPrograms, StepShape};
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_engine::{media::MediaChunk, prefix::{After, MarkSlot, PrefixFamily, SnapshotKind, TailCopy}};
use cuteafd_hostcache::{copy::{CopyEngine, Stream}, pool::{HostRange, PinnedMemory}};
use cuteafd_loader_placement::placement::graph_reserve;
use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill::Policy};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{cell::{Cell, RefCell}, collections::{BTreeMap, BTreeSet}, ffi::c_void, fs::File, ops::Range, os::unix::fs::FileExt, path::{Path, PathBuf}, rc::Rc, sync::atomic::Ordering, time::{Duration, Instant}};

const UNIT: usize = 1024;
const DECODE: usize = 64;
pub(super) const PAGE: usize = 64;
/// Error of a layer that starts from the reference's state. Rough: the shares find the known mistakes, this the others.
const LIMIT: f64 = 0.1;

fn f32s(bytes: &[u8]) -> Vec<f32> { bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() }
fn i32s(bytes: &[u8]) -> Vec<i32> { bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect() }
pub(super) fn from_bf16(bytes: &[u8]) -> Vec<f32> { bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect() }

/// Nearest BF16, ties to even.
fn to_bf16(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| {
        let bits = value.to_bits();
        let up = bits & 0xffff > 0x8000 || bits & 0x1ffff == 0x18000;
        ((bits >> 16) as u16 + u16::from(up)).to_le_bytes()
    }).collect()
}

pub(super) fn e4m3(byte: u8) -> f32 {
    let (exponent, fraction) = (i32::from(byte >> 3 & 15), f32::from(byte & 7));
    let size = if exponent == 0 { fraction / 8.0 * 2f32.powi(-6) } else { (1.0 + fraction / 8.0) * 2f32.powi(exponent - 7) };
    if byte & 0x80 == 0 { size } else { -size }
}

/// What the stand-in for expert `expert` of physical layer `layer` multiplies its input by.
fn factor(layer: usize, expert: i32) -> f32 { ((167 * expert as usize + 31 * layer + 13) % 256) as f32 / 128.0 }

/// `Shared` plus `part` of the chosen experts, from what the real experts would get: FP8 rows with one exponent per 32 values.
fn stand_in(layer: usize, hidden: usize, topk: usize, wire: &[u8], ids: &[i32], weights: &[f32], shared: &[f32], part: f32) -> Vec<f32> {
    let row = hidden + hidden / 32;
    shared.chunks_exact(hidden).enumerate().flat_map(|(n, shared)| {
        let (values, exponents) = wire[n * row..][..row].split_at(hidden);
        let sum = (n * topk..(n + 1) * topk).map(|at| weights[at] * factor(layer, ids[at])).sum::<f32>() * part;
        shared.iter().enumerate().map(|(i, &shared)|
            shared + sum * e4m3(values[i]) * 2f32.powi(i32::from(exponents[i / 32]) - 127)).collect::<Vec<_>>()
    }).collect()
}

/// The rows of a request, with the positions and features of its images.
pub(super) struct Prompt {
    pub(super) tokens: Vec<u32>,
    pub(super) rope: RopePositions,
    /// The indices are rows of the request.
    pub(super) media: MediaChunk,
    /// Rows of a prefill unit.
    pub(super) unit: usize,
    /// Where another request goes on from a snapshot of this one.
    pub(super) snapshots: Vec<usize>,
}

impl Prompt {
    fn text(tokens: Vec<u32>) -> Self { Self { tokens, rope: RopePositions::default(), media: MediaChunk::default(), unit: UNIT, snapshots: Vec::new() } }

    /// As long and in the same units.
    fn with_other_text(&self) -> Self { Self { unit: self.unit, ..Self::text(self.tokens.iter().map(|token| 16 + (token + 1) % 4000).collect()) } }

    /// The text again and again, up to `rows` rows.
    fn repeated(&self, rows: usize) -> Self { Self { unit: self.unit, ..Self::text(self.tokens.iter().copied().cycle().take(rows).collect()) } }

    /// Whether the same rows always have the same bits. In a rehearsal the token embedding writes nothing and the image's rows are
    /// written, so what earlier steps have left stays between them.
    fn gives_bits(&self) -> bool { !rehearsal() || self.media.indices.is_empty() }

    /// The features for the rows `rows`, counted from the first of them.
    fn features(&self, rows: Range<usize>) -> MediaChunk {
        let mut out = MediaChunk::default();
        if self.media.indices.is_empty() { return out; }
        let each = self.media.features.len() / self.media.indices.len();
        for (&row, features) in self.media.indices.iter().zip(self.media.features.chunks_exact(each)) {
            if !rows.contains(&(row as usize)) { continue; }
            out.indices.push(row - rows.start as u32);
            out.features.extend_from_slice(features);
        }
        out
    }
}

struct Host<'e, 'a> {
    engine: &'e Engine<'a>,
    wave: usize,
    tokens: Vec<u32>,
    media: MediaChunk,
    /// By boundary.
    states: BTreeMap<usize, Vec<u8>>,
    /// By logical layer.
    routes: BTreeMap<usize, Vec<i32>>,
    logits: Vec<u8>,
    /// Two cards: the first boundary at which they have another residual stream.
    differs: Option<String>,
    /// The server's counters, and the phase they count.
    usage: Option<(&'e ExpertUsage<'a>, UsagePhase)>,
}

/// Both cards have the same bits in the first `rows` rows of `buf`; or how many values differ, by how much, and where.
fn same_on_both(engine: &Engine<'_>, wave: usize, buf: Buf, rows: usize) -> Result<()> {
    let row = super::memory::row_bytes(&engine.cfg, buf, 2).context("a buffer without rows")?;
    let [first, second] = [0, 1].map(|gpu| -> Result<Vec<u8>> {
        let mut out = vec![0; rows * row];
        engine.gpus[gpu].stream.copy_d2h(&mut out, view(engine.buffer(gpu, wave, buf)?, 0, rows * row)?)?;
        Ok(out)
    });
    let (first, second) = (first?, second?);
    if first == second { return Ok(()); }
    let at = first.chunks_exact(2).zip(second.chunks_exact(2)).enumerate().filter(|(_, (a, b))| a != b).map(|(at, _)| at).collect::<Vec<_>>();
    let most = from_bf16(&first).iter().zip(from_bf16(&second)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let (rows_of, columns_of) = (at.iter().map(|at| at / (row / 2)).collect::<BTreeSet<_>>(), at.iter().map(|at| at % (row / 2)).collect::<BTreeSet<_>>());
    let range = |of: &BTreeSet<usize>| format!("{} between {:?} and {:?}", of.len(), of.first(), of.last());
    anyhow::bail!("{buf:?}: {} of {} values differ, by at most {most} if they are BF16; rows {}, columns {}; first [{}, {}]", at.len(), first.len() / 2,
        range(&rows_of), range(&columns_of), at[0] / (row / 2), at[0] % (row / 2))
}

/// Runs the launches of `frame` one by one, up to the first after which the cards have other bits.
fn first_difference(engine: &Engine<'_>, frame: &Frame, wave: usize, host: &mut Host<'_, '_>) -> Result<String> {
    let rows = host.tokens.len();
    for (at, op) in engine.list(frame).ops.iter().enumerate() {
        engine.run(frame, at..at + 1, host)?;
        if op.lead_only() { continue; }
        // What a launch gives that both cards have as a whole.
        let given = match op {
            Op::Program { pointers, .. } => pointers.iter().filter(|(name, _)| ["residual", "out", "q_resid", "output_indices"].contains(name)).map(|&(_, buf)| buf).collect(),
            Op::Project { output, .. } | Op::Join { output, .. } => vec![*output],
            Op::SelectRoutes { .. } => vec![Buf::RouteIds, Buf::RouteWeights],
            Op::Share => vec![Buf::Hidden],
            _ => Vec::new(),
        };
        for buf in given.into_iter().filter(|buf| matches!(buf, Buf::Hidden | Buf::Input | Buf::Delta | Buf::QueryResidual | Buf::Topk | Buf::RouteIds | Buf::RouteWeights)) {
            if let Err(error) = same_on_both(engine, wave, buf, rows) { return Ok(format!("one by one: first after launch {at}, {op:?}: {error}")); }
        }
    }
    Ok("one by one: no difference".into())
}

impl Host<'_, '_> {
    fn read(&self, gpu: usize, buffer: Buffer, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0; bytes];
        self.engine.gpus[gpu].stream.copy_d2h(&mut out, view(buffer, 0, bytes)?)?;
        Ok(out)
    }
}

impl StepHost for Host<'_, '_> {
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()> {
        ensure!(self.tokens.len() == rows, "{} tokens for {rows} rows", self.tokens.len());
        let lead = self.engine.lead();
        lead.weights.embedding()?.embed(&self.tokens, lead.wave_buffer(wave, "ids")?, 1, hidden, stream)?;
        still::inject(&lead.stream, &self.media, lead.wave_buffer(wave, "delta")?, lead.wave_buffer(wave, "select")?, hidden, rows, self.engine.cfg.hidden)
    }
    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        self.usage.filter(|_| call.gpu == 0).map_or(Ok(()), |(usage, phase)| count_routes(usage, &call, phase, stream))
    }
    fn on_card(&self, _: usize) -> bool { true }
    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let cfg = &self.engine.cfg;
        let (h, k, rows) = (cfg.hidden, cfg.topk, call.rows);
        let read = |buffer, bytes| self.read(call.gpu, buffer, bytes);
        let ids = i32s(&read(call.route_ids, rows * k * 4)?);
        ensure!(ids.iter().all(|id| (0..cfg.experts as i32).contains(id)), "layer {} chose an expert that does not exist", call.logical);
        let out = stand_in(call.physical, h, k, &read(call.input, rows * (h + h / 32))?, &ids,
            &f32s(&read(call.route_weights, rows * k * 4)?), &from_bf16(&read(call.shared, rows * h * 2)?),
            1.0 / self.engine.gpus.len() as f32);
        // Both GPUs choose the same experts.
        if let Some(other) = self.routes.insert(call.logical, ids) { ensure!(call.gpu > 0 && other == self.routes[&call.logical], "layer {}: other routes on GPU {}", call.logical, call.gpu); }
        // The whole buffer, as a later step may have more rows than the first.
        // SAFETY: a live buffer with room for `rows` rows; the call stages the bytes before it returns.
        unsafe { self.engine.gpus[call.gpu].stream.device.library.copy_h2d_ordered(call.out, &to_bf16(&out), stream) }
    }
    fn tap(&mut self, boundary: usize, hidden: Buffer, rows: usize, _: *mut c_void) -> Result<()> {
        // Behind the last layer only card 0 goes on.
        if self.engine.gpus.len() == 2 && self.differs.is_none() && boundary < self.engine.lists.decode.layers.len() {
            self.differs = same_on_both(self.engine, self.wave, Buf::Hidden, rows).err().map(|error| format!("before layer {boundary}: {error}"));
        }
        let state = self.read(0, hidden, rows * self.engine.cfg.hidden * 2)?;
        self.states.insert(boundary, state);
        Ok(())
    }
    fn head(&mut self, input: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        let (cfg, Loaded::Bf16(weight)) = (&self.engine.cfg, self.engine.lead().weights.head()?) else { anyhow::bail!("an encoded head") };
        let (kept, logits) = (rows.min(DECODE), self.engine.logits()?);
        // SAFETY: `kept` rows of both buffers, which live as long as the engine.
        unsafe {
            self.engine.lead().stream.device.library.vocab_head_rows(view(input, (rows - kept) * cfg.hidden * 2, kept * cfg.hidden * 2)?.ptr,
                weight.ptr, logits.ptr.cast(), kept, cfg.hidden, cfg.vocab_size, stream)?;
        }
        self.logits = self.read(0, logits, kept * cfg.vocab_size * 4)?;
        Ok(())
    }
}

/// `reference.safetensors`.
pub(super) struct Reference { file: File, tensors: Value, base: u64 }

impl Reference {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let (tensors, base) = testing::header(&file)?;
        Ok(Self { file, tensors, base })
    }
    fn has(&self, name: &str) -> bool { self.tensors.get(name).is_some() }
    /// Rows `rows` of a tensor.
    pub(super) fn rows(&self, name: &str, rows: Range<usize>) -> Result<Vec<u8>> {
        let tensor = self.tensors.get(name).with_context(|| format!("the reference has no {name}"))?;
        let at = |n: usize| tensor["data_offsets"][n].as_u64().context("offset");
        let (start, end) = (at(0)?, at(1)?);
        let row = (end - start) / tensor["shape"][0].as_u64().context("shape")?;
        ensure!(rows.end as u64 * row <= end - start, "{name} has fewer than {} rows", rows.end);
        let mut out = vec![0; rows.len() * row as usize];
        self.file.read_exact_at(&mut out, self.base + start + rows.start as u64 * row)?;
        Ok(out)
    }
    pub(super) fn tokens(&self) -> Result<Vec<u32>> {
        let total = self.tensors["tokens"]["shape"][0].as_u64().context("tokens")? as usize;
        Ok(self.rows("tokens", 0..total)?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32).collect())
    }
    fn states(&self, name: &str, rows: Range<usize>) -> Result<Vec<f32>> { Ok(f32s(&self.rows(name, rows)?)) }
}

/// Relative errors, over all rows and of the worst one, collected in parts.
#[derive(Default, Clone, Copy, Debug)]
struct Error { difference: f64, norm: f64, worst: f64 }

impl Error {
    fn add(&mut self, found: &[f32], wanted: &[f32], row: usize) {
        assert_eq!(found.len(), wanted.len());
        for (found, wanted) in found.chunks_exact(row).zip(wanted.chunks_exact(row)) {
            let (d, n) = found.iter().zip(wanted).fold((0.0, 0.0), |(d, n), (&a, &b)|
                (d + (f64::from(a) - f64::from(b)).powi(2), n + f64::from(b).powi(2)));
            (self.difference, self.norm) = (self.difference + d, self.norm + n);
            // NaN counts as the worst, whatever comes after it.
            let error = (d / n).sqrt();
            if !self.worst.is_nan() && !(error <= self.worst) { self.worst = error; }
        }
    }
    fn all(&self) -> f64 { (self.difference / self.norm).sqrt() }
    /// Every value has a part in these sums, so one that is no finite number shows in them.
    fn finite(&self) -> bool { self.all().is_finite() && self.worst.is_finite() }
}

#[test]
fn the_worst_row_is_never_forgotten() {
    let of = |found: &[f32]| { let mut error = Error::default(); error.add(found, &[1.0; 4], 1); error };
    assert_eq!(of(&[1.0, 1.5, 1.25, 1.0]).worst, 0.5);
    for row in 0..4 {
        let mut found = [1.0; 4];
        found[row] = f32::NAN;
        let error = of(&found);
        assert!(error.worst.is_nan() && error.all().is_nan() && !error.finite(), "row {row}");
    }
}

/// How much of a mistake the engine makes: the part of a row's error that points where the mistake points, as the median of
/// the rows. 1 if it makes the mistake, about 0 if it only rounds differently, however large either is. A sum over all rows
/// would not do: the few rows in which rounding makes the router choose another expert would decide it.
#[derive(Default, Clone)]
struct Share(Vec<f64>);

impl Share {
    fn add(&mut self, found: &[f32], wanted: &[f32], mistaken: &[f32], row: usize) {
        assert!(found.len() == wanted.len() && found.len() == mistaken.len());
        for ((found, wanted), mistaken) in found.chunks_exact(row).zip(wanted.chunks_exact(row)).zip(mistaken.chunks_exact(row)) {
            let (along, size) = found.iter().zip(wanted).zip(mistaken).fold((0.0, 0.0), |(along, size), ((&found, &wanted), &mistaken)| {
                let (e, d) = (f64::from(found) - f64::from(wanted), f64::from(mistaken) - f64::from(wanted));
                (along + e * d, size + d * d)
            });
            // The mistake changes nothing in this row.
            if size != 0.0 { self.0.push(along / size); }
        }
    }
    /// NaN if the mistake changes no row at all. Of two middle rows the larger one counts, so a mistake in exactly half of the
    /// rows is one.
    fn value(&self) -> f64 {
        let mut rows = self.0.clone();
        rows.sort_by(f64::total_cmp);
        rows.get(rows.len() / 2).copied().unwrap_or(f64::NAN)
    }
}

/// The folder `CUTEAFD_GLM54_OUT/{part}/{kv}` for the rows that an engine calculates, all of them without gaps from row 0 on:
/// whoever wants to judge them differently later does not need a card for that.
fn saved(part: &str, kv: Kv) -> Result<PathBuf> {
    let folder = Path::new(&var("CUTEAFD_GLM54_OUT")?).join(part).join(kv.to_string());
    std::fs::create_dir_all(&folder)?;
    Ok(folder)
}

/// A run's states before the layers in BF16, and the logits of its last rows in FP32.
fn save(folder: &Path, name: &str, run: &Run) -> Result<()> {
    for (boundary, state) in &run.states { std::fs::write(folder.join(format!("{name}.hidden.{boundary:02}.bf16")), state)?; }
    Ok(std::fs::write(folder.join(format!("{name}.logits.f32")), &run.logits)?)
}

/// Every layer alone against the reference, and against the reference with one planted mistake at a time.
struct Check {
    /// Where the rows go that are checked, as `alone.{state}.f32`; without it they are not kept.
    saved: Option<PathBuf>,
    reference: Reference,
    /// The same layers with keys and values from BMS records. 4 bits a value change the first layer's output by 0.11, whether
    /// the engine is right or not, so the size of its error is taken from these.
    records: Option<Reference>,
    mistakes: Vec<(String, Reference)>,
    errors: BTreeMap<String, Error>,
    /// By mistake and state.
    shares: BTreeMap<(String, String), Share>,
}

impl Check {
    fn open(folder: &Path, saved: Option<PathBuf>) -> Result<Self> {
        // They are calculated after the reference. Until they are there, only the size of the errors is checked.
        let planted = folder.join("single");
        let entries = if planted.exists() { std::fs::read_dir(&planted)?.collect::<Vec<_>>() } else { Vec::new() };
        ensure!(!planted.exists() || !entries.is_empty(), "no planted mistakes in {}", planted.display());
        let mut mistakes = entries.into_iter().map(|entry| {
            let path = entry?.path();
            Ok((path.file_stem().context("name")?.to_string_lossy().into_owned(), Reference::open(&path)?))
        }).collect::<Result<Vec<_>>>()?;
        // Far smaller than rounding in a text this short, so its share is chance. The test of `mrope_axes` checks the axes.
        mistakes.retain(|(name, _)| name != "axes-strictly-by-turns");
        mistakes.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Self { saved, reference: Reference::open(&folder.join("reference.safetensors"))?, records: None, mistakes, errors: BTreeMap::new(), shares: BTreeMap::new() })
    }

    /// Every state that the comparison asks for is there, and every mistake shows in one of them.
    fn complete(&self) -> Result<()> {
        let states = (0..=13).map(|n| format!("hidden.{n:02}")).chain(["raw.06".into(), "raw.10".into()]).collect::<Vec<_>>();
        for state in states.iter().map(String::as_str).chain(["tokens", "logits"]) { ensure!(self.reference.has(state), "the reference has no {state}"); }
        for (name, mistake) in &self.mistakes {
            let shown = states.iter().filter(|state| mistake.has(state)).collect::<Vec<_>>();
            ensure!(!shown.is_empty(), "mistake {name} shows in no state");
            println!("  {name}: {shown:?}");
        }
        Ok(())
    }

    fn add(&mut self, state: &str, rows: Range<usize>, found: &[f32], hidden: usize) -> Result<()> {
        if let Some(saved) = &self.saved {
            let file = File::options().create(true).truncate(rows.start == 0).write(true).open(saved.join(format!("alone.{state}.f32")))?;
            let bytes = found.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
            ensure!(file.metadata()?.len() == (rows.start * hidden * 4) as u64, "{state}: the rows before {} are not saved", rows.start);
            file.write_all_at(&bytes, (rows.start * hidden * 4) as u64)?;
        }
        let wanted = self.reference.states(state, rows.clone())?;
        let read = self.records.as_ref().map(|records| records.states(state, rows.clone())).transpose()?;
        self.errors.entry(state.to_owned()).or_default().add(found, read.as_ref().unwrap_or(&wanted), hidden);
        for (mistake, states) in self.mistakes.iter().filter(|(_, states)| states.has(state)) {
            self.shares.entry((mistake.clone(), state.to_owned())).or_default().add(found, &wanted, &states.states(state, rows.clone())?, hidden);
        }
        Ok(())
    }

    /// What the engine gets wrong.
    fn faults(&self) -> Vec<String> {
        let size = self.errors.iter().filter(|(_, error)| !(error.all() < LIMIT)).map(|(state, error)| format!("{state}: error {}", error.all()));
        let made = self.shares.iter().filter(|(_, share)| !(share.value() < 0.5))
            .map(|((mistake, state), share)| format!("{state}: {mistake}, share {}", share.value()));
        size.chain(made).collect()
    }
}

/// What the whole model gives for all tokens: the states before the layers, and the logits of the decoded rows.
struct Run { states: BTreeMap<usize, Vec<u8>>, logits: Vec<u8> }

impl Run {
    /// The rows of `next` come after these.
    fn append(&mut self, next: Run) {
        for (boundary, state) in next.states { self.states.entry(boundary).or_default().extend(state); }
        self.logits.extend(next.logits);
    }

    fn same(&self, plain: &Run) -> Result<()> {
        for (boundary, state) in &self.states { ensure!(*state == plain.states[boundary], "other states before layer {boundary}"); }
        ensure!(self.logits == plain.logits, "other logits");
        Ok(())
    }
}

/// Holds back what is queued on `stream` after this, for a time or until it is dropped. The stand-in has no copies that could wait.
struct Hold<'a> { _gate: CudaStreamGate<'a>, timer: Option<std::thread::JoinHandle<()>> }

impl<'a> Hold<'a> {
    fn new(library: &'a NativeLibrary, stream: *mut c_void, time: Option<Duration>) -> Result<Option<Self>> {
        if rehearsal() { return Ok(None); }
        // SAFETY: the callers' streams outlive the gate. The thread releases it whatever this one waits for, and without a time nobody waits.
        let gate = unsafe { CudaStreamGate::new(library, stream)? };
        let release = gate.release_handle();
        let timer = time.map(|time| std::thread::spawn(move || { std::thread::sleep(time); release.store(true, Ordering::Release); }));
        Ok(Some(Self { _gate: gate, timer }))
    }
}

impl Drop for Hold<'_> {
    fn drop(&mut self) { if let Some(timer) = self.timer.take() { let _ = timer.join(); } }
}

struct Model<'a> {
    engine: Engine<'a>,
    window: WindowPool,
    layers: usize,
    /// In a rehearsal with two cards: the stand-in has a list of their exchanges, which a long test would fill.
    exchanges: Option<(&'a Fixture, &'a NativeLibrary)>,
    /// By slot, the pages that a prefix cache has given it.
    placed: BTreeMap<usize, Vec<u32>>,
    /// The server's counters, and what they have to be by phase, physical layer and expert. After the engine, which drains.
    usage: Option<(ExpertUsage<'a>, Vec<u64>)>,
}

impl<'a> Model<'a> {
    /// On one card.
    fn new(engine: Engine<'a>) -> Result<Self> {
        let window = engine.window_pool(4)?;
        Ok(Self { layers: engine.lists.decode.layers.len(), engine, window, exchanges: None, placed: BTreeMap::new(), usage: None })
    }
}

impl<'a> Model<'a> {
    /// The comparison of two cards after every step notices one changed value on card 1.
    fn sees_another_value(&self) -> Result<()> {
        let gpu = &self.engine.gpus[1];
        let one = view(self.engine.buffer(1, 0, Buf::Delta)?, 2 * self.engine.cfg.hidden + 6, 2)?;
        let mut value = [0; 2];
        gpu.stream.copy_d2h(&mut value, one)?;
        gpu.stream.device.run(|| gpu.stream.device.library.copy_h2d(one, &[value[0] ^ 1, value[1]]))?;
        let error = same_on_both(&self.engine, 0, Buf::Delta, 2).err().context("another value on one card is not noticed")?.to_string();
        ensure!(error.contains(": 1 of ") && error.ends_with("first [1, 3]"), "{error}");
        println!("another value on one card: noticed");
        Ok(())
    }

    /// The pages of a slot: a quarter of the pool, if no prefix cache gives them. On two GPUs their numbers alternate between them,
    /// as those of the pool do.
    fn pages(&self, slot: usize) -> Vec<u32> {
        if let Some(pages) = self.placed.get(&slot) { return pages.clone(); }
        let each = self.engine.layout.history_pages * self.engine.gpus.len() / 4;
        ((slot * each) as u32..((slot + 1) * each) as u32).collect()
    }

    /// One step over `tokens` from row `start` of `prompt` on; the first `keep` rows are the prompt's and accepted.
    fn step(&mut self, slot: usize, start: usize, tokens: &[u32], keep: usize, prefill: bool, prompt: &Prompt) -> Result<(BTreeMap<usize, Vec<u8>>, Vec<u8>)> {
        self.steps(&[(slot, start, tokens, keep)], prefill, prompt)
    }

    /// The same for several sequences of text at once, each with its slot, first row, tokens and accepted rows.
    fn steps(&mut self, parts: &[(usize, usize, &[u32], usize)], prefill: bool, prompt: &Prompt) -> Result<(BTreeMap<usize, Vec<u8>>, Vec<u8>)> {
        let pages = parts.iter().map(|&(slot, ..)| self.pages(slot)).collect::<Vec<_>>();
        for &(slot, start, tokens, _) in parts { self.window.reserve(slot, start, tokens.len())?; }
        let spans = parts.iter().zip(&pages).map(|(&(slot, start, tokens, _), pages)| Span { slot, pages, start, rows: tokens.len(), rope: &prompt.rope }).collect::<Vec<_>>();
        let tokens = parts.iter().flat_map(|(_, _, tokens, _)| tokens.iter().copied()).collect::<Vec<_>>();
        let (start, keep) = (parts[0].1, parts[0].3);
        let engine = &self.engine;
        let frame = if prefill { engine.begin_prefill(0, &self.window, &spans, &[start + tokens.len()])? } else { engine.begin_decode(&self.window, &spans)? };
        let wave = if prefill { frame_wave() } else { 0 };
        let new = || Ok::<_, anyhow::Error>(Host { engine, wave, tokens: tokens.clone(), media: prompt.features(start..start + keep), states: BTreeMap::new(),
            routes: BTreeMap::new(), logits: Vec::new(), differs: None,
            usage: self.usage.as_ref().map(|(usage, _)| (usage, if prefill { UsagePhase::Prefill } else { UsagePhase::Decode })) });
        let mut host = new()?;
        engine.run(&frame, 0..engine.list(&frame).ops.len(), &mut host)?;
        if engine.gpus.len() == 2 {
            // Only card 0 adds what the last layer gives to the residual stream: that is part of the last norm.
            let last = || same_on_both(engine, wave, Buf::Delta, tokens.len()).err().map(|error| format!("after the last layer: {error}"));
            if let Some(differs) = host.differs.take().or_else(last) {
                // Twice, to see whether it is always the same.
                for _ in 0..2 { println!("{}", first_difference(engine, &frame, wave, &mut new()?)?); }
                anyhow::bail!("the cards differ in {} rows from {start} on, {differs}", tokens.len());
            }
        }
        for (&(slot, start, _, keep), pages) in parts.iter().zip(&pages) {
            self.window.commit(slot, start + keep)?;
            if let (false, Some(bms)) = (prefill, &engine.lead().bms) { bms.seal_committed(&commit_seals(slot as i32, pages, PAGE, start, start + keep)?, &self.window)?; }
        }
        let Host { states, logits, routes, .. } = host;
        if let Some((_, wanted)) = &mut self.usage {
            let cfg = &engine.cfg;
            for (logical, ids) in routes {
                let layer = usize::from(!prefill) * cfg.layers + engine.lists.decode.layers[logical].physical;
                for id in ids { wanted[layer * cfg.experts + id as usize] += 1; }
            }
        }
        Ok((states, logits))
    }

    /// Counts the routes from now on, as the server does.
    fn count(&mut self, library: &'a NativeLibrary) -> Result<()> {
        let cfg = &self.engine.cfg;
        let geometry = Geometry { layers: cfg.layers, experts: cfg.experts, topk: cfg.topk, routed_layers: (0..cfg.layers).filter(|&layer| cfg.is_moe(layer)).collect() };
        let usage = ExpertUsage::new(library, geometry, &[UsageDevice { logical: 0, cuda: self.engine.lead().stream.device.id }], Reader::default())?;
        self.usage = Some((usage, vec![0; 2 * cfg.layers * cfg.experts]));
        Ok(())
    }

    /// The counters hold what the router chose.
    fn counted(&self) -> Result<()> {
        let (usage, wanted) = self.usage.as_ref().context("nothing counts")?;
        let UsageStorage::Device(buffer) = usage.allocation_receipts()[0].storage else { anyhow::bail!("the counters are on the host") };
        let mut found = vec![0; buffer.bytes];
        self.engine.lead().stream.copy_d2h(&mut found, buffer)?;
        let found = found.chunks_exact(8).map(|word| u64::from_ne_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
        let used = wanted.iter().filter(|&&count| count > 0).count();
        println!("{} routes to {used} pairs of phase, layer and expert", wanted.iter().sum::<u64>());
        // A stand-in for the card always chooses the same expert.
        ensure!(rehearsal() || used > 1000, "the routes are all alike");
        let wrong = found.iter().zip(wanted).filter(|(found, wanted)| found != wanted).count();
        ensure!(wrong == 0, "{wrong} of {} counters are wrong", wanted.len());
        Ok(())
    }

    /// A decode step, and what it gives for the `keep` accepted rows. With BMS records no step crosses the end of a page, so there
    /// it takes several.
    fn decode(&mut self, slot: usize, start: usize, tokens: &[u32], keep: usize, prompt: &Prompt) -> Result<Run> {
        let (hidden, vocab) = (self.engine.cfg.hidden * 2, self.engine.cfg.vocab_size * 4);
        let mut run = Run { states: BTreeMap::new(), logits: Vec::new() };
        let mut at = 0;
        while at < keep {
            let room = if self.engine.cfg.kv_cache.is_bms() { PAGE - (start + at) % PAGE } else { usize::MAX };
            let rows = room.min(tokens.len() - at);
            let kept = rows.min(keep - at);
            let (states, logits) = self.step(slot, start + at, &tokens[at..at + rows], kept, false, prompt)?;
            for (boundary, state) in states { run.states.entry(boundary).or_default().extend(&state[..kept * hidden]); }
            run.logits.extend_from_slice(&logits[..kept * vocab]);
            at += kept;
        }
        Ok(run)
    }

    /// The prompt in units and its last 64 rows as decode steps of three kinds, which must all give the same bits: one row a
    /// step, all at once, and drafts of which a part is rejected.
    fn whole(&mut self, prompt: &Prompt) -> Result<Run> {
        let tokens = &prompt.tokens;
        let total = tokens.len();
        let split = total - DECODE;
        let mut first: Option<Run> = None;
        for (slot, steps) in [(1usize, vec![(1usize, 1usize); DECODE]), (2, vec![(DECODE, DECODE)]),
            (3, vec![(17, 5), (64, 30), (2, 1), (1, 1), (33, 20), (7, 7)])] {
            let mut run = self.prefilled(slot, split, prompt)?;
            let mut at = split;
            for (rows, keep) in steps {
                // Rejected rows hold other tokens, as a wrong draft does.
                let draft = (0..rows).map(|n| if n < keep { tokens[at + n] } else { 16 + (tokens[(at + n) % total] + 1) % 4000 }).collect::<Vec<_>>();
                run.append(self.decode(slot, at, &draft, keep, prompt)?);
                at += keep;
            }
            assert_eq!(at, total, "the steps of slot {slot}");
            let Some(plain) = &first else { first = Some(run); continue };
            if !prompt.gives_bits() { continue; }
            for (boundary, state) in &run.states { ensure!(*state == plain.states[boundary], "slot {slot} differs from single rows before layer {boundary}"); }
            ensure!(run.logits == plain.logits, "slot {slot} has other logits");
        }
        let plain = first.context("no run")?;
        self.misses_what_is_not_stored(&plain, prompt)?;
        Ok(plain)
    }

    /// Decode steps run as graphs from now on.
    fn record_graphs(&mut self) -> Result<()> {
        let reserves = (0..self.engine.gpus.len()).map(|gpu| graph_reserve::current_envelope_bytes(gpu, 1 << 30)).collect::<Result<Vec<_>, _>>()?;
        // The stand-in reads how many rows count while it records; a card does not.
        self.engine.poison(poisoned())?;
        self.engine.record_graphs(&reserves, None)
    }

    /// The same with decode steps as graphs, which must give the bits of `plain`.
    fn whole_as_graphs(&mut self, plain: &Run, prompt: &Prompt) -> Result<()> {
        self.record_graphs()?;
        let run = self.whole(prompt)?;
        let graphs = self.engine.graphs.as_ref().context("no graphs")?;
        let ([old, new, without], held) = (graphs.ran.take(), graphs.held());
        println!("graphs by card: {held:?}, sections as graphs from before {old}, recorded {new}, without a graph {without}");
        // A stand-in's launches are no nodes, so it keeps no graph.
        ensure!(rehearsal() || (old > 0 && held.iter().all(|&held| held > 0)), "no graph has run a second time");
        if !prompt.gives_bits() { return Ok(()); }
        for (boundary, state) in &run.states { ensure!(*state == plain.states[boundary], "graphs give other states before layer {boundary}"); }
        ensure!(run.logits == plain.logits, "graphs give other logits");
        Ok(())
    }

    /// Everything queued has run, and the stand-in forgets it.
    fn finish(&self) -> Result<()> {
        self.engine.drain()?;
        self.exchanges.map_or(Ok(()), |(fixture, library)| fixture.forget_peer_operations(library))
    }

    /// The first `split` rows in units, in a slot and work buffers without anything of an earlier run.
    fn prefilled(&mut self, slot: usize, split: usize, prompt: &Prompt) -> Result<Run> {
        self.finish()?;
        self.engine.poison(poisoned())?;
        self.window.release(slot)?;
        let mut run = Run { states: BTreeMap::new(), logits: Vec::new() };
        for start in (0..split).step_by(prompt.unit) {
            let rows = start..split.min(start + prompt.unit);
            let (states, _) = self.step(slot, start, &prompt.tokens[rows.clone()], rows.len(), true, prompt)?;
            for (boundary, state) in states { run.states.entry(boundary).or_default().extend(state); }
        }
        Ok(run)
    }

    /// The comparison with `plain` fails if rows of the prompt are not in a cache: records, window rows or index keys. What
    /// nobody stores or copies there is what [`Engine::poison`] has left.
    fn misses_what_is_not_stored(&mut self, plain: &Run, prompt: &Prompt) -> Result<()> {
        let split = prompt.tokens.len() - DECODE;
        // An indexer that may select every row there is reads no key that matters.
        let keys = (prompt.tokens.len() > self.engine.cfg.index_topk).then_some("index keys");
        for what in ["records", "window rows"].into_iter().chain(keys) {
            self.prefilled(2, split, prompt)?;
            self.engine.drain()?;
            for gpu in &self.engine.gpus {
                let (cache, looped) = (&gpu.cache, gpu.cache.layout.looped.start);
                let rows = match what {
                    "records" => cache.bank(1)?,
                    "index keys" => cache.index_bank(1)?,
                    _ => {
                        let bank = cache.bank(looped)?;
                        let window = cache.layout.window_ids().start as usize * cache.layout.page_bytes;
                        view(bank, window, bank.bytes - window)?
                    }
                };
                poison(gpu.stream.device, rows, poisoned())?;
            }
            let logits = self.decode(2, split, &prompt.tokens[split..], DECODE, prompt)?.logits;
            let missed = logits != plain.logits;
            println!("without the {what} of one layer: {}", if missed { "noticed" } else { "NOT noticed" });
            ensure!(missed || rehearsal(), "nobody misses the {what}");
        }
        Ok(())
    }

    /// The rows from `at` on: some as decode steps, which reject a part, then the prompt in units, and its last 64 rows in one step.
    /// The steps of 17 and of 20 rows share the bucket of 32, and so its graphs. `units_first`: without the first decode steps.
    fn rest(&mut self, slot: usize, mut at: usize, prompt: &Prompt, units_first: bool) -> Result<Run> {
        let split = prompt.tokens.len() - DECODE;
        let mut run = Run { states: BTreeMap::new(), logits: Vec::new() };
        for (rows, keep) in [(1, 1), (17, 5), (64, 30), (20, 3), (1, 1)].into_iter().filter(|_| !units_first) {
            let draft = (0..rows).map(|n| if n < keep { prompt.tokens[at + n] } else { 16 + (prompt.tokens[at + n] + 1) % 4000 }).collect::<Vec<_>>();
            run.append(self.decode(slot, at, &draft, keep, prompt)?);
            at += keep;
        }
        while at < split {
            // As the backend cuts a call: with BMS records a unit that begins inside a page ends with it.
            let unit = if self.engine.cfg.kv_cache.is_bms() && at % PAGE > 0 { PAGE - at % PAGE } else { prompt.unit };
            let rows = at..split.min(at + unit);
            let start = std::mem::replace(&mut at, rows.end);
            let (states, _) = self.step(slot, start, &prompt.tokens[rows.clone()], rows.len(), true, prompt)?;
            for (boundary, state) in states { run.states.entry(boundary).or_default().extend(state); }
        }
        run.append(self.decode(slot, split, &prompt.tokens[split..], DECODE, prompt)?);
        Ok(run)
    }

    /// Everything that a request of `len` rows in `slot` has stored for later ones, by place: of each history page the records, index
    /// keys and scales of its rows, and of the looped layers the window rows. Each is read from the card that has it.
    fn stored(&self, prefix: &Prefix<'_>, slot: usize, len: usize) -> Result<Vec<(String, Vec<u8>)>> {
        let (gpus, mut out) = (&self.engine.gpus, Vec::new());
        let layout = &gpus[0].cache.layout;
        let mut read = |gpu: usize, what: String, buffer: Buffer| -> Result<()> {
            let mut bytes = vec![0; buffer.bytes];
            gpus[gpu].stream.copy_d2h(&mut bytes, buffer)?;
            out.push((format!("card {gpu}: {what}"), bytes));
            Ok(())
        };
        let bms = self.engine.cfg.kv_cache.is_bms();
        // Behind the 64 records of a page are its headers.
        let record = self.engine.cfg.kv_cache.bms_page(self.engine.cfg.qk_rope_head_dim, PAGE).map_or(0, |page| page.record);
        let open_page = |bytes: usize, rows: usize| vec![("records", 0, rows * record), ("headers", PAGE * record, bytes - PAGE * record)];
        for (n, page) in self.pages(slot).into_iter().take(len.div_ceil(PAGE)).enumerate() {
            let (rows, gpu) = (PAGE.min(len - n * PAGE), page as usize % gpus.len());
            let places = self.places(prefix, page);
            ensure!(places.len() == layout.banks + layout.index_banks && layout.index_banks > 0, "a page of {} places", places.len());
            for (bank, place) in places.into_iter().enumerate() {
                // Each key has 128 bytes, and behind the 64 keys of a page are their scales.
                let parts = if bank < layout.banks && bms { open_page(place.bytes, rows) }
                    else if bank < layout.banks { vec![("records", 0, rows * place.bytes / PAGE)] }
                    else { vec![("keys", 0, rows * 128), ("scales", PAGE * 128, rows * 4)] };
                for (what, at, bytes) in parts { read(gpu, format!("{what} of page {n}, bank {bank}"), view(place, at, bytes)?)?; }
            }
        }
        if let Some(open) = &gpus[0].cache.open {
            // The rows of the open page also lie elsewhere, bank by bank.
            for (bank, page) in layout.looped.clone().flat_map(|bank| (len.saturating_sub(127) / PAGE..len.div_ceil(PAGE)).map(move |page| (bank, page))) {
                let at = self.window.slot(slot, 0, page * PAGE)?.context("a window page on another card")? as usize / PAGE * layout.page_bytes;
                for (what, from, bytes) in open_page(layout.page_bytes, PAGE.min(len - page * PAGE)) {
                    read(0, format!("{what} of window page {page}, bank {bank}"), view(gpus[0].cache.bank(bank)?, at + from, bytes)?)?;
                }
            }
            let (rows, each) = (open.slot(slot)?, open.segment().bytes() / (layout.banks + layout.looped.len()));
            for bank in 0..layout.banks + layout.looped.len() {
                if len % PAGE > 0 { read(0, format!("open rows of bank {bank}"), view(rows, bank * each, len % PAGE * each / PAGE)?)?; }
            }
            return Ok(out);
        }
        let record = layout.page_bytes / PAGE;
        for (bank, position) in layout.looped.clone().flat_map(|bank| (len.saturating_sub(127)..len).map(move |position| (bank, position))) {
            let gpu = position / PAGE % gpus.len();
            let at = self.window.slot(slot, gpu, position)?.with_context(|| format!("window row {position} is not on card {gpu}"))? as usize * record;
            read(gpu, format!("window row {position}, bank {bank}"), view(gpus[gpu].cache.bank(bank)?, at, record)?)?;
        }
        Ok(out)
    }

    /// Each layer from the reference's state, for all rows in slot 0.
    fn all_alone(&mut self, prompt: &Prompt, check: &mut Check) -> Result<()> {
        let total = prompt.tokens.len();
        self.engine.poison(poisoned())?;
        (0..total).step_by(prompt.unit).try_for_each(|start| self.layers_alone(0, start..total.min(start + prompt.unit), prompt, check, false))
    }

    /// The pages with the keys of a sequence of `len` rows, and the place of each in its bank. `first`: only of the first layer, whose
    /// input is the same in every run. Otherwise of all layers, and the window's as well; all of them depend on the KV format unless
    /// every layer starts from the reference. The pages are those of one card.
    fn key_pages(&self, slot: usize, len: usize, first: bool) -> Result<BTreeMap<KeyPage, usize>> {
        let (layout, history) = (&self.engine.gpus[0].cache.layout, self.pages(slot));
        let mut found = BTreeMap::new();
        for bank in 0..if first { 1 } else { layout.banks } {
            for page in 0..len.div_ceil(PAGE) { found.insert(KeyPage { bank, second: false, page }, history[page] as usize); }
        }
        if first { return Ok(found); }
        for bank in layout.looped.clone() {
            for page in len.saturating_sub(127) / PAGE..len.div_ceil(PAGE) {
                let place = self.window.slot(slot, 0, page * PAGE)?.context("a window page on another card")? as usize / PAGE;
                found.insert(KeyPage { bank, second: true, page }, place);
            }
        }
        Ok(found)
    }

    /// Page `place` of a bank in which every page has the size of `kv`.
    fn key_page(&self, kv: Kv, bank: usize, place: usize) -> Result<Vec<u8>> {
        let (gpu, size) = (&self.engine.gpus[0], kv.page_bytes(self.engine.cfg.qk_rope_head_dim, PAGE));
        let mut bytes = vec![0; size];
        gpu.stream.copy_d2h(&mut bytes, view(gpu.cache.bank(bank)?, place * size, size)?)?;
        Ok(bytes)
    }

    /// The keys of a sequence of `len` rows, from an engine that keeps them in BF16: what every other format has to encode.
    fn keys(&self, slot: usize, len: usize, first: bool) -> Result<Keys> {
        ensure!(self.engine.cfg.kv_cache == Kv::Bf16, "keys from {} records", self.engine.cfg.kv_cache);
        self.key_pages(slot, len, first)?.into_iter()
            .map(|(at, place)| Ok((at, from_bf16(&self.key_page(Kv::Bf16, at.bank, place)?[..PAGE.min(len - at.page * PAGE) * KEY * 2])))).collect()
    }

    /// The bytes on the card are records of `asked`, the format that the test wants from the engine, with these keys. No other format
    /// would pass. What the engine itself says about its format is not used.
    fn stores(&self, asked: Kv, slot: usize, len: usize, first: bool, keys: &Keys) -> Result<()> {
        let places = self.key_pages(slot, len, first)?;
        ensure!(places.keys().eq(keys.keys()), "keys of other pages");
        let found = record_tests::only(asked, |kv| places.iter().map(|(at, &place)| Ok((format!("{at:?}"), self.key_page(kv, at.bank, place)?, keys[at].as_slice()))).collect());
        // The stand-in writes no records.
        if rehearsal() { ensure!(found.is_err(), "records without a card"); return Ok(()); }
        found?;
        println!("{} pages hold {asked} records, and pass as no other format", places.len());
        Ok(())
    }

    /// The places of a history page, on the card that has it.
    fn places(&self, prefix: &Prefix<'_>, page: u32) -> Vec<Buffer> {
        let records = self.engine.gpus[page as usize % self.engine.gpus.len()].cache.records();
        prefix.page_segments(page).into_iter().map(|part| Buffer { ptr: part.addr as *mut c_void, bytes: part.bytes, ..records }).collect()
    }

    /// The window pages of all sequences on card `gpu`.
    fn windows(&self, gpu: usize) -> Result<Vec<Buffer>> {
        let cache = &self.engine.gpus[gpu].cache;
        let (ids, page) = (cache.layout.window_ids(), cache.layout.page_bytes);
        cache.layout.looped.clone().map(|bank| view(cache.records(), cache.layout.bank(bank).start + ids.start * page, ids.len() * page)).collect()
    }

    /// A request that goes on from a snapshot at row `at` of another one gets the bits of a request that computed all rows.
    /// Before it does, the other one runs on with other text, so that its window is overwritten. The request that computed all
    /// rows does so without graphs, and all others with those that there are, so a graph that kept anything of a request shows.
    /// On two cards it also goes on while the copies of one card are held up: the unit after them reads that card's rows on both.
    fn resumed(&mut self, prompt: &Prompt, at: usize) -> Result<()> {
        const HOLD: Duration = Duration::from_secs(2);
        let failed = |error| anyhow::anyhow!("{error}");
        let gpus = self.engine.gpus.len();
        let shared = Rc::new(RefCell::new(self.engine.window_pool(4)?));
        let prefix = Prefix::new(&self.engine.cfg, self.engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(), shared.clone(), 1)?;
        let (source, cold, warm) = (1, 2, 3);
        self.prefilled(source, at, prompt)?;
        // The prefix cache works on the pool that it shares with the backend.
        std::mem::swap(&mut *shared.borrow_mut(), &mut self.window);
        prefix.capture(MarkSlot(0), &Placement { slot: source, pages: self.pages(source), len: at, ..Default::default() }, at).map_err(failed)?;
        std::mem::swap(&mut *shared.borrow_mut(), &mut self.window);
        // As the cache does it: the source goes on in the page in which the snapshot ends, so its rows get a page of their own.
        let mut kept = self.pages(source);
        if at % PAGE > 0 {
            let (n, to) = (at / PAGE, self.pages(0)[at / PAGE]);
            prefix.copy_rows(TailCopy { from: std::mem::replace(&mut kept[n], to), to, rows: at % PAGE, owner: None }).map_err(failed)?;
        }
        prefix.drain().map_err(failed)?;
        self.finish()?;
        let stored = self.stored(&prefix, source, at)?;
        let graphs = self.engine.graphs.take();
        let mut plain = Vec::new();
        for units_first in [false, true].into_iter().take(gpus) {
            self.window.release(cold)?;
            self.units(cold, at, prompt)?;
            plain.push(self.rest(cold, at, prompt, units_first)?);
            self.finish()?;
        }
        self.engine.graphs = graphs;
        self.rest(source, at, &prompt.with_other_text(), false)?;

        let (pages, long) = (prompt.tokens.len().div_ceil(PAGE), prompt.tokens.len() > self.engine.cfg.index_topk);
        let banks = self.engine.gpus[0].cache.layout.banks;
        let (bms, pages_open) = (self.engine.cfg.kv_cache.is_bms(), self.engine.gpus[0].cache.open.clone());
        let open = |slot| pages_open.iter().map(|open| open.slot(slot)).collect::<Result<Vec<_>>>();
        let mut go_on = |prompt: &Prompt, fault: Option<Fault>, held: Option<usize>| -> Result<Run> {
            self.finish()?;
            prefix.drain().map_err(failed)?;
            self.window.release(warm)?;
            let fill = |gpu: usize, parts: Vec<Buffer>| parts.into_iter().try_for_each(|part| poison(self.engine.gpus[gpu].stream.device, part, poisoned()));
            // Slot `warm` has held these very rows before. Nothing of them may be left, and no window page is needed any more.
            for page in self.pages(warm).into_iter().take(pages) { fill(page as usize % gpus, self.places(&prefix, page))?; }
            for gpu in 0..gpus { fill(gpu, self.windows(gpu)?)?; }
            fill(0, open(warm)?)?;
            let hold = held.map(|gpu| Hold::new(self.engine.lead().stream.device.library, prefix.copy_streams()?[gpu], Some(HOLD))).transpose()?.flatten();
            let started = Instant::now();
            let mut placement = Placement { slot: warm, pages: self.pages(warm), ..Default::default() };
            std::mem::swap(&mut *shared.borrow_mut(), &mut self.window);
            // The cache would share the full pages. Copying them all is the same for the reader.
            for (n, (from, to)) in kept.iter().copied().zip(self.pages(warm)).take(at.div_ceil(PAGE)).enumerate() {
                if fault == Some(Fault::Page(n)) { continue; }
                prefix.copy_rows(TailCopy { from, to, rows: PAGE.min(at - n * PAGE), owner: None }).map_err(failed)?;
            }
            prefix.restore(Some(MarkSlot(0)), &mut placement, at).map_err(failed)?;
            std::mem::swap(&mut *shared.borrow_mut(), &mut self.window);
            ensure!((placement.len, self.window.len(warm)?) == (at, at), "restored to row {} and a window at {}", placement.len, self.window.len(warm)?);
            if held.is_some() {
                let run = self.rest(warm, placement.len, prompt, true)?;
                let took = started.elapsed();
                ensure!(hold.is_none() || took >= HOLD, "nothing has waited for the copies ({took:?})");
                return Ok(run);
            }
            prefix.drain().map_err(failed)?;
            if fault.is_none() {
                let copied = self.stored(&prefix, warm, at)?;
                ensure!(copied.len() == stored.len(), "{} places instead of {}", copied.len(), stored.len());
                if let Some(((what, _), _)) = copied.iter().zip(&stored).find(|(copied, stored)| copied != stored) { anyhow::bail!("other bytes after the restore: {what}"); }
            }
            match fault {
                Some(Fault::Keys(gpu)) => for page in self.pages(warm).into_iter().take(at.div_ceil(PAGE)).filter(|&page| page as usize % gpus == gpu) {
                    fill(gpu, self.places(&prefix, page).split_off(banks))?;
                },
                Some(Fault::Window(gpu)) => fill(gpu, self.windows(gpu)?)?,
                Some(Fault::OpenPage) => fill(0, open(warm)?)?,
                _ => {}
            }
            self.rest(warm, placement.len, prompt, false)
        };
        // Twice: a graph may be recorded in the first run and is there from the start in the second.
        for _ in 0..2 {
            let run = go_on(prompt, None, None)?;
            if prompt.gives_bits() { run.same(&plain[0])?; }
        }
        for gpu in (0..gpus).filter(|_| gpus > 1) {
            let run = go_on(prompt, None, Some(gpu))?;
            if prompt.gives_bits() { run.same(&plain[1]).with_context(|| format!("while the copies on card {gpu} wait"))?; }
            println!("  with the copies on card {gpu} held up: {}", if rehearsal() { "ran" } else { "the same bits" });
        }
        // Each of these must show, or the comparison above proves nothing.
        let flat = Prompt { rope: RopePositions::default(), media: MediaChunk { indices: prompt.media.indices.clone(), features: prompt.media.features.clone(),
            ..Default::default() }, unit: prompt.unit, ..Prompt::text(prompt.tokens.clone()) };
        let mut wrong = Vec::new();
        if !prompt.media.indices.is_empty() { wrong.push(("the positions of text".to_owned(), &flat, None)); }
        for gpu in 0..gpus {
            // Pages alternate between the cards. An indexer that may select every row there is reads no key that matters.
            wrong.push((format!("no copy of the first page on card {gpu}"), prompt, Some(Fault::Page(gpu))));
            wrong.push((format!("no window on card {gpu}"), prompt, Some(Fault::Window(gpu))));
            if long { wrong.push((format!("no index keys on card {gpu}"), prompt, Some(Fault::Keys(gpu)))); }
        }
        if bms && at % PAGE > 0 { wrong.push(("no open page".into(), prompt, Some(Fault::OpenPage))); }
        for (what, prompt, fault) in wrong {
            let run = go_on(prompt, fault, None).with_context(|| format!("with {what}"))?;
            ensure!(rehearsal() || run.same(&plain[0]).is_err(), "with {what} everything is the same");
            println!("  with {what}: {}", if rehearsal() { "ran" } else { "noticed" });
        }
        Ok(())
    }

    /// The first `end` rows of a request, in units.
    fn units(&mut self, slot: usize, end: usize, prompt: &Prompt) -> Result<()> {
        (0..end).step_by(prompt.unit).try_for_each(|start| {
            let rows = start..end.min(start + prompt.unit);
            self.step(slot, start, &prompt.tokens[rows.clone()], rows.len(), true, prompt).map(|_| ())
        })
    }

    /// A request goes on from a snapshot at row `at` that a server's prefix cache has in main memory, with the bits of a request that
    /// computed all rows. All memory of the cards that isn't still a snapshot's is overwritten in between. `waits`: also with copies
    /// that are held up on every card. `faults`: also with parts that are missing in main memory.
    fn comes_back(&mut self, prompt: &Prompt, at: usize, waits: bool, faults: bool) -> Result<()> {
        let gpus = self.engine.gpus.len();
        // An indexer that may select every row there is reads no key that matters, and a full page has no open rows.
        ensure!(!faults || at > self.engine.cfg.index_topk && at % PAGE > 0, "a snapshot at row {at} doesn't need all of its parts");
        self.finish()?;
        self.engine.poison(poisoned())?;
        self.window.release(2)?;
        self.units(2, at, prompt)?;
        let plain = self.rest(2, at, prompt, false)?;
        let mut trips = Vec::new();
        for from in [From::All, From::Window] {
            trips.push((from, Trip::Served));
            if waits { trips.extend([(from, Trip::Slow), (from, Trip::TooSlow)]); }
            if !faults { continue; }
            trips.extend((0..gpus).map(|gpu| (from, Trip::Loses(Lost::Window(gpu)))));
            if self.engine.cfg.kv_cache.is_bms() { trips.push((from, Trip::Loses(Lost::OpenPage))); }
            if from == From::All { trips.extend((0..gpus).flat_map(|gpu| [Lost::Page(gpu), Lost::Keys(gpu)]).map(|lost| (from, Trip::Loses(lost)))); }
        }
        if waits { trips.push((From::All, Trip::NobodyWaits)); }
        for (from, trip) in trips {
            let what = format!("{from:?} from main memory, {trip:?}");
            let run = self.trip(prompt, at, from, trip).with_context(|| what.clone())?;
            let same = run.same(&plain);
            let wrong = matches!(trip, Trip::Loses(_) | Trip::NobodyWaits);
            if wrong && !rehearsal() { ensure!(same.is_err(), "{what}: everything is the same"); } else { same.with_context(|| what.clone())?; }
            println!("  {what}: {}", if rehearsal() { "ran" } else if wrong { "noticed" } else { "the same bits" });
        }
        Ok(())
    }

    /// The rows after a snapshot that has made the `trip`. The prefix cache is the one that the server makes.
    fn trip(&mut self, prompt: &Prompt, at: usize, from: From, trip: Trip) -> Result<Run> {
        self.finish()?;
        let window = Rc::new(RefCell::new(self.engine.window_pool(4)?));
        let caches = self.engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect();
        // With main memory the server has two places for snapshots on the cards.
        let prefix = Prefix::new(&self.engine.cfg, caches, window.clone(), 2)?;
        let mut cache = prefix.cache(&served_prefix()?, 4096, 4)?;
        let lead = self.engine.lead().cache.clone();
        let open = lead.open.as_ref().map_or(0, |open| open.segment().bytes());
        let run = match trip {
            Trip::Loses(lost) => {
                let family = Forgetful { prefix: &prefix, lost, gpus: self.engine.gpus.len(), pages: at.div_ceil(PAGE), banks: lead.layout.banks, open, asked: Cell::new(0) };
                self.trip_as(&family, &prefix, &mut cache, &window, prompt, at, from, trip)
            }
            _ => self.trip_as(&prefix, &prefix, &mut cache, &window, prompt, at, from, trip),
        };
        self.placed.clear();
        self.finish()?;
        run
    }

    #[allow(clippy::too_many_arguments)]
    fn trip_as<'p, F: PrefixFamily<Placement = Placement>>(&mut self, family: &F, prefix: &Prefix<'p>, cache: &mut HostCache<'p>, window: &RefCell<WindowPool>,
        prompt: &Prompt, at: usize, from: From, trip: Trip) -> Result<Run> {
        // The cache waits up to a second for a copy to main memory, and half a second for one from there.
        const SLOW: Duration = Duration::from_millis(250);
        const TOO_SLOW: Duration = Duration::from_secs(2);
        let (source, warm, total) = (1, 3, prompt.tokens.len());
        let library = self.engine.lead().stream.device.library;
        let streams = cache.host_engine().context("no host cache")?.terminal_fixture_streams();
        ensure!(streams.len() == 2 * self.engine.gpus.len(), "{} streams for the copies", streams.len());
        let hold = |stream: Stream, time| streams.chunks_exact(2).map(|card| Hold::new(library, card[stream as usize].1, time)).collect::<Result<Vec<_>>>();
        let place = |slot| move |pages| {
            window.borrow_mut().release(slot).expect("a slot of the pool");
            Placement { slot, pages, ..Placement::default() }
        };
        // The prefix cache works on the pool that it shares with the backend.
        macro_rules! shared { ($call:expr) => {{
            std::mem::swap(&mut *window.borrow_mut(), &mut self.window);
            let done = $call;
            std::mem::swap(&mut *window.borrow_mut(), &mut self.window);
            done?
        }} }

        let first = shared!(cache.admit(family, &prompt.tokens[..at], total, true, place(source)));
        ensure!(first.resume == 0 && first.source.is_none(), "an empty cache has a snapshot");
        let mut first = first.placement;
        self.placed.insert(source, first.pages.clone());
        self.units(source, at, prompt)?;
        first.len = at;
        let stored = self.stored(prefix, source, at)?;
        // While its snapshot is on the way to main memory, the request goes on with other text.
        let (started, held) = (Instant::now(), if trip == Trip::Served { hold(Stream::Store, Some(SLOW))? } else { Vec::new() });
        let kept = shared!(cache.capture(family, SnapshotKind::Prompt, &prompt.tokens[..at], &first, After::from_logits(&[1.0], true)));
        ensure!(kept, "no snapshot was kept");
        if trip == Trip::Served { self.rest(source, at, &prompt.with_other_text(), false)?; }
        self.finish()?;
        cache.release(family, &first.pages)?;
        leave(from, family, prefix, cache, &self.engine, poisoned())?;
        ensure!(held.iter().all(Option::is_none) || started.elapsed() >= SLOW, "nothing has waited for the copies to main memory");
        drop(held);

        let time = match trip { Trip::Slow => Some(SLOW), Trip::TooSlow => Some(TOO_SLOW), _ => None };
        let (started, held) = (Instant::now(), if time.is_some() { hold(Stream::Restore, time)? } else { Vec::new() });
        let second = shared!(cache.admit(family, &prompt.tokens, total, true, place(warm)));
        let took = started.elapsed();
        ensure!(held.iter().all(Option::is_none) || time.is_none_or(|time| took >= time), "nothing has waited for the copies from main memory ({took:?})");
        drop(held);
        let pages = second.placement.pages.clone();
        self.placed.insert(warm, pages.clone());
        ensure!((second.resume, self.window.len(warm)?) == (second.placement.len, second.resume), "goes on at {}, and its window at {}", second.resume, self.window.len(warm)?);
        if trip == Trip::TooSlow && !rehearsal() {
            // It is given up, but only once the late copies are over: they would overwrite the rows that are now computed again.
            let stats = cache.stats();
            ensure!(second.source.is_none() && second.resume == 0 && stats.restore_failures == 1, "from {:?}, {stats:?}", second.source);
            self.units(warm, at, prompt)?;
        } else {
            came_from(from, cache)?;
            let found = second.source.context("no snapshot found")?;
            ensure!(found.host && !found.partial && (found.frontier, second.resume) == (at, at), "{found:?}, then row {}", second.resume);
        }
        if matches!(trip, Trip::Served | Trip::Slow) {
            let copied = self.stored(prefix, warm, at)?;
            ensure!(copied.len() == stored.len(), "{} places instead of {}", copied.len(), stored.len());
            if let Some(((what, _), _)) = copied.iter().zip(&stored).find(|(copied, stored)| copied != stored) { anyhow::bail!("other bytes after the way through main memory: {what}"); }
        }
        if trip != Trip::NobodyWaits {
            let run = self.rest(warm, at, prompt, false)?;
            cache.release(family, &pages)?;
            return Ok(run);
        }
        let gpus = self.engine.gpus.len();
        // The same copies of the history on the same streams, but the request goes on without waiting for them.
        let parts = pages.iter().take(at.div_ceil(PAGE)).flat_map(|&page| prefix.page_segments(page).into_iter().map(move |part| (page as usize % gpus, part))).collect::<Vec<_>>();
        let copy = cache.host_engine_mut().context("no host cache")?;
        let chunk = copy.allocate_chunk(parts.iter().map(|(_, part)| part.bytes).sum())?;
        let mut offset = 0;
        let ranges = parts.iter().map(|&(_, part)| {
            let range = HostRange { chunk: chunk.id, offset, bytes: part.bytes };
            offset += part.bytes;
            (part, range)
        }).collect::<Vec<_>>();
        copy.d2h_many(Stream::Store, &ranges)?;
        copy.release_barrier(Stream::Store)?;
        for &(gpu, part) in &parts { poison(self.engine.gpus[gpu].stream.device, on_card(&self.engine, gpu, part), poisoned())?; }
        let held = hold(Stream::Restore, None)?;
        copy.h2d_many(Stream::Restore, &ranges.into_iter().map(|(part, range)| (range, part)).collect::<Vec<_>>())?;
        let run = self.rest(warm, at, prompt, false);
        drop(held);
        copy.release_barrier(Stream::Restore)?;
        copy.release_chunk(chunk)?;
        cache.release(family, &pages)?;
        run
    }

    /// A long request that passes the most rows of the narrowest page table, 64 pages, and a short one. By step, the results of the
    /// accepted rows, and whether the table is a wider one. `together`: the two share a step.
    fn past_the_narrowest_table(&mut self, long: &Prompt, short: &Prompt, together: bool) -> Result<Vec<(Run, bool)>> {
        const END: usize = 64 * PAGE;
        self.finish()?;
        self.engine.poison(poisoned())?;
        let mut out = Vec::new();
        for (slot, prompt, end) in [(1, long, END - 96), (2, short, 300)] {
            self.window.release(slot)?;
            for start in (0..end).step_by(UNIT) {
                let rows = start..end.min(start + UNIT);
                self.step(slot, start, &prompt.tokens[rows.clone()], rows.len(), true, prompt)?;
            }
        }
        let mut at = [0, END - 96, 300];
        // By step: the slot, the rows and how many of them are accepted. No slot: both, first the long one.
        let steps = [(2, 40, 40), (1, 64, 30), (1, 64, 60),
            // From four rows before the end of the narrow table to behind it. The draft is rejected before that end, and the step after it
            // is again one of the narrow table. Then the request leaves it for good.
            (1, 33, 3), (1, 1, 1), (1, 64, 64), (1, 64, 64),
            // The longest sequence of a step has the say.
            (0, 20, 20), (2, 64, 64)];
        for (slot, rows, keep) in steps {
            let text = |prompt: &Prompt, at: usize, rows: usize, keep: usize| (at..at + rows).map(|n| if n < at + keep { prompt.tokens[n] } else { 16 + (prompt.tokens[n] + 1) % 4000 }).collect::<Vec<_>>();
            let mut run = Run { states: BTreeMap::new(), logits: Vec::new() };
            let (hidden, vocab) = (self.engine.cfg.hidden * 2, self.engine.cfg.vocab_size * 4);
            let mut add = |(states, logits): (BTreeMap<usize, Vec<u8>>, Vec<u8>), keep: usize| {
                run.append(Run { states: states.into_iter().map(|(boundary, state)| (boundary, state[..keep * hidden].to_vec())).collect(), logits: logits[..keep * vocab].to_vec() });
            };
            let end = if slot == 2 { at[2] } else { at[1] } + rows;
            if slot > 0 {
                let prompt = if slot == 1 { long } else { short };
                add(self.step(slot, at[slot], &text(prompt, at[slot], rows, keep), keep, false, prompt)?, keep);
                at[slot] += keep;
            } else {
                let rows = [rows, DECODE - rows];
                let texts = [text(long, at[1], rows[0], rows[0]), text(short, at[2], rows[1], rows[1])];
                if together {
                    add(self.steps(&[(1, at[1], &texts[0], rows[0]), (2, at[2], &texts[1], rows[1])], false, long)?, DECODE);
                } else {
                    for n in 0..2 { add(self.step(n + 1, at[n + 1], &texts[n], rows[n], false, long)?, rows[n]); }
                }
                for n in 0..2 { at[n + 1] += rows[n]; }
            }
            out.push((run, end > END));
        }
        ensure!(out.iter().map(|&(_, wide)| wide).eq([false, false, false, true, false, true, true, true, false]), "other steps than planned");
        self.finish()?;
        Ok(out)
    }

    /// Decode steps as graphs give the bits of plain ones when a request passes 4,096 rows, back and forth, and with a short request
    /// beside it. A graph that is taken for another width of the page table is noticed in the first step that has one.
    fn graphs_follow_the_page_table(&mut self, long: &Prompt) -> Result<()> {
        let short = Prompt { unit: long.unit, ..Prompt::text(long.tokens.iter().rev().copied().collect()) };
        let differs = |found: &[(Run, bool)], wanted: &[(Run, bool)]| found.iter().zip(wanted).position(|((found, _), (wanted, _))| found.states != wanted.states || found.logits != wanted.logits);
        let graphs = self.engine.graphs.take();
        let plain = self.past_the_narrowest_table(long, &short, false)?;
        let together = self.past_the_narrowest_table(long, &short, true)?;
        ensure!(differs(&together, &plain).is_none(), "a long and a short request give other bits in the same step");
        self.engine.graphs = graphs;
        if self.engine.graphs.is_none() { self.record_graphs()?; }
        // Twice: first the graphs of the wide table are recorded, then they are there from the start.
        for again in [false, true] {
            self.engine.graphs.as_ref().context("no graphs")?.ran.take();
            let run = self.past_the_narrowest_table(long, &short, true)?;
            let [old, new, without] = self.engine.graphs.as_ref().context("no graphs")?.ran.take();
            let step = differs(&run, &plain);
            ensure!(step.is_none(), "graphs give other bits in step {step:?} around the end of the narrowest table");
            ensure!(rehearsal() || (old > 0 && without == 0 && (new > 0) != again), "graphs from before {old}, recorded {new}, none {without}");
            println!("around row 4096: the same bits, graphs from before {old}, recorded {new}, without a graph {without}");
        }
        let narrow = |model: &Self, columns| model.engine.graphs.as_ref().context("no graphs").map(|graphs| graphs.narrow.set(columns));
        narrow(self, Some(64 / self.engine.gpus.len()))?;
        let wrong = self.past_the_narrowest_table(long, &short, true);
        narrow(self, None)?;
        let (step, first) = (differs(&wrong?, &plain), plain.iter().position(|&(_, wide)| wide));
        ensure!(rehearsal() || step == first, "with graphs of a narrower page table the first other bits are in step {step:?} instead of {first:?}");
        println!("with graphs of a narrower page table: {}", if rehearsal() { "ran" } else { "noticed" });
        Ok(())
    }

    /// Goes on from every snapshot of `prompt`, with graphs from before it.
    fn goes_on(&mut self, prompt: &Prompt) -> Result<()> {
        for &at in &prompt.snapshots {
            let ran = |model: &Self| model.engine.graphs.as_ref().map(|graphs| graphs.ran.take());
            ran(self);
            self.resumed(prompt, at).with_context(|| format!("from a snapshot at row {at}"))?;
            println!("from a snapshot at row {at}: {}", if prompt.gives_bits() { "the same bits" } else { "ran, nothing compared" });
            let Some([old, new, without]) = ran(self) else { ensure!(self.engine.cfg.kv_cache.is_bms(), "no graphs"); continue };
            println!("  sections as graphs from before {old}, recorded {new}, without a graph {without}");
            ensure!(rehearsal() || old > 0, "no graph from before the snapshot has run after it");
        }
        Ok(())
    }

    /// One card only: the same rows, with every logical layer started from the reference's state. Errors by boundary.
    /// `shifted` plants a mistake: the window of a row is that of the row before.
    fn layers_alone(&mut self, slot: usize, rows: Range<usize>, prompt: &Prompt, check: &mut Check, shifted: bool) -> Result<()> {
        let (pages, start, tokens) = (self.pages(slot), rows.start, &prompt.tokens[rows.clone()]);
        self.window.reserve(slot, start, tokens.len())?;
        let spans = [Span { slot, pages: &pages, start, rows: tokens.len(), rope: &prompt.rope }];
        let engine = &self.engine;
        let frame = engine.begin_prefill(0, &self.window, &spans, &[rows.end])?;
        if shifted {
            // Only the window reads them. A unit starts with a page, so the row before its first window is on a page that it has.
            ensure!(rows.start.is_multiple_of(PAGE), "a unit from row {} on", rows.start);
            let positions = rows.clone().flat_map(|row| (row.saturating_sub(1) as i64).to_le_bytes()).collect::<Vec<_>>();
            engine.lead().write(frame_wave(), Buf::Positions, &positions)?;
        }
        let list = engine.list(&frame);
        let mut host = Host { engine, wave: frame_wave(), tokens: tokens.to_vec(), media: prompt.features(rows.clone()), states: BTreeMap::new(), routes: BTreeMap::new(),
            logits: Vec::new(), differs: None, usage: None };
        engine.run(&frame, list.entry.clone(), &mut host)?;
        let hidden = engine.cfg.hidden;
        // A blend comes at the start of the layer after it, so such a layer takes the state before the blend.
        let blends = [6, 10];
        let before = |boundary: usize| format!("{}.{boundary:02}", if blends.contains(&boundary) { "raw" } else { "hidden" });
        for layer in 0..self.layers {
            engine.lead().write(frame_wave(), Buf::Hidden, &to_bf16(&check.reference.states(&before(layer), rows.clone())?))?;
            engine.lead().write(frame_wave(), Buf::Delta, &vec![0; rows.len() * hidden * 2])?;
            let end = list.layers.get(layer + 1).map_or(list.exit.start, |next| next.front.start);
            engine.run(&frame, list.layers[layer].front.start..end, &mut host)?;
            // The blend at the layer's start is there as its tap.
            if blends.contains(&layer) { check.add(&format!("hidden.{layer:02}"), rows.clone(), &from_bf16(&host.states[&layer]), hidden)?; }
            let read = |buf| host.read(0, engine.buffer(0, frame_wave(), buf)?, rows.len() * hidden * 2);
            let found = from_bf16(&read(Buf::Hidden)?).into_iter().zip(from_bf16(&read(Buf::Delta)?)).map(|(a, b)| a + b).collect::<Vec<_>>();
            check.add(&before(layer + 1), rows.clone(), &found, hidden)?;
        }
        self.window.commit(slot, rows.end)
    }
}

/// A page of records: of a physical layer, from the first or the `second` pass, and which one of the sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct KeyPage { bank: usize, second: bool, page: usize }

/// The keys in each page as BF16 records keep them, [`KEY`] values a row.
type Keys = BTreeMap<KeyPage, Vec<f32>>;

/// What a request finds that goes on from a snapshot nobody has copied completely.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// This page of the request.
    Page(usize),
    /// On this card.
    Window(usize),
    Keys(usize),
    /// The rows of the page in which the snapshot ends, with BMS records.
    OpenPage,
}

/// How a snapshot gets to main memory and back.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Trip {
    /// As in a server. The request that the snapshot is of runs on while the copy to main memory is still under way.
    Served,
    /// The copies from main memory take a while, but less than the cache waits.
    Slow,
    /// More than that.
    TooSlow,
    /// A mistake: the request goes on while the copies are under way.
    NobodyWaits,
    /// A mistake: a part is not copied.
    Loses(Lost),
}

/// The settings of a server that sets none, with the least main memory for snapshots.
fn served_prefix() -> Result<PrefixArgs> {
    #[derive(clap::Parser)]
    struct Line { #[command(flatten)] prefix: PrefixArgs }
    let mut args = <Line as clap::Parser>::try_parse_from(["glm54"])?.prefix;
    args.resolve_entries(4);
    args.host_cache_bytes = HostBudget::Bytes(512 << 20);
    Ok(args)
}

/// The arena of the first prefill slot.
fn frame_wave() -> usize { 1 }

#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_KERNELS_LIB, CUTEAFD_GLM54_PROGRAMS (PROGRAMS.json), CUTEAFD_GLM54_SMALL (glm54-mini), CUTEAFD_GLM54_OUT (a folder with 3 GB free) and one CUDA GPU"]
fn a_small_model_matches_the_reference() -> Result<()> {
    // BF16 records round least, so small mistakes stand out; FP8 is what ships.
    matches_reference("", &[Kv::Bf16, Kv::Fp8], |reference| Ok(Prompt { snapshots: vec![1000, 2100], ..Prompt::text(reference.tokens()?) }))
}

/// The same with BMS records, whose steps end with a page.
#[test]
#[ignore = "requires what the first test does"]
fn a_small_model_with_bms_records_matches_the_reference() -> Result<()> {
    matches_reference("", &[Kv::I4m, Kv::I4mRopeI8], |reference| Ok(Prompt { snapshots: vec![1000, 2100], ..Prompt::text(reference.tokens()?) }))
}

/// The small model on one card against the reference in the subfolder `part`, for the request that `prompt` reads from it.
pub(super) fn matches_reference(part: &str, formats: &[Kv], prompt: impl Fn(&Reference) -> Result<Prompt>) -> Result<()> {
    let folder = PathBuf::from(var("CUTEAFD_GLM54_SMALL")?);
    let cfg = testing::small();
    // Not into /tmp: it is as large as the checkpoint.
    let package = tempfile::tempdir_in(".")?;
    testing::write_as(&cfg, package.path(), |name| !name.contains(".experts.") && !name.ends_with("_bias"), |_| {});
    testing::fill(&cfg, package.path(), &folder.join("checkpoint"))?;
    let checkpoint = CheckpointView::select(package.path(), CoreView::Original)?;
    let shape = StepShape { gpus: 1, gpu: 0, decode_rows: DECODE, prefill_rows: UNIT, waves: 1, context: 4096, sequences: 4 };
    let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
    let catalog = |kv_cache| testing::open(GlmLoopConfig { kv_cache, ..cfg.clone() }, &checkpoint);
    let core = DenseCore::resolve(&catalog(Kv::Fp8)?, &checkpoint, &testing::dense_programs(), &shape, precision)?;
    let manifest_path = PathBuf::from(var("CUTEAFD_GLM54_PROGRAMS")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let compared = folder.join(part);
    let mut check = Check::open(&compared, None)?;
    check.complete()?;
    if formats.iter().any(|kv| kv.is_bms()) { bms_records(&compared, true)?; }
    let prompt = prompt(&check.reference)?;
    println!("package, plan and {} planted mistakes are ready", check.mistakes.len());
    let (_fixture, library) = cards(1, &manifest)?;
    let programs = library.programs()?.with_manifest(&manifest_path)?;
    // First everything the engine binds, for all formats and for two cards as well; the rest is reported at the end.
    let mut needed = core.programs.clone();
    for kv in [Kv::Fp8, Kv::Bf16, Kv::I8, Kv::I8RopeI8, Kv::I4, Kv::I4RopeI8] {
        for (gpus, decode_rows) in [(1, 64), (1, 128), (2, 64), (2, 128)] {
            let cfg = GlmLoopConfig { kv_cache: kv, ..GlmLoopConfig::from_hf(&testing::config())? };
            needed.extend(StepPrograms::resolve(&cfg, &manifest, &vec![library.sm_count()? as u32; gpus], decode_rows)?.names);
        }
    }
    let rest = programs.names().filter(|name| !needed.contains(*name)).map(str::to_owned).collect();
    let failed = unloadable(&programs, needed.into_iter().collect());
    ensure!(failed.is_empty(), "{} programs do not load on this card: {failed:#?}", failed.len());
    let devices = [Device { library: &library, id: 0 }];
    let mut faults = unloadable(&programs, rest);
    let keys = {
        let catalog = catalog(Kv::Bf16)?;
        let mut model = Model::new(engine(&devices, &programs, &manifest, &catalog, &checkpoint, &core, &shape, precision)?)?;
        model.all_alone(&prompt, &mut check)?;
        model.keys(0, prompt.tokens.len(), false)?
    };
    for &kv in formats {
        println!("== {kv} KV");
        let catalog = catalog(kv)?;
        let engine = engine(&devices, &programs, &manifest, &catalog, &checkpoint, &core, &shape, precision)?;
        faults.extend(compare(engine, kv, &keys, &compared, &prompt, saved(part, kv)?)?.into_iter().map(|fault| format!("{kv} KV: {fault}")));
    }
    conclude(faults)
}

fn var(key: &str) -> Result<String> { std::env::var(key).with_context(|| format!("{key} is not set")) }

/// Everything runs, but on a stand-in for the cards whose kernels compute nothing.
fn rehearsal() -> bool {
    match std::env::var_os("CUTEAFD_GLM54_REHEARSE") {
        None => false,
        Some(value) if value == "1" => true,
        Some(value) => panic!("CUTEAFD_GLM54_REHEARSE={value:?}: only 1 rehearses, and without it the test needs a card"),
    }
}

/// What memory holds that nobody has written: large numbers in every format. The stand-in's kernels write nothing, and a zero
/// is an expert that exists.
fn poisoned() -> u8 { if rehearsal() { 0 } else { 0x5a } }

/// The library with its cards, or the stand-in for a rehearsal.
fn cards(gpus: usize, manifest: &Value) -> Result<(Option<Fixture>, NativeLibrary)> {
    if !rehearsal() {
        // SAFETY: a library of our own build. Without the geometry its helpers would take other rows than ours.
        let library = unsafe { NativeLibrary::load_for_experts(var("CUTEAFD_NATIVE_LIB")?, routed::GEOMETRY)? };
        library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
        return Ok((None, library));
    }
    let fixture = Fixture::build_with_live_rows_in(&std::env::current_dir()?.join("native-fixtures"))?;
    let library = fixture.load()?;
    fixture.enable_f32_add_event(&library)?;
    for id in 0..gpus { fixture.configure_memory(&library, id as i32, 95 << 30)?; }
    fixture.configure_device_identity(&library, 188, 12, 0, "")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    Ok((Some(fixture), library))
}

/// Fails for `faults`, which in a rehearsal are only numbers that nobody calculated.
fn conclude(faults: Vec<String>) -> Result<()> {
    if rehearsal() { println!("rehearsed to the end; {} numbers would be wrong", faults.len()); return Ok(()); }
    ensure!(faults.is_empty(), "{faults:#?}");
    Ok(())
}

/// A package under `CUTEAFD_GLM54_WORK`, made once: a card does not have to wait for it.
fn prepared(name: &str, make: impl FnOnce(&Path) -> Result<()>) -> Result<PathBuf> {
    let dir = Path::new(&var("CUTEAFD_GLM54_WORK")?).join(name);
    if dir.join("done").exists() { return Ok(dir); }
    std::fs::create_dir(&dir).with_context(|| format!("{} is there without being complete, or cannot be made", dir.display()))?;
    make(&dir)?;
    std::fs::write(dir.join("done"), [])?;
    Ok(dir)
}

/// The 6-bit core against the same matrices in BF16, whose path is checked against the reference.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn an_encoded_core_matches_its_values() -> Result<()> { encoded_core(1) }

/// Two cards share only encoded matrices. One card says what is right.
#[test]
#[ignore = "requires what the test on one card does, and two CUDA GPUs"]
fn two_cards_match_one() -> Result<()> { encoded_core(2) }

/// The small model with a core in 6 bits, and the same matrices in BF16.
fn packages(cfg: &GlmLoopConfig, folder: &Path) -> Result<[PathBuf; 2]> {
    let keep = |name: &str| name == catalog::HEAD || name == catalog::EMBEDDING;
    let encoded = prepared("encoded", |dir| {
        testing::write_core(cfg, dir, keep);
        testing::fill(cfg, dir, &folder.join("checkpoint"))
    })?;
    let decoded = prepared("decoded", |dir| {
        testing::write_as(cfg, dir, |name| !name.contains(".experts.") && !name.ends_with("_bias"), |_| {});
        testing::fill(cfg, dir, &folder.join("checkpoint"))?;
        let sizes = testing::decode_core(cfg, dir, keep)?;
        println!("the matrices are {sizes:?} times the root of their inputs");
        // Those of the checkpoint are 1.5.
        ensure!(sizes[0] > 1.0 && sizes[1] < 2.25, "the matrices have other sizes than those of the checkpoint: {sizes:?}");
        Ok(())
    })?;
    Ok([encoded, decoded])
}

fn encoded_core(gpus: usize) -> Result<()> {
    let folder = PathBuf::from(var("CUTEAFD_GLM54_SMALL")?);
    let cfg = testing::small();
    let [encoded, decoded] = packages(&cfg, &folder)?;
    let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
    let manifest_path = PathBuf::from(var("CUTEAFD_GLM54_PROGRAMS")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let shape = |gpus| StepShape { gpus, gpu: 0, decode_rows: DECODE, prefill_rows: UNIT, waves: 1, context: 4096, sequences: 4 };
    // What is right, then what is checked: the package and the number of cards.
    let sides = [if gpus == 1 { (decoded, 1) } else { (encoded.clone(), 1) }, (encoded, gpus)];
    let mut plans = Vec::new();
    for (package, gpus) in sides {
        let view = CheckpointView::select(&package, CoreView::Original)?;
        let core = DenseCore::resolve(&testing::open(cfg.clone(), &view)?, &view, &manifest, &shape(gpus), precision)?;
        plans.push((view, core, gpus));
    }
    let prompt = Prompt::text(Reference::open(&folder.join("reference.safetensors"))?.tokens()?);
    println!("package, plans and {} tokens are ready", prompt.tokens.len());
    let (fixture, library) = cards(gpus, &manifest)?;
    let programs = library.programs()?.with_manifest(&manifest_path)?;
    let devices = (0..gpus as i32).map(|id| Device { library: &library, id }).collect::<Vec<_>>();
    let mut faults = Vec::new();
    for kv in [Kv::Bf16, Kv::Fp8] {
        println!("== {kv} KV");
        let mut runs = plans.iter().map(|(view, core, gpus)| {
            let catalog = testing::open(GlmLoopConfig { kv_cache: kv, ..cfg.clone() }, view)?;
            let engine = engine(&devices[..*gpus], &programs, &manifest, &catalog, view, core, &shape(*gpus), precision)?;
            let window = engine.window_pool(4)?;
            let mut model = Model { layers: engine.lists.decode.layers.len(), engine, window, exchanges: fixture.as_ref().map(|fixture| (fixture, &library)), placed: BTreeMap::new(), usage: None };
            let run = model.whole(&prompt)?;
            if *gpus == 2 { model.sees_another_value()?; }
            model.whole_as_graphs(&run, &prompt)?;
            model.finish()?;
            Ok(run)
        }).collect::<Result<Vec<_>>>()?.into_iter();
        let (Some(one), Some(two)) = (runs.next(), runs.next()) else { unreachable!() };
        let folder = saved(if gpus == 1 { "encoded" } else { "pair" }, kv)?;
        save(&folder, "right", &one)?;
        save(&folder, "checked", &two)?;
        let mut errors = one.states.iter().map(|(boundary, state)| {
            let mut error = Error::default();
            error.add(&from_bf16(&two.states[boundary]), &from_bf16(state), cfg.hidden);
            (format!("hidden.{boundary:02}"), error)
        }).collect::<Vec<_>>();
        let mut scores = Error::default();
        scores.add(&f32s(&two.logits), &f32s(&one.logits), cfg.vocab_size);
        errors.push(("logits".into(), scores));
        println!("{} (all rows, worst row):", if gpus == 1 { "6-bit core against its values" } else { "two cards against one" });
        for (name, error) in &errors { println!("  {name}: {:.5} {:.5}", error.all(), error.worst); }
        faults.extend(errors.into_iter().filter(|(_, error)| !error.finite() || !(error.all() < LIMIT)).map(|(name, error)| format!("{kv} KV, {name}: error {}", error.all())));
    }
    conclude(faults)
}

/// A request on two cards that goes on from a snapshot: every page and window row comes back on the card that has it, the
/// results are those of a request that computed all rows on two cards, and what is missing on either card is noticed.
#[test]
#[ignore = "requires what the first test does, CUTEAFD_GLM54_WORK and two CUDA GPUs"]
fn two_cards_go_on_from_a_snapshot() -> Result<()> {
    on_cards(2, 8192, &[Kv::Fp8, Kv::Bf16], |_, model, prompt| {
        model.record_graphs()?;
        // One format is enough for the graphs of another page table. Both cards wait for this test.
        if model.engine.cfg.kv_cache == Kv::Fp8 { model.graphs_follow_the_page_table(&prompt.repeated(4400))?; }
        model.goes_on(prompt)
    })
}

/// Graphs hold the width of the page table, which grows with the longest sequence of a step from row 4,096 on.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn graphs_follow_the_page_table() -> Result<()> {
    on_cards(1, 8192, &[Kv::Fp8, Kv::Bf16], |_, model, prompt| model.graphs_follow_the_page_table(&prompt.repeated(4400)))
}

/// A request that goes on from a snapshot in main memory, through the prefix cache of the server, in every KV format that it takes:
/// with the bytes of the source and the results of a request that computed all rows. What isn't copied or waited for is noticed.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn a_snapshot_comes_back_from_main_memory() -> Result<()> {
    on_cards(1, 4096, &[Kv::Fp8, Kv::Bf16, Kv::I8, Kv::I8RopeI8, Kv::I4, Kv::I4RopeI8, Kv::I4m, Kv::I4mRopeI8], comes_back)
}

/// The first layer's records are those of the format that was asked for, and no other format's: from prefill units and from decode
/// steps, in full pages and in an open one.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn every_format_stores_its_own_records() -> Result<()> {
    let mut keys = None;
    ensure!(record_tests::FORMATS[0] == Kv::Bf16, "the other formats are compared with BF16");
    on_cards(1, 4096, &record_tests::FORMATS, |kv, model, prompt| {
        let (slot, len) = (1, prompt.tokens.len());
        model.prefilled(slot, len - DECODE, prompt)?;
        model.decode(slot, len - DECODE, &prompt.tokens[len - DECODE..], DECODE, prompt)?;
        if kv == Kv::Bf16 { keys = Some(model.keys(slot, len, true)?); }
        let keys = keys.as_ref().context("no keys")?;
        model.stores(kv, slot, len, true, keys)?;
        if rehearsal() { return Ok(()); }
        // An engine that was asked for another format and has this one is refused by the same check.
        for asked in record_tests::FORMATS.into_iter().filter(|&asked| asked != kv) {
            let error = format!("{:#}", model.stores(asked, slot, len, true, keys).err().with_context(|| format!("{kv} records instead of {asked} are not noticed"))?);
            ensure!(error.contains(&format!("these are no {asked} records")), "{error}");
            println!("  asked for {asked}: {error}");
        }
        Ok(())
    })
}

/// The same on two cards, where every part lies on one of them. A format has the same places there as on one card, so two are enough.
#[test]
#[ignore = "requires what the test on one card does, and two CUDA GPUs"]
fn two_cards_get_a_snapshot_back_from_main_memory() -> Result<()> {
    on_cards(2, 4096, &[Kv::Fp8, Kv::I4RopeI8], comes_back)
}

/// Every format has the same copies to wait for, and all but those with open pages have the same parts, so not each of them makes all
/// mistakes.
fn comes_back(kv: Kv, model: &mut Model<'_>, prompt: &Prompt) -> Result<()> {
    for (at, waits, faults) in [(1000, kv == Kv::Fp8, false), (2100, false, matches!(kv, Kv::Fp8 | Kv::I4m))] {
        println!("from a snapshot at row {at}");
        let prompt = Prompt { unit: prompt.unit, ..Prompt::text(prompt.tokens[..at + 200].to_vec()) };
        model.comes_back(&prompt, at, waits, faults).with_context(|| format!("from a snapshot at row {at}"))?;
    }
    Ok(())
}

/// The server's counters of the routes hold what the router of a card chose for every row of both passes: in units, in decode
/// steps of any size and with rejected drafts, then with decode steps as graphs.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn the_counters_hold_the_routes_of_a_card() -> Result<()> {
    on_cards(1, 4096, &[Kv::Fp8], |_, model, prompt| {
        model.count(model.engine.lead().stream.device.library)?;
        for graphs in [false, true] {
            if graphs { model.record_graphs()?; }
            model.prefilled(1, 1000, prompt)?;
            model.rest(1, 1000, prompt, false)?;
            model.counted()?;
        }
        Ok(())
    })
}

/// The small model with the 6-bit core for `context` rows, once with each of `formats`, and a request with snapshots at rows 1,000
/// and 2,100.
fn on_cards(gpus: usize, context: usize, formats: &[Kv], mut run: impl FnMut(Kv, &mut Model<'_>, &Prompt) -> Result<()>) -> Result<()> {
    let folder = PathBuf::from(var("CUTEAFD_GLM54_SMALL")?);
    let cfg = testing::small();
    let [encoded, _] = packages(&cfg, &folder)?;
    let precision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
    let manifest_path = PathBuf::from(var("CUTEAFD_GLM54_PROGRAMS")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let shape = StepShape { gpus, gpu: 0, decode_rows: DECODE, prefill_rows: UNIT, waves: 1, context, sequences: 4 };
    let view = CheckpointView::select(&encoded, CoreView::Original)?;
    let core = DenseCore::resolve(&testing::open(cfg.clone(), &view)?, &view, &manifest, &shape, precision)?;
    // On two cards the page in which a snapshot ends is on card 1, then on card 0.
    let prompt = Prompt { snapshots: vec![1000, 2100], ..Prompt::text(Reference::open(&folder.join("reference.safetensors"))?.tokens()?) };
    let (fixture, library) = cards(gpus, &manifest)?;
    let programs = library.programs()?.with_manifest(&manifest_path)?;
    let devices = (0..gpus as i32).map(|id| Device { library: &library, id }).collect::<Vec<_>>();
    for &kv in formats {
        let started = Instant::now();
        println!("== {kv} KV");
        let catalog = testing::open(GlmLoopConfig { kv_cache: kv, ..cfg.clone() }, &view)?;
        let engine = engine(&devices, &programs, &manifest, &catalog, &view, &core, &shape, precision)?;
        let mut model = Model { exchanges: fixture.as_ref().map(|fixture| (fixture, &library)), ..Model::new(engine)? };
        run(kv, &mut model, &prompt).with_context(|| format!("{kv} KV"))?;
        model.finish()?;
        println!("  {:.0?}", started.elapsed());
    }
    Ok(())
}

/// Every encoded matrix alone: its launch in 6 bits, INT8 or 16 bits, against the host's product with its values.
#[test]
#[ignore = "requires what the first test does, and CUTEAFD_GLM54_WORK"]
fn every_encoded_matrix_matches_its_values() -> Result<()> {
    const ROWS: usize = 1024;
    /// Rows the host multiplies at the start of a launch, and as many at its end.
    const CHECKED: usize = 4;
    let folder = PathBuf::from(var("CUTEAFD_GLM54_SMALL")?);
    let cfg = testing::small();
    let [encoded, decoded] = packages(&cfg, &folder)?;
    let manifest_path = PathBuf::from(var("CUTEAFD_GLM54_PROGRAMS")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let shape = StepShape { gpus: 1, gpu: 0, decode_rows: DECODE, prefill_rows: UNIT, waves: 1, context: 4096, sequences: 4 };
    let reference = Reference::open(&folder.join("reference.safetensors"))?;
    // Real states of a layer, and whole numbers without any order.
    let states = to_bf16(&reference.states("hidden.05", 0..2300)?);
    let numbers = to_bf16(&(0..2300 * cfg.hidden).map(|i| (cuteafd_loader_io::formats::fitq2::fixture::payload_word(5, i as u32) % 255) as f32 - 127.0).collect::<Vec<_>>());
    let values = Reference::open(&decoded.join("model.safetensors"))?;
    let (_fixture, library) = cards(1, &manifest)?;
    let programs = library.programs()?.with_manifest(&manifest_path)?;
    let device = Device { library: &library, id: 0 };
    let mut faults = Vec::new();
    for (form, package, policy) in [("BF16", &decoded, Policy::Int8), ("6 bits, INT8", &encoded, Policy::Int8), ("6 bits, 16 bits", &encoded, Policy::Exact)] {
        let precision = DensePrecision { prefill: policy, decode: policy };
        let checkpoint = CheckpointView::select(package, CoreView::Original)?;
        let catalog = testing::open(cfg.clone(), &checkpoint)?;
        let core = DenseCore::resolve(&catalog, &checkpoint, &manifest, &shape, precision)?;
        let engine = engine(&[device], &programs, &manifest, &catalog, &checkpoint, &core, &shape, precision)?;
        let used = engine.lists.decode.ops.iter().flat_map(|op| match *op {
            Op::Project { layer, matrix, .. } => vec![(layer, matrix)],
            Op::ProjectPair { layer, matrices, .. } => matrices.map(|matrix| (layer, matrix)).to_vec(),
            _ => Vec::new(),
        }).collect::<BTreeSet<_>>();
        for (layer, matrix) in used.into_iter().filter(|&(layer, _)| layer < 2) {
            let name = super::weights::matrix(&cfg, layer, matrix);
            // The two parts of the joined matrix are no tensor of the package.
            let Some([k, n]) = values.has(&name).then(|| super::weights::matrix_shape(&cfg, layer, matrix, 1)) else { continue };
            let weight = from_bf16(&values.rows(&name, 0..n)?);
            for (what, source) in [("states", &states), ("numbers", &numbers)] {
                let bytes = &source.iter().cycle().take(ROWS * k * 2).copied().collect::<Vec<_>>();
                let input = Allocation::new(device, bytes.len(), TEST)?;
                let output = Allocation::new(device, ROWS * n * 2, TEST)?;
                device.run(|| library.copy_h2d(input.buffer, bytes))?;
                let host = |from: usize| from_bf16(&bytes[from * k * 2..(from + CHECKED) * k * 2]).chunks_exact(k).flat_map(|x| weight.chunks_exact(k).map(move |w| w.iter().zip(x).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum::<f64>() as f32)).collect::<Vec<_>>();
                let start = host(0);
                for (step, prefill, rows) in [("prefill", true, ROWS), ("decode", false, DECODE)] {
                    // The step before and an earlier engine have had the same results in this memory.
                    poison(device, output.buffer, poisoned())?;
                    let end = host(rows - CHECKED);
                    let result = || [(0, &start), (rows - CHECKED, &end)].into_iter().map(|(from, wanted)| {
                        let (mut found, mut error) = (vec![0; CHECKED * n * 2], Error::default());
                        engine.lead().stream.copy_d2h(&mut found, view(output.buffer, from * n * 2, CHECKED * n * 2)?)?;
                        error.add(&from_bf16(&found), wanted, n);
                        Ok(error)
                    }).collect::<Result<Vec<_>>>();
                    ensure!(result()?.iter().all(|error| !(error.all() < LIMIT)), "{matrix:?}: the result is there before the launch");
                    engine.project(layer, matrix, prefill, rows, input.buffer, output.buffer, poisoned())?;
                    engine.drain()?;
                    for (place, error) in ["first", "last"].into_iter().zip(result()?) {
                        println!("{form}, layer {layer} {matrix:?} [{n}, {k}], {what}, {step}, {place} rows: {:.5} {:.5}", error.all(), error.worst);
                        if !(error.all() < LIMIT) { faults.push(format!("{form}, layer {layer} {matrix:?}, {what}, {step}, {place} rows: error {}", error.all())); }
                    }
                }
            }
        }
    }
    conclude(faults)
}

/// The programs of `names` that this card does not load, and why.
fn unloadable(programs: &Programs<'_>, names: Vec<String>) -> Vec<String> {
    let total = names.len();
    let failed = names.into_iter().filter_map(|name| {
        let load = || {
            let spec = programs.spec(&name)?;
            programs.bound(&name, &spec.pointers.iter().map(String::as_str).collect::<Vec<_>>()).map(drop)
        };
        load().err().map(|error| format!("{name}: {error:#}"))
    }).collect::<Vec<_>>();
    println!("{} of {total} programs load", total - failed.len());
    failed
}

#[allow(clippy::too_many_arguments)]
fn engine<'a>(devices: &[Device<'a>], programs: &'a Programs<'a>, manifest: &Value, catalog: &Catalog, checkpoint: &CheckpointView,
    core: &DenseCore, shape: &StepShape, precision: DensePrecision) -> Result<Engine<'a>> {
    let cfg = &catalog.cfg;
    let sms = devices.iter().map(|device| device.run(|| Ok(device.library.sm_count()? as u32))).collect::<Result<Vec<_>>>()?;
    let resolved = StepPrograms::resolve(cfg, manifest, &sms, DECODE)?;
    let gpus = devices.len();
    let parts = devices.iter().zip(&core.cards).enumerate().map(|(gpu, (&device, card))| {
        let arena = DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("glm54/small"))?;
        let shape = StepShape { gpu, ..*shape };
        Ok(Part { device, weights: Weights::load(device, catalog, checkpoint, card, &arena, gpu, gpus, shape.context)?, card,
            step: shape.layout(cfg)?, pair: (gpus == 2).then(|| ContextLayout::new(cfg, &shape)).transpose()? })
    }).collect::<Result<_>>()?;
    let plan = Plan { precision, cache: CacheLayout::new(cfg, gpus, 4 * shape.context / PAGE / gpus, 4, UNIT)?, programs: &resolved,
        decode_rows: DECODE, prefill_rows: UNIT, context: shape.context, sequences: shape.sequences };
    Engine::new(programs, cfg.clone(), parts, plan, &(0..=13).collect::<Vec<_>>())
}

/// Of the file that `mini_bms.py` has made for these tests. Its description says in which environment it makes exactly this one.
const BMS_RECORDS: &str = "4a5940877c7b57ef29cefc74b427517e363c8815e72871f86d7ce8f80c4b568e";

/// Every layer of the reference with i4m records. i4m:i8 differs from it by less than the engine does, so it serves both, and
/// [`Model::stores`] tells which of them the engine has. `check`: whether to
/// read the whole file and compare it with [`BMS_RECORDS`].
fn bms_records(folder: &Path, check: bool) -> Result<Reference> {
    let path = folder.join("i4m.safetensors");
    ensure!(path.exists(), "{} is missing: the reference with i4m records, which BMS formats are compared with. \
        python/reference/families/glm54/mini_bms.py --mini {} makes it, and says where it is kept and in which environment it gets the right bytes",
        path.display(), folder.display());
    if check {
        let mut hash = Sha256::new();
        std::io::copy(&mut File::open(&path)?, &mut hash)?;
        let found = format!("{:x}", hash.finalize());
        ensure!(found == BMS_RECORDS, "{} is not the reference with i4m records that belongs to this test: its SHA-256 is {found}, not {BMS_RECORDS}", path.display());
    }
    Reference::open(&path)
}

#[test]
fn a_missing_or_other_reference_with_bms_records_is_named() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let error = || format!("{:#}", bms_records(folder.path(), true).err().expect("a reference that is not there"));
    for part in ["i4m.safetensors is missing", "mini_bms.py --mini"] { assert!(error().contains(part), "{}", error()); }
    std::fs::write(folder.path().join("i4m.safetensors"), b"other")?;
    // Of "other".
    for part in ["d9298a10d1b0735837dc4bd85dac641b0f3cef27a47e5d53a54f2f3f5b2fcffa", BMS_RECORDS] { assert!(error().contains(part), "{}", error()); }
    Ok(())
}

/// The planted mistake that [`Model::layers_alone`] can make.
const SHIFTED: &str = "window-shifted-by-one-without-the-row-itself";

/// Runs every layer alone and the whole model, and returns what the engine gets wrong. `keys`: what the records of the KV format
/// that was `asked` for must hold after every layer has run alone. `shares`: whether those of the planted
/// mistakes judge, or are only printed.
fn compare(engine: Engine<'_>, asked: Kv, keys: &Keys, folder: &Path, prompt: &Prompt, saved: PathBuf) -> Result<Vec<String>> {
    let cfg = engine.cfg.clone();
    let mut model = Model::new(engine)?;
    assert_eq!(model.layers, 13);

    let mut check = Check::open(folder, Some(saved.clone()))?;
    if asked.is_bms() { check.records = Some(bms_records(folder, false)?); }
    let reference = Reference::open(&folder.join("reference.safetensors"))?;
    let total = prompt.tokens.len();

    model.all_alone(prompt, &mut check)?;
    let stored = model.stores(asked, 0, total, false, keys);
    println!("each layer alone (all rows, worst row):");
    for (name, error) in &check.errors { println!("  {name}: {:.5} {:.5}", error.all(), error.worst); }
    println!("share of each planted mistake:");
    for ((mistake, state), share) in &check.shares { println!("  {mistake} {state}: {:.4}", share.value()); }

    let run = model.whole(prompt)?;
    if !cfg.kv_cache.is_bms() { model.whole_as_graphs(&run, prompt)?; }
    save(&saved, "whole", &run)?;
    let mut faults = check.faults();
    faults.extend(stored.err().map(|error| format!("{error:#}")));
    if check.mistakes.iter().any(|(name, _)| name == SHIFTED) {
        // The same once more, but the engine makes this mistake.
        let folder_of_it = saved.join("shifted");
        std::fs::create_dir_all(&folder_of_it)?;
        let mut planted = Check::open(folder, Some(folder_of_it))?;
        planted.mistakes.retain(|(name, _)| name == SHIFTED);
        model.engine.poison(poisoned())?;
        model.window.release(0)?;
        let unit = prompt.unit.next_multiple_of(PAGE);
        for start in (0..total).step_by(unit) {
            model.layers_alone(0, start..total.min(start + unit), prompt, &mut planted, true)?;
        }
        println!("share of the shifted window, without and with it:");
        for (key, share) in &planted.shares {
            println!("  {}: {:.4} {:.4}", key.1, check.shares[key].value(), share.value());
            if !(share.value() >= 0.5) { faults.push(format!("{}: the shifted window is not noticed, share {}", key.1, share.value())); }
        }
    }
    println!("the whole model (all rows, worst row):");
    for (boundary, state) in &run.states {
        let (name, mut error) = (format!("hidden.{boundary:02}"), Error::default());
        // In parts, as the states of all rows are large.
        for (n, part) in state.chunks(512 * cfg.hidden * 2).enumerate() {
            let rows = n * 512..n * 512 + part.len() / (cfg.hidden * 2);
            error.add(&from_bf16(part), &reference.states(&name, rows)?, cfg.hidden);
        }
        println!("  {name}: {:.5} {:.5}", error.all(), error.worst);
        // The input of the first layer is only copied.
        if !error.finite() { faults.push(format!("{name}: values that are no numbers")); }
        if *boundary == 0 && !(error.worst == 0.0) { faults.push(format!("{name}: the embedded rows differ by {}", error.worst)); }
    }
    let mut scores = Error::default();
    scores.add(&f32s(&run.logits), &reference.states("logits", 0..DECODE)?, cfg.vocab_size);
    println!("  logits: {:.5} {:.5}", scores.all(), scores.worst);
    if !scores.finite() { faults.push("logits: values that are no numbers".into()); }
    model.goes_on(prompt)?;
    Ok(faults)
}

#[test]
fn the_stand_in_reads_the_rows_of_the_experts() {
    // 1.5 * 2^0 and -2^-6 with scale 2^1, then a shared part.
    let mut wire = vec![0u8; 33];
    (wire[0], wire[1], wire[32]) = (0x3c, 0x88, 128);
    let out = stand_in(3, 32, 2, &wire, &[1, 2], &[0.5, 2.0], &[1.0; 32], 1.0);
    let sum = 0.5 * ((167 + 93 + 13) % 256) as f32 / 128.0 + 2.0 * ((334 + 93 + 13) % 256) as f32 / 128.0;
    assert_eq!((out[0], out[1], out[2]), (1.0 + sum * 3.0, 1.0 - sum / 32.0, 1.0));
    assert_eq!(from_bf16(&to_bf16(&[1.0, 1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, -2.5])), [1.0, 1.0, 1.0 + 4.0 / 256.0, -2.5]);
}

/// A mistake far smaller than the rounding is still found, and rounding alone is no mistake. Neither is one row that is far off.
#[test]
fn a_small_mistake_shows_in_much_larger_rounding() -> Result<()> {
    let dir = tempfile::tempdir()?;
    std::fs::create_dir(dir.path().join("single"))?;
    // SplitMix64: independent numbers in -1..1 for every seed.
    let values = |seed: u64, size: f32| (1..=8192u64).map(|n| {
        let x = (seed << 32 | n).wrapping_mul(0x9e3779b97f4a7c15);
        let x = (x ^ x >> 30).wrapping_mul(0xbf58476d1ce4e5b9);
        let x = (x ^ x >> 27).wrapping_mul(0x94d049bb133111eb);
        size * ((x ^ x >> 31) as i64 as f32 / 2f32.powi(63))
    }).collect::<Vec<_>>();
    let sum = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a + b).collect::<Vec<_>>();
    let (wanted, rounding) = (values(1, 1.0), values(2, 0.02));
    let mistaken = sum(&wanted, &values(3, 0.004));
    for (path, state) in [("reference.safetensors", &wanted), ("single/window.safetensors", &mistaken)] {
        let bytes = state.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        let header = serde_json::json!({"hidden.03": {"dtype": "F32", "shape": [4, 2048], "data_offsets": [0, bytes.len()]}}).to_string();
        std::fs::write(dir.path().join(path), [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &bytes].concat())?;
    }
    // One row lies ten times as far off as the mistake would put it.
    let mut outlier = sum(&wanted, &rounding);
    for (n, value) in outlier[..2048].iter_mut().enumerate() { *value += 10.0 * (mistaken[n] - wanted[n]); }
    // Exactly half of the rows with the mistake.
    let half = [&sum(&mistaken, &rounding)[..4096], &sum(&wanted, &rounding)[4096..]].concat();
    for (found, faults) in [(sum(&wanted, &rounding), 0), (outlier, 0), (half, 1), (sum(&mistaken, &rounding), 1), (values(4, 1.0), 1)] {
        let mut check = Check::open(dir.path(), None)?;
        // In two parts, as units come.
        for rows in [0..1, 1..4] { check.add("hidden.03", rows.clone(), &found[rows.start * 2048..rows.end * 2048], 2048)?; }
        let found = check.faults();
        ensure!(found.len() >= faults && (faults > 0 || found.is_empty()), "{found:?} instead of {faults}");
    }
    Ok(())
}

/// The config of the small model gives every plane of the engine the size it has in the full one.
#[test]
fn the_small_model_has_the_widths_of_the_full_one() {
    let (small, full) = (testing::small(), GlmLoopConfig::from_hf(&testing::config()).unwrap());
    for buf in [Buf::Hidden, Buf::Stage, Buf::Query, Buf::Topk, Buf::LoopRows(0), Buf::Gate, Buf::Wire, Buf::IndexFp8] {
        assert_eq!(row_bytes(&small, buf, 1), row_bytes(&full, buf, 1));
    }
}
