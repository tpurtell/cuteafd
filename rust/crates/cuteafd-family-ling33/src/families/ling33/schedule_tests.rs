//! The shared scheduler's loop over this family's backend and its prefix cache, on the CPU fixture. Requests come in through
//! the channel that a server has. What the loop did with them is read where a server shows it: in the events of each
//! request, in the statistics the loop publishes when it rests, and in the rows that the backend was asked to run.
use super::{fixture::{on_cards_with, Rig, Setup, MARKS}, *};
use crate::families::ling33::{prefix::tests::{served, HOST}, tables::text_positions};
use anyhow::bail;
use crate::shared::{
    loop_abort::LoopAbortConfig,
    prefill_share::DecodeShareArgs,
    prefix::{budget::HostBudget, PointBoundaries},
    qwen::scheduler::{schedule, testing::{byte_tokenizer, native_request}, Backend as _, Drafts},
    token_io::SelectPlacement,
};
use cuteafd_api::openai::{InferenceChunk, NativeFailure, PrefixCacheSource};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::media::MediaAdmission;
use crate::shared::qwen::Encoder;
use cuteafd_loader_ling33::families::ling33::Ling33Config;
use serde_json::Value;
use std::{sync::{Arc, Mutex}, time::{Duration, Instant}};
use tokio::sync::mpsc;

type Events = mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>;
/// The client that goes away: its events, and the first row of the prefill call during which they are dropped.
type Leaving = Arc<Mutex<Option<(usize, Events)>>>;
/// First row and rows of every prefill call and decode step of one request.
type Calls = Rc<RefCell<Vec<(usize, usize)>>>;
type Trace = Vec<Vec<(usize, usize)>>;

/// The control token that opens a message in the test's tokenizer: the first id behind the bytes.
const ROLE: u32 = 256;
/// How a user message opens in a prompt of these tests: the control token, and what the test's tokenizer makes of the
/// role's name, which is no word it knows.
const USER: &str = "|?";

/// The loop looks up how a message opens, so the test's tokenizer has the control token of this family's template too.
fn snapshot() -> tempfile::TempDir {
    let dir = byte_tokenizer();
    let path = dir.path().join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    tokenizer["added_tokens"] = serde_json::json!([{"id": ROLE, "content": MESSAGE_STARTS[0], "single_word": false, "lstrip": false,
        "rstrip": false, "normalized": false, "special": true}]);
    std::fs::write(path, tokenizer.to_string()).unwrap();
    dir
}

/// It notes what every request is asked to run, in the order of their admission. The client that goes away
/// during a prefill does so here, on the scheduler's thread, so that it is always between the same two chunks.
struct Watched {
    text: RequestProcessor,
    requests: Rc<RefCell<Vec<Calls>>>,
    leaving: Leaving,
}

struct Rows {
    grid: Option<(crate::families::ling33::media::Positions, usize, [usize; 2])>,
    calls: Calls,
    leaving: Leaving,
}

impl RowPositions for Rows {
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> {
        self.calls.borrow_mut().push((start, rows));
        let mut leaving = self.leaving.lock().unwrap();
        if leaving.as_ref().is_some_and(|(at, _)| *at == start) { *leaving = None; }
        let Some((grid, first, [height, width])) = &self.grid else { return Ok(text_positions(start, rows)); };
        let xyz = grid.rows(start, rows)?;
        // Compare every requested slice with the absolute grid, even when a unit starts inside it.
        let end = first + height * width;
        for (row, axes) in (start..).zip(xyz.chunks_exact(3)) {
            let expected = if row < *first {
                [row as i64; 3]
            } else if row < end {
                let t = *first as i64;
                let cell = row - first;
                [t, t + (cell / width) as i64 - ((height - 1) / 2) as i64,
                    t + (cell % width) as i64 - ((width - 1) / 2) as i64]
            } else {
                [(first + 1 + row - end) as i64; 3]
            };
            assert_eq!(axes, expected, "prompt or decode row {row}");
        }
        Ok(xyz)
    }
}

impl Media for Watched {
    /// The tokenizer of the test knows single letters and takes a text without spaces for one unknown word, so the
    /// prompt's bytes are its tokens here: what the loop makes of an answer's tokens is then that answer's text again.
    /// A `|` is the control token that opens a message.
    fn prepare(&self, job: NativeRequest, _: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let tokens: Vec<_> = job.prompt.bytes().map(|byte| if byte == b'|' { ROLE } else { u32::from(byte) }).collect();
        if let [image] = job.media.as_slice() {
            // The fixture's byte tokenizer uses [:] as the bounded still marker.
            let markers = cuteafd_loader_io::media::SpanExpander {
                start: b'['.into(), placeholder: b':'.into(), end: b']'.into(), vocabulary: self.text.vocab,
            };
            let expanded = markers.expand(&tokens, std::slice::from_ref(image.as_ref()), context)?;
            let keys = cuteafd_engine::media::MediaKeys::new(&expanded.tokens, self.text.vocab, &expanded.media)?;
            let media = RequestMedia::new(expanded.media, self.text.hidden, expanded.tokens.len())?;
            let grid = image.grid;
            let encode = EncodeJob::image_with_pixels(image.key, [grid.t, grid.h, grid.w], image.rgb8.clone(),
                image.pixels, image.tokens, self.text.hidden);
            return Ok((Prompt { job, tokens: expanded.tokens, keys }, media, vec![encode]));
        }
        self.text.prepare(job, tokens, context)
    }
    fn positions(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Option<Rc<dyn RowPositions>>> {
        let calls = Calls::default();
        self.requests.borrow_mut().push(calls.clone());
        use crate::families::ling33::media::{Positions, VideoPolicy};
        let grid = match media.spans() {
            [] => None,
            [span] => {
                let shape = job.media[0].grid;
                Some((Positions::from_request_for(VideoPolicy::Flash33, tokens, job, media)?, span.start,
                    [shape.h as usize / 2, shape.w as usize / 2]))
            }
            _ => bail!("expected a single still"),
        };
        Ok(Some(Rc::new(Rows { grid, calls, leaving: self.leaving.clone() })))
    }
    fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
}

/// What a client has of a request that ended.
struct Reply {
    prompt: usize,
    /// Rows of the prompt that came from a snapshot.
    hit: usize,
    /// "miss", or where the snapshot or its mark came from: "device" or "host".
    source: &'static str,
    text: String,
    tokens: usize,
}

struct Pending {
    events: Events,
    source: PrefixCacheSource,
}

impl Pending {
    fn reply(mut self) -> Reply {
        let mut reply = Reply { prompt: 0, hit: 0, source: "", text: String::new(), tokens: 0 };
        while let Some(event) = self.events.blocking_recv() {
            match event.expect("a request that the scheduler serves") {
                InferenceChunk::Ready { prompt_usage, .. } => (reply.prompt, reply.hit) = (prompt_usage.prompt_tokens, prompt_usage.prompt_cache_hit_tokens),
                InferenceChunk::Text { content, content_tokens } => {
                    reply.text += &content;
                    reply.tokens += content_tokens;
                }
                InferenceChunk::Token { .. } => reply.tokens += 1,
                InferenceChunk::Finish { .. } => {
                    reply.source = self.source.name();
                    return reply;
                }
            }
        }
        panic!("a request ended without its last event")
    }
}

/// The API's side of the scheduler.
struct Client<'s> {
    queue: mpsc::Sender<NativeRequest>,
    stats: &'s Mutex<Value>,
    leaving: Leaving,
}

impl Client<'_> {
    fn send(&self, prompt: &str, max_tokens: usize) -> Pending {
        let (request, events) = native_request(prompt, max_tokens);
        let source = request.prefix_cache_source.clone();
        self.queue.blocking_send(request).expect("the scheduler runs");
        Pending { events, source }
    }

    fn ask(&self, prompt: &str, max_tokens: usize) -> Reply { self.send(prompt, max_tokens).reply() }

    /// Sends `prompt` and goes away while the prefill call that starts at row `at` is prepared.
    fn leave(&self, prompt: &str, at: usize) {
        let (request, events) = native_request(prompt, 4);
        *self.leaving.lock().unwrap() = Some((at, events));
        self.queue.blocking_send(request).expect("the scheduler runs");
    }

    /// The statistics of the prefix cache once `requests` requests have ended, `parked` prefills were given up and nothing
    /// runs. The loop publishes them before it waits for the next request.
    fn rest(&self, requests: u64, parked: u64) -> Value {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let stats = self.stats.lock().unwrap().clone();
            let cache = &stats["prefix_cache"];
            if stats["requests"] == requests && stats["active"] == 0 && stats["prefilling"] == 0 && cache["parked"] == parked {
                // No request runs, so every unit that is not free is a snapshot's.
                assert_eq!(cache["pages_free"].as_u64().unwrap() + cache["pages_retained"].as_u64().unwrap(), cache["pages"].as_u64().unwrap(), "{cache}");
                return cache.clone();
            }
            assert!(!self.queue.is_closed() && Instant::now() < deadline, "the scheduler did not come to rest after {requests} requests: {stats}");
            std::thread::yield_now();
        }
    }
}

/// Some of the cache's numbers, in the order of `names`.
fn numbers<const N: usize>(cache: &Value, names: [&str; N]) -> [u64; N] { names.map(|name| cache[name].as_u64().unwrap_or(u64::MAX)) }

/// `bytes` letters, each a token. Texts with different `salt` differ from their first letter on, and none has a capital
/// letter: those are the model's.
fn text(bytes: usize, salt: usize) -> String { (0..bytes).map(|n| (b'a' + ((n * 7 + salt * 3) % 26) as u8) as char).collect() }

/// A small Ling-3.3-flash on the fixture under the shared scheduler, with a cache of `entries` snapshots of each kind. `client` runs on a thread of its own, as the API does.
/// Returns the calls of every request, in the order of admission.
///
/// The fixture's kernels compute nothing, so the logits are written once: row `n` of a step chooses the `n`-th capital
/// letter. A request alone therefore answers with As, and a B is a row that shared its step with another request.
fn serve(entries: usize, client: impl FnOnce(&Client<'_>) + Send) -> Result<Trace> {
    serve_on(Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 }, entries, client)
}

/// What the plan of a launch has: the cards, the marks on each, and the main memory for snapshots.
struct Planned {
    gpus: usize,
    marks: usize,
    host: u64,
    /// `--prefix-point-boundaries`, if the launch has it.
    points: Option<PointBoundaries>,
    kv: MlaKvLayout,
}

fn serve_on(planned: Planned, entries: usize, client: impl FnOnce(&Client<'_>) + Send) -> Result<Trace> {
    serve_media(planned, entries, Encoder::Off, client).map(|(calls, _)| calls)
}

fn serve_media(planned: Planned, entries: usize, encoder: Encoder, client: impl FnOnce(&Client<'_>) + Send)
    -> Result<(Trace, (usize, usize))> {
    let mut counts = (0, 0);
    let Planned { gpus, marks, host, points, kv } = planned;
    let leaving = Leaving::default();
    let at_backend = leaving.clone();
    let watched = move |cfg: &Ling33Config| Watched { text: RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden }, requests: Rc::default(), leaving: at_backend };
    let mut calls = Vec::new();
    on_cards_with(Setup { gpus, waves: 1, plan: |_, planned| planned, marks, sparks: &[], kv }, watched, |rig: Rig<'_, Watched>| {
        let rig = rig.with_host(host).with_selector()?;
        let (backend, sizes) = (&rig.backend, rig.backend.sizes());
        let (logits, vocab) = (backend.engine().logits()?, backend.engine().cfg.vocab);
        let rows = (0..logits.bytes / (4 * vocab)).flat_map(|row| (0..vocab).map(move |token| if token == usize::from(b'A') + row % 26 { 1e4f32 } else { 0.0 }));
        backend.library().copy_h2d(logits, &rows.flat_map(f32::to_le_bytes).collect::<Vec<_>>())?;
        let args = PrefixArgs { prefix_cache_entries: entries, host_cache_bytes: HostBudget::Bytes(host), prefix_point_boundaries: points, ..served() };
        let (snapshot, stats) = (snapshot(), Mutex::new(Value::Null));
        let (queue, mut receive) = mpsc::channel(8);
        let encoder = super::super::media::ClipEncoder::new(encoder, None);
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), encoder, sizes.slots);
        // A reply of one letter over and over is no loop here.
        let quiet = LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 };
        std::thread::scope(|scope| -> Result<()> {
            let stats = &stats;
            // The queue ends with the client, and the scheduler with the queue.
            let client = scope.spawn(move || client(&Client { queue, stats, leaving }));
            let served = schedule(backend, snapshot.path(), &mut receive, stats, sizes.slots, Drafts::None, Default::default(), Vec::new(),
                DecodeShareArgs { decode_share: 0.2 }, &args, quiet, SelectPlacement::Host, &mut media, None, None, || Ok(()));
            // A client that still waits hears that nobody serves it.
            drop(receive);
            let client = client.join();
            served?;
            if let Err(panic) = client { std::panic::resume_unwind(panic); }
            Ok(())
        })?;
        if let Encoder::Fixture(fake, _) = &media.encoder().inner {
            counts = (fake.submitted, fake.cancelled);
            assert_eq!(fake.pending(), 0);
        }
        calls = backend.media.requests.borrow().iter().map(|calls| calls.borrow().clone()).collect();
        Ok(())
    })?;
    Ok((calls, counts))
}

/// The decode steps of a request alone that ends after `tokens` tokens: its prompt's last row gave the first one.
fn steps(first: usize, tokens: usize) -> Vec<(usize, usize)> { (first..first + tokens - 1).map(|row| (row, 1)).collect() }

/// A cold turn, the turn that continues it, the same prompt once more, two requests at once, and a client that goes away
/// during its prefill and comes back: each goes on where the snapshot ends that the loop took for it, runs exactly the
/// rows behind it, and leaves no unit behind that is not a snapshot's.
#[test]
fn requests_go_on_from_the_snapshots_that_the_loop_takes() -> Result<()> {
    let (first, long) = (text(300, 0), text(700, 4));
    let calls = serve(8, |client| {
        // Cold: a snapshot where the prompt ends, and one where the answer ends, which is one row before its last token.
        let cold = client.ask(&first, 8);
        assert_eq!((cold.prompt, cold.hit, cold.source, cold.tokens, cold.text.as_str()), (300, 0, "miss", 8, "AAAAAAAA"));
        let cache = client.rest(1, 0);
        // Three units: the prompt's first one, which the answer shares, and each one's second.
        assert_eq!(numbers(&cache, ["lookups", "hits", "captures_prompt", "captures_turn", "entries_prompt", "entries_turn", "pages_retained"]), [1, 0, 1, 1, 1, 1, 3], "{cache}");
        eprintln!("after the cold turn: {cache}");

        // The next turn of the conversation goes on behind the answer.
        let turn = client.ask(&format!("{first}{}{}", cold.text, text(100, 1)), 8);
        assert_eq!((turn.prompt, turn.hit, turn.tokens), (408, 307, 8));
        // The same prompt again: all of it is there, with the logits that give its first token.
        let again = client.ask(&first, 8);
        assert_eq!((again.prompt, again.hit, again.tokens, again.text.as_str()), (300, 300, 8, "AAAAAAAA"));
        let cache = client.rest(3, 0);
        // The repeated answer takes the place of the first one, so only the second turn's prompt and answer add a unit each.
        assert_eq!(numbers(&cache, ["lookups", "hits", "exact_hits", "hit_tokens", "captures_prompt", "captures_turn", "entries_prompt", "entries_turn", "pages_retained"]),
            [3, 2, 1, 607, 2, 3, 2, 2, 5], "{cache}");
        eprintln!("after three turns: {cache}");

        // Two at once: one goes on behind the first prompt, the other is new.
        let (warm, new) = (client.send(&format!("{first}{}", text(150, 2)), 24), client.send(&text(200, 3), 24));
        let (warm, new) = (warm.reply(), new.reply());
        assert_eq!((warm.prompt, warm.hit, warm.tokens, new.prompt, new.hit, new.tokens), (450, 300, 24, 200, 0, 24));
        assert!(format!("{}{}", warm.text, new.text).contains('B'), "the two requests shared no step: {} {}", warm.text, new.text);
        let cache = client.rest(5, 0);
        assert_eq!(numbers(&cache, ["hits", "captures_prompt", "captures_turn", "entries_prompt", "entries_turn", "pages_retained"]), [3, 4, 5, 4, 4, 9], "{cache}");
        eprintln!("after two at once: {cache}");

        // A client goes away during the second of three chunks: what was computed stays, and the client that comes back
        // goes on behind it.
        client.leave(&long, 256);
        let cache = client.rest(5, 1);
        assert_eq!(numbers(&cache, ["captures_prompt", "entries_prompt", "pages_retained"]), [5, 5, 11], "{cache}");
        eprintln!("after a client left: {cache}");
        let back = client.ask(&long, 4);
        assert_eq!((back.prompt, back.hit, back.tokens), (700, 512, 4));
        let cache = client.rest(6, 1);
        // The cards had every unit, so nothing but marks came from main memory.
        assert_eq!(numbers(&cache, ["lookups", "hits", "hit_tokens", "partial_hits", "restore_failures", "capture_skips", "promotions", "mark_promotions", "pages_retained"]),
            [7, 4, 607 + 300 + 512, 0, 0, 0, 0, 4, 13], "{cache}");
        eprintln!("at the end: {cache}");
    })?;
    eprintln!("calls: {calls:?}");
    assert_eq!(calls, [
        [vec![(0, 256), (256, 44)], steps(300, 8)].concat(),
        [vec![(307, 101)], steps(408, 8)].concat(),
        steps(300, 8),
        [vec![(300, 150)], steps(450, 24)].concat(),
        [vec![(0, 200)], steps(200, 24)].concat(),
        vec![(0, 256), (256, 256)],
        [vec![(512, 188)], steps(700, 4)].concat(),
    ]);
    Ok(())
}

/// The same with BMS records, on one GPU and on two: a turn goes on inside an open page, the prompt comes back whole, and two
/// requests share steps while their pages fill up.
#[test]
fn requests_go_on_inside_open_pages_of_bms_records() -> Result<()> {
    let first = text(300, 0);
    for (gpus, kv) in [(1, MlaKvLayout::I4m), (2, MlaKvLayout::I4mRopeI8)] {
        let calls = serve_on(Planned { gpus, marks: MARKS, host: HOST, points: None, kv }, 8, |client| {
            let cold = client.ask(&first, 30);
            assert_eq!((cold.prompt, cold.hit, cold.tokens), (300, 0, 30));
            let turn = client.ask(&format!("{first}{}{}", cold.text, text(100, 1)), 8);
            assert_eq!((turn.prompt, turn.hit, turn.tokens), (430, 329, 8));
            let again = client.ask(&first, 8);
            assert_eq!((again.prompt, again.hit, again.tokens), (300, 300, 8));
            let (warm, new) = (client.send(&format!("{first}{}", text(150, 2)), 80), client.send(&text(200, 3), 80));
            let (warm, new) = (warm.reply(), new.reply());
            assert_eq!((warm.prompt, warm.hit, warm.tokens, new.prompt, new.hit, new.tokens), (450, 300, 80, 200, 0, 80));
            let cache = client.rest(5, 0);
            assert_eq!(numbers(&cache, ["hits", "restore_failures", "capture_skips"]), [3, 0, 0], "{cache}");
        })?;
        // The call behind a snapshot begins inside a page, and its first unit ends with it.
        assert_eq!(calls, [[vec![(0, 256), (256, 44)], steps(300, 30)].concat(), [vec![(329, 101)], steps(430, 8)].concat(), steps(300, 8),
            [vec![(300, 150)], steps(450, 80)].concat(), [vec![(0, 200)], steps(200, 80)].concat()], "{kv} on {gpus} GPUs");
    }
    Ok(())
}

/// With one snapshot of each kind on the card, a second prompt takes the place of the first one's. The first one is still
/// in main memory, and the client that repeats it gets all of it back from there.
#[test]
fn a_snapshot_that_the_card_gave_up_comes_back_from_main_memory() -> Result<()> {
    let (first, second) = (text(300, 5), text(300, 6));
    let calls = serve(1, |client| {
        let cold = client.ask(&first, 4);
        assert_eq!((cold.prompt, cold.hit, cold.source), (300, 0, "miss"));
        let other = client.ask(&second, 4);
        assert_eq!((other.prompt, other.hit, other.source), (300, 0, "miss"));
        let cache = client.rest(2, 0);
        assert_eq!(numbers(&cache, ["captures_prompt", "captures_turn", "evictions", "entries_prompt", "entries_turn", "promotions", "pages_retained"]), [2, 2, 2, 1, 1, 0, 3], "{cache}");
        eprintln!("after two prompts: {cache}");
        let back = client.ask(&first, 4);
        assert_eq!((back.prompt, back.hit, back.source, back.text.as_str()), (300, 300, "host", "AAAA"));
        let cache = client.rest(3, 0);
        assert_eq!(numbers(&cache, ["hits", "exact_hits", "host_hits", "device_hits", "promotions", "entries_prompt", "entries_turn", "pages_retained"]), [1, 1, 1, 0, 1, 1, 1, 3], "{cache}");
        eprintln!("after the first one came back: {cache}");
    })?;
    let cold = [vec![(0, 256), (256, 44)], steps(300, 4)].concat();
    assert_eq!(calls, [cold.clone(), cold, steps(300, 4)]);
    Ok(())
}

/// A launch with `--prefix-cache-entries 0`, whose plan has no marks and no main memory for snapshots, on one GPU and on
/// two: the loop serves every request cold, keeps nothing, and has every unit back when it rests.
#[test]
fn a_launch_that_keeps_no_snapshots_serves_every_request_cold() -> Result<()> {
    for gpus in [1, 2] {
        let prompt = text(300, 7);
        let calls = serve_on(Planned { gpus, marks: 0, host: 0, points: None, kv: MlaKvLayout::Fp8 }, 0, |client| {
            for _ in 0..2 {
                let reply = client.ask(&prompt, 4);
                assert_eq!((reply.prompt, reply.hit, reply.source, reply.tokens), (300, 0, "miss", 4), "{gpus} GPUs");
            }
            let (one, other) = (client.send(&prompt, 8), client.send(&text(200, 8), 8));
            let (one, other) = (one.reply(), other.reply());
            assert_eq!((one.prompt, one.hit, one.tokens, other.prompt, other.hit, other.tokens), (300, 0, 8, 200, 0, 8), "{gpus} GPUs");
            let cache = client.rest(4, 0);
            eprintln!("{gpus} GPUs, no snapshots: {cache}");
            assert_eq!(numbers(&cache, ["hits", "captures_prompt", "captures_turn", "entries_prompt", "entries_turn", "pages_retained", "mark_slots", "marks_on_host"]),
                [0; 8], "{gpus} GPUs: {cache}");
        })?;
        let cold = |tokens| [vec![(0, 256), (256, 44)], steps(300, tokens)].concat();
        assert_eq!(calls, [cold(4), cold(4), cold(8), [vec![(0, 200)], steps(200, 8)].concat()], "{gpus} GPUs");
    }
    Ok(())
}

/// Compare with the pinned vendor processor and template, independently of a GPU or a running server.
#[test]
#[ignore = "requires official Ling-3.3 snapshot and the T1 processed image case"]
fn vendor_image_prompt_and_prefix() -> Result<()> {
    use crate::families::ling33::media::StillProcessor;
    use cuteafd_loader_io::media::{decode, ImageProcessor};
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
    let dir = PathBuf::from(std::env::var("CUTEAFD_LING_IMAGE_ORACLE")?);
    let reference: Value = cuteafd_loader_io::read_json_file(&dir.join("image-provisional.json"))?;
    let revision = "dc830a57e4d00d675978946b7a48f33115a6af6c";
    ensure!(root.ends_with(revision));
    let (still, _) = StillProcessor::load(&root, revision, 120, 4096)?;
    let prep = still.preparer();
    let plain = RequestProcessor { still: None, vocab: still.markers().vocabulary, hidden: still.hidden() };
    let processor = RequestProcessor { still: Some(still), vocab: plain.vocab, hidden: plain.hidden };
    let png = std::fs::read(dir.join("4729.png"))?;
    assert_eq!(format!("{:x}", Sha256::digest(&png)), reference["png_sha256"]);
    let image = Arc::new(prep.config().prepare_rgb(decode(&png, Default::default())?, prep.encoder())?);
    let rendered = reference["rendered"].as_str().context("vendor template")?;
    let tokens = cuteafd_loader_io::cached_tokenizer(&root)?.encode_ids(rendered)?;
    let request = || {
        let (mut job, _) = native_request(rendered, 4);
        job.media.push(image.clone());
        job
    };
    let expected: Vec<u32> = serde_json::from_value(reference["tokens"].clone())?;
    assert!(plain.prepare(request(), tokens.clone(), expected.len()).is_err());
    assert!(processor.prepare(request(), tokens.clone(), expected.len() - 1).is_err());
    let (prompt, media, jobs) = processor.prepare(request(), tokens, expected.len())?;
    assert_eq!(prompt.tokens, expected);
    assert_eq!(jobs.len(), 1);
    let start = reference["image_start"].as_u64().unwrap() as usize;
    let end = reference["image_stop"].as_u64().unwrap() as usize;
    assert_eq!(media.spans(), prompt.keys.spans());
    let [span] = media.spans() else { bail!("expected one image"); };
    assert_eq!((span.start, span.len, span.key), (start, end - start, image.key.into()));
    assert_ne!(prompt.keys.tokens()[start..end], expected[start..end]);
    assert_eq!(&prompt.keys.tokens()[end..], &expected[end..]);
    for cut in start..end { assert_eq!(round_frontier(cut, media.spans()), start); }
    assert_eq!(round_frontier(end, media.spans()), end);
    let policy = cuteafd_engine::prefix::PointPolicy { gap: 32, boundaries: 4, per_request: 8 };
    let plan = cuteafd_engine::prefix::plan_media_points(0, expected.len(), 64, &[start + 1, end - 1], 0, 1, policy, media.spans());
    assert!(plan.points.iter().any(|&(_, row)| row == start));
    assert!(plan.points.iter().all(|&(_, row)| row <= start || row >= end));
    let positions = processor.positions(&expected, &prompt.job, &media)?.context("missing coordinates")?;
    let rows = positions.rows(0, expected.len())?;
    let mut hash = Sha256::new();
    for axis in 0..3 {
        for row in rows.chunks_exact(3) { hash.update(i32::try_from(row[axis])?.to_le_bytes()); }
    }
    assert_eq!(format!("{:x}", hash.finalize()), reference["positions_i32_sha256"]);
    for i in (0..expected.len()).step_by(4) { assert_eq!(positions.rows(i, 1)?, rows[i*3..i*3+3]); }
    let text = || native_request("hello", 4).0;
    let ids = cuteafd_loader_io::cached_tokenizer(&root)?.encode_ids("hello")?;
    let (without, _, _) = plain.prepare(text(), ids.clone(), 128)?;
    let (with, media, jobs) = processor.prepare(text(), ids, 128)?;
    assert_eq!(without.tokens, with.tokens);
    assert_eq!(without.keys.tokens(), with.keys.tokens());
    assert!(jobs.is_empty() && processor.positions(&with.tokens, &with.job, &media)?.is_none());
    Ok(())
}

fn tower(delay: usize) -> Encoder {
    let mut encoder = cuteafd_engine::media::FakeEncoder::default();
    encoder.delay_polls = delay;
    Encoder::Fixture(encoder, Arc::new(std::sync::atomic::AtomicBool::new(true)))
}

type Image = Arc<cuteafd_loader_io::media::PreparedImage>;

fn pictures() -> Result<[Image; 2]> { ramps(95, 65) }

fn ramps(width: usize, height: usize) -> Result<[Image; 2]> {
    use cuteafd_loader_io::media::{EncoderId, ImageFamily, ImageProcessor, ProcessorConfig, RgbImage};
    let processor = ProcessorConfig::for_family(ImageFamily::LingStill);
    // Same RGB ramp as loader-io's ling_still_matches_bailingmm2_pil_patch_bytes.
    let ramp = |offset: usize| -> Result<Image> {
        let data = (0..width * height * 3).map(|i| ((i + offset) % 251) as u8).collect();
        Ok(Arc::new(processor.prepare_rgb(RgbImage { width: width as u32, height: height as u32, data }, EncoderId([0; 32]))?))
    };
    let images = [ramp(0)?, ramp(1)?];
    assert_ne!(images[0].key, images[1].key);
    assert_eq!(images[0].tokens, images[1].tokens);
    Ok(images)
}

impl Client<'_> {
    fn picture(&self, prompt: &str, image: &Image) -> Pending {
        let (mut request, events) = native_request(prompt, 4);
        request.media.push(image.clone());
        let source = request.prefix_cache_source.clone();
        self.queue.blocking_send(request).expect("scheduler running");
        Pending { events, source }
    }
}

#[test]
fn stills_restore_before_and_after_the_grid() -> Result<()> {
    let [first, second] = pictures()?;
    let prefix = text(300, 1);
    let prompt = format!("{prefix}[:]{}", text(80, 2));
    let n = prompt.len() + first.tokens - 1;
    let plan = Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 };
    let (calls, counts) = serve_media(plan, 8, tower(0), |c| {
        let cold = c.picture(&prompt, &first).reply();
        assert_eq!((cold.hit, cold.prompt), (0, n));
        let other = c.picture(&prompt, &second).reply();
        assert_eq!((other.hit, other.prompt), (0, n));
        let again = c.picture(&prompt, &first).reply();
        assert_eq!((again.hit, again.prompt), (n, n));
        let before = text(300, 3);
        c.ask(&before, 4);
        let warm = c.picture(&format!("{before}[:]{}", text(80, 2)), &first).reply();
        assert_eq!((warm.hit, warm.prompt), (300, n));
    })?;
    // The embedding cache is disabled. Only the complete prompt hit bypasses encoding.
    assert_eq!(counts, (3, 0));
    assert_eq!(calls[2], steps(n, 4));
    assert_eq!(calls[4][0].0, 300);
    assert!(calls[4].ends_with(&steps(n, 4)));
    Ok(())
}

#[test]
fn a_cancelled_encode_leaves_text_steps_unchanged() -> Result<()> {
    let [image, _] = pictures()?;
    let plain = text(300, 5);
    let off = serve(8, |c| { assert_eq!(c.ask(&plain, 4).text, "AAAA"); })?;
    let plan = Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 };
    let (on, counts) = serve_media(plan, 8, tower(usize::MAX), |c| {
        let pending = c.picture("[:]what", &image);
        // The same loop can serve the text to completion while the encoder is still pending.
        assert_eq!(c.ask(&plain, 4).text, "AAAA");
        drop(pending);
    })?;
    assert_eq!(counts, (1, 1));
    assert_eq!(on, off);
    Ok(())
}

#[test]
fn a_still_crosses_a_prefill_unit_cold_and_after_a_text_restore() -> Result<()> {
    let [image, _] = ramps(640, 512)?;
    assert_eq!(image.tokens, 320);
    let plan = Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 };
    let (calls, counts) = serve_media(plan, 8, tower(0), |c| {
        let prompt = |prefix: &str| format!("{prefix}[:]{}", text(36, 2));
        let cold = c.picture(&prompt(&text(128, 1)), &image).reply();
        assert_eq!((cold.hit, cold.prompt), (0, 486));
        let prefix = text(128, 3);
        c.ask(&prefix, 4);
        let warm = c.picture(&prompt(&prefix), &image).reply();
        assert_eq!((warm.hit, warm.prompt), (128, 486));
    })?;
    assert_eq!(counts, (2, 0));
    // The image occupies [129, 449), so both calls split it across units.
    assert_eq!(calls[0], [vec![(0, 256), (256, 230)], steps(486, 4)].concat());
    assert_eq!(calls[2], [vec![(128, 256), (384, 102)], steps(486, 4)].concat());
    Ok(())
}

#[test]
fn a_turn_continues_after_a_still_only_if_the_image_matches() -> Result<()> {
    let [first, other] = pictures()?;
    let prompt = format!("{}[:]{}", text(300, 1), text(80, 2));
    let turn = format!("{prompt}{}", text(150, 4));
    let plan = Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 };
    let (calls, counts) = serve_media(plan, 8, tower(0), |c| {
        assert_eq!(c.picture(&prompt, &first).reply().prompt, 388);
        let same = c.picture(&turn, &first).reply();
        assert_eq!((same.hit, same.prompt), (388, 538));
        let changed = c.picture(&turn, &other).reply();
        assert_eq!((changed.hit, changed.prompt), (0, 538));
    })?;
    assert_eq!(counts, (2, 0));
    assert_eq!(calls[1], [vec![(388, 150)], steps(538, 4)].concat());
    assert_eq!(calls[2], [vec![(0, 256), (256, 256), (512, 26)], steps(538, 4)].concat());
    Ok(())
}

#[test]
#[ignore = "requires official Ling-3.3 snapshot and FFmpeg COCO pan"]
fn video_pairs_match_clip_positions_and_prefix() -> Result<()> {
    use crate::families::ling33::media::{prepare_clip, StillProcessor};
    use std::path::PathBuf;
    let root = PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
    let revision = "dc830a57e4d00d675978946b7a48f33115a6af6c";
    ensure!(root.ends_with(revision));
    let (still, _) = StillProcessor::load(&root, revision, 120, 4096)?;
    let bytes = std::fs::read(std::env::var("CUTEAFD_LING_VIDEO")?)?;
    let deadline = Instant::now() + Duration::from_secs(60);
    let sample = still.decode_video(bytes.clone(), &still.video_limits(), deadline)?;
    let clip = sample.clip()?;
    let [frames, h, w] = clip.frames_hw;
    if std::env::var_os("CUTEAFD_LING_VIDEO_PORTRAIT").is_some() { ensure!(h > w); }
    ensure!(frames > 32 && frames % 2 == 1);
    let (inside, pairs) = prepare_clip(&still.preparer(), bytes, deadline)?;
    let tokenizer = cuteafd_loader_io::cached_tokenizer(&root)?;
    let template = tokenizer.encode_ids("<|video_start|><|video_pad|><|video_end|>")?;
    let (expected, positions) = still.expand_video(&template, clip.timestamps, [frames,h/16,w/16], 131072)?;
    let text = format!("<|video_start|>{inside}<|video_end|>");
    let ids = tokenizer.encode_ids(&text)?;
    let request = || {
        let (mut job, _) = native_request(&text, 4);
        job.media = pairs.clone();
        job
    };
    assert!(still.prepare(request(), ids.clone(), expected.len()-1).is_err());
    let (prompt, media, jobs) = still.prepare(request(), ids, expected.len())?;
    assert_eq!(prompt.tokens, expected);
    assert_eq!(jobs.len(), frames.div_ceil(2));
    let n = h*w*3;
    for ((chunk, job), span) in clip.rgb.chunks(2*n).zip(&jobs).zip(media.spans()) {
        job.validate()?;
        let (grid, pixels) = job.image_input()?;
        assert_eq!(grid, [2, (h/16) as u32, (w/16) as u32]);
        assert_eq!(&pixels[..chunk.len()], chunk);
        assert_eq!(&pixels[n..], &chunk[chunk.len()-n..]);
        assert_eq!(round_frontier(span.start+1, media.spans()), span.start);
        assert_ne!(prompt.keys.tokens()[span.start], expected[span.start]);
    }
    // Exercise both ways into active decode. The encoder inputs must survive
    // a stale prefix, but never remain charged through the answer.
    use cuteafd_engine::media::{EmbeddingCache, FakeEncoder, MediaPoll, MediaWaiter};
    let pixels = pairs.iter().map(|p| Arc::downgrade(&p.rgb8)).collect::<Vec<_>>();
    drop(pairs);
    let mut queue = MediaAdmission::new(EmbeddingCache::new(512 << 20), FakeEncoder::default(), 1);
    queue.set_encode_limits(16, usize::MAX);
    queue.set_temporal_limit(256);
    let resume = if h > w { expected.len() } else { 0 };
    let waiter = MediaWaiter::new(prompt, media, jobs, resume)?;
    queue.enqueue(waiter).map_err(|(_, error)| error)?;
    let MediaPoll::Ready(ready) = queue.poll(|_| false) else { anyhow::bail!("clip not ready") };
    assert_eq!(queue.encoder().submitted == 0, resume > 0);
    let (prompt, media) = ready.reconcile(resume).ok().expect("prefix unchanged").into_parts();
    assert!(pixels.iter().all(|weak| weak.upgrade().is_none()));
    assert_eq!(still.positions(&expected, &prompt.job, &media)?.rows(0, expected.len())?,
        positions.rows(0, expected.len())?);
    Ok(())
}

/// Two GPUs, whose vocabulary has room for the control token, and the marks that the plan gives eight snapshots of each
/// kind: two in flight with main memory, and without it one for every snapshot and two more.
fn shared(host: u64, points: Option<PointBoundaries>) -> Planned {
    let marks = cuteafd_core::prefix::mark_slots_with_host(4, 8, 1, u64::MAX, host > 0) as usize;
    Planned { gpus: 2, marks, host, points, kv: MlaKvLayout::Fp8 }
}

/// The prefill calls of `rows` rows from row `from` on, in units, and what is left in a last call.
fn prefill(from: usize, rows: usize) -> Vec<(usize, usize)> { (from..from + rows).step_by(256).map(|start| (start, 256.min(from + rows - start))).collect() }

/// Tools and a system prompt of 1,101 tokens, which ends off every unit, page and index block. A new conversation behind
/// it goes on at the first user message when `--prefix-point-boundaries` asks for the snapshot there: the prefill is cut
/// at that row, the snapshot is accepted, and the conversation that restores it runs the same calls behind it as the one
/// that computed it. With main memory for snapshots and without. Off unless asked for, and nothing for a short system
/// part.
///
/// With this family's images: [`a_new_conversation_with_an_image_goes_on_at_the_first_user_message`] and the two tests behind it.
#[test]
fn a_new_conversation_goes_on_at_the_first_user_message() -> Result<()> {
    const SYSTEM: usize = 1101;
    let conversation = |system: usize, salt: usize| format!("{}{USER}{}", text(system, 9), text(200, salt));
    let prompt = SYSTEM + USER.len() + 200;
    for host in [HOST, 0] {
        for points in [PointBoundaries::Auto, PointBoundaries::Last(1)] {
            let calls = serve_on(shared(host, Some(points)), 8, |client| {
                let first = client.ask(&conversation(SYSTEM, 1), 4);
                assert_eq!((first.prompt, first.hit, first.source), (prompt, 0, "miss"), "{points:?}, host {host}");
                let cache = client.rest(1, 0);
                eprintln!("{points:?}, host {host}, after the first conversation: {cache}");
                let other = client.ask(&conversation(SYSTEM, 2), 4);
                assert_eq!((other.prompt, other.hit, other.source), (prompt, SYSTEM, if host > 0 { "host" } else { "device" }), "{points:?}, host {host}");
                let again = client.ask(&conversation(SYSTEM, 1), 4);
                assert_eq!((again.prompt, again.hit), (prompt, prompt), "{points:?}, host {host}");
                let cache = client.rest(3, 0);
                eprintln!("{points:?}, host {host}, after three: {cache}");
                assert_eq!(numbers(&cache, ["lookups", "hits", "exact_hits", "hit_tokens", "restore_failures", "capture_skips", "marks_dropped"]),
                    [3, 2, 1, (SYSTEM + prompt) as u64, 0, 0, 0], "{points:?}, host {host}: {cache}");
            })?;
            eprintln!("{points:?}, host {host}, calls: {calls:?}");
            // The units are counted anew behind the cut, so both conversations run the same calls there.
            let behind = [prefill(SYSTEM, prompt - SYSTEM), steps(prompt, 4)].concat();
            assert_eq!(calls, [[prefill(0, SYSTEM), behind.clone()].concat(), behind, steps(prompt, 4)], "{points:?}, host {host}");
        }
    }
    // Not asked for, switched off, or a system part under 1,024 tokens: the prompt is one stretch, and another conversation
    // shares nothing with it, because a request goes on only where a snapshot ends.
    for (points, system) in [(None, SYSTEM), (Some(PointBoundaries::Last(0)), SYSTEM), (Some(PointBoundaries::Auto), 1000)] {
        let prompt = system + USER.len() + 200;
        let calls = serve_on(shared(HOST, points), 8, |client| {
            for salt in [1, 2] {
                let reply = client.ask(&conversation(system, salt), 4);
                assert_eq!((reply.prompt, reply.hit, reply.source), (prompt, 0, "miss"), "{points:?}, {system} tokens");
            }
            let cache = client.rest(2, 0);
            assert_eq!(numbers(&cache, ["hits", "captures_prompt", "captures_turn"]), [0, 2, 2], "{points:?}, {system} tokens: {cache}");
        })?;
        let cold = [prefill(0, prompt), steps(prompt, 4)].concat();
        assert_eq!(calls, [cold.clone(), cold], "{points:?}, {system} tokens");
    }
    Ok(())
}

/// With a number, the last messages get a snapshot each as well: a request that leaves a conversation at the start of
/// one of its last two messages goes on there, and one that leaves it earlier at the first user message. Every such
/// snapshot is an entry of the prompts' and has a mark, with main memory and without.
///
/// The units are counted anew behind the first user message only. A request that goes on at a later message runs its
/// rows in other calls than the conversation that computed them: 102 rows in one call, where the cold run had 3 and 99.
#[test]
fn a_request_goes_on_at_the_start_of_one_of_the_last_messages() -> Result<()> {
    let (system, question, answer) = (text(1101, 9), text(150, 1), text(99, 2));
    // The first user message at row 1,101, the answer at 1,253, the second question at 1,354.
    let turns = |question: &str, answer: &str, next: &str| format!("{system}{USER}{question}|!{answer}{USER}{next}");
    let (first, reply, second, end) = (1101, 1253, 1354, 1456);
    for host in [HOST, 0] {
        let planned = shared(host, Some(PointBoundaries::Last(2)));
        let marks = planned.marks as u64;
        let calls = serve_on(planned, 8, |client| {
            let whole = client.ask(&turns(&question, &answer, &text(100, 3)), 4);
            assert_eq!((whole.prompt, whole.hit), (end, 0), "host {host}");
            let cache = client.rest(1, 0);
            // Three in front of messages and the prompt's own, then the answer's.
            assert_eq!(numbers(&cache, ["captures_prompt", "captures_turn", "entries_prompt", "entries_turn"]), [4, 1, 4, 1], "host {host}: {cache}");
            for (prompt, hit) in [(turns(&question, &answer, &text(100, 4)), second), (turns(&question, &text(99, 5), &text(100, 3)), reply),
                (turns(&text(150, 6), &answer, &text(100, 3)), first)] {
                let reply = client.ask(&prompt, 4);
                assert_eq!((reply.prompt, reply.hit, reply.source), (end, hit, if host > 0 { "host" } else { "device" }), "host {host}");
            }
            let cache = client.rest(4, 0);
            eprintln!("host {host}, after four: {cache}");
            assert_eq!(numbers(&cache, ["hits", "hit_tokens", "restore_failures", "capture_skips", "marks_dropped", "marks_lost", "mark_slots"]),
                [3, (first + reply + second) as u64, 0, 0, 0, 0, marks], "host {host}: {cache}");
            // The eight entries of the prompts are full, two older ones made room, and every snapshot has its mark.
            let [prompts, answers, evicted, on_cards, in_memory] = numbers(&cache, ["entries_prompt", "entries_turn", "evictions", "marks_in_use", "marks_on_host"]);
            assert_eq!((prompts, answers, evicted), (8, 4, 2), "host {host}: {cache}");
            assert_eq!(if host > 0 { in_memory } else { on_cards }, prompts + answers, "host {host}: {cache}");
            assert!(on_cards <= marks, "host {host}: {cache}");
        })?;
        eprintln!("host {host}, calls: {calls:?}");
        let cold = [vec![(first, reply - first), (reply, second - reply), (second, first + 256 - second), (first + 256, end - first - 256)], steps(end, 4)].concat();
        assert_eq!(calls, [[prefill(0, first), cold.clone()].concat(), [vec![(second, end - second)], steps(end, 4)].concat(),
            [vec![(reply, second - reply), (second, end - second)], steps(end, 4)].concat(), cold], "host {host}");
    }
    Ok(())
}

/// The same with an image in the first user message, with main memory for snapshots and without. Another conversation
/// behind the same tools and system prompt goes on at the first user message, whatever its image is, and runs the rows of
/// the image behind the snapshot at their places in the grid ([`Rows`] compares every row of every call). Behind the first
/// user message two conversations share nothing unless image and text are the same: another image under the same text
/// goes on at the first user message and no further.
#[test]
fn a_new_conversation_with_an_image_goes_on_at_the_first_user_message() -> Result<()> {
    const SYSTEM: usize = 1101;
    let [first, second] = pictures()?;
    let conversation = |salt: usize| format!("{}{USER}[:]{}", text(SYSTEM, 9), text(200, salt));
    // The markers are a row each, and the image has its rows between them.
    let prompt = SYSTEM + USER.len() + 2 + first.tokens + 200;
    for host in [HOST, 0] {
        let from = if host > 0 { "host" } else { "device" };
        let (calls, encoded) = serve_media(shared(host, Some(PointBoundaries::Auto)), 8, tower(0), |client| {
            let cold = client.picture(&conversation(1), &first).reply();
            assert_eq!((cold.prompt, cold.hit, cold.source), (prompt, 0, "miss"), "host {host}");
            let other = client.picture(&conversation(2), &first).reply();
            assert_eq!((other.prompt, other.hit, other.source), (prompt, SYSTEM, from), "host {host}");
            let changed = client.picture(&conversation(1), &second).reply();
            assert_eq!((changed.prompt, changed.hit, changed.source), (prompt, SYSTEM, from), "host {host}");
            let again = client.picture(&conversation(1), &first).reply();
            assert_eq!((again.prompt, again.hit), (prompt, prompt), "host {host}");
            // A conversation without an image shares the same start.
            let plain = client.ask(&format!("{}{USER}{}", text(SYSTEM, 9), text(200, 1)), 4);
            assert_eq!((plain.prompt, plain.hit, plain.source), (SYSTEM + USER.len() + 200, SYSTEM, from), "host {host}");
            let cache = client.rest(5, 0);
            eprintln!("host {host}, after five: {cache}");
            assert_eq!(numbers(&cache, ["lookups", "hits", "exact_hits", "hit_tokens", "restore_failures", "capture_skips", "marks_dropped"]),
                [5, 4, 1, (3 * SYSTEM + prompt) as u64, 0, 0, 0], "host {host}: {cache}");
        })?;
        eprintln!("host {host}, calls: {calls:?}");
        // Only the prompt that was there in full needed no image encoded.
        assert_eq!(encoded, (3, 0), "host {host}");
        let behind = [prefill(SYSTEM, prompt - SYSTEM), steps(prompt, 4)].concat();
        let plain = SYSTEM + USER.len() + 200;
        assert_eq!(calls, [[prefill(0, SYSTEM), behind.clone()].concat(), behind.clone(), behind, steps(prompt, 4),
            [prefill(SYSTEM, plain - SYSTEM), steps(plain, 4)].concat()], "host {host}");
    }
    Ok(())
}

/// An image in front of the first user message, in the part that conversations share. The snapshot at the first user message
/// has the image in it: a conversation with the same image goes on there, and its rows behind the image are at the places
/// that follow the grid. One with another image at that place shares nothing, although every token is the same.
#[test]
fn a_shared_start_behind_an_image_is_shared_only_with_that_image() -> Result<()> {
    let [first, second] = pictures()?;
    let conversation = |salt: usize| format!("{}[:]{}{USER}{}", text(800, 9), text(300, 8), text(200, salt));
    let system = 800 + 2 + first.tokens + 300;
    let prompt = system + USER.len() + 200;
    for host in [HOST, 0] {
        let from = if host > 0 { "host" } else { "device" };
        let (calls, encoded) = serve_media(shared(host, Some(PointBoundaries::Auto)), 8, tower(0), |client| {
            let cold = client.picture(&conversation(1), &first).reply();
            assert_eq!((cold.prompt, cold.hit, cold.source), (prompt, 0, "miss"), "host {host}");
            let other = client.picture(&conversation(2), &first).reply();
            assert_eq!((other.prompt, other.hit, other.source), (prompt, system, from), "host {host}");
            let changed = client.picture(&conversation(3), &second).reply();
            assert_eq!((changed.prompt, changed.hit, changed.source), (prompt, 0, "miss"), "host {host}");
            // The second image has its own start by now.
            let its_own = client.picture(&conversation(4), &second).reply();
            assert_eq!((its_own.prompt, its_own.hit, its_own.source), (prompt, system, from), "host {host}");
            let cache = client.rest(4, 0);
            eprintln!("host {host}, after four: {cache}");
            assert_eq!(numbers(&cache, ["lookups", "hits", "hit_tokens", "restore_failures", "capture_skips", "marks_dropped"]),
                [4, 2, 2 * system as u64, 0, 0, 0], "host {host}: {cache}");
        })?;
        eprintln!("host {host}, calls: {calls:?}");
        // Where the snapshot has the image, nothing is encoded again.
        assert_eq!(encoded, (2, 0), "host {host}");
        let behind = [prefill(system, prompt - system), steps(prompt, 4)].concat();
        let cold = [prefill(0, system), behind.clone()].concat();
        assert_eq!(calls, [cold.clone(), behind.clone(), cold, behind], "host {host}");
    }
    Ok(())
}

/// No snapshot ends inside an image. A client goes away while the first unit of its prompt is computed, which ends in
/// the middle of an image of 320 rows: nothing is kept, and the client that comes back computes all of it. (The 129 rows
/// in front of the image could be kept; the loop skips the capture instead.) A client that goes away one unit later,
/// behind the image, leaves a snapshot with the image in it, and the one that comes back goes on there, at the places
/// that follow the grid.
#[test]
fn a_client_that_leaves_inside_an_image_leaves_no_snapshot() -> Result<()> {
    let [image, _] = ramps(640, 512)?;
    assert_eq!(image.tokens, 320);
    // The opening marker is row 128, the image is rows 129 to 448, and the units end at rows 256 and 512.
    let (inside, behind, rows) = (format!("{}[:]{}", text(128, 1), text(300, 2)), format!("{}[:]{}", text(128, 5), text(300, 6)), 128 + 2 + 320 + 300);
    let plan = Planned { gpus: 1, marks: MARKS, host: HOST, points: None, kv: MlaKvLayout::Fp8 };
    let (calls, _) = serve_media(plan, 8, tower(0), |client| {
        let leave = |prompt: &str, at: usize| {
            let (mut request, events) = native_request(prompt, 4);
            request.media.push(image.clone());
            *client.leaving.lock().unwrap() = Some((at, events));
            client.queue.blocking_send(request).expect("the scheduler runs");
        };
        // At rest once the cache has looked up `lookups` requests: before that the loop has not seen the one that leaves.
        let rest = |lookups: u64, requests: u64, parked: u64| loop {
            let cache = client.rest(requests, parked);
            if cache["lookups"] == lookups { break cache; }
            std::thread::yield_now();
        };
        leave(&inside, 0);
        let cache = rest(1, 0, 0);
        eprintln!("after the client left inside the image: {cache}");
        assert_eq!(numbers(&cache, ["capture_skips", "captures_prompt", "pages_retained"]), [1, 0, 0], "{cache}");
        let back = client.picture(&inside, &image).reply();
        assert_eq!((back.prompt, back.hit), (rows, 0));
        leave(&behind, 256);
        let cache = rest(3, 1, 1);
        eprintln!("after the client left behind the image: {cache}");
        let back = client.picture(&behind, &image).reply();
        assert_eq!((back.prompt, back.hit), (rows, 512));
        let cache = client.rest(2, 1);
        assert_eq!(numbers(&cache, ["restore_failures", "capture_skips"]), [0, 1], "{cache}");
    })?;
    eprintln!("calls: {calls:?}");
    let cold = [prefill(0, rows), steps(rows, 4)].concat();
    assert_eq!((calls[0][0], &calls[1], calls[2][0]), ((0, 256), &cold, (0, 256)));
    assert_eq!(calls[3], [vec![(512, rows - 512)], steps(rows, 4)].concat());
    Ok(())
}
