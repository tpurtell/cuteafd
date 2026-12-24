//! Requests with images on the way that the scheduler takes them, without a card: expansion, tower, prefix cache, prefill
//! units and decode steps are the real ones. For every row it is checked what the engine reads: the token or the
//! tower's row, and the position on each axis.
use super::{
    backend::{Media, Rowset},
    media::Vision,
    prefill::{self, Limits, Runner},
    prefix::Placement,
    schedule::Schedule,
    tables::{Layout, Span, StepTables},
    window::WindowPool,
};
use crate::shared::{
    prefill_pipeline::{FfnRoute, Unit},
    prefix::HostCopyEngine,
    qwen::{scheduler::Prompt, Encoder},
    vision::{glm54::Glm54Images, still::Ready},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{media::ImagePixels, ImageKey, KvRecords, MediaSpan, PrefixIdentity};
use cuteafd_engine::{
    media::{EncodeJob, FakeEncoder, MediaPoll, MediaWaiter, RequestMedia},
    prefix::{After, BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, SnapshotKind, TailCopy},
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_glm54::families::glm54::{testing, window::PAGE_ROWS, GlmLoopConfig, LayerPlan, WindowPages};
use cuteafd_loader_io::media::{rope::{ImageSpan, RopePositions}, EncoderId, ImageGrid, PreparedImage, PreprocessId};
use std::{collections::{BTreeMap, HashMap}, ops::Range, sync::Arc};

const BEGIN: u32 = 154830;
const IMAGE: u32 = 154854;
const END: u32 = 154831;
/// BF16 values per row, instead of 6144.
const HIDDEN: usize = 16;
const LIMITS: Limits = Limits { rows: 128, waves: 2, logit_rows: 64 };
const PAGES: usize = 64;

/// An image of `h` x `w` tokens. The tower is a stand-in, so its pixels are empty and `id` tells it apart.
fn picture(id: u8, h: u32, w: u32) -> Arc<PreparedImage> {
    let (width, height) = (28 * w, 28 * h);
    Arc::new(PreparedImage { key: ImageKey([id; 32]), encoder: EncoderId([1; 32]), processor: PreprocessId([2; 32]), grid: ImageGrid { t: 1, h: 2 * h, w: 2 * w },
        rgb8: vec![0; (3 * width * height) as usize].into(), pixels: ImagePixels::full(width, height), tokens: (h * w) as usize })
}

fn request(media: &[Arc<PreparedImage>]) -> NativeRequest {
    NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(),
        finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(), media: media.to_vec(),
        audio: Vec::new(), max_tokens: 8, sampling: Default::default(), stop_token_ids: Vec::new(), events: tokio::sync::mpsc::unbounded_channel().0,
        usage: None, probe: None }
}

fn images() -> Glm54Images {
    let mut config = testing::config();
    config["vision_config"]["out_hidden_size"] = HIDDEN.into();
    Glm54Images::from_config(&config, 154880).unwrap()
}

/// What the engine reads for a row: the bytes that stand for its embedding, and T, H, W.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Row { input: Vec<u8>, at: [i32; 3] }

/// The rows of a prompt and of the text generated after it as `get_rope_index` of the reference counts them: text takes
/// the next position on all axes, an image starts there, and the text behind it follows its larger side.
fn reference(tokens: &[u32], pictures: &[Arc<PreparedImage>]) -> Vec<Row> {
    let (mut rows, mut next, mut pictures) = (Vec::new(), 0, pictures.iter());
    for &token in tokens {
        if token != IMAGE {
            rows.push(Row { input: token.to_le_bytes().to_vec(), at: [next; 3] });
            next += 1;
            continue;
        }
        let picture = pictures.next().unwrap();
        let (h, w) = (picture.grid.h / 2, picture.grid.w / 2);
        let job = EncodeJob::image(picture.key, [1, 2 * h, 2 * w], picture.rgb8.clone(), picture.tokens, HIDDEN);
        let features = FakeEncoder::features(&job).unwrap();
        for (n, input) in features.chunks_exact(2 * HIDDEN).enumerate() {
            let (row, column) = (n as i32 / w as i32, n as i32 % w as i32);
            rows.push(Row { input: input.to_vec(), at: [next, next + row, next + column] });
        }
        next += h.max(w) as i32;
    }
    rows
}

/// The snapshots of the prefix cache by number: the lengths they were taken at.
#[derive(Default)]
struct Snapshots(std::cell::RefCell<HashMap<u32, usize>>);

impl PrefixFamily for Snapshots {
    type Placement = Placement;
    /// As [`super::prefix::Prefix`] has it: a request goes on only where a snapshot was taken.
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { page_rows: PAGE_ROWS, pages: PAGES, page_bytes: 64, mark_bytes: 64, draft_bytes: 0, draft_page_bytes: 0, rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform, open_page: cuteafd_core::prefix::OpenPageRows::of(false, false) }
    }
    fn record_format(&self) -> PrefixIdentity {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        PrefixIdentity::new("glm54_media_test", KvRecords::Mla { layout: cfg.kv_cache, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_head_dim })
    }
    fn capture_reach(&self) -> usize { 0 }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> { placement.pages.extend_from_slice(pages); Ok(()) }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        assert_eq!(placement.len, len);
        self.0.borrow_mut().insert(mark.0, len);
        Ok(())
    }
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        assert_eq!(mark.map_or(0, |mark| self.0.borrow()[&mark.0]), len);
        placement.len = len;
        Ok(())
    }
    fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
    fn drain(&self) -> Result<(), BoxError> { Ok(()) }
    fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
    fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
}

/// Collects what the units of a prefill call would upload.
struct Recorder<'r> { layout: &'r Layout, set: &'r Rowset<'r>, rows: &'r mut BTreeMap<usize, Row>, units: &'r mut Vec<Range<usize>> }

/// The rows of a step by position, each with the token or the tower's row that `job` puts there.
fn collect(tables: &StepTables, job: &super::host::Job, rows: &mut BTreeMap<usize, Row>) -> Result<()> {
    ensure!(job.tokens.len() == tables.live, "{} tokens for {} rows", job.tokens.len(), tables.live);
    let mut inputs = job.tokens.iter().map(|token| token.to_le_bytes().to_vec()).collect::<Vec<_>>();
    ensure!(job.media.features.len() == job.media.indices.len() * 2 * HIDDEN, "features of {} rows", job.media.indices.len());
    for (&row, features) in job.media.indices.iter().zip(job.media.features.chunks_exact(2 * HIDDEN)) { inputs[row as usize] = features.to_vec(); }
    for (n, input) in inputs.into_iter().enumerate() {
        let row = Row { input, at: tables.rope_positions[3 * n..][..3].try_into()? };
        ensure!(rows.insert(tables.positions[n] as usize, row).is_none(), "row {} runs twice", tables.positions[n]);
    }
    Ok(())
}

impl Runner for Recorder<'_> {
    type Frame = ();
    fn route(&self, _: usize) -> FfnRoute { FfnRoute::Local }
    fn begin(&mut self, unit: &Unit, window: &WindowPool, spans: &[Span<'_>]) -> Result<()> {
        self.units.push(spans[0].start..spans[0].start + spans[0].rows);
        collect(&StepTables::prefill(self.layout, window, spans)?, &self.set.job(unit, false)?, self.rows)
    }
    fn run(&mut self, _: &Unit, (): &mut (), _: Range<usize>) -> Result<()> { Ok(()) }
    fn finish(&mut self, _: &Unit, (): ()) -> Result<()> { Ok(()) }
}

struct Server<M> {
    images: M,
    vision: Vision,
    cache: PrefixCache<HostCopyEngine<'static>>,
    family: Snapshots,
    schedule: Schedule,
    layout: Layout,
    window: WindowPool,
}

/// A request that has run: where it went on, the images that the tower had to encode for it, and its rows from there on.
struct Served { resume: usize, encoded: usize, tokens: Vec<u32>, rows: BTreeMap<usize, Row>, units: Vec<Range<usize>>, captured: Vec<bool> }

impl<M: Media> Server<M> {
    /// The cache keeps no features, so that every image a request needs is encoded again.
    fn new(images: M) -> Self {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let encoder = Encoder::Fixture(FakeEncoder::default(), Arc::new(true.into()));
        let geometry = WindowPages::new(&cfg, 1);
        let layout = Layout { history_pages: PAGES, context: 2048, topk: 2048, decode_rows: 64 };
        let family = Snapshots::default();
        let config = PrefixConfig { entries: 16, mark_slots: 16, keep_logits: false, min_tokens: 1 };
        Self { images, vision: Vision::new(self::images(), Ready { push: Default::default(), encoder, preparer: None, cache_bytes: 0 }),
            cache: PrefixCache::new(family.layout(), config, None).unwrap(), family, schedule: Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]),
            window: WindowPool::new(geometry, 1, layout.first_window_page(), geometry.pool_pages(1, LIMITS.rows * LIMITS.waves)).unwrap(), layout }
    }

    fn submitted(&self) -> usize {
        let Encoder::Fixture(encoder, _) = self.vision.admission.encoder() else { unreachable!() };
        encoder.submitted
    }

    /// Runs a request in the scheduler's order, with a prefill call up to each of `ends`, a snapshot after it, and one
    /// decode step of three rows behind the prompt.
    fn serve(&mut self, pictures: &[Arc<PreparedImage>], tokens: Vec<u32>, ends: &[usize]) -> Result<Served> {
        let before = self.submitted();
        let (prompt, media, jobs) = self.images.prepare(request(pictures), tokens, self.layout.context)?;
        let resume = self.cache.peek_media(prompt.keys.tokens(), prompt.keys.spans(), true);
        self.vision.admission.enqueue(MediaWaiter::new(prompt, media, jobs, resume)?).map_err(|(_, error)| error)?;
        let ready = loop {
            match self.vision.admission.poll(|_| false) {
                MediaPoll::Ready(ready) => break ready,
                MediaPoll::Pending => {}
                other => anyhow::bail!("the images are not ready: {}", matches!(other, MediaPoll::Empty)),
            }
        };
        let rope = self.images.rope(&ready.job().tokens, &ready.job().job, ready.media())?;
        let len = ready.job().tokens.len();
        let admitted = self.cache.admit_media(&self.family, ready.job().keys.tokens(), ready.job().keys.spans(), len + 64, true,
            |pages| Placement { pages, ..Default::default() })?;
        let resume = admitted.resume;
        let ready = ready.reconcile(resume).ok().context("an image is missing")?;
        let (Prompt { tokens, keys, .. }, media) = ready.into_parts();
        let mut placement = admitted.placement;
        (placement.rope, placement.media) = (rope, Some(media));
        self.window.release(0)?;
        self.window.restore(0, resume)?;

        let (mut rows, mut units, mut captured) = (BTreeMap::new(), Vec::new(), Vec::new());
        for end in ends.iter().copied().filter(|&end| end > resume).chain([len]) {
            let start = placement.len;
            let set = Rowset { tokens: tokens[start..end].to_vec(), parts: vec![(0..end - start, start, placement.media.as_ref())], logit_rows: 1, taps: Vec::new() };
            let spans = [Span { slot: 0, pages: &placement.pages, start, rows: end - start, rope: &placement.rope }];
            prefill::run(&mut Recorder { layout: &self.layout, set: &set, rows: &mut rows, units: &mut units }, &self.schedule, &mut self.window, &spans, &LIMITS, 1)?;
            placement.len = end;
            captured.push(self.cache.capture_media(&self.family, SnapshotKind::Prompt, &keys.tokens()[..end], keys.spans(), &placement, After::default())?);
        }
        let new = [901, 902, 903];
        self.window.reserve(0, len, new.len())?;
        let set = Rowset { tokens: new.to_vec(), parts: vec![(0..new.len(), len, placement.media.as_ref())], logit_rows: new.len(), taps: Vec::new() };
        let spans = [Span { slot: 0, pages: &placement.pages, start: len, rows: new.len(), rope: &placement.rope }];
        collect(&StepTables::decode(&self.layout, &self.window, &spans, new.len(), 0)?, &set.job(&Unit::single(0..new.len(), 106), true)?, &mut rows)?;
        self.cache.release(&self.family, &placement.pages)?;
        Ok(Served { resume, encoded: self.submitted() - before, tokens, rows, units, captured })
    }
}

/// Two images of 5 x 9 and 12 x 7 tokens in text, and the prompt behind the expansion: 100 rows of text, begin, 101..146,
/// end, 43 rows of text, begin, 191..275, end, 300 rows of text.
fn conversation() -> (Vec<Arc<PreparedImage>>, Vec<u32>) {
    let tokens = [&(1000..1100).collect::<Vec<u32>>()[..], &[BEGIN, IMAGE, END], &(2000..2043).collect::<Vec<u32>>(), &[BEGIN, IMAGE, END],
        &(3000..3300).collect::<Vec<u32>>()].concat();
    (vec![picture(1, 5, 9), picture(2, 12, 7)], tokens)
}
const FIRST: Range<usize> = 101..146;
const SECOND: Range<usize> = 191..275;
const LEN: usize = 576;

/// Whether every row from where the request went on is the reference's.
fn check(served: &Served, pictures: &[Arc<PreparedImage>], tokens: &[u32]) -> Result<()> {
    let expected = reference(&[tokens, &[901, 902, 903]].concat(), pictures);
    ensure!(served.tokens.len() + 3 == expected.len(), "a prompt of {} rows", served.tokens.len());
    ensure!(served.rows.keys().copied().eq(served.resume..expected.len()), "rows are missing");
    for (&position, row) in &served.rows {
        ensure!(row.at == expected[position].at, "row {position} is at {:?} instead of {:?}", row.at, expected[position].at);
        ensure!(row.input == expected[position].input, "row {position} reads something else");
    }
    Ok(())
}

/// A request without a hit, one that goes on in the text between its images, and one that stopped in the second image.
fn conversation_runs(images: impl Media) -> Result<()> {
    let (pictures, tokens) = conversation();
    let mut server = Server::new(images);
    let cold = server.serve(&pictures, tokens.clone(), &[170, 230])?;
    check(&cold, &pictures, &tokens).context("cold")?;
    ensure!(cold.tokens.len() == LEN && (cold.resume, cold.encoded) == (0, 2));
    // The first image lies across two units, the second one across two calls.
    ensure!(cold.units.iter().any(|unit| unit.end > FIRST.start && unit.end < FIRST.end), "no unit ends inside an image: {:?}", cold.units);
    ensure!(230 > SECOND.start && 230 < SECOND.end);
    // Inside an image there is no snapshot.
    ensure!(cold.captured == [true, false, true], "{:?}", cold.captured);

    // Another end of the text, so that only the snapshot in the text between the images fits.
    let mut other = tokens.clone();
    *other.last_mut().unwrap() += 1;
    let warm = server.serve(&pictures, other.clone(), &[])?;
    check(&warm, &pictures, &other).context("after a hit in the text")?;
    ensure!((warm.resume, warm.encoded) == (170, 1), "went on at {} with {} images", warm.resume, warm.encoded);

    // The second image is another one of the same size: what was read of it is no part of the hit.
    let changed = vec![pictures[0].clone(), picture(3, 12, 7)];
    let warm = server.serve(&changed, tokens.clone(), &[])?;
    check(&warm, &changed, &tokens).context("with another second image")?;
    ensure!((warm.resume, warm.encoded) == (170, 1), "went on at {} with {} images", warm.resume, warm.encoded);
    let changed = vec![picture(4, 5, 9), pictures[1].clone()];
    let warm = server.serve(&changed, tokens.clone(), &[])?;
    check(&warm, &changed, &tokens).context("with another first image")?;
    ensure!((warm.resume, warm.encoded) == (0, 2), "went on at {} with {} images", warm.resume, warm.encoded);
    Ok(())
}

#[test]
fn a_conversation_with_two_images_reads_the_rows_of_the_reference() { conversation_runs(images()).unwrap(); }

/// A client that leaves while an image is read: the next request reads all of that image again.
#[test]
fn a_request_that_stopped_inside_an_image_starts_before_it() {
    let (pictures, tokens) = conversation();
    for (stop, resume, encoded) in [(SECOND.start, SECOND.start, 1), (SECOND.start + 1, 0, 2), (230, 0, 2), (SECOND.end - 1, 0, 2), (SECOND.end, SECOND.end, 0)] {
        let mut server = Server::new(images());
        let first = server.serve(&pictures, tokens.clone(), &[stop]).unwrap();
        assert_eq!(first.captured[0], stop == resume, "stop at {stop}");
        let mut other = tokens.clone();
        *other.last_mut().unwrap() += 1;
        let next = server.serve(&pictures, other.clone(), &[]).unwrap();
        assert_eq!((next.resume, next.encoded), (resume, encoded), "stop at {stop}");
        check(&next, &pictures, &other).unwrap();
    }
}

#[test]
fn text_alone_needs_no_tower() {
    let tokens = (1000..1400).collect::<Vec<u32>>();
    let mut server = Server::new(images());
    let served = server.serve(&[], tokens.clone(), &[200]).unwrap();
    check(&served, &[], &tokens).unwrap();
    assert_eq!(served.encoded, 0);
    assert!(served.rows.iter().all(|(&position, row)| row.at == [position as i32; 3]));
}

/// As many images as a request may have, each of the largest size.
#[test]
fn a_request_may_have_sixteen_of_the_largest_images() {
    let largest = picture(0, 80, 100);
    let pictures = (0..16).map(|id| Arc::new(PreparedImage { key: ImageKey([id; 32]), ..largest.as_ref().clone() })).collect::<Vec<_>>();
    let tokens = [BEGIN, IMAGE, END].repeat(16);
    let (prompt, media, jobs) = images().prepare(request(&pictures), tokens, 1 << 20).unwrap();
    assert_eq!(jobs.iter().map(|job| job.tokens).sum::<usize>(), 128_000);
    let mut vision = Server::new(images()).vision;
    if let Err((_, error)) = vision.admission.enqueue(MediaWaiter::new(prompt, media, jobs, 0).unwrap()) { panic!("{error}"); }
}

/// The same with H and W swapped in the positions.
struct Swapped(Glm54Images);
impl Media for Swapped {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> { Media::prepare(&self.0, job, tokens, context) }
    fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        let spans = media.spans().iter().zip(&job.media).map(|(span, image)| ImageSpan { start: span.start, grid: [1, image.grid.w as usize, image.grid.h as usize] });
        Ok(RopePositions::new(tokens, &spans.collect::<Vec<_>>(), IMAGE, 2)?)
    }
}

/// The same with the rows of every image one place too late.
struct Late(Glm54Images);
impl Media for Late {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let (prompt, media, jobs) = Media::prepare(&self.0, job, tokens, context)?;
        let spans = media.spans().iter().map(|span| MediaSpan { start: span.start + 1, ..*span }).collect();
        Ok((prompt, RequestMedia::new(spans, HIDDEN, media.prompt_len())?, jobs))
    }
    fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        let spans = media.spans().iter().map(|span| MediaSpan { start: span.start - 1, ..*span }).collect();
        Media::rope(&self.0, tokens, job, &RequestMedia::new(spans, HIDDEN, media.prompt_len())?)
    }
}

/// The same with the row's number as its position, as if the prompt had no images.
struct Flat(Glm54Images);
impl Media for Flat {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> { Media::prepare(&self.0, job, tokens, context) }
    fn rope(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<RopePositions> { Ok(RopePositions::default()) }
}

#[test]
fn mistakes_in_positions_and_rows_are_noticed() {
    for (error, row) in [
        (conversation_runs(Swapped(images())), "row 106 is at [101, 102, 101]"),
        (conversation_runs(Late(images())), "row 101 reads something else"),
        (conversation_runs(Flat(images())), "row 102 is at [102, 102, 102]"),
    ] {
        let error = format!("{:#}", error.unwrap_err());
        assert!(error.contains(row), "{error}");
    }
}
