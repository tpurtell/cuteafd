//! Requests with images on the way that the scheduler takes them, without a card: expansion, tower, prefix cache, prefill
//! units and decode steps are the real ones. For every row it is checked what the engine reads: the token or the
//! tower's row, and the position on each axis.
use super::{
    backend::{Media, Rowset},
    fixture_tests::Deployment,
    media::{start, Vision},
    prefill::{self, Limits, Runner},
    prefix::Placement,
    schedule::Schedule,
    small_tests,
    tables::{Layout, Span, StepTables},
    window::WindowPool,
};
use crate::shared::{
    prefill_pipeline::{FfnRoute, Unit},
    prefix::HostCopyEngine,
    qwen::{scheduler::Prompt, Encoder},
    vision::{glm54::Glm54Images, still::{Options, Ready}},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{media::ImagePixels, ImageKey, KvRecords, MediaSpan, PrefixIdentity};
use cuteafd_engine::{
    media::{EmbeddingCache, EncodeJob, FakeEncoder, MediaChunk, MediaPoll, MediaWaiter, RequestMedia},
    prefix::{first_header, plan_shared_points, After, BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PointPolicy, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, SnapshotKind, TailCopy},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_glm54::families::glm54::{routed, testing, window::PAGE_ROWS, GlmLoopConfig, LayerPlan, WindowPages};
use cuteafd_loader_io::media::{rope::{ImageSpan, RopePositions}, EncoderId, ImageFamily, ImageGrid, PreparedImage, PreprocessId, ProcessorConfig};
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_plan::plan::MediaMode;
use std::{collections::{BTreeMap, HashMap}, fs::File, ops::Range, os::unix::fs::FileExt, path::{Path, PathBuf}, sync::Arc, time::{Duration, Instant}};

const BEGIN: u32 = 154830;
const IMAGE: u32 = 154854;
const END: u32 = 154831;
/// BF16 values per row, instead of 6144.
const HIDDEN: usize = 16;
const LIMITS: Limits = Limits { rows: 128, waves: 2, logit_rows: 64 };
const PAGES: usize = 64;

/// Bytes of an image token's embedding.
const ROW: usize = 2 * 6144;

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

pub(super) fn images() -> Glm54Images {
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
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::test_only("glm54_media_test", PAGE_ROWS, true, false, false)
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
    fn begin(&mut self, unit: &Unit, window: &WindowPool, spans: &[Span<'_>], _: &[usize]) -> Result<()> {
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

#[test]
#[ignore = "FFmpeg and python/reference/glm54_video.py oracle"]
fn glm_video_prefix_restores_only_at_pair_boundaries() -> Result<()> {
    use cuteafd_api::openai::media::{ImageUrlFetch, MediaPreparer, video::VideoReader};
    use sha2::{Digest, Sha256};
    let oracle: serde_json::Value = serde_json::from_reader(File::open(std::env::var("CUTEAFD_GLM54_CHAT")?)?)?;
    let ids: Vec<u32> = serde_json::from_value(oracle["ids"].clone())?;
    let positions: Vec<[i32; 3]> = serde_json::from_value(oracle["rope"].clone())?;
    let config = ProcessorConfig::for_family(ImageFamily::Glm54);
    let preparer = MediaPreparer::new(config.clone(), EncoderId([1; 32]), ImageUrlFetch::Off, 1)?;
    let bytes = std::fs::read(std::env::var("CUTEAFD_GLM54_VIDEO")?)?;
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), oracle["clip_sha256"]);
    let reader = VideoReader::open(bytes, &preparer.limits, Instant::now() + Duration::from_secs(30))?;
    let (_, pairs) = preparer.glm54_clip(reader, &mut 0)?;
    let mut hash = Sha256::new();
    for pair in &pairs {
        let patches: Vec<_> = pair.patches(&config)?.into_iter()
            .flat_map(|v| cuteafd_core::reply_ref::to_bf16(v).to_le_bytes()).collect();
        hash.update(patches);
    }
    assert_eq!(format!("{:x}", hash.finalize()), oracle["bf16_sha256"]);
    let mut input = ids.clone();
    input.dedup_by(|a, b| *a == IMAGE && *b == IMAGE);
    let mut server = Server::new(images());
    server.images.configure_video(&mut server.vision.admission);
    // The first eight pairs have been read at 439, row 470 is inside pair nine.
    let cold = server.serve(&pairs, input.clone(), &[439, 470])?;
    assert_eq!(cold.tokens, ids);
    assert_eq!(cold.captured, [true, false, true]);
    check(&cold, &pairs, &input)?;
    for (row, at) in positions.iter().enumerate() { assert_eq!(&cold.rows[&row].at, at); }
    // Force a new suffix. Every retained row after the hit must agree with cold prefill.
    input.push(17);
    let warm = server.serve(&pairs, input.clone(), &[])?;
    check(&warm, &pairs, &input)?;
    assert!(warm.resume >= 439 && warm.resume != 470);
    let mut changed = input;
    let suffix = changed.len() - 2;
    changed[suffix] = 19;
    let partial = server.serve(&pairs, changed.clone(), &[])?;
    check(&partial, &pairs, &changed)?;
    assert_eq!(partial.resume, 439);
    assert_eq!(partial.encoded, pairs[8..].iter().map(|pair| pair.key).collect::<std::collections::HashSet<_>>().len());
    Ok(())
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

/// Two conversations behind the same system prompt, each with an image of its own (#1304). The second one goes on in front of
/// its first user message, inside a page, and from there it runs the units and reads the rows of a server without a cache.
#[test]
fn another_conversation_goes_on_at_the_first_user_message() -> Result<()> {
    const USER: u32 = 154827;
    const START: usize = 1101;
    let conversation = |first: u32, picture: &Arc<PreparedImage>| {
        let tokens = [&(5000..5000 + START as u32).collect::<Vec<_>>()[..], &[USER], &(first..first + 90).collect::<Vec<_>>(),
            &[BEGIN, IMAGE, END], &(first + 90..first + 390).collect::<Vec<_>>()].concat();
        let len = tokens.len() - 1 + picture.tokens;
        let ends = |resume| plan_shared_points(resume, len, |_| LIMITS.rows * LIMITS.waves, &[], first_header(&tokens, &[USER]), 0, 64, PointPolicy::default(), &[]);
        let plan = ends(0);
        assert_eq!(plan.points.iter().map(|&(unit, point)| (plan.chunks[unit], point)).collect::<Vec<_>>(), [(START, START)]);
        assert!(plan.chunks.iter().copied().filter(|&end| end > START).eq(ends(START).chunks));
        // `serve` adds the last one, the prompt's end.
        (tokens, plan.chunks[..plan.chunks.len() - 1].to_vec())
    };
    let (one, other) = (picture(1, 5, 9), picture(2, 12, 7));
    let (first, second) = (conversation(1000, &one), conversation(2000, &other));
    let mut server = Server::new(images());
    let served = server.serve(&[one.clone()], first.0.clone(), &first.1)?;
    check(&served, &[one], &first.0).context("the first conversation")?;
    let warm = server.serve(&[other.clone()], second.0.clone(), &second.1)?;
    let cold = Server::new(images()).serve(&[other.clone()], second.0.clone(), &second.1)?;
    ensure!((warm.resume, warm.encoded, cold.resume) == (START, 1, 0), "went on at {} with {} images", warm.resume, warm.encoded);
    for (served, name) in [(&warm, "after the hit"), (&cold, "without a cache")] { check(served, &[other.clone()], &second.0).context(name)?; }
    ensure!(warm.rows.iter().eq(cold.rows.range(START..)), "other rows after the hit");
    ensure!(warm.units.iter().eq(cold.units.iter().filter(|unit| unit.start >= START)), "other units after the hit: {:?}", warm.units);
    Ok(())
}

/// The next request of a conversation has one image more than the text that is cached. It goes on behind the first request, only
/// the new image goes through the tower, and the positions count both images.
fn one_image_more(images: impl Media) -> Result<()> {
    let (pictures, tokens) = conversation();
    // Up to the text in front of the second image, whose placeholder is not expanded yet.
    let first = &tokens[..100 + 3 + 43];
    let mut server = Server::new(images);
    let cold = server.serve(&pictures[..1], first.to_vec(), &[])?;
    check(&cold, &pictures[..1], first).context("one image")?;
    let end = cold.tokens.len();
    ensure!(end == SECOND.start - 1 && cold.captured == [true]);
    let next = server.serve(&pictures, tokens.clone(), &[])?;
    check(&next, &pictures, &tokens).context("one image more")?;
    ensure!((next.resume, next.encoded) == (end, 1), "went on at {} with {} images", next.resume, next.encoded);
    Ok(())
}

#[test]
fn a_later_request_may_have_one_image_more_than_the_cache() { one_image_more(images()).unwrap(); }

/// Every request gets the positions of the first one.
struct FirstPositions(Glm54Images, std::cell::RefCell<Option<RopePositions>>);
impl Media for FirstPositions {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> { self.0.prepare(job, tokens, context) }
    fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        let now = self.0.rope(tokens, job, media)?;
        Ok(self.1.borrow_mut().get_or_insert(now).clone())
    }
}

#[test]
fn positions_of_the_first_request_are_noticed_in_the_next() {
    let error = format!("{:#}", one_image_more(FirstPositions(images(), None.into())).unwrap_err());
    // The first column of the second image is still right.
    assert!(error.contains("one image more: row 192 is at"), "{error}");
}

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

/// Copies the tower that the comparison with the official code used (random weights) into the package in `dir`.
fn fill_tower(dir: &Path, tower: &Path) -> Result<()> {
    let (source, target) = (File::open(tower)?, File::options().read(true).write(true).open(dir.join("model.safetensors"))?);
    let ((from, first), (to, base)) = (testing::header(&source)?, testing::header(&target)?);
    let place = |tensor: &serde_json::Value| -> Result<Range<u64>> {
        ensure!(tensor["dtype"] == "BF16", "{tensor}");
        let at = |n: usize| tensor["data_offsets"][n].as_u64().context("offset");
        Ok(at(0)?..at(1)?)
    };
    let mut filled = 0;
    for (name, tensor) in to.as_object().context("no tensors")?.iter().filter(|(name, _)| name.starts_with("model.visual.")) {
        ensure!(tensor["shape"] == from[name]["shape"], "{name}: {tensor} and {}", from[name]);
        let (from, to) = (place(&from[name])?, place(tensor)?);
        let mut bytes = vec![0; (from.end - from.start) as usize];
        source.read_exact_at(&mut bytes, first + from.start)?;
        target.write_all_at(&bytes, base + to.start)?;
        filled += 1;
    }
    ensure!(filled == 347 && filled == from.as_object().context("no tower")?.len(), "the tower has {filled} tensors");
    Ok(())
}

/// The largest distance of a row from the reference's, relative to the reference's row. Both are BF16. A distance that is not
/// finite is an error, and so is a reference row of zeros, which nothing can be relative to.
fn worst_row(rows: &[u8], reference: &[u8]) -> Result<f64> {
    let value = |b: &[u8]| f64::from(f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16));
    let mut worst = 0.0f64;
    for (n, (row, wanted)) in rows.chunks_exact(ROW).zip(reference.chunks_exact(ROW)).enumerate() {
        let (mut error, mut size) = (0.0, 0.0);
        for (a, b) in row.chunks_exact(2).zip(wanted.chunks_exact(2)) {
            error += (value(a) - value(b)).powi(2);
            size += value(b).powi(2);
        }
        ensure!(size != 0.0, "row {n} of the reference is zero");
        let distance = (error / size).sqrt();
        ensure!(distance.is_finite(), "row {n} is {distance} off");
        worst = worst.max(distance);
    }
    Ok(worst)
}

#[test]
fn the_worst_row_is_never_forgotten() -> Result<()> {
    let rows = |values: [f32; 3]| values.iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes().repeat(ROW / 2)).collect::<Vec<_>>();
    let reference = rows([1.0, 2.0, 4.0]);
    ensure!(worst_row(&reference, &reference)? == 0.0);
    // The largest first, then smaller ones.
    ensure!(worst_row(&rows([1.5, 2.5, 4.0]), &reference)? == 0.5);
    for value in [f32::NAN, f32::INFINITY] {
        ensure!(worst_row(&rows([1.5, value, 4.0]), &reference).is_err() && worst_row(&reference, &rows([1.0, value, 4.0])).is_err(), "{value} passes");
    }
    // Zeros against zeros after a large distance, and a value against zeros.
    ensure!(worst_row(&rows([1.5, 0.0, 4.0]), &rows([1.0, 0.0, 4.0])).is_err() && worst_row(&reference, &rows([1.0, 0.0, 4.0])).is_err());
    Ok(())
}

/// Completes the package in `dir` with the processor's file of zai-org/GLM-5.4-BF16 at a546af7b, whose `config.json` it already
/// has, and reads everything that the tower's start and a request with an image need from it without a card.
fn package_for_images(dir: &Path) -> Result<(CheckpointView, GlmLoopConfig)> {
    std::fs::write(dir.join("processor_config.json"), include_str!("../../../../cuteafd-loader-glm54/tests/a546af7b-processor_config.json"))?;
    let view = CheckpointView::select(dir, CoreView::Original)?;
    let cfg = GlmLoopConfig::from_hf(&view.config()?)?;
    let processor = ProcessorConfig::from_snapshot(view.snapshot(), ImageFamily::Glm54)?;
    ensure!(processor.max_image_tokens == 8000 && cfg.vocab_size == 154880);
    let tower = crate::shared::vision::TowerSpec::from_snapshot(view.snapshot(), processor.max_image_tokens)?;
    ensure!(tower.native.output_width as usize == cfg.hidden && tower.native.max_tokens == 8000);
    let images = super::media::images(&view, cfg.vocab_size)?;
    let (prompt, media, _) = images.prepare(request(&[picture(1, 5, 9)]), vec![9, BEGIN, IMAGE, END, 9], 4096)?;
    ensure!((media.spans()[0].start, media.spans()[0].len, prompt.tokens.len()) == (2, 45, 49));
    Ok((view, cfg))
}

/// With the configuration of the real checkpoint. `BEGIN`, `IMAGE` and `END` are the ids of `<|begin_of_image|>`, `<|image|>` and
/// `<|end_of_image|>` in its tokenizer.json.
#[test]
fn a_package_has_what_images_need() -> Result<()> {
    let dir = tempfile::tempdir()?;
    testing::write(dir.path(), |_| {});
    let (view, cfg) = package_for_images(dir.path())?;
    let ids = [cfg.media.image_start, cfg.media.image, cfg.media.image_end];
    ensure!(ids == [BEGIN, IMAGE, END], "the image tokens are {ids:?}");
    // A vocabulary without them, and a package without the processor's file.
    ensure!(super::media::images(&view, 4096).is_err());
    std::fs::remove_file(dir.path().join("processor_config.json"))?;
    ensure!(ProcessorConfig::from_snapshot(view.snapshot(), ImageFamily::Glm54).is_err());
    Ok(())
}

/// The tower starts from a package where the memory plan puts it, in exactly the memory planned for it, and encodes four images
/// of one request, among them the largest. Two of them give the rows that passed against the official code.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_KERNELS_LIB, CUTEAFD_GLM54_SMALL (glm54-mini) and one CUDA GPU"]
fn the_tower_starts_as_planned() -> Result<()> {
    let mut deployment = Deployment::new(1, MediaMode::Rtx(None))?;
    let folder = PathBuf::from(std::env::var("CUTEAFD_GLM54_SMALL")?).join("tower");
    fill_tower(&deployment.args.snapshot, &folder.join("tower.safetensors"))?;
    let (view, cfg) = package_for_images(&deployment.args.snapshot)?;
    // The small model's vocabulary does not have the image tokens of the package's configuration.
    deployment.planned.inputs.cfg = cfg;
    let compared = |id: u8, h: u32, w: u32| -> Result<(Arc<PreparedImage>, Vec<u8>)> {
        let (tokens, mut image) = (h * w, Arc::unwrap_or_clone(picture(id, h, w)));
        let (rgb, rows) = (std::fs::read(folder.join(format!("{tokens}.rgb8")))?, std::fs::read(folder.join(format!("{tokens}.bf16")))?);
        ensure!((rgb.len(), rows.len()) == (image.rgb8.len(), tokens as usize * ROW), "files of the image with {tokens} tokens");
        image.rgb8 = rgb.into();
        Ok((Arc::new(image), rows))
    };
    let ((large, large_rows), (small, small_rows)) = (compared(1, 80, 100)?, compared(4, 11, 17)?);
    // The two in the middle differ only in their shape.
    let pictures = [large, picture(2, 5, 9), picture(3, 9, 5), small];
    let path = PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
    // SAFETY: a library of our own build.
    let library = unsafe { NativeLibrary::load_for_experts(&path, routed::GEOMETRY)? };
    library.cuda_set_device(0).context("this test needs a CUDA GPU")?;
    let mut vision = start(&Options::default(), &view, &path, &library, &[0], &deployment.planned.inputs, &deployment.planned.admitted.solved)?;
    ensure!(vision.preparer.as_ref().is_some_and(|preparer| preparer.config().max_image_tokens == 8000));
    vision.push.commit()?;
    ensure!(vision.admission.encoder().available());
    let (prompt, media, jobs) = vision.images.prepare(request(&pictures), [BEGIN, IMAGE, END].repeat(4), 1 << 20)?;
    let len = prompt.tokens.len();
    vision.admission.enqueue(MediaWaiter::new(prompt, media, jobs, 0)?).map_err(|(_, error)| error)?;
    let started = Instant::now();
    let ready = loop {
        match vision.admission.poll(|_| false) {
            MediaPoll::Ready(ready) => break ready,
            MediaPoll::Pending => {
                ensure!(started.elapsed() < Duration::from_secs(60), "the encoder has not finished four images within 60 s");
                std::thread::sleep(Duration::from_millis(5));
            }
            MediaPoll::Failed(_, error) => return Err(error.into()),
            MediaPoll::Empty => anyhow::bail!("the request is gone"),
        }
    };
    let mut chunk = MediaChunk::default();
    ready.media().write_chunk(0, len, &mut chunk)?;
    ensure!(chunk.indices.len() == 8277 && chunk.features.len() == 8277 * ROW);
    let mut rest = &chunk.features[..];
    let rows = [8000, 45, 45, 187].map(|count| rest.split_off(..count * ROW).expect("counted above"));
    for (n, rows) in rows.iter().enumerate() {
        let values = || rows.chunks_exact(2).map(|value| u16::from_le_bytes([value[0], value[1]]) & 0x7fff);
        ensure!(values().all(|value| value < 0x7f80), "image {n} has values that are not finite");
        ensure!(values().any(|value| value != 0), "image {n} is all zeros");
    }
    ensure!(rows[1] != rows[2]);
    for (rows, wanted) in [(rows[0], &large_rows), (rows[3], &small_rows)] {
        let (count, worst) = (rows.len() / ROW, worst_row(rows, wanted)?);
        println!("{count} rows: the worst is {worst:.6} off, the same bits: {}", rows == &wanted[..]);
        ensure!(worst < 0.01, "a row of the image with {count} tokens is {worst} off");
        // One row late, and one row missing.
        ensure!(worst_row(&rows[ROW..], wanted)? > 0.1, "the rows of the image with {count} tokens hardly differ");
        let mut missing = rows.to_vec();
        missing[(count - 1) * ROW..].fill(0);
        ensure!(worst_row(&missing, wanted)? > 0.1);
    }
    println!("RESULT the tower started as planned and encoded 8000, 45, 45 and 187 rows");
    Ok(())
}

/// The small model with an image of 7 x 12 tokens in its text. The prompt and its positions come from the code that a server
/// uses. The units end inside the image, and other requests go on in the text before the image, at it, and behind it.
#[test]
#[ignore = "requires what small_tests::a_small_model_matches_the_reference does"]
fn a_small_model_with_an_image_matches_the_reference() -> Result<()> {
    small_tests::matches_reference("image", &[cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8], |reference| {
        let tokens = reference.tokens()?;
        let i64s = |bytes: Vec<u8>| bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let [first, end] = i64s(reference.rows("image_rows", 0..2)?)[..] else { anyhow::bail!("image_rows") };
        let (first, end) = (first as usize, end as usize);
        ensure!((first, end) == (100, 184));
        let images = Glm54Images::from_config(&serde_json::json!({"image_token_id": 7, "image_start_token_id": 5, "image_end_token_id": 6, "video_token_id": 8,
            "video_start_token_id": 3, "video_end_token_id": 4, "vision_config": {"spatial_merge_size": 2, "out_hidden_size": 6144}}), 4096)?;
        let rendered = [&tokens[..first], &[7], &tokens[end..]].concat();
        let (prompt, mut media, _) = images.prepare(request(&[picture(1, 7, 12)]), rendered, 4096)?;
        ensure!(prompt.tokens == tokens, "another expansion");
        let rope = images.rope(&prompt.tokens, &prompt.job, &media)?;
        let positions = i64s(reference.rows("positions", 0..3)?);
        for row in 0..tokens.len() {
            let wanted = [0, 1, 2].map(|axis| positions[axis * tokens.len() + row] as i32);
            ensure!(rope.at(row)? == wanted, "row {row} is at {:?} instead of {wanted:?}", rope.at(row)?);
        }
        let (key, features) = (ImageKey([1; 32]), reference.rows("image_embeddings", 0..end - first)?);
        let mut cache = EmbeddingCache::new(features.len());
        let _pin = cache.reserve(key, features.len())?;
        media.attach(cache.complete(key, features.into())?)?;
        let mut chunk = MediaChunk::default();
        media.write_chunk(0, tokens.len(), &mut chunk)?;
        Ok(small_tests::Prompt { tokens, rope, media: chunk, unit: 60, snapshots: vec![90, first, 230] })
    })
}

#[test]
fn reference_scoring_skips_the_encoder_and_keeps_live_keys_cold() -> Result<()> {
    use super::media::{probe_features, snapshot_identity};
    use cuteafd_api::openai::probe::{Probe, ProbeFixture, ProbeImageUrl, ProbeMedia, ProbeSpec};
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir()?;
    let root = dir.path();
    std::fs::write(root.join("config.json"), serde_json::to_vec(&testing::config())?)?;
    std::fs::write(root.join("processor_config.json"), include_bytes!("../../../../cuteafd-loader-glm54/tests/a546af7b-processor_config.json"))?;
    std::fs::write(root.join("tokenizer.json"), b"{}")?;
    let addendum = root.join(cuteafd_loader_io::formats::fitq2::ADDENDUM);
    for (document, reason) in [
        (r#"{}"#, "missing source"),
        (r#"{"source":null}"#, "source must be an object"),
        (r#"{"source":{}}"#, "missing source.repo"),
        (r#"{"source":{"repo":1}}"#, "source.repo must be a nonempty string"),
        (r#"{"source":{"repo":"zai-org/GLM-5.4-BF16"}}"#, "missing source.revision"),
        (r#"{"source":{"repo":"zai-org/GLM-5.4-BF16","revision":""}}"#, "source.revision must be a nonempty string"),
        (r#"{"source":{"repo":"zai-org/GLM-5.4-BF16","revision":"another"}}"#, "source differs"),
    ] {
        std::fs::write(&addendum, document)?;
        assert!(snapshot_identity(root).unwrap_err().to_string().contains(reason), "{document}");
    }
    std::fs::remove_file(addendum)?;
    assert_eq!(snapshot_identity(root)?["config_sha256"], "ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0");
    let picture = picture(7, 4, 5);
    let key = "07".repeat(32);
    let fixture = format!("{:x}", Sha256::digest(&picture.rgb8));
    let mut tokens = vec![9, BEGIN];
    tokens.extend(std::iter::repeat_n(IMAGE, picture.tokens));
    tokens.extend([END, 9]);
    let probe = Probe::new(ProbeSpec {
        cold: true, no_speculation: true, prompt_ids: Some(tokens.clone()), score_from: Some(tokens.len() - 1),
        media: vec![ProbeMedia { start: 2, len: picture.tokens, kind: "image".into(), grid: [1, 8, 10],
            key: key.clone(), identity: None, input_key: None,
            fixture: Some(ProbeFixture { path: "image.rgb8".into(), sha256: fixture.clone() }),
            image_url: Some(ProbeImageUrl { url: "fixture".into(), detail: None }) }],
        ..Default::default()
    });
    let mut job = request(std::slice::from_ref(&picture));
    job.probe = Some(probe.clone());
    let (prompt, mut media, jobs) = images().prepare(job, tokens, 128)?;
    let payload = FakeEncoder::features(&jobs[0])?;
    let metadata = serde_json::json!({"schema":"cuteafd.media.features/1", "key":key, "grid":[1,8,10],
        "shape":[picture.tokens,HIDDEN], "dtype":"bf16-le", "tower_dtype":"bf16", "fixture_sha256":fixture,
        "sha256":format!("{:x}", Sha256::digest(&payload)), "snapshot_identity":snapshot_identity(root)?});
    std::fs::write(root.join(format!("{key}.json")), serde_json::to_vec(&metadata)?)?;
    std::fs::write(root.join(format!("{key}.bf16")), &payload)?;
    let mut server = Server::new(images());
    let admission = &mut server.vision.admission;
    admission.cache = EmbeddingCache::new(payload.len());
    probe_features(&prompt, &mut media, &mut admission.cache, root, None)?;
    assert!(probe.record().provenance.is_none());
    for (cold, no_speculation) in [(false, true), (true, false)] {
        let mut job = request(std::slice::from_ref(&picture));
        job.probe = Some(Probe::new(ProbeSpec { cold, no_speculation, ..probe.spec.clone() }));
        let (other, mut request, _) = images().prepare(job, prompt.tokens.clone(), 128)?;
        assert!(probe_features(&other, &mut request, &mut admission.cache, root, Some(root)).is_err());
    }
    std::fs::write(root.join("tokenizer.json"), b"changed")?;
    assert!(probe_features(&prompt, &mut media, &mut admission.cache, root, Some(root)).is_err());
    std::fs::write(root.join("tokenizer.json"), b"{}")?;
    probe_features(&prompt, &mut media, &mut admission.cache, root, Some(root))?;
    assert_eq!(probe.record().provenance.unwrap()["encoder_bypassed"], true);
    assert!(!admission.cache.contains(picture.key));
    admission.enqueue(MediaWaiter::new(prompt, media, jobs, 0)?).map_err(|(_, error)| error)?;
    let MediaPoll::Ready(ready) = admission.poll(|_| false) else { anyhow::bail!("override must be ready immediately") };
    assert_eq!(server.submitted(), 0);
    let mut chunk = MediaChunk::default();
    ready.media().write_chunk(0, 11, &mut chunk)?;
    assert_eq!(chunk.features, payload[..9 * 2 * HIDDEN]);
    ready.media().write_chunk(11, 24, &mut chunk)?;
    assert_eq!(chunk.features, payload[9 * 2 * HIDDEN..]);
    Ok(())
}

#[test]
fn glm54_native_non128_vision_view_matches_admission_and_legacy_differs() -> Result<()> {
    use cuteafd_loader_placement::media::still_tower::StillTowerInventory;

    let dir = tempfile::tempdir()?;
    let full = GlmLoopConfig::from_hf(&testing::config())?;
    testing::write_stock_fitq2(
        &full,
        dir.path(),
        |_| false,
        |name| if name.ends_with(".self_attn.kv_a_proj_with_mqa.weight") { "plain8" } else { "fq6" },
        testing::expert_code,
        false,
        |_| {},
    );
    let legacy_view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let native_view = CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true)?;
    assert!(!legacy_view.native_non128());
    assert!(native_view.native_non128());
    assert_ne!(legacy_view.fingerprint(), native_view.fingerprint());

    let native_ckpt = cuteafd_loader_placement::plan::Checkpoint::open_view(&native_view)?;
    let native_inv = StillTowerInventory::from_checkpoint(&native_ckpt, 8000)?;
    assert_eq!(native_inv.decoded_host_bytes, 0);

    // `glm54::media::start` must construct the tower from `view` (`Ready::load_view`), not `view.snapshot()`
    // (`Ready::load`), otherwise the legacy Bf16Rows ledger disagrees with the native fq6 admission.
    let native_spec = crate::shared::vision::TowerSpec::from_view(&native_view, 8000)?;
    let legacy_spec = crate::shared::vision::TowerSpec::from_snapshot(dir.path(), 8000)?;
    assert_eq!(native_spec.native.weight_bytes, native_inv.arena.bytes() as u64);
    assert!(
        legacy_spec.native.weight_bytes > native_spec.native.weight_bytes + (700 << 20),
        "legacy Bf16Rows tower ({}) must exceed native fq6 tower ({}) by >700 MiB",
        legacy_spec.native.weight_bytes,
        native_spec.native.weight_bytes,
    );
    let media_src = include_str!("media.rs");
    assert!(media_src.contains("Ready::load_view("), "glm54::media::start must call Ready::load_view");
    assert!(!media_src.contains("Ready::load("), "glm54::media::start must not call Ready::load");
    Ok(())
}
