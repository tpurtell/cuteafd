//! The decode use of the experts that a server with `EXPERT_SWAP_BOUNDARY=static` or `on` saves, and the start map it
//! gives (#1744, #1752).
//!
//! One JSON file per package in the server's `--usage-dir`. It counts, per layer, the waves a server decoded and the waves
//! each expert appeared in. The next start with `static` or `on` fills the partial layers with the most used experts
//! first, instead of the lowest numbers. `cuteafd plan --usage-dir` reads the same file the same way.
//!
//! The start map depends on the package, the settings and this file alone. A file that can't be used is left out with one
//! warning and the start is the one without a file: it never refuses a start.

use crate::plan::checkpoint::{model_name, CheckpointView};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::{
    plan_startup_fill_by_use, ExpertSwapBoundary, StartupFillBudget, StartupFillPlan, StartupLayerSpec,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const VERSION: u32 = 1;
/// The largest package so far (78 layers of 512 experts) writes below 1 MiB.
const MAX_FILE_BYTES: u64 = 64 << 20;
/// A server that was killed while it wrote leaves its new file behind. Older ones than this belong to nobody any more.
const REST_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Waves of a layer after which older use counts half. One value for every model, reasoned and not tuned (our traces are far too
/// short to decide it): a decode step of
/// 13 to 30 ms makes this 18 to 42 hours of uninterrupted decoding, so an afternoon on another topic (4 hours) moves the
/// history by 6 to 14 % and a lasting change wins within days. `on` corrects a wrong start by itself and `static` is
/// served best by the long-run average, so neither needs a short memory.
pub const HALF_LIFE_WAVES: f64 = 5_000_000.0;
/// What a layer's `seen` approaches when it is counted forever.
const MOST_SEEN: f64 = HALF_LIFE_WAVES / std::f64::consts::LN_2;

/// What the saved use belongs to, by facts that the package already states.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Package {
    name: String,
    /// `metadata.total_size` of the safetensors index, 0 without one.
    bytes: u64,
    /// Every layer with routed experts, also those that are never paged.
    layers: usize,
    experts: usize,
}

/// What `seen` and `uses` count. Another unit weighs the experts differently, so a file of another one is left out, not
/// converted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Unit { Waves }

/// One layer's faded counts. An expert is counted at most once per unit of `seen`, so `uses[e] / seen` is its share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerUse {
    layer: usize,
    seen: f64,
    uses: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    version: u32,
    unit: Unit,
    package: Package,
    /// Seconds since 1970, for people.
    saved_at: u64,
    layers: Vec<LayerUse>,
}

impl Record {
    fn check(&self, package: &Package, routed: &[usize]) -> Result<()> {
        ensure!(self.version == VERSION, "version {} instead of {VERSION}", self.version);
        ensure!(self.package == *package, "it belongs to {:?}, this is {package:?}", self.package);
        ensure!(self.layers.windows(2).all(|pair| pair[0].layer < pair[1].layer), "its layers are not in ascending order");
        for LayerUse { layer, seen, uses } in &self.layers {
            ensure!(routed.contains(layer), "layer {layer} has no routed experts");
            ensure!(uses.len() == package.experts, "layer {layer} counts {} experts instead of {}", uses.len(), package.experts);
            // False for NaN too.
            ensure!((0.0..=2.0 * MOST_SEEN).contains(seen), "layer {layer} counts {seen} waves");
            if let Some(use_) = uses.iter().find(|use_| !(0.0..=*seen).contains(*use_)) {
                anyhow::bail!("layer {layer} counts an expert in {use_} of {seen} waves");
            }
        }
        Ok(())
    }
}

/// The saved use of one package and the place to save it again.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedUse {
    path: PathBuf,
    record: Record,
}

// `check` lets no NaN in and `add` makes none.
impl Eq for SavedUse {}

impl SavedUse {
    fn open(dir: &Path, package: Package, routed: &[usize]) -> Self {
        let path = dir.join(file_name(&package.name));
        let record = match read(&path).and_then(|record| record.map(|r| r.check(&package, routed).map(|()| r)).transpose()) {
            Ok(Some(record)) => {
                tracing::info!(file = %path.display(), layers = record.layers.len(), saved_at = record.saved_at,
                    waves_per_layer = record.layers.iter().map(|l| l.seen).fold(0.0, f64::max).round(),
                    "expert paging: saved use found");
                Some(record)
            }
            Ok(None) => None,
            Err(error) => {
                tracing::warn!(file = %path.display(),
                    "expert paging starts without the saved use: {error:#}");
                None
            }
        };
        Self { path, record: record.unwrap_or(Record { version: VERSION, unit: Unit::Waves, package, saved_at: 0, layers: Vec::new() }) }
    }

    pub fn path(&self) -> &Path { &self.path }

    /// Every expert of each saved layer, most used first, equal ones by number. A layer without a count is left out.
    pub fn ranking(&self) -> BTreeMap<usize, Vec<usize>> {
        self.record.layers.iter().filter(|layer| layer.seen > 0.0).map(|LayerUse { layer, uses, .. }| {
            let mut order: Vec<usize> = (0..uses.len()).collect();
            order.sort_by(|&a, &b| uses[b].total_cmp(&uses[a]).then(a.cmp(&b)));
            (*layer, order)
        }).collect()
    }

    /// Adds `waves` of a layer and how many of them each expert appeared in, and fades what was there before.
    pub fn add(&mut self, layer: usize, waves: u64, appearances: &[u64]) {
        if waves == 0 || appearances.len() != self.record.package.experts { return; }
        let layers = &mut self.record.layers;
        let at = layers.binary_search_by_key(&layer, |l| l.layer).unwrap_or_else(|at| {
            layers.insert(at, LayerUse { layer, seen: 0.0, uses: vec![0.0; appearances.len()] });
            at
        });
        let waves = waves as f64;
        // The waves themselves fade too, as if they had come one by one: the sum can't pass MOST_SEEN.
        let fade = -waves / MOST_SEEN;
        let (keep, each) = (fade.exp(), MOST_SEEN * -fade.exp_m1() / waves);
        let LayerUse { seen, uses, .. } = &mut layers[at];
        *seen = *seen * keep + waves * each;
        for (sum, &n) in uses.iter_mut().zip(appearances) {
            *sum = (*sum * keep + (n as f64).min(waves) * each).min(*seen);
        }
    }

    /// Replaces the file in one piece. Slow storage blocks the caller, so it must not be called on an engine thread.
    ///
    /// Servers of one package may share a folder. Each writes what it found at its start and what it counted since, so the
    /// last one to write wins and what the others counted in the same time is gone. Adding it up would need a lock.
    pub fn write(&mut self) -> Result<()> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        self.record.saved_at = now.as_secs();
        let dir = self.path.parent().context("no folder")?;
        if !dir.is_dir() {
            std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        }
        let bytes = serde_json::to_vec(&self.record)?;
        let written = self.create_new(std::process::id(), now.as_nanos()).and_then(|(new, mut file)| {
            let written = file.write_all(&bytes).and_then(|()| file.sync_all()).and_then(|()| std::fs::rename(&new, &self.path));
            // This call created it, so nobody else has it.
            if written.is_err() { let _ = std::fs::remove_file(&new); }
            written
        });
        written.with_context(|| format!("writing {}", self.path.display()))?;
        remove_rests(dir);
        Ok(())
    }

    /// A new file beside the saved one that no other writer has. Servers in containers often have the same process number.
    fn create_new(&self, pid: u32, nanos: u128) -> std::io::Result<(PathBuf, std::fs::File)> {
        let mut n = 0;
        loop {
            let new = self.path.with_extension(format!("{pid}-{nanos}-{n}.new"));
            match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&new) {
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && n < 99 => n += 1,
                opened => return opened.map(|file| (new, file)),
            }
        }
    }
}

/// Deletes what servers of any package left behind in `dir` more than a day ago.
fn remove_rests(dir: &Path) {
    let is_rest = |name: &str| name.strip_prefix("expert-use-").and_then(|name| name.strip_suffix(".new"))
        .and_then(|name| name.rsplit_once('.')).is_some_and(|(_, tail)| {
            let parts: Vec<_> = tail.split('-').collect();
            parts.len() == 3 && parts.iter().all(|part| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()))
        });
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if !entry.file_name().to_str().is_some_and(is_rest) { continue; }
        // Of the entry itself, not of what a link names. A time in the future is no age.
        let old = entry.metadata().is_ok_and(|meta| meta.is_file()
            && meta.modified().is_ok_and(|time| time.elapsed().is_ok_and(|age| age > REST_AGE)));
        if old { let _ = std::fs::remove_file(entry.path()); }
    }
}

/// `None` if there is no file.
fn read(path: &Path) -> Result<Option<Record>> {
    // A pipe would block the open.
    match std::fs::metadata(path) {
        Ok(meta) => ensure!(meta.is_file(), "not a file"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_FILE_BYTES, "larger than {MAX_FILE_BYTES} B");
    Ok(Some(serde_json::from_slice(&bytes)?))
}

fn file_name(package: &str) -> String {
    // A folder's own name is enough of a local path, the record has all of it.
    let name = if Path::new(package).is_absolute() { package.rsplit('/').find(|part| !part.is_empty()).unwrap_or("local") }
        else { package };
    let name: String = name.replace('/', "--").chars().take(200)
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
    format!("expert-use-{name}.json")
}

/// The sum the package's index states for its tensors.
fn package_bytes(view: &CheckpointView) -> u64 {
    #[derive(Deserialize)]
    struct Index { metadata: Option<Metadata> }
    #[derive(Deserialize)]
    struct Metadata { total_size: Option<serde_json::Number> }
    std::fs::read(view.index_path()).ok().and_then(|bytes| serde_json::from_slice::<Index>(&bytes).ok())
        .and_then(|index| index.metadata?.total_size?.as_u64()).unwrap_or(0)
}

/// The folder a launch finds its saved use in. Clones share one reading of the file, so that every admission of a process
/// gets the same map, whoever replaces the file meanwhile.
#[derive(Debug, Clone)]
pub struct SavedUseDir {
    dir: PathBuf,
    opened: Arc<Mutex<Option<Arc<SavedUse>>>>,
}

impl SavedUseDir {
    pub fn new(dir: impl Into<PathBuf>) -> Self { Self { dir: dir.into(), opened: Arc::default() } }

    fn open(&self, view: &CheckpointView, routed: &[usize], experts: usize) -> Arc<SavedUse> {
        let mut opened = self.opened.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let package = Package { name: model_name(view.snapshot()), bytes: 0, layers: routed.len(), experts };
        match &*opened {
            Some(saved) if Package { bytes: 0, ..saved.record.package.clone() } == package => saved.clone(),
            _ => {
                let package = Package { bytes: package_bytes(view), ..package };
                opened.insert(Arc::new(SavedUse::open(&self.dir, package, routed))).clone()
            }
        }
    }
}

/// What a start map follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum StartSource {
    /// The expert numbers: no folder, no file, or one that was left out.
    None,
    SavedUse { saved_at: u64 },
    /// The diagnostic ranking.
    Ranking,
}

static STARTED_FROM: Mutex<StartSource> = Mutex::new(StartSource::None);

/// What the start map of this process follows, if it has partial layers at all. For the server's statistics: a benchmark
/// has to see whether the file it named was taken.
pub fn started_from() -> StartSource { *STARTED_FROM.lock().unwrap_or_else(std::sync::PoisonError::into_inner) }

/// Which experts fill the partial layers first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StartOrder {
    order: Option<Arc<BTreeMap<usize, Vec<usize>>>>,
    saved: Option<Arc<SavedUse>>,
    from_saved: bool,
}

impl StartOrder {
    /// A diagnostic ranking wins over the saved use. `routed` are all layers with routed experts, pinned ones included.
    pub fn new(
        ranking: Option<&BTreeMap<usize, Vec<usize>>>,
        dir: Option<&SavedUseDir>,
        view: &CheckpointView,
        routed: &[usize],
        experts: usize,
    ) -> Self {
        let order = Self::choose(ranking, dir.map(|dir| dir.open(view, routed, experts)));
        *STARTED_FROM.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = order.source();
        order
    }

    fn choose(ranking: Option<&BTreeMap<usize, Vec<usize>>>, saved: Option<Arc<SavedUse>>) -> Self {
        let learned = saved.as_ref().map(|saved| saved.ranking()).filter(|order| !order.is_empty());
        if let (Some(_), Some(_), Some(saved)) = (ranking, &learned, &saved) {
            tracing::info!(file = %saved.path.display(),
                "expert paging starts from the diagnostic ranking, which wins over the saved use");
        }
        let from_saved = ranking.is_none() && learned.is_some();
        Self { order: ranking.cloned().or(learned).map(Arc::new), saved, from_saved }
    }

    /// Explicit order for an admission probe without a usage folder.
    pub fn from_ranking(ranking: Option<&BTreeMap<usize, Vec<usize>>>) -> Self {
        Self::choose(ranking, None)
    }

    /// Both halves of a fixed two-card cache follow one ranking across all unpinned layers.
    /// Compare the fraction of waves, since two layers may have been observed for different
    /// lengths of time. Online swaps need their existing distribution of slots per layer.
    pub fn plan_for_cards(
        &self,
        layers: &[StartupLayerSpec],
        budget: &StartupFillBudget,
        cards: usize,
    ) -> Result<StartupFillPlan> {
        let saved = self.saved.as_deref().filter(|_| {
            self.from_saved && cards == 2 && budget.boundary == ExpertSwapBoundary::Static
        });
        let Some(saved) = saved else {
            return Ok(plan_startup_fill_by_use(layers, budget, self.fill(), None)?);
        };
        let shares: BTreeMap<_, _> = saved.record.layers.iter()
            .filter(|l| l.seen > 0.0).map(|l| (l.layer, l)).collect();
        let share = |layer: usize, expert: usize| {
            shares.get(&layer).map_or(0.0, |l| l.uses[expert] / l.seen)
        };
        Ok(plan_startup_fill_by_use(layers, budget, self.fill(), Some(&share))?)
    }

    pub fn source(&self) -> StartSource {
        match (&self.order, &self.saved) {
            (None, _) => StartSource::None,
            (Some(_), Some(saved)) if self.from_saved => StartSource::SavedUse { saved_at: saved.record.saved_at },
            _ => StartSource::Ranking,
        }
    }

    /// For the startup fill; `None` fills by expert number.
    pub fn fill(&self) -> Option<&BTreeMap<usize, Vec<usize>>> { self.order.as_deref() }

    /// The order of the saved use alone, by which `on` frees its first slots.
    pub fn learned(&self, layer: usize) -> Option<&[usize]> {
        self.order.as_ref().filter(|_| self.from_saved)?.get(&layer).map(Vec::as_slice)
    }

    /// Where a server saves its use; `None` without a folder.
    pub fn saved(&self) -> Option<&Arc<SavedUse>> { self.saved.as_ref() }
}

#[cfg(any(test, feature = "test-support"))]
pub mod testing;

#[cfg(test)]
#[path = "saved_use_tests.rs"]
mod tests;
