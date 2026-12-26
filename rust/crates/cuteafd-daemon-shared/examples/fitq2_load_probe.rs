//! Time the mounted FITQ 2.0 loading path of one rank up to the upload, without a graphics card. The upload is
//! replaced by the copy into an 8 MiB window that `copy_h2d` makes.
use anyhow::{Context, Result, bail, ensure};
use cuteafd_daemon_shared::shared::fitq2_staging::{
    Fitq2ArenaSink, Fitq2Stager,
};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, fitq2::Kind};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            DenseProjectionStaging, ExactTensorStaging, ExpertTileOrder, RoutedLayerStaging,
            fitq2_routed_abi, plan_dense_projection, plan_exact_staging, plan_routed_layer_staging_abi,
        },
        fitq2_jobs::{StagingJob, dense_units, exact_units, routed_units, staging_jobs},
    },
    plan::checkpoint::{CheckpointView, CoreView},
};
use std::{collections::{BTreeMap, BTreeSet}, fs::File, ops::Range, os::fd::AsRawFd, path::{Path, PathBuf}, time::{Duration, Instant}};

const WINDOW: usize = 8 << 20;

/// Counts and copies what arrives. The digest does not depend on how the bytes are split into writes.
struct ProbeSink { window: Vec<u8>, bytes: u64, writes: u64, copying: Duration, digest: Option<u64> }

impl ProbeSink {
    fn take(&mut self, view: &str, offset: usize, bytes: &[u8]) {
        let started = Instant::now();
        for chunk in bytes.chunks(WINDOW) { self.window[..chunk.len()].copy_from_slice(chunk); }
        std::hint::black_box(&self.window);
        self.copying += started.elapsed();
        self.bytes += bytes.len() as u64;
        self.writes += 1;
        if let Some(digest) = &mut self.digest {
            let seed = view.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
            for (i, b) in bytes.iter().enumerate() {
                let at = seed.wrapping_add((offset + i) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                *digest = digest.wrapping_add((at ^ (at >> 29)).wrapping_mul(u64::from(*b) + 1));
            }
        }
    }
}

impl Fitq2ArenaSink for ProbeSink {
    fn write_view(&mut self, view: &str, offset: usize, bytes: &[u8]) -> Result<()> { self.take(view, offset, bytes); Ok(()) }
    fn zero_view(&mut self, view: &str, offset: usize, len: usize) -> Result<()> {
        const ZEROS: [u8; 64 << 10] = [0; 64 << 10];
        for at in (0..len).step_by(ZEROS.len()) { self.take(view, offset + at, &ZEROS[..(len - at).min(ZEROS.len())]); }
        Ok(())
    }
}

fn page_size() -> Result<usize> {
    // SAFETY: no preconditions.
    Ok(usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })?)
}

/// The pages of every shard that `jobs` read, as sorted ranges that neither overlap nor touch.
fn pages<'a>(jobs: &[StagingJob<'a>], page: usize) -> BTreeMap<&'a str, Vec<Range<usize>>> {
    let mut read = BTreeMap::<&str, Vec<Range<usize>>>::new();
    for extent in jobs.iter().flat_map(|job| &job.extents) {
        read.entry(extent.shard).or_default().push(extent.file.start as usize / page..(extent.file.end as usize).div_ceil(page));
    }
    for ranges in read.values_mut() {
        ranges.sort_unstable_by_key(|r| r.start);
        ranges.dedup_by(|next, last| {
            let joined = next.start <= last.end;
            if joined { last.end = last.end.max(next.end); }
            joined
        });
    }
    read
}

/// Pages of the shards in this host's page cache. It says nothing about the cache of the host that serves a network mount.
struct Cached {
    /// Of the pages that are read.
    wanted: usize,
    /// Of the other pages of the same shards. What a load adds here was read ahead for nothing.
    other: usize,
}

fn cached(snapshot: &Path, read: &BTreeMap<&str, Vec<Range<usize>>>, page: usize) -> Result<Cached> {
    let mut cached = Cached { wanted: 0, other: 0 };
    for (shard, ranges) in read {
        let file = File::open(snapshot.join(shard))?;
        let len = file.metadata()?.len() as usize;
        let mut pages = vec![0u8; len.div_ceil(page)];
        // SAFETY: a private read-only mapping of the whole file, only passed to mincore and unmapped here.
        unsafe {
            let map = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0);
            ensure!(map != libc::MAP_FAILED, "mapping {shard}");
            let status = libc::mincore(map, len, pages.as_mut_ptr().cast());
            libc::munmap(map, len);
            ensure!(status == 0, "mincore {shard}");
        }
        let resident = |pages: &[u8]| pages.iter().filter(|&&p| p & 1 == 1).count();
        let wanted = ranges.iter().map(|r| resident(&pages[r.clone()])).sum::<usize>();
        cached.wanted += wanted;
        cached.other += resident(&pages) - wanted;
    }
    Ok(cached)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "fitq2_load_probe SNAPSHOT [--world N] [--rank N] [--ep-groups N] [--ep-rank N] [--spark] [--layers A,B] [--dense] [--exact] [--digest]";
    let snapshot = PathBuf::from(args.next().context(usage)?);
    let (mut ep_groups, mut ep_rank) = (1, 0);
    let (mut world, mut rank, mut spark, mut layers, mut dense, mut exact, mut digest) = (1, 0, false, Vec::new(), false, false, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--world" => world = args.next().context(usage)?.parse()?,
            "--rank" => rank = args.next().context(usage)?.parse()?,
            "--ep-groups" => ep_groups = args.next().context(usage)?.parse()?,
            "--ep-rank" => ep_rank = args.next().context(usage)?.parse()?,
            "--layers" => layers = args.next().context(usage)?.split(',').map(str::to_owned).collect(),
            "--spark" => spark = true,
            "--dense" => dense = true,
            "--exact" => exact = true,
            "--digest" => digest = Some(0),
            _ => bail!("{usage}"),
        }
    }
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
    let prefixes: BTreeSet<String> = manifest.records.keys().filter_map(|n| n.split_once(".experts.").map(|(p, _)| p.to_owned())).collect();
    let abi = if layers.is_empty() { Default::default() } else { fitq2_routed_abi(&view)? };
    let routed = layers.iter().map(|layer| {
        let prefix = prefixes.iter().find(|p| p.split('.').any(|s| s == layer) && !p.contains("mtp"))
            .with_context(|| format!("no routed layer {layer}"))?;
        plan_routed_layer_staging_abi(&view, prefix, world, rank, ep_groups, ep_rank, spark, false, ExpertTileOrder::InputMajor, abi)
    }).collect::<Result<Vec<RoutedLayerStaging>>>()?;
    // The probe splits every matrix by its outputs, which not every family does, so some may not divide.
    let (mut skipped, mut staged) = (Vec::new(), Vec::new());
    if dense {
        for (name, _) in manifest.records.iter().filter(|(n, r)| matches!(r.kind, Kind::Linear { .. }) && !n.contains(".experts.")) {
            match plan_dense_projection(manifest, name, TrellisSide::Output, rank, world, None) {
                Ok(plan) => staged.push(plan),
                Err(error) => { eprintln!("not loaded: {name}: {error:#}"); skipped.push(name); }
            }
        }
    }
    let dense: Vec<DenseProjectionStaging> = staged;
    let exact: Vec<ExactTensorStaging> = if exact { plan_exact_staging(&view)? } else { Vec::new() };
    let mut jobs = Vec::new();
    for layer in &routed { jobs.extend(staging_jobs(routed_units(&layer.projections)?)); }
    jobs.extend(staging_jobs(dense_units(&dense)?));
    jobs.extend(staging_jobs(exact_units(&exact)?));
    let largest = jobs.iter().map(StagingJob::bytes).max().unwrap_or(0);
    let extents = jobs.iter().map(|job| job.extents.len()).sum::<usize>();
    let page = page_size()?;
    let read = pages(&jobs, page);
    drop(jobs);
    let total = read.values().flatten().map(Range::len).sum::<usize>();
    let before = cached(&snapshot, &read, page)?;
    let mut sink = ProbeSink { window: vec![0; WINDOW], bytes: 0, writes: 0, copying: Duration::ZERO, digest };
    let mut stager = Fitq2Stager::new(&snapshot);
    let started = Instant::now();
    let mut peak = 0;
    for layer in &routed { peak = peak.max(stager.routed_layer(layer, &mut sink)?.peak_transient_bytes); }
    if !dense.is_empty() { peak = peak.max(stager.dense_projections(&dense, &mut sink)?.peak_transient_bytes); }
    if !exact.is_empty() { peak = peak.max(stager.exact_tensors(&exact, &mut sink)?.peak_transient_bytes); }
    let seconds = started.elapsed().as_secs_f64();
    let times = stager.times();
    let after = cached(&snapshot, &read, page)?;
    println!("{}", serde_json::json!({
        "layers": routed.len(), "dense": dense.len(), "dense_not_loaded": skipped, "exact": exact.len(), "world": world, "rank": rank,
        "cached_before": format!("{}/{total} pages", before.wanted), "staged_bytes": sink.bytes, "writes": sink.writes,
        "read_bytes": times.read_bytes, "read_extents": extents, "seconds": seconds,
        "read_ahead_bytes": after.other.saturating_sub(before.other) * page,
        "gb_per_s": sink.bytes as f64 / seconds / 1e9, "lane_read_seconds": times.reading.as_secs_f64(),
        "lane_convert_seconds": times.converting.as_secs_f64(), "wait_seconds": times.waiting.as_secs_f64(),
        "copy_seconds": sink.copying.as_secs_f64(), "peak_host_bytes": peak, "largest_job_bytes": largest, "digest": sink.digest.map(|d| format!("{d:016x}")),
    }));
    Ok(())
}
