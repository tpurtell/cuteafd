//! Time the mounted FITQ 2.0 loading path of one rank up to the upload, without a graphics card. The upload is
//! replaced by the copy into an 8 MiB window that `copy_h2d` makes.
use anyhow::{Context, Result, bail, ensure};
use cuteafd_daemon_shared::shared::fitq2_staging::{
    Fitq2ArenaSink, Fitq2PartReader, Fitq2SourceReader, stage_dense_projections_from, stage_exact_tensors_from,
    stage_routed_layer_from,
};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, fitq2::Kind};
use cuteafd_loader_placement::{
    formats::fitq2::{
        DenseProjectionStaging, ExactTensorStaging, ExpertTileOrder, PhysicalPart, RoutedLayerStaging,
        plan_dense_projection, plan_exact_staging, plan_routed_layer_staging,
    },
    plan::checkpoint::{CheckpointView, CoreView},
};
use std::{collections::{BTreeMap, BTreeSet}, fs::File, os::fd::AsRawFd, path::PathBuf, time::{Duration, Instant}};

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
    fn zero_view(&mut self, view: &str, offset: usize, len: usize) -> Result<()> { self.take(view, offset, &vec![0; len]); Ok(()) }
}

struct TimedReader { inner: Fitq2SourceReader, bytes: u64, calls: u64, reading: Duration }

impl Fitq2PartReader for TimedReader {
    fn read_exact_at(&mut self, part: &PhysicalPart, offset: u64, dst: &mut [u8]) -> Result<()> {
        let started = Instant::now();
        let result = self.inner.read_exact_at(part, offset, dst);
        self.reading += started.elapsed();
        self.bytes += dst.len() as u64;
        self.calls += 1;
        result
    }
}

/// Resident and total pages of the parts a pass reads.
fn cached(snapshot: &std::path::Path, parts: &[&PhysicalPart]) -> Result<(usize, usize)> {
    let mut files = BTreeMap::<&str, Vec<u8>>::new();
    let mut seen = BTreeSet::new();
    let (mut resident, mut total) = (0, 0);
    for part in parts {
        if !seen.insert((&part.shard, part.byte_offset)) { continue; }
        if !files.contains_key(part.shard.as_str()) {
            let file = File::open(snapshot.join(&part.shard))?;
            let len = file.metadata()?.len() as usize;
            let mut pages = vec![0u8; len.div_ceil(4096)];
            // SAFETY: a private read-only mapping of the whole file, only passed to mincore and unmapped here.
            unsafe {
                let map = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd(), 0);
                ensure!(map != libc::MAP_FAILED, "mapping {}", part.shard);
                let status = libc::mincore(map, len, pages.as_mut_ptr().cast());
                libc::munmap(map, len);
                ensure!(status == 0, "mincore {}", part.shard);
            }
            files.insert(&part.shard, pages);
        }
        let range = part.byte_offset as usize / 4096..(part.byte_offset + part.byte_length).div_ceil(4096) as usize;
        total += range.len();
        resident += files[part.shard.as_str()][range].iter().filter(|p| **p & 1 == 1).count();
    }
    Ok((resident, total))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "fitq2_load_probe SNAPSHOT [--world N] [--rank N] [--spark] [--layers A,B] [--dense] [--exact] [--digest]";
    let snapshot = PathBuf::from(args.next().context(usage)?);
    let (mut world, mut rank, mut spark, mut layers, mut dense, mut exact, mut digest) = (1, 0, false, Vec::new(), false, false, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--world" => world = args.next().context(usage)?.parse()?,
            "--rank" => rank = args.next().context(usage)?.parse()?,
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
    let routed = layers.iter().map(|layer| {
        let prefix = prefixes.iter().find(|p| p.split('.').any(|s| s == layer) && !p.contains("mtp"))
            .with_context(|| format!("no routed layer {layer}"))?;
        plan_routed_layer_staging(&view, prefix, world, rank, spark, false, ExpertTileOrder::InputMajor)
    }).collect::<Result<Vec<RoutedLayerStaging>>>()?;
    let dense: Vec<DenseProjectionStaging> = if dense {
        manifest.records.iter().filter(|(n, r)| matches!(r.kind, Kind::Linear { .. }) && !n.contains(".experts."))
            .filter_map(|(n, _)| plan_dense_projection(manifest, n, TrellisSide::Output, rank, world, None).ok()).collect()
    } else { Vec::new() };
    let exact: Vec<ExactTensorStaging> = if exact { plan_exact_staging(&view)? } else { Vec::new() };
    let mut parts = Vec::new();
    for p in routed.iter().flat_map(|l| &l.projections) { parts.extend([&p.weights_part, &p.s_row_part, &p.out_signs_part, &p.in_signs_part]); }
    for p in &dense { parts.extend([&p.weights_part, &p.s_row_part, &p.out_signs_part, &p.in_signs_part]); }
    parts.extend(exact.iter().map(|t| &t.part));
    let (resident, total) = cached(&snapshot, &parts)?;
    let mut sink = ProbeSink { window: vec![0; WINDOW], bytes: 0, writes: 0, copying: Duration::ZERO, digest };
    let mut reader = TimedReader { inner: Fitq2SourceReader::new(&snapshot), bytes: 0, calls: 0, reading: Duration::ZERO };
    let started = Instant::now();
    let mut peak = 0;
    for layer in &routed { peak = peak.max(stage_routed_layer_from(&mut reader, layer, &mut sink)?.peak_transient_bytes); }
    if !dense.is_empty() { peak = peak.max(stage_dense_projections_from(&mut reader, &dense, &mut sink)?.peak_transient_bytes); }
    if !exact.is_empty() { peak = peak.max(stage_exact_tensors_from(&mut reader, &exact, &mut sink)?); }
    let seconds = started.elapsed().as_secs_f64();
    println!("{}", serde_json::json!({
        "loader": "before", "layers": routed.len(), "dense": dense.len(), "exact": exact.len(), "world": world, "rank": rank,
        "cached_before": format!("{resident}/{total} pages"), "staged_bytes": sink.bytes, "writes": sink.writes,
        "read_bytes": reader.bytes, "read_calls": reader.calls, "seconds": seconds,
        "gb_per_s": sink.bytes as f64 / seconds / 1e9, "read_seconds": reader.reading.as_secs_f64(),
        "copy_seconds": sink.copying.as_secs_f64(), "peak_host_bytes": peak, "digest": sink.digest.map(|d| format!("{d:016x}")),
    }));
    Ok(())
}
