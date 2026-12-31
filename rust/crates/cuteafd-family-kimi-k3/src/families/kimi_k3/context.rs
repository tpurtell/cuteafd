//! Once-per-rank context storage. Decode lanes and gathered prefill borrow the
//! same owner; no context allocation belongs to a request or graph variant.
use crate::shared::{memory::{device::{Allocation, Stream}, Tag}, peer_split::{context::ContextExchange, RankDevice}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_kimi_k3::families::kimi_k3::context::{gather_geometry_matches, ContextLayout};
use std::{collections::BTreeMap, rc::Rc};

#[cfg(test)]
#[path = "multirow_oracle.rs"]
pub(super) mod multirow_oracle;

pub struct Programs<'a> {
    partial: Option<([[cuteafd_ffi::KimiMlaPartial<'a>; 2]; 2],
        cuteafd_loader_kimi_k3::families::kimi_k3::context::TilePolicy)>,
    pub combine: cuteafd_ffi::programs::BoundProgram<'a>,
    pub combine_live: Option<cuteafd_ffi::programs::BoundProgram<'a>>,
    combine_live_name: &'static str,
    pub gather: Option<cuteafd_ffi::programs::BoundProgram<'a>>,
    pub sms: usize,
}

const COMBINE_LIVE_POINTERS: [&str; 7] = [
    "o0", "l0", "o1", "l1", "sink", "out", "live_rows_ptr",
];

fn validate_combine_live_spec(
    name: &str,
    spec: &cuteafd_ffi::programs::ProgramSpec,
    max_bucket_rows: usize,
) -> Result<()> {
    ensure!(
        max_bucket_rows > 0,
        "Kimi context combine {name} requires positive bucket capacity"
    );
    let pointers_match = spec.pointers.len() == COMBINE_LIVE_POINTERS.len()
        && spec.pointers.iter().map(String::as_str).eq(COMBINE_LIVE_POINTERS);
    ensure!(
        pointers_match
            && spec.scalar_kinds == b"i"
            && spec.geometry["heads"] == 48
            && spec.geometry["has_sink"] == false
            && spec.geometry["live_rows"] == true,
        "Kimi context combine {name} ABI differs"
    );
    ensure!(
        usize::try_from(spec.capacity_rows).unwrap_or(0) >= max_bucket_rows,
        "Kimi context combine {name} capacity_rows {} is smaller than largest admitted Context bucket {max_bucket_rows}",
        spec.capacity_rows
    );
    ensure!(
        spec.scratch.is_empty(),
        "Kimi context combine {name} requires unsupported scratch: {:?}",
        spec.scratch
    );
    Ok(())
}

fn load_combine_live<'a>(
    programs: &'a cuteafd_ffi::programs::Programs<'a>,
    name: &'static str,
    max_bucket_rows: usize,
) -> Result<Option<cuteafd_ffi::programs::BoundProgram<'a>>> {
    let Some(spec) = programs.spec_optional(name)? else { return Ok(None); };
    if let Err(error) = validate_combine_live_spec(name, spec, max_bucket_rows) {
        tracing::warn!(%error, name, "Kimi context live combine export unusable; bucketed decode will report it missing");
        return Ok(None);
    }
    Ok(Some(programs.bound(name, &COMBINE_LIVE_POINTERS)?))
}

impl<'a> Programs<'a> {
    pub fn load(programs: &'a cuteafd_ffi::programs::Programs<'a>,
        format: cuteafd_core::MlaKvLayout) -> Result<Self> {
        Self::load_variant(programs, format, false, 64, 64)
    }

    pub fn load_for_config(programs: &'a cuteafd_ffi::programs::Programs<'a>,
        format: cuteafd_core::MlaKvLayout,
        cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config) -> Result<Self> {
        Self::load_for_config_rows(programs, format, cfg, 64, 64)
    }

    pub fn load_for_config_rows(programs: &'a cuteafd_ffi::programs::Programs<'a>,
        format: cuteafd_core::MlaKvLayout,
        cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config,
        decode_rows: usize,
        max_bucket_rows: usize) -> Result<Self> {
        Self::load_variant(programs, format, cfg.dsa.is_some(), decode_rows, max_bucket_rows)
    }

    fn load_variant(programs: &'a cuteafd_ffi::programs::Programs<'a>,
        format: cuteafd_core::MlaKvLayout, dsa: bool, decode_rows: usize, max_bucket_rows: usize) -> Result<Self> {
        let clamped_rows = max_bucket_rows.min(decode_rows);
        let max_bucket = crate::shared::decode_graph::effective_zero_waste_row_buckets(clamped_rows)
            .last().copied().unwrap_or(clamped_rows);
        if dsa {
            let combine = programs.spec("kimik31_lse_combine2")?;
            ensure!(combine.scalar_kinds == b"i" && combine.geometry["heads"] == 48
                && combine.geometry["has_sink"] == false, "Kimi DSA context combine ABI differs");
            let name = format!("kimik31_paged_staging_gather{}", format.program_suffix());
            let gather = programs.spec(&name)?;
            ensure!(gather.scalar_kinds == b"iii" && gather_geometry_matches(format, &gather.geometry),
                "Kimi DSA context gather ABI differs");
            return Ok(Self { partial: None,
                combine: programs.bound("kimik31_lse_combine2", &["o0", "l0", "o1", "l1", "sink", "out"] )?,
                combine_live: load_combine_live(programs, "kimik31_lse_combine2_live", max_bucket)?,
                combine_live_name: "kimik31_lse_combine2_live",
                gather: Some(programs.bound(&name, &["pool", "table", "staging"] )?),
                sms: programs.library().sm_count()? });
        }
        let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(decode_rows);
        let tag = format.program_suffix();
        let combine = programs.spec("kimik3_lse_combine2")?;
        ensure!(combine.scalar_kinds == b"i" && combine.geometry["heads"] == 48
            && combine.geometry["has_sink"] == false, "Kimi context combine ABI differs");
        let gather = programs.spec(&format!("kimik3_paged_staging_gather{tag}"))?;
        ensure!(gather.scalar_kinds == b"iii" && gather_geometry_matches(format, &gather.geometry),
            "Kimi context gather ABI differs");
        let mut tiles = None;
        let partial = [8, 16].map(|tile| -> Result<_> {
            let ranges = [0, 48].map(|begin| -> Result<_> {
                let name = format!("kimik3_mla_partial{tag}_h{begin}_t{tile}_m{decode_cap}");
                let geometry = &programs.spec(&name)?.geometry;
                ensure!(geometry["heads_per_tile"] == tile, "Kimi context partial tile differs");
                let policy = cuteafd_loader_kimi_k3::families::kimi_k3::context::TilePolicy::from_geometry_rows(geometry, decode_cap)?;
                if let Some(live) = programs.spec_optional(&format!("{name}_live"))? {
                    ensure!(live.geometry["heads_per_tile"] == tile
                        && cuteafd_loader_kimi_k3::families::kimi_k3::context::TilePolicy::from_geometry_rows(&live.geometry, decode_cap)? == policy,
                        "Kimi Context live partial tile policy differs");
                }
                ensure!(tiles.as_ref().is_none_or(|expected| *expected == policy),
                    "Kimi context partial tile policies differ");
                tiles = Some(policy);
                Ok(cuteafd_ffi::KimiMlaPartial::load(programs, &name, begin, decode_cap, format)?)
            });
            let [first, second] = ranges;
            Ok([first?, second?])
        });
        let [first, second] = partial;
        Ok(Self {
            partial: Some(([first?, second?], tiles.context("Kimi context partial tile policy missing")?)),
            combine: programs.bound("kimik3_lse_combine2", &["o0", "l0", "o1", "l1", "sink", "out"] )?,
            combine_live: load_combine_live(programs, "kimik3_lse_combine2_live", max_bucket)?,
            combine_live_name: "kimik3_lse_combine2_live",
            gather: Some(programs.bound(&format!("kimik3_paged_staging_gather{tag}"), &["pool", "table", "staging"] )?),
            sms: programs.library().sm_count()?,
        })
    }

    pub fn has_live(&self) -> bool {
        self.combine_live.is_some()
            && self.partial.as_ref().is_none_or(|(partials, _)| {
                partials.iter().flatten().all(cuteafd_ffi::KimiMlaPartial::has_live)
            })
    }

    pub fn missing_live(&self) -> Vec<String> {
        let mut missing = Vec::new();
        if self.combine_live.is_none() {
            missing.push(self.combine_live_name.to_owned());
        }
        if let Some((partials, _)) = &self.partial {
            for partial in partials.iter().flatten() {
                if !partial.has_live() {
                    missing.push(partial.live_name().to_owned());
                }
            }
        }
        missing
    }

    pub fn partial(&self, rows: usize, rank: usize) -> Result<&cuteafd_ffi::KimiMlaPartial<'a>> {
        let (partial, tiles) = self.partial.as_ref().context("Kimi DSA context requires selected-token partials")?;
        partial[tiles.index(rows)?].get(rank).context("Kimi context partial head rank")
    }

    pub fn layout(programs: &cuteafd_ffi::programs::Programs<'_>,
        format: cuteafd_core::MlaKvLayout, extent: usize, rows: usize, banks: usize,
        cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config) -> Result<ContextLayout> {
        Self::layout_rows(programs, format, extent, rows, banks, cfg, 64)
    }

    pub fn layout_rows(programs: &cuteafd_ffi::programs::Programs<'_>,
        format: cuteafd_core::MlaKvLayout, extent: usize, rows: usize, banks: usize,
        cfg: &cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config, decode_rows: usize) -> Result<ContextLayout> {
        let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(decode_rows);
        let mut names = cuteafd_loader_kimi_k3::families::kimi_k3::context::program_names_for_config_rows(format, cfg, decode_rows);
        if cfg.dsa.is_some() {
            names.extend([format!("kimik31_index_producer_m{decode_cap}"), "kimik31_index_producer_m4096".into()]);
        }
        names.extend(programs.names().filter(|name| name.starts_with("dense_trellis_k6_trellis_"))
            .map(str::to_owned));
        let entries = names.iter().map(|name| -> Result<_> {
            let spec = programs.spec(name)?;
            Ok(serde_json::json!({"name": name, "geometry": spec.geometry,
                "scratch_bytes_at_capacity": spec.scratch}))
        }).collect::<Result<Vec<_>>>()?;
        let core = programs.family_metadata("dense_trellis_k6").ok();
        ContextLayout::from_manifest_for_config_rows(&serde_json::json!({"families": {"dense_trellis_k6": core}, "programs": entries}),
            format, extent, rows, banks, cfg, decode_rows)
    }
}

pub struct Rank<'a> {
    streams: Vec<Rc<Stream<'a>>>,
    workspace: BTreeMap<&'static str, Allocation<'a>>,
    staging: [Allocation<'a>; 2],
    layout: ContextLayout,
}

impl Drop for Rank<'_> {
    fn drop(&mut self) {
        for stream in &self.streams { stream.drain_or_abort("Kimi context storage readers"); }
    }
}

impl<'a> Rank<'a> {
    fn allocate(layout: &ContextLayout, streams: Vec<Rc<Stream<'a>>>) -> Result<Self> {
        let device = streams.first().context("Kimi context needs retained streams")?.device;
        ensure!(streams.iter().all(|s| s.device.id == device.id
            && std::ptr::eq(s.device.library, device.library)), "Kimi context stream device mismatch");
        let workspace = layout.workspace().into_iter().map(|(name, bytes)| -> Result<_> {
            let allocation = Allocation::new(device, bytes, Tag::workspace("kimi/context"))?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Kimi context {name} allocation differs from admission");
            Ok((name, allocation))
        }).collect::<Result<BTreeMap<_, _>>>()?;
        let buffers = layout.buffers();
        let bytes = usize::try_from(buffers.compiled_extent.div_ceil(buffers.staging_unit_rows)
            .checked_mul(buffers.staging_unit_bytes).context("Kimi context staging overflow")?)?;
        let staging = [Allocation::new(device, bytes, Tag::workspace("kimi/context-staging"))?,
            Allocation::new(device, bytes, Tag::workspace("kimi/context-staging"))?];
        let owner = Self { streams, workspace, staging, layout: layout.clone() };
        let (_, stride) = owner.layout.metadata_extent("context slots", 0)?;
        let banks = owner.buffer("context slots")?.bytes / stride;
        for bank in 0..banks {
            for name in layout.metadata_names() {
                let buffer = owner.metadata(name, bank)?;
                for stream in &owner.streams {
                    stream.device.run(|| {
                        // SAFETY: fixed admitted destination and exact stream survive
                        // all graph variants. Reserve pinned upload storage at startup.
                        unsafe { stream.device.library.reserve_h2d_ordered(buffer, stream.raw) }
                    })?;
                }
            }
        }
        if layout.dsa() {
            // Mask candidate tails before the first live selection.
            for (name, bits) in [("DSA global scores", f32::NEG_INFINITY.to_bits()),
                ("DSA global indices", u32::MAX)] {
                let buffer = owner.buffer(name)?;
                let bytes = bits.to_le_bytes().repeat(buffer.bytes / 4);
                for stream in &owner.streams {
                    stream.device.run(|| {
                        // SAFETY: startup owns this fixed destination and ordered
                        // staging retains the host bytes until the upload lands.
                        unsafe { stream.device.library.copy_h2d_ordered(buffer, &bytes, stream.raw) }
                    })?;
                }
            }
            for stream in &owner.streams { stream.drain()?; }
        }
        Ok(owner)
    }

    pub fn buffer(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        self.workspace.get(name).map(|a| a.buffer).with_context(|| format!("unknown Kimi context buffer {name}"))
    }

    pub fn metadata(&self, name: &str, bank: usize) -> Result<CuteafdDeviceBuffer> {
        let (offset, bytes) = self.layout.metadata_extent(name, bank)?;
        crate::shared::prefix::view(self.buffer(name)?, offset, bytes)
    }

    pub fn upload(&self, name: &str, bank: usize, bytes: &[u8], stream: &Stream<'_>) -> Result<()> {
        ensure!(self.streams.iter().any(|reader| std::ptr::eq(reader.as_ref(), stream)),
            "Kimi context upload stream was not retained at startup");
        let destination = self.metadata(name, bank)?;
        ensure!(bytes.len() <= destination.bytes, "Kimi context metadata exceeds admission");
        stream.device.run(|| {
            // SAFETY: startup reserved this exact destination/stream. Its owner
            // drains queued readers; ordered staging retains the host source.
            unsafe { stream.device.library.copy_h2d_ordered(destination, bytes, stream.raw) }
        })
    }

    pub fn decode(&self) -> &cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets { self.layout.decode() }

    pub fn extent(&self) -> usize { self.layout.buffers().compiled_extent as usize }

    pub fn compact_width(&self) -> usize { self.extent().div_ceil(64).div_ceil(2) }

    pub fn check_reader(&self, stream: &Rc<Stream<'a>>) -> Result<()> {
        ensure!(self.streams.iter().any(|reader| Rc::ptr_eq(reader, stream)),
            "Kimi context binding differs from retained compute stream");
        Ok(())
    }

    pub fn partial(&self, peer: bool, rows: usize) -> Result<crate::shared::peer_split::attention::Partial> {
        let decode_rows = usize::try_from(self.layout.buffers().decode_rows)?;
        ensure!((1..=decode_rows).contains(&rows), "Kimi partial output rows");
        let buffer = self.buffer(if peer { "peer-head partial" } else { "own-head partial" })?;
        Ok(crate::shared::peer_split::attention::Partial { values: buffer.ptr,
            lse: crate::shared::prefix::view(buffer, decode_rows * 48 * 512 * 2, rows * 48 * 4)?.ptr })
    }

    pub fn staging(&self, slot: usize) -> Result<CuteafdDeviceBuffer> {
        self.staging.get(slot).map(|a| a.buffer).context("Kimi context staging slot")
    }

    fn allocation_bytes(&self) -> [usize; 2] {
        [self.workspace.values().map(|a| a.buffer.bytes).sum(), self.staging.iter().map(|a| a.buffer.bytes).sum()]
    }
}

pub struct ContextOwner<'a> {
    pub ranks: [Rc<Rank<'a>>; 2],
    // Must drop before the engine's peer abort words.
    pub exchange: ContextExchange<'a>,
    caches: Option<[Rc<super::mla::CacheBank<'a>>; 2]>,
}

impl Drop for ContextOwner<'_> {
    fn drop(&mut self) {
        for rank in &self.ranks {
            for stream in &rank.streams { stream.drain_or_abort("Kimi context compute readers"); }
        }
    }
}

impl<'a> ContextOwner<'a> {
    /// Arithmetic and peer flags share each exact rank compute stream, as in
    /// GLM/V4. Joining both computes onto Kimi's ordinary exchange stream from
    /// serial rank callbacks would introduce a cross-rank event cycle.
    pub fn new(library: &'a NativeLibrary, layout: &ContextLayout,
        compute_streams: [Rc<Stream<'a>>; 2], abort: Option<[*const u32; 2]>) -> Result<Self> {
        ensure!(compute_streams.iter().all(|stream| std::ptr::eq(stream.device.library, library)),
            "Kimi context compute library mismatch");
        ensure!(compute_streams[0].device.id != compute_streams[1].device.id,
            "Kimi context needs distinct rank devices");
        let ranks = compute_streams.each_ref().map(|stream| RankDevice {
            device: stream.device.id, stream: stream.raw });
        let exchange = compute_streams[0].device.run(||
            ContextExchange::new(library, ranks, &layout.buffers(), abort))?;
        let [r0, r1] = compute_streams;
        let owner = Self { ranks: [Rc::new(Rank::allocate(layout, vec![r0])?),
            Rc::new(Rank::allocate(layout, vec![r1])?)], exchange, caches: None };
        owner.check_charges(layout)?;
        Ok(owner)
    }

    pub fn retain_caches(&mut self, caches: [Rc<super::mla::CacheBank<'a>>; 2]) -> Result<()> {
        ensure!(self.caches.is_none(), "Kimi context caches already bound");
        for rank in 0..2 {
            ensure!(caches[rank].parity() && caches[rank].format() == caches[0].format()
                && caches[rank].pages() == caches[0].pages(), "Kimi context cache ownership differs");
            caches[rank].check_reader(0, &self.ranks[rank].streams[0])?;
        }
        // Drop drains both exact reader streams before either remote source bank
        // can disappear, including when its local lane has already been dropped.
        self.caches = Some(caches);
        Ok(())
    }

    pub fn cache(&self, rank: usize, layer: usize) -> Result<CuteafdDeviceBuffer> {
        self.caches.as_ref().context("Kimi context cache readers not retained")?
            .get(rank).context("Kimi context cache rank")?.layer(layer)
    }

    /// Check actual native buffer extents, never a second estimate of the formula.
    pub fn check_charges(&self, layout: &ContextLayout) -> Result<()> {
        let storage = self.exchange.allocation_buffers();
        for rank in 0..2 {
            let [workspace, staging] = self.ranks[rank].allocation_bytes();
            for charge in layout.buffers().demands()?.iter().filter(|d| usize::from(d.gpu) == rank) {
                let actual = match charge.group.as_str() {
                    "context workspace" => workspace,
                    "context staging" => staging,
                    "context exchange" => storage[rank].bytes,
                    _ => anyhow::bail!("unknown Kimi context allocation charge"),
                };
                ensure!(actual as u64 == charge.bytes,
                    "Kimi rank {rank} {} allocation {actual} differs from charge {}", charge.group, charge.bytes);
            }
        }
        Ok(())
    }
}

/// Bounded runtime splits; live history updates metadata, not graph selection.
pub use cuteafd_loader_kimi_k3::families::kimi_k3::context::SPLIT_BUCKETS;

/// Build-time and cross-family check: validate every `dense_trellis_*_trellis_*`
/// K4/K6/K8 export in `manifest` against Kimi context startup's
/// `DecodeBuckets::from_manifest_rows` contract (`decode_route_thresholds`).
/// Returns `Ok(())` when `manifest` carries no Kimi programs (e.g., Spark or
/// single-family non-Kimi builds).
pub fn validate_manifest_decode_buckets(manifest: &serde_json::Value) -> Result<()> {
    let programs = manifest["programs"].as_array()
        .context("Kimi decode-buckets check: manifest has no programs")?;
    let mut has_kimi = false;
    for program in programs {
        let name = program["name"].as_str()
            .context("Kimi decode-buckets check: program without a name")?;
        if name.starts_with("kimik3_") || name.starts_with("kimik31_") {
            has_kimi = true;
        }
    }
    if !has_kimi {
        return Ok(());
    }
    for max_rows in [64usize, 128usize] {
        cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets::from_manifest_rows(
            manifest,
            max_rows,
        )
        .with_context(|| format!("Kimi decode-buckets validation failed (max_rows={max_rows})"))?;
    }
    Ok(())
}

pub fn split_bucket(owned_pages: usize, rows: usize, sms: usize) -> Result<usize> {
    ensure!((1..=128).contains(&rows) && sms > 0, "invalid Kimi split work geometry");
    let wave = sms.div_ceil(rows * 6);
    let work = owned_pages.div_ceil(8);
    let traversal = owned_pages.div_ceil(64);
    let wanted = wave.max(traversal).min(work).clamp(2, 16);
    Ok(SPLIT_BUCKETS.into_iter().find(|&bucket| bucket >= wanted).unwrap())
}

/// Batch-width-invariant split count for strict `spec == decode` bitwise parity:
/// depends only on the row's local context page count and static device `sms` (`cudaDevAttr`),
/// never on batch row count `M` or decode graph bucket width. Matches 1-row decode identically.
pub fn split_bucket_invariant(owned_pages: usize, sms: usize) -> Result<usize> {
    split_bucket(owned_pages, 1, sms)
}

/// Per-query causal tables contain only local page indices. Even a row whose
/// current token belongs to the peer still attends its own earlier history.
#[derive(Clone)]
pub struct DecodeRows {
    pub rows: usize,
    pub width: usize,
    pub owned_pages: usize,
    decode_limit: usize,
    slots: Vec<u8>,
    tables: Vec<u8>,
    lengths: Vec<u8>,
    offsets: Vec<u8>,
}

impl DecodeRows {
    pub fn new(rank: usize, sequences: &[super::device::SequenceRows<'_>], extent: usize,
        slots: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        Self::with_decode_limit(rank, sequences, extent, slots, pool, 64)
    }

    pub fn with_decode_limit(rank: usize, sequences: &[super::device::SequenceRows<'_>], extent: usize,
        slots: usize, pool: &cuteafd_engine::prefix::RefPagePool, decode_rows: usize) -> Result<Self> {
        Self::with_capacity(rank, sequences, extent, slots, pool, decode_rows, decode_rows)
    }

    pub fn gathered(rank: usize, sequences: &[super::device::SequenceRows<'_>], extent: usize,
        slots: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        Self::with_capacity(rank, sequences, extent, slots, pool, 4096, 64)
    }

    fn with_capacity(rank: usize, sequences: &[super::device::SequenceRows<'_>], extent: usize,
        slots: usize, pool: &cuteafd_engine::prefix::RefPagePool, capacity: usize, decode_limit: usize) -> Result<Self> {
        use crate::shared::peer_split::context::{local_pages, shard_rows};
        ensure!(rank < 2 && pool.is_parity(), "Kimi compact metadata needs two-rank parity pages");
        let rows = super::device::validate_sequence_pages_with_limit(sequences, capacity, slots, extent, decode_limit, pool)?;
        let width = extent.div_ceil(64).div_ceil(2);
        let mut result = Self { rows, width, owned_pages: 0, decode_limit, slots: Vec::with_capacity(rows * 8),
            tables: vec![0; rows * width * 4], lengths: Vec::with_capacity(rows * 4),
            offsets: (0..=rows as i32).flat_map(i32::to_le_bytes).collect() };
        let mut row = 0;
        for sequence in sequences {
            let end = sequence.start.checked_add(sequence.rows).context("Kimi compact frontier overflow")?;
            ensure!(sequence.rows > 0 && end <= extent && end.div_ceil(64) <= sequence.pages.len(),
                "Kimi compact sequence outside admitted context/pages");
            let pages = &sequence.pages[..end.div_ceil(64)];
            // Validate both parities even when this rank has no visible pages.
            let all = [local_pages(pages, 0)?, local_pages(pages, 1)?];
            for offset in 0..sequence.rows {
                let position = sequence.start + offset;
                let visible = shard_rows(position + 1, 64, rank);
                let count = visible.div_ceil(64);
                result.owned_pages = result.owned_pages.max(count);
                let physical = if position / 64 % 2 == rank {
                    i64::from(pages[position / 64] >> 1) * 64 + (position % 64) as i64
                } else { -1 };
                result.slots.extend_from_slice(&physical.to_le_bytes());
                result.lengths.extend_from_slice(&(visible as i32).to_le_bytes());
                for (column, page) in all[rank][..count].iter().enumerate() {
                    let at = (row * width + column) * 4;
                    result.tables[at..at + 4].copy_from_slice(&page.to_le_bytes());
                }
                row += 1;
            }
        }
        Ok(result)
    }

    pub fn pad(&mut self, bucket: usize) -> Result<()> {
        ensure!((self.lengths.len() / 4..=self.decode_limit).contains(&bucket), "Kimi context decode padding extent");
        self.slots.resize(bucket * 8, 0xff);
        self.tables.resize(bucket * self.width * 4, 0);
        self.lengths.resize(bucket * 4, 0);
        self.offsets = (0..=bucket as i32).flat_map(i32::to_le_bytes).collect();
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` bucket padding: masks inactive tail scalars
    /// (`slots = -1`, `lengths = 0`, monotonic singleton `offsets = 0..=bucket`)
    /// while leaving `tables` at `live * width * 4` bytes because tail rows have
    /// `lengths = 0` and `*live_rows_ptr = live` exits before indexing `tables`.
    pub fn pad_live(&mut self, bucket: usize) -> Result<()> {
        ensure!((self.lengths.len() / 4..=self.decode_limit).contains(&bucket), "Kimi context decode padding extent");
        self.slots.resize(bucket * 8, 0xff);
        self.lengths.resize(bucket * 4, 0);
        self.offsets = (0..=bucket as i32).flat_map(i32::to_le_bytes).collect();
        Ok(())
    }

    /// Encode one split count per physical launch row, including masked padding.
    /// The local causal length is authoritative; no max-context or batch-width
    /// reduction participates in this decision.
    pub fn active_splits_bytes(&self, sms: usize) -> Result<Vec<u8>> {
        ensure!(self.lengths.len().is_multiple_of(4)
            && (self.rows..=self.decode_limit).contains(&(self.lengths.len() / 4)),
            "Kimi context split vector extent");
        let mut splits = Vec::with_capacity(self.lengths.len());
        for bytes in self.lengths.chunks_exact(4) {
            let length = usize::try_from(i32::from_le_bytes(bytes.try_into().unwrap()))
                .context("negative Kimi shard length")?;
            let count = split_bucket_invariant(length.div_ceil(64), sms)? as i32;
            splits.extend_from_slice(&count.to_le_bytes());
        }
        Ok(splits)
    }

    pub fn uploads(&self) -> [(&'static str, &[u8]); 4] {
        [("context slots", &self.slots), ("compact page tables", &self.tables), ("shard lengths", &self.lengths),
            ("context offsets", &self.offsets)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_split_vector_matches_standalone_and_padding_on_both_ranks() -> Result<()> {
        use super::super::device::SequenceRows;
        // Causal windows covering a08/a20 reference-frontier transitions; the
        // standard parity pool supplies the same validated metadata as serving.
        let positions = [0, 63, 1023, 2047, 2048, 2112, 4095, 4096, 4160, 8191, 8192, 8256, 10826];
        let pages = (0..positions.len()).map(|slot| (0..170)
            .map(|page| (2 * (slot * 85 + page / 2) + page % 2) as u32).collect::<Vec<_>>()).collect::<Vec<_>>();
        // The pool extent must fit all disjoint sequence pages.
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(positions.len() * 170, 64, 0);
        pool.alloc_for(0..positions.len() * 170)?;
        let seq = positions.iter().enumerate().map(|(slot, &start)| SequenceRows {
            slot, start, rows: 1, pages: &pages[slot],
        }).collect::<Vec<_>>();
        let counts = |bytes: &[u8]| bytes.chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        for rank in 0..2 { for sms in [48, 170, 188] {
            let mixed = DecodeRows::with_decode_limit(rank, &seq, 10880, seq.len(), &pool, 128)?;
            let expected = seq.iter().map(|s| {
                let single = DecodeRows::with_decode_limit(rank, std::slice::from_ref(s), 10880, seq.len(), &pool, 128)?;
                Ok(counts(&single.active_splits_bytes(sms)?)[0])
            }).collect::<Result<Vec<_>>>()?;
            assert_eq!(counts(&mixed.active_splits_bytes(sms)?), expected);
            for (&position, &split) in positions.iter().zip(&expected) {
                let local = crate::shared::peer_split::context::shard_rows(position + 1, 64, rank);
                assert_eq!(split as usize, split_bucket_invariant(local.div_ceil(64), sms)?);
            }
            assert!(expected.windows(2).any(|w| w[0] != w[1]));
            let mut invalid = mixed.clone();
            invalid.lengths[..4].copy_from_slice(&(-1i32).to_le_bytes());
            assert!(invalid.active_splits_bytes(sms).is_err());
            assert!(mixed.active_splits_bytes(0).is_err());
            // A verify stretch straddles a parity frontier and must equal its
            // own one-row oracle at every position.
            let stretch = [SequenceRows { slot: 0, start: 2040, rows: 80, pages: &pages[0] }];
            let verified = DecodeRows::with_decode_limit(rank, &stretch, 10880, 1, &pool, 128)?;
            for (offset, split) in counts(&verified.active_splits_bytes(sms)?).into_iter().enumerate() {
                let local = crate::shared::peer_split::context::shard_rows(2041 + offset, 64, rank);
                assert_eq!(split as usize, split_bucket_invariant(local.div_ceil(64), sms)?);
            }
            for cap in [16, 64, 128] { for live in [false, true] {
                let mut padded = mixed.clone();
                if live { padded.pad_live(cap)?; } else { padded.pad(cap)?; }
                let v = counts(&padded.active_splits_bytes(sms)?);
                assert_eq!(&v[..seq.len()], &expected);
                assert!(v[seq.len()..].iter().all(|&s| s == 2));
            }}
            let reversed = seq.iter().rev().map(|s| SequenceRows { slot:s.slot, start:s.start, rows:s.rows, pages:s.pages }).collect::<Vec<_>>();
            let reverse = DecodeRows::with_decode_limit(rank, &reversed, 10880, seq.len(), &pool, 128)?;
            assert_eq!(counts(&reverse.active_splits_bytes(sms)?), expected.iter().rev().copied().collect::<Vec<_>>());
        }}
        Ok(())
    }

    #[test]
    fn k31_gathered_metadata_chunks_match_decode_and_replicated_selection() -> Result<()> {
        use super::super::device::SequenceRows;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(128, 64, 0);
        pool.alloc_for(0..128)?;
        let pages = (0..80).map(|page| (page % 2 + 2 * (39 - page / 2)) as u32).collect::<Vec<_>>();
        let start = 2041;
        let rows = 131;
        let sequences = [SequenceRows { slot: 0, start, rows, pages: &pages }];
        let i32s = |bytes: &[u8]| bytes.chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let mut shard_runs = Vec::new();
        for rank in 0..2 {
            let whole = DecodeRows::gathered(rank, &sequences, 5120, 1, &pool)?;
            for first in (0..rows).step_by(64) {
                let count = (rows - first).min(64);
                let chunk = DecodeRows::new(rank, &[SequenceRows { slot: 0, start: start + first,
                    rows: count, pages: &pages }], 5120, 1, &pool)?;
                for ((_, all), (_, part)) in whole.uploads().into_iter().take(3).zip(chunk.uploads()) {
                    let stride = all.len() / rows;
                    assert_eq!(&all[first * stride..(first + count) * stride], part);
                }
            }
            let runs = i32s(&whole.lengths).into_iter().map(|length| {
                let mut candidates = (0..length as usize).map(|local| {
                    let id = (local / 64 * 2 + rank) * 64 + local % 64;
                    // Ties exercise the total (score descending, id ascending) rule.
                    (((id * 37) % 97) as i32, id as i32)
                }).collect::<Vec<_>>();
                candidates.sort_by_key(|&(score, id)| (-score, id));
                candidates.truncate(2048);
                candidates
            }).collect::<Vec<_>>();
            shard_runs.push(runs);
        }
        let select = |range: std::ops::Range<usize>| range.map(|row| {
            let mut merged = [shard_runs[0][row].clone(), shard_runs[1][row].clone()].concat();
            merged.sort_by_key(|&(score, id)| (-score, id));
            merged.truncate(2048);
            merged.into_iter().map(|(_, id)| id).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        let single = select(0..rows);
        let chunked = (0..rows).step_by(64).flat_map(|first| select(first..(first + 64).min(rows))).collect::<Vec<_>>();
        assert_eq!(chunked, single);
        assert_eq!(select(0..rows), single, "run-to-run ordering");
        assert_eq!(select(rows - 1..rows)[0], single[rows - 1], "last prompt row is decode's rule");
        for (row, ids) in single.iter().enumerate() {
            let mut replicated = (0..start + row + 1).map(|id| (((id * 37) % 97) as i32, id as i32)).collect::<Vec<_>>();
            replicated.sort_by_key(|&(score, id)| (-score, id));
            replicated.truncate(2048);
            assert_eq!(*ids, replicated.into_iter().map(|(_, id)| id).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn k31_gathered_barrier_borrows_only_the_serial_target_query_channel() {
        let device = include_str!("device.rs");
        let engine = include_str!("engine.rs");
        let layers = include_str!("layers.rs");
        let draft = include_str!("draft.rs");
        assert!(device.contains("self.mla.parity() && self.lane_index == 0"));
        assert!(device.contains("owner.ranks[self.rank].check_reader(self.stream())?"));
        for entry in ["fn prefill_packed_heads", "fn step_device_mode"] {
            let body = engine.split(entry).nth(1).unwrap().split("    pub fn").next().unwrap();
            assert!(body.contains("self.provisional.borrow().is_none()"));
            assert!(body.contains("self.lanes.try_borrow_mut()?"));
            assert!(body.contains("draft.prepare_target()?"));
        }
        assert!(draft.contains("self.target_streams[0].raw, self.consumed.borrow().raw"));
        let pair = layers.split("fn context_pair_with").nth(1).unwrap().split("fn producer_streams").next().unwrap();
        assert!(pair.find("kernels.wait_prior_commit(reader, owner)?").unwrap()
            < pair.find("kernels.attention_commit(rank)?").unwrap());
        let select = device.split("pub fn context_dsa_chunk").nth(1).unwrap().split("pub fn context_dsa_dump").next().unwrap();
        assert!(select.find("dsa.merge.launch").unwrap() < select.find("push_query_width").unwrap());
        assert!(select.contains("context.exchange.wait_query(self.rank, slot)?"));
        assert!(!select.contains("drain()") && !select.contains("synchronize"));
        let diagnostic = device.split("pub fn context_dsa_dump").nth(1).unwrap().split("fn context_dsa_merge").next().unwrap();
        assert!(diagnostic.find("return Ok(())").unwrap() < diagnostic.find("owner.metadata").unwrap());
        assert!(diagnostic.find("return Ok(())").unwrap() < diagnostic.find("record_selected").unwrap());
        let paired = layers.rsplit("context_pair_with(&mut Pair { binding: self, layer, member: None })?;").next().unwrap();
        assert!(paired.contains("context_dsa_dump"));
        assert!(paired.find("context_dsa_dump").unwrap() < paired.find("self.publish").unwrap());
        let graph = device.split("fn graph_step(").nth(1).unwrap().split("pub fn attention(").next().unwrap();
        assert!(graph.find("if self.eager_context_dsa_diagnostic()").unwrap() < graph.find("self.graphs.take()").unwrap());
        assert!(graph.contains("ensure!(self.graph_untouched()"));
        assert!(graph.split("if self.eager_context_dsa_diagnostic()").nth(1).unwrap()
            .split("if !super::graphs::replay_allowed").next().unwrap().contains("return body(self)"));
        let warm = device.split("pub fn warm_graphs(").nth(1).unwrap().split("pub fn graph_cycle").next().unwrap();
        assert!(warm.find("if self.eager_context_dsa_diagnostic() { return Ok(0); }").unwrap()
            < warm.find("graphs.prewarm").unwrap());
        assert!(graph.contains("graphs.graph(&stream, key, step_speculative, allow_capture, pinned, || body(self))"),
            "diagnostic-off dispatch remains the ordinary graph path");
    }

    #[test]
    fn compact_decode_metadata_is_causal_and_writes_only_its_owner() -> Result<()> {
        use super::super::device::SequenceRows;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(16, 64, 0);
        pool.alloc_for(0..16)?;
        let pages = [14, 9, 4, 3, 12];
        let second = [4, 3, 12, 5];
        let sequences = [SequenceRows { slot: 0, start: 62, rows: 4, pages: &pages },
            SequenceRows { slot: 1, start: 190, rows: 4, pages: &second }];
        let decode_i64 = |bytes: &[u8]| bytes.chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let decode_i32 = |bytes: &[u8]| bytes.chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let a = DecodeRows::new(0, &sequences, 320, 2, &pool)?;
        let b = DecodeRows::new(1, &sequences, 320, 2, &pool)?;
        assert_eq!(a.width, 3);
        assert_eq!(decode_i64(&a.slots), [510, 511, -1, -1, 446, 447, -1, -1]);
        assert_eq!(decode_i64(&b.slots), [-1, -1, 256, 257, -1, -1, 128, 129]);
        assert_eq!(decode_i32(&a.lengths), [63, 64, 64, 64, 127, 128, 128, 128]);
        assert_eq!(decode_i32(&b.lengths), [0, 0, 1, 2, 64, 64, 65, 66]);
        assert_eq!(&decode_i32(&a.tables)[12..15], [2, 6, 0]);
        assert_eq!(&decode_i32(&b.tables)[18..21], [1, 2, 0]);
        let empty_peer = DecodeRows::new(1, &[SequenceRows { slot: 0, start: 0, rows: 1, pages: &pages }], 320, 2, &pool)?;
        assert_eq!(decode_i32(&empty_peer.lengths), [0]);
        assert!(empty_peer.tables.iter().all(|&b| b == 0));
        assert!(DecodeRows::new(0, &[SequenceRows { slot: 0, start: 0, rows: 1, pages: &[1] }], 320, 2, &pool).is_err());
        let aliases = [SequenceRows { slot: 0, start: 62, rows: 4, pages: &pages },
            SequenceRows { slot: 1, start: 62, rows: 4, pages: &pages }];
        assert!(DecodeRows::new(0, &aliases, 320, 2, &pool).is_err());
        pool.release(&[14]);
        assert!(DecodeRows::new(0, &sequences, 320, 2, &pool).is_err());
        Ok(())
    }

    #[test]
    fn captured_context_selector_uses_capacity_not_first_live_frontier() {
        let device = include_str!("device.rs");
        let selected = device.split("fn context_dsa_score(").nth(1).unwrap()
            .split("fn context_dsa_produce_gathered(").next().unwrap();
        assert!(selected.contains("table_width: width, table_stride: width"));
        assert!(!selected.contains("self.context_pages"),
            "a Context graph freezes scalar launch arguments at capture");
        let admitted_pages = 8192usize;
        let captured_width = admitted_pages;
        for live_tokens in [0usize, 1, 64, 65, 1275, 1298, 4280, 8320] {
            let eager = 0..live_tokens;
            let replay = (0..captured_width * 64).take(live_tokens);
            assert!(eager.eq(replay), "empty-captured selector lost grown history");
        }
    }

    #[test]
    fn sequential_decode_appends_match_gathered_owner_slots_and_frontiers() -> Result<()> {
        use super::super::device::SequenceRows;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(128, 64, 0);
        pool.alloc_for(0..128)?;
        let pages = (0..80).map(|page| (page % 2 + 2 * (39 - page / 2)) as u32).collect::<Vec<_>>();
        let i64s = |bytes: &[u8]| bytes.chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let i32s = |bytes: &[u8]| bytes.chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        for start in [62, 63, 64, 1275, 1298, 4280] {
            let whole = [0, 1].map(|rank| DecodeRows::gathered(rank,
                &[SequenceRows { slot: 0, start, rows: 4, pages: &pages }], 5120, 1, &pool));
            let [a, b] = whole;
            let whole = [a?, b?];
            let mut writes = [std::collections::BTreeMap::new(), std::collections::BTreeMap::new()];
            for position in start..start + 4 {
                let mut total_visible = 0;
                for rank in 0..2 {
                    let append = DecodeRows::new(rank,
                        &[SequenceRows { slot: 0, start: position, rows: 1, pages: &pages }], 5120, 1, &pool)?;
                    let slot = i64s(&append.slots)[0];
                    let visible = i32s(&append.lengths)[0] as usize;
                    total_visible += visible;
                    let row = position - start;
                    assert_eq!(slot, i64s(&whole[rank].slots)[row]);
                    assert_eq!(visible, i32s(&whole[rank].lengths)[row] as usize);
                    assert_eq!(&append.tables[..], &whole[rank].tables[row * append.width * 4..(row + 1) * append.width * 4]);
                    if position / 64 % 2 == rank {
                        let physical = i64::from(pages[position / 64] >> 1) * 64 + (position % 64) as i64;
                        assert_eq!(slot, physical);
                        assert!(writes[rank].insert(slot, position).is_none());
                    } else {
                        assert_eq!(slot, -1);
                    }
                }
                assert_eq!(total_visible, position + 1);
            }
            assert_eq!(writes.iter().map(|rank| rank.len()).sum::<usize>(), 4);
        }
        Ok(())
    }

    #[test]
    fn padded_decode_rows_preserve_live_metadata_and_mask_inactive_rows() -> Result<()> {
        use super::super::device::SequenceRows;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(4, 64, 0);
        pool.alloc_for(0..4)?;
        let decode = cuteafd_loader_kimi_k3::families::kimi_k3::context::DecodeBuckets::from_manifest(
            &serde_json::json!({"programs":[{"name":"dense_trellis_k6_trellis_mla_q_a_mcg",
                "geometry":{"bits":6,"decode_route_thresholds":[8,16,32,48]}}]}))?;
        for rank in 0..2 { for rows in 1..=64 {
            let bucket = decode.bucket(rows)?;
            assert!(bucket >= rows && decode.plain().contains(&bucket));
            let mut metadata = DecodeRows::new(rank,
                &[SequenceRows { slot: 0, start: 0, rows, pages: &[0] }], 256, 1, &pool)?;
            let original = [metadata.slots.clone(), metadata.tables.clone(), metadata.lengths.clone()];
            let owned = metadata.owned_pages;
            metadata.pad(bucket)?;
            assert_eq!(metadata.rows, rows);
            assert_eq!(metadata.owned_pages, owned);
            for ((_, padded), live) in metadata.uploads().into_iter().zip(&original) {
                assert_eq!(&padded[..live.len()], live);
            }
            assert!(metadata.slots[rows * 8..].iter().all(|&byte| byte == 0xff));
            assert!(metadata.tables[rows * metadata.width * 4..].iter().all(|&byte| byte == 0));
            assert!(metadata.lengths[rows * 4..].iter().all(|&byte| byte == 0));
            assert_eq!(metadata.offsets.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>(), (0..=bucket as i32).collect::<Vec<_>>());
            metadata.pad(bucket)?;
            if bucket > rows { assert!(metadata.pad(rows).is_err()); }
            assert!(metadata.pad(65).is_err());
        }}
        assert!(decode.bucket(0).is_err());
        assert!(decode.bucket(65).is_err());
        Ok(())
    }

    #[test]
    fn pad_live_masks_tail_scalars_without_padding_compact_page_tables() -> Result<()> {
        use super::super::device::SequenceRows;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(4, 64, 0);
        pool.alloc_for(0..4)?;
        for rank in 0..2 {
            let mut metadata = DecodeRows::new(rank,
                &[SequenceRows { slot: 0, start: 0, rows: 5, pages: &[0] }], 256, 1, &pool)?;
            let orig_slots = metadata.slots.clone();
            let orig_tables = metadata.tables.clone();
            let orig_lengths = metadata.lengths.clone();
            metadata.pad_live(16)?;
            assert_eq!(metadata.rows, 5);
            assert_eq!(&metadata.slots[..orig_slots.len()], &orig_slots[..]);
            assert_eq!(&metadata.lengths[..orig_lengths.len()], &orig_lengths[..]);
            assert!(metadata.slots[5 * 8..].iter().all(|&byte| byte == 0xff));
            assert_eq!(metadata.slots.len(), 16 * 8);
            assert!(metadata.lengths[5 * 4..].iter().all(|&byte| byte == 0));
            assert_eq!(metadata.lengths.len(), 16 * 4);
            assert_eq!(metadata.tables, orig_tables, "live compact page tables must not zero-pad dead tail rows");
            assert_eq!(metadata.offsets.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>(), (0..=16i32).collect::<Vec<_>>());
            assert!(metadata.pad_live(4).is_err());
            assert!(metadata.pad_live(65).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires K3.1 checkpoint, two RTX GPUs, and matching WIP native programs"]
    fn k31_context_prefill_host_restore_matches_scratch_index_and_mla_on_both_ranks() -> Result<()> {
        context_prefill_host_restore(cuteafd_core::MlaKvLayout::Fp8)
    }

    #[test]
    #[ignore = "private cache bytes only, requires sealed checkpoint inputs, candidate native programs and two RTX GPUs"]
    fn bms_i4m_context_prefill_restore() -> Result<()> {
        context_prefill_host_restore(cuteafd_core::MlaKvLayout::I4m)
    }

    #[test]
    #[ignore = "private cache bytes only, requires sealed checkpoint inputs, candidate native programs and two RTX GPUs"]
    fn bms_i4m_rope_i8_context_prefill_restore() -> Result<()> {
        context_prefill_host_restore(cuteafd_core::MlaKvLayout::I4mRopeI8)
    }

    fn context_prefill_host_restore(cache_format: cuteafd_core::MlaKvLayout) -> Result<()> {
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
        use cuteafd_hostcache::{config::Config, copy::Stream as CopyStream};
        use std::{path::PathBuf, sync::Arc};
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("Kimi cache oracle requires an isolated process"))?;
        let bms = cache_format.is_bms();
        let (checkpoint, tokens) = if bms {
            // Reuse only the pinned checkpoint view and fidelity window of the FP8 capture.
            let path = PathBuf::from(std::env::var("CUTEAFD_KIMI_BMS_CAPTURE_PACKET")?);
            let (packet, tokens, _) = super::super::bms::capture::packet(&path, 129)?;
            let view = super::super::bms::capture::check_view(&packet)?;
            let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(
                cuteafd_loader_kimi_k3::FAMILIES, &view, false, false)?;
            (checkpoint, tokens)
        } else {
            let snapshot = PathBuf::from(std::env::var("CUTEAFD_GOLDEN_SNAPSHOT")?);
            let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(
                cuteafd_loader_kimi_k3::FAMILIES, &snapshot, false, false)?;
            (checkpoint, (0..131).map(|token| 1000 + token).collect::<Vec<u32>>())
        };
        let full = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        ensure!(bms || full.dsa.is_some(), "K3.1 checkpoint required");
        let cfg = super::super::admission::prefix(&full, 8)?;
        assert_eq!(cfg.mla_layers(), 2);
        let manifest = PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?);
        let native = PathBuf::from(std::env::var("CUTEAFD_NATIVE_LIB")?);
        let library = if bms {
            super::super::startup::preflight(&checkpoint, &manifest, &native)?;
            Arc::new(cuteafd_ffi::test_support::load_sealed_library(&native)?)
        } else {
            // SAFETY: all native owners retain this sealed library through teardown.
            Arc::new(unsafe { NativeLibrary::load(&native)? })
        };
        let programs = library.programs()?.with_manifest(&manifest)?;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let options = super::super::startup::Options { token_select: crate::shared::token_io::SelectPlacement::Device, media: None,
                    role: super::super::startup::Role::Golden { skip_routed_experts: true },
                    expert_usage: false, expert_usage_reader: Default::default(), cache_format,
                    devices: [0, 1], attention: Some(cuteafd_loader_placement::placement::AttentionPlacement::Context),
                    native_lib: &native, manifest: &manifest, peers: vec![], rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting::Auto,
                    rows: 256, waves: 1, prefill_rows: Some(256), slots: 2, marks: crate::families::kimi_k3::startup::Marks::Fixed(2), max_context: 8192,
                    context: cuteafd_loader_placement::placement::planner::Context::pinned(8192), pool_tokens: Some(8192),
                    graphs: !bms, decode_graphs: !bms, decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets::Auto, ffn_mode: Default::default(), hosted_layers: None, draft: None, verify_rows: 0, decode_rows: 64, prefix: None,
                    prove_serve_admission: false,
            };
            let loaded = if bms {
                super::super::startup::load_bms_prefill(&library, &programs, &checkpoint, &full, &cfg, options)?
            } else {
                super::super::startup::load(&library, &programs, &checkpoint, &full, &cfg, options)?
            };
            let engine = loaded.engine;
            let family = engine.prefix_family()?;
            let layout = family.layout();
            let chunk = layout.mark_bytes.max(layout.page_bytes) as u64;
            let copy = crate::shared::prefix::CudaCopyEngine::registered_owned(&library, family.snapshot_owners())?;
            let mut cache = PrefixCache::new(layout, PrefixConfig { entries: 8, mark_slots: 2,
                keep_logits: true, min_tokens: 1 }, Some((Config { bytes: chunk * 6, chunk_bytes: chunk,
                    min_tokens: 1, ..Default::default() }, copy)))?;
            let build = |units| super::super::prefix::Placement { media_spans: Vec::new(), units, slot: 0, len: 0, state_len: 0 };
            let mut placement = cache.admit(&family, &tokens, 132, false, build)?.placement;
            engine.prefill_packed(&mut [(&mut placement, &tokens)], cache.pool(), &mut |_, _| Ok(Ok(())))?;
            let scratch = family.page_images(&placement)?;
            let digest = family.live_digest(&placement)?;
            // Three parity pages, with a separate BMS header on the final partial page.
            let segments = 1 + 2 * usize::from(full.dsa.is_some());
            assert_eq!(scratch.iter().map(Vec::len).collect::<Vec<_>>(),
                [(2 * segments + usize::from(bms)) * cfg.mla_layers(), segments * cfg.mla_layers()]);
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &placement, After::from_logits(&[1., 2.], true))?);
            cache.host_engine_mut().context("host prefix copy engine")?.synchronize(CopyStream::Store)?;
            cache.tick();
            cache.release(&family, &placement.units)?;
            if bms {
                // tick released the staging mark. Only the pages remain on device.
                assert_eq!(cache.stats().marks_on_host, 1);
                engine.reset_cold_state()?;
                family.poison_open_slot(placement.slot)?;
                let hit = cache.admit(&family, &tokens, 132, false, build)?;
                assert_eq!(hit.resume, tokens.len());
                assert!(hit.source.as_ref().is_some_and(|source| source.host));
                assert_eq!(cache.stats().host_promotions, 0);
                assert_eq!(family.live_digest(&hit.placement)?, digest, "resident pages and host mark");
                cache.release(&family, &hit.placement.units)?;
                family.poison_open_slot(placement.slot)?;
            }
            cache.clear(&family)?;
            engine.reset_cold_state()?;
            family.poison_mla_and_index_pages()?;
            let poisoned = family.page_images(&placement)?;
            assert!(poisoned.iter().flatten().flatten().all(|&byte| byte == 0xa5));
            let hit = cache.admit(&family, &tokens, 132, false, build)?;
            assert_eq!(hit.resume, tokens.len());
            assert!(hit.source.as_ref().is_some_and(|source| source.host));
            assert_eq!(cache.stats().host_promotions, 1);
            assert_eq!(family.page_images(&hit.placement)?, scratch, "both ranks: actual prefill index keys/scales and MLA restore exactly");
            assert_eq!(family.live_digest(&hit.placement)?, digest, "actual prefill recurrent state and index/MLA cache bytes");
            cache.release(&family, &hit.placement.units)?;
            cache.clear(&family)?;
            // A new cache has no host hit: recompute with the same shape and
            // compare actual cache bytes, not logits or future greedy text.
            drop(cache);
            let mut cache = PrefixCache::<crate::shared::prefix::CudaCopyEngine<'_>, super::super::prefix::SnapshotMeta>::new(
                layout, PrefixConfig { entries: 8, mark_slots: 2, keep_logits: true, min_tokens: 1 }, None)?;
            engine.reset_cold_state()?;
            let fresh = cache.admit(&family, &tokens, 132, false, build)?;
            assert_eq!(fresh.resume, 0);
            let mut fresh = fresh.placement;
            engine.prefill_packed(&mut [(&mut fresh, &tokens)], cache.pool(), &mut |_, _| Ok(Ok(())))?;
            assert_eq!(family.page_images(&fresh)?, scratch, "scratch prefill index/MLA determinism on each owner");
            if bms {
                assert_eq!(family.live_digest(&fresh)?, digest, "BMS scratch prefill determinism");
                // With no host tier the captured mark must stay on device.
                assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &fresh, After::from_logits(&[1., 2.], true))?);
            }
            cache.release(&family, &fresh.units)?;
            if bms {
                engine.reset_cold_state()?;
                family.poison_open_slot(fresh.slot)?;
                let hit = cache.admit(&family, &tokens, 132, false, build)?;
                assert_eq!(hit.resume, tokens.len());
                assert!(hit.source.as_ref().is_some_and(|source| !source.host));
                assert_eq!(family.live_digest(&hit.placement)?, digest, "device mark restore");
                cache.release(&family, &hit.placement.units)?;
            }
            cache.clear(&family)?;
            if bms {
                use crate::shared::qwen::scheduler::{Backend, Verified};
                use super::super::backend::{DraftState, KimiBackend};
                use cuteafd_ffi::expert_usage::UsagePhase;
                let backend = KimiBackend::new(&engine)?;
                assert!(backend.bms_pages() && backend.bms_sealer().is_none());
                // Verify different lengths on the same owner. The second
                // proposal must survive rejection and cancellation in other
                // slots without compacting KDA replay or MLA record offsets.
                let mut reference_bits = Vec::new();
                let mut reference_states = Vec::new();
                let other = &tokens[64..128];
                for verify in [false, true] {
                    engine.reset_cold_state()?;
                    let mut left = cache.admit(&family, &tokens, 132, false, build)?.placement;
                    let mut right = cache.admit(&family, other, 132, false, |units|
                        super::super::prefix::Placement { slot: 1, ..build(units) })?.placement;
                    for (member, prompt) in [(&mut left, &tokens[..60]), (&mut right, &other[..61])] {
                        engine.prefill_packed(&mut [(member, prompt)], cache.pool(), &mut |_, _| Ok(Ok(())))?
                            .pop().context("missing verify member prefill")??;
                    }
                    let a = &tokens[60..64];
                    let b = &other[61..64];
                    if !verify {
                        for (member, rows) in [(&mut right, b), (&mut left, a)] {
                            for row in rows.chunks_exact(1) {
                                let logits = engine.step_device(UsagePhase::Decode,
                                    &mut [(&mut *member, row)], cache.pool(), 1, false)?;
                                reference_bits.extend(logits.to_host(engine.library())?.into_iter().map(f32::to_bits));
                                reference_states.push(family.live_digest(member)?);
                            }
                        }
                    } else {
                        let before = [family.live_digest(&left)?, family.live_digest(&right)?];
                        assert!(backend.verify_device(&mut [(&mut right, b), (&mut left, &tokens[60..65])],
                            true, cache.pool()).is_err());
                        let logits = backend.verify_device(&mut [(&mut right, b), (&mut left, a)], true, cache.pool())?.context("missing packed logits")?;
                        assert!(logits.to_host(engine.library())?.into_iter().map(f32::to_bits)
                            .eq(reference_bits.iter().copied()), "Kimi batched verify changed decode logits");
                        assert_eq!([family.live_digest(&left)?, family.live_digest(&right)?], before);
                        right.len += 1;
                        left.len += 4;
                        backend.accept(&mut [
                            Verified { placement: &mut right, seq: &mut DraftState::default(), start: 61, history: (), rows: b,
                                first_row: 0, kept: Some((1, 0)), finished: false, neural: false },
                            Verified { placement: &mut left, seq: &mut DraftState::default(), start: 60, history: (), rows: a,
                                first_row: 3, kept: Some((4, 0)), finished: false, neural: false },
                        ], true)?;
                        assert_eq!(family.live_digest(&left)?, reference_states[6]);
                        assert_eq!(family.live_digest(&right)?, reference_states[0]);

                        // Cancel the first member. The surviving second member
                        // still starts at row one in the original replay.
                        backend.verify_device(&mut [(&mut left, &tokens[64..65]), (&mut right, &b[1..])],
                            true, cache.pool())?;
                        backend.cancel(&left)?;
                        right.len += 1;
                        backend.accept(&mut [Verified { placement: &mut right, seq: &mut DraftState::default(),
                            start: 62, history: (), rows: &b[1..], first_row: 1, kept: Some((1, 0)),
                            finished: false, neural: false }], true)?;
                        assert_eq!(family.live_digest(&left)?, reference_states[6]);
                        assert_eq!(family.live_digest(&right)?, reference_states[1]);

                        // Discard one complete proposal while sealing the other.
                        backend.verify_device(&mut [(&mut left, &tokens[64..66]), (&mut right, &b[2..])],
                            true, cache.pool())?;
                        right.len += 1;
                        backend.accept(&mut [
                            Verified { placement: &mut left, seq: &mut DraftState::default(), start: 64, history: (), rows: &tokens[64..66],
                                first_row: 0, kept: None, finished: true, neural: false },
                            Verified { placement: &mut right, seq: &mut DraftState::default(), start: 63, history: (), rows: &b[2..],
                                first_row: 2, kept: Some((1, 0)), finished: false, neural: false },
                        ], true)?;
                        assert_eq!((left.len, left.state_len), (0, 0));
                        assert_eq!(family.live_digest(&right)?, reference_states[2]);
                    }
                    cache.release(&family, &left.units)?;
                    cache.release(&family, &right.units)?;
                }

                // A singleton takes run_units. Reject the last two proposed
                // rows on rank 1, then score their replacements through the
                // page seal and read the sealed page on the very next step.
                let mut plain = Vec::new();
                for verify in [false, true] {
                    engine.reset_cold_state()?;
                    let mut p = cache.admit(&family, &tokens, 132, false, build)?.placement;
                    engine.prefill_packed(&mut [(&mut p, &tokens[..124])], cache.pool(), &mut |_, _| Ok(Ok(())))?
                        .pop().context("missing singleton prefill")??;
                    if !verify {
                        for row in tokens[124..129].chunks_exact(1) {
                            let logits = backend.verify_device(&mut [(&mut p, row)], false, cache.pool())?
                                .context("missing singleton decode")?;
                            let bits = logits.to_host(engine.library())?.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                            plain.push((bits, family.live_digest(&p)?));
                        }
                    } else {
                        let before = family.live_digest(&p)?;
                        let proposal = [&tokens[124..126], &tokens[60..62]].concat();
                        let logits = backend.verify_device(&mut [(&mut p, &proposal)], true, cache.pool())?
                            .context("missing singleton verify")?;
                        assert_eq!(logits.rows, 4);
                        let kept = plain[..2].iter().flat_map(|(bits, _)| bits.iter().copied());
                        assert!(logits.to_host(engine.library())?.into_iter().take(2 * logits.vocab)
                            .map(f32::to_bits).eq(kept), "Kimi singleton verify changed accepted logits");
                        assert_eq!(family.live_digest(&p)?, before);
                        p.len += 2;
                        backend.accept(&mut [Verified { placement: &mut p, seq: &mut DraftState::default(),
                            start: 124, history: (), rows: &proposal, first_row: 0, kept: Some((2, 0)),
                            finished: false, neural: false }], true)?;
                        assert_eq!(family.live_digest(&p)?, plain[1].1);
                        assert!(backend.score_device(&mut [(&mut p, &tokens[126..129])], cache.pool()).is_err());
                        assert_eq!((p.len, p.state_len), (126, 126));
                        for (span, expected) in [(126..128, 2..4), (128..129, 4..5)] {
                            let logits = crate::shared::qwen::scheduler::score_appended(
                                &backend, &mut p, &tokens[span], cache.pool())?.context("missing singleton scores")?;
                            let reference = &plain[expected];
                            assert!(logits.to_host(engine.library())?.into_iter().map(f32::to_bits)
                                .eq(reference.iter().flat_map(|(bits, _)| bits.iter().copied())),
                                "Kimi singleton scoring changed decode logits");
                            assert_eq!(family.live_digest(&p)?, reference.last().unwrap().1);
                        }
                    }
                    cache.release(&family, &p.units)?;
                }

                // Complete opposite parity pages together. Immediately read
                // both via packed decode, without a digest, host copy or
                // synchronization between acceptance and the peer gathers.
                let mut follow = Vec::new();
                for verify in [false, true] {
                    engine.reset_cold_state()?;
                    let mut left = cache.admit(&family, &tokens, 132, false, build)?.placement;
                    let mut right = cache.admit(&family, &tokens, 132, false, |units|
                        super::super::prefix::Placement { slot: 1, ..build(units) })?.placement;
                    for (p, start) in [(&mut left, 63), (&mut right, 127)] {
                        engine.prefill_packed(&mut [(&mut *p, &tokens[..start])], cache.pool(), &mut |_, _| Ok(Ok(())))?
                            .pop().context("missing parity prefill")??;
                        if !verify {
                            for i in start..=start + 1 {
                                let logits = backend.verify_device(&mut [(&mut *p, &tokens[i..=i])],
                                    false, cache.pool())?.context("missing plain decode")?;
                                if i > start {
                                    follow.extend(logits.to_host(engine.library())?.into_iter().map(f32::to_bits));
                                }
                            }
                        }
                    }
                    if verify {
                        let a = &tokens[63..64];
                        let b = &tokens[127..128];
                        backend.verify_device(&mut [(&mut left, a), (&mut right, b)], true, cache.pool())?;
                        left.len += 1;
                        right.len += 1;
                        backend.accept(&mut [
                            Verified { placement: &mut left, seq: &mut DraftState::default(), start: 63, history: (),
                                rows: a, first_row: 0, kept: Some((1, 0)), finished: false, neural: false },
                            Verified { placement: &mut right, seq: &mut DraftState::default(), start: 127, history: (),
                                rows: b, first_row: 1, kept: Some((1, 0)), finished: false, neural: false },
                        ], true)?;
                        let logits = backend.verify_device(&mut [(&mut left, &tokens[64..65]),
                            (&mut right, &tokens[128..129])], false, cache.pool())?.context("missing post-seal logits")?;
                        assert!(logits.to_host(engine.library())?.into_iter().map(f32::to_bits)
                            .eq(follow.iter().copied()), "Kimi peer read stale accepted pages");
                    }
                    cache.release(&family, &left.units)?;
                    cache.release(&family, &right.units)?;
                }
            }
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires two peer-capable CUDA GPUs and the K3.1 WIP native library"]
    fn k31_native_chunked_parity_select_matches_single_shot_and_decode() -> Result<()> {
        use crate::shared::memory::device::Device;
        use cuteafd_ffi::{KimiCandidateBatch, KimiCandidateMerge, KimiIndexMode, KimiIndexSelection, KimiIndexTopK};
        // SAFETY: all programs and GPU owners are destroyed before this WIP library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let programs = library.programs()?.with_manifest(std::path::Path::new(&std::env::var("CUTEAFD_PROGRAM_MANIFEST")?))?;
        for id in 0..2 {
            Device { library: &library, id }.run(|| {
                KimiIndexTopK::load(&programs, 64, 16384, KimiIndexMode::Decode, true)?;
                KimiIndexTopK::load(&programs, 4096, 16384, KimiIndexMode::Prefill, true)?;
                KimiCandidateMerge::load(&programs)?;
                Ok(())
            })?;
        }
        let decode = KimiIndexTopK::load(&programs, 64, 16384, KimiIndexMode::Decode, true)?;
        decode.bind_admitted_pages(8192)?;
        let prefill = KimiIndexTopK::load(&programs, 4096, 16384, KimiIndexMode::Prefill, true)?;
        let merge = KimiCandidateMerge::load(&programs)?;
        let rows = 131;
        let pages = 600;
        let width = pages / 2;
        let start = 32041;
        let streams = [0, 1].map(|id| Stream::new(Device { library: &library, id }).map(Rc::new));
        let [s0, s1] = streams;
        let streams = [s0?, s1?];
        let ranks = streams.each_ref().map(|stream| RankDevice { device: stream.device.id, stream: stream.raw });
        let buffers = cuteafd_loader_placement::placement::ContextBuffers {
            query_row_bytes: 48 * 576 * 2, partial_row_bytes: 48 * (512 * 2 + 4),
            candidate_row_bytes: 2048 * 8, decode_rows: 64, lanes: 1, ..Default::default() };
        let exchange = ContextExchange::new(&library, ranks, &buffers, None)?;
        let upload = |rank: usize, bytes: &[u8]| -> Result<Allocation<'_>> {
            let owner = Allocation::new(streams[rank].device, bytes.len().max(16), crate::shared::memory::TEST)?;
            streams[rank].device.run(|| library.copy_h2d(owner.buffer, bytes))?;
            Ok(owner)
        };
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; buffer.bytes];
            Device { library: &library, id: buffer.device_id }.run(|| library.copy_d2h_quiescent(&mut bytes, buffer))?;
            Ok(bytes)
        };
        let ints = |values: Vec<i32>| values.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>();
        let mut full_cache = vec![0; pages * 8448];
        for token in 0..pages * 64 {
            let page = token / 64;
            let row = token % 64;
            full_cache[page * 8448 + row * 128..page * 8448 + (row + 1) * 128].fill(0x38);
            full_cache[page * 8448 + 8192 + row * 4..page * 8448 + 8192 + (row + 1) * 4]
                .copy_from_slice(&((token + 1) as f32 / 4096.0).to_le_bytes());
        }
        let query = upload(0, &vec![0x38; rows * 4096])?;
        let weights = upload(0, &1f32.to_le_bytes().repeat(rows * 32))?;
        let cache = upload(0, &full_cache)?;
        let table = upload(0, &ints((0..pages as i32).collect()))?;
        let frontiers = upload(0, &ints((0..rows).map(|row| (start + row + 1) as i32).collect()))?;
        let reference = upload(0, &vec![0; rows * 2048 * 4])?;
        let reference_scores = upload(0, &vec![0; rows * 2048 * 4])?;
        let scratch = upload(0, &vec![0; prefill.scratch_bytes().max(decode.scratch_bytes())])?;
        streams[0].device.run(|| Ok(prefill.launch(KimiIndexSelection {
            rows, cache_pages: pages, table_width: pages, table_stride: pages, page_stride: 1, page_offset: 0,
            query_fp8: query.buffer, head_weights: weights.buffer, cache: cache.buffer, table: table.buffer,
            lengths: frontiers.buffer, indices: reference.buffer, scores: reference_scores.buffer,
            scratch: scratch.buffer,
        }, streams[0].raw)?))?;
        streams[0].drain()?;
        let expected = read(reference.buffer)?;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for rank in 0..2 {
            let compact = (0..width).map(|page| (width - page - 1) as i32).collect::<Vec<_>>();
            let mut cache = vec![0; width * 8448];
            for (logical, physical) in compact.iter().enumerate() {
                cache[*physical as usize * 8448..(*physical as usize + 1) * 8448]
                    .copy_from_slice(&full_cache[(2 * logical + rank) * 8448..(2 * logical + rank + 1) * 8448]);
            }
            inputs.push([
                upload(rank, &vec![0x38; rows * 4096])?, upload(rank, &1f32.to_le_bytes().repeat(rows * 32))?,
                upload(rank, &cache)?, upload(rank, &ints(compact.repeat(rows)))?,
                upload(rank, &ints((0..rows).map(|row| crate::shared::peer_split::context::shard_rows(start + row + 1, 64, rank) as i32).collect()))?,
                upload(rank, &vec![0; scratch.buffer.bytes])?,
            ]);
            outputs.push((0..6).map(|i| upload(rank, &vec![0; if i == 5 { 64 * 4 } else { rows * 2048 * 4 }]))
                .collect::<Result<Vec<_>>>()?);
        }
        for repeat in 0..2 {
            for first in (0..rows).step_by(64) {
                let count = (rows - first).min(64);
                for rank in 0..2 {
                    let input = &inputs[rank];
                    let output = &outputs[rank];
                    let part = |i: usize, stride| crate::shared::prefix::view(input[i].buffer, first * stride, count * stride);
                    let scores = crate::shared::prefix::view(output[0].buffer, first * 2048 * 4, count * 2048 * 4)?;
                    let indices = crate::shared::prefix::view(output[1].buffer, first * 2048 * 4, count * 2048 * 4)?;
                    streams[rank].device.run(|| Ok(decode.launch(KimiIndexSelection {
                        rows: count, cache_pages: width,
                        table_width: if repeat == 0 { width } else {
                            crate::shared::peer_split::context::shard_rows(start + first + count, 64, rank).div_ceil(64).max(1)
                        }, table_stride: width,
                        page_stride: 2, page_offset: rank, query_fp8: part(0, 4096)?, head_weights: part(1, 32 * 4)?,
                        cache: input[2].buffer, table: part(3, width * 4)?, lengths: part(4, 4)?,
                        indices, scores, scratch: input[5].buffer,
                    }, streams[rank].raw)?))?;
                    exchange.push_candidates(rank, 0, scores.ptr, indices.ptr, count)?;
                    let (scores, indices) = exchange.wait_candidates(rank, 0)?;
                    let received = |ptr| CuteafdDeviceBuffer { ptr, bytes: count * 4096 * 4, device_id: rank as i32, flags: 0 };
                    streams[rank].device.run(|| Ok(merge.launch(KimiCandidateBatch {
                        rows: count, table_stride: width, rank, scores: received(scores), indices: received(indices),
                        output_scores: crate::shared::prefix::view(output[2].buffer, first * 2048 * 4, count * 2048 * 4)?,
                        output_indices: crate::shared::prefix::view(output[3].buffer, first * 2048 * 4, count * 2048 * 4)?,
                        table: part(3, width * 4)?, local_slots: output[4].buffer, local_lengths: output[5].buffer,
                    }, streams[rank].raw)?))?;
                    exchange.push_query_width(rank, 0, input[0].buffer.ptr, 16, 1, 16)?;
                    exchange.wait_query(rank, 0)?;
                }
            }
            for stream in &streams { stream.drain()?; }
            for rank in 0..2 {
                assert_eq!(read(outputs[rank][3].buffer)?, expected, "rank {rank}, repeat {repeat}: chunked parity vs single-shot replicated");
                assert_eq!(read(outputs[rank][2].buffer)?, read(reference_scores.buffer)?, "merged scores");
            }
        }
        // The final prefill row goes through exactly the decode producer/selector
        // route; assert its ordered ids, not merely the selected set.
        let last = &expected[(rows - 1) * 2048 * 4..];
        let ids = last.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(ids, (start + rows - 2048..start + rows).rev().map(|id| id as i32).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    #[ignore = "requires two peer-capable CUDA GPUs and the K3.1 WIP native library"]
    fn k31_gathered_query_ack_aborts_without_an_unmatched_peer() -> Result<()> {
        use crate::shared::{memory::device::Device, peer_split::PeerExchange};
        // SAFETY: the matching WIP library remains live through all native owners.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let streams = [0, 1].map(|id| Stream::new(Device { library: &library, id }).map(Rc::new));
        let [s0, s1] = streams;
        let streams = [s0?, s1?];
        let ranks = streams.each_ref().map(|stream| RankDevice { device: stream.device.id, stream: stream.raw });
        let peer = PeerExchange::new_abortable(&library, ranks, 2, 256, 256)?;
        let buffers = cuteafd_loader_placement::placement::ContextBuffers {
            query_row_bytes: 48 * 576 * 2, partial_row_bytes: 48 * (512 * 2 + 4),
            candidate_row_bytes: 2048 * 8, decode_rows: 64, lanes: 1, ..Default::default() };
        let exchange = ContextExchange::new(&library, ranks, &buffers,
            Some([peer.abort_word(0)?.context("rank zero abort word")?, peer.abort_word(1)?.context("rank one abort word")?]))?;
        // No rank publishes the acknowledgement: terminal abort must release
        // both the first blocked wait and every subsequent queued generation.
        for rank in 0..2 {
            exchange.wait_query(rank, 0)?;
            exchange.wait_query(rank, 0)?;
        }
        peer.publish_abort()?;
        for stream in &streams { stream.drain()?; }
        assert!(library.peer_wait_timeout().is_none(), "abort must release before the watchdog");
        peer.finish_terminal(true);
        Ok(())
    }

    #[test]
    fn live_split_work_selects_only_bounded_startup_variants() -> Result<()> {
        assert_eq!(split_bucket(0, 1, 188)?, 2);
        assert_eq!(split_bucket(16, 1, 188)?, 2);
        assert_eq!(split_bucket(128, 1, 48)?, 8);
        assert_eq!(split_bucket(2048, 1, 188)?, 16);
        assert_eq!(split_bucket(2048, 16, 188)?, 16);
        for rows in [1, 16, 64] { for pages in [0, 1, 16, 128, 512, 2048] {
            assert!(SPLIT_BUCKETS.contains(&split_bucket(pages, rows, 170)?));
        }}
        assert!(split_bucket(128, 0, 188).is_err());
        assert!(split_bucket(128, 1, 0).is_err());
        // Batch-width-invariant split selection depends ONLY on owned_pages & static SM count,
        // matching 1-row decode identically across all batch widths (strict spec == decode).
        for sms in [48, 170, 188] {
            for owned_pages in [0, 1, 8, 32, 64, 128, 256, 1024, 8192] {
                assert_eq!(
                    split_bucket_invariant(owned_pages, sms)?,
                    split_bucket(owned_pages, 1, sms)?,
                    "sms={sms} owned_pages={owned_pages}"
                );
            }
        }
        // Negative control: legacy split_bucket varies with batch row count (1 vs 8).
        assert_ne!(split_bucket(128, 1, 188)?, split_bucket(128, 8, 188)?);
        assert!(split_bucket_invariant(128, 0).is_err());
        Ok(())
    }

    #[test]
    fn context_native_allocations_equal_planner_charges_on_each_rank() -> Result<()> {
        use cuteafd_core::MlaKvLayout;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            let tag = format.program_suffix();
            let mut programs = Vec::new();
            for head in [0, 48] { for tile in [8, 16] {
                programs.push(serde_json::json!({
                    "name":format!("kimik3_mla_partial{tag}_h{head}_t{tile}_m64"),
                    "geometry":{"num_splits":16,"runtime_splits":true,"device_splits":true,"per_row_splits":true,"fixed_split_grid":16,"lse_base":2,
                        "heads_per_tile":tile,"context_heads_per_tile":vec![8; 64]},
                    "scratch_bytes_at_capacity":{"scratch":64*48*16*(512*2+4)}}));
            }}
            programs.extend([serde_json::json!({"name":"kimik3_lse_combine2"}),
                serde_json::json!({"name":format!("kimik3_paged_staging_gather{tag}"),
                    "geometry":{"row_bytes":format.record_bytes(),"page_rows":64,"page_bytes":64 * format.record_bytes()}})]);
            let manifest = serde_json::json!({"programs":programs});
            for extent in [8192, 1_048_576] {
                // Ordered upload reservations live with the library, not the owner.
                // Isolate cases so the fixture's bounded event pool does not accumulate.
                let library = fixture.load()?;
                fixture.extent_only(&library)?;
                let prepared = ContextLayout::from_manifest(&manifest, format, 1_048_576, 2752, 3)?;
                let layout = prepared.with_served_context(extent)?;
                assert_eq!(layout, ContextLayout::from_manifest(&manifest, format, extent, 2752, 3)?);
                let streams = [0, 1].map(|id| Rc::new(Stream::new(
                    crate::shared::memory::device::Device { library: &library, id }).unwrap()));
                let before = fixture.mapped_bytes(&library)?;
                let mut owner = ContextOwner::new(&library, &layout, streams.clone(), None)?;
                for rank in 0..2 {
                    assert_eq!(owner.ranks[rank].streams.len(), 1);
                    assert!(Rc::ptr_eq(&owner.ranks[rank].streams[0], &streams[rank]));
                }
                let other = Stream::new(streams[0].device)?;
                assert!(owner.ranks[0].upload("context slots", 0, &[0; 8], &other).is_err());
                owner.check_charges(&layout)?;
                let charged: u64 = layout.buffers().demands()?.iter().map(|d| d.bytes).sum();
                assert_eq!((fixture.mapped_bytes(&library)? - before) as u64, charged,
                    "native allocator extents include exactly both rank charges");
                let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(
                    &cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
                let mut placement = super::super::admission::admit(
                    super::super::admission::tests::inputs(&cfg))?.placement;
                placement.pool_tokens = 256;
                for (kind, layer) in cfg.attention.iter().zip(&mut placement.layers) {
                    if *kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla {
                        layer.mode = cuteafd_loader_placement::placement::LayerMode::ContextSplit;
                    }
                }
                let caches = [0, 1].map(|rank| -> Result<_> {
                    Ok(Rc::new(super::super::mla::CacheLayout::new(&cfg, &placement, rank, format)?
                        .allocate(streams[rank].device, vec![streams[rank].clone()])?))
                }).into_iter().collect::<Result<Vec<_>>>()?;
                let caches: [Rc<super::super::mla::CacheBank<'_>>; 2] = caches.try_into()
                    .map_err(|_| anyhow::anyhow!("expected two Kimi cache banks"))?;
                let retained = caches.each_ref().map(Rc::downgrade);
                assert!(owner.retain_caches([caches[1].clone(), caches[0].clone()]).is_err());
                owner.retain_caches(caches.clone())?;
                assert!(owner.retain_caches(caches.clone()).is_err());
                let mla_layer = cfg.attention.iter().position(|kind|
                    *kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla).unwrap();
                for rank in 0..2 {
                    assert_eq!(owner.cache(rank, mla_layer)?.ptr, caches[rank].layer(mla_layer)?.ptr);
                }
                assert!(owner.cache(2, mla_layer).is_err());
                drop(caches);
                assert!(retained.iter().all(|bank| bank.upgrade().is_some()));
                let events = fixture.events()?.len();
                drop(owner);
                let released = fixture.events()?;
                assert!(released[events..].starts_with("SS"),
                    "both exact rank readers must drain before any remote storage release: {}", &released[events..]);
                assert!(retained.iter().all(|bank| bank.upgrade().is_none()));
                assert_eq!(fixture.mapped_bytes(&library)?, before);
            }
        }
        Ok(())
    }

    #[test]
    fn combine_live_validation_requires_bucket_capacity_and_zero_scratch() -> Result<()> {
        use cuteafd_ffi::programs::ProgramSpec;
        use std::collections::HashMap;
        let base_spec = |capacity_rows: u32, scratch: HashMap<String, u64>| ProgramSpec {
            name: "kimik3_lse_combine2_live".into(),
            pointers: ["o0", "l0", "o1", "l1", "sink", "out", "live_rows_ptr"]
                .into_iter().map(String::from).collect(),
            scalar_kinds: b"i".to_vec(),
            scratch,
            capacity_rows,
            geometry: serde_json::json!({"heads": 48, "has_sink": false, "live_rows": true}),
        };

        // Valid exports covering 64 and 128 buckets with zero scratch pass.
        validate_combine_live_spec("kimik3_lse_combine2_live", &base_spec(4096, HashMap::new()), 64)?;
        validate_combine_live_spec("kimik3_lse_combine2_live", &base_spec(64, HashMap::new()), 64)?;
        validate_combine_live_spec("kimik31_lse_combine2_live", &base_spec(128, HashMap::new()), 128)?;

        // Undersized capacity_rows fails closed.
        for (cap, required) in [(0u32, 64usize), (32, 64), (63, 64), (64, 128), (127, 128)] {
            let err = validate_combine_live_spec(
                "kimik3_lse_combine2_live",
                &base_spec(cap, HashMap::new()),
                required,
            ).unwrap_err().to_string();
            assert!(err.contains("capacity_rows") && err.contains(&required.to_string()),
                "cap={cap} req={required}: {err}");
        }

        // Any scratch requirement fails closed (nonzero or declared scratch operand).
        for scratch in [
            HashMap::from([("scratch".to_string(), 4096u64)]),
            HashMap::from([("scratch".to_string(), 0u64)]),
        ] {
            let err = validate_combine_live_spec(
                "kimik3_lse_combine2_live",
                &base_spec(4096, scratch),
                64,
            ).unwrap_err().to_string();
            assert!(err.contains("scratch"), "{err}");
        }

        // End-to-end `load_combine_live` and `Programs::load_for_config_rows` via CPU fixture:
        // unusable optional `*_live` combine exports (undersized or scratch-declaring) warn and
        // return `Ok(None)` so `off`/`auto` startup succeeds while `missing_live()` fails closed
        // for `--decode-graph-buckets on`.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let ptrs: Vec<_> = COMBINE_LIVE_POINTERS
            .into_iter().map(|name| serde_json::json!({"name": name})).collect();
        let entry = |name: &str, cap: u32, scratch: serde_json::Value| serde_json::json!({
            "name": name,
            "pointers": ptrs,
            "scalars": [{"type": "int32"}],
            "capacity_rows": cap,
            "scratch_bytes_at_capacity": scratch,
            "geometry": {"heads": 48, "has_sink": false, "live_rows": true},
        });

        let ok_entries = vec![entry("kimik3_lse_combine2_live", 128, serde_json::json!({}))];
        fixture.register_programs(&library, &ok_entries)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": ok_entries}))?;
        assert!(load_combine_live(&programs, "kimik3_lse_combine2_live", 128)?.is_some());
        assert!(load_combine_live(&programs, "kimik31_lse_combine2_live", 128)?.is_none());

        let small_entries = vec![entry("kimik3_lse_combine2_live", 64, serde_json::json!({}))];
        fixture.register_programs(&library, &small_entries)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": small_entries}))?;
        assert!(load_combine_live(&programs, "kimik3_lse_combine2_live", 128)?.is_none());
        assert!(load_combine_live(&programs, "kimik3_lse_combine2_live", 64)?.is_some());

        let scratch_entries = vec![entry("kimik3_lse_combine2_live", 4096, serde_json::json!({"work": 1024}))];
        fixture.register_programs(&library, &scratch_entries)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": scratch_entries}))?;
        assert!(load_combine_live(&programs, "kimik3_lse_combine2_live", 64)?.is_none());

        // Full `Programs::load_for_config_rows` with both DSA (K3.1) and dense (K3) manifests:
        // (1) undersized / scratch-declaring `*_lse_combine2_live` does not fail `Programs::load*`,
        //     but causes `missing_live()` to report it so `--decode-graph-buckets on` fails closed
        //     while `off` and `auto` start cleanly;
        // (2) clamped `max_bucket = decode_rows.min(unit)` accepts a combine export sized for the
        //     clamped ladder top even when raw `decode_rows > unit`.
        use crate::shared::decode_graph::{
            DecodeGraphBuckets, LiveDecodeRequirements, effective_zero_waste_row_buckets,
        };
        use cuteafd_core::MlaKvLayout;
        let format = MlaKvLayout::Fp8;
        let tag = format.program_suffix();
        let combine_ptrs: Vec<_> = ["o0", "l0", "o1", "l1", "sink", "out"]
            .into_iter().map(|p| serde_json::json!({"name": p})).collect();
        let combine_base = |name: &str| serde_json::json!({
            "name": name,
            "pointers": combine_ptrs,
            "scalars": [{"type": "int32"}],
            "capacity_rows": 4096,
            "scratch_bytes_at_capacity": {},
            "geometry": {"heads": 48, "has_sink": false},
        });
        let gather_ptrs: Vec<_> = ["pool", "table", "staging"]
            .into_iter().map(|p| serde_json::json!({"name": p})).collect();
        let gather_base = |name: &str| serde_json::json!({
            "name": name,
            "pointers": gather_ptrs,
            "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
            "capacity_rows": 4096,
            "scratch_bytes_at_capacity": {},
            "geometry": {
                "row_bytes": format.record_bytes(),
                "page_rows": 64,
                "page_bytes": 64 * format.record_bytes(),
            },
        });
        let partial_entries = |decode_cap: usize| -> Vec<serde_json::Value> {
            let routes: Vec<usize> = vec![8; decode_cap];
            let n = decode_cap * 48 * 16;
            let scratch = (n * 512 * 2).div_ceil(1024) * 1024 + n * 4;
            let mut out = Vec::new();
            for begin in [0usize, 48] {
                for tile in [8usize, 16] {
                    let base_name = format!("kimik3_mla_partial{tag}_h{begin}_t{tile}_m{decode_cap}");
                    for live in [false, true] {
                        let ptr_names: &[&str] = if live {
                            &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q",
                                "attn", "lse", "scratch", "active_splits", "live_rows_ptr"]
                        } else {
                            &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q",
                                "attn", "lse", "scratch", "active_splits"]
                        };
                        let mut geo = serde_json::json!({
                            "heads": 96, "head_count": 48, "head_begin": begin, "hidden": 7168,
                            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_dim": 128,
                            "qk_rope_dim": 64, "v_head_dim": 128, "page_rows": 64, "lse_base": 2,
                            "max_rows": decode_cap, "max_context": 8192, "num_splits": 16,
                            "runtime_splits": true, "device_splits": true, "per_row_splits": true, "fixed_split_grid": 16,
                            "heads_per_tile": tile, "context_heads_per_tile": routes,
                            "kv_cache": format.kernel_kv_cache(true), "norm_eps": 1e-6,
                        });
                        if live {
                            geo["live_rows"] = serde_json::json!(true);
                        }
                        out.push(serde_json::json!({
                            "name": if live { format!("{base_name}_live") } else { base_name.clone() },
                            "pointers": ptr_names.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
                            "scalars": [{"type": "int32"}, {"type": "int64"}],
                            "capacity_rows": decode_cap,
                            "scratch_bytes_at_capacity": {"scratch": scratch},
                            "geometry": geo,
                        }));
                    }
                }
            }
            out
        };

        let k3_raw = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        let k3_cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&k3_raw)?;
        let mut k31_raw = k3_raw.clone();
        k31_raw["model_type"] = serde_json::json!("kimi_k31");
        k31_raw["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": k31_raw["text_config"]["linear_attn_config"]["full_attn_layers"],
            "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
            "index_rope_dim": 0, "index_k_norm_type": "layernorm",
            "index_topk_freq": 1, "index_skip_topk_offset": 1,
        });
        let k31_cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&k31_raw)?;

        for (dsa, cfg, combine_name, combine_live_name, gather_name) in [
            (true, &k31_cfg, "kimik31_lse_combine2", "kimik31_lse_combine2_live", format!("kimik31_paged_staging_gather{tag}")),
            (false, &k3_cfg, "kimik3_lse_combine2", "kimik3_lse_combine2_live", format!("kimik3_paged_staging_gather{tag}")),
        ] {
            let build_manifest = |decode_cap: usize, cap: u32, scratch: serde_json::Value| {
                let mut entries = vec![
                    combine_base(combine_name),
                    gather_base(&gather_name),
                    entry(combine_live_name, cap, scratch),
                ];
                if !dsa {
                    entries.extend(partial_entries(decode_cap));
                }
                entries
            };

            if !dsa {
                // A valid base and live package must bind the exact same tile
                // for every row width; reject a single mixed-table twin.
                for cap in [64usize, 128] {
                    let entries = build_manifest(cap, cap as u32, serde_json::json!({}));
                    fixture.register_programs(&library, &entries)?;
                    let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": entries}))?;
                    let loaded = Programs::load_for_config_rows(&programs, format, cfg, cap, cap)?;
                    for rank in 0..2 {
                        for width in 1..=cap {
                            assert!(std::ptr::eq(loaded.partial(1, rank)?, loaded.partial(width, rank)?));
                        }
                    }
                    for live in [false, true] {
                        let mut mixed = build_manifest(cap, cap as u32, serde_json::json!({}));
                        let name = format!("kimik3_mla_partial{tag}_h0_t8_m{cap}{}", if live { "_live" } else { "" });
                        let entry = mixed.iter_mut().find(|entry| entry["name"] == name).unwrap();
                        entry["geometry"]["context_heads_per_tile"][cap - 1] = 16.into();
                        fixture.register_programs(&library, &mixed)?;
                        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": mixed}))?;
                        assert!(Programs::load_for_config_rows(&programs, format, cfg, cap, cap).is_err());
                        let mut scalar = build_manifest(cap, cap as u32, serde_json::json!({}));
                        let entry = scalar.iter_mut().find(|entry| entry["name"] == name).unwrap();
                        entry["geometry"].as_object_mut().unwrap().remove("per_row_splits");
                        fixture.register_programs(&library, &scalar)?;
                        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": scalar}))?;
                        assert!(Programs::load_for_config_rows(&programs, format, cfg, cap, cap).is_err());
                    }
                }
            }

            // (a) Undersized (cap=64 < max_bucket=128) and scratch-declaring combine_live both
            // load cleanly without aborting startup, while missing_live() reports them and fails
            // closed only for `--decode-graph-buckets on`.
            for (case, decode_rows, max_bucket_rows, cap, scratch) in [
                ("undersized", 128usize, 128usize, 64u32, serde_json::json!({})),
                ("scratch-nonzero", 64usize, 64usize, 4096u32, serde_json::json!({"work": 1024})),
                ("scratch-zero", 64usize, 64usize, 4096u32, serde_json::json!({"work": 0})),
            ] {
                let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(decode_rows);
                let entries = build_manifest(decode_cap, cap, scratch);
                fixture.register_programs(&library, &entries)?;
                let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": entries}))?;
                let loaded = Programs::load_for_config_rows(&programs, format, cfg, decode_rows, max_bucket_rows)?;
                assert!(loaded.combine_live.is_none(), "dsa={dsa} {case}: unusable live combine must be None");
                assert!(!loaded.has_live(), "dsa={dsa} {case}");
                assert_eq!(loaded.missing_live(), vec![combine_live_name.to_string()], "dsa={dsa} {case}");

                let buckets = effective_zero_waste_row_buckets(max_bucket_rows);
                let req = || LiveDecodeRequirements::checked(Vec::new(), loaded.missing_live());
                assert!(!super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::Off, true, true, &buckets, req, |_| Ok(()),
                )?, "dsa={dsa} {case}: off must start cleanly");
                assert!(!super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::Auto, false, true, &buckets, req, |_| Ok(()),
                )?, "dsa={dsa} {case}: unqualified auto must start cleanly");
                assert!(!super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::Auto, super::super::startup::QUALIFIED, true, &buckets, req, |_| Ok(()),
                )?, "dsa={dsa} {case}: qualified auto must fall back cleanly");
                let err = super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::On, super::super::startup::QUALIFIED, true, &buckets, req, |_| Ok(()),
                ).unwrap_err().to_string();
                assert!(err.contains(combine_live_name), "dsa={dsa} {case}: on must fail closed: {err}");
            }

            // (b) Clamped ladder top `decode_rows.min(unit)` accepts a combine export sized for
            // the clamped max bucket even when raw `decode_rows > unit`.
            for (raw_decode_rows, unit, export_cap) in [(128usize, 64usize, 64u32), (128, 48, 48)] {
                let clamped = raw_decode_rows.min(unit);
                let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(raw_decode_rows);
                let entries = build_manifest(decode_cap, export_cap, serde_json::json!({}));
                fixture.register_programs(&library, &entries)?;
                let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": entries}))?;
                let loaded = Programs::load_for_config_rows(&programs, format, cfg, raw_decode_rows, clamped)?;
                assert!(loaded.combine_live.is_some(),
                    "dsa={dsa} raw={raw_decode_rows} unit={unit} cap={export_cap}: clamped ladder top must accept");
                assert!(loaded.has_live(), "dsa={dsa} raw={raw_decode_rows} unit={unit}");
                assert!(loaded.missing_live().is_empty(), "dsa={dsa} raw={raw_decode_rows} unit={unit}");
            }
        }
        Ok(())
    }

    #[test]
    fn combine_live_validation_rejects_misordered_or_placeholder_pointers() -> Result<()> {
        use cuteafd_ffi::programs::ProgramSpec;
        use std::collections::HashMap;
        let spec_with_ptrs = |ptrs: &[&str]| ProgramSpec {
            name: "kimik3_lse_combine2_live".into(),
            pointers: ptrs.iter().map(|&p| p.to_string()).collect(),
            scalar_kinds: b"i".to_vec(),
            scratch: HashMap::new(),
            capacity_rows: 4096,
            geometry: serde_json::json!({"heads": 48, "has_sink": false, "live_rows": true}),
        };

        // Exact ABI pointer order passes.
        validate_combine_live_spec("kimik3_lse_combine2_live", &spec_with_ptrs(&COMBINE_LIVE_POINTERS), 64)?;

        // Mis-ordered, wrong-length, or `#`-prefixed placeholder pointer lists must fail closed.
        let bad_lists: &[(&str, &[&str])] = &[
            ("swapped-o0-l0", &["l0", "o0", "o1", "l1", "sink", "out", "live_rows_ptr"]),
            ("swapped-out-live", &["o0", "l0", "o1", "l1", "sink", "live_rows_ptr", "out"]),
            ("short", &["o0", "l0", "o1", "l1", "sink", "out"]),
            ("all-placeholders", &["#0", "#1", "#2", "#3", "#4", "#5", "#6"]),
            ("first-placeholder-valid-tail", &["#0", "l0", "o1", "l1", "sink", "out", "live_rows_ptr"]),
            ("first-placeholder-scrambled-tail", &["#0", "out", "sink", "l1", "o1", "l0", "live_rows_ptr"]),
        ];
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for &(case, ptrs) in bad_lists {
            let err = validate_combine_live_spec("kimik3_lse_combine2_live", &spec_with_ptrs(ptrs), 64)
                .unwrap_err().to_string();
            assert!(err.contains("ABI differs"), "{case}: {err}");

            let entries = vec![serde_json::json!({
                "name": "kimik3_lse_combine2_live",
                "pointers": ptrs.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}],
                "capacity_rows": 4096,
                "scratch_bytes_at_capacity": {},
                "geometry": {"heads": 48, "has_sink": false, "live_rows": true},
            })];
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs": entries}))?;
            assert!(
                load_combine_live(&programs, "kimik3_lse_combine2_live", 64)?.is_none(),
                "{case}: load_combine_live must reject invalid/placeholder pointer list"
            );
        }
        Ok(())
    }

    #[test]
    fn validate_manifest_decode_buckets_gates_kimi_and_skips_non_kimi() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let mut union: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let ergo: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
        ))?;
        let existing: std::collections::BTreeSet<String> = union["programs"].as_array().context("programs")?.iter()
            .filter_map(|p| p["name"].as_str().map(str::to_owned)).collect();
        let merged = union["programs"].as_array_mut().context("programs mut")?;
        for entry in ergo["programs"].as_array().context("ergo programs")? {
            if let Some(name) = entry["name"].as_str() {
                if !existing.contains(name) {
                    merged.push(entry.clone());
                }
            }
        }

        // Real installed union + Ergo static trellis passes.
        validate_manifest_decode_buckets(&union)?;

        // Kimi-only manifest (no dense_trellis_* programs) passes.
        let mut kimi_only = union.clone();
        kimi_only["programs"].as_array_mut().unwrap()
            .retain(|p| !p["name"].as_str().unwrap_or("").starts_with("dense_trellis_"));
        validate_manifest_decode_buckets(&kimi_only)?;

        // Non-Kimi manifest (Spark or single-family non-Kimi, even with dense_trellis_k6 lacking thresholds) passes.
        let non_kimi = serde_json::json!({
            "programs": [
                {"name": "ergo_exl3_grouped_4096", "geometry": {}},
                {"name": "dense_trellis_k6_trellis_non_kimi_op", "geometry": {"bits": 6}}
            ]
        });
        validate_manifest_decode_buckets(&non_kimi)?;

        // Missing decode_route_thresholds on K4, K6, or K8 in a Kimi-containing manifest fails closed.
        for (name, bits) in [
            ("dense_trellis_k4_trellis_synthetic_k4", 4u64),
            ("dense_trellis_k6_trellis_synthetic_k6", 6u64),
            ("dense_trellis_k8_trellis_synthetic_k8", 8u64),
        ] {
            let mut bad = kimi_only.clone();
            bad["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": name,
                "geometry": {"bits": bits}
            }));
            let err = format!("{:#}", validate_manifest_decode_buckets(&bad).unwrap_err());
            assert!(
                err.contains(name) && err.contains("decode route thresholds missing"),
                "expected missing-threshold error naming {name}, got: {err}"
            );
        }

        // Malformed decode_route_thresholds on an existing K6/K8 program fails closed and names the program.
        for (target, bad_routes) in [
            ("dense_trellis_k6_trellis_ergo_qkv_mul1_static", serde_json::json!([16, 8])),
            ("dense_trellis_k6_trellis_ergo_qkv_mul1_k8_static", serde_json::json!([64])),
        ] {
            let mut bad = union.clone();
            let entry = bad["programs"].as_array_mut().unwrap().iter_mut()
                .find(|p| p["name"].as_str() == Some(target))
                .with_context(|| format!("missing fixture entry {target}"))?;
            entry["geometry"]["decode_route_thresholds"] = bad_routes;
            let err = format!("{:#}", validate_manifest_decode_buckets(&bad).unwrap_err());
            assert!(
                err.contains(target) && err.contains("sorted unique edges below 64"),
                "expected malformed-threshold error naming {target}, got: {err}"
            );
        }

        // Missing programs array or unnamed entry fails closed even without Kimi.
        assert!(validate_manifest_decode_buckets(&serde_json::json!({})).is_err());
        assert!(validate_manifest_decode_buckets(&serde_json::json!({"programs": [{"geometry": {}}]})).is_err());
        Ok(())
    }
}
