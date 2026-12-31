//! Full pages are reference-shared. Sliding marks hold the committed
//! chronological window, independent of slot and physical wrap point.
use super::engine::{view, Engine, Kv};
use crate::shared::{
    memory::{
        device::{Allocation, Stream},
        Tag,
    },
    prefix::{PrefixCopies, Reader},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefix::AppendRing, KvRecords, PrefixIdentity};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy,
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_muse_glimmer::families::muse_glimmer::PAGE_ROWS;
use std::rc::Rc;

#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}
impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.pages
    }
    fn slot(&self) -> i32 {
        self.slot as i32
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        self.media.as_ref().map_or(&[], |m| m.spans())
    }
}

pub struct Prefix<'a> {
    copies: PrefixCopies<'a>,
    _readers: Vec<Rc<Stream<'a>>>,
    kv: Vec<Rc<Kv<'a>>>,
    marks: Vec<Rc<Allocation<'a>>>,
    slots: usize,
    mark: usize,
    identity: PrefixIdentity,
}

fn runs(
    ring: AppendRing,
    len: usize,
    slot: usize,
    slots: usize,
    layer: usize,
    record: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    ring.visible(len as u64).into_iter().map(move |r| {
        let row = (layer * slots + slot) * ring.rows as usize + r.slot as usize;
        let mark = layer * ring.window as usize + r.offset as usize;
        (row * record, mark * record, r.rows as usize * record)
    })
}

impl<'a> Prefix<'a> {
    pub fn new(lanes: &[Engine<'a>], slots: usize) -> Result<Self> {
        let first = lanes
            .first()
            .context("Glimmer prefix needs a reader lane")?;
        let kv = first
            .ranks()
            .iter()
            .map(|r| r.kv.clone())
            .collect::<Vec<_>>();
        let mut readers = vec![Vec::new(); kv.len()];
        let mut streams = Vec::new();
        for lane in lanes {
            ensure!(
                lane.ranks().len() == kv.len(),
                "Glimmer lane rank count mismatch"
            );
            for (i, r) in lane.ranks().iter().enumerate() {
                ensure!(
                    Rc::ptr_eq(&r.kv, &kv[i]),
                    "Glimmer lanes must share the prefix pool"
                );
                readers[i].push(Reader {
                    device: r.stream.device.id,
                    stream: r.stream.raw,
                });
                streams.push(r.stream.clone());
            }
        }
        Self::from_kv(kv, readers, streams, slots)
    }

    fn from_kv(
        kv: Vec<Rc<Kv<'a>>>,
        readers: Vec<Vec<Reader>>,
        streams: Vec<Rc<Stream<'a>>>,
        slots: usize,
    ) -> Result<Self> {
        let cache = kv.first().context("Glimmer prefix needs at least one rank")?;
        ensure!(
            readers.len() == kv.len(),
            "Glimmer reader rank count mismatch"
        );
        let full = KvRecords::gqa_serving_rows(cache.formats.full, 2, 128);
        let sliding = KvRecords::gqa_serving_rows(cache.formats.sliding, 2, 128);
        let mut identity = PrefixIdentity::new("muse_glimmer_swa_windows_v1", full)
            .with_split(cache.layout.geometry.kv_split())
            .with_rht128_digest(cache.layout.digest);
        if full != sliding {
            identity = identity.with_swa(sliding);
        }
        let mark = usize::try_from(cache.layout.geometry.ranks[0].retained_mark_bytes)?;
        let mut marks = Vec::new();
        if slots > 0 {
            let bytes = slots
                .checked_mul(mark)
                .context("Glimmer mark arena overflow")?;
            for rank in &kv {
                let d = rank.pool.device;
                let arena = Allocation::new(d, bytes, Tag::prefix("glimmer/marks"))?;
                d.run(|| d.library.cuda_zero_bytes(arena.buffer, bytes))?;
                marks.push(Rc::new(arena));
            }
        }
        let copies = PrefixCopies::new(cache.pool.device.library, readers)?;
        Ok(Self {
            copies,
            _readers: streams,
            kv,
            marks,
            slots,
            mark,
            identity,
        })
    }
    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.kv
            .iter()
            .map(|r| r.pool.clone())
            .chain(self.marks.iter().cloned())
            .collect()
    }
    fn move_mark(&self, slot: MarkSlot, p: &Placement, len: usize, capture: bool) -> Result<()> {
        ensure!(
            (slot.0 as usize) < self.slots && p.slot < self.kv[0].slots,
            "invalid Glimmer prefix slot"
        );
        let mut copies = Vec::new();
        for (i, kv) in self.kv.iter().enumerate() {
            let ring = kv.layout.ring;
            let record = kv.layout.sliding_record_bytes as usize;
            let mut windows = self.mark;
            if let Some(segment) = kv.layout.open_page {
                let bytes = segment.bytes();
                windows -= bytes;
                let staged = view(
                    kv.staging
                        .as_ref()
                        .context("missing Glimmer staging")?
                        .buffer,
                    p.slot * bytes,
                    bytes,
                )?;
                let marked = view(
                    self.marks[i].buffer,
                    slot.0 as usize * self.mark + windows,
                    bytes,
                )?;
                // SAFETY: both slot views belong to this rank, and Prefix
                // owns the staging, mark and fenced streams until drain.
                unsafe {
                    crate::shared::bms_kernels::copy_open_page(
                        &self.copies,
                        kv.pool.device.library,
                        i,
                        segment,
                        staged,
                        marked,
                        len,
                        capture,
                    )?;
                }
            }
            let layers = windows / (ring.window as usize * record);
            for layer in 0..layers {
                for (from, to, n) in runs(ring, len, p.slot, kv.slots, layer, record) {
                    let a = view(kv.rings.buffer, from, n)?;
                    let b = view(self.marks[i].buffer, slot.0 as usize * self.mark + to, n)?;
                    copies.push(if capture { (i, b, a) } else { (i, a, b) });
                }
            }
        }
        // SAFETY: prefix owner pins both allocations and all registered
        // streams until the fenced copies have retired.
        unsafe { self.copies.copy_d2d(&copies) }
    }
}
impl PrefixFamily for Prefix<'_> {
    type Placement = Placement;
    fn record_format(&self) -> PrefixIdentity {
        self.identity
    }
    /// Prefill shape (`EXL3_PREFILL=int8` split-K) and decode vs prefill can produce
    /// different KV bytes for the same full page of tokens (including shared system
    /// prompt pages). Share host pages only within the same allocation generation.
    fn host_pages_by_tokens(&self) -> bool {
        false
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "muse_glimmer",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            cuteafd_engine::prefix::family_kv_tier_summary_reason("muse_glimmer"),
        )
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout {
            open_page: cuteafd_core::prefix::OpenPageRows::of(self.kv[0].layout.open_page.is_some(), true),
            page_rows: PAGE_ROWS as usize,
            pages: self.kv[0].pages,
            page_bytes: self
                .kv
                .iter()
                .map(|k| k.pool.logical_bytes() / k.pages)
                .sum(),
            mark_bytes: self.mark * self.kv.len(),
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: Default::default(),
            draft_page_bytes: 0,
        }
    }
    fn write_frontier(&self, len: usize) -> usize {
        if self.kv[0].layout.open_page.is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }
    fn capture_reach(&self) -> usize {
        0
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] {
        &p.pages
    }
    fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        if pages.iter().any(|&v| v as usize >= self.kv[0].pages) {
            return Err("Glimmer page out of bounds".into());
        }
        p.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, p: &Placement) -> usize {
        p.len
    }
    fn capture(&self, slot: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if p.len != len {
            return Err("Glimmer marks require the committed frontier".into());
        }
        Ok(self.move_mark(slot, p, len, true)?)
    }
    fn restore(
        &self,
        slot: Option<MarkSlot>,
        p: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS as usize) > p.pages.len() {
            return Err("Glimmer restore exceeds page extent".into());
        }
        if len > 0 {
            self.move_mark(slot.ok_or("missing Glimmer mark")?, p, len, false)?;
        }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, c: TailCopy) -> Result<(), BoxError> {
        if c.rows > PAGE_ROWS as usize
            || c.from as usize >= self.kv[0].pages
            || c.to as usize >= self.kv[0].pages
        {
            return Err("Glimmer page tail outside pool".into());
        }
        let mut copies = Vec::new();
        for (i, k) in self.kv.iter().enumerate() {
            let bytes = k.layout.page_bytes as usize;
            for base in (0..k.pool.logical_bytes()).step_by(k.pages * bytes) {
                let record = k.layout.record_bytes as usize;
                let payload = record * PAGE_ROWS as usize;
                // A BMS tail carries the four headers after its records.
                for (offset, n) in [(0, c.rows * record), (payload, bytes - payload)] {
                    if n == 0 {
                        continue;
                    }
                    let at = |id: u32| view(k.pool.buffer, base + id as usize * bytes + offset, n);
                    copies.push((i, at(c.to)?, at(c.from)?));
                }
            }
        }
        // SAFETY: live source and destination pages retained by the prefix cache.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.kv
            .iter()
            .flat_map(|k| {
                let bytes = k.layout.page_bytes as usize;
                (0..k.pool.logical_bytes())
                    .step_by(k.pages * bytes)
                    .map(move |base| DeviceRange {
                        addr: k.pool.buffer.ptr as u64 + (base + page as usize * bytes) as u64,
                        bytes,
                    })
            })
            .collect()
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.marks
            .iter()
            .map(|m| DeviceRange {
                addr: m.buffer.ptr as u64 + slot.0 as u64 * self.mark as u64,
                bytes: self.mark,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_pattern(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed | (1u64 << 40);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect()
    }

    fn write_placement_kv(
        kv: &[Rc<Kv<'_>>],
        placement: &Placement,
        start_row: usize,
        end_row: usize,
        tag: u64,
    ) -> Result<()> {
        for (rank, k) in kv.iter().enumerate() {
            let device = k.pool.device;
            let page_bytes = k.layout.page_bytes as usize;
            let full_rec = k.layout.record_bytes as usize;
            let full_layers = k.pool.logical_bytes() / (k.pages * page_bytes);
            let ring = k.layout.ring;
            let swa_rec = k.layout.sliding_record_bytes as usize;
            let swa_layers = k.rings.logical_bytes() / (k.slots * ring.rows as usize * swa_rec);
            for pos in start_row..end_row {
                let page = placement.pages[pos / PAGE_ROWS as usize] as usize;
                let row_in_page = pos % PAGE_ROWS as usize;
                for layer in 0..full_layers {
                    let off = (layer * k.pages + page) * page_bytes + row_in_page * full_rec;
                    let bytes = fill_pattern(
                        tag ^ ((rank as u64) << 32) ^ ((layer as u64) << 20) ^ (pos as u64),
                        full_rec,
                    );
                    let dst = view(k.pool.buffer, off, full_rec)?;
                    device.run(|| device.library.copy_h2d(dst, &bytes))?;
                }
                let ring_row = pos % ring.rows as usize;
                for layer in 0..swa_layers {
                    let off = ((layer * k.slots + placement.slot) * ring.rows as usize + ring_row)
                        * swa_rec;
                    let bytes = fill_pattern(
                        tag ^ 0x55aa_0000_0000
                            ^ ((rank as u64) << 32)
                            ^ ((layer as u64) << 20)
                            ^ (pos as u64),
                        swa_rec,
                    );
                    let dst = view(k.rings.buffer, off, swa_rec)?;
                    device.run(|| device.library.copy_h2d(dst, &bytes))?;
                }
            }
        }
        Ok(())
    }

    fn read_placement_kv(
        kv: &[Rc<Kv<'_>>],
        streams: &[Rc<Stream<'_>>],
        placement: &Placement,
        len: usize,
    ) -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
        let mut full_rows = Vec::new();
        let mut swa_rows = Vec::new();
        for (k, stream) in kv.iter().zip(streams) {
            let page_bytes = k.layout.page_bytes as usize;
            let full_rec = k.layout.record_bytes as usize;
            let full_layers = k.pool.logical_bytes() / (k.pages * page_bytes);
            for pos in 0..len {
                let page = placement.pages[pos / PAGE_ROWS as usize] as usize;
                let row_in_page = pos % PAGE_ROWS as usize;
                for layer in 0..full_layers {
                    let off = (layer * k.pages + page) * page_bytes + row_in_page * full_rec;
                    let mut buf = vec![0u8; full_rec];
                    stream.copy_d2h(&mut buf, view(k.pool.buffer, off, full_rec)?)?;
                    full_rows.push(buf);
                }
            }
            let ring = k.layout.ring;
            let swa_rec = k.layout.sliding_record_bytes as usize;
            let swa_layers = k.rings.logical_bytes() / (k.slots * ring.rows as usize * swa_rec);
            let visible_start = len.saturating_sub(ring.window as usize);
            for pos in visible_start..len {
                let ring_row = pos % ring.rows as usize;
                for layer in 0..swa_layers {
                    let off = ((layer * k.slots + placement.slot) * ring.rows as usize + ring_row)
                        * swa_rec;
                    let mut buf = vec![0u8; swa_rec];
                    stream.copy_d2h(&mut buf, view(k.rings.buffer, off, swa_rec)?)?;
                    swa_rows.push(buf);
                }
            }
        }
        Ok((full_rows, swa_rows))
    }

    fn poison_all(kv: &[Rc<Kv<'_>>], prefix: &Prefix<'_>, value: u8) -> Result<()> {
        for k in kv {
            let device = k.pool.device;
            for buf in [k.pool.buffer, k.rings.buffer] {
                let fill = vec![value; buf.bytes];
                device.run(|| device.library.copy_h2d(buf, &fill))?;
            }
        }
        for mark in &prefix.marks {
            let device = mark.device;
            let fill = vec![value; mark.buffer.bytes];
            device.run(|| device.library.copy_h2d(mark.buffer, &fill))?;
        }
        Ok(())
    }

    fn finish_host_stores(
        cache: &mut cuteafd_engine::prefix::PrefixCache<
            crate::shared::prefix::HostCopyEngine<'_>,
            (),
        >,
    ) -> Result<()> {
        use cuteafd_hostcache::copy::{CopyEngine, Stream as CopyStream};
        cache
            .host_engine_mut()
            .context("missing host copy engine")?
            .release_barrier(CopyStream::Store)?;
        cache.tick();
        Ok(())
    }

    #[test]
    fn wrapped_mark_matches_visible_rows_after_rejected_verify() {
        for width in [64, 128] {
            let ring = AppendRing::new(2048, width, 64).unwrap();
            let stride = (2048 + width) as usize;
            for len in [1, 2048, 2112, 2176, 2201, 8191, 1048448] {
                let visible = len.min(2048);
                let expected = (len - visible..len).map(|p| p % stride).collect::<Vec<_>>();
                for slot in [0, 2] {
                    let mut observed = Vec::new();
                    for (a, b, n) in runs(ring, len, slot, 3, 38, 272) {
                        assert_eq!(b, (38 * 2048 + observed.len()) * 272);
                        let start = a / 272 - (38 * 3 + slot) * stride;
                        observed.extend(start..start + n / 272);
                    }
                    assert_eq!(observed, expected);
                    assert!((len..len + width as usize).all(|p| !observed.contains(&(p % stride))));
                }
            }
        }
    }

    /// Regression for #1726: Muse-Glimmer's default system prompt spans two full 64-token pages
    /// shared across unrelated requests, while `EXL3_PREFILL=int8` (split-K at small M vs wide M)
    /// and decode vs prefill can produce different KV bytes for the same tokens. An independently
    /// computed turn snapshot promoted from host memory must restore its own leading pages and
    /// partial tail rather than inheriting an earlier request's host slabs, while still
    /// deduplicating unchanged pages shared within the same prompt -> turn allocation lineage.
    #[test]
    fn promoted_turn_keeps_its_own_shared_prefix_pages_and_partial_tail() -> Result<()> {
        use crate::shared::{memory::device::Device, prefix::HostCopyEngine};
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_hostcache::config::Config as HostConfig;
        use cuteafd_loader_muse_glimmer::families::muse_glimmer::{
            testing, Config, Layer, GLIMMER_DEFAULT_KV,
        };

        let mut cfg = Config::parse(&testing::config())?;
        cfg.num_hidden_layers = 4;
        cfg.layer_types = vec![
            Layer::SlidingAttention,
            Layer::FullAttention,
            Layer::SlidingAttention,
            Layer::FullAttention,
        ];
        cfg.layer_rope_theta = vec![Config::ROPE_THETA as f64, 0.0, Config::ROPE_THETA as f64, 0.0];
        cfg.sliding_window = 128;

        for ranks in [1usize, 2usize] {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.immediate_copies(&library)?;
            for gpu in 0..ranks {
                fixture.configure_memory(&library, gpu as i32, 256 << 20)?;
            }
            let mut kv = Vec::with_capacity(ranks);
            let mut readers = Vec::with_capacity(ranks);
            let mut streams = Vec::with_capacity(ranks);
            for gpu in 0..ranks {
                let device = Device {
                    library: &library,
                    id: gpu as i32,
                };
                kv.push(Rc::new(Kv::new(
                    device,
                    &cfg,
                    ranks,
                    GLIMMER_DEFAULT_KV,
                    64,
                    24,
                    3,
                )?));
                let stream = Rc::new(Stream::new(device)?);
                readers.push(vec![Reader {
                    device: device.id,
                    stream: stream.raw,
                }]);
                streams.push(stream);
            }
            let prefix = Prefix::from_kv(kv.clone(), readers, streams.clone(), 2)?;
            assert!(
                !prefix.host_pages_by_tokens(),
                "Muse-Glimmer must key host pages by allocation generation (ranks={ranks})"
            );

            let copy_engine = HostCopyEngine::registered_owned(&library, prefix.snapshot_owners())?;
            let host_cfg = HostConfig {
                bytes: 16 << 20,
                chunk_bytes: 4 << 20,
                min_tokens: 64,
                ..HostConfig::default()
            };
            let mut cache = PrefixCache::<HostCopyEngine<'_>, ()>::new(
                prefix.layout(),
                PrefixConfig {
                    entries: 4,
                    mark_slots: 2,
                    keep_logits: true,
                    min_tokens: 64,
                },
                Some((host_cfg, copy_engine)),
            )?;

            // Shared two-page system prefix (128 tokens) common to unrelated requests.
            let shared_system: Vec<u32> = (10..138).collect();

            // 1. Earlier small-M request populates host cache for shared pages 0..2 with pattern A.
            let mut prior_tokens = shared_system.clone();
            prior_tokens.extend(1000..1064);
            let mut prior = cache
                .admit(&prefix, &prior_tokens, prior_tokens.len(), true, |pages| {
                    Placement {
                        slot: 0,
                        pages,
                        ..Placement::default()
                    }
                })?
                .placement;
            write_placement_kv(&kv, &prior, 0, prior_tokens.len(), 0xA0)?;
            prior.len = prior_tokens.len();
            let (prior_prefix_full, _) = read_placement_kv(&kv, &streams, &prior, 128)?;
            ensure!(cache.capture(
                &prefix,
                SnapshotKind::Prompt,
                &prior_tokens,
                &prior,
                After::from_logits(&[1.0], true),
            )?);
            finish_host_stores(&mut cache)?;
            cache.release(&prefix, &prior.pages)?;
            let after_prior = cache.stats().host.context("missing host stats")?;
            assert_eq!((after_prior.pages_copied, after_prior.pages_shared), (3, 0));

            // 2. Later wide-M prompt (245 = 3*64 + 53) followed by 23 decoded tokens
            //    (268 = 4*64 + 12, matching 12853 -> 12876 mod 64) writes pattern B.
            let mut prompt_tokens = shared_system.clone();
            prompt_tokens.extend(2000..2117);
            assert_eq!(prompt_tokens.len(), 245);
            let mut turn_tokens = prompt_tokens.clone();
            turn_tokens.extend(3000..3023);
            assert_eq!(turn_tokens.len(), 268);

            let mut turn = cache
                .admit(&prefix, &prompt_tokens, turn_tokens.len(), true, |pages| {
                    Placement {
                        slot: 1,
                        pages,
                        ..Placement::default()
                    }
                })?
                .placement;
            write_placement_kv(&kv, &turn, 0, prompt_tokens.len(), 0xB0)?;
            turn.len = prompt_tokens.len();
            ensure!(cache.capture(
                &prefix,
                SnapshotKind::Prompt,
                &prompt_tokens,
                &turn,
                After::from_logits(&[1.0], true),
            )?);
            finish_host_stores(&mut cache)?;
            // Independent prompt must NOT alias prior's host slabs for shared pages 0..2.
            let after_prompt = cache.stats().host.context("missing host stats")?;
            assert_eq!(
                after_prompt.pages_shared, 0,
                "independent prompt aliased prior request's host pages (ranks={ranks})"
            );
            assert_eq!(after_prompt.pages_copied, 3 + 4);

            // Decode across page boundary (245..268) on the same placement and capture Turn(268).
            write_placement_kv(&kv, &turn, prompt_tokens.len(), turn_tokens.len(), 0xB0)?;
            turn.len = turn_tokens.len();
            let (expected_full, expected_swa) =
                read_placement_kv(&kv, &streams, &turn, turn_tokens.len())?;
            assert_ne!(
                &expected_full[..prior_prefix_full.len()],
                prior_prefix_full.as_slice(),
                "test patterns A and B must differ on shared leading pages"
            );
            ensure!(cache.capture(
                &prefix,
                SnapshotKind::Turn,
                &turn_tokens,
                &turn,
                After::from_logits(&[1.0], true),
            )?);
            finish_host_stores(&mut cache)?;
            cache.release(&prefix, &turn.pages)?;
            // Prompt(245) -> Turn(268) shares physical pages 0..3 by allocation generation.
            let after_turn = cache.stats().host.context("missing host stats")?;
            assert_eq!(
                after_turn.pages_shared, 3,
                "same-lineage turn should deduplicate its 3 unchanged full pages (ranks={ranks})"
            );
            assert_eq!(after_turn.pages_copied, 3 + 4 + 2);

            // 3. Evict device table entries (keeping host snapshots) and poison all device memory.
            cache.clear(&prefix)?;
            poison_all(&kv, &prefix, 0x5a)?;

            // 4. Full host promotion of Turn(268) into a fresh slot must restore pattern B verbatim.
            let restored = cache.admit(&prefix, &turn_tokens, turn_tokens.len() + 2, true, |pages| {
                Placement {
                    slot: 2,
                    pages,
                    ..Placement::default()
                }
            })?;
            let stats = cache.stats();
            assert_eq!(
                (stats.host_promotions, stats.mark_promotions, stats.restore_failures),
                (1, 0, 0),
                "expected one clean full host promotion (ranks={ranks}): {stats:?}"
            );
            let source = restored.source.context("expected promoted turn hit")?;
            assert!(source.host && !source.partial);
            assert_eq!((source.frontier, restored.resume, restored.placement.len), (268, 268, 268));

            let (actual_full, actual_swa) =
                read_placement_kv(&kv, &streams, &restored.placement, turn_tokens.len())?;
            assert_eq!(
                actual_full, expected_full,
                "promoted turn full-attention pages differed (ranks={ranks})"
            );
            assert_eq!(
                actual_swa, expected_swa,
                "promoted turn SWA window differed (ranks={ranks})"
            );
            cache.release(&prefix, &restored.placement.pages)?;
        }
        Ok(())
    }
}
