//! End-to-end pure-CPU serving integration tests for `#1521` PR 4 (`KvTierRuntime` wired into
//! `shared::qwen::scheduler::schedule`, real `PrefixCache`, real `KvReserve`, real `#1519`
//! `KvVaultTransport` Spark vault, `SharedHostDdr5Vault`, and `ProgressDriverHandle`).

use super::*;
use crate::shared::loop_abort::LoopAbortConfig;
use crate::shared::memory::device::{Allocation, Device, Stream as DeviceStream};
use crate::shared::prefill_share::DecodeShareArgs;
use crate::shared::prefix::budget::HostBudget;
use crate::shared::prefix::remote_copy::{
    tests::make_mock_cluster_with_retained, ProducerReady, VaultLimits, VaultStatus,
};
use crate::shared::prefix::{HostCopyEngine, KvTierModeArg, PrefixArgs};
use crate::shared::qwen::scheduler::{
    schedule,
    testing::{byte_tokenizer, native_request},
    Backend, DraftSeq, DraftState, DraftTiming, Drafts, Geometry, Placement, Prompt, Verified,
};
use crate::shared::token_io::{DeviceLogits, SelectPlacement, TokenSelector};
use cuteafd_api::openai::{InferenceChunk, NativeFailure, NativeRequest};
use cuteafd_core::memory_layout::Tag;
use cuteafd_core::prefix::{OpenPageRows, ReuseRule, SnapshotKind};
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout};
use cuteafd_engine::media::{EncodeJob, MediaAdmission, MediaKeys, RequestMedia};
use cuteafd_engine::prefix::{
    After, BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig,
    PrefixFamily, RefPagePool, RestoreCandidate, RestoreContext, RestorePlan, TailCopy,
};
use cuteafd_engine::reserve::{KvReserve, ReserveConfig};
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_transport::remote_arena::mock::{MockLocalMemory, MockRemoteArenaBackend};
use cuteafd_transport::wait_policy::HostWait;
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

const PAGE_ROWS: usize = 64;
const LATENT_ROW_BYTES: usize = 64;
const INDEX_ROW_BYTES: usize = 16;
const LATENT_PAGE_BYTES: usize = PAGE_ROWS * LATENT_ROW_BYTES; // 4,096 B
const INDEX_PAGE_BYTES: usize = PAGE_ROWS * INDEX_ROW_BYTES; // 1,024 B
const PAGE_STRIDE: usize = 8192; // 4 KiB-aligned per-page slot (latent @ +0, index @ +4096)
const DEV_BASE: u64 = 0x10_0000;
const TEST_VOCAB: usize = 256;

fn plain_page(records: u64, width: u64) -> KvBankPage {
    KvBankPage {
        page_bytes: records * width,
        records_per_page: records,
        record_bytes: width,
        format_version: 1,
        bms: None,
    }
}

/// Deterministic byte-level tokenizer mapping every printable ASCII byte 1-to-1 to its byte ID.
fn exact_byte_tokenizer() -> tempfile::TempDir {
    let dir = byte_tokenizer();
    let path = dir.path().join("tokenizer.json");
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    json["pre_tokenizer"] = serde_json::json!({
        "type": "Split",
        "pattern": { "Regex": "." },
        "behavior": "Isolated",
        "invert": false
    });
    std::fs::write(&path, json.to_string()).unwrap();
    let tok = cuteafd_loader_io::LoadedTokenizer::from_snapshot(dir.path())
        .expect("exact_byte_tokenizer must load cleanly");
    assert_eq!(
        tok.encode_ids(&make_prompt(1, 128)).unwrap().len(),
        128,
        "exact_byte_tokenizer must encode 128 ASCII chars to exact 128 tokens"
    );
    dir
}

/// Builds a deterministic ASCII prompt of exact length `len` whose byte tokens uniquely identify
/// `(tag, position)`.
fn make_prompt(tag: u8, len: usize) -> String {
    let mut s = String::with_capacity(len);
    for pos in 0..len {
        // Printable ASCII range `A..=Z` (`65..=90`) and `a..=z` (`97..=122`), avoiding whitespace.
        let idx = ((tag as usize).wrapping_mul(17) + pos) % 52;
        let ch = if idx < 26 {
            (b'A' + idx as u8) as char
        } else {
            (b'a' + (idx - 26) as u8) as char
        };
        s.push(ch);
    }
    s
}

/// Deterministic expected latent KV row bytes for `(token, logical_pos)`.
fn expected_latent_row(token: u32, pos: usize) -> [u8; LATENT_ROW_BYTES] {
    let mut out = [0u8; LATENT_ROW_BYTES];
    for (j, byte) in out.iter_mut().enumerate() {
        *byte = ((token.wrapping_mul(31) as usize)
            .wrapping_add(pos.wrapping_mul(13))
            .wrapping_add(j.wrapping_mul(7))
            .wrapping_add(0x5A)) as u8;
    }
    out
}

/// Deterministic expected index KV row bytes for `(token, logical_pos)`.
fn expected_index_row(token: u32, pos: usize) -> [u8; INDEX_ROW_BYTES] {
    let mut out = [0u8; INDEX_ROW_BYTES];
    for (j, byte) in out.iter_mut().enumerate() {
        *byte = ((token.wrapping_mul(19) as usize)
            .wrapping_add(pos.wrapping_mul(29))
            .wrapping_add(j.wrapping_mul(11))
            .wrapping_add(0xA5)) as u8;
    }
    out
}

fn latent_page_offset(page: u32) -> usize {
    (page as usize) * PAGE_STRIDE
}

fn index_page_offset(page: u32) -> usize {
    (page as usize) * PAGE_STRIDE + LATENT_PAGE_BYTES
}

#[derive(Clone, Default)]
struct ServingPlacement {
    len: usize,
    slot: i32,
    pages: Vec<u32>,
    /// Tracks prompt + decoded token history for byte-exact KV verification inside `prefill_device`
    /// and `verify_device`!
    verified_tokens: Vec<u32>,
}

impl Placement for ServingPlacement {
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
        self.slot
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        &[]
    }
}

#[derive(Default)]
struct NoopDraft;
impl DraftState for NoopDraft {
    fn pending_rows(&self) -> usize {
        0
    }
    fn close(&mut self, _: u32) {}
}

#[derive(Clone)]
enum TestDeviceMem {
    Vec(Arc<Mutex<Vec<u8>>>),
    Mock(MockLocalMemory),
}

impl TestDeviceMem {
    fn read_slice(&self, offset: usize, len: usize) -> Vec<u8> {
        match self {
            Self::Vec(v) => v.lock().unwrap()[offset..offset + len].to_vec(),
            Self::Mock(m) => m.read(0, offset, len),
        }
    }

    fn write_slice(&self, offset: usize, data: &[u8]) {
        match self {
            Self::Vec(v) => v.lock().unwrap()[offset..offset + data.len()].copy_from_slice(data),
            Self::Mock(m) => m.write(0, offset, data),
        }
    }
}

struct SimulatedKvFamily {
    layout: FamilyLayout,
    device_mem: TestDeviceMem,
    drop_counter: Option<Arc<AtomicUsize>>,
}

impl Drop for SimulatedKvFamily {
    fn drop(&mut self) {
        if let Some(c) = &self.drop_counter {
            c.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl SimulatedKvFamily {
    fn new(pages: usize, device_mem: TestDeviceMem) -> Self {
        Self::with_options(pages, device_mem, PageOwners::Uniform, None)
    }

    fn with_options(
        pages: usize,
        device_mem: TestDeviceMem,
        page_owners: PageOwners,
        drop_counter: Option<Arc<AtomicUsize>>,
    ) -> Self {
        Self {
            layout: FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS,
                pages,
                page_bytes: LATENT_PAGE_BYTES + INDEX_PAGE_BYTES,
                mark_bytes: 0,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners,
                draft_page_bytes: 0,
            },
            device_mem,
            drop_counter,
        }
    }
}

impl PrefixFamily<()> for SimulatedKvFamily {
    type Placement = ServingPlacement;

    fn layout(&self) -> FamilyLayout {
        self.layout
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::test_only(
            "glm54_cpu_sim",
            self.layout.page_rows,
            self.layout.mark_bytes > 0,
            self.layout.page_owners == PageOwners::Parity,
            self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
        )
    }
    fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] {
        &p.pages
    }
    fn extend_pages(&self, placement: &mut ServingPlacement, pages: &[u32]) -> Result<(), BoxError> {
        placement.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, placement: &ServingPlacement) -> usize {
        placement.len
    }
    fn capture(&self, _: MarkSlot, _: &ServingPlacement, _: usize) -> Result<(), BoxError> {
        Ok(())
    }
    fn restore(
        &self,
        _: Option<MarkSlot>,
        placement: &mut ServingPlacement,
        len: usize,
    ) -> Result<(), BoxError> {
        placement.len = len;
        Ok(())
    }
    fn plan_restore(&self, candidate: RestoreCandidate<'_>) -> RestorePlan {
        RestorePlan::under(self.layout.reuse(), candidate)
    }
    fn restore_with(
        &self,
        _mark: Option<&cuteafd_engine::prefix::Mark>,
        _meta: Option<&()>,
        placement: &mut ServingPlacement,
        plan: &RestorePlan,
        context: &RestoreContext<'_>,
    ) -> Result<(), BoxError> {
        let resume = plan.resume();
        placement.len = resume;
        placement.verified_tokens = context.native_tokens[..resume].to_vec();
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let src_lat = latent_page_offset(copy.from);
        let dst_lat = latent_page_offset(copy.to);
        let lat_bytes = copy.rows * LATENT_ROW_BYTES;
        let lat_tmp = self.device_mem.read_slice(src_lat, lat_bytes);
        self.device_mem.write_slice(dst_lat, &lat_tmp);

        let src_idx = index_page_offset(copy.from);
        let dst_idx = index_page_offset(copy.to);
        let idx_bytes = copy.rows * INDEX_ROW_BYTES;
        let idx_tmp = self.device_mem.read_slice(src_idx, idx_bytes);
        self.device_mem.write_slice(dst_idx, &idx_tmp);
        Ok(())
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        vec![
            DeviceRange {
                addr: DEV_BASE + latent_page_offset(page) as u64,
                bytes: LATENT_PAGE_BYTES,
            },
            DeviceRange {
                addr: DEV_BASE + index_page_offset(page) as u64,
                bytes: INDEX_PAGE_BYTES,
            },
        ]
    }
    fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> {
        Vec::new()
    }
}

/// Maps 2-component (`latent` + `index`) 64-token units between `PrefixCache` physical page IDs
/// and either `#1519` Spark `DEV_BASE`-addressed regions OR 0-based `HostDdr5Vault` `device_mem`.
struct DualBankMapper {
    omit_next_fetch: bool,
    spark_specs: Vec<tx::StoreLegSpec>,
    host_specs: Vec<tx::StoreLegSpec>,
    spark_base: u64,
    host_base: u64,
}

impl DualBankMapper {
    fn new(spark_base: u64, host_base: u64) -> Self {
        let specs = vec![
            tx::StoreLegSpec {
                vault_id: 0,
                owner_rank: 0,
                format_tag: 1,
                subpage_rows: PAGE_ROWS as u16,
            },
            tx::StoreLegSpec {
                vault_id: 1,
                owner_rank: 0,
                format_tag: 2,
                subpage_rows: PAGE_ROWS as u16,
            },
        ];
        Self {
            omit_next_fetch: false,
            spark_specs: specs.clone(),
            host_specs: specs,
            spark_base,
            host_base,
        }
    }

    fn base_for(&self, tier: BackingTier) -> u64 {
        match tier {
            BackingTier::SparkRdma => self.spark_base,
            BackingTier::HostDdr5 => self.host_base,
        }
    }
}

impl KvTierPageMapper for DualBankMapper {
    fn store_leg_specs(&self, tier: BackingTier) -> &[tx::StoreLegSpec] {
        match tier {
            BackingTier::SparkRdma => &self.spark_specs,
            BackingTier::HostDdr5 => &self.host_specs,
        }
    }

    fn build_store_reqs(
        &mut self,
        tier: BackingTier,
        unit_pages: &[u32],
        legs: &[ComponentLeg],
    ) -> Vec<VaultStoreReq> {
        assert_eq!(unit_pages.len(), 1, "64-tok native unit = 1 64-tok page");
        let page = unit_pages[0];
        let base = self.base_for(tier);
        vec![
            VaultStoreReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                bank_ranges: vec![DeviceRange {
                    addr: base + latent_page_offset(page) as u64,
                    bytes: LATENT_PAGE_BYTES,
                }],
                producer_ready_token: 0,
                device_id: 0,
            },
            VaultStoreReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                bank_ranges: vec![DeviceRange {
                    addr: base + index_page_offset(page) as u64,
                    bytes: INDEX_PAGE_BYTES,
                }],
                producer_ready_token: 0,
                device_id: 0,
            },
        ]
    }

    fn build_fetch_reqs(
        &mut self,
        tier: BackingTier,
        _unit_idx: usize,
        frames: &[(u32, u64)],
        legs: &[ComponentLeg],
    ) -> Vec<VaultFetchReq> {
        assert_eq!(frames.len(), 1);
        if std::mem::take(&mut self.omit_next_fetch) {
            return Vec::new();
        }
        let page = frames[0].0;
        let base = self.base_for(tier);
        vec![
            VaultFetchReq {
                vault_id: legs[0].vault_id,
                slot: legs[0].slot,
                generation: legs[0].generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: base + latent_page_offset(page) as u64,
                        bytes: LATENT_PAGE_BYTES,
                    },
                )],
                device_id: 0,
            },
            VaultFetchReq {
                vault_id: legs[1].vault_id,
                slot: legs[1].slot,
                generation: legs[1].generation,
                dst_ranges: vec![(
                    0,
                    DeviceRange {
                        addr: base + index_page_offset(page) as u64,
                        bytes: INDEX_PAGE_BYTES,
                    },
                )],
                device_id: 0,
            },
        ]
    }
}

type RuntimeBuilder<'a> = Box<
    dyn Fn(
            &PrefixArgs,
            &SimulatedKvFamily,
            &mut PrefixCache<HostCopyEngine<'a>, ()>,
        ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>>
        + 'a,
>;

/// Real CPU serving backend driving `shared::qwen::scheduler::schedule` with byte-exact KV page
/// writes & verification in `device_mem`.
struct KvTierServingBackend<'a> {
    library: &'a NativeLibrary,
    head: CuteafdDeviceBuffer,
    stream: *mut std::ffi::c_void,
    pool_pages: usize,
    max_context: usize,
    slots: usize,
    device_mem: TestDeviceMem,
    profile: RefCell<[f64; 2]>,
    runtime_builder: RuntimeBuilder<'a>,
    build_calls: Arc<AtomicUsize>,
    verified_prefill_bytes: Arc<AtomicUsize>,
    verified_decode_bytes: Arc<AtomicUsize>,
    decode_steps: Arc<AtomicUsize>,
    on_decode_step: Option<Box<dyn Fn(usize) + 'a>>,
}

impl<'a> KvTierServingBackend<'a> {
    fn verify_prefix_kv(&self, placement: &ServingPlacement, during_decode: bool) {
        let n = placement.len;
        assert_eq!(
            placement.verified_tokens.len(),
            n,
            "verified_tokens len ({}) != placement.len ({n})",
            placement.verified_tokens.len()
        );
        for pos in 0..n {
            let page = placement.pages[pos / PAGE_ROWS];
            let row = pos % PAGE_ROWS;
            let token = placement.verified_tokens[pos];

            let lat_off = latent_page_offset(page) + row * LATENT_ROW_BYTES;
            let want_lat = expected_latent_row(token, pos);
            let got_lat = self.device_mem.read_slice(lat_off, LATENT_ROW_BYTES);
            assert_eq!(
                got_lat.as_slice(),
                &want_lat,
                "BYTE-EXACT LATENT KV MISMATCH at pos={pos} page={page} row={row} token={token} (decode={during_decode})"
            );

            let idx_off = index_page_offset(page) + row * INDEX_ROW_BYTES;
            let want_idx = expected_index_row(token, pos);
            let got_idx = self.device_mem.read_slice(idx_off, INDEX_ROW_BYTES);
            assert_eq!(
                got_idx.as_slice(),
                &want_idx,
                "BYTE-EXACT INDEX KV MISMATCH at pos={pos} page={page} row={row} token={token} (decode={during_decode})"
            );
        }
        let total = n * (LATENT_ROW_BYTES + INDEX_ROW_BYTES);
        if during_decode {
            self.verified_decode_bytes.fetch_add(total, Ordering::SeqCst);
        } else {
            self.verified_prefill_bytes.fetch_add(total, Ordering::SeqCst);
        }
    }

    fn write_kv_rows(&self, placement: &mut ServingPlacement, tokens: &[u32]) {
        let start = placement.len;
        for (i, &token) in tokens.iter().enumerate() {
            let pos = start + i;
            let page = placement.pages[pos / PAGE_ROWS];
            let row = pos % PAGE_ROWS;

            let lat_off = latent_page_offset(page) + row * LATENT_ROW_BYTES;
            let want_lat = expected_latent_row(token, pos);
            self.device_mem.write_slice(lat_off, &want_lat);

            let idx_off = index_page_offset(page) + row * INDEX_ROW_BYTES;
            let want_idx = expected_index_row(token, pos);
            self.device_mem.write_slice(idx_off, &want_idx);

            placement.verified_tokens.push(token);
        }
        placement.len = start + tokens.len();
    }

    fn write_logits(&self, winners: &[u32]) -> anyhow::Result<DeviceLogits> {
        let mut bytes = Vec::with_capacity(winners.len() * TEST_VOCAB * 4);
        for &winner in winners {
            for v in 0..TEST_VOCAB {
                let score = if v == winner as usize { 10.0f32 } else { 0.0f32 };
                bytes.extend_from_slice(&score.to_le_bytes());
            }
        }
        self.library.copy_h2d(self.head, &bytes)?;
        Ok(DeviceLogits {
            ptr: self.head.ptr,
            rows: winners.len(),
            vocab: TEST_VOCAB,
            stride: TEST_VOCAB,
            stream: self.stream,
            greedy: None,
        })
    }
}

impl<'a> Backend<'a> for KvTierServingBackend<'a> {
    type Placement = ServingPlacement;
    type Draft = NoopDraft;
    type History = ();
    type Coordinates = ();
    type Encoder = crate::shared::qwen::Encoder;
    type Meta = ();
    type Prefix = SimulatedKvFamily;

    fn geometry(&self) -> Geometry {
        Geometry {
            family: "glm54_cpu_sim",
            vocab_size: TEST_VOCAB,
            max_context: self.max_context,
            slots: self.slots,
            prefill_rows: 256,
            decode_rows: 8,
        }
    }

    fn library(&self) -> &'a NativeLibrary {
        self.library
    }

    fn profile(&self) -> &RefCell<[f64; 2]> {
        &self.profile
    }

    fn prefix_cache(
        &self,
        args: &PrefixArgs,
        _lanes: usize,
    ) -> anyhow::Result<(SimulatedKvFamily, PrefixCache<HostCopyEngine<'a>, ()>)> {
        let family = SimulatedKvFamily::new(self.pool_pages, self.device_mem.clone());
        let cache = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: args.prefix_cache_entries,
                mark_slots: 0,
                keep_logits: true,
                min_tokens: args.prefix_cache_min_tokens,
            },
            None,
        )?;
        Ok((family, cache))
    }

    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &SimulatedKvFamily,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
    ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>> {
        self.build_calls.fetch_add(1, Ordering::SeqCst);
        (self.runtime_builder)(args, family, cache)
    }

    fn prepare(
        &self,
        job: NativeRequest,
        tokens: Vec<u32>,
    ) -> anyhow::Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        let keys = MediaKeys::new(&tokens, TEST_VOCAB as u32, &[])?;
        let media = RequestMedia::new(Vec::new(), 8, tokens.len())?;
        Ok((Prompt { job, tokens, keys }, media, Vec::new()))
    }

    fn probe_features(
        &self,
        _: &Prompt,
        _: &mut RequestMedia,
        _: &mut cuteafd_engine::media::EmbeddingCache,
        _: &Path,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn coordinates(
        &self,
        _: &[u32],
        _: &NativeRequest,
        _: &RequestMedia,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn placement(&self, pages: Vec<u32>, slot: i32) -> ServingPlacement {
        ServingPlacement {
            len: 0,
            slot,
            pages,
            verified_tokens: Vec::new(),
        }
    }

    fn bind_request(
        &self,
        placement: &mut ServingPlacement,
        _: (),
        _: RequestMedia,
        tokens: &[u32],
        resume: usize,
    ) -> anyhow::Result<()> {
        placement.len = resume;
        placement.verified_tokens = tokens[..resume].to_vec();
        Ok(())
    }

    fn history(&self, _: &ServingPlacement) {}
    fn require_live(&self) -> anyhow::Result<()> {
        Ok(())
    }

    fn prefill_device(
        &self,
        placement: &mut ServingPlacement,
        tokens: &[u32],
        _logit_rows: usize,
        _pool: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        if placement.len > 0 {
            self.verify_prefix_kv(placement, false);
        }
        self.write_kv_rows(placement, tokens);
        let winner = b'X' as u32;
        Ok(Some(self.write_logits(&[winner])?))
    }

    fn verify_device(
        &self,
        sequences: &mut [(&mut ServingPlacement, &[u32])],
        _speculative: bool,
        _pool: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        let step_num = self.decode_steps.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(cb) = &self.on_decode_step {
            cb(step_num);
        }
        let mut winners = Vec::with_capacity(sequences.len());
        for (placement, rows) in sequences.iter_mut() {
            self.verify_prefix_kv(placement, true);
            self.write_kv_rows(placement, rows);
            winners.push((b'a' as u32) + ((placement.len as u32) % 26));
        }
        Ok(Some(self.write_logits(&winners)?))
    }

    fn score_device(
        &self,
        sequences: &mut [(&mut ServingPlacement, &[u32])],
        pool: &RefPagePool,
    ) -> anyhow::Result<Option<DeviceLogits>> {
        self.verify_device(sequences, false, pool)
    }

    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize {
        rows
    }

    fn verify_attention_trace(
        &self,
        _: &[Vec<usize>],
        _: usize,
    ) -> crate::shared::speculation_trace::Deferred {
        crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
    }

    fn prefill_draft(
        &self,
        _: &ServingPlacement,
        _: usize,
        _: &[u32],
        _: Option<u32>,
        _: &mut NoopDraft,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn draft(
        &self,
        _: &mut [DraftSeq<'_, ServingPlacement, NoopDraft>],
        _: &mut DraftTiming,
        _: &mut TokenSelector<'_>,
    ) -> anyhow::Result<Vec<Vec<u32>>> {
        unreachable!("neural draft disabled in test")
    }

    fn accept(
        &self,
        _: &mut [Verified<'_, ServingPlacement, NoopDraft, ()>],
        _: bool,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

struct RequestOutcome {
    prompt_tokens: usize,
    prompt_cache_hit_tokens: usize,
    generated_text: String,
    finished: bool,
    error: Option<NativeFailure>,
}

fn collect_request(
    mut rx: mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>,
) -> RequestOutcome {
    let mut out = RequestOutcome {
        prompt_tokens: 0,
        prompt_cache_hit_tokens: 0,
        generated_text: String::new(),
        finished: false,
        error: None,
    };
    while let Some(item) = rx.blocking_recv() {
        match item {
            Ok(InferenceChunk::Ready { prompt_usage, .. }) => {
                out.prompt_tokens = prompt_usage.prompt_tokens;
                out.prompt_cache_hit_tokens = prompt_usage.prompt_cache_hit_tokens;
            }
            Ok(InferenceChunk::Text { content, .. }) => {
                out.generated_text.push_str(&content);
            }
            Ok(InferenceChunk::Finish { .. }) => {
                out.finished = true;
            }
            Ok(InferenceChunk::Token { .. }) => {}
            Err(err) => {
                out.error = Some(err);
                break;
            }
        }
    }
    out
}

fn make_prefix_args(entries: usize, kv_tier: KvTierModeArg) -> PrefixArgs {
    let mut args = PrefixArgs::sidecar_device_only(4);
    args.prefix_cache_entries = entries;
    args.prefix_cache_min_tokens = 64;
    args.host_cache_bytes = HostBudget::Bytes(512 << 20);
    args.kv_tier = kv_tier;
    args.reserve.kv_decode_reserve_chunk = 64;
    args.reserve.max_output_tokens = 64;
    args
}

/// Helper building a real 2-rank `#1519` `OwnedSparkServingVault<MockRemoteArenaBackend>` sharing
/// `MockLocalMemory` region 0 with simulated GPU KV pages + recorded `ProducerReady` CUDA event.
fn build_mock_spark_vault<'a>(
    library: &'a NativeLibrary,
    stream: &DeviceStream<'a>,
    dev_buf_bytes: usize,
    spark_slots: u64,
) -> anyhow::Result<(
    OwnedSparkServingVault<'a, MockRemoteArenaBackend>,
    MockLocalMemory,
)> {
    let (mut engine, shared, _failures) = make_mock_cluster_with_retained(
        2,
        16 << 20,
        &[(DEV_BASE, dev_buf_bytes, 0, true)],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    engine.set_owner_landing_verified_for_test(true);
    static NIC_SEQ: AtomicU64 = AtomicU64::new(1);
    let nic = format!("test-serve-kv-tier-{}", NIC_SEQ.fetch_add(1, Ordering::Relaxed));
    for r in 0..2 {
        engine.rank_engine_mut(r).backend_mut().set_rdma_port(&nic, 1);
    }
    let layouts = [
        KvVaultLayout::new(spark_slots, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 2)?,
        KvVaultLayout::new(spark_slots, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 2)?,
    ];
    let registry = SparkVaultRegistry::reserve_on_engine(
        &mut engine,
        &layouts,
        VaultLimits {
            tickets: 8,
            ops_per_ticket: 32,
            timeout: Duration::from_secs(5),
        },
    )?;
    let device = Device { library, id: 0 };
    let mut producer = ProducerReady::new(device)?;
    producer.record(stream)?;
    Ok((
        OwnedSparkServingVault::new(engine, registry, vec![producer]),
        shared,
    ))
}

#[tokio::test]
async fn step_record_cancellation_drains_and_visible_reads_follow_gpu_retirement() -> anyhow::Result<()> {
    run_step_record_read(RecordCase::NoDriver).await?;
    run_step_record_read(RecordCase::WithDriver).await?;
    run_step_record_read(RecordCase::BeforeConsumer).await
}

#[tokio::test]
async fn wedged_record_shutdown_disables_spark_before_any_sibling_release() -> anyhow::Result<()> {
    run_step_record_read(RecordCase::Wedged).await
}

#[tokio::test]
async fn failed_step_records_recycle_only_on_proven_drain() -> anyhow::Result<()> {
    for cancelled in [false, true] {
        for quiescent in [false, true] {
            run_step_record_read(RecordCase::Failure { cancelled, quiescent }).await?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum RecordCase {
    NoDriver,
    WithDriver,
    BeforeConsumer,
    Wedged,
    Failure { cancelled: bool, quiescent: bool },
}

async fn run_step_record_read(case: RecordCase) -> anyhow::Result<()> {
    use records::{RecordScratch, RecordSelection};
    use cuteafd_transport::remote_arena::MockFault;
    use cuteafd_hostcache::copy::StubCopyEngine;
    use std::rc::Rc;

    // Permit faults to be armed after the real Spark store has completed.
    struct SharedVault<'a>(Rc<RefCell<OwnedSparkServingVault<'a, MockRemoteArenaBackend>>>);
    impl ServingVault<StubCopyEngine> for SharedVault<'_> {
        fn backing_tier(&self) -> BackingTier { BackingTier::SparkRdma }

        fn access_vault(
            &mut self,
            cache: &mut PrefixCache<StubCopyEngine>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            self.0.borrow_mut().access_vault(cache, f)
        }
    }
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let stream = DeviceStream::new(Device { library: &library, id: 0 })?;
    let (vault, mem) = build_mock_spark_vault(&library, &stream, 5 * PAGE_STRIDE, 4)?;
    let vault = Rc::new(RefCell::new(vault));
    let family = SimulatedKvFamily::new(4, TestDeviceMem::Mock(mem.clone()));
    let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine> = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 1, mark_slots: 0, keep_logits: false, min_tokens: PAGE_ROWS },
        None,
    )?;
    let mapper = DualBankMapper::new(DEV_BASE, 0);
    let staging = DeviceRange { addr: DEV_BASE + 4 * PAGE_STRIDE as u64, bytes: 2 * LATENT_ROW_BYTES };
    let mut scratch = RecordScratch::new(0, mapper.spark_specs[0],
        plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), staging, 2);
    let pending = Arc::new(AtomicBool::new(false));
    let wake = WakeSignal::new();
    let notify = Arc::new(tokio::sync::Notify::new());
    let driver = if matches!(case, RecordCase::WithDriver | RecordCase::BeforeConsumer | RecordCase::Wedged) {
        Some(ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake.clone(),
            vec![Box::new(SchedulerWakeParticipant::new(
                "record-step", Arc::clone(&pending), Arc::clone(&notify),
            ))],
            HostWait::Block, Duration::from_millis(1), Duration::from_millis(100),
        )?)
    } else {
        None
    };
    let mut tier = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::Spark, native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: 2, max_evict_units_per_step: 2,
        },
        Box::new(SharedVault(Rc::clone(&vault))), None, Box::new(mapper), driver, wake.clone(), notify, Arc::clone(&pending),
    )?;
    let tokens: Vec<u32> = (1..=PAGE_ROWS as u32).collect();
    let src = cache.admit_cold(&family, PAGE_ROWS, PAGE_ROWS, |pages| ServingPlacement {
        len: PAGE_ROWS, slot: 0, pages, verified_tokens: tokens.clone(),
    })?.placement;
    for (i, &token) in tokens.iter().enumerate() {
        mem.write(0, latent_page_offset(src.pages[0]) + i * LATENT_ROW_BYTES, &expected_latent_row(token, i));
    }
    assert!(cache.capture_media(&family, SnapshotKind::Turn, &tokens, &[], &src, After::default())?);
    cache.release(&family, &src.pages)?;
    assert_eq!(tier.ensure_capture_room(&mut cache, &family, SnapshotKind::Turn)?, EvictStepResult::Sufficient);
    let source = tier.coordinator().vaulted_snapshots().values().next().unwrap().clone();
    let snapshot = source.snapshot_id;
    let unit = &source.units[0];
    let select = |rows: &'static [u64]| RecordSelection {
        logical_unit: unit.logical_unit_idx, binding: unit.legs[0], bank: 0, rows,
    };
    let selections = [select(&[63]), select(&[3])];
    let event = tier.pin_gpu_step(0, vec![])?;
    let spark = BackingTier::SparkRdma;
    let rank = vault.borrow().registry().layout(0)?.bank_location(u64::from(unit.legs[0].slot), 0)?.0;
    if case == RecordCase::Wedged {
        // A second unpinned entry would be a valid LRU victim on a healthy tier.
        let other: Vec<u32> = tokens.iter().rev().copied().collect();
        let sibling = cache.admit_cold(&family, PAGE_ROWS, PAGE_ROWS, |pages| ServingPlacement {
            len: PAGE_ROWS, slot: 0, pages, verified_tokens: other.clone(),
        })?.placement;
        assert!(cache.capture_media(&family, SnapshotKind::Turn, &other, &[], &sibling, After::default())?);
        cache.release(&family, &sibling.pages)?;
        assert_eq!(tier.ensure_capture_room(&mut cache, &family, SnapshotKind::Turn)?, EvictStepResult::Sufficient);
        assert_eq!(tier.coordinator().vaulted_snapshots().len(), 2);
        vault.borrow_mut().engine_mut().rank_engine_mut(rank).backend_mut().auto_execute_on_post = false;
    }
    if let RecordCase::Failure { quiescent, .. } = case {
        let mut v = vault.borrow_mut();
        let backend = v.engine_mut().rank_engine_mut(rank).backend_mut();
        for qp_idx in 0..4 {
            backend.push_fault(MockFault::MidChainError { qp_idx, fail_index: 0, status: 12, garbage_opcode: 0xdead_beef });
            if !quiescent {
                backend.push_fault(MockFault::FailDrainQp { qp_idx });
            }
        }
    }
    if matches!(case, RecordCase::Wedged | RecordCase::Failure { .. }) {
        let cancelled = !matches!(case, RecordCase::Failure { cancelled: false, .. });
        let clean = matches!(case, RecordCase::Failure { quiescent: true, .. });
        if cancelled {
            tokio::select! {
                biased;
                result = tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch, || Ok(Some(&selections))) =>
                    panic!("unexpected synchronous result: {result:?}"),
                _ = std::future::ready(()) => {}
            }
            assert!(tier.has_blocking_work());
            // The initial owner poll must drive a post before parking.
            assert!(vault.borrow().engine().rank_engine(rank).in_flight_read_bytes() > 0);
            if case != RecordCase::Wedged {
                tier.poll_and_step(&mut cache, &family)?;
            }
        } else {
            assert!(matches!(tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch,
                || Ok(Some(&selections))).await, Err(KvPagingError::Transport { quiescent, .. }) if quiescent == clean));
        }
        tier.retire_gpu_step(event);
        if case == RecordCase::Wedged {
            assert!(tier.has_parked_driver_work());
            assert!(tier.coordinator().has_droppable_vault_snapshot(spark));
            assert_eq!(vault.borrow().registry().vault_free_slots(0)?, 2);
        }
        let report = tier.shutdown(&mut cache, &family, vec![])?;
        assert!(matches!(tier.coordinator().tier_health(spark), TierHealth::Down { quiescent, .. } if *quiescent == clean));
        assert!(matches!(vault.borrow().registry().health(), TierHealth::Down { quiescent, .. } if *quiescent == clean));
        assert_eq!(report.released_vaulted_snapshots, 0);
        assert_eq!(report.pending_cleanup_remaining, usize::from(!clean));
        assert_eq!(scratch.available(), clean);
        assert_eq!(tier.coordinator().fences().is_buffer_quarantined(staging.addr), !clean);
        if case == RecordCase::Wedged {
            assert_eq!(vault.borrow().registry().vault_free_slots(0)?, 2);
            assert_eq!(vault.borrow().registry().vault_free_slots(1)?, 2);
        }
        return Ok(());
    }

    // Dropping before D2H readiness must restore the previous driver flag.
    if case == RecordCase::NoDriver {
        tokio::select! {
            biased;
            result = tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch, || Ok(None)) =>
                panic!("unexpected descriptor completion: {result:?}"),
            _ = std::future::ready(()) => {}
        }
        assert!(!pending.load(Ordering::Acquire));
        assert!(scratch.available());
        assert!(!tier.has_blocking_work());
    }
    // Simulate an independent wake source already armed at discovery.
    let prior = case == RecordCase::WithDriver;
    pending.store(prior, Ordering::Release);
    let old_epoch = wake.epoch();
    let mut checks = 0;
    let ready = tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch, || {
        assert!(pending.load(Ordering::Acquire));
        assert!(wake.epoch() > old_epoch);
        checks += 1;
        Ok((checks > 1).then_some(selections.as_slice()))
    }).await?;
    assert_eq!(ready, Some(staging));
    assert_eq!(mem.read(0, 4 * PAGE_STRIDE, staging.bytes),
        [expected_latent_row(tokens[63], 63), expected_latent_row(tokens[3], 3)].concat());
    assert!(tier.has_blocking_work());
    tier.retire_gpu_step(ConsumerEventId(event.0 + 1));
    assert!(!scratch.available());
    assert!(tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
    assert!(!tier.has_parked_driver_work());
    assert_eq!(pending.load(Ordering::Acquire), prior);
    tier.poll_and_step(&mut cache, &family)?;
    assert!(!pending.load(Ordering::Acquire));
    assert!(tier.has_blocking_work());
    if case == RecordCase::BeforeConsumer {
        let report = tier.shutdown(&mut cache, &family, vec![])?;
        assert_eq!(report.pending_cleanup_remaining, 1);
        assert_eq!(report.released_vaulted_snapshots, 0);
        assert!(tier.coordinator().fences().is_buffer_quarantined(staging.addr));
        assert!(!scratch.available());
        return Ok(());
    }
    // A wake source appearing after the handoff must survive retirement.
    pending.store(!prior, Ordering::Release);
    tier.retire_gpu_step(event);
    assert_eq!(pending.load(Ordering::Acquire), !prior);
    tier.poll_and_step(&mut cache, &family)?;
    assert!(!pending.load(Ordering::Acquire));
    assert!(scratch.available());
    assert_eq!(tier.coordinator().vaulted_snapshots()[&snapshot], source);
    assert!(tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch, || Ok(Some(&selections))).await.is_err());

    // Cancel after the first submit. The second selection must never run.
    // The last round exercises shutdown while a cancellation is queued.
    let reversed = [select(&[3]), select(&[63])];
    for shutdown in [false, true] {
        let event = tier.pin_gpu_step(0, vec![])?;
        pending.store(prior, Ordering::Release);
        vault.borrow_mut().engine_mut().rank_engine_mut(rank).backend_mut().auto_execute_on_post = false;
        tokio::select! {
            biased;
            result = tier.fetch_step_records(&mut cache, &family, snapshot, event, &mut scratch, || Ok(Some(&reversed))) =>
                panic!("unexpected synchronous result: {result:?}"),
            _ = std::future::ready(()) => {}
        }
        tier.retire_gpu_step(event);
        assert!(!scratch.available());
        assert!(tier.has_blocking_work());
        assert!(tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
        assert_eq!(tier.has_parked_driver_work(), prior);
        assert!(pending.load(Ordering::Acquire));
        {
            let mut v = vault.borrow_mut();
            assert!(v.engine().rank_engine(rank).in_flight_read_bytes() > 0);
            let backend = v.engine_mut().rank_engine_mut(rank).backend_mut();
            for qp in 0..4 { backend.complete_qp(qp, false); }
            backend.auto_execute_on_post = true;
        }
        if shutdown {
            assert_eq!(tier.shutdown(&mut cache, &family, vec![])?.released_vaulted_snapshots, 1);
        } else {
            for _ in 0..16 {
                tier.poll_and_step(&mut cache, &family)?;
                if !tier.has_blocking_work() { break; }
            }
            assert_eq!(tier.coordinator().vaulted_snapshots()[&snapshot], source);
        }
        assert!(scratch.available());
        assert!(!pending.load(Ordering::Acquire));
        assert!(!tier.has_blocking_work());
        assert_eq!(mem.read(0, 4 * PAGE_STRIDE, staging.bytes),
            [expected_latent_row(tokens[3], 3), expected_latent_row(tokens[3], 3)].concat());
    }
    Ok(())
}

/// Bridges `HostDdr5Vault` to `MockLocalMemory` region 0 per exact `DeviceRange` so Spark primary
/// (`OwnedSparkServingVault`) and DDR5 fallback (`HostDdr5Vault`) share the exact same simulated
/// GPU memory without ever clobbering unrelated pages.
struct SyncedHostDdr5Inner {
    vault: HostDdr5Vault,
    vec_mem: Arc<Mutex<Vec<u8>>>,
    mock: MockLocalMemory,
    pending_fetches: Vec<(BackingTicket, Vec<DeviceRange>)>,
}

impl BackingVault for SyncedHostDdr5Inner {
    fn tier(&self) -> BackingTier {
        BackingVault::tier(&self.vault)
    }
    fn health(&self) -> &TierHealth {
        self.vault.health()
    }
    fn vault_count(&self) -> usize {
        self.vault.vault_count()
    }
    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.vault.vault_layout(vault_id)
    }
    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.vault.vault_geometry(vault_id)
    }
    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.vault.vault_capacity(vault_id)
    }
    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.vault.vault_free_slots(vault_id)
    }
    fn destination_address_space(&self, device_id: u32) -> u64 {
        self.vault.destination_address_space(device_id)
    }
    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        self.vault.reserve_slot(vault_id)
    }
    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        self.vault.release_slot(vault_id, slot, generation)
    }
    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        {
            let mut vec = self.vec_mem.lock().unwrap();
            for range in &req.bank_ranges {
                let off = range.addr as usize;
                let bytes = self.mock.read(0, off, range.bytes);
                vec[off..off + range.bytes].copy_from_slice(&bytes);
            }
        }
        self.vault.submit_seal(req)
    }
    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        let ticket = self.vault.submit_fetch(req)?;
        self.pending_fetches.push((
            ticket,
            req.dst_ranges.iter().map(|(_, r)| *r).collect(),
        ));
        Ok(ticket)
    }
    fn drive(&mut self) -> Result<(), KvPagingError> {
        self.vault.drive()
    }
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        let status = self.vault.poll_ticket(ticket);
        if matches!(status, VaultStatus::CompleteGpuVisible) {
            if let Some(pos) = self.pending_fetches.iter().position(|(t, _)| *t == ticket) {
                let (_, ranges) = self.pending_fetches.swap_remove(pos);
                let vec = self.vec_mem.lock().unwrap();
                for range in ranges {
                    let off = range.addr as usize;
                    self.mock.write(0, off, &vec[off..off + range.bytes]);
                }
            }
        } else if !matches!(status, VaultStatus::Pending) {
            if let Some(pos) = self.pending_fetches.iter().position(|(t, _)| *t == ticket) {
                self.pending_fetches.swap_remove(pos);
            }
        }
        status
    }
    fn has_pending_work(&self) -> bool {
        self.vault.has_pending_work()
    }
    fn mark_down(&mut self, quiescent: bool, reason: String) {
        self.vault.mark_down(quiescent, reason);
    }
}

#[derive(Clone)]
struct SyncedHostDdr5Vault {
    inner: Arc<Mutex<SyncedHostDdr5Inner>>,
}

impl SyncedHostDdr5Vault {
    fn new(
        layouts: &[KvVaultLayout],
        dev_bytes: usize,
        mock: MockLocalMemory,
    ) -> Result<Self, KvPagingError> {
        let vec_mem = Arc::new(Mutex::new(vec![0u8; dev_bytes]));
        let vault = HostDdr5Vault::new(layouts, true, Some(Arc::clone(&vec_mem)))?;
        Ok(Self {
            inner: Arc::new(Mutex::new(SyncedHostDdr5Inner {
                vault,
                vec_mem,
                mock,
                pending_fetches: Vec::new(),
            })),
        })
    }

    fn progress_participant(
        &self,
        name: impl Into<String>,
        scheduler_wakeup: Arc<tokio::sync::Notify>,
    ) -> SyncedHostVaultParticipant {
        SyncedHostVaultParticipant {
            name: name.into(),
            inner: Arc::clone(&self.inner),
            scheduler_wakeup,
        }
    }
}

impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for SyncedHostDdr5Vault {
    fn backing_tier(&self) -> BackingTier {
        BackingTier::HostDdr5
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let mut g = self.inner.lock().unwrap();
        f(&mut *g);
        Ok(())
    }
}

struct SyncedHostVaultParticipant {
    name: String,
    inner: Arc<Mutex<SyncedHostDdr5Inner>>,
    scheduler_wakeup: Arc<tokio::sync::Notify>,
}

impl ProgressParticipant for SyncedHostVaultParticipant {
    fn name(&self) -> &str {
        &self.name
    }

    fn drive(&mut self) -> Result<bool, KvPagingError> {
        let mut g = self.inner.lock().unwrap();
        if !g.vault.has_pending_work() {
            return Ok(false);
        }
        g.vault.drive()?;
        let still = g.vault.has_pending_work();
        drop(g);
        self.scheduler_wakeup.notify_one();
        Ok(!still)
    }

    fn has_work_or_credits(&self) -> bool {
        self.inner.lock().unwrap().vault.has_pending_work()
    }
}

/// 1. Default `KV_TIER=off` fast path: zero `build_kv_tier_runtime` calls, unchanged `/v1/stats`,
///    and exact on-card prefix hits through the real `scheduler::schedule` loop.
#[test]
fn kv_tier_off_fast_path_runs_real_scheduler_with_zero_overhead_and_exact_prefix_hit()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-off-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 8;
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let build_calls = Arc::new(AtomicUsize::new(0));
    let verified_decode_bytes = Arc::new(AtomicUsize::new(0));
    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 512,
        slots: 4,
        device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(|_, _, _| panic!("KV_TIER=off must NEVER call build_kv_tier_runtime")),
        build_calls: Arc::clone(&build_calls),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::clone(&verified_decode_bytes),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::Off);

    let prompt_a = make_prompt(1, 128);
    let prompt_a2 = format!("{prompt_a}{}", make_prompt(2, 16));

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            let (r1, ev1) = native_request(&prompt_a, 2);
            tx.blocking_send(r1).unwrap();
            let o1 = collect_request(ev1);
            assert!(o1.finished && o1.error.is_none(), "{:?}", o1.error);
            assert_eq!(o1.prompt_tokens, 128);
            assert_eq!(o1.prompt_cache_hit_tokens, 0);

            let (r2, ev2) = native_request(&prompt_a2, 2);
            tx.blocking_send(r2).unwrap();
            let o2 = collect_request(ev2);
            assert!(o2.finished && o2.error.is_none(), "{:?}", o2.error);
            assert_eq!(o2.prompt_tokens, 144);
            assert_eq!(o2.prompt_cache_hit_tokens, 128);
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    assert_eq!(build_calls.load(Ordering::SeqCst), 0);
    assert!(verified_decode_bytes.load(Ordering::SeqCst) > 0);
    let stats_val = stats.lock().unwrap().clone();
    assert!(
        stats_val.get("kv_tier").is_none(),
        "KV_TIER=off must leave /v1/stats completely unchanged: {stats_val}"
    );
    Ok(())
}

/// 2. Explicit `KV_TIER=spark|host-ddr5` against a backend returning `Ok(None)` MUST fail closed
///    strictly BEFORE signaling readiness!
#[test]
fn kv_tier_enabled_without_backend_runtime_fails_closed_before_readiness() -> anyhow::Result<()> {
    let _health_guard =
        crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-fail-head"))?;
    let dir = exact_byte_tokenizer();

    for mode in [KvTierModeArg::Spark, KvTierModeArg::HostDdr5] {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
        let build_calls = Arc::new(AtomicUsize::new(0));
        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 4,
            max_context: 256,
            slots: 4,
            device_mem: TestDeviceMem::Vec(dev_mem),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(|_, _, _| Ok(None)),
            build_calls: Arc::clone(&build_calls),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };
        let (_tx, mut rx) = mpsc::channel(4);
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        let ready_called = Cell::new(false);
        let err = schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &make_prefix_args(4, mode),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || {
                ready_called.set(true);
                Ok(())
            },
        )
        .expect_err("enabled KV_TIER without runtime must fail closed");
        assert!(!ready_called.get(), "readiness must NEVER publish on KV_TIER init failure");
        assert_eq!(build_calls.load(Ordering::SeqCst), 1);
        assert!(
            err.to_string().contains("did not attach a KV tiering runtime"),
            "{err:#}"
        );
    }
    Ok(())
}

/// 3. Non-pressured fast path (`KV_TIER=spark` enabled, everything fits on GPU): zero vault
///    writes, zero vault restores, exact on-card prefix hit, clean `ProgressDriverHandle` shutdown!
#[test]
fn kv_tier_no_pressure_fast_path_performs_zero_vault_ops_and_cleanly_shuts_down_driver()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-nopress-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 16; // plenty of GPU KV room for A (2 pages) + B (2 pages) + return A (3 pages)
    let (spark_vault, mock_mem) =
        build_mock_spark_vault(&library, &stream, pool_pages * PAGE_STRIDE, 8)?;
    let spark_cell = RefCell::new(Some(spark_vault));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 1024,
        slots: 4,
        device_mem: TestDeviceMem::Mock(mock_mem),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let vault = spark_cell.borrow_mut().take().expect("single build");
            let wake = WakeSignal::new();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                wake.clone(),
                vec![Box::new(SchedulerWakeParticipant::new(
                    "spark-wake",
                    Arc::clone(&pending),
                    Arc::clone(&sched_wake),
                ))],
                HostWait::Block,
                Duration::from_millis(1),
                Duration::from_secs(2),
            )?;
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::Spark,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(vault),
                None,
                Box::new(DualBankMapper::new(DEV_BASE, 0)),
                Some(driver),
                wake,
                sched_wake,
                pending,
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::Spark);

    let prompt_a = make_prompt(1, 128);
    let prompt_b = make_prompt(2, 128);
    let prompt_a2 = format!("{prompt_a}{}", make_prompt(3, 16));

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            for (prompt, want_hit) in [(&prompt_a, 0usize), (&prompt_b, 0), (&prompt_a2, 128)] {
                let (req, ev) = native_request(prompt, 2);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{:?}", o.error);
                assert_eq!(o.prompt_cache_hit_tokens, want_hit);
            }
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    let snap = telemetry.lock().unwrap().clone();
    assert_eq!(snap.mode, KvTierMode::Spark);
    assert!(snap.shutdown_completed, "ProgressDriverHandle must shut down cleanly");
    assert_eq!(snap.accounting.vault_writes_submitted, 0, "no pressure -> ZERO vault writes!");
    assert_eq!(snap.accounting.restores_completed, 0, "no pressure -> ZERO vault restores!");
    assert_eq!(snap.accounting.exclusive_vault_units, 0);
    assert_eq!(snap.pending_cleanup, 0);
    assert_eq!(snap.unreleased_vault_slots, 0);
    assert_eq!(stats.lock().unwrap()["kv_tier"]["mode"], "spark");
    Ok(())
}

/// 4. Real `#1519` 2-rank Spark `KvVaultTransport` end-to-end pressure eviction -> GPU frames
///    reclaimed & overwritten by Conversation B -> Returning Conversation A restores non-blocking
///    from Spark vault -> EVERY SINGLE BYTE of latent + index KV verified 100% byte-identical ->
///    exclusive vault copies deleted -> clean `ProgressDriverHandle` shutdown!
#[test]
fn kv_tier_spark_pressure_eviction_and_byte_identical_returning_restore_e2e() -> anyhow::Result<()>
{
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-spark-e2e"))?;
    let dir = exact_byte_tokenizer();

    // Tight GPU pool: 4 pages = 256 tokens!
    // Conv A = 128 tok (2 pages + 1 decode page = 3 pages while running, 2 pages retained Turn).
    // Conv B = 192 tok (3 pages + 1 decode page = 4 pages!) -> MUST evict Conv A to Spark vault
    // and clobber ALL 4 GPU physical pages!
    let pool_pages = 4;
    let (spark_vault, mock_mem) =
        build_mock_spark_vault(&library, &stream, pool_pages * PAGE_STRIDE, 8)?;
    let spark_cell = RefCell::new(Some(spark_vault));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);
    let verified_prefill_bytes = Arc::new(AtomicUsize::new(0));
    let verified_decode_bytes = Arc::new(AtomicUsize::new(0));

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 256,
        slots: 4,
        device_mem: TestDeviceMem::Mock(mock_mem),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let vault = spark_cell.borrow_mut().take().expect("single build");
            let wake = WakeSignal::new();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                wake.clone(),
                vec![Box::new(SchedulerWakeParticipant::new(
                    "spark-e2e-wake",
                    Arc::clone(&pending),
                    Arc::clone(&sched_wake),
                ))],
                HostWait::Block,
                Duration::from_millis(1),
                Duration::from_secs(2),
            )?;
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::Spark,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 1, // multi-step non-blocking restore!
                    max_evict_units_per_step: 1,   // multi-step bounded eviction!
                },
                Box::new(vault),
                None,
                Box::new(DualBankMapper::new(DEV_BASE, 0)),
                Some(driver),
                wake,
                sched_wake,
                pending,
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::clone(&verified_prefill_bytes),
        verified_decode_bytes: Arc::clone(&verified_decode_bytes),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::Spark);

    let prompt_a = make_prompt(1, 128);
    let prompt_b = make_prompt(9, 192);
    let prompt_a_turn2 = format!("{prompt_a}{}", make_prompt(3, 16));

    let telemetry_client = Arc::clone(&telemetry);
    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            // Step 1: Conv A (128 tok, max_tokens=2) writes 2 pages of deterministic KV bytes and
            // captures its 128-tok Prompt snapshot + 129-tok Turn snapshot on card.
            let (ra, eva) = native_request(&prompt_a, 2);
            tx.blocking_send(ra).unwrap();
            let oa = collect_request(eva);
            assert!(oa.finished && oa.error.is_none(), "Conv A failed: {:?}", oa.error);
            assert_eq!(oa.prompt_tokens, 128);
            assert_eq!(oa.prompt_cache_hit_tokens, 0);

            // Step 2: Conv B (192 tok, max_tokens=2) requires ALL 4 GPU pages -> forces pressure
            // eviction of Conv A's 2-unit snapshot into the 2-rank #1519 Spark vault and clobbers
            // every GPU page in `dev_mem` with Conv B's completely different byte patterns!
            let (rb, evb) = native_request(&prompt_b, 2);
            tx.blocking_send(rb).unwrap();
            let ob = collect_request(evb);
            assert!(ob.finished && ob.error.is_none(), "Conv B failed: {:?}", ob.error);
            assert_eq!(ob.prompt_tokens, 192);
            assert_eq!(ob.prompt_cache_hit_tokens, 0);

            let mid = telemetry_client.lock().unwrap().clone();
            assert!(
                mid.accounting.vault_writes_submitted >= 2,
                "expected >= 2 native units vaulted to Spark under pressure, got {:?}",
                mid.accounting
            );
            assert!(
                mid.vaulted_snapshots >= 1,
                "expected Conv A vaulted in Spark, got {:?}",
                mid
            );

            // Step 3: Returning Conv A Turn 2 (128 cached + 16 new = 144 tok) hits Spark vault,
            // restores BOTH units non-blocking into fresh GPU pages, deletes Spark vault copies
            // exclusively, and verifies EVERY SINGLE BYTE of restored latent + index KV inside
            // prefill_device + verify_device!
            let (ra2, eva2) = native_request(&prompt_a_turn2, 3);
            tx.blocking_send(ra2).unwrap();
            let oa2 = collect_request(eva2);
            assert!(oa2.finished && oa2.error.is_none(), "Conv A turn 2 failed: {:?}", oa2.error);
            assert_eq!(oa2.prompt_tokens, 144);
            assert_eq!(
                oa2.prompt_cache_hit_tokens, 128,
                "returning Conv A MUST restore exact 128-tok vaulted prefix from Spark"
            );
            assert_eq!(oa2.generated_text.len(), 3);
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    let final_stats = telemetry.lock().unwrap().clone();
    assert!(final_stats.shutdown_completed);
    assert_eq!(final_stats.accounting.restores_completed, 1);
    assert_eq!(
        final_stats.accounting.vault_copies_deleted_after_restore, 2,
        "both vaulted units MUST be deleted from Spark exclusively after restore"
    );
    assert_eq!(final_stats.pending_cleanup, 0);
    assert_eq!(final_stats.unreleased_vault_slots, 0);
    assert_eq!(final_stats.quarantined_frames, 0);
    // 128 restored tokens × (64 B latent + 16 B index) = 10,240 bytes verified on suffix prefill!
    assert!(
        verified_prefill_bytes.load(Ordering::SeqCst) >= 128 * (LATENT_ROW_BYTES + INDEX_ROW_BYTES),
        "byte-exact restored KV verification must have run during suffix prefill"
    );
    assert!(verified_decode_bytes.load(Ordering::SeqCst) > 0);
    Ok(())
}

/// 5. Spark-first eviction with Host DDR5 fallback (within `HOST_CACHE_BYTES`):
///    - Spark primary holds 1 unit -> Eviction 1 lands in Spark first.
///    - Eviction 2 sees Spark full -> automatically spills to `SharedHostDdr5Vault` (driven on
///      background `ProgressDriverHandle` thread!) instead of dropping Spark's cached snapshot.
///    - Both returning conversations restore 100% byte-identically from their respective tiers!
#[test]
fn kv_tier_spark_first_with_ddr5_fallback_within_host_cache_bytes_e2e() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-fb-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 3; // 192 tokens total
    // Primary Spark vault has capacity for EXACTLY 1 unit (64 tokens)!
    let (spark_vault, mock_mem) =
        build_mock_spark_vault(&library, &stream, pool_pages * PAGE_STRIDE, 1)?;
    // Fallback DDR5 vault shares the exact same `mock_mem` (region 0) with 4 slots!
    let ddr5_layouts = [
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let ddr5_shared =
        SyncedHostDdr5Vault::new(&ddr5_layouts, pool_pages * PAGE_STRIDE, mock_mem.clone())?;
    let ddr5_inspect = Arc::clone(&ddr5_shared.inner);

    let spark_cell = RefCell::new(Some(spark_vault));
    let ddr5_cell = RefCell::new(Some(ddr5_shared));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 192,
        slots: 4,
        device_mem: TestDeviceMem::Mock(mock_mem),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let spark = spark_cell.borrow_mut().take().expect("single spark");
            let ddr5 = ddr5_cell.borrow_mut().take().expect("single ddr5");
            let wake = WakeSignal::new();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let ddr5_part = ddr5.progress_participant("ddr5-fallback", Arc::clone(&sched_wake));
            let spark_part = SchedulerWakeParticipant::new(
                "spark-primary",
                Arc::clone(&pending),
                Arc::clone(&sched_wake),
            );
            let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                wake.clone(),
                vec![Box::new(spark_part), Box::new(ddr5_part)],
                HostWait::Block,
                Duration::from_millis(1),
                Duration::from_secs(2),
            )?;
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::Spark,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 2,
                    max_evict_units_per_step: 2,
                },
                Box::new(spark),
                Some(Box::new(ddr5)),
                Box::new(DualBankMapper::new(DEV_BASE, 0)),
                Some(driver),
                wake,
                sched_wake,
                pending,
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::Spark);

    let prompt_a = make_prompt(1, 64);
    let prompt_b = make_prompt(2, 64);
    let prompt_c = make_prompt(3, 128); // needs 3 pages -> evicts BOTH A (to Spark!) and B (to DDR5!)
    let prompt_a2 = format!("{prompt_a}{}", make_prompt(4, 16));
    let prompt_b2 = format!("{prompt_b}{}", make_prompt(5, 16));

    let ddr5_client = Arc::clone(&ddr5_inspect);
    let telemetry_client = Arc::clone(&telemetry);
    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            // Seed Conv A (1 unit) and Conv B (1 unit) on card (2/3 pages used).
            for p in [&prompt_a, &prompt_b] {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{:?}", o.error);
            }
            // Conv C (128 tok, needs 3 pages including output) forces eviction of BOTH A and B:
            // - A lands in Spark primary (fills Spark's 1 slot)
            // - B overflows to Host DDR5 fallback (0 Spark LRU drops wasted!)
            let (rc, evc) = native_request(&prompt_c, 1);
            tx.blocking_send(rc).unwrap();
            let oc = collect_request(evc);
            assert!(oc.finished && oc.error.is_none(), "{:?}", oc.error);

            let mid = telemetry_client.lock().unwrap().clone();
            assert_eq!(mid.accounting.vault_lru_drops, 0, "DDR5 fallback avoided Spark LRU drop");
            assert_eq!(
                ddr5_client.lock().unwrap().vault.total_writes_submitted,
                2,
                "DDR5 fallback must have accepted Conv B's 2 component legs (latent + index)"
            );
            assert_eq!(
                ddr5_client.lock().unwrap().vault.vault_free_slots(0).unwrap(),
                3,
                "1 of 4 DDR5 fallback slots occupied by Conv B"
            );

            // Restore Conv A (from Spark!) and Conv B (from DDR5 fallback!) — both byte-exact!
            for (p, label) in [(&prompt_a2, "Conv A (Spark)"), (&prompt_b2, "Conv B (DDR5)")] {
                let (req, ev) = native_request(p, 2);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{label} failed: {:?}", o.error);
                assert_eq!(o.prompt_cache_hit_tokens, 64, "{label} must hit 64 vaulted tokens");
            }
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    let fin = telemetry.lock().unwrap().clone();
    assert!(fin.shutdown_completed);
    assert_eq!(fin.accounting.restores_completed, 2);
    assert_eq!(fin.accounting.vault_copies_deleted_after_restore, 2);
    assert_eq!(
        ddr5_inspect.lock().unwrap().vault.vault_free_slots(0).unwrap(),
        4,
        "all DDR5 fallback slots released cleanly"
    );
    Ok(())
}

/// 6. Non-blocking restore during active decode + zero piecemeal deadlock when two 60%-pool
///    returning conversations arrive simultaneously (atomic `KvReserve::admit` + background
///    `ProgressDriverHandle` driving `SharedHostDdr5Vault` across delayed tickets!).
#[test]
fn kv_tier_nonblocking_restore_while_active_decode_steps_and_no_piecemeal_deadlock()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-nb-head"))?;
    let dir = exact_byte_tokenizer();

    // 5 card pages (320 tokens).
    // Two 60%-pool snapshots X (128 tok + 1 output page = 3 pages) and Y (128 tok + 1 = 3 pages)
    // CANNOT fit on card simultaneously (3 + 3 = 6 > 5), while X (3) + active C (2) = 5 CAN!
    let pool_pages = 5;
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    const HELD_FETCH_TICKET: BackingTicket = BackingTicket::Host(u64::MAX);

    struct FetchGate {
        /// Opened immediately once active decode C executes a decode step while
        /// `restoring_conversations > 0`.
        decode_stepped: AtomicBool,
        /// Set if the gate only opened via `safety_timeout` (e.g., under a blocking regression).
        timed_out: AtomicBool,
        /// Armed by the client thread ONLY after `rx2`, `rc`, and `ry2` are all enqueued so an OS
        /// preemption between `send` calls can never race away the overlap window, while a real
        /// production blocking regression trips `safety_timeout` and fails the assertion cleanly
        /// instead of hanging.
        all_submitted_at: Mutex<Option<std::time::Instant>>,
        safety_timeout: Duration,
        /// Multi-drive delay injected onto Conv X's first `submit_fetch` on vault 0 once released
        /// (never consumed by `prompt_filler`'s earlier `submit_seal`).
        fetch_delay_drives: u32,
    }

    impl FetchGate {
        fn is_open(&self) -> bool {
            if self.decode_stepped.load(Ordering::Acquire) {
                return true;
            }
            if self
                .all_submitted_at
                .lock()
                .unwrap()
                .is_some_and(|t| t.elapsed() >= self.safety_timeout)
            {
                self.timed_out.store(true, Ordering::Release);
                return true;
            }
            false
        }
    }

    struct GatedFetchHostVault {
        inner: HostDdr5Vault,
        gate: Arc<FetchGate>,
        armed: bool,
        held_fetch: Option<VaultFetchReq>,
        remapped_ticket: Option<BackingTicket>,
        failed_submit: Option<VaultStatus>,
    }

    impl GatedFetchHostVault {
        fn maybe_flush_held_fetch(&mut self) {
            if !self.gate.is_open() {
                return;
            }
            if let Some(req) = self.held_fetch.take() {
                self.inner.push_fault(HostVaultFault::DelayNextTicket {
                    vault_id: 0,
                    drives: self.gate.fetch_delay_drives,
                });
                match self.inner.submit_fetch(&req) {
                    Ok(real_ticket) => self.remapped_ticket = Some(real_ticket),
                    Err(err) => {
                        self.failed_submit = Some(VaultStatus::Failed {
                            quiescent: true,
                            reason: err.to_string(),
                        });
                    }
                }
            }
        }
    }

    impl BackingVault for GatedFetchHostVault {
        fn tier(&self) -> BackingTier {
            self.inner.tier()
        }
        fn health(&self) -> &TierHealth {
            self.inner.health()
        }
        fn vault_count(&self) -> usize {
            self.inner.vault_count()
        }
        fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
            self.inner.vault_layout(vault_id)
        }
        fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
            self.inner.vault_geometry(vault_id)
        }
        fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.inner.vault_capacity(vault_id)
        }
        fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.inner.vault_free_slots(vault_id)
        }
        fn destination_address_space(&self, device_id: u32) -> u64 {
            self.inner.destination_address_space(device_id)
        }
        fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
            self.inner.reserve_slot(vault_id)
        }
        fn release_slot(
            &mut self,
            vault_id: u32,
            slot: u32,
            generation: u64,
        ) -> Result<(), KvPagingError> {
            self.inner.release_slot(vault_id, slot, generation)
        }
        fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
            self.inner.submit_seal(req)
        }
        fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
            if req.vault_id == 0 && !self.armed {
                self.armed = true;
                if !self.gate.is_open() {
                    self.held_fetch = Some(req.clone());
                    return Ok(HELD_FETCH_TICKET);
                }
                self.inner.push_fault(HostVaultFault::DelayNextTicket {
                    vault_id: 0,
                    drives: self.gate.fetch_delay_drives,
                });
            }
            self.inner.submit_fetch(req)
        }
        fn drive(&mut self) -> Result<(), KvPagingError> {
            self.maybe_flush_held_fetch();
            self.inner.drive()
        }
        fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
            if ticket == HELD_FETCH_TICKET {
                self.maybe_flush_held_fetch();
                if self.held_fetch.is_some() {
                    return VaultStatus::Pending;
                }
                if let Some(status) = self.failed_submit.take() {
                    return status;
                }
                if let Some(real) = self.remapped_ticket {
                    let status = self.inner.poll_ticket(real);
                    if !matches!(status, VaultStatus::Pending) {
                        self.remapped_ticket = None;
                    }
                    return status;
                }
                return VaultStatus::Closed;
            }
            self.inner.poll_ticket(ticket)
        }
        fn has_pending_work(&self) -> bool {
            self.held_fetch.is_some() || self.inner.has_pending_work()
        }
        fn mark_down(&mut self, quiescent: bool, reason: String) {
            if self.held_fetch.take().is_some() {
                self.failed_submit = Some(VaultStatus::Failed {
                    quiescent,
                    reason: reason.clone(),
                });
            }
            self.inner.mark_down(quiescent, reason);
        }
    }

    #[derive(Clone)]
    struct SharedGatedFetchVault(Arc<Mutex<GatedFetchHostVault>>);

    impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for SharedGatedFetchVault {
        fn backing_tier(&self) -> BackingTier {
            BackingTier::HostDdr5
        }
        fn access_vault(
            &mut self,
            _cache: &mut PrefixCache<E, M>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut *guard);
            Ok(())
        }
    }

    struct GatedFetchParticipant {
        name: String,
        vault: Arc<Mutex<GatedFetchHostVault>>,
        scheduler_wakeup: Arc<tokio::sync::Notify>,
    }

    impl ProgressParticipant for GatedFetchParticipant {
        fn name(&self) -> &str {
            &self.name
        }
        fn drive(&mut self) -> Result<bool, KvPagingError> {
            let mut guard = self.vault.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.has_pending_work() {
                return Ok(false);
            }
            guard.drive()?;
            let still_pending = guard.has_pending_work();
            drop(guard);
            self.scheduler_wakeup.notify_one();
            Ok(!still_pending)
        }
        fn has_work_or_credits(&self) -> bool {
            let guard = self.vault.lock().unwrap_or_else(|e| e.into_inner());
            guard.has_pending_work()
        }
    }

    let fetch_gate = Arc::new(FetchGate {
        decode_stepped: AtomicBool::new(false),
        timed_out: AtomicBool::new(false),
        all_submitted_at: Mutex::new(None),
        safety_timeout: Duration::from_secs(2),
        fetch_delay_drives: 10,
    });
    let fetch_gate_for_decode = Arc::clone(&fetch_gate);
    let fetch_gate_for_client = Arc::clone(&fetch_gate);
    let fetch_gate_for_assert = Arc::clone(&fetch_gate);
    let wake = WakeSignal::new();
    let wake_for_builder = wake.clone();
    let wake_for_decode = wake;

    let ddr5_shared = SharedGatedFetchVault(Arc::new(Mutex::new(GatedFetchHostVault {
        inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?,
        gate: fetch_gate,
        armed: false,
        held_fetch: None,
        remapped_ticket: None,
        failed_submit: None,
    })));
    let ddr5_cell = RefCell::new(Some(ddr5_shared));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);
    let telemetry_for_decode = Arc::clone(&telemetry);
    let decode_steps = Arc::new(AtomicUsize::new(0));
    let steps_while_restoring = Arc::new(AtomicUsize::new(0));
    let steps_while_restoring_cb = Arc::clone(&steps_while_restoring);

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 320,
        slots: 4,
        device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let ddr5 = ddr5_cell.borrow_mut().take().expect("single ddr5");
            let wake = wake_for_builder.clone();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let part = GatedFetchParticipant {
                name: "ddr5-primary".to_string(),
                vault: Arc::clone(&ddr5.0),
                scheduler_wakeup: Arc::clone(&sched_wake),
            };
            let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                wake.clone(),
                vec![Box::new(part)],
                HostWait::Spin, // prove real OS Condvar progress even under HostWait::Spin!
                Duration::from_millis(2),
                Duration::from_secs(2),
            )?;
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 1,
                    max_evict_units_per_step: 2,
                },
                Box::new(ddr5),
                None,
                Box::new(DualBankMapper::new(DEV_BASE, 0)),
                Some(driver),
                wake,
                sched_wake,
                pending,
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
        decode_steps: Arc::clone(&decode_steps),
        on_decode_step: Some(Box::new(move |_| {
            if telemetry_for_decode.lock().unwrap().restoring_conversations > 0 {
                steps_while_restoring_cb.fetch_add(1, Ordering::SeqCst);
                if !fetch_gate_for_decode.decode_stepped.swap(true, Ordering::Release) {
                    wake_for_decode.notify();
                }
            }
        })),
    };

    let (tx, rx) = mpsc::channel(16);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);

    let prompt_x = make_prompt(11, 128);
    let prompt_y = make_prompt(22, 128);
    let prompt_filler = make_prompt(33, 256); // 4 pages + 1 = 5 pages -> vaults BOTH X and Y!
    let prompt_c = make_prompt(44, 64); // 1 page + 1 output page = 2 pages
    let prompt_x2 = format!("{prompt_x}{}", make_prompt(55, 8));
    let prompt_y2 = format!("{prompt_y}{}", make_prompt(66, 8));

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            // 1. Seed X (2 pages) and Y (2 pages), then run filler (5 pages) to vault BOTH X and Y.
            for p in [&prompt_x, &prompt_y, &prompt_filler] {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{:?}", o.error);
            }

            // 2. Launch returning X (3 pages) + active decode C (2 pages, 10 tokens) + returning Y
            //    (3 pages).
            // - Sending X first with `FetchGate` holding X's first fetch leg pending until C takes
            //   a decode step removes the OS-preemption race where C finishes all 9 steps before X
            //   arrives (and prevents `prompt_filler`'s eviction `submit_seal` from consuming X's
            //   `DelayNextTicket`).
            // - Once C steps while X is restoring, `FetchGate` releases X's fetch with a 10-drive
            //   delay so X still completes across multiple background `ProgressDriverHandle` rounds.
            // - C + X fit together (2 + 3 = 5 pages); C steps uninterrupted while X restores!
            // - Y (3 pages) MUST wait atomically (holding ZERO card frames!) until C/X finish,
            //   then admit and restore byte-identically with ZERO piecemeal deadlock!
            let (rx2, evx2) = native_request(&prompt_x2, 4);
            let (rc, evc) = native_request(&prompt_c, 10);
            let (ry2, evy2) = native_request(&prompt_y2, 4);
            tx.blocking_send(rx2).unwrap();
            tx.blocking_send(rc).unwrap();
            tx.blocking_send(ry2).unwrap();
            *fetch_gate_for_client.all_submitted_at.lock().unwrap() =
                Some(std::time::Instant::now());

            let oc = collect_request(evc);
            let ox2 = collect_request(evx2);
            let oy2 = collect_request(evy2);
            assert!(oc.finished && oc.error.is_none(), "active C failed: {:?}", oc.error);
            assert_eq!(oc.generated_text.len(), 10);
            assert!(ox2.finished && ox2.error.is_none(), "returning X failed: {:?}", ox2.error);
            assert_eq!(ox2.prompt_cache_hit_tokens, 128);
            assert_eq!(ox2.generated_text.len(), 4);
            assert!(oy2.finished && oy2.error.is_none(), "returning Y failed: {:?}", oy2.error);
            assert_eq!(oy2.prompt_cache_hit_tokens, 128);
            assert_eq!(oy2.generated_text.len(), 4);
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    let fin = telemetry.lock().unwrap().clone();
    assert!(fin.shutdown_completed);
    assert_eq!(fin.accounting.restores_completed, 2);
    assert_eq!(fin.accounting.vault_copies_deleted_after_restore, 4);
    assert_eq!(fin.pending_cleanup, 0);
    assert_eq!(fin.unreleased_vault_slots, 0);
    // C has max_tokens=10 (1 token from prefill + 9 decode steps); X2+Y2 overlap cleanly in batch!
    assert!(
        decode_steps.load(Ordering::SeqCst) >= 9,
        "expected >= 9 decode steps, got {}",
        decode_steps.load(Ordering::SeqCst)
    );
    assert!(
        !fetch_gate_for_assert.timed_out.load(Ordering::Acquire)
            && steps_while_restoring.load(Ordering::SeqCst) > 0,
        "active decode C MUST step non-blocking while returning Conv X is restoring"
    );
    Ok(())
}

/// 7. Comprehensive error-injection & hygiene suite on `KvTierRuntime` + real `scheduler::schedule`:
///    - `RecordVaultedSnapshotError` releases ALL rejected legs cleanly (zero leaked vault slots!)
///    - `UnreleasedVaultSlot` transient `release_slot` fault releases sibling leg, holds `Restoring`,
///      and recovers automatically on retry via `poll_and_step`
///    - Mid-restore client disconnect cancels cleanly via `cancel_restore_with_cache` with zero
///      leaked pages or state slots
///    - `SparkRdma` tier failure (`on_tier_failure`, `quiescent == false`) drops Spark snapshots,
///      quarantines unproven frames, fails Spark restores cleanly (zero panic / bare EOF), while
///      leaving `HostDdr5` fallback AND active on-card serving completely isolated!
///    - Non-quiescent `ProgressDriverHandle` shutdown timeout fails closed without panicking!
#[test]
fn kv_tier_error_injection_record_duplicate_unreleased_slot_cancel_and_tier_failure_isolation()
-> anyhow::Result<()> {
    // --- Subtest A: `RecordVaultedSnapshotError` slot release + `UnreleasedVaultSlot` recovery ---
    {
        struct ReleaseFaultServingVault {
            inner: HostDdr5Vault,
            fail_vault_id: u32,
            remaining_failures: u32,
        }
        impl BackingVault for ReleaseFaultServingVault {
            fn tier(&self) -> BackingTier {
                self.inner.tier()
            }
            fn health(&self) -> &TierHealth {
                self.inner.health()
            }
            fn vault_count(&self) -> usize {
                self.inner.vault_count()
            }
            fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
                self.inner.vault_layout(vault_id)
            }
            fn vault_geometry(
                &self,
                vault_id: u32,
            ) -> Result<VaultComponentGeometry, KvPagingError> {
                self.inner.vault_geometry(vault_id)
            }
            fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_capacity(vault_id)
            }
            fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_free_slots(vault_id)
            }
            fn destination_address_space(&self, device_id: u32) -> u64 {
                self.inner.destination_address_space(device_id)
            }
            fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
                self.inner.reserve_slot(vault_id)
            }
            fn release_slot(
                &mut self,
                vault_id: u32,
                slot: u32,
                generation: u64,
            ) -> Result<(), KvPagingError> {
                if vault_id == self.fail_vault_id && self.remaining_failures > 0 {
                    self.remaining_failures -= 1;
                    return Err(KvPagingError::Rejected(format!(
                        "transient release_slot error on vault {vault_id} slot {slot}"
                    )));
                }
                self.inner.release_slot(vault_id, slot, generation)
            }
            fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
                self.inner.submit_seal(req)
            }
            fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
                self.inner.submit_fetch(req)
            }
            fn drive(&mut self) -> Result<(), KvPagingError> {
                self.inner.drive()
            }
            fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
                self.inner.poll_ticket(ticket)
            }
            fn has_pending_work(&self) -> bool {
                self.inner.has_pending_work()
            }
            fn mark_down(&mut self, quiescent: bool, reason: String) {
                self.inner.mark_down(quiescent, reason);
            }
        }
        #[derive(Clone)]
        struct SharedFaultVault(Arc<Mutex<ReleaseFaultServingVault>>);
        impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for SharedFaultVault {
            fn backing_tier(&self) -> BackingTier {
                BackingTier::HostDdr5
            }
            fn access_vault(
                &mut self,
                _cache: &mut PrefixCache<E, M>,
                f: &mut dyn FnMut(&mut dyn BackingVault),
            ) -> Result<(), KvPagingError> {
                let mut g = self.0.lock().unwrap();
                f(&mut *g);
                Ok(())
            }
        }

        let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
        {
            let mut m = dev_mem.lock().unwrap();
            m[0..LATENT_PAGE_BYTES].fill(0x55);
            m[LATENT_PAGE_BYTES..LATENT_PAGE_BYTES + INDEX_PAGE_BYTES].fill(0xAA);
        }
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let shared_fault = SharedFaultVault(Arc::new(Mutex::new(ReleaseFaultServingVault {
            inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?,
            fail_vault_id: 0,
            remaining_failures: 0,
        })));
        let fault_ctrl = Arc::clone(&shared_fault.0);

        let family = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 8,
                mark_slots: 0,
                keep_logits: false,
                min_tokens: 64,
            },
            None,
        )?;
        let wake = WakeSignal::new();
        let sched_wake = Arc::new(tokio::sync::Notify::new());
        let pending = Arc::new(AtomicBool::new(false));
        let mut runtime = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 4,
            },
            Box::new(shared_fault),
            None,
            Box::new(DualBankMapper {
                omit_next_fetch: true,
                ..DualBankMapper::new(DEV_BASE, 0)
            }),
            None,
            wake,
            sched_wake,
            pending,
        )?;

        // Seal 2 valid 2-leg slots in the vault directly.
        let seal_pair = |tx_id: u64| -> anyhow::Result<Vec<VaultSlotBinding>> {
            let mut g = fault_ctrl.lock().unwrap();
            let mut fences = FrameFenceTracker::new();
            let specs = [
                tx::StoreLegSpec { vault_id: 0, owner_rank: 0, format_tag: 1, subpage_rows: 64 },
                tx::StoreLegSpec { vault_id: 1, owner_rank: 0, format_tag: 2, subpage_rows: 64 },
            ];
            let mut stx = MigrationTx::reserve_store(
                tx_id,
                64,
                64,
                vec![(0, 1)],
                &specs,
                Vec::new(),
                &mut *g,
                &mut fences,
            )?;
            stx.submit_store(
                &[
                    VaultStoreReq {
                        vault_id: 0,
                        slot: stx.legs[0].slot,
                        generation: stx.legs[0].generation,
                        bank_ranges: vec![DeviceRange { addr: 0, bytes: LATENT_PAGE_BYTES }],
                        producer_ready_token: 0,
                        device_id: 0,
                    },
                    VaultStoreReq {
                        vault_id: 1,
                        slot: stx.legs[1].slot,
                        generation: stx.legs[1].generation,
                        bank_ranges: vec![DeviceRange {
                            addr: LATENT_PAGE_BYTES as u64,
                            bytes: INDEX_PAGE_BYTES,
                        }],
                        producer_ready_token: 0,
                        device_id: 0,
                    },
                ],
                &mut *g,
            )?;
            stx.poll(&mut *g, &mut fences)?;
            assert!(stx.is_committed());
            Ok(stx
                .legs
                .iter()
                .map(|l| VaultSlotBinding {
                    vault_id: l.vault_id,
                    owner_rank: l.owner_rank,
                    format_tag: l.format_tag,
                    slot: l.slot,
                    generation: l.generation,
                    subpage_rows: l.subpage_rows,
                })
                .collect())
        };

        let legs_orig = seal_pair(100)?;
        let legs_dup = seal_pair(101)?;
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(0)?, 2);
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(1)?, 2);

        let meta = VaultedSnapshotMeta {
            kind: SnapshotKind::Turn,
            original_tokens_len: 64,
            vaulted_tokens_len: None,
            after: After::from_logits(&[3.5f32, -1.25f32], true),
            media: Vec::new(),
            identity: family.record_format(),
            session: Some("sess-i10".into()),
            family_meta: (),
            approximate_from: None,
            requires_positional_mark: false,
        };
        let id = runtime.register_vaulted_snapshot(
            &mut cache,
            VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: 42,
                kind: SnapshotKind::Turn,
                last_use: 1,
                tokens: vec![7; 64],
                tier: BackingTier::HostDdr5,
                units: vec![VaultedUnit {
                    logical_unit_idx: 0,
                    native_unit_rows: 64,
                    tier: BackingTier::HostDdr5,
                    legs: legs_orig,
                }],
                pinned_by_restore: false,
            },
            meta.clone(),
        )?;
        assert_eq!(id, 42);

        // Duplicate `snapshot_id == 42`: `RecordVaultedSnapshotError` MUST fail closed AND
        // automatically release BOTH rejected legs back to vaults 0 and 1 (zero leaked slots!).
        let dup_err = runtime
            .register_vaulted_snapshot(
                &mut cache,
                VaultedSnapshot {
                    shared_prefix: None,
                    snapshot_id: 42,
                    kind: SnapshotKind::Turn,
                    last_use: 2,
                    tokens: vec![8; 64],
                    tier: BackingTier::HostDdr5,
                    units: vec![VaultedUnit {
                        logical_unit_idx: 0,
                        native_unit_rows: 64,
                        tier: BackingTier::HostDdr5,
                        legs: legs_dup,
                    }],
                    pinned_by_restore: false,
                },
                meta,
            )
            .expect_err("duplicate snapshot_id must be rejected");
        assert!(matches!(dup_err, KvPagingError::Rejected(_)));
        assert_eq!(
            fault_ctrl.lock().unwrap().vault_free_slots(0)?,
            3,
            "rejected duplicate leg 0 reclaimed cleanly"
        );
        assert_eq!(
            fault_ctrl.lock().unwrap().vault_free_slots(1)?,
            3,
            "rejected duplicate leg 1 reclaimed cleanly"
        );

        // Arm 1 transient release_slot fault on leg 0 (vault 0), then restore snapshot 42!
        fault_ctrl.lock().unwrap().remaining_failures = 1;
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
        let lease = reserve.lease(64, 64, 1, 256).unwrap();
        // Fail fetch preflight before any DMA. The snapshot stays vaulted for retry,
        // and the scheduler releases the quiescent destination before its next tick.
        let BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } =
            runtime.begin_vaulted_restore(
                &mut cache, &family, &mut reserve, &[], &lease, None, false, 42,
                |pages| ServingPlacement { len: 0, slot: 0, pages, verified_tokens: Vec::new() },
            )?
        else {
            panic!("expected admission before fetch preflight");
        };
        let failed = runtime.poll_and_step(&mut cache, &family)?;
        assert!(matches!(failed.completions.as_slice(), [
            RestoreCompletion::Failed { conversation_id: id, quiescent: true, reason, .. }
        ] if *id == conversation_id && reason.contains("submit_restore req count")));
        assert!(!runtime.coordinator().vaulted_snapshots()[&42].pinned_by_restore);
        cache.release(&family, &card_pages)?;
        runtime.sync_restore_cleanup(&mut cache);
        let released = runtime.coordinator().accounting();
        assert_eq!((released.hot_card_units, released.exclusive_vault_units), (0, 1));
        assert_eq!(released.total_unique_tokens, PAGE_ROWS as u64);

        let admitted = runtime.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            42,
            |pages| ServingPlacement {
                len: 0,
                slot: 0,
                pages,
                verified_tokens: Vec::new(),
            },
        )?;
        let (conv_id, card_pages) = match admitted {
            BeginRestoreOutcome::Admitted {
                conversation_id,
                card_pages,
                ..
            } => (conversation_id, card_pages),
            BeginRestoreOutcome::Waiting | BeginRestoreOutcome::SnapshotUnavailable => {
                panic!("expected admitted")
            }
        };

        // Pass 1: data fetched cleanly, leg 1 released, leg 0 retained in `unreleased_vault_slots`
        // -> conversation stays `Restoring` (NOT falsely Ready!).
        let r1 = runtime.poll_and_step(&mut cache, &family)?;
        assert!(r1.completions.is_empty(), "must not report Ready while leg 0 is unreleased");
        assert_eq!(runtime.coordinator().unreleased_vault_slot_count(), 1);
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(1)?, 4, "sibling leg 1 released!");
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(0)?, 3, "leg 0 retained for retry");

        // Pass 2: transient fault cleared -> automatic retry releases leg 0 and emits Ready
        // WITH metadata (`After` logits + session) preserved across the retry (Review #5381 I10)!
        let r2 = runtime.poll_and_step(&mut cache, &family)?;
        assert_eq!(r2.completions.len(), 1);
        match &r2.completions[0] {
            RestoreCompletion::Ready {
                conversation_id,
                resume,
                meta,
                ..
            } => {
                assert_eq!(*conversation_id, conv_id);
                assert_eq!(*resume, 64);
                let meta = meta
                    .as_ref()
                    .expect("Review #5381 I10: metadata must NOT be pruned during release_slot retry");
                assert_eq!(meta.session.as_deref(), Some("sess-i10"));
                assert_eq!(meta.after.logits.as_deref(), Some(&[3.5f32, -1.25f32][..]));
            }
            RestoreCompletion::Failed { reason, .. } => panic!("unexpected failure: {reason}"),
        }
        assert_eq!(runtime.coordinator().unreleased_vault_slot_count(), 0);
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(0)?, 4);
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(1)?, 4);
        let restored_page = card_pages[0];
        {
            let m = dev_mem.lock().unwrap();
            assert!(
                m[latent_page_offset(restored_page)
                    ..latent_page_offset(restored_page) + LATENT_PAGE_BYTES]
                    .iter()
                    .all(|&b| b == 0x55)
            );
            assert!(
                m[index_page_offset(restored_page)
                    ..index_page_offset(restored_page) + INDEX_PAGE_BYTES]
                    .iter()
                    .all(|&b| b == 0xAA)
            );
        }
        cache.release(&family, &card_pages)?;
        let shut = runtime.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(shut.unreleased_vault_slots_remaining, 0);
    }

    // --- Subtest B: Client disconnect cancel + Tier failure isolation + Non-quiescent driver shutdown ---
    {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = DeviceStream::new(device)?;
        let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-err-head"))?;
        let dir = exact_byte_tokenizer();

        let pool_pages = 5;
        // Primary = Spark-labeled delayed vault (8 slots: holds Conv A + Conv B without LRU drop);
        // Fallback = healthy HostDdr5 vault (4 slots)!
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let spark_layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let ddr5_layouts = [
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let spark_sim = SharedHostDdr5Vault::new(HostDdr5Vault::with_tier(
            BackingTier::SparkRdma,
            &spark_layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ddr5_fb = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &ddr5_layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let spark_ctrl = spark_sim.shared();
        let ddr5_inspect = ddr5_fb.shared();
        let spark_cell = RefCell::new(Some(spark_sim));
        let ddr5_cell = RefCell::new(Some(ddr5_fb));
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_for_builder = Arc::clone(&telemetry);

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 320,
            slots: 4,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let spark = spark_cell.borrow_mut().take().expect("spark");
                let ddr5 = ddr5_cell.borrow_mut().take().expect("ddr5");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let sp_part = spark.progress_participant("spark-sim", Arc::clone(&sched_wake));
                let fb_part = ddr5.progress_participant("ddr5-fb", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(sp_part), Box::new(fb_part)],
                    HostWait::Block,
                    Duration::from_millis(1),
                    Duration::from_secs(2),
                )?;
                let runtime = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::Spark,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 1,
                        max_evict_units_per_step: 4,
                    },
                    Box::new(spark),
                    Some(Box::new(ddr5)),
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    sched_wake,
                    pending,
                )?
                .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
                Ok(Some(runtime))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(16);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::Spark);

        let prompt_a = make_prompt(7, 128);
        let prompt_b = make_prompt(8, 256); // 4+1=5 pages -> vaults A (2 units) to Spark!
        let prompt_c = make_prompt(9, 64);  // 1+1=2 pages -> vaults B (4 units) to Spark, leaving 4 FREE card pages!
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(10, 8)); // 136 tok -> needs 3 <= 4 free pages (0 evictions, straight to Spark fetch!)
        let prompt_healthy = make_prompt(11, 64); // 64 tok -> needs 2 pages (evicts C to healthy DDR5 fallback!)

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Seed A -> evict A to Spark via B -> evict B to Spark via C (leaving 4 free card pages).
                for p in [&prompt_a, &prompt_b, &prompt_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none(), "{:?}", o.error);
                }

                // Inject an unproven (`quiescent = false`) transport failure on Spark fetch!
                {
                    let mut v = spark_ctrl.lock().unwrap();
                    v.push_fault(HostVaultFault::FailNextTicket {
                        vault_id: 0,
                        after_drives: 1,
                        quiescent: false,
                        reason: "injected Spark rank loss".into(),
                    });
                }

                // Returning Conv A2 hits Spark fetch directly -> encounters unproven transport
                // failure -> MUST receive clean `NativeFailure::Worker` (never panic or bare EOF!),
                // quarantine unproven frames, AND leave DDR5 fallback + card serving isolated!
                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                let oa2 = collect_request(eva2);
                assert!(
                    matches!(oa2.error, Some(NativeFailure::Worker(_))),
                    "Spark tier failure must return clean NativeFailure::Worker, got finished={} err={:?}",
                    oa2.finished,
                    oa2.error
                );

                // Healthy new request on card MUST still succeed cleanly (spilling C to DDR5 fallback)!
                let (rh, evh) = native_request(&prompt_healthy, 2);
                tx.blocking_send(rh).unwrap();
                let oh = collect_request(evh);
                assert!(oh.finished && oh.error.is_none(), "healthy request must survive Spark failure: {:?}", oh.error);
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.shutdown_completed);
        assert!(!fin.primary_active, "failed Spark tier must be marked Down");
        assert!(fin.fallback_active, "Host DDR5 fallback tier must stay Active & isolated!");
        assert!(fin.quarantined_frames >= 3, "unproven DMA failure must quarantine A2's 3 restore frames!");
        assert!(
            ddr5_inspect.lock().unwrap().total_writes_submitted >= 2,
            "Host DDR5 fallback must continue serving pressure evictions after Spark goes Down"
        );
    }

    // --- Subtest C: Non-quiescent `ProgressDriverHandle` shutdown timeout fails closed without panic ---
    {
        struct StuckParticipant;
        impl ProgressParticipant for StuckParticipant {
            fn name(&self) -> &str {
                "stuck-participant"
            }
            fn drive(&mut self) -> Result<bool, KvPagingError> {
                Ok(false)
            }
            fn has_work_or_credits(&self) -> bool {
                true
            }
        }
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(2, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(2, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
        let family = SimulatedKvFamily::new(4, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 4,
                mark_slots: 0,
                keep_logits: false,
                min_tokens: 64,
            },
            None,
        )?;
        let wake = WakeSignal::new();
        let sched_wake = Arc::new(tokio::sync::Notify::new());
        let pending = Arc::new(AtomicBool::new(false));
        let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
            wake.clone(),
            vec![Box::new(StuckParticipant)],
            HostWait::Block,
            Duration::from_millis(2),
            Duration::from_millis(25),
        )?;
        let mut runtime = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 2,
                max_evict_units_per_step: 2,
            },
            Box::new(vault),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            Some(driver),
            wake,
            sched_wake,
            pending,
        )?;
        let report = runtime.shutdown(&mut cache, &family, Vec::new())?;
        assert!(report.driver_timed_out_non_quiescent);
        assert!(
            !runtime
                .coordinator()
                .tier_health(BackingTier::HostDdr5)
                .is_active(),
            "non-quiescent driver shutdown timeout must mark tier Down fail-closed"
        );
    }

    // --- Subtest D: Live mid-restore client disconnect cancellation through `scheduler::schedule` ---
    {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = DeviceStream::new(device)?;
        let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-cancel-head"))?;
        let dir = exact_byte_tokenizer();

        let pool_pages = 5;
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let ddr5 = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ddr5_ctrl = ddr5.shared();
        let ddr5_cell = RefCell::new(Some(ddr5));
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_for_builder = Arc::clone(&telemetry);

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 320,
            slots: 1, // EXACTLY 1 state slot: proves cancelled restore releases its slot cleanly!
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let vault = ddr5_cell.borrow_mut().take().expect("single ddr5");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let part = vault.progress_participant("ddr5-cancel", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(part)],
                    HostWait::Block,
                    Duration::from_millis(5),
                    Duration::from_secs(2),
                )?;
                let runtime = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 1,
                        max_evict_units_per_step: 4,
                    },
                    Box::new(vault),
                    None,
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    sched_wake,
                    pending,
                )?
                .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
                Ok(Some(runtime))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prompt_a = make_prompt(41, 128);
        let prompt_b = make_prompt(42, 256); // 4+1=5 pages -> vaults A (2 units) to DDR5!
        let prompt_c = make_prompt(45, 64);  // 1+1=2 pages -> vaults B (4 units) to DDR5, leaving 4 FREE card pages!
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(43, 8)); // needs 3 <= 4 free pages -> straight to DDR5 fetch!
        let prompt_full = make_prompt(44, 256); // requires ALL 5 GPU pages + the SOLE state slot!

        let telemetry_client = Arc::clone(&telemetry);
        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Seed A -> evict A to DDR5 via B -> evict B to DDR5 via C (leaving 4 free card pages).
                for p in [&prompt_a, &prompt_b, &prompt_c] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none(), "{:?}", o.error);
                }

                // Delay returning restore A2 across 40 paced drives (~200 ms) so client disconnects
                // strictly mid-restore and exercises PendingCleanup -> released_state_slots drain!
                {
                    let mut v = ddr5_ctrl.lock().unwrap();
                    v.push_fault(HostVaultFault::DelayNextTicket {
                        vault_id: 0,
                        drives: 40,
                    });
                }

                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                // Wait until `begin_vaulted_restore` has admitted A2 into `in_flight_restores`,
                // then immediately drop `eva2` (client disconnect mid-restore!).
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while std::time::Instant::now() < deadline {
                    if telemetry_client.lock().unwrap().restoring_conversations > 0 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert!(
                    telemetry_client.lock().unwrap().restoring_conversations > 0,
                    "returning Conv A2 must have entered restoring state before disconnect"
                );
                drop(eva2);

                // Follow-up full-pool request (`256 tok` = all 5 GPU pages + the SOLE state slot!)
                // succeeds iff cancelled A2 drained cleanly with ZERO leaked pages or slots and
                // pending_slot_releases held back admission cleanly instead of failing!
                let (rf, evf) = native_request(&prompt_full, 2);
                tx.blocking_send(rf).unwrap();
                let of = collect_request(evf);
                assert!(
                    of.finished && of.error.is_none(),
                    "full-pool request after mid-restore client disconnect failed: {:?}",
                    of.error
                );
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                1,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        assert!(fin.shutdown_completed);
        assert_eq!(fin.accounting.restores_completed, 0, "cancelled restore must never complete");
        assert_eq!(fin.pending_cleanup, 0);
        assert_eq!(fin.unreleased_vault_slots, 0);
        assert_eq!(fin.quarantined_frames, 0);
    }

    Ok(())
}

// =================================================================================================
// Review #5381 R1 Regression Tests (B1, B2, I1, I3, I4, I5, I6, I8, I9, I11, I12, I13, I14, I15,
// I16, I17)
// =================================================================================================

/// Review #5381 B1 + I17: An eviction-side tier failure (`on_tier_failure`) that marks an in-flight
/// restore `Failed` MUST be swept and reported by `poll_and_step` (never hanging the request!), and
/// a client disconnect before `poll_and_step` runs MUST also reap cleanly via `cancel_restore`.
#[test]
fn kv_tier_eviction_tier_failure_reports_inflight_restore_completion_and_no_hang()
-> anyhow::Result<()> {
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let spark_sim = SharedHostDdr5Vault::new(HostDdr5Vault::with_tier(
        BackingTier::SparkRdma,
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?);
    let spark_ctrl = spark_sim.shared();
    let family = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
    let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            mark_slots: 0,
            keep_logits: false,
            min_tokens: 64,
        },
        None,
    )?;
    let mut runtime = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::Spark,
            native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: 1,
            max_evict_units_per_step: 1,
        },
        Box::new(spark_sim),
        None,
        Box::new(DualBankMapper::new(0, 0)),
        None,
        WakeSignal::new(),
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )?;

    // Capture snapshots S1, S2, S3 on card, then vault S1 and S2 cleanly onto Spark.
    let capture_snap = |cache: &mut PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()>,
                            tag: u32|
     -> anyhow::Result<()> {
        let tokens = vec![tag; 64];
        let adm = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64,
            slot: 0,
            pages,
            verified_tokens: tokens.clone(),
        })?;
        cache.capture_media(&family, SnapshotKind::Turn, &tokens, &[], &adm.placement, After::default())?;
        cache.release(&family, &adm.placement.pages)?;
        cache.tick();
        Ok(())
    };
    capture_snap(&mut cache, 10)?;
    capture_snap(&mut cache, 20)?;
    capture_snap(&mut cache, 30)?;
    assert_eq!(cache.pool().free(), 5);
    assert_eq!(runtime.ensure_free_pages(&mut cache, &family, 7, None)?, EvictStepResult::Sufficient);
    assert_eq!(runtime.coordinator().vaulted_snapshots().len(), 2);

    // Start two in-flight restores R1 & R2 with delayed fetch tickets.
    let snap_ids: Vec<u64> = runtime.coordinator().vaulted_snapshots().keys().copied().collect();
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
    let lease = reserve.lease(64, 64, 1, 256).unwrap();

    spark_ctrl.lock().unwrap().push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 10,
    });
    let (conv1, _p1) = match runtime.begin_vaulted_restore(
        &mut cache,
        &family,
        &mut reserve,
        &[],
        &lease,
        None,
        false,
        snap_ids[0],
        |pages| ServingPlacement { len: 0, slot: 1, pages, verified_tokens: Vec::new() },
    )? {
        BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
        _ => panic!("expected R1 admitted"),
    };
    spark_ctrl.lock().unwrap().push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 10,
    });
    let (conv2, p2) = match runtime.begin_vaulted_restore(
        &mut cache,
        &family,
        &mut reserve,
        &[],
        &lease,
        None,
        false,
        snap_ids[1],
        |pages| ServingPlacement { len: 0, slot: 2, pages, verified_tokens: Vec::new() },
    )? {
        BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
        _ => panic!("expected R2 admitted"),
    };

    // Advance one tick so R1 consumes `DelayNextTicket(10)` and both R1/R2 are actively in flight,
    // then trigger an eviction-side non-quiescent store failure on S3!
    let pre = runtime.poll_and_step(&mut cache, &family)?;
    assert!(pre.completions.is_empty(), "R1/R2 must stay in flight before store failure");
    spark_ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
        vault_id: 0,
        after_drives: 1,
        quiescent: false,
        reason: "eviction-side Spark link drop".into(),
    });
    let ev = runtime.ensure_free_pages(&mut cache, &family, 8, None)?;
    assert!(matches!(ev, EvictStepResult::RolledBack { .. }));
    assert!(!runtime.coordinator().tier_health(BackingTier::SparkRdma).is_active());

    // Client 2 disconnects BEFORE `poll_and_step` runs: `cancel_restore` MUST reap cleanly
    // (recording quarantined slot 2) instead of failing with "not actively restoring"!
    let c2 = runtime.cancel_restore(conv2, 2, p2, &mut cache, &family)?;
    assert!(matches!(c2, CancelOutcome::Quarantined { .. }));
    assert_eq!(runtime.quarantined_state_slot_count(), 1);

    // `poll_and_step` MUST sweep & report `RestoreCompletion::Failed` for R1 (NEVER hanging R1!).
    let rep = runtime.poll_and_step(&mut cache, &family)?;
    assert_eq!(rep.completions.len(), 1, "B1: R1 failed by eviction-side tier failure MUST be reported");
    assert!(matches!(
        rep.completions[0],
        RestoreCompletion::Failed { conversation_id, quiescent: false, .. } if conversation_id == conv1
    ));
    assert!(runtime.coordinator().restoring_conversations().is_empty());
    Ok(())
}

/// Review #5381 B2: Non-quiescent store (eviction) failure MUST unlink the source snapshot from
/// `PrefixCache` (keeping quarantined pages permanently allocated) so a subsequent request with
/// the EXACT same prefix cold-prefills and decodes cleanly without taking down the scheduler!
#[test]
fn kv_tier_non_quiescent_store_quarantines_source_snapshot_and_next_hit_decodes_cleanly()
-> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-b2-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 6; // 6 pages: Conv A (2p quarantined on store fault) leaves 4 healthy pages!
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let spark_sim = SharedHostDdr5Vault::new(HostDdr5Vault::with_tier(
        BackingTier::SparkRdma,
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?);
    let spark_ctrl = spark_sim.shared();
    let spark_cell = RefCell::new(Some(spark_sim));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 384,
        slots: 4,
        device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let spark = spark_cell.borrow_mut().take().expect("spark");
            let wake = WakeSignal::new();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let part = spark.progress_participant("spark-b2", Arc::clone(&sched_wake));
            let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                wake.clone(),
                vec![Box::new(part)],
                HostWait::Block,
                Duration::from_millis(1),
                Duration::from_secs(2),
            )?;
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::Spark,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 2,
                    max_evict_units_per_step: 2,
                },
                Box::new(spark),
                None,
                Box::new(DualBankMapper::new(0, 0)),
                Some(driver),
                wake,
                sched_wake,
                pending,
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::Spark);

    let prompt_a = make_prompt(61, 128); // 2 pages retained on card
    let prompt_b = make_prompt(62, 256); // needs 5 pages (> 4 free) -> triggers eviction of A!
    let prompt_a_again = format!("{prompt_a}{}", make_prompt(63, 8)); // same prefix as quarantined A!

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            // 1. Seed Conv A on card (2 pages).
            let (ra, eva) = native_request(&prompt_a, 1);
            tx.blocking_send(ra).unwrap();
            let oa = collect_request(eva);
            assert!(oa.finished && oa.error.is_none(), "{:?}", oa.error);

            // 2. Arm non-quiescent store failure on Spark, then send Conv B (needs 5 pages) ->
            //    eviction of Conv A hits unproven store DMA failure, quarantining A's 2 frames
            //    and unlinking A from PrefixCache! (B fits cleanly or waits; let's size B = 192 tok
            //    Wait: B = 256 tok needs 5 pages, leaving only 4 healthy pages after A's 2 pages
            //    are quarantined, so use B = 192 tok -> needs 4 pages = 6 - 2 quarantined -> fits!)
            {
                let mut v = spark_ctrl.lock().unwrap();
                v.push_fault(HostVaultFault::FailNextTicket {
                    vault_id: 0,
                    after_drives: 1,
                    quiescent: false,
                    reason: "unproven store DMA failure on A".into(),
                });
            }
            let (rb, evb) = native_request(&prompt_b, 1);
            tx.blocking_send(rb).unwrap();
            let _ob = collect_request(evb);

            // 3. Re-send the EXACT same prefix as A (`prompt_a_again`, 136 tok -> needs 3 <= 4
            //    healthy pages) with 4 decode tokens -> MUST NOT hit quarantined pages and MUST
            //    complete prefill + decode rounds cleanly without crashing the scheduler!
            let (ra2, eva2) = native_request(&prompt_a_again, 4);
            tx.blocking_send(ra2).unwrap();
            let oa2 = collect_request(eva2);
            assert!(
                oa2.finished && oa2.error.is_none(),
                "B2: request matching quarantined snapshot prefix must decode cleanly, got {:?}",
                oa2.error
            );
            assert_eq!(
                oa2.prompt_cache_hit_tokens, 0,
                "B2: quarantined source snapshot must have been unlinked from PrefixCache"
            );
            assert_eq!(oa2.generated_text.len(), 4);
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });

    let fin = telemetry.lock().unwrap().clone();
    assert!(!fin.primary_active);
    assert!(fin.quarantined_frames >= 1);
    Ok(())
}

/// Review #5381 I11 + I13:
/// - Part 1: Full 1-slot vault holding returning target snapshot A pins A BEFORE `ensure_free_halves`
///   so `drop_lru_vault_snapshot` NEVER drops A while evicting B; A restores byte-identically!
/// - Part 2: When a tier failure during `ensure_free_halves` drops target snapshot A,
///   `begin_vaulted_restore` returns `SnapshotUnavailable` and `scheduler::schedule` falls through
///   cleanly to cold prefill instead of failing the request with `NativeFailure::Worker`!
#[test]
fn kv_tier_full_vault_restore_pins_target_and_falls_back_cold_on_tier_drop() -> anyhow::Result<()> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-i11-head"))?;
    let dir = exact_byte_tokenizer();

    // Part 1: 1-slot vault + 3-page card: Conv A (64 tok = 1p) vaulted into the SOLE vault slot by
    // Conv B (128 tok = 2p + 1 output = 3p). Returning Conv A2 (64+8=72 tok -> needs 2p, only 1p
    // free on card!) must evict B (which hits full 1-slot vault -> A is PINNED so B drops cleanly
    // instead of evicting A!) and restore A's 64 tokens byte-identically!
    {
        let pool_pages = 3;
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(1, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(1, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let ddr5 = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ddr5_cell = RefCell::new(Some(ddr5));
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_for_builder = Arc::clone(&telemetry);

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 192,
            slots: 4,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let v = ddr5_cell.borrow_mut().take().expect("ddr5");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let part = v.progress_participant("ddr5-1slot", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(part)],
                    HostWait::Block,
                    Duration::from_millis(1),
                    Duration::from_secs(2),
                )?;
                Ok(Some(
                    KvTierRuntime::new(
                        KvTierConfig {
                            mode: KvTierMode::HostDdr5,
                            native_unit_rows: PAGE_ROWS as u16,
                            max_restore_units_per_step: 2,
                            max_evict_units_per_step: 2,
                        },
                        Box::new(v),
                        None,
                        Box::new(DualBankMapper::new(0, 0)),
                        Some(driver),
                        wake,
                        sched_wake,
                        pending,
                    )?
                    .with_telemetry_observer(Arc::clone(&telemetry_for_builder)),
                ))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prompt_a = make_prompt(71, 64);
        let prompt_b = make_prompt(72, 128);
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(73, 8));

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                for p in [&prompt_a, &prompt_b] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none(), "{:?}", o.error);
                }
                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                let oa2 = collect_request(eva2);
                assert!(oa2.finished && oa2.error.is_none(), "I11: {:?}", oa2.error);
                assert_eq!(
                    oa2.prompt_cache_hit_tokens, 64,
                    "I11: target snapshot A must stay pinned during eviction and restore 64 tokens"
                );
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });
        let fin = telemetry.lock().unwrap().clone();
        assert_eq!(fin.accounting.restores_completed, 1);
        assert_eq!(fin.accounting.vault_lru_drops, 0);
    }

    // Part 2a (I13): Quiescent eviction rollback during `begin_vaulted_restore` cannot free card
    // halves for vaulted restore -> must fall back cleanly to normal cold admission instead of
    // spuriously returning `PromptTooLong` or `NativeFailure::Worker`!
    {
        let pool_pages = 4;
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let spark_sim = SharedHostDdr5Vault::new(HostDdr5Vault::with_tier(
            BackingTier::SparkRdma,
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let spark_ctrl = spark_sim.shared();
        let spark_cell = RefCell::new(Some(spark_sim));

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 256,
            slots: 4,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let v = spark_cell.borrow_mut().take().expect("spark");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let part = v.progress_participant("spark-i13a", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(part)],
                    HostWait::Block,
                    Duration::from_millis(1),
                    Duration::from_secs(2),
                )?;
                Ok(Some(KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::Spark,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 2,
                        max_evict_units_per_step: 2,
                    },
                    Box::new(v),
                    None,
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    sched_wake,
                    pending,
                )?))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::Spark);
        let prompt_a = make_prompt(74, 128);
        let prompt_b = make_prompt(75, 192);
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(76, 8));

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                for p in [&prompt_a, &prompt_b] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Quiescent store fault rolls back B's eviction during `begin_vaulted_restore` ->
                // returns `SnapshotUnavailable` instead of spurious `PromptTooLong` -> scheduler
                // falls through to normal admission where B evicts cleanly on retry and A restores!
                spark_ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
                    vault_id: 0,
                    after_drives: 1,
                    quiescent: true,
                    reason: "quiescent Spark rollback during restore eviction".into(),
                });
                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                let oa2 = collect_request(eva2);
                assert!(
                    oa2.finished && oa2.error.is_none(),
                    "I13a: transient quiescent eviction rollback must recover cleanly instead of PromptTooLong, got {:?}",
                    oa2.error
                );
                assert_eq!(oa2.prompt_cache_hit_tokens, 128);
                assert_eq!(oa2.generated_text.len(), 2);
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });
    }

    // Part 2b (I13): Non-quiescent Spark tier failure during `ensure_free_halves` marks Spark Down
    // and drops target vaulted snapshot A while unlinking B (leaving 5 healthy card pages >= 3p) ->
    // `begin_vaulted_restore` returns `SnapshotUnavailable` and scheduler falls back cleanly to
    // cold prefill instead of failing with `NativeFailure::Worker`!
    {
        let pool_pages = 6;
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let spark_sim = SharedHostDdr5Vault::new(HostDdr5Vault::with_tier(
            BackingTier::SparkRdma,
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let spark_ctrl = spark_sim.shared();
        let spark_cell = RefCell::new(Some(spark_sim));

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 512,
            slots: 4,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let v = spark_cell.borrow_mut().take().expect("spark");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let part = v.progress_participant("spark-i13b", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(part)],
                    HostWait::Block,
                    Duration::from_millis(1),
                    Duration::from_secs(2),
                )?;
                Ok(Some(KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::Spark,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 2,
                        max_evict_units_per_step: 1,
                    },
                    Box::new(v),
                    None,
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    sched_wake,
                    pending,
                )?))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::Spark);
        let prompt_a = make_prompt(77, 128);
        let prompt_b = make_prompt(78, 256);
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(79, 8));
        let spark_ctrl_check = Arc::clone(&spark_ctrl);

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Conv A (128 tok = 2p) lands on card; Conv B (256 tok, lease needs 5p > 4 free)
                // vaults A onto Spark and retains B (4p) on card, leaving 2 free pages.
                for p in [&prompt_a, &prompt_b] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Inject unproven Spark tier failure on B's first eviction unit -> marks Spark Down,
                // drops vaulted snapshot A, quarantines 1 page of B and unlinks B's other 3 pages
                // (5 healthy card pages remain >= 3p) -> falls back cleanly to cold prefill!
                spark_ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
                    vault_id: 0,
                    after_drives: 1,
                    quiescent: false,
                    reason: "unproven Spark tier drop during restore eviction".into(),
                });
                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                let oa2 = collect_request(eva2);
                assert!(
                    oa2.finished && oa2.error.is_none(),
                    "I13b: dropped target snapshot on tier failure must fall back cleanly to cold prefill, got {:?}",
                    oa2.error
                );
                assert_eq!(oa2.prompt_cache_hit_tokens, 0);
                assert_eq!(oa2.generated_text.len(), 2);
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });
        assert!(
            matches!(
                spark_ctrl_check.lock().unwrap().health(),
                TierHealth::Down { quiescent: false, .. }
            ),
            "I13b must actually have tripped Spark Down to prove target-drop fallback"
        );
    }
    Ok(())
}

/// Review #5381 I4 + I6:
/// - I6: Warm device prefix hit needing only 1 fresh page (2 pages shared from retained snapshot,
///   1 page free on card) performs ZERO vault writes!
/// - I4: `ensure_capture_room(Turn)` vaults the oldest `Turn` snapshot rather than an older
///   `Prompt` snapshot!
#[test]
fn kv_tier_warm_device_hit_skips_pressure_eviction_and_ensure_capture_room_targets_full_bank()
-> anyhow::Result<()> {
    // Part 1 (I6): real scheduler with 4-page pool: A (128 tok = 2p) + B (64 tok = 1p) = 3p used,
    // 1p free. Warm A2 (128+16 = 144 tok, max_tokens=2 -> 3 pages total, 2 shared from A, ONLY 1
    // fresh page needed <= 1 free!) MUST perform ZERO vault writes!
    {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = DeviceStream::new(device)?;
        let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-i6-head"))?;
        let dir = exact_byte_tokenizer();

        let pool_pages = 4;
        let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let ddr5 = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ddr5_cell = RefCell::new(Some(ddr5));
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let telemetry_for_builder = Arc::clone(&telemetry);

        let backend = KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 256,
            slots: 4,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let v = ddr5_cell.borrow_mut().take().expect("ddr5");
                Ok(Some(
                    KvTierRuntime::new(
                        KvTierConfig {
                            mode: KvTierMode::HostDdr5,
                            native_unit_rows: PAGE_ROWS as u16,
                            max_restore_units_per_step: 2,
                            max_evict_units_per_step: 2,
                        },
                        Box::new(v),
                        None,
                        Box::new(DualBankMapper::new(0, 0)),
                        None,
                        WakeSignal::new(),
                        Arc::new(tokio::sync::Notify::new()),
                        Arc::new(AtomicBool::new(false)),
                    )?
                    .with_telemetry_observer(Arc::clone(&telemetry_for_builder)),
                ))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        };

        let (tx, rx) = mpsc::channel(8);
        let stats = Arc::new(Mutex::new(serde_json::Value::Null));
        let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prompt_a = make_prompt(81, 128);
        let prompt_b = make_prompt(82, 64);
        let prompt_a2 = format!("{prompt_a}{}", make_prompt(83, 16));

        std::thread::scope(|scope| {
            let mut rx = rx;
            let client = scope.spawn(move || {
                // Seed A (2p retained) and B (1p retained) -> 1p free on card.
                for p in [&prompt_a, &prompt_b] {
                    let (req, ev) = native_request(p, 1);
                    tx.blocking_send(req).unwrap();
                    let o = collect_request(ev);
                    assert!(o.finished && o.error.is_none());
                }
                // Warm A2 shares A's 2 full pages and needs ONLY 1 fresh page (fits in the 1 free
                // page!) -> ZERO vault writes!
                let (ra2, eva2) = native_request(&prompt_a2, 2);
                tx.blocking_send(ra2).unwrap();
                let oa2 = collect_request(eva2);
                assert!(oa2.finished && oa2.error.is_none());
                assert_eq!(oa2.prompt_cache_hit_tokens, 128);
                drop(tx);
            });
            let mut media = MediaAdmission::new(
                cuteafd_engine::media::EmbeddingCache::new(0),
                crate::shared::qwen::Encoder::Off,
                4,
            );
            schedule(
                &backend,
                dir.path(),
                &mut rx,
                &stats,
                4,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs { decode_share: 0.2 },
                &prefix,
                LoopAbortConfig::default(),
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            )
            .unwrap();
            client.join().unwrap();
        });

        let fin = telemetry.lock().unwrap().clone();
        assert_eq!(
            fin.accounting.vault_writes_submitted, 0,
            "I6: warm device hit sharing 2 full pages must perform ZERO vault writes"
        );
    }

    // Part 2 (I4): `ensure_capture_room(Turn)` with older Prompt + newer Turn evicts strictly Turn!
    {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
        let family = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 1, mark_slots: 0, keep_logits: false, min_tokens: 64 },
            None,
        )?;
        let mut runtime = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 2,
                max_evict_units_per_step: 2,
            },
            Box::new(vault),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?;

        // Capture older Prompt (tag 1) then newer Turn (tag 2).
        let t_prompt = vec![1u32; 64];
        let a1 = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64, slot: 0, pages, verified_tokens: t_prompt.clone(),
        })?;
        cache.capture_media(&family, SnapshotKind::Prompt, &t_prompt, &[], &a1.placement, After::default())?;
        cache.release(&family, &a1.placement.pages)?;
        cache.tick();

        let t_turn = vec![2u32; 64];
        let a2 = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64, slot: 0, pages, verified_tokens: t_turn.clone(),
        })?;
        cache.capture_media(&family, SnapshotKind::Turn, &t_turn, &[], &a2.placement, After::default())?;
        cache.release(&family, &a2.placement.pages)?;

        assert_eq!(cache.retained_bank_entries(SnapshotKind::Prompt), 1);
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 1);

        let res = runtime.ensure_capture_room(&mut cache, &family, SnapshotKind::Turn)?;
        assert_eq!(res, EvictStepResult::Sufficient);
        assert_eq!(
            cache.retained_bank_entries(SnapshotKind::Turn),
            0,
            "I4: Turn bank must be vacated"
        );
        assert_eq!(
            cache.retained_bank_entries(SnapshotKind::Prompt),
            1,
            "I4: older Prompt snapshot must NOT be evicted when Turn bank is full"
        );
        let vaulted: Vec<_> = runtime.coordinator().vaulted_snapshots().values().collect();
        assert_eq!(vaulted.len(), 1);
        assert_eq!(vaulted[0].kind, SnapshotKind::Turn);
        assert_eq!(vaulted[0].tokens, t_turn);
    }
    Ok(())
}

/// Review #5381 I3 + I5 + I8 + I9 + I12:
/// - I8: Pending cleanup drained inside `ensure_free_pages` (outside `poll_and_step`) STILL
///   returns its tracked state slot on the next `poll_and_step`!
/// - I5/I9: An incremental eviction error inside `poll_and_step` records `eviction_error` WITHOUT
///   discarding already-collected `released_state_slots` or skipping step 3 restore completion!
/// - I12: `match_vaulted_prefix` fails closed when metadata is missing, and a `DrainedClean`
///   rollback preserves metadata for the still-live vaulted snapshot!
#[test]
fn kv_tier_cleanup_drained_outside_poll_and_step_and_eviction_error_preserve_slots_and_restores()
-> anyhow::Result<()> {
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let ddr5 = SharedHostDdr5Vault::new(HostDdr5Vault::new(
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?);
    let ddr5_ctrl = ddr5.shared();
    let family = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
    let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 8, mark_slots: 0, keep_logits: false, min_tokens: 64 },
        None,
    )?;
    let mut runtime = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: 1,
            max_evict_units_per_step: 1,
        },
        Box::new(ddr5),
        None,
        Box::new(DualBankMapper::new(0, 0)),
        None,
        WakeSignal::new(),
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )?
    .with_max_poll_rounds_per_step(1);

    // Seed S1 (64 tok) and S2 (64 tok) on card; vault S1 cleanly.
    let t1 = vec![11u32; 64];
    let a1 = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
        len: 64, slot: 0, pages, verified_tokens: t1.clone(),
    })?;
    cache.capture_media(&family, SnapshotKind::Turn, &t1, &[], &a1.placement, After::default())?;
    cache.release(&family, &a1.placement.pages)?;
    cache.tick();

    let t2 = vec![22u32; 64];
    let a2 = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
        len: 64, slot: 0, pages, verified_tokens: t2.clone(),
    })?;
    cache.capture_media(&family, SnapshotKind::Turn, &t2, &[], &a2.placement, After::default())?;
    cache.release(&family, &a2.placement.pages)?;
    cache.tick();

    assert_eq!(runtime.ensure_free_pages(&mut cache, &family, 7, None)?, EvictStepResult::Sufficient);
    let snap1 = *runtime.coordinator().vaulted_snapshots().keys().next().unwrap();

    // Start restore of snap1 with delayed ticket -> step once so fetch is in-flight -> cancel with
    // `max_poll_rounds = 1` -> parks slot 7 in `pending_slot_releases`!
    ddr5_ctrl.lock().unwrap().push_fault(HostVaultFault::DelayNextTicket {
        vault_id: 0,
        drives: 3,
    });
    let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
    let lease = reserve.lease(64, 64, 1, 256).unwrap();
    let (conv1, p1) = match runtime.begin_vaulted_restore(
        &mut cache,
        &family,
        &mut reserve,
        &[],
        &lease,
        None,
        false,
        snap1,
        |pages| ServingPlacement { len: 0, slot: 7, pages, verified_tokens: Vec::new() },
    )? {
        BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
        _ => panic!("expected admitted"),
    };
    let _ = runtime.poll_and_step(&mut cache, &family)?;
    let cancel_out = runtime.cancel_restore(conv1, 7, p1, &mut cache, &family)?;
    assert!(matches!(cancel_out, CancelOutcome::PendingCleanup { .. }));
    assert_eq!(runtime.pending_slot_release_count(), 1);

    // Advance vault enough so pending cleanup will drain INSIDE `ensure_free_pages` (OUTSIDE
    // `poll_and_step`!) when evicting S2!
    for _ in 0..4 {
        ddr5_ctrl.lock().unwrap().drive()?;
    }
    assert_eq!(runtime.ensure_free_pages(&mut cache, &family, 8, None)?, EvictStepResult::Sufficient);
    assert_eq!(
        runtime.coordinator().pending_cleanup_count(),
        0,
        "ensure_free_pages internally drained pending_cleanup outside poll_and_step"
    );

    // I8: `poll_and_step` MUST STILL recover slot 7 via coordinator-state reconciliation!
    let rep = runtime.poll_and_step(&mut cache, &family)?;
    assert_eq!(
        rep.released_state_slots,
        vec![7],
        "I8: slot 7 must be returned even when pending_cleanup drained inside ensure_free_pages"
    );
    assert_eq!(runtime.pending_slot_release_count(), 0);

    // I12: After `DrainedClean` cancellation of conv1, snap1 is unpinned & live AND still has
    // metadata so `match_vaulted_prefix` matches a continuation prompt with verified identity!
    let identity = family.record_format();
    let query_t1 = vec![11u32; 72];
    assert!(
        runtime
            .match_vaulted_prefix(&query_t1, &[], true, &identity, None)
            .is_some(),
        "I12: snap1 must remain matchable with intact metadata after DrainedClean cancel"
    );

    // Directly inject a metadata-less snapshot into coordinator -> `match_vaulted_prefix` MUST
    // fail closed (return None even for partial text-only prompts!).
    let t_nometa = vec![99u32; 64];
    let _ = runtime.coordinator_mut().record_vaulted_snapshot(VaultedSnapshot {
        shared_prefix: None,
        snapshot_id: 9999,
        kind: SnapshotKind::Turn,
        last_use: 999,
        tokens: t_nometa.clone(),
        tier: BackingTier::HostDdr5,
        units: Vec::new(),
        pinned_by_restore: false,
    });
    let query_nometa = vec![99u32; 72];
    assert!(
        runtime
            .match_vaulted_prefix(&query_nometa, &[], true, &identity, None)
            .is_none(),
        "I12: match_vaulted_prefix must fail closed when metadata is absent"
    );

    // Part 2 (I5/I9): An incremental eviction error inside `poll_and_step` MUST record
    // `eviction_error` WITHOUT discarding already-collected `released_state_slots` or skipping
    // step 3 active restore completion!
    {
        struct ReserveFaultVault {
            inner: HostDdr5Vault,
            fail_next_reserve: bool,
        }
        impl BackingVault for ReserveFaultVault {
            fn tier(&self) -> BackingTier { BackingVault::tier(&self.inner) }
            fn health(&self) -> &TierHealth { self.inner.health() }
            fn vault_count(&self) -> usize { self.inner.vault_count() }
            fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> { self.inner.vault_layout(id) }
            fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> { self.inner.vault_geometry(id) }
            fn vault_capacity(&self, id: u32) -> Result<u32, KvPagingError> { self.inner.vault_capacity(id) }
            fn vault_free_slots(&self, id: u32) -> Result<u32, KvPagingError> { self.inner.vault_free_slots(id) }
            fn destination_address_space(&self, d: u32) -> u64 { self.inner.destination_address_space(d) }
            fn reserve_slot(&mut self, id: u32) -> Result<(u32, u64), KvPagingError> {
                if self.fail_next_reserve {
                    self.fail_next_reserve = false;
                    return Err(KvPagingError::InvalidConfig("injected incremental eviction error".into()));
                }
                self.inner.reserve_slot(id)
            }
            fn release_slot(&mut self, id: u32, s: u32, g: u64) -> Result<(), KvPagingError> { self.inner.release_slot(id, s, g) }
            fn submit_seal(&mut self, r: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> { self.inner.submit_seal(r) }
            fn submit_fetch(&mut self, r: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> { self.inner.submit_fetch(r) }
            fn drive(&mut self) -> Result<(), KvPagingError> { self.inner.drive() }
            fn poll_ticket(&mut self, t: BackingTicket) -> VaultStatus { self.inner.poll_ticket(t) }
            fn has_pending_work(&self) -> bool { self.inner.has_pending_work() }
            fn mark_down(&mut self, q: bool, r: String) { self.inner.mark_down(q, r); }
        }
        #[derive(Clone)]
        struct SharedReserveFaultVault(Arc<Mutex<ReserveFaultVault>>);
        impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for SharedReserveFaultVault {
            fn backing_tier(&self) -> BackingTier { BackingTier::HostDdr5 }
            fn access_vault(
                &mut self,
                _cache: &mut PrefixCache<E, M>,
                f: &mut dyn FnMut(&mut dyn BackingVault),
            ) -> Result<(), KvPagingError> {
                let mut g = self.0.lock().unwrap();
                f(&mut *g);
                Ok(())
            }
        }

        let dev2 = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
        let fam2 = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev2)));
        let mut cache2: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            fam2.layout(),
            PrefixConfig { entries: 8, mark_slots: 0, keep_logits: false, min_tokens: 64 },
            None,
        )?;
        let sv = SharedReserveFaultVault(Arc::new(Mutex::new(ReserveFaultVault {
            inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev2)))?,
            fail_next_reserve: false,
        })));
        let sv_ctrl = Arc::clone(&sv.0);
        let mut rt2 = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 1,
                max_evict_units_per_step: 1,
            },
            Box::new(sv),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_max_poll_rounds_per_step(1);

        // Capture S_a (64 tok = 1u), S_b (64 tok = 1u), and S_c (128 tok = 2u).
        for (tag, len) in [(31u32, 64usize), (32, 64), (33, 128)] {
            let tok = vec![tag; len];
            let a = cache2.admit_cold(&fam2, len, len, |pages| ServingPlacement {
                len, slot: 0, pages, verified_tokens: tok.clone(),
            })?;
            cache2.capture_media(&fam2, SnapshotKind::Turn, &tok, &[], &a.placement, After::default())?;
            cache2.release(&fam2, &a.placement.pages)?;
            cache2.tick();
        }
        // Vault S_a (1u) and S_b (1u) -> 2 vaulted snapshots; S_c (2u) stays on card (6 free).
        assert_eq!(rt2.ensure_free_pages(&mut cache2, &fam2, 6, None)?, EvictStepResult::Sufficient);
        let ids: Vec<u64> = rt2.coordinator().vaulted_snapshots().keys().copied().collect();
        assert_eq!(ids.len(), 2);

        // Park a cancelled restore of S_a (slot 9) in `pending_cleanup`, then advance vault so it
        // is ready to drain on the next `poll_and_step`!
        sv_ctrl.lock().unwrap().inner.push_fault(HostVaultFault::DelayNextTicket {
            vault_id: 0,
            drives: 3,
        });
        let mut res2 = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), 64);
        let l2 = res2.lease(64, 64, 1, 256).unwrap();
        let (c_cancel, p_cancel) = match rt2.begin_vaulted_restore(
            &mut cache2, &fam2, &mut res2, &[], &l2, None, false, ids[0],
            |pages| ServingPlacement { len: 0, slot: 9, pages, verified_tokens: Vec::new() },
        )? {
            BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
            _ => panic!("expected admitted"),
        };
        let _ = rt2.poll_and_step(&mut cache2, &fam2)?;
        assert!(matches!(
            rt2.cancel_restore(c_cancel, 9, p_cancel, &mut cache2, &fam2)?,
            CancelOutcome::PendingCleanup { .. }
        ));
        for _ in 0..4 {
            sv_ctrl.lock().unwrap().inner.drive()?;
        }

        // Start 2-unit eviction of S_c: unit 0 moves (`InProgress`), leaving unit 1 in `active_eviction`!
        assert_eq!(rt2.ensure_free_pages(&mut cache2, &fam2, 8, None)?, EvictStepResult::InProgress);
        assert!(rt2.coordinator().active_eviction().is_some());

        // Start an active restore of S_b (conv_ready) AND arm `fail_next_reserve` so unit 1 of
        // `active_eviction` returns `Err(InvalidConfig)` INSIDE `poll_and_step`!
        let (c_ready, _p_ready) = match rt2.begin_vaulted_restore(
            &mut cache2, &fam2, &mut res2, &[], &l2, None, false, ids[1],
            |pages| ServingPlacement { len: 0, slot: 5, pages, verified_tokens: Vec::new() },
        )? {
            BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
            _ => panic!("expected admitted"),
        };
        sv_ctrl.lock().unwrap().fail_next_reserve = true;

        // `poll_and_step` MUST:
        // 1. Record the eviction error in `eviction_error` (NOT drop the report via `?`!)
        // 2. Still deliver slot 9 in `released_state_slots`!
        // 3. Still advance step 3 and complete `c_ready` as `RestoreCompletion::Ready`!
        let rep = rt2.poll_and_step(&mut cache2, &fam2)?;
        assert!(
            rep.eviction_error.as_deref().is_some_and(|e| e.contains("injected incremental eviction error")),
            "I5/I9: eviction error must be recorded in report, got {:?}",
            rep.eviction_error
        );
        assert_eq!(
            rep.released_state_slots,
            vec![9],
            "I5/I9: released state slot 9 must NOT be discarded when incremental eviction fails"
        );
        assert!(
            rep.completions.iter().any(|c| matches!(
                c,
                RestoreCompletion::Ready { conversation_id, .. } if *conversation_id == c_ready
            )),
            "I5/I9: step 3 active restore must NOT be skipped when incremental eviction fails"
        );
    }
    Ok(())
}

/// Review #5381 I16: Persistently failing `release_slot` (`unreleased_vault_slots`) MUST NOT hang
/// `DeferredAdmission` or block clean scheduler shutdown when `tx` closes!
#[test]
fn kv_tier_stuck_unreleased_vault_slot_does_not_hang_deferred_admission_or_shutdown()
-> anyhow::Result<()> {
    struct AlwaysFailReleaseVault(HostDdr5Vault);
    impl BackingVault for AlwaysFailReleaseVault {
        fn tier(&self) -> BackingTier { BackingVault::tier(&self.0) }
        fn health(&self) -> &TierHealth { self.0.health() }
        fn vault_count(&self) -> usize { self.0.vault_count() }
        fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> { self.0.vault_layout(id) }
        fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> { self.0.vault_geometry(id) }
        fn vault_capacity(&self, id: u32) -> Result<u32, KvPagingError> { self.0.vault_capacity(id) }
        fn vault_free_slots(&self, id: u32) -> Result<u32, KvPagingError> { self.0.vault_free_slots(id) }
        fn destination_address_space(&self, d: u32) -> u64 { self.0.destination_address_space(d) }
        fn reserve_slot(&mut self, id: u32) -> Result<(u32, u64), KvPagingError> { self.0.reserve_slot(id) }
        fn release_slot(&mut self, id: u32, slot: u32, _gen: u64) -> Result<(), KvPagingError> {
            Err(KvPagingError::Rejected(format!("permanently wedged vault {id} slot {slot}")))
        }
        fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> { self.0.submit_seal(req) }
        fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> { self.0.submit_fetch(req) }
        fn drive(&mut self) -> Result<(), KvPagingError> { self.0.drive() }
        fn poll_ticket(&mut self, t: BackingTicket) -> VaultStatus { self.0.poll_ticket(t) }
        fn has_pending_work(&self) -> bool { self.0.has_pending_work() }
        fn mark_down(&mut self, q: bool, r: String) { self.0.mark_down(q, r); }
    }
    impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for AlwaysFailReleaseVault {
        fn backing_tier(&self) -> BackingTier { BackingTier::HostDdr5 }
        fn access_vault(
            &mut self,
            _cache: &mut PrefixCache<E, M>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            f(self);
            Ok(())
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-i16-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 3;
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(1, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(1, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let vault_cell = RefCell::new(Some(AlwaysFailReleaseVault(HostDdr5Vault::new(
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?)));
    let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
    let telemetry_for_builder = Arc::clone(&telemetry);

    let backend = KvTierServingBackend {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        pool_pages,
        max_context: 192,
        slots: 4,
        device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
        profile: RefCell::new([0.0; 2]),
        runtime_builder: Box::new(move |_, _, _| {
            let v = vault_cell.borrow_mut().take().expect("vault");
            let runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 2,
                    max_evict_units_per_step: 2,
                },
                Box::new(v),
                None,
                Box::new(DualBankMapper::new(0, 0)),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?
            .with_telemetry_observer(Arc::clone(&telemetry_for_builder));
            Ok(Some(runtime))
        }),
        build_calls: Arc::new(AtomicUsize::new(0)),
        verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
        verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
        decode_steps: Arc::new(AtomicUsize::new(0)),
        on_decode_step: None,
    };

    let (tx, rx) = mpsc::channel(8);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let prompt_a = make_prompt(91, 64);
    let prompt_b = make_prompt(92, 128); // vaults A to 1-slot vault
    let prompt_c = make_prompt(93, 128); // forces vault LRU drop of A -> wedged `unreleased_vault_slots`!
    // Follow-up short prompts (1 `poll_and_step` per prompt) guarantee >= MAX_UNRELEASED_SLOT_RETRIES
    // (16) retry ticks so the wedged slot is bounded-abandoned, recorded in `abandoned_vault_slots`,
    // and marks the tier Down!
    let followups: Vec<String> = (0u8..20).map(|i| make_prompt(94 + i, 64)).collect();

    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            for p in [&prompt_a, &prompt_b, &prompt_c].into_iter().chain(followups.iter()) {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{:?}", o.error);
            }
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            4,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .unwrap();
        client.join().unwrap();
    });
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "I16: wedged unreleased_vault_slots must NOT hang shutdown (elapsed {:?})",
        started.elapsed()
    );
    let fin = telemetry.lock().unwrap().clone();
    assert!(
        fin.abandoned_vault_slots >= 1,
        "Review #5389 #2 / #5393: abandoned_vault_slots counter must increment when wedged slot is abandoned (got {})",
        fin.abandoned_vault_slots
    );
    assert!(
        fin.primary_eviction_halted,
        "Review #5393 #1-#2: offending vault tier must halt new evictions to bound leaked capacity"
    );
    assert!(
        fin.primary_active,
        "Review #5393 #1-#2: halting evictions must NOT mark tier Down or drop healthy snapshots"
    );
    assert_eq!(
        fin.unreleased_vault_slots, 0,
        "wedged detached slot must be removed after bounded retries"
    );
    let stats_val = stats.lock().unwrap().clone();
    let stats_abandoned = stats_val
        .pointer("/kv_tier/abandoned_vault_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert!(
        stats_abandoned >= 1,
        "Review #5389 #2: /v1/stats kv_tier.abandoned_vault_slots must surface leaked-slot count"
    );
    assert_eq!(
        stats_val
            .pointer("/kv_tier/primary_eviction_halted")
            .and_then(|v| v.as_bool()),
        Some(true),
        "Review #5393 #1-#2: /v1/stats must surface primary_eviction_halted=true"
    );

    // Part 2 (Review #5393 #1-#2 / #51797): Spark primary (with FREE capacity left, wedging ONLY
    // the detached rejected slot `(vault=0, slot=0, gen=99)`) + healthy HostDdr5 fallback:
    // abandoning the wedged Spark slot halts newly started Spark evictions (so S3 spills to
    // HostDdr5 EVEN THOUGH Spark still has a free slot!), while keeping healthy vaulted snapshot
    // S2 on Spark intact AND completing a byte-exact restore of S2 from halted Spark!
    {
        struct WedgedSlotSparkVault {
            inner: HostDdr5Vault,
            wedged: (u32, u32, u64),
        }
        impl BackingVault for WedgedSlotSparkVault {
            fn tier(&self) -> BackingTier { BackingVault::tier(&self.inner) }
            fn health(&self) -> &TierHealth { self.inner.health() }
            fn vault_count(&self) -> usize { self.inner.vault_count() }
            fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> { self.inner.vault_layout(id) }
            fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> { self.inner.vault_geometry(id) }
            fn vault_capacity(&self, id: u32) -> Result<u32, KvPagingError> { self.inner.vault_capacity(id) }
            fn vault_free_slots(&self, id: u32) -> Result<u32, KvPagingError> { self.inner.vault_free_slots(id) }
            fn destination_address_space(&self, d: u32) -> u64 { self.inner.destination_address_space(d) }
            fn reserve_slot(&mut self, id: u32) -> Result<(u32, u64), KvPagingError> { self.inner.reserve_slot(id) }
            fn release_slot(&mut self, id: u32, slot: u32, gen: u64) -> Result<(), KvPagingError> {
                if (id, slot, gen) == self.wedged {
                    return Err(KvPagingError::Rejected(format!(
                        "wedged spark vault {id} slot {slot} gen {gen}"
                    )));
                }
                self.inner.release_slot(id, slot, gen)
            }
            fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> { self.inner.submit_seal(req) }
            fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> { self.inner.submit_fetch(req) }
            fn drive(&mut self) -> Result<(), KvPagingError> { self.inner.drive() }
            fn poll_ticket(&mut self, t: BackingTicket) -> VaultStatus { self.inner.poll_ticket(t) }
            fn has_pending_work(&self) -> bool { self.inner.has_pending_work() }
            fn mark_down(&mut self, q: bool, r: String) { self.inner.mark_down(q, r); }
        }
        impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for WedgedSlotSparkVault {
            fn backing_tier(&self) -> BackingTier { BackingTier::SparkRdma }
            fn access_vault(
                &mut self,
                _cache: &mut PrefixCache<E, M>,
                f: &mut dyn FnMut(&mut dyn BackingVault),
            ) -> Result<(), KvPagingError> {
                f(self);
                Ok(())
            }
        }

        let dev_mem2 = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
        let family2 = SimulatedKvFamily::new(4, TestDeviceMem::Vec(Arc::clone(&dev_mem2)));
        let mut cache2: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family2.layout(),
            PrefixConfig {
                entries: 8,
                mark_slots: 0,
                keep_logits: true,
                min_tokens: 64,
            },
            None,
        )?;
        // 3 slots on Spark so 1 slot remains FREE after vaulting S1 and S2 (proving S3 spills to
        // HostDdr5 strictly because Spark evictions are halted, not because Spark is full!).
        let spark_layouts = [
            KvVaultLayout::new(3, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(3, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let ddr5_layouts = [
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let spark_v = WedgedSlotSparkVault {
            inner: HostDdr5Vault::with_tier(
                BackingTier::SparkRdma,
                &spark_layouts,
                true,
                Some(Arc::clone(&dev_mem2)),
            )?,
            wedged: (0, 0, 99),
        };
        let ddr5_v = HostDdr5Vault::new(&ddr5_layouts, true, Some(Arc::clone(&dev_mem2)))?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::Spark,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 2,
                max_evict_units_per_step: 2,
            },
            Box::new(spark_v),
            Some(Box::new(ddr5_v)),
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?;

        // Vault two 1-page snapshots S1 and S2 with real deterministic KV bytes onto 3-slot Spark.
        let tok_s1 = vec![101u32; 64];
        let tok_s2 = vec![102u32; 64];
        for tok in [&tok_s1, &tok_s2] {
            let a = cache2.admit_cold(&family2, 64, 64, |pages| ServingPlacement {
                len: 64, slot: 0, pages, verified_tokens: tok.clone(),
            })?;
            let page = a.placement.pages[0];
            for (pos, &t) in tok.iter().enumerate() {
                let lat = expected_latent_row(t, pos);
                let idx = expected_index_row(t, pos);
                let mut guard = dev_mem2.lock().unwrap();
                let lo = latent_page_offset(page) + pos * LATENT_ROW_BYTES;
                guard[lo..lo + LATENT_ROW_BYTES].copy_from_slice(&lat);
                let io = index_page_offset(page) + pos * INDEX_ROW_BYTES;
                guard[io..io + INDEX_ROW_BYTES].copy_from_slice(&idx);
            }
            cache2.capture_media(&family2, SnapshotKind::Turn, tok, &[], &a.placement, After::default())?;
            cache2.release(&family2, &a.placement.pages)?;
            cache2.tick();
            assert_eq!(rt.ensure_free_pages(&mut cache2, &family2, 4, None)?, EvictStepResult::Sufficient);
        }
        assert_eq!(rt.coordinator().vaulted_snapshots().len(), 2);
        // Zero card memory after vaulting so restore byte-exactness is strictly proven.
        dev_mem2.lock().unwrap().fill(0);
        let s2_id = rt
            .coordinator()
            .vaulted_snapshots()
            .iter()
            .find(|(_, s)| s.tokens == tok_s2)
            .map(|(&id, _)| id)
            .expect("S2 vaulted on Spark");

        // Attempt `register_vaulted_snapshot` with duplicate `s2_id` on Spark: its rejected slot
        // `(0, 0, 99)` fails `release_slot` and enters detached `unreleased_vault_slots` while S2
        // stays intact and 1 Spark slot remains free!
        let _ = rt.register_vaulted_snapshot(
            &mut cache2,
            VaultedSnapshot {
                shared_prefix: None,
                snapshot_id: s2_id,
                kind: SnapshotKind::Turn,
                last_use: 999,
                tokens: vec![199u32; 64],
                tier: BackingTier::SparkRdma,
                units: vec![VaultedUnit {
                    logical_unit_idx: 0,
                    native_unit_rows: PAGE_ROWS as u16,
                    tier: BackingTier::SparkRdma,
                    legs: vec![VaultSlotBinding {
                        vault_id: 0,
                        owner_rank: 0,
                        format_tag: 1,
                        slot: 0,
                        generation: 99,
                        subpage_rows: PAGE_ROWS as u16,
                    }],
                }],
                pinned_by_restore: false,
            },
            VaultedSnapshotMeta {
                kind: SnapshotKind::Turn,
                original_tokens_len: 64,
                vaulted_tokens_len: None,
                after: After::default(),
                media: Vec::new(),
                identity: family2.record_format(),
                session: None,
                family_meta: (),
                approximate_from: None,
                requires_positional_mark: false,
            },
        );
        assert_eq!(rt.coordinator().unreleased_vault_slot_count(), 1);

        // Drive 16 `poll_and_step` ticks -> wedged Spark slot abandoned -> Spark evictions halted!
        for _ in 0..16 {
            let _ = rt.poll_and_step(&mut cache2, &family2)?;
        }
        assert_eq!(rt.abandoned_vault_slots(), 1);
        assert!(rt.is_eviction_halted(BackingTier::SparkRdma));
        assert!(!rt.is_eviction_halted(BackingTier::HostDdr5));
        assert!(
            rt.coordinator().tier_health(BackingTier::SparkRdma).is_active(),
            "Review #5393 #1-#2: Spark tier stays Active for existing snapshots/restores"
        );
        assert_eq!(rt.coordinator().unreleased_vault_slot_count(), 0);

        // 1. New card pressure eviction MUST skip halted Spark (despite free Spark slot) and spill
        //    cleanly to HostDdr5!
        let tok_s3 = vec![103u32; 64];
        let a3 = cache2.admit_cold(&family2, 64, 64, |pages| ServingPlacement {
            len: 64, slot: 0, pages, verified_tokens: tok_s3.clone(),
        })?;
        cache2.capture_media(&family2, SnapshotKind::Turn, &tok_s3, &[], &a3.placement, After::default())?;
        cache2.release(&family2, &a3.placement.pages)?;
        assert_eq!(rt.ensure_free_pages(&mut cache2, &family2, 4, None)?, EvictStepResult::Sufficient);
        let s3_snap = rt
            .coordinator()
            .vaulted_snapshots()
            .values()
            .find(|s| s.tokens == tok_s3)
            .expect("S3 must spill to HostDdr5 fallback when Spark evictions are halted");
        assert_eq!(
            s3_snap.tier,
            BackingTier::HostDdr5,
            "Review #5393 #1-#2: new eviction must spill cleanly to HostDdr5 instead of halted Spark"
        );

        // 2. Existing healthy snapshot S2 on halted Spark is NOT dropped, matches, AND completes
        //    a full byte-exact restore from Spark (Codex #51797 nit)!
        let identity2 = family2.record_format();
        let mut query_s2 = tok_s2.clone();
        query_s2.extend_from_slice(&[7u32; 8]);
        let hit = rt
            .match_vaulted_prefix(&query_s2, &[], true, &identity2, None)
            .expect("Review #5393 #2: healthy vaulted S2 on halted Spark must remain restorable!");
        assert_eq!(hit.snapshot_id, s2_id);
        assert_eq!(hit.tier, BackingTier::SparkRdma);

        let mut reserve2 = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), PAGE_ROWS);
        let lease2 = reserve2.lease(query_s2.len(), 16, 1, 256).unwrap();
        let (conv_id, card_pages) = match rt.begin_vaulted_restore(
            &mut cache2,
            &family2,
            &mut reserve2,
            &[],
            &lease2,
            None,
            false,
            s2_id,
            |pages| ServingPlacement {
                len: 0,
                slot: 0,
                pages,
                verified_tokens: Vec::new(),
            },
        )? {
            BeginRestoreOutcome::Admitted {
                conversation_id,
                card_pages,
                ..
            } => (conversation_id, card_pages),
            other => panic!("expected Admitted for S2 restore on halted Spark, got {:?}", std::mem::discriminant(&other)),
        };

        let mut ready_seen = false;
        for _ in 0..8 {
            let step = rt.poll_and_step(&mut cache2, &family2)?;
            for c in step.completions {
                if let RestoreCompletion::Ready {
                    conversation_id,
                    snapshot_id,
                    tier,
                    resume,
                    ..
                } = c
                {
                    assert_eq!(conversation_id, conv_id);
                    assert_eq!(snapshot_id, s2_id);
                    assert_eq!(tier, BackingTier::SparkRdma);
                    assert_eq!(resume, 64);
                    ready_seen = true;
                }
            }
            if ready_seen {
                break;
            }
        }
        assert!(
            ready_seen,
            "#51797: healthy vaulted S2 on eviction-halted Spark MUST complete restore cleanly"
        );
        // Verify restored KV bytes in card_pages[0] are byte-identical to original S2 rows!
        let restored_page = card_pages[0];
        let guard = dev_mem2.lock().unwrap();
        for (pos, &t) in tok_s2.iter().enumerate() {
            let want_lat = expected_latent_row(t, pos);
            let lo = latent_page_offset(restored_page) + pos * LATENT_ROW_BYTES;
            assert_eq!(&guard[lo..lo + LATENT_ROW_BYTES], &want_lat, "S2 restored latent mismatch at pos {pos}");
            let want_idx = expected_index_row(t, pos);
            let io = index_page_offset(restored_page) + pos * INDEX_ROW_BYTES;
            assert_eq!(&guard[io..io + INDEX_ROW_BYTES], &want_idx, "S2 restored index mismatch at pos {pos}");
        }
        drop(guard);
        assert_eq!(rt.coordinator().accounting().restores_completed, 1);
        assert!(
            !rt.coordinator().vaulted_snapshots().contains_key(&s2_id),
            "S2 vault copy must be exclusively deleted after restore completion"
        );
        cache2.release(&family2, &card_pages)?;
    }
    Ok(())
}

/// Review #5381 I14 + I15:
/// - I14: `shutdown_kv_tier` executes strictly BEFORE `engine.shutdown_elastic_vmm` in `scheduler.rs`.
/// - I15: Non-quiescent KV tier shutdown returns `Err` from `schedule()` AND quarantines (does NOT
///   drop) both `SchedulerGpuOwners` (`family`/`cache`) AND vault buffers!
#[test]
fn kv_tier_non_quiescent_scheduler_shutdown_returns_error_and_quarantines_owners_and_vaults()
-> anyhow::Result<()> {
    let _health_guard =
        crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
    // I14 source-order check.
    let sched_src = include_str!("../qwen/scheduler.rs");
    let body = sched_src.split_once("\nfn schedule_inner").unwrap().1;
    let kv_pos = body.find("let kv_tier_shutdown = shutdown_kv_tier(").expect("kv_tier_shutdown");
    let vmm_pos = body.find("let shutdown_result = engine.shutdown_elastic_vmm(").expect("shutdown_elastic_vmm");
    assert!(
        kv_pos < vmm_pos,
        "I14: shutdown_kv_tier must quiesce KV tier DMA strictly BEFORE shutdown_elastic_vmm destroys the pool"
    );

    // I15 live non-quiescent shutdown check with drop counters on BOTH family and vault.
    struct DropTrackedVault {
        inner: HostDdr5Vault,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for DropTrackedVault {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for DropTrackedVault {
        fn backing_tier(&self) -> BackingTier { BackingTier::HostDdr5 }
        fn access_vault(
            &mut self,
            _cache: &mut PrefixCache<E, M>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            f(&mut self.inner);
            Ok(())
        }
    }
    struct StuckParticipant;
    impl ProgressParticipant for StuckParticipant {
        fn name(&self) -> &str { "stuck-i15" }
        fn drive(&mut self) -> Result<bool, KvPagingError> { Ok(false) }
        fn has_work_or_credits(&self) -> bool { true }
    }

    struct DropTrackedBackend<'a> {
        inner: KvTierServingBackend<'a>,
        family_drops: Arc<AtomicUsize>,
        elastic_shutdown_calls: Arc<AtomicUsize>,
    }
    impl<'a> Backend<'a> for DropTrackedBackend<'a> {
        type Placement = ServingPlacement;
        type Draft = NoopDraft;
        type History = ();
        type Coordinates = ();
        type Encoder = crate::shared::qwen::Encoder;
        type Meta = ();
        type Prefix = SimulatedKvFamily;
        fn geometry(&self) -> Geometry { self.inner.geometry() }
        fn library(&self) -> &'a NativeLibrary { self.inner.library() }
        fn profile(&self) -> &RefCell<[f64; 2]> { self.inner.profile() }
        fn prefix_cache(
            &self,
            args: &PrefixArgs,
            _lanes: usize,
        ) -> anyhow::Result<(SimulatedKvFamily, PrefixCache<HostCopyEngine<'a>, ()>)> {
            let family = SimulatedKvFamily::with_options(
                self.inner.pool_pages,
                self.inner.device_mem.clone(),
                PageOwners::Uniform,
                Some(Arc::clone(&self.family_drops)),
            );
            let cache = PrefixCache::new(
                family.layout(),
                PrefixConfig {
                    entries: args.prefix_cache_entries,
                    mark_slots: 0,
                    keep_logits: true,
                    min_tokens: args.prefix_cache_min_tokens,
                },
                None,
            )?;
            Ok((family, cache))
        }
        fn build_kv_tier_runtime(
            &self,
            args: &PrefixArgs,
            family: &SimulatedKvFamily,
            cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>> {
            self.inner.build_kv_tier_runtime(args, family, cache)
        }
        fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> anyhow::Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
            self.inner.prepare(job, tokens)
        }
        fn probe_features(&self, p: &Prompt, m: &mut RequestMedia, c: &mut cuteafd_engine::media::EmbeddingCache, s: &Path) -> anyhow::Result<()> {
            self.inner.probe_features(p, m, c, s)
        }
        fn coordinates(&self, t: &[u32], j: &NativeRequest, m: &RequestMedia) -> anyhow::Result<()> {
            self.inner.coordinates(t, j, m)
        }
        fn placement(&self, pages: Vec<u32>, slot: i32) -> ServingPlacement { self.inner.placement(pages, slot) }
        fn bind_request(&self, p: &mut ServingPlacement, c: (), m: RequestMedia, t: &[u32], r: usize) -> anyhow::Result<()> {
            self.inner.bind_request(p, c, m, t, r)
        }
        fn history(&self, p: &ServingPlacement) { self.inner.history(p) }
        fn require_live(&self) -> anyhow::Result<()> { self.inner.require_live() }
        fn prefill_device(&self, p: &mut ServingPlacement, t: &[u32], l: usize, pool: &RefPagePool) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.prefill_device(p, t, l, pool)
        }
        fn verify_device(&self, s: &mut [(&mut ServingPlacement, &[u32])], spec: bool, pool: &RefPagePool) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.verify_device(s, spec, pool)
        }
        fn score_device(&self, s: &mut [(&mut ServingPlacement, &[u32])], pool: &RefPagePool) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.score_device(s, pool)
        }
        fn verify_bucket_rows(&self, r: usize, s: bool) -> usize { self.inner.verify_bucket_rows(r, s) }
        fn verify_attention_trace(&self, c: &[Vec<usize>], r: usize) -> crate::shared::speculation_trace::Deferred {
            self.inner.verify_attention_trace(c, r)
        }
        fn prefill_draft(&self, p: &ServingPlacement, st: usize, ch: &[u32], n: Option<u32>, d: &mut NoopDraft) -> anyhow::Result<()> {
            self.inner.prefill_draft(p, st, ch, n, d)
        }
        fn draft(&self, s: &mut [DraftSeq<'_, ServingPlacement, NoopDraft>], t: &mut DraftTiming, sel: &mut TokenSelector<'_>) -> anyhow::Result<Vec<Vec<u32>>> {
            self.inner.draft(s, t, sel)
        }
        fn accept(&self, v: &mut [Verified<'_, ServingPlacement, NoopDraft, ()>], s: bool) -> anyhow::Result<()> {
            self.inner.accept(v, s)
        }
        fn shutdown_elastic_vmm(
            &self,
            _cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
            _family: &Self::Prefix,
        ) -> anyhow::Result<()> {
            self.elastic_shutdown_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-i15-head"))?;
    let dir = exact_byte_tokenizer();

    let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(2, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(2, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let vault_drops = Arc::new(AtomicUsize::new(0));
    let family_drops = Arc::new(AtomicUsize::new(0));
    let elastic_shutdown_calls = Arc::new(AtomicUsize::new(0));
    let vault_cell = RefCell::new(Some(DropTrackedVault {
        inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?,
        drops: Arc::clone(&vault_drops),
    }));

    let backend = DropTrackedBackend {
        inner: KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages: 4,
            max_context: 256,
            slots: 2,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let v = vault_cell.borrow_mut().take().expect("vault");
                let wake = WakeSignal::new();
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(StuckParticipant)],
                    HostWait::Block,
                    Duration::from_millis(2),
                    Duration::from_millis(25),
                )?;
                Ok(Some(KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 2,
                        max_evict_units_per_step: 2,
                    },
                    Box::new(v),
                    None,
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    Arc::new(tokio::sync::Notify::new()),
                    Arc::new(AtomicBool::new(false)),
                )?))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        },
        family_drops: Arc::clone(&family_drops),
        elastic_shutdown_calls: Arc::clone(&elastic_shutdown_calls),
    };

    let (tx, mut rx) = mpsc::channel(4);
    drop(tx); // Immediately close channel so scheduler exits into shutdown_kv_tier!
    let stats = Mutex::new(serde_json::Value::Null);
    let mut media = MediaAdmission::new(
        cuteafd_engine::media::EmbeddingCache::new(0),
        crate::shared::qwen::Encoder::Off,
        4,
    );
    let err = schedule(
        &backend,
        dir.path(),
        &mut rx,
        &stats,
        2,
        Drafts::None,
        Default::default(),
        Vec::new(),
        DecodeShareArgs { decode_share: 0.2 },
        &make_prefix_args(4, KvTierModeArg::HostDdr5),
        LoopAbortConfig::default(),
        SelectPlacement::Host,
        &mut media,
        None,
        None,
        || Ok(()),
    )
    .expect_err("I15: non-quiescent KV tier shutdown MUST return Err");
    assert!(err.to_string().contains("non-quiescent"), "{err:#}");
    assert_eq!(
        elastic_shutdown_calls.load(Ordering::SeqCst),
        0,
        "Review #5389 #6: shutdown_elastic_vmm MUST be skipped when KV tier shutdown is non-quiescent"
    );
    assert_eq!(
        family_drops.load(Ordering::SeqCst),
        0,
        "I15: SchedulerGpuOwners must quarantine (not drop) family/cache on unproven DMA shutdown"
    );
    assert_eq!(
        vault_drops.load(Ordering::SeqCst),
        0,
        "I15: vault buffers must be leaked (not freed) on non-quiescent DMA shutdown"
    );
    Ok(())
}

/// Review #5381 I1: Parity pool where total free (`3`) exceeds total need (`2`), yet the odd half
/// has `0 < 1` free (`free_halves = [3, 0]`, `need = [1, 1]`), MUST trigger eviction instead of
/// skipping on scalar `free() >= total`!
#[test]
fn kv_tier_parity_pool_per_half_shortage_triggers_eviction() -> anyhow::Result<()> {
    let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
    // Parity pool of 8 pages (4 even, 4 odd).
    let family = SimulatedKvFamily::with_options(
        8,
        TestDeviceMem::Vec(Arc::clone(&dev_mem)),
        PageOwners::Parity,
        None,
    );
    let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
        family.layout(),
        PrefixConfig { entries: 8, mark_slots: 0, keep_logits: false, min_tokens: 64 },
        None,
    )?;
    let mut runtime = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: 2,
            max_evict_units_per_step: 2,
        },
        Box::new(vault),
        None,
        Box::new(DualBankMapper::new(0, 0)),
        None,
        WakeSignal::new(),
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )?;

    // Capture 4 inactive 2-page (128 tok, [1 even, 1 odd]) snapshots -> frees = [0, 0].
    // Actually capture 2 inactive snapshots (taking [2, 2] -> frees = [2, 2]) and hold 2 odd-heavy
    // allocations? Simpler: capture 4 snapshots of 2 pages each -> [0, 0], then evict nothing yet;
    // OR capture 4 inactive snapshots of 2 pages each? Even simpler:
    // Hold 1 active 2-page placement (`[1, 1]`) + capture 3 inactive 2-page snapshots (`[3, 3]`) ->
    // wait: that's `[0, 0]`. To get `free_halves == [3, 0]` (total free 3 >= 2, odd half 0 < 1!),
    // allocate a 4-page inactive snapshot (`[2, 2]`) and hold two 2-page? Wait: every `alloc_for(0..n)`
    // takes `even = ceil(n/2), odd = floor(n/2)` (so `even >= odd`!). To make `free[1] < free[0]`
    // in a parity pool: allocate 4 snapshots of 2 pages (`[4, 4]`), release ONLY even pages via
    // `pool`? No, just use `alloc_for(0..2)` -> `[1, 1]`: wait, with 1-page snapshots (`[1, 0]`)
    // `free[0]` shrinks faster (`[1, 4]` -> `free[0] = 1, free[1] = 4`, total free = 5 >= 2, YET
    // `need = [2, 0]` or `need = [2, 1]` needs 2 even pages when ONLY 1 even page is free!).
    // Capture 3 inactive 1-page (64 tok, `[1 even, 0 odd]`) snapshots:
    for tag in 1u32..=3 {
        let tokens = vec![tag; 64];
        let a = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64, slot: 0, pages, verified_tokens: tokens.clone(),
        })?;
        cache.capture_media(&family, SnapshotKind::Turn, &tokens, &[], &a.placement, After::default())?;
        cache.release(&family, &a.placement.pages)?;
        cache.tick();
    }
    // Pool now has free_halves == [1, 4] (total free = 5 >= 3, YET even half = 1 < 2!!).
    assert_eq!(cache.pool().free_halves(), [1, 4]);
    assert_eq!(cache.pool().free(), 5);

    // Need [2, 1] (total 3 <= 5, so scalar `free() >= 3` would WRONGLY skip eviction!!).
    // Per-half `ensure_free_halves([2, 1])` MUST vault 1 inactive even-page snapshot so
    // `free_halves` reaches `[2, 4]`!
    let res = runtime.ensure_free_halves(&mut cache, &family, [2, 1], None)?;
    assert_eq!(res, EvictStepResult::Sufficient);
    assert!(
        cache.pool().free_halves()[0] >= 2 && cache.pool().free_halves()[1] >= 1,
        "I1: parity half shortage must be resolved by eviction, got {:?}",
        cache.pool().free_halves()
    );
    assert_eq!(
        runtime.coordinator().vaulted_snapshots().len(),
        1,
        "I1: exactly 1 even-page snapshot vaulted to satisfy [2, 1]"
    );
    Ok(())
}

/// Review #5389 #4: `FrameQuarantined` decode isolation via `retire_quarantined_request` MUST
/// return every healthy page of the isolated request to `PrefixCache`'s free list while keeping
/// every quarantined page permanently pinned (`refs >= 1`, never recycled) and recording the
/// state slot as permanently quarantined! Also verifies failed `cancel()` fails closed.
#[test]
fn kv_tier_frame_quarantined_decode_isolation_releases_healthy_pages_and_pins_bad_frame()
-> anyhow::Result<()> {
    let pool_pages = 5;
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let family = SimulatedKvFamily::new(pool_pages, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
    let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 8,
            mark_slots: 0,
            keep_logits: true,
            min_tokens: 64,
        },
        None,
    )?;
    let layouts = [
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(4, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let vault = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&dev_mem)))?;
    let mut runtime = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::HostDdr5,
            native_unit_rows: PAGE_ROWS as u16,
            max_restore_units_per_step: 2,
            max_evict_units_per_step: 2,
        },
        Box::new(vault),
        None,
        Box::new(DualBankMapper::new(0, 0)),
        None,
        WakeSignal::new(),
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(AtomicBool::new(false)),
    )?;

    // Admit a 3-page request (`[p0, p1, p2]`) at state slot 2 (2 free pages remain).
    let admitted = cache.admit_cold(&family, 192, 192, |pages| ServingPlacement {
        len: 192,
        slot: 2,
        pages,
        verified_tokens: vec![7u32; 192],
    })?;
    let placement = admitted.placement;
    assert_eq!(placement.pages.len(), 3);
    assert_eq!(cache.pool().free(), pool_pages - 3);

    // Quarantine ONLY `p0` (leaving `p1` and `p2` healthy!).
    let p0 = placement.pages[0];
    let p1 = placement.pages[1];
    let p2 = placement.pages[2];
    let g0 = u64::from(cache.pool().generation(p0));
    runtime
        .coordinator_mut()
        .fences_mut()
        .quarantine_permanently(&[(p0, g0)], &[]);

    // `pin_gpu_step` MUST reject with `FrameQuarantined { frame: p0 }`.
    let frames: Vec<(u32, u64)> = placement
        .pages
        .iter()
        .map(|&p| (p, u64::from(cache.pool().generation(p))))
        .collect();
    assert!(matches!(
        runtime.pin_gpu_step(0, frames),
        Err(KvPagingError::FrameQuarantined { frame, .. }) if frame == p0
    ));

    // Isolate the request via `retire_quarantined_request`: healthy pages `p1, p2` MUST return
    // cleanly to `cache.pool().free()`, while `p0` MUST stay permanently pinned (`refs == 1`)!
    let cancelled = std::cell::Cell::new(false);
    crate::shared::qwen::scheduler::retire_quarantined_request(
        &family,
        &mut cache,
        &mut runtime,
        &placement,
        "test-qwen",
        || {
            cancelled.set(true);
            Ok(())
        },
    );
    assert!(cancelled.get(), "cancel callback must run before releasing healthy pages");
    assert_eq!(
        cache.pool().refs(p0),
        1,
        "Review #5389 #4: quarantined page p0 must stay permanently pinned even as sole holder"
    );
    assert_eq!(
        cache.pool().refs(p1),
        0,
        "Review #5389 #4: healthy page p1 must return to free list"
    );
    assert_eq!(
        cache.pool().refs(p2),
        0,
        "Review #5389 #4: healthy page p2 must return to free list"
    );
    assert_eq!(
        cache.pool().free(),
        pool_pages - 1,
        "Review #5389 #4: every healthy page returned, only quarantined p0 retained"
    );
    assert_eq!(runtime.quarantined_state_slot_count(), 1);
    assert_eq!(runtime.unavailable_state_slot_count(), 1);

    // Verify failed `cancel()` fails closed: retains ALL pages (healthy + quarantined) and
    // records the state slot quarantined!
    let admitted2 = cache.admit_cold(&family, 128, 128, |pages| ServingPlacement {
        len: 128,
        slot: 3,
        pages,
        verified_tokens: vec![9u32; 128],
    })?;
    let p_keep0 = admitted2.placement.pages[0];
    let p_keep1 = admitted2.placement.pages[1];
    let g_keep0 = u64::from(cache.pool().generation(p_keep0));
    runtime
        .coordinator_mut()
        .fences_mut()
        .quarantine_permanently(&[(p_keep0, g_keep0)], &[]);
    crate::shared::qwen::scheduler::retire_quarantined_request(
        &family,
        &mut cache,
        &mut runtime,
        &admitted2.placement,
        "test-qwen",
        || anyhow::bail!("injected cancel failure"),
    );
    assert_eq!(cache.pool().refs(p_keep0), 1);
    assert_eq!(
        cache.pool().refs(p_keep1),
        1,
        "failed cancel must fail closed and retain even healthy pages"
    );
    assert_eq!(runtime.quarantined_state_slot_count(), 2);
    Ok(())
}

/// PR 5 (`#1521`): Real `CudaPrefixHostVault` + `PrefixFamilyPageMapper` + `build_shared_kv_tier_runtime`
/// over real `Fixture::build_for_tests()` + `CudaCopyEngine` (`HostCopyEngine::prepare_for_kv_tier`),
/// verifying BOTH `PageOwners::Uniform` and `PageOwners::Parity` byte-exact D2H/H2D eviction + restore,
/// exact `PrefixIdentity` preservation, `other_bytes == 0` pinned-chunk accounting, and structured
/// `[UNQUALIFIED_WORK]` emission (emitted when enabled, 0 when `off`).
#[test]
fn kv_tier_shared_cuda_host_vault_uniform_parity_unqualified_work_and_fail_closed()
-> anyhow::Result<()> {
    use cuteafd_core::prefix::{
        FamilyKvTierSpec as CoreFamilyKvTierSpec, KvTierPageKind, OpenPageRows,
    };
    use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
    use cuteafd_core::{KvRecords, PrefixIdentity};
    use std::collections::BTreeMap;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event as TracingEvent, Level, Metadata, Subscriber};

    #[derive(Debug, Default)]
    struct Captured {
        target: String,
        level: Option<Level>,
        fields: BTreeMap<String, String>,
    }
    struct Visitor<'a>(&'a mut BTreeMap<String, String>);
    impl Visit for Visitor<'_> {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }
    }
    struct CaptureSub(Arc<Mutex<Vec<Captured>>>);
    impl Subscriber for CaptureSub {
        fn enabled(&self, _m: &Metadata<'_>) -> bool { true }
        fn new_span(&self, _a: &Attributes<'_>) -> Id { Id::from_u64(1) }
        fn record(&self, _s: &Id, _v: &Record<'_>) {}
        fn record_follows_from(&self, _s: &Id, _f: &Id) {}
        fn event(&self, ev: &TracingEvent<'_>) {
            let mut fields = BTreeMap::new();
            ev.record(&mut Visitor(&mut fields));
            self.0.lock().unwrap().push(Captured {
                target: ev.metadata().target().to_owned(),
                level: Some(*ev.metadata().level()),
                fields,
            });
        }
        fn enter(&self, _s: &Id) {}
        fn exit(&self, _s: &Id) {}
    }

    struct CudaAllocFamily<'a> {
        library: &'a NativeLibrary,
        /// Per-rank `(latent_pool, index_pool)` real device allocations registered in `CudaCopyEngine`.
        ranks: Vec<(Allocation<'a>, Allocation<'a>)>,
        pages_per_rank: usize,
        parity: bool,
        identity: PrefixIdentity,
        spec: CoreFamilyKvTierSpec,
        layout_override: Option<FamilyLayout>,
    }

    impl<'a> CudaAllocFamily<'a> {
        fn new(
            library: &'a NativeLibrary,
            parity: bool,
            pages_per_rank: usize,
            spec: CoreFamilyKvTierSpec,
        ) -> anyhow::Result<Self> {
            let rank_ids: &[i32] = if parity { &[0, 1] } else { &[0] };
            let mut ranks = Vec::with_capacity(rank_ids.len());
            for &id in rank_ids {
                let dev = Device { library, id };
                let lat = Allocation::new(dev, pages_per_rank * LATENT_PAGE_BYTES, Tag::kv("test/kv-lat"))?;
                let idx = Allocation::new(dev, pages_per_rank * INDEX_PAGE_BYTES, Tag::kv("test/kv-idx"))?;
                ranks.push((lat, idx));
            }
            Ok(Self {
                library,
                ranks,
                pages_per_rank,
                parity,
                identity: PrefixIdentity::new("hy4_cpu_cuda_vault_v1", KvRecords::Native),
                spec,
                layout_override: None,
            })
        }

        fn buffers(&self) -> Vec<CuteafdDeviceBuffer> {
            self.ranks
                .iter()
                .flat_map(|(l, i)| [l.buffer, i.buffer])
                .collect()
        }

        fn write_page(&self, page: u32, tokens: &[u32]) -> anyhow::Result<()> {
            let (rank_idx, local) = if self.parity {
                ((page & 1) as usize, (page >> 1) as usize)
            } else {
                (0, page as usize)
            };
            let mut lat = vec![0u8; LATENT_PAGE_BYTES];
            let mut idx = vec![0u8; INDEX_PAGE_BYTES];
            for (pos, &tok) in tokens.iter().enumerate().take(PAGE_ROWS) {
                lat[pos * LATENT_ROW_BYTES..(pos + 1) * LATENT_ROW_BYTES]
                    .copy_from_slice(&expected_latent_row(tok, pos));
                idx[pos * INDEX_ROW_BYTES..(pos + 1) * INDEX_ROW_BYTES]
                    .copy_from_slice(&expected_index_row(tok, pos));
            }
            let lat_buf = CuteafdDeviceBuffer {
                ptr: (self.ranks[rank_idx].0.buffer.ptr as usize + local * LATENT_PAGE_BYTES) as *mut std::ffi::c_void,
                bytes: LATENT_PAGE_BYTES,
                device_id: self.ranks[rank_idx].0.buffer.device_id,
                flags: self.ranks[rank_idx].0.buffer.flags,
            };
            let idx_buf = CuteafdDeviceBuffer {
                ptr: (self.ranks[rank_idx].1.buffer.ptr as usize + local * INDEX_PAGE_BYTES) as *mut std::ffi::c_void,
                bytes: INDEX_PAGE_BYTES,
                device_id: self.ranks[rank_idx].1.buffer.device_id,
                flags: self.ranks[rank_idx].1.buffer.flags,
            };
            self.library.copy_h2d(lat_buf, &lat)?;
            self.library.copy_h2d(idx_buf, &idx)?;
            Ok(())
        }

        fn zero_all(&self) -> anyhow::Result<()> {
            let z_lat = vec![0u8; self.pages_per_rank * LATENT_PAGE_BYTES];
            let z_idx = vec![0u8; self.pages_per_rank * INDEX_PAGE_BYTES];
            for (lat, idx) in &self.ranks {
                self.library.copy_h2d(lat.buffer, &z_lat)?;
                self.library.copy_h2d(idx.buffer, &z_idx)?;
            }
            Ok(())
        }

        fn read_page(&self, page: u32) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
            let (rank_idx, local) = if self.parity {
                ((page & 1) as usize, (page >> 1) as usize)
            } else {
                (0, page as usize)
            };
            let mut lat = vec![0u8; LATENT_PAGE_BYTES];
            let mut idx = vec![0u8; INDEX_PAGE_BYTES];
            let lat_buf = CuteafdDeviceBuffer {
                ptr: (self.ranks[rank_idx].0.buffer.ptr as usize + local * LATENT_PAGE_BYTES) as *mut std::ffi::c_void,
                bytes: LATENT_PAGE_BYTES,
                device_id: self.ranks[rank_idx].0.buffer.device_id,
                flags: self.ranks[rank_idx].0.buffer.flags,
            };
            let idx_buf = CuteafdDeviceBuffer {
                ptr: (self.ranks[rank_idx].1.buffer.ptr as usize + local * INDEX_PAGE_BYTES) as *mut std::ffi::c_void,
                bytes: INDEX_PAGE_BYTES,
                device_id: self.ranks[rank_idx].1.buffer.device_id,
                flags: self.ranks[rank_idx].1.buffer.flags,
            };
            self.library.copy_d2h_quiescent(&mut lat, lat_buf)?;
            self.library.copy_d2h_quiescent(&mut idx, idx_buf)?;
            Ok((lat, idx))
        }
    }

    impl PrefixFamily<()> for CudaAllocFamily<'_> {
        type Placement = ServingPlacement;
        fn layout(&self) -> FamilyLayout {
            if let Some(l) = self.layout_override {
                return l;
            }
            FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS,
                pages: if self.parity { self.pages_per_rank * 2 } else { self.pages_per_rank },
                page_bytes: LATENT_PAGE_BYTES + INDEX_PAGE_BYTES,
                mark_bytes: 0,
                draft_bytes: 0,
                draft_page_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: if self.parity { PageOwners::Parity } else { PageOwners::Uniform },
            }
        }
        fn kv_tier_spec(&self) -> CoreFamilyKvTierSpec { self.spec }
        fn record_format(&self) -> PrefixIdentity { self.identity }
        fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] { &p.pages }
        fn extend_pages(&self, p: &mut ServingPlacement, pages: &[u32]) -> Result<(), BoxError> {
            p.pages.extend_from_slice(pages);
            Ok(())
        }
        fn commit_point(&self, p: &ServingPlacement) -> usize { p.len }
        fn capture(&self, _: MarkSlot, _: &ServingPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, p: &mut ServingPlacement, len: usize) -> Result<(), BoxError> {
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_device(&self, page: u32) -> Option<u8> {
            self.parity.then_some((page & 1) as u8)
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            let (rank_idx, local) = if self.parity {
                ((page & 1) as usize, (page >> 1) as usize)
            } else {
                (0, page as usize)
            };
            vec![
                DeviceRange {
                    addr: self.ranks[rank_idx].0.buffer.ptr as u64 + (local * LATENT_PAGE_BYTES) as u64,
                    bytes: LATENT_PAGE_BYTES,
                },
                DeviceRange {
                    addr: self.ranks[rank_idx].1.buffer.ptr as u64 + (local * INDEX_PAGE_BYTES) as u64,
                    bytes: INDEX_PAGE_BYTES,
                },
            ]
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    // 1. Test BOTH Uniform (1 GPU) and Parity (2 GPU ContextSplit) end-to-end through
    //    `HostCopyEngine::prepare_for_kv_tier` + `build_shared_kv_tier_runtime`!
    for parity in [false, true] {
        let spec = CoreFamilyKvTierSpec::supported_host_ddr5(
            "hy4",
            KvTierPageKind::MlaPagedKv,
            PAGE_ROWS as u16,
            parity,
            false,
        );
        let family = CudaAllocFamily::new(&library, parity, 4, spec)?;
        let engine = HostCopyEngine::registered(&library, &family.buffers())?;
        let mut host_cfg = cuteafd_hostcache::config::Config::default();
        host_cfg.bytes = 64 * 1024; // holds 12 pages of 5,120 B each
        host_cfg.chunk_bytes = 64 * 1024;
        let args = make_prefix_args(8, KvTierModeArg::HostDdr5);
        let prepared = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, engine)))?;
        // Review #5407 I1/I2: quota is admitted once (second admission fails closed) and
        // `has_vault()` stays `false` until `CudaPrefixHostVault` actually attaches!
        let mut prepared = prepared;
        {
            let (_, ref mut eng) = prepared.as_mut().expect("prepared host copy engine");
            assert!(
                !eng.has_vault(),
                "has_vault() must remain false before CudaPrefixHostVault attaches"
            );
            assert!(
                eng.retain_zero_byte_host_cache(),
                "retain_zero_byte_host_cache() keeps 0-byte HostCache alive for attach"
            );
            assert!(
                eng.as_cuda_mut()
                    .unwrap()
                    .set_exclusive_vault_quota_bytes(32 * 1024)
                    .is_err(),
                "second exclusive quota admission must fail closed"
            );
        }
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            prepared,
        )?;
        // SlabPool MUST remain disabled (no dual non-exclusive host caching!).
        assert!(cache.host_config().is_none_or(|c| c.bytes == 0));
        assert!(
            !cache.host_engine().expect("engine retained").has_vault(),
            "has_vault() still false before build_shared_kv_tier_runtime"
        );

        // Capture [UNQUALIFIED_WORK] tracing event on enable!
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut rt = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&args, &family, &mut cache)
        })?
        .expect("supported family must construct CudaPrefixHostVault KvTierRuntime");
        assert!(
            cache.host_engine().expect("engine retained").has_vault(),
            "has_vault() becomes true once CudaPrefixHostVault is attached"
        );

        let captured = events.lock().unwrap();
        let uw: Vec<_> = captured
            .iter()
            .filter(|e| e.target == UNQUALIFIED_WORK_TARGET)
            .collect();
        assert_eq!(uw.len(), 1, "expected exactly 1 [UNQUALIFIED_WORK] warning on enable (parity={parity})");
        assert_eq!(uw[0].level, Some(Level::WARN));
        assert_eq!(uw[0].fields.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
        assert_eq!(uw[0].fields.get("area").map(String::as_str), Some("kv_tier"));
        assert_eq!(uw[0].fields.get("family").map(String::as_str), Some("hy4"));
        let cell = uw[0].fields.get("cell").map(String::as_str).unwrap_or("");
        assert!(
            cell.contains("tier=host_ddr5")
                && cell.contains("page_kind=mla_paged_kv")
                && cell.contains(&format!("parity={parity}"))
                && cell.contains("tracking=#1521"),
            "unexpected cell: {cell}"
        );
        drop(captured);

        // Verify pinned chunks are accounted inside `CudaCopyEngine` (`other_bytes == 0`, pinned tag).
        {
            use crate::shared::memory::receipts::Inventory;
            use cuteafd_core::memory_layout::Category;
            use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Lifetime, Location};
            let phys = if parity { vec![0, 1] } else { vec![0] };
            let devs = CoordinatorDevices::new(&phys)?;
            let mut inv = Inventory::new(devs, "kv_tier", Lifetime::TARGET, Category::Prefix, "host");
            cache
                .host_engine()
                .expect("cuda host engine retained")
                .allocation_receipts(&mut inv, "kv_tier")?;
            let pinned_total: u64 = inv
                .receipts
                .iter()
                .filter(|r| r.allocation.location == Location::PINNED)
                .map(|r| r.allocation.bytes)
                .sum();
            assert!(
                pinned_total > 0 && pinned_total <= 64 * 1024,
                "pinned vault chunks ({pinned_total} B) must be positive and <= admitted quota 64 KiB"
            );
        }

        // Admit a 2-page (128-token) prompt (under Parity: page 0 on GPU 0, page 1 on GPU 1!),
        // write deterministic bytes, capture, evict to HostDdr5, zero GPU buffers, restore, and
        // verify EVERY byte on EVERY rank!
        let tokens: Vec<u32> = (0..128).map(|i| 40 + (i as u32 % 40)).collect();
        let a = cache.admit_cold(&family, 128, 128, |pages| ServingPlacement {
            len: 128, slot: 0, pages, verified_tokens: tokens.clone(),
        })?;
        assert_eq!(a.placement.pages.len(), 2);
        family.write_page(a.placement.pages[0], &tokens[0..64])?;
        family.write_page(a.placement.pages[1], &tokens[64..128])?;
        cache.capture_media(&family, SnapshotKind::Turn, &tokens, &[], &a.placement, After::default())?;
        cache.release(&family, &a.placement.pages)?;

        // Force pressure eviction of the 2-page snapshot into CudaPrefixHostVault.
        let total_pages = family.layout().pages;
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, total_pages, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
        family.zero_all()?;

        // Query a continuation prompt (> 128 captured tokens) so exact-whole-prompt `After`
        // gating does not mask the PrefixIdentity check below.
        let mut query = tokens.clone();
        query.extend_from_slice(&[99, 100]);

        // Prefix-identity mismatch MUST NOT match!
        let wrong_id = PrefixIdentity::new("other_format_v1", KvRecords::Native);
        assert!(rt.match_vaulted_prefix(&query, &[], true, &wrong_id, None).is_none());

        // Matching identity restores byte-exact KV on BOTH Uniform and Parity pools!
        let hit = rt
            .match_vaulted_prefix(&query, &[], true, &family.record_format(), None)
            .expect("vaulted snapshot must match exact PrefixIdentity");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), PAGE_ROWS);
        let lease = reserve.lease(query.len(), 16, 1, 256).unwrap();
        let (conv_id, card_pages) = match rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            hit.snapshot_id,
            |pages| ServingPlacement { len: 0, slot: 0, pages, verified_tokens: Vec::new() },
        )? {
            BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
            _ => panic!("expected Admitted"),
        };
        let mut restored_ok = false;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if rep.completions.iter().any(|c| matches!(c, RestoreCompletion::Ready { conversation_id, .. } if *conversation_id == conv_id)) {
                restored_ok = true;
                break;
            }
        }
        assert!(restored_ok, "CudaPrefixHostVault restore must complete cleanly (parity={parity})");
        let restored_units = tokens.len() / PAGE_ROWS;
        assert!(
            card_pages.len() >= restored_units,
            "restored lease must hold at least {restored_units} prefix pages (got {})",
            card_pages.len()
        );
        for (unit_idx, &page) in card_pages[..restored_units].iter().enumerate() {
            let (got_lat, got_idx) = family.read_page(page)?;
            let slice = &tokens[unit_idx * PAGE_ROWS..(unit_idx + 1) * PAGE_ROWS];
            for (pos, &tok) in slice.iter().enumerate() {
                assert_eq!(
                    &got_lat[pos * LATENT_ROW_BYTES..(pos + 1) * LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos),
                    "parity={parity} unit={unit_idx} pos={pos} latent mismatch"
                );
                assert_eq!(
                    &got_idx[pos * INDEX_ROW_BYTES..(pos + 1) * INDEX_ROW_BYTES],
                    &expected_index_row(tok, pos),
                    "parity={parity} unit={unit_idx} pos={pos} index mismatch"
                );
            }
        }
        cache.release(&family, &card_pages)?;
        rt.shutdown(&mut cache, &family, Vec::new())?;
    }

    // 2. Default `--kv-tier off`: ZERO [UNQUALIFIED_WORK] warnings, returns Ok(None), prepare is no-op!
    {
        let spec = CoreFamilyKvTierSpec::supported_host_ddr5(
            "hy4",
            KvTierPageKind::MlaPagedKv,
            PAGE_ROWS as u16,
            false,
            false,
        );
        let family = CudaAllocFamily::new(&library, false, 2, spec)?;
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let off_args = make_prefix_args(4, KvTierModeArg::Off);
        let events = Arc::new(Mutex::new(Vec::new()));
        let rt = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&off_args, &family, &mut cache)
        })?;
        assert!(rt.is_none(), "KV_TIER=off must return Ok(None)");
        assert!(
            events.lock().unwrap().iter().all(|e| e.target != UNQUALIFIED_WORK_TARGET),
            "KV_TIER=off must emit ZERO [UNQUALIFIED_WORK] warnings"
        );
    }

    // 3. Fail-closed negative checks (Unsupported spec, layout mismatch, Spark on HostDdr5-only,
    //    missing prepare_for_kv_tier): ALL fail closed with ZERO [UNQUALIFIED_WORK] emissions!
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let ddr5_args = make_prefix_args(4, KvTierModeArg::HostDdr5);
        let spark_args = make_prefix_args(4, KvTierModeArg::Spark);

        // 3a. Unsupported family spec fails closed with its exact reason.
        let unsup_spec = CoreFamilyKvTierSpec::unsupported(
            "glm54",
            KvTierPageKind::MlaHybridWithMarks,
            true,
            true,
            false,
            false,
            "glm54 carries positional looped-window marks (#1521)",
        );
        let mut fam_unsup = CudaAllocFamily::new(&library, false, 2, unsup_spec)?;
        let mut l = fam_unsup.layout();
        l.mark_bytes = 4096;
        fam_unsup.layout_override = Some(l);
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            fam_unsup.layout(),
            PrefixConfig { entries: 4, mark_slots: 2, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let err = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&ddr5_args, &fam_unsup, &mut cache)
        })
        .err()
        .expect("Unsupported family spec must fail closed");
        assert!(err.to_string().contains("looped-window marks"), "{err:#}");

        // 3b. Supported spec disagreeing with mark_bytes > 0 fails closed.
        let bad_spec = CoreFamilyKvTierSpec::supported_host_ddr5(
            "hy4",
            KvTierPageKind::MlaPagedKv,
            PAGE_ROWS as u16,
            false,
            false,
        );
        let mut fam_bad = CudaAllocFamily::new(&library, false, 2, bad_spec)?;
        let mut l_bad = fam_bad.layout();
        l_bad.mark_bytes = 1024;
        fam_bad.layout_override = Some(l_bad);
        let mut cache_bad: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            fam_bad.layout(),
            PrefixConfig { entries: 4, mark_slots: 2, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let err = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&ddr5_args, &fam_bad, &mut cache_bad)
        })
        .err()
        .expect("Supported spec with mark_bytes > 0 must fail closed");
        assert!(err.to_string().contains("has_positional_marks"), "{err:#}");

        // 3c. Supported HostDdr5-only spec fails closed on KV_TIER=spark.
        let fam_ok = CudaAllocFamily::new(&library, false, 2, bad_spec)?;
        let mut cache_ok: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            fam_ok.layout(),
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let err = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&spark_args, &fam_ok, &mut cache_ok)
        })
        .err()
        .expect("KV_TIER=spark on HostDdr5-only family must fail closed");
        assert!(err.to_string().contains("KV_TIER=spark"), "{err:#}");

        // 3d. Supported HostDdr5 spec without prepared CudaCopyEngine fails closed.
        let err = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_shared_kv_tier_runtime(&ddr5_args, &fam_ok, &mut cache_ok)
        })
        .err()
        .expect("KV_TIER=host-ddr5 without prepared CudaCopyEngine must fail closed");
        assert!(err.to_string().contains("HOST_CACHE_BYTES"), "{err:#}");

        assert!(
            events.lock().unwrap().iter().all(|e| e.target != UNQUALIFIED_WORK_TARGET),
            "fail-closed rejections must emit ZERO [UNQUALIFIED_WORK] warnings"
        );
    }

    // 4. Review #5407 I6: `CudaPrefixHostVault::release_slot` MUST fail closed while a seal/fetch
    //    ticket is still pending on `(vault_id, slot, generation)`, and succeed once terminal.
    {
        let spec = CoreFamilyKvTierSpec::supported_host_ddr5(
            "hy4",
            KvTierPageKind::MlaPagedKv,
            PAGE_ROWS as u16,
            false,
            false,
        );
        let family = CudaAllocFamily::new(&library, false, 4, spec)?;
        let engine = HostCopyEngine::registered(&library, &family.buffers())?;
        let mut host_cfg = cuteafd_hostcache::config::Config::default();
        host_cfg.bytes = 64 * 1024;
        host_cfg.chunk_bytes = 64 * 1024;
        let args = make_prefix_args(4, KvTierModeArg::HostDdr5);
        let prepared = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, engine)))?;
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            prepared,
        )?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let components = mapper.component_specs();
        let page_bytes = mapper.page_bytes();
        let mut vault = {
            let cuda = cache.host_engine_mut().unwrap().as_cuda_mut().unwrap();
            let quota = cuda.exclusive_vault_quota_bytes().unwrap();
            let v = CudaPrefixHostVault::new(cuda, &components, page_bytes, quota)?;
            cuda.mark_vault_attached()?;
            v
        };
        let segs = family.page_segments(0);
        let mut pending_check = Ok(());
        vault.access_vault(&mut cache, &mut |bv| {
            let (slot, gen) = bv.reserve_slot(0).expect("reserve slot");
            let ticket = bv
                .submit_seal(&VaultStoreReq {
                    vault_id: 0,
                    slot,
                    generation: gen,
                    device_id: 0,
                    bank_ranges: vec![segs[0]],
                    producer_ready_token: 0,
                })
                .expect("submit seal");
            // While ticket has not been driven/polled to terminal, release_slot MUST refuse!
            let refused = bv.release_slot(0, slot, gen);
            if refused.is_ok() {
                pending_check = Err(anyhow::anyhow!(
                    "release_slot succeeded while async seal ticket was still pending"
                ));
                return;
            }
            bv.drive().expect("drive seal");
            assert_eq!(bv.poll_ticket(ticket), VaultStatus::Sealed);
            // Once terminal, release_slot succeeds cleanly!
            if let Err(err) = bv.release_slot(0, slot, gen) {
                pending_check = Err(anyhow::anyhow!("release_slot failed after completion: {err}"));
            }
        })?;
        pending_check?;
    }

    Ok(())
}

/// End-to-end PR 6 `#1519` Spark + Host DDR5 `ServingVault` factory test across ALL 3 layouts
/// (`1x RTX Uniform`, `2x RTX Parity` ContextSplit, and `2x RTX Uniform` Heads/Layers spanning
/// GPU 0 + GPU 1!), proving:
/// - Real `build_spark_kv_tier_runtime_with_engine` wires `PrefixFamilyPageMapper` per-GPU
///   ownership, `plan_ract_bundles`, `SparkVaultRegistry::reserve_on_engine`, recorded per-GPU
///   `ProducerReady`, `ProgressDriverHandle`, and structured `[UNQUALIFIED_WORK]` warnings;
/// - 2-GPU Uniform layouts split strictly into per-GPU `#1519` vaults (never crossing GPU
///   ownership in one `VaultStoreReq`!) and round-trip byte-identically on BOTH GPUs;
/// - `KV_TIER=spark-ddr5` spills cleanly to DDR5 fallback when Spark is full and restores
///   byte-identically across BOTH GPUs;
/// - Real `OwnedCudaPrefixHostVault` + `Allocation::dmabuf_exportable_exact_raw` +
///   `record_spark_remote_arena` satisfy `other_bytes == 0` pinned + Spark accounting!
#[test]
fn kv_tier_spark_and_spark_ddr5_factory_end_to_end_all_layouts_and_reconciliation()
-> anyhow::Result<()> {
    use cuteafd_core::prefix::{FamilyKvTierSpec as CoreFamilyKvTierSpec, KvTierPageKind};
    use cuteafd_core::{KvRecords, PrefixIdentity};
    use cuteafd_core::remote_arena::{
        DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
    use std::collections::BTreeMap;
    use tracing::{
        field::{Field, Visit},
        span::{Attributes, Id, Record},
        Event as TracingEvent, Level, Metadata, Subscriber,
    };

    #[derive(Default)]
    struct RecEvent {
        target: String,
        level: Option<Level>,
        fields: BTreeMap<String, String>,
    }
    struct RecVisitor<'a>(&'a mut BTreeMap<String, String>);
    impl Visit for RecVisitor<'_> {
        fn record_str(&mut self, f: &Field, v: &str) {
            self.0.insert(f.name().into(), v.into());
        }
        fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
            self.0.insert(f.name().into(), format!("{v:?}"));
        }
    }
    struct CaptureSub(Arc<Mutex<Vec<RecEvent>>>);
    impl Subscriber for CaptureSub {
        fn enabled(&self, _: &Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, e: &TracingEvent<'_>) {
            let mut fields = BTreeMap::new();
            e.record(&mut RecVisitor(&mut fields));
            self.0.lock().unwrap().push(RecEvent {
                target: e.metadata().target().into(),
                level: Some(*e.metadata().level()),
                fields,
            });
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum LayoutCase {
        Uniform1Gpu,
        Parity2Gpu,
        Uniform2Gpu,
    }

    /// Multi-GPU mock-backed family supporting 1-GPU Uniform, 2-GPU Parity, and 2-GPU Uniform
    /// (where every logical page carries distinct segments on BOTH GPU 0 AND GPU 1, just like
    /// MiniMax Heads/Layers and Hy4 Heads!).
    struct MultiGpuMockFamily {
        case: LayoutCase,
        pages_per_gpu: usize,
        mem: MockLocalMemory,
        /// Per GPU: `(lat_base, idx_base, lat_region_id, idx_region_id)`.
        gpu_bases: Vec<(u64, u64, u32, u32)>,
        spec: CoreFamilyKvTierSpec,
        identity: PrefixIdentity,
    }

    impl MultiGpuMockFamily {
        fn region_specs(case: LayoutCase, pages_per_gpu: usize) -> (Vec<(u64, usize, i32, bool)>, Vec<(u64, u64, u32, u32)>) {
            let gpus = if case == LayoutCase::Uniform1Gpu { 1 } else { 2 };
            let lat_pool = (pages_per_gpu * LATENT_PAGE_BYTES).next_multiple_of(REMOTE_ARENA_DMABUF_ALIGN);
            let idx_pool = (pages_per_gpu * INDEX_PAGE_BYTES).next_multiple_of(REMOTE_ARENA_DMABUF_ALIGN);
            let mut specs = Vec::new();
            let mut bases = Vec::new();
            let mut addr = 0x2000_0000u64;
            let mut reg_id = 0u32;
            for gpu in 0..gpus {
                let lat_base = addr;
                let lat_rid = reg_id;
                specs.push((lat_base, lat_pool, gpu as i32, false));
                addr += (lat_pool as u64).next_multiple_of(0x0100_0000);
                reg_id += 1;

                let idx_base = addr;
                let idx_rid = reg_id;
                specs.push((idx_base, idx_pool, gpu as i32, false));
                addr += (idx_pool as u64).next_multiple_of(0x0100_0000);
                reg_id += 1;

                bases.push((lat_base, idx_base, lat_rid, idx_rid));
            }
            (specs, bases)
        }

        fn write_page(&self, page: u32, tokens: &[u32]) {
            let write_gpu = |gpu: usize, local: usize| {
                let salt = (gpu as u32) * 1000;
                let mut lat = vec![0u8; LATENT_PAGE_BYTES];
                let mut idx = vec![0u8; INDEX_PAGE_BYTES];
                for (pos, &tok) in tokens.iter().enumerate().take(PAGE_ROWS) {
                    lat[pos * LATENT_ROW_BYTES..(pos + 1) * LATENT_ROW_BYTES]
                        .copy_from_slice(&expected_latent_row(tok + salt, pos));
                    idx[pos * INDEX_ROW_BYTES..(pos + 1) * INDEX_ROW_BYTES]
                        .copy_from_slice(&expected_index_row(tok + salt, pos));
                }
                let (_, _, lat_rid, idx_rid) = self.gpu_bases[gpu];
                self.mem.write(lat_rid, local * LATENT_PAGE_BYTES, &lat);
                self.mem.write(idx_rid, local * INDEX_PAGE_BYTES, &idx);
            };
            match self.case {
                LayoutCase::Uniform1Gpu => write_gpu(0, page as usize),
                LayoutCase::Parity2Gpu => write_gpu((page & 1) as usize, (page >> 1) as usize),
                LayoutCase::Uniform2Gpu => {
                    write_gpu(0, page as usize);
                    write_gpu(1, page as usize);
                }
            }
        }

        fn verify_page(&self, page: u32, tokens: &[u32], ctx: &str) {
            let check_gpu = |gpu: usize, local: usize| {
                let salt = (gpu as u32) * 1000;
                let (_, _, lat_rid, idx_rid) = self.gpu_bases[gpu];
                let got_lat = self.mem.read(lat_rid, local * LATENT_PAGE_BYTES, LATENT_PAGE_BYTES);
                let got_idx = self.mem.read(idx_rid, local * INDEX_PAGE_BYTES, INDEX_PAGE_BYTES);
                for (pos, &tok) in tokens.iter().enumerate().take(PAGE_ROWS) {
                    assert_eq!(
                        &got_lat[pos * LATENT_ROW_BYTES..(pos + 1) * LATENT_ROW_BYTES],
                        &expected_latent_row(tok + salt, pos),
                        "{ctx} gpu={gpu} page={page} pos={pos} latent mismatch"
                    );
                    assert_eq!(
                        &got_idx[pos * INDEX_ROW_BYTES..(pos + 1) * INDEX_ROW_BYTES],
                        &expected_index_row(tok + salt, pos),
                        "{ctx} gpu={gpu} page={page} pos={pos} index mismatch"
                    );
                }
            };
            match self.case {
                LayoutCase::Uniform1Gpu => check_gpu(0, page as usize),
                LayoutCase::Parity2Gpu => check_gpu((page & 1) as usize, (page >> 1) as usize),
                LayoutCase::Uniform2Gpu => {
                    check_gpu(0, page as usize);
                    check_gpu(1, page as usize);
                }
            }
        }

        fn zero_all(&self) {
            let z_lat = vec![0u8; self.pages_per_gpu * LATENT_PAGE_BYTES];
            let z_idx = vec![0u8; self.pages_per_gpu * INDEX_PAGE_BYTES];
            for &(_, _, lat_rid, idx_rid) in &self.gpu_bases {
                self.mem.write(lat_rid, 0, &z_lat);
                self.mem.write(idx_rid, 0, &z_idx);
            }
        }
    }

    impl PrefixFamily<()> for MultiGpuMockFamily {
        type Placement = ServingPlacement;
        fn layout(&self) -> FamilyLayout {
            let per_gpu_bytes = LATENT_PAGE_BYTES + INDEX_PAGE_BYTES;
            FamilyLayout {
                open_page: OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS,
                pages: match self.case {
                    LayoutCase::Parity2Gpu => self.pages_per_gpu * 2,
                    LayoutCase::Uniform1Gpu | LayoutCase::Uniform2Gpu => self.pages_per_gpu,
                },
                page_bytes: match self.case {
                    LayoutCase::Uniform2Gpu => per_gpu_bytes * 2,
                    LayoutCase::Uniform1Gpu | LayoutCase::Parity2Gpu => per_gpu_bytes,
                },
                mark_bytes: 0,
                draft_bytes: 0,
                draft_page_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: if self.case == LayoutCase::Parity2Gpu {
                    PageOwners::Parity
                } else {
                    PageOwners::Uniform
                },
            }
        }
        fn kv_tier_spec(&self) -> CoreFamilyKvTierSpec { self.spec }
        fn record_format(&self) -> PrefixIdentity { self.identity }
        fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] { &p.pages }
        fn extend_pages(&self, p: &mut ServingPlacement, pages: &[u32]) -> Result<(), BoxError> {
            p.pages.extend_from_slice(pages);
            Ok(())
        }
        fn commit_point(&self, p: &ServingPlacement) -> usize { p.len }
        fn capture(&self, _: MarkSlot, _: &ServingPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, p: &mut ServingPlacement, len: usize) -> Result<(), BoxError> {
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_device(&self, page: u32) -> Option<u8> {
            (self.case == LayoutCase::Parity2Gpu).then_some((page & 1) as u8)
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            let segs_for = |gpu: usize, local: usize| {
                let (lat_base, idx_base, _, _) = self.gpu_bases[gpu];
                [
                    DeviceRange { addr: lat_base + (local * LATENT_PAGE_BYTES) as u64, bytes: LATENT_PAGE_BYTES },
                    DeviceRange { addr: idx_base + (local * INDEX_PAGE_BYTES) as u64, bytes: INDEX_PAGE_BYTES },
                ]
            };
            match self.case {
                LayoutCase::Uniform1Gpu => segs_for(0, page as usize).to_vec(),
                LayoutCase::Parity2Gpu => segs_for((page & 1) as usize, (page >> 1) as usize).to_vec(),
                LayoutCase::Uniform2Gpu => {
                    let mut v = Vec::with_capacity(4);
                    v.extend_from_slice(&segs_for(0, page as usize));
                    v.extend_from_slice(&segs_for(1, page as usize));
                    v
                }
            }
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    /// Multi-GPU mock-memory `ServingVault` adapter wrapping real `HostDdr5Vault` (which performs
    /// the actual host-slab copies against `vec_mem`) while mirroring the multi-GPU `MockLocalMemory`
    /// regions `(base, bytes, rid)` at packed offsets inside `vec_mem`.
    struct MultiRegionMockDdr5Vault {
        vault: HostDdr5Vault,
        vec_mem: Arc<Mutex<Vec<u8>>>,
        mem: MockLocalMemory,
        /// `(virtual_base, bytes, mock_region_id, vec_mem_offset)`
        regions: Vec<(u64, usize, u32, usize)>,
        pending_fetches: Vec<(BackingTicket, Vec<(u32, usize, usize, usize)>)>,
    }
    impl MultiRegionMockDdr5Vault {
        fn resolve(&self, range: DeviceRange) -> Result<(u32, usize, usize), KvPagingError> {
            for &(base, bytes, rid, vec_off) in &self.regions {
                let end = base + bytes as u64;
                if range.addr >= base && range.addr + range.bytes as u64 <= end {
                    let local = (range.addr - base) as usize;
                    return Ok((rid, local, vec_off + local));
                }
            }
            Err(KvPagingError::Rejected(format!("unregistered mock range {range:?}")))
        }
    }
    impl BackingVault for MultiRegionMockDdr5Vault {
        fn tier(&self) -> BackingTier { BackingTier::HostDdr5 }
        fn health(&self) -> &TierHealth { self.vault.health() }
        fn vault_count(&self) -> usize { self.vault.vault_count() }
        fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
            self.vault.vault_layout(vault_id)
        }
        fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
            self.vault.vault_geometry(vault_id)
        }
        fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.vault.vault_capacity(vault_id)
        }
        fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
            self.vault.vault_free_slots(vault_id)
        }
        fn destination_address_space(&self, device_id: u32) -> u64 {
            self.vault.destination_address_space(device_id)
        }
        fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
            self.vault.reserve_slot(vault_id)
        }
        fn release_slot(&mut self, vault_id: u32, slot: u32, generation: u64) -> Result<(), KvPagingError> {
            self.vault.release_slot(vault_id, slot, generation)
        }
        fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
            let mut translated = req.clone();
            {
                let mut vec = self.vec_mem.lock().unwrap();
                for range in &mut translated.bank_ranges {
                    let (rid, local, vec_addr) = self.resolve(*range)?;
                    let bytes = self.mem.read(rid, local, range.bytes);
                    vec[vec_addr..vec_addr + range.bytes].copy_from_slice(&bytes);
                    range.addr = vec_addr as u64;
                }
            }
            self.vault.submit_seal(&translated)
        }
        fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
            let mut translated = req.clone();
            let mut writebacks = Vec::with_capacity(req.dst_ranges.len());
            for (_, range) in &mut translated.dst_ranges {
                let (rid, local, vec_addr) = self.resolve(*range)?;
                writebacks.push((rid, local, vec_addr, range.bytes));
                range.addr = vec_addr as u64;
            }
            let ticket = self.vault.submit_fetch(&translated)?;
            self.pending_fetches.push((ticket, writebacks));
            Ok(ticket)
        }
        fn drive(&mut self) -> Result<(), KvPagingError> { self.vault.drive() }
        fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
            let status = self.vault.poll_ticket(ticket);
            if let Some(pos) = self.pending_fetches.iter().position(|(t, _)| *t == ticket) {
                if matches!(status, VaultStatus::CompleteGpuVisible) {
                    let (_, writebacks) = self.pending_fetches.swap_remove(pos);
                    let vec = self.vec_mem.lock().unwrap();
                    for (rid, local, vec_addr, len) in writebacks {
                        self.mem.write(rid, local, &vec[vec_addr..vec_addr + len]);
                    }
                } else if !matches!(status, VaultStatus::Pending) {
                    self.pending_fetches.swap_remove(pos);
                }
            }
            status
        }
        fn has_pending_work(&self) -> bool { self.vault.has_pending_work() }
        fn mark_down(&mut self, quiescent: bool, reason: String) {
            self.vault.mark_down(quiescent, reason);
        }
    }
    impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for MultiRegionMockDdr5Vault {
        fn backing_tier(&self) -> BackingTier { BackingTier::HostDdr5 }
        fn access_vault(
            &mut self,
            _cache: &mut PrefixCache<E, M>,
            f: &mut dyn FnMut(&mut dyn BackingVault),
        ) -> Result<(), KvPagingError> {
            f(self);
            Ok(())
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    // 1. Test ALL THREE layouts through real `build_spark_kv_tier_runtime_with_engine`:
    //    - Uniform1Gpu (`Spark`),
    //    - Parity2Gpu (`Spark`, ContextSplit),
    //    - Uniform2Gpu (`SparkDdr5`, 2-GPU Uniform like MiniMax Heads/Layers & Hy4 Heads with real DDR5 fallback!).
    for (case, mode, family_name, page_kind) in [
        (LayoutCase::Uniform1Gpu, KvTierMode::Spark, "hy4", KvTierPageKind::MlaPagedKv),
        (LayoutCase::Parity2Gpu, KvTierMode::Spark, "hy4", KvTierPageKind::MlaPagedKv),
        (LayoutCase::Uniform2Gpu, KvTierMode::SparkDdr5, "minimax_m3", KvTierPageKind::StandardPagedKv),
    ] {
        let pages_per_gpu = 4;
        let (specs, bases) = MultiGpuMockFamily::region_specs(case, pages_per_gpu);
        // 4 Spark ranks x 8 MiB/rank (2 MiB THP aligned) fits all 4 component vaults on Uniform2Gpu.
        let (mut engine, mem, _failures) =
            make_mock_cluster_with_retained(4, 4 * REMOTE_ARENA_THP_BYTES, &specs, Vec::new(), Vec::new(), None)?;
        engine.set_owner_landing_verified_for_test(true);
        let nic = format!("test-pr6-spark-{case:?}");
        for r in 0..4 {
            engine.rank_engine_mut(r).backend_mut().set_rdma_port(&nic, 1);
        }
        let spec = CoreFamilyKvTierSpec::supported_spark_and_host_ddr5(
            family_name,
            page_kind,
            PAGE_ROWS as u16,
            case == LayoutCase::Parity2Gpu,
            false,
        );
        let family = MultiGpuMockFamily {
            case,
            pages_per_gpu,
            mem: mem.clone(),
            gpu_bases: bases.clone(),
            spec,
            identity: PrefixIdentity::new("pr6_spark_factory_v1", KvRecords::Native),
        };
        let fallback: Option<Box<dyn ServingVault<HostCopyEngine<'_>, ()> + '_>> =
            if mode == KvTierMode::SparkDdr5 {
                let mapper = PrefixFamilyPageMapper::from_family_with_devices(&family, |r| {
                    engine.device_id_for_range(r).map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
                })?;
                let comps = mapper.component_specs();
                let mut layouts = Vec::new();
                for &(banks, bp) in &comps {
                    layouts.push(KvVaultLayout::new(16, banks, bp, 1)?);
                }
                let mut hook_regions = Vec::with_capacity(specs.len());
                let mut total_vec_bytes = 0usize;
                for (i, &(base, bytes, _, _)) in specs.iter().enumerate() {
                    hook_regions.push((base, bytes, i as u32, total_vec_bytes));
                    total_vec_bytes += bytes;
                }
                let vec_mem = Arc::new(Mutex::new(vec![0u8; total_vec_bytes]));
                let ddr5 = HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&vec_mem)))?;
                Some(Box::new(MultiRegionMockDdr5Vault {
                    vault: ddr5,
                    vec_mem,
                    mem: mem.clone(),
                    regions: hook_regions,
                    pending_fetches: Vec::new(),
                }))
            } else {
                None
            };

        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut rt = cuteafd_core::test_tracing::with_default(CaptureSub(Arc::clone(&events)), || {
            build_spark_kv_tier_runtime_with_engine(
                mode,
                &library,
                &family,
                engine,
                fallback,
                0,
                0,
                None,
                "2xRTX+4xSpark",
                "fp8",
            )
        })?
        .expect("supported Spark family must construct KvTierRuntime");

        // Verify structured [UNQUALIFIED_WORK] warning emitted once.
        let uw: Vec<_> = events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.target == UNQUALIFIED_WORK_TARGET)
            .map(|e| (e.level, e.fields.clone()))
            .collect();
        assert_eq!(uw.len(), 1, "case={case:?} expected 1 [UNQUALIFIED_WORK] warning");
        assert_eq!(uw[0].0, Some(Level::WARN));
        assert_eq!(uw[0].1.get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
        assert_eq!(uw[0].1.get("area").map(String::as_str), Some("kv_tier"));
        assert_eq!(uw[0].1.get("family").map(String::as_str), Some(family_name));
        let cell = uw[0].1.get("cell").map(String::as_str).unwrap_or("");
        assert!(cell.contains(&format!("tier={}", mode.label())) && cell.contains("tracking=#1521"), "{cell}");

        // Evict -> Spark #1519 vault -> zero ALL GPUs -> restore -> verify EVERY byte on EVERY GPU!
        let tokens: Vec<u32> = (0..128).map(|i| 20 + (i as u32 % 50)).collect();
        let a = cache.admit_cold(&family, 128, 128, |pages| ServingPlacement {
            len: 128, slot: 0, pages, verified_tokens: tokens.clone(),
        })?;
        family.write_page(a.placement.pages[0], &tokens[0..64]);
        family.write_page(a.placement.pages[1], &tokens[64..128]);
        cache.capture_media(&family, SnapshotKind::Turn, &tokens, &[], &a.placement, After::default())?;
        cache.release(&family, &a.placement.pages)?;

        let total_pages = family.layout().pages;
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, total_pages, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
        let snap_tier = rt.coordinator().vaulted_snapshots().values().next().unwrap().tier;
        assert_eq!(snap_tier, BackingTier::SparkRdma, "primary eviction must land in SparkRdma ({case:?})");

        family.zero_all();
        let mut query = tokens.clone();
        query.extend_from_slice(&[91, 92]);
        let wrong_id = PrefixIdentity::new("wrong_format_v1", KvRecords::Native);
        assert!(rt.match_vaulted_prefix(&query, &[], true, &wrong_id, None).is_none());
        let hit = rt
            .match_vaulted_prefix(&query, &[], true, &family.record_format(), None)
            .expect("Spark vaulted snapshot must match");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), PAGE_ROWS);
        let lease = reserve.lease(query.len(), 16, 1, 256).unwrap();
        let (conv_id, card_pages) = match rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            hit.snapshot_id,
            |pages| ServingPlacement { len: 0, slot: 0, pages, verified_tokens: Vec::new() },
        )? {
            BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
            _ => panic!("expected Admitted for {case:?}"),
        };
        let mut ready = false;
        for _ in 0..32 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if rep.completions.iter().any(|c| matches!(c, RestoreCompletion::Ready { conversation_id, .. } if *conversation_id == conv_id)) {
                ready = true;
                break;
            }
        }
        assert!(ready, "Spark #1519 restore must complete cleanly ({case:?})");
        for (u, &page) in card_pages[..2].iter().enumerate() {
            family.verify_page(page, &tokens[u * PAGE_ROWS..(u + 1) * PAGE_ROWS], &format!("spark-{case:?}-u{u}"));
        }
        cache.release(&family, &card_pages)?;

        // For SparkDdr5 (2-GPU Uniform): inject a Spark primary tier fault and verify a SECOND
        // prompt spills cleanly to the DDR5 fallback and restores byte-identically on BOTH GPUs!
        if mode == KvTierMode::SparkDdr5 {
            let _ = rt.handle_tier_failure(
                &mut cache,
                &family,
                BackingTier::SparkRdma,
                true,
                "injected spark fault",
                &[],
                &[],
            );
            let tokens2: Vec<u32> = (0..128).map(|i| 70 + (i as u32 % 40)).collect();
            let a2 = cache.admit_cold(&family, 128, 128, |pages| ServingPlacement {
                len: 128, slot: 1, pages, verified_tokens: tokens2.clone(),
            })?;
            family.write_page(a2.placement.pages[0], &tokens2[0..64]);
            family.write_page(a2.placement.pages[1], &tokens2[64..128]);
            cache.capture_media(&family, SnapshotKind::Turn, &tokens2, &[], &a2.placement, After::default())?;
            cache.release(&family, &a2.placement.pages)?;

            assert_eq!(
                rt.ensure_free_pages(&mut cache, &family, total_pages, None)?,
                EvictStepResult::Sufficient
            );
            let (&snap2_id, _) = rt
                .coordinator()
                .vaulted_snapshots()
                .iter()
                .find(|(_, s)| s.tier == BackingTier::HostDdr5)
                .expect("after Spark fault, SparkDdr5 must spill cleanly to HostDdr5 fallback");
            family.zero_all();
            let mut query2 = tokens2.clone();
            query2.extend_from_slice(&[93, 94]);
            let hit2 = rt
                .match_vaulted_prefix(&query2, &[], true, &family.record_format(), None)
                .expect("DDR5 fallback snapshot must match");
            assert_eq!(hit2.snapshot_id, snap2_id);
            let lease2 = reserve.lease(query2.len(), 16, 1, 256).unwrap();
            let (conv2, pages2) = match rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease2,
                None,
                false,
                hit2.snapshot_id,
                |pages| ServingPlacement { len: 0, slot: 1, pages, verified_tokens: Vec::new() },
            )? {
                BeginRestoreOutcome::Admitted { conversation_id, card_pages, .. } => (conversation_id, card_pages),
                _ => panic!("expected DDR5 fallback Admitted"),
            };
            let mut ready2 = false;
            for _ in 0..32 {
                let rep = rt.poll_and_step(&mut cache, &family)?;
                if rep.completions.iter().any(|c| matches!(c, RestoreCompletion::Ready { conversation_id, .. } if *conversation_id == conv2)) {
                    ready2 = true;
                    break;
                }
            }
            assert!(ready2, "SparkDdr5 fallback restore must complete cleanly");
            for (u, &page) in pages2[..2].iter().enumerate() {
                family.verify_page(page, &tokens2[u * PAGE_ROWS..(u + 1) * PAGE_ROWS], &format!("ddr5-fallback-u{u}"));
            }
            cache.release(&family, &pages2)?;
        }

        rt.shutdown(&mut cache, &family, Vec::new())?;
    }

    // 2. Real `OwnedCudaPrefixHostVault` + `Allocation::dmabuf_exportable_exact_raw` on 2-GPU
    //    Uniform + `record_spark_remote_arena` exact `other_bytes == 0` telemetry reconciliation!
    {
        use crate::shared::memory::receipts::Inventory;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_core::remote_arena::{
            registration_overhead_bytes, RemoteArenaOwner, OWNER_REMOTE_ARENA_KV,
            OWNER_REMOTE_ARENA_REGISTRATION,
        };
        use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Lifetime, Location};

        let pages = 4;
        let lat_logical = pages * LATENT_PAGE_BYTES;
        let idx_logical = pages * INDEX_PAGE_BYTES;
        let mut allocs = Vec::new();
        for gpu in [0i32, 1i32] {
            let dev = Device { library: &library, id: gpu };
            let lat = Allocation::dmabuf_exportable_exact_raw(
                dev,
                lat_logical,
                lat_logical + DMABUF_AFFINE_OVERALLOC_BYTES,
                Tag::kv("pr6/kv-lat"),
            )?;
            let idx = Allocation::dmabuf_exportable_exact_raw(
                dev,
                idx_logical,
                idx_logical + DMABUF_AFFINE_OVERALLOC_BYTES,
                Tag::kv("pr6/kv-idx"),
            )?;
            assert_eq!(lat.buffer.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
            assert_eq!(lat.buffer.bytes % REMOTE_ARENA_DMABUF_ALIGN, 0);
            assert_eq!(lat.raw_buffer().bytes, lat_logical + DMABUF_AFFINE_OVERALLOC_BYTES);
            assert_eq!(idx.buffer.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
            assert_eq!(idx.buffer.bytes % REMOTE_ARENA_DMABUF_ALIGN, 0);
            assert_eq!(idx.raw_buffer().bytes, idx_logical + DMABUF_AFFINE_OVERALLOC_BYTES);
            allocs.push((lat, idx));
        }
        let bufs: Vec<CuteafdDeviceBuffer> = allocs.iter().flat_map(|(l, i)| [l.buffer, i.buffer]).collect();
        let cuda_fb = crate::shared::prefix::CudaCopyEngine::registered(&library, &bufs)?;
        let comps = [
            (1u32, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64)),
            (1u32, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64)),
            (1u32, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64)),
            (1u32, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64)),
        ];
        let owned_vault = OwnedCudaPrefixHostVault::new(
            cuda_fb,
            &comps,
            (LATENT_PAGE_BYTES + INDEX_PAGE_BYTES) * 2,
            128 * 1024,
        )?;
        let devs = CoordinatorDevices::new(&[0, 1])?;
        let mut inv = Inventory::new(devs, "kv_tier_fb", Lifetime::TARGET, Category::Prefix, "host");
        <OwnedCudaPrefixHostVault<'_> as ServingVault<HostCopyEngine<'_>, ()>>::allocation_receipts(
            &owned_vault,
            &mut inv,
            "kv_tier_fb",
        )?;
        let pinned_bytes: u64 = inv
            .receipts
            .iter()
            .filter(|r| r.allocation.location == Location::PINNED)
            .map(|r| r.allocation.bytes)
            .sum();
        assert_eq!(pinned_bytes, owned_vault.total_pinned_bytes());
        assert!(pinned_bytes > 0 && pinned_bytes <= 128 * 1024);

        // Spark RemoteArena telemetry guard reconciliation (`other_bytes == 0`, clears on drop).
        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let arena_bytes = 4 * REMOTE_ARENA_THP_BYTES as u64;
        let reg_bytes = registration_overhead_bytes(arena_bytes, 4096, REMOTE_ARENA_THP_BYTES as u64)?;
        let committed: Vec<(u32, u64, u64)> = (0..4u32).map(|r| (r, arena_bytes, reg_bytes)).collect();
        let guard = crate::shared::memory_report::reconcile::record_spark_remote_arena(
            RemoteArenaOwner::Kv,
            &committed,
        );
        let live = crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test();
        assert_eq!(live.len(), 4);
        for (_rank, (accounting, _gen)) in &live {
            assert_eq!(accounting.other_bytes(), 0);
            assert_eq!(accounting.kv_bytes, arena_bytes);
            assert_eq!(accounting.registration_bytes, reg_bytes);
            let names: Vec<&str> = accounting.named_entries().iter().map(|(n, _, _)| *n).collect();
            assert_eq!(names, vec![OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION]);
        }
        drop(guard);
        assert!(crate::shared::memory_report::reconcile::snapshot_remote_arenas_for_test().is_empty());
    }

    Ok(())
}

/// Fail-closed matrix for PR 6 Spark / SparkDdr5 `ServingVault` factory: verifies EVERY invalid,
/// incompatible, or missing-backing configuration fails closed with ZERO `[UNQUALIFIED_WORK]`
/// warnings emitted!
#[test]
fn kv_tier_spark_factory_fail_closed_matrix() -> anyhow::Result<()> {
    use cuteafd_core::prefix::{FamilyKvTierSpec as CoreFamilyKvTierSpec, KvTierPageKind};
    use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
    use cuteafd_core::unqualified_work::UNQUALIFIED_WORK_TARGET;
    use cuteafd_transport::remote_arena::port_budget::{Limits as BudgetLimits, PortBudget};
    use tracing::{span::{Attributes, Id, Record}, Event as TracingEvent, Metadata, Subscriber};

    struct CountUw(Arc<AtomicUsize>);
    impl Subscriber for CountUw {
        fn enabled(&self, _: &Metadata<'_>) -> bool { true }
        fn new_span(&self, _: &Attributes<'_>) -> Id { Id::from_u64(1) }
        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, e: &TracingEvent<'_>) {
            if e.metadata().target() == UNQUALIFIED_WORK_TARGET {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}
    }

    struct SimpleSparkFamily {
        layout: FamilyLayout,
        spec: CoreFamilyKvTierSpec,
        segs: Vec<DeviceRange>,
    }
    impl PrefixFamily<()> for SimpleSparkFamily {
        type Placement = ServingPlacement;
        fn layout(&self) -> FamilyLayout { self.layout }
        fn kv_tier_spec(&self) -> CoreFamilyKvTierSpec { self.spec }
        fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] { &p.pages }
        fn commit_point(&self, p: &ServingPlacement) -> usize { p.len }
        fn capture(&self, _: MarkSlot, _: &ServingPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, p: &mut ServingPlacement, len: usize) -> Result<(), BoxError> {
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_device(&self, page: u32) -> Option<u8> {
            (self.layout.page_owners == PageOwners::Parity).then_some((page & 1) as u8)
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            let off = (page as u64) * 4096;
            self.segs.iter().map(|s| DeviceRange { addr: s.addr + off, bytes: s.bytes }).collect()
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    let uw_count = Arc::new(AtomicUsize::new(0));
    let base_layout = FamilyLayout {
        open_page: OpenPageRows::NoBmsPages,
        page_rows: PAGE_ROWS,
        pages: 4,
        page_bytes: 4096,
        mark_bytes: 0,
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: PageOwners::Uniform,
    };
    let spark_spec = CoreFamilyKvTierSpec::supported_spark_and_host_ddr5(
        "hy4",
        KvTierPageKind::MlaPagedKv,
        PAGE_ROWS as u16,
        false,
        false,
    );
    let base_addr = 0x3000_0000u64;
    let family = SimpleSparkFamily {
        layout: base_layout,
        spec: spark_spec,
        segs: vec![DeviceRange { addr: base_addr, bytes: 4096 }],
    };

    cuteafd_core::test_tracing::with_default(CountUw(Arc::clone(&uw_count)), || -> anyhow::Result<()> {
        // 1. `Off` returns Ok(None) with 0 warnings.
        let (eng_off, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        assert!(build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Off, &library, &family, eng_off, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        )?.is_none());

        // 2. `Spark` on HostDdr5-only family fails closed.
        let ddr5_only_fam = SimpleSparkFamily {
            spec: CoreFamilyKvTierSpec::supported_host_ddr5("hy4", KvTierPageKind::MlaPagedKv, 64, false, false),
            ..SimpleSparkFamily { layout: base_layout, spec: spark_spec, segs: family.segs.clone() }
        };
        let (eng2, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        assert!(build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &ddr5_only_fam, eng2, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        ).is_err());

        // 3. `SparkDdr5` without DDR5 fallback fails closed.
        let (eng3, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        assert!(build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::SparkDdr5, &library, &family, eng3, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        ).is_err());

        // 4. `Spark` with `owner_landing_verified == false` fails closed.
        let (mut eng4, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        eng4.set_owner_landing_verified_for_test(false);
        let err4 = build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &family, eng4, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        ).err().expect("unverified owner landing must fail closed");
        assert!(format!("{err4:#}").contains("landing ordering"), "{err4:#}");

        // 5. `Spark` with closed `PortBudget` (`PortBudget::unproven` with an outstanding read) fails closed.
        let (mut eng5, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        eng5.set_owner_landing_verified_for_test(true);
        for r in 0..2 {
            eng5.rank_engine_mut(r).backend_mut().set_rdma_port("test-pr6-closed-nic", 1);
        }
        let closed_budget = PortBudget::for_port("test-pr6-closed-nic", 1);
        eng5.attach_port_budget(Arc::clone(&closed_budget))?;
        let _inflight_read = closed_budget
            .try_read(
                cuteafd_transport::remote_arena::port_budget::Class::Prefix,
                0,
                0,
                4096,
            )
            .expect("acquire read credit before unproven drain");
        closed_budget.unproven();
        assert!(closed_budget.closed(), "PortBudget must be closed after unproven drain with live read");
        let err5 = build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &family, eng5, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        ).err().expect("closed PortBudget must fail closed");
        assert!(format!("{err5:#}").contains("PortBudget is closed"), "{err5:#}");

        // 6. `Spark` with unregistered GPU segment fails closed.
        let (mut eng6, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(0x9000_0000, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        eng6.set_owner_landing_verified_for_test(true);
        assert!(build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &family, eng6, None, 0, 0, None, "1xRTX+2xSpark", "fp8",
        ).is_err());

        // 7. `Spark` with `kv_min_tokens` exceeding RACT capacity fails closed.
        let (mut eng7, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        eng7.set_owner_landing_verified_for_test(true);
        assert!(build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &family, eng7, None, 0, 100_000_000, None, "1xRTX+2xSpark", "fp8",
        ).is_err());

        // 8. TP2 Parity where even/odd pages map to the SAME GPU fails closed!
        let bad_parity_fam = SimpleSparkFamily {
            layout: FamilyLayout { page_owners: PageOwners::Parity, ..base_layout },
            spec: CoreFamilyKvTierSpec::supported_spark_and_host_ddr5(
                "hy4", KvTierPageKind::MlaPagedKv, 64, true, false,
            ),
            segs: vec![DeviceRange { addr: base_addr, bytes: 4096 }],
        };
        let (mut eng8, _, _) = make_mock_cluster_with_retained(
            2, REMOTE_ARENA_THP_BYTES, &[(base_addr, 64 * 1024, 0, false)], Vec::new(), Vec::new(), None,
        )?;
        eng8.set_owner_landing_verified_for_test(true);
        let err8 = build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
            KvTierMode::Spark, &library, &bad_parity_fam, eng8, None, 0, 0, None, "2xRTX+2xSpark", "fp8",
        ).err().expect("parity pages on identical GPU must fail closed");
        assert!(format!("{err8:#}").contains("distinct GPUs"), "{err8:#}");

        // 9. Single segment crossing GPU 0 -> GPU 1 boundary fails closed via Regions::single_device!
        let (eng9, _, _) = make_mock_cluster_with_retained(
            2,
            REMOTE_ARENA_THP_BYTES,
            &[(base_addr, 4096, 0, false), (base_addr + 4096, 4096, 1, false)],
            Vec::new(),
            Vec::new(),
            None,
        )?;
        assert!(
            eng9.device_id_for_range(DeviceRange { addr: base_addr, bytes: 8192 }).is_err(),
            "cross-GPU DeviceRange must be rejected fail-closed"
        );

        // 10. `build_shared_kv_tier_runtime_for_library` rejects `Spark` when PrefixCache has no RemoteArenaCopyEngine.
        let mut cache_no_remote: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            base_layout,
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let spark_args = make_prefix_args(4, KvTierModeArg::Spark);
        let err10 = build_shared_kv_tier_runtime_for_library(
            &spark_args, &library, &family, &mut cache_no_remote, None,
        ).err().expect("missing RemoteArenaCopyEngine must fail closed");
        assert!(format!("{err10:#}").contains("RemoteArenaCopyEngine"), "{err10:#}");
        Ok(())
    })?;

    assert_eq!(
        uw_count.load(Ordering::SeqCst),
        0,
        "fail-closed refusals and KV_TIER=off must emit ZERO [UNQUALIFIED_WORK] warnings"
    );
    Ok(())
}

/// Review #5418 Finding 1 regression: `PrefixFamilyPageMapper::from_family_with_devices` must
/// validate per-segment GPU ownership on EVERY physical page (including interior pages outside
/// `{0, 1, N-2, N-1}`) for both Uniform and Parity layouts so an interior segment owned by a
/// different GPU cannot silently emit store/fetch requests with the wrong `device_id`/token.
#[test]
fn prefix_family_page_mapper_rejects_interior_page_gpu_mismatch() -> anyhow::Result<()> {
    use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;

    struct LinearMockFamily {
        layout: FamilyLayout,
        even_base: u64,
        odd_base: u64,
        seg_bytes: usize,
    }
    impl PrefixFamily<()> for LinearMockFamily {
        type Placement = ServingPlacement;
        fn layout(&self) -> FamilyLayout { self.layout }
        fn kv_tier_spec(&self) -> cuteafd_core::prefix::FamilyKvTierSpec {
            cuteafd_core::prefix::FamilyKvTierSpec::supported_spark_and_host_ddr5(
                "mock_linear",
                cuteafd_core::prefix::KvTierPageKind::StandardPagedKv,
                PAGE_ROWS as u16,
                self.layout.page_owners == PageOwners::Parity,
                false,
            )
        }
        fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] { &p.pages }
        fn commit_point(&self, p: &ServingPlacement) -> usize { p.len }
        fn capture(&self, _: MarkSlot, _: &ServingPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, p: &mut ServingPlacement, len: usize) -> Result<(), BoxError> {
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_device(&self, page: u32) -> Option<u8> {
            (self.layout.page_owners == PageOwners::Parity).then_some((page & 1) as u8)
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            if self.layout.page_owners == PageOwners::Parity {
                let base = if page & 1 == 0 { self.even_base } else { self.odd_base };
                let local = (page >> 1) as u64;
                vec![DeviceRange {
                    addr: base + local * self.seg_bytes as u64,
                    bytes: self.seg_bytes,
                }]
            } else {
                vec![DeviceRange {
                    addr: self.even_base + (page as u64) * self.seg_bytes as u64,
                    bytes: self.seg_bytes,
                }]
            }
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    let seg_bytes = 4096usize;
    let base0 = 0x4000_0000u64;
    let base1 = 0x5000_0000u64;

    // 1. Uniform 6-page layout (pages 0..6; pages 2 and 3 are strictly interior outside {0,1,4,5}).
    //    Register [0..2] on GPU 0, interior page [2] on GPU 1, and [3..6] on GPU 0 inside a real
    //    RemoteArenaCopyEngine so address linearity holds yet interior page 2 crosses GPUs.
    let uniform_family = LinearMockFamily {
        layout: FamilyLayout {
            open_page: OpenPageRows::NoBmsPages,
            page_rows: PAGE_ROWS,
            pages: 6,
            page_bytes: seg_bytes,
            mark_bytes: 0,
            draft_bytes: 0,
            draft_page_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: PageOwners::Uniform,
        },
        even_base: base0,
        odd_base: base1,
        seg_bytes,
    };
    let (engine_bad, _, _) = make_mock_cluster_with_retained(
        2,
        REMOTE_ARENA_THP_BYTES,
        &[
            (base0, 2 * seg_bytes, 0, false),
            (base0 + (2 * seg_bytes) as u64, seg_bytes, 1, false),
            (base0 + (3 * seg_bytes) as u64, 3 * seg_bytes, 0, false),
        ],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    let err_uniform = PrefixFamilyPageMapper::from_family_with_devices(&uniform_family, |r| {
        engine_bad
            .device_id_for_range(r)
            .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
    })
    .err()
    .expect("interior page 2 GPU ownership mismatch on Uniform layout must fail closed");
    assert!(
        matches!(&err_uniform, KvPagingError::InvalidConfig(msg)
            if msg.contains("page 2") && msg.contains("GPU ownership 1") && msg.contains("template GPU 0")),
        "unexpected Uniform interior-page error: {err_uniform:?}"
    );

    // Same 6-page Uniform layout succeeds when all 6 pages reside on GPU 0.
    let (engine_ok, _, _) = make_mock_cluster_with_retained(
        2,
        REMOTE_ARENA_THP_BYTES,
        &[(base0, 6 * seg_bytes, 0, false)],
        Vec::new(),
        Vec::new(),
        None,
    )?;
    let ok_uniform = PrefixFamilyPageMapper::from_family_with_devices(&uniform_family, |r| {
        engine_ok
            .device_id_for_range(r)
            .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
    })?;
    assert_eq!(ok_uniform.device_ids(), &[0]);

    // 2. Parity 8-page layout (pages 0..8; pages 2..=5 are strictly interior outside {0,1,6,7}).
    //    Even pages 0, 2, 6 live on GPU 0, odd pages 1, 3, 5, 7 live on GPU 1, while interior even
    //    page 4 (local=2) lives on GPU 1.
    let parity_family = LinearMockFamily {
        layout: FamilyLayout {
            open_page: OpenPageRows::NoBmsPages,
            page_rows: PAGE_ROWS,
            pages: 8,
            page_bytes: seg_bytes,
            mark_bytes: 0,
            draft_bytes: 0,
            draft_page_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: PageOwners::Parity,
        },
        even_base: base0,
        odd_base: base1,
        seg_bytes,
    };
    let interior_even_addr = base0 + (2 * seg_bytes) as u64;
    let err_parity = PrefixFamilyPageMapper::from_family_with_devices(&parity_family, |r| {
        if r.addr == interior_even_addr {
            Ok(1)
        } else if r.addr >= base1 {
            Ok(1)
        } else {
            Ok(0)
        }
    })
    .err()
    .expect("interior even page 4 GPU ownership mismatch on Parity layout must fail closed");
    assert!(
        matches!(&err_parity, KvPagingError::InvalidConfig(msg)
            if msg.contains("page 4") && msg.contains("GPU ownership 1") && msg.contains("template GPU 0")),
        "unexpected Parity interior-page error: {err_parity:?}"
    );

    // Same 8-page Parity layout succeeds when all even pages are GPU 0 and all odd pages are GPU 1.
    let ok_parity = PrefixFamilyPageMapper::from_family_with_devices(&parity_family, |r| {
        Ok(if r.addr >= base1 { 1 } else { 0 })
    })?;
    assert_eq!(ok_parity.device_ids(), &[0, 1]);

    Ok(())
}

/// Review #5492 Findings 1 & 2: when a vaulted KV restore is in flight while `active`,
/// `prefilling`, and `stalled` are all zero, `scheduler::schedule` MUST pass `idle == false`
/// to `Backend::extend_stats` AND run `extend_stats` outside the `/v1/stats` mutex so readers
/// never block on family memory-ledger/CUDA queries.
#[test]
fn extend_stats_receives_idle_false_and_nonblocking_stats_lock_while_restore_is_in_flight()
-> anyhow::Result<()> {
    struct ExtendStatsProbeBackend<'a> {
        inner: KvTierServingBackend<'a>,
        stats: Arc<Mutex<serde_json::Value>>,
        restoring_calls: Arc<AtomicUsize>,
        restoring_idle_true_calls: Arc<AtomicUsize>,
        idle_true_after_restore: Arc<AtomicUsize>,
        lock_blocked_calls: Arc<AtomicUsize>,
    }

    impl<'a> Backend<'a> for ExtendStatsProbeBackend<'a> {
        type Placement = ServingPlacement;
        type Draft = NoopDraft;
        type History = ();
        type Coordinates = ();
        type Encoder = crate::shared::qwen::Encoder;
        type Meta = ();
        type Prefix = SimulatedKvFamily;

        fn geometry(&self) -> Geometry {
            self.inner.geometry()
        }
        fn extend_stats(&self, snapshot: &mut serde_json::Value, idle: bool) {
            if self.stats.try_lock().is_err() {
                self.lock_blocked_calls.fetch_add(1, Ordering::SeqCst);
            }
            let restoring = snapshot["kv_tier"]["restoring_conversations"]
                .as_u64()
                .unwrap_or(0);
            let active = snapshot["active"].as_u64().unwrap_or(0);
            let prefilling = snapshot["prefilling"].as_u64().unwrap_or(0);
            let stalled = snapshot["kv_reserve"]["stalled"].as_u64().unwrap_or(0);
            if restoring > 0 && active == 0 && prefilling == 0 && stalled == 0 {
                self.restoring_calls.fetch_add(1, Ordering::SeqCst);
                if idle {
                    self.restoring_idle_true_calls.fetch_add(1, Ordering::SeqCst);
                }
            }
            if restoring == 0 && idle {
                self.idle_true_after_restore.fetch_add(1, Ordering::SeqCst);
            }
        }
        fn library(&self) -> &'a NativeLibrary {
            self.inner.library()
        }
        fn profile(&self) -> &RefCell<[f64; 2]> {
            self.inner.profile()
        }
        fn prefix_cache(
            &self,
            args: &PrefixArgs,
            lanes: usize,
        ) -> anyhow::Result<(SimulatedKvFamily, PrefixCache<HostCopyEngine<'a>, ()>)> {
            self.inner.prefix_cache(args, lanes)
        }
        fn build_kv_tier_runtime(
            &self,
            args: &PrefixArgs,
            family: &SimulatedKvFamily,
            cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        ) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, ()>>> {
            self.inner.build_kv_tier_runtime(args, family, cache)
        }
        fn prepare(
            &self,
            job: NativeRequest,
            tokens: Vec<u32>,
        ) -> anyhow::Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
            self.inner.prepare(job, tokens)
        }
        fn probe_features(
            &self,
            prompt: &Prompt,
            media: &mut RequestMedia,
            cache: &mut cuteafd_engine::media::EmbeddingCache,
            snapshot: &Path,
        ) -> anyhow::Result<()> {
            self.inner.probe_features(prompt, media, cache, snapshot)
        }
        fn coordinates(
            &self,
            tokens: &[u32],
            job: &NativeRequest,
            media: &RequestMedia,
        ) -> anyhow::Result<()> {
            self.inner.coordinates(tokens, job, media)
        }
        fn placement(&self, pages: Vec<u32>, slot: i32) -> ServingPlacement {
            self.inner.placement(pages, slot)
        }
        fn bind_request(
            &self,
            placement: &mut ServingPlacement,
            coords: (),
            media: RequestMedia,
            tokens: &[u32],
            resume: usize,
        ) -> anyhow::Result<()> {
            self.inner.bind_request(placement, coords, media, tokens, resume)
        }
        fn history(&self, placement: &ServingPlacement) {
            self.inner.history(placement)
        }
        fn require_live(&self) -> anyhow::Result<()> {
            self.inner.require_live()
        }
        fn prefill_device(
            &self,
            placement: &mut ServingPlacement,
            tokens: &[u32],
            logit_rows: usize,
            pool: &RefPagePool,
        ) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.prefill_device(placement, tokens, logit_rows, pool)
        }
        fn verify_device(
            &self,
            sequences: &mut [(&mut ServingPlacement, &[u32])],
            speculative: bool,
            pool: &RefPagePool,
        ) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.verify_device(sequences, speculative, pool)
        }
        fn score_device(
            &self,
            sequences: &mut [(&mut ServingPlacement, &[u32])],
            pool: &RefPagePool,
        ) -> anyhow::Result<Option<DeviceLogits>> {
            self.inner.score_device(sequences, pool)
        }
        fn verify_bucket_rows(&self, rows: usize, speculative: bool) -> usize {
            self.inner.verify_bucket_rows(rows, speculative)
        }
        fn verify_attention_trace(
            &self,
            contexts: &[Vec<usize>],
            rows: usize,
        ) -> crate::shared::speculation_trace::Deferred {
            self.inner.verify_attention_trace(contexts, rows)
        }
        fn prefill_draft(
            &self,
            placement: &ServingPlacement,
            start: usize,
            chunk: &[u32],
            next: Option<u32>,
            draft: &mut NoopDraft,
        ) -> anyhow::Result<()> {
            self.inner.prefill_draft(placement, start, chunk, next, draft)
        }
        fn draft(
            &self,
            sequences: &mut [DraftSeq<'_, ServingPlacement, NoopDraft>],
            timing: &mut DraftTiming,
            selector: &mut TokenSelector<'_>,
        ) -> anyhow::Result<Vec<Vec<u32>>> {
            self.inner.draft(sequences, timing, selector)
        }
        fn accept(
            &self,
            verified: &mut [Verified<'_, ServingPlacement, NoopDraft, ()>],
            speculative: bool,
        ) -> anyhow::Result<()> {
            self.inner.accept(verified, speculative)
        }
    }

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device { library: &library, id: 0 };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(device, 8 * TEST_VOCAB * 4, Tag::workspace("test/kv-idle-head"))?;
    let dir = exact_byte_tokenizer();

    let pool_pages = 5;
    let dev_mem = Arc::new(Mutex::new(vec![0u8; pool_pages * PAGE_STRIDE]));
    let layouts = [
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
        KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
    ];
    let ddr5 = SharedHostDdr5Vault::new(HostDdr5Vault::new(
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?);
    let ddr5_ctrl = ddr5.shared();
    let ddr5_cell = RefCell::new(Some(ddr5));
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let restoring_calls = Arc::new(AtomicUsize::new(0));
    let restoring_idle_true_calls = Arc::new(AtomicUsize::new(0));
    let idle_true_after_restore = Arc::new(AtomicUsize::new(0));
    let lock_blocked_calls = Arc::new(AtomicUsize::new(0));

    let backend = ExtendStatsProbeBackend {
        inner: KvTierServingBackend {
            library: &library,
            head: head.buffer,
            stream: stream.raw,
            pool_pages,
            max_context: 320,
            slots: 2,
            device_mem: TestDeviceMem::Vec(Arc::clone(&dev_mem)),
            profile: RefCell::new([0.0; 2]),
            runtime_builder: Box::new(move |_, _, _| {
                let vault = ddr5_cell.borrow_mut().take().expect("single ddr5");
                let wake = WakeSignal::new();
                let sched_wake = Arc::new(tokio::sync::Notify::new());
                let pending = Arc::new(AtomicBool::new(false));
                let part = vault.progress_participant("ddr5-idle-probe", Arc::clone(&sched_wake));
                let driver = ProgressDriverHandle::spawn_with_shutdown_timeout(
                    wake.clone(),
                    vec![Box::new(part)],
                    HostWait::Block,
                    Duration::from_millis(5),
                    Duration::from_secs(2),
                )?;
                let runtime = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: 1,
                        max_evict_units_per_step: 4,
                    },
                    Box::new(vault),
                    None,
                    Box::new(DualBankMapper::new(0, 0)),
                    Some(driver),
                    wake,
                    sched_wake,
                    pending,
                )?;
                Ok(Some(runtime))
            }),
            build_calls: Arc::new(AtomicUsize::new(0)),
            verified_prefill_bytes: Arc::new(AtomicUsize::new(0)),
            verified_decode_bytes: Arc::new(AtomicUsize::new(0)),
            decode_steps: Arc::new(AtomicUsize::new(0)),
            on_decode_step: None,
        },
        stats: Arc::clone(&stats),
        restoring_calls: Arc::clone(&restoring_calls),
        restoring_idle_true_calls: Arc::clone(&restoring_idle_true_calls),
        idle_true_after_restore: Arc::clone(&idle_true_after_restore),
        lock_blocked_calls: Arc::clone(&lock_blocked_calls),
    };

    let (tx, rx) = mpsc::channel(8);
    let prefix = make_prefix_args(8, KvTierModeArg::HostDdr5);
    let prompt_a = make_prompt(61, 128);
    let prompt_b = make_prompt(62, 256);
    let prompt_c = make_prompt(65, 64);
    let prompt_a2 = format!("{prompt_a}{}", make_prompt(63, 8));

    std::thread::scope(|scope| {
        let mut rx = rx;
        let client = scope.spawn(move || {
            for p in [&prompt_a, &prompt_b, &prompt_c] {
                let (req, ev) = native_request(p, 1);
                tx.blocking_send(req).unwrap();
                let o = collect_request(ev);
                assert!(o.finished && o.error.is_none(), "{:?}", o.error);
            }
            // Wait past `PUBLISH_INTERVAL` (200 ms) while the scheduler is parked idle, then
            // delay the returning restore so the very next `while`-loop iteration publishes with
            // `in_flight_restores.len() == 1` and `active == 0 && prefilling == 0 && stalled == 0`.
            std::thread::sleep(Duration::from_millis(250));
            {
                let mut v = ddr5_ctrl.lock().unwrap();
                v.push_fault(HostVaultFault::DelayNextTicket {
                    vault_id: 0,
                    drives: 40,
                });
            }
            let (ra2, eva2) = native_request(&prompt_a2, 2);
            tx.blocking_send(ra2).unwrap();
            let o = collect_request(eva2);
            assert!(o.finished && o.error.is_none(), "{:?}", o.error);
            assert_eq!(o.prompt_cache_hit_tokens, 128);
            drop(tx);
        });
        let mut media = MediaAdmission::new(
            cuteafd_engine::media::EmbeddingCache::new(0),
            crate::shared::qwen::Encoder::Off,
            4,
        );
        let res = schedule(
            &backend,
            dir.path(),
            &mut rx,
            &stats,
            2,
            Drafts::None,
            Default::default(),
            Vec::new(),
            DecodeShareArgs { decode_share: 0.2 },
            &prefix,
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            Some(Arc::new(crate::shared::gpu_turn::GpuTurn::new())),
            || Ok(()),
        );
        drop(rx);
        client.join().unwrap();
        res.unwrap();
    });

    assert!(
        restoring_calls.load(Ordering::SeqCst) >= 1,
        "expected at least one publish while KV restore was in flight with zero active/prefill/stalled"
    );
    assert_eq!(
        restoring_idle_true_calls.load(Ordering::SeqCst),
        0,
        "extend_stats must NEVER receive idle=true while a KV restore is in flight"
    );
    assert_eq!(
        lock_blocked_calls.load(Ordering::SeqCst),
        0,
        "stats mutex must NEVER be held while extend_stats runs"
    );
    assert!(
        idle_true_after_restore.load(Ordering::SeqCst) >= 1,
        "scheduler must still pass idle=true once restores and requests finish"
    );
    Ok(())
}

// =================================================================================================
// `#1521` PR 7: Vaulted Positional-Mark Side-Payload Tests (byte-identical KV + marks + BMS
// `OpenPageRows::CarriedByMark`, host budget cap + LRU drop + no-jam, fail-closed half-restore
// isolation & quarantine, and real `CudaCopyEngine` HostDdr5 / Spark / SparkDdr5 factory wiring).
// =================================================================================================

mod mark_side_payload_tests {
    use super::*;
    use crate::shared::kv_paging::marks::{
        partition_host_budget_with_marks, InMemoryMarkSideVault, MarkVaultFault,
    };
    use crate::shared::kv_paging::vault::HostDdr5Vault;
    use cuteafd_core::prefix::{FamilyKvTierSpec as CoreSpec, KvTierPageKind};
    use cuteafd_core::remote_arena::{DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_THP_BYTES};
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};

    const MARK_BYTES: usize = 512;
    const KV_BASE: u64 = 0;
    const MARK_BASE: u64 = 0x3000_0000;

    /// Pure-CPU simulated mark-bearing family modeling both GLM-5.4 (looped-window + optional BMS
    /// `CarriedByMark` open-page rows) and NemoChonk (GDP recurrent + optional BMS open-page rows).
    struct MarkSimFamily {
        layout: FamilyLayout,
        kv_mem: Arc<Mutex<Vec<u8>>>,
        mark_arena_mem: Arc<Mutex<Vec<u8>>>,
        /// Per-slot active live mark state on GPU (copied into/out of `mark_arena_mem` on
        /// `capture` / `restore`).
        live_slot_marks: Arc<Mutex<Vec<Vec<u8>>>>,
        open_page: OpenPageRows,
        fail_next_restore: Arc<AtomicBool>,
    }

    impl MarkSimFamily {
        fn new(pages: usize, mark_slots: usize, active_slots: usize, open_page: OpenPageRows) -> Self {
            Self {
                layout: FamilyLayout {
                    open_page,
                    page_rows: PAGE_ROWS,
                    pages,
                    page_bytes: LATENT_PAGE_BYTES,
                    mark_bytes: MARK_BYTES,
                    draft_bytes: 0,
                    draft_page_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Uniform,
                },
                kv_mem: Arc::new(Mutex::new(vec![0u8; pages * LATENT_PAGE_BYTES])),
                mark_arena_mem: Arc::new(Mutex::new(vec![0u8; mark_slots * MARK_BYTES])),
                live_slot_marks: Arc::new(Mutex::new(vec![vec![0u8; MARK_BYTES]; active_slots])),
                open_page,
                fail_next_restore: Arc::new(AtomicBool::new(false)),
            }
        }

        fn write_live_snapshot(&self, slot: usize, pages: &[u32], tokens: &[u32]) {
            let mut kv = self.kv_mem.lock().unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let p = pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = p * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                kv[off..off + LATENT_ROW_BYTES].copy_from_slice(&expected_latent_row(tok, pos));
            }
            // Write distinct deterministic positional mark bytes (+ BMS open-page marker if CarriedByMark).
            let mut live = self.live_slot_marks.lock().unwrap();
            let mark = &mut live[slot];
            for (i, b) in mark.iter_mut().enumerate() {
                let tok = tokens[i % tokens.len()];
                let bms_salt = if self.open_page == OpenPageRows::CarriedByMark { 0xA7 } else { 0x33 };
                *b = ((tok as usize)
                    .wrapping_mul(29)
                    .wrapping_add(tokens.len().wrapping_mul(17))
                    .wrapping_add(i.wrapping_mul(13))
                    .wrapping_add(bms_salt)) as u8;
            }
        }

        fn expected_mark(&self, tokens: &[u32]) -> Vec<u8> {
            let bms_salt = if self.open_page == OpenPageRows::CarriedByMark { 0xA7 } else { 0x33 };
            (0..MARK_BYTES)
                .map(|i| {
                    let tok = tokens[i % tokens.len()];
                    ((tok as usize)
                        .wrapping_mul(29)
                        .wrapping_add(tokens.len().wrapping_mul(17))
                        .wrapping_add(i.wrapping_mul(13))
                        .wrapping_add(bms_salt)) as u8
                })
                .collect()
        }

        fn poison_all_gpu_memory(&self) {
            self.kv_mem.lock().unwrap().fill(0xDD);
            self.mark_arena_mem.lock().unwrap().fill(0xEE);
            for slot in self.live_slot_marks.lock().unwrap().iter_mut() {
                slot.fill(0xCC);
            }
        }

        fn make_mark_vault(&self, budget_bytes: u64) -> Result<InMemoryMarkSideVault, KvPagingError> {
            let mem_r = Arc::clone(&self.mark_arena_mem);
            let mem_w = Arc::clone(&self.mark_arena_mem);
            InMemoryMarkSideVault::new(
                MARK_BYTES,
                budget_bytes,
                move |range| {
                    let off = (range.addr - MARK_BASE) as usize;
                    let g = mem_r.lock().unwrap();
                    Ok(g[off..off + range.bytes].to_vec())
                },
                move |range, data| {
                    let off = (range.addr - MARK_BASE) as usize;
                    let mut g = mem_w.lock().unwrap();
                    g[off..off + range.bytes].copy_from_slice(data);
                    Ok(())
                },
            )
        }

        fn make_kv_vault(&self, slots: u32) -> HostDdr5Vault {
            let page = plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64);
            let layout = KvVaultLayout::new(u64::from(slots), 1, page, 1).unwrap();
            HostDdr5Vault::new(&[layout], true, Some(Arc::clone(&self.kv_mem))).unwrap()
        }
    }

    impl PrefixFamily<()> for MarkSimFamily {
        type Placement = ServingPlacement;

        fn layout(&self) -> FamilyLayout {
            self.layout
        }
        fn kv_tier_spec(&self) -> CoreSpec {
            CoreSpec::supported_with_marks_spark_and_host_ddr5(
                "glm54",
                KvTierPageKind::MlaHybridWithMarks,
                PAGE_ROWS as u16,
                self.layout.page_owners == PageOwners::Parity,
                false,
            )
        }
        fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] {
            &p.pages
        }
        fn commit_point(&self, p: &ServingPlacement) -> usize {
            p.len
        }
        fn capture(&self, mark: MarkSlot, p: &ServingPlacement, len: usize) -> Result<(), BoxError> {
            if len != p.len {
                return Err("exact frontier required".into());
            }
            let live = self.live_slot_marks.lock().unwrap();
            let mut arena = self.mark_arena_mem.lock().unwrap();
            let off = mark.0 as usize * MARK_BYTES;
            arena[off..off + MARK_BYTES].copy_from_slice(&live[p.slot as usize]);
            Ok(())
        }
        fn restore(
            &self,
            mark: Option<MarkSlot>,
            p: &mut ServingPlacement,
            len: usize,
        ) -> Result<(), BoxError> {
            if self.fail_next_restore.swap(false, Ordering::SeqCst) {
                return Err("injected GPU family restore error".into());
            }
            let slot = mark.ok_or("mark-bearing restore requires MarkSlot")?;
            let arena = self.mark_arena_mem.lock().unwrap();
            let mut live = self.live_slot_marks.lock().unwrap();
            let off = slot.0 as usize * MARK_BYTES;
            live[p.slot as usize].copy_from_slice(&arena[off..off + MARK_BYTES]);
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
            let src = copy.from as usize * LATENT_PAGE_BYTES;
            let dst = copy.to as usize * LATENT_PAGE_BYTES;
            let bytes = copy.rows * LATENT_ROW_BYTES;
            let mut kv = self.kv_mem.lock().unwrap();
            let tmp = kv[src..src + bytes].to_vec();
            kv[dst..dst + bytes].copy_from_slice(&tmp);
            Ok(())
        }
        fn drain(&self) -> Result<(), BoxError> {
            Ok(())
        }
        fn page_device(&self, page: u32) -> Option<u8> {
            (self.layout.page_owners == PageOwners::Parity).then_some((page & 1) as u8)
        }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
            vec![DeviceRange {
                addr: KV_BASE + (page as u64) * (LATENT_PAGE_BYTES as u64),
                bytes: LATENT_PAGE_BYTES,
            }]
        }
        fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
            vec![DeviceRange {
                addr: MARK_BASE + (mark.0 as u64) * (MARK_BYTES as u64),
                bytes: MARK_BYTES,
            }]
        }
    }

    fn build_mark_runtime(
        family: &MarkSimFamily,
        kv_slots: u32,
        mark_vault: InMemoryMarkSideVault,
    ) -> KvTierRuntime<'static, HostCopyEngine<'static>, ()> {
        let mapper = PrefixFamilyPageMapper::from_family(family).unwrap();
        let kv_vault = family.make_kv_vault(kv_slots);
        KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 4,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap()
        .with_mark_vault(Box::new(mark_vault))
    }

    fn exact_restore_plan(
        cache: &PrefixCache<HostCopyEngine<'_>, ()>,
        resume: usize,
        target_end: usize,
    ) -> RestorePlan {
        RestorePlan::under(
            cache.layout().reuse(),
            RestoreCandidate {
                common: resume,
                snapshot_end: resume,
                target_end,
                resume,
                media: &[],
                saved_media: &[],
            },
        )
    }

    fn extend_query(tokens: &[u32]) -> Vec<u32> {
        let mut q = tokens.to_vec();
        q.push(9999);
        q
    }

    #[test]
    fn mark_bearing_vault_roundtrip_byte_identical_non_aligned_and_bms_carried_by_mark()
    -> anyhow::Result<()> {
        for (open_page, frontier_len) in [
            (OpenPageRows::NoBmsPages, 150usize),    // 2 full pages + 22-row partial tail page!
            (OpenPageRows::NoBmsPages, 128usize),    // exact 2-page boundary
            (OpenPageRows::CarriedByMark, 150usize), // BMS open-page rows carried in mark + partial tail!
        ] {
            let pages = 6;
            let mark_slots = 2;
            let family = MarkSimFamily::new(pages, mark_slots, 4, open_page);
            let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
                family.layout(),
                PrefixConfig {
                    entries: 4,
                    mark_slots,
                    keep_logits: true,
                    min_tokens: 64,
                },
                None,
            )?;
            let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
            let mut rt = build_mark_runtime(&family, 16, mark_vault);

            // Capture snapshot at `frontier_len` with exact logits + deterministic KV + positional mark.
            let tokens: Vec<u32> = (0..frontier_len as u32).map(|i| 100 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            let cold_logits = vec![1.25f32, -0.5, 3.75, 0.125];
            assert!(cache.capture(
                &family,
                SnapshotKind::Turn,
                &tokens,
                &p,
                After::from_logits(&cold_logits, true),
            )?);
            cache.release(&family, &p.pages)?;
            assert_eq!(cache.mark_arena_free(), mark_slots - 1);

            // Pressure-evict into KV vault + host MarkSideVault.
            let evict_res = rt.ensure_free_pages(&mut cache, &family, pages, None)?;
            assert_eq!(evict_res, EvictStepResult::Sufficient);
            assert_eq!(cache.pool().free(), pages);
            assert_eq!(cache.mark_arena_free(), mark_slots);
            let ms = rt.mark_vault_stats().expect("mark stats present");
            assert_eq!((ms.used_slots, ms.used_bytes, ms.captures), (1, MARK_BYTES as u64, 1));
            assert!(rt.stats_json().get("marks").is_some());

            // Poison EVERY byte of GPU KV memory, GPU mark arena, and live slot mark buffers!
            family.poison_all_gpu_memory();

            // Match vaulted snapshot at exact `frontier_len` (no truncation to 128!).
            let matched = rt
                .match_vaulted_prefix(&tokens, &[], true, &family.record_format(), None)
                .expect("exact mark-bearing vaulted hit");
            assert_eq!(matched.resume, frontier_len);
            assert!(matched.exact_whole_prompt);
            assert_eq!(matched.units, frontier_len.div_ceil(PAGE_ROWS));

            // Admit and step non-blocking restore to `Ready`.
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
            let lease = reserve.lease(tokens.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                ..
            } = rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                matched.snapshot_id,
                |ps| ServingPlacement {
                    len: 0,
                    slot: 1,
                    pages: ps,
                    verified_tokens: Vec::new(),
                },
            )?
            else {
                panic!("expected admitted restore");
            };

            let mut ready = None;
            for _ in 0..8 {
                let rep = rt.poll_and_step(&mut cache, &family)?;
                if let Some(c) = rep.completions.into_iter().next() {
                    ready = Some(c);
                    break;
                }
            }
            let Some(RestoreCompletion::Ready {
                conversation_id: done_id,
                resume,
                meta,
                ..
            }) = ready
            else {
                panic!("expected Ready completion");
            };
            assert_eq!((done_id, resume), (conversation_id, frontier_len));
            let meta_ref = meta.as_ref().expect("metadata preserved");
            assert_eq!(
                meta_ref.after.logits.as_deref(),
                Some(cold_logits.as_slice()),
                "exact frontier logits must be preserved byte-identically"
            );

            // Apply ready restore: restores GPU staging mark -> live slot 1 -> releases staging + host mark!
            let plan = exact_restore_plan(&cache, resume, tokens.len());
            let ctx = RestoreContext {
                native_tokens: &tokens,
                media: &[],
                approximate_from: None,
            };
            rt.apply_ready_restore(
                conversation_id,
                &mut cache,
                &family,
                &mut placement,
                meta.as_ref(),
                &plan,
                &ctx,
            )?;
            assert_eq!(placement.len, frontier_len);

            // Verify 100% BYTE-IDENTICAL KV pages (all `ceil(len/64)` pages, including partial tail rows!)
            let kv = family.kv_mem.lock().unwrap();
            for (pos, &tok) in tokens.iter().enumerate() {
                let pg = placement.pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = pg * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &kv[off..off + LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos),
                    "open_page={open_page:?} len={frontier_len} KV mismatch at row {pos}"
                );
            }
            drop(kv);

            // Verify 100% BYTE-IDENTICAL restored positional mark (+ BMS open-page state)!
            let live_mark = family.live_slot_marks.lock().unwrap()[1].clone();
            assert_eq!(
                live_mark,
                family.expected_mark(&tokens),
                "open_page={open_page:?} len={frontier_len} mark mismatch"
            );

            // Zero leak on BOTH host mark vault and GPU MarkArena!
            let ms_after = rt.mark_vault_stats().unwrap();
            assert_eq!(ms_after.used_slots, 0);
            assert_eq!(ms_after.used_bytes, 0);
            assert_eq!(ms_after.restores, 1);
            assert_eq!(ms_after.releases, 1);
            assert_eq!(cache.mark_arena_free(), mark_slots);

            cache.release(&family, &placement.pages)?;
            let sd = rt.shutdown(&mut cache, &family, Vec::new())?;
            assert_eq!(sd.released_vaulted_snapshots, 0);
        }
        Ok(())
    }

    #[test]
    fn shared_system_prompt_vaults_only_private_units_and_restores_exact_marks() -> anyhow::Result<()> {
        // Drop the anchor during the store, before admission, or after admission.
        for drop_at in ["store", "match", "replace", "fetch", "cancel", "parity", "pinned", "unproven", "pending"] {
            let mut family = MarkSimFamily::new(8, 3, 2, OpenPageRows::CarriedByMark);
            let need = if drop_at == "parity" {
                family.layout.page_owners = PageOwners::Parity;
                [3, 4]
            } else {
                [7, 0]
            };
            let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
                family.layout(),
                PrefixConfig {
                    entries: 1,
                    mark_slots: 3,
                    keep_logits: true,
                    min_tokens: 64,
                },
                None,
            )?;
            let mut rt = build_mark_runtime(&family, 5, family.make_mark_vault(4 * MARK_BYTES as u64)?);
            let tokens: Vec<_> = (100..100 + (6 * PAGE_ROWS - 7) as u32).collect();
            let build = |pages| ServingPlacement {
                len: 0,
                slot: 1,
                pages,
                verified_tokens: Vec::new(),
            };
            let mut p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), build)?
                .placement;
            p.slot = 0;
            p.len = PAGE_ROWS;
            family.write_live_snapshot(0, &p.pages, &tokens[..PAGE_ROWS]);
            assert!(cache.capture(
                &family,
                SnapshotKind::Prompt,
                &tokens[..PAGE_ROWS],
                &p,
                After::default()
            )?);
            let mut anchor = cache.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
            p.len = tokens.len();
            family.write_live_snapshot(0, &p.pages, &tokens);
            let logits = [1.25f32, -3.5];
            assert!(cache.capture(
                &family,
                SnapshotKind::Turn,
                &tokens,
                &p,
                After::from_logits(&logits, true)
            )?);
            cache.release(&family, &p.pages)?;
            let root = p.pages[0];
            assert_eq!((cache.pool().refs(root), cache.pool().free()), (2, 2));

            // Four transfers per step. No publication, early release or prefix copy.
            assert_eq!(
                rt.ensure_free_halves_step(&mut cache, &family, need, Some(anchor))?,
                EvictStepResult::InProgress
            );
            let active = rt.coordinator().active_eviction().unwrap();
            assert_eq!(active.moved_units.len(), 4);
            assert_eq!(active.moved_units[0].logical_unit_idx, 1);
            assert!(active.unit_frames.iter().all(|&(page, _)| page != root));
            assert_eq!(cache.pool().free(), 2);
            // Cache pressure cannot remove either side of an active store. An explicit
            // invalidation still has to roll back the store, tested below.
            assert!(!rt.bank_victim_is_unvaultable(&cache, SnapshotKind::Prompt));
            assert!(!cache.make_room(&family, 8, None)?);
            assert_eq!(cache.retained_bank_entries(SnapshotKind::Prompt), 1);
            let victim = active.entry_id;
            if drop_at == "store" {
                assert!(cache.evict_snapshot(&family, anchor)?);
                assert!(matches!(
                    rt.ensure_free_halves_step(&mut cache, &family, need, None)?,
                    EvictStepResult::RolledBack { .. }
                ));
                assert_eq!(rt.evict_store_failure_count(victim), 0, "missing anchor is a card race");
                assert!(rt.coordinator().vaulted_snapshots().is_empty());
                assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
                assert_eq!(cache.peek(&tokens, true), tokens.len());
                rt.shutdown(&mut cache, &family, Vec::new())?;
                continue;
            }
            assert_eq!(
                rt.ensure_free_halves_step(&mut cache, &family, need, Some(anchor))?,
                EvictStepResult::Sufficient
            );
            assert_eq!((cache.pool().refs(root), cache.pool().free()), (1, 7));
            let acc = rt.coordinator().accounting();
            assert_eq!(
                (
                    acc.hot_card_units,
                    acc.exclusive_vault_units,
                    acc.card_clean_drops
                ),
                (1, 5, 0)
            );
            let hit = rt
                .match_available_vaulted_prefix(Some(&cache), &tokens, &[], true, &family.record_format(), None)
                .unwrap();
            assert_eq!((hit.resume, hit.units), (tokens.len(), 5));
            if drop_at == "match" {
                assert!(cache.evict_snapshot(&family, anchor)?);
                assert!(rt
                    .match_available_vaulted_prefix(
                        Some(&cache),
                        &tokens,
                        &[],
                        true,
                        &family.record_format(),
                        None
                    )
                    .is_none());
            }
            if drop_at == "replace" {
                // A retry takes over the same complete page after lookup but before admission.
                let mut branch = tokens[..PAGE_ROWS].to_vec();
                branch.push(999);
                let fork = cache.admit(&family, &branch, branch.len(), false, build)?;
                assert_eq!(fork.resume, PAGE_ROWS);
                assert_eq!(fork.placement.pages[0], root);
                assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens[..PAGE_ROWS],
                    &fork.placement, After::default())?);
                cache.release(&family, &fork.placement.pages)?;
                let replacement = cache.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
                assert_ne!(replacement, anchor);
                anchor = replacement;
                let rebound = rt.match_available_vaulted_prefix(
                    Some(&cache), &tokens, &[], true, &family.record_format(), None,
                ).expect("replacement holds the original complete page");
                assert_eq!(rebound.snapshot_id, hit.snapshot_id);
            }
            // Destroy the released device bytes so success requires actual suffix transfers.
            for page in 0..8 {
                if page != root as usize {
                    family.kv_mem.lock().unwrap()[page * LATENT_PAGE_BYTES..(page + 1) * LATENT_PAGE_BYTES]
                        .fill(0xDD);
                }
            }
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
            let lease = reserve.lease(tokens.len(), 16, 1, 1024).unwrap();
            let outcome = rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                hit.snapshot_id,
                build,
            )?;
            if drop_at == "match" {
                assert!(matches!(outcome, BeginRestoreOutcome::SnapshotUnavailable));
                assert_eq!(cache.pool().free(), 8);
                assert_eq!(
                    rt.shutdown(&mut cache, &family, Vec::new())?
                        .released_vaulted_snapshots,
                    1
                );
                continue;
            }
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                card_pages,
            } = outcome
            else {
                panic!("expected admitted suffix restore")
            };
            assert_eq!(card_pages[0], root);
            let occupied = cache.pool().used();
            let acc = rt.coordinator().accounting();
            assert_eq!(acc.exclusive_vault_units, 5);
            assert_eq!(acc.hot_card_units, occupied - 5, "only the restored suffix overlaps");
            assert_eq!(acc.total_unique_tokens, (occupied * PAGE_ROWS) as u64);
            if drop_at == "parity" {
                assert!(card_pages.iter().enumerate().all(|(pos, &page)| pos % 2 == page as usize % 2));
            }
            if matches!(drop_at, "pinned" | "unproven" | "pending") {
                let frame = |page| (page, u64::from(cache.pool().generation(page)));
                let root_frame = frame(root);
                let suffix = frame(card_pages[1]);
                let event = rt.pin_gpu_step(0, vec![if drop_at == "pending" { suffix } else { root_frame }])?;
                if drop_at != "pending" {
                    rt.handle_tier_failure(&mut cache, &family, BackingTier::HostDdr5,
                        drop_at == "pinned", "injected tier failure", &[], &[]);
                }
                let outcome = rt.cancel_restore(conversation_id, 1, card_pages, &mut cache, &family)?;
                assert_eq!(cache.pool().refs(root), 1, "prefix release must not wait for suffix cleanup");
                assert!(!rt.coordinator().fences().is_quarantined(root_frame.0, root_frame.1));
                match drop_at {
                    "pinned" => {
                        assert!(matches!(outcome, CancelOutcome::DrainedClean));
                        assert_eq!(cache.pool().free(), 7);
                    }
                    "pending" => {
                        assert!(matches!(outcome, CancelOutcome::PendingCleanup { .. }));
                        assert_eq!(rt.coordinator().accounting(), acc, "cleanup still owns destinations");
                        rt.handle_tier_failure(&mut cache, &family, BackingTier::HostDdr5,
                            false, "lost transport during cleanup", &[], &[]);
                        assert!(rt.coordinator().fences().is_quarantined(suffix.0, suffix.1));
                    }
                    _ => {
                        let CancelOutcome::Quarantined { frames } = outcome else { panic!("expected quarantine") };
                        assert!(frames.contains(&suffix));
                        assert!(!frames.contains(&root_frame));
                    }
                }
                rt.retire_gpu_step(event);
                assert_eq!(cache.peek(&tokens, false), PAGE_ROWS);
                rt.shutdown(&mut cache, &family, Vec::new())?;
                continue;
            }
            assert_eq!(cache.pool().refs(root), 2);
            assert!(cache.evict_snapshot(&family, anchor)?);
            assert_eq!(cache.pool().refs(root), 1);
            assert!(rt.poll_and_step(&mut cache, &family)?.completions.is_empty());
            if drop_at == "cancel" {
                rt.cancel_restore(conversation_id, 1, card_pages, &mut cache, &family)?;
            } else {
                let mut report = rt.poll_and_step(&mut cache, &family)?;
                let Some(RestoreCompletion::Ready { resume, meta, .. }) = report.completions.pop() else {
                    panic!("expected ready suffix restore")
                };
                assert_eq!(resume, tokens.len());
                let ready = rt.coordinator().accounting();
                assert_eq!((ready.hot_card_units, ready.exclusive_vault_units), (occupied, 0));
                assert_eq!(ready.total_unique_tokens, acc.total_unique_tokens);
                assert_eq!(
                    meta.as_ref().unwrap().after.logits.as_deref(),
                    Some(logits.as_slice())
                );
                let plan = exact_restore_plan(&cache, resume, tokens.len());
                let ctx = RestoreContext {
                    native_tokens: &tokens,
                    media: &[],
                    approximate_from: None,
                };
                rt.apply_ready_restore(
                    conversation_id,
                    &mut cache,
                    &family,
                    &mut placement,
                    meta.as_ref(),
                    &plan,
                    &ctx,
                )?;
                assert_eq!(
                    family.live_slot_marks.lock().unwrap()[1],
                    family.expected_mark(&tokens)
                );
                let kv = family.kv_mem.lock().unwrap();
                for (pos, &tok) in tokens.iter().enumerate() {
                    let off = placement.pages[pos / PAGE_ROWS] as usize * LATENT_PAGE_BYTES
                        + (pos % PAGE_ROWS) * LATENT_ROW_BYTES;
                    assert_eq!(&kv[off..off + LATENT_ROW_BYTES], &expected_latent_row(tok, pos));
                }
                drop(kv);
                cache.release(&family, &card_pages)?;
            }
            assert_eq!(cache.pool().free(), 8);
            rt.shutdown(&mut cache, &family, Vec::new())?;
            assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        }
        Ok(())
    }

    #[test]
    fn shared_system_prompt_orphans_go_first_under_mark_and_kv_pressure() -> anyhow::Result<()> {
        for (kv_slots, mark_slots) in [(2, 3), (3, 2)] {
            let family = MarkSimFamily::new(8, 3, 2, OpenPageRows::NoBmsPages);
            let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
                family.layout(), PrefixConfig { entries: 4, mark_slots: 3, keep_logits: true, min_tokens: 64 },
                None,
            )?;
            let marks = family.make_mark_vault((mark_slots * MARK_BYTES) as u64)?;
            let mut rt = build_mark_runtime(&family, kv_slots, marks);
            let mut ids = Vec::new();
            for tag in [1, 2, 3] {
                let len = if tag == 2 { 128 } else { 64 };
                let tokens: Vec<_> = (0..len as u32).map(|i| 1000 * tag + i).collect();
                let mut p = cache.admit_cold(&family, len, len, |pages| ServingPlacement {
                    len: 64, slot: 0, pages, verified_tokens: Vec::new(),
                })?.placement;
                let mut anchor = None;
                if tag == 2 {
                    family.write_live_snapshot(0, &p.pages, &tokens[..64]);
                    assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens[..64], &p, After::default())?);
                    anchor = cache.oldest_entry_in_bank(SnapshotKind::Prompt, None);
                }
                p.len = len;
                family.write_live_snapshot(0, &p.pages, &tokens);
                assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
                cache.release(&family, &p.pages)?;
                assert_eq!(rt.ensure_free_pages(&mut cache, &family, 8 - usize::from(anchor.is_some()), anchor)?,
                    EvictStepResult::Sufficient);
                let hit = rt.match_available_vaulted_prefix(Some(&cache), &extend_query(&tokens),
                    &[], false, &family.record_format(), None).unwrap();
                ids.push(hit.snapshot_id);
                if let Some(id) = anchor {
                    assert!(cache.evict_snapshot(&family, id)?);
                }
            }
            let vault = rt.coordinator().vaulted_snapshots();
            assert!(vault.contains_key(&ids[0]) && vault.contains_key(&ids[2]));
            assert!(!vault.contains_key(&ids[1]), "orphan must precede older live snapshot");
            assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 2);
            rt.shutdown(&mut cache, &family, Vec::new())?;
        }
        Ok(())
    }

    #[test]
    fn mark_bearing_host_budget_cap_lru_drop_no_jam_and_leak_freedom() -> anyhow::Result<()> {
        // 1. Verify `partition_host_budget_with_marks` exact budget math and fail-closed floor.
        let (kv_b, mark_b) = partition_host_budget_with_marks(100_000, 4096, 512, 16)?;
        assert_eq!(kv_b + mark_b, 100_000);
        assert!(kv_b >= 4096 && mark_b >= 512 && mark_b % 512 == 0);
        assert!(partition_host_budget_with_marks(4096 + 511, 4096, 512, 4).is_err());

        // 2. Tight 2-slot host mark budget (1024 B) vs 16-slot KV vault: 3rd eviction hits
        //    `VaultFull { MARK_VAULT_ID }`, LRU-drops oldest vaulted snapshot from BOTH KV & mark
        //    vaults, and succeeds without leaking!
        let family = MarkSimFamily::new(8, 4, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 8, mark_slots: 4, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((2 * MARK_BYTES) as u64)?;
        let mut rt = build_mark_runtime(&family, 16, mark_vault);

        let capture_and_evict = |tag: u32,
                                 cache: &mut PrefixCache<HostCopyEngine<'static>, ()>,
                                 rt: &mut KvTierRuntime<'static, HostCopyEngine<'static>, ()>|
         -> anyhow::Result<Vec<u32>> {
            let tokens: Vec<u32> = (0..70u32).map(|i| tag * 1000 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            assert_eq!(rt.ensure_free_pages(cache, &family, 8, None)?, EvictStepResult::Sufficient);
            Ok(tokens)
        };

        let t1 = capture_and_evict(1, &mut cache, &mut rt)?;
        let t2 = capture_and_evict(2, &mut cache, &mut rt)?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 2);
        assert_eq!(rt.coordinator().vaulted_snapshots().len(), 2);

        // 3rd eviction exceeds 2-slot mark budget -> LRU drops t1 from BOTH vaults -> t2 & t3 live!
        let t3 = capture_and_evict(3, &mut cache, &mut rt)?;
        let ms = rt.mark_vault_stats().unwrap();
        assert_eq!(ms.used_slots, 2);
        assert_eq!(ms.used_bytes, (2 * MARK_BYTES) as u64);
        assert!(ms.budget_rejections >= 1);
        let q1 = extend_query(&t1);
        let q2 = extend_query(&t2);
        let q3 = extend_query(&t3);
        assert!(rt.match_vaulted_prefix(&q1, &[], false, &family.record_format(), None).is_none());
        // Exact-whole-prompt hit without saved `After` logits/greedy must fail closed (`None`).
        assert!(rt.match_vaulted_prefix(&t2, &[], false, &family.record_format(), None).is_none());
        let m2 = rt.match_vaulted_prefix(&q2, &[], false, &family.record_format(), None).unwrap();
        let m3 = rt.match_vaulted_prefix(&q3, &[], false, &family.record_format(), None).unwrap();

        // Pin BOTH t2 and t3 with active restores; evicting t4 when ALL mark-bearing snapshots
        // are pinned must cleanly drop t4 on card (zero jam, zero leak!).
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease2 = reserve.lease(q2.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted { conversation_id: c2, card_pages: pages2, .. } = rt
            .begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease2, None, false, m2.snapshot_id, |ps| {
                ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() }
            })?
        else {
            panic!("admit c2");
        };
        let lease3 = reserve.lease(q3.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted { conversation_id: c3, card_pages: pages3, .. } = rt
            .begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease3, None, false, m3.snapshot_id, |ps| {
                ServingPlacement { len: 0, slot: 2, pages: ps, verified_tokens: Vec::new() }
            })?
        else {
            panic!("admit c3");
        };

        // Capture t4 (using 2 of the remaining 4 pages) and ask for 4 free pages -> drops cleanly!
        let t4: Vec<u32> = (0..70u32).map(|i| 4000 + i).collect();
        let q4 = extend_query(&t4);
        let p4 = cache
            .admit_cold(&family, t4.len(), t4.len(), |ps| ServingPlacement {
                len: t4.len(),
                slot: 3,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(3, &p4.pages, &t4);
        assert!(cache.capture(&family, SnapshotKind::Prompt, &t4, &p4, After::default())?);
        cache.release(&family, &p4.pages)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, 4, None)?, EvictStepResult::Sufficient);
        assert!(rt.match_vaulted_prefix(&q4, &[], false, &family.record_format(), None).is_none());

        // Cancel c2 (keeps t2 vaulted with its mark intact!), drive c3 to Ready and discard on disconnect!
        rt.cancel_restore(c2, 1, pages2, &mut cache, &family)?;
        assert!(rt.match_vaulted_prefix(&q2, &[], false, &family.record_format(), None).is_some());
        let mut c3_ready = false;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if rep.completions.iter().any(|c| matches!(c, RestoreCompletion::Ready { conversation_id, .. } if *conversation_id == c3)) {
                c3_ready = true;
                break;
            }
        }
        assert!(c3_ready);
        rt.discard_ready_restore_mark(c3);
        cache.release(&family, &pages3)?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 1, "only vaulted t2 mark remains");

        // Shutdown releases ALL remaining vaulted marks -> 0 leaked mark slots / bytes!
        let sd = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(sd.released_vaulted_snapshots, 1);
        let final_ms = rt.mark_vault_stats().unwrap();
        assert_eq!((final_ms.used_slots, final_ms.used_bytes), (0, 0));
        assert_eq!(cache.mark_arena_free(), 4);
        Ok(())
    }

    #[test]
    fn mark_bearing_fail_closed_half_restore_isolation_and_quarantine() -> anyhow::Result<()> {
        let mark_slots = 2;
        let family = MarkSimFamily::new(6, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let fault = mark_vault.fault_handle();
        let mut rt = build_mark_runtime(&family, 16, mark_vault);

        let vault_and_ready = |tag: u32,
                               cache: &mut PrefixCache<HostCopyEngine<'static>, ()>,
                               rt: &mut KvTierRuntime<'static, HostCopyEngine<'static>, ()>|
         -> anyhow::Result<(u64, ServingPlacement, Option<VaultedSnapshotMeta<()>>, Vec<u32>)> {
            let tokens: Vec<u32> = (0..75u32).map(|i| tag * 100 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            assert_eq!(rt.ensure_free_pages(cache, &family, 6, None)?, EvictStepResult::Sufficient);
            let query = extend_query(&tokens);
            let m = rt.match_vaulted_prefix(&query, &[], false, &family.record_format(), None).unwrap();
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
            let lease = reserve.lease(query.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted { conversation_id, placement, .. } = rt
                .begin_vaulted_restore(cache, &family, &mut reserve, &[], &lease, None, false, m.snapshot_id, |ps| {
                    ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() }
                })?
            else {
                panic!("admit");
            };
            for _ in 0..8 {
                let rep = rt.poll_and_step(cache, &family)?;
                for c in rep.completions {
                    if let RestoreCompletion::Ready { meta, .. } = c {
                        return Ok((conversation_id, placement, meta, query));
                    }
                }
            }
            panic!("never reached Ready")
        };

        // Case 1: Quiescent mark H2D restore fault -> fails closed, releases BOTH host mark & GPU staging slot!
        let (c1, mut p1, m1, q1) = vault_and_ready(1, &mut cache, &mut rt)?;
        *fault.lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
            quiescent: true,
            reason: "quiescent H2D error".into(),
        });
        let plan1 = exact_restore_plan(&cache, q1.len() - 1, q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        let err1 = rt
            .apply_ready_restore(c1, &mut cache, &family, &mut p1, m1.as_ref(), &plan1, &ctx1)
            .unwrap_err();
        assert!(err1.to_string().contains("quiescent H2D error"), "{err1}");
        assert_eq!(p1.len, 0, "half-restored placement must never advance frontier");
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0, "quiescent fault releases host mark");
        assert_eq!(cache.mark_arena_free(), mark_slots, "quiescent fault releases GPU staging mark");
        cache.release(&family, &p1.pages)?;

        // Case 2: Family GPU `restore` failure AFTER H2D mark copy -> fails closed, zero frontier advance, zero leak!
        let (c1b, mut p1b, m1b, q1b) = vault_and_ready(2, &mut cache, &mut rt)?;
        family.fail_next_restore.store(true, Ordering::SeqCst);
        let plan1b = exact_restore_plan(&cache, q1b.len() - 1, q1b.len());
        let ctx1b = RestoreContext { native_tokens: &q1b, media: &[], approximate_from: None };
        let err1b = rt
            .apply_ready_restore(c1b, &mut cache, &family, &mut p1b, m1b.as_ref(), &plan1b, &ctx1b)
            .unwrap_err();
        assert!(err1b.to_string().contains("injected GPU family restore error"), "{err1b}");
        assert_eq!(p1b.len, 0, "family restore failure must never publish half-restored frontier");
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0, "host mark released cleanly");
        assert_eq!(cache.mark_arena_free(), mark_slots, "GPU staging mark released cleanly");
        cache.release(&family, &p1b.pages)?;

        // Case 3: Non-quiescent mark H2D restore fault -> fails closed AND quarantines BOTH GPU staging slot & host mark slot!
        let (c2, mut p2, m2, q2) = vault_and_ready(3, &mut cache, &mut rt)?;
        *fault.lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
            quiescent: false,
            reason: "unproven H2D DMA hang".into(),
        });
        let plan2 = exact_restore_plan(&cache, q2.len() - 1, q2.len());
        let ctx2 = RestoreContext { native_tokens: &q2, media: &[], approximate_from: None };
        let err2 = rt
            .apply_ready_restore(c2, &mut cache, &family, &mut p2, m2.as_ref(), &plan2, &ctx2)
            .unwrap_err();
        assert!(err2.to_string().contains("unproven H2D DMA hang"), "{err2}");
        assert_eq!(p2.len, 0, "non-quiescent fault must never publish half-restored frontier");
        assert_eq!(cache.stats().quarantined, 1, "GPU staging MarkSlot must be permanently quarantined");
        assert_eq!(cache.mark_arena_free(), mark_slots - 1);
        let ms2 = rt.mark_vault_stats().unwrap();
        assert_eq!(ms2.quarantined_slots, 1, "host mark slot must be permanently quarantined");
        assert_eq!(ms2.used_slots, 1, "quarantined host mark slot stays permanently unrecycled");
        cache.release(&family, &p2.pages)?;

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        Ok(())
    }

    #[test]
    fn mark_bearing_cuda_factory_host_ddr5_spark_and_spark_ddr5_real_copy_engines()
    -> anyhow::Result<()> {
        use crate::shared::memory::receipts::Inventory;
        use crate::shared::prefix::CudaCopyEngine;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Lifetime, Location};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let dev = Device { library: &library, id: 0 };

        struct CudaMarkFamily<'a> {
            layout: FamilyLayout,
            kv: Rc<Allocation<'a>>,
            marks: Rc<Allocation<'a>>,
            live_marks: Rc<Allocation<'a>>,
            stream: DeviceStream<'a>,
        }
        impl<'a> CudaMarkFamily<'a> {
            fn new(dev: Device<'a>, pages: usize, mark_slots: usize) -> anyhow::Result<Self> {
                let kv_logical = pages * LATENT_PAGE_BYTES;
                let kv = Rc::new(Allocation::dmabuf_exportable_exact_raw(
                    dev,
                    kv_logical,
                    kv_logical + DMABUF_AFFINE_OVERALLOC_BYTES,
                    Tag::kv("test/kv"),
                )?);
                let marks = Rc::new(Allocation::new(dev, mark_slots * MARK_BYTES, Tag::prefix("test/marks"))?);
                let live_marks = Rc::new(Allocation::new(dev, 2 * MARK_BYTES, Tag::kv("test/live-marks"))?);
                Ok(Self {
                    layout: FamilyLayout {
                        open_page: OpenPageRows::CarriedByMark,
                        page_rows: PAGE_ROWS,
                        pages,
                        page_bytes: LATENT_PAGE_BYTES,
                        mark_bytes: MARK_BYTES,
                        draft_bytes: 0,
                        draft_page_bytes: 0,
                        rule: ReuseRule::EXACT,
                        mark_store: MarkStore::Arena,
                        page_owners: PageOwners::Uniform,
                    },
                    kv,
                    marks,
                    live_marks,
                    stream: DeviceStream::new(dev)?,
                })
            }
        }
        impl PrefixFamily<()> for CudaMarkFamily<'_> {
            type Placement = ServingPlacement;
            fn layout(&self) -> FamilyLayout { self.layout }
            fn kv_tier_spec(&self) -> CoreSpec {
                CoreSpec::supported_with_marks_spark_and_host_ddr5(
                    "glm54", KvTierPageKind::MlaHybridWithMarks, PAGE_ROWS as u16, false, false,
                )
            }
            fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] { &p.pages }
            fn commit_point(&self, p: &ServingPlacement) -> usize { p.len }
            fn capture(&self, mark: MarkSlot, p: &ServingPlacement, _: usize) -> Result<(), BoxError> {
                let mut tmp = vec![0u8; MARK_BYTES];
                let src = crate::shared::prefix::view(self.live_marks.buffer, p.slot as usize * MARK_BYTES, MARK_BYTES)?;
                let dst = crate::shared::prefix::view(self.marks.buffer, mark.0 as usize * MARK_BYTES, MARK_BYTES)?;
                self.stream.copy_d2h(&mut tmp, src)?;
                self.stream.device.run(|| self.stream.device.library.copy_h2d(dst, &tmp))?;
                Ok(())
            }
            fn restore(&self, mark: Option<MarkSlot>, p: &mut ServingPlacement, len: usize) -> Result<(), BoxError> {
                let slot = mark.ok_or("missing mark")?;
                let mut tmp = vec![0u8; MARK_BYTES];
                let src = crate::shared::prefix::view(self.marks.buffer, slot.0 as usize * MARK_BYTES, MARK_BYTES)?;
                let dst = crate::shared::prefix::view(self.live_marks.buffer, p.slot as usize * MARK_BYTES, MARK_BYTES)?;
                self.stream.copy_d2h(&mut tmp, src)?;
                self.stream.device.run(|| self.stream.device.library.copy_h2d(dst, &tmp))?;
                p.len = len;
                Ok(())
            }
            fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
                let bytes = copy.rows * LATENT_ROW_BYTES;
                let mut tmp = vec![0u8; bytes];
                let src = crate::shared::prefix::view(self.kv.buffer, copy.from as usize * LATENT_PAGE_BYTES, bytes)?;
                let dst = crate::shared::prefix::view(self.kv.buffer, copy.to as usize * LATENT_PAGE_BYTES, bytes)?;
                self.stream.copy_d2h(&mut tmp, src)?;
                self.stream.device.run(|| self.stream.device.library.copy_h2d(dst, &tmp))?;
                Ok(())
            }
            fn drain(&self) -> Result<(), BoxError> { Ok(self.stream.drain()?) }
            fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
                vec![DeviceRange {
                    addr: self.kv.buffer.ptr as u64 + (page as u64) * (LATENT_PAGE_BYTES as u64),
                    bytes: LATENT_PAGE_BYTES,
                }]
            }
            fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
                vec![DeviceRange {
                    addr: self.marks.buffer.ptr as u64 + (mark.0 as u64) * (MARK_BYTES as u64),
                    bytes: MARK_BYTES,
                }]
            }
        }

        let family = CudaMarkFamily::new(dev, 4, 2)?;
        let quota = 64 * 1024u64;

        // 1. `KV_TIER=host-ddr5` via `build_shared_kv_tier_runtime` (SharedCudaMarkSideVault + CudaPrefixHostVault).
        {
            let cuda = CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&family.kv), Rc::clone(&family.marks)])?;
            let mut hcfg = cuteafd_hostcache::config::Config::default();
            hcfg.bytes = quota;
            let host = HostCopyEngine::prepare_for_kv_tier(
                KvTierModeArg::HostDdr5,
                Some((hcfg, HostCopyEngine::Cuda(cuda))),
            )?;
            let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
                family.layout(),
                PrefixConfig { entries: 4, mark_slots: 2, keep_logits: true, min_tokens: 64 },
                host,
            )?;
            let mut args = PrefixArgs::sidecar_device_only(2);
            args.kv_tier = KvTierModeArg::HostDdr5;
            args.host_cache_bytes = HostBudget::Bytes(quota);
            let mut rt = build_shared_kv_tier_runtime(&args, &family, &mut cache)?
                .expect("HostDdr5 mark-bearing runtime");
            let ms = rt.mark_vault_stats().expect("SharedCudaMarkSideVault attached");
            assert!(ms.capacity_slots >= 2 && ms.budget_bytes < quota);
            // Round-trip real CUDA copy engine capture -> poison -> restore!
            let tokens: Vec<u32> = (0..75u32).collect();
            let p = cache.admit_cold(&family, 75, 75, |ps| ServingPlacement { len: 75, slot: 0, pages: ps, verified_tokens: Vec::new() })?.placement;
            let want_mark: Vec<u8> = (0..MARK_BYTES).map(|i| ((i * 7 + 19) & 0xff) as u8).collect();
            let live0 = crate::shared::prefix::view(family.live_marks.buffer, 0, MARK_BYTES)?;
            dev.run(|| library.copy_h2d(live0, &want_mark))?;
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            assert_eq!(rt.ensure_free_pages(&mut cache, &family, 4, None)?, EvictStepResult::Sufficient);
            assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 1);
            // Poison GPU mark arena + live slot 1!
            dev.run(|| library.copy_h2d(family.marks.buffer, &vec![0xEE; 2 * MARK_BYTES]))?;
            let live1 = crate::shared::prefix::view(family.live_marks.buffer, MARK_BYTES, MARK_BYTES)?;
            dev.run(|| library.copy_h2d(live1, &vec![0xCC; MARK_BYTES]))?;

            let query = extend_query(&tokens);
            let m = rt.match_vaulted_prefix(&query, &[], false, &family.record_format(), None).unwrap();
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
            let lease = reserve.lease(query.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted { conversation_id, mut placement, .. } = rt
                .begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease, None, false, m.snapshot_id, |ps| {
                    ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() }
                })?
            else {
                panic!("admit");
            };
            let mut ready_meta = None;
            for _ in 0..8 {
                for c in rt.poll_and_step(&mut cache, &family)?.completions {
                    if let RestoreCompletion::Ready { meta, .. } = c {
                        ready_meta = Some(meta);
                    }
                }
            }
            let meta = ready_meta.expect("Ready");
            let plan = exact_restore_plan(&cache, 75, query.len());
            let ctx = RestoreContext { native_tokens: &query, media: &[], approximate_from: None };
            rt.apply_ready_restore(conversation_id, &mut cache, &family, &mut placement, meta.as_ref(), &plan, &ctx)?;
            let mut got_mark = vec![0u8; MARK_BYTES];
            family.stream.copy_d2h(&mut got_mark, live1)?;
            assert_eq!(got_mark, want_mark, "real CudaCopyEngine mark round-trip must be byte-identical");
            assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
            cache.release(&family, &placement.pages)?;
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        }

        // 2. `KV_TIER=spark` & `KV_TIER=spark-ddr5` via `OwnedCudaMarkSideVault` & `RcCudaMarkSideVault`
        //    receipts reconciliation (`other_bytes == 0`, pinned bytes strictly within quota, no double count).
        {
            let mark_cuda = CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&family.marks)])?;
            let owned_mv = crate::shared::kv_paging::OwnedCudaMarkSideVault::new(mark_cuda, MARK_BYTES, 4 * MARK_BYTES as u64)?;
            assert_eq!(owned_mv.total_pinned_bytes(), 4 * MARK_BYTES as u64);
            let devs = CoordinatorDevices::new(&[0])?;
            let mut inv = Inventory::new(devs, "kv_tier_marks", Lifetime::TARGET, Category::Prefix, "host");
            <crate::shared::kv_paging::OwnedCudaMarkSideVault<'_> as crate::shared::kv_paging::MarkSideVault<HostCopyEngine<'_>, ()>>::allocation_receipts(
                &owned_mv, &mut inv, "kv_tier_marks",
            )?;
            let pinned: u64 = inv.receipts.iter().filter(|r| r.allocation.location == Location::PINNED).map(|r| r.allocation.bytes).sum();
            assert_eq!(pinned, owned_mv.total_pinned_bytes());

            // Also verify `RcCudaPrefixHostVault` + `RcCudaMarkSideVault` sharing one
            // `Rc<RefCell<CudaCopyEngine>>` (`KV_TIER=spark-ddr5` path) partition `quota` cleanly
            // with zero double-count in receipts!
            use cuteafd_hostcache::pool::PinnedMemory;
            let shared_cuda = Rc::new(RefCell::new(CudaCopyEngine::registered_owned(
                &library,
                vec![Rc::clone(&family.kv), Rc::clone(&family.marks)],
            )?));
            let (kv_b, mark_b) = partition_host_budget_with_marks(quota, LATENT_PAGE_BYTES, MARK_BYTES, 4)?;
            let comps = [(1u32, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64))];
            let rc_kv = crate::shared::kv_paging::serve::RcCudaPrefixHostVault::new_unreserved(
                Rc::clone(&shared_cuda),
                &comps,
                LATENT_PAGE_BYTES,
                kv_b,
            )?;
            let rc_mv = crate::shared::kv_paging::marks::RcCudaMarkSideVault::new_unreserved(
                Rc::clone(&shared_cuda),
                MARK_BYTES,
                mark_b,
            )?;
            shared_cuda
                .borrow_mut()
                .chunks_reserved(rc_kv.chunk_count() + rc_mv.chunk_count())?;
            let mut inv_sd = Inventory::new(
                CoordinatorDevices::new(&[0])?,
                "kv_tier_spark_ddr5",
                Lifetime::TARGET,
                Category::Prefix,
                "host",
            );
            <crate::shared::kv_paging::serve::RcCudaPrefixHostVault<'_> as ServingVault<HostCopyEngine<'_>, ()>>::allocation_receipts(
                &rc_kv, &mut inv_sd, "kv_tier_spark_ddr5_fb",
            )?;
            <crate::shared::kv_paging::marks::RcCudaMarkSideVault<'_> as crate::shared::kv_paging::MarkSideVault<HostCopyEngine<'_>, ()>>::allocation_receipts(
                &rc_mv, &mut inv_sd, "kv_tier_spark_ddr5_marks",
            )?;
            let pinned_sd: u64 = inv_sd
                .receipts
                .iter()
                .filter(|r| r.allocation.location == Location::PINNED)
                .map(|r| r.allocation.bytes)
                .sum();
            assert_eq!(
                pinned_sd,
                rc_kv.total_pinned_bytes() + rc_mv.total_pinned_bytes(),
                "shared CudaCopyEngine receipts must equal KV + mark pinned bytes with zero double-count"
            );
            assert!(pinned_sd <= quota, "combined SparkDdr5 KV + mark pinned bytes must stay <= HOST_CACHE_BYTES");
        }

        // 3. `KV_TIER=spark` with `build_spark_kv_tier_runtime_with_engine` + `OwnedCudaMarkSideVault`:
        //    proves Spark RDMA KV vault + coordinator DDR5 mark vault coexist cleanly!
        {
            let (mut engine, _, _) = make_mock_cluster_with_retained(
                2,
                REMOTE_ARENA_THP_BYTES,
                &[(family.kv.buffer.ptr as u64, 4 * LATENT_PAGE_BYTES, 0, false)],
                Vec::new(),
                Vec::new(),
                None,
            )?;
            engine.set_owner_landing_verified_for_test(true);
            for r in 0..2 {
                engine.rank_engine_mut(r).backend_mut().set_rdma_port("test-pr7-mark-spark", 1);
            }
            let mark_cuda = CudaCopyEngine::registered_owned(&library, vec![Rc::clone(&family.marks)])?;
            let owned_mv = crate::shared::kv_paging::OwnedCudaMarkSideVault::new(mark_cuda, MARK_BYTES, 4 * MARK_BYTES as u64)?;
            let rt = build_spark_kv_tier_runtime_with_engine::<_, HostCopyEngine<'_>, (), _>(
                KvTierMode::Spark,
                &library,
                &family,
                engine,
                None,
                0,
                0,
                None,
                "1xRTX+2xSpark",
                "fp8",
            )?
            .expect("Spark mark-bearing runtime")
            .with_mark_vault(Box::new(owned_mv));
            assert_eq!(rt.mode(), KvTierMode::Spark);
            assert_eq!(rt.mark_vault_stats().unwrap().capacity_slots, 4);
            let devs = CoordinatorDevices::new(&[0])?;
            let mut inv = Inventory::new(devs, "kv_tier_spark", Lifetime::TARGET, Category::Prefix, "host");
            rt.allocation_receipts(&mut inv, "kv_tier_spark")?;
            let pinned: u64 = inv.receipts.iter().filter(|r| r.allocation.location == Location::PINNED).map(|r| r.allocation.bytes).sum();
            assert_eq!(pinned, 4 * MARK_BYTES as u64, "exact mark side-vault pinned receipts published");
        }

        Ok(())
    }

    /// Review #5437 `[IMPORTANT #1]` + Review #5446 `[IMPORTANT]`: when the GPU `MarkArena` is
    /// full during a vaulted restore, `poll_and_step` MUST vault an inactive LRU GPU snapshot via
    /// bounded per-tick eviction (preserving BOTH its KV and positional mark in the vault!) to
    /// free a staging slot before emitting `Ready` instead of permanently discarding it on card.
    #[test]
    fn mark_bearing_full_arena_restore_vaults_displaced_snapshot_instead_of_discarding()
    -> anyhow::Result<()> {
        let pages = 10;
        let mark_slots = 2;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mut rt = build_mark_runtime(&family, 16, mark_vault);

        let capture = |tag: u32,
                       cache: &mut PrefixCache<HostCopyEngine<'static>, ()>|
         -> anyhow::Result<Vec<u32>> {
            let tokens: Vec<u32> = (0..75u32).map(|i| tag * 1000 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            cache.tick();
            Ok(tokens)
        };

        // 1. Capture S1 and vault it (2 pages in vault, GPU empty).
        let t1 = capture(1, &mut cache)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, pages, None)?, EvictStepResult::Sufficient);
        assert_eq!(cache.mark_arena_free(), mark_slots);

        // 2. Capture S2 and S3 on GPU so BOTH GPU mark slots are full (`mark_arena_free() == 0`)!
        let t2 = capture(2, &mut cache)?;
        let t3 = capture(3, &mut cache)?;
        assert_eq!(cache.mark_arena_free(), 0, "GPU MarkArena is now completely full");
        assert_eq!(cache.retained_entry_count(), 2);

        // 3. Match & restore S1 from vault while GPU MarkArena is 100% full.
        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 must match in vault");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            mut placement,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S1 restore admission");
        };
        let mut ready_meta = None;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if let Some(RestoreCompletion::Ready { meta, .. }) = rep.completions.into_iter().next() {
                ready_meta = meta;
                break;
            }
        }
        assert!(ready_meta.is_some());
        assert_eq!(
            cache.mark_arena_free(),
            1,
            "poll_and_step freed one MarkArena staging slot via bounded vault eviction before emitting Ready"
        );

        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(c1, &mut cache, &family, &mut placement, ready_meta.as_ref(), &plan1, &ctx1)?;
        assert_eq!(placement.len, t1.len());
        assert_eq!(
            family.live_slot_marks.lock().unwrap()[1],
            family.expected_mark(&t1),
            "S1 positional mark must restore byte-identically"
        );
        cache.release(&family, &placement.pages)?;

        // 4. Displaced GPU snapshot S2 MUST have been vaulted (NOT permanently discarded!) and
        //    must still be matchable and byte-identically restorable from the vault!
        assert_eq!(cache.mark_arena_free(), 1, "staging slot returned cleanly after restore");
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 0, "zero silent card drops");
        let q2 = extend_query(&t2);
        let m2 = rt
            .match_vaulted_prefix(&q2, &[], false, &family.record_format(), None)
            .expect("displaced snapshot S2 must be preserved and matchable in the vault!");
        assert_eq!(m2.resume, t2.len());
        // S3 remains hot on GPU!
        let q3 = extend_query(&t3);
        assert!(
            cache
                .peek_device_hit_entry(&q3, &[], false, None, Some(&family.record_format()))
                .is_some(),
            "newer snapshot S3 must remain hot on GPU"
        );

        // Restore displaced S2 from vault and prove byte-identical KV + positional mark!
        let lease2 = reserve.lease(q2.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c2,
            placement: mut p2,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease2,
            None,
            false,
            m2.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 2, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S2 restore admission");
        };
        let mut ready2 = None;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if let Some(RestoreCompletion::Ready { meta, .. }) = rep.completions.into_iter().next() {
                ready2 = meta;
                break;
            }
        }
        let plan2 = exact_restore_plan(&cache, t2.len(), q2.len());
        let ctx2 = RestoreContext { native_tokens: &q2, media: &[], approximate_from: None };
        rt.apply_ready_restore(c2, &mut cache, &family, &mut p2, ready2.as_ref(), &plan2, &ctx2)?;
        assert_eq!(family.live_slot_marks.lock().unwrap()[2], family.expected_mark(&t2));
        cache.release(&family, &p2.pages)?;

        let sd = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(sd.released_vaulted_snapshots, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        Ok(())
    }

    /// Review #5437 `[IMPORTANT #2]`: once a non-quiescent mark failure marks `MarkSideVault` as
    /// `Down`:
    /// 1. `match_vaulted_prefix` skips mark-bearing vaulted snapshots cleanly (cold prefill fallback).
    /// 2. `begin_vaulted_restore` returns `SnapshotUnavailable` for any mark-bearing snapshot.
    /// 3. Any already-ready restore seeing `TierDown` releases BOTH the GPU staging slot and host
    ///    mark handle without quarantining another healthy GPU `MarkSlot`!
    #[test]
    fn mark_vault_down_skips_matches_for_cold_prefill_and_tier_down_does_not_quarantine_gpu_slot()
    -> anyhow::Result<()> {
        let pages = 10;
        let mark_slots = 3;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let fault = mark_vault.fault_handle();
        let mut rt = build_mark_runtime(&family, 16, mark_vault);

        let vault_snap = |tag: u32,
                          cache: &mut PrefixCache<HostCopyEngine<'static>, ()>,
                          rt: &mut KvTierRuntime<'static, HostCopyEngine<'static>, ()>|
         -> anyhow::Result<Vec<u32>> {
            let tokens: Vec<u32> = (0..70u32).map(|i| tag * 1000 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            assert_eq!(rt.ensure_free_pages(cache, &family, pages, None)?, EvictStepResult::Sufficient);
            Ok(tokens)
        };

        let t1 = vault_snap(1, &mut cache, &mut rt)?;
        let t2 = vault_snap(2, &mut cache, &mut rt)?;
        let t3 = vault_snap(3, &mut cache, &mut rt)?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 3);

        // Admit and drive BOTH S1 and S2 to Ready concurrently while S3 remains vaulted.
        let q1 = extend_query(&t1);
        let q2 = extend_query(&t2);
        let q3 = extend_query(&t3);
        let m1 = rt.match_vaulted_prefix(&q1, &[], false, &family.record_format(), None).unwrap();
        let m2 = rt.match_vaulted_prefix(&q2, &[], false, &family.record_format(), None).unwrap();
        let m3 = rt.match_vaulted_prefix(&q3, &[], false, &family.record_format(), None).unwrap();

        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted { conversation_id: c1, placement: mut p1, .. } = rt
            .begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease1, None, false, m1.snapshot_id, |ps| {
                ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() }
            })?
        else {
            panic!("admit S1");
        };
        let lease2 = reserve.lease(q2.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted { conversation_id: c2, placement: mut p2, .. } = rt
            .begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease2, None, false, m2.snapshot_id, |ps| {
                ServingPlacement { len: 0, slot: 2, pages: ps, verified_tokens: Vec::new() }
            })?
        else {
            panic!("admit S2");
        };

        let (mut meta1, mut meta2) = (None, None);
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            for comp in rep.completions {
                if let RestoreCompletion::Ready { conversation_id, meta, .. } = comp {
                    if conversation_id == c1 {
                        meta1 = meta;
                    } else if conversation_id == c2 {
                        meta2 = meta;
                    }
                }
            }
            if meta1.is_some() && meta2.is_some() {
                break;
            }
        }
        assert!(meta1.is_some() && meta2.is_some());

        // Trigger non-quiescent H2D mark restore failure on S1 -> quarantines 1 GPU slot + 1 host
        // slot and marks the mark side-vault `Down { quiescent: false }`.
        *fault.lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
            quiescent: false,
            reason: "injected H2D mark hang".into(),
        });
        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        let err1 = rt
            .apply_ready_restore(c1, &mut cache, &family, &mut p1, meta1.as_ref(), &plan1, &ctx1)
            .unwrap_err();
        assert!(matches!(err1, KvPagingError::Transport { quiescent: false, .. }), "{err1:?}");
        assert_eq!(cache.stats().quarantined, 1);
        assert_eq!(cache.mark_arena_free(), mark_slots - 1);
        assert_eq!(rt.mark_vault_stats().unwrap().quarantined_slots, 1);

        // 1. `match_vaulted_prefix` MUST now skip mark-bearing vaulted snapshot S3 so requests
        //    fall back cleanly to cold prefill instead of fetching KV only to fail at apply!
        assert!(
            rt.match_vaulted_prefix(&q3, &[], false, &family.record_format(), None).is_none(),
            "Down mark vault must skip mark-bearing vaulted matches for cold prefill fallback"
        );
        // 2. Direct `begin_vaulted_restore` for S3 also fails closed as `SnapshotUnavailable`.
        let lease3 = reserve.lease(q3.len(), 16, 1, 1024).unwrap();
        assert!(matches!(
            rt.begin_vaulted_restore(&mut cache, &family, &mut reserve, &[], &lease3, None, false, m3.snapshot_id, |ps| {
                ServingPlacement { len: 0, slot: 3, pages: ps, verified_tokens: Vec::new() }
            })?,
            BeginRestoreOutcome::SnapshotUnavailable
        ));

        // 3. Already-ready S2 hitting `TierDown { quiescent: false }` MUST NOT quarantine another
        //    healthy GPU MarkSlot, and MUST release S2's unused host mark handle cleanly!
        let plan2 = exact_restore_plan(&cache, t2.len(), q2.len());
        let ctx2 = RestoreContext { native_tokens: &q2, media: &[], approximate_from: None };
        let err2 = rt
            .apply_ready_restore(c2, &mut cache, &family, &mut p2, meta2.as_ref(), &plan2, &ctx2)
            .unwrap_err();
        assert!(matches!(err2, KvPagingError::TierDown { quiescent: false, .. }), "{err2:?}");
        assert_eq!(
            cache.stats().quarantined,
            1,
            "TierDown before DMA submission must NOT quarantine another healthy GPU MarkSlot"
        );
        assert_eq!(cache.mark_arena_free(), mark_slots - 1);
        let ms_after = rt.mark_vault_stats().unwrap();
        assert_eq!(ms_after.quarantined_slots, 1);
        assert_eq!(
            ms_after.used_slots, 2,
            "S2 host mark handle must be released cleanly (only quarantined S1 + vaulted S3 remain)"
        );

        cache.release(&family, &p1.pages)?;
        cache.release(&family, &p2.pages)?;
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        Ok(())
    }

    /// Review #5437 `[IMPORTANT #7]`: when a parked `PendingCleanup` store on older snapshot A
    /// drains during eviction of a mark-bearing family, the runtime MUST run `poll_cleanup` BEFORE
    /// selecting the victim once and binding A's mark (NEVER capturing B's mark and binding it to
    /// A's vaulted KV!).
    #[test]
    fn mark_bearing_parked_cleanup_drain_never_binds_mark_to_different_snapshot()
    -> anyhow::Result<()> {
        let pages = 6;
        let mark_slots = 3;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let layout = KvVaultLayout::new(
            16,
            1,
            plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64),
            1,
        )?;
        let kv_vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &[layout],
            true,
            Some(Arc::clone(&family.kv_mem)),
        )?);
        let kv_ctrl = kv_vault.shared();
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_max_poll_rounds_per_step(1)
        .with_mark_vault(Box::new(mark_vault));

        // 1. Capture older snapshot A (64 tokens, 1 page).
        let tokens_a: Vec<u32> = (0..64u32).map(|i| 1100 + i).collect();
        let pa = cache
            .admit_cold(&family, tokens_a.len(), tokens_a.len(), |ps| ServingPlacement {
                len: tokens_a.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &pa.pages, &tokens_a);
        assert!(cache.capture(&family, SnapshotKind::Turn, &tokens_a, &pa, After::default())?);
        cache.release(&family, &pa.pages)?;
        cache.tick();

        // 2. Start a delayed store of A with `max_poll_rounds = 1` -> store parks on
        //    `ActiveEviction { inflight_tx: Some(_) }` (`InProgress`); then protecting A via
        //    `keep = Some(entry_a)` rolls it back and parks A's in-flight store DMA + page ref in
        //    `pending_cleanup`!
        let entry_a = cache.freeing_victim_snapshot(None).expect("A freeable").id;
        kv_ctrl.lock().unwrap().push_fault(HostVaultFault::DelayNextTicket {
            vault_id: 0,
            drives: 5,
        });
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::InProgress
        );
        assert!(matches!(
            rt.ensure_free_pages(&mut cache, &family, pages, Some(entry_a))?,
            EvictStepResult::RolledBack { .. }
        ));
        let qa = extend_query(&tokens_a);
        assert_eq!(
            rt.coordinator().pending_cleanup_count(),
            1,
            "A's rolled-back store must hold A's page in pending_cleanup"
        );
        cache.tick();

        // 3. Now capture newer snapshot B (64 tokens, 1 page). Because A's page is still held by
        //    `pending_cleanup`, BEFORE `poll_cleanup` runs, `freeing_victim_snapshot` sees ONLY B!
        let tokens_b: Vec<u32> = (0..64u32).map(|i| 2200 + i).collect();
        let pb = cache
            .admit_cold(&family, tokens_b.len(), tokens_b.len(), |ps| ServingPlacement {
                len: tokens_b.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &pb.pages, &tokens_b);
        assert!(cache.capture(&family, SnapshotKind::Turn, &tokens_b, &pb, After::default())?);
        cache.release(&family, &pb.pages)?;
        cache.tick();

        assert_eq!(
            cache.freeing_victim_snapshot(None).expect("only B is freeable pre-cleanup").tokens,
            tokens_b,
            "precondition: before poll_cleanup drains A, B is the only freeable victim"
        );

        // 4. Advance vault so A's parked cleanup WILL drain on the very next `poll_cleanup`, then
        //    evict ONE page (`pages - 1` free needed, currently `pages - 2` free)!
        for _ in 0..6 {
            kv_ctrl.lock().unwrap().drive()?;
        }
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages - 1, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(rt.coordinator().pending_cleanup_count(), 0);

        // A (older!) was drained by `poll_cleanup` FIRST, selected ONCE, and vaulted with A's mark;
        // B stays untouched on GPU!
        let qb = extend_query(&tokens_b);
        assert!(
            cache
                .peek_device_hit_entry(&qb, &[], false, None, Some(&family.record_format()))
                .is_some(),
            "newer snapshot B must stay hot on GPU"
        );
        let ma = rt
            .match_vaulted_prefix(&qa, &[], false, &family.record_format(), None)
            .expect("older snapshot A must be the vaulted snapshot");
        assert!(
            rt.match_vaulted_prefix(&qb, &[], false, &family.record_format(), None).is_none(),
            "B must NOT be vaulted"
        );

        // 5. Poison GPU memory and restore A from the vault -> MUST get A's KV AND A's mark
        //    (NEVER B's mark!).
        family.poison_all_gpu_memory();
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease_a = reserve.lease(qa.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: ca,
            placement: mut pa_restored,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease_a,
            None,
            false,
            ma.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 2, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("admit A restore");
        };
        let mut meta_a = None;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if let Some(RestoreCompletion::Ready { meta, .. }) = rep.completions.into_iter().next() {
                meta_a = meta;
                break;
            }
        }
        let plan_a = exact_restore_plan(&cache, tokens_a.len(), qa.len());
        let ctx_a = RestoreContext { native_tokens: &qa, media: &[], approximate_from: None };
        rt.apply_ready_restore(ca, &mut cache, &family, &mut pa_restored, meta_a.as_ref(), &plan_a, &ctx_a)?;

        assert_eq!(
            family.live_slot_marks.lock().unwrap()[2],
            family.expected_mark(&tokens_a),
            "vaulted A MUST restore A's exact positional mark (never B's!)"
        );
        assert_ne!(
            family.live_slot_marks.lock().unwrap()[2],
            family.expected_mark(&tokens_b),
        );
        cache.release(&family, &pa_restored.pages)?;
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        Ok(())
    }

    /// Review #5446 `[IMPORTANT]`: when the GPU `MarkArena` is full and the displaced LRU GPU
    /// snapshot spans MORE than `max_evict_units_per_step` units (here 10 units with
    /// `max_evict_units_per_step = 2`), EVERY `poll_and_step` tick MUST move at most
    /// `max_evict_units_per_step` units (never stalling active decode steps by finishing the whole
    /// snapshot in one call), keep the ready mark-bearing restore pending across ticks, and apply
    /// it byte-identically as soon as the `MarkSlot` frees up while preserving the displaced
    /// 10-unit snapshot intact & byte-identically restorable in the vault!
    #[test]
    fn mark_bearing_full_arena_multi_unit_eviction_respects_max_evict_units_per_step_across_ticks()
    -> anyhow::Result<()> {
        let pages = 20;
        let mark_slots = 2;
        let max_evict_units = 2usize;
        let displaced_units = 10usize;
        let displaced_len = (displaced_units - 1) * PAGE_ROWS + 49; // 625 tokens -> 10 pages (non-aligned!)
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::CarriedByMark);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let kv_vault = family.make_kv_vault(32);
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: max_evict_units,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_mark_vault(Box::new(mark_vault));

        let capture = |tag: u32,
                       len: usize,
                       cache: &mut PrefixCache<HostCopyEngine<'static>, ()>|
         -> anyhow::Result<Vec<u32>> {
            let tokens: Vec<u32> = (0..len as u32).map(|i| tag * 10_000 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            cache.tick();
            Ok(tokens)
        };

        // 1. Capture S1 (75 tokens = 2 units) and vault it cleanly.
        let t1 = capture(1, 75, &mut cache)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, pages, None)?, EvictStepResult::Sufficient);
        assert_eq!(cache.mark_arena_free(), mark_slots);

        // 2. Capture long-context displaced snapshot S_big (625 tokens = 10 units) and newer S_hot
        //    (75 tokens = 2 units) on GPU so BOTH GPU mark slots are full (`mark_arena_free() == 0`)
        //    while 8 GPU KV pages remain free (enough to admit S1's restore without KV eviction).
        let t_big = capture(2, displaced_len, &mut cache)?;
        let t_hot = capture(3, 75, &mut cache)?;
        assert_eq!(cache.mark_arena_free(), 0, "GPU MarkArena is full");
        assert_eq!(cache.pool().free(), pages - displaced_units - 2);

        // 3. Admit S1 restore from vault while GPU MarkArena is full.
        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 matches in vault");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            mut placement,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S1 restore admission");
        };

        // 4. Step tick-by-tick: S_big has 10 units and max_evict_units_per_step = 2 -> MUST take
        //    EXACTLY 5 ticks (`10 / 2`), moving <= 2 units per tick and holding S1 pending across
        //    ticks 1..4 until tick 5 frees S_big's GPU MarkSlot!
        let mut ready_meta = None;
        let expected_ticks = displaced_units / max_evict_units;
        for tick in 1..=expected_ticks {
            let writes_before = rt.coordinator().accounting().vault_writes_submitted;
            let rep = rt.poll_and_step(&mut cache, &family)?;
            let writes_delta =
                rt.coordinator().accounting().vault_writes_submitted - writes_before;
            assert!(
                writes_delta <= max_evict_units as u64,
                "tick {tick} moved {writes_delta} eviction units, exceeding max_evict_units_per_step={max_evict_units}"
            );
            assert_eq!(writes_delta, max_evict_units as u64, "tick {tick} should advance one bounded chunk");

            if tick < expected_ticks {
                assert!(
                    rep.completions.is_empty(),
                    "tick {tick}/{expected_ticks} must keep S1 pending while MarkArena is still full"
                );
                assert_eq!(cache.mark_arena_free(), 0);
                assert_eq!(rt.pending_ready_mark_restore_count(), 1);
                assert!(rt.has_blocking_work(), "pending mark restore must keep scheduler active");
                assert_eq!(
                    rt.stats_snapshot().restoring_conversations,
                    1,
                    "stats must reflect parked mark-bearing restore"
                );
                assert_eq!(
                    rt.coordinator().active_eviction().expect("S_big still evicting").next_unit_idx,
                    tick * max_evict_units
                );
            } else {
                assert_eq!(cache.mark_arena_free(), 1, "tick {tick} freed S_big's GPU MarkSlot");
                assert_eq!(rt.pending_ready_mark_restore_count(), 0);
                assert!(rt.coordinator().active_eviction().is_none());
                assert_eq!(rep.completions.len(), 1);
                match rep.completions.into_iter().next().unwrap() {
                    RestoreCompletion::Ready { conversation_id, meta, resume, .. } => {
                        assert_eq!(conversation_id, c1);
                        assert_eq!(resume, t1.len());
                        ready_meta = meta;
                    }
                    RestoreCompletion::Failed { reason, .. } => {
                        panic!("expected Ready on final eviction tick, got Failed: {reason}")
                    }
                }
            }
        }

        // 5. Apply ready S1 restore: zero extra eviction, zero card drops, byte-identical mark!
        let writes_before_apply = rt.coordinator().accounting().vault_writes_submitted;
        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(c1, &mut cache, &family, &mut placement, ready_meta.as_ref(), &plan1, &ctx1)?;
        assert_eq!(
            rt.coordinator().accounting().vault_writes_submitted,
            writes_before_apply,
            "apply_ready_restore must do zero synchronous eviction work"
        );
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);
        assert_eq!(placement.len, t1.len());
        assert_eq!(family.live_slot_marks.lock().unwrap()[1], family.expected_mark(&t1));
        assert_eq!(cache.mark_arena_free(), 1);
        cache.release(&family, &placement.pages)?;

        // 6. Displaced 10-unit snapshot S_big MUST be intact in the vault and byte-identically
        //    restorable (all 10 KV pages + positional mark), while S_hot stays hot on GPU!
        let q_hot = extend_query(&t_hot);
        assert!(
            cache
                .peek_device_hit_entry(&q_hot, &[], false, None, Some(&family.record_format()))
                .is_some(),
            "newer snapshot S_hot must remain hot on GPU"
        );
        let q_big = extend_query(&t_big);
        let m_big = rt
            .match_vaulted_prefix(&q_big, &[], false, &family.record_format(), None)
            .expect("displaced 10-unit S_big must be matchable in vault");
        assert_eq!(m_big.resume, t_big.len());
        assert_eq!(m_big.units, displaced_units);

        family.poison_all_gpu_memory();
        let lease_big = reserve.lease(q_big.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c_big,
            placement: mut p_big,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease_big,
            None,
            false,
            m_big.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 2, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S_big restore admission");
        };
        let mut meta_big = None;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if let Some(RestoreCompletion::Ready { meta, .. }) = rep.completions.into_iter().next() {
                meta_big = meta;
                break;
            }
        }
        let plan_big = exact_restore_plan(&cache, t_big.len(), q_big.len());
        let ctx_big = RestoreContext { native_tokens: &q_big, media: &[], approximate_from: None };
        rt.apply_ready_restore(c_big, &mut cache, &family, &mut p_big, meta_big.as_ref(), &plan_big, &ctx_big)?;
        assert_eq!(p_big.len, t_big.len());
        assert_eq!(family.live_slot_marks.lock().unwrap()[2], family.expected_mark(&t_big));
        {
            let kv = family.kv_mem.lock().unwrap();
            for (pos, &tok) in t_big.iter().enumerate() {
                let pg = p_big.pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = pg * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &kv[off..off + LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos)[..],
                    "S_big restored KV row {pos} must be byte-identical"
                );
            }
        }
        cache.release(&family, &p_big.pages)?;

        let sd = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(sd.released_vaulted_snapshots, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        Ok(())
    }

    /// Review #5446 `[IMPORTANT]`: cancelling/disconnecting a mark-bearing restore while it is
    /// parked waiting across ticks for a GPU `MarkSlot` MUST release BOTH its host mark handle
    /// AND its GPU KV pages immediately with zero leaks!
    #[test]
    fn mark_bearing_cancel_while_waiting_for_mark_slot_leaks_zero_marks_or_pages()
    -> anyhow::Result<()> {
        let pages = 20;
        let mark_slots = 2;
        let displaced_units = 10usize;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let kv_vault = family.make_kv_vault(32);
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 2,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_mark_vault(Box::new(mark_vault));

        let capture = |tag: u32,
                       len: usize,
                       cache: &mut PrefixCache<HostCopyEngine<'static>, ()>|
         -> anyhow::Result<Vec<u32>> {
            let tokens: Vec<u32> = (0..len as u32).map(|i| tag * 10_000 + i).collect();
            let p = cache
                .admit_cold(&family, tokens.len(), tokens.len(), |ps| ServingPlacement {
                    len: tokens.len(),
                    slot: 0,
                    pages: ps,
                    verified_tokens: Vec::new(),
                })?
                .placement;
            family.write_live_snapshot(0, &p.pages, &tokens);
            assert!(cache.capture(&family, SnapshotKind::Turn, &tokens, &p, After::default())?);
            cache.release(&family, &p.pages)?;
            cache.tick();
            Ok(tokens)
        };

        let t1 = capture(1, 75, &mut cache)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, pages, None)?, EvictStepResult::Sufficient);
        let _t_big = capture(2, displaced_units * PAGE_ROWS, &mut cache)?;
        let _t_hot = capture(3, 75, &mut cache)?;
        assert_eq!(cache.mark_arena_free(), 0);
        let free_before_admit = cache.pool().free();

        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 matches");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            card_pages,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("admit S1");
        };

        // Tick 1: S_big advances 2/10 units; S1 finishes KV fetch and parks waiting for MarkSlot.
        let rep = rt.poll_and_step(&mut cache, &family)?;
        assert!(rep.completions.is_empty());
        assert_eq!(rt.pending_ready_mark_restore_count(), 1);
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 2, "parked S1 mark + active S_big mark");

        // Cancel S1 while parked waiting for MarkSlot -> MUST free S1's mark & card pages cleanly!
        let outcome = rt.cancel_restore(c1, 1, card_pages, &mut cache, &family)?;
        assert_eq!(outcome, CancelOutcome::DrainedClean);
        assert_eq!(rt.pending_ready_mark_restore_count(), 0);
        assert_eq!(cache.pool().free(), free_before_admit, "all S1 GPU KV pages released cleanly");
        assert_eq!(
            rt.mark_vault_stats().unwrap().used_slots,
            1,
            "S1 host mark handle released immediately (only active S_big eviction mark remains)"
        );

        // Shutdown cancels S_big's in-progress eviction cleanly -> zero leaked host marks or GPU pages!
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_bytes, 0);
        Ok(())
    }

    /// Review #5446 `[IMPORTANT]`: when the GPU `MarkArena` is full AND NO inactive evictable GPU
    /// snapshot exists (every retained GPU snapshot shares pages with a live active request),
    /// `poll_and_step` emits `Ready` immediately and `apply_ready_restore` falls back cleanly to
    /// `take_staging_mark_slot` + `record_card_clean_drop` without touching the live request's
    /// shared KV pages or jamming!
    #[test]
    fn mark_bearing_full_arena_with_no_evictable_victim_falls_back_to_staging_mark_slot()
    -> anyhow::Result<()> {
        let pages = 8;
        let mark_slots = 1;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::NoBmsPages);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mut rt = build_mark_runtime(&family, 16, mark_vault);

        // 1. Capture S1 (75 tokens = 2 pages) and vault it.
        let t1: Vec<u32> = (0..75u32).map(|i| 1000 + i).collect();
        let p1 = cache
            .admit_cold(&family, t1.len(), t1.len(), |ps| ServingPlacement {
                len: t1.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &p1.pages, &t1);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t1, &p1, After::default())?);
        cache.release(&family, &p1.pages)?;
        assert_eq!(rt.ensure_free_pages(&mut cache, &family, pages, None)?, EvictStepResult::Sufficient);

        // 2. Capture page-aligned S2 (64 tokens = 1 full page) filling the sole GPU MarkSlot AND
        //    keep `p2` LIVE (unreleased!), so S2 shares ALL its pages directly with a running
        //    request (no private partial tail page) and is NOT evictable via
        //    `freeing_victim_snapshot`!
        let t2: Vec<u32> = (0..PAGE_ROWS as u32).map(|i| 2000 + i).collect();
        let p2 = cache
            .admit_cold(&family, t2.len(), t2.len(), |ps| ServingPlacement {
                len: t2.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &p2.pages, &t2);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t2, &p2, After::default())?);
        assert_eq!(cache.mark_arena_free(), 0);
        assert!(cache.freeing_victim_snapshot(None).is_none(), "live request pins all S2 pages");

        // 3. Restore S1: `poll_and_step` hits `NoVictim` and emits `Ready`; `apply_ready_restore`
        //    falls back to `take_staging_mark_slot` + `record_card_clean_drop` cleanly!
        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 matches");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            placement: mut p1_restored,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("admit S1");
        };

        let rep = rt.poll_and_step(&mut cache, &family)?;
        assert_eq!(cache.mark_arena_free(), 0, "no inactive victim could be vaulted");
        assert_eq!(rt.pending_ready_mark_restore_count(), 0);
        let meta1 = match rep.completions.into_iter().next() {
            Some(RestoreCompletion::Ready { conversation_id, meta, .. }) => {
                assert_eq!(conversation_id, c1);
                meta
            }
            other => panic!("expected Ready fallback when NoVictim, got {}", other.is_some()),
        };

        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(c1, &mut cache, &family, &mut p1_restored, meta1.as_ref(), &plan1, &ctx1)?;
        assert_eq!(p1_restored.len, t1.len());
        assert_eq!(family.live_slot_marks.lock().unwrap()[1], family.expected_mark(&t1));
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
        assert_eq!(cache.mark_arena_free(), 1);
        // Running request p2's KV pages MUST remain pinned and untouched!
        for &pg in &p2.pages {
            assert_eq!(cache.pool().refs(pg), 1, "active request page {pg} must stay held");
        }

        cache.release(&family, &p1_restored.pages)?;
        cache.release(&family, &p2.pages)?;
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        Ok(())
    }

    /// Review #5437 `[NIT #3]`: `PrefixFamilyPageMapper::from_family` must resolve EVERY odd page
    /// (not just page 1) to GPU 1 on parity pools with 4 or more pages.
    #[test]
    fn prefix_family_page_mapper_from_family_supports_parity_with_four_plus_pages()
    -> anyhow::Result<()> {
        struct ParitySixFamily {
            pages: usize,
        }
        impl PrefixFamily<()> for ParitySixFamily {
            type Placement = Vec<u32>;
            fn layout(&self) -> FamilyLayout {
                FamilyLayout {
                    open_page: OpenPageRows::NoBmsPages,
                    page_rows: PAGE_ROWS,
                    pages: self.pages,
                    page_bytes: LATENT_PAGE_BYTES,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    draft_page_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: PageOwners::Parity,
                }
            }
            fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
                cuteafd_engine::prefix::FamilyKvTierSpec::supported_spark_and_host_ddr5(
                    "hy4",
                    cuteafd_engine::prefix::KvTierPageKind::MlaPagedKv,
                    PAGE_ROWS as u16,
                    true,
                    false,
                )
            }
            fn pages<'p>(&self, p: &'p Vec<u32>) -> &'p [u32] {
                p
            }
            fn commit_point(&self, p: &Vec<u32>) -> usize {
                p.len() * PAGE_ROWS
            }
            fn capture(&self, _: MarkSlot, _: &Vec<u32>, _: usize) -> Result<(), BoxError> {
                Ok(())
            }
            fn restore(&self, _: Option<MarkSlot>, _: &mut Vec<u32>, _: usize) -> Result<(), BoxError> {
                Ok(())
            }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> {
                Ok(())
            }
            fn drain(&self) -> Result<(), BoxError> {
                Ok(())
            }
            fn page_device(&self, page: u32) -> Option<u8> {
                Some((page & 1) as u8)
            }
            fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
                let gpu = u64::from(page & 1);
                let local = u64::from(page >> 1);
                vec![DeviceRange {
                    addr: 0x1000_0000 + gpu * 0x0100_0000 + local * LATENT_PAGE_BYTES as u64,
                    bytes: LATENT_PAGE_BYTES,
                }]
            }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> {
                Vec::new()
            }
        }

        let family = ParitySixFamily { pages: 6 };
        let mut mapper = PrefixFamilyPageMapper::from_family(&family)?;
        assert_eq!(mapper.device_ids(), &[0, 1]);
        assert_eq!(mapper.component_specs().len(), 1);
        for page in 0..6u32 {
            let leg = ComponentLeg {
                tier: BackingTier::SparkRdma,
                vault_id: 0,
                owner_rank: 0,
                format_tag: 1,
                slot: page,
                generation: 1,
                subpage_rows: PAGE_ROWS as u16,
                ticket: None,
                outcome: super::super::tx::LegOutcome::Pending,
            };
            let reqs = mapper.build_store_reqs(BackingTier::SparkRdma, &[page], &[leg]);
            assert_eq!(reqs.len(), 1);
            assert_eq!(reqs[0].device_id, (page & 1) as i32, "page {page} device ownership");
        }
        Ok(())
    }

    /// Review #5450 `[IMPORTANT]`: when the GPU `MarkArena` is full and an async backing vault
    /// repeatedly rolls back store evictions (without going `Down`), parks the tx + page ref in
    /// `pending_cleanup`, and drains it cleanly on the next tick (`report.cleanup.drained_clean ==
    /// 1`), draining a rolled-back cleanup MUST NOT reset `mark_slot_evict_stalls`! The parked
    /// mark-bearing restore MUST break out via `MAX_MARK_SLOT_EVICT_STALLS` within bounded ticks,
    /// apply byte-identically via `take_staging_mark_slot` fallback, and leave
    /// `has_blocking_work() == false` with zero leaked GPU pages or host mark slots!
    #[test]
    fn mark_bearing_repeated_rollback_and_cleanup_drain_breaks_out_via_stall_guard()
    -> anyhow::Result<()> {
        struct RepeatingRollbackSealVault {
            inner: HostDdr5Vault,
            delay_seals: Arc<AtomicBool>,
        }
        impl BackingVault for RepeatingRollbackSealVault {
            fn tier(&self) -> BackingTier {
                BackingVault::tier(&self.inner)
            }
            fn health(&self) -> &TierHealth {
                self.inner.health()
            }
            fn vault_count(&self) -> usize {
                self.inner.vault_count()
            }
            fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> {
                self.inner.vault_layout(id)
            }
            fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
                self.inner.vault_geometry(id)
            }
            fn vault_capacity(&self, id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_capacity(id)
            }
            fn vault_free_slots(&self, id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_free_slots(id)
            }
            fn destination_address_space(&self, d: u32) -> u64 {
                self.inner.destination_address_space(d)
            }
            fn reserve_slot(&mut self, id: u32) -> Result<(u32, u64), KvPagingError> {
                self.inner.reserve_slot(id)
            }
            fn release_slot(&mut self, id: u32, s: u32, g: u64) -> Result<(), KvPagingError> {
                self.inner.release_slot(id, s, g)
            }
            fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
                if self.delay_seals.load(Ordering::SeqCst) {
                    self.inner.push_fault(HostVaultFault::FailNextTicket {
                        vault_id: req.vault_id,
                        after_drives: 0,
                        quiescent: true,
                        reason: "transient store rollback without tier down".into(),
                    });
                }
                self.inner.submit_seal(req)
            }
            fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
                self.inner.submit_fetch(req)
            }
            fn drive(&mut self) -> Result<(), KvPagingError> {
                self.inner.drive()
            }
            fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
                self.inner.poll_ticket(ticket)
            }
            fn has_pending_work(&self) -> bool {
                self.inner.has_pending_work()
            }
            fn mark_down(&mut self, quiescent: bool, reason: String) {
                self.inner.mark_down(quiescent, reason);
            }
        }
        impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M>
            for RepeatingRollbackSealVault
        {
            fn backing_tier(&self) -> BackingTier {
                BackingTier::HostDdr5
            }
            fn access_vault(
                &mut self,
                _cache: &mut PrefixCache<E, M>,
                f: &mut dyn FnMut(&mut dyn BackingVault),
            ) -> Result<(), KvPagingError> {
                f(self);
                Ok(())
            }
        }

        let pages = 6;
        let mark_slots = 1;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::CarriedByMark);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let delay_seals = Arc::new(AtomicBool::new(false));
        let kv_vault = RepeatingRollbackSealVault {
            inner: family.make_kv_vault(16),
            delay_seals: Arc::clone(&delay_seals),
        };
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_max_poll_rounds_per_step(1)
        .with_mark_vault(Box::new(mark_vault));

        // 1. Capture non-aligned S1 (75 tokens = 2 pages) and vault it cleanly while seals succeed.
        let t1: Vec<u32> = (0..75u32).map(|i| 4100 + i).collect();
        let p1 = cache
            .admit_cold(&family, t1.len(), t1.len(), |ps| ServingPlacement {
                len: t1.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &p1.pages, &t1);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t1, &p1, After::default())?);
        cache.release(&family, &p1.pages)?;
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::InProgress
        );
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(cache.mark_arena_free(), mark_slots);

        // 2. Capture inactive GPU snapshot S2 (64 tokens = 1 page) filling the sole GPU MarkSlot
        //    (`mark_arena_free() == 0`) while 5 GPU KV pages remain free for S1's restore.
        let t2: Vec<u32> = (0..PAGE_ROWS as u32).map(|i| 5200 + i).collect();
        let p2 = cache
            .admit_cold(&family, t2.len(), t2.len(), |ps| ServingPlacement {
                len: t2.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &p2.pages, &t2);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t2, &p2, After::default())?);
        cache.release(&family, &p2.pages)?;
        assert_eq!(cache.mark_arena_free(), 0);
        assert_eq!(cache.pool().free(), pages - 1);

        // 3. Arm repeating rollback-and-park on every store eviction (vault stays `Active`!) and
        //    admit S1 restore from the vault.
        delay_seals.store(true, Ordering::SeqCst);
        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 matches in vault");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            placement: mut p1_restored,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S1 restore admission");
        };
        family.live_slot_marks.lock().unwrap()[1].fill(0xCC);

        // 4. Step tick-by-tick: pin S2's frame with a transient GPU fence around odd-tick
        //    rolled-back stores so odd ticks park a fresh rollback in `pending_cleanup` and even
        //    ticks' Step 1 drains it cleanly (`drained_clean == 1`); stalls MUST still accumulate
        //    monotonically without resetting on `drained_clean == 1`, and once S2 hits the
        //    per-snapshot `MAX_EVICT_STORE_FAILURES` (= 3) bound (including `PendingCleanup`
        //    rollbacks per Claude `#5651` `[NIT 3/4]`), S2 drops cleanly on card, freeing its
        //    `MarkSlot` and emitting `Ready`!
        let s2_frame = (p2.pages[0], u64::from(cache.pool().generation(p2.pages[0])));
        let expected_ready_tick = crate::shared::kv_paging::serve::MAX_EVICT_STORE_FAILURES
            .min(crate::shared::kv_paging::serve::MAX_MARK_SLOT_EVICT_STALLS);
        let max_ticks = expected_ready_tick + 2;
        let mut ticks_to_ready = None;
        let mut ready_meta = None;
        let mut drained_clean_ticks = 0usize;
        let mut prev_fence: Option<ConsumerEventId> = None;
        for tick in 1..=max_ticks {
            if let Some(ev) = prev_fence.take() {
                rt.retire_gpu_step(ev);
            }
            // Pin S2's frame on odd ticks so the rolled-back store parks in `pending_cleanup`,
            // then retire before even ticks so Step 1 drains it (`drained_clean == 1`) while Step
            // 2 rolls back cleanly — proving `drained_clean == 1` never resets stalls!
            if tick % 2 == 1 {
                prev_fence = Some(rt.pin_gpu_step(0, vec![s2_frame])?);
            }
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if rep.cleanup.drained_clean > 0 {
                drained_clean_ticks += 1;
            }
            if let Some(comp) = rep.completions.into_iter().next() {
                match comp {
                    RestoreCompletion::Ready { conversation_id, meta, resume, .. } => {
                        assert_eq!(conversation_id, c1);
                        assert_eq!(resume, t1.len());
                        ticks_to_ready = Some(tick);
                        ready_meta = meta;
                        break;
                    }
                    RestoreCompletion::Failed { reason, .. } => {
                        panic!("expected Ready via bounded retry/stall fallback, got Failed: {reason}");
                    }
                }
            }
            assert_eq!(
                rt.pending_ready_mark_restore_count(),
                1,
                "tick {tick} must keep S1 parked until retry/stall bound is reached"
            );
            assert_eq!(
                rt.mark_slot_evict_stalls(),
                tick,
                "tick {tick}: drained_clean == 1 must never reset mark_slot_evict_stalls"
            );
            assert!(rt.has_blocking_work());
            if tick % 2 == 1 {
                assert_eq!(
                    rt.coordinator().pending_cleanup_holding_card_pages_count(),
                    1,
                    "odd tick {tick} must have parked the rolled-back store tx in pending_cleanup"
                );
            }
        }
        if let Some(ev) = prev_fence.take() {
            rt.retire_gpu_step(ev);
        }

        let ready_tick = ticks_to_ready.expect(
            "parked mark-bearing restore must break out at MAX_EVICT_STORE_FAILURES despite repeated drained_clean == 1",
        );
        assert_eq!(
            ready_tick,
            expected_ready_tick,
            "breakout must fire right at min(MAX_EVICT_STORE_FAILURES, MAX_MARK_SLOT_EVICT_STALLS) ticks"
        );
        assert!(ready_tick <= max_ticks);
        assert!(
            drained_clean_ticks >= (expected_ready_tick as usize) / 2,
            "expected repeated cleanup drains on even ticks, observed {drained_clean_ticks}"
        );
        assert_eq!(rt.pending_ready_mark_restore_count(), 0);
        assert!(
            rt.coordinator().tier_health(BackingTier::HostDdr5).is_active(),
            "backing vault stayed Active throughout repeated rollbacks"
        );

        // 5. Apply ready S1 restore cleanly via `take_staging_mark_slot` fallback (byte-identical
        //    positional mark + KV rows!).
        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(
            c1,
            &mut cache,
            &family,
            &mut p1_restored,
            ready_meta.as_ref(),
            &plan1,
            &ctx1,
        )?;
        assert_eq!(p1_restored.len, t1.len());
        assert_eq!(family.live_slot_marks.lock().unwrap()[1], family.expected_mark(&t1));
        {
            let kv = family.kv_mem.lock().unwrap();
            for (pos, &tok) in t1.iter().enumerate() {
                let pg = p1_restored.pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = pg * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &kv[off..off + LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos)[..],
                    "S1 restored KV row {pos} must be byte-identical"
                );
            }
        }
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
        assert_eq!(cache.mark_arena_free(), 1);
        cache.release(&family, &p1_restored.pages)?;

        // 6. Final `poll_and_step` leaves `has_blocking_work() == false` and every GPU page +
        //    host mark slot reclaimed cleanly!
        let drain_rep = rt.poll_and_step(&mut cache, &family)?;
        assert_eq!(drain_rep.cleanup.remaining, 0);
        assert_eq!(rt.coordinator().pending_cleanup_count(), 0);
        assert!(
            !rt.has_blocking_work(),
            "has_blocking_work() must be false once parked restore promoted and cleanup drained"
        );
        assert_eq!(cache.pool().free(), pages, "all GPU KV pages returned cleanly");

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_bytes, 0);
        Ok(())
    }

    /// Review #5453 `[IMPORTANT]`: when the GPU `MarkArena` is full and a multi-unit victim
    /// (2 units with `max_evict_units_per_step = 1`) commits unit 0 cleanly (`InProgress`,
    /// `active_eviction` `None -> Some((id, 1))`) and then repeatedly exceeds the poll budget on
    /// unit 1 (`RolledBack` + parked cleanup), advancing `InProgress` on unit 0 MUST be neutral
    /// (neither penalizing healthy multi-unit evictions nor resetting `mark_slot_evict_stalls`
    /// across victim restarts). Stalls MUST accumulate monotonically to
    /// `MAX_MARK_SLOT_EVICT_STALLS`, break out deterministically at `2 *
    /// MAX_MARK_SLOT_EVICT_STALLS` ticks, apply byte-identically via `take_staging_mark_slot`
    /// fallback, and leave `has_blocking_work() == false` with zero leaked GPU pages, vault slots,
    /// or host marks!
    #[test]
    fn mark_bearing_multi_unit_partial_progress_rollback_breaks_out_via_stall_guard()
    -> anyhow::Result<()> {
        use std::collections::BTreeSet;
        use std::sync::atomic::AtomicUsize;

        struct DelayNonFirstUnitSealVault {
            inner: HostDdr5Vault,
            delayed_addrs: Arc<Mutex<BTreeSet<u64>>>,
            unit0_seals: Arc<AtomicUsize>,
            delayed_seals: Arc<AtomicUsize>,
        }
        impl BackingVault for DelayNonFirstUnitSealVault {
            fn tier(&self) -> BackingTier {
                BackingVault::tier(&self.inner)
            }
            fn health(&self) -> &TierHealth {
                self.inner.health()
            }
            fn vault_count(&self) -> usize {
                self.inner.vault_count()
            }
            fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> {
                self.inner.vault_layout(id)
            }
            fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
                self.inner.vault_geometry(id)
            }
            fn vault_capacity(&self, id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_capacity(id)
            }
            fn vault_free_slots(&self, id: u32) -> Result<u32, KvPagingError> {
                self.inner.vault_free_slots(id)
            }
            fn destination_address_space(&self, d: u32) -> u64 {
                self.inner.destination_address_space(d)
            }
            fn reserve_slot(&mut self, id: u32) -> Result<(u32, u64), KvPagingError> {
                self.inner.reserve_slot(id)
            }
            fn release_slot(&mut self, id: u32, s: u32, g: u64) -> Result<(), KvPagingError> {
                self.inner.release_slot(id, s, g)
            }
            fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
                let delayed = self.delayed_addrs.lock().unwrap();
                if !delayed.is_empty() {
                    if req.bank_ranges.iter().any(|r| delayed.contains(&r.addr)) {
                        self.delayed_seals.fetch_add(1, Ordering::SeqCst);
                        self.inner.push_fault(HostVaultFault::FailNextTicket {
                            vault_id: req.vault_id,
                            after_drives: 0,
                            quiescent: true,
                            reason: "unit 1 transient rollback".into(),
                        });
                    } else {
                        self.unit0_seals.fetch_add(1, Ordering::SeqCst);
                    }
                }
                drop(delayed);
                self.inner.submit_seal(req)
            }
            fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
                self.inner.submit_fetch(req)
            }
            fn drive(&mut self) -> Result<(), KvPagingError> {
                self.inner.drive()
            }
            fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
                self.inner.poll_ticket(ticket)
            }
            fn has_pending_work(&self) -> bool {
                self.inner.has_pending_work()
            }
            fn mark_down(&mut self, quiescent: bool, reason: String) {
                self.inner.mark_down(quiescent, reason);
            }
        }
        impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M>
            for DelayNonFirstUnitSealVault
        {
            fn backing_tier(&self) -> BackingTier {
                BackingTier::HostDdr5
            }
            fn access_vault(
                &mut self,
                _cache: &mut PrefixCache<E, M>,
                f: &mut dyn FnMut(&mut dyn BackingVault),
            ) -> Result<(), KvPagingError> {
                f(self);
                Ok(())
            }
        }

        let pages = 8;
        let mark_slots = 1;
        let family = MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::CarriedByMark);
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let delayed_addrs = Arc::new(Mutex::new(BTreeSet::new()));
        let unit0_seals = Arc::new(AtomicUsize::new(0));
        let delayed_seals = Arc::new(AtomicUsize::new(0));
        let kv_vault = DelayNonFirstUnitSealVault {
            inner: family.make_kv_vault(16),
            delayed_addrs: Arc::clone(&delayed_addrs),
            unit0_seals: Arc::clone(&unit0_seals),
            delayed_seals: Arc::clone(&delayed_seals),
        };
        let mark_vault = family.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mapper = PrefixFamilyPageMapper::from_family(&family)?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
            },
            Box::new(kv_vault),
            None,
            Box::new(mapper),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?
        .with_max_poll_rounds_per_step(1)
        .with_mark_vault(Box::new(mark_vault));

        // 1. Capture non-aligned S1 (75 tokens = 2 pages) and vault it cleanly while seals succeed.
        let t1: Vec<u32> = (0..75u32).map(|i| 6100 + i).collect();
        let p1 = cache
            .admit_cold(&family, t1.len(), t1.len(), |ps| ServingPlacement {
                len: t1.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.write_live_snapshot(0, &p1.pages, &t1);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t1, &p1, After::default())?);
        cache.release(&family, &p1.pages)?;
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::InProgress
        );
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(cache.mark_arena_free(), mark_slots);

        // 2. Capture inactive 2-unit GPU snapshot S2 (128 tokens = 2 pages) filling the sole GPU
        //    MarkSlot (`mark_arena_free() == 0`) while 6 GPU KV pages remain free for S1.
        let t2: Vec<u32> = (0..(2 * PAGE_ROWS) as u32).map(|i| 7200 + i).collect();
        let p2 = cache
            .admit_cold(&family, t2.len(), t2.len(), |ps| ServingPlacement {
                len: t2.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        assert_eq!(p2.pages.len(), 2);
        family.write_live_snapshot(0, &p2.pages, &t2);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t2, &p2, After::default())?);
        cache.release(&family, &p2.pages)?;
        assert_eq!(cache.mark_arena_free(), 0);
        assert_eq!(cache.pool().free(), pages - 2);

        // 3. Arm delay ONLY on unit 1+ of S2 (`p2.pages[1..]`) so unit 0 commits cleanly every
        //    attempt while unit 1 repeatedly exceeds poll budget, rolls back, and parks cleanup!
        {
            let mut addrs = delayed_addrs.lock().unwrap();
            for &pg in &p2.pages[1..] {
                for seg in family.page_segments(pg) {
                    addrs.insert(seg.addr);
                }
            }
        }
        let q1 = extend_query(&t1);
        let m1 = rt
            .match_vaulted_prefix(&q1, &[], false, &family.record_format(), None)
            .expect("S1 matches in vault");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), PAGE_ROWS);
        let lease1 = reserve.lease(q1.len(), 16, 1, 1024).unwrap();
        let BeginRestoreOutcome::Admitted {
            conversation_id: c1,
            placement: mut p1_restored,
            ..
        } = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease1,
            None,
            false,
            m1.snapshot_id,
            |ps| ServingPlacement { len: 0, slot: 1, pages: ps, verified_tokens: Vec::new() },
        )?
        else {
            panic!("expected S1 restore admission");
        };
        family.live_slot_marks.lock().unwrap()[1].fill(0xCC);

        // 4. Step tick-by-tick:
        //    - Odd tick `2*k - 1`: unit 0 commits cleanly (`InProgress`, `next_unit_idx == 1`),
        //      leaving `mark_slot_evict_stalls` UNCHANGED at `k - 1` (never reset on restart!),
        //      while Step 1 drains the prior even tick's parked unit-1 cleanup (`drained_clean == 1`).
        //    - Even tick `2*k`: unit 1 fails quiescently under a transient GPU fence, rolling back
        //      and parking cleanup, advancing stalls & per-snapshot failures to `k`.
        //    - On tick `2 * min(MAX_EVICT_STORE_FAILURES, MAX_MARK_SLOT_EVICT_STALLS)` (= 6 with
        //      `MAX_EVICT_STORE_FAILURES == 3` and `PendingCleanup` rollbacks counted per Claude
        //      `#5651` `[NIT 3/4]`), S2 drops cleanly on card and breakout fires deterministically!
        let s2_unit1_frame = (p2.pages[1], u64::from(cache.pool().generation(p2.pages[1])));
        let bound_cycles = crate::shared::kv_paging::serve::MAX_EVICT_STORE_FAILURES
            .min(crate::shared::kv_paging::serve::MAX_MARK_SLOT_EVICT_STALLS);
        let expected_ready_tick = 2 * bound_cycles;
        let max_ticks = expected_ready_tick + 4;
        let mut ticks_to_ready = None;
        let mut ready_meta = None;
        let mut drained_clean_ticks = 0usize;
        let mut unit1_fence: Option<ConsumerEventId> = None;
        for tick in 1..=max_ticks {
            if tick % 2 == 1 {
                if let Some(ev) = unit1_fence.take() {
                    rt.retire_gpu_step(ev);
                }
            } else {
                unit1_fence = Some(rt.pin_gpu_step(0, vec![s2_unit1_frame])?);
            }
            let rep = rt.poll_and_step(&mut cache, &family)?;
            if rep.cleanup.drained_clean > 0 {
                drained_clean_ticks += 1;
            }
            if let Some(comp) = rep.completions.into_iter().next() {
                match comp {
                    RestoreCompletion::Ready { conversation_id, meta, resume, .. } => {
                        assert_eq!(conversation_id, c1);
                        assert_eq!(resume, t1.len());
                        ticks_to_ready = Some(tick);
                        ready_meta = meta;
                        break;
                    }
                    RestoreCompletion::Failed { reason, .. } => {
                        panic!("expected Ready via bounded retry/stall fallback, got Failed: {reason}");
                    }
                }
            }
            assert_eq!(
                rt.pending_ready_mark_restore_count(),
                1,
                "tick {tick} must keep S1 parked until retry/stall bound is reached"
            );
            assert!(rt.has_blocking_work());
            if tick % 2 == 1 {
                // Unit 0 committed cleanly -> advancing `InProgress` must be neutral!
                let expected_stalls = tick / 2;
                assert_eq!(
                    rt.coordinator()
                        .active_eviction()
                        .expect("odd tick must have active eviction after unit 0 commit")
                        .next_unit_idx,
                    1,
                    "tick {tick} must advance S2 to unit 1"
                );
                assert_eq!(
                    rt.mark_slot_evict_stalls(),
                    expected_stalls,
                    "tick {tick}: unit 0 restart must neither reset nor increment stalls"
                );
            } else {
                // Unit 1 rolled back and parked cleanup -> stalls increment monotonically!
                let expected_stalls = tick / 2;
                assert!(
                    rt.coordinator().active_eviction().is_none(),
                    "even tick {tick} must drop active eviction on unit 1 rollback"
                );
                assert_eq!(
                    rt.coordinator().pending_cleanup_holding_card_pages_count(),
                    1,
                    "even tick {tick} must park unit 1 rollback tx in pending_cleanup"
                );
                assert_eq!(
                    rt.mark_slot_evict_stalls(),
                    expected_stalls,
                    "tick {tick}: unit 1 rollback must accumulate stalls monotonically"
                );
            }
        }

        let ready_tick = ticks_to_ready.expect(
            "parked mark-bearing restore must break out deterministically despite repeated unit 0 restarts",
        );
        assert_eq!(
            ready_tick, expected_ready_tick,
            "breakout must fire right at 2 * min(MAX_EVICT_STORE_FAILURES, MAX_MARK_SLOT_EVICT_STALLS) ticks"
        );
        assert_eq!(
            unit0_seals.load(Ordering::SeqCst),
            bound_cycles as usize,
            "unit 0 must have committed once per restart cycle"
        );
        assert_eq!(
            delayed_seals.load(Ordering::SeqCst),
            bound_cycles as usize,
            "unit 1 must have rolled back once per restart cycle"
        );
        assert_eq!(
            drained_clean_ticks,
            (bound_cycles as usize) - 1,
            "ticks 3, 5, ..., {} each drained the prior rollback cleanup",
            expected_ready_tick - 1
        );
        assert_eq!(rt.pending_ready_mark_restore_count(), 0);
        assert_eq!(rt.mark_slot_evict_stalls(), 0);
        if let Some(ev) = unit1_fence.take() {
            rt.retire_gpu_step(ev);
        }
        assert!(
            rt.coordinator().tier_health(BackingTier::HostDdr5).is_active(),
            "backing vault stayed Active throughout repeated multi-unit rollbacks"
        );

        // 5. Apply ready S1 restore cleanly via `take_staging_mark_slot` fallback (byte-identical
        //    positional mark + KV rows!).
        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(
            c1,
            &mut cache,
            &family,
            &mut p1_restored,
            ready_meta.as_ref(),
            &plan1,
            &ctx1,
        )?;
        assert_eq!(p1_restored.len, t1.len());
        assert_eq!(family.live_slot_marks.lock().unwrap()[1], family.expected_mark(&t1));
        {
            let kv = family.kv_mem.lock().unwrap();
            for (pos, &tok) in t1.iter().enumerate() {
                let pg = p1_restored.pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = pg * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &kv[off..off + LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos)[..],
                    "S1 restored KV row {pos} must be byte-identical"
                );
            }
        }
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
        assert_eq!(cache.mark_arena_free(), 1);
        cache.release(&family, &p1_restored.pages)?;

        // 6. Final `poll_and_step` drains tick `expected_ready_tick`'s parked unit 1 rollback tx,
        //    leaving `has_blocking_work() == false` and zero leaked pages, vault slots, or marks!
        let drain_rep = rt.poll_and_step(&mut cache, &family)?;
        assert_eq!(drain_rep.cleanup.drained_clean, 1);
        assert_eq!(drain_rep.cleanup.remaining, 0);
        assert_eq!(rt.coordinator().pending_cleanup_count(), 0);
        assert_eq!(rt.coordinator().unreleased_vault_slot_count(), 0);
        assert!(
            !rt.has_blocking_work(),
            "has_blocking_work() must be false once parked restore promoted and cleanup drained"
        );
        assert_eq!(cache.pool().free(), pages, "all GPU KV pages returned cleanly");

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(rt.mark_vault_stats().unwrap().used_slots, 0);
        assert_eq!(rt.mark_vault_stats().unwrap().used_bytes, 0);
        Ok(())
    }

    #[test]
    fn begin_vaulted_restore_drains_pending_bms_seal_on_freed_nondirty_page() -> anyhow::Result<()> {
        // Manual review #52431 [IMPORTANT] 1 regression:
        // A BMS request (e.g. GLM-5.4 `OpenPageRows::CarriedByMark`) queues an async GPU commit
        // seal on its CUDA stream, then ends without a turn snapshot and releases its pages with
        // `dirty == false` so `PrefixCache::release` does NOT call `family.drain()`. Before any
        // unordered RDMA/host restore copy writes onto those reallocated pages, `begin_vaulted_restore`
        // MUST call `family.drain()` unconditionally so the late seal completes first and can
        // never overwrite restored KV bytes.
        struct PendingBmsSealFamily {
            inner: MarkSimFamily,
            /// Queued async GPU BMS seals: `(page, stale_fill_byte)` executed only when `drain()` runs.
            pending_seals: Arc<Mutex<Vec<(u32, u8)>>>,
            drain_calls: Arc<AtomicUsize>,
            fail_next_drain: Arc<AtomicBool>,
        }

        impl PrefixFamily<()> for PendingBmsSealFamily {
            type Placement = ServingPlacement;

            fn layout(&self) -> FamilyLayout {
                self.inner.layout()
            }
            fn kv_tier_spec(&self) -> CoreSpec {
                self.inner.kv_tier_spec()
            }
            fn pages<'p>(&self, p: &'p ServingPlacement) -> &'p [u32] {
                self.inner.pages(p)
            }
            fn commit_point(&self, p: &ServingPlacement) -> usize {
                self.inner.commit_point(p)
            }
            fn capture(&self, mark: MarkSlot, p: &ServingPlacement, len: usize) -> Result<(), BoxError> {
                self.inner.capture(mark, p, len)
            }
            fn restore(
                &self,
                mark: Option<MarkSlot>,
                p: &mut ServingPlacement,
                len: usize,
            ) -> Result<(), BoxError> {
                self.inner.restore(mark, p, len)
            }
            fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
                self.inner.copy_rows(copy)
            }
            fn drain(&self) -> Result<(), BoxError> {
                self.drain_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_next_drain.swap(false, Ordering::SeqCst) {
                    return Err("injected GPU stream drain failure".into());
                }
                let seals = std::mem::take(&mut *self.pending_seals.lock().unwrap());
                if !seals.is_empty() {
                    let mut kv = self.inner.kv_mem.lock().unwrap();
                    for (pg, fill) in seals {
                        let off = pg as usize * LATENT_PAGE_BYTES;
                        kv[off..off + LATENT_PAGE_BYTES].fill(fill);
                    }
                }
                Ok(())
            }
            fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
                self.inner.page_segments(page)
            }
            fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
                self.inner.mark_segments(mark)
            }
        }

        let pages = 4;
        let mark_slots = 2;
        let pending_seals = Arc::new(Mutex::new(Vec::new()));
        let drain_calls = Arc::new(AtomicUsize::new(0));
        let fail_next_drain = Arc::new(AtomicBool::new(false));
        let family = PendingBmsSealFamily {
            inner: MarkSimFamily::new(pages, mark_slots, 4, OpenPageRows::CarriedByMark),
            pending_seals: Arc::clone(&pending_seals),
            drain_calls: Arc::clone(&drain_calls),
            fail_next_drain: Arc::clone(&fail_next_drain),
        };
        let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 4, mark_slots, keep_logits: true, min_tokens: 64 },
            None,
        )?;
        let mark_vault = family.inner.make_mark_vault((4 * MARK_BYTES) as u64)?;
        let mut rt = build_mark_runtime(&family.inner, 8, mark_vault);

        // 1. Capture and vault BMS snapshot S1 (75 tokens = 2 pages) to Host DDR5, freeing all
        //    GPU KV pages (`free == 4`).
        let t1: Vec<u32> = (0..75u32).map(|i| 8100 + i).collect();
        let p1 = cache
            .admit_cold(&family, t1.len(), t1.len(), |ps| ServingPlacement {
                len: t1.len(),
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        family.inner.write_live_snapshot(0, &p1.pages, &t1);
        assert!(cache.capture(&family, SnapshotKind::Turn, &t1, &p1, After::default())?);
        cache.release(&family, &p1.pages)?;
        assert_eq!(
            rt.ensure_free_pages(&mut cache, &family, pages, None)?,
            EvictStepResult::Sufficient
        );
        assert_eq!(cache.pool().free(), pages);

        // 2. Simulate an unrelated BMS request R2 that uses GPU pages, queues async GPU commit
        //    seals on all of them (stale 0xDD bytes), and terminates WITHOUT a turn snapshot.
        //    `PrefixCache::release` sees `dirty == false` and does NOT drain the stream.
        let r2 = cache
            .admit_cold(&family, pages * PAGE_ROWS, pages * PAGE_ROWS, |ps| ServingPlacement {
                len: pages * PAGE_ROWS,
                slot: 1,
                pages: ps,
                verified_tokens: Vec::new(),
            })?
            .placement;
        {
            let mut seals = pending_seals.lock().unwrap();
            for &pg in &r2.pages {
                seals.push((pg, 0xDD));
            }
        }
        let drains_before_release = drain_calls.load(Ordering::SeqCst);
        cache.release(&family, &r2.pages)?;
        assert_eq!(
            drain_calls.load(Ordering::SeqCst),
            drains_before_release,
            "PrefixCache::release with dirty == false must reproduce the non-draining release path"
        );
        assert_eq!(
            pending_seals.lock().unwrap().len(),
            pages,
            "async BMS seals must still be queued on the GPU stream after non-dirty release"
        );
        assert_eq!(cache.pool().free(), pages);

        // 3. Returning S1 request: first inject a `family.drain()` failure to verify fail-closed
        //    behavior with zero destination pages leaked and zero restores admitted.
        let mut q1 = t1.clone();
        q1.extend_from_slice(&[9991, 9992]);
        let hit = rt
            .match_vaulted_prefix(&q1, &[], true, &family.record_format(), None)
            .expect("vaulted BMS snapshot S1 must match");
        let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), PAGE_ROWS);
        let lease = reserve.lease(q1.len(), 16, 1, 256).unwrap();

        fail_next_drain.store(true, Ordering::SeqCst);
        let drain_err = rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            hit.snapshot_id,
            |ps| ServingPlacement {
                len: 0,
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            },
        );
        assert!(
            matches!(drain_err, Err(KvPagingError::Prefix(ref msg)) if msg.contains("injected GPU stream drain failure")),
            "begin_vaulted_restore must fail closed on family.drain() error"
        );
        assert_eq!(cache.pool().free(), pages, "drain failure must not leak card pages");
        assert!(rt.coordinator().active_restore_ids().is_empty());
        assert_eq!(pending_seals.lock().unwrap().len(), pages);

        // 4. Retry `begin_vaulted_restore` with healthy `family.drain()`: unconditional drain MUST
        //    flush every pending BMS seal BEFORE any restore copy starts, so once the vaulted
        //    restore lands, NO late seal remains queued and every restored KV + mark byte matches.
        let drains_before_restore = drain_calls.load(Ordering::SeqCst);
        let (conv_id, mut p1_restored) = match rt.begin_vaulted_restore(
            &mut cache,
            &family,
            &mut reserve,
            &[],
            &lease,
            None,
            false,
            hit.snapshot_id,
            |ps| ServingPlacement {
                len: 0,
                slot: 0,
                pages: ps,
                verified_tokens: Vec::new(),
            },
        )? {
            BeginRestoreOutcome::Admitted { conversation_id, placement, .. } => {
                (conversation_id, placement)
            }
            BeginRestoreOutcome::Waiting => anyhow::bail!("expected Admitted, got Waiting"),
            BeginRestoreOutcome::SnapshotUnavailable => {
                anyhow::bail!("expected Admitted, got SnapshotUnavailable")
            }
        };
        assert_eq!(
            drain_calls.load(Ordering::SeqCst),
            drains_before_restore + 1,
            "begin_vaulted_restore must unconditionally call family.drain() before restore fetch"
        );
        assert!(
            pending_seals.lock().unwrap().is_empty(),
            "all pending async BMS seals must have completed before restore fetch writes destination pages"
        );

        // Complete the restore and verify every KV row and positional mark is intact (no 0xDD overwrite).
        let mut ready_meta = None;
        let mut reached_ready = false;
        for _ in 0..8 {
            let rep = rt.poll_and_step(&mut cache, &family)?;
            for comp in rep.completions {
                match comp {
                    RestoreCompletion::Ready { conversation_id, meta, resume, .. }
                        if conversation_id == conv_id =>
                    {
                        assert_eq!(resume, t1.len());
                        ready_meta = meta;
                        reached_ready = true;
                        break;
                    }
                    RestoreCompletion::Failed { reason, .. } => {
                        anyhow::bail!("unexpected restore failure: {reason}");
                    }
                    _ => {}
                }
            }
            if reached_ready {
                break;
            }
        }
        assert!(reached_ready, "S1 restore must reach Ready");
        let plan1 = exact_restore_plan(&cache, t1.len(), q1.len());
        let ctx1 = RestoreContext { native_tokens: &q1, media: &[], approximate_from: None };
        rt.apply_ready_restore(
            conv_id,
            &mut cache,
            &family,
            &mut p1_restored,
            ready_meta.as_ref(),
            &plan1,
            &ctx1,
        )?;
        assert_eq!(p1_restored.len, t1.len());
        assert_eq!(family.inner.live_slot_marks.lock().unwrap()[0], family.inner.expected_mark(&t1));
        {
            let kv = family.inner.kv_mem.lock().unwrap();
            for (pos, &tok) in t1.iter().enumerate() {
                let pg = p1_restored.pages[pos / PAGE_ROWS] as usize;
                let row = pos % PAGE_ROWS;
                let off = pg * LATENT_PAGE_BYTES + row * LATENT_ROW_BYTES;
                assert_eq!(
                    &kv[off..off + LATENT_ROW_BYTES],
                    &expected_latent_row(tok, pos)[..],
                    "restored KV row {pos} must not be overwritten by late BMS seal"
                );
            }
        }
        // Disconnect after the transport has finished, with a dirty cache. A failed
        // release must remove the state slot from admission even without a live copy.
        assert!(cache.capture(&family, SnapshotKind::Turn, &t1, &p1_restored, After::default())?);
        fail_next_drain.store(true, Ordering::SeqCst);
        let cancelled = rt.cancel_restore(conv_id, 0, p1_restored.pages.clone(), &mut cache, &family);
        assert!(matches!(cancelled, Err(KvPagingError::Prefix(_))));
        assert_eq!(rt.quarantined_state_slot_count(), 1);
        // The simulated failure is one-shot. Clean up after a successful retry.
        cache.release(&family, &p1_restored.pages)?;
        cache.clear(&family)?;
        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(cache.pool().free(), pages);
        Ok(())
    }

    /// Claude `#53988` `[IMPORTANT] #2` + OCR `#5593` #4: on a page-aligned partial-reuse family
    /// (`ReuseRule::paged(64)`), evicting a Turn that shares pages with its retained Prompt MUST
    /// preserve the Prompt on card so BOTH exact regenerate (with retained `After` logits) AND
    /// branching at the Prompt hit 100% of the Prompt instead of missing cold.
    #[test]
    fn kv_tier_paged_family_keeps_prompt_for_regenerate_and_branch() -> anyhow::Result<()> {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 8 * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let mut family = SimulatedKvFamily::new(8, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        family.layout.rule = cuteafd_core::prefix::ReuseRule::paged(PAGE_ROWS);
        assert!(family.layout().reuse().partial());
        assert!(family.layout().reuse().replay.is_none());
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 1,
                mark_slots: 0,
                keep_logits: true,
                min_tokens: 64,
            },
            None,
        )?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 4,
            },
            Box::new(vault),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?;

        let prompt: Vec<u32> = (1..=128).collect();
        let mut turn = prompt.clone();
        turn.extend(501..=564);
        let adm = cache.admit_cold(&family, turn.len(), turn.len(), |pages| ServingPlacement {
            len: prompt.len(),
            slot: 0,
            pages,
            verified_tokens: turn.clone(),
        })?;
        let mut p = adm.placement;
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Prompt,
            &prompt,
            &[],
            &p,
            After { logits: Some(Arc::from([0.25f32, 0.75])), greedy: Some(1) },
        )?);
        p.len = turn.len();
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Turn,
            &turn,
            &[],
            &p,
            After::default(),
        )?);
        cache.release(&family, &p.pages)?;

        // Turn bank is full (`entries == 1`): evicting strictly from the Turn bank MUST NOT
        // retire the shared Prompt (which the vault cannot serve as a strict prefix of Turn!).
        let step = rt.ensure_capture_room(&mut cache, &family, SnapshotKind::Turn)?;
        assert_eq!(step, EvictStepResult::Sufficient);
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Turn), 0);
        assert_eq!(
            cache.retained_bank_entries(SnapshotKind::Prompt),
            1,
            "Prompt MUST remain on card when Turn shares its pages"
        );
        // Exact regenerate (greedy & sampled) hits all 128 tokens of Prompt on card!
        assert_eq!(cache.peek(&prompt, false), 128);
        assert_eq!(cache.peek(&prompt, true), 128);
        // Branch at Prompt hits all 128 tokens of Prompt on card!
        let mut branch = prompt.clone();
        branch.extend(901..=910);
        assert_eq!(cache.peek(&branch, false), 128);

        // Now Prompt is sole owner of its 2 pages: vaulting Prompt succeeds and serves BOTH
        // exact regenerate (preserving `After` logits!) and branch straight from the vault!
        let step_p = rt.ensure_capture_room(&mut cache, &family, SnapshotKind::Prompt)?;
        assert_eq!(step_p, EvictStepResult::Sufficient);
        assert_eq!(cache.retained_bank_entries(SnapshotKind::Prompt), 0);
        let id = family.record_format();
        let m_regen = rt
            .match_vaulted_prefix(&prompt, &[], true, &id, None)
            .expect("vaulted Prompt must serve exact regenerate");
        assert_eq!(m_regen.resume, 128);
        assert!(m_regen.exact_whole_prompt);
        let m_branch = rt
            .match_vaulted_prefix(&branch, &[], false, &id, None)
            .expect("vaulted Prompt must serve branch at Prompt frontier");
        assert_eq!(m_branch.resume, 128);
        assert!(!m_branch.exact_whole_prompt);

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        Ok(())
    }

    /// Claude `#53988` `[NIT] 6`: persistent transient store failures (`Rejected` on `submit_seal`
    /// OR quiescent `VaultStatus::Failed` while the backing vault stays `Active`) MUST be bounded
    /// by `MAX_EVICT_STORE_FAILURES`: attempts `1..MAX` fail/roll back normally, and attempt
    /// `#MAX` cleanly drops the blocked inactive card snapshot (`card_clean_drops += 1`) and
    /// returns `Sufficient` so waiting requests never stall indefinitely.
    #[test]
    fn kv_tier_persistent_store_failures_drop_victim_after_bounded_retries() -> anyhow::Result<()> {
        for (inject_reject, shared) in [(true, false), (false, false), (true, true), (false, true)] {
            let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
            let layouts = [
                KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
            ];
            let vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
                &layouts,
                true,
                Some(Arc::clone(&dev_mem)),
            )?);
            let ctrl = vault.shared();
            let family = SimulatedKvFamily::new(4, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
            let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> =
                PrefixCache::new(
                    family.layout(),
                    PrefixConfig {
                        entries: 4,
                        mark_slots: 0,
                        keep_logits: false,
                        min_tokens: 64,
                    },
                    None,
                )?;
            let mut rt = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(vault),
                None,
                Box::new(DualBankMapper::new(0, 0)),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?;

            let target_free = if shared { 3 } else { 4 };
            let len = if shared { 128 } else { 64 };
            let tokens: Vec<u32> = (10..10 + len as u32).collect();
            let mut adm = cache.admit_cold(&family, len, len, |pages| ServingPlacement {
                len: 64,
                slot: 0,
                pages,
                verified_tokens: tokens.clone(),
            })?;
            let keep = if shared {
                assert!(cache.capture_media(
                    &family,
                    SnapshotKind::Prompt,
                    &tokens[..64],
                    &[],
                    &adm.placement,
                    After::default(),
                )?);
                adm.placement.len = len;
                Some(cache.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap())
            } else {
                None
            };
            assert!(cache.capture_media(
                &family,
                SnapshotKind::Turn,
                &tokens,
                &[],
                &adm.placement,
                After::default(),
            )?);
            cache.release(&family, &adm.placement.pages)?;
            assert_eq!(cache.pool().free(), target_free - 1);

            // Inject `MAX_EVICT_STORE_FAILURES` (= 3) consecutive transient store failures while
            // the vault remains `Active`.
            let max_failures = crate::shared::kv_paging::serve::MAX_EVICT_STORE_FAILURES;
            assert_eq!(max_failures, 3, "MAX_EVICT_STORE_FAILURES must be 3 per Claude #5651 [NIT 3]");
            for attempt in 1..=max_failures {
                if inject_reject {
                    ctrl.lock().unwrap().push_fault(HostVaultFault::RejectNextSubmit {
                        vault_id: 0,
                        reason: format!("persistent reject #{attempt}"),
                    });
                } else {
                    ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
                        vault_id: 0,
                        after_drives: 1,
                        quiescent: true,
                        reason: format!("persistent quiescent store fail #{attempt}"),
                    });
                }
                let res = rt.ensure_free_halves_step(&mut cache, &family, [target_free, 0], keep);
                if attempt < max_failures {
                    if inject_reject {
                        assert!(
                            matches!(
                                &res,
                                Err(KvPagingError::Rejected(msg)) if msg.contains("persistent reject")
                            ) || matches!(
                                &res,
                                Ok(EvictStepResult::RolledBack { reason }) if reason.contains("persistent reject")
                            ),
                            "attempt {attempt} < MAX must surface rejected store failure (got {res:?})"
                        );
                    } else {
                        assert!(
                            matches!(
                                &res,
                                Ok(EvictStepResult::RolledBack { reason }) if reason.contains("persistent quiescent store fail")
                            ),
                            "attempt {attempt} < MAX must surface RolledBack (got {res:?})"
                        );
                    }
                    assert_eq!(cache.pool().free(), target_free - 1, "snapshot stays on card before retry limit");
                } else {
                    assert_eq!(
                        res?,
                        EvictStepResult::Sufficient,
                        "attempt #{attempt} == MAX must fall back to clean card drop and free pages"
                    );
                    assert_eq!(cache.pool().free(), target_free);
                    assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
                    assert!(rt.coordinator().tier_health(BackingTier::HostDdr5).is_active());
                }
            }
            if let Some(anchor) = keep {
                assert!(cache.has_vault_prefix(anchor, 1));
                assert_eq!(cache.pool().refs(adm.placement.pages[0]), 1);
                assert_eq!(cache.peek(&tokens, false), 64);
                cache.evict_snapshot(&family, anchor)?;
            }
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
            assert_eq!(cache.pool().free(), 4);
        }
        Ok(())
    }

    /// Claude `#5651` `[NIT 1]`: `evict_store_failures` MUST be tracked per card snapshot
    /// (`EntryId`), never as a single global counter — so victim A failing twice never causes a
    /// different victim B to be dropped on B's first transient failure, successful/dropped
    /// victims clear their entry, and tier failover clears the map.
    #[test]
    fn kv_tier_evict_store_failures_are_tracked_per_snapshot() -> anyhow::Result<()> {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ctrl = vault.shared();
        let family = SimulatedKvFamily::new(4, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 4,
                mark_slots: 0,
                keep_logits: false,
                min_tokens: 64,
            },
            None,
        )?;
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 4,
            },
            Box::new(vault),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?;

        // Capture two distinct sole-owner snapshots: A (older) and B (newer).
        let tok_a: Vec<u32> = (10..74).collect();
        let adm_a = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64,
            slot: 0,
            pages,
            verified_tokens: tok_a.clone(),
        })?;
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Turn,
            &tok_a,
            &[],
            &adm_a.placement,
            After::default(),
        )?);
        cache.release(&family, &adm_a.placement.pages)?;
        let id_a = cache.freeing_victim_snapshot(None).expect("victim A").id;

        let tok_b: Vec<u32> = (100..164).collect();
        let adm_b = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64,
            slot: 0,
            pages,
            verified_tokens: tok_b.clone(),
        })?;
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Turn,
            &tok_b,
            &[],
            &adm_b.placement,
            After::default(),
        )?);
        cache.release(&family, &adm_b.placement.pages)?;
        let id_b = cache.freeing_victim_snapshot(Some(id_a)).expect("victim B").id;
        assert_ne!(id_a, id_b);
        assert_eq!(cache.pool().free(), 2);

        // Fail victim A twice (2 < MAX = 3).
        for attempt in 1..=2 {
            ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
                vault_id: 0,
                after_drives: 1,
                quiescent: true,
                reason: format!("victim A transient fail #{attempt}"),
            });
            let res = rt.ensure_free_halves_step(&mut cache, &family, [4, 0], None)?;
            assert!(matches!(res, EvictStepResult::RolledBack { .. }));
        }
        assert_eq!(rt.evict_store_failure_count(id_a), 2);
        assert_eq!(rt.evict_store_failure_count(id_b), 0);
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);

        // Now fail victim B ONCE (protecting A via `keep = Some(id_a)`): B MUST NOT be dropped on
        // its first failure even though A already accumulated 2 failures!
        ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 1,
            quiescent: true,
            reason: "victim B first transient fail".into(),
        });
        let res_b1 = rt.ensure_free_halves_step(&mut cache, &family, [4, 0], Some(id_a))?;
        assert!(
            matches!(res_b1, EvictStepResult::RolledBack { .. }),
            "victim B must NOT be dropped on its first failure after victim A failed twice (got {res_b1:?})"
        );
        assert_eq!(cache.pool().free(), 2, "both A and B must remain on card");
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);
        assert_eq!(rt.evict_store_failure_count(id_a), 2);
        assert_eq!(rt.evict_store_failure_count(id_b), 1);

        // Third failure on A drops ONLY A cleanly and clears A's counter, leaving B intact at 1.
        ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 1,
            quiescent: true,
            reason: "victim A third transient fail".into(),
        });
        let res_a3 = rt.ensure_free_halves_step(&mut cache, &family, [3, 0], None)?;
        assert_eq!(res_a3, EvictStepResult::Sufficient);
        assert_eq!(cache.pool().free(), 3);
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
        assert_eq!(rt.evict_store_failure_count(id_a), 0);
        assert_eq!(rt.evict_store_failure_count(id_b), 1);

        // Healthy vault move on B clears B's counter as well.
        let res_b_ok = rt.ensure_free_halves_step(&mut cache, &family, [4, 0], None)?;
        assert_eq!(res_b_ok, EvictStepResult::Sufficient);
        assert_eq!(cache.pool().free(), 4);
        assert_eq!(rt.evict_store_failure_count(id_b), 0);
        assert_eq!(rt.evict_store_failures_len(), 0);

        // Capture C, accumulate 1 failure, then trigger tier failover -> map clears.
        let tok_c: Vec<u32> = (200..264).collect();
        let adm_c = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
            len: 64,
            slot: 0,
            pages,
            verified_tokens: tok_c.clone(),
        })?;
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Turn,
            &tok_c,
            &[],
            &adm_c.placement,
            After::default(),
        )?);
        cache.release(&family, &adm_c.placement.pages)?;
        let id_c = cache.freeing_victim_snapshot(None).expect("victim C").id;
        ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 1,
            quiescent: true,
            reason: "victim C transient fail".into(),
        });
        assert!(matches!(
            rt.ensure_free_halves_step(&mut cache, &family, [4, 0], None)?,
            EvictStepResult::RolledBack { .. }
        ));
        assert_eq!(rt.evict_store_failure_count(id_c), 1);
        let _ = rt.handle_tier_failure(&mut cache, &family, BackingTier::HostDdr5, true, "failover", &[], &[]);
        assert_eq!(rt.evict_store_failures_len(), 0);

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        Ok(())
    }

    /// Claude `#5651` `[NIT 2]` + `#1622` seam: non-fault card-side eviction rollbacks —
    /// including `"eviction victim changed or acquired a new reference between steps"`
    /// (`manager.rs:1640`), `keep == Some(entry_id)` (when an anchor's eviction is already in
    /// progress), and a missing/disappeared anchor entry — MUST NOT increment
    /// `evict_store_failures` or trigger the retry-limit clean drop.
    #[test]
    fn kv_tier_card_race_rollbacks_do_not_increment_evict_store_failures() -> anyhow::Result<()> {
        let dev_mem = Arc::new(Mutex::new(vec![0u8; 6 * PAGE_STRIDE]));
        let layouts = [
            KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
            KvVaultLayout::new(16, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
        ];
        let vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
            &layouts,
            true,
            Some(Arc::clone(&dev_mem)),
        )?);
        let ctrl = vault.shared();
        let family = SimulatedKvFamily::new(6, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> = PrefixCache::new(
            family.layout(),
            PrefixConfig {
                entries: 4,
                mark_slots: 0,
                keep_logits: false,
                min_tokens: 64,
            },
            None,
        )?;
        // `max_evict_units_per_step = 1` so a 2-page snapshot parks mid-eviction between steps!
        let mut rt = KvTierRuntime::new(
            KvTierConfig {
                mode: KvTierMode::HostDdr5,
                native_unit_rows: PAGE_ROWS as u16,
                max_restore_units_per_step: 4,
                max_evict_units_per_step: 1,
            },
            Box::new(vault),
            None,
            Box::new(DualBankMapper::new(0, 0)),
            None,
            WakeSignal::new(),
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(AtomicBool::new(false)),
        )?;

        let tok_a: Vec<u32> = (10..138).collect(); // 128 tokens = 2 pages/units
        let adm_a = cache.admit_cold(&family, 128, 128, |pages| ServingPlacement {
            len: 128,
            slot: 0,
            pages,
            verified_tokens: tok_a.clone(),
        })?;
        assert!(cache.capture_media(
            &family,
            SnapshotKind::Turn,
            &tok_a,
            &[],
            &adm_a.placement,
            After::default(),
        )?);
        cache.release(&family, &adm_a.placement.pages)?;
        let id_a = cache.freeing_victim_snapshot(None).expect("victim A").id;
        assert_eq!(cache.pool().free(), 4);

        // (a) Repeat > MAX_EVICT_STORE_FAILURES (= 3) times: victim acquires a new live reference
        //     between steps -> `manager.rs:1640` `EvictRollbackKind::CardRace`!
        let mut fork_q = tok_a.clone();
        fork_q.extend(500..508);
        for round in 1..=5 {
            let step1 = rt.ensure_free_halves_step(&mut cache, &family, [6, 0], None)?;
            assert_eq!(step1, EvictStepResult::InProgress, "round {round}: unit 0 parked");
            assert_eq!(rt.coordinator().active_eviction().map(|a| a.entry_id), Some(id_a));

            // Acquire a live reference on A between eviction steps!
            let forked = cache.admit_media(&family, &fork_q, &[], 136, true, |pages| ServingPlacement {
                len: 0,
                slot: 0,
                pages,
                verified_tokens: Vec::new(),
            })?;
            let step2 = rt.ensure_free_halves_step(&mut cache, &family, [6, 0], None)?;
            assert!(
                matches!(
                    &step2,
                    EvictStepResult::RolledBack { reason }
                        if reason.contains("eviction victim changed or acquired a new reference between steps")
                ),
                "round {round}: expected card-race rollback (got {step2:?})"
            );
            assert_eq!(
                rt.evict_store_failure_count(id_a),
                0,
                "round {round}: card-race rollback MUST NOT increment evict_store_failures"
            );
            assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);
            assert!(cache.snapshot_entry_meta(id_a).is_some(), "A must stay intact on card");
            cache.release(&family, &forked.placement.pages)?;
        }

        // (b) Repeat > MAX_EVICT_STORE_FAILURES times: `keep == Some(id_a)` while A's eviction is
        //     in progress (`#1622` anchor keep seam) -> MUST NOT increment `evict_store_failures`!
        for round in 1..=5 {
            let step1 = rt.ensure_free_halves_step(&mut cache, &family, [6, 0], None)?;
            assert_eq!(step1, EvictStepResult::InProgress, "keep round {round}: unit 0 parked");
            assert_eq!(rt.coordinator().active_eviction().map(|a| a.entry_id), Some(id_a));

            let step2 = rt.ensure_free_halves_step(&mut cache, &family, [6, 0], Some(id_a))?;
            assert!(
                matches!(step2, EvictStepResult::RolledBack { .. }),
                "keep round {round}: expected keep card-race rollback (got {step2:?})"
            );
            assert_eq!(
                rt.evict_store_failure_count(id_a),
                0,
                "keep round {round}: keep == entry_id rollback MUST NOT increment evict_store_failures"
            );
            assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);
            assert!(cache.snapshot_entry_meta(id_a).is_some(), "protected keep entry must stay intact");
        }

        // (c) Direct helper check for missing/gone anchor classification (`#1622` seam).
        assert!(crate::shared::kv_paging::serve::is_card_race_rollback(
            EvictRollbackKind::CardRace,
            Some(id_a),
            None,
            false,
            "eviction victim changed or acquired a new reference between steps",
        ));
        assert!(crate::shared::kv_paging::serve::is_card_race_rollback(
            EvictRollbackKind::StoreFailure,
            Some(id_a),
            Some(id_a),
            false,
            "protected anchor",
        ));
        assert!(crate::shared::kv_paging::serve::is_card_race_rollback(
            EvictRollbackKind::StoreFailure,
            Some(id_a),
            None,
            true,
            "missing entry",
        ));
        assert!(crate::shared::kv_paging::serve::is_card_race_rollback(
            EvictRollbackKind::StoreFailure,
            Some(id_a),
            None,
            false,
            "vault restore anchor disappeared",
        ));
        assert!(!crate::shared::kv_paging::serve::is_card_race_rollback(
            EvictRollbackKind::StoreFailure,
            Some(id_a),
            None,
            false,
            "persistent quiescent store fail",
        ));

        // (d) Victim disappears from cache mid-eviction after 1 prior real store failure ->
        //     card-race rollback prunes the stale failure counter and does not double-drop.
        ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
            vault_id: 0,
            after_drives: 1,
            quiescent: true,
            reason: "real transient store fail".into(),
        });
        assert!(matches!(
            rt.ensure_free_halves_step(&mut cache, &family, [6, 0], None)?,
            EvictStepResult::RolledBack { .. }
        ));
        assert_eq!(rt.evict_store_failure_count(id_a), 1);

        assert_eq!(
            rt.ensure_free_halves_step(&mut cache, &family, [6, 0], None)?,
            EvictStepResult::InProgress
        );
        assert!(cache.evict_snapshot(&family, id_a)?);
        let gone_res = rt.ensure_free_halves_step(&mut cache, &family, [7, 0], None)?;
        assert!(matches!(gone_res, EvictStepResult::RolledBack { .. }));
        assert_eq!(rt.evict_store_failure_count(id_a), 0);
        assert_eq!(rt.evict_store_failures_len(), 0);
        assert_eq!(rt.coordinator().accounting().card_clean_drops, 0);

        let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
        assert_eq!(cache.pool().free(), 6);
        Ok(())
    }

    /// Claude `#5651` `[NIT 4]`: BOTH non-card-race `PendingCleanup` store rollbacks AND
    /// persistent `MarkSideVault::capture_mark` `Rejected` errors MUST count toward the
    /// per-snapshot `MAX_EVICT_STORE_FAILURES` (= 3) limit and cleanly drop the blocked card
    /// snapshot on attempt #3 without prematurely recycling pinned DMA pages.
    #[test]
    fn kv_tier_pending_cleanup_and_mark_vault_rejected_hit_retry_limit() -> anyhow::Result<()> {
        let max_failures = crate::shared::kv_paging::serve::MAX_EVICT_STORE_FAILURES;
        assert_eq!(max_failures, 3);

        // Part 1: Non-card-race `CancelOutcome::PendingCleanup` store rollbacks (pinned by an
        //         in-flight GPU consumer step fence) hit the 3-failure clean-drop fallback while
        //         keeping DMA pages safely pinned until the consumer step retires and drains!
        {
            let dev_mem = Arc::new(Mutex::new(vec![0u8; 4 * PAGE_STRIDE]));
            let layouts = [
                KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, LATENT_ROW_BYTES as u64), 1)?,
                KvVaultLayout::new(8, 1, plain_page(PAGE_ROWS as u64, INDEX_ROW_BYTES as u64), 1)?,
            ];
            let vault = SharedHostDdr5Vault::new(HostDdr5Vault::new(
                &layouts,
                true,
                Some(Arc::clone(&dev_mem)),
            )?);
            let ctrl = vault.shared();
            let family = SimulatedKvFamily::new(4, TestDeviceMem::Vec(Arc::clone(&dev_mem)));
            let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, ()> =
                PrefixCache::new(
                    family.layout(),
                    PrefixConfig {
                        entries: 4,
                        mark_slots: 0,
                        keep_logits: false,
                        min_tokens: 64,
                    },
                    None,
                )?;
            let mut rt = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows: PAGE_ROWS as u16,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(vault),
                None,
                Box::new(DualBankMapper::new(0, 0)),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )?;

            let tokens: Vec<u32> = (10..74).collect();
            let adm = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
                len: 64,
                slot: 0,
                pages,
                verified_tokens: tokens.clone(),
            })?;
            let page = adm.placement.pages[0];
            assert!(cache.capture_media(
                &family,
                SnapshotKind::Turn,
                &tokens,
                &[],
                &adm.placement,
                After::default(),
            )?);
            cache.release(&family, &adm.placement.pages)?;
            let victim_id = cache.freeing_victim_snapshot(None).expect("victim").id;
            let page_gen = u64::from(cache.pool().generation(page));

            for attempt in 1..=max_failures {
                // Hold a GPU consumer step fence on `page` so the store rollback parks in
                // `CancelOutcome::PendingCleanup` instead of `DrainedClean`.
                let ev = rt.pin_gpu_step(0, vec![(page, page_gen)])?;
                ctrl.lock().unwrap().push_fault(HostVaultFault::FailNextTicket {
                    vault_id: 0,
                    after_drives: 1,
                    quiescent: true,
                    reason: format!("pending-cleanup store fail #{attempt}"),
                });
                let res = rt.ensure_free_halves_step(&mut cache, &family, [4, 0], None)?;
                assert!(
                    rt.coordinator().pending_cleanup_holding_card_pages_count() > 0,
                    "attempt {attempt}: rollback must have parked in PendingCleanup while GPU step holds fence"
                );
                if attempt < max_failures {
                    assert!(
                        matches!(res, EvictStepResult::RolledBack { .. }),
                        "attempt {attempt} < MAX must surface RolledBack (got {res:?})"
                    );
                    assert_eq!(rt.evict_store_failure_count(victim_id), attempt);
                    assert!(cache.snapshot_entry_meta(victim_id).is_some());
                    assert_eq!(cache.pool().refs(page), 2, "snapshot + pending_cleanup DMA ref");
                    rt.retire_gpu_step(ev);
                    let _ = rt.poll_and_step(&mut cache, &family)?;
                    assert_eq!(rt.coordinator().pending_cleanup_holding_card_pages_count(), 0);
                    assert_eq!(cache.pool().refs(page), 1, "snapshot ref remains after cleanup drain");
                } else {
                    // Attempt 3 drops the card snapshot cleanly while `pending_cleanup` STILL
                    // protects `page` at refcount 1 until the GPU consumer step retires!
                    assert_eq!(
                        res,
                        EvictStepResult::InProgress,
                        "attempt #3 drops card entry cleanly while page waits for PendingCleanup drain"
                    );
                    assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
                    assert_eq!(rt.evict_store_failure_count(victim_id), 0);
                    assert!(cache.snapshot_entry_meta(victim_id).is_none());
                    assert_eq!(
                        cache.pool().refs(page),
                        1,
                        "page must remain pinned at refs=1 by pending_cleanup until consumer fence retires"
                    );
                    rt.retire_gpu_step(ev);
                    let _ = rt.poll_and_step(&mut cache, &family)?;
                    assert_eq!(rt.coordinator().pending_cleanup_holding_card_pages_count(), 0);
                    assert_eq!(cache.pool().free(), 4, "page frees cleanly once pending_cleanup drains");
                }
            }
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
            assert_eq!(cache.pool().free(), 4);
        }

        // Part 2: MarkSideVault `capture_mark` returning `KvPagingError::Rejected` while remaining
        //         `Active` counts toward `MAX_EVICT_STORE_FAILURES` (= 3) and drops the blocked
        //         mark-bearing card snapshot cleanly on attempt #3!
        {
            let family = MarkSimFamily::new(4, 2, 1, OpenPageRows::NoBmsPages);
            let mut cache: PrefixCache<HostCopyEngine<'static>, ()> = PrefixCache::new(
                family.layout(),
                PrefixConfig {
                    entries: 4,
                    mark_slots: 2,
                    keep_logits: false,
                    min_tokens: 64,
                },
                None,
            )?;
            let reject_marks = Arc::new(AtomicBool::new(true));
            let reject_r = Arc::clone(&reject_marks);
            let mem_r = Arc::clone(&family.mark_arena_mem);
            let mem_w = Arc::clone(&family.mark_arena_mem);
            let mark_vault = InMemoryMarkSideVault::new(
                MARK_BYTES,
                (4 * MARK_BYTES) as u64,
                move |range| {
                    if reject_r.load(Ordering::Acquire) {
                        return Err(KvPagingError::Rejected(
                            "injected persistent mark capture reject".into(),
                        ));
                    }
                    let off = (range.addr - MARK_BASE) as usize;
                    let g = mem_r.lock().unwrap();
                    Ok(g[off..off + range.bytes].to_vec())
                },
                move |range, data| {
                    let off = (range.addr - MARK_BASE) as usize;
                    let mut g = mem_w.lock().unwrap();
                    g[off..off + range.bytes].copy_from_slice(data);
                    Ok(())
                },
            )?;
            let mut rt = build_mark_runtime(&family, 8, mark_vault);

            let tokens: Vec<u32> = (10..74).collect();
            let adm = cache.admit_cold(&family, 64, 64, |pages| ServingPlacement {
                len: 64,
                slot: 0,
                pages,
                verified_tokens: tokens.clone(),
            })?;
            assert!(cache.capture_media(
                &family,
                SnapshotKind::Turn,
                &tokens,
                &[],
                &adm.placement,
                After::default(),
            )?);
            cache.release(&family, &adm.placement.pages)?;
            let victim_id = cache.freeing_victim_snapshot(None).expect("mark victim").id;
            assert_eq!(cache.pool().free(), 3);
            assert_eq!(cache.mark_arena_free(), 1);

            for attempt in 1..=max_failures {
                let res = rt.ensure_free_halves_step(&mut cache, &family, [4, 0], None);
                if attempt < max_failures {
                    assert!(
                        matches!(&res, Err(KvPagingError::Rejected(msg)) if msg.contains("mark capture reject")),
                        "attempt {attempt} < MAX must surface mark-vault Rejected (got {res:?})"
                    );
                    assert_eq!(rt.evict_store_failure_count(victim_id), attempt);
                    assert_eq!(cache.pool().free(), 3);
                    assert_eq!(cache.mark_arena_free(), 1);
                } else {
                    assert_eq!(
                        res?,
                        EvictStepResult::Sufficient,
                        "attempt #3 must drop blocked mark-bearing card snapshot cleanly"
                    );
                    assert_eq!(rt.coordinator().accounting().card_clean_drops, 1);
                    assert_eq!(rt.evict_store_failure_count(victim_id), 0);
                    assert_eq!(cache.pool().free(), 4);
                    assert_eq!(cache.mark_arena_free(), 2);
                    assert!(rt.coordinator().tier_health(BackingTier::HostDdr5).is_active());
                }
            }
            let _ = rt.shutdown(&mut cache, &family, Vec::new())?;
            assert_eq!(cache.pool().free(), 4);
        }
        Ok(())
    }
}
