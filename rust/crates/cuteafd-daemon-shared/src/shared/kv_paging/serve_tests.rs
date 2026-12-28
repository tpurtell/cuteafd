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
}

impl SimulatedKvFamily {
    fn new(pages: usize, device_mem: TestDeviceMem) -> Self {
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
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            },
            device_mem,
        }
    }
}

impl PrefixFamily<()> for SimulatedKvFamily {
    type Placement = ServingPlacement;

    fn layout(&self) -> FamilyLayout {
        self.layout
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
    let ddr5_shared = SharedHostDdr5Vault::new(HostDdr5Vault::new(
        &layouts,
        true,
        Some(Arc::clone(&dev_mem)),
    )?);
    let ddr5_fault_ctrl = ddr5_shared.shared();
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
            let wake = WakeSignal::new();
            let sched_wake = Arc::new(tokio::sync::Notify::new());
            let pending = Arc::new(AtomicBool::new(false));
            let part = ddr5.progress_participant("ddr5-primary", Arc::clone(&sched_wake));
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

            // 2. Inject a multi-drive delay on vault 0 so returning restore X takes multiple
            //    background `ProgressDriverHandle` rounds while active decode C steps concurrently!
            {
                let mut v = ddr5_fault_ctrl.lock().unwrap();
                v.push_fault(HostVaultFault::DelayNextTicket {
                    vault_id: 0,
                    drives: 10,
                });
            }

            // Launch active decode C (2 pages, 10 tokens) + returning X (3 pages) + returning Y (3 pages)
            // simultaneously!
            // - C + X fit together (2 + 3 = 5 pages); C steps uninterrupted while X restores!
            // - Y (3 pages) MUST wait atomically (holding ZERO card frames!) until C/X finish,
            //   then admit and restore byte-identically with ZERO piecemeal deadlock!
            let (rc, evc) = native_request(&prompt_c, 10);
            let (rx2, evx2) = native_request(&prompt_x2, 4);
            let (ry2, evy2) = native_request(&prompt_y2, 4);
            tx.blocking_send(rc).unwrap();
            tx.blocking_send(rx2).unwrap();
            tx.blocking_send(ry2).unwrap();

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
        steps_while_restoring.load(Ordering::SeqCst) > 0,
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
            Box::new(DualBankMapper::new(DEV_BASE, 0)),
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
            after: After::default(),
            media: Vec::new(),
            identity: family.record_format(),
            session: None,
            family_meta: (),
            approximate_from: None,
            has_positional_mark: false,
        };
        let id = runtime.register_vaulted_snapshot(
            &mut cache,
            VaultedSnapshot {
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
            BeginRestoreOutcome::Waiting => panic!("expected admitted"),
        };

        // Pass 1: data fetched cleanly, leg 1 released, leg 0 retained in `unreleased_vault_slots`
        // -> conversation stays `Restoring` (NOT falsely Ready!).
        let r1 = runtime.poll_and_step(&mut cache, &family)?;
        assert!(r1.completions.is_empty(), "must not report Ready while leg 0 is unreleased");
        assert_eq!(runtime.coordinator().unreleased_vault_slot_count(), 1);
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(1)?, 4, "sibling leg 1 released!");
        assert_eq!(fault_ctrl.lock().unwrap().vault_free_slots(0)?, 3, "leg 0 retained for retry");

        // Pass 2: transient fault cleared -> automatic retry releases leg 0 and emits Ready!
        let r2 = runtime.poll_and_step(&mut cache, &family)?;
        assert_eq!(r2.completions.len(), 1);
        assert!(matches!(
            r2.completions[0],
            RestoreCompletion::Ready { conversation_id, resume: 64, .. } if conversation_id == conv_id
        ));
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
