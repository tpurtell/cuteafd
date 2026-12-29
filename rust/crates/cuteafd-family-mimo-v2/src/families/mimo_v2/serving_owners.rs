//! Callback-local GPU owners must retire before the enclosing engine closes.
use super::{engine::MimoEngine, prefix::MimoPrefix, scheduler::MimoCache};
use anyhow::Result;
use cuteafd_engine::prefix::PrefixFamily;
use cuteafd_hostcache::copy::Stream;

/// Retire engine compute queues, prefix copy streams, and host-cache copy
/// streams strictly before `SchedulerGpuOwners` drops its CUDA allocations.
/// On any drainage failure, escalate the enclosing engine to retained storage,
/// quarantine the native library (so `SchedulerGpuOwners` leaks unproven GPU
/// and pinned storage on drop), and return an error so `shared::qwen::scheduler`
/// notifies queued/prefilling/stalled clients with `NativeFailure::Worker`.
pub(super) fn retire_serving_queues<'e, 'a>(
    engine: &'e MimoEngine<'a>,
    cache: &mut MimoCache<'a>,
    family: &MimoPrefix<'e, 'a>,
) -> Result<()> {
    let drained = (|| -> Result<()> {
        engine.terminal_shutdown()?;
        retire_copy_queues(
            || family.drain().map_err(|error| anyhow::anyhow!("{error:#}")),
            |stream| cache.host_engine_mut().map_or(Ok(()), |copy| copy.synchronize(stream)),
        )
    })();
    if let Err(error) = drained {
        engine.retain_serving_storage();
        engine.library.quarantine_module_after_failed_drain();
        let message = format!("{error:#}");
        tracing::error!(%error, "MiMo serving queues did not drain; quarantining engine and serving storage");
        anyhow::bail!("{message}");
    }
    Ok(())
}

/// Failure of one local queue cannot skip drainage of the remaining queues.
fn retire_copy_queues(prefix: impl FnOnce() -> Result<()>, mut copy: impl FnMut(Stream) -> Result<()>) -> Result<()> {
    let mut failures = Vec::new();
    if let Err(error) = prefix() { failures.push(format!("prefix copy drainage: {error:#}")); }
    for stream in [Stream::Store, Stream::Restore] {
        if let Err(error) = copy(stream) { failures.push(format!("host {stream:?} drainage: {error:#}")); }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("; "));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::device::{Device, Stream as CudaStream};
    use crate::shared::memory::DeviceAllocation;
    use crate::shared::prefix::HostCopyEngine;
    use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
    use cuteafd_engine::prefix::{PrefixCache, PrefixConfig};
    use cuteafd_loader_mimo_v2::families::mimo_v2::{MimoKvFormats, MimoPrefillOutput, MimoV2Config};
    use std::rc::Rc;

    fn build_fixture_engine<'a>(
        library: &'a cuteafd_ffi::NativeLibrary,
        programs: &'a cuteafd_ffi::programs::Programs<'a>,
        stream: Rc<CudaStream<'a>>,
    ) -> Result<MimoEngine<'a>> {
        use super::super::engine::MimoDecodeCapacity;
        use super::super::head::MimoHead;
        use super::super::weights::MimoWeights;

        let mut cfg = MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config())?;
        cfg.layers = 0;
        cfg.attention.clear();
        cfg.dense.clear();
        cfg.vocab_size = 1;
        let dir = tempfile::tempdir()?;
        let embedding_path = dir.path().join("embedding.bin");
        std::fs::write(&embedding_path, vec![0u8; cfg.hidden * 2])?;
        let (embedding, ()) = TokenEmbedding::load(
            library,
            EmbedSource {
                path: embedding_path,
                offset: 0,
                vocab: 1,
                hidden: cfg.hidden,
                snapshot: None,
                tensor_name: "test.mimo-owners.embedding".into(),
            },
            EmbedPlacement::Host,
            || Ok(()),
        )?;
        let weights = MimoWeights {
            layers: vec![],
            norm: DeviceAllocation::new(library, 256, crate::shared::memory::TEST)?,
            head: MimoHead::Bf16(DeviceAllocation::new(library, 256, crate::shared::memory::TEST)?),
            output_fp8: false,
        };
        MimoEngine::new(
            library,
            programs,
            cfg,
            weights,
            stream,
            64,
            64,
            16384,
            2,
            2,
            embedding,
            MimoKvFormats::default(),
            MimoPrefillOutput::AllRows,
            MimoDecodeCapacity::M64,
        )
    }

    #[test]
    fn retire_serving_queues_succeeds_and_leaves_storage_unquarantined() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        library.cuda_set_device(0)?;
        fixture.peer_ordering_model(&library)?;
        let programs = library.programs()?;
        let stream = Rc::new(CudaStream::new(Device { library: &library, id: 0 })?);
        let engine = build_fixture_engine(&library, &programs, Rc::clone(&stream))?;
        let family = MimoPrefix::terminal_fixture(&engine)?;
        let copy = HostCopyEngine::registered_owned(&library, family.host_owners())?;
        let host_streams = copy.terminal_fixture_streams();
        let mut cache = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
            Some((
                cuteafd_hostcache::config::Config {
                    bytes: 65536,
                    chunk_bytes: 65536,
                    min_tokens: 1,
                    max_tokens: 64,
                    ..Default::default()
                },
                copy,
            )),
        )?;

        let syncs_before = fixture.peer_syncs(&library)?.len();
        retire_serving_queues(&engine, &mut cache, &family)?;
        assert!(engine.is_terminal());
        assert!(!engine.retain_queued_storage());
        assert!(!library.is_quarantined_after_failed_drain());
        let syncs = &fixture.peer_syncs(&library)?[syncs_before..];
        assert!(syncs.contains(&(stream.raw as usize)), "compute stream must drain: {syncs:?}");
        for &(_, raw) in &host_streams {
            assert!(syncs.contains(&(raw as usize)), "host copy stream must drain: {syncs:?}");
        }
        Ok(())
    }

    #[test]
    fn retire_serving_queues_failed_compute_or_retained_engine_returns_err_without_aborting() -> Result<()> {
        // Case 1: compute stream fails during terminal_shutdown.
        // Case 2: engine was already left Retained by an earlier submit failure (`Closed(Retained)`).
        for already_retained in [false, true] {
            let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.configure_memory(&library, 0, 1 << 30)?;
            library.cuda_set_device(0)?;
            fixture.peer_ordering_model(&library)?;
            let programs = library.programs()?;
            let stream = Rc::new(CudaStream::new(Device { library: &library, id: 0 })?);
            let engine = build_fixture_engine(&library, &programs, Rc::clone(&stream))?;
            let family = MimoPrefix::terminal_fixture(&engine)?;
            let mut cache = PrefixCache::new(
                family.layout(),
                PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
                None,
            )?;

            if already_retained {
                engine.retain_serving_storage();
            } else {
                fixture.peer_stream_fault(&library, stream.raw)?;
            }
            let err = retire_serving_queues(&engine, &mut cache, &family)
                .expect_err("failed compute drain or retained engine must return Err without aborting");
            assert!(!err.to_string().is_empty());
            assert!(engine.retain_queued_storage(), "failed drain must latch Retained storage");
            assert!(
                library.is_quarantined_after_failed_drain(),
                "failed drain must quarantine NativeLibrary so SchedulerGpuOwners leaks storage on drop"
            );
            fixture.peer_stream_fault(&library, std::ptr::null_mut())?;
        }
        Ok(())
    }

    #[test]
    fn retire_serving_queues_failed_host_copy_attempts_remaining_queues_and_quarantines() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        library.cuda_set_device(0)?;
        fixture.peer_ordering_model(&library)?;
        let programs = library.programs()?;
        let stream = Rc::new(CudaStream::new(Device { library: &library, id: 0 })?);
        let engine = build_fixture_engine(&library, &programs, Rc::clone(&stream))?;
        let family = MimoPrefix::terminal_fixture(&engine)?;
        let copy = HostCopyEngine::registered_owned(&library, family.host_owners())?;
        let host_streams = copy.terminal_fixture_streams();
        assert_eq!(host_streams.len(), 2, "single-rank fixture has Store and Restore host streams");
        let (store_stream, restore_stream) = (host_streams[0].1, host_streams[1].1);
        let mut cache = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
            Some((
                cuteafd_hostcache::config::Config {
                    bytes: 65536,
                    chunk_bytes: 65536,
                    min_tokens: 1,
                    max_tokens: 64,
                    ..Default::default()
                },
                copy,
            )),
        )?;

        fixture.peer_stream_fault(&library, store_stream)?;
        let syncs_before = fixture.peer_syncs(&library)?.len();
        let err = retire_serving_queues(&engine, &mut cache, &family)
            .expect_err("failed host Store copy stream must fail retirement without aborting");
        assert!(err.to_string().contains("host Store drainage"), "{err:#}");
        assert!(engine.retain_queued_storage());
        assert!(library.is_quarantined_after_failed_drain());
        let syncs = &fixture.peer_syncs(&library)?[syncs_before..];
        assert!(syncs.contains(&(stream.raw as usize)), "compute stream drained first: {syncs:?}");
        assert!(
            syncs.contains(&(restore_stream as usize)),
            "host Store failure must not skip host Restore drainage: {syncs:?}"
        );
        fixture.peer_stream_fault(&library, std::ptr::null_mut())?;
        Ok(())
    }

    #[test]
    fn retire_copy_queues_reports_all_local_failures_without_short_circuiting() {
        let events = std::cell::RefCell::new(Vec::new());
        let err = retire_copy_queues(
            || {
                events.borrow_mut().push("prefix-failure");
                anyhow::bail!("injected prefix copy failure")
            },
            |stream| match stream {
                Stream::Store => {
                    events.borrow_mut().push("host-store-failure");
                    anyhow::bail!("injected host store failure")
                }
                Stream::Restore => {
                    events.borrow_mut().push("host-restore-attempt");
                    Ok(())
                }
            },
        )
        .expect_err("copy queue failures must be reported");
        assert_eq!(*events.borrow(), ["prefix-failure", "host-store-failure", "host-restore-attempt"]);
        let msg = err.to_string();
        assert!(msg.contains("prefix copy drainage") && msg.contains("host Store drainage"), "{msg}");
    }

    #[test]
    fn failed_drain_in_shutdown_elastic_vmm_delivers_worker_error_to_clients_and_quarantines_owners() -> Result<()> {
        let _health_guard =
            crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        use super::super::engine::MimoPlacement;
        use super::super::scheduler::MimoDraftState;
        use crate::shared::draft::length::DraftLength;
        use crate::shared::loop_abort::LoopAbortConfig;
        use crate::shared::prefill_share::DecodeShareArgs;
        use crate::shared::prefix::PrefixArgs;
        use crate::shared::qwen::scheduler::{
            self, Backend, DraftSeq, DraftTiming, Drafts, Geometry, Prompt, Verified,
        };
        use crate::shared::speculation::dflash::RingSpan;
        use crate::shared::token_io::{DeviceLogits, SelectPlacement, TokenSelector};
        use cuteafd_api::openai::{NativeFailure, NativeRequest};
        use cuteafd_engine::media::{EmbeddingCache, EncodeJob, MediaAdmission, MediaKeys, RequestMedia};
        use cuteafd_engine::prefix::{
            BoxError, FamilyKvTierSpec, FamilyLayout, MarkSlot, RefPagePool, TailCopy,
        };
        use cuteafd_hostcache::copy::DeviceRange;
        use std::cell::{Cell, RefCell};
        use std::path::Path;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        };

        struct DropTrackedPrefix<'e, 'a> {
            inner: MimoPrefix<'e, 'a>,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for DropTrackedPrefix<'_, '_> {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }
        impl<'e, 'a> PrefixFamily<RingSpan> for DropTrackedPrefix<'e, 'a> {
            type Placement = MimoPlacement;
            fn layout(&self) -> FamilyLayout { self.inner.layout() }
            fn kv_tier_spec(&self) -> FamilyKvTierSpec { self.inner.kv_tier_spec() }
            fn pages<'p>(&self, p: &'p MimoPlacement) -> &'p [u32] { self.inner.pages(p) }
            fn commit_point(&self, p: &MimoPlacement) -> usize { self.inner.commit_point(p) }
            fn capture(&self, mark: MarkSlot, p: &MimoPlacement, len: usize) -> std::result::Result<(), BoxError> {
                self.inner.capture(mark, p, len)
            }
            fn restore(&self, mark: Option<MarkSlot>, p: &mut MimoPlacement, len: usize) -> std::result::Result<(), BoxError> {
                self.inner.restore(mark, p, len)
            }
            fn copy_rows(&self, copy: TailCopy) -> std::result::Result<(), BoxError> { self.inner.copy_rows(copy) }
            fn drain(&self) -> std::result::Result<(), BoxError> { self.inner.drain() }
            fn page_segments(&self, page: u32) -> Vec<DeviceRange> { self.inner.page_segments(page) }
            fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> { self.inner.mark_segments(mark) }
        }

        struct FailDrainBackend<'e, 'a> {
            engine: &'e MimoEngine<'a>,
            profile: RefCell<[f64; 2]>,
            family_drops: Arc<AtomicUsize>,
            shutdown_calls: Cell<usize>,
        }

        impl<'e, 'a> Backend<'a> for FailDrainBackend<'e, 'a> {
            type Placement = MimoPlacement;
            type Draft = MimoDraftState;
            type History = ();
            type Coordinates = ();
            type Encoder = crate::shared::qwen::Encoder;
            type Meta = RingSpan;
            type Prefix = DropTrackedPrefix<'e, 'a>;

            fn geometry(&self) -> Geometry {
                Geometry {
                    family: "mimo_v2",
                    vocab_size: 4,
                    max_context: 64,
                    slots: 1,
                    prefill_rows: 16,
                    decode_rows: 8,
                }
            }
            fn library(&self) -> &'a cuteafd_ffi::NativeLibrary { self.engine.library }
            fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
            fn prefix_cache(&self, _: &PrefixArgs, _: usize) -> Result<(DropTrackedPrefix<'e, 'a>, MimoCache<'a>)> {
                let inner = MimoPrefix::terminal_fixture(self.engine)?;
                let cache = PrefixCache::new(
                    inner.layout(),
                    PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 },
                    None,
                )?;
                Ok((DropTrackedPrefix { inner, drops: Arc::clone(&self.family_drops) }, cache))
            }
            fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
                let media = RequestMedia::new(Vec::new(), 16, tokens.len())?;
                let keys = MediaKeys::new(&tokens, 4, &[])?;
                Ok((Prompt { job, tokens, keys }, media, Vec::new()))
            }
            fn probe_features(&self, _: &Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> { Ok(()) }
            fn coordinates(&self, _: &[u32], _: &NativeRequest, _: &RequestMedia) -> Result<()> { Ok(()) }
            fn placement(&self, pages: Vec<u32>, slot: i32) -> MimoPlacement {
                MimoPlacement { pages, ring: slot, context: None, len: 0, media: None }
            }
            fn bind_request(&self, _: &mut MimoPlacement, _: (), _: RequestMedia, _: &[u32], _: usize) -> Result<()> { Ok(()) }
            fn history(&self, _: &MimoPlacement) {}
            fn require_live(&self) -> Result<()> { self.engine.require_live() }
            fn prefill_device(&self, _: &mut MimoPlacement, _: &[u32], _: usize, _: &RefPagePool) -> Result<Option<DeviceLogits>> {
                // Simulate a fatal mid-step fault that leaves the engine Retained before teardown.
                self.engine.retain_serving_storage();
                anyhow::bail!("injected retained prefill failure")
            }
            fn verify_device(&self, _: &mut [(&mut MimoPlacement, &[u32])], _: bool, _: &RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn score_device(&self, _: &mut [(&mut MimoPlacement, &[u32])], _: &RefPagePool) -> Result<Option<DeviceLogits>> { unreachable!() }
            fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { rows }
            fn verify_attention_trace(&self, _: &[Vec<usize>], _: usize) -> crate::shared::speculation_trace::Deferred {
                crate::shared::speculation_trace::Deferred::new(|| serde_json::Value::Null)
            }
            fn prefill_draft(&self, _: &MimoPlacement, _: usize, _: &[u32], _: Option<u32>, _: &mut MimoDraftState) -> Result<()> { Ok(()) }
            fn draft(&self, _: &mut [DraftSeq<'_, MimoPlacement, MimoDraftState>], _: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> { unreachable!() }
            fn accept(&self, _: &mut [Verified<'_, MimoPlacement, MimoDraftState, ()>], _: bool) -> Result<()> { Ok(()) }
            fn cancel(&self, _: &MimoPlacement) -> Result<()> { Ok(()) }
            fn shutdown_elastic_vmm(
                &self,
                cache: &mut MimoCache<'a>,
                family: &DropTrackedPrefix<'e, 'a>,
            ) -> Result<()> {
                self.shutdown_calls.set(self.shutdown_calls.get() + 1);
                retire_serving_queues(self.engine, cache, &family.inner)
            }
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        library.cuda_set_device(0)?;
        fixture.peer_ordering_model(&library)?;
        let programs = library.programs()?;
        let stream = Rc::new(CudaStream::new(Device { library: &library, id: 0 })?);
        let engine = build_fixture_engine(&library, &programs, Rc::clone(&stream))?;
        let family_drops = Arc::new(AtomicUsize::new(0));
        let backend = FailDrainBackend {
            engine: &engine,
            profile: RefCell::new([0.0; 2]),
            family_drops: Arc::clone(&family_drops),
            shutdown_calls: Cell::new(0),
        };

        let snapshot = tempfile::tempdir()?;
        let tok = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"t0": 0, "t1": 1, "t2": 2, "t3": 3}, "unk_token": "t0"}
        });
        std::fs::write(snapshot.path().join("tokenizer.json"), tok.to_string())?;

        let make_req = || {
            let (events, out_rx) = tokio::sync::mpsc::unbounded_channel();
            let req = NativeRequest {
                prompt: "t1 t2".into(),
                max_tokens: 4,
                sampling: cuteafd_core::TargetSamplingParams::greedy(),
                stop_token_ids: vec![0],
                ignore_eos: false,
                min_tokens: 0,
                prefill_timing: None,
                image_groups: Vec::new(),
                prefix_cache_source: Default::default(),
                finish_detail: Default::default(),
                literal_spans: Vec::new(),
                constraint: None,
                images: Vec::new(),
                media: Vec::new(),
                audio: Vec::new(),
                events,
                usage: None,
                probe: None,
            };
            (req, out_rx)
        };
        let (req1, mut rx1) = make_req();
        let (req2, mut rx2) = make_req();
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        tx.try_send(req1)?;
        tx.try_send(req2)?;
        drop(tx);

        let stats = Mutex::new(serde_json::Value::Null);
        let mut media = MediaAdmission::new(EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 4);
        let err = scheduler::schedule(
            &backend,
            snapshot.path(),
            &mut rx,
            &stats,
            1,
            Drafts::None,
            DraftLength::default(),
            vec![0],
            DecodeShareArgs { decode_share: 0.2 },
            &PrefixArgs::sidecar_device_only(1),
            LoopAbortConfig::default(),
            SelectPlacement::Host,
            &mut media,
            None,
            None,
            || Ok(()),
        )
        .expect_err("retained engine teardown must return Err instead of aborting");
        assert!(
            err.to_string().contains("injected retained prefill failure"),
            "unexpected scheduler error: {err:#}"
        );
        assert_eq!(backend.shutdown_calls.get(), 1, "shutdown_elastic_vmm must invoke retire_serving_queues");
        assert!(library.is_quarantined_after_failed_drain(), "failed drain must quarantine NativeLibrary");
        assert_eq!(
            family_drops.load(Ordering::SeqCst),
            0,
            "SchedulerGpuOwners must quarantine (not drop) serving GPU owners after failed drain"
        );

        // Both the in-flight request (slot 0) and the queued request (in `rx`) must receive
        // terminal `NativeFailure::Worker` rather than a silently dropped connection.
        for (label, rx_out) in [("in-flight", &mut rx1), ("queued", &mut rx2)] {
            let mut saw_worker_err = false;
            while let Ok(item) = rx_out.try_recv() {
                if let Err(NativeFailure::Worker(_)) = item {
                    saw_worker_err = true;
                }
            }
            assert!(saw_worker_err, "{label} client did not receive NativeFailure::Worker on failed drain");
        }
        Ok(())
    }
}
