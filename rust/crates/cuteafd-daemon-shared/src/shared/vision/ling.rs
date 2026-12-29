//! Ling's still-image tower has a separate top-level projector. Mount and
//! push use the same packed offsets for both prefixes and the rotary table.
use super::*;
use cuteafd_loader_ling3::families::ling3::vision::{
    LingVisionPlan, VisionReadTransform, is_vision_tensor,
};

impl TowerSpec {
    /// Bundled Bailing tower. Ling-3.2 still requires explicit qualification.
    pub fn ling_still(snapshot: &Path, max_tokens: usize) -> Result<Self> {
        Self::ling_still_with_manifest(snapshot, None, max_tokens)
    }

    /// Bundled Bailing tower from an already-selected [`CheckpointView`] (honoring opt-in
    /// `#1405` native packed `fq6` vision GEMMs when `view` was selected with `--fitq2-native-non128`).
    pub fn ling_still_view(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        max_tokens: usize,
    ) -> Result<Self> {
        Self::ling_still_with_manifest(view.snapshot(), view.fitq2(), max_tokens)
    }

    fn ling_still_with_manifest(
        snapshot: &Path,
        manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
        max_tokens: usize,
    ) -> Result<Self> {
        let cfg = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel};
        let (source, mut tensors) = if ling_model(&cfg) == Some(LingModel::Flash33)
            && cuteafd_loader_io::formats::fitq2::detected(&cfg) {
            let (source, tensors) = match manifest {
                Some(m) => ling_fitq::Sources::from_manifest(snapshot, m),
                None => ling_fitq::Sources::open(snapshot),
            }
            .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
            (Some(Arc::new(source)), tensors)
        } else {
            (None, tower_catalog_matching(snapshot, is_vision_tensor)?)
        };
        let native_fq6 = source
            .as_ref()
            .map(|s| s.native_fq6_names())
            .unwrap_or_default();
        let plan = LingVisionPlan::from_headers_with_native_fq6(
            &cfg,
            tensors.values().map(|(_, m)| m),
            max_tokens,
            &native_fq6,
        )
        .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
        let native = plan
            .descriptor()
            .map_err(|e| VisionError::Unsupported(format!("{e:#}")))?;
        let mut reads = Vec::with_capacity(plan.reads.len());
        for read in plan.reads {
            let name = &read.metadata.name;
            let (path, _) = tensors.remove(name).ok_or_else(|| {
                VisionError::Unsupported(format!("missing Ling source for {name}"))
            })?;
            let view = plan.weights.view(name).ok_or_else(|| {
                VisionError::Unsupported(format!("missing Ling arena view for {name}"))
            })?;
            let transform = match read.transform {
                VisionReadTransform::DirectBf16 | VisionReadTransform::NativeFq6 => ReadTransform::Direct,
                VisionReadTransform::VectorF32 => ReadTransform::Bf16ToF32,
            };
            if transform.resident_bytes(&read.metadata)? != view.bytes() {
                return Err(VisionError::Unsupported(format!(
                    "Ling resident extent mismatch for {name}"
                )));
            }
            reads.push(TensorRead {
                path,
                metadata: read.metadata,
                destination: view.offset(),
                transform,
            });
        }
        // Read each shard once, even if the projector is stored separately.
        reads.sort_unstable_by(|a, b| {
            a.path
                .cmp(&b.path)
                .then(a.metadata.byte_offset.cmp(&b.metadata.byte_offset))
        });
        let frequencies = native.head_dim as usize / 4;
        let table = ConstantRegion::fp32(
            "rotary.inv_freq",
            native.inv_freq,
            (0..frequencies).map(|i| axial_frequency(i, frequencies)),
            "f32 reciprocal pow(theta=10000,index/18)",
            "Ling still vision rotary inverse frequencies",
        );
        let mut spec=Self::from_parts_with_constants(native, reads, vec![table])?;
        spec.ling_fitq=source;
        Ok(spec)
    }
}

/// Each grid gets its own owner turn, including an unpaired tail.
/// Move the decoded buffer into the queue without a second THWC copy.
pub(super) struct ClipJob {
    rgb: Arc<Vec<u8>>,
    frames_hw: [usize; 3],
    lut: Box<[f32; 768]>,
    pub(super) output: Vec<u16>,
}

impl ClipJob {
    pub(super) fn encode(
        mut self,
        runtime: Option<&mut VitRuntime>,
        cancelled: &AtomicBool,
        elapsed: &AtomicU64,
        reacquire: impl FnMut() -> bool,
        healthy: &AtomicBool,
    ) -> Result<Vec<u16>> {
        let runtime = runtime
            .ok_or_else(|| VisionError::Unsupported("vision encoder is not loaded".into()))?;
        run_grids(
            self.frames_hw[0],
            cancelled,
            elapsed,
            healthy,
            reacquire,
            |grid| {
                runtime.native.encode_ling_video_grid_into(
                    &self.rgb,
                    self.frames_hw,
                    &self.lut,
                    &mut self.output,
                    grid,
                )?;
                Ok(())
            },
        )?;
        Ok(self.output)
    }
}

fn run_grids(
    frames: usize,
    cancelled: &AtomicBool,
    elapsed: &AtomicU64,
    healthy: &AtomicBool,
    mut reacquire: impl FnMut() -> bool,
    mut encode: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    for grid in 0..frames.div_ceil(2) {
        if cancelled.load(Ordering::Acquire) {
            return Err(VisionError::Cancelled);
        }
        if (grid != 0 && !reacquire()) || !healthy.load(Ordering::Acquire) {
            return Err(VisionError::Unavailable);
        }
        encode_live(cancelled, elapsed, || encode(grid))?;
    }
    Ok(())
}

impl EncoderService {
    /// Unpadded RGB8 THWC, original frame count and H/W in 16px patches.
    pub(super) fn submit_ling_clip(
        &self,
        rgb: Arc<Vec<u8>>,
        frames_hw: [usize; 3],
        lut: [f32; 768],
        output: Vec<u16>,
    ) -> Result<EncoderTicket> {
        if !(1..=512).contains(&frames_hw[0]) {
            return Err(VisionError::Unsupported(
                "Ling clip exceeds the 512-frame encoder limit".into(),
            ));
        }
        self.submit_job(EncoderJob::LingClip(ClipJob {
            rgb,
            frames_hw,
            lut: Box::new(lut),
            output,
        }))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl EncoderService {
    /// Keep the real bounded queue, but let CPU tests deliver saved projections
    /// deterministically and observe queued cancellation without racing a thread.
    pub fn clip_queue_for_test() -> (Self, impl Fn(Result<Vec<u16>>) -> (Arc<Vec<u8>>, bool)) {
        let (queue, jobs) = mpsc::sync_channel::<Work>(2);
        let (stop, stopped) = mpsc::channel();
        let owner = thread::spawn(move || {
            let _ = stopped.recv();
        });
        let service = Self {
            queue: Some(queue),
            owner: Some(Arc::new(push::OwnerThread::new(owner, stop))),
            ledger: Default::default(),
            audio_ledger: None,
            audio_geometry: None,
            healthy: Arc::new(AtomicBool::new(true)),
            turn: None,
            batch: false,
        };
        (service, move |result| {
            let work = jobs.recv_timeout(std::time::Duration::from_secs(5)).expect("missing queued clip");
            let EncoderJob::LingClip(job) = work.job else {
                panic!("expected a clip")
            };
            let cancelled = work.cancelled.load(Ordering::Acquire);
            if !cancelled {
                work.reply.send(result).unwrap();
            }
            (job.rgb, cancelled)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::testing::{t, write_safetensors};

    #[test]
    fn clip_yields_and_checks_cancellation_before_each_grid() {
        let elapsed = AtomicU64::new(0);
        let healthy = AtomicBool::new(true);
        let cancelled = AtomicBool::new(false);
        let mut calls = Vec::new();
        let mut turns = 0;
        let result = run_grids(
            5,
            &cancelled,
            &elapsed,
            &healthy,
            || {
                turns += 1;
                cancelled.store(true, Ordering::Release);
                true
            },
            |grid| {
                calls.push(grid);
                Ok(())
            },
        );
        assert!(matches!(result, Err(VisionError::Cancelled)));
        assert_eq!((turns, calls.as_slice()), (1, &[0][..]));
        cancelled.store(false, Ordering::Release);
        calls.clear();
        let result = run_grids(
            3,
            &cancelled,
            &elapsed,
            &healthy,
            || false,
            |grid| {
                calls.push(grid);
                Ok(())
            },
        );
        assert!(matches!(result, Err(VisionError::Unavailable)));
        assert_eq!(calls, [0]);
        calls.clear();
        run_grids(
            5,
            &cancelled,
            &elapsed,
            &healthy,
            || {
                turns += 1;
                true
            },
            |grid| {
                calls.push(grid);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, [0, 1, 2]);
        assert_eq!(turns, 3);
    }

    #[test]
    fn clip_on_audio_only_owner_is_nonterminal() {
        let job = ClipJob {
            rgb: Arc::default(),
            frames_hw: [1, 2, 2],
            lut: Box::new([0.; 768]),
            output: Vec::new(),
        };
        let result = job.encode(
            None,
            &AtomicBool::new(false),
            &AtomicU64::new(0),
            || unreachable!(),
            &AtomicBool::new(true),
        );
        assert!(matches!(result, Err(VisionError::Unsupported(_))));
        assert!(!terminal_encode_failure(&result));
    }

    #[test]
    fn ling_processor_requires_official_still_image_contract() -> anyhow::Result<()> {
        use cuteafd_loader_io::media::{ImageFamily, ProcessorConfig};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("preprocessor_config.json");
        let load = || ProcessorConfig::from_snapshot(dir.path(), ImageFamily::LingStill);
        assert!(load().is_err());
        let official = include_bytes!(
            "../../../../cuteafd-loader/src/families/ling3/fixtures/preprocessor_config.json"
        );
        std::fs::write(&path, official)?;
        let processor = load()?;
        assert_eq!(processor.resize_shape(32, 32)?, (64, 64));
        assert_eq!(processor.resize_shape(3072, 3072)?, (2048, 2048));
        assert_eq!(processor.resolved_span_cap(Some(8192))?, 4096);
        assert_ne!(
            processor.id(),
            ProcessorConfig::for_family(ImageFamily::Qwen).id()
        );
        assert_eq!(
            processor.id(),
            ProcessorConfig::for_family(ImageFamily::LingStill).id()
        );
        let original: serde_json::Value = serde_json::from_slice(official)?;
        for name in [
            "image_processor_type",
            "image_mean",
            "max_pixels",
            "temporal_patch_size",
        ] {
            let mut cfg = original.clone();
            cfg.as_object_mut().unwrap().remove(name).unwrap();
            std::fs::write(&path, serde_json::to_vec(&cfg)?)?;
            assert!(load().is_err(), "{name}");
        }
        for (name, value) in [
            ("image_std", serde_json::json!([0.5, 0.5, 0.5])),
            ("patch_size", 14.into()),
            ("resample", 1.into()),
            ("do_normalize", false.into()),
        ] {
            let mut cfg = original.clone();
            cfg[name] = value;
            std::fs::write(&path, serde_json::to_vec(&cfg)?)?;
            assert!(load().is_err(), "{name}");
        }
        Ok(())
    }

    #[test]
    fn ling_push_uses_projector_and_tower_shards_without_text() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        std::fs::write(
            root.join("config.json"),
            include_bytes!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json"),
        )?;
        let header: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ling3/fixtures/official-vision-headers.json"
        ))?;
        let regions = header["regions"].as_array().unwrap();
        let mut shards = BTreeMap::<&str, Vec<_>>::new();
        let mut index = BTreeMap::new();
        index.insert(
            "model.language_model.embed_tokens.weight",
            "unavailable-text.safetensors",
        );
        for r in regions {
            let name = r["name"].as_str().unwrap();
            let shape: Vec<usize> = serde_json::from_value(r["shape"].clone())?;
            let file = if name.starts_with("linear_proj.") {
                "external.safetensors"
            } else {
                "vision.safetensors"
            };
            index.insert(name, file);
            shards
                .entry(file)
                .or_default()
                .push(t(name, "BF16", &shape));
        }
        for (file, tensors) in shards {
            write_safetensors(&root.join(file), &tensors);
        }
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":index}))?,
        )?;
        let limited = TowerSpec::ling_still(root, 256)?;
        assert!(limited.processor_from_snapshot(root).is_err());
        std::fs::write(
            root.join("preprocessor_config.json"),
            include_bytes!(
                "../../../../cuteafd-loader/src/families/ling3/fixtures/preprocessor_config.json"
            ),
        )?;
        let processor = limited.processor_from_snapshot(root)?;
        assert_eq!(processor.resize_shape(2048, 2048)?, (512, 512));
        assert!(
            TowerSpec::ling_still(root, 1)?
                .processor_from_snapshot(root)
                .is_err()
        );
        let spec = TowerSpec::ling_still(root, 4096)?;
        assert_eq!(spec.reads.len(), 333);
        assert_eq!(
            spec.image_family(),
            cuteafd_loader_io::media::ImageFamily::LingStill
        );
        let reads: BTreeMap<_, _> = spec
            .reads
            .iter()
            .map(|r| (r.metadata.name.as_str(), r))
            .collect();
        for r in regions {
            let read = reads[r["name"].as_str().unwrap()];
            assert_eq!(
                read.destination,
                r["proposed_offset"].as_u64().unwrap() as usize
            );
            assert_eq!(
                read.transform.resident_bytes(&read.metadata)?,
                r["proposed_resident_bytes"].as_u64().unwrap() as usize
            );
        }
        assert_eq!(spec.native.weight_bytes, 903_927_880);
        super::super::constants::assert_original_table(&spec);
        super::super::push::tests::assert_vision_plan(root, &spec);
        assert!(TowerSpec::from_snapshot(root, 4096).is_err());

        // Identical headers, different position interpolation and cache identity.
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{LingModel, ling_model};
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/launch-families.json"
        ))?;
        let flash33 = cases
            .iter()
            .map(|case| &case["config"])
            .find(|cfg| ling_model(cfg) == Some(LingModel::Flash33))
            .expect("missing Ling-3.3 config");
        std::fs::write(root.join("config.json"), serde_json::to_vec(flash33)?)?;
        let spec33 = TowerSpec::ling_still(root, 4096)?;
        assert_eq!(spec.native.geometry_reserved, 0);
        assert_eq!(spec33.native.geometry_reserved, 1);
        assert_ne!(spec.encoder_id("same", 120), spec33.encoder_id("same", 120));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_LING_VISION_SNAPSHOT and CUTEAFD_VISION_LIBRARY, no GPU"]
    fn ling_mount_streams_official_weights_into_native_offsets() -> anyhow::Result<()> {
        use std::os::unix::fs::FileExt;
        let root = PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        let library = PathBuf::from(std::env::var("CUTEAFD_VISION_LIBRARY")?);
        let spec = TowerSpec::ling_still(&root, 4096)?;
        let processor = spec.processor_from_snapshot(&root)?;
        assert_eq!(processor.max_image_tokens, spec.native.max_tokens as usize);
        let lut = normalization_lut(&processor);
        assert_eq!(lut[0], -0.48145466_f32 / 0.26862954_f32);
        assert_eq!(lut[767], (1.0 - 0.40821073_f32) / 0.27577711_f32);
        let ledger = NativeVision::required(&library, &spec.native)?;
        assert_eq!(ledger.total_bytes(), 1_695_081_800);
        let mut reads = spec.reads.iter();
        let mut consumed = 0;
        let mut current = reads.next();
        let mut table_uploaded = false;
        spec.stream_weights(TowerSpec::UPLOAD_CHUNK_BYTES, |offset, bytes| {
            assert!(bytes.len() <= TowerSpec::UPLOAD_CHUNK_BYTES);
            let Some(read) = current else {
                assert!(!table_uploaded);
                assert_eq!(offset, spec.native.inv_freq);
                assert_eq!(bytes, &*spec.constant_regions()[0].bytes);
                table_uploaded = true;
                return Ok(());
            };
            assert_eq!(offset as usize, read.destination + consumed);
            let file = File::open(&read.path)?;
            let mut source = [0u8; 2];
            let vector = read.metadata.shape.len() == 1;
            let stride = if vector { 4 } else { 2 };
            for at in [0, bytes.len() - stride] {
                file.read_exact_at(
                    &mut source,
                    read.metadata.byte_offset + ((consumed + at) / stride * 2) as u64,
                )?;
                if vector {
                    assert_eq!(&bytes[at..at + 4], &[0, 0, source[0], source[1]]);
                } else {
                    assert_eq!(&bytes[at..at + 2], &source);
                }
            }
            consumed += bytes.len();
            if consumed == read.transform.resident_bytes(&read.metadata)? {
                current = reads.next();
                consumed = 0;
            }
            Ok(())
        })?;
        assert!(table_uploaded);
        // Refuse insufficient admission before preparing a CUDA owner.
        assert!(
            matches!(VitRuntime::load(spec, &library, 0, ledger.total_bytes() - 1),
            Err(VisionError::Unsupported(reason)) if reason.contains("tower admission needs"))
        );
        Ok(())
    }
}
