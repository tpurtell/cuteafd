//! The Ergo dSpark drafter's device owners (#530): the whole shared block
//! drafter on the head rank (the TP1 RTX, or GPU1 of a TP2 pair beside the
//! vocabulary head), its draft K/V joined into the target pool's per-page
//! stride, and Ergo's own tap and input staging. Every owner is named once,
//! sized from the shared runtime layout, and charged on its actual rank.
use crate::formats::block_dspark::{BlockDsparkConfig, BlockDsparkRuntimeLayout, DraftStorage, DsparkMatrixPolicy};
use crate::families::glm5::draft_representation::GlmDraftRepresentation;
use crate::families::ergo::ErgoConfig;
use anyhow::{ensure, Context, Result};
use std::path::Path;

/// Rows of the drafter's context-update staging (`TAP_ROWS`).
const TAP_ROWS: usize = 2048;

/// Ergo's projection storage: `SPECULATOR_FP8` converts the body projections;
/// fc, like the Markov head and the norms, stays BF16.
pub fn matrices(fp8: bool) -> DsparkMatrixPolicy {
    DsparkMatrixPolicy::bf16_fc(if fp8 { GlmDraftRepresentation::Fp8Only } else { GlmDraftRepresentation::Bf16Only })
}

/// The BF16 projection programs the drafter links on its home rank, by role,
/// resolved against the installed inventory before any sample, solve or mount.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftPrograms {
    /// `(role, k, n, program)` in load order.
    pub linked: Vec<(&'static str, usize, usize, String)>,
    /// Rows every linked program serves (context updates and draft blocks).
    pub rows: usize,
}

impl DraftPrograms {
    /// Refuses a role whose program is absent or does not fit its geometry and rows.
    pub fn resolve(snapshot: &Path, slots: usize, fp8: bool,
        manifest: &crate::placement::inventory::ProgramsManifest) -> Result<Self> {
        use cuteafd_ffi::draft_projection::{batch_rows, validate_spec, ProjectionOutput};
        let config = BlockDsparkConfig::read(snapshot)?;
        let rows = batch_rows(TAP_ROWS, config.block, draft_batch(slots), 0);
        let linked = config.linked_projections(matrices(fp8)).into_iter().map(|(role, k, n)| {
            let name = ProjectionOutput::Bf16.program_name(k, n);
            let entry = manifest.get(&name)
                .with_context(|| format!("Ergo dSpark {role} projection {name} is missing from PROGRAMS.json"))?;
            validate_spec(&entry.spec, k, n, rows, ProjectionOutput::Bf16)
                .with_context(|| format!("Ergo dSpark {role} projection {name} does not fit [{rows}, {k}] -> {n}"))?;
            Ok((role, k, n, name))
        }).collect::<Result<_>>()?;
        Ok(Self { linked, rows })
    }
}

/// The drafter's load-stage transients, alive only while it loads (`Phase::DraftLoad`,
/// after the target's owners have mounted), by the route `load_alone` takes.
#[derive(Debug, Clone, PartialEq)]
pub enum DraftLoad {
    /// Ordinary mount: every drafter tensor prefetched into host memory, each FP8
    /// body matrix's BF16 conversion source on the head rank one at a time, and the
    /// library's bounded synchronous upload window they land through.
    Mount { prefetch: u64, sources: Vec<(String, u64)>, upload: u64 },
    /// SparkNest push group: the pinned receive ring, and for FP8 packs one device
    /// step and the upload window that fills it.
    Push { ring: u64, scratch: u64, upload: u64 },
}

impl DraftLoad {
    /// From `snapshot`'s namespace and headers, and the FP8 planes `layout` requests.
    pub fn read(snapshot: &Path, layout: &BlockDsparkRuntimeLayout) -> Result<Self> {
        use crate::shared::dense_read::STEP_BYTES;
        let step = STEP_BYTES as u64;
        // One `.payload` plane per FP8 matrix, `rows x cols` bytes of a `rows x cols` BF16 source.
        let fp8 = layout.weight_requests.iter().filter_map(|(name, bytes)|
            name.strip_suffix(".payload").map(|matrix| (matrix.to_owned(), *bytes as u64))).collect::<Vec<_>>();
        if crate::push_load::required_namespace(snapshot, crate::push_load::namespace(snapshot))?.is_some() {
            use cuteafd_ffi::push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS};
            let packs = if fp8.is_empty() { 0 } else { step };
            return Ok(Self::Push { ring: (DEFAULT_SLOTS * DEFAULT_SLOT_BYTES) as u64, scratch: packs, upload: packs });
        }
        // `block_dspark::prefetch`: every tensor but the checkpoint's embedding and LM head.
        let headers = crate::read_safetensors_metadata(&snapshot.join("model.safetensors"))?;
        let wanted = headers.iter().filter(|t| t.name != "embed_tokens.weight" && t.name != "lm_head.weight");
        let prefetch = wanted.clone().try_fold(0u64, |sum, t| sum.checked_add(t.byte_length))
            .context("Ergo draft prefetch overflow")?;
        let largest = wanted.map(|t| t.byte_length).max().unwrap_or(0);
        let sources = fp8.into_iter().map(|(matrix, payload)| Ok((matrix,
            payload.checked_mul(2).context("Ergo draft FP8 source overflow")?.max(256))))
            .collect::<Result<_>>()?;
        Ok(Self::Mount { prefetch, sources, upload: largest.min(step) })
    }
}

/// Draft steps run at most this many sequences; larger batches chunk.
pub const DRAFT_BATCH: usize = 16;
/// Target layers whose joined residual the drafter reads (checkpoint order).
pub const TAP_LAYERS: [usize; 5] = [1, 16, 31, 46, 61];

/// The draft batch a launch admits: `min(CONCURRENCY, 16)`.
pub fn draft_batch(slots: usize) -> usize {
    slots.min(DRAFT_BATCH)
}

/// The drafter's home: the rank that holds the vocabulary head.
pub fn home(gpus: usize) -> Result<u8> {
    ensure!(matches!(gpus, 1 | 2), "Ergo drafter needs one or two RTX ranks");
    Ok(u8::try_from(gpus - 1)?)
}

/// What the launch asks the drafter to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftRequest {
    pub gpus: usize,
    pub slots: usize,
    pub sms: usize,
    /// Served context: the paged draft pool's per-request limit.
    pub context: usize,
    pub unit_rows: usize,
    pub waves: usize,
    pub decode_rows: usize,
    pub kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// `SPECULATOR_FP8`: FP8 body projections (fc, Markov and norms stay BF16).
    pub fp8: bool,
}

/// The drafter's owners, in the order the engine allocates them.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftOwners {
    pub home: u8,
    /// `ergo.draft.weights`: the drafter's own weight arena.
    pub weights: u64,
    /// `ergo.draft.kv.<layer>.<k|v>`: bytes of each K and V plane per 64-row target page.
    pub kv_planes: Vec<u64>,
    /// `ergo.draft.page_tables`: the rebased per-sequence page tables.
    pub page_tables: u64,
    /// `ergo.draft.workspace.<name>`: the shared drafter's runtime buffers.
    pub workspace: Vec<(String, u64)>,
    /// Pinned host landing of draft tokens and confidence.
    pub landing: u64,
    /// `ergo.draft.workspace.staging.<name>`: the drafter's ordered H2D staging,
    /// each sized to its destination on first upload.
    pub staging: Vec<(String, u64)>,
    /// `ergo.draft.taps.prefill[w]`: one per prefill wave.
    pub taps_prefill: Vec<u64>,
    /// `ergo.draft.taps.decode`: the only tap owner decode/verify graphs read.
    pub taps_decode: u64,
    /// `ergo.draft.input.<name>`: draft input gather on the embedding rank (GPU 0).
    pub input: Vec<(String, u64)>,
    /// Pinned ordered upload of the draft input token IDs.
    pub input_upload: u64,
    /// `ergo.draft.load.*`: the load-stage transients.
    pub load: DraftLoad,
}

impl DraftOwners {
    /// Bytes of one drafter page (`DraftPagePool` page of 64 rows) over every plane;
    /// refuses a sum that overflows `u64` instead of wrapping.
    pub fn page_bytes(&self) -> Result<u64> {
        self.kv_planes.iter().try_fold(0u64, |sum, &plane| sum.checked_add(plane))
            .context("Ergo draft page bytes overflow u64")
    }

    /// Owners of `snapshot` under `request`, from the shared runtime layout.
    pub fn from_snapshot(snapshot: &Path, target: &ErgoConfig, request: DraftRequest) -> Result<Self> {
        let config = BlockDsparkConfig::read(snapshot)?;
        let window = config.window.context("Ergo dSpark declares a sliding window")?;
        let storage = DraftStorage::Paged { context_limit: request.context, window: Some(window) };
        let layout = BlockDsparkRuntimeLayout::with_storage(snapshot, request.slots, draft_batch(request.slots),
            request.sms, "ergo/dspark", request.kv_cache, matrices(request.fp8), storage, super::PAGE_ROWS as usize)?;
        let load = DraftLoad::read(snapshot, &layout)?;
        Self::from_layout(&layout, target, request, load)
    }

    pub fn from_layout(layout: &BlockDsparkRuntimeLayout, target: &ErgoConfig, request: DraftRequest, load: DraftLoad)
        -> Result<Self> {
        let config = &layout.config;
        ensure!(config.hidden == target.hidden && config.vocab == target.vocab_size,
            "Ergo dSpark hidden/vocabulary {}/{} differ from the target {}/{}", config.hidden, config.vocab,
            target.hidden, target.vocab_size);
        ensure!(config.taps == TAP_LAYERS && config.block > 0,
            "Ergo dSpark taps {:?} differ from LayerExit{TAP_LAYERS:?}", config.taps);
        ensure!(request.unit_rows > 0 && (1..=3).contains(&request.waves) && request.decode_rows > 0,
            "Ergo dSpark tap owners need admitted unit, wave and decode rows");
        let plane = (super::PAGE_ROWS as usize)
            .checked_mul(request.kv_cache.plane_record_bytes(config.kv_heads, config.head_dim))
            .context("Ergo draft page overflow")? as u64;
        let kv_planes = vec![plane; config.layers.checked_mul(2).context("Ergo draft planes overflow")?];
        let mut page_tables = None;
        let mut workspace = Vec::new();
        for (name, bytes) in &layout.buffers {
            if name.ends_with(".k_ring") || name.ends_with(".v_ring") { continue; }
            if name == "context.page-table" { page_tables = Some(*bytes as u64); continue; }
            workspace.push((name.clone(), *bytes as u64));
        }
        let page_tables = page_tables.context("Ergo paged drafter layout has no page table owner")?;
        ensure!(layout.matrices() == matrices(request.fp8), "Ergo dSpark layout differs from its fc/body storage");
        let row = config.taps.len().checked_mul(config.hidden).and_then(|n| n.checked_mul(2))
            .context("Ergo tap row overflow")?;
        let tap = |rows: usize| rows.checked_mul(row).map(|n| n as u64).context("Ergo tap owner overflow");
        let batch = draft_batch(request.slots);
        let rows = batch.checked_mul(config.block).context("Ergo draft rows overflow")?;
        let tap_rows = TAP_ROWS as u64;
        let staging = [("page-table", page_tables), ("positions", rows as u64 * 8),
            ("tables", batch as u64 * 12), ("anchors", batch as u64 * 4),
            ("context-positions", tap_rows * 8), ("context-slots", tap_rows * 4)]
            .map(|(name, bytes)| (name.to_owned(), bytes.max(256))).to_vec();
        let hidden = config.hidden;
        let mut input = vec![
            ("ids".to_owned(), (rows * 4).max(256) as u64),
            ("f32".to_owned(), rows.checked_mul(hidden * 4).context("Ergo draft input overflow")? as u64),
        ];
        if request.gpus == 2 {
            input.push(("bf16".to_owned(), (rows * hidden * 2) as u64));
        }
        Ok(Self {
            home: home(request.gpus)?,
            weights: layout.weights.bytes() as u64,
            kv_planes,
            page_tables,
            workspace,
            landing: layout.host_landing as u64,
            staging,
            taps_prefill: (0..request.waves).map(|_| tap(request.unit_rows)).collect::<Result<_>>()?,
            taps_decode: tap(request.decode_rows)?,
            input,
            input_upload: (rows * 4).max(256) as u64,
            load,
        })
    }
}

/// Per-rank bytes of one 64-row pool page: the target's records, plus the
/// drafter's K/V planes on its home rank (the draft pool shares the token budget).
pub fn pool_unit_bytes(cache: &crate::families::ergo::cache::ErgoCacheLayout, draft: Option<&DraftOwners>)
    -> Result<Vec<u64>> {
    cache.geometry.ranks.iter().enumerate().map(|(rank, geometry)| {
        let draft = match draft.filter(|draft| usize::from(draft.home) == rank) {
            Some(draft) => draft.page_bytes()?,
            None => 0,
        };
        geometry.persistent_unit_bytes.checked_add(draft)
            .with_context(|| format!("Ergo rank {rank} pool unit bytes overflow u64"))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review #1594 (3): page and pool-unit sums refuse u64 overflow instead of wrapping.
    #[test]
    fn page_and_pool_unit_bytes_refuse_u64_overflow() {
        let owners = |kv_planes: Vec<u64>, home: u8| DraftOwners { home, weights: 0, kv_planes, page_tables: 0,
            workspace: Vec::new(), landing: 0, staging: Vec::new(), taps_prefill: Vec::new(), taps_decode: 0,
            input: Vec::new(), input_upload: 0, load: DraftLoad::Mount { prefetch: 0, sources: Vec::new(), upload: 0 } };
        assert_eq!(owners(vec![3, 4], 0).page_bytes().unwrap(), 7);
        assert!(owners(vec![u64::MAX, 1], 0).page_bytes().is_err());
        let cfg = crate::families::ergo::config::ErgoConfig::from_hf(&crate::plan::testing::ergo_config()).unwrap();
        let cache = crate::families::ergo::cache::ErgoCacheLayout::new(&cfg, 1).unwrap();
        let target = cache.geometry.ranks[0].persistent_unit_bytes;
        assert_eq!(pool_unit_bytes(&cache, Some(&owners(vec![5], 0))).unwrap(), vec![target + 5]);
        assert!(pool_unit_bytes(&cache, Some(&owners(vec![u64::MAX - target + 1], 0))).is_err());
        assert!(pool_unit_bytes(&cache, Some(&owners(vec![u64::MAX, 1], 0))).is_err());
        assert_eq!(pool_unit_bytes(&cache, None).unwrap(), vec![target]);
    }

    #[test]
    fn draft_batch_chunks_at_sixteen_and_home_is_the_head_rank() {
        assert_eq!([1, 4, 16, 17, 64].map(draft_batch), [1, 4, 16, 16, 16]);
        assert_eq!(home(1).unwrap(), 0);
        assert_eq!(home(2).unwrap(), 1);
        assert!(home(3).is_err());
    }

    /// The pinned Ergo-dspark config as a header-only BF16 snapshot.
    fn ergo_snapshot() -> Result<tempfile::TempDir> {
        use crate::plan::testing::{t, write_safetensors};
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../formats/block_dspark/fixtures/ergo-dspark-config.json"))?;
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), serde_json::to_vec(&raw)?)?;
        let cfg = BlockDsparkConfig::from_json(&raw)?;
        let tensors = std::cell::RefCell::new(Vec::new());
        crate::formats::block_dspark::block_dspark_weight_recipe(&cfg, |name, shape| {
            tensors.borrow_mut().push(t(name, "BF16", shape)); Ok::<_, anyhow::Error>(())
        }, |parts, cols| { for (name, rows) in parts { tensors.borrow_mut().push(t(*name, "BF16", &[*rows, cols])); } Ok(()) })?;
        write_safetensors(&root.path().join("model.safetensors"), &tensors.into_inner());
        Ok(root)
    }

    fn request(fp8: bool) -> DraftRequest {
        DraftRequest { gpus: 1, slots: 16, sms: 188, context: 1 << 20, unit_rows: 1024, waves: 3, decode_rows: 64,
            kv_cache: cuteafd_core::GqaPlaneKvLayout::Fp8, fp8 }
    }

    /// Review #1482 I2: `SPECULATOR_FP8` converts every body projection while fc,
    /// the Markov head and the norms stay BF16; the admitted weight owner is exactly
    /// the arena the runtime requests, and the FP8 scratch covers the body only.
    #[test]
    fn ergo_fp8_converts_the_body_keeps_fc_bf16_and_admits_its_arena() -> Result<()> {
        use crate::formats::block_dspark::block_dspark_arena_requests;
        use crate::families::glm5::draft_representation::draft_fp8_scratch_bytes;
        use crate::serving_capacity::WeightArenaLayout;
        let root = ergo_snapshot()?;
        let target = ErgoConfig::from_hf(&crate::plan::testing::ergo_config())?;
        let (h, q, kv, inter) = (8192usize, 64 * 128, 8 * 128, 16384usize);
        let body = |layer: usize| {
            let (p, a) = (format!("layers.{layer}"), format!("layers.{layer}.self_attn"));
            [(format!("{a}.q_proj.weight+{a}.k_proj.weight+{a}.v_proj.weight"), (q + 2 * kv) * h),
                (format!("{a}.o_proj.weight"), h * q),
                (format!("{p}.mlp.gate_proj.weight+{p}.mlp.up_proj.weight"), 2 * inter * h),
                (format!("{p}.mlp.down_proj.weight"), h * inter)]
        };
        let mut totals = Vec::new();
        for fp8 in [false, true] {
            assert_eq!(matrices(fp8).fc, GlmDraftRepresentation::Bf16Only);
            let owners = DraftOwners::from_snapshot(root.path(), &target, request(fp8))?;
            let requests = block_dspark_arena_requests(root.path(), matrices(fp8))?;
            assert_eq!(owners.weights, WeightArenaLayout::new("ergo/dspark/gpu0", requests.clone())?.bytes() as u64,
                "ergo.draft.weights is the arena draft::load requests");
            let get = |name: &str| requests.iter().find(|(n, _)| n == name).map(|(_, bytes)| *bytes);
            assert_eq!(get("fc.weight"), Some(WeightArenaLayout::allocation_bytes(h * 5 * h * 2)), "fc stays BF16");
            assert_eq!((get("fc.weight.payload"), get("fc.weight.scales")), (None, None));
            for layer in 0..5 {
                for (matrix, values) in body(layer) {
                    let (bf16, payload, scales) = (get(&matrix), get(&format!("{matrix}.payload")),
                        get(&format!("{matrix}.scales")));
                    if fp8 {
                        assert_eq!((bf16, payload, scales), (None, Some(values), Some(values / 128 * 4)), "{matrix}");
                    } else {
                        assert_eq!((bf16, payload, scales),
                            (Some(WeightArenaLayout::allocation_bytes(values * 2)), None, None), "{matrix}");
                    }
                }
            }
            assert_eq!(get("markov_head.markov_w1.weight"), Some(262_144 * 256 * 2));
            assert_eq!(get("layers.0.input_layernorm.weight"), Some(h * 2));
            let scratch = owners.workspace.iter().find(|(name, _)| name == "workspace.fp8-linear").map(|(_, n)| *n);
            let body_scratch = [(h, q + 2 * kv), (h, 2 * kv), (q, h), (h, 2 * inter), (inter, h)].into_iter()
                .map(|(k, n)| draft_fp8_scratch_bytes(2048, k as u64, n as u64, 188, 0)).max().unwrap();
            assert_eq!(scratch, fp8.then_some(body_scratch.max(256)), "FP8 scratch serves the body projections only");
            totals.push(requests.iter().map(|(_, n)| *n).sum::<usize>());
        }
        let converted = (0..5).flat_map(body).map(|(_, values)| values).sum::<usize>();
        assert_eq!(totals[0] - totals[1], converted * 2 - converted - converted / 128 * 4,
            "FP8 saves exactly the body's BF16 halves less its scales");
        Ok(())
    }

    fn projection(k: usize, n: usize, rows: usize) -> serde_json::Value {
        serde_json::json!({"name": format!("draft_bf16_k{k}_n{n}"), "pointers": [{"name":"x"},{"name":"w"},{"name":"out"}],
            "scalars": [{"type":"int32"}], "capacity_rows": rows, "scratch_bytes_at_capacity": {},
            "geometry": {"width": k, "outputs": n, "output_dtype": "torch.bfloat16", "reduction": "ordered_k16",
                "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]}})
    }

    /// Review #1482 I3: the drafter's linked BF16 programs resolve by role from the raw
    /// inventory, representation-specific (FP8 links fc only), and a missing role or
    /// one whose geometry or rows do not fit refuses before any sample or solve.
    #[test]
    fn drafter_programs_resolve_by_role_and_refuse_missing_or_mismatched_geometry() -> Result<()> {
        use crate::formats::block_dspark::PROJECTION_ROLES;
        use crate::placement::inventory::ProgramsManifest;
        let root = ergo_snapshot()?;
        let raw = |entries: Vec<serde_json::Value>| ProgramsManifest::from_manifest(&serde_json::json!({"programs": entries}));
        let shapes = [(40960, 8192), (8192, 10240), (8192, 2048), (8192, 8192), (8192, 32768), (16384, 8192)];
        let full = raw(shapes.iter().map(|&(k, n)| projection(k, n, 2048)).collect())?;
        let bf16 = DraftPrograms::resolve(root.path(), 16, false, &full)?;
        assert_eq!(bf16.linked.iter().map(|(role, ..)| *role).collect::<Vec<_>>(), PROJECTION_ROLES);
        assert_eq!(bf16.linked.iter().map(|&(_, k, n, _)| (k, n)).collect::<Vec<_>>(), shapes);
        assert_eq!(bf16.rows, 2048);
        let fp8 = DraftPrograms::resolve(root.path(), 64, true, &full)?;
        assert_eq!(fp8.linked, [("fc", 40960, 8192, "draft_bf16_k40960_n8192".to_owned())]);
        // The raw inventory lacks the fc role: both representations refuse.
        let missing = raw(shapes[1..].iter().map(|&(k, n)| projection(k, n, 2048)).collect())?;
        for fp8 in [false, true] {
            let refused = format!("{:#}", DraftPrograms::resolve(root.path(), 16, fp8, &missing).unwrap_err());
            assert!(refused.contains("fc projection draft_bf16_k40960_n8192 is missing"), "{refused}");
        }
        // Body roles are linked only in BF16.
        let fc_only = raw(vec![projection(40960, 8192, 2048)])?;
        assert!(DraftPrograms::resolve(root.path(), 16, true, &fc_only).is_ok());
        let refused = format!("{:#}", DraftPrograms::resolve(root.path(), 16, false, &fc_only).unwrap_err());
        assert!(refused.contains("qkv projection draft_bf16_k8192_n10240 is missing"), "{refused}");
        // Wrong geometry under the right name, or too few rows, refuses.
        let mut wide = projection(40960, 8192, 2048);
        wide["geometry"]["width"] = serde_json::json!(8192);
        for wrong in [wide, projection(40960, 8192, 1024)] {
            let refused = format!("{:#}", DraftPrograms::resolve(root.path(), 16, true, &raw(vec![wrong])?).unwrap_err());
            assert!(refused.contains("fc projection draft_bf16_k40960_n8192 does not fit"), "{refused}");
        }
        Ok(())
    }
}
