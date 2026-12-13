//! #560 Qwen4 MoE warm DFlash2 mark contract. No allocator or copy submission lives here.
//! The target is any immutable Qwen4 MoE publication in the trusted HF cache (the official
//! FP8 release or an MC quant at any served core view, #616); the drafter stays pinned.
use crate::families::glm5::draft_physical::{GlmDflashConfig, RING};
use crate::plan::checkpoint::CoreView;
use anyhow::{Context, Result, ensure};
use cuteafd_core::prefix::{HostCacheGeometry, mark_slots_with_host};
use cuteafd_core::{DraftRecords, DraftSpecies, GqaPlaneKvLayout, KvRecords, PrefixIdentity};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
};

const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const MODEL_ID: &str = "RadixArk/Qwen4-35B-A3B-Dflash2";
const REVISION: &str = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8";
/// B10's next-layer mixed-input tap, checkpoint-native BF16 body, K then V raw planes,
/// same modulo positions in the live ring and the saved mark. A semantic/layout change
/// must bump this discriminant, even when the byte extents happen to match.
const FORMAT: &str = "qwen4-dflash2-mark-v1/next-layer-mixed-input/bf16-body/kv-modulo";

/// One parsed descriptor for program selection, owners and (when installed) execution.
/// Reading cold does not inspect weight files or require a published snapshot.
#[derive(Debug, Clone)]
pub struct ParsedDrafter {
    snapshot: Option<PathBuf>,
    config: GlmDflashConfig,
    canonical_config: Vec<u8>,
}

impl ParsedDrafter {
    pub fn read(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("config.json");
        let value =
            serde_json::from_slice(&fs::read(&path).with_context(|| {
                format!("read Qwen4 DFlash2 drafter config {}", path.display())
            })?)
            .with_context(|| format!("parse Qwen4 DFlash2 drafter config {}", path.display()))?;
        let mut parsed = Self::from_value(&value)
            .with_context(|| format!("validate Qwen4 DFlash2 drafter config {}", path.display()))?;
        parsed.snapshot = Some(snapshot.to_owned());
        Ok(parsed)
    }

    pub fn from_value(value: &serde_json::Value) -> Result<Self> {
        fn canonical(value: &serde_json::Value) -> serde_json::Value {
            match value {
                serde_json::Value::Object(fields) => {
                    let ordered: std::collections::BTreeMap<_, _> = fields
                        .iter()
                        .map(|(key, val)| (key.clone(), canonical(val)))
                        .collect();
                    serde_json::Value::Object(ordered.into_iter().collect())
                }
                serde_json::Value::Array(items) => {
                    serde_json::Value::Array(items.iter().map(canonical).collect())
                }
                other => other.clone(),
            }
        }
        Ok(Self {
            snapshot: None,
            config: GlmDflashConfig::from_value(value)?,
            canonical_config: serde_json::to_vec(&canonical(value))?,
        })
    }

    pub fn config(&self) -> &GlmDflashConfig {
        &self.config
    }

    /// An already parsed launch descriptor cannot be reused for another snapshot.
    pub fn require_snapshot(&self, snapshot: &Path) -> Result<()> {
        ensure!(
            self.snapshot.as_deref() == Some(snapshot),
            "Qwen4 DFlash2 descriptor belongs to another checkpoint"
        );
        Ok(())
    }

    /// The first opt-in accepts only the reviewed pinned HF publication in the launch's
    /// trusted HF cache, not arbitrary mutable local weights or lookalike path suffixes.
    /// Bind content-addressed blob names and the actual raw weight header/size. This is
    /// *header-only* provenance under the cache's immutable-blob contract, not a claim
    /// that the body was hashed. The runtime must pass this same descriptor to loading.
    pub fn warm_identity(
        &self,
        trusted_hf_home: &Path,
        layout: WarmRingLayout,
        target: WarmTargetIdentity,
    ) -> Result<WarmRingIdentity> {
        ensure!(
            WarmRingLayout::new(&self.config, layout.kv)? == layout,
            "warm DFlash2 mark layout differs from parsed checkpoint"
        );
        let snapshot = self
            .snapshot
            .as_ref()
            .context("warm DFlash2 needs a pinned installed checkpoint")?;
        let repo = crate::model_cache_dir(trusted_hf_home, MODEL_ID);
        let expected = repo.join("snapshots").join(REVISION);
        ensure!(
            *snapshot == expected,
            "warm DFlash2 needs {MODEL_ID}@{REVISION} in the trusted cache"
        );
        let snapshot_meta = fs::symlink_metadata(snapshot)?;
        ensure!(
            snapshot_meta.is_dir() && !snapshot_meta.file_type().is_symlink(),
            "warm DFlash2 needs an immutable revision directory"
        );
        let config_blob = published_blob(
            &repo,
            &snapshot.join("config.json"),
            "b2daeb1fd1a7ba4cd3949be7a999338747fe97ee",
        )?;
        let weight_blob = published_blob(
            &repo,
            &snapshot.join("model.safetensors"),
            "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
        )?;
        let path = snapshot.join("model.safetensors");
        let mut file = fs::File::open(&path)?;
        let size = file.metadata()?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        let header_len = u64::from_le_bytes(len);
        ensure!(
            header_len > 0
                && header_len <= 64 * 1024 * 1024
                && header_len.checked_add(8).is_some_and(|end| end <= size),
            "invalid warm DFlash2 safetensors header extent"
        );
        let mut header = vec![0; usize::try_from(header_len)?];
        file.read_exact(&mut header)?;
        // The actual reader still validates all tensor shapes and bounds before loading.
        let mut hasher = Sha256::new();
        for field in [
            FORMAT.as_bytes(),
            MODEL_ID.as_bytes(),
            REVISION.as_bytes(),
            self.canonical_config.as_slice(),
            b"config.json",
            config_blob.as_bytes(),
            b"model.safetensors",
            weight_blob.as_bytes(),
            &size.to_le_bytes(),
            &header,
        ] {
            frame(&mut hasher, field);
        }
        Ok(WarmRingIdentity {
            checkpoint: hasher.finalize().into(),
            layout,
            target,
        })
    }
}

fn frame(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

/// Require the normal HF snapshot symlink, pointing directly to a regular named
/// blob inside this model's immutable cache. Mutable local copies are refused.
fn published_blob(repo: &Path, file: &Path, expected_id: &str) -> Result<String> {
    let link = fs::read_link(file).with_context(|| {
        format!(
            "warm DFlash2 requires a published blob link: {}",
            file.display()
        )
    })?;
    let id = link
        .file_name()
        .and_then(|v| v.to_str())
        .context("missing published blob digest")?;
    ensure!(
        id == expected_id,
        "DFlash2 blob link differs from the reviewed revision"
    );
    ensure!(
        link == Path::new("../../blobs").join(id),
        "DFlash2 snapshot link is not its own model's blob"
    );
    let blob = repo.join("blobs").join(id);
    let meta = fs::symlink_metadata(&blob)?;
    if !meta.is_file() {
        // SparkNest deduplicates HF LFS names into hub/blobs/xx/content-id. The
        // reviewed logical blob identity stays the same; validate the exact
        // relative shape and forbid arbitrary symlink chains/local substitutions.
        ensure!(
            meta.file_type().is_symlink(),
            "DFlash2 published blob is not a file or SparkNest link"
        );
        let shared = fs::read_link(&blob)?;
        let key = shared
            .file_name()
            .and_then(|name| name.to_str())
            .context("missing SparkNest blob key")?;
        ensure!(
            key.len() == 64
                && key
                    .as_bytes()
                    .iter()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "invalid SparkNest blob key"
        );
        ensure!(
            shared == Path::new("../../blobs").join(&key[..2]).join(key),
            "DFlash2 blob link must stay in the shared content store"
        );
        let backing = repo
            .parent()
            .context("missing HF hub")?
            .join("blobs")
            .join(&key[..2])
            .join(key);
        let meta = fs::symlink_metadata(backing)?;
        ensure!(
            meta.is_file() && meta.permissions().readonly(),
            "SparkNest backing must be a read-only file"
        );
    }
    Ok(id.to_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmRingLayout {
    kv: GqaPlaneKvLayout,
    plane_rows: usize,
    plane_bytes: usize,
    planes: usize,
    mark_bytes: u64,
}

impl WarmRingLayout {
    pub fn new(cfg: &GlmDflashConfig, kv: GqaPlaneKvLayout) -> Result<Self> {
        // First reviewed scope only. These bounds also make the shared row-size
        // arithmetic exact without unchecked products on arbitrary config dimensions.
        ensure!(
            cfg.layers == 5
                && cfg.window == RING
                && cfg.kv_heads == KV_HEADS
                && cfg.head_dim == HEAD_DIM
                && cfg.taps == [19, 23, 27, 31, 35]
                && cfg.causal
                && !cfg.sample_from_anchor,
            "unsupported warm Qwen4 DFlash2 ring/tap geometry"
        );
        let record = kv.plane_record_bytes(cfg.kv_heads, cfg.head_dim);
        let plane_bytes = record
            .checked_mul(cfg.window)
            .context("warm DFlash2 plane extent overflow")?;
        let planes = cfg
            .layers
            .checked_mul(2)
            .context("warm DFlash2 plane count overflow")?;
        let mark_bytes = u64::try_from(
            plane_bytes
                .checked_mul(planes)
                .context("warm DFlash2 mark extent overflow")?,
        )?;
        Ok(Self {
            kv,
            plane_rows: cfg.window,
            plane_bytes,
            planes,
            mark_bytes,
        })
    }
    pub fn plane_bytes(self) -> usize {
        self.plane_bytes
    }
    pub fn planes(self) -> usize {
        self.planes
    }
    pub fn mark_bytes(self) -> u64 {
        self.mark_bytes
    }
    pub fn records(self) -> DraftRecords {
        DraftRecords::new(
            DraftSpecies::Dflash,
            KvRecords::gqa_planes(self.kv, KV_HEADS, HEAD_DIM),
        )
    }

    /// Warm layout is a distinct mark format; keep the target's existing typed
    /// records and fold its prior geometry into the versioned layout fingerprint.
    /// Full drafter checkpoint identity is checked separately in family metadata.
    pub fn prefix_identity(self, target: PrefixIdentity) -> Result<PrefixIdentity> {
        ensure!(
            target.draft.is_none(),
            "warm DFlash2 target already has draft records"
        );
        Ok(target.with_draft(Some(self.records())).with_geometry(&[
            target.geometry,
            1,
            self.plane_rows as u64,
            self.planes as u64,
            self.plane_bytes as u64,
        ]))
    }

    /// Add the ring to the existing positional mark class; never the separate
    /// one-per-conversation draft slab. Target owner extents precede the ring.
    pub fn host_geometry(self, target: HostCacheGeometry) -> Result<HostCacheGeometry> {
        ensure!(
            target.mark_bytes > 0 && target.draft_bytes == 0 && target.draft_page_bytes == 0,
            "warm DFlash2 requires the target-only positional mark class"
        );
        let mark_bytes = target
            .mark_bytes
            .checked_add(self.mark_bytes())
            .context("combined mark extent overflow")?;
        Ok(HostCacheGeometry {
            mark_bytes,
            ..target
        })
    }

    pub fn combined_marks(
        self,
        target_mark_bytes: u64,
        lanes: u64,
        entries: u64,
        budget_bytes: u64,
        host: bool,
        explicit_slots: Option<u64>,
    ) -> Result<CombinedMarks> {
        ensure!(target_mark_bytes > 0, "warm DFlash2 needs a target mark");
        let mark_bytes = target_mark_bytes
            .checked_add(self.mark_bytes())
            .context("combined mark extent overflow")?;
        let slots = if entries == 0 {
            0
        } else {
            explicit_slots.unwrap_or_else(|| {
                mark_slots_with_host(lanes, entries, mark_bytes, budget_bytes, host)
            })
        };
        let owner_bytes = mark_bytes
            .checked_mul(slots)
            .context("combined mark arena extent overflow")?;
        Ok(CombinedMarks {
            mark_bytes,
            slots,
            owner_bytes,
        })
    }

    /// Byte ranges within *one plane* in physical modulo order. No re-packing.
    /// A full window is one copy; a partial window emits up to two nonoverlapping
    /// copies and zeroes their complement when capturing. Restore copies only
    /// the certified ranges, not the zeroed or absent region.
    pub fn copy_plan(self, valid: Option<CommittedInterval>) -> PlaneCopyPlan {
        let record = self.plane_bytes / self.plane_rows;
        let Some(valid) = valid else {
            return PlaneCopyPlan {
                copy: Vec::new(),
                zero: vec![0..self.plane_bytes],
            };
        };
        let rows = valid.end - valid.start;
        if rows == self.plane_rows {
            return PlaneCopyPlan {
                copy: vec![0..self.plane_bytes],
                zero: Vec::new(),
            };
        }
        let slot = valid.start % self.plane_rows;
        let first = rows.min(self.plane_rows - slot);
        let low = slot * record;
        let high = (slot + first) * record;
        if first < rows {
            let wrap = (rows - first) * record;
            PlaneCopyPlan {
                copy: vec![0..wrap, low..high],
                zero: vec![wrap..low],
            }
        } else {
            PlaneCopyPlan {
                copy: vec![low..high],
                zero: [0..low, high..self.plane_bytes]
                    .into_iter()
                    .filter(|r| !r.is_empty())
                    .collect(),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CombinedMarks {
    pub mark_bytes: u64,
    pub slots: u64,
    /// One coordinator prefix owner. Compute allocation rounding/tail once for this whole extent.
    pub owner_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneCopyPlan {
    pub copy: Vec<Range<usize>>,
    pub zero: Vec<Range<usize>>,
}

/// Caller binds exact admitted target checkpoint identity (not a short geometry hash)
/// and core view. The ordinary family identity remains authoritative for target restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmTargetIdentity {
    pub checkpoint: [u8; 32],
    pub core_view: CoreView,
    pub records: PrefixIdentity,
}

impl WarmTargetIdentity {
    /// Bind the actual published target's selected metadata and every indexed
    /// weight blob, including its PLE and expert tensors. Under the trusted
    /// HF/SparkNest immutable blob contract, no target body scan is needed.
    /// Any Qwen4 MoE publication at a commit revision of the trusted cache: the
    /// official FP8 release or an MC quant (its manifest too) at the served core view.
    pub fn from_checkpoint(
        checkpoint: &crate::plan::checkpoint::Checkpoint,
        trusted_hf_home: &Path,
        cfg: &super::Qwen4Config,
        kv: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Self> {
        ensure!(cfg.architecture == super::config::Qwen4Architecture::Moe
            && kv.bms_layout().is_none(), "warm DFlash2 requires non-BMS Qwen4 MoE");
        let view = checkpoint.view.as_ref().context("warm DFlash2 requires a validated target view")?;
        let (repo, publication, revision) = trusted_publication(trusted_hf_home, &checkpoint.snapshot)?;
        ensure!(view.snapshot() == checkpoint.snapshot, "warm DFlash2 target view belongs to another snapshot");
        // The snapshot's `../../blobs/<id>` links resolve under the lexical repo only when the
        // repo, `snapshots` and revision directories are real directories, not redirections.
        for dir in [repo, checkpoint.snapshot.parent().context("missing snapshots directory")?, checkpoint.snapshot.as_path()] {
            let meta = fs::symlink_metadata(dir)?;
            ensure!(meta.is_dir() && !meta.file_type().is_symlink(),
                "warm DFlash2 target requires real cache directories, not a link at {}", dir.display());
        }
        ensure!(super::Qwen4Config::from_config(&checkpoint.config)? == *cfg,
            "warm DFlash2 target descriptor differs from checkpoint config");
        ensure!(!checkpoint.weight_map.is_empty(), "warm DFlash2 target weight index is absent");
        let files: std::collections::BTreeSet<&str> = checkpoint.weight_map.values().map(String::as_str)
            .chain([view.config_name(), view.index_name()])
            .chain(view.is_mc().then_some(crate::plan::checkpoint::mc::MC_MANIFEST))
            .chain(view.quant_names().iter().map(String::as_str)).collect();
        let mut hash = Sha256::new();
        for field in [b"qwen4-warm-target-v2".as_slice(), publication.as_bytes(), revision.as_bytes(),
            view.fingerprint().as_bytes(), view.mode().name().as_bytes()] {
            frame(&mut hash, field);
        }
        for name in files {
            ensure!(Path::new(name).components().count() == 1 && !name.starts_with('.'),
                "unsupported warm DFlash2 target shard/metadata path {name}");
            let file = checkpoint.snapshot.join(name);
            let link = fs::read_link(&file).with_context(|| format!("target blob {name}"))?;
            let id = link.file_name().and_then(|n| n.to_str()).context("target blob identity absent")?;
            ensure!(matches!(id.len(), 40 | 64) && id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
                "invalid target blob identity for {name}");
            let blob = published_blob(repo, &file, id)?;
            frame(&mut hash, name.as_bytes());
            frame(&mut hash, blob.as_bytes());
            // Bind SparkNest's resolved immutable content key as well as the
            // logical HF blob name when the two identities differ.
            if fs::symlink_metadata(repo.join("blobs").join(id))?.file_type().is_symlink() {
                frame(&mut hash, fs::read_link(repo.join("blobs").join(id))?.as_os_str().as_encoded_bytes());
            }
            frame(&mut hash, &fs::metadata(file)?.len().to_le_bytes());
        }
        Ok(Self {
            checkpoint: hash.finalize().into(),
            core_view: view.mode(),
            records: PrefixIdentity::new("qwen4_moe_index_bf16_gdn_ple_v1",
                KvRecords::gqa_serving_rows(kv, cfg.kv_heads, cfg.head_dim))
                .with_split(cuteafd_core::KvSplit::layers(1)),
        })
    }
}

/// The publication a target snapshot path names inside the trusted cache:
/// `<hf_home>/hub/models--<org>--<name>/snapshots/<commit>`. Returns the repo
/// directory, its cache name and the commit; anything else (a mutable local
/// copy, a branch-named directory, another cache) is refused.
fn trusted_publication<'p>(trusted_hf_home: &Path, snapshot: &'p Path) -> Result<(&'p Path, &'p str, &'p str)> {
    let refused = || format!("warm DFlash2 target {} must be a commit snapshot in the trusted cache {}",
        snapshot.display(), trusted_hf_home.display());
    let revision = snapshot.file_name().and_then(|n| n.to_str()).with_context(refused)?;
    ensure!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "{}", refused());
    let snapshots = snapshot.parent().filter(|p| p.file_name() == Some(std::ffi::OsStr::new("snapshots"))).with_context(refused)?;
    let repo = snapshots.parent().with_context(refused)?;
    let publication = repo.file_name().and_then(|n| n.to_str())
        .filter(|name| name.strip_prefix("models--").is_some_and(|id| id.contains("--")))
        .with_context(refused)?;
    ensure!(repo.parent() == Some(trusted_hf_home.join("hub").as_path()), "{}", refused());
    Ok((repo, publication, revision))
}

/// One typed warm launch witness shared by the actual planner and runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmAdmission {
    pub identity: WarmRingIdentity,
    pub marks: CombinedMarks,
}

#[derive(Debug, Clone, Copy)]
pub struct WarmMarkRule {
    pub lanes: u64,
    pub entries: u64,
    pub budget_bytes: u64,
    pub host: bool,
    pub explicit_slots: Option<u64>,
}

impl WarmAdmission {
    pub fn layout(self) -> WarmRingLayout { self.identity.layout() }

    pub fn resolve(
        parsed: &ParsedDrafter,
        checkpoint: &crate::plan::checkpoint::Checkpoint,
        trusted_hf_home: &Path,
        cfg: &super::Qwen4Config,
        target_kv: cuteafd_core::GqaRowServingLayout,
        draft_kv: GqaPlaneKvLayout,
        rule: WarmMarkRule,
    ) -> Result<Self> {
        crate::placement::families::qwen4::moe_plan::MoeDrafter::check_target(
            parsed.config(), cfg.hidden, cfg.vocab_size, cfg.layers)?;
        let target = WarmTargetIdentity::from_checkpoint(checkpoint, trusted_hf_home, cfg, target_kv)?;
        let layout = WarmRingLayout::new(parsed.config(), draft_kv)?;
        let geometry = crate::placement::families::qwen4::host::prefix_geometry(cfg, cfg.layers, false, target_kv)?;
        let marks = layout.combined_marks(geometry.mark_bytes, rule.lanes, rule.entries,
            rule.budget_bytes, rule.host, rule.explicit_slots)?;
        let identity = parsed.warm_identity(trusted_hf_home, layout, target)?;
        Ok(Self { identity, marks })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmRingIdentity {
    checkpoint: [u8; 32],
    layout: WarmRingLayout,
    target: WarmTargetIdentity,
}

impl WarmRingIdentity {
    pub fn layout(self) -> WarmRingLayout { self.layout }
    pub fn target_records(self) -> PrefixIdentity { self.target.records }
    pub fn target(self) -> WarmTargetIdentity { self.target }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmDflashContext {
    identity: WarmRingIdentity,
    interval: CommittedInterval,
}

impl WarmDflashContext {
    pub fn capture(
        identity: WarmRingIdentity,
        valid: Option<CommittedInterval>,
        frontier: usize,
    ) -> Option<Self> {
        let interval = valid.filter(|interval| interval.end == frontier)?;
        Some(Self { identity, interval })
    }

    /// Incompatible/absent metadata or a wrong frontier keeps target restore exact
    /// but starts the drafter cold. This never blesses bytes left by a reused slot.
    pub fn restore(self, expected: WarmRingIdentity, frontier: usize) -> Option<CommittedInterval> {
        (self.identity == expected && self.interval.end == frontier).then_some(self.interval)
    }
}

/// The only valid context is the contiguous committed interval for a currently
/// bound sequence. Constructed from actual successful update rows, never proposals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedInterval {
    start: usize,
    end: usize,
}

impl CommittedInterval {
    pub fn bounds(self) -> Range<usize> {
        self.start..self.end
    }

    /// A chunk was previously appended eagerly only if the entire tapped tail
    /// belongs to the current binding's valid interval, not merely its ending position.
    pub fn covers(self, first: usize, end: usize) -> bool {
        first < end && self.start <= first && end <= self.end
    }

    /// For a successfully committed update. Caller invalidates the previous slot
    /// on bind and before an update that may partially overwrite it on failure.
    /// A gap or overlap starts a fresh interval; zero rows establish no new validity.
    pub fn append(previous: Option<Self>, first: usize, rows: usize) -> Result<Option<Self>> {
        if rows == 0 {
            return Ok(previous);
        }
        let end = first
            .checked_add(rows)
            .context("DFlash2 context frontier overflow")?;
        let start = previous
            .filter(|old| old.end == first)
            .map_or(first, |old| old.start);
        Ok(Some(Self {
            start: start.max(end.saturating_sub(RING)),
            end,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::Qwen4Config;
    use crate::placement::families::qwen4::host::prefix_geometry;

    /// The first qualified target publication (#560), used by the explicit installed checks.
    const TARGET_MODEL: &str = "Qwen/Qwen4-35B-A3B-FP8";
    const TARGET_REVISION: &str = "96ea0a8503cae69ab63ba4710bce595e50d2998e";

    fn drafter_value() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_dflash2_config.json"
        ))
        .unwrap()
    }

    fn drafter() -> ParsedDrafter {
        ParsedDrafter::from_value(&drafter_value()).unwrap()
    }

    fn target_geometry() -> HostCacheGeometry {
        let cfg = Qwen4Config::from_config(
            &serde_json::from_str(include_str!(
                "../../../tests/fixtures/qwen4_moe_text_config.json"
            ))
            .unwrap(),
        )
        .unwrap();
        prefix_geometry(
            &cfg,
            cfg.layers,
            false,
            cuteafd_core::GqaRowServingLayout::Fp8,
        )
        .unwrap()
    }

    #[test]
    fn warm_dflash2_combined_owner_and_host_rounding_use_real_geometry() -> Result<()> {
        let parsed = drafter();
        let target = target_geometry();
        assert_eq!(target.mark_bytes, 64_536_576);
        for (kv, ring_bytes, budget_slots) in [
            (GqaPlaneKvLayout::Fp8, 5_570_560, 30),
            (GqaPlaneKvLayout::I8, 5_570_560, 30),
            (GqaPlaneKvLayout::Bf16, 10_485_760, 28),
        ] {
            let layout = WarmRingLayout::new(parsed.config(), kv)?;
            assert_eq!(layout.planes(), 10);
            assert_eq!(layout.mark_bytes(), ring_bytes);
            let combined = layout.host_geometry(target)?;
            assert_eq!(combined.mark_bytes, target.mark_bytes + ring_bytes);
            assert_eq!(
                (
                    combined.page_bytes,
                    combined.draft_bytes,
                    combined.draft_page_bytes
                ),
                (target.page_bytes, 0, 0)
            );
            let chunk = target.chunk_bytes();
            assert_eq!(chunk, 256 << 20);
            assert_eq!(chunk / target.mark_bytes, 4);
            assert_eq!(chunk / combined.mark_bytes, 3);
            for concurrency in [4, 8] {
                let cold = target.required_bytes(8192, concurrency, chunk).unwrap();
                let warm = combined.required_bytes(8192, concurrency, chunk).unwrap();
                assert_eq!(warm - cold, 512 << 20);
            }
            let marks = layout.combined_marks(target.mark_bytes, 4, 32, 2048 << 20, false, None)?;
            assert_eq!(marks.slots, budget_slots);
            assert_eq!(marks.owner_bytes, marks.slots * combined.mark_bytes);
            let staging =
                layout.combined_marks(target.mark_bytes, 4, 32, 2048 << 20, true, None)?;
            assert_eq!(staging.owner_bytes, 2 * combined.mark_bytes);
            assert_eq!(
                layout
                    .combined_marks(target.mark_bytes, 4, 32, 0, true, Some(7))?
                    .slots,
                7
            );
            assert_eq!(
                layout
                    .combined_marks(target.mark_bytes, 4, 0, 2048 << 20, true, Some(7))?
                    .owner_bytes,
                0
            );
            assert!(
                layout
                    .combined_marks(u64::MAX, 1, 1, u64::MAX, true, None)
                    .is_err()
            );
            assert!(
                layout
                    .combined_marks(target.mark_bytes, 1, 1, u64::MAX, true, Some(u64::MAX))
                    .is_err()
            );
        }
        assert_eq!(
            mark_slots_with_host(4, 32, target.mark_bytes, 2048 << 20, false),
            33
        );
        let fp8 = WarmRingLayout::new(parsed.config(), GqaPlaneKvLayout::Fp8)?;
        let i8 = WarmRingLayout::new(parsed.config(), GqaPlaneKvLayout::I8)?;
        assert_eq!(fp8.mark_bytes(), i8.mark_bytes());
        assert_ne!(fp8.records(), i8.records());
        let target = PrefixIdentity::NATIVE.with_geometry(&[2, 3]);
        assert_ne!(fp8.prefix_identity(target)?, target);
        assert_ne!(fp8.prefix_identity(target)?, i8.prefix_identity(target)?);
        Ok(())
    }

    #[test]
    fn warm_dflash2_committed_interval_rejects_stale_gap_and_partial_uncommitted_tail() -> Result<()>
    {
        let binding = CommittedInterval::append(None, 0, 0)?;
        assert_eq!(binding, None);
        let one = CommittedInterval::append(binding, 0, 63)?.unwrap();
        let more = CommittedInterval::append(Some(one), 63, 1)?.unwrap();
        assert_eq!(more.bounds(), 0..64);
        assert!(more.covers(10, 64));
        assert!(!more.covers(64, 65));
        // A gapped update establishes a fresh interval even if its end is the expected frontier.
        let gap = CommittedInterval::append(Some(more), 100, 8)?.unwrap();
        assert_eq!(gap.bounds(), 100..108);
        assert!(!gap.covers(64, 108));
        let kept = CommittedInterval::append(Some(gap), 108, 3)?.unwrap();
        assert_eq!(kept.bounds(), 100..111);
        assert_eq!(
            CommittedInterval::append(Some(kept), 111, 4096)?
                .unwrap()
                .bounds(),
            2159..4207
        );
        // Explicit new binding uses None, irrespective of the stale slot's end.
        let rebound = CommittedInterval::append(None, 4090, 117)?.unwrap();
        assert_eq!(rebound.bounds(), 4090..4207);
        assert!(!rebound.covers(2159, 4207));
        assert!(CommittedInterval::append(Some(rebound), usize::MAX, 1).is_err());
        Ok(())
    }

    #[test]
    fn warm_dflash2_modulo_copy_plan_covers_valid_bytes_once_and_zeros_only_the_complement()
    -> Result<()> {
        let layout = WarmRingLayout::new(drafter().config(), GqaPlaneKvLayout::Fp8)?;
        let rec = layout.plane_bytes() / RING;
        for (start, rows) in [
            (0, 0),
            (0, 1),
            (2047, 1),
            (2047, 2),
            (63, RING),
            (2047, RING + 32),
            (9000, 100),
        ] {
            let interval = CommittedInterval::append(None, start, rows)?;
            let plan = layout.copy_plan(interval);
            let mut coverage = vec![false; RING];
            for range in &plan.copy {
                assert_eq!(range.start % rec, 0);
                assert_eq!(range.end % rec, 0);
                for row in &mut coverage[range.start / rec..range.end / rec] {
                    assert!(!*row);
                    *row = true;
                }
            }
            for slot in 0..RING {
                let live = interval.is_some_and(|i| i.bounds().any(|p| p % RING == slot));
                assert_eq!(coverage[slot], live);
                assert_eq!(plan.zero.iter().any(|r| r.contains(&(slot * rec))), !live);
            }
            if rows >= RING {
                assert_eq!(plan.copy, [0..layout.plane_bytes()]);
                assert!(plan.zero.is_empty());
            } else {
                assert!(plan.copy.len() <= 2 && plan.zero.len() <= 2);
            }
        }
        Ok(())
    }

    #[test]
    fn warm_dflash2_mutable_or_unbound_config_cannot_prove_checkpoint_identity() -> Result<()> {
        let root = tempfile::tempdir()?;
        fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&drafter_value())?,
        )?;
        let parsed = ParsedDrafter::read(root.path())?;
        let layout = WarmRingLayout::new(parsed.config(), GqaPlaneKvLayout::Fp8)?;
        let target = WarmTargetIdentity {
            checkpoint: [1; 32],
            core_view: CoreView::Original,
            records: PrefixIdentity::NATIVE,
        };
        assert!(parsed.warm_identity(root.path(), layout, target).is_err());
        assert!(
            drafter()
                .warm_identity(root.path(), layout, target)
                .is_err()
        );
        let mut value = drafter_value();
        value["dflash_config"]["target_layer_ids"][0] = serde_json::json!(18);
        assert!(
            WarmRingLayout::new(
                ParsedDrafter::from_value(&value)?.config(),
                GqaPlaneKvLayout::Fp8
            )
            .is_err()
        );
        Ok(())
    }

    /// A synthetic MC quant of Qwen4-35B-A3B laid out as the HF cache does: every
    /// snapshot file a `../../blobs/<id>` link to its own regular blob.
    fn cached_mc_target(home: &Path, codebook: &'static str) -> Result<PathBuf> {
        let repo = crate::model_cache_dir(home, &format!("org/Qwen4-35B-A3B-{codebook}-K4-MC"));
        let snapshot = repo.join("snapshots").join("a2e24cd3cd95bc9d732c015948a6495860947d7d");
        fs::create_dir_all(repo.join("blobs"))?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot(&snapshot, codebook, 4);
        for (index, entry) in fs::read_dir(&snapshot)?.enumerate() {
            let path = entry?.path();
            let id = format!("{index:040x}");
            fs::rename(&path, repo.join("blobs").join(&id))?;
            std::os::unix::fs::symlink(Path::new("../../blobs").join(&id), &path)?;
        }
        Ok(snapshot)
    }

    fn mc_target_identity(home: &Path, snapshot: &Path, view: CoreView) -> Result<WarmTargetIdentity> {
        let selected = crate::plan::checkpoint::CheckpointView::select(snapshot, view)?;
        let checkpoint = crate::plan::checkpoint::Checkpoint::inventory_view(&selected)?;
        let cfg = Qwen4Config::from_config(&checkpoint.config)?;
        WarmTargetIdentity::from_checkpoint(&checkpoint, home, &cfg, cuteafd_core::GqaRowServingLayout::Fp8)
    }

    /// #616: an MC quant in the trusted cache is a warm target at every served core view.
    /// Each view, codebook and blob is its own identity, so a mark saved under one never
    /// restores warm under another; the target record identity is the view-independent one.
    #[test]
    fn warm_dflash2_mc_targets_bind_codebook_view_and_blobs() -> Result<()> {
        let root = tempfile::tempdir()?;
        let home = root.path().join("hf");
        let mut seen = Vec::new();
        for codebook in ["mcg", "fitq"] {
            let snapshot = cached_mc_target(&home, codebook)?;
            for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
                let id = mc_target_identity(&home, &snapshot, view)?;
                assert_eq!(id.core_view, view);
                assert_eq!(id, mc_target_identity(&home, &snapshot, view)?, "identity is deterministic");
                assert!(seen.iter().all(|other: &WarmTargetIdentity| other.checkpoint != id.checkpoint),
                    "{codebook} {view:?} shares an identity");
                if let Some(first) = seen.first() { assert_eq!(id.records, first.records); }
                seen.push(id);
            }
        }
        // Re-pointing one shard at another published blob changes the identity.
        let snapshot = home.join("hub/models--org--Qwen4-35B-A3B-fitq-K4-MC/snapshots")
            .join("a2e24cd3cd95bc9d732c015948a6495860947d7d");
        let before = mc_target_identity(&home, &snapshot, CoreView::K6Compact)?;
        let shard = snapshot.join("core.k6.safetensors");
        let blob = snapshot.join(fs::read_link(&shard)?);
        let moved = blob.with_file_name(format!("{:040x}", 0xffff));
        fs::rename(&blob, &moved)?;
        fs::remove_file(&shard)?;
        std::os::unix::fs::symlink(Path::new("../../blobs").join(moved.file_name().unwrap()), &shard)?;
        assert_ne!(mc_target_identity(&home, &snapshot, CoreView::K6Compact)?.checkpoint, before.checkpoint);
        // A mutable local copy of a shard is refused.
        fs::remove_file(&shard)?;
        fs::copy(&moved, &shard)?;
        assert!(mc_target_identity(&home, &snapshot, CoreView::K6Compact).is_err());
        // A redirected `snapshots` directory is refused: its blob links would open another
        // repo's blobs while the identity names this one's.
        let repo = home.join("hub/models--org--Qwen4-35B-A3B-mcg-K4-MC");
        let elsewhere = root.path().join("elsewhere");
        fs::create_dir_all(&elsewhere)?;
        fs::rename(repo.join("snapshots"), elsewhere.join("snapshots"))?;
        std::os::unix::fs::symlink(elsewhere.join("snapshots"), repo.join("snapshots"))?;
        std::os::unix::fs::symlink(repo.join("blobs"), elsewhere.join("blobs"))?;
        let redirected = repo.join("snapshots/a2e24cd3cd95bc9d732c015948a6495860947d7d");
        let error = mc_target_identity(&home, &redirected, CoreView::Original).unwrap_err().to_string();
        assert!(error.contains("real cache directories"), "{error}");
        Ok(())
    }

    #[test]
    fn warm_dflash2_target_must_be_a_commit_snapshot_of_the_trusted_cache() -> Result<()> {
        let home = Path::new("/hf");
        let ok = home.join("hub/models--org--name/snapshots/a2e24cd3cd95bc9d732c015948a6495860947d7d");
        let (repo, publication, revision) = trusted_publication(home, &ok)?;
        assert_eq!((repo, publication, revision), (home.join("hub/models--org--name").as_path(),
            "models--org--name", "a2e24cd3cd95bc9d732c015948a6495860947d7d"));
        for refused in ["hub/models--org--name/snapshots/main", "hub/models--org--name/snapshots/A2E24CD3CD95BC9D732C015948A6495860947D7D",
            "hub/models--org--name/refs/a2e24cd3cd95bc9d732c015948a6495860947d7d",
            "hub/datasets--org--name/snapshots/a2e24cd3cd95bc9d732c015948a6495860947d7d",
            "hub/models--name/snapshots/a2e24cd3cd95bc9d732c015948a6495860947d7d",
            "other/models--org--name/snapshots/a2e24cd3cd95bc9d732c015948a6495860947d7d"] {
            assert!(trusted_publication(home, &home.join(refused)).is_err(), "{refused}");
        }
        assert!(trusted_publication(Path::new("/other"), &ok).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "explicit real installed target/draft and sealed placement kit forecast; CPU only"]
    fn published_qwen560_warm_forecast_charges_combined_device_and_host_marks() -> Result<()> {
        use crate::plan::{self, PlanOptions, ExpertPlacement, MediaMode, layout::LayoutOptions, spec::DraftOwnership};
        use cuteafd_core::memory_layout::Category;
        let home = PathBuf::from(std::env::var("CUTEAFD_QWEN560_HF_HOME")?);
        let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN560_PROGRAMS")?);
        let snapshot = crate::model_cache_dir(&home, TARGET_MODEL).join("snapshots").join(TARGET_REVISION);
        let draft = crate::model_cache_dir(&home, MODEL_ID).join("snapshots").join(REVISION);
        let layout = LayoutOptions {
            rtx_bytes: vec![96 << 30], host_memory: Some((256 << 30, 220 << 30)),
            context_tokens: 32_768, pool_tokens: Some(32_768), concurrency: 4, prefill_rows: 4096,
            prefill_waves: 1, decode_graphs: false, native_mtp_layers: 0, mimo_prefix_entries: 32,
            host_cache_bytes: None, workspace_manifest: Some(manifest), qwen4_moe_drafter_snapshot: Some(draft),
            qwen4_moe_warm_hf_home: None, ..Default::default()
        };
        let options = |warm: bool| PlanOptions { placement: ExpertPlacement::Local, vision: MediaMode::Off,
            audio: MediaMode::Off, draft_ownership: Some(DraftOwnership::None), layout: Some(LayoutOptions {
                qwen4_moe_warm_hf_home: warm.then(|| home.clone()), ..layout.clone()
            }), ..Default::default() };
        let cold = plan::plan(&snapshot, &options(false))?;
        let warm = plan::plan(&snapshot, &options(true))?;
        for report in [&cold, &warm] {
            ensure!(report.placement_supported && report.solver_placement.is_some(),
                "installed Qwen4 forecast refused: {:?}", report.hints);
        }
        let cold_host = cold.host_ledger.as_ref().context("cold forecast host ledger")?.host_budget_bytes;
        let warm_host = warm.host_ledger.as_ref().context("warm forecast host ledger")?.host_budget_bytes;
        assert!(warm_host > cold_host);
        let prefix = |report: &plan::PlanReport| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|i| i.category == Category::Prefix).map(|i| i.bytes).sum::<u64>();
        assert!(prefix(&warm) > prefix(&cold));
        assert_eq!(cold.memory_layout.as_ref().unwrap().pool_tokens, warm.memory_layout.as_ref().unwrap().pool_tokens);
        println!("forecast raw prefix owner {} -> {}; host quota {} -> {}", prefix(&cold), prefix(&warm), cold_host, warm_host);
        Ok(())
    }

    #[test]
    #[ignore = "explicit real pinned target and drafter identity; header-only, no weights loaded"]
    fn published_qwen560_warm_launch_witness_binds_actual_target_and_draft() -> Result<()> {
        let home = PathBuf::from(std::env::var("CUTEAFD_QWEN560_HF_HOME")?);
        let target_snapshot = crate::model_cache_dir(&home, TARGET_MODEL).join("snapshots").join(TARGET_REVISION);
        let draft_snapshot = crate::model_cache_dir(&home, MODEL_ID).join("snapshots").join(REVISION);
        let target = crate::plan::checkpoint::Checkpoint::inventory(&target_snapshot)?;
        let cfg = Qwen4Config::from_config(&target.config)?;
        let parsed = ParsedDrafter::read(&draft_snapshot)?;
        let mut previous = None;
        for kv in [GqaPlaneKvLayout::Fp8, GqaPlaneKvLayout::I8, GqaPlaneKvLayout::Bf16] {
            let rule = WarmMarkRule { lanes: 4, entries: 32, budget_bytes: 2048 << 20,
                host: false, explicit_slots: None };
            let warm = WarmAdmission::resolve(&parsed, &target, &home, &cfg,
                cuteafd_core::GqaRowServingLayout::Fp8, kv, rule)?;
            let host = WarmAdmission::resolve(&parsed, &target, &home, &cfg,
                cuteafd_core::GqaRowServingLayout::Fp8, kv, WarmMarkRule { host: true, ..rule })?;
            assert_eq!(warm.identity, host.identity);
            assert_eq!(warm.marks.slots, if kv == GqaPlaneKvLayout::Bf16 { 28 } else { 30 });
            assert_eq!(host.marks.slots, 2);
            assert_eq!(warm.marks.mark_bytes, host.marks.mark_bytes);
            assert_eq!(warm.identity.target(), host.identity.target());
            assert_eq!(warm.identity.target().core_view, CoreView::Original);
            if let Some(id) = previous { assert_ne!(warm.identity, id); }
            previous = Some(warm.identity);
            let absent = WarmAdmission::resolve(&parsed, &target, &home, &cfg,
                cuteafd_core::GqaRowServingLayout::Fp8, kv, WarmMarkRule { entries: 0, ..rule })?;
            assert_eq!(absent.marks.slots, 0);
            assert_eq!(absent.marks.owner_bytes, 0);
            println!("target identity {:02x?}; {kv:?} stride {} device slots {} host slots {}",
                warm.identity.target().checkpoint, warm.marks.mark_bytes, warm.marks.slots, host.marks.slots);
        }
        assert!(WarmTargetIdentity::from_checkpoint(&target, &home.join("wrong"),
            &cfg, cuteafd_core::GqaRowServingLayout::Fp8).is_err());
        Ok(())
    }

    /// #616: the installed MC K4 quants (refs/main of each repo) admit a warm witness at
    /// every compact core view with the same combined mark rule as the FP8 target.
    #[test]
    #[ignore = "explicit real installed MC targets and pinned drafter; header-only, no weights loaded"]
    fn published_qwen616_mc_warm_witness_binds_each_view() -> Result<()> {
        let home = PathBuf::from(std::env::var("CUTEAFD_QWEN616_HF_HOME")?);
        let parsed = ParsedDrafter::read(&crate::model_cache_dir(&home, MODEL_ID).join("snapshots").join(REVISION))?;
        let rule = WarmMarkRule { lanes: 4, entries: 32, budget_bytes: 2048 << 20, host: false, explicit_slots: None };
        let mut seen = Vec::new();
        for repo in ["MCG-K4-MC", "MUL1-K4-MC", "FITQ-K4-MC"] {
            let cache = crate::model_cache_dir(&home, &format!("wrldsuksgo2mars/Qwen4-35B-A3B-{repo}"));
            let snapshot = cache.join("snapshots").join(fs::read_to_string(cache.join("refs/main"))?.trim());
            for view in [CoreView::Original, CoreView::K8Compact, CoreView::K6Compact] {
                let selected = crate::plan::checkpoint::CheckpointView::select(&snapshot, view)?;
                let target = crate::plan::checkpoint::Checkpoint::inventory_view(&selected)?;
                let cfg = Qwen4Config::from_config(&target.config)?;
                let warm = WarmAdmission::resolve(&parsed, &target, &home, &cfg,
                    cuteafd_core::GqaRowServingLayout::Fp8, GqaPlaneKvLayout::Fp8, rule)?;
                assert_eq!(warm.identity.target().core_view, view);
                assert_eq!(warm.marks.slots, 30);
                assert!(!seen.contains(&warm.identity.target().checkpoint), "{repo} {view:?}");
                seen.push(warm.identity.target().checkpoint);
                println!("{repo} {view:?}: target identity {:02x?} stride {} slots {}",
                    &warm.identity.target().checkpoint[..8], warm.marks.mark_bytes, warm.marks.slots);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "explicit real pinned snapshot header-only check; not a unit fixture"]
    fn published_qwen560_dflash2_header_and_warm_identity() -> Result<()> {
        let home = PathBuf::from(std::env::var("CUTEAFD_QWEN560_HF_HOME")?);
        let snapshot = crate::model_cache_dir(&home, MODEL_ID)
            .join("snapshots")
            .join(REVISION);
        let parsed = ParsedDrafter::read(&snapshot)?;
        let fp8 = WarmRingLayout::new(parsed.config(), GqaPlaneKvLayout::Fp8)?;
        let i8 = WarmRingLayout::new(parsed.config(), GqaPlaneKvLayout::I8)?;
        // This tests the metadata compatibility contract, not a target-weight hash
        // or a physical ring. No target device allocation or fabricated tensors.
        let target = WarmTargetIdentity {
            checkpoint: [3; 32],
            core_view: CoreView::Original,
            records: PrefixIdentity::NATIVE,
        };
        // Header validation and physical sizing both consume the same parsed
        // checkpoint config used by the launch's admission/program selection.
        use crate::families::glm5::draft_physical::{
            GlmDflashPhysicalLayout, gqa_arena_requests, gqa_checkpoint_arena_requests_with_config,
        };
        use crate::families::glm5::draft_representation::{
            GlmDraftCapacity, GlmDraftRepresentation,
        };
        let cfg = parsed.config();
        let representation = GlmDraftRepresentation::Bf16Only;
        let arena =
            gqa_checkpoint_arena_requests_with_config(&snapshot, cfg, representation, 0, 1)?;
        assert_eq!(arena, gqa_arena_requests(cfg, representation, 0, 1)?);
        let capacity = GlmDraftCapacity::new(8, 8, cfg.block)?;
        let physical = GlmDflashPhysicalLayout::read_tp_with_config(
            &snapshot,
            cfg,
            representation,
            capacity,
            188,
            0,
            GqaPlaneKvLayout::Fp8,
            0,
            1,
        )?;
        assert_eq!(
            physical,
            GlmDflashPhysicalLayout::new(
                cfg,
                representation,
                capacity,
                188,
                0,
                GqaPlaneKvLayout::Fp8
            )?
        );
        let id = parsed.warm_identity(&home, fp8, target)?;
        assert_eq!(id, parsed.warm_identity(&home, fp8, target)?);
        let valid = CommittedInterval::append(None, 2040, 24)?;
        let mark = WarmDflashContext::capture(id, valid, 2064).unwrap();
        assert_eq!(mark.restore(id, 2064), valid);
        assert!(mark.restore(id, 2065).is_none());
        assert!(
            mark.restore(parsed.warm_identity(&home, i8, target)?, 2064)
                .is_none()
        );
        assert!(
            mark.restore(
                parsed.warm_identity(
                    &home,
                    fp8,
                    WarmTargetIdentity {
                        core_view: CoreView::K8Compact,
                        ..target
                    }
                )?,
                2064
            )
            .is_none()
        );
        assert!(WarmDflashContext::capture(id, None, 2064).is_none());
        assert!(WarmDflashContext::capture(id, valid, 2065).is_none());
        println!("warm checkpoint header identity {:02x?}", id.checkpoint);
        Ok(())
    }
}
