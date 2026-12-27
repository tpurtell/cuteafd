//! The programs of each MLA record of Kimi K3 / K3.1, by full export name.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use cuteafd_core::{check_installed_programs, InstalledProgramErrors, MlaKvLayout, PhysicalKvLayout};

use cuteafd_loader_placement::placement::ProgramSet;

/// Program-manifest families for a Kimi launch.
///
/// K3 loads `kimik3_*`; K3.1 loads `kimik3_*` and `kimik31_*`. The unprefixed `kimi_split`
/// exports (`kda_fused_h96_*`, `kda_output_h96`, `kda_commit_h96*`, `kda_core_h*`,
/// `mla_query_h*`, `mla_gate_output_h*`, `mla_rank_norm_kv*`) are selected per launch by
/// [`KvFormats::split_programs`] instead of a dead `"kimi"` namespace.
pub fn program_families(is_k31: bool) -> &'static [&'static str] {
    if is_k31 { &["kimik3", "kimik31"] } else { &["kimik3"] }
}

/// Per-launch geometry selecting the exact unprefixed Kimi `kimi_split` programs loaded on each
/// coordinator GPU, matching `NativePrograms::load_resolved_rows` and
/// `CorePrograms::load_for_ranks_rows`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProgramChargeScope {
    /// Whether the checkpoint is Kimi K3.1 sparse DSA (`cfg.dsa.is_some()`).
    pub is_k31: bool,
    /// Whether the checkpoint uses a split/compact core (`core.has_split_core()`).
    pub has_split_core: bool,
    /// Number of physical coordinator RTX GPUs (`1` or `2`).
    pub gpus: usize,
    /// Resolved decode/verify row budget (`1..=128`, mapped via [`super::decode_capacity`]).
    pub decode_rows: usize,
}

/// Every Kimi K3 / K3.1 program that reads or writes `record` pages, by full name: the target's
/// and the MLA DFlash2 drafters'. A name has the record's [`MlaKvLayout::program_suffix`] in a
/// fixed place, often mid-name, so no prefix or suffix rule finds it: `_fp8_weights` names a
/// weight format and `_kv576`/`_kv640` a stride.
pub fn record_programs(record: MlaKvLayout) -> Vec<String> {
    if record.is_bms() { return bms_candidate_programs(record).into_iter().collect(); }
    let mut names = target_programs(record);
    names.extend(drafter_programs(record));
    names
}

/// The target's: readers, context partials, gathers and writers.
fn target_programs(record: MlaKvLayout) -> Vec<String> {
    let tag = record.program_suffix();
    let mut names = Vec::new();
    for heads in ["", "_h96"] {
        for rows in [64, 128] {
            names.extend(["decode", "verify"].map(|mode| format!("kimik3_dense_mla_{mode}{heads}{tag}_m{rows}")));
        }
        names.push(format!("kimik3_dense_mla_extend{heads}{tag}_m4096"));
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla{heads}{tag}_m{rows}")));
    }
    for begin in [0, 48] {
        for rows in [64, 128] {
            names.extend([8, 16].map(|tile| format!("kimik3_mla_partial{tag}_h{begin}_t{tile}_m{rows}")));
        }
        names.extend([64, 128, 4096].map(|rows| format!("kimik31_sparse_mla_partial{tag}_h{begin}_m{rows}")));
    }
    for family in ["kimik3", "kimik31"] {
        names.push(format!("{family}_paged_staging_gather{tag}"));
        names.push(format!("{family}_mla_packed_rank_norm{tag}_m4096"));
    }
    for prefix in ["", "kimik31_"] {
        names.extend([576, 640].map(|stride| format!("{prefix}mla_rank_norm_kv{stride}{tag}_m4096")));
    }
    names
}

/// The exact Wave D candidate exports consumed by Kimi's existing family
/// routes. No draft, m128 or live twin is included in this disabled rollout.
pub fn bms_candidate_programs(record: MlaKvLayout) -> BTreeSet<String> {
    if !record.is_bms() { return BTreeSet::new(); }
    let tag = record.program_suffix();
    let mut names = BTreeSet::new();
    for family in ["kimik3", "kimik31"] {
        let sparse = family == "kimik31";
        for heads in ["", "_h96"] {
            if sparse {
                names.extend([64, 4096].map(|rows| format!("{family}_sparse_mla{heads}{tag}_m{rows}")));
            } else {
                names.extend(["decode", "verify"].map(|mode| format!("{family}_dense_mla_{mode}{heads}{tag}_m64")));
                names.insert(format!("{family}_dense_mla_extend{heads}{tag}_m4096"));
            }
        }
        for begin in [0, 48] {
            if sparse {
                names.extend([64, 4096].map(|rows| format!("{family}_sparse_mla_partial{tag}_h{begin}_m{rows}")));
            } else {
                names.extend([8, 16].map(|tile| format!("{family}_mla_partial{tag}_h{begin}_t{tile}_m64")));
            }
        }
        names.insert(format!("{family}_mla_packed_rank_norm{tag}_m4096"));
        for stride in [576, 640] {
            names.insert(cuteafd_ffi::KimiMlaSplit::rank_program_name(sparse, stride, record));
        }
        names.insert(format!("{family}_paged_staging_gather{tag}"));
        names.insert(format!("{family}_bms_page_commit{tag}"));
        for stem in ["open_write", "seal", "seal_from"] {
            names.insert(format!("{family}_mla_bms_{stem}_kv{}", record.program_tag()));
        }
    }
    names
}

/// Strict preflight for a *private*, complete BMS candidate table. This
/// is not a launch admission and cannot enable BMS in KvFormats. Pin
/// identity is supplied by the caller's verified native source lock.
#[derive(Debug)]
pub struct KimiBmsCandidateRole {
    specs: BTreeMap<String, cuteafd_ffi::programs::ProgramSpec>,
    pub arch: u64,
}

impl KimiBmsCandidateRole {
    pub fn check(manifest: &serde_json::Value, revision: &str, source_hash: &str) -> Result<Self> {
        ensure!(manifest["schema"] == 1 && manifest["diagnostic_only"] == true
            && manifest["sparkinfer_revision"] == revision && manifest["source_tree_sha256"] == source_hash,
            "Kimi private BMS candidate source identity differs from verified native pin");
        let arch = manifest["arch"].as_u64().filter(|arch| matches!(arch, 120 | 121))
            .context("Kimi private BMS candidate architecture")?;
        let entries = manifest["programs"].as_array().context("Kimi private BMS candidate entries")?;
        let mut specs = BTreeMap::new();
        let expected = MlaKvLayout::BMS.iter().map(|&layout| (layout, bms_candidate_programs(layout))).collect::<Vec<_>>();
        let digest = |key: &str, value: &serde_json::Value| value[key].as_str().is_some_and(|s|
            s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        ensure!(entries.len() == expected.iter().map(|(_, names)| names.len()).sum::<usize>(),
            "Kimi private BMS candidate inventory incomplete");
        for entry in entries {
            let spec = cuteafd_loader_placement::placement::inventory::ProgramEntry::from_manifest(entry)?.spec;
            let layout = expected.iter().find_map(|(layout, names)| names.contains(&spec.name).then_some(*layout))
                .with_context(|| format!("{} is not an expected Kimi BMS candidate", spec.name))?;
            ensure!(digest("object_sha256", entry) && entry["entry"].as_str().is_some_and(|s| !s.is_empty()),
                "{} has no exported object/entry identity", spec.name);
            cuteafd_ffi::KimiBmsDenseContract::validate_candidate(&spec, layout)
                .with_context(|| format!("Kimi BMS ABI {}", spec.name))?;
            ensure!(specs.insert(spec.name.clone(), spec).is_none(), "duplicate Kimi private BMS candidate");
        }
        Ok(Self { specs, arch })
    }

    /// Extract the same checked capability from a canonical coordinator union.
    /// Unknown/unrelated family entries are not trusted as candidate programs;
    /// every candidate is identified by both its exact name and its exporter op.
    /// This still does not authorize KvFormats/public serving admission.
    pub fn check_canonical(manifest: &serde_json::Value, revision: &str, source_hash: &str) -> Result<Self> {
        let marker = &manifest["families"]["kimi_bms_candidate"];
        ensure!(manifest["schema"] == 1 && manifest["sparkinfer_revision"] == revision
            && marker["abi_version"] == 1 && marker["decode_rows"] == 64
            && marker["prefill_rows"] == 4096 && marker["max_context"] == 1048576
            && marker["source_tree_sha256"] == source_hash,
            "Kimi canonical BMS private candidate role identity differs");
        let arch = match manifest["capability"].as_array().map(Vec::as_slice) {
            Some([major, minor]) if major == 12 && minor == 0 => 120,
            Some([major, minor]) if major == 12 && minor == 1 => 121,
            _ => anyhow::bail!("Kimi canonical BMS architecture"),
        };
        let entries = manifest["programs"].as_array().context("Kimi canonical BMS role inventory")?;
        let expected = excluded_bms_candidates();
        let mut selected = Vec::new();
        for entry in entries {
            let name = entry["name"].as_str().context("candidate role program name")?;
            if expected.contains(name) || entry["op"] == "kimi_bms_candidate" {
                ensure!(expected.contains(name) && entry["op"] == "kimi_bms_candidate",
                    "Kimi canonical BMS role name/op differs: {name}");
                selected.push(entry.clone());
            }
        }
        Self::check(&serde_json::json!({
            "schema": 1, "diagnostic_only": true, "arch": arch,
            "sparkinfer_revision": revision, "source_tree_sha256": source_hash,
            "programs": selected,
        }), revision, source_hash)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> { self.specs.keys().map(String::as_str) }

    /// Check a real linked native program table before its modules are bound.
    /// The diagnostic manifest alone is not proof that the DSO contains it.
    pub fn check_linked(&self, programs: &cuteafd_ffi::programs::Programs<'_>) -> Result<()> {
        for (name, expected) in &self.specs {
            let actual = programs.spec(name).with_context(|| format!("Kimi BMS native role missing {name}"))?;
            ensure!(actual.name == expected.name && actual.pointers == expected.pointers
                && actual.scalar_kinds == expected.scalar_kinds && actual.scratch == expected.scratch
                && actual.capacity_rows == expected.capacity_rows && actual.geometry == expected.geometry,
                "Kimi BMS linked native program differs from candidate receipt: {name}");
        }
        Ok(())
    }
}

pub fn excluded_bms_candidates() -> BTreeSet<String> {
    MlaKvLayout::BMS.iter().flat_map(|&record| bms_candidate_programs(record)).collect()
}

/// The MLA DFlash2 drafters' windowed rings: `bf16`, `fp8` and `i8` (no `i4`, no `i8` RoPE).
fn drafter_programs(record: MlaKvLayout) -> Vec<String> {
    let tag = record.program_suffix();
    let mut names = Vec::new();
    if matches!(record, MlaKvLayout::Bf16 | MlaKvLayout::Fp8 | MlaKvLayout::I8) {
        for weights in ["", "_fp8_weights"] {
            names.push(format!("kimik3_mla_draft_producer{weights}{tag}_m64"));
            names.push(format!("kimik31_mla_draft_producer{weights}_causal_h96{tag}_m64"));
        }
        for window in ["full", "w4096"] {
            names.extend(["attention", "partial"].map(|op| format!("kimik3_mla_draft_{op}_{window}{tag}_m64")));
        }
        names.push(format!("kimik31_mla_draft_attention_causal_w1024{tag}_m64"));
    }
    names
}

/// The [`record_programs`] of every integer record. A BF16 or FP8 launch neither classifies them
/// nor is charged for them.
pub fn integer_record_programs() -> BTreeSet<String> {
    MlaKvLayout::ALL.iter().filter(|record| record.int().is_some())
        .flat_map(|record| record_programs(*record)).collect()
}

/// A launch's drafter, as far as KV goes: block dSpark rings are GQA planes, not MLA records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftKv {
    Absent,
    Block,
    Mla(MlaKvLayout),
}

/// Resolve Kimi's [`DraftKv`] from an actual resolved drafter snapshot's `config.json`, using
/// [`cuteafd_core::resolve_active_mla_draft_kv`].
///
/// - Block dSpark snapshots refuse integer MLA `DRAFT_KV_CACHE` values
///   ([`cuteafd_core::KvFormatError::MismatchedIntDraftKv`]) and return `Ok(DraftKv::Block)` for
///   BF16/FP8.
/// - MLA DFlash2 snapshots validate [`cuteafd_loader_plan::formats::dflash::MlaDflashConfig`] and return
///   `Ok(DraftKv::Mla(mla_draft_kv))`.
/// - Checkpoints that are neither kind fail closed.
pub fn resolve_draft_kv_from_snapshot(
    drafter_snapshot: &std::path::Path,
    mla_draft_kv: MlaKvLayout,
) -> Result<DraftKv> {
    let config_path = drafter_snapshot.join("config.json");
    let raw: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&config_path).with_context(|| format!("reading {}", config_path.display()))?,
    )
    .with_context(|| format!("parsing {}", config_path.display()))?;
    if cuteafd_loader_plan::draft_representation::is_dspark(&raw) {
        cuteafd_core::resolve_active_mla_draft_kv(
            "Kimi",
            mla_draft_kv,
            cuteafd_core::ResolvedMlaDrafter::NonMla {
                kind: "block dSpark",
                supported: "GQA planes (bf16, fp8)",
            },
        )?;
        Ok(DraftKv::Block)
    } else {
        // Refuses a checkpoint that is neither block dSpark nor MLA DFlash2.
        cuteafd_loader_plan::formats::dflash::MlaDflashConfig::from_json(&raw)?;
        let active = cuteafd_core::resolve_active_mla_draft_kv(
            "Kimi",
            mla_draft_kv,
            cuteafd_core::ResolvedMlaDrafter::Mla,
        )?
        .expect("MLA drafter always yields Some");
        Ok(DraftKv::Mla(active))
    }
}

/// Launch geometry checked against the qualified Kimi integer-KV scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerKvSetup {
    /// Whether the checkpoint is Kimi K3.1 sparse DSA (`cfg.dsa.is_some()`).
    pub is_k31: bool,
    /// Whether the checkpoint uses a split/compact core (`core.has_split_core()`).
    /// Inspected only for K3 dense (`!is_k31`); K3.1 `original` BF16 core is qualified.
    pub has_split_core: bool,
    /// Number of physical coordinator RTX GPUs (`1` or `2`).
    pub gpus: usize,
    /// Resolved attention placement (`resolve_attention(requested, gpus)`).
    pub attention: cuteafd_loader_placement::placement::AttentionPlacement,
    /// Resolved decode/verify row budget (`DECODE_ROWS`).
    pub decode_rows: usize,
}

/// What one launch stores. Made once, then planning, packing, module charges and loading all use
/// this value, so they can't pick different programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvFormats {
    target: MlaKvLayout,
    draft: DraftKv,
}

impl KvFormats {
    /// Refuses a drafter record that no MLA DFlash2 ring can store; `i8` is its only integer one.
    pub fn new(target: MlaKvLayout, draft: DraftKv) -> Result<Self> {
        // The CLI already refuses BMS, but typed plan/runtime callers can supply a
        // resolved layout directly. Do not allow these callers to bypass rollout.
        target.kimi("kimi_k3")?;
        if let DraftKv::Mla(record) = draft {
            ensure!(!drafter_programs(record).is_empty(),
                "Kimi MLA drafter rings store bf16, fp8 or i8 records, not {record}");
        }
        Ok(Self { target, draft })
    }

    pub fn target(self) -> MlaKvLayout { self.target }
    pub fn draft(self) -> DraftKv { self.draft }

    /// Whether the target or the MLA drafter stores an integer record.
    pub fn is_integer(self) -> bool {
        self.target.int().is_some() || matches!(self.draft, DraftKv::Mla(record) if record.int().is_some())
    }

    /// Names the selected integer KV format(s), e.g. `"MLA_KV_CACHE=i8"`, `"DRAFT_KV_CACHE=i8"`,
    /// or `"MLA_KV_CACHE=i4, DRAFT_KV_CACHE=i8"`. Returns `None` for BF16/FP8-only launches.
    pub fn integer_kv_label(self) -> Option<String> {
        let mut parts = Vec::new();
        if self.target.int().is_some() {
            parts.push(format!("MLA_KV_CACHE={}", self.target));
        }
        if let DraftKv::Mla(record) = self.draft {
            if record.int().is_some() {
                parts.push(format!("DRAFT_KV_CACHE={record}"));
            }
        }
        (!parts.is_empty()).then(|| parts.join(", "))
    }

    /// Shared `DECODE_ROWS <= 64` cap check for Kimi integer KV (48 untested `_m128` programs).
    /// Exposed separately so `serve-kimi` can surface the named integer-KV cap before generic
    /// concurrency-demand errors, while keeping all refusal wording in one place.
    pub fn require_qualified_decode_rows(self, decode_rows: usize) -> Result<()> {
        let Some(kv) = self.integer_kv_label() else { return Ok(()); };
        ensure!(
            decode_rows <= 64,
            "Kimi integer KV ({kv}) has not been tested with DECODE_ROWS={decode_rows} (max 64); \
             use DECODE_ROWS=64 or fp8/bf16 KV"
        );
        Ok(())
    }

    /// Shared refusal contract for untested Kimi integer-KV setups.
    ///
    /// BF16 and FP8 launches are unaffected and return `Ok(())` immediately.
    /// Called by launcher (`--resolve-settings-only`), `cuteafd plan`, `serve-kimi`, and `golden`
    /// so every path enforces the exact same qualified scope and names both the refused setting
    /// and the integer format.
    pub fn require_qualified_setup(self, setup: IntegerKvSetup) -> Result<()> {
        let Some(kv) = self.integer_kv_label() else { return Ok(()); };
        // 1. DECODE_ROWS > 64 (48 untested _m128 integer-KV programs).
        self.require_qualified_decode_rows(setup.decode_rows)?;
        // 2. 2-RTX ATTENTION_PLACEMENT=heads or layers (24 untested m64/m4096 integer-KV programs).
        if setup.gpus == 2 {
            ensure!(
                setup.attention == cuteafd_loader_placement::placement::AttentionPlacement::Context,
                "Kimi integer KV ({kv}) has not been tested on 2 RTX GPUs with ATTENTION_PLACEMENT={}; \
                 use ATTENTION_PLACEMENT=auto or context, or fp8/bf16 KV",
                setup.attention
            );
        }
        // 3. K3 dense (non-K3.1) on 1 RTX (retired kimi-k3-min; 1-RTX integer KV is tested on K3.1 only).
        if !setup.is_k31 && setup.gpus == 1 {
            anyhow::bail!(
                "Kimi integer KV ({kv}) has not been tested on 1 RTX GPU with Kimi K3 dense (RTX_GPUS=1); \
                 use 2 RTX GPUs, Kimi K3.1, or fp8/bf16 KV"
            );
        }
        // 4. K3 original BF16 core (has_split_core == false, e.g. Kimi-K3-EXL3-K2;
        //    4 untested kimik3_mla_packed_rank_norm integer-KV programs).
        if !setup.is_k31 && !setup.has_split_core {
            anyhow::bail!(
                "Kimi integer KV ({kv}) has not been tested with Kimi K3 original BF16 core \
                 (has_split_core=false); use a Kimi K3 compact-core checkpoint (e.g. Core-K6), \
                 Kimi K3.1, or fp8/bf16 KV"
            );
        }
        Ok(())
    }

    /// This launch's own KV programs and their records: each kind's complete set, whatever the
    /// layout, because they're published together. Without an MLA drafter it needs none of its.
    pub fn programs(self) -> BTreeMap<String, MlaKvLayout> {
        let mut programs = target_programs(self.target).into_iter().map(|name| (name, self.target)).collect::<BTreeMap<_, _>>();
        if let DraftKv::Mla(record) = self.draft {
            programs.extend(drafter_programs(record).into_iter().map(|name| (name, record)));
        }
        programs
    }

    /// The KV programs this launch leaves out. With BF16 and FP8 only, that's the integer
    /// records', as before; with an integer record, every one that isn't its own.
    pub fn excluded_programs(self) -> BTreeSet<String> {
        let mut excluded = excluded_bms_candidates();
        if !self.is_integer() {
            excluded.extend(integer_record_programs());
        } else {
            let own = self.programs();
            excluded.extend(MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record))
                .filter(|name| !own.contains_key(name)));
        }
        excluded
    }

    /// `set` without the [`Self::excluded_programs`] (or their `*_live` decode twins).
    pub fn launch_programs(self, mut set: ProgramSet) -> ProgramSet {
        let excluded = self.excluded_programs();
        let is_excluded = |name: &str| {
            excluded.contains(name)
                || name.strip_suffix("_live").is_some_and(|base| excluded.contains(base))
        };
        set.names.retain(|name| !is_excluded(name));
        set.scratch.retain(|(name, _)| !is_excluded(name));
        set
    }

    /// Exact unprefixed `kimi_split` program names loaded on each coordinator GPU for `scope`.
    ///
    /// Matches the live loader calls in `KimiKda`, `KimiKdaCommit`, `KimiKdaCore`, and
    /// `KimiMlaSplit`:
    /// - 1 RTX (`gpus == 1`, 96 heads): `kda_fused_h96_m{decode_cap}`, `kda_fused_h96_m4096`,
    ///   `kda_output_h96`, `kda_commit_h96[_m128]` (4 names, K3 and K3.1, original or split).
    /// - `has_split_core`: `kda_core_h{96 / gpus}_m{decode_cap}` and `_m4096` (2 names, K3 and K3.1).
    /// - `has_split_core && !is_k31`: the two target-format `mla_rank_norm_kv{576,640}{tag}_m4096`
    ///   writers plus the eight `mla_{query,gate_output}_h{48,96}_m{decode_cap,4096}` exports
    ///   (10 names). K3.1 loads its `kimik31_`-prefixed equivalents, already selected by
    ///   [`program_families`].
    ///
    /// Never adds drafter programs (neither target nor drafter introduces unprefixed draft exports).
    pub fn split_programs(self, scope: ProgramChargeScope) -> Result<Vec<String>> {
        use cuteafd_ffi::{KimiKda, KimiKdaCommit, KimiKdaCore, KimiMlaSplit};
        ensure!(matches!(scope.gpus, 1 | 2),
            "Kimi program charge requires 1 or 2 coordinator GPUs, got {}", scope.gpus);
        ensure!((1..=128).contains(&scope.decode_rows),
            "Kimi program charge decode_rows outside 1..=128: {}", scope.decode_rows);
        let decode_cap = super::decode_capacity(scope.decode_rows);
        let mut names = Vec::with_capacity(16);
        if scope.gpus == 1 {
            let heads = 96;
            names.push(KimiKda::program_name(heads, decode_cap, scope.is_k31));
            names.push(KimiKda::program_name(heads, 4096, scope.is_k31));
            names.push(KimiKda::output_program_name(heads).to_string());
            names.push(KimiKdaCommit::program_name(heads, scope.is_k31, decode_cap));
        }
        if scope.has_split_core {
            let kda_heads = 96 / scope.gpus;
            names.push(KimiKdaCore::program_name(kda_heads, decode_cap));
            names.push(KimiKdaCore::program_name(kda_heads, 4096));
            if !scope.is_k31 {
                for stride in [576, 640] {
                    names.push(KimiMlaSplit::rank_program_name(false, stride, self.target));
                }
                for heads in [48, 96] {
                    for capacity in [decode_cap, 4096] {
                        names.push(KimiMlaSplit::query_program_name(false, heads, capacity));
                        names.push(KimiMlaSplit::gate_output_program_name(false, heads, capacity));
                    }
                }
            }
        }
        Ok(names)
    }

    fn ensure_split_programs_present(split: &[String], available: &BTreeSet<&str>, source: &str) -> Result<()> {
        let missing: Vec<&str> = split.iter().map(String::as_str)
            .filter(|name| !available.contains(name))
            .collect();
        ensure!(missing.is_empty(),
            "Kimi {source} is missing required split program(s): {}",
            missing.join(", "));
        Ok(())
    }

    /// Optional exported/loaded `*_live` decode twins of `split` and `native` present in
    /// `available`, sorted and deduplicated. Kept separate from [`Self::split_programs`] so the
    /// non-live split set stays exact.
    pub fn split_and_native_live_twins<'a>(
        split: &[String],
        native: &[String],
        available: &BTreeSet<&'a str>,
    ) -> Vec<String> {
        let mut live: Vec<String> = split.iter().chain(native.iter())
            .map(|name| format!("{name}_live"))
            .filter(|live| available.contains(live.as_str()))
            .collect();
        live.sort();
        live.dedup();
        live
    }

    /// The base module charge for an already-filtered [`ProgramSet`]: [`Self::launch_programs`],
    /// unioned once with [`Self::split_programs`] for `scope` and any resolved `native` attention
    /// program names, sorted and deduplicated.
    ///
    /// Planner and startup entry points ([`Self::charged_programs_from_manifest`] and
    /// [`Self::charged_programs_from_names`]) additionally union any exported/loaded `*_live`
    /// decode twins of `split` and `native` separately from [`Self::split_programs`], so
    /// `charged \ launch == split ∪ native ∪ split_and_native_live_twins(split, native, available)`.
    pub fn charged_programs(self, set: ProgramSet, scope: ProgramChargeScope, native: &[String])
        -> Result<ProgramSet> {
        let split = self.split_programs(scope)?;
        self.charged_programs_with_extras(set, scope, &split, native, &[])
    }

    fn charged_programs_with_extras(
        self,
        set: ProgramSet,
        scope: ProgramChargeScope,
        split: &[String],
        native: &[String],
        live_twins: &[String],
    ) -> Result<ProgramSet> {
        ensure!(set.families.iter().any(|family| family == "kimik31") == scope.is_k31,
            "Kimi program set families {:?} do not match is_k31={}", set.families, scope.is_k31);
        let mut set = self.launch_programs(set);
        set.names.extend(split.iter().cloned());
        set.names.extend(native.iter().cloned());
        set.names.extend(live_twins.iter().cloned());
        set.names.sort();
        set.names.dedup();
        Ok(set)
    }

    /// Offline planner entry point: selects [`program_families`] from `manifest`, validates that
    /// every required [`Self::split_programs`] entry is exported by `manifest`, and unions once
    /// with `split`, `native`, and any exported `*_live` decode twins of `split`/`native`.
    pub fn charged_programs_from_manifest(self, manifest: &serde_json::Value,
        scope: ProgramChargeScope, native: &[String]) -> Result<ProgramSet> {
        let split = self.split_programs(scope)?;
        let entries = manifest["programs"].as_array()
            .context("Kimi program manifest has no programs")?;
        let available: BTreeSet<&str> = entries
            .iter()
            .filter_map(|entry| entry["name"].as_str())
            .collect();
        Self::ensure_split_programs_present(&split, &available, "program manifest")?;
        let live_twins = Self::split_and_native_live_twins(&split, native, &available);
        let mut set = self.charged_programs_with_extras(
            ProgramSet::from_manifest(manifest, program_families(scope.is_k31)),
            scope,
            &split,
            native,
            &live_twins,
        )?;
        // Collect manifest scratch metadata for explicitly selected out-of-family programs
        // (split, native, and their `*_live` twins) not already captured by `ProgramSet::from_manifest`.
        let selected: BTreeSet<&str> = set.names.iter().map(String::as_str).collect();
        let mut seen_scratch: BTreeSet<String> = set.scratch.iter().map(|(name, _)| name.clone()).collect();
        for entry in entries {
            let Some(name) = entry["name"].as_str().filter(|name| selected.contains(name)) else { continue };
            if seen_scratch.contains(name) { continue; }
            let bytes = entry["scratch_bytes_at_capacity"].as_object().into_iter().flatten()
                .filter_map(|(_, value)| value.as_u64()).max().unwrap_or(0);
            if bytes > 0 {
                seen_scratch.insert(name.to_string());
                set.scratch.push((name.to_string(), bytes));
            }
        }
        Ok(set)
    }

    /// Runtime startup entry point: selects [`program_families`] from loaded program names,
    /// validates that every required [`Self::split_programs`] entry is present in `names`, and
    /// unions once with `split`, `native`, and any loaded `*_live` decode twins of `split`/`native`.
    pub fn charged_programs_from_names<'a>(self, names: impl IntoIterator<Item = &'a str>,
        scope: ProgramChargeScope, native: &[String]) -> Result<ProgramSet> {
        let split = self.split_programs(scope)?;
        let names: Vec<&'a str> = names.into_iter().collect();
        let available: BTreeSet<&str> = names.iter().copied().collect();
        Self::ensure_split_programs_present(&split, &available, "program table")?;
        let live_twins = Self::split_and_native_live_twins(&split, native, &available);
        self.charged_programs_with_extras(
            ProgramSet::from_names(program_families(scope.is_k31), names),
            scope,
            &split,
            native,
            &live_twins,
        )
    }

    /// Checks `manifest`'s entries for an integer launch's own KV programs, before a program table
    /// can merge repeated names. It needs its complete sets, by the shared rule: each program
    /// once, compiled for its record on either card ([`check_installed_programs`]). No other
    /// program may be repeated either, so planning and a start refuse the same manifests. A launch
    /// without an integer record refuses nothing here: its programs are in every build, and the
    /// ones it uses are checked as they load, as before.
    pub fn require_installed(self, manifest: &serde_json::Value) -> Result<()> {
        if !self.is_integer() { return Ok(()); }
        let mut names = BTreeSet::new();
        for entry in manifest["programs"].as_array().context("manifest has no programs")? {
            let name = entry["name"].as_str().context("program without a name")?;
            ensure!(names.insert(name), "program {name} is listed more than once");
        }
        let InstalledProgramErrors { missing, wrong } = check_installed_programs(manifest, &self.programs());
        ensure!(wrong.is_empty(), "Kimi KV records: {}", wrong.join("; "));
        ensure!(missing.is_empty(), "this build doesn't have the complete set of Kimi KV programs for target {} and drafter {:?} \
            (every layout's are published together, and no other record's can replace them): {} missing ({})",
            self.target, self.draft, missing.len(), missing.join(", "));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolved_bms_layout_does_not_bypass_kimi_rollout() {
        for target in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            for draft in [DraftKv::Absent, DraftKv::Block, DraftKv::Mla(MlaKvLayout::Fp8)] {
                let err = KvFormats::new(target, draft).unwrap_err();
                assert!(matches!(err.downcast_ref::<cuteafd_core::KvFormatError>(),
                    Some(cuteafd_core::KvFormatError::NeedsBmsRollout { .. })));
            }
            assert!(KvFormats::new(MlaKvLayout::Fp8, DraftKv::Mla(target)).is_err());
        }
    }

    /// The published all-family manifest of the placement inputs (`cpu-gate`'s).
    fn installed_manifest() -> Result<serde_json::Value> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        Ok(serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?)
    }

    /// Every launch without an integer record.
    fn float_formats() -> impl Iterator<Item = KvFormats> {
        use MlaKvLayout::{Bf16, Fp8};
        [Bf16, Fp8].into_iter().flat_map(|target| [DraftKv::Absent, DraftKv::Block, DraftKv::Mla(Bf16), DraftKv::Mla(Fp8)]
            .map(|draft| KvFormats::new(target, draft).unwrap()))
    }

    /// Every launch with one.
    fn integer_formats() -> Vec<KvFormats> {
        let drafts = [DraftKv::Absent, DraftKv::Block, DraftKv::Mla(MlaKvLayout::Bf16), DraftKv::Mla(MlaKvLayout::Fp8),
            DraftKv::Mla(MlaKvLayout::I8)];
        MlaKvLayout::ALL.iter().flat_map(|&target| drafts.map(|draft| KvFormats::new(target, draft).unwrap()))
            .filter(|formats| formats.is_integer()).collect()
    }

    /// `formats`' own programs, as their exporter records them.
    fn exported(formats: KvFormats) -> Vec<serde_json::Value> {
        formats.programs().into_iter().map(|(name, record)| {
            let geometry = if name.contains("_gather") {
                serde_json::json!({"row_bytes": record.record_bytes(), "page_bytes": 64 * record.record_bytes()})
            } else { serde_json::json!({"kv_cache": record.kernel_kv_cache(true)}) };
            serde_json::json!({"name": name, "geometry": geometry})
        }).collect()
    }

    #[test]
    #[ignore = "requires freshly exported private Kimi BMS PROGRAMS.json"]
    fn pinned_kimi_bms_candidate_role_preflight() -> Result<()> {
        let source = std::env::var("CUTEAFD_KIMI_BMS_CANDIDATE_MANIFEST")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(source)?)?;
        let revision = std::env::var("CUTEAFD_KIMI_BMS_NATIVE_REVISION")?;
        let digest = std::env::var("CUTEAFD_KIMI_BMS_SOURCE_HASH")?;
        let role = KimiBmsCandidateRole::check(&manifest, &revision, &digest)?;
        assert_eq!(role.names().collect::<BTreeSet<_>>(),
            excluded_bms_candidates().iter().map(String::as_str).collect());
        let mut wrong = manifest.clone();
        wrong["diagnostic_only"] = false.into();
        assert!(KimiBmsCandidateRole::check(&wrong, &revision, &digest).is_err());
        let mut wrong = manifest.clone();
        wrong["programs"].as_array_mut().unwrap().pop();
        assert!(KimiBmsCandidateRole::check(&wrong, &revision, &digest).is_err());
        let mut wrong = manifest.clone();
        let entries = wrong["programs"].as_array_mut().unwrap();
        entries[1] = entries[0].clone();
        assert!(KimiBmsCandidateRole::check(&wrong, &revision, &digest).is_err());
        let mut wrong = manifest.clone();
        wrong["programs"][0]["scalars"].as_array_mut().unwrap().pop();
        assert!(KimiBmsCandidateRole::check(&wrong, &revision, &digest).is_err());
        assert!(KimiBmsCandidateRole::check(&manifest, "wrong", &digest).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires actual canonical Kimi BMS exporter manifest"]
    fn pinned_kimi_bms_canonical_role_preflight() -> Result<()> {
        let source = std::env::var("CUTEAFD_KIMI_BMS_CANONICAL_MANIFEST")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(source)?)?;
        let revision = std::env::var("CUTEAFD_KIMI_BMS_NATIVE_REVISION")?;
        let digest = std::env::var("CUTEAFD_KIMI_BMS_SOURCE_HASH")?;
        let checked = KimiBmsCandidateRole::check_canonical(&manifest, &revision, &digest)?;
        assert_eq!(checked.names().count(), 68);
        let mut wrong = manifest.clone();
        wrong["programs"][0]["op"] = "wrong".into();
        assert!(KimiBmsCandidateRole::check_canonical(&wrong, &revision, &digest).is_err());
        let mut wrong = manifest.clone();
        wrong["families"]["kimi_bms_candidate"]["source_tree_sha256"] = "wrong".into();
        assert!(KimiBmsCandidateRole::check_canonical(&wrong, &revision, &digest).is_err());
        let mut wrong = manifest.clone();
        wrong["programs"].as_array_mut().unwrap().pop();
        assert!(KimiBmsCandidateRole::check_canonical(&wrong, &revision, &digest).is_err());
        Ok(())
    }

    #[test]
    fn disabled_bms_candidate_programs_never_join_existing_launches() {
        let candidates = excluded_bms_candidates();
        assert_eq!(candidates.len(), 68);
        let actual: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/kimi_bms_wave_d_sm120.json")).unwrap();
        let exported = actual["programs"].as_array().unwrap().iter()
            .map(|p| p["name"].as_str().unwrap().to_owned()).collect::<BTreeSet<_>>();
        assert_eq!(candidates, exported, "loader inventory differs from actual Wave D AOT exports");
        assert!(candidates.iter().all(|name| !name.contains("draft") && !name.ends_with("_live")));
        for formats in all_formats() {
            let set = ProgramSet::from_names(program_families(true), candidates.iter().map(String::as_str));
            assert!(formats.launch_programs(set).names.is_empty(), "{formats:?}");
        }
    }

    #[test]
    fn a_launch_keeps_its_own_records_and_no_other_integer_record() {
        let all = MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record)).collect::<BTreeSet<_>>();
        for formats in float_formats() {
            assert_eq!(formats.excluded_programs(), integer_record_programs().union(&excluded_bms_candidates()).cloned().collect(), "{formats:?}");
        }
        assert_eq!(integer_formats().len(), 4 * 5 + 2);
        for formats in integer_formats() {
            let own = formats.programs();
            assert!(own.keys().all(|name| all.contains(name)));
            // Every KV program but its own: BF16's and FP8's too, unless the drafter or target stores them.
            assert_eq!(formats.excluded_programs(), all.iter().filter(|name| !own.contains_key(*name)).cloned()
                .chain(excluded_bms_candidates()).collect(), "{formats:?}");
            assert_eq!(own.keys().filter(|name| name.contains("_mla_draft_")).count(),
                if matches!(formats.draft(), DraftKv::Mla(_)) { 9 } else { 0 }, "{formats:?}");
            let set = formats.launch_programs(ProgramSet::from_names(program_families(true),
                all.iter().map(String::as_str).chain(["kimik3_new_projection", "kimik3_router_scores"])));
            assert!(set.names.iter().any(|name| name == "kimik3_new_projection"), "an unknown program must stay visible");
            let kept = set.names.iter().filter(|name| all.contains(*name)).cloned().collect::<BTreeSet<_>>();
            assert!(kept.iter().all(|name| own.contains_key(name)), "{formats:?}");
            // Family-prefix selection alone omits the two unprefixed K3 split writers;
            // `charged_programs` adds the exact per-launch split set (including those writers).
            let uncharged = own.into_keys().filter(|name| !kept.contains(name)).collect::<BTreeSet<_>>();
            let writers = [576, 640].map(|stride| format!("mla_rank_norm_kv{stride}{}_m4096", formats.target().program_suffix()));
            assert_eq!(uncharged, writers.into(), "{formats:?}");
        }
        for record in [MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8] {
            assert!(KvFormats::new(MlaKvLayout::Fp8, DraftKv::Mla(record)).is_err(), "{record:?}");
        }
    }

    fn all_formats() -> Vec<KvFormats> {
        let mut out: Vec<KvFormats> = float_formats().collect();
        out.extend(integer_formats());
        out
    }

    fn all_scopes() -> impl Iterator<Item = ProgramChargeScope> {
        [false, true].into_iter().flat_map(|is_k31|
            [false, true].into_iter().flat_map(move |has_split_core|
                [1usize, 2].into_iter().flat_map(move |gpus|
                    [64usize, 128].into_iter().map(move |decode_rows|
                        ProgramChargeScope { is_k31, has_split_core, gpus, decode_rows }))))
    }

    #[test]
    fn exact_per_launch_split_programs_match_loader_constructors_and_deduplicate() -> Result<()> {
        use cuteafd_ffi::{KimiKda, KimiKdaCommit, KimiKdaCore, KimiMlaSplit};
        let all = MlaKvLayout::ALL.iter().flat_map(|record| record_programs(*record)).collect::<BTreeSet<_>>();
        let expected_loader_split = |formats: KvFormats, scope: ProgramChargeScope| -> BTreeSet<String> {
            let cap = super::super::decode_capacity(scope.decode_rows);
            let mut out = BTreeSet::new();
            if scope.gpus == 1 {
                out.insert(KimiKda::program_name(96, cap, scope.is_k31));
                out.insert(KimiKda::program_name(96, 4096, scope.is_k31));
                out.insert(KimiKda::output_program_name(96).to_string());
                out.insert(KimiKdaCommit::program_name(96, scope.is_k31, cap));
            }
            if scope.has_split_core {
                let heads = 96 / scope.gpus;
                out.insert(KimiKdaCore::program_name(heads, cap));
                out.insert(KimiKdaCore::program_name(heads, 4096));
                if !scope.is_k31 {
                    for stride in [576, 640] {
                        out.insert(KimiMlaSplit::rank_program_name(false, stride, formats.target()));
                    }
                    for heads in [48, 96] {
                        for c in [cap, 4096] {
                            out.insert(KimiMlaSplit::query_program_name(false, heads, c));
                            out.insert(KimiMlaSplit::gate_output_program_name(false, heads, c));
                        }
                    }
                }
            }
            out
        };

        for formats in all_formats() {
            for scope in all_scopes() {
                let split = formats.split_programs(scope)?;
                let split_set: BTreeSet<String> = split.iter().cloned().collect();
                assert_eq!(split.len(), split_set.len(), "{formats:?} {scope:?}: duplicate split names");
                assert_eq!(split_set, expected_loader_split(formats, scope), "{formats:?} {scope:?}");

                // Per-role counts and strict upper bound <= 16 (<= 2 MiB bucket shift).
                let fused = split.iter().filter(|n| n.starts_with("kda_fused_") || n.as_str() == "kda_output_h96" || n.starts_with("kda_commit_")).count();
                let kda_core = split.iter().filter(|n| n.starts_with("kda_core_")).count();
                let writers = split.iter().filter(|n| n.starts_with("mla_rank_norm_")).count();
                let mla_ops = split.iter().filter(|n| n.starts_with("mla_query_") || n.starts_with("mla_gate_output_")).count();
                let draft_split = split.iter().filter(|n| n.contains("_draft_")).count();
                assert_eq!(fused, if scope.gpus == 1 { 4 } else { 0 }, "{formats:?} {scope:?}");
                assert_eq!(kda_core, if scope.has_split_core { 2 } else { 0 }, "{formats:?} {scope:?}");
                assert_eq!(writers, if scope.has_split_core && !scope.is_k31 { 2 } else { 0 }, "{formats:?} {scope:?}");
                assert_eq!(mla_ops, if scope.has_split_core && !scope.is_k31 { 8 } else { 0 }, "{formats:?} {scope:?}");
                assert_eq!(draft_split, 0, "split_programs must never add draft names: {formats:?} {scope:?}");
                assert_eq!(split.len(), fused + kda_core + writers + mla_ops);
                assert!(split.len() <= 16, "{formats:?} {scope:?}: {}", split.len());

                // Exact set difference charged \ launch == split_set, strict disjointness, single-count.
                let families = program_families(scope.is_k31);
                let base = ProgramSet::from_names(families, all.iter().map(String::as_str));
                let launch = formats.launch_programs(base.clone());
                let launch_set: BTreeSet<String> = launch.names.iter().cloned().collect();
                assert!(launch_set.is_disjoint(&split_set), "{formats:?} {scope:?}: overlap");
                let charged = formats.charged_programs(base.clone(), scope, &[])?;
                let charged_set: BTreeSet<String> = charged.names.iter().cloned().collect();
                assert_eq!(charged.names.len(), charged_set.len(), "{formats:?} {scope:?}: duplicate in charged");
                let diff: BTreeSet<String> = charged_set.difference(&launch_set).cloned().collect();
                assert_eq!(diff, split_set, "{formats:?} {scope:?}: charged \\ launch");
                assert!(launch_set.is_subset(&charged_set));

                // K3.1 keeps its kimik31_-prefixed writers from family selection; K3 split keeps unprefixed target writers.
                if scope.is_k31 {
                    for stride in [576, 640] {
                        let name = KimiMlaSplit::rank_program_name(true, stride, formats.target());
                        assert_eq!(charged.names.iter().filter(|n| *n == &name).count(), 1, "{formats:?} {scope:?} {name}");
                    }
                } else if scope.has_split_core {
                    for stride in [576, 640] {
                        let name = KimiMlaSplit::rank_program_name(false, stride, formats.target());
                        assert_eq!(charged.names.iter().filter(|n| *n == &name).count(), 1, "{formats:?} {scope:?} {name}");
                    }
                }

                // Seeding overlapping split/writer names and duplicate native names still counts each once.
                let mut seeded = base;
                seeded.names.extend(split.iter().cloned());
                let native = vec![
                    "native_attention_n128_k128_m4096".to_string(),
                    "native_attention_n128_k128_m4096".to_string(),
                    "native_attention_n256_k128_m64_f32".to_string(),
                ];
                let deduped = formats.charged_programs(seeded, scope, &native)?;
                assert_eq!(deduped.names.len(), charged.names.len() + 2, "{formats:?} {scope:?}: dedup");
                for name in split.iter().chain(["native_attention_n128_k128_m4096".to_string(),
                    "native_attention_n256_k128_m64_f32".to_string()].iter()) {
                    assert_eq!(deduped.names.iter().filter(|n| *n == name).count(), 1, "{formats:?} {scope:?} {name}");
                }
            }
        }

        // Mixed float target + i8 MLA draft on split K3: loads target's float writer pair, zero split draft names.
        for target in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            let mixed = KvFormats::new(target, DraftKv::Mla(MlaKvLayout::I8))?;
            let scope = ProgramChargeScope { is_k31: false, has_split_core: true, gpus: 2, decode_rows: 64 };
            let split = mixed.split_programs(scope)?;
            for stride in [576, 640] {
                assert!(split.contains(&KimiMlaSplit::rank_program_name(false, stride, target)));
                assert!(!split.contains(&KimiMlaSplit::rank_program_name(false, stride, MlaKvLayout::I8)));
            }
            assert!(split.iter().all(|n| !n.contains("_draft_")));
        }

        // Validation: invalid gpus, decode_rows, or mismatched families fail closed.
        let fp8 = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent)?;
        for bad in [
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 0, decode_rows: 64 },
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 3, decode_rows: 64 },
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 1, decode_rows: 0 },
            ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 1, decode_rows: 129 },
        ] {
            assert!(fp8.split_programs(bad).is_err(), "{bad:?}");
        }
        let k3_set = ProgramSet::from_names(program_families(false), std::iter::empty());
        assert!(fp8.charged_programs(k3_set, ProgramChargeScope { is_k31: true, has_split_core: false, gpus: 1, decode_rows: 64 }, &[]).is_err());
        let k31_set = ProgramSet::from_names(program_families(true), std::iter::empty());
        assert!(fp8.charged_programs(k31_set, ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 1, decode_rows: 64 }, &[]).is_err());
        Ok(())
    }

    #[test]
    fn an_integer_launch_needs_each_of_its_programs_once_with_its_record() {
        for formats in integer_formats() {
            let programs = exported(formats);
            let check = |programs: &[serde_json::Value]| formats.require_installed(&serde_json::json!({"programs": programs}));
            check(&programs).unwrap_or_else(|error| panic!("{formats:?}: {error:#}"));
            for index in 0..programs.len() {
                let name = programs[index]["name"].as_str().unwrap();
                let refused = |programs: &[serde_json::Value], message: &str| {
                    let error = format!("{:#}", check(programs).expect_err(message));
                    assert!(error.contains(name) && error.contains(message), "{formats:?}: {error}");
                };
                let mut changed = programs.clone();
                let entry = changed.remove(index);
                refused(&changed, "missing");
                // Identical or not, a repeated entry is ambiguous once a table is keyed by name.
                refused(&[&programs[..], std::slice::from_ref(&entry)].concat(), "is listed more than once");
                changed = programs.clone();
                changed[index]["geometry"] = serde_json::json!({"page_rows": 64});
                refused(&changed, "does not say which KV record");
                changed = programs.clone();
                let field = if name.contains("_gather") { "row_bytes" } else { "kv_cache" };
                let record = formats.programs()[name];
                let other = if record == MlaKvLayout::Fp8 { MlaKvLayout::I8 } else { MlaKvLayout::Fp8 };
                changed[index]["geometry"][field] = if field == "row_bytes" { other.record_bytes().into() }
                    else { other.kernel_kv_cache(true).into() };
                refused(&changed, "was compiled for");
                // Valid plans for both cards are accepted. One that a start refuses, or one for
                // another record on either card, is not.
                let right = programs[index]["geometry"].clone();
                let wrong = serde_json::json!({"record_bytes": other.record_bytes()});
                let plans = |first: &serde_json::Value, second: &serde_json::Value| serde_json::json!([
                    {"sm_count": 170, "scratch_bytes_at_capacity": {}, "geometry": first},
                    {"sm_count": 188, "scratch_bytes_at_capacity": {}, "geometry": second}]);
                changed = programs.clone();
                changed[index]["card_plans"] = plans(&right, &right);
                check(&changed).unwrap_or_else(|error| panic!("{formats:?} {name}: {error:#}"));
                for (first, second) in [(&wrong, &right), (&right, &wrong)] {
                    changed[index]["card_plans"] = plans(first, second);
                    refused(&changed, "was compiled for");
                }
                for (first, second) in [(&serde_json::json!({}), &right), (&right, &serde_json::json!({}))] {
                    changed[index]["card_plans"] = plans(first, second);
                    refused(&changed, "does not say which KV record");
                }
                // Without its scratch, only the 188-SM plan is invalid: its format is right.
                let mut invalid = plans(&right, &right);
                invalid[1].as_object_mut().unwrap().remove("scratch_bytes_at_capacity");
                for plans in [invalid, serde_json::Value::Null, serde_json::json!([])] {
                    changed[index]["card_plans"] = plans;
                    refused(&changed, "invalid 170/188-SM card-plan contract");
                }
            }
        }
    }

    #[test]
    fn a_bf16_or_fp8_launch_is_refused_for_no_program_here() {
        // As before: its own programs are checked as they load, and unused ones never are.
        for formats in float_formats() {
            let wrong = record_programs(MlaKvLayout::I8).into_iter().chain(record_programs(MlaKvLayout::Fp8))
                .flat_map(|name| [serde_json::json!({"name": name, "geometry": {"kv_cache": "other"}}), serde_json::json!({"name": name})])
                .collect::<Vec<_>>();
            for programs in [vec![], wrong] {
                formats.require_installed(&serde_json::json!({"programs": programs})).unwrap();
            }
        }
    }

    #[test]
    fn installed_kimi_record_programs_are_exactly_the_listed_ones() -> Result<()> {
        let manifest = installed_manifest()?;
        let programs = manifest["programs"].as_array().context("installed program inventory")?;
        let published: BTreeSet<&str> = programs.iter().filter_map(|p| p["name"].as_str()).collect();
        let fp8_pages: BTreeSet<&str> = programs.iter().filter(|p| {
            let geometry = &p["geometry"];
            geometry["kv_cache"] == "fp8" || (p["op"] == "paged_staging_gather"
                && geometry["row_bytes"] == MlaKvLayout::Fp8.record_bytes())
        }).filter_map(|p| p["name"].as_str())
            .filter(|name| ["kimik3_", "kimik31_", "mla_"].iter().any(|prefix| name.starts_with(prefix))).collect();
        let listed = record_programs(MlaKvLayout::Fp8);
        assert_eq!(listed.iter().map(String::as_str).collect::<BTreeSet<_>>(), fp8_pages, "listed vs published FP8");
        assert_eq!(listed.len(), fp8_pages.len(), "a name is listed twice");
        for name in record_programs(MlaKvLayout::Bf16) {
            assert!(published.contains(name.as_str()), "{name} is not published");
        }
        // Every integer record is published, each program once. The names are this file's, not the
        // exporter's table, so a name missing or changed on either side fails.
        let integer = integer_record_programs();
        assert_eq!(integer.len(), 161, "unique integer-record programs");
        let exported = programs.iter().filter_map(|p| p["name"].as_str()).filter(|name| integer.contains(*name))
            .collect::<Vec<_>>();
        assert_eq!(exported.len(), integer.len(), "integer-record programs published");
        assert_eq!(exported.into_iter().collect::<BTreeSet<_>>(), integer.iter().map(String::as_str).collect());
        // Nor does the publication have a Kimi integer record this list does not.
        let unlisted = programs.iter().filter(|p| p["geometry"]["kv_cache"].as_str().is_some_and(|kv| kv.starts_with('i')))
            .filter_map(|p| p["name"].as_str()).filter(|name| ["kimik3_", "kimik31_", "mla_"].iter()
                .any(|prefix| name.starts_with(prefix)) && !integer.contains(*name) && !excluded_bms_candidates().contains(*name)).collect::<Vec<_>>();
        assert!(unlisted.is_empty(), "unlisted Kimi integer-record programs: {unlisted:?}");
        Ok(())
    }

    fn assert_installed_charge_invariants(published_manifest: &serde_json::Value, expect_live_split_twins: bool) -> Result<()> {
        let (manifest, mixed) = crate::plan::testing::kimi_record_manifests(published_manifest);
        let mixed_names: Vec<&str> = mixed["programs"].as_array().unwrap().iter()
            .map(|p| p["name"].as_str().unwrap()).collect();
        let mixed_name_set: BTreeSet<&str> = mixed_names.iter().copied().collect();
        for scope in all_scopes() {
            let families = program_families(scope.is_k31);
            for formats in float_formats() {
                let published = ProgramSet::from_manifest(&manifest, families);
                assert_eq!(formats.launch_programs(published.clone()), published, "{scope:?}: today's set changed");
                let launch = formats.launch_programs(ProgramSet::from_manifest(&mixed, families));
                assert_eq!(launch, published, "{scope:?}: an integer record joined launch_programs");
                assert_eq!(launch.module_bytes(), published.module_bytes(), "{scope:?}: launch module charge");

                // Exact per-launch charged set is also invariant to integer-record exports on baseline vs full.
                let baseline_charged = formats.charged_programs_from_manifest(&manifest, scope, &[])?;
                let full_charged = formats.charged_programs_from_manifest(&mixed, scope, &[])?;
                assert_eq!(full_charged, baseline_charged, "{scope:?} {formats:?}: integer record changed charged set");
                assert_eq!(full_charged.module_bytes(), baseline_charged.module_bytes(), "{scope:?} {formats:?}");

                // Exact set difference charged \ launch == split_programs(scope) ∪ exported split *_live twins.
                let launch_set: BTreeSet<String> = launch.names.iter().cloned().collect();
                let charged_set: BTreeSet<String> = full_charged.names.iter().cloned().collect();
                let split_set: BTreeSet<String> = formats.split_programs(scope)?.into_iter().collect();
                assert!(split_set.iter().all(|name| !name.ends_with("_live")), "{scope:?}: split_programs must stay non-live");
                let live_split_set: BTreeSet<String> = split_set.iter()
                    .map(|name| format!("{name}_live"))
                    .filter(|live| mixed_name_set.contains(live.as_str()))
                    .collect();
                if expect_live_split_twins && !split_set.is_empty() {
                    assert!(!live_split_set.is_empty(), "{scope:?} {formats:?}: expected exported split *_live twins");
                }
                assert!(launch_set.is_disjoint(&split_set), "{scope:?} {formats:?}");
                assert!(launch_set.is_disjoint(&live_split_set), "{scope:?} {formats:?}");
                assert!(split_set.is_disjoint(&live_split_set), "{scope:?} {formats:?}");
                let expected_extra: BTreeSet<String> = split_set.union(&live_split_set).cloned().collect();
                assert_eq!(
                    charged_set.difference(&launch_set).cloned().collect::<BTreeSet<_>>(),
                    expected_extra,
                    "{scope:?} {formats:?}: charged \\ launch",
                );

                // Serve builds its set from the program table's names; must match planner exactly.
                let serve = formats.charged_programs_from_names(mixed_names.iter().copied(), scope, &[])?;
                assert_eq!(serve.names, full_charged.names, "{scope:?} {formats:?}: planner and serve differ");
                assert_eq!(serve.module_bytes(), full_charged.module_bytes(), "{scope:?} {formats:?}");
            }
        }
        // Unfiltered, the records do change the charge, so the filter is what keeps it.
        for is_k31 in [false, true] {
            let families = program_families(is_k31);
            assert!(ProgramSet::from_manifest(&mixed, families).module_bytes()
                > ProgramSet::from_manifest(&manifest, families).module_bytes(), "is_k31={is_k31}");
        }
        Ok(())
    }

    #[test]
    fn installed_kimi_launches_are_charged_the_same_with_integer_records_added() -> Result<()> {
        assert_installed_charge_invariants(&installed_manifest()?, false)
    }

    #[test]
    fn installed_kimi_launches_preserve_invariants_with_exported_split_live_twins() -> Result<()> {
        let mut with_live = installed_manifest()?;
        let existing: BTreeSet<String> = with_live["programs"].as_array().unwrap().iter()
            .filter_map(|p| p["name"].as_str().map(str::to_string))
            .collect();
        // Append the complete `kimi_split_live_programs` set from `python/tools/aot/live_programs/kimik3.py`
        // plus representative integer-record `*_live` twins.
        let mut live_entries: Vec<(String, &'static str)> = vec![("kda_output_h96_live".into(), "kimi_split")];
        for rows in [64usize, 128] {
            live_entries.push((format!("kda_fused_h96_m{rows}_live"), "kimi_split"));
            for heads in [48usize, 96] {
                live_entries.push((format!("kda_core_h{heads}_m{rows}_live"), "kimi_split"));
                for prefix in ["", "kimik31_"] {
                    live_entries.push((format!("{prefix}mla_query_h{heads}_m{rows}_live"), "kimi_split"));
                    live_entries.push((format!("{prefix}mla_gate_output_h{heads}_m{rows}_live"), "kimi_split"));
                }
            }
        }
        for prefix in ["", "kimik31_"] {
            for &record in MlaKvLayout::ALL {
                let suffix = record.program_suffix();
                for stride in [576usize, 640] {
                    live_entries.push((format!("{prefix}mla_rank_norm_kv{stride}{suffix}_m4096_live"), "kimi_split"));
                }
            }
        }
        live_entries.extend([
            ("kimik3_dense_mla_decode_i8_m64_live".into(), "kimik3"),
            ("kimik31_sparse_mla_i4_m64_live".into(), "kimik31"),
        ]);
        let programs = with_live["programs"].as_array_mut().unwrap();
        for (name, family) in live_entries {
            if !existing.contains(&name) {
                programs.push(serde_json::json!({
                    "name": name,
                    "family": family,
                    "scratch_bytes_at_capacity": {"scratch": 4096},
                }));
            }
        }
        assert_installed_charge_invariants(&with_live, true)
    }

    #[test]
    fn installed_kimi_split_programs_match_manifest_geometry_and_exact_mib_matrix() -> Result<()> {
        const MIB: u64 = 1 << 20;
        let manifest = installed_manifest()?;
        let entries = manifest["programs"].as_array().context("installed program inventory")?;
        let by_name: BTreeMap<&str, &serde_json::Value> = entries.iter()
            .map(|p| (p["name"].as_str().expect("program name"), p)).collect();
        assert_eq!(by_name.len(), entries.len(), "duplicate names in published PROGRAMS.json");

        for name in by_name.keys() {
            assert!(!name.starts_with("kimi_"), "unexpected Kimi program name {name}");
        }

        let kimi_split: Vec<&str> = entries.iter()
            .filter(|p| p["family"].as_str() == Some("kimi_split"))
            .map(|p| p["name"].as_str().unwrap())
            .collect();
        let bms_candidates = excluded_bms_candidates();
        assert_eq!(kimi_split.len(), 64, "published kimi_split count (60 float/int + 4 BMS rank_norm)");
        let k31_prefixed: BTreeSet<&str> = kimi_split.iter().copied()
            .filter(|n| n.starts_with("kimik31_")).collect();
        let bms_unprefixed: BTreeSet<String> = kimi_split.iter().copied()
            .filter(|n| bms_candidates.contains(*n))
            .map(str::to_string).collect();
        let unprefixed: BTreeSet<String> = kimi_split.iter().copied()
            .filter(|n| !n.starts_with("kimik3_") && !n.starts_with("kimik31_") && !bms_candidates.contains(*n))
            .map(str::to_string).collect();
        assert_eq!(k31_prefixed.len(), 24);
        assert_eq!(bms_unprefixed.len(), 4);
        assert_eq!(unprefixed.len(), 36);

        // Independently classify all 36 unprefixed kimi_split programs from manifest ABI/geometry
        // (not a second name generator) and verify exact equality across all 96 scope/target pairs.
        let mut all_union = BTreeSet::new();
        let mut qualified_union = BTreeSet::new();
        for scope in all_scopes() {
            let cap = super::super::decode_capacity(scope.decode_rows) as u64;
            for &target in MlaKvLayout::ALL {
                let formats = KvFormats::new(target, DraftKv::Absent)?;
                let selected: BTreeSet<String> = formats.split_programs(scope)?.into_iter().collect();
                let mut by_geometry = BTreeSet::new();
                for name in &unprefixed {
                    let p = by_name[name.as_str()];
                    let geo = &p["geometry"];
                    let c = p["capacity_rows"].as_u64().unwrap();
                    let first = p["pointers"].as_array().unwrap()[0]["name"].as_str().unwrap();
                    let keep = if geo.get("kv_stride").is_some() {
                        scope.has_split_core && !scope.is_k31 && c == 4096
                            && matches!(geo["kv_stride"].as_u64(), Some(576 | 640))
                            && geo["kv_cache"].as_str() == Some(target.kernel_kv_cache(true))
                    } else if geo.get("kda_heads").is_some() {
                        scope.has_split_core
                            && geo["kda_heads"].as_u64() == Some((96 / scope.gpus) as u64)
                            && (c == cap || c == 4096)
                    } else if geo.get("in_width").is_some() {
                        scope.gpus == 1 && geo["heads"].as_u64() == Some(96) && (c == cap || c == 4096)
                    } else if first == "state" && geo.get("replay_rows").is_some() {
                        scope.gpus == 1 && geo["heads"].as_u64() == Some(96) && geo["replay_rows"].as_u64() == Some(cap)
                    } else if geo.get("width").is_some() && geo["outputs"].as_u64() == Some(7168) {
                        scope.gpus == 1 && geo["width"].as_u64() == Some(12288) && c == 4096
                    } else {
                        assert!(matches!(first, "q" | "attn") && geo["norm_eps"].as_f64() == Some(1e-6)
                            && matches!(geo["heads"].as_u64(), Some(48 | 96)), "unexpected entry {name}: {p}");
                        scope.has_split_core && !scope.is_k31 && (c == cap || c == 4096)
                    };
                    if keep { by_geometry.insert(name.clone()); }
                }
                assert_eq!(selected, by_geometry, "{scope:?} {target:?}");
                all_union.extend(selected.iter().cloned());
                let passes_int_scope = target.int().is_none()
                    || (scope.decode_rows <= 64 && (scope.is_k31 || (scope.has_split_core && scope.gpus == 2)));
                if passes_int_scope {
                    qualified_union.extend(selected);
                }
            }
        }
        assert_eq!(all_union, unprefixed, "96-case union must equal all 36 unprefixed kimi_split programs");
        assert_eq!(qualified_union, unprefixed, "integer-qualified union must still cover all 36");

        // Exact per-launch counts and MiB estimates across the full float matrix from the pre-coding audit:
        //   (label, is_k31, has_split_core, gpus, native_count, expected_names, expected_mib)
        let native_tp1: Vec<String> = (0..10).map(|i| format!("native_attention_tp1_{i}")).collect();
        let native_tp2: Vec<String> = (0..13).map(|i| format!("native_attention_tp2_{i}")).collect();
        let float_matrix: [(&str, bool, bool, usize, &[String], usize, u64); 10] = [
            ("K3 plain original, 1x", false, false, 1, &[], 142, 50),
            ("K3 plain original, 2x", false, false, 2, &[], 138, 50),
            ("K3 Core-K6 split, 1x", false, true, 1, &[], 154, 52),
            ("K3 Core-K6 split, 2x", false, true, 2, &[], 150, 52),
            ("K3.1 MC original, 1x", true, false, 1, &[], 216, 60),
            ("K3.1 MC original, 2x", true, false, 2, &[], 212, 60),
            ("K3.1 MC K6/K8, 1x", true, true, 1, &[], 218, 60),
            ("K3.1 MC K6/K8, 2x", true, true, 2, &[], 214, 60),
            ("K3.1 MC FP8-compact, 1x", true, true, 1, &native_tp1, 228, 62),
            ("K3.1 MC FP8-compact, 2x", true, true, 2, &native_tp2, 227, 62),
        ];
        for (label, is_k31, has_split_core, gpus, native, expected_count, expected_mib) in float_matrix {
            for decode_rows in [64usize, 128] {
                let scope = ProgramChargeScope { is_k31, has_split_core, gpus, decode_rows };
                for formats in float_formats() {
                    let charged = formats.charged_programs_from_manifest(&manifest, scope, native)?;
                    assert_eq!(charged.names.len(), expected_count, "{label} {decode_rows} {formats:?}");
                    assert_eq!(charged.module_bytes(), expected_mib * MIB, "{label} {decode_rows} {formats:?}");
                }
            }
        }

        // Mixed float target + i8 MLA draft and integer target cases at 64 rows:
        let k3_split_tp2 = ProgramChargeScope { is_k31: false, has_split_core: true, gpus: 2, decode_rows: 64 };
        for target in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            let mixed = KvFormats::new(target, DraftKv::Mla(MlaKvLayout::I8))?;
            let charged = mixed.charged_programs_from_manifest(&manifest, k3_split_tp2, &[])?;
            assert_eq!(charged.names.len(), 124, "K3 Core-K6 TP2 {target} + MLA i8");
            assert_eq!(charged.module_bytes(), 48 * MIB);
            // Still loads the target's float writer pair even though i8 draft activates integer filtering.
            for stride in [576, 640] {
                assert!(charged.names.contains(&cuteafd_ffi::KimiMlaSplit::rank_program_name(false, stride, target)));
            }
        }
        for target in [MlaKvLayout::I8, MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8] {
            for draft in [DraftKv::Absent, DraftKv::Block] {
                let formats = KvFormats::new(target, draft)?;
                let charged = formats.charged_programs_from_manifest(&manifest, k3_split_tp2, &[])?;
                assert_eq!(charged.names.len(), 118, "K3 Core-K6 TP2 {target} + {draft:?}");
                assert_eq!(charged.module_bytes(), 48 * MIB);

                let k31_tp1 = ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 1, decode_rows: 64 };
                let k31_tp2 = ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 2, decode_rows: 64 };
                let c1 = formats.charged_programs_from_manifest(&manifest, k31_tp1, &[])?;
                let c2 = formats.charged_programs_from_manifest(&manifest, k31_tp2, &[])?;
                assert_eq!((c1.names.len(), c1.module_bytes()), (164, 54 * MIB), "K3.1 K6/K8 TP1 {target} + {draft:?}");
                assert_eq!((c2.names.len(), c2.module_bytes()), (160, 52 * MIB), "K3.1 K6/K8 TP2 {target} + {draft:?}");
            }
            for draft_kv in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
                let formats = KvFormats::new(target, DraftKv::Mla(draft_kv))?;
                let charged = formats.charged_programs_from_manifest(&manifest, k3_split_tp2, &[])?;
                assert_eq!(charged.names.len(), 124, "K3 Core-K6 TP2 {target} + MLA {draft_kv}");
                assert_eq!(charged.module_bytes(), 48 * MIB);
            }
        }
        // Verify fail-closed validation when a required split program is absent from the manifest or name table.
        let remove_program = |base: &serde_json::Value, removed: &str| -> serde_json::Value {
            let mut copy = base.clone();
            copy["programs"].as_array_mut().unwrap()
                .retain(|entry| entry["name"].as_str() != Some(removed));
            copy
        };
        for (removed, req_scope, unaffected_scope, target) in [
            (
                "kda_output_h96",
                ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 1, decode_rows: 64 },
                ProgramChargeScope { is_k31: false, has_split_core: false, gpus: 2, decode_rows: 64 },
                MlaKvLayout::Bf16,
            ),
            (
                "kda_commit_h96_m128",
                ProgramChargeScope { is_k31: true, has_split_core: false, gpus: 1, decode_rows: 128 },
                ProgramChargeScope { is_k31: true, has_split_core: false, gpus: 1, decode_rows: 64 },
                MlaKvLayout::Fp8,
            ),
            (
                "mla_rank_norm_kv576_fp8_m4096",
                ProgramChargeScope { is_k31: false, has_split_core: true, gpus: 2, decode_rows: 64 },
                ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 2, decode_rows: 64 },
                MlaKvLayout::Fp8,
            ),
            (
                "kda_core_h48_m64",
                ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 2, decode_rows: 64 },
                ProgramChargeScope { is_k31: true, has_split_core: false, gpus: 2, decode_rows: 64 },
                MlaKvLayout::Fp8,
            ),
        ] {
            let trimmed = remove_program(&manifest, removed);
            let trimmed_names: Vec<&str> = trimmed["programs"].as_array().unwrap().iter()
                .map(|p| p["name"].as_str().unwrap()).collect();
            let formats = KvFormats::new(target, DraftKv::Absent)?;
            let err_manifest = format!("{:#}", formats.charged_programs_from_manifest(&trimmed, req_scope, &[])
                .expect_err(&format!("manifest missing {removed} must fail closed")));
            assert!(err_manifest.contains("missing required split program") && err_manifest.contains(removed),
                "{removed}: {err_manifest}");
            let err_names = format!("{:#}", formats.charged_programs_from_names(trimmed_names.iter().copied(), req_scope, &[])
                .expect_err(&format!("name table missing {removed} must fail closed")));
            assert!(err_names.contains("missing required split program") && err_names.contains(removed),
                "{removed}: {err_names}");
            // Unaffected scope that does not load `removed` still succeeds cleanly.
            formats.charged_programs_from_manifest(&trimmed, unaffected_scope, &[])?;
            formats.charged_programs_from_names(trimmed_names, unaffected_scope, &[])?;
        }
        Ok(())
    }

    #[test]
    fn require_qualified_setup_enforces_all_four_refusals_and_preserves_float_kv() {
        use cuteafd_loader_placement::{placement::AttentionPlacement::Context, placement::AttentionPlacement::Heads, placement::AttentionPlacement::Layers};
        let k31_min = IntegerKvSetup { is_k31: true, has_split_core: true, gpus: 1, attention: Heads, decode_rows: 64 };
        let k31_max = IntegerKvSetup { is_k31: true, has_split_core: false, gpus: 2, attention: Context, decode_rows: 64 };
        let k3_max = IntegerKvSetup { is_k31: false, has_split_core: true, gpus: 2, attention: Context, decode_rows: 64 };
        let refused_cases: [(&str, IntegerKvSetup, &str); 5] = [
            ("decode_rows=128", IntegerKvSetup { decode_rows: 128, ..k31_max }, "DECODE_ROWS=128"),
            ("2-rtx heads", IntegerKvSetup { attention: Heads, ..k31_max }, "ATTENTION_PLACEMENT=heads"),
            ("2-rtx layers", IntegerKvSetup { attention: Layers, ..k3_max }, "ATTENTION_PLACEMENT=layers"),
            ("1-rtx k3 dense", IntegerKvSetup { is_k31: false, has_split_core: true, gpus: 1, attention: Heads, decode_rows: 64 }, "RTX_GPUS=1"),
            ("k3 original bf16 core", IntegerKvSetup { has_split_core: false, ..k3_max }, "original BF16 core"),
        ];
        // Every BF16/FP8-only launch passes all qualified and refused setups unchanged.
        for formats in float_formats() {
            assert!(formats.integer_kv_label().is_none(), "{formats:?}");
            for setup in [k31_min, k31_max, k3_max] {
                formats.require_qualified_setup(setup).unwrap();
            }
            for (name, setup, _) in &refused_cases {
                formats.require_qualified_setup(*setup)
                    .unwrap_or_else(|e| panic!("float {formats:?} should allow {name}: {e:#}"));
            }
        }
        // Every integer launch (target i8/i8:i8/i4/i4:i8 and/or draft i8) allows the 3 qualified
        // setups and refuses all 4 untested setups, naming both the setting and the integer format
        // without claiming programs or formats are missing.
        for formats in integer_formats() {
            let label = formats.integer_kv_label().expect("integer kv label");
            for (card, setup) in [("k31-mc-min", k31_min), ("k31-mc-max", k31_max), ("k3-max", k3_max)] {
                formats.require_qualified_setup(setup)
                    .unwrap_or_else(|e| panic!("{formats:?} should allow {card}: {e:#}"));
            }
            for (name, setup, setting_marker) in &refused_cases {
                let err = format!("{:#}", formats.require_qualified_setup(*setup)
                    .expect_err(&format!("{formats:?} must refuse {name}")));
                assert!(err.contains("has not been tested"), "{formats:?} {name}: {err}");
                assert!(err.contains(setting_marker), "{formats:?} {name}: missing {setting_marker} in {err}");
                assert!(err.contains(&label), "{formats:?} {name}: missing {label} in {err}");
                assert!(!err.contains("missing"), "{formats:?} {name}: must not say missing: {err}");
            }
        }
    }

    #[test]
    fn resolve_draft_kv_from_snapshot_distinguishes_dspark_dflash2_and_unknown() {
        let dspark = tempfile::tempdir().unwrap();
        std::fs::write(dspark.path().join("config.json"), serde_json::json!({
            "speculators_model_type": "dspark"
        }).to_string()).unwrap();
        assert_eq!(resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::Fp8).unwrap(), DraftKv::Block);
        assert_eq!(resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::Bf16).unwrap(), DraftKv::Block);
        let err = format!("{:#}", resolve_draft_kv_from_snapshot(dspark.path(), MlaKvLayout::I8).unwrap_err());
        assert!(err.contains("block dSpark") && err.contains("DRAFT_KV_CACHE=i8"), "{err}");

        let dflash = tempfile::tempdir().unwrap();
        std::fs::write(dflash.path().join("config.json"), serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 7168, "intermediate_size": 14336,
            "num_hidden_layers": 5, "num_attention_heads": 64, "num_key_value_heads": 64,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64, "v_head_dim": 128, "rms_norm_eps": 1e-5,
            "vocab_size": 163840, "draft_vocab_size": 163840, "max_position_embeddings": 1048576,
            "num_target_layers": 93,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "sliding_window": 4096, "use_sliding_window": true, "is_causal": false,
            "mla_use_output_gate": false, "attention_bias": false, "hidden_act": "silu", "fc_norm": false,
            "rope_parameters": {
                "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
                "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
                "mscale": 1.0, "mscale_all_dim": 1.0
            },
            "dflash_config": {
                "attention_mode": "mla", "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [0, 1], "mask_token_id": 163592
            }
        }).to_string()).unwrap();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
            assert_eq!(resolve_draft_kv_from_snapshot(dflash.path(), layout).unwrap(), DraftKv::Mla(layout));
        }

        let unknown = tempfile::tempdir().unwrap();
        std::fs::write(unknown.path().join("config.json"), "{}").unwrap();
        assert!(resolve_draft_kv_from_snapshot(unknown.path(), MlaKvLayout::Fp8).is_err());
    }

    #[test]
    fn launch_programs_excludes_live_twins_of_excluded_kv_records() {
        let fp8 = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent).unwrap();
        let kept_live = "kimik3_dense_mla_decode_fp8_m64_live";
        let excluded_live = "kimik3_dense_mla_decode_i8_m64_live";
        let generic_live = "kimik3_attn_res_c2_add_live";
        let set = fp8.launch_programs(ProgramSet::from_names(
            program_families(true),
            [kept_live, excluded_live, generic_live, "kimik31_sparse_mla_i4_m64_live"],
        ));
        assert!(set.names.iter().any(|n| n == kept_live));
        assert!(set.names.iter().any(|n| n == generic_live));
        assert!(!set.names.iter().any(|n| n == excluded_live));
        assert!(!set.names.iter().any(|n| n == "kimik31_sparse_mla_i4_m64_live"));
    }

    #[test]
    fn charged_programs_includes_optional_split_and_native_live_twins_when_present() {
        let fp8 = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent).unwrap();
        let scope = ProgramChargeScope { is_k31: false, has_split_core: true, gpus: 1, decode_rows: 64 };
        let split = fp8.split_programs(scope).unwrap();
        let native = vec!["native_attention_n7168_k12288_m4096".to_string()];
        let mut names: Vec<String> = split.clone();
        names.extend(native.clone());
        names.push("kda_fused_h96_m64_live".into());
        names.push("kda_core_h96_m64_live".into());
        names.push("native_attention_n7168_k12288_m4096_live".into());
        names.push("kda_core_h48_m64_live".into()); // unrelated 2-RTX split live twin
        let charged = fp8.charged_programs_from_names(names.iter().map(String::as_str), scope, &native).unwrap();
        assert!(charged.names.contains(&"kda_fused_h96_m64_live".to_string()));
        assert!(charged.names.contains(&"kda_core_h96_m64_live".to_string()));
        assert!(charged.names.contains(&"native_attention_n7168_k12288_m4096_live".to_string()));
        assert!(!charged.names.contains(&"kda_core_h48_m64_live".to_string()));
    }

    #[test]
    fn charged_programs_from_manifest_preserves_scratch_for_out_of_family_live_twins() -> Result<()> {
        let fp8 = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent)?;
        let scope = ProgramChargeScope { is_k31: true, has_split_core: true, gpus: 1, decode_rows: 64 };
        let split = fp8.split_programs(scope)?;
        let native_proj = "native_attention_fp8_n7168_k12288_m64";
        let native_proj_live = "native_attention_fp8_n7168_k12288_m64_live";
        let unrelated_live = "native_attention_fp8_unrelated_m64_live";
        let mut entries: Vec<serde_json::Value> = split.iter().map(|name| serde_json::json!({
            "name": name,
            "scratch_bytes_at_capacity": {},
        })).collect();
        entries.extend([
            serde_json::json!({
                "name": "kimik3_rmsnorm_h7168",
                "scratch_bytes_at_capacity": {"scratch": 1024},
            }),
            serde_json::json!({
                "name": "kda_core_h96_m64_live",
                "scratch_bytes_at_capacity": {"scratch": 4096},
            }),
            serde_json::json!({
                "name": native_proj,
                "scratch_bytes_at_capacity": {"scratch": 16384},
            }),
            serde_json::json!({
                "name": native_proj_live,
                "scratch_bytes_at_capacity": {"scratch": 32768, "aux": 8192},
            }),
            serde_json::json!({
                "name": unrelated_live,
                "scratch_bytes_at_capacity": {"scratch": 99999},
            }),
        ]);
        let manifest = serde_json::json!({"programs": entries});
        let charged = fp8.charged_programs_from_manifest(&manifest, scope, &[native_proj.to_string()])?;
        let scratch: BTreeMap<&str, u64> = charged.scratch.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        assert_eq!(charged.scratch.len(), scratch.len(), "scratch entries must not duplicate");
        assert_eq!(scratch.get("kimik3_rmsnorm_h7168"), Some(&1024));
        assert_eq!(scratch.get("kda_core_h96_m64_live"), Some(&4096));
        assert_eq!(scratch.get(native_proj), Some(&16384));
        assert_eq!(scratch.get(native_proj_live), Some(&32768));
        assert!(!scratch.contains_key(unrelated_live));
        assert!(!charged.names.iter().any(|n| n == unrelated_live));
        Ok(())
    }
}
