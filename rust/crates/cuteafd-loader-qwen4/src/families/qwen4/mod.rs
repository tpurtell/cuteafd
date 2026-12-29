//! Qwen 3.8 Flash Next (qwen4_exp) family: configuration and the PLE n-gram
//! hashing for the generic engine.
pub mod config;
pub mod ngram;
pub mod ple_engram;
pub mod core;
pub mod core_admission;
pub mod fitq2;
pub mod moe_fp8;
pub mod resident;
pub mod weight_layout;
pub mod draft_prefix;
pub mod head_split;
pub use config::{Qwen4Attention, Qwen4Config};
pub use ngram::{NgramHasher, NgramHistory};

/// The PLE KV projection uses the skinny arithmetic route through 24 live rows.
pub const PLE_SKINNY_ROWS: usize = 24;

/// The Qwen capture ladder includes the native PLE projection boundary.
pub fn decode_graph_buckets(capacity: usize) -> &'static [usize] {
    const ROWS: [usize; 10] = [1, 4, 8, 16, PLE_SKINNY_ROWS, 32, 48, 64, 96, 128];
    &ROWS[..ROWS.partition_point(|&rows| rows <= capacity)]
}

pub fn decode_graph_bucket(rows: usize, capacity: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(rows > 0 && rows <= capacity, "invalid Qwen decode extent {rows}/{capacity}");
    let buckets = decode_graph_buckets(capacity);
    Ok(buckets.get(buckets.partition_point(|&bucket| bucket < rows)).copied().unwrap_or(capacity))
}

/// Exact exported writer/reader names identify their physical record layout.
/// No suffix aliasing: other Qwen programs, and unknown names, are not records.
pub fn kv_record_program(name: &str) -> Option<cuteafd_core::GqaRowServingLayout> {
    let op = name.strip_prefix("qwen4_")?;
    kv_record_operation(op.strip_suffix("_live").unwrap_or(op))
}

/// Record writer/reader/sealer ABI for a previously family-qualified operation.
pub fn kv_record_operation(op: &str) -> Option<cuteafd_core::GqaRowServingLayout> {
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    if let Some(layout) = GqaRowServingLayout::ALL.iter().copied().find(|layout| {
        let suffix = layout.program_suffix();
        op.strip_prefix("attn_post_c") == Some(suffix)
            || op.strip_prefix("sparse_gqa")
                .and_then(|rest| rest.strip_prefix(suffix))
                .is_some_and(|rows| matches!(rows, "_m64" | "_m128" | "_m4096"))
    }) {
        return Some(layout);
    }
    if let Some(layout) = [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m].into_iter().find(|layout| {
        let suffix = layout.program_suffix();
        op.strip_prefix("attn_post_c") == Some(suffix)
            || op.strip_prefix("bms_seal") == Some(suffix)
            || op.strip_prefix("bms_seal_from") == Some(suffix)
            || op.strip_prefix("sparse_gqa")
                .and_then(|rest| rest.strip_prefix(suffix))
                .is_some_and(|rows| matches!(rows, "_m64" | "_m4096"))
    }) {
        return Some(layout);
    }
    // Rotated `i4mr` exports writer + exact-row readers only; sealers reuse base `i4m`.
    let i4mr_suffix = GqaRowServingLayout::I4mr.program_suffix();
    if op.strip_prefix("attn_post_c") == Some(i4mr_suffix)
        || op.strip_prefix("sparse_gqa")
            .and_then(|rest| rest.strip_prefix(i4mr_suffix))
            .is_some_and(|rows| matches!(rows, "_m64" | "_m4096"))
    {
        return Some(GqaRowServingLayout::I4mr);
    }
    None
}

/// Whether a family-qualified operation `op` belongs to `layout` (or is a non-record op).
/// Reuses base unrotated `bms_seal` / `bms_seal_from` cubins for rotated BMS layouts while
/// keeping writer (`attn_post_c`) and reader (`sparse_gqa`) selection exact-match.
pub fn kv_record_operation_matches(op: &str, layout: cuteafd_core::GqaRowServingLayout) -> bool {
    let Some(candidate) = kv_record_operation(op) else {
        return true;
    };
    if op.starts_with("bms_seal") {
        layout
            .bms_layout()
            .is_some_and(|bms| Some(bms.unrotated_sealer_base()) == candidate.bms_layout())
    } else {
        candidate == layout
    }
}

/// Every exported program a Qwen4 / Qwen4-MoE BMS layout needs (5 Option (a) programs);
/// rotated layouts reuse their unrotated base sealer cubins (`unrotated_sealer_base`).
/// Empty for non-BMS layouts.
pub fn bms_programs(prefix: &str, layout: cuteafd_core::GqaRowServingLayout) -> Vec<String> {
    let Some(bms) = layout.bms_layout() else { return Vec::new(); };
    let suffix = bms.program_suffix();
    let seal_suffix = bms.unrotated_sealer_base().program_suffix();
    let [seal, seal_from] = cuteafd_core::bms_seal_names(prefix, seal_suffix);
    vec![
        format!("{prefix}_attn_post_c{suffix}"),
        format!("{prefix}_sparse_gqa{suffix}_m64"),
        format!("{prefix}_sparse_gqa{suffix}_m4096"),
        seal,
        seal_from,
    ]
}

/// Plan one coordinator rank's RHT-128 sign-table arena using global HF layer indices
/// `0..owners.len()`, assigning `Rht128LayerSpec::unrotated(layer)` to GDN and foreign layers.
pub fn rht128_table_plan(
    cfg: &Qwen4Config,
    owners: &[usize],
    rank: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> anyhow::Result<cuteafd_core::Rht128TablePlan> {
    anyhow::ensure!(
        owners.len() <= cfg.attention.len(),
        "Qwen4 RHT-128 layer owners ({}) exceed model layers ({})",
        owners.len(),
        cfg.attention.len()
    );
    let bms = layout.bms_layout().filter(|b| b.rotated());
    let specs: Vec<cuteafd_core::Rht128LayerSpec> = owners
        .iter()
        .enumerate()
        .map(|(layer_index, &owner)| {
            if owner == rank && cfg.attention[layer_index] == Qwen4Attention::Full {
                cuteafd_core::Rht128LayerSpec::from_bms_layout(layer_index, bms, cfg.head_dim, cfg.head_dim)
            } else {
                cuteafd_core::Rht128LayerSpec::unrotated(layer_index)
            }
        })
        .collect();
    Ok(cuteafd_core::Rht128TablePlan::new(&specs)?)
}

/// Build canonical cross-rank [`cuteafd_core::Rht128ArenaIdentity`] descriptors over all ranks
/// and global HF layer indices `0..owners.len()`.
pub fn rht128_arena_identities(
    cfg: &Qwen4Config,
    owners: &[usize],
    world_size: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> anyhow::Result<Vec<cuteafd_core::Rht128ArenaIdentity>> {
    anyhow::ensure!(world_size > 0, "Qwen4 RHT-128 arena identity requires positive world_size");
    anyhow::ensure!(
        owners.len() <= cfg.attention.len(),
        "Qwen4 RHT-128 layer owners ({}) exceed model layers ({})",
        owners.len(),
        cfg.attention.len()
    );
    anyhow::ensure!(
        owners.iter().all(|&owner| owner < world_size),
        "Qwen4 RHT-128 owner rank out of range for world_size {world_size}"
    );
    let bms = layout.bms_layout().filter(|b| b.rotated());
    let mut arenas = Vec::with_capacity(world_size);
    for rank in 0..world_size {
        let plan = rht128_table_plan(cfg, owners, rank, layout)?;
        let layers: Vec<cuteafd_core::Rht128LayerIdentity> = owners
            .iter()
            .enumerate()
            .map(|(layer_index, &owner)| {
                if owner != rank {
                    cuteafd_core::Rht128LayerIdentity::foreign(layer_index, owner)
                } else if cfg.attention[layer_index] == Qwen4Attention::Full {
                    cuteafd_core::Rht128LayerIdentity::owned_from_bms_layout(
                        layer_index,
                        bms,
                        cfg.head_dim,
                        cfg.head_dim,
                        cfg.kv_heads,
                    )
                } else {
                    cuteafd_core::Rht128LayerIdentity::owned_unrotated(layer_index)
                }
            })
            .collect();
        arenas.push(cuteafd_core::Rht128ArenaIdentity::from_plan(
            rank,
            world_size,
            owners.len(),
            layers,
            &plan,
        )?);
    }
    Ok(arenas)
}

/// Canonical RHT-128 prefix-identity digest across all coordinator ranks (`None` when unrotated).
pub fn rht128_prefix_digest(
    cfg: &Qwen4Config,
    owners: &[usize],
    world_size: usize,
    layout: cuteafd_core::GqaRowServingLayout,
) -> anyhow::Result<Option<[u8; 32]>> {
    if !layout.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) {
        return Ok(None);
    }
    let arenas = rht128_arena_identities(cfg, owners, world_size, layout)?;
    Ok(cuteafd_core::rht128_identity_digest(&arenas)?)
}

/// Fail closed with [`cuteafd_core::BmsKernelsNotExported`] while the manifest lacks any program
/// of the selected BMS layout (no-op for non-BMS layouts).
pub fn require_bms_programs(
    family: &'static str,
    prefix: &str,
    layout: cuteafd_core::GqaRowServingLayout,
    exported: impl Fn(&str) -> bool,
) -> Result<(), cuteafd_core::BmsKernelsNotExported> {
    let Some(bms) = layout.bms_layout() else { return Ok(()); };
    let names = bms_programs(prefix, layout);
    cuteafd_core::require_bms_exported(family, "GQA_KV_CACHE", bms.label(), &names, exported)
}

/// Widest single-launch row count for Qwen4 / Qwen4-MoE Option (a) BMS `launch_rows`,
/// `staging_slots` — shared by offline admission and runtime allocation.
/// Prepared seal banks separately use the resolved whole intake span.
pub fn bms_launch_rows(
    prefill_rows: usize,
    prefill_shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>,
) -> usize {
    prefill_shape
        .map_or(prefill_rows, |shape| shape.unit_rows as usize)
        .min(4096)
        .max(cuteafd_core::KV_BMS_SEAL_ROWS)
}

/// One coordinator rank's Option (a) BMS runtime buffers for Qwen4 / Qwen4-MoE: open-page staging
/// over the rank's own full-attention layers, shared BF16 launch rows for one prefill unit, the
/// prepared seal storage, the per-launch `staging_slots` (`i32 [rows]`) table, and the
/// exact static RHT-128 sign-table arena bytes (`0` when unrotated).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4BmsRank {
    pub staging: cuteafd_core::BmsStaging,
    pub launch_rows: cuteafd_core::BmsLaunchRows,
    pub seal_list: cuteafd_core::BmsPreparedSealBanks,
    pub staging_slot_rows: usize,
    pub rht128_bytes: u64,
}

impl Qwen4BmsRank {
    pub fn new(
        cfg: &Qwen4Config,
        rank_full_layers: usize,
        slots: usize,
        launch_rows: usize,
        prefill_span: usize,
        decode_rows: usize,
        layout: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Option<Self>, cuteafd_core::BmsError> {
        let Some(bms) = layout.bms_layout() else { return Ok(None); };
        if decode_rows > cuteafd_core::KV_BMS_SEAL_ROWS {
            return Err(cuteafd_core::BmsError::DecodeRows(decode_rows));
        }
        if rank_full_layers == 0 {
            return Ok(None);
        }
        let channels = bms.channels(cfg.kv_heads, cfg.head_dim, cfg.head_dim);
        let staging = cuteafd_core::BmsStaging::new(slots, rank_full_layers, channels, decode_rows)?;
        let rows = launch_rows.max(cuteafd_core::KV_BMS_SEAL_ROWS);
        let launch = cuteafd_core::BmsLaunchRows { rows, channels };
        launch.bytes()?;
        if prefill_span < rows || prefill_span % cuteafd_core::KV_BMS_SEAL_ROWS != 0 {
            return Err(cuteafd_core::BmsError::PreparedExtent { slots, rows: prefill_span });
        }
        let seal_list = cuteafd_core::BmsPreparedSealBanks::new(slots, prefill_span)?;
        let rht128_bytes = if bms.rotated() {
            let specs: Vec<_> = (0..rank_full_layers)
                .map(|l| cuteafd_core::Rht128LayerSpec::from_bms_layout(l, Some(bms), cfg.head_dim, cfg.head_dim))
                .collect();
            cuteafd_core::Rht128TablePlan::new(&specs)
                .map_err(|_| cuteafd_core::BmsError::Overflow { slots, layers: rank_full_layers, channels })?
                .total_bytes() as u64
        } else {
            0
        };
        Ok(Some(Self {
            staging,
            launch_rows: launch,
            seal_list,
            staging_slot_rows: rows.max(decode_rows).max(cuteafd_core::KV_BMS_SEAL_ROWS),
            rht128_bytes,
        }))
    }

    /// Plan one coordinator rank's BMS buffers + exact RHT-128 sign-table bytes from global
    /// HF layer ownership (`0..owners.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn for_owners(
        cfg: &Qwen4Config,
        owners: &[usize],
        rank: usize,
        slots: usize,
        launch_rows: usize,
        prefill_span: usize,
        decode_rows: usize,
        layout: cuteafd_core::GqaRowServingLayout,
    ) -> anyhow::Result<Option<Self>> {
        anyhow::ensure!(
            owners.len() <= cfg.attention.len(),
            "Qwen4 BMS layer owners ({}) exceed model layers ({})",
            owners.len(),
            cfg.attention.len()
        );
        let rank_full_layers = owners
            .iter()
            .zip(&cfg.attention)
            .filter(|(&owner, &kind)| owner == rank && kind == Qwen4Attention::Full)
            .count();
        let Some(mut plan) = Self::new(cfg, rank_full_layers, slots, launch_rows, prefill_span, decode_rows, layout)? else {
            return Ok(None);
        };
        let rht_plan = rht128_table_plan(cfg, owners, rank, layout)?;
        plan.rht128_bytes = rht_plan.total_bytes() as u64;
        Ok(Some(plan))
    }

    pub fn staging_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.staging.bytes() }
    pub fn launch_rows_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.launch_rows.bytes() }
    pub fn seal_list_bytes(self) -> Result<u64, cuteafd_core::BmsError> { self.seal_list.bytes() }
    pub const fn staging_slots_bytes(self) -> u64 { (self.staging_slot_rows * 4) as u64 }
    /// The two retained seal mirrors share their own named owner; the existing
    /// staging-slot upload remains separate and is charged once per rank.
    pub fn pinned_upload_components(self) -> Result<Vec<(&'static str, &'static str, u64)>, cuteafd_core::BmsError> {
        Ok(vec![
            ("prefill-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, self.seal_list.prefill_bytes),
            ("commit-seal-upload", cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER, self.seal_list.commit_bytes),
            ("staging-slot-upload", "staging/bms-uploads", self.staging_slots_bytes()),
        ])
    }
    pub const fn mark_segment(self) -> cuteafd_core::BmsMarkSegment { self.staging.mark_segment() }
}

/// FlashNext target decode and verify use a row-count-invariant PLE projection.
pub fn flash_ple_program(fp8: bool, decode: bool) -> &'static str {
    match (fp8, decode) {
        (true, true) => "qwen4_ple_fp8_decode",
        (false, true) => "qwen4_ple_bf16_decode",
        (true, false) => "qwen4_ple_fp8",
        (false, false) => "qwen4_ple_bf16",
    }
}

/// Shape and arithmetic of the hosted FlashNext strict-parity run.
#[derive(Debug, Clone, Copy)]
pub struct FlashDecodeShape {
    pub local_exl3: bool,
    pub kv: cuteafd_core::GqaRowServingLayout,
    pub decode_rows: u64,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub slots: u64,
    pub mtp_depth: usize,
    pub fp8_projections: bool,
    pub fp8_head: bool,
}

impl FlashDecodeShape {
    /// Identify the qualified FP8 PLE table using the coordinator's checkpoint headers.
    pub fn has_qualified_ple(checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint) -> bool {
        let cfg = &checkpoint.config["text_config"];
        cfg["hidden_size"] == 2560 && cfg["num_hidden_layers"] == 48
            && cfg["ple_layer_ids"].as_array().is_some_and(|ids| ids.len() == 1 && ids[0] == 2)
            && checkpoint.header("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")
                .is_some_and(|table| table.dtype == cuteafd_core::DType::F8E4M3)
    }

    /// Resolve before loading modules so planning and serving charge the same programs.
    pub fn live(self, mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
        graphs: bool, exact_packing: bool, linked: impl Fn(&str) -> bool) -> bool {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        match mode {
            BucketsMode::Off => false,
            BucketsMode::On => self.kv.bms_layout().is_none(),
            BucketsMode::Auto => graphs && exact_packing && self.local_exl3
                && self.kv == cuteafd_core::GqaRowServingLayout::Fp8 && self.decode_rows == 128
                && self.prefill_rows == 4096 && self.prefill_waves == 1 && self.slots == 32 && self.mtp_depth == 3
                && !self.fp8_projections && !self.fp8_head
                && ["hc_pre", "hc_post_pre", "hc_post", "ple_fp8_decode",
                    "index_expand", "index_topk_m128", "attn_post_c_kv_fp8", "sparse_gqa_kv_fp8_m128",
                    "gdn_m128", "attn_projection_m128", "attn_o_m128"]
                    .iter().all(|op| linked(&format!("qwen4_{op}_live"))),
        }
    }
}

/// Only the selected record ABI is loaded; all non-record Qwen names retain
/// their existing startup/validation policy (including fail-closed new names).
pub fn selected_program(name: &str, layout: cuteafd_core::GqaRowServingLayout, live: bool) -> bool {
    let Some(op) = name.strip_prefix("qwen4_") else { return false; };
    if !live && op.ends_with("_live") { return false; }
    kv_record_operation_matches(op.strip_suffix("_live").unwrap_or(op), layout)
}

/// Check paged-record ABI and the decode/prefill routes actually required by this launch.
/// Public entry point: rotated BMS layouts remain fail-closed until rollout promotion.
pub fn validate_integer_target_records(manifest: Option<&serde_json::Value>,
    layout: cuteafd_core::GqaRowServingLayout, decode_rows: u64) -> anyhow::Result<()> {
    if let Some(bms) = layout.bms_layout() {
        anyhow::ensure!(!bms.rotated(), "Qwen4 rotated BMS KV layout {} is not supported yet", bms.label());
    }
    validate_target_records_inner(manifest, layout, decode_rows)
}

/// Crate-private BMS candidate validator admitting rotated `i4mr` (with reused base `i4m` sealers)
/// while keeping `i8:i4mr` fail-closed.
#[cfg(test)]
pub fn validate_bms_candidate_target_records(manifest: Option<&serde_json::Value>,
    layout: cuteafd_core::GqaRowServingLayout, decode_rows: u64) -> anyhow::Result<()> {
    if layout.bms_layout() == Some(cuteafd_core::GqaBmsKvLayout::I8I4mr) {
        anyhow::bail!("Qwen4 rotated BMS KV layout i8:i4mr is not supported yet");
    }
    validate_target_records_inner(manifest, layout, decode_rows)
}

fn validate_target_records_inner(manifest: Option<&serde_json::Value>,
    layout: cuteafd_core::GqaRowServingLayout, decode_rows: u64) -> anyhow::Result<()> {
    if layout.legacy().is_some() { return Ok(()); }
    if let Some(bms) = layout.bms_layout() {
        let rows = usize::try_from(decode_rows)?;
        if rows > cuteafd_core::KV_BMS_SEAL_ROWS {
            return Err(cuteafd_core::BmsError::DecodeRows(rows).into());
        }
        let entries = manifest.and_then(|m| m["programs"].as_array())
            .ok_or_else(|| anyhow::anyhow!("Qwen4 BMS target requires a native program manifest"))?;
        let sealer_base = bms.unrotated_sealer_base();
        let mut by_name = std::collections::BTreeMap::new();
        for entry in entries {
            let Some(name) = entry["name"].as_str() else { continue; };
            let Some((is_moe, candidate, kind)) = cuteafd_ffi::qwen4::bms_record_name(name)? else { continue; };
            if is_moe { continue; }
            let selected = match kind {
                cuteafd_ffi::qwen4::Qwen4BmsProgram::SealStaging
                | cuteafd_ffi::qwen4::Qwen4BmsProgram::SealFromLaunchRows => {
                    candidate == sealer_base
                }
                _ => candidate == bms,
            };
            if !selected { continue; }
            anyhow::ensure!(by_name.insert(name, entry).is_none(), "duplicate selected Qwen4 BMS target export {name}");
        }
        require_bms_programs("qwen4", "qwen4", layout, |name| by_name.contains_key(name))?;
        for (name, entry) in by_name {
            cuteafd_ffi::qwen4::validate_record_entry(name, entry)?;
        }
        return Ok(());
    }
    let cap = decode_capacity(usize::try_from(decode_rows)?);
    let suffix = layout.program_suffix();
    let required = [format!("qwen4_attn_post_c{suffix}"), format!("qwen4_sparse_gqa{suffix}_m{cap}"),
        format!("qwen4_sparse_gqa{suffix}_m4096")];
    let entries = manifest.and_then(|m| m["programs"].as_array())
        .ok_or_else(|| anyhow::anyhow!("Qwen4 integer target requires a native program manifest"))?;
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str() else { continue; };
        let Some((candidate, _)) = cuteafd_ffi::qwen4::integer_record_name(name)? else { continue; };
        if Some(candidate) != layout.integer() { continue; }
        anyhow::ensure!(seen.insert(name), "duplicate selected Qwen4 integer target export {name}");
        cuteafd_ffi::qwen4::validate_record_entry(name, entry)?;
    }
    for name in required {
        anyhow::ensure!(seen.contains(name.as_str()), "missing selected Qwen4 integer target export {name}");
    }
    Ok(())
}

/// Header inventory must match runtime load_matching. Leave the other family
/// namespaces alone for callers that share the image's manifest.
pub fn select_record_manifest(manifest: &mut serde_json::Value, layout: cuteafd_core::GqaRowServingLayout, live: bool) {
    if let Some(entries) = manifest["programs"].as_array_mut() {
        entries.retain(|entry| entry["name"].as_str().is_none_or(|name|
            !name.starts_with("qwen4_") || selected_program(name, layout, live)));
    }
}

/// Whole-step local owners are serial; Spark table slots follow the shared depth.
pub fn prefill_limits(local: bool) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
    cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        max_waves: if local { 1 } else { 4 },
        ..cuteafd_loader_plan::plan::Family::prefill_limits(&crate::plan::families::qwen::QWEN4)
    }
}

/// Native verify capacity shared by scheduler geometry and retained-source admission.
pub const VERIFY_ROWS: usize = 64;
/// Maximum compiled decode/verify row capacity exported for Qwen4 (`_m64` / `_m128`).
pub const MAX_DECODE_ROWS: usize = 128;

/// Compiled decode program capacity covering `decode_rows` live rows (`64` or `128`).
pub const fn decode_capacity(decode_rows: usize) -> usize {
    cuteafd_loader_plan::plan::spark_executions::flash_program_decode_rows(decode_rows as u64) as usize
}

/// Family namespace prefix for compiled Qwen4 / Qwen4 MoE native programs.
pub const fn program_prefix(arch: config::Qwen4Architecture) -> &'static str {
    match arch {
        config::Qwen4Architecture::FlashNext => "qwen4_",
        config::Qwen4Architecture::Moe => "qwen4moe_",
    }
}

/// Compiled decode row capacity suffix (`m64` or `m128`) covering `decode_rows` live rows.
pub const fn decode_cap_suffix(decode_rows: usize) -> &'static str {
    if decode_capacity(decode_rows) <= VERIFY_ROWS {
        "m64"
    } else {
        "m128"
    }
}

/// Which layers run in a Qwen4 step workspace: their programs share its scratch,
/// and their planes set its widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceStepLayers {
    Whole,
    /// The head split's target layers (`Qwen4Layer::half`).
    Half,
    /// Those and the whole MTP layer.
    HalfAndMtp,
}

/// Base fixed program ops sharing step workspace scratch across Qwen4 architectures.
pub const WORKSPACE_SCRATCH_BASE_OPS: [&str; 5] = [
    "hc_pre",
    "hc_post_pre",
    "head",
    "shared",
    "mtp_feedback",
];
/// Additional Qwen4 MoE decode-only fixed ops sharing step scratch (#552 stage 3).
pub const WORKSPACE_SCRATCH_MOE_DECODE_OPS: [&str; 2] = ["router_partials", "hc_normed"];
/// Whole-layer row-specialized ops sharing step scratch.
pub const WORKSPACE_SCRATCH_WHOLE_OPS: [&str; 3] = ["gdn", "attn_projection", "attn_o"];
/// Compact-core stage ops sharing step scratch on Qwen4 MoE.
pub const WORKSPACE_SCRATCH_COMPACT_OPS: [&str; 4] =
    ["attn_pack", "attn_gate", "shared_act", "shared_gate"];

/// Authoritative program names whose scratch shares one Qwen4 / Qwen4 MoE step workspace
/// (plus the optional PLE program name). Shared by the runtime engine (`engine.rs`) and
/// offline/live admission planners so planner scratch sizing and runtime allocation cannot drift.
#[allow(clippy::too_many_arguments)]
pub fn workspace_scratch_programs(
    arch: config::Qwen4Architecture,
    decode: bool,
    decode_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
    ple_fp8: Option<bool>,
    mtp_only: bool,
    compact: bool,
    layers: WorkspaceStepLayers,
) -> anyhow::Result<(Vec<String>, Option<&'static str>)> {
    let cap = if !decode { "m4096" } else { decode_cap_suffix(decode_rows) };
    let namespace = program_prefix(arch);
    let mut names: Vec<String> = WORKSPACE_SCRATCH_BASE_OPS
        .iter()
        .map(|op| format!("{namespace}{op}"))
        .collect();
    if arch == config::Qwen4Architecture::Moe {
        names.push(format!("{namespace}router_scores"));
        // Decode's router parts and c1 site rest share these scratch extents (#552 stage 3).
        if decode {
            names.extend(
                WORKSPACE_SCRATCH_MOE_DECODE_OPS
                    .iter()
                    .map(|op| format!("{namespace}{op}")),
            );
        }
    }
    anyhow::ensure!(
        !mtp_only || ple_fp8.is_none(),
        "MTP-only prefill workspace must omit PLE gather storage"
    );
    let ple_program = match (arch, ple_fp8) {
        (config::Qwen4Architecture::FlashNext, Some(fp8)) => Some(flash_ple_program(fp8, decode)),
        (config::Qwen4Architecture::Moe, Some(fp8)) => {
            anyhow::ensure!(fp8, "Qwen4 MoE requires the checkpoint FP8 PLE table");
            Some("qwen4moe_ple_fp8")
        }
        (_, None) => None,
    };
    if let Some(name) = ple_program {
        names.push(name.to_owned());
    }
    if layers != WorkspaceStepLayers::Whole {
        names.extend(
            head_split::programs_for(arch, kv_format, false)
                .into_iter()
                .filter(|name| {
                    !name.ends_with("_gdn_commit")
                        && !name.ends_with(if decode { "_m4096" } else { "_m64" })
                }),
        );
    }
    if layers == WorkspaceStepLayers::Half {
        let shared = format!("{namespace}shared");
        names.retain(|name| name != &shared);
        return Ok((names, ple_program));
    }
    for stem in WORKSPACE_SCRATCH_WHOLE_OPS {
        names.push(format!("{namespace}{stem}_{cap}"));
        if arch == config::Qwen4Architecture::FlashNext {
            names.push(format!("{namespace}{stem}_w8_{cap}"));
        }
    }
    names.push(format!(
        "{namespace}sparse_gqa{}_{cap}",
        kv_format.program_suffix()
    ));
    // An MC compact view's stages share the step scratch (`attn_pack` writes its prefix).
    if compact {
        anyhow::ensure!(
            arch == config::Qwen4Architecture::Moe,
            "compact core stages are Qwen4 MoE programs"
        );
        names.extend(
            WORKSPACE_SCRATCH_COMPACT_OPS
                .iter()
                .map(|op| format!("{namespace}{op}")),
        );
        names.push(format!("{namespace}gdn_projected_{cap}"));
    }
    Ok((names, ple_program))
}

/// Independent index top-k program name for a Qwen4 / Qwen4 MoE step workspace.
pub fn workspace_index_topk_program(
    arch: config::Qwen4Architecture,
    decode: bool,
    decode_rows: usize,
) -> String {
    let cap = if !decode { "m4096" } else { decode_cap_suffix(decode_rows) };
    format!("{}index_topk_{cap}", program_prefix(arch))
}

/// Fail-closed general step scratch and independent index top-k scratch for Qwen4 MoE
/// read directly from `PROGRAMS.json` over the exact runtime [`workspace_scratch_programs`]
/// list. Refuses any missing program or insufficient `capacity_rows` (matching
/// `CorePrograms::workspace` and `WorkspaceFactory::create`).
#[allow(clippy::too_many_arguments)]
pub fn qwen4_moe_step_scratch_from_manifest(
    manifest: &serde_json::Value,
    decode: bool,
    decode_rows: usize,
    required_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout,
    ple_fp8: Option<bool>,
    mtp_only: bool,
    compact: bool,
) -> anyhow::Result<(u64, u64)> {
    use anyhow::Context;
    let programs = manifest["programs"]
        .as_array()
        .context("PROGRAMS.json missing programs array")?;
    let by_name: std::collections::HashMap<&str, &serde_json::Value> = programs
        .iter()
        .filter_map(|p| Some((p["name"].as_str()?, p)))
        .collect();
    let read_scratch = |name: &str| -> anyhow::Result<u64> {
        let entry = by_name
            .get(name)
            .copied()
            .with_context(|| format!("PROGRAMS.json missing required Qwen4 MoE step program {name}"))?;
        let cap = entry["capacity_rows"]
            .as_u64()
            .with_context(|| format!("{name}: missing capacity_rows in PROGRAMS.json"))?;
        anyhow::ensure!(
            cap >= required_rows as u64,
            "{name}: program capacity_rows {cap} below required {required_rows}"
        );
        let map = entry["scratch_bytes_at_capacity"]
            .as_object()
            .with_context(|| format!("{name}: missing scratch_bytes_at_capacity object"))?;
        match map.get("scratch") {
            Some(val) => val
                .as_u64()
                .with_context(|| format!("{name}: non-integer scratch_bytes_at_capacity.scratch")),
            None => Ok(0),
        }
    };
    let (names, _) = workspace_scratch_programs(
        config::Qwen4Architecture::Moe,
        decode,
        decode_rows,
        kv_format,
        ple_fp8,
        mtp_only,
        compact,
        WorkspaceStepLayers::Whole,
    )?;
    let mut general = 0u64;
    for name in &names {
        general = general.max(read_scratch(name)?);
    }
    let topk_name = workspace_index_topk_program(config::Qwen4Architecture::Moe, decode, decode_rows);
    let topk = read_scratch(&topk_name)?;
    Ok((general, topk))
}

/// The one predicate for packed prefill (#340 D), shared by host pricing, the
/// offline plan, runtime admission and the engine's packing limits: whether
/// every attention owner leases its decode page/pool tables for packs. One
/// owner always packs. Two owners pack only for MoE with local experts (no
/// Spark ranks) and no MTP; FlashNext keeps its one-owner rule.
pub fn packs_prefill(architecture: config::Qwen4Architecture, owners: usize, spark: bool, mtp: bool) -> bool {
    owners == 1 || (owners == 2 && architecture == config::Qwen4Architecture::Moe && !spark && !mtp)
}

/// Worst-case source ownership with no assumed GPU progress. Unit hooks still
/// restage metadata (Q4); every such group needs its own source until read.
#[allow(clippy::too_many_arguments)]
pub fn upload_shape(rows: usize, decode: bool, pages: usize, pools: usize, ple_rows: usize,
    layers: usize, units: usize, spark: bool, mtp: bool, ple_ids: bool, packed_decode_tables: bool)
    -> anyhow::Result<cuteafd_loader_io::shared::token_table::UploadShape> {
    use anyhow::Context;
    let tables = StepTableBytes::new(rows, decode, pages, pools, ple_rows)?;
    let mut shape = cuteafd_loader_io::shared::token_table::UploadShape::default();
    let planes = [tables.positions, tables.rope_positions, tables.block_rope_positions,
        tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
        tables.cache_lengths, tables.page_table, tables.pool_table];
    let hooks = if units > 0 { layers.checked_mul(if spark { 3 } else { 2 })
        .and_then(|n| n.checked_add(2)).context("Qwen upload hook count overflow")? } else { 1 };
    let groups = hooks.checked_mul(units.max(1)).context("Qwen upload group count overflow")?;
    shape.append(&planes, groups)?;
    if ple_ids { shape.append(&[tables.ple_ids], groups)?; }
    shape.append(&[tables.ids], units.max(1))?;
    if mtp && units == 0 {
        if decode {
            // shared/qwen/scheduler.rs (resource::trim_budget) trims sum(depth + 1) to geometry.decode_rows;
            // pending catch-up and the subsequent draft chain each have at most `rows` decode rows.
            // Per-call alignment is bounded by one-row calls.
            let row = StepTableBytes::new(1, true, pages, pools, ple_rows)?;
            let mtp_planes = [row.positions, row.rope_positions, row.block_rope_positions,
                row.kv_slots, row.slots, row.seq_first, row.pool_slots, row.cache_lengths,
                row.page_table, row.pool_table, 4, 4];
            shape.append(&mtp_planes, 2 * rows)?;
        } else {
            shape.append(&planes, units.max(1))?;
            shape.append(&[rows.checked_mul(4).context("Qwen MTP upload rows overflow")?, tables.ids], units.max(1))?;
            // Packed MTP members divide the admitted rows/page tables, but each
            // independently queued call retains twelve immutable source ranges.
            shape.fragment(12, rows.saturating_sub(1))?;
        }
    }
    if decode && packed_decode_tables {
        // Commit/normalization may leave the previous round's sources live.
        // Charge one pack's worst-case refill of the borrowed decode planes.
        shape.append(&[tables.page_table, tables.pool_table], 1)?;
    }
    Ok(shape)
}

/// Separate prefill MTP workspace: no target hooks or PLE ids use this owner.
pub fn mtp_upload_shape(rows: usize, pages: usize, pools: usize, calls: usize)
    -> anyhow::Result<cuteafd_loader_io::shared::token_table::UploadShape> {
    let tables = StepTableBytes::new(rows, false, pages, pools, 0)?;
    let mut shape = cuteafd_loader_io::shared::token_table::UploadShape::default();
    shape.append(&[tables.positions, tables.rope_positions, tables.block_rope_positions,
        tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
        tables.cache_lengths, tables.page_table, tables.pool_table, tables.ids, tables.ids], calls)?;
    // Every live unit may split into one MTP call per row. Page lists are
    // disjoint within a unit, so only fence/alignment overhead multiplies.
    let extra = rows.saturating_sub(1).checked_mul(calls)
        .ok_or_else(|| anyhow::anyhow!("Qwen packed MTP call count overflow"))?;
    shape.fragment(12, extra)?;
    Ok(shape)
}

/// Destination extents shared by workspace allocation and ordered H2D admission.
#[derive(Debug)]
pub struct StepTableBytes {
    pub positions: usize, pub rope_positions: usize, pub block_rope_positions: usize,
    pub kv_slots: usize, pub slots: usize, pub seq_first: usize, pub pool_slots: usize,
    pub cache_lengths: usize, pub page_table: usize, pub pool_table: usize,
    pub ids: usize, pub ple_ids: usize,
}

/// Prefill stages cache lengths here. Decode top-k obtains lengths from positions and
/// reuses the same device plane for the stream-ordered live-row header, even at one row.
pub const fn index_metadata_minimum(decode: bool) -> usize {
    if decode { std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>() } else { 0 }
}

impl StepTableBytes {
    pub fn new(rows: usize, decode: bool, pages: usize, pool_pages: usize, ple_rows: usize) -> anyhow::Result<Self> {
        use anyhow::Context;
        let mul = |a: usize, b: usize| a.checked_mul(b).context("Qwen host table size overflow");
        let table_rows = if decode { rows } else { 1 };
        Ok(Self { positions: mul(rows, 8)?, rope_positions: mul(rows, 12)?,
            block_rope_positions: mul(rows, 12)?, kv_slots: mul(rows, 8)?,
            slots: mul(rows, 4)?, seq_first: mul(rows, 4)?, pool_slots: mul(rows, 8)?,
            cache_lengths: mul(rows, 4)?.max(index_metadata_minimum(decode)), page_table: mul(mul(table_rows, pages)?, 4)?,
            pool_table: mul(mul(table_rows, pool_pages)?, 4)?, ids: mul(rows, 4)?,
            ple_ids: mul(mul(rows, ple_rows)?, 8)? })
    }


}


#[cfg(test)]
mod kv_record_tests {

    #[test]
    fn retained_source_schedule_covers_units_and_live_verify_rows() -> anyhow::Result<()> {
        use super::{upload_shape, mtp_upload_shape, VERIFY_ROWS};
        use cuteafd_loader_io::{shared::token_table::UploadCursor, shared::token_table::UploadShape};
        let plain = upload_shape(4096, false, 16384, 4096, 16, 48, 3, true, false, false, false)?;
        assert_eq!(plain.bytes, 143_572_992);
        assert_eq!(plain.capacity_bytes()?, 143_638_512);
        assert_eq!(plain, upload_shape(4096, false, 16384, 4096, 16, 48, 3, true, true, false, false)?,
            "separate MTP workspace must not duplicate source charges on target");
        let one = upload_shape(4096, false, 16384, 4096, 16, 48, 1, true, false, false, false)?;
        assert_eq!(plain.bytes, 3 * one.bytes, "diagnostic wave1 still uses per-hook tables");
        let decode = upload_shape(VERIFY_ROWS, true, 16384, 4096, 16, 48, 0, true, true, false, true)?;
        let mut cursor = UploadCursor::new(decode)?;
        let planes = |rows: usize| [rows * 8, rows * 12, rows * 12, rows * 8, rows * 4,
            rows * 4, rows * 8, rows * 4, rows * 16384 * 4, rows * 4096 * 4];
        for bytes in planes(VERIFY_ROWS).into_iter().chain([VERIFY_ROWS * 4]) {
            assert!(cursor.reserve(bytes)?.is_some());
        }
        // Most fragmented legal pending/chain schedule: one live row per call.
        for _ in 0..2 * VERIFY_ROWS {
            for bytes in planes(1).into_iter().chain([4, 4]) {
                assert!(cursor.reserve(bytes)?.is_some());
            }
        }
        assert!(cursor.reserve(planes(VERIFY_ROWS)[8])?.is_some());
        assert!(cursor.reserve(planes(VERIFY_ROWS)[9])?.is_some());
        assert!(cursor.reserve(16)?.is_none(), "decode plus next packed upload saturates the fence count");
        let mut expected = UploadShape::default();
        let mut prefill_planes = planes(4096);
        prefill_planes[8] = 16384 * 4;
        prefill_planes[9] = 4096 * 4;
        expected.append(&prefill_planes, 3)?;
        expected.append(&[4096 * 4, 4096 * 4], 3)?;
        expected.fragment(12, (4096 - 1) * 3)?;
        assert_eq!(mtp_upload_shape(4096, 16384, 4096, 3)?, expected);
        Ok(())
    }

    #[test]
    fn packed_mtp_sources_cover_all_members_without_gpu_progress() -> anyhow::Result<()> {
        use super::{mtp_upload_shape, upload_shape};
        use cuteafd_loader_io::shared::token_table::UploadCursor;
        let rows = 64;
        let waves = 3;
        let planes = |n: usize, pages: usize, pools: usize| [n * 8, n * 12, n * 12,
            n * 8, n * 4, n * 4, n * 8, n * 4, pages * 4, pools * 4, n * 4, n * 4];
        let mut cursor = UploadCursor::new(mtp_upload_shape(rows, rows, rows, waves)?)?;
        for _ in 0..waves {
            // One-row members have independent, disjoint page lists. None of
            // their twelve source fences may be recycled before completion.
            for _ in 0..rows {
                for bytes in planes(1, 1, 1) { assert!(cursor.reserve(bytes)?.is_some()); }
            }
        }
        assert!(cursor.reserve(16)?.is_none());
        let mut local = UploadCursor::new(upload_shape(rows, false, rows, rows, 0, 48, 0, false, true, false, false)?)?;
        for bytes in planes(rows, rows, rows).into_iter().take(10).chain([rows * 4]) {
            assert!(local.reserve(bytes)?.is_some());
        }
        for _ in 0..rows {
            for bytes in planes(1, 1, 1) { assert!(local.reserve(bytes)?.is_some()); }
        }
        assert!(local.reserve(16)?.is_none());
        assert!(mtp_upload_shape(2, 1, 1, usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn planar_records_keep_inline_scales_and_vector_alignment() {
        for (heads, dim, fp8_bytes) in [(2, 192, 400), (4, 192, 784), (2, 256, 528)] {
            assert_eq!(cuteafd_core::GqaPlaneKvLayout::Bf16.plane_record_bytes(heads, dim), heads * dim * 2);
            assert_eq!(cuteafd_core::GqaPlaneKvLayout::Fp8.plane_record_bytes(heads, dim), fp8_bytes);
            assert_eq!(fp8_bytes % 16, 0);
            assert!(fp8_bytes >= heads * (dim + 4));
            assert!(fp8_bytes < heads * (dim + 4) + 16);
        }
    }
}


#[cfg(test)]
mod native_record_tests {
    use super::*;
    use cuteafd_core::GqaRowServingLayout as Layout;

    #[test]
    fn bad_tag_route_or_capacity_is_never_a_valid_sparse_qwen_record() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_integer_records.json"))?;
        let entries = manifest["programs"].as_array().unwrap();
        let check = |name: &str, raw: &serde_json::Value| {
            let message = cuteafd_ffi::qwen4::validate_record_entry(name, raw).unwrap_err().to_string();
            assert!(message.contains(name), "{message}");
        };
        let writer = &entries[0];
        let reader = &entries[1];
        for (raw, names) in [
            (writer, &["qwen4_attn_post_c_kv_new", "qwen4_attn_post_c_kv_i8_i4_m32"][..]),
            (reader, &["qwen4_sparse_gqa_kv_new_m64", "qwen4_sparse_gqa_kv_i8_i4",
                "qwen4_sparse_gqa_kv_i8_i4_mbogus", "qwen4_sparse_gqa_kv_i8_i4_m064",
                "qwen4_sparse_gqa_kv_i8_i4_m32", "qwen4_sparse_gqa_kv_i8_i4_m256"][..]),
        ] {
            for name in names {
                assert!(cuteafd_ffi::qwen4::integer_record_name(name).unwrap_err().to_string().contains(name));
                check(name, raw);
                let mut extra = raw.clone();
                extra["name"] = (*name).into();
                let mut corrupt = manifest.clone();
                corrupt["programs"].as_array_mut().unwrap().push(extra);
                let error = validate_integer_target_records(Some(&corrupt), Layout::I8I4, 64).unwrap_err();
                assert!(error.to_string().contains(name), "{error}");
            }
            let name = raw["name"].as_str().unwrap();
            for field in ["capacity_rows", "max_rows", "params", "params_format", "geometry_format",
                "geometry_route", "params_route"] {
                let mut changed = raw.clone();
                match field {
                    "capacity_rows" => changed["capacity_rows"] = 32.into(),
                    "max_rows" => changed["geometry"]["max_rows"] = 32.into(),
                    "params" => changed["params"]["max_rows"] = 32.into(),
                    "params_format" => changed["params"]["kv_format"] = "i4".into(),
                    "geometry_format" => changed["geometry"]["kv_format"] = "i4".into(),
                    "geometry_route" => changed["geometry"]["route"] = "prefill".into(),
                    _ => changed["params"]["route"] = "prefill".into(),
                }
                check(name, &changed);
            }
        }
        let mut too_small = writer.clone();
        for key in ["geometry", "params"] { too_small[key]["max_rows"] = 256.into(); }
        too_small["capacity_rows"] = 256.into();
        check(writer["name"].as_str().unwrap(), &too_small);
        let mut wrong_prefill = entries.iter().find(|entry| entry["geometry"]["route"] == "prefill").unwrap().clone();
        wrong_prefill["geometry"]["route"] = "decode".into();
        wrong_prefill["params"]["route"] = "decode".into();
        check(wrong_prefill["name"].as_str().unwrap(), &wrong_prefill);
        for name in ["qwen4_attn_post_c", "qwen4_sparse_gqa_m64", "qwen4_attn_post_c_kv_fp8",
            "qwen4_sparse_gqa_kv_fp8_m4096", "qwen4_sparse_gqa_kv_fp8_m32", "qwen35_attn_post_kv_other"] {
            assert!(cuteafd_ffi::qwen4::integer_record_name(name)?.is_none(), "{name}");
        }
        Ok(())
    }

    #[test]
    fn sparse_integer_target_uses_real_compiler_pages_and_required_capacities() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_integer_records.json"))?;
        let validate = |m: &serde_json::Value, rows| validate_integer_target_records(Some(m), Layout::I8I4, rows);
        for rows in [64, 128] { validate(&manifest, rows)?; }
        let entries = manifest["programs"].as_array().unwrap();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().unwrap();
            let mut missing = manifest.clone();
            missing["programs"].as_array_mut().unwrap().remove(index);
            assert_eq!(validate(&missing, 64).is_ok(), name.ends_with("_m128"));
            assert_eq!(validate(&missing, 128).is_ok(), name.ends_with("_m64"));
            let cache = entry["pointers"].as_array().unwrap().iter().position(|p| p["name"] == "kv_cache").unwrap();
            let mut corrupt = manifest.clone();
            corrupt["programs"][index]["pointers"][cache]["shape"] = "[record_slots,816]".into();
            assert!(validate(&corrupt, 64).unwrap_err().to_string().contains(name));
        }
        validate_integer_target_records(None, Layout::Fp8, 128)?;
        Ok(())
    }

    #[test]
    fn bms_target_records_fail_closed_with_bms_kernels_not_exported_and_refuse_decode128() -> anyhow::Result<()> {
        let empty = serde_json::json!({ "programs": [] });
        for (layout, choice, suffix) in [
            (Layout::I4m, "i4m", "_kv_i4m"),
            (Layout::I8I4m, "i8:i4m", "_kv_i8_i4m"),
        ] {
            // Missing BMS programs fail closed with typed BmsKernelsNotExported naming all 5 exports.
            let err = validate_integer_target_records(Some(&empty), layout, 64).unwrap_err();
            let bms = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
                .expect("missing BMS programs must surface typed BmsKernelsNotExported");
            assert_eq!((bms.family, bms.key, bms.choice), ("qwen4", "GQA_KV_CACHE", choice));
            for expected in [
                format!("qwen4_attn_post_c{suffix}"),
                format!("qwen4_sparse_gqa{suffix}_m64"),
                format!("qwen4_sparse_gqa{suffix}_m4096"),
                format!("qwen4_bms_seal{suffix}"),
                format!("qwen4_bms_seal_from{suffix}"),
            ] {
                assert!(bms.missing.contains(&expected), "missing list {} lacks {expected}", bms.missing);
            }
            // DECODE_ROWS > 64 is refused before even reading PROGRAMS.json.
            assert!(validate_integer_target_records(None, layout, 128).is_err());
        }
        // Rotated BMS layouts are refused fail-closed.
        assert!(validate_integer_target_records(Some(&empty), Layout::I4mr, 64).is_err());
        assert!(validate_integer_target_records(Some(&empty), Layout::I8I4mr, 64).is_err());
        // Shared BMS launch-row sizing respects prefill_shape.unit_rows and [64, 4096] bounds.
        assert_eq!(bms_launch_rows(4096, None), 4096);
        assert_eq!(bms_launch_rows(5504, None), 4096);
        assert_eq!(bms_launch_rows(32, None), 64);
        assert_eq!(
            bms_launch_rows(5504, Some(cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2752, waves: 2 })),
            2752
        );
        assert_eq!(
            bms_launch_rows(4096, Some(cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 2048, waves: 2 })),
            2048
        );
        Ok(())
    }

    #[test]
    fn rht128_i4mr_global_plan_bytes_prefix_digest_and_reused_base_sealer_contract() -> anyhow::Result<()> {
        // 1. FlashNext (48 layers, 12 full) -> 6,144 B; Qwen4-MoE (40 layers, 10 full) -> 5,120 B; unrotated -> 0 B.
        let flash_cfg = Qwen4Config::from_hf(&crate::plan::testing::qwen4_config(48))?;
        let moe_hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        let moe_cfg = Qwen4Config::from_moe_hf(&moe_hf)?;

        let flash_owners = vec![0usize; 48];
        let flash_plan = rht128_table_plan(&flash_cfg, &flash_owners, 0, Layout::I4mr)?;
        assert_eq!(flash_plan.total_bytes(), 6_144);
        assert_eq!(flash_plan.layer_count(), 48);
        assert_eq!(flash_plan.rotated_layer_count(), 12);
        assert_eq!(rht128_table_plan(&flash_cfg, &flash_owners, 0, Layout::Fp8)?.total_bytes(), 0);
        assert_eq!(rht128_table_plan(&flash_cfg, &flash_owners, 0, Layout::I4m)?.total_bytes(), 0);

        let moe_all0 = vec![0usize; 40];
        let moe_plan = rht128_table_plan(&moe_cfg, &moe_all0, 0, Layout::I4mr)?;
        assert_eq!(moe_plan.total_bytes(), 5_120);
        assert_eq!(moe_plan.rotated_layer_count(), 10);

        // 2. 2-RTX Qwen4-MoE cut=12 preserves global HF layer index 39 on rank 1 (never compacted to 27).
        let moe_dual: Vec<usize> = (0..40).map(|l| usize::from(l >= 12)).collect();
        let moe_r0 = rht128_table_plan(&moe_cfg, &moe_dual, 0, Layout::I4mr)?;
        let moe_r1 = rht128_table_plan(&moe_cfg, &moe_dual, 1, Layout::I4mr)?;
        assert_eq!((moe_r0.total_bytes(), moe_r1.total_bytes()), (1_536, 3_584));
        assert_eq!(moe_r0.total_bytes() + moe_r1.total_bytes(), 5_120);
        let r1_bytes = moe_r1.materialize_host_bytes();
        let l39 = moe_r1.layer_offsets(39)?;
        let k39_off = l39.k_offset.expect("global layer 39 K rotated on rank 1");
        let v39_off = l39.v_offset.expect("global layer 39 V rotated on rank 1");
        let read_u32s = |slice: &[u8]| slice.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(read_u32s(&r1_bytes[k39_off..k39_off + 32]), cuteafd_core::rht128_sign_words(39, cuteafd_core::Rht128Role::K, 256)?);
        assert_eq!(read_u32s(&r1_bytes[v39_off..v39_off + 32]), cuteafd_core::rht128_sign_words(39, cuteafd_core::Rht128Role::V, 256)?);
        assert_ne!(read_u32s(&r1_bytes[k39_off..k39_off + 32]), cuteafd_core::rht128_sign_words(27, cuteafd_core::Rht128Role::K, 256)?);

        // 3. Prefix digest is None on unrotated and topology-distinct Some(digest) on i4mr.
        assert_eq!(rht128_prefix_digest(&moe_cfg, &moe_all0, 1, Layout::Fp8)?, None);
        assert_eq!(rht128_prefix_digest(&moe_cfg, &moe_all0, 1, Layout::I4m)?, None);
        let d1 = rht128_prefix_digest(&moe_cfg, &moe_all0, 1, Layout::I4mr)?.expect("1-RTX i4mr digest");
        let d2 = rht128_prefix_digest(&moe_cfg, &moe_dual, 2, Layout::I4mr)?.expect("2-RTX i4mr digest");
        assert_ne!(d1, d2, "1-RTX and 2-RTX ownership splits must isolate PrefixIdentity");

        // 4. Reused base i4m sealer names + exact program selection (no duplicate *_i4mr sealers).
        assert_eq!(
            bms_programs("qwen4", Layout::I4mr),
            vec![
                "qwen4_attn_post_c_kv_i4mr",
                "qwen4_sparse_gqa_kv_i4mr_m64",
                "qwen4_sparse_gqa_kv_i4mr_m4096",
                "qwen4_bms_seal_kv_i4m",
                "qwen4_bms_seal_from_kv_i4m",
            ]
        );
        assert!(selected_program("qwen4_attn_post_c_kv_i4mr", Layout::I4mr, false));
        assert!(selected_program("qwen4_sparse_gqa_kv_i4mr_m64", Layout::I4mr, false));
        assert!(selected_program("qwen4_bms_seal_kv_i4m", Layout::I4mr, false));
        assert!(selected_program("qwen4_bms_seal_from_kv_i4m", Layout::I4mr, false));
        assert!(!selected_program("qwen4_attn_post_c_kv_i4m", Layout::I4mr, false));
        assert!(!selected_program("qwen4_sparse_gqa_kv_i4m_m64", Layout::I4mr, false));
        assert!(!selected_program("qwen4_bms_seal_kv_i8_i4m", Layout::I4mr, false));
        assert!(!selected_program("qwen4_attn_post_c_kv_i4mr", Layout::I4m, false));
        assert!(!selected_program("qwen4_attn_post_c_kv_i4mr", Layout::Fp8, false));

        // 5. Public validator stays fail-closed on i4mr/i8:i4mr; private candidate admits i4mr (checking missing 5) and refuses i8:i4mr.
        let empty = serde_json::json!({ "programs": [] });
        assert!(validate_integer_target_records(Some(&empty), Layout::I4mr, 64).is_err());
        assert!(validate_integer_target_records(Some(&empty), Layout::I8I4mr, 64).is_err());
        assert!(validate_bms_candidate_target_records(Some(&empty), Layout::I8I4mr, 64).is_err());
        assert!(validate_bms_candidate_target_records(None, Layout::I4mr, 128).is_err());
        let err = validate_bms_candidate_target_records(Some(&empty), Layout::I4mr, 64).unwrap_err();
        let bms = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
            .expect("private i4mr candidate must surface typed BmsKernelsNotExported");
        assert_eq!((bms.family, bms.key, bms.choice), ("qwen4", "GQA_KV_CACHE", "i4mr"));
        for expected in bms_programs("qwen4", Layout::I4mr) {
            assert!(bms.missing.contains(&expected), "missing {} lacks {expected}", bms.missing);
        }
        Ok(())
    }
}

#[cfg(test)]
mod live_record_tests {
    use super::*;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};

    #[test]
    fn flash_auto_requires_qualified_shape_and_linked_decode_twins() {
        use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketsMode::Auto, serving_capacity::decode_graph_buckets::BucketsMode::Off, serving_capacity::decode_graph_buckets::BucketsMode::On};
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8};
        let measured = FlashDecodeShape { local_exl3: true, kv: Fp8, decode_rows: 128,
            prefill_rows: 4096, prefill_waves: 1, slots: 32, mtp_depth: 3, fp8_projections: false, fp8_head: false };
        assert!(measured.live(Auto, true, true, |_| true));
        assert!(!measured.live(Off, true, true, |_| true));
        assert!(!measured.live(Auto, false, true, |_| true));
        assert!(!measured.live(Auto, true, false, |_| true));
        assert!(!measured.live(Auto, true, true, |name| name != "qwen4_ple_fp8_decode_live"));
        for other in [
            FlashDecodeShape { kv: Bf16, ..measured }, FlashDecodeShape { decode_rows: 64, ..measured },
            FlashDecodeShape { local_exl3: false, ..measured }, FlashDecodeShape { mtp_depth: 1, ..measured },
            FlashDecodeShape { prefill_waves: 2, ..measured }, FlashDecodeShape { prefill_rows: 128, ..measured }, FlashDecodeShape { slots: 8, ..measured },
            FlashDecodeShape { fp8_projections: true, ..measured }, FlashDecodeShape { fp8_head: true, ..measured },
        ] {
            assert!(!other.live(Auto, true, true, |_| true));
            assert!(other.live(On, true, false, |_| false));
        }
    }

    #[test]
    #[ignore = "requires the sealed m128 FlashNext role and FP8-PLE EXL3 checkpoint"]
    fn sealed_flash_auto_selects_physical_role() -> anyhow::Result<()> {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_FLASH_TEST_SNAPSHOT")?);
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, &snapshot, true, true)?;
        assert!(FlashDecodeShape::has_qualified_ple(&checkpoint));
        let plan = cuteafd_loader_plan::plan::PlanInput::open_with_families(&snapshot, crate::FAMILIES)?;
        assert!(FlashDecodeShape::has_qualified_ple(plan.checkpoint()));
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_QWEN4_FLASH_TEST_MANIFEST")?);
        let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
        // This real m128 role advertises a generic m64 capacity while linking both widths.
        assert_eq!(metadata["capacities"]["decode_rows"], 64);
        let module_owner = |mode| -> anyhow::Result<u64> {
            use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions, plan::layout::LayoutOptions};
            let options = PlanOptions {
                placement: ExpertPlacement::Local, decode_rows: Some(128), draft_length: Some(3),
                mapped_scale_host_budget_bytes: Some(0),
                layout: Some(LayoutOptions {
                    workspace_manifest: Some(manifest.clone()), physical_sms: Some(188),
                    concurrency: 32, native_mtp_layers: 3, prefill_rows: 4096, prefill_waves: 1,
                    qwen_kv: cuteafd_core::GqaRowServingLayout::Fp8, qwen_exact_packing: true,
                    qwen_representation: resident::Qwen4Representation { fp8_projections: false, fp8_head: false },
                    decode_graph_buckets: mode, ..Default::default()
                }), ..Default::default()
            };
            let report = plan.plan(&options)?;
            assert_eq!(report.decode_rows, 128);
            let layout = report.memory_layout.expect("FlashNext device layout");
            let owner = layout.devices[0].items.iter().find(|item| item.group == "context+modules")
                .expect("selected FlashNext module owner");
            Ok(owner.bytes)
        };
        let exact = module_owner(BucketsMode::Off)?;
        let live = module_owner(BucketsMode::On)?;
        assert!(live > exact);
        assert_eq!(module_owner(BucketsMode::Auto)?, live);
        Ok(())
    }

    #[test]
    fn live_record_selection_keeps_the_exact_kv_layout() {
        for &layout in GqaRowServingLayout::ALL {
            for op in [format!("attn_post_c{}", layout.program_suffix()),
                format!("sparse_gqa{}_m64", layout.program_suffix()),
                format!("sparse_gqa{}_m128", layout.program_suffix())] {
                let exact = format!("qwen4_{op}");
                let live = format!("{exact}_live");
                assert_eq!(kv_record_program(&exact), Some(layout));
                assert_eq!(kv_record_program(&live), Some(layout));
                for &candidate in GqaRowServingLayout::ALL {
                    assert_eq!(selected_program(&live, candidate, true), candidate == layout);
                    assert!(!selected_program(&live, candidate, false));
                    assert_eq!(selected_program(&exact, candidate, false), candidate == layout);
                }
            }
        }
    }
}
