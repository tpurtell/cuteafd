//! The KDA, CSA indexer, Sparse MLA and fused Add+RMSNorm programs a Ling-3.3-flash launch runs,
//! by their exact names in T2 (`e8b8acac`: `ling33_core_program_inventory`) and `PROGRAMS.json`,
//! and the scratch they share.
//!
//! On SM120, non-BMS `ling33_sparse_mla_decode_*` programs ship explicit card plans (`_sm170` and
//! `_sm188`, matching `dsv4` `export_b12x_dsv4_aot.py:5076`), either via `card_plans` or explicit
//! `<base>_sm{170,188}` entries with `base_program` + `card_sm_count`. [`StepPrograms::resolve`]
//! selects the card's exact variant once at load/plan time and maps it under its logical base name.
use super::{cache::KdaState, Ling33Config};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{coordinator_programs::select_card_plans, MlaKvLayout};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Live-row twin suffix for decode/verify programs bound inside CUDA graph buckets.
pub const LIVE: &str = "_live";

/// Row capacity of every Ling-3.3-flash prefill program.
pub const PREFILL_CAPACITY: usize = 4096;

/// What a launch is opened for. Only a plan may synthesize [`LIVE`] twins when a planning manifest
/// omits them; a server always requires every live twin explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Plan,
    Serve,
}

/// Where the [`LIVE`] programs of a launch come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Twins {
    /// Every required live twin must be present in `PROGRAMS.json`.
    Listed,
    /// Planning fallback when the manifest lists no live twins at all: each live twin mirrors its plain twin.
    Planned,
}

/// Whether `manifest` contains any program whose name matches `select`.
pub(super) fn lists(manifest: &Value, select: impl Fn(&str) -> bool) -> bool {
    manifest["programs"]
        .as_array()
        .is_some_and(|all| all.iter().any(|p| p["name"].as_str().is_some_and(&select)))
}

/// Canonical T2 `mla_kv_cache_tag` for an [`MlaKvLayout`] (`b12x/attention/_shared/kv_int_quant.py:461`).
pub const fn kv_cache_tag(kv: MlaKvLayout) -> &'static str {
    match kv {
        MlaKvLayout::Bf16 => "bf16",
        MlaKvLayout::Fp8 => "fp8",
        MlaKvLayout::I8 => "i8",
        MlaKvLayout::I8RopeI8 => "i8_i8",
        MlaKvLayout::I4 => "i4",
        MlaKvLayout::I4RopeI8 => "i4_i8",
        MlaKvLayout::I4m => "i4m",
        MlaKvLayout::I4mRopeI8 => "i4m_i8",
    }
}

/// Whether `name` is a non-BMS `ling33_sparse_mla_decode_*` program that uses explicit `_sm170`/`_sm188`
/// card plans on SM120 (matching `export_ling33_core.py:124`).
pub fn is_card_planned_sparse_decode(name: &str) -> bool {
    name.starts_with("ling33_sparse_mla_decode_") && !name.contains("_i4m")
}

/// Selected SM120 card-plan tier (`170` or `188`) for a card with `sm` SMs.
pub const fn selected_sm120_tier(sm: u32) -> u32 {
    if sm >= 188 { 188 } else { 170 }
}

/// Resolved non-dense programs of a Ling-3.3-flash launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPrograms {
    /// Logical program names required by this launch (using base names for SM-planned sparse MLA decode).
    pub names: BTreeSet<String>,
    /// Resolved symbol/object name per card (`[gpu][logical_name] -> physical_symbol_name`),
    /// resolving `<base>` to `<base>_sm170` or `<base>_sm188` when SM120 explicit card binaries exist.
    pub binaries: Vec<BTreeMap<String, String>>,
    /// Maximum scratch bytes across every bound step program on any card.
    pub scratch: usize,
}

/// Exact set of T2 + shared Ling step program base names required by `(cfg, kv_cache, kda_state, gpus, decode_rows)`,
/// matching `family-ling33::programs::names` (`step-programs.md`).
pub fn required(
    cfg: &Ling33Config,
    kv_cache: MlaKvLayout,
    kda_state: KdaState,
    gpus: usize,
    decode_rows: usize,
) -> Vec<String> {
    let kda_prefix = if gpus == 2 { "ling332" } else { "ling33" };
    let ling_prefix = if gpus == 2 { "ling32" } else { "ling3" };
    let s_tag = kda_state.program_suffix();
    let decode = if decode_rows > 64 { 128 } else { 64 };
    let heads = cfg.heads; // MLA layers are whole-owned on both TP1 and TP2 (64 heads).
    let dense_w = cfg.dense_intermediate / gpus;
    let shared_w = cfg.shared_intermediate / gpus;
    let tag = kv_cache_tag(kv_cache);
    let mut names = Vec::new();
    let mut add = |name: String| names.push(name);

    // K1: CSA index producer (m64 or m128 live, plus m4096 prefill).
    add(format!("ling33_index_producer_c_m{decode}{LIVE}"));
    add(format!("ling33_index_producer_c_m{PREFILL_CAPACITY}"));

    // K2 + K5(KDA): KDA fast decode/verify live + compact commit + chunked prefill.
    add(format!("{kda_prefix}_kda_core_m{decode}{s_tag}{LIVE}"));
    add(format!("{kda_prefix}_kda_commit_c_m{decode}{s_tag}"));
    add(format!("{kda_prefix}_kda_core_m{PREFILL_CAPACITY}{s_tag}"));

    // K3: CSA index top-k & expand.
    add(format!("ling33_index_topk_decode_m{decode}{LIVE}"));
    add(format!("ling33_index_topk_prefill_m{PREFILL_CAPACITY}"));
    add("ling33_index_expand".into());
    add(format!("ling33_index_expand{LIVE}"));

    // K4: Pre-absorbed BF16 Q-absorb & fused Gate-UV + Rank-Norm-Pack + Sparse MLA.
    for stem in [
        format!("ling33_mla_q_absorb_bf16_h{heads}"),
        format!("ling33_mla_gate_uv_bf16_h{heads}"),
    ] {
        add(format!("{stem}_decode{LIVE}"));
        add(format!("{stem}_prefill"));
    }
    add(format!("ling33_mla_rank_norm_pack_{tag}"));
    add(format!("ling33_mla_rank_norm_pack_{tag}{LIVE}"));
    add(format!("ling33_sparse_mla_prefill_h{heads}_{tag}_m{PREFILL_CAPACITY}"));
    if kv_cache.is_bms() {
        // BMS sparse MLA decode stays exact-row (no `_live` twin) and adds BMS seal/open-write programs.
        add(format!("ling33_sparse_mla_decode_h{heads}_{tag}_m{decode}"));
        add(format!("ling33_mla_bms_open_write_{tag}"));
        add(format!("ling33_mla_bms_seal_{tag}"));
        add(format!("ling33_mla_bms_seal_from_{tag}"));
    } else {
        add(format!("ling33_sparse_mla_decode_h{heads}_{tag}_m{decode}{LIVE}"));
    }

    // K5(Norm): Fused Add+RMSNorm (H=4096, eps=1e-6).
    add("ling33_add_rmsnorm_h4096".into());
    add(format!("ling33_add_rmsnorm_h4096{LIVE}"));

    // Shared Ling router, expert input quantizer, and FFN SwiGLU / post-SiLU clamp10 split programs.
    add(format!("{ling_prefix}_bf16_projection_k{}_n{}_f32_comp", cfg.hidden, cfg.experts));
    add(format!("{ling_prefix}_bf16_projection_k{}_n{}_f32_comp{LIVE}", cfg.hidden, cfg.experts));
    add(format!("{ling_prefix}_expert_input_quant"));
    add(format!("{ling_prefix}_post_silu_split_w{shared_w}_c10"));
    add(format!("{ling_prefix}_post_silu_split_w{shared_w}_c10{LIVE}"));
    add(format!("{ling_prefix}_swiglu_split_i{dense_w}"));
    add(format!("{ling_prefix}_swiglu_split_i{dense_w}{LIVE}"));
    add(format!("{ling_prefix}_swiglu_split_i{shared_w}"));
    add(format!("{ling_prefix}_swiglu_split_i{shared_w}{LIVE}"));

    names
}

impl StepPrograms {
    /// Resolve every step program from `PROGRAMS.json` for `sms` (one SM count per coordinator card).
    pub fn resolve(
        cfg: &Ling33Config,
        kv_cache: MlaKvLayout,
        kda_state: KdaState,
        manifest: &Value,
        sms: &[u32],
        decode_rows: usize,
    ) -> Result<Self> {
        Self::resolve_with(cfg, kv_cache, kda_state, manifest, sms, decode_rows, Twins::Listed)
    }

    pub fn resolve_with(
        cfg: &Ling33Config,
        kv_cache: MlaKvLayout,
        kda_state: KdaState,
        manifest: &Value,
        sms: &[u32],
        decode_rows: usize,
        twins: Twins,
    ) -> Result<Self> {
        ensure!(
            matches!(sms.len(), 1 | 2) && (1..=128).contains(&decode_rows),
            "Ling-3.3-flash runs on 1 or 2 cards and 1..=128 decode rows"
        );
        super::cache::check_record(kv_cache, decode_rows)?;
        let wanted = required(cfg, kv_cache, kda_state, sms.len(), decode_rows);
        let mut out = Self {
            names: BTreeSet::new(),
            binaries: Vec::with_capacity(sms.len()),
            scratch: 0,
        };
        for &sm in sms {
            ensure!(sm > 0, "Ling-3.3-flash card SM count must be positive");
            let mut selected = manifest.clone();
            select_card_plans(&mut selected, sm)?;
            let mut installed = entries_by_logical_name(&selected, sm)?;
            let shown = |name: &str| match twins {
                Twins::Listed => name.to_owned(),
                Twins::Planned => name.strip_suffix(LIVE).unwrap_or(name).to_owned(),
            };
            if twins == Twins::Planned {
                let planned: Vec<_> = installed
                    .iter()
                    .filter(|(name, _)| !name.ends_with(LIVE))
                    .map(|(name, (sym, bytes))| {
                        let live_sym = if let Some((base, tier)) = split_sm_suffix(sym) {
                            format!("{base}{LIVE}_sm{tier}")
                        } else {
                            format!("{sym}{LIVE}")
                        };
                        (format!("{name}{LIVE}"), (live_sym, *bytes))
                    })
                    .collect();
                for (k, v) in planned {
                    installed.entry(k).or_insert(v);
                }
            }
            let mut card_binaries = BTreeMap::new();
            let mut missing = BTreeSet::new();
            for name in &wanted {
                match installed.get(name.as_str()) {
                    Some((symbol, bytes)) => {
                        out.names.insert(name.clone());
                        card_binaries.insert(name.clone(), symbol.clone());
                        out.scratch = out.scratch.max(*bytes);
                    }
                    None => {
                        missing.insert(shown(name));
                    }
                }
            }
            ensure!(
                missing.is_empty(),
                "this build lacks programs Ling-3.3-flash needs on {} card(s) (sm={sm}); missing: {}",
                sms.len(),
                missing.into_iter().collect::<Vec<_>>().join(", ")
            );
            out.binaries.push(card_binaries);
        }
        Ok(out)
    }
}

fn split_sm_suffix(name: &str) -> Option<(&str, u32)> {
    for (suffix, sm) in [("_sm170", 170u32), ("_sm188", 188u32)] {
        if let Some(base) = name.strip_suffix(suffix) {
            return Some((base, sm));
        }
    }
    None
}

fn program_scratch(name: &str, program: &Value) -> Result<usize> {
    if let Some(scratch) = program.get("scratch_bytes") {
        if let Some(bytes) = scratch.as_u64() {
            return bytes.try_into().with_context(|| format!("{name}: scratch_bytes overflow {bytes}"));
        }
        if let Some(bytes) = scratch.get("scratch").and_then(Value::as_u64) {
            return bytes.try_into().with_context(|| format!("{name}: scratch_bytes.scratch overflow {bytes}"));
        }
    }
    match &program["scratch_bytes_at_capacity"]["scratch"] {
        Value::Null => Ok(0),
        bytes => bytes
            .as_u64()
            .and_then(|bytes| bytes.try_into().ok())
            .with_context(|| format!("{name}: invalid scratch size {bytes}")),
    }
}

/// Build `logical_name -> (resolved_symbol_name, scratch_bytes)` for card SM count `sm`.
///
/// Supports both:
/// 1. Packed CuteAFD `PROGRAMS.json` entries (base name + `card_plans: [{sm_count: 170, label: "..._sm170"}, {sm_count: 188, label: "..._sm188"}]`),
/// 2. Explicit T2 `export_ling33_core.py` entries (`name: "<base>_sm170"`, `base_program: "<base>"`, `card_sm_count: 170`).
/// When explicit `_sm170`/`_sm188` binaries exist for a non-BMS sparse MLA decode base program, both tiers
/// must be present (fail-closed One-SM120-Build contract) and the card's tier is bound under `<base>`.
fn entries_by_logical_name(manifest: &Value, sm: u32) -> Result<BTreeMap<String, (String, usize)>> {
    let programs = manifest["programs"].as_array().context("PROGRAMS.json has no programs")?;
    let tier = selected_sm120_tier(sm);
    let mut out = BTreeMap::<String, (String, usize)>::new();
    let mut explicit_plans = BTreeMap::<String, BTreeMap<u32, (String, usize)>>::new();

    for program in programs {
        let name = program["name"]
            .as_str()
            .context("PROGRAMS.json has a program without a name")?;
        let bytes = program_scratch(name, program)?;

        // Case 1: explicit `_sm170`/`_sm188` entry (with optional `base_program` / `card_sm_count`).
        let explicit_tier = program
            .get("card_sm_count")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| split_sm_suffix(name).map(|(_, s)| s));
        let explicit_base = program
            .get("base_program")
            .and_then(Value::as_str)
            .or_else(|| split_sm_suffix(name).map(|(b, _)| b));
        if let (Some(base), Some(card_sm)) = (explicit_base, explicit_tier) {
            if is_card_planned_sparse_decode(base) && name != base {
                ensure!(
                    matches!(card_sm, 170 | 188),
                    "{name}: unexpected SM120 card_sm_count {card_sm} for {base}"
                );
                ensure!(
                    explicit_plans
                        .entry(base.to_owned())
                        .or_default()
                        .insert(card_sm, (name.to_owned(), bytes))
                        .is_none(),
                    "{base}: duplicate SM120 card plan for sm={card_sm}"
                );
                continue;
            }
        }

        // Case 2: base entry carrying `card_plans` (already narrowed by `select_card_plans`).
        let resolved_symbol = program
            .get("card_plans")
            .and_then(Value::as_array)
            .and_then(|plans| {
                plans
                    .iter()
                    .find(|p| p["sm_count"].as_u64() == Some(u64::from(tier)))
                    .and_then(|p| p["label"].as_str())
            })
            .unwrap_or(name)
            .to_owned();
        out.insert(name.to_owned(), (resolved_symbol, bytes));
    }

    for (base, plans) in explicit_plans {
        ensure!(
            plans.contains_key(&170) && plans.contains_key(&188),
            "{base}: SM120 non-BMS sparse MLA decode requires both _sm170 and _sm188 card plans (found {:?})",
            plans.keys().collect::<Vec<_>>()
        );
        let chosen = plans
            .get(&tier)
            .cloned()
            .with_context(|| format!("{base}: missing card plan for sm={tier}"))?;
        out.insert(base, chosen);
    }

    Ok(out)
}

/// Build a test `PROGRAMS.json` containing every Ling-3.3 step program for `(gpus, kv_cache, kda_state, decode_rows)`,
/// emitting realistic SM120 `card_plans` (`_sm170` and `_sm188`) on non-BMS `ling33_sparse_mla_decode_*`.
#[cfg(any(test, feature = "test-support"))]
pub fn manifest(
    cfg: &Ling33Config,
    kv_cache: MlaKvLayout,
    kda_state: KdaState,
    gpus: usize,
    decode_rows: usize,
    scratch: impl Fn(&str) -> usize,
) -> Value {
    let programs = required(cfg, kv_cache, kda_state, gpus, decode_rows)
        .into_iter()
        .map(|name| {
            let bytes = scratch(&name);
            let mut entry = if bytes == 0 {
                serde_json::json!({ "name": name })
            } else {
                serde_json::json!({
                    "name": name,
                    "scratch_bytes_at_capacity": { "scratch": bytes }
                })
            };
            if is_card_planned_sparse_decode(&name) {
                let s170 = scratch(&format!("{name}_sm170")).max(bytes);
                let s188 = scratch(&format!("{name}_sm188")).max(bytes);
                entry["card_plans"] = serde_json::json!([
                    {
                        "sm_count": 170,
                        "label": format!("{name}_sm170"),
                        "geometry": { "family": "ling33", "sm_count": 170 },
                        "scratch_bytes_at_capacity": { "scratch": s170 }
                    },
                    {
                        "sm_count": 188,
                        "label": format!("{name}_sm188"),
                        "geometry": { "family": "ling33", "sm_count": 188 },
                        "scratch_bytes_at_capacity": { "scratch": s188 }
                    }
                ]);
            }
            entry
        })
        .collect::<Vec<_>>();
    serde_json::json!({ "programs": programs })
}
