//! The attention, indexer and loop programs a launch runs, by their names in `PROGRAMS.json`, and the scratch they
//! share. The engine binds [`StepPrograms::names`], the planner charges [`StepPrograms::scratch`]; no size of a
//! program is written down here.
//!
//! The encoded matrices and the experts have packages of their own.
use super::GlmLoopConfig;
use anyhow::{ensure, Context, Result};
use cuteafd_core::coordinator_programs::select_card_plans;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// A decode step runs in a row bucket, eagerly or in a graph: its programs take the bucket and read the rows that count from
/// the card. They are the plain programs' twins.
pub const LIVE: &str = "_live";

/// What a launch is opened for. Only a plan may do without the [`LIVE`] programs: the lists that placement is planned from
/// leave them out on purpose. A server binds them, so it always needs them all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose { Plan, Serve }

/// Where the [`LIVE`] programs of a launch come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Twins {
    /// Each one is in the list, or the launch is refused.
    Listed,
    /// The list has none of them. Each takes the place in the plan that its plain twin has, with the same scratch.
    Planned,
}

/// The names in `manifest` that `select` picks.
pub(super) fn lists(manifest: &Value, select: impl Fn(&str) -> bool) -> bool {
    manifest["programs"].as_array().is_some_and(|all| all.iter().any(|program| program["name"].as_str().is_some_and(&select)))
}

/// Row capacity of the prefill programs.
pub const PREFILL_CAPACITY: usize = 4096;

/// One required program. A split partial is exported with one split count, which its name ends with.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Name {
    Exact(String),
    Partial { stem: String, kv: &'static str, capacity: usize },
}

impl std::fmt::Display for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exact(name) => f.write_str(name),
            Self::Partial { stem, kv, capacity } => write!(f, "{stem}_s<splits>{kv}_m{capacity}{LIVE}"),
        }
    }
}

impl Name {
    /// The split count of `name` if it is this partial.
    fn splits(&self, name: &str) -> Option<usize> {
        let Self::Partial { stem, kv, capacity } = self else { return None };
        name.strip_prefix(stem.as_str())?.strip_prefix("_s")?.strip_suffix(&format!("{kv}_m{capacity}{LIVE}"))?.parse().ok()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepPrograms {
    pub names: BTreeSet<String>,
    /// The most scratch one launch takes on any card. Launches run one after the other on one stream.
    pub scratch: usize,
    /// How many parts a row's selection is attended in on two cards. Every decode step must use the same count, so a
    /// build has exactly one.
    pub splits: Option<usize>,
}

/// Every program of a launch. The names are GLM-5.3's under the family's own prefix; programs that read or write the
/// latent records of `cfg.kv_cache` carry its tag, as everywhere.
fn required(cfg: &GlmLoopConfig, gpus: usize, decode_rows: usize) -> Vec<Name> {
    // Programs over a card's share of the heads and of the FFN.
    let share = if gpus == 2 { "glm54_tp2" } else { "glm54" };
    let kv = cfg.kv_cache.fp8_base_program_suffix(true);
    let mut names = Vec::new();
    let mut add = |name: String| names.push(Name::Exact(name));
    // Prefill and decode.
    for live in ["", LIVE] {
        for name in ["mrope_rows", "loop_boundary", "loop_indices", "norm", "expert_input_quant"] { add(format!("glm54_{name}{live}")); }
        for width in [cfg.dense_intermediate, cfg.moe_intermediate * cfg.shared_experts] {
            add(format!("{share}_stage_swiglu_i{}{live}", width / gpus));
        }
    }
    // One size for every decode step of a deployment: plain and speculative decoding must give the same bits, so a step's
    // rows choose no program.
    let decode = if decode_rows > 64 { 128 } else { 64 };
    add("glm54_router_scores".into());
    add(format!("glm54_router_scores{}{LIVE}", if decode == 128 { "_m128" } else { "" }));
    for (mode, capacity) in [("decode", decode), ("prefill", PREFILL_CAPACITY)] {
        let live = if mode == "decode" { LIVE } else { "" };
        // On two cards a decode step's queries go to both, so each card writes its heads into the combined rows.
        let combined = if gpus == 2 && mode == "decode" { "_context" } else { "" };
        // The programs that write or read BMS records have no such twin.
        let records = if cfg.kv_cache.is_bms() { "" } else { live };
        add(format!("{share}_stage_rank_pack{kv}_m{capacity}{records}"));
        for stage in ["query_rope", "absorb_bf16"] { add(format!("{share}_stage_{stage}{combined}_m{capacity}{live}")); }
        add(format!("{share}_stage_values_bf16_m{capacity}{live}"));
        add(format!("glm54_stage_index_post_m{capacity}{live}"));
        if gpus == 1 || mode == "prefill" {
            // Two cards gather a unit's history on both, and then each runs its heads over all of it.
            add(format!("glm54_index_topk_{mode}_m{capacity}{live}"));
            for bank in ["", "_loop"] { add(format!("{share}{bank}_sparse_mla_{mode}{kv}_m{capacity}{records}")); }
        } else {
            add(format!("glm54_scored_index_topk_decode_m{capacity}{live}"));
        }
    }
    if let Some(owner) = cuteafd_core::MlaSealOwner::new(cfg.kv_cache, true) {
        for name in owner.names("glm54", cuteafd_core::MlaBmsNames::Kv { mixed: false }) { add(name); }
    }
    if gpus == 2 {
        for name in ["dsa_candidate_merge", "lse_combine2"] { add(format!("glm54_{name}{LIVE}")); }
        add("glm54_paged_staging_gather_index".into());
        add(format!("glm54_paged_staging_gather_kv{kv}"));
        for bank in ["", "_loop"] {
            for head in [0, cfg.heads / 2] {
                names.push(Name::Partial { stem: format!("glm54{bank}_sparse_mla_partial_h{head}"), kv, capacity: decode });
            }
        }
    }
    names
}

impl StepPrograms {
    /// `manifest` is `PROGRAMS.json`; `sms` the SM count of each card, whose variants of a program differ in scratch.
    pub fn resolve(cfg: &GlmLoopConfig, manifest: &Value, sms: &[u32], decode_rows: usize) -> Result<Self> {
        Self::resolve_with(cfg, manifest, sms, decode_rows, Twins::Listed)
    }

    /// The names are those of a server's programs, whichever `twins` says.
    pub fn resolve_with(cfg: &GlmLoopConfig, manifest: &Value, sms: &[u32], decode_rows: usize, twins: Twins) -> Result<Self> {
        ensure!(matches!(sms.len(), 1 | 2) && (1..=128).contains(&decode_rows), "GLM-5.4 runs on 1 or 2 cards and up to 128 decode rows");
        ensure!(!cfg.kv_cache.is_bms() || sms.len() == 1,
            "GLM-5.4 does not run {} KV on two RTX cards yet (#1239); use one card, or fp8, bf16 or i8 KV", cfg.kv_cache);
        ensure!(!cfg.kv_cache.is_bms() || decode_rows <= 64, "{} pages take at most 64 decode rows, not {decode_rows}", cfg.kv_cache);
        let required = required(cfg, sms.len(), decode_rows);
        let mut out = Self { names: BTreeSet::new(), scratch: 0, splits: None };
        for &sm in sms {
            let mut selected = manifest.clone();
            select_card_plans(&mut selected, sm)?;
            let mut installed = scratch_by_name(&selected)?;
            // What a message calls a program: the one that would have to be in the list.
            let shown = |name: &str| match twins { Twins::Listed => name, Twins::Planned => name.strip_suffix(LIVE).unwrap_or(name) }.to_owned();
            if twins == Twins::Planned {
                let planned: Vec<_> = installed.iter().map(|(name, &bytes)| (format!("{name}{LIVE}"), bytes)).collect();
                installed.extend(planned);
            }
            let mut missing = BTreeSet::new();
            for name in &required {
                let found = match name {
                    Name::Exact(name) => installed.get_key_value(name.as_str()),
                    Name::Partial { .. } => {
                        let found: Vec<_> = installed.iter().filter_map(|(at, bytes)| Some((name.splits(at)?, at, bytes))).collect();
                        ensure!(found.len() < 2, "this build has {} with more than one split count: {}", shown(&name.to_string()),
                            found.iter().map(|(_, at, _)| shown(at)).collect::<Vec<_>>().join(", "));
                        if let Some(&(splits, at, _)) = found.first() {
                            let first = *out.splits.get_or_insert(splits);
                            ensure!(first == splits, "{} splits a row in {splits}, the other partials of this build in {first}", shown(at));
                        }
                        found.first().map(|&(_, at, bytes)| (at, bytes))
                    }
                };
                match found {
                    Some((name, bytes)) => {
                        out.names.insert(name.clone());
                        out.scratch = out.scratch.max(*bytes);
                    }
                    None => { missing.insert(shown(&name.to_string())); }
                }
            }
            ensure!(missing.is_empty(), "this build has not all programs GLM-5.4 needs on {} card(s); missing: {}",
                sms.len(), missing.into_iter().collect::<Vec<_>>().join(", "));
        }
        Ok(out)
    }
}

/// Every program's scratch at its row capacity. A program without a scratch operand takes none.
fn scratch_by_name(manifest: &Value) -> Result<BTreeMap<String, usize>> {
    manifest["programs"].as_array().context("PROGRAMS.json has no programs")?.iter().map(|program| {
        let name = program["name"].as_str().context("PROGRAMS.json has a program without a name")?;
        let bytes = match &program["scratch_bytes_at_capacity"]["scratch"] {
            Value::Null => 0,
            bytes => bytes.as_u64().and_then(|bytes| bytes.try_into().ok())
                .with_context(|| format!("{name}: invalid scratch size {bytes}"))?,
        };
        Ok((name.to_owned(), bytes))
    }).collect()
}

/// A `PROGRAMS.json` with every program of a launch, each with the scratch `scratch` gives it.
#[cfg(any(test, feature = "test-support"))]
pub fn manifest(cfg: &GlmLoopConfig, gpus: usize, decode_rows: usize, scratch: impl Fn(&str) -> usize) -> Value {
    let programs = required(cfg, gpus, decode_rows).iter().map(|name| {
        let name = name.to_string().replace("<splits>", "12");
        match scratch(&name) {
            0 => serde_json::json!({"name": name}),
            bytes => serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": bytes}}),
        }
    }).collect::<Vec<_>>();
    serde_json::json!({"programs": programs})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&crate::families::glm54::testing::config()).unwrap() }

    #[test]
    fn the_largest_scratch_of_the_programs_that_run_counts() {
        let cfg = cfg();
        for (gpus, rows, largest) in [(1, 64, "glm54_loop_sparse_mla_decode_m64_live"), (1, 128, "glm54_sparse_mla_decode_m128_live"),
            (2, 64, "glm54_loop_sparse_mla_partial_h32_s12_m64_live"), (2, 128, "glm54_tp2_loop_sparse_mla_prefill_m4096")] {
            let mut programs = manifest(&cfg, gpus, rows, |name| if name == largest { 9 << 20 } else { 1 << 20 });
            // A program that this launch does not run does not count.
            programs["programs"].as_array_mut().unwrap()
                .push(serde_json::json!({"name": "glm_sparse_mla_decode_m64", "scratch_bytes_at_capacity": {"scratch": 1u64 << 40}}));
            let found = StepPrograms::resolve(&cfg, &programs, &vec![188; gpus], rows).unwrap();
            assert_eq!(found.scratch, 9 << 20, "{largest}");
            assert!(found.names.contains(largest) && !found.names.contains("glm_sparse_mla_decode_m64"));
            assert_eq!(found.splits, (gpus == 2).then_some(12));
            // Every decode step runs in the one size of the deployment.
            assert!(!found.names.iter().any(|name| name.ends_with(if rows == 64 { "_m128_live" } else { "_m64_live" })), "{:?}", found.names);
        }
    }

    #[test]
    fn every_record_format_has_programs_of_its_own() {
        use cuteafd_core::MlaKvLayout::*;
        for (record, tag) in [(Fp8, ""), (Bf16, "_kvbf16"), (I8, "_kvi8"), (I4m, "_kvi4m")] {
            let cfg = cfg().with_kv_cache(record);
            let names: Vec<_> = required(&cfg, 2, 64).iter().map(Name::to_string).collect();
            // The partials of two cards are the same with BMS records; whoever plans them refuses that.
            let live = if record == I4m { "" } else { LIVE };
            for name in [&*format!("glm54_tp2_stage_rank_pack@_m64{live}"), "glm54_tp2_loop_sparse_mla_prefill@_m4096",
                "glm54_loop_sparse_mla_partial_h32_s<splits>@_m64_live", "glm54_paged_staging_gather_kv@"] {
                assert!(names.contains(&name.replace('@', tag)), "{record}: {name} not in {names:?}");
            }
            assert_eq!(names.iter().any(|name| name.contains("_bms_")), record == I4m);
        }
        let wide = cfg().with_kv_cache(I4m);
        let error = StepPrograms::resolve(&wide, &manifest(&wide, 1, 64, |_| 0), &[188], 128).unwrap_err().to_string();
        assert!(error.contains("at most 64 decode rows"), "{error}");
        let error = StepPrograms::resolve(&wide, &manifest(&wide, 2, 64, |_| 0), &[188; 2], 64).unwrap_err().to_string();
        assert!(error.contains("does not run i4m KV on two RTX cards"), "{error}");
    }

    #[test]
    fn refuses_missing_programs_and_two_split_counts_by_name() {
        let cfg = cfg();
        for gpus in [1, 2] {
            let full = manifest(&cfg, gpus, 64, |_| 0);
            for at in 0..full["programs"].as_array().unwrap().len() {
                let mut without = full.clone();
                let gone = without["programs"].as_array_mut().unwrap().remove(at)["name"].as_str().unwrap().replace("_s12", "_s<splits>");
                let error = StepPrograms::resolve(&cfg, &without, &vec![188; gpus], 64).unwrap_err().to_string();
                assert!(error.contains(&gone), "{gone}: {error}");
            }
            assert!(StepPrograms::resolve(&cfg, &full, &vec![188; gpus], 128).unwrap_err().to_string().contains("_m128"));
        }
        let mut both = manifest(&cfg, 2, 64, |_| 0);
        both["programs"].as_array_mut().unwrap().push(serde_json::json!({"name": "glm54_sparse_mla_partial_h0_s17_m64_live"}));
        assert!(StepPrograms::resolve(&cfg, &both, &[188; 2], 64).unwrap_err().to_string().contains("more than one split count"));
        let mut mixed = manifest(&cfg, 2, 64, |_| 0);
        for program in mixed["programs"].as_array_mut().unwrap() {
            if program["name"] == "glm54_loop_sparse_mla_partial_h0_s12_m64_live" { program["name"] = "glm54_loop_sparse_mla_partial_h0_s17_m64_live".into(); }
        }
        assert!(StepPrograms::resolve(&cfg, &mixed, &[188; 2], 64).unwrap_err().to_string().contains("in 17"));
    }
}
