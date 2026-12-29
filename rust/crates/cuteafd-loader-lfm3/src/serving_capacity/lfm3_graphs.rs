//! LFM3 decode-graph selection and reserve, shared by the planner and startup.
use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketReason, serving_capacity::decode_graph_buckets::BucketsMode};
use crate::{families::lfm3::cache::KvFormats, families::lfm3::programs};
use cuteafd_loader_placement::{placement::graph_reserve, placement::graph_reserve::Error, placement::graph_reserve::GraphFamily, placement::graph_reserve::Resolved, placement::graph_reserve::WorkingSet};
use cuteafd_loader_placement::placement::inventory::ProgramEntry;
use cuteafd_loader_placement::placement::planner::Refusal;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};

const MIB: u64 = 1 << 20;

// B15 shared role (#11186), and the native-context TP2 whole-step census,
// strict graph/eager parity and matched speed pair (#11209/#11213/#11223).
const SNAPSHOT: &str = "cfe4b5eabe33e828256f760f72c0af600ceff0ad";
const CONFIG_SHA: &str = "5185e01ebcdc0133a8ae3ad96a0eb429a4db6dcc1e9d30a2c85a89d96acefb25";
const PROGRAMS_SHA: &str = "d07ecf3b3bdb743133b52bfd2635e00e336c072abef5e20ab4a6b14a023c6330";
const MEASURED_TP2_FFN_SCRATCH_BYTES: u64 = 30_800_896;
const PREFILL_ROWS: u64 = 4096;
const MEASURED_DECODE_ROWS: usize = 64;
const CONTEXT: u64 = 262_144;

/// Padded-graph working sets from the 32K and native-context RTX SM120 census.
pub fn working_set(ranks: usize, rank: usize) -> Option<WorkingSet> {
    match (ranks, rank) {
        // TP1 censused monolithic `Target` + `Head` graphs across 4 row buckets `[1, 4, 16, 64]`;
        // it now captures one whole decode step per geometry. Re-census pending.
        (1, 0) => Some(WorkingSet {
            w1: 18 * MIB,
            step_growth: 4 * MIB,
            capture_growth: 4 * MIB,
        }),
        // TP2 censused rank-local `Operator(layer)` + `Ffn(layer)` + `Head` graphs; it now
        // captures one paired whole step per geometry and starting parity. Re-census
        // pending: a pair the bank cannot admit runs both ranks eager.
        (2, 0 | 1) => Some(WorkingSet {
            w1: 30 * MIB,
            step_growth: 8 * MIB,
            capture_growth: 2 * MIB,
        }),
        _ => None,
    }
}

/// Resolve LFM3's decode-graph reserve policy for `rank` of `ranks` GPUs.
/// `decode_graphs = false` returns `graph_reserve::disabled(rank)` (0 bytes).
/// With `decode_graphs = true`, this never returns 0 unless the operator
/// explicitly sets `CUTEAFD_GPU_GRAPH_RESERVE=0`.
pub fn policy(ranks: usize, rank: usize, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs {
        return Ok(graph_reserve::disabled(rank));
    }
    match working_set(ranks, rank) {
        Some(ws) => graph_reserve::current_working_set(rank, ws),
        None => graph_reserve::current_envelope(GraphFamily::Lfm3, ranks, rank),
    }
}

fn live_working_set(rank: usize) -> WorkingSet {
    let growth = [6, 4][rank] * MIB;
    WorkingSet { w1: 110 * MIB, step_growth: growth, capture_growth: growth }
}

pub struct Launch {
    pub requested: BucketsMode,
    pub decode_graphs: bool,
    pub ranks: usize,
    pub formats: KvFormats,
    pub context: u64,
    pub prefill_rows: u64,
    pub decode_rows: usize,
    pub pool_tokens: Option<u64>,
    pub peer_host_hooks: bool,
    /// The one card also runs the DFlash2 drafter: its steps tap and record, and one request alone runs steps of up
    /// to a block of rows.
    pub drafter: bool,
}

/// TP1 with the drafter: each step graph also holds the five tap copies, and the single-request steps of 4 and 16
/// rows are captured at start beside the 22 of the target alone (24 graphs at `DECODE_ROWS <= 64`; plus 7 stride
/// graphs at 128 rows = 31 graphs at `DECODE_ROWS > 64`, censused on RTX PRO 6000 SM120 at `W1 = 26 MiB`,
/// `max_step_delta = 2 MiB`, 0 late captures).
fn drafter_working_set(decode_rows: usize) -> WorkingSet {
    let w1 = if decode_rows > MEASURED_DECODE_ROWS { 26 * MIB } else { 22 * MIB };
    WorkingSet { w1, step_growth: 4 * MIB, capture_growth: 4 * MIB }
}

pub struct Selection {
    pub reserves: Vec<Resolved>,
    pub live_programs: Vec<String>,
}

impl Selection {
    pub fn live(&self) -> bool {
        !self.live_programs.is_empty()
    }

    /// Auto retries with padded graphs on a capacity refusal or short pool.
    /// The caller rebuilds admission inputs that depend on the selection.
    pub fn solve<T>(
        self,
        launch: &Launch,
        mut solve: impl FnMut(&Self) -> Result<(u64, T)>,
    ) -> Result<(Self, T)> {
        let auto_live = self.live() && launch.requested == BucketsMode::Auto;
        match solve(&self) {
            Ok((pool, plan)) if !self.live() || pool >= launch.context => return Ok((self, plan)),
            Ok(_) if !auto_live => anyhow::bail!("LFM3 live decode requires a KV pool for the measured context"),
            Err(error) if !auto_live || !capacity_refusal(&error) => return Err(error),
            _ => {}
        }
        let padded = padded(launch)?;
        let (_, plan) = solve(&padded)?;
        Ok((padded, plan))
    }
}

fn capacity_refusal(error: &anyhow::Error) -> bool {
    // The planner emits FullContextShortfall for a memory-derived pool floor
    // or a typed capacity limit. PoolBelowContext describes an invalid pin.
    matches!(
        error.downcast_ref::<Refusal>(),
        Some(Refusal::Capacity { .. } | Refusal::PoolExceedsMemoryBound { .. }
            | Refusal::FullContextShortfall { .. })
    )
}

fn shape_reason(launch: &Launch) -> Option<BucketReason> {
    if launch.requested == BucketsMode::Off {
        Some(BucketReason::ExplicitOff)
    } else if !launch.decode_graphs {
        Some(BucketReason::GraphsDisabled)
    } else if launch.ranks != 2
        || launch.formats != KvFormats::default()
        || launch.context != CONTEXT
        || launch.prefill_rows != PREFILL_ROWS
        || launch.decode_rows != MEASURED_DECODE_ROWS
        || launch.pool_tokens.is_some_and(|tokens| tokens > 0 && tokens < CONTEXT)
        || launch.peer_host_hooks
    {
        Some(BucketReason::UnsupportedShape)
    } else {
        None
    }
}

fn measured_checkpoint(snapshot: &Path) -> Result<bool> {
    if snapshot.file_name().and_then(|name| name.to_str()) != Some(SNAPSHOT) {
        return Ok(false);
    }
    let config = std::fs::read(snapshot.join("config.json"))?;
    Ok(format!("{:x}", Sha256::digest(config)) == CONFIG_SHA)
}

/// `by_geometry` (explicit `on`) admits kernels other than the measured objects: the capacities and the twin
/// contracts below still bind the geometry the reserve was measured at.
fn measured_programs(
    manifest: &Value,
    formats: KvFormats,
    by_geometry: bool,
) -> Result<(Option<BucketReason>, Vec<String>)> {
    if manifest["capability"] != serde_json::json!([12, 0]) {
        return Ok((Some(BucketReason::UnsupportedShape), Vec::new()));
    }
    // shape_reason fixes the launch at 64 rows. LFM3 exports every program
    // at max(prefill, decode), so a wider head limit in the same 4096-row
    // bank does not change the captured geometry or its scratch contract.
    let (rows, heads) = programs::capacities(&manifest["families"]["lfm3"])?;
    if rows != PREFILL_ROWS as usize || heads < MEASURED_DECODE_ROWS {
        return Ok((Some(BucketReason::UnsupportedShape), Vec::new()));
    }
    let names = programs::RankPrograms::<String>::names(2, formats, PREFILL_ROWS as usize)?;
    let exact = names.fields();
    let live: Vec<_> = exact.iter()
        .filter(|name| name.as_str() != programs::ROPE_TABLES)
        .map(|name| cuteafd_ffi::live_program_name(name))
        .collect();
    let mut entries = BTreeMap::new();
    for entry in manifest["programs"].as_array().context("missing LFM3 program list")? {
        let name = entry["name"].as_str().context("missing LFM3 program name")?;
        ensure!(entries.insert(name, entry).is_none(), "duplicate {name}");
    }
    if live.iter().any(|name| !entries.contains_key(name.as_str())) {
        return Ok((Some(BucketReason::MissingLiveExports), Vec::new()));
    }
    // The measured identity includes exactly the 15 bound ordinary programs
    // and their 14 live twins. Independent programs can share the same role.
    let mut selection: Vec<_> = exact.into_iter().chain(live.iter()).map(String::as_str).collect();
    selection.sort_unstable();
    let mut hash = Sha256::new();
    for name in selection {
        let Some(object) = entries.get(name).and_then(|entry| entry["object_sha256"].as_str()) else {
            return Ok((Some(BucketReason::UnmeasuredSelection), Vec::new()));
        };
        hash.update(name.as_bytes());
        hash.update(b"\0");
        hash.update(object.as_bytes());
        hash.update(b"\n");
    }
    let digest_matched = format!("{:x}", hash.finalize()) == PROGRAMS_SHA;
    if !digest_matched {
        if !by_geometry { return Ok((Some(BucketReason::UnmeasuredSelection), Vec::new())); }
        // Validate every replacement exact program against the measured TP2
        // contracts (ABI, geometry fields, capacity, exact attention scratch)
        // and bound FFN scratch before reusing the measured TP2 graph reserve.
        let inventory = programs::inventory(manifest, 2, formats)?;
        let ffn_scratch = inventory
            .programs
            .scratch
            .iter()
            .find(|(name, _)| name == "lfm3_tp2_ffn")
            .map(|&(_, bytes)| bytes)
            .unwrap_or(0);
        ensure!(
            ffn_scratch <= MEASURED_TP2_FFN_SCRATCH_BYTES
                && inventory.scratch_bytes as u64 <= MEASURED_TP2_FFN_SCRATCH_BYTES,
            "LFM3 live decode replacement kernels exceed measured TP2 scratch bound ({} B > {MEASURED_TP2_FFN_SCRATCH_BYTES} B)",
            inventory.scratch_bytes.max(ffn_scratch as usize)
        );
        tracing::warn!("LFM3 live decode graphs: these kernels differ from the measured ones; using the measured graph reserve");
    }
    for &name in exact.iter().filter(|name| name.as_str() != programs::ROPE_TABLES) {
        let exact = ProgramEntry::from_manifest(entries[name.as_str()])?;
        let twin = ProgramEntry::from_manifest(entries[cuteafd_ffi::live_program_name(name).as_str()])?;
        cuteafd_ffi::validate_live_twin_with_scratch(
            &exact.spec, &twin.spec, &[], programs::live_scratch_rule(name),
        )?;
    }
    Ok((None, live))
}

pub fn select(launch: &Launch, snapshot: &Path, manifest: &Value) -> Result<Selection> {
    let (reason, live_programs) = match shape_reason(launch) {
        Some(reason) => (Some(reason), Vec::new()),
        None if !measured_checkpoint(snapshot)? => (Some(BucketReason::CheckpointMismatch), Vec::new()),
        None => measured_programs(manifest, launch.formats, launch.requested == BucketsMode::On)?,
    };
    if reason.is_none() {
        let reserves = (0..launch.ranks)
            .map(|rank| graph_reserve::current_working_set(rank, live_working_set(rank)))
            .collect::<Result<Vec<_>, _>>()?;
        // An override still applies to the padded policy. Live mode needs the
        // measured soft and hard boundaries on both ranks.
        let expected = (0..launch.ranks)
            .map(|rank| graph_reserve::resolve_working_set(None, None, None, rank, live_working_set(rank)))
            .collect::<Result<Vec<_>, _>>()?;
        if reserves.iter().zip(expected).all(|(got, want)| {
            (got.base_bytes, got.bytes, got.growth_headroom)
                == (want.base_bytes, want.bytes, want.growth_headroom)
        }) {
            return Ok(Selection { reserves, live_programs });
        }
        ensure!(launch.requested != BucketsMode::On, "LFM3 live decode requires the measured TP2 graph reserves");
    }
    if let Some(reason) = reason {
        ensure!(
            launch.requested != BucketsMode::On,
            "LFM3 live decode unavailable: {}",
            reason.detail()
        );
    }
    padded(launch)
}

/// The static sidecar owns a separate TP1 graph cache. Primary graph
/// overrides describe the primary alone, including on a shared device.
pub fn static_sidecar(launch: &Launch) -> Result<Selection> {
    ensure!(launch.ranks == 1 && launch.requested == BucketsMode::Off, "LFM3 sidecar requires padded TP1 graphs");
    let reserve = if !launch.decode_graphs {
        graph_reserve::disabled(0)
    } else {
        let ws = if launch.drafter { drafter_working_set(launch.decode_rows) } else { working_set(1, 0).context("missing TP1 census")? };
        graph_reserve::resolve_working_set(None, None, None, 0, ws)?
    };
    Ok(Selection { reserves: vec![reserve], live_programs: Vec::new() })
}

fn padded(launch: &Launch) -> Result<Selection> {
    let reserves = (0..launch.ranks)
        .map(|rank| {
            if launch.drafter && launch.decode_graphs && launch.ranks == 1 {
                graph_reserve::current_working_set(rank, drafter_working_set(launch.decode_rows))
            } else {
                policy(launch.ranks, rank, launch.decode_graphs)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Selection { reserves, live_programs: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_padded_census_fits_automatic_reserve_without_live_twins() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            // Native context, 4096 workspace rows, 8576 pages. Whole-step
            // captures per rank were 29 on TP1 and 58 on TP2 (both parities).
            for (ranks, charged) in [(1, 24 * MIB), (2, 74 * MIB)] {
                for mode in [BucketsMode::Off, BucketsMode::Auto, BucketsMode::On] {
                    let launch = Launch { ranks, decode_rows: 128, ..measured_launch(mode) };
                    let result = select(&launch, Path::new(""), &Value::Null);
                    if mode == BucketsMode::On {
                        assert!(matches!(shape_reason(&launch), Some(BucketReason::UnsupportedShape)));
                        assert!(result.is_err());
                    } else {
                        let selected = result.unwrap();
                        assert!(!selected.live());
                        assert_eq!(selected.reserves.len(), ranks);
                        assert!(selected.reserves.iter().all(|rank| rank.bytes >= charged));
                    }
                }
            }
        });
    }

    fn measured_launch(requested: BucketsMode) -> Launch {
        Launch {
            requested,
            decode_graphs: true,
            ranks: 2,
            formats: KvFormats::default(),
            context: CONTEXT,
            prefill_rows: PREFILL_ROWS,
            decode_rows: MEASURED_DECODE_ROWS,
            pool_tokens: None,
            peer_host_hooks: false,
            drafter: false,
        }
    }

    #[test]
    fn static_sidecar_ignores_primary_graph_overrides() -> Result<()> {
        // Keep process environment changes out of other tests.
        const CHILD: &str = "CUTEAFD_TEST_LFM3_SIDECAR_GRAPHS";
        if std::env::var_os(CHILD).is_none() {
            let result = std::process::Command::new(std::env::current_exe()?)
                .arg("static_sidecar_ignores_primary_graph_overrides")
                .env(CHILD, "1")
                .env("CUTEAFD_GPU_GRAPH_RESERVE", "2g")
                .env("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA", "64m")
                .env("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP", "32m")
                .output()?;
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(result.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&result.stderr));
            return Ok(());
        }
        let mut launch = Launch { ranks: 1, ..measured_launch(BucketsMode::Off) };
        assert!(select(&launch, Path::new(""), &Value::Null).is_err());
        assert_eq!(static_sidecar(&launch)?.reserves[0].bytes, 122 * MIB);
        launch.drafter = true;
        assert_eq!(static_sidecar(&launch)?.reserves[0].bytes, 126 * MIB);
        launch.decode_rows = 128;
        assert_eq!(static_sidecar(&launch)?.reserves[0].bytes, 130 * MIB);
        launch.decode_graphs = false;
        assert_eq!(static_sidecar(&launch)?.reserves[0].bytes, 0);
        Ok(())
    }

    #[test]
    fn a_drafter_reserves_for_its_wider_single_request_steps_and_changes_nothing_without_it() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            let alone = Launch { ranks: 1, ..measured_launch(BucketsMode::Auto) };
            let drafting = Launch { drafter: true, ..Launch { ranks: 1, ..measured_launch(BucketsMode::Auto) } };
            let drafting_wide = Launch { decode_rows: 128, ..drafting };
            let bytes = |launch: &Launch| select(launch, Path::new(""), &Value::Null).unwrap().reserves[0].bytes;
            assert_eq!(bytes(&alone), policy(1, 0, true).unwrap().bytes, "the target alone keeps its census");
            assert!(bytes(&drafting) >= bytes(&alone) + 4 * MIB, "{} against {}", bytes(&drafting), bytes(&alone));
            assert!(
                bytes(&drafting_wide) >= bytes(&drafting) + 4 * MIB,
                "{} against {}",
                bytes(&drafting_wide),
                bytes(&drafting)
            );
            let off = Launch { decode_graphs: false, ..drafting };
            assert_eq!(bytes(&off), 0, "no graphs, no reserve");
        });
    }

    fn measured_selection() -> Selection {
        Selection {
            reserves: (0..2)
                .map(|rank| graph_reserve::current_working_set(rank, live_working_set(rank)).unwrap())
                .collect(),
            live_programs: vec!["lfm3_tp2_ffn_live".into()],
        }
    }

    #[test]
    fn short_measured_pool_retries_auto_once_and_refuses_explicit_live() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for mode in [BucketsMode::Auto, BucketsMode::On] {
                let launch = measured_launch(mode);
                let mut attempts = Vec::new();
                let plan = measured_selection().solve(&launch, |candidate| {
                    let reserve = candidate.reserves.iter().map(|rank| rank.bytes / MIB).collect::<Vec<_>>();
                    attempts.push((candidate.live(), reserve));
                    let pool = if candidate.live() { 32_768 } else { 65_536 };
                    Ok((pool, pool))
                });
                assert_eq!(attempts[0], (true, vec![218, 214]));
                if mode == BucketsMode::On {
                    assert!(plan.err().expect("explicit live accepted a short pool").to_string().contains("measured context"));
                    assert_eq!(attempts.len(), 1);
                } else {
                    let (chosen, pool) = plan.unwrap();
                    assert!(!chosen.live());
                    assert_eq!(pool, 65_536);
                    assert_eq!(attempts, [(true, vec![218, 214]), (false, vec![130, 130])]);
                }
            }
        });
    }

    #[test]
    fn auto_retries_typed_fit_refusals_once_and_keeps_errors_typed() {
        use cuteafd_loader_placement::{placement::planner::ContextRequirement, placement::planner::Phase};
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            let capacity = Refusal::Capacity {
                budget: "rtx0".into(), phase: Phase::Growth, required: 218, available: 200, owners: vec![],
            };
            let pool = Refusal::PoolExceedsMemoryBound { requested: CONTEXT, bound: 65_536 };
            let shortfall = Refusal::FullContextShortfall {
                context: CONTEXT, requirement: ContextRequirement::DefaultKvMin, tokens: 65_536,
                limiting: Box::new(capacity.clone()),
            };
            for refusal in [capacity, pool, shortfall] {
                for mode in [BucketsMode::Auto, BucketsMode::On] {
                    let mut attempts = Vec::new();
                    let plan = measured_selection().solve(&measured_launch(mode), |candidate| {
                        attempts.push(candidate.live());
                        if candidate.live() {
                            return Err(anyhow::Error::from(refusal.clone()).context("admission"));
                        }
                        assert!(candidate.live_programs.is_empty());
                        assert!(candidate.reserves.iter().all(|rank| rank.bytes == 130 * MIB));
                        Ok((CONTEXT, ()))
                    });
                    if mode == BucketsMode::Auto {
                        assert!(!plan.unwrap().0.live());
                        assert_eq!(attempts, [true, false]);
                    } else {
                        assert_eq!(plan.err().unwrap().downcast_ref::<Refusal>(), Some(&refusal));
                        assert_eq!(attempts, [true]);
                    }
                }
            }

            let mut attempts = Vec::new();
            let result = measured_selection().solve::<()>(&measured_launch(BucketsMode::Auto), |candidate| {
                attempts.push(candidate.live());
                Err(Refusal::PoolExceedsMemoryBound { requested: CONTEXT, bound: 65_536 }.into())
            });
            assert_eq!(attempts, [true, false]);
            assert!(result.err().unwrap().is::<Refusal>());
        });
    }

    #[test]
    fn auto_does_not_retry_invalid_or_unclassified_admission_errors() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            let launch = measured_launch(BucketsMode::Auto);
            let errors: [anyhow::Error; 7] = [
                Refusal::InvalidFact("duplicate owner".into()).into(),
                Refusal::InvalidPin("unsupported layout").into(),
                Refusal::PoolBelowContext { tokens: 32_768, context: CONTEXT }.into(),
                Refusal::MisalignedPool { tokens: 65_535, page_rows: 64 }.into(),
                Refusal::Reconciliation(vec![]).into(),
                Refusal::MissingExport {
                    export: "lfm3_tp2_ffn_live".into(), geometry: "TP2".into(),
                    context: CONTEXT, detail: "absent".into(),
                }.into(),
                anyhow::anyhow!("out of memory"),
            ];
            for expected in errors {
                let message = expected.to_string();
                let mut error = Some(expected);
                let result = measured_selection().solve::<()>(&launch, |candidate| {
                    assert!(candidate.live());
                    Err(error.take().expect("invalid admission was retried"))
                });
                assert_eq!(result.err().unwrap().to_string(), message);
            }
        });
    }

    #[test]
    fn live_tp2_working_sets_keep_their_separate_capture_headroom() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (rank, margin, hard) in [(0, 12, 218), (1, 8, 214)] {
                let measured = live_working_set(rank);
                assert_eq!(measured.w1, 110 * MIB);
                assert_eq!(measured.step_growth, margin * MIB / 2);
                assert_eq!(measured.capture_growth, margin * MIB / 2);
                let resolved = graph_reserve::current_working_set(rank, measured).unwrap();
                assert_eq!(resolved.base_bytes, 206 * MIB);
                assert_eq!(resolved.growth_headroom, Some(margin * MIB));
                assert_eq!(resolved.bytes, hard * MIB);
            }
        });
    }

    #[test]
    fn unmeasured_launches_keep_padded_reserves_or_reject_explicit_live() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            let snapshot = Path::new("unmeasured");
            let manifest = Value::Null;
            let one_rank = Launch { ranks: 1, ..measured_launch(BucketsMode::Auto) };
            let padded = select(&one_rank, snapshot, &manifest).unwrap();
            assert!(!padded.live());
            assert_eq!(padded.reserves[0].bytes, 122 * MIB);

            for mut launch in [
                Launch { ranks: 1, ..measured_launch(BucketsMode::Auto) },
                Launch { decode_graphs: false, ..measured_launch(BucketsMode::Auto) },
                Launch { context: 32_768, ..measured_launch(BucketsMode::Auto) },
                Launch { prefill_rows: 512, ..measured_launch(BucketsMode::Auto) },
                Launch { decode_rows: 32, ..measured_launch(BucketsMode::Auto) },
                Launch { pool_tokens: Some(32_768), ..measured_launch(BucketsMode::Auto) },
                Launch { peer_host_hooks: true, ..measured_launch(BucketsMode::Auto) },
            ] {
                assert!(shape_reason(&launch).is_some());
                launch.requested = BucketsMode::On;
                assert!(select(&launch, snapshot, &manifest).is_err());
            }
            let wrong_checkpoint = measured_launch(BucketsMode::Auto);
            assert!(shape_reason(&wrong_checkpoint).is_none());
            let padded = select(&wrong_checkpoint, snapshot, &manifest).unwrap();
            assert!(!padded.live());
            assert_eq!(padded.reserves.iter().map(|rank| rank.bytes).collect::<Vec<_>>(), [130 * MIB; 2]);
            assert!(select(&measured_launch(BucketsMode::On), snapshot, &manifest).is_err());
        });
    }

    /// Other kernels of the measured geometry keep `auto` padded, and `on` runs them
    /// only when per-program geometry and scratch still satisfy the measured TP2 contract.
    #[test]
    fn explicit_live_admits_other_objects_with_the_measured_geometry() {
        let names = programs::RankPrograms::<String>::names(2, KvFormats::default(), PREFILL_ROWS as usize).unwrap();
        let exact: Vec<String> = names.fields().into_iter().cloned().collect();
        let mut base_manifest = programs::tests::with_live_twins(
            programs::synthetic_fused_manifest(MEASURED_DECODE_ROWS, PREFILL_ROWS as usize),
        );
        for e in base_manifest["programs"].as_array_mut().unwrap() {
            e["object_sha256"] = serde_json::json!("0");
        }
        let select = |manifest: &Value, by_geometry| {
            measured_programs(manifest, KvFormats::default(), by_geometry)
        };
        assert_eq!(select(&base_manifest, false).unwrap(), (Some(BucketReason::UnmeasuredSelection), vec![]));
        let (reason, live) = select(&base_manifest, true).unwrap();
        assert_eq!((reason, live.len()), (None, exact.len() - 1));

        // A wide bank can serve the measured launch, with the same object
        // identity check in auto and the same contract checks in explicit mode.
        base_manifest["families"]["lfm3"]["decode_rows"] = serde_json::json!(63);
        assert_eq!(select(&base_manifest, true).unwrap().0, Some(BucketReason::UnsupportedShape));
        base_manifest["families"]["lfm3"]["decode_rows"] = serde_json::json!(128);
        assert_eq!(select(&base_manifest, false).unwrap().0, Some(BucketReason::UnmeasuredSelection));
        assert_eq!(select(&base_manifest, true).unwrap(), (None, live));

        // Changing a geometry field on BOTH exact and live entries of a pair must still fail closed.
        let mut geom_drift = base_manifest.clone();
        for e in geom_drift["programs"].as_array_mut().unwrap() {
            if matches!(e["name"].as_str(), Some("lfm3_tp2_ffn" | "lfm3_tp2_ffn_live")) {
                e["geometry"]["slice"] = serde_json::json!(7680);
            }
        }
        assert!(select(&geom_drift, true).is_err(), "changing geometry on both sides of a pair must be refused");

        // Increasing scratch on BOTH exact and live entries of a pair must exceed the measured TP2 bound.
        let mut scratch_drift = base_manifest.clone();
        for e in scratch_drift["programs"].as_array_mut().unwrap() {
            if matches!(e["name"].as_str(), Some("lfm3_tp2_ffn" | "lfm3_tp2_ffn_live")) {
                e["scratch_bytes_at_capacity"]["scratch"] = serde_json::json!(MEASURED_TP2_FFN_SCRATCH_BYTES + 1);
            }
        }
        assert!(select(&scratch_drift, true).is_err(), "increasing scratch on both sides of a pair must be refused");

        // A missing twin still refuses, as does one without the live-row contract.
        let mut missing_twin = base_manifest.clone();
        missing_twin["programs"].as_array_mut().unwrap().retain(|e| e["name"] != "lfm3_tp2_ffn_live");
        assert_eq!(select(&missing_twin, true).unwrap().0, Some(BucketReason::MissingLiveExports));
        let mut bad_twin = base_manifest;
        for e in bad_twin["programs"].as_array_mut().unwrap() {
            if e["name"] == "lfm3_tp2_ffn_live" {
                e["pointers"].as_array_mut().unwrap().pop();
            }
        }
        assert!(select(&bad_twin, true).is_err());
    }

    #[test]
    fn measured_working_sets_resolve_soft_and_hard_caps_and_zero_when_off() {
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            // TP1: W1 = 18 MiB, slack = max(20% = 3.6M, 100 MB, 16 MiB) = 100 MB -> ceil2M = 96 MiB
            // soft = 114 MiB, capture headroom = 8 MiB, hard = 122 MiB.
            let tp1 = policy(1, 0, true).unwrap();
            assert_eq!(tp1.source, "working-set reserve");
            assert_eq!(tp1.base_bytes, 114 * MIB);
            assert_eq!(tp1.growth_headroom, Some(8 * MIB));
            assert_eq!(tp1.bytes, 122 * MIB);
            assert_eq!(policy(1, 0, false).unwrap(), graph_reserve::disabled(0));

            // TP2: W1 = 30 MiB, slack = 100 MB -> ceil2M = 96 MiB -> soft = 126 MiB,
            // capture headroom = 4 MiB, hard = 130 MiB.
            for rank in 0..2 {
                let tp2 = policy(2, rank, true).unwrap();
                assert_eq!(tp2.source, "working-set reserve");
                assert_eq!(tp2.base_bytes, 126 * MIB);
                assert_eq!(tp2.growth_headroom, Some(4 * MIB));
                assert_eq!(tp2.bytes, 130 * MIB);
                assert_eq!(policy(2, rank, false).unwrap(), graph_reserve::disabled(rank));
            }
        });
    }
}
