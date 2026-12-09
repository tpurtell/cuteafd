//! G9-only physical entry fence, test-build-only. No allocation/native library
//! opening until the independent launcher grant and sealed B9 receipt, runner,
//! reference, transport and fresh CPU solve have passed.
use super::super::{Panel, g9};
use super::{
    B9, CANONICAL_SHA, DSL_DIR, IMAGE, INPUTS_SHA, MODEL, PIN, PUBLICATION, Role, SNAPSHOT,
    canonical, check_grant, check_snapshot, checked, checked_role, env, path, prefix, readonly,
    static_expert_abi, statvfs,
};
use crate::families::inkling2_mini::{
    bms_host_qualification as contract,
    startup::{Options, prepare_bms_candidate},
};
use crate::shared::prefix::{HostBudget, HostCachePlacementArg, PrefixArgs, Toggle};
use anyhow::{Context, Result, ensure};
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, OpenPageRows, ReuseRule};
use cuteafd_ffi::{NativeLibrary, memory_ledger};
use cuteafd_loader::{
    families::{
        inkling2::bms_plan::SolvedMini,
        inkling2_mini::{
            Inkling2MiniConfig,
            admission::{self, Coordinator, FactsRequest, SelectedWeights},
        },
    },
    placement::{
        CoordinatorCard, ResidentWeights,
        families::inkling2_mini as shared,
        planner::{Location, Operation, PrefillShape},
    },
    plan::{Checkpoint, MediaMode},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path, sync::Arc};

const B9_ROLE_RECEIPT_SHA: &str =
    "d2b2511d846c46b85428c2da79cbd36fed9aee038e2e29b7d225c22be78ef4e8";
const V4_INPUTS_SHA: &str = "7c64d50ce28f0cc78f0e55ec1f95b7b96122086f035c4272553deba8fb7f8794";
// Phase B exact raw payload, plus measured Gate1 worst JSON file/log and a
// bounded file-count allowance for this finite expanded harness. The 24 GB
// floor rounds the exact raw extent up, separately from metadata and blocks.
const RAW_BYTES: u64 = 23_919_251_184;
const DATA_FLOOR: u64 = 24_000_000_000;
const PRIOR_MAX_JSON: u64 = 72_779;
const PRIOR_LOG: u64 = 210_085;
const MAX_JSON_FILES: u64 = 256;
const MAX_TOTAL_FILES: u64 = 512;
const LOG_EXPANSION: u64 = 5;

fn required_scratch(block: u64) -> Result<u64> {
    ensure!(block > 0, "G9 invalid filesystem block size");
    DATA_FLOOR
        .checked_add(PRIOR_MAX_JSON * MAX_JSON_FILES + PRIOR_LOG * LOG_EXPANSION)
        .and_then(|n| n.checked_add(MAX_TOTAL_FILES.checked_mul(block)?))
        .context("G9 scratch extent overflow")
}
fn scratch(output: &Path) -> Result<(u64, u64)> {
    ensure!(
        output.is_absolute()
            && output.parent() == Some(Path::new("/artifacts"))
            && output.file_name().is_some()
            && !output.exists(),
        "G9 fresh direct /artifacts output required"
    );
    let fs = statvfs(Path::new("/artifacts"))?;
    let block = fs.f_frsize as u64;
    let free = (fs.f_bavail as u64)
        .checked_mul(block)
        .context("G9 scratch free overflow")?;
    let required = required_scratch(block)?;
    ensure!(
        free >= required,
        "G9 insufficient output scratch {free}, required {required}"
    );
    Ok((free, required))
}

fn positive_decimal(value: Option<&str>) -> bool {
    value.is_some_and(|s| {
        s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u64>().is_ok_and(|n| n > 0)
    })
}
fn grant(
    physical: Option<&str>,
    source: Option<&str>,
    publication: Option<&str>,
    locks: Option<&str>,
    ordinal: Option<&str>,
    visible_uuid: Option<&str>,
    expected_uuid: Option<&str>,
    observed_uuid: Option<&str>,
    job: Option<&str>,
    binding: Option<&str>,
    receipt: Option<&str>,
) -> Result<()> {
    // Gate1's token must never authorize G9. This distinct token and actual
    // CDI observation are issued only by the later independently reviewed
    // scheduler launcher, not inferred from NVIDIA_VISIBLE_DEVICES.
    ensure!(
        physical == Some("granted"),
        "explicit Mini G9 physical grant required"
    );
    check_grant(
        physical,
        source,
        publication,
        locks,
        ordinal,
        visible_uuid,
        expected_uuid,
    )?;
    ensure!(
        observed_uuid.is_some() && observed_uuid == expected_uuid,
        "G9 independently observed sole CDI UUID differs"
    );
    ensure!(
        positive_decimal(job) && positive_decimal(binding),
        "G9 durable job and explicit master grant ID required"
    );
    ensure!(
        receipt == Some(B9_ROLE_RECEIPT_SHA),
        "G9 frozen exact B9 role receipt required"
    );
    Ok(())
}

fn prefix_g9() -> Result<PrefixArgs> {
    let args = prefix()?;
    ensure!(
        args.prefix_cache_entries == 8
            && args.prefix_cache_mark_mib == 2048
            && args.prefix_cache_min_tokens == 64
            && args.host_cache_min_tokens == 512
            && matches!(args.host_cache_bytes, HostBudget::Auto)
            && args.host_cache_placement == HostCachePlacementArg::Local
            && args.prefix_partial == Toggle::Off
            && !args.mimo_prefix_draft
            && args.host_cache_evict_tokens
                == cuteafd_core::prefix::DEFAULT_HOST_CACHE_EVICT_TOKENS
            && args.prefix_point_gap == 0
            && args.prefix_point_boundaries == 0,
        "G9 exact private prefix knobs differ"
    );
    ensure!(
        std::env::var("CUTEAFD_TARGET_HEAD")
            .ok()
            .is_none_or(|v| v == "tensor" || v.is_empty()),
        "G9 requires the exact Gate1 tensor head"
    );
    Ok(args)
}

/// Exact selected plan geometry, not a synthetic family layout: construct
/// from the actual solved candidate/shape and compare the real owner facts.
fn solved_receipt(solved: &SolvedMini, args: &PrefixArgs) -> Result<Value> {
    let input = solved.inputs();
    let resolved = solved.solved();
    let candidate = solved.candidate();
    candidate.validate_solved(resolved)?;
    ensure!(
        resolved.pool_tokens == 4096
            && resolved.served_context() == 2048
            && input.context.maximum == 2048
            && input.sequences == 4
            && input.prefix_entries == 8
            && input.prefix_mark_slots == 2
            && input.prefill.rows == 64
            && input.prefill.waves == 1
            && input.decode_rows == 64
            && input.kv_format == Kv::I4
            && input.swa_format == Kv::I8
            && input.drafter.is_none()
            && input.dflash.is_none()
            && input.vision.is_none()
            && input.graph_reserve == 0
            && input.push_required
            && candidate.ranks.len() == 1,
        "G9 solved geometry differs from reviewed private admission"
    );
    ensure!(
        resolved
            .facts
            .allocations
            .iter()
            .all(|a| !a.id.starts_with("inkling2_mini.mount."))
            && resolved
                .facts
                .allowances
                .iter()
                .all(|a| !a.source.contains("mount path")),
        "G9 required SparkNest push cannot fall back to mount"
    );
    let rank = &candidate.ranks[0];
    let cache = rank.mini_cache_layout(&input.cfg)?;
    ensure!(
        cache.kv_format == Kv::I4m && cache.swa_format == Kv::I8,
        "G9 actual private candidate format differs"
    );
    let layout = FamilyLayout {
        pages: cache.pool_pages,
        page_rows: 64,
        page_bytes: cache.page_bytes * cache.global_slots.len(),
        mark_bytes: cache.sequence_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: Default::default(),
        open_page: OpenPageRows::CarriedByMark,
    };
    contract::geometry(layout)?;
    ensure!(
        u64::try_from(layout.page_bytes)? == candidate.host_page_bytes
            && u64::try_from(layout.mark_bytes)? == candidate.host_mark_bytes
            && rank.shape.mark_slots == input.prefix_mark_slots
            && rank.bms.geometry.page.record == 1104,
        "G9 candidate host record or mark layout differs"
    );
    let config = args.host_config_for(layout, 2048, input.host_prefix.quota_bytes)?;
    let expected = contract::budget(layout, &config, input.host_prefix)?;
    let actual = resolved
        .facts
        .allocations
        .iter()
        .filter(|a| a.id.starts_with("host.prefix."))
        .map(|a| (a.id.as_str(), a))
        .collect::<BTreeMap<_, _>>();
    ensure!(
        actual.len() == expected.len()
            && actual.len()
                == resolved
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.id.starts_with("host.prefix."))
                    .count()
            && expected
                .iter()
                .all(|a| actual.get(a.id.as_str()) == Some(&a)),
        "G9 fresh solved host slab owners differ from exact eager chunk plan"
    );
    let marks = resolved
        .facts
        .allocations
        .iter()
        .filter(|a| a.id == "inkling2_mini.cache.0.marks")
        .collect::<Vec<_>>();
    ensure!(
        marks.len() == 1
            && marks[0].view.is_none()
            && marks[0].location == Location::coordinator(0)
            && marks[0].bytes == u64::try_from(layout.mark_bytes * 2)?,
        "G9 solved arena mark allocation differs"
    );
    Ok(json!({
        "pool_tokens":resolved.pool_tokens,"pool_pages":layout.pages,
        "context":resolved.served_context(),"prefill_rows":rank.shape.prefill_rows,
        "prefill_waves":rank.shape.prefill_waves,"decode_rows":rank.shape.decode_rows,
        "sequences":rank.shape.sequences,"mark_slots":input.prefix_mark_slots,
        "mark_bytes":layout.mark_bytes,"page_bytes":layout.page_bytes,
        "open_k1_record_bytes":rank.bms.geometry.page.record,
        "host_quota_bytes":input.host_prefix.quota_bytes,"host_chunk_bytes":input.host_prefix.chunk_bytes,
        "host_chunks":expected.len(),
        "physical_pinned_bytes":expected.iter().map(|a|a.bytes).sum::<u64>(),
        "holdable_contexts":layout.host_geometry().conversations(config.bytes,2048,config.chunk_bytes),
        "host_owners":expected,"restore_bytes":{
            "1536":contract::restore_bytes(layout,1536)?,
            "1537":contract::restore_bytes(layout,1537)?,
            "1599":contract::restore_bytes(layout,1599)?
        },"push_required":true,"mount_planned_bytes":0,
        "prepublic_gaps":["device pinned mapping measured not admitted","copy driver stream allowance","/v1/memory"]
    }))
}

/// CPU forecast with actual checkpoint and installed native package metadata,
/// not a mocked DSO or live host availability. No fallback scratch formula:
/// manifest_path is the authenticated actual role, not None.
fn forecast(
    role: &Role,
    checkpoint: &Checkpoint,
    cfg: &Inkling2MiniConfig,
    args: &PrefixArgs,
) -> Result<Value> {
    let view = checkpoint
        .view
        .as_ref()
        .context("G9 original view missing")?;
    let catalog = cuteafd_loader::read_expert_catalog_view(view)?;
    let shape = PrefillShape { rows: 64, waves: 1 };
    let request = FactsRequest {
        vision: MediaMode::Off,
        vision_replicas: 1,
        media_cache_bytes: None,
        checkpoint,
        catalog: &catalog,
        cfg,
        kv_format: Kv::I4m,
        swa_format: Kv::I8,
        drafter: None,
        dflash: None,
        manifest_path: Some(&role.manifest),
        manifest: Some(Arc::new(role.raw.clone())),
        coordinator: Coordinator::Planned {
            card: CoordinatorCard::planned(96 << 30, None),
        },
        prefill: shape,
        decode_graphs: false,
        decode_rows: 64,
        context_tokens: 2048,
        pool_tokens: Some(4096),
        target_pool_tokens: None,
        sequences: 4,
        host: (512 << 30, 480 << 30),
        host_cache_bytes: None,
        prefix_entries: 8,
        prefix_mark_budget: 2 << 30,
        head: crate::shared::target_head::TargetHead::Tensor.blas_head(true),
        expert_usage: false,
        resident_weight_limit: ResidentWeights(u64::MAX),
    };
    let prepared = admission::gather_bms_with_weights(
        &request,
        SelectedWeights::new(checkpoint, cfg, false)?,
        PIN,
    )?;
    let inputs = prepared.inputs();
    ensure!(
        matches!(inputs.local, shared::LocalPackage::Installed { .. }),
        "G9 exact installed native expert package required"
    );
    let req = shared::request(
        inputs.context,
        request.pool_tokens,
        inputs.routed.len(),
        shape,
        Operation::Serving,
        inputs.resident_weight_limit,
    );
    let solved = prepared.admit(req)?;
    solved_receipt(&solved, args)
}

fn push_namespace(snapshot: &Path) -> Result<Value> {
    let (root, host) = cuteafd_loader::push_load::namespace(snapshot)
        .context("G9 required SparkNest push namespace missing; no mount fallback")?;
    ensure!(
        snapshot.starts_with(&root) && !host.is_empty(),
        "G9 invalid required push namespace"
    );
    Ok(json!({"root":root,"local_host":host,"required":true}))
}
fn transport() -> Result<()> {
    use std::os::unix::fs::FileTypeExt;
    // The launcher must use repository-standard --network host --ipc host,
    // /dev/infiniband and memlock=-1:-1. Refuse absent verbs devices or a
    // restricted memlock before native load; no fallback launch.
    ensure!(
        std::fs::read_dir("/dev/infiniband")?
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().starts_with("uverbs")
                && e.path()
                    .metadata()
                    .is_ok_and(|m| m.file_type().is_char_device())),
        "G9 required SparkNest push transport has no verbs device"
    );
    let mut lim = std::mem::MaybeUninit::<libc::rlimit>::uninit();
    // SAFETY: getrlimit writes the provided struct on success.
    ensure!(
        unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, lim.as_mut_ptr()) } == 0,
        "G9 query memlock failed"
    );
    // SAFETY: preceding system call succeeded.
    let lim = unsafe { lim.assume_init() };
    ensure!(
        lim.rlim_cur == libc::RLIM_INFINITY && lim.rlim_max == libc::RLIM_INFINITY,
        "G9 required SparkNest push memlock is not unlimited"
    );
    Ok(())
}

#[test]
#[ignore = "separate explicit G9 grant, exact role and one peer-scheduled RTX required"]
fn mini_bms_private_a06_g9() -> Result<()> {
    let val = |n| std::env::var(n).ok();
    let physical = val("CUTEAFD_MINI_G9_PHYSICAL");
    let source = val("CUTEAFD_MINI_G9_SOURCE");
    let publication = val("CUTEAFD_MINI_G9_PUBLICATION");
    let locks = val("PEERSWARM_LOCKS_HELD");
    let ordinal = val("CUDA_VISIBLE_DEVICES");
    let uuid = val("NVIDIA_VISIBLE_DEVICES");
    let expected = val("CUTEAFD_MINI_G9_GRANTED_UUID");
    let observed = val("CUTEAFD_MINI_G9_CDI_OBSERVED_UUID");
    let job = val("PEERSWARM_JOB_ID");
    let binding = val("CUTEAFD_MINI_G9_GRANT_MAIL");
    let receipt_sha = val("CUTEAFD_MINI_G9_ROLE_RECEIPT_SHA");
    grant(
        physical.as_deref(),
        source.as_deref(),
        publication.as_deref(),
        locks.as_deref(),
        ordinal.as_deref(),
        uuid.as_deref(),
        expected.as_deref(),
        observed.as_deref(),
        job.as_deref(),
        binding.as_deref(),
        receipt_sha.as_deref(),
    )?;
    ensure!(
        env("CUTEAFD_MINI_G9_IMAGE")? == IMAGE
            && std::env::var_os("LD_PRELOAD").is_none_or(|s| s.is_empty())
            && env("LD_LIBRARY_PATH")? == format!("/usr/local/cuda/lib64:{DSL_DIR}"),
        "G9 exact runtime image/library environment differs"
    );
    let exe = std::env::current_exe()?;
    ensure!(
        exe == Path::new("/runner/cuteafd-test"),
        "G9 exact runner mount required"
    );
    readonly(&exe)?;
    let runner_sha = env("CUTEAFD_MINI_G9_RUNNER_SHA")?;
    checked(&exe, &runner_sha)?;
    let output = path("CUTEAFD_MINI_G9_OUTPUT")?;
    let (free, required) = scratch(&output)?;
    let canonical_path = path("CUTEAFD_MINI_G9_CANONICAL")?;
    let inputs = path("CUTEAFD_MINI_G9_INPUTS")?;
    let v4 = path("CUTEAFD_MINI_G9_V4_INPUTS")?;
    let receipt = path("CUTEAFD_MINI_G9_ROLE_RECEIPT")?;
    let snapshot = path("CUTEAFD_MINI_G9_SNAPSHOT")?;
    let reference = path("CUTEAFD_MINI_G9_REFERENCE")?;
    for input in [
        &canonical_path,
        &inputs,
        &v4,
        &receipt,
        &snapshot,
        &reference,
    ] {
        readonly(input)?;
    }
    readonly(Path::new("/role"))?;
    checked(&inputs, INPUTS_SHA)?;
    checked(&v4, V4_INPUTS_SHA)?;
    let public = canonical(&canonical_path)?;
    let role = checked_role(
        Path::new("/role"),
        &receipt,
        B9_ROLE_RECEIPT_SHA,
        &public,
        &Path::new(DSL_DIR).join("libcute_dsl_runtime.so"),
    )?;
    let (view, checkpoint, cfg, precision) = check_snapshot(&snapshot)?;
    let panel = Panel::load(&reference)?;
    let _authentic = g9::load_inputs(&reference, &panel)?;
    let args = prefix_g9()?;
    let namespace = push_namespace(&snapshot)?;
    transport()?;
    let predicted = forecast(&role, &checkpoint, &cfg, &args)?;
    ensure!(
        memory_ledger::allocations().is_empty(),
        "G9 requires empty initial native ledger"
    );
    std::fs::create_dir(&output)?;
    std::fs::write(
        output.join("entry.json"),
        serde_json::to_vec_pretty(&json!({
            "scope":"private G9; no G8/public Ready","runner_source":env!("CUTEAFD_BUILD_COMMIT"),
            "runner_sha256":runner_sha,"base":B9,"pin":PIN,"publication":PUBLICATION,
            "inputs_sha256":INPUTS_SHA,"v4_inputs_sha256":V4_INPUTS_SHA,"canonical_manifest_sha256":CANONICAL_SHA,
            "role_receipt_sha256":B9_ROLE_RECEIPT_SHA,"role_receipt":role.receipt,"image":IMAGE,
            "lease":locks,"job":job,"master_grant":binding,"actual_cdi_uuid":observed,
            "checkpoint":MODEL,"snapshot":SNAPSHOT,"reference_manifest_sha256":super::super::MANIFEST_SHA,
            "reference_windows_sha256":"e8e134272ec9bcf6993a5d4efc2fd95500d25f656f815ec6946ffe37b16c3fa6",
            "precision":precision,"required_push":namespace,"scratch_available_bytes":free,
            "scratch_required_bytes":required,"raw_artifacts_bytes":RAW_BYTES,
            "forecast_fixed_inputs":{"gpu_logical_bytes":96u64<<30,"host_total_bytes":512u64<<30,
                "host_available_bytes":480u64<<30},"forecast_actual_checkpoint_role":predicted
        }))?,
    )?;
    let initial = memory_ledger::allocations();
    let result = (|| {
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::INKLING2_MINI)
            .map_err(|e| anyhow::anyhow!("G9 expert geometry already configured {e:?}"))?;
        static_expert_abi(&role)?;
        // SAFETY: all grant, source, immutable package, runner, checkpoint,
        // transport and CPU-solve fences succeeded.
        let native = Arc::new(unsafe { NativeLibrary::load(&role.library)? });
        let programs = native.programs()?.with_manifest_value(role.raw.clone())?;
        let info = native.cuda_device_info(0)?;
        ensure!(
            info.cuda_available != 0
                && (info.compute_capability_major, info.compute_capability_minor) == (12, 0)
                && info.integrated == 0
                && info.can_map_host_memory != 0,
            "G9 requires local SM120 card with pinned host mapping"
        );
        let vision = crate::shared::vision::still::Options {
            vision: MediaMode::Off,
            ..Default::default()
        };
        let options = Options {
            device: 0,
            manifest: &role.manifest,
            native_lib: &role.library,
            prefill: PrefillShape { rows: 64, waves: 1 },
            decode_rows: 64,
            sequences: 4,
            context_tokens: 2048,
            pool_tokens: Some(4096),
            kv_format: Kv::I4m,
            swa_format: Kv::I8,
            drafter: None,
            dflash: None,
            prefix: &args,
            resident_weights: ResidentWeights(u64::MAX),
            expert_usage: false,
            prewarm_graphs: false,
            vision: &vision,
            decode_graphs: false,
        };
        let prepared = prepare_bms_candidate(&native, &programs, &checkpoint, &cfg, options)?;
        // Actual measured preweight solve must have the same derived fresh
        // geometry, host quota, exact owners and required push, before weights.
        let actual = solved_receipt(prepared.qualification_solved(), &args)?;
        std::fs::write(
            output.join("measured-solve.json"),
            serde_json::to_vec_pretty(&json!({
                "actual":actual,"expected_forecast":predicted
            }))?,
        )?;
        ensure!(
            actual == predicted,
            "G9 measured fresh solve differs from forecast; no weights"
        );
        let runtime = prepared.into_runtime(&native, &view, &checkpoint, options)?;
        g9::qualify_g9(
            runtime,
            &args,
            &panel,
            &precision,
            MODEL,
            &reference,
            &output.join("qualification"),
        )
    })();
    let live = memory_ledger::allocations();
    let retired = live == initial;
    std::fs::write(
        output.join("exit.json"),
        serde_json::to_vec_pretty(&json!({
            "qualification_pass":result.is_ok(),"error":result.as_ref().err().map(|e|format!("{e:#}")),
            "ledger_retired":retired,"live_allocations":format!("{live:?}")
        }))?,
    )?;
    ensure!(retired, "G9 process ledger failed retirement");
    result
}

#[test]
fn g9_grant_rejects_no_token_wrong_receipt_uuid_and_multiple_locks() {
    let uuid = "GPU-12345678-1234-1234-1234-123456789abc";
    let good = Some(env!("CUTEAFD_BUILD_COMMIT"));
    let check = |physical, source, publi, locks, ordinal, observed, job, binding, receipt| {
        grant(
            physical,
            source,
            publi,
            locks,
            ordinal,
            Some(uuid),
            Some(uuid),
            observed,
            job,
            binding,
            receipt,
        )
    };
    let valid = (
        Some("granted"),
        good,
        Some(PUBLICATION),
        Some("gpu1"),
        Some("0"),
        Some(uuid),
        Some("123"),
        Some("456"),
        Some(B9_ROLE_RECEIPT_SHA),
    );
    if env!("CUTEAFD_BUILD_DIRTY") == "0" {
        assert!(
            check(
                valid.0, valid.1, valid.2, valid.3, valid.4, valid.5, valid.6, valid.7, valid.8
            )
            .is_ok()
        );
    }
    for invalid in [
        (
            None, good, valid.2, valid.3, valid.4, valid.5, valid.6, valid.7, valid.8,
        ),
        (
            valid.0,
            Some("stale"),
            valid.2,
            valid.3,
            valid.4,
            valid.5,
            valid.6,
            valid.7,
            valid.8,
        ),
        (
            valid.0,
            good,
            Some("unknown-b10"),
            valid.3,
            valid.4,
            valid.5,
            valid.6,
            valid.7,
            valid.8,
        ),
        (
            valid.0,
            good,
            valid.2,
            Some("gpu0,gpu1"),
            valid.4,
            valid.5,
            valid.6,
            valid.7,
            valid.8,
        ),
        (
            valid.0,
            good,
            valid.2,
            valid.3,
            Some("0,1"),
            valid.5,
            valid.6,
            valid.7,
            valid.8,
        ),
        (
            valid.0, good, valid.2, valid.3, valid.4, None, valid.6, valid.7, valid.8,
        ),
        (
            valid.0,
            good,
            valid.2,
            valid.3,
            valid.4,
            Some("GPU-other"),
            valid.6,
            valid.7,
            valid.8,
        ),
        (
            valid.0, good, valid.2, valid.3, valid.4, valid.5, None, valid.7, valid.8,
        ),
        (
            valid.0,
            good,
            valid.2,
            valid.3,
            valid.4,
            valid.5,
            valid.6,
            Some("0"),
            valid.8,
        ),
        (
            valid.0,
            good,
            valid.2,
            valid.3,
            valid.4,
            valid.5,
            valid.6,
            valid.7,
            Some("stale"),
        ),
    ] {
        assert!(
            check(
                invalid.0, invalid.1, invalid.2, invalid.3, invalid.4, invalid.5, invalid.6,
                invalid.7, invalid.8
            )
            .is_err()
        );
    }
}

#[test]
fn g9_scratch_floor_counts_exact_raw_and_measured_overhead() -> Result<()> {
    assert_eq!(
        RAW_BYTES,
        25014 * 200058 * 4 + 3175612416 + 513976320 + 153354240 + 59304960
    );
    assert!(DATA_FLOOR >= RAW_BYTES);
    assert_eq!(
        required_scratch(4096)?,
        DATA_FLOOR + 72779 * 256 + 210085 * 5 + 512 * 4096
    );
    assert!(required_scratch(0).is_err());
    assert!(required_scratch(u64::MAX).is_err());
    Ok(())
}

#[test]
#[ignore = "authentic installed B9 role and checkpoint/reference CPU-only"]
fn g9_actual_b9_role_fresh_4096_solver_preflight() -> Result<()> {
    let canonical_path = path("CUTEAFD_MINI_G9_CANONICAL")?;
    checked(&path("CUTEAFD_MINI_G9_INPUTS")?, INPUTS_SHA)?;
    checked(&path("CUTEAFD_MINI_G9_V4_INPUTS")?, V4_INPUTS_SHA)?;
    let public = canonical(&canonical_path)?;
    let stale: Value = serde_json::from_reader(std::fs::File::open(path(
        "CUTEAFD_MINI_G9_STALE_B8_RECEIPT",
    )?)?)?;
    ensure!(
        super::receipt_identity(&stale).is_err(),
        "old exact B8 receipt cannot pass B9"
    );
    let role = checked_role(
        &path("CUTEAFD_MINI_G9_ROLE_ROOT")?,
        &path("CUTEAFD_MINI_G9_ROLE_RECEIPT")?,
        B9_ROLE_RECEIPT_SHA,
        &public,
        &Path::new(DSL_DIR).join("libcute_dsl_runtime.so"),
    )?;
    let (_, checkpoint, cfg, _) = check_snapshot(Path::new(SNAPSHOT))?;
    let reference = path("CUTEAFD_MINI_G9_REFERENCE")?;
    let panel = Panel::load(&reference)?;
    let _ = g9::load_inputs(&reference, &panel)?;
    let n = push_namespace(Path::new(SNAPSHOT))?;
    let args = prefix_g9()?;
    let derived = forecast(&role, &checkpoint, &cfg, &args)?;
    assert_eq!(derived["pool_tokens"], 4096);
    assert_eq!(
        derived["restore_bytes"],
        json!({"1536":113614848,"1537":114213888,"1599":114213888})
    );
    assert!(derived["host_chunks"].as_u64().unwrap() > 0);
    println!(
        "G9 actual B9 CPU fixed-budget forecast {}\nrequired push namespace {}",
        serde_json::to_string(&derived)?,
        n
    );
    assert!(memory_ledger::allocations().is_empty());
    Ok(())
}
