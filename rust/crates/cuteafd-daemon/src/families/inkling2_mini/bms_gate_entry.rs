//! Test-build-only pinned role/checkpoint helpers and historical Gate1 entry. No input is opened via NativeLibrary until
//! a clean source, explicit single-device grant, exact B9 publication,
//! checkpoint, reference, and independently sealed role have passed CPU checks.
use super::{Panel, qualify};
use crate::families::inkling2_mini::startup::{Options, prepare_bms_candidate};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use cuteafd_core::GqaRowServingLayout;
use cuteafd_ffi::{NativeLibrary, memory_ledger};
use cuteafd_loader::{
    families::inkling2_mini::Inkling2MiniConfig,
    formats::fp8_experts::ExpertFormat,
    placement::{ResidentWeights, planner::PrefillShape},
    plan::{
        Checkpoint,
        checkpoint::{CheckpointView, CoreView},
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

const B9: &str = "9fe57a60e0f6669ff5b921042b136bed34e95b5d";
const PIN: &str = "d5caae8119874a137d6d76e3e5a447f3f28e024f";
const TREE: &str = "85f17a803e6cb808ddd486bebca9a748797d03744d792dcb26511158635b9999";
const PUBLICATION: &str = "cand-agy-batch9-9fe57a60e0f6";
const INPUTS_SHA: &str = "58a633fd519616a2d8bf3457b105ab243bc3e2a8f73e8260ce963d13529ed838";
const CANONICAL_SHA: &str = "03007edf8460868263496d8bbac5065706d1fd8f4f3ede14104b8aeb2442e6f4";
const ROLE_NAMES_SHA: &str = "8100f2fda44c812ec55e719e9ff3f1bc168f4021966e349dc034199b2f25bfa1";
const IMAGE: &str = "sha256:50e4378b51e430889d7d002135f8792d28ae2565eddf6552256df0007ce686a8";
const MODEL: &str = "thinkingmachines/Inkling-2-Mini";
const SNAPSHOT: &str = "/mnt/sparknest/hf-home/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6";
const DSL_DIR: &str = "/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/cu13/lib";
const SCRATCH_MIN: u64 = 12 << 30;

fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut sha = Sha256::new();
    std::io::copy(&mut file, &mut sha)?;
    Ok(format!("{:x}", sha.finalize()))
}

fn checked(path: &Path, expected: &str) -> Result<()> {
    ensure!(
        expected.len() == 64
            && expected
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "invalid pinned SHA256"
    );
    ensure!(
        digest(path)? == expected,
        "pinned bytes differ: {}",
        path.display()
    );
    Ok(())
}

fn checked_json(path: &Path, expected: &str) -> Result<Value> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected,
        "pinned JSON bytes differ: {}",
        path.display()
    );
    Ok(serde_json::from_slice(&bytes)?)
}

fn required<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value[key]
        .as_str()
        .with_context(|| format!("missing role receipt {key}"))
}

fn path(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .map(PathBuf::from)
        .with_context(|| format!("missing {name}"))
}

fn env(name: &str) -> Result<String> {
    std::env::var(name).with_context(|| format!("missing {name}"))
}

// Pure guard: no local state, file access, or CUDA. Exercise negative cases
// without mutating a process environment shared by other tests.
fn check_grant(
    granted: Option<&str>,
    source: Option<&str>,
    publication: Option<&str>,
    gpu: Option<&str>,
    visible: Option<&str>,
    uuid: Option<&str>,
    expected_uuid: Option<&str>,
) -> Result<()> {
    ensure!(
        granted == Some("granted"),
        "explicit Mini A06 physical grant required"
    );
    ensure!(
        env!("CUTEAFD_BUILD_DIRTY") == "0" && source == Some(env!("CUTEAFD_BUILD_COMMIT")),
        "Mini A06 requires exact clean compiled runner"
    );
    ensure!(
        publication == Some(PUBLICATION),
        "Mini A06 requires exact B9 publication"
    );
    ensure!(
        matches!(gpu, Some("gpu0" | "gpu1")) && visible == Some("0"),
        "Mini A06 requires one granted local RTX ordinal 0"
    );
    let uuid = uuid.context("missing granted UUID")?;
    ensure!(
        Some(uuid) == expected_uuid
            && uuid
                .strip_prefix("GPU-")
                .is_some_and(|rest| rest.len() == 36
                    && rest
                        .bytes()
                        .enumerate()
                        .all(|(i, b)| if matches!(i, 8 | 13 | 18 | 23) {
                            b == b'-'
                        } else {
                            b.is_ascii_hexdigit()
                        })),
        "Mini A06 single UUID differs from granted device"
    );
    Ok(())
}

fn programs(raw: &Value) -> Result<BTreeMap<&str, &Value>> {
    let rows = raw["programs"]
        .as_array()
        .context("program records missing")?;
    let entries = rows
        .iter()
        .map(|r| Ok((required(r, "name")?, r)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    ensure!(entries.len() == rows.len(), "duplicate program record");
    Ok(entries)
}

fn canonical(path: &Path) -> Result<Value> {
    ensure!(
        cuteafd_loader::families::inkling2::bms_plan::pinned_revision()? == PIN,
        "compiled native pin differs from B9"
    );
    let raw = checked_json(path, CANONICAL_SHA)?;
    let rows = programs(&raw)?;
    ensure!(
        raw["sparkinfer_revision"] == PIN
            && raw["capability"] == json!([12, 0])
            && rows.len() == 5194
            && rows
                .values()
                .filter(|r| r["family"] == "inkling2_mini")
                .count()
                == 107,
        "B9 canonical inventory differs"
    );
    // Preserve previous exact BMS/base ABI entries; these are real exporter
    // fixtures, not invented program manifests. B9 changed the native pin,
    // not these canonical object records.
    for (body, count, mini) in [
        (
            include_str!("../../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json"),
            42,
            14,
        ),
        (
            include_str!(
                "../../../../cuteafd-loader/tests/fixtures/inkling2_bms_base_records.json"
            ),
            36,
            12,
        ),
    ] {
        let prior: Value = serde_json::from_str(body)?;
        let previous = programs(&prior)?;
        ensure!(
            previous.len() == count
                && previous
                    .values()
                    .filter(|r| r["family"] == "inkling2_mini")
                    .count()
                    == mini
                && previous.iter().all(|(n, r)| rows.get(n) == Some(r)),
            "B9 exported BMS/base records differ"
        );
    }
    Ok(raw)
}

fn receipt_identity(receipt: &Value) -> Result<()> {
    ensure!(
        receipt["schema"] == 1
            && receipt["role"] == "coordinator"
            && receipt["source_commit"] == B9
            && receipt["pin"] == PIN
            && receipt["source_tree_sha256"] == TREE
            && receipt["compute"] == json!([12, 0])
            && receipt["dev_image"] == IMAGE
            && receipt["canonical_manifest_sha256"] == CANONICAL_SHA
            && receipt["publication"] == PUBLICATION
            && receipt["inputs_sha256"] == INPUTS_SHA
            && receipt["v4_inputs_sha256"] == "7c64d50ce28f0cc78f0e55ec1f95b7b96122086f035c4272553deba8fb7f8794"
            && receipt["canonical_count"] == 5194
            && receipt["all_prior_bms_exact"] == 42
            && receipt["all_prior_base_exact"] == 36
            && receipt["mini_bms"] == 14
            && receipt["mini_base"] == 12
            && receipt["mini_core_count"] == 107
            && receipt["linked_count"] == 165,
        "Mini A06 role receipt not exact B9 coordinator"
    );
    Ok(())
}

struct Role {
    root: PathBuf,
    manifest: PathBuf,
    library: PathBuf,
    raw: Value,
    receipt: Value,
}

fn checked_role(
    root: &Path,
    receipt_path: &Path,
    receipt_sha: &str,
    public: &Value,
    dsl: &Path,
) -> Result<Role> {
    let receipt = checked_json(receipt_path, receipt_sha)?;
    receipt_identity(&receipt)?;
    let manifest = root.join("PROGRAMS.json");
    let library = root.join("libcuteafd_native.so");
    let raw = checked_json(&manifest, required(&receipt, "manifest_sha256")?)?;
    checked(&library, required(&receipt, "library_sha256")?)?;
    ensure!(
        cuteafd_ffi::host_isa::native_library(&library) == library,
        "unsealed host-ISA role redirect"
    );
    let all = programs(public)?;
    let role = programs(&raw)?;
    let names = role.keys().copied().collect::<Vec<_>>().join("\n") + "\n";
    ensure!(
        raw["sparkinfer_revision"] == PIN
            && raw["capability"] == json!([12, 0])
            && role.len() == 165
            && format!("{:x}", Sha256::digest(names.as_bytes())) == ROLE_NAMES_SHA
            && role.iter().all(|(n, r)| all.get(n) == Some(r))
            && all
                .iter()
                .filter(|(_, r)| r["family"] == "inkling2_mini")
                .all(|(n, _)| role.contains_key(n)),
        "Mini A06 linked role manifest is not exact canonical 165-record subset"
    );
    let linked = receipt["linked_table"]
        .as_array()
        .context("static linked-table receipt missing")?;
    let ordered = raw["programs"].as_array().context("role records missing")?;
    ensure!(
        linked.len() == ordered.len()
            && linked
                .iter()
                .zip(ordered)
                .enumerate()
                .all(|(i, (r, p))| r["index"] == i
                    && r["name"] == p["name"]
                    && r["pointers"].as_u64() == p["pointers"].as_array().map(|v| v.len() as u64)
                    && r["scalar_kinds"].as_str().is_some_and(|k| {
                        let kinds = p["scalars"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(|s| match s["type"].as_str() {
                                Some("int32") => 'i',
                                Some("int64") => 'l',
                                Some("float32") => 'f',
                                Some("float64") => 'd',
                                _ => '?',
                            })
                            .collect::<String>();
                        !kinds.contains('?') && kinds == k
                    })),
        "Mini A06 static linked table differs"
    );
    for (suffix, geometry, weights) in [
        ("mxfp8", "inkling2_mini_mxfp8", "mxfp8"),
        ("nvfp4a4", "inkling2_mini_nvfp4", "nvfp4"),
    ] {
        let package = root.join("fp8").join(format!("fp8-inkling2_mini-{suffix}"));
        let proof = &receipt["packages"][suffix];
        let m = checked_json(
            &package.join("manifest.json"),
            required(proof, "manifest_sha256")?,
        )?;
        let tp = &m["layouts"]["tp1"];
        ensure!(
            m["schema"] == "cuteafd.fp8moe-package.v1"
                && m["role"] == "coordinator"
                && m["sparkinfer_revision"] == PIN
                && m["compute"] == json!([12, 0])
                && m["geometry"] == geometry
                && m["layouts"].as_object().is_some_and(|o| o.len() == 1)
                && tp["tp"] == 1
                && tp["hidden"] == 2304
                && tp["slice"] == 1152
                && tp["experts"] == 128
                && tp["top_k"] == 8
                && tp["intermediate"] == 1152
                && tp["weights"] == weights
                && tp["activation"] == "situ"
                && m["runtime"] == proof["runtime"]
                && m["files"] == proof["files"]
                && tp["capacities"] == proof["capacities"],
            "Mini A06 native expert package receipt/geometry differs {suffix}"
        );
        let caps = tp["capacities"]
            .as_array()
            .context("expert capacities missing")?;
        ensure!(
            [1, 16, 80, 128, 256, 1024, 4096]
                .iter()
                .all(|n| caps.iter().any(|v| v["capacity"] == *n)),
            "Mini A06 expert package capacities missing {suffix}"
        );
        let files = m["files"]
            .as_object()
            .context("native package files missing")?;
        ensure!(
            files.len() == 1 && files.contains_key("tp1/libcuteafd_fp8moe.so"),
            "unexpected package file inventory"
        );
        let file = &files["tp1/libcuteafd_fp8moe.so"];
        let path = package.join("tp1/libcuteafd_fp8moe.so");
        ensure!(
            Some(path.metadata()?.len()) == file["bytes"].as_u64(),
            "expert DSO extent differs"
        );
        checked(&path, required(file, "sha256")?)?;
        ensure!(
            m["runtime"]["library"] == "libcute_dsl_runtime.so",
            "wrong expert DSL runtime name"
        );
        checked(dsl, required(&m["runtime"], "sha256")?)?;
    }
    Ok(Role {
        root: root.to_owned(),
        manifest,
        library,
        raw,
        receipt,
    })
}

fn check_snapshot(
    snapshot: &Path,
) -> Result<(
    CheckpointView,
    Checkpoint,
    Inkling2MiniConfig,
    cuteafd_bench::fidelity_precision::Precision,
)> {
    ensure!(
        snapshot == Path::new(SNAPSHOT),
        "Mini A06 requires exact mounted HF snapshot"
    );
    for (name, sha) in [
        (
            "config.json",
            "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
        ),
        (
            "tokenizer.json",
            "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        ),
        (
            "model.safetensors.index.json",
            "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838",
        ),
        (
            "hf_quant_config.json",
            "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143",
        ),
    ] {
        checked(&snapshot.join(name), sha)?;
    }
    let shard = snapshot.join("model-00001-of-00001.safetensors");
    ensure!(
        std::fs::read_link(&shard)?
            == Path::new(
                "../../blobs/65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
            )
            && shard.metadata()?.len() == 19526019168,
        "Mini actual shard identity/extent differs"
    );
    let mut source = File::open(shard)?;
    let mut len = [0; 8];
    source.read_exact(&mut len)?;
    ensure!(
        u64::from_le_bytes(len) == 148408,
        "Mini shard header extent differs"
    );
    let mut header = vec![0; 148408];
    source.read_exact(&mut header)?;
    let mut sha = Sha256::new();
    sha.update(len);
    sha.update(header);
    ensure!(
        format!("{:x}", sha.finalize())
            == "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247",
        "Mini actual native shard header differs"
    );
    let view = CheckpointView::select(snapshot, CoreView::Original)?;
    let checkpoint = Checkpoint::open_view(&view)?;
    let cfg = Inkling2MiniConfig::from_hf(&checkpoint.config)?;
    cfg.release_geometry()?;
    ensure!(
        cfg.text.unpadded_vocab_size == super::VOCAB && cfg.text.layers == 24,
        "Mini actual checkpoint geometry differs"
    );
    let catalog = cuteafd_loader::read_expert_catalog_view(&view)?;
    let native = catalog
        .fp8()
        .context("Mini actual native expert catalog absent")?;
    let mut formats = BTreeMap::new();
    for (view, layers) in native.homogeneous_layers(&(0..24).collect::<Vec<_>>())? {
        let key = match view.format() {
            ExpertFormat::Nvfp4 => "nvfp4",
            ExpertFormat::Mxfp8 => "mxfp8",
            other => anyhow::bail!("unexpected Mini expert format {other:?}"),
        };
        ensure!(
            formats.insert(key, layers).is_none(),
            "duplicate Mini native format group"
        );
    }
    ensure!(
        formats.get("nvfp4") == Some(&(0..20).collect::<Vec<_>>())
            && formats.get("mxfp8") == Some(&(20..24).collect::<Vec<_>>()),
        "Mini native expert groups differ"
    );
    let precision =
        cuteafd_bench::fidelity_precision::resolve(MODEL, Some(snapshot), &json!([]), MODEL, None)?;
    ensure!(
        precision.reference_root_format && precision.tier.bars() == (0.95, 0.03),
        "Mini genuine canonical reference-root precision differs"
    );
    Ok((view, checkpoint, cfg, precision))
}

#[derive(Parser)]
struct PrefixCli {
    #[command(flatten)]
    prefix: crate::shared::prefix::PrefixArgs,
}

fn prefix() -> Result<crate::shared::prefix::PrefixArgs> {
    let args = PrefixCli::try_parse_from([
        "mini-a06",
        "--prefix-cache-entries",
        "8",
        "--prefix-cache-mark-mib",
        "2048",
        "--host-cache-bytes",
        "auto",
        "--host-cache-placement",
        "local",
        "--prefix-partial",
        "off",
    ])?;
    ensure!(
        !args.prefix.mimo_prefix_draft,
        "Mini A06 draft prefix forbidden"
    );
    Ok(args.prefix)
}

fn statvfs(path: &Path) -> Result<libc::statvfs> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let path = CString::new(path.as_os_str().as_bytes())?;
    let mut fs = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: C pathname is NUL-terminated; successful statvfs initializes output.
    ensure!(
        unsafe { libc::statvfs(path.as_ptr(), fs.as_mut_ptr()) } == 0,
        "unable to inspect artifact/input filesystem"
    );
    // SAFETY: prior statvfs succeeded.
    Ok(unsafe { fs.assume_init() })
}

fn readonly(path: &Path) -> Result<()> {
    ensure!(
        statvfs(path)?.f_flag & libc::ST_RDONLY as libc::c_ulong != 0,
        "Mini A06 requires read-only input mount: {}",
        path.display()
    );
    Ok(())
}

fn scratch(output: &Path) -> Result<u64> {
    ensure!(
        output.is_absolute()
            && output.parent() == Some(Path::new("/artifacts"))
            && output.file_name().is_some()
            && !output.exists(),
        "Mini A06 fresh direct /artifacts output required"
    );
    let fs = statvfs(Path::new("/artifacts"))?;
    let free = (fs.f_bavail as u64)
        .checked_mul(fs.f_frsize as u64)
        .context("artifact free-byte overflow")?;
    ensure!(
        free >= SCRATCH_MIN,
        "Mini A06 needs at least 12GiB artifact scratch, available {free}"
    );
    Ok(free)
}

fn static_expert_abi(role: &Role) -> Result<()> {
    use cuteafd_ffi::fp8_moe::{Fp8MoeActivation, Fp8MoeMetadata, Fp8MoeWeights};
    for (suffix, format, weights) in [
        ("mxfp8", ExpertFormat::Mxfp8, Fp8MoeWeights::Mxfp8),
        ("nvfp4a4", ExpertFormat::Nvfp4, Fp8MoeWeights::Nvfp4Dynamic),
    ] {
        let expected = role
            .root
            .join("fp8")
            .join(format!("fp8-inkling2_mini-{suffix}"))
            .join("tp1");
        let resolved = crate::shared::experts::fp8::package_directory(&role.library, 1, format);
        ensure!(
            resolved == expected,
            "actual Mini native package resolver differs"
        );
        // SAFETY: CPU preflight has authenticated the exact trusted native
        // package and its runtime. Read static ABI only, never create a module.
        let metadata = unsafe { Fp8MoeMetadata::read(&resolved)? };
        let i = &metadata.info;
        ensure!(
            (i.hidden, i.slice, i.experts, i.topk, i.intermediate, i.tp)
                == (2304, 1152, 128, 8, 1152, 1)
                && i.weights == weights
                && i.activation == Fp8MoeActivation::Situ,
            "actual Mini expert ABI differs"
        );
    }
    Ok(())
}

#[test]
#[ignore = "explicit physical grant, sealed B9 role and one peer-scheduled RTX required"]
fn mini_bms_private_a06_gate1() -> Result<()> {
    // Gate1 has already passed on its frozen B8 runner. The reanchored B9
    // runner is G9-only; a Gate1 token cannot authorize a repeated launch.
    ensure!(PIN == "80e23f21b08d45a2a60a9787a565b8b13c403709",
        "historical Mini Gate1 requires its frozen B8 runner; no repeat on B9");
    // The externally scheduled launcher must provide the exact single lease
    // and matching UUID; this test never discovers, acquires or retries a GPU.
    let val = |n| std::env::var(n).ok();
    let grant = val("CUTEAFD_MINI_A06_PHYSICAL");
    let source = val("CUTEAFD_MINI_A06_SOURCE");
    let publication = val("CUTEAFD_MINI_A06_PUBLICATION");
    let gpu = val("PEERSWARM_LOCKS_HELD");
    let visible = val("CUDA_VISIBLE_DEVICES");
    let uuid = val("NVIDIA_VISIBLE_DEVICES");
    let expected_uuid = val("CUTEAFD_MINI_A06_GRANTED_UUID");
    check_grant(
        grant.as_deref(),
        source.as_deref(),
        publication.as_deref(),
        gpu.as_deref(),
        visible.as_deref(),
        uuid.as_deref(),
        expected_uuid.as_deref(),
    )?;
    ensure!(
        env("CUTEAFD_MINI_A06_IMAGE")? == IMAGE
            && std::env::var_os("LD_PRELOAD").is_none_or(|s| s.is_empty())
            && env("LD_LIBRARY_PATH")? == format!("/usr/local/cuda/lib64:{DSL_DIR}"),
        "Mini A06 runtime image/library environment differs"
    );
    let output = path("CUTEAFD_MINI_A06_OUTPUT")?;
    let free = scratch(&output)?;
    let canonical_path = path("CUTEAFD_MINI_A06_CANONICAL")?;
    let inputs = path("CUTEAFD_MINI_A06_INPUTS")?;
    let receipt_path = path("CUTEAFD_MINI_A06_ROLE_RECEIPT")?;
    let snapshot = path("CUTEAFD_MINI_A06_SNAPSHOT")?;
    let reference = path("CUTEAFD_MINI_A06_REFERENCE")?;
    for input in [
        canonical_path.as_path(),
        inputs.as_path(),
        receipt_path.as_path(),
        Path::new("/role"),
        snapshot.as_path(),
        reference.as_path(),
    ] {
        readonly(input)?;
    }
    checked(&inputs, INPUTS_SHA)?;
    let public = canonical(&canonical_path)?;
    let receipt_sha = env("CUTEAFD_MINI_A06_ROLE_RECEIPT_SHA")?;
    let role = checked_role(
        Path::new("/role"),
        &receipt_path,
        &receipt_sha,
        &public,
        &Path::new(DSL_DIR).join("libcute_dsl_runtime.so"),
    )?;
    let (view, checkpoint, cfg, precision) = check_snapshot(&snapshot)?;
    let panel = Panel::load(&reference)?;
    let prefix = prefix()?;
    std::fs::create_dir(&output)?;
    std::fs::write(
        output.join("entry.json"),
        serde_json::to_vec_pretty(&json!({
        "entry":"private Gate1, no public Ready","runner_source":env!("CUTEAFD_BUILD_COMMIT"),"base":B9,"pin":PIN,
        "publication":PUBLICATION,"inputs_sha256":INPUTS_SHA,"canonical_manifest_sha256":CANONICAL_SHA,
        "role_receipt_sha256":receipt_sha,"role_receipt":role.receipt,"image":IMAGE,"gpu":gpu,"gpu_uuid":uuid,
        "checkpoint":MODEL,"snapshot":SNAPSHOT,"reference_manifest_sha256":super::MANIFEST_SHA,
        "precision":precision,"scratch_available_bytes":free,"host_tier":"planned only; no host copy engine"}))?,
    )?;
    let mut baseline = memory_ledger::allocations();
    baseline.sort_by_key(|r| r.address);
    ensure!(
        baseline.is_empty(),
        "Mini A06 requires fresh isolated process allocation ledger"
    );
    let result = (|| {
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::INKLING2_MINI)
            .map_err(|e| anyhow::anyhow!("Mini A06 geometry already configured {e:?}"))?;
        static_expert_abi(&role)?;
        // SAFETY: all prior grant, file, static expert ABI and SHA fences
        // succeeded. This is the first load of the exact sealed native DSO.
        let native = Arc::new(unsafe { NativeLibrary::load(&role.library)? });
        let programs = native.programs()?.with_manifest_value(role.raw.clone())?;
        let info = native.cuda_device_info(0)?;
        ensure!(
            info.cuda_available != 0
                && (info.compute_capability_major, info.compute_capability_minor) == (12, 0)
                && info.integrated == 0
                && info.can_map_host_memory != 0,
            "Mini A06 requires SM120 discrete local card"
        );
        let vision = crate::shared::vision::still::Options {
            vision: cuteafd_loader::plan::MediaMode::Off,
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
            pool_tokens: Some(8192),
            kv_format: GqaRowServingLayout::I4m,
            swa_format: GqaRowServingLayout::I8,
            drafter: None,
            dflash: None,
            prefix: &prefix,
            resident_weights: ResidentWeights(u64::MAX),
            expert_usage: false,
            prewarm_graphs: false,
            vision: &vision,
            decode_graphs: false,
        };
        let prepared = prepare_bms_candidate(&native, &programs, &checkpoint, &cfg, options)?;
        let runtime = prepared.into_runtime(&native, &view, &checkpoint, options)?;
        qualify(
            runtime,
            &panel,
            &precision,
            MODEL,
            &output.join("qualification"),
        )
    })();
    // Every owning scope was dropped, including native module pins. Check even
    // when startup or qualification refused; preserve error and ledger receipt.
    let mut live = memory_ledger::allocations();
    live.sort_by_key(|r| r.address);
    let retired = live == baseline;
    std::fs::write(
        output.join("exit.json"),
        serde_json::to_vec_pretty(&json!({
        "qualification_pass":result.is_ok(),"error":result.as_ref().err().map(|e|format!("{e:#}")),
        "ledger_retired":retired,"live_allocations":format!("{live:?}")}))?,
    )?;
    ensure!(retired, "Mini A06 final process allocation ledger differs");
    result
}

#[test]
fn entry_grant_missing_and_mismatched_refuse_before_native() -> Result<()> {
    let uuid = "GPU-12345678-1234-1234-1234-123456789abc";
    let source = Some(env!("CUTEAFD_BUILD_COMMIT"));
    let call = |g, s, p, gpu, v, u, e| check_grant(g, s, p, gpu, v, u, e);
    // Do not require a universally clean test build for ordinary developer tests.
    if env!("CUTEAFD_BUILD_DIRTY") == "0" {
        assert!(
            call(
                Some("granted"),
                source,
                Some(PUBLICATION),
                Some("gpu0"),
                Some("0"),
                Some(uuid),
                Some(uuid)
            )
            .is_ok()
        );
    }
    assert!(
        call(
            None,
            source,
            Some(PUBLICATION),
            Some("gpu0"),
            Some("0"),
            Some(uuid),
            Some(uuid)
        )
        .is_err()
    );
    assert!(
        call(
            Some("granted"),
            Some("stale"),
            Some(PUBLICATION),
            Some("gpu0"),
            Some("0"),
            Some(uuid),
            Some(uuid)
        )
        .is_err()
    );
    assert!(
        call(
            Some("granted"),
            source,
            Some("old"),
            Some("gpu0"),
            Some("0"),
            Some(uuid),
            Some(uuid)
        )
        .is_err()
    );
    assert!(
        call(
            Some("granted"),
            source,
            Some(PUBLICATION),
            Some("gpu0,gpu1"),
            Some("0"),
            Some(uuid),
            Some(uuid)
        )
        .is_err()
    );
    assert!(
        call(
            Some("granted"),
            source,
            Some(PUBLICATION),
            Some("gpu0"),
            Some("0,1"),
            Some(uuid),
            Some(uuid)
        )
        .is_err()
    );
    assert!(
        call(
            Some("granted"),
            source,
            Some(PUBLICATION),
            Some("gpu0"),
            Some("0"),
            Some(uuid),
            Some("wrong")
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only exact B9 published metadata and native HF checkpoint headers"]
fn actual_b9_checkpoint_and_publication_preflight() -> Result<()> {
    checked(&path("CUTEAFD_MINI_A06_INPUTS")?, INPUTS_SHA)?;
    let public = canonical(&path("CUTEAFD_MINI_A06_CANONICAL")?)?;
    let (_, _, cfg, precision) = check_snapshot(Path::new(SNAPSHOT))?;
    let order = super::ordered_global_slots(&cfg)?;
    assert_eq!(order, [5, 11, 17, 29, 35, 41, 47, 23]);
    println!("authentic official Mini global execution order {order:?}");
    let stale: Value =
        serde_json::from_reader(File::open(path("CUTEAFD_MINI_A06_STALE_RECEIPT")?)?)?;
    assert!(
        receipt_identity(&stale).is_err(),
        "prior B6 native receipt must not pass B9"
    );
    assert!(
        checked_role(
            Path::new("/role"),
            Path::new("/absent-receipt"),
            &"0".repeat(64),
            &public,
            Path::new("/absent-runtime")
        )
        .is_err(),
        "missing role cannot load native"
    );
    println!(
        "actual B9 5194 records, exact Mini107, prior42/36 exact; real checkpoint original view, native NVFP4 0..20 / MXFP8 20..24; resolved precision {precision:?}; stale/missing receipt refused before CUDA"
    );
    Ok(())
}

#[path = "bms_g9_entry.rs"]
mod g9_entry;
