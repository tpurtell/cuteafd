//! Private ignored-test entry point for the BMS candidate; never built into the
//! daemon CLI. Dry-run validates genuine manifest/checkpoint/window metadata
//! without loading CUDA. Physical probe is separately authorized and ignored.
use super::{
    backend::{CandidateMember, CandidateRuntime},
    engine::{BmsCandidateRoles, Capacity, Engine},
    prefix::Placement,
    programs,
    storage::CacheLayout,
};
use crate::shared::{
    memory::device::Device,
    prefix::{
        budget::{host_memory, HostMemory},
        HostCopyEngine,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{
    After, FamilyLayout, MarkSlot, MarkStore, PrefixCache, PrefixConfig, PrefixFamily, RefPagePool,
    ReuseRule, SnapshotKind,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange};
use cuteafd_loader::{
    families::lfm3::{
        bms_admission::{CandidateAdmission, RequestShape},
        cache::KvFormats,
        Config,
    },
    placement::{self, families::lfm3 as shared, planner as p},
    plan::Checkpoint,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, Permissions},
    ops::Range,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    rc::Rc,
};

const CONTEXT: usize = 8192;
const ROWS: usize = 256;
const HEADS: usize = 64;
const SLOTS: usize = 2;
const MARKS: usize = 2;

fn path(name: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(name)
        .with_context(|| format!("missing {name}"))?
        .into())
}

fn env(name: &str) -> Result<String> {
    std::env::var(name).with_context(|| format!("required qualification variable {name}"))
}

fn digest_spelling(expected: &str, hex_digits: usize) -> Result<String> {
    ensure!(
        expected.len() == hex_digits && expected.bytes().all(|b| b.is_ascii_hexdigit()),
        "qualification expected digest must contain {hex_digits} hexadecimal digits"
    );
    Ok(expected.to_ascii_lowercase())
}

fn digest_env(name: &str, hex_digits: usize) -> Result<String> {
    digest_spelling(&env(name)?, hex_digits).with_context(|| format!("invalid {name}"))
}

fn check_digest(path: &Path, expected: &str) -> Result<()> {
    let expected = digest_spelling(expected, 64)?;
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    ensure!(
        format!("{:x}", hash.finalize()) == expected,
        "qualification digest mismatch: {}",
        path.display()
    );
    Ok(())
}

fn read_pinned_json(path: &Path, expected: &str) -> Result<serde_json::Value> {
    let expected = digest_spelling(expected, 64)?;
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected,
        "qualification digest mismatch: {}",
        path.display()
    );
    Ok(serde_json::from_slice(&bytes)?)
}

/// Stage an isolated, read-only copy in the authorized private scratch root.
/// The TempDir's lifetime covers library use and its empty sibling namespace
/// also excludes host-ISA redirection to a different installed DSO.
struct PrivateRole {
    _directory: tempfile::TempDir,
    library: PathBuf,
}

impl PrivateRole {
    fn stage() -> Result<Self> {
        let source = path("LFM3_BMS_NATIVE_LIB")?;
        let expected = digest_env("LFM3_BMS_NATIVE_SHA256", 64)?;
        let directory = tempfile::Builder::new()
            .prefix("lfm3-bms-role-")
            .tempdir_in(path("LFM3_BMS_ROLE_SCRATCH")?)?;
        let library = directory.path().join("libcuteafd_native.so");
        {
            let mut input = File::open(&source)?;
            let mut output = File::create_new(&library)?;
            std::io::copy(&mut input, &mut output)?;
            output.sync_all()?;
            output.set_permissions(Permissions::from_mode(0o400))?;
        }
        // Hash the private read-only copy, not the original pathname.
        check_digest(&library, &expected)?;
        ensure!(
            cuteafd_ffi::host_isa::native_library(&library) == library,
            "private role unexpectedly selected a different native variant"
        );
        Ok(Self {
            _directory: directory,
            library,
        })
    }
}

struct Fixtures {
    checkpoint: Checkpoint,
    manifest: serde_json::Value,
    tokens: Vec<u32>,
    vocab: usize,
}

impl Fixtures {
    fn open() -> Result<Self> {
        let manifest_path = path("LFM3_TEST_PROGRAMS")?;
        // Read pinned JSON once; selected inventory validates its actual ABI.
        let manifest =
            read_pinned_json(&manifest_path, &digest_env("LFM3_BMS_MANIFEST_SHA256", 64)?)?;
        let lock: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../third_party/sparkinfer.lock.json"
        )))?;
        let pinned = digest_env("LFM3_BMS_PIN", 40)?;
        ensure!(
            manifest["sparkinfer_revision"] == pinned && lock["revision"] == pinned,
            "qualification pin differs from the manifest or the compiled source lock"
        );

        let snapshot = fs::canonicalize(path("LFM3_TEST_SNAPSHOT")?)?;
        let revision = digest_env("LFM3_BMS_SNAPSHOT_REVISION", 40)?;
        let expected_suffix = PathBuf::from("models--LiquidAI--LFM3-1.7B-NVFP4")
            .join("snapshots")
            .join(&revision);
        ensure!(
            snapshot.ends_with(expected_suffix),
            "qualification requires pinned LFM3 NVFP4 HF snapshot"
        );
        let config = read_pinned_json(
            &snapshot.join("config.json"),
            &digest_env("LFM3_BMS_CONFIG_SHA256", 64)?,
        )?;
        ensure!(
            config["model_type"] == "lfm3"
                && config["quantization_config"]["quant_algo"] == "NVFP4",
            "qualification target config is not the published LFM3 NVFP4 variant"
        );
        check_digest(
            &snapshot.join("model.safetensors"),
            &digest_env("LFM3_BMS_CHECKPOINT_SHA256", 64)?,
        )?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        ensure!(
            checkpoint.config == config && checkpoint.missing_shards.is_empty(),
            "qualification checkpoint configuration or inventory differs"
        );
        let vocab = Config::parse(&checkpoint)?.vocab_size;

        let windows = read_pinned_json(
            &path("LFM3_BMS_WINDOWS")?,
            &digest_env("LFM3_BMS_WINDOWS_SHA256", 64)?,
        )?;
        let reference = &windows["reference_snapshot"];
        ensure!(
            windows["family"] == "lfm3"
                && windows["checkpoint"] == "LiquidAI/LFM3-1.7B"
                && reference["checkpoint"] == windows["checkpoint"]
                && reference["snapshot_revision"] == digest_env("LFM3_BMS_REFERENCE_REVISION", 40)?
                && reference["config_sha256"]
                    == digest_env("LFM3_BMS_REFERENCE_CONFIG_SHA256", 64)?,
            "qualification requires the pinned LFM3 vendor reference window"
        );
        // The published target's declared base model must be this reference,
        // not another checkpoint that merely shares a tokenizer.
        let card = fs::read_to_string(snapshot.join("README.md"))?;
        let expected_base = format!(
            "base_model: {}",
            windows["checkpoint"]
                .as_str()
                .context("missing checkpoint name")?
        );
        ensure!(
            card.lines().next() == Some("---"),
            "invalid model card front matter"
        );
        ensure!(
            card.lines()
                .skip(1)
                .take_while(|line| *line != "---")
                .any(|line| line.trim() == expected_base),
            "qualification target does not declare the pinned reference as its base model"
        );
        let tokenizer = windows["tokenizer_sha256"]
            .as_str()
            .context("missing tokenizer digest")?;
        ensure!(
            reference["tokenizer_sha256"] == tokenizer,
            "reference window tokenizer identities differ"
        );
        check_digest(&snapshot.join("tokenizer.json"), tokenizer)?;
        let id = env("LFM3_BMS_WINDOW")?;
        let window = windows["windows"]
            .as_array()
            .context("missing windows")?
            .iter()
            .find(|w| w["id"] == id)
            .context("unknown LFM3 qualification window")?;
        let tokens: Vec<u32> = serde_json::from_value(window["tokens"].clone())?;
        ensure!(
            tokens.len() > CONTEXT && tokens.iter().all(|&t| (t as usize) < vocab),
            "qualification needs a real window covering the 8192 boundary and continuation"
        );
        Ok(Self {
            checkpoint,
            manifest,
            tokens,
            vocab,
        })
    }

    fn inventory(&self, world: usize, full: &str) -> Result<(KvFormats, programs::Inventory)> {
        // Deliberately bypass only the private parser. Public resolve must
        // continue rejecting these BMS formats.
        ensure!(
            KvFormats::resolve(Some(full.parse()?), None).is_err(),
            "unexpected public BMS option activation"
        );
        let mut formats = KvFormats::default();
        formats.full = cuteafd_core::GqaRowServingLayout::parse_unrotated_bms(full)?;
        let inv = programs::inventory_bms_candidate(&self.manifest, world, formats)?;
        ensure!(
            inv.rows >= ROWS && inv.head_rows >= HEADS,
            "role lacks probe capacity"
        );
        ensure!(
            programs::inventory(&self.manifest, world, formats).is_err(),
            "unexpected public BMS enable"
        );
        Ok((formats, inv))
    }
}

fn solve(
    f: &Fixtures,
    formats: KvFormats,
    samples: &[(u64, u64)],
    host: HostMemory,
    scratch: usize,
    logical: Option<u64>,
    host_prefix: Option<(u64, u64)>,
) -> Result<(Capacity, RequestShape, CandidateAdmission, p::ResolvedPlan)> {
    let world = samples.len();
    let mut budgets = Vec::new();
    for (rank, &(free, total)) in samples.iter().enumerate() {
        budgets.push(p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: total,
            logical_bytes: logical.unwrap_or(total).min(total),
            headroom: placement::reserve::gpu("lfm3"),
            baseline: p::Baseline::Sampled {
                free,
                phase: p::Phase::Load,
                source: "post-selected-module, pre-arena witness".into(),
            },
        });
    }
    budgets.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: host.total,
        logical_bytes: host.total,
        headroom: placement::reserve::host(host.total, placement::reserve::DEFAULT_HOST_FLOOR),
        baseline: p::Baseline::Sampled {
            free: host.available,
            phase: p::Phase::Load,
            source: "host witness".into(),
        },
    });
    let graphs = (0..world)
        .map(placement::graph_reserve::disabled)
        .collect::<Vec<_>>();
    let plan = shared::solve_bms_candidate(
        &f.checkpoint,
        shared::Settings {
            formats,
            context: p::Context::pinned(CONTEXT as u64),
            pool: Some((SLOTS * CONTEXT) as u64),
            target: None,
            slots: SLOTS,
            rows: ROWS,
            head_rows: HEADS,
            mark_slots: MARKS,
            device_sampling: false,
            peer_diagnostics: cuteafd_loader::serving_capacity::peer_wait_diagnostics(),
            weight_limit: crate::shared::memory::budget::resident_weight_limit(),
            host_prefix,
            graphs: &graphs,
        },
        budgets,
        scratch,
        HEADS,
    )?;
    let pages = usize::try_from(plan.pool_tokens / 64)?;
    let shape = RequestShape {
        slots: SLOTS,
        pages,
        mark_slots: MARKS,
        rows: ROWS,
        head_rows: HEADS,
        context: CONTEXT,
        decode_rows: HEADS,
        prefill_waves: 1,
    };
    let admission = CandidateAdmission::new(
        &Config::parse(&f.checkpoint)?,
        formats,
        world,
        shape,
        scratch,
    )?;
    for rank in &admission.ranks {
        rank.verify_plan(&plan.facts.allocations)?;
    }
    Ok((
        Capacity {
            pages,
            sequences: SLOTS,
            marks: MARKS,
            rows: ROWS,
            head_rows: HEADS,
            context: CONTEXT,
        },
        shape,
        admission,
        plan,
    ))
}

/// Derive the diagnostic host retention class sizes from the actual candidate
/// cache constructor, rather than multiplying an unrotated K1 record size.
fn planned_host_layout(
    f: &Fixtures,
    formats: KvFormats,
    world: usize,
    shape: RequestShape,
    admission: &CandidateAdmission,
) -> Result<FamilyLayout> {
    let cfg = Config::parse(&f.checkpoint)?;
    let layouts = (0..world)
        .map(|rank| CacheLayout::new_bms_candidate(&cfg, formats, world, rank, shape, admission))
        .collect::<Result<Vec<_>>>()?;
    for layout in &layouts {
        ensure!(
            layout.pages == shape.pages
                && layout.slots == shape.slots
                && layout.identity == admission.identity,
            "candidate layout drift"
        );
    }
    let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::CarriedByMark,
        page_rows: 64,
        pages: shape.pages,
        page_bytes: layouts.iter().map(|l| l.page_bytes).sum(),
        mark_bytes: layouts.iter().map(|l| l.mark_bytes).sum(),
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: Default::default(),
    };
    ensure!(
        layout.host_geometry() == admission.host_geometry,
        "runtime page/mark classes differ from host admission"
    );
    Ok(layout)
}

/// Bounded retained conversations at the admitted context plus the shared
/// geometry's prescribed overage, with no live host-memory discovery.
fn host_probe_config(layout: &FamilyLayout) -> Result<cuteafd_hostcache::config::Config> {
    let geometry = layout.host_geometry();
    let chunk_bytes = geometry.chunk_bytes();
    let bytes = geometry
        .required_bytes(CONTEXT as u64, SLOTS as u64, chunk_bytes)
        .context("host prefix quota overflow")?;
    let host = cuteafd_hostcache::config::Config {
        bytes,
        chunk_bytes,
        min_tokens: 1,
        max_tokens: CONTEXT as u32,
        ..Default::default()
    };
    host.validate()?;
    Ok(host)
}

fn verify_host_owners(
    admission: &CandidateAdmission,
    plan: &p::ResolvedPlan,
    host: &cuteafd_hostcache::config::Config,
) -> Result<()> {
    let owners = admission.host_prefix_owners(host.bytes)?;
    let actual = plan
        .facts
        .allocations
        .iter()
        .filter(|a| a.id.starts_with("lfm3.host-prefix."))
        .collect::<Vec<_>>();
    ensure!(
        actual.len() == owners.len() && owners.len() as u64 == host.bytes / host.chunk_bytes,
        "missing or duplicate host-prefix chunk"
    );
    for owner in owners {
        ensure!(
            actual
                .iter()
                .filter(|a| a.id == owner.id
                    && a.location == p::Location::PINNED
                    && a.bytes == owner.bytes
                    && a.bytes == host.chunk_bytes
                    && a.view.is_none()
                    && a.lifetime == owner.lifetime
                    && a.category == owner.category)
                .count()
                == 1,
            "host prefix chunk drift: {}",
            owner.id
        );
    }
    Ok(())
}

fn host_config_for_candidate(
    f: &Fixtures,
    formats: KvFormats,
    world: usize,
    scratch: usize,
) -> Result<(FamilyLayout, cuteafd_hostcache::config::Config)> {
    let shape = RequestShape {
        slots: SLOTS,
        pages: SLOTS * CONTEXT / 64,
        mark_slots: MARKS,
        rows: ROWS,
        head_rows: HEADS,
        context: CONTEXT,
        decode_rows: HEADS,
        prefill_waves: 1,
    };
    let admission = CandidateAdmission::new(
        &Config::parse(&f.checkpoint)?,
        formats,
        world,
        shape,
        scratch,
    )?;
    let layout = planned_host_layout(f, formats, world, shape, &admission)?;
    let host = host_probe_config(&layout)?;
    Ok((layout, host))
}

#[test]
#[ignore = "real checkpoint and role; deterministic CPU host-prefix admission only"]
fn bms_qualification_host_plan_dry_run() -> Result<()> {
    let f = Fixtures::open()?;
    let _role = PrivateRole::stage()?;
    let memory = HostMemory {
        total: 128 << 30,
        available: 96 << 30,
    };
    for world in [1, 2] {
        let samples = vec![(94 << 30, 96 << 30); world];
        for full in ["i4m", "i8:i4m"] {
            let (formats, inv) = f.inventory(world, full)?;
            let (expected_layout, host) =
                host_config_for_candidate(&f, formats, world, inv.scratch_bytes)?;
            let (_, _, _, baseline) =
                solve(&f, formats, &samples, memory, inv.scratch_bytes, None, None)?;
            let (cap, shape, admission, plan) = solve(
                &f,
                formats,
                &samples,
                memory,
                inv.scratch_bytes,
                None,
                Some((host.bytes, host.chunk_bytes)),
            )?;
            let runtime_layout = planned_host_layout(&f, formats, world, shape, &admission)?;
            ensure!(
                cap.pages == expected_layout.pages
                    && runtime_layout.host_geometry() == expected_layout.host_geometry()
                    && plan.pool_tokens == baseline.pool_tokens,
                "host-prefix pricing unexpectedly changes pinned device geometry"
            );
            verify_host_owners(&admission, &plan, &host)?;
            let base = baseline
                .facts
                .allocations
                .iter()
                .filter(|a| a.view.is_none())
                .collect::<Vec<_>>();
            let revised = plan
                .facts
                .allocations
                .iter()
                .filter(|a| a.view.is_none() && !a.id.starts_with("lfm3.host-prefix."))
                .collect::<Vec<_>>();
            ensure!(
                base.len() == revised.len()
                    && base.iter().all(|a| revised
                        .iter()
                        .filter(|b| a.id == b.id && a.location == b.location && a.bytes == b.bytes)
                        .count()
                        == 1),
                "host prefix duplicated or changed a non-host-chunk owner"
            );
            let bad = solve(
                &f,
                formats,
                &samples,
                memory,
                inv.scratch_bytes,
                None,
                Some((host.bytes, host.chunk_bytes + 1)),
            );
            ensure!(
                bad.err()
                    .context("wrong host chunk admitted")?
                    .to_string()
                    .contains("host-prefix chunk differs"),
                "wrong host chunk refusal"
            );
            println!("CPU host plan {full} TP{world}: page={} mark={} chunk={} quota={} whole_chunks={} pages={}; no pinned copy or CUDA",
                runtime_layout.page_bytes, runtime_layout.mark_bytes, host.chunk_bytes, host.bytes,
                host.bytes / host.chunk_bytes, cap.pages);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real checkpoint, linked manifest and vendor fidelity window; CPU only"]
fn bms_qualification_dry_run() -> Result<()> {
    let fixtures = Fixtures::open()?;
    // Verify the copied linked artifact without loading or executing it.
    let _role = PrivateRole::stage()?;
    // Exercise the actual shared seal planner on real token slices.
    for frontier in [64, 65, 128, CONTEXT] {
        let mut start = 0;
        let mut packed = Vec::new();
        let mut sealed = Vec::new();
        while start < frontier {
            let end = cuteafd_core::prefill_unit_end(start, frontier, ROWS)?;
            let seals = cuteafd_core::prefill_seals(start..end, frontier)?;
            packed.extend_from_slice(&fixtures.tokens[start..end]);
            sealed.extend(seals.before);
            sealed.extend(seals.after);
            start = end;
        }
        assert_eq!(packed, fixtures.tokens[..frontier]);
        assert_eq!(sealed, (0..frontier / 64).collect::<Vec<_>>());
        let resume = cuteafd_core::prefill_unit_end(frontier, frontier + 1, ROWS)?;
        assert_eq!(resume, frontier + 1);
        let next = cuteafd_core::prefill_seals(frontier..resume, resume)?;
        assert!(next.is_empty());
        println!(
            "dry-run real frontier {frontier}: {} sealed pages; next token {}",
            sealed.len(),
            fixtures.tokens[frontier]
        );
    }
    for world in [1, 2] {
        for full in ["i4m", "i8:i4m"] {
            let (formats, inv) = fixtures.inventory(world, full)?;
            let host = HostMemory {
                total: 128 << 30,
                available: 96 << 30,
            };
            let samples = vec![(94 << 30, 96 << 30); world];
            let (capacity, _, admission, plan) = solve(
                &fixtures,
                formats,
                &samples,
                host,
                inv.scratch_bytes,
                None,
                None,
            )?;
            assert_eq!(capacity.pages, SLOTS * CONTEXT / 64);
            assert_eq!(plan.served_context(), CONTEXT as u64);
            assert_eq!(admission.ranks.len(), world);
            let mut denied = samples;
            denied[world - 1].0 = 256 << 20;
            assert!(solve(
                &fixtures,
                formats,
                &denied,
                host,
                inv.scratch_bytes,
                None,
                None
            )
            .is_err());
            println!(
                "dry-run {full} TP{world} exact owners, {} pages; G8–G11 unmeasured",
                capacity.pages
            );
        }
    }
    Ok(())
}

/// One real page-bounded unit, using a fresh live-generation witness and
/// copying logits before the workspace can be reused. No speculative claim.
fn append(
    runtime: &mut CandidateRuntime<'_, '_>,
    library: &NativeLibrary,
    p: &mut Placement,
    pool: &RefPagePool,
    tokens: &[u32],
    call_end: Option<usize>,
    head: Option<Range<usize>>,
) -> Result<Vec<f32>> {
    let start = p.len;
    let slot = p.slot;
    let pages = p.pages[..(start + tokens.len()).div_ceil(64)]
        .iter()
        .map(|&page| (page, pool.generation(page)))
        .collect::<Vec<_>>();
    let mut member = CandidateMember {
        placement: p,
        tokens,
        start,
        slot,
        pages: &pages,
        call_end,
    };
    runtime
        .append(
            std::slice::from_mut(&mut member),
            pool,
            call_end.is_none(),
            head,
        )?
        .map(|logits| logits.to_host(library))
        .transpose()
        .map(Option::unwrap_or_default)
}

#[test]
#[ignore = "physical RTX probe; requires explicit master integration + hardware lease"]
fn bms_qualification_native_prefix_probe() -> Result<()> {
    // No driver load until all fixture, authorization, and role-digest checks pass.
    ensure!(
        env("LFM3_BMS_PHYSICAL")?.as_str() == "authorized",
        "physical qualification not authorized"
    );
    let f = Fixtures::open()?;
    let devices = env("LFM3_BMS_DEVICES")?
        .split(',')
        .map(str::parse::<i32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (formats, inv) = f.inventory(devices.len(), &env("LFM3_BMS_FULL")?)?;
    let role = PrivateRole::stage()?;
    // SAFETY: operator selected the trusted, ABI-compatible native build by
    // digest; the same verified read-only private copy is loaded. NativeLibrary
    // checks bootstrap symbols/geometry, and program binding verifies the
    // selected manifest contracts/symbols before any rank launch.
    let library = unsafe { NativeLibrary::load(&role.library) }?;
    ensure!(
        library.loaded_path() == role.library,
        "native role path drift"
    );
    let programs = library
        .programs()?
        .with_manifest_value(f.manifest.clone())?;
    let roles = BmsCandidateRoles::bind(&programs, &devices, formats, ROWS, CONTEXT)?;
    ensure!(
        roles.scratch == inv.scratch_bytes,
        "bound/manifest scratch drift"
    );
    // Sample exactly after all selected modules have been bound, before allocating owners.
    let samples = devices
        .iter()
        .map(|&id| {
            Device {
                library: &library,
                id,
            }
            .run(|| {
                let (free, total) = library.cuda_memory_info()?;
                Ok((free as u64, total as u64))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (cap, shape, admission, plan) = solve(
        &f,
        formats,
        &samples,
        host_memory()?,
        roles.scratch,
        cuteafd_ffi::coordinator_gpu_budget().map(|cap| cap.0),
        None,
    )?;
    let (mut engine, seals) =
        Engine::open_bms_admitted(roles, &f.checkpoint, &cap, shape, &admission, &plan)?;
    super::serve::reconcile_runtime_inventory(
        &plan.facts.allocations,
        &engine.inventory(&devices)?.receipts,
    )?;
    let prefix = engine.prefix()?;
    let mut pool = RefPagePool::new(cap.pages, 64);
    // Probe the open-page mark/COW at 65, then seal together with the continuation.
    let end = 128usize;
    let frontier = 65;
    let mut source = Placement {
        pages: pool.alloc_for(0..end.div_ceil(64))?,
        slot: 0,
        len: 0,
    };
    prefix
        .bind(&mut source)
        .map_err(anyhow::Error::from_boxed)?;
    let mut runtime = CandidateRuntime::new(&mut engine, seals, CONTEXT)?;
    append(
        &mut runtime,
        &library,
        &mut source,
        &pool,
        &f.tokens[..frontier],
        Some(frontier),
        None,
    )?;
    prefix
        .capture(MarkSlot(0), &source, frontier)
        .map_err(anyhow::Error::from_boxed)?;
    let fork = pool.fork(&source.pages, frontier, end.div_ceil(64))?;
    if let Some(copy) = fork.copy {
        prefix.copy_rows(copy).map_err(anyhow::Error::from_boxed)?;
    }
    let mut restored = Placement {
        pages: fork.pages,
        slot: 1,
        len: 0,
    };
    prefix
        .bind(&mut restored)
        .map_err(anyhow::Error::from_boxed)?;
    prefix
        .restore(Some(MarkSlot(0)), &mut restored, frontier)
        .map_err(anyhow::Error::from_boxed)?;
    let rows = &f.tokens[frontier..end];
    let mut direct = Vec::new();
    for token in rows {
        direct.extend(append(
            &mut runtime,
            &library,
            &mut source,
            &pool,
            std::slice::from_ref(token),
            None,
            Some(0..1),
        )?);
    }
    let resumed = append(
        &mut runtime,
        &library,
        &mut restored,
        &pool,
        rows,
        None,
        Some(0..rows.len()),
    )?;
    ensure!(
        direct.len() == rows.len() * f.vocab
            && direct
                .iter()
                .zip(&resumed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && direct.len() == resumed.len(),
        "restored open-page logits differ"
    );
    prefix
        .capture(MarkSlot(0), &source, end)
        .map_err(anyhow::Error::from_boxed)?;
    prefix
        .capture(MarkSlot(1), &restored, end)
        .map_err(anyhow::Error::from_boxed)?;
    prefix.drain().map_err(anyhow::Error::from_boxed)?;
    drop(runtime);
    for rank in &engine.ranks {
        let mut marks = Vec::new();
        for i in [0, 1] {
            let buffer = rank.cache.mark(i)?;
            let mut out = vec![0u8; buffer.bytes];
            // SAFETY: retained mark extent and producing stream joined by prefix.drain.
            rank.stream
                .device
                .run(|| unsafe { library.copy_d2h(&mut out, buffer, rank.stream.raw) })?;
            marks.push(out);
        }
        ensure!(
            marks[0] == marks[1],
            "restored terminal mark differs on rank {}",
            rank.index
        );
    }
    println!("private native probe: prefix/COW 65->128 singleton vs committed batch exact, retained owner receipts agree; host offload, strict spec, fidelity and G11 not measured");
    Ok(())
}

/// Separate ignored host-tier probe. The same actual PrefixFamily, registered
/// rank owners and shared lifecycle as serving, but no scheduler activation.
/// This is a short context diagnostic, not generated-row fidelity.
#[test]
#[ignore = "physical RTX host retention probe; separately authorized hardware lease"]
fn bms_qualification_host_prefix_probe() -> Result<()> {
    ensure!(
        env("LFM3_BMS_PHYSICAL")? == "authorized" && env("LFM3_BMS_HOST_PHYSICAL")? == "authorized",
        "physical host prefix qualification not authorized"
    );
    let f = Fixtures::open()?;
    let devices = env("LFM3_BMS_DEVICES")?
        .split(',')
        .map(str::parse::<i32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (formats, inv) = f.inventory(devices.len(), &env("LFM3_BMS_FULL")?)?;
    let (planned_layout, host) =
        host_config_for_candidate(&f, formats, devices.len(), inv.scratch_bytes)?;
    let role = PrivateRole::stage()?;
    // SAFETY: as in the existing physical probe, the operator selected the
    // trusted ABI-compatible DSO by digest and the verified private copy is
    // retained. No driver load until fixture and authorization checks pass.
    let library = unsafe { NativeLibrary::load(&role.library) }?;
    ensure!(
        library.loaded_path() == role.library,
        "native role path drift"
    );
    let programs = library
        .programs()?
        .with_manifest_value(f.manifest.clone())?;
    let roles = BmsCandidateRoles::bind(&programs, &devices, formats, ROWS, CONTEXT)?;
    ensure!(roles.scratch == inv.scratch_bytes, "bound scratch drift");
    let samples = devices
        .iter()
        .map(|&id| {
            Device {
                library: &library,
                id,
            }
            .run(|| {
                let (free, total) = library.cuda_memory_info()?;
                Ok((free as u64, total as u64))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let (cap, shape, admission, plan) = solve(
        &f,
        formats,
        &samples,
        host_memory()?,
        roles.scratch,
        cuteafd_ffi::coordinator_gpu_budget().map(|cap| cap.0),
        Some((host.bytes, host.chunk_bytes)),
    )?;
    verify_host_owners(&admission, &plan, &host)?;
    let (mut engine, seals) =
        Engine::open_bms_admitted(roles, &f.checkpoint, &cap, shape, &admission, &plan)?;
    super::serve::reconcile_runtime_inventory(
        &plan.facts.allocations,
        &engine.inventory(&devices)?.receipts,
    )?;
    let prefix = engine.prefix()?;
    let layout = prefix.layout();
    ensure!(
        layout.host_geometry() == planned_layout.host_geometry()
            && layout.pages == cap.pages
            && layout.rule == ReuseRule::EXACT
            && layout.open_page == cuteafd_core::prefix::OpenPageRows::CarriedByMark
            && prefix.record_format() == admission.identity,
        "physical host geometry or identity differs from admission"
    );

    // Identical owner registration to Runtime::prefix_cache, without
    // constructing the public scheduler Backend (which refuses BMS).
    let copy_owners = engine
        .ranks
        .iter()
        .flat_map(|r| {
            std::iter::once(r.cache.paged.clone()).chain(r.cache.marks.iter().map(Rc::clone))
        })
        .collect();
    let copy = HostCopyEngine::registered_owned(&library, copy_owners)?;
    // Exercise the actual W32 registry before host-cache construction. These
    // are real header-inclusive page and whole mark arena subviews, not a
    // synthetic copy. The shared PrefixCache::host_store independently checks
    // every actual snapshot segment on capture before issuing its store.
    let mut registration = Vec::new();
    for page in [0, 1] {
        let ranges = prefix.page_segments(page);
        ensure!(ranges.iter().map(|r| r.bytes).sum::<usize>() == layout.page_bytes,
            "registered LFM3 page extents differ from host class");
        registration.extend(ranges);
    }
    for slot in 0..cap.marks {
        let ranges = prefix.mark_segments(MarkSlot(u32::try_from(slot)?));
        ensure!(ranges.iter().map(|r| r.bytes).sum::<usize>() == layout.mark_bytes,
            "registered LFM3 mark extents differ from host class");
        registration.extend(ranges);
    }
    copy.check_registered(&registration)?;
    println!("W32 host registration preflight: {} real page/mark ranges, {} bytes, {} marks",
        registration.len(), registration.iter().map(|r| r.bytes).sum::<usize>(), cap.marks);
    let mut cache: PrefixCache<HostCopyEngine<'_>> = PrefixCache::new(
        layout,
        PrefixConfig {
            entries: 2,
            mark_slots: cap.marks,
            keep_logits: true,
            min_tokens: 1,
        },
        Some((host.clone(), copy)),
    )?;
    ensure!(cache.host_config() == Some(&host), "live host config drift");
    let retained = engine
        .ranks
        .iter()
        .map(|r| (r.cache.clone(), r.stream.clone()))
        .collect::<Vec<_>>();
    let mut runtime = CandidateRuntime::new(&mut engine, seals, CONTEXT)?;
    let frontier = 65;
    let end = 128;
    let mut cold = cache
        .admit_cold(&prefix, frontier, end, |pages| Placement {
            pages,
            slot: 0,
            len: 0,
        })?
        .placement;
    append(
        &mut runtime,
        &library,
        &mut cold,
        cache.pool(),
        &f.tokens[..frontier],
        Some(frontier),
        None,
    )?;
    let mut direct = Vec::new();
    for token in &f.tokens[frontier..end] {
        direct.extend(append(
            &mut runtime,
            &library,
            &mut cold,
            cache.pool(),
            std::slice::from_ref(token),
            None,
            Some(0..1),
        )?);
    }

    // While both marks are free, record actual canonical terminal marks and
    // both fully sealed physical pages (header-inclusive), never stale tails.
    // Capture into temporary slot zero only when no PrefixCache mark is live.
    let read_state = |p: &Placement| -> Result<Vec<Vec<u8>>> {
        prefix
            .capture(MarkSlot(0), p, end)
            .map_err(anyhow::Error::from_boxed)?;
        prefix.drain().map_err(anyhow::Error::from_boxed)?;
        let mut state = Vec::new();
        for (rank, stream) in &retained {
            let read = |buffer: cuteafd_ffi::CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut bytes = vec![0u8; buffer.bytes];
                // SAFETY: these buffers come from retained rank allocations;
                // producing rank streams and mark copies have been drained.
                stream
                    .device
                    .run(|| unsafe { library.copy_d2h(&mut bytes, buffer, stream.raw) })?;
                Ok(bytes)
            };
            state.push(read(rank.mark(0)?)?);
            for &page in &p.pages[..end.div_ceil(64)] {
                for (layer, plane) in rank.layout.layers.iter().enumerate() {
                    if matches!(plane, super::storage::Plane::Paged { .. }) {
                        for range in rank.layout.page_ranges(layer, page as usize, 64)? {
                            let buffer = crate::shared::prefix::view(
                                rank.paged.buffer,
                                range.start,
                                range.len(),
                            )?;
                            state.push(read(buffer)?);
                        }
                    }
                }
            }
        }
        Ok(state)
    };
    ensure!(
        cache.stats().marks_in_use == 0,
        "temporary mark is not free"
    );
    let expected = read_state(&cold)?;
    cache.release(&prefix, &cold.pages)?;

    // Capture a fresh identical causal prefix, never continue a placement
    // whose writable page is retained by a snapshot.
    let mut stored = cache
        .admit_cold(&prefix, frontier, end, |pages| Placement {
            pages,
            slot: 0,
            len: 0,
        })?
        .placement;
    let logits = append(
        &mut runtime,
        &library,
        &mut stored,
        cache.pool(),
        &f.tokens[..frontier],
        Some(frontier),
        Some(frontier - 1..frontier),
    )?;
    ensure!(
        logits.len() == f.vocab && logits.iter().all(|x| x.is_finite()),
        "retained predictor row missing or nonfinite"
    );
    ensure!(
        cache.capture(
            &prefix,
            SnapshotKind::Prompt,
            &f.tokens[..frontier],
            &stored,
            After::from_logits(&logits, true)
        )?,
        "host snapshot not retained"
    );
    cache.release(&prefix, &stored.pages)?;
    cache.clear(&prefix)?;
    // clear evicts device snapshots through the shared lifecycle, respecting
    // the configured store copy wait. A failed/uncached store fails this probe.
    cache.tick();
    let evicted = cache.stats();
    ensure!(
        cache.pool().free() == cap.pages
            && evicted.host.as_ref().is_some_and(|h| h.stores_completed > 0
                && h.stores_failed == 0
                && h.evict_drops_uncached == 0),
        "no completed host store with device pages evicted"
    );

    let mut admission = cache.admit(&prefix, &f.tokens[..end], end, false, |pages| Placement {
        pages,
        slot: 1,
        len: 0,
    })?;
    ensure!(
        admission.resume == frontier
            && admission.source.as_ref().is_some_and(|s| s.host
                && !s.partial
                && s.frontier == frontier
                && s.approximate_from.is_none())
            && cache.stats().host.as_ref().is_some_and(|h| h.restores > 0
                && h.restore_timeouts == 0
                && h.restore_failures == 0),
        "not an exact shared host promotion"
    );
    let mut resumed = Vec::new();
    for token in &f.tokens[frontier..end] {
        resumed.extend(append(
            &mut runtime,
            &library,
            &mut admission.placement,
            cache.pool(),
            std::slice::from_ref(token),
            None,
            Some(0..1),
        )?);
    }
    ensure!(
        direct.len() == (end - frontier) * f.vocab
            && direct.len() == resumed.len()
            && direct
                .iter()
                .zip(&resumed)
                .all(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits()),
        "host restore scalar continuation differs or is nonfinite"
    );
    // Evict any promoted retained entry, not the live request, before the
    // temporary mark oracle writes its owned slot.
    cache.clear(&prefix)?;
    ensure!(
        cache.stats().marks_in_use == 0,
        "temporary mark is not free after restore"
    );
    ensure!(
        expected == read_state(&admission.placement)?,
        "host restore terminal sealed pages or canonical marks differ"
    );
    cache.release(&prefix, &admission.placement.pages)?;
    ensure!(
        cache.pool().free() == cap.pages,
        "device page references leaked"
    );
    drop(runtime);
    println!("private host prefix probe 65->128 exact continuation and terminal bytes; plan quota={} chunk={} stats={}",
        host.bytes, host.chunk_bytes, serde_json::to_string(&cache.stats())?);
    Ok(())
}


/// Real checkpoint and canonical B9 manifest geometry, CPU address-extents
/// only. This does not stage or authenticate a linked native role, load
/// CUDA, allocate device owners, or qualify host transfers.
#[test]
#[ignore = "authentic pinned canonical manifest and checkpoint; CPU-only registration plan"]
fn bms_qualification_host_registration_plan_dry_run() -> Result<()> {
    use crate::shared::prefix::check_snapshot_registration_for_test;
    use cuteafd_ffi::CuteafdDeviceBuffer;
    let f = Fixtures::open()?;
    let cfg = Config::parse(&f.checkpoint)?;
    for world in [1, 2] {
        for full in ["i4m", "i8:i4m"] {
            let (formats, inv) = f.inventory(world, full)?;
            let (_, host) = host_config_for_candidate(&f, formats, world, inv.scratch_bytes)?;
            let samples = vec![(94 << 30, 96 << 30); world];
            let memory = HostMemory { total: 128 << 30, available: 96 << 30 };
            let (cap, shape, admission, plan) = solve(&f, formats, &samples, memory,
                inv.scratch_bytes, None, Some((host.bytes, host.chunk_bytes)))?;
            ensure!(cap.pages == SLOTS * CONTEXT / 64, "unexpected CPU owner pool");
            verify_host_owners(&admission, &plan, &host)?;
            let family = planned_host_layout(&f, formats, world, shape, &admission)?;
            ensure!(family.open_page == cuteafd_core::prefix::OpenPageRows::CarriedByMark,
                "LFM3 registration fixture needs carried-open-page marks");
            // Nonoverlapping abstract address ranges, not device pointers.
            // Geometry and exact subrange offsets come only from the real
            // checkpoint/cache constructor. Regions checks metadata alone.
            let mut next = 1u64 << 32;
            let mut owners = Vec::new();
            let mut pages_only = Vec::new();
            let mut ranges = Vec::<DeviceRange>::new();
            let mut marks = Vec::<DeviceRange>::new();
            let mut reserve = |bytes: usize, rank: usize| -> Result<CuteafdDeviceBuffer> {
                let addr = next;
                next = next.checked_add(u64::try_from(bytes)?)
                    .and_then(|x| x.checked_add(1 << 20)).context("abstract extent overflow")?;
                Ok(CuteafdDeviceBuffer { ptr: addr as *mut std::ffi::c_void,
                    bytes, device_id: i32::try_from(rank)?, flags: 0 })
            };
            for rank in 0..world {
                let layout = CacheLayout::new_bms_candidate(&cfg, formats, world, rank, shape, &admission)?;
                let page = reserve(shared::full_kv_backing(layout.page_bytes, shape.pages)?, rank)?;
                let mark = reserve(layout.mark_bytes.checked_mul(shape.mark_slots).context("mark extent overflow")?, rank)?;
                owners.extend([page, mark]);
                pages_only.push(page);
                for page_index in [0, 1, shape.pages - 1] {
                    let before = ranges.len();
                    for (layer, plane) in layout.layers.iter().enumerate() {
                        if matches!(plane, super::storage::Plane::Paged { .. }) {
                            for span in layout.page_ranges(layer, page_index, 64)? {
                                ensure!(span.end <= page.bytes, "header-inclusive LFM3 extent outside admitted page backing");
                                ranges.push(DeviceRange { addr: page.ptr as u64 + span.start as u64, bytes: span.len() });
                            }
                        }
                    }
                    ensure!(ranges[before..].iter().map(|r| r.bytes).sum::<usize>() == layout.page_bytes,
                        "LFM3 full page spans disagree with host class");
                }
                for slot in 0..shape.mark_slots {
                    marks.push(DeviceRange { addr: mark.ptr as u64 + (slot * layout.mark_bytes) as u64,
                        bytes: layout.mark_bytes });
                }
            }
            check_snapshot_registration_for_test(&pages_only, &ranges)?;
            let mut all_ranges = ranges;
            all_ranges.extend(marks.iter().copied());
            check_snapshot_registration_for_test(&owners, &all_ranges)?;
            ensure!(check_snapshot_registration_for_test(&pages_only, &all_ranges).is_err(),
                "W32 registration oracle accepted omitted LFM3 mark arena");
            // A registration covering the first mark but not the second
            // must also refuse, with all other real planned owners retained.
            let mut short = owners.clone();
            short[1].bytes = marks[0].bytes;
            ensure!(check_snapshot_registration_for_test(&short, &all_ranges).is_err(),
                "W32 registration oracle accepted truncated LFM3 mark arena");
            println!("W32 CPU LFM3 {full} TP{world}: {} abstract ranges checked; omitted/truncated mark refused; no CUDA or linked-role claim", all_ranges.len());
        }
    }
    Ok(())
}
