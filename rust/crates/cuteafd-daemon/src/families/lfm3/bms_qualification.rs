//! Private ignored-test entry point for the BMS candidate; never built into the
//! daemon CLI. Dry-run validates genuine manifest/checkpoint/window metadata
//! without loading CUDA. Physical probe is separately authorized and ignored.
use super::{
    backend::{CandidateMember, CandidateRuntime},
    engine::{BmsCandidateRoles, Capacity, Engine},
    prefix::Placement,
    programs,
};
use crate::shared::{
    memory::device::Device,
    prefix::budget::{host_memory, HostMemory},
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily, RefPagePool};
use cuteafd_ffi::NativeLibrary;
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
    ops::Range,
    path::{Path, PathBuf},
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

fn check_digest(path: &Path, expected: &str) -> Result<()> {
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    ensure!(
        format!("{:x}", hash.finalize()) == expected,
        "qualification role digest mismatch: {}",
        path.display()
    );
    Ok(())
}

struct Fixtures {
    checkpoint: Checkpoint,
    manifest: serde_json::Value,
    tokens: Vec<u32>,
}

impl Fixtures {
    fn open() -> Result<Self> {
        let manifest = path("LFM3_TEST_PROGRAMS")?;
        check_digest(&manifest, &std::env::var("LFM3_BMS_MANIFEST_SHA256")?)?;
        let manifest = programs::manifest(&manifest)?;
        ensure!(
            manifest["sparkinfer_revision"] == std::env::var("LFM3_BMS_PIN")?,
            "qualification pin mismatch"
        );
        let snapshot = path("LFM3_TEST_SNAPSHOT")?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        let windows: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(path("LFM3_BMS_WINDOWS")?)?)?;
        ensure!(
            windows["family"] == "lfm3" && windows["checkpoint"] == "LiquidAI/LFM3-1.7B",
            "qualification requires the real LFM3 vendor window"
        );
        let tokenizer = windows["tokenizer_sha256"]
            .as_str()
            .context("missing tokenizer digest")?;
        check_digest(&snapshot.join("tokenizer.json"), tokenizer)?;
        let id = std::env::var("LFM3_BMS_WINDOW")?;
        let window = windows["windows"]
            .as_array()
            .context("missing windows")?
            .iter()
            .find(|w| w["id"] == id)
            .context("unknown LFM3 qualification window")?;
        let tokens: Vec<u32> = serde_json::from_value(window["tokens"].clone())?;
        ensure!(
            tokens.len() > CONTEXT && tokens.iter().all(|&t| t < 128000),
            "qualification needs a real window covering the 8192 boundary and continuation"
        );
        Ok(Self {
            checkpoint,
            manifest,
            tokens,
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
            host_prefix: None,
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

#[test]
#[ignore = "requires real checkpoint, linked manifest and vendor fidelity window; CPU only"]
fn bms_qualification_dry_run() -> Result<()> {
    let fixtures = Fixtures::open()?;
    for world in [1, 2] {
        for full in ["i4m", "i8:i4m"] {
            let (formats, inv) = fixtures.inventory(world, full)?;
            let host = HostMemory {
                total: 128 << 30,
                available: 96 << 30,
            };
            let samples = vec![(94 << 30, 96 << 30); world];
            let (capacity, _, admission, plan) =
                solve(&fixtures, formats, &samples, host, inv.scratch_bytes, None)?;
            assert_eq!(capacity.pages, SLOTS * CONTEXT / 64);
            assert_eq!(plan.served_context(), CONTEXT as u64);
            assert_eq!(admission.ranks.len(), world);
            for frontier in [64, 65, 128, CONTEXT] {
                assert!(fixtures.tokens.get(..frontier).is_some());
            }
            let mut denied = samples;
            denied[world - 1].0 = 256 << 20;
            assert!(solve(&fixtures, formats, &denied, host, inv.scratch_bytes, None).is_err());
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
        std::env::var("LFM3_BMS_PHYSICAL")?.as_str() == "authorized",
        "physical qualification not authorized"
    );
    let f = Fixtures::open()?;
    let devices = std::env::var("LFM3_BMS_DEVICES")?
        .split(',')
        .map(str::parse::<i32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (formats, inv) = f.inventory(devices.len(), &std::env::var("LFM3_BMS_FULL")?)?;
    let lib_path = path("LFM3_BMS_NATIVE_LIB")?;
    check_digest(&lib_path, &std::env::var("LFM3_BMS_NATIVE_SHA256")?)?;
    // SAFETY: verified private linked-role artifact explicitly selected by the operator.
    let library = unsafe { NativeLibrary::load(&lib_path) }?;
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
        direct.len() == rows.len() * 128000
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
