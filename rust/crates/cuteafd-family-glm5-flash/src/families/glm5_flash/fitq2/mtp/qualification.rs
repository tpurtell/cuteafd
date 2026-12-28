//! Private TP2 replay with a live target and package-derived NextN execution sizes.
use super::super::{DenseRank, ProcessOwners};
use super::*;
use crate::families::glm5_flash::{EngineArgs, select_launch};
#[cfg(test)]
use crate::families::glm5_flash::{draft_cli_tests, engine::Allocator, open_selected, unit_check};
#[cfg(test)]
use crate::shared::memory::TEST;
use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
#[cfg(test)]
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use cuteafd_loader_placement::{
    formats::fitq2::ExpertTileOrder,
    plan::{checkpoint::CheckpointView, fitq_decode::Decode, fitq_prefill::Policy},
};
#[cfg(test)]
use std::{env, path::PathBuf};

fn plans(view: &CheckpointView) -> Result<([DenseRank<'_>; 2], DenseRank<'_>)> {
    let target = |rank| DenseRank::prepared(view, rank, 2, None, 0)?.context("missing dense rank");
    let draft = DenseRank::mtp(view, ExpertTileOrder::InputMajor)?;
    let bank = draft.mtp_routed().context("missing draft")?;
    ensure!(bank.layer_prefix.ends_with(".45.mlp") && bank.world == 1 && bank.experts == 288);
    ensure!(bank.abi.is_paired());
    let manifest = view.fitq2().context("missing FITQ manifest")?;
    ensure!(
        manifest
            .records
            .iter()
            .filter(
                |(name, record)| name.starts_with("model.language_model.layers.45.")
                    && record.kind == cuteafd_loader_io::formats::fitq2::Kind::Exact
            )
            .count()
            == 18
    );
    ensure!(bank.projections.len() == 864 && bank.projections.iter().all(|p| p.marker == 4));
    ensure!(
        draft.projections().len() == 7
            && draft
                .projections()
                .iter()
                .all(|p| p.marker as usize == FITQ_Q4K6)
    );
    ensure!(
        draft
            .exact()
            .iter()
            .any(|t| t.record_name.ends_with(".eh_proj.weight"))
    );
    Ok(([target(0)?, target(1)?], draft))
}

#[test]
#[ignore = "requires real GLM Flash cal-v5 snapshot"]
fn nextn_cal_v5_plan() -> Result<()> {
    let path = PathBuf::from(env::var("CUTEAFD_GLMF_SNAPSHOT")?);
    let view = CheckpointView::select(&path, CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    for precision in ["fp8", "bf16"] {
        for (asked, drafter) in [("exact", "exact"), ("auto", "exact"), ("core:int8", "exact"),
            ("rtx:int8", "core:exact,rtx:int8"), ("int8", "core:exact,rtx:int8")] {
            let args = kit_args(&["--attention-precision", precision, "--exl3-decode", asked])?;
            for sms in [170, 188] {
                let nextn = NextN::plan(&view, &cfg, &args, sms, Inputs::Replay).with_context(|| format!("target {asked}"))?;
                assert_eq!(nextn.decode.to_string(), drafter, "{asked}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn kit_args(extra: &[&str]) -> Result<EngineArgs> {
    let mut args = draft_cli_tests::parse(extra);
    args.native_lib = env::var("CUTEAFD_NATIVE_LIB")?.into();
    args.manifest = args.native_lib.with_file_name("PROGRAMS.json");
    Ok(args)
}

/// The bundled drafter of a launch, settled once: admission charges it and the lane binds it as it is here.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NextN {
    pub(crate) bytes: kv::MlaBytes,
    pub(crate) inputs: Inputs,
    pub(crate) decode: Request,
}

impl NextN {
    /// `args` hold what the launch asked for, not the target's answer to it.
    pub(crate) fn plan(
        view: &CheckpointView,
        cfg: &GlmNextConfig,
        args: &EngineArgs,
        sms: u32,
        inputs: Inputs,
    ) -> Result<Self> {
        let decode = Self::decode(args.fitq_decode);
        Ok(Self { bytes: owners(view, cfg, args, sms, decode)?, inputs, decode })
    }

    /// The drafter's dense core decodes at 16 bits whatever the target runs. `auto` keeps its experts at 16 bits too,
    /// because they have a package of their own that may lack the INT8 programs. INT8 by name for the experts reaches them.
    fn decode(asked: Request) -> Request {
        Decode { core: Policy::Exact, routed: asked.opt_in().routed }.into()
    }
}

fn owners(
    view: &CheckpointView,
    cfg: &GlmNextConfig,
    args: &EngineArgs,
    sms: u32,
    request: Request,
) -> Result<kv::MlaBytes> {
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::HEAD;
    use cuteafd_loader_io::formats::exl3_storage::core_width;
    let kit = args.native_lib.parent().context("kit directory")?;
    let launch = select_launch(args, cfg.kv_cache)?;
    let card = launch.for_card(sms)?;
    let (ranks, draft) = plans(view)?;
    let decode = request.for_a8_block(draft.a8_block())?.opt_in();
    ensure!(!decode.core.dense(), "replay plans exact dense scratch");
    let head = ranks[0]
        .projections()
        .iter()
        .find(|p| p.record_name == HEAD)
        .context("missing head")?;
    let rows = 64;
    let layout = |p: &cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging| {
        let [n, k] = p.local_shape;
        let bits = p.marker as usize;
        ProjectionScratchLayout::for_exact_core(
            k,
            n,
            rows,
            false,
            Exl3Codebook::FitqF32.native_name(bits),
            core_width(bits),
        )
    };
    ensure!(head.marker as usize == FITQ_Q4K6);
    let mut scratch = layout(head)?;
    for p in draft.projections() {
        scratch.merge(&layout(p)?)?;
    }
    let sizes = [cfg.hidden, cfg.q_lora_rank, cfg.kv_lora_rank].map(|width| rows * width * 2);
    let input = InputWorkspace::from_sizes(
        sizes,
        cfg.vocab_size * rows * 4,
        rows,
        &ProjectionLayout {
            rows,
            extents: scratch.extents,
        },
    )?;
    let bytes = kv::replay_bytes(
        cfg,
        &card,
        input.layout.bytes(),
        expert_requests(kit, request)?.1,
    )?;
    tracing::info!(sms, precision = %launch.launch().precision,
        draft_bytes = draft.layout().bytes(), execution = ?bytes, "NextN rank 0 planned");
    Ok(bytes)
}

fn greedy_token(cfg: &GlmNextConfig, logits: &[f32]) -> Result<u32> {
    ensure!(
        logits.len() == cfg.vocab_size
            && logits.iter().all(|v| v.is_finite())
            && logits.iter().any(|&v| v != logits[0])
    );
    Ok(cuteafd_core::TargetSamplingParams::greedy().select_token(logits, None, 0)? as u32)
}

fn expert_requests(
    kit: &std::path::Path,
    request: Request,
) -> Result<(Vec<(String, usize)>, [usize; 2])> {
    use crate::shared::experts::{
        exl3::execution::Exl3Prefill,
        rtx::exl3::{Exl3Tp2, fitq2},
    };
    let package = kit.join("exl3/exl3-glmf-k4q4k6-fitq/rtx-tp1");
    let owners = Exl3Tp2::allocation_layout_for_selection(
        &package,
        64,
        cuteafd_core::ExpertGeometry::GLM5_FLASH,
        fitq2::selection(
            cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
                prefill: Policy::Exact,
                decode: request.opt_in().routed,
                c6_decode: false,
            },
        ),
        Exl3Prefill::A16,
    )?;
    let ((key, output), scratch) = owners.split_last().context("missing NextN expert owners")?;
    ensure!(key == "output");
    let requests = [
        scratch
            .iter()
            .try_fold(0usize, |sum, (_, n)| sum.checked_add(*n))
            .context("expert scratch overflow")?,
        *output,
    ];
    Ok((owners, requests))
}

// The shifted suffix contains the anchor and up to two accepted proposals.
// The tap stores one BF16 vector per verified row, including the anchor.
pub(crate) const MAX_SHIFTED: usize = 3;
pub(crate) fn verify_bytes(hidden: usize) -> usize {
    MAX_SHIFTED * hidden * size_of::<u16>()
}
const TOKEN_BYTES: usize = 64 * size_of::<u32>();

#[derive(Clone, Copy, Debug)]
pub(crate) enum Inputs {
    Serving,
    #[cfg(test)]
    Replay,
}

use cuteafd_core::memory_layout::Category;
use cuteafd_loader_placement::placement::planner::Location;

impl Inputs {
    fn charge(
        self,
        hidden: usize,
        mut add: impl FnMut(&str, Location, usize, Category) -> Result<()>,
    ) -> Result<()> {
        let device = Location::coordinator(0);
        add(
            "verify_hidden",
            device,
            verify_bytes(hidden),
            Category::Workspace,
        )?;
        // Serving reuses the device tap. The replay oracle uploads the 32-row
        // baseline plus a separate token for its provisional feedback step.
        let uploads: &[_] = match self {
            Self::Serving => &[("tokens", TOKEN_BYTES)],
            #[cfg(test)]
            Self::Replay => &[
                ("hidden", 32 * hidden * 2),
                ("tokens", 32 * 4),
                ("feedback", 4),
            ],
        };
        for &(name, bytes) in uploads {
            add(name, device, bytes, Category::Workspace)?;
            add(
                &format!("upload_{name}"),
                Location::PINNED,
                bytes,
                Category::Staging,
            )?;
        }
        Ok(())
    }
}

#[test]
fn nextn_serving_input_owners() -> Result<()> {
    let device = Location::coordinator(0);
    let mut entries = Vec::new();
    Inputs::Serving.charge(4096, |name, location, bytes, category| {
        entries.push((name.to_owned(), location, bytes, category));
        Ok(())
    })?;
    assert_eq!(
        entries,
        [
            (
                "verify_hidden".to_owned(),
                device,
                3 * 4096 * 2,
                Category::Workspace
            ),
            ("tokens".to_owned(), device, 256, Category::Workspace),
            (
                "upload_tokens".to_owned(),
                Location::PINNED,
                256,
                Category::Staging
            ),
        ]
    );
    Ok(())
}

pub(in crate::families::glm5_flash::fitq2) fn charge(
    kit: &std::path::Path,
    process: &mut ProcessOwners,
    cfg: &GlmNextConfig,
    NextN { bytes, inputs, decode }: NextN,
) -> Result<()> {
    use crate::families::glm5_flash::engine::SPARSE_TOPK;
    use cuteafd_loader_placement::placement::planner as p;
    let device = p::Location::coordinator(0);
    let mut add = |name: &str, location, n: usize, category| -> Result<()> {
        ensure!(n > 0);
        process.allocations.push(p::Allocation::buffer(
            format!("glmf.nextn.{name}"),
            location,
            n.try_into()?,
            p::Lifetime {
                first: p::Phase::Warmup,
                last: p::Phase::Growth,
            },
            category,
            "NextN replay",
        ));
        Ok(())
    };
    for (name, n) in [
        ("input", bytes.input),
        ("records", bytes.records),
        ("writer", bytes.writer),
    ] {
        add(name, device, n, Category::Drafter)?;
    }
    let (owners, requests) = expert_requests(kit, decode)?;
    ensure!(requests == bytes.experts);
    for (name, n) in owners {
        add(&format!("expert.{name}"), device, n, Category::Drafter)?;
    }
    inputs.charge(cfg.hidden, &mut add)?;
    for (name, n) in [
        ("slots", 64 * 8),
        ("indices", 64 * SPARSE_TOPK * 4),
        ("lengths", 64 * 4),
    ] {
        add(name, p::Location::PINNED, n, Category::Staging)?;
    }
    Ok(())
}

/// Beside an INT8 target, the drafter's dense core stays at 16 bits and so do its experts under `auto`. INT8 by name for
/// the experts reaches the drafter's: they are charged with their own programs, and refused without them.
#[test]
fn nextn_takes_int8_by_name_for_its_experts_only() -> Result<()> {
    use super::super::{admission_tests::checkpoint, runtime::resolve_activations};
    use crate::shared::experts::rtx::exl3::fitq2::fixture::{write_rtx_decode, write_rtx_package};
    use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ_TIERS;
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let (dir, kit) = (tempfile::tempdir()?, tempfile::tempdir()?);
    checkpoint(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let package = |name: &str, tp: usize| kit.path().join("exl3").join(name).join(format!("rtx-tp{tp}"));
    let target = package(&Exl3Codebook::FitqF32.package_name("glmf", &FITQ_FQ_TIERS), 2);
    let drafter = package("exl3-glmf-k4q4k6-fitq", 1);
    for (package, tp, tiers) in [(&target, 2, FITQ_FQ_TIERS), (&drafter, 1, [4, FITQ_Q4K6])] {
        write_rtx_package(package, geometry, tp, tiers, ExpertTileOrder::InputMajor, [12, 0], "fp32", true)?;
    }
    write_rtx_decode(&target)?;
    for installed in [false, true] {
        if installed { write_rtx_decode(&drafter)?; }
        for (asked, experts) in [("auto", "exact"), ("exact", "exact"), ("core:int8", "exact"),
            ("rtx:int8", "core:exact,rtx:int8"), ("int8", "core:exact,rtx:int8")] {
            let mut args = draft_cli_tests::parse(&["--split-device", "1", "--exl3-decode", asked]);
            args.native_lib = kit.path().join("libcuteafd_native.so");
            let decode = NextN::decode(args.fitq_decode);
            assert_eq!(decode.to_string(), experts, "{asked}");
            if ["auto", "rtx:int8"].contains(&asked) {
                assert_eq!(resolve_activations(&mut args, &view)?.decode.to_string(), "core:exact,rtx:int8", "{asked}");
            }
            let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let charged = expert_requests(kit.path(), decode).and_then(|(_, experts)| {
                let bytes = kv::MlaBytes { input: 1, records: 1, writer: 1, experts };
                charge(kit.path(), &mut process, &cfg, NextN { bytes, inputs: Inputs::Serving, decode })
            });
            if experts != "exact" && !installed {
                let error = format!("{:#}", charged.expect_err("the drafter ran INT8 without its programs"));
                assert!(error.contains("rtx-tp1") && error.contains("a8-decode"), "{error}");
            } else {
                charged.with_context(|| asked.to_owned())?;
                assert!(!process.allocations.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "private two-RTX GLM Flash cal-v5 and matching coordinator kit"]
fn nextn_cal_v5_device() -> Result<()> {
    run_device("core:int8,rtx:exact", "exact")
}

#[test]
#[ignore = "private two-RTX GLM Flash cal-v5 and matching INT8 decode kit"]
fn nextn_cal_v5_routed_int8_device() -> Result<()> {
    run_device("exact", "rtx:int8")
}

#[cfg(test)]
fn run_device(prefill: &str, decode: &str) -> Result<()> {
    let mut args = kit_args(&[
        "--split-device",
        "1",
        "--local-experts",
        "--decode-rows",
        "64",
        "--decode-graph-buckets",
        "off",
        "--exl3-prefill",
        prefill,
        "--exl3-decode",
        decode,
    ])?;
    args.snapshot = env::var("CUTEAFD_GLMF_SNAPSHOT")?.into();
    let kit = args.native_lib.parent().context("kit directory")?;
    let opened = open_selected(&args, true)?;
    let cfg = &opened.cfg;
    let tokens = unit_check::input_tokens(
        &PathBuf::from(env::var("CUTEAFD_GLMF_GOLDEN")?),
        cfg.vocab_size,
    )?;
    let prompt = tokens.get(..32).context("short golden")?;
    let sms = crate::shared::peer_split::on_device(&opened.library, args.device, || {
        opened.library.sm_count()
    })?;
    let nextn = NextN::plan(&opened.view, cfg, &args, sms.try_into()?, Inputs::Replay)?;
    args.nextn = Some(nextn);
    opened.with_engine(&args, |engine| replay(engine, kit, nextn.bytes, nextn.decode, prompt))
}

#[cfg(test)]
fn replay(
    engine: &crate::families::glm5_flash::engine::GlmfEngine<'_>,
    kit: &std::path::Path,
    bytes: kv::MlaBytes,
    request: Request,
    prompt: &[u32],
) -> Result<()> {
    let cfg = &engine.cfg;
    let pick = |logits: &[f32]| greedy_token(cfg, logits);

    let weights = engine.nextn.as_ref().context("missing resident NextN")?;
    let lib = engine.library;
    lib.cuda_set_device(engine.device)?;
    let device = Device {
        library: lib,
        id: engine.device,
    };
    let operands = InputWeights::from_target(
        weights,
        Some(&engine.weights.head),
        Embedding::Target(&engine.embedding),
        cfg,
    )?;
    let input = InputProjection::project(weights, operands, engine.programs, 64, request)?;
    ensure!(input.routed_decode == request.opt_in().routed);
    let package = kit.join("exl3/exl3-glmf-k4q4k6-fitq/rtx-tp1");
    let projection = kv::MlaProjection::from_input(
        weights,
        input,
        cfg,
        engine.programs,
        &package,
        64,
        kv::REPLAY_CAPACITY,
    )?;
    let stream = engine.rank_stream(0);
    ensure!(
        projection.bytes() == bytes,
        "actual NextN owners {:?} differ from admitted {bytes:?}",
        projection.bytes()
    );
    let mut lane = projection.bind(bytes, stream)?;

    let mut allocator = Allocator::for_engine(engine);
    let mut placement = allocator.admit(64)?;
    let (logits, mut states) = engine.nextn_replay_prompt(&mut placement, prompt)?;
    let mut anchor = pick(&logits)?;
    let mut serial = allocator.admit(64)?;
    let baseline = engine
        .prefill(&mut serial, prompt, None)?
        .context("missing serial prompt")?;
    let exact = |a: &[f32], b: &[f32]| {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    };
    ensure!(
        pick(&baseline)? == anchor && exact(&baseline, &logits),
        "prompt mismatch"
    );
    use crate::families::glm5_flash::prefix::{GlmfPrefix, PrefixMarks, paged_rows};
    let family = GlmfPrefix::new(engine, PrefixMarks::Arena, false, |_| 0)?;
    ensure!(states.len() == 32 * cfg.hidden * 2);
    lib.cuda_set_device(engine.device)?;
    let upload = |data: &[u8]| -> Result<_> {
        let a = Allocation::new(device, data.len(), TEST)?;
        // SAFETY: fresh allocation on the lane device. Complete the copy before returning ownership.
        let copy = unsafe { lib.copy_h2d_ordered(a.buffer, data, stream.raw) };
        stream.drain_or_abort("NextN input");
        copy?;
        Ok(a)
    };
    let read = |output: kv::NextNOutput| -> Result<(Vec<u8>, u32)> {
        let mut raw = vec![0; output.logits.bytes];
        stream.copy_d2h(&mut raw, output.logits)?;
        let row_bytes = cfg
            .vocab_size
            .checked_mul(size_of::<f32>())
            .context("draft row overflow")?;
        ensure!(
            row_bytes > 0 && raw.len() >= row_bytes && raw.len().is_multiple_of(row_bytes),
            "invalid draft logits"
        );
        let row = &raw[raw.len() - row_bytes..];
        let logits = row
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        Ok((raw, pick(&logits)?))
    };
    // The row at p consumes target hidden[p] with token[p + 1]. A draft
    // feedback row is provisional even when its proposed token is accepted.
    let mut shifted = prompt[1..].to_vec();
    shifted.push(anchor);
    let mut emitted = Vec::new();
    let mut accepted = 0;
    let mut refreshed_accepted = false;
    for round in 0..10 {
        let start = placement.len;
        ensure!(start == serial.len && start == prompt.len() + emitted.len());
        let prefix = start - shifted.len();
        ensure!(states.len() == shifted.len() * cfg.hidden * 2 && shifted.last() == Some(&anchor));
        lib.cuda_set_device(engine.device)?;
        let slots = (prefix as i64..start as i64).collect::<Vec<_>>();
        let mut propose = || -> Result<_> {
            let hidden = upload(&states)?;
            let ids = upload(
                &shifted
                    .iter()
                    .copied()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
            // SAFETY: aligned target states and shifted IDs rewrite the provisional
            // suffix. All input owners survive the drain on every return path.
            let result = unsafe { lane.launch(prefix, &slots, ids.buffer, hidden.buffer) };
            stream.drain_or_abort("NextN target refresh");
            let first = read(result?)?;
            let token = upload(&first.1.to_le_bytes())?;
            // SAFETY: the fresh suffix ends at start and supplies the last residual.
            let result = unsafe { lane.launch_feedback(start, start as i64, token.buffer) };
            stream.drain_or_abort("NextN feedback");
            Ok((first, read(result?)?))
        };
        let proposals = propose()?;
        refreshed_accepted |= round > 0 && shifted.len() > 1;
        if round == 0 {
            ensure!(proposals == propose()?, "NextN replay changed logits");
        }
        let input = [anchor, proposals.0.1, proposals.1.1];
        let (actual, verified) = engine.nextn_replay_verify(&mut placement, &input)?;
        states = verified;
        ensure!(
            actual.len() == input.len() * cfg.vocab_size && actual.iter().all(|v| v.is_finite())
        );
        ensure!(states.len() == input.len() * cfg.hidden * 2);
        shifted.clear();
        for (i, row) in actual.chunks_exact(cfg.vocab_size).enumerate() {
            let id = pick(row)?;
            shifted.push(id);
            if input.get(i + 1) != Some(&id) {
                break;
            }
        }
        let keep = shifted.len();
        engine.commit(&[(placement.slot, 0, keep)])?;
        placement.len = start + keep;
        placement.kda_len = placement.len;
        states.truncate(keep * cfg.hidden * 2);
        for (i, &id) in shifted.iter().enumerate() {
            ensure!(anchor == input[i]);
            let reference = engine
                .verify(&mut [(&mut serial, 1)], &[anchor], None)?
                .context("missing serial output")?;
            anchor = pick(&reference)?;
            let row = &actual[i * cfg.vocab_size..(i + 1) * cfg.vocab_size];
            ensure!(
                id == anchor && exact(row, &reference),
                "round {round} row {i} verify={id} serial={anchor} first unequal logit {:?}",
                row.iter()
                    .zip(&reference)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
            );
            emitted.push(id);
        }
        ensure!(
            engine.slot_state(placement.slot)? == engine.slot_state(serial.slot)?,
            "round {round} KDA state mismatch"
        );
        ensure!(
            paged_rows(&family, &placement, placement.len)?
                == paged_rows(&family, &serial, serial.len)?,
            "round {round} MLA state mismatch"
        );
        accepted += keep - 1;
        eprintln!("NextN round={round} start={start} input={input:?} emitted={shifted:?} exact");
    }
    allocator.release(placement);
    allocator.release(serial);
    ensure!(
        accepted > 0,
        "NextN accepted no draft tokens in 20 proposals"
    );
    ensure!(
        refreshed_accepted,
        "NextN never refreshed an accepted draft token"
    );
    eprintln!(
        "NextN TP2 {bytes:?} accepted={accepted}/20 exact generated IDs, logits and committed state {emitted:?}"
    );
    Ok(())
}

use crate::families::glm5_flash::engine::GlmfEngine;

// One prediction comes directly from refreshing the verified suffix.
// Only the second prediction needs an additional dense record.
fn proposal_depth(keep: usize, shifted: usize, limit: usize) -> usize {
    match kv::REPLAY_CAPACITY.checked_sub(keep + shifted) {
        None => 0,
        Some(0) => limit.min(1),
        Some(_) => limit.min(2),
    }
}

#[test]
fn nextn_does_not_wrap_dense_history() {
    let end = kv::REPLAY_CAPACITY;
    assert_eq!(proposal_depth(end - 4, 3, 2), 2);
    assert_eq!(proposal_depth(end - 3, 3, 2), 1);
    assert_eq!(proposal_depth(end - 2, 3, 2), 0);
    assert_eq!(proposal_depth(end, 1, 2), 0);
    assert_eq!(proposal_depth(0, 1, 0), 0);
}

/// Single live request, exact-row verification. A fresh text prompt seeds
/// the draft context. Only the accepted target suffix survives each round.
pub(crate) struct Serving<'w, 'a> {
    lane: kv::MlaLane<'w, 'w, 'a>,
    stream: &'w Stream<'a>,
    cfg: &'w GlmNextConfig,
    hidden: Buffer,
    ids: Allocation<'a>,
    keep: usize,
    owner: Option<u64>,
    shifted: Vec<u32>,
}

impl<'w, 'a> Serving<'w, 'a> {
    pub(crate) fn bind(
        engine: &'w GlmfEngine<'a>,
        args: &EngineArgs,
        NextN { bytes, decode, .. }: NextN,
    ) -> Result<Self> {
        let weights = engine.nextn.as_ref().context("NextN missing")?;
        let stream = engine.rank_stream(0);
        let cfg = &engine.cfg;
        let operands = InputWeights::from_target(
            weights,
            Some(&engine.weights.head),
            Embedding::Target(&engine.embedding),
            cfg,
        )?;
        let input =
            InputProjection::project(weights, operands, engine.programs, 64, decode)?;
        let package = args
            .native_lib
            .parent()
            .context("kit")?
            .join("exl3/exl3-glmf-k4q4k6-fitq/rtx-tp1");
        let projection = kv::MlaProjection::from_input(
            weights,
            input,
            cfg,
            engine.programs,
            &package,
            64,
            kv::REPLAY_CAPACITY,
        )?;
        let lane = projection.bind(bytes, stream)?;
        let ids = Allocation::new(
            stream.device,
            TOKEN_BYTES,
            crate::shared::memory::Tag::drafter_workspace("glmf/nextn/ids"),
        )?;
        // Reserve a full prompt tile even if the first upload is shorter.
        // SAFETY: fresh rank-zero allocation used only on this stream.
        stream.device.run(|| unsafe {
            stream
                .device
                .library
                .reserve_h2d_ordered(ids.buffer, stream.raw)
        })?;
        let hidden = engine
            .nextn_hidden
            .as_ref()
            .context("NextN tap missing")?
            .buffer;
        tracing::info!(?bytes, "NextN TP2 qualification lane ready");
        Ok(Self {
            lane,
            stream,
            cfg,
            hidden,
            ids,
            keep: 0,
            owner: None,
            shifted: Vec::new(),
        })
    }

    fn upload(&self, ids: &[u32]) -> Result<Buffer> {
        let stream = self.stream;
        let raw = ids
            .iter()
            .copied()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let dst = view(self.ids.buffer, 0, raw.len())?;
        // SAFETY: live rank-zero scratch sized for one prompt tile.
        let result = unsafe {
            stream
                .device
                .library
                .copy_h2d_reserved(dst, &raw, stream.raw)
        };
        stream.drain_or_abort("NextN ids");
        result?;
        Ok(dst)
    }

    pub(crate) fn fits_prompt(&self, len: usize) -> bool {
        (1..kv::REPLAY_CAPACITY).contains(&len)
    }

    /// SAFETY: normalized contains this unit's live rows on the rank-zero stream.
    /// The C1 scheduler keeps this lane exclusive across all chunks of a prompt.
    pub(crate) unsafe fn seed_unit(
        &mut self,
        prompt: &[u32],
        rows: std::ops::Range<usize>,
        normalized: Buffer,
    ) -> Result<()> {
        ensure!(self.fits_prompt(prompt.len()) && !rows.is_empty() && rows.end <= prompt.len());
        if rows.start == 0 {
            self.keep = 0;
            self.owner = None;
        }
        ensure!(self.keep == rows.start, "out-of-order NextN prompt rows");
        let stream = self.stream;
        stream.device.library.cuda_set_device(stream.device.id)?;
        let stride = self.cfg.hidden * 2;
        // A non-final unit consumes the next unit's first token. Only the
        // final prompt row waits for sampling before it can be paired.
        let stop = rows.end.min(prompt.len() - 1);
        for tokens in prompt[rows.start + 1..stop + 1].chunks(64) {
            let end = self.keep + tokens.len();
            let slots = (self.keep as i64..end as i64).collect::<Vec<_>>();
            let ids = self.upload(tokens)?;
            let offset = (self.keep - rows.start) * stride;
            let hidden = view(normalized, offset, tokens.len() * stride)?;
            // SAFETY: each shifted ID is paired with the preceding normalized row.
            let output = unsafe { self.lane.launch(self.keep, &slots, ids, hidden) };
            stream.drain_or_abort("NextN prompt KV");
            output?;
            self.keep = end;
        }
        if rows.end == prompt.len() {
            let last = view(normalized, (rows.len() - 1) * stride, stride)?;
            // SAFETY: both buffers are live on rank zero. Slot reuse and the
            // first proposal are ordered after this copy on the same stream.
            unsafe {
                stream
                    .device
                    .library
                    .copy_d2d_async(self.hidden, last, stride, stream.raw)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish_prompt(&mut self, id: u64, len: usize, first: u32) -> Result<()> {
        ensure!(self.keep + 1 == len, "incomplete NextN prompt");
        self.commit(id, &[first]);
        tracing::info!(id, rows = self.keep, "NextN prompt KV seeded");
        Ok(())
    }

    pub(crate) fn commit(&mut self, id: u64, tokens: &[u32]) {
        self.owner = Some(id);
        self.shifted.clear();
        self.shifted.extend_from_slice(tokens);
    }

    pub(crate) fn propose(&mut self, id: u64, limit: usize) -> Result<Vec<u32>> {
        if self.owner.take() != Some(id) {
            self.keep = 0;
            return Ok(Vec::new());
        }
        let n = self.shifted.len();
        ensure!((1..=MAX_SHIFTED).contains(&n));
        let depth = proposal_depth(self.keep, n, limit);
        if depth == 0 {
            return Ok(Vec::new());
        }
        let slots = (self.keep as i64..(self.keep + n) as i64).collect::<Vec<_>>();
        let stream = self.stream;
        stream.device.library.cuda_set_device(stream.device.id)?;
        let read = |output: Result<kv::NextNOutput>| -> Result<u32> {
            stream.drain_or_abort("NextN logits");
            let logits = output?.logits;
            let size = self.cfg.vocab_size * 4;
            let mut raw = vec![0; size];
            stream.copy_d2h(
                &mut raw,
                view(
                    logits,
                    logits.bytes.checked_sub(size).context("short logits")?,
                    size,
                )?,
            )?;
            greedy_token(
                self.cfg,
                &raw.chunks_exact(4)
                    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                    .collect::<Vec<_>>(),
            )
        };
        let ids = self.upload(&self.shifted)?;
        let hidden = view(self.hidden, 0, n * self.cfg.hidden * 2)?;
        // SAFETY: only the previous verified prefix and its shifted IDs are live.
        let first = read(unsafe { self.lane.launch(self.keep, &slots, ids, hidden) })?;
        self.keep += n;
        let mut tokens = vec![first];
        if depth == 2 {
            let ids = self.upload(&tokens)?;
            // SAFETY: the previous refresh supplies the residual for this provisional row.
            tokens.push(read(unsafe {
                self.lane.launch_feedback(self.keep, self.keep as i64, ids)
            })?);
        }
        Ok(tokens)
    }
}
