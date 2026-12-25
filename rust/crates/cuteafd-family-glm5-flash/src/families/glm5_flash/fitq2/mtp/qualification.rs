//! Private TP2 replay with a live target and package-derived NextN execution sizes.
use super::super::{DenseRank, ProcessOwners};
use super::*;
use crate::families::glm5_flash::{
    EngineArgs, draft_cli_tests, engine::Allocator, open_selected, select_launch, speculate,
    unit_check,
};
use crate::shared::memory::TEST;
use cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
use cuteafd_loader_placement::{
    formats::fitq2::ExpertTileOrder,
    plan::checkpoint::{CheckpointView, CoreView},
};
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
        let args = kit_args(&["--attention-precision", precision, "--exl3-decode", "exact"])?;
        for sms in [170, 188] {
            owners(&view, &cfg, &args, sms)?;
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

fn owners(
    view: &CheckpointView,
    cfg: &GlmNextConfig,
    args: &EngineArgs,
    sms: u32,
) -> Result<kv::MlaBytes> {
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::HEAD;
    use cuteafd_loader_io::formats::exl3_storage::core_width;
    let kit = args.native_lib.parent().context("kit directory")?;
    let request = args.fitq_decode;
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
    eprintln!(
        "NextN rank 0 sms={sms} precision={} draft={} execution={bytes:?}",
        launch.launch().precision,
        draft.layout().bytes()
    );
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
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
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

pub(in crate::families::glm5_flash::fitq2) fn charge(
    kit: &std::path::Path,
    process: &mut ProcessOwners,
    cfg: &GlmNextConfig,
    bytes: kv::MlaBytes,
    request: Request,
) -> Result<()> {
    use crate::families::glm5_flash::engine::SPARSE_TOPK;
    use cuteafd_core::memory_layout::Category;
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
    let (owners, requests) = expert_requests(kit, request)?;
    ensure!(requests == bytes.experts);
    for (name, n) in owners {
        add(&format!("expert.{name}"), device, n, Category::Drafter)?;
    }
    for (name, n) in [
        ("hidden", 32 * cfg.hidden * 2),
        ("tokens", 32 * 4),
        ("feedback", 4),
    ] {
        add(name, device, n, Category::Workspace)?;
        add(
            &format!("upload_{name}"),
            p::Location::PINNED,
            n,
            Category::Staging,
        )?;
    }
    for (name, n) in [
        ("slots", 64 * 8),
        ("indices", 64 * SPARSE_TOPK * 4),
        ("lengths", 64 * 4),
    ] {
        add(name, p::Location::PINNED, n, Category::Staging)?;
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
    let request = args.fitq_decode;
    let sms = crate::shared::peer_split::on_device(&opened.library, args.device, || {
        opened.library.sm_count()
    })?;
    let bytes = owners(&opened.view, cfg, &args, sms.try_into()?)?;
    args.nextn_replay = Some(bytes);
    opened.with_engine(&args, |engine| replay(engine, kit, bytes, request, prompt))
}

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
    let projection =
        kv::MlaProjection::from_input(weights, input, cfg, engine.programs, &package, 64, 64)?;
    let stream = engine.rank_stream(0);
    ensure!(
        projection.bytes() == bytes,
        "actual NextN owners {:?} differ from admitted {bytes:?}",
        projection.bytes()
    );
    let mut lane = projection.bind(bytes, stream)?;

    let mut allocator = Allocator::for_engine(engine);
    let mut placement = allocator.admit(64)?;
    let mut states = Vec::new();
    let logits = engine
        .prefill(
            &mut placement,
            prompt,
            Some(&mut |layer, streams| {
                if layer + 1 == cfg.layers {
                    states = speculate::stream_mean(streams, 0, prompt.len(), cfg.hidden);
                }
                Ok(())
            }),
        )?
        .context("missing target logits")?;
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
    let family = GlmfPrefix::new(engine, PrefixMarks::Arena, |_| 0)?;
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
        states.clear();
        let actual = engine.verify_spec_tapped(&mut placement, &input, &mut |layer, streams| {
            if layer + 1 == cfg.layers {
                states = speculate::stream_mean(streams, 0, input.len(), cfg.hidden);
            }
            Ok(())
        })?;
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
