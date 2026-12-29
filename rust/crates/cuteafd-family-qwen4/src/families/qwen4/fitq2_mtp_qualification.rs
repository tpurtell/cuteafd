//! Device-only qualification of the bundled FITQ draft. This module is compiled
//! solely for the family test binary. Each run takes one JSON array of CLI args.
use super::{GoldenArgs, mtp_golden, open_for, weights::fitq2_mtp::DraftExecution};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use cuteafd_loader_io::formats::fitq2::{FITQ2_PLAIN8_KIND, slots::FITQ2_CODE_LADDER};
use cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNativeFormat;

#[derive(Parser)]
struct Invocation {
    #[command(flatten)]
    golden: GoldenArgs,
    /// Expected draft core format across the layer and any split feedback.
    /// The logged feedback_format describes only the two feedback matrices.
    #[arg(long)]
    residency: String,
}

#[test]
#[ignore = "requires the sealed MoE pilot, an SM120 FITQ kit and a real bundled MTP snapshot"]
fn fitq2_mtp_device() -> Result<()> {
    let argv: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_QWEN_FITQ_MTP_ARGV")?)?;
    let invocation = Invocation::try_parse_from(
        std::iter::once("fitq2-mtp").chain(argv.iter().map(String::as_str)),
    )?;
    let args = invocation.golden;
    let format = match invocation.residency.as_str() {
        "bf16" => MtpNativeFormat::Bf16,
        "block-fp8" => MtpNativeFormat::BlockFp8,
        "fitq2-dense" | FITQ2_PLAIN8_KIND => MtpNativeFormat::Fitq,
        code if FITQ2_CODE_LADDER.iter().any(|&(name, _)| name == code) => MtpNativeFormat::Fitq,
        _ => anyhow::bail!("expected --residency bf16, block-fp8, a FITQ code, or fitq2-dense for mixed codes"),
    };
    let count = args.spec_decode.context("expected --spec-decode")?;
    let depth = args.engine.mtp;
    ensure!(
        (3..=mtp_golden::PLAIN_LOGIT_CAPTURE_CAP).contains(&count)
            && (1..super::engine::DECODE_ROWS).contains(&depth)
            && count >= depth + 2,
        "require complete logit capture and at least one full-depth cycle"
    );
    ensure!(
        args.engine.kv_format.bms_layout().is_none()
            && args.engine.draft.is_none()
            && args.engine.experts_snapshot.is_none()
            && args.prefill.is_none(),
        "expected a bundled native draft, non-BMS KV and the entire sealed prompt"
    );
    let pilot = mtp_golden::moe_pilot(&args.golden)?;
    let _ = tracing_subscriber::fmt().try_init();

    let (opened, native) = open_for(&args.engine, Some(format))?;
    let native = native.context("expected admitted native FITQ MTP")?;
    let fitq = opened
        .fitq2
        .as_deref()
        .context("expected Qwen4 MoE FITQ 2.0")?;
    let draft = DraftExecution::plan(
        &fitq.view,
        &native,
        &args.engine.manifest,
        fitq.topology.bound_rows(),
        fitq.topology.decode,
    )?;
    opened.with_fitq2_moe_engine_media(
        &args.engine,
        fitq,
        Some(&draft),
        |_| Ok(Default::default()),
        None,
        |engine| {
            let mtp = engine
                .weights
                .mtp
                .as_ref()
                .context("draft missing after startup")?;
            let residency = mtp.residency(opened.cfg.hidden)?;
            ensure!(
                residency == invocation.residency,
                "unexpected MTP residency {residency}"
            );
            println!(
                "Qwen4 FITQ MTP snapshot={} residency={residency} routed={:?} feedback_format={}",
                args.engine.snapshot.display(),
                native.programs,
                mtp.feedback.format()
            );
            engine.prepare_serving_workspaces()?;
            engine.configure_graph_cache()?;
            if engine.use_graphs {
                engine.warm_decode_graphs(args.engine.slots, true)?;
            }
            if args.spec_check {
                let gaps = engine.check_speculation(&pilot.windows[0].tokens, true)?;
                println!("Qwen4 FITQ MTP state coverage gaps={}", gaps.len());
            }
            mtp_golden::spec_decode(&args, &opened, engine, count, depth, Some(&pilot))
        },
    )
}
