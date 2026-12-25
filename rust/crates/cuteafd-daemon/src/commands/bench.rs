//! `cuteafd bench`: run a benchmark profile on a server (the runner inside it
//! does the work), `bench publish` for the README table and benchmarks index,
//! `bench smoke --matrix` for release prep. Also the capture of a serve
//! command's resolved options for the server's own benchmark reports.
use anyhow::{Context, Result};
use clap::{ArgMatches, CommandFactory};
use cuteafd_bench::report::Setting;
use std::path::PathBuf;

#[derive(Debug, clap::Args)]
#[command(args_conflicts_with_subcommands = true)]
pub(crate) struct BenchArgs {
    #[command(subcommand)]
    pub(crate) action: Option<BenchAction>,
    #[command(flatten)]
    pub(crate) run: RunArgs,
}

#[derive(Debug, clap::Subcommand)]
pub(crate) enum BenchAction {
    /// Multi-window fidelity probes and paired non-inferiority gates.
    Fidelity(cuteafd_bench::fidelity_cli::Args),
    /// Rebuild the root README's results table and benchmarks/README.md from
    /// the reports under benchmarks/<family>/<date>-<profile>-<hardware>/.
    Publish(PublishArgs),
    /// Release smoke over a matrix of launches (./run.sh per entry).
    Smoke(cuteafd_bench::smoke::SmokeArgs),
    /// Re-render the exports of a saved report.json (no server needed).
    Export {
        /// The report.json to render.
        #[arg(long)]
        json: PathBuf,
        /// Output directory (default: benchmarks/<family>/<date>-<profile>-<checkpoint>-<hardware>/ under --root).
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value = ".")]
        root: PathBuf,
        #[arg(long, value_delimiter = ',', default_value = "svg,png,json")]
        export: Vec<String>,
    },
    /// Cancel the server's active run.
    Cancel {
        #[arg(long, default_value = "http://127.0.0.1:8000")]
        url: String,
        #[arg(long, env = "CUTEAFD_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
    },
    /// List every panel id selectable by --panels or profile `panels:...`.
    Panels {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, clap::Args)]
pub(crate) struct RunArgs {
    /// The server to benchmark.
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    pub(crate) url: String,
    /// A built-in (share, smoke, speed, daily, quality, quant, long, reasoning,
    /// full) or saved profile. The baseline always runs first (once per server).
    #[arg(long, conflicts_with = "panels")]
    pub(crate) profile: Option<String>,
    /// Collect leased fabric samples (profiles enable this by default).
    #[arg(long, action = clap::ArgAction::Set)]
    pub(crate) fabric: Option<bool>,
    /// Explicit panels instead of a profile, e.g. tool_eval,prefill.
    #[arg(long, value_delimiter = ',')]
    pub(crate) panels: Option<Vec<String>>,
    /// Passes per panel, e.g. tool_eval=3 (the only way to repeat a panel).
    #[arg(long)]
    pub(crate) passes: Option<String>,
    /// Cases for the spec_lossless_set panel (JSON: [{id, prompt, nonce}]); default: the shipped
    /// scripts/bench/fixtures/spec-lossless-set-v1.json.
    #[arg(long, value_name = "FILE")]
    pub(crate) lossless_set: Option<PathBuf>,
    /// Dump full-vocabulary log-prob rows of both arms for these spec_lossless_set cases over
    /// generated tokens START..=END: CASE[,CASE...]:START-END. Needs a server launched with
    /// PROBE_DUMP_ROOT; the panel's pass names the run directory and its manifest.json.
    #[arg(long, value_name = "CASES:START-END", value_parser = cuteafd_bench::panels::lossless::RowDump::parse)]
    pub(crate) lossless_dump: Option<cuteafd_bench::panels::lossless::RowDump>,
    /// Run spec_lossless_set with N cases in flight at once per arm (default 1: one at a time).
    #[arg(long, value_name = "N", value_parser = parse_lossless_concurrency)]
    pub(crate) lossless_concurrency: Option<usize>,
    /// Shared base context lengths for context_load (256..1048576 tokens).
    #[arg(long, value_parser = cuteafd_bench::panels::context_load::parse_lengths_arg)]
    pub(crate) context_lengths: Option<String>,
    /// Decode concurrency levels for context_load (distinct values in 1..256).
    #[arg(long, value_parser = cuteafd_bench::panels::context_load::parse_levels_arg)]
    pub(crate) context_levels: Option<String>,
    /// Additional fresh suffix tokens per context_load request (0..1048576; default 0).
    #[arg(long, value_parser = clap::value_parser!(u64).range(0..=1048576))]
    pub(crate) context_suffix: Option<u64>,
    /// Explicit panel configuration, e.g. decode_content={"contents":["code"],"temperature":1.0,"top_p":0.95,"seed":42}.
    #[arg(long, value_name = "PANEL=JSON", value_parser = cuteafd_bench::panel_config::parse)]
    pub(crate) panel_config: Vec<(String, serde_json::Value)>,
    /// Exports to write: svg (report, card, panels), png (report, card), json.
    #[arg(long, value_delimiter = ',', default_value = "svg,png,json")]
    pub(crate) export: Vec<String>,
    /// Output directory (default benchmarks/<family>/<date>-<profile>-<hardware>/ under --root).
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,
    #[arg(long, default_value = ".")]
    pub(crate) root: PathBuf,
    /// Bearer key for the server's benchmark controls.
    #[arg(long, env = "CUTEAFD_API_KEY", hide_env_values = true)]
    pub(crate) api_key: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct PublishArgs {
    /// Repository root (holds README.md and benchmarks/).
    #[arg(long, default_value = ".")]
    pub(crate) root: PathBuf,
    /// The published matrix: which checkpoint is current in each reference
    /// column, and why a cell publishes nothing else. Defaults to
    /// `<root>/benchmarks/current-matrix.json`.
    #[arg(long)]
    pub(crate) matrix: Option<PathBuf>,
    /// Report directories just placed (checked); every placed report is indexed.
    pub(crate) dirs: Vec<PathBuf>,
}

pub(crate) fn run(args: BenchArgs) -> Result<()> {
    match args.action {
        Some(BenchAction::Fidelity(args)) => {
            match cuteafd_bench::fidelity_cli::execute(args) {
                Ok(true) => Ok(()),
                Ok(false) => std::process::exit(3),
                Err(error) => { eprintln!("fidelity: {error:#}"); std::process::exit(1); }
            }
        }
        Some(BenchAction::Publish(publish)) => {
            let matrix = publish.matrix.map_or_else(
                || publish.root.join(cuteafd_bench::publish::MATRIX_FILE), |path| path);
            let (readme, index, count) =
                cuteafd_bench::publish::publish(&publish.root, &publish.dirs, &matrix)?;
            eprintln!("{count} reports: updated {} and {}", readme.display(), index.display());
            Ok(())
        }
        Some(BenchAction::Smoke(smoke)) => match cuteafd_bench::smoke::run(smoke) {
            // Torn down after SIGTERM/SIGINT/SIGHUP: exit as the signal would have.
            Err(error) if error.downcast_ref::<cuteafd_bench::smoke::Cancelled>().is_some() => {
                let signal = error.downcast_ref::<cuteafd_bench::smoke::Cancelled>().map_or(15, |c| c.0);
                eprintln!("smoke: {error:#}");
                std::process::exit(128 + signal);
            }
            other => other,
        },
        Some(BenchAction::Cancel { url, api_key }) => cuteafd_bench::cli::cancel(&url, &api_key),
        Some(BenchAction::Panels { json }) => {
            let ids = cuteafd_bench::profiles::selectable_panel_ids();
            if json {
                println!("{}", serde_json::to_string(&ids)?);
            } else {
                for id in ids {
                    println!("{id}");
                }
            }
            Ok(())
        }
        Some(BenchAction::Export { json, out, root, export }) => {
            let mut report: cuteafd_bench::report::Report = serde_json::from_str(&std::fs::read_to_string(&json)?)?;
            // The exports re-render under the rule in force now (an nvidia NVFP4
            // card's absolute fidelity is informational, not a gate), so the
            // report is not reconciled here. The layout's split label is derived
            // from the recorded settings, so it follows the current rule too.
            cuteafd_bench::server::relabel_layout(&mut report.server.configuration);
            let out = out.unwrap_or_else(|| cuteafd_bench::cli::default_dir(&root, &report));
            for path in cuteafd_bench::cli::write_exports(&report, &out, &export)? {
                eprintln!("wrote {}", path.display());
            }
            Ok(())
        }
        None => {
            let run = args.run;
            let passes = match &run.passes {
                Some(text) => cuteafd_bench::profiles::parse_passes(text).map_err(anyhow::Error::msg)?,
                None => Vec::new(),
            };
            let lossless_set = run.lossless_set.as_deref().map(cuteafd_bench::panels::lossless::CaseSet::load).transpose()?;
            let options = cuteafd_bench::cli::RunOptions { url: run.url, profile: run.profile, panels: run.panels,
                passes, baseline: None, fabric: run.fabric, export: run.export, out: run.out, label: None, root: run.root, api_key: run.api_key, quiet: false, deadline: None,
                lossless_set, lossless_dump: run.lossless_dump, lossless_concurrency: run.lossless_concurrency, context_lengths: run.context_lengths.as_deref().map(cuteafd_bench::sweep::parse_lengths).transpose().map_err(anyhow::Error::msg)?,
                context_levels: run.context_levels.as_deref().map(cuteafd_bench::sweep::parse_levels).transpose().map_err(anyhow::Error::msg)?, context_suffix: run.context_suffix, panel_config: run.panel_config.into_iter().collect() };
            let (report, dir) = cuteafd_bench::cli::run(&options)?;
            println!("{}", dir.display());
            if report.quality_failed() {
                anyhow::bail!("the quality gate failed (exports are watermarked)");
            }
            Ok(())
        }
    }
}

use crate::shared::bench_seam::{
    core_view, derived_argument, family_of, log_reply_formats, placement_executor,
    replies_resolve_at_capture, reply_settings, serve_context_for_definition, transform_setting,
    DERIVED_ARGUMENTS,
};
#[cfg(test)]
pub(crate) use crate::shared::bench_seam::{assert_resolved_seam, fixture_prefix};

/// Records a serve command's resolved options (value, default, source) for
/// the benchmark; other commands record nothing.
pub(crate) fn capture(matches: &ArgMatches, memory: crate::cli::MemoryArgs, graph_floor: Option<&str>) -> Result<()> {
    if let Some(mut context) = serve_context(matches, Some(memory))? {
        if let Some(value) = graph_floor {
            context.settings.push(Setting { name: "graph-disable-low-mem".into(), value: Some(value.into()), default: None, source: "resolved".into() });
        }
        let formats = cuteafd_core::spark_reply::requested();
        let (prefill, decode) = reply_settings(&mut context, formats);
        transform_setting(&mut context, cuteafd_core::spark_reply::requested_transform().unwrap_or_default());
        if replies_resolve_at_capture(&context.command) { log_reply_formats(&prefill, &decode, formats); }
        cuteafd_bench::context::set(context);
    }
    Ok(())
}

/// The serve command's resolved settings, without publishing them. Tests read
/// this directly: `capture` stores one process-wide context, so a test that
/// called it would replace whatever another test was asserting.
fn serve_context(matches: &ArgMatches, memory: Option<crate::cli::MemoryArgs>)
    -> Result<Option<cuteafd_bench::context::ServerContext>> {
    let Some((name, sub)) = matches.subcommand() else { return Ok(None) };
    let command = crate::cli::Cli::command();
    let Some(definition) = command.find_subcommand(name) else { return Ok(None) };
    serve_context_for_definition(name, definition, sub, memory)
}

#[cfg(test)]
pub(crate) fn assert_resolved_family_seam<T>(family: &str, later: &[&str],
    seam: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut context = if family.starts_with("serve-") {
        let mut command = crate::cli::Cli::command();
        let definition = command.find_subcommand_mut(family).context("hidden serve command missing")?;
        let _ = definition.try_get_matches_from_mut([family, "--snapshot", "/fixture", "--native-lib", "/native"])?;
        let mut context = cuteafd_bench::context::ServerContext { command: family.into(), ..Default::default() };
        for argument in definition.get_arguments() {
            if let Some(name) = argument.get_long() {
                if derived_argument(family_of(family).unwrap_or(""), name) { context.require_resolved(name); }
            }
        }
        context
    } else {
        let command = crate::commands::family::FAMILIES.iter()
            .find(|(id, _, _)| *id == family).context("public family command missing")?.1;
        let mut argv = vec!["cuteafd", command, "--snapshot", "/fixture", "--native-lib", "/native"];
        if family == "step5" { argv.extend(["--peers", "127.0.0.1:19000"]); }
        let matches = crate::cli::Cli::command().try_get_matches_from(argv)?;
        serve_context(&matches, None)?.context("public serve context missing")?
    };
    reply_settings(&mut context, Default::default());
    let (result, facts) = cuteafd_bench::context::capture_resolved(seam);
    let result = result?;
    facts.apply(&mut context);
    let missing = context.validate_resolved().err().unwrap_or_default()
        .into_iter().collect::<std::collections::BTreeSet<_>>();
    let later = later.iter().map(|name| name.to_string())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(missing, later, "{family}: update CPU coverage or later-stage inventory; facts={facts:?}");
    context.derived.retain(|name| !later.contains(name));
    assert_eq!(context.validate_resolved(), Ok(()), "{family}: missing CPU runtime facts");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::FromArgMatches;

    #[test]
    fn sampled_decode_panel_config_parses_on_bench_cli() {
        let parsed = crate::cli::Cli::command().try_get_matches_from(["cuteafd", "bench", "--panels",
            "decode_content", "--panel-config", "decode_content={\"contents\":[\"code\"],\"temperature\":1.0,\"top_p\":0.95,\"seed\":42}"]).unwrap();
        let bench = BenchArgs::from_arg_matches(parsed.subcommand().unwrap().1).unwrap();
        assert_eq!(bench.run.panel_config[0].0, "decode_content");
        assert_eq!(bench.run.panel_config[0].1["seed"], 42);
    }

    #[test]
    fn lfm3_private_bench_captures_snapshot_and_native_cache_formats() {
        for cmd in ["serve-lfm3", "lfm3-serve"] {
            for split in [false, true] {
                let mut argv = vec!["cuteafd", cmd, "--snapshot", "/private/target",
                    "--gqa-kv-cache", "i8:i4", "--swa-kv-cache", "i8"];
                if split { argv.extend(["--split-device", "1"]); }
                let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
                let context = serve_context(&matches, None).unwrap().unwrap();
                assert_eq!(context.snapshot.as_deref(), Some(std::path::Path::new("/private/target")));
                for (name, value) in [("gqa-kv-cache", "i8:i4"), ("swa-kv-cache", "i8"), ("attention-placement", "heads")] {
                    assert!(context.settings.iter().any(|s| s.name == name && s.value.as_deref() == Some(value)), "{name}");
                }
            }
        }
        assert!(crate::commands::family::FAMILIES.iter().any(|(id, serve, golden)|
            *id == "lfm3" && *serve == "serve-lfm3" && *golden == Some("lfm3-golden")));
        assert!(crate::commands::family::FAMILIES.iter().any(|(id, serve, golden)|
            *id == "muse_glimmer" && *serve == "serve-muse-glimmer" && *golden == Some("muse-glimmer-golden")));
    }

    #[test]
    fn ernie_private_bench_context_uses_native_layer_and_fp32_settings() {
        let argv = ["cuteafd", "serve-ernie55f", "--snapshot", "/target", "--native-lib", "/native",
            "--split-device", "1", "--gateway", "off"];
        let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
        let mut context = serve_context(&matches, None).unwrap().unwrap();
        assert_eq!(reply_settings(&mut context, Default::default()), ("fp32".into(), "fp32".into()));
        let find = |name: &str| context.settings.iter().find(|s| s.name == name).unwrap();
        assert_eq!(find("attention-placement").value.as_deref(), Some("layers"));
        assert_eq!(find("spark-decode-reply-format").value.as_deref(), Some("fp32"));
        assert_eq!(find("pool-tokens").source, "unresolved");
        assert!(crate::commands::family::FAMILIES.iter().any(|(id, _, _)| *id == "ernie55_flash"));
    }

    #[test]
    fn kv_cache_settings_record_the_canonical_spelling() {
        let value = |argv: &[&str], name: &str| {
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let context = serve_context(&matches, None).unwrap().unwrap();
            context.settings.iter().find(|s| s.name == name).and_then(|s| s.value.clone())
        };
        let kimi = ["cuteafd", "serve-kimi", "--snapshot", "/s", "--native-lib", "/l", "--mla-kv-cache", "fp8:bf16",
            "--draft-kv-cache", "bf16"];
        assert_eq!(value(&kimi, "mla-kv-cache").as_deref(), Some("fp8"));
        assert_eq!(value(&kimi, "draft-kv-cache").as_deref(), Some("bf16"));
        let mimo = ["cuteafd", "serve-mimo", "--snapshot", "/s", "--native-lib", "/l", "--gqa-kv-cache", "i8:i8",
            "--swa-kv-cache", "fp8"];
        assert_eq!(value(&mimo, "gqa-kv-cache").as_deref(), Some("i8"));
        assert_eq!(value(&mimo, "swa-kv-cache").as_deref(), Some("fp8"));
    }

    /// #416: every serve command with a KV option records its precision key (`gqa-kv-cache` or
    /// `mla-kv-cache`) in the captured context that reports and fidelity runs carry, and no family
    /// serve replaces that context afterwards (MiniMax's did, so its runs held only `kv-format`).
    #[test]
    fn every_kv_family_serve_records_its_precision_key() {
        let command = crate::cli::Cli::command();
        let mut checked = Vec::new();
        for &(id, serve, _) in crate::commands::family::FAMILIES {
            let definition = command.find_subcommand(serve).unwrap_or_else(|| panic!("{serve}"));
            let longs = definition.get_arguments().filter_map(|arg| arg.get_long()).collect::<Vec<_>>();
            let Some(key) = ["gqa-kv-cache", "mla-kv-cache"].into_iter().find(|key| longs.contains(key)) else {
                assert!(!longs.iter().any(|long| long.ends_with("kv-cache") && !long.starts_with("sidecar-")
                    && *long != "draft-kv-cache" && *long != "swa-kv-cache"),
                    "{serve}: a KV option without a precision key: {longs:?}");
                continue;
            };
            let matches = command.clone().try_get_matches_from(["cuteafd", serve, "--snapshot", "/s",
                "--native-lib", "/l"]).unwrap();
            let context = serve_context(&matches, None).unwrap().unwrap();
            assert!(context.settings.iter().any(|s| s.name == key && s.value.is_some()), "{id} ({serve}) records no {key}");
            checked.push(id);
        }
        assert!(checked.contains(&"minimax_m3") && checked.contains(&"mimo_v2") && checked.contains(&"kimi_k3"), "{checked:?}");
        // Families amend the captured context; replacing it drops every recorded option.
        let mut stack: Vec<std::path::PathBuf> = crate::shared::source_paths::all_family_src_dirs()
            .into_iter().map(|(_, dir)| dir).collect();
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() { stack.push(path); continue; }
                if path.extension().is_some_and(|e| e == "rs") {
                    let source = std::fs::read_to_string(&path).unwrap();
                    assert!(!source.contains("cuteafd_bench::context::set(cuteafd_bench::context::ServerContext"),
                        "{} replaces the captured serve context", path.display());
                }
            }
        }
    }

    /// #650 (review #2086): Inkling 2 and Inkling 2 Mini normalize `decode-graph-buckets` like Qwen4. Capture
    /// never reports the requested mode (`auto`, `on` and `off` all start unresolved) and
    /// startup's admitted decision (`startup::prepare_target` / `startup::prepare`, `set_resolved` on/off) is the
    /// only value a report carries; the requested default stays recorded.
    #[test]
    fn inkling2_and_mini_decode_graph_buckets_report_the_resolved_mode_like_qwen4() {
        for family in ["inkling2", "inkling2_mini", "qwen4"] {
            assert!(derived_argument(family, "decode-graph-buckets"), "{family}");
        }
        let commands: [&[&str]; 2] = [&["serve-inkling2", "--peers", "10.55.0.1:19923"], &["serve-inkling2-mini"]];
        for ((requested, effective), command) in [(None, "off"), (Some("auto"), "off"), (Some("on"), "on"), (Some("off"), "off")]
            .into_iter().flat_map(|mode| commands.map(|command| (mode, command))) {
            let mut argv = vec!["cuteafd", command[0], "--snapshot", "/model", "--native-lib", "/opt/lib.so"];
            argv.extend(&command[1..]);
            if let Some(mode) = requested { argv.extend(["--decode-graph-buckets", mode]); }
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let mut context = serve_context(&matches, None).unwrap().expect("Inkling serve context");
            let find = |context: &cuteafd_bench::context::ServerContext| context.settings.iter()
                .find(|s| s.name == "decode-graph-buckets").cloned().expect("decode-graph-buckets captured");
            assert!(context.derived.iter().any(|name| name == "decode-graph-buckets"), "{command:?} {requested:?}");
            let captured = find(&context);
            assert_eq!((captured.value.as_deref(), captured.source.as_str()), (None, "unresolved"), "{requested:?}");
            let missing = |context: &cuteafd_bench::context::ServerContext| context.validate_resolved().err()
                .unwrap_or_default().contains(&"decode-graph-buckets".to_owned());
            assert!(missing(&context), "{requested:?}");
            cuteafd_bench::context::ResolvedSettings::default().value("decode-graph-buckets", effective).apply(&mut context);
            let resolved = find(&context);
            assert_eq!((resolved.value.as_deref(), resolved.default.as_deref(), resolved.source.as_str()),
                (Some(effective), Some("auto"), "resolved"), "{requested:?}");
            assert_eq!(context.settings.iter().filter(|s| s.name == "decode-graph-buckets").count(), 1);
            assert!(!missing(&context), "{requested:?}");
        }
    }

    /// Review #1463: MiniMax's resolved non-default `gqa-kv-cache` (the BMS pages) replaces the
    /// captured CLI record, keeping its default, while an unrelated captured setting and its
    /// default are untouched.
    #[test]
    fn minimax_publishes_resolved_bms_kv_and_keeps_unrelated_settings() {
        for kv in ["i4m", "i8:i4m"] {
            let argv = ["cuteafd", "serve-minimax", "--snapshot", "/s", "--native-lib", "/l", "--gqa-kv-cache", kv];
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let mut context = serve_context(&matches, None).unwrap().unwrap();
            let before = context.settings.iter().find(|s| s.name == "decode-graph-buckets").cloned().unwrap();
            assert_eq!((before.default.as_deref(), before.source.as_str()), (Some("auto"), "default"));
            let crate::cli::Commands::ServeMinimax(args) = <crate::cli::Cli as clap::Parser>::try_parse_from(argv).unwrap().command
                else { unreachable!() };
            crate::families::minimax_m3::serve::resolved_settings(&args, 64).apply(&mut context);
            let kv_settings = context.settings.iter().filter(|s| s.name == "gqa-kv-cache").collect::<Vec<_>>();
            assert_eq!(kv_settings.len(), 1, "{kv}: one gqa-kv-cache record");
            assert_eq!((kv_settings[0].value.as_deref(), kv_settings[0].default.as_deref(), kv_settings[0].source.as_str()),
                (Some(kv), Some("fp8"), "resolved"), "{kv}");
            let after = context.settings.iter().find(|s| s.name == "decode-graph-buckets").unwrap();
            assert_eq!((after.value.as_deref(), after.default.as_deref(), after.source.as_str()),
                (before.value.as_deref(), Some("auto"), "default"));
        }
    }

    #[test]
    fn derived_cli_requests_are_not_effective_runtime_values() {
        let matches = crate::cli::Cli::command().try_get_matches_from([
            "cuteafd", "serve-glmf", "--snapshot", "/s", "--native-lib", "/l", "--slots", "8",
            "--index-cache", "keys",
        ]).unwrap();
        let context = serve_context(&matches, None).unwrap().unwrap();
        for name in ["slots", "index-cache", "draft-context-slots"] {
            let value = context.settings.iter().find(|s| s.name == name).unwrap();
            assert_eq!(value.source, "unresolved");
            assert!(value.value.is_none());
        }
        assert!(context.validate_resolved().is_err());
    }

    #[test]
    fn only_ergo_defers_its_reply_log_to_the_served_policy() {
        for &(family, serve, _) in crate::commands::family::FAMILIES {
            assert_eq!(replies_resolve_at_capture(serve), family != "ergo", "{serve}");
        }
    }

    #[test]
    fn cards_record_resolved_reply_pair_and_omission_separately() {
        use cuteafd_core::{spark_reply::SparkReplyFormats, SparkReplyFormat::{Bf16, Fp8}};
        for command in ["serve-muse", "serve-glm"] {
            let mut context = cuteafd_bench::context::ServerContext { command: command.into(), ..Default::default() };
            let omitted = SparkReplyFormats::default();
            reply_settings(&mut context, omitted);
            assert_eq!(context.settings[0].value.as_deref(), Some(if command == "serve-muse" { "nvfp4" } else { "bf16" }));
            assert_eq!(context.settings[1].value.as_deref(), Some("bf16"));
            assert!(context.settings[2..].iter().all(|setting| setting.value.as_deref() == Some("false")));
            reply_settings(&mut context, SparkReplyFormats { prefill: None, decode: Some(Bf16) });
            assert_eq!(context.settings[2].value.as_deref(), Some("false"));
            assert_eq!(context.settings[3].value.as_deref(), Some("true"), "explicit default is not omission");
            reply_settings(&mut context, SparkReplyFormats { prefill: Some(Fp8), decode: Some(Fp8) });
            assert_eq!(context.settings.len(), 4, "one canonical record per resolved setting");
            assert_eq!(context.settings[0].value.as_deref(), Some("fp8"));
            assert_eq!(context.settings[1].value.as_deref(), Some("fp8"));
            assert!(context.settings[2..].iter().all(|setting| setting.value.as_deref() == Some("true")));
            assert!(context.settings.iter().all(|setting| setting.source == "resolved"));
            transform_setting(&mut context, Default::default());
            transform_setting(&mut context, Default::default());
            assert_eq!(context.settings.len(), 5, "one transform record");
            assert_eq!((context.settings[4].value.as_deref(), context.settings[4].default.as_deref()), (Some("off"), Some("off")));
        }
    }

    #[test]
    fn every_serve_family_command_has_a_placement_executor() {
        use cuteafd_loader_plan::plan::RuntimeStatus;
        let families = crate::commands::family::FAMILIES.iter()
            .map(|&(family, _, _)| family).collect::<std::collections::BTreeSet<_>>();
        let executors = cuteafd_loader_placement::placement::executor_modes::EXECUTORS.iter()
            .map(|executor| executor.family).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(families.len(), crate::commands::family::FAMILIES.len(), "duplicate serve family");
        assert_eq!(executors.len(), cuteafd_loader_placement::placement::executor_modes::EXECUTORS.len(), "duplicate executor family");
        let missing_executors = families.difference(&executors).copied().collect::<Vec<_>>();
        assert!(missing_executors.is_empty(),
            "serve families missing placement executor: {missing_executors:?}");
        // Planned families may register placement executors ahead of their serve command;
        // every serving executor (and any non-planned executor) must register in FAMILIES.
        for family in executors.difference(&families).copied() {
            let entry = cuteafd_loader::plan::family_registry::registry().iter().copied()
                .find(|entry| entry.id() == family)
                .unwrap_or_else(|| panic!("placement executor {family} has no family registry entry"));
            assert_eq!(entry.runtime(), RuntimeStatus::Planned,
                "serving placement executor {family} must be registered in commands::family::FAMILIES");
        }
    }

    #[test]
    fn missing_placement_executor_is_a_typed_error() {
        let error = placement_executor("unregistered").unwrap_err();
        assert_eq!(error.to_string(), "no placement executor registered for unregistered");
        let matches = crate::cli::Cli::command().try_get_matches_from([
            "cuteafd", "serve-glm", "--snapshot", "/s", "--native-lib", "/l",
        ]).unwrap();
        let error = core_view("unregistered", matches.subcommand().unwrap().1, "auto").unwrap_err();
        assert!(error.downcast_ref::<crate::shared::bench_seam::MissingPlacementExecutor>().is_some());
    }

    #[test]
    fn step5_context_uses_registered_native_attention_placement() {
        for (extra, resolved) in [(vec![], "heads"), (vec!["--split-device", "1"], "layers")] {
            let argv = ["cuteafd", "serve-step5", "--snapshot", "/s", "--native-lib", "/l", "--peers", "127.0.0.1:19000"]
                .into_iter().chain(extra).collect::<Vec<_>>();
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let context = serve_context(&matches, None).unwrap().expect("Step-5 serve context");
            assert_eq!(context.family, None);
            let placement = context.settings.iter().find(|s| s.name == "attention-placement").unwrap();
            assert_eq!(placement.value.as_deref(), Some(resolved));
            assert_eq!(placement.default.as_deref(), Some("layers"));
            assert!(core_view("step5", matches.subcommand().unwrap().1, "context").is_err());
        }
    }

    #[test]
    fn context_load_arguments_parse_and_validate() {
        let args = |lengths: &str, levels: &str| crate::cli::Cli::command().try_get_matches_from([
            "cuteafd", "bench", "--panels", "context_load", "--context-lengths", lengths, "--context-levels", levels]);
        let parsed = args("32768,131072", "1,8,16").unwrap();
        let bench = BenchArgs::from_arg_matches(parsed.subcommand().unwrap().1).unwrap();
        assert_eq!(bench.run.context_lengths.as_deref(), Some("32768,131072"));
        assert_eq!(bench.run.context_levels.as_deref(), Some("1,8,16"));
        let suffix = |n: &str| crate::cli::Cli::command().try_get_matches_from([
            "cuteafd", "bench", "--panels", "context_load", "--context-suffix", n]);
        let parsed = suffix("512").unwrap();
        assert_eq!(BenchArgs::from_arg_matches(parsed.subcommand().unwrap().1).unwrap().run.context_suffix, Some(512));
        assert!(suffix("0").is_ok());
        for n in ["-1", "1048577", "abc"] { assert!(suffix(n).is_err()); }
        for (l, c) in [("255", "1"), ("1048577", "1"), ("abc", "1"), ("32768", "0"), ("32768", "8,8")] {
            assert!(args(l, c).is_err());
        }
    }

    #[test]
    fn a_split_device_admits_two_gpu_attention_placements() {
        use cuteafd_loader_placement::{placement::AttentionPlacement::Context, placement::AttentionPlacement::Heads};
        let serve = |extra: &[&str]| {
            let argv = ["cuteafd", "serve-glm", "--snapshot", "/s", "--native-lib", "/l"].into_iter()
                .chain(extra.iter().copied()).collect::<Vec<_>>();
            crate::cli::Cli::command().try_get_matches_from(argv).unwrap()
        };
        let split = serve(&["--split-device", "1"]);
        let (_, sub) = split.subcommand().unwrap();
        assert_eq!(core_view("glm5", sub, "context").unwrap(), Context);
        assert_eq!(core_view("glm5", sub, "auto").unwrap(), Context);
        assert_eq!(core_view("glm5", sub, "heads").unwrap(), Heads);
        let one = serve(&[]);
        let (_, sub) = one.subcommand().unwrap();
        assert!(core_view("glm5", sub, "context").is_err());
        assert_eq!(core_view("glm5", sub, "auto").unwrap(), Heads);
    }

    #[test]
    fn dense_qwen_context_leaves_family_to_loader_and_reports_active_draft_settings() {
        for draft in [None, Some("/model/dspark")] {
            let mut argv = vec!["cuteafd", "serve-qwen35", "--snapshot", "/target", "--native-lib", "/native.so"];
            if let Some(snapshot) = draft { argv.extend(["--draft", snapshot, "--draft-length", "7"]); }
            let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
            let context = serve_context(&matches, None).unwrap().expect("dense serve context");
            assert_eq!(context.family, None);
            assert_eq!(context.snapshot.as_deref(), Some(std::path::Path::new("/target")));
            let configuration = cuteafd_bench::server::configuration(&context, &Default::default());
            assert_eq!(configuration.speculator.is_some(), draft.is_some());
            if draft.is_some() {
                assert_eq!(configuration.speculator.as_deref(), Some("dSpark (dspark)"));
                assert_eq!(context.settings.iter().find(|s| s.name == "draft-length").unwrap().value.as_deref(), Some("7"));
            }
        }
    }

    #[test]
    fn serve_options_are_captured_with_defaults_and_sources() {
        let argv = ["cuteafd", "--gpu-memory-cap", "32GiB", "serve-qwen4", "--snapshot", "/hub/models--Qwen--Q/snapshots/abc", "--native-lib",
            "/opt/lib.so", "--max-sequences", "2"];
        let matches = crate::cli::Cli::command().try_get_matches_from(argv).unwrap();
        let cli = crate::cli::Cli::from_arg_matches(&matches).unwrap();
        capture(&matches, cli.memory, cli.graph_disable_low_mem.as_deref()).unwrap();
        let context = cuteafd_bench::context::get();
        assert_eq!(context.family, None);
        assert_eq!(context.snapshot.as_deref(), Some(std::path::Path::new("/hub/models--Qwen--Q/snapshots/abc")));
        let find = |name: &str| context.settings.iter().find(|s| s.name == name).cloned()
            .unwrap_or_else(|| panic!("{name} missing"));
        let budget = find("gpu-memory-cap");
        assert_eq!((budget.value.as_deref(), budget.default.as_deref(), budget.source.as_str()),
            (Some("34359738368"), None, "cli"));
        assert_eq!(context.settings.iter().filter(|s| s.name == budget.name).count(), 1);
        let sequences = find("max-sequences");
        assert_eq!((sequences.value.as_deref(), sequences.default.as_deref(), sequences.source.as_str()),
            (Some("2"), Some("4"), "cli"));
        assert!(sequences.differs());
        let output = find("max-output-tokens");
        assert_eq!(output.source, "default");
        assert!(!output.differs());
        assert!(!context.settings.iter().any(|s| s.name == "no-copy-drafts"));
        assert!(context.derived.iter().any(|name| name == "decode-graph-buckets"));
        assert_eq!(find("decode-graph-buckets").source, "unresolved");
    }

    #[test]
    fn attention_placement_is_reported_once_as_the_resolved_value() {
        let serve = |extra: &[&str]| {
            let argv = ["cuteafd", "serve-glmf", "--snapshot", "/s", "--native-lib", "/l"].into_iter()
                .chain(extra.iter().copied()).collect::<Vec<_>>();
            crate::cli::Cli::command().try_get_matches_from(argv).unwrap()
        };
        let placement = |context: &cuteafd_bench::context::ServerContext| context.settings.iter()
            .filter(|s| s.name == "attention-placement" || s.name == "CUTEAFD_ATTENTION_PLACEMENT")
            .cloned().collect::<Vec<_>>();
        let split = serve_context(&serve(&["--split-device", "1", "--attention-placement", "context"]), None)
            .unwrap().expect("serve context");
        let placed = placement(&split);
        assert_eq!(placed.len(), 1, "{placed:?}");
        assert_eq!((placed[0].value.as_deref(), placed[0].default.as_deref(), placed[0].source.as_str()),
            (Some("context"), Some("context"), "resolved"));
        let one = serve_context(&serve(&[]), None).unwrap().expect("serve context");
        let placed = placement(&one);
        assert_eq!(placed.len(), 1, "{placed:?}");
        assert_eq!(placed[0].value.as_deref(), Some("heads"));
    }

    #[test]
    fn bench_panels_subcommand_parses_json_flag() {
        let matches = crate::cli::Cli::command().try_get_matches_from(["cuteafd", "bench", "panels", "--json"]).unwrap();
        let bench = BenchArgs::from_arg_matches(matches.subcommand().unwrap().1).unwrap();
        assert!(matches!(bench.action, Some(BenchAction::Panels { json: true })));
    }
}

/// `--lossless-concurrency`: 1..=64 cases in flight per arm.
fn parse_lossless_concurrency(value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(n) if (1..=64).contains(&n) => Ok(n),
        _ => Err(format!("expected 1..=64, got {value:?}")),
    }
}
