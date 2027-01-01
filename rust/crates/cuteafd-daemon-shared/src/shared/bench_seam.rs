//! Shared family command table, derived-argument inventory, and benchmark
//! serve-context / test seam helpers (used by `commands::bench`,
//! `commands::family`, and per-family unit tests without depending on `Cli`).
use anyhow::Result;
#[cfg(any(test, feature = "test-support"))]
use anyhow::Context;
use clap::ArgMatches;
use cuteafd_bench::report::Setting;
use std::path::PathBuf;

/// (family id, serve subcommand, golden subcommand). Kept in sync with
/// `scripts/lib/family-keys.sh` and `cuteafd_loader::plan::family_registry::registry`.
pub const FAMILIES: &[(&str, &str, Option<&str>)] = &[
    ("deepseek_v41", "serve-native", Some("v41-golden")),
    ("deepseek_v4", "serve-dsv4", Some("dsv4-golden")),
    ("glm5", "serve-glm", Some("glm-golden")),
    ("glm5_flash", "serve-glmf", Some("glmf-golden")),
    ("glm54", "serve-glm54", Some("glm54-golden")),
    ("mimo_v2", "serve-mimo", Some("mimo-golden")),
    ("qwen4", "serve-qwen4", Some("qwen4-golden")),
    ("qwen4_moe", "serve-qwen4", Some("qwen4-golden")),
    ("qwen3_5", "serve-qwen35", Some("qwen35-golden")),
    ("kimi_k3", "serve-kimi", Some("kimi-golden")),
    ("step5", "serve-step5", Some("step5-golden")),
    ("muse_glimmer", "serve-muse-glimmer", Some("muse-glimmer-golden")),
    ("muse_spark", "serve-muse", Some("muse-golden")),
    ("minimax_m3", "serve-minimax", Some("minimax-golden")),
    ("inkling2", "serve-inkling2", Some("inkling2-golden")),
    ("inkling2_mini", "serve-inkling2-mini", Some("inkling2-mini-golden")),
    ("hy4_flash", "serve-hy4f", Some("hy4f-golden")),
    ("hy4", "serve-hy4", Some("hy4-golden")),
    ("ernie55_flash", "serve-ernie55f", None),
    ("ergo", "serve-ergo", Some("ergo-golden")),
    ("ling33", "serve-ling33", Some("ling33-golden")),
    ("lfm3", "serve-lfm3", Some("lfm3-golden")),
    ("nemochonk", "serve-nemochonk", Some("nemochonk-golden")),
];

#[derive(Debug, thiserror::Error)]
#[error("no placement executor registered for {family}")]
pub struct MissingPlacementExecutor {
    pub family: String,
}

pub fn placement_executor(
    family: &str,
) -> std::result::Result<cuteafd_loader_placement::placement::ExecutorModes, MissingPlacementExecutor> {
    cuteafd_loader_placement::placement::executor_modes::executor(family)
        .ok_or_else(|| MissingPlacementExecutor { family: family.to_owned() })
}

/// Serve commands and their family ids.
pub fn family_of(command: &str) -> Option<&'static str> {
    // Hidden compatibility alias; canonical `serve-lfm3` resolves via `FAMILIES`.
    if command == "lfm3-serve" {
        return Some("lfm3");
    }
    if command == "serve-ernie55f" {
        return Some("ernie55_flash");
    }
    FAMILIES
        .iter()
        .find(|(_, serve, _)| *serve == command)
        .map(|(id, _, _)| *id)
}

/// Ergo's omitted prefill format follows its expert format, known only after planning:
/// `serve-ergo` logs the pair itself once it has the policy.
pub fn replies_resolve_at_capture(command: &str) -> bool {
    command != "serve-ergo"
}

pub fn log_reply_formats(
    prefill: &str,
    decode: &str,
    formats: cuteafd_core::spark_reply::SparkReplyFormats,
) {
    tracing::info!(
        %prefill,
        %decode,
        prefill_explicit = formats.prefill.is_some(),
        decode_explicit = formats.decode.is_some(),
        "resolved Spark reply phase formats"
    );
}

/// The reply transform rides every record beside the reply formats. The default is `off`, as
/// `bf16` is below; `serve-ergo` replaces both with the served package's own defaults.
pub fn transform_setting(
    context: &mut cuteafd_bench::context::ServerContext,
    transform: cuteafd_core::spark_reply::SparkReplyTransform,
) {
    context.settings.retain(|setting| setting.name != "spark-reply-transform");
    context.settings.push(Setting {
        name: "spark-reply-transform".into(),
        value: Some(transform.to_string()),
        default: Some("off".into()),
        source: "resolved".into(),
    });
}

pub fn reply_settings(
    context: &mut cuteafd_bench::context::ServerContext,
    formats: cuteafd_core::spark_reply::SparkReplyFormats,
) -> (String, String) {
    let partial = context.command == "serve-muse";
    let native_ernie = context.command == "serve-ernie55f";
    let (prefill, decode) = if native_ernie {
        ("fp32".to_owned(), "fp32".to_owned())
    } else {
        (formats.prefill(partial).to_string(), formats.decode().to_string())
    };
    for (name, value, default) in [
        (
            "spark-prefill-reply-format",
            prefill.clone(),
            if native_ernie {
                "fp32".to_owned()
            } else {
                cuteafd_core::spark_reply::SparkReplyFormats::default()
                    .prefill(partial)
                    .to_string()
            },
        ),
        (
            "spark-decode-reply-format",
            decode.clone(),
            if native_ernie { "fp32" } else { "bf16" }.to_owned(),
        ),
        (
            "spark-prefill-reply-format-explicit",
            formats.prefill.is_some().to_string(),
            "false".to_owned(),
        ),
        (
            "spark-decode-reply-format-explicit",
            formats.decode.is_some().to_string(),
            "false".to_owned(),
        ),
    ] {
        context.settings.retain(|setting| setting.name != name);
        context.settings.push(Setting {
            name: name.into(),
            value: Some(value),
            default: Some(default),
            source: "resolved".into(),
        });
    }
    (prefill, decode)
}

/// Startup-derived argument definitions. This typed registry is shared by
/// capture and the rewrite inventory gate; adding a normalizer requires an entry.
#[derive(Clone, Copy)]
pub struct DerivedArguments {
    pub family: Option<&'static str>,
    pub names: &'static [&'static str],
}

pub const DERIVED_ARGUMENTS: &[DerivedArguments] = &[
    DerivedArguments {
        family: None,
        names: &[
            "max-context-tokens",
            "pool-tokens",
            "kv-format",
            "prefill-rows",
            "prefill-waves",
            "prefill-span-rows",
            "prefill-units",
            "rtx-expert-layers",
            "onboard",
            "attention-placement",
            "attention-plan-rows",
            "decode-rows",
            "prefix-cache-entries",
            "spark-prefill-reply-format",
            "spark-decode-reply-format",
        ],
    },
    DerivedArguments {
        family: Some("glm5"),
        names: &[
            "max-sequences",
            "draft-context-slots",
            "prefix-mark-slots",
            "draft-fp8",
            "decode-graphs",
        ],
    },
    DerivedArguments {
        family: Some("glm5_flash"),
        names: &[
            "exl3-decode",
            "exl3-prefill",
            "max-sequences",
            "slots",
            "draft-sequences",
            "draft-context-slots",
            "index-cache",
            "prefix-marks",
            "split-device",
            "draft-fp8",
            "kda-output-shard",
            "kda-prefill-expanded",
            "kda-fp32-partials",
            "fp8-head",
            "kda-fp8",
            "kda-nvfp4-gate",
            "fp8-prefill",
            "decode-graphs",
        ],
    },
    DerivedArguments {
        family: Some("glm54"),
        names: &["draft-context-slots", "draft-fp8"],
    },
    DerivedArguments {
        family: Some("mimo_v2"),
        names: &[
            "max-sequences",
            "rings",
            "draft-sequences",
            "draft-context-slots",
            "http-queue-depth",
            "split-device",
            "embedding-placement",
            "fp8-head",
            "fp8-o-proj",
            "draft-fp8",
            "draft-representation",
        ],
    },
    DerivedArguments {
        family: Some("qwen4"),
        names: &["slots", "mtp", "decode-graph-buckets"],
    },
    DerivedArguments {
        family: Some("inkling2"),
        names: &["decode-graph-buckets"],
    },
    DerivedArguments {
        family: Some("inkling2_mini"),
        names: &["decode-graph-buckets"],
    },
    DerivedArguments {
        family: Some("muse_glimmer"),
        names: &["decode-graph-buckets"],
    },
    DerivedArguments {
        family: Some("hy4_flash"),
        names: &["peers", "engram-peers", "dfly2", "tp2-dflash", "exl3-prefill", "exl3-decode"],
    },
    DerivedArguments {
        family: Some("hy4"),
        names: &["dfly2", "tp2-dflash"],
    },
    DerivedArguments {
        family: Some("deepseek_v41"),
        names: &[
            "prefill-batch-tokens",
            "prefill-reserve-rows",
            "decode-lanes",
            "max-context-tokens",
            "embedding-placement",
            "kv-pool-size",
            "host-cache-placement",
            "engram-placement",
        ],
    },
];

pub fn derived_argument(family: &str, name: &str) -> bool {
    DERIVED_ARGUMENTS
        .iter()
        .any(|rule| rule.family.is_none_or(|id| id == family) && rule.names.contains(&name))
}

/// The attention placement `requested` resolves to for a serve command: two coordinator GPUs
/// are generic serve's `--rtx-gpus 2` or a family's `--split-device`.
pub fn core_view(
    family: &str,
    sub: &ArgMatches,
    requested: &str,
) -> Result<cuteafd_loader_placement::placement::AttentionPlacement> {
    let requested =
        cuteafd_loader_placement::placement::attention::parse(requested).map_err(anyhow::Error::msg)?;
    let executor = placement_executor(family)?;
    let peer = sub
        .try_get_one::<u32>("rtx_gpus")
        .ok()
        .flatten()
        .is_some_and(|&gpus| gpus == 2)
        || sub
            .try_get_one::<i32>("split_device")
            .ok()
            .flatten()
            .is_some();
    let ranks = if peer { 2 } else { 1 };
    if family == "ernie55_flash" {
        return cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::resolve_attention(requested, ranks);
    }
    Ok(executor.check_attention(requested, ranks, peer)?)
}

/// Build a serve command's `ServerContext` from its clap definition and matched subcommand args.
pub fn serve_context_for_definition(
    name: &str,
    definition: &clap::Command,
    sub: &ArgMatches,
    memory: Option<crate::shared::cli::MemoryArgs>,
) -> Result<Option<cuteafd_bench::context::ServerContext>> {
    let Some(family) = family_of(name) else {
        return Ok(None);
    };
    let mut settings: Vec<Setting> = Vec::new();
    let mut snapshot = None;
    let mut derived = Vec::new();
    for arg in definition.get_arguments() {
        let id = arg.get_id().as_str();
        if matches!(
            id,
            "help"
                | "version"
                | "gpu_memory_cap"
                | "spark_memory_cap"
                | "gpu_reserve"
                | "spark_reserve"
                | "family_reserve"
                | "memory_padding"
                | "graph_node_padding"
                | "kv_target_tokens"
                | "kv_min_tokens"
                | "kv_max_tokens"
        ) {
            continue;
        }
        let value = sub.get_raw(id).map(|values| {
            values
                .map(|v| v.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(",")
        });
        let source = match sub.value_source(id) {
            Some(clap::parser::ValueSource::CommandLine) => "cli",
            Some(clap::parser::ValueSource::EnvVariable) => "env",
            Some(clap::parser::ValueSource::DefaultValue) => "default",
            _ => "unset",
        };
        let name = arg
            .get_long()
            .map(str::to_string)
            .unwrap_or_else(|| id.replace('_', "-"));
        if derived_argument(family, &name) {
            derived.push(name.clone());
        }
        if value.is_none() && source == "unset" && !derived_argument(family, &name) {
            continue;
        }
        let mut defaults: Vec<String> = arg
            .get_default_values()
            .iter()
            .map(|v| v.to_string_lossy().into_owned())
            .collect();
        if defaults.is_empty() {
            match arg.get_action() {
                clap::ArgAction::SetTrue => defaults.push("false".into()),
                clap::ArgAction::SetFalse => defaults.push("true".into()),
                _ => {}
            }
        }
        let name = arg
            .get_long()
            .map(str::to_string)
            .unwrap_or_else(|| id.replace('_', "-"));
        let value =
            value.map(|value| cuteafd_core::canonical_kv_value(&name, &value).unwrap_or(value));
        if name == "snapshot" {
            snapshot = value.as_ref().map(PathBuf::from);
        }
        settings.push(Setting {
            name,
            value,
            default: (!defaults.is_empty()).then(|| defaults.join(",")),
            source: source.to_string(),
        });
    }
    if let Some(memory) = memory {
        if let Some(value) = memory.graph_node_padding {
            settings.push(Setting {
                name: "graph-node-padding".into(),
                value: Some(value.to_string()),
                default: None,
                source: "cli".into(),
            });
        }
        for (name, value) in [
            ("gpu-memory-cap", memory.gpu_memory_cap),
            ("spark-memory-cap", memory.spark_memory_cap),
            ("gpu-reserve", memory.gpu_reserve),
            ("spark-reserve", memory.spark_reserve),
            ("family-reserve", memory.family_reserve),
            ("memory-padding", memory.memory_padding),
            ("kv-target-tokens", memory.kv_target_tokens),
            ("kv-min-tokens", memory.kv_min_tokens),
            ("kv-max-tokens", memory.kv_max_tokens),
        ] {
            if let Some(value) = value {
                settings.push(Setting {
                    name: name.into(),
                    value: Some(value.to_string()),
                    default: None,
                    source: "cli".into(),
                });
            }
        }
    }
    let requested = sub
        .try_get_one::<String>("attention_placement")
        .ok()
        .flatten()
        .map(String::as_str)
        .map(str::to_owned)
        .or_else(|| std::env::var("CUTEAFD_ATTENTION_PLACEMENT").ok())
        .unwrap_or_else(|| "auto".into());
    let mode = core_view(family, sub, &requested)?;
    let default = placement_executor(family)?.attention_default();
    settings.retain(|setting| setting.name != "attention-placement");
    settings.push(Setting {
        name: "attention-placement".into(),
        value: Some(mode.to_string()),
        default: Some(default.to_string()),
        source: "resolved".into(),
    });
    settings.push(Setting {
        name: "per-layer-timing".into(),
        value: Some(
            if crate::shared::draft::timing_profile() {
                "on (perturbing)"
            } else {
                "off"
            }
            .into(),
        ),
        default: None,
        source: "resolved".into(),
    });
    settings.extend(
        cuteafd_bench::context::env_settings()
            .into_iter()
            .filter(|setting| setting.name != "CUTEAFD_ATTENTION_PLACEMENT"),
    );
    let mut context = cuteafd_bench::context::ServerContext {
        command: name.to_string(),
        snapshot,
        settings,
        ..Default::default()
    };
    for name in derived {
        context.require_resolved(&name);
    }
    Ok(Some(context))
}

#[cfg(any(test, feature = "test-support"))]
pub fn fixture_prefix() -> crate::shared::prefix::PrefixArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        prefix: crate::shared::prefix::PrefixArgs,
    }
    Cli::try_parse_from(["fixture"]).unwrap().prefix
}

#[cfg(any(test, feature = "test-support"))]
pub fn assert_resolved_seam<T>(family: &str, names: &[&str], seam: impl FnOnce() -> T) -> T {
    let (result, facts) = cuteafd_bench::context::capture_resolved(seam);
    let mut context = cuteafd_bench::context::ServerContext::default();
    for name in names {
        assert!(
            derived_argument(family, name),
            "{family}/{name} must be marked derived"
        );
        context.require_resolved(name);
    }
    facts.apply(&mut context);
    assert_eq!(context.validate_resolved(), Ok(()), "{family}: {facts:?}");
    result
}

/// Family-local equivalent of `commands::bench::assert_resolved_family_seam`
/// parameterized by the family's own `ServeArgs: clap::Args`, so family unit
/// tests verify their derived-argument seam without depending on the top-level `Cli`.
#[cfg(any(test, feature = "test-support"))]
pub fn assert_resolved_args_seam<A: clap::Args, T>(
    family: &'static str,
    later: &[&str],
    seam: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let mut context = if family.starts_with("serve-") {
        let mut definition = A::augment_args(clap::Command::new(family));
        let _ = definition.try_get_matches_from_mut([
            family,
            "--snapshot",
            "/fixture",
            "--native-lib",
            "/native",
        ])?;
        let mut context = cuteafd_bench::context::ServerContext {
            command: family.into(),
            ..Default::default()
        };
        for argument in definition.get_arguments() {
            if let Some(name) = argument.get_long() {
                if derived_argument(family_of(family).unwrap_or(""), name) {
                    context.require_resolved(name);
                }
            }
        }
        context
    } else {
        let command = FAMILIES
            .iter()
            .find(|(id, _, _)| *id == family)
            .context("public family command missing")?
            .1;
        let sub_def = A::augment_args(clap::Command::new(command));
        let root_def = <crate::shared::cli::GlobalCliArgs as clap::Args>::augment_args(
            clap::Command::new("cuteafd"),
        )
        .subcommand_required(true)
        .subcommand(sub_def.clone());
        let mut argv = vec![
            "cuteafd",
            command,
            "--snapshot",
            "/fixture",
            "--native-lib",
            "/native",
        ];
        if family == "step5" {
            argv.extend(["--peers", "127.0.0.1:19000"]);
        }
        if family == "deepseek_v41" {
            argv.extend(["--peers", "127.0.0.1:19000"]);
        }
        let matches = root_def.try_get_matches_from(argv)?;
        let (_, sub) = matches.subcommand().context("public serve subcommand")?;
        serve_context_for_definition(command, &sub_def, sub, None)?
            .context("public serve context missing")?
    };
    reply_settings(&mut context, Default::default());
    let (result, facts) = cuteafd_bench::context::capture_resolved(seam);
    let result = result?;
    facts.apply(&mut context);
    let missing = context
        .validate_resolved()
        .err()
        .unwrap_or_default()
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    let later = later
        .iter()
        .map(|name| name.to_string())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        missing, later,
        "{family}: update CPU coverage or later-stage inventory; facts={facts:?}"
    );
    context.derived.retain(|name| !later.contains(name));
    assert_eq!(
        context.validate_resolved(),
        Ok(()),
        "{family}: missing CPU runtime facts"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_glimmer_registers_serve_and_golden_subcommands() {
        assert!(FAMILIES.iter().any(|&(id, serve, golden)| {
            id == "muse_glimmer"
                && serve == "serve-muse-glimmer"
                && golden == Some("muse-glimmer-golden")
        }));
        assert_eq!(family_of("serve-muse-glimmer"), Some("muse_glimmer"));
    }
}
