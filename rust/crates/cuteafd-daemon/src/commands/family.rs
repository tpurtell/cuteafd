//! One `serve` and one `golden` for every family. The family comes from the
//! checkpoint (`cuteafd_loader::plan::family_registry::detect` on `--snapshot`) or from
//! `--family`; the remaining arguments go to that family's command, which keeps
//! its own options (`cuteafd serve --family glm5 --help`). The per-family
//! commands (`serve-glm`, `glm-golden`, ...) stay as hidden aliases.
use anyhow::{bail, ensure, Context, Result};
use clap::{CommandFactory, FromArgMatches, Parser};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Family id, its serve command and its golden comparison (if any).
pub(crate) use crate::shared::bench_seam::FAMILIES;
use crate::cli::Commands;

#[derive(Debug, clap::Args)]
#[command(disable_help_flag = true)]
pub(crate) struct FamilyArgs {
    /// Family id: deepseek_v41, deepseek_v4, glm5, glm5_flash, glm54, mimo_v2, qwen4, qwen4_moe, qwen3_5, kimi_k3, step5, muse_glimmer, muse_spark, minimax_m3, inkling2, ernie55_flash, ergo, ling3, ling33 or lfm3.
    /// Detected from --snapshot's config.json when omitted.
    #[arg(long)]
    pub(crate) family: Option<String>,
    /// The family command's options; `--family ID --help` lists them.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub(crate) args: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Serve,
    Golden,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Serve => "serve",
            Kind::Golden => "golden",
        }
    }
}

/// Clap schema for the checkpoint view & manifest options inspected before
/// dispatching generic `serve`/`golden` to a family command. Reuses the exact
/// `CoreViewArgs` and `EXLR8_MANIFEST` env contract of the family commands and
/// `plan` so auto-detection and command re-parsing cannot disagree.
#[derive(Debug, Parser)]
#[command(no_binary_name = true, disable_help_flag = true, disable_version_flag = true)]
struct DetectionCli {
    #[arg(long)]
    snapshot: Option<PathBuf>,
    #[command(flatten)]
    attention: crate::cli::CoreViewArgs,
    #[arg(long, env = "EXLR8_MANIFEST")]
    exlr8_manifest: Option<String>,
}

/// Clap value-consumption profile for an option derived directly from `clap::Arg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OptionValueSpec {
    /// Minimum separate following tokens consumed when passed without an attached value (`=` or short tail).
    min_separate_values: usize,
    /// Maximum separate following tokens consumed when passed without an attached value.
    max_separate_values: usize,
    /// Whether optional values beyond `min_separate_values` may start with `-`.
    allow_hyphen_values: bool,
}

impl OptionValueSpec {
    fn from_arg(arg: &clap::Arg) -> Self {
        if !arg.get_action().takes_values() || arg.is_require_equals_set() {
            return Self {
                min_separate_values: 0,
                max_separate_values: 0,
                allow_hyphen_values: false,
            };
        }
        let range = arg
            .get_num_args()
            .unwrap_or(clap::builder::ValueRange::SINGLE);
        Self {
            min_separate_values: range.min_values(),
            max_separate_values: range.max_values(),
            allow_hyphen_values: arg.is_allow_hyphen_values_set(),
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            min_separate_values: self.min_separate_values.min(other.min_separate_values),
            max_separate_values: self.max_separate_values.max(other.max_separate_values),
            allow_hyphen_values: self.allow_hyphen_values || other.allow_hyphen_values,
        }
    }
}

/// Clap-derived option table for global `Cli` options plus every family subcommand
/// of a given [`Kind`], so detection token scanning knows which tokens are values
/// of unrelated options instead of mistaking them for `--`, `-h`/`--help`, or
/// detection flags.
#[derive(Debug, Default)]
struct OptionSchema {
    long: BTreeMap<String, OptionValueSpec>,
    short: BTreeMap<char, OptionValueSpec>,
}

impl OptionSchema {
    fn add_command(&mut self, cmd: &clap::Command, globals_only: bool) {
        for arg in cmd.get_arguments() {
            if globals_only && !arg.is_global_set() {
                continue;
            }
            let spec = OptionValueSpec::from_arg(arg);
            for name in arg
                .get_long()
                .into_iter()
                .chain(arg.get_all_aliases().into_iter().flatten())
            {
                self.long
                    .entry(name.to_owned())
                    .and_modify(|existing| *existing = existing.merge(spec))
                    .or_insert(spec);
            }
            for ch in arg
                .get_short()
                .into_iter()
                .chain(arg.get_all_short_aliases().into_iter().flatten())
            {
                self.short
                    .entry(ch)
                    .and_modify(|existing| *existing = existing.merge(spec))
                    .or_insert(spec);
            }
        }
    }

    fn for_kind(kind: Kind) -> &'static Self {
        static SERVE: OnceLock<OptionSchema> = OnceLock::new();
        static GOLDEN: OnceLock<OptionSchema> = OnceLock::new();
        let cell = match kind {
            Kind::Serve => &SERVE,
            Kind::Golden => &GOLDEN,
        };
        cell.get_or_init(|| {
            let cli = crate::cli::Cli::command();
            let mut schema = Self::default();
            schema.add_command(&cli, true);
            for &(_, serve, golden) in FAMILIES {
                let sub_name = match kind {
                    Kind::Serve => Some(serve),
                    Kind::Golden => golden,
                };
                if let Some(sub_name) = sub_name {
                    let sub = cli
                        .find_subcommand(sub_name)
                        .unwrap_or_else(|| panic!("missing family subcommand {sub_name}"));
                    schema.add_command(sub, false);
                }
            }
            schema
        })
    }
}

fn is_detection_long(name: &str) -> bool {
    matches!(name, "snapshot" | "core-view" | "exlr8-manifest")
}

/// Clap treats bare `"-"` as a value, whereas tokens starting with `'-'` of
/// length >= 2 (`"--"`, `"-h"`, `"--snapshot"`, ...) are option-like unless
/// consumed as a value of a value-taking option.
fn is_option_like(token: &str) -> bool {
    token.starts_with('-') && token.len() > 1
}

fn consume_option_values(args: &[String], mut i: usize, spec: OptionValueSpec) -> usize {
    let mut consumed = 0usize;
    while consumed < spec.min_separate_values && i < args.len() {
        i += 1;
        consumed += 1;
    }
    while consumed < spec.max_separate_values && i < args.len() {
        let next = args[i].as_str();
        if next == "--" || (!spec.allow_hyphen_values && is_option_like(next)) {
            break;
        }
        i += 1;
        consumed += 1;
    }
    i
}

/// Extract `--snapshot`, `--core-view`, and `--exlr8-manifest` tokens (plus
/// top-level `-h`/`--help`) appearing before `--` (end-of-options), skipping
/// value tokens belonging to other clap-registered options in `schema` so
/// values equal to `--`, `-h`/`--help`, or detection flags are never misread.
fn extract_detection_argv_with_schema<'a>(
    schema: &OptionSchema,
    args: &'a [String],
) -> (Vec<&'a str>, bool) {
    let mut out = Vec::new();
    let mut wants_help = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" {
            break;
        }
        if arg == "-h" || arg == "--help" {
            wants_help = true;
            i += 1;
            continue;
        }
        if let Some(rest) = arg.strip_prefix("--") {
            if let Some((name, _value)) = rest.split_once('=') {
                // Attached `=` values always finish the option in clap (`ParseResult::ValuesDone`).
                if is_detection_long(name) {
                    out.push(arg);
                }
                i += 1;
                continue;
            }
            if is_detection_long(rest) {
                out.push(arg);
                if let Some(next) = args.get(i + 1).map(String::as_str) {
                    if !is_option_like(next) {
                        out.push(next);
                        i += 2;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            if let Some(&spec) = schema.long.get(rest) {
                i = consume_option_values(args, i + 1, spec);
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(cluster) = arg.strip_prefix('-') {
            if !cluster.is_empty() {
                let mut chars = cluster.chars();
                let mut advanced = false;
                while let Some(ch) = chars.next() {
                    if ch == '=' {
                        // Attached `=` value begins here; stop scanning short flags in this token.
                        break;
                    }
                    if ch == 'h' {
                        wants_help = true;
                        continue;
                    }
                    if let Some(&spec) = schema.short.get(&ch) {
                        if spec.max_separate_values > 0 {
                            if !chars.as_str().is_empty() {
                                // Remaining chars in the token are an attached value (e.g. `-lh` or `-l=val`).
                                i += 1;
                            } else {
                                i = consume_option_values(args, i + 1, spec);
                            }
                            advanced = true;
                            break;
                        }
                    }
                }
                if !advanced {
                    i += 1;
                }
                continue;
            }
        }
        i += 1;
    }
    (out, wants_help)
}

fn extract_detection_argv(kind: Kind, args: &[String]) -> (Vec<&str>, bool) {
    extract_detection_argv_with_schema(OptionSchema::for_kind(kind), args)
}

fn read_env_var(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => bail!("{name} is not valid UTF-8"),
    }
}

/// Parse detection options with explicit injectable env values for `EXLR8_MANIFEST`
/// and `CUTEAFD_CORE_VIEW` (bypassing ambient process env lookup while reusing
/// [`DetectionCli`]'s exact clap validation and repeated-flag rules).
fn parse_detection_with_env(
    kind: Kind,
    args: &[String],
    exlr8_manifest_env: Option<&str>,
    core_view_env: Option<&str>,
) -> Result<(DetectionCli, bool)> {
    let (filtered, wants_help) = extract_detection_argv(kind, args);
    let mut cmd = DetectionCli::command()
        .mut_arg("exlr8_manifest", |arg| arg.env(None::<&str>))
        .mut_arg("core_view", |arg| arg.env(None::<&str>));
    let matches = cmd
        .try_get_matches_from_mut(filtered)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    let mut parsed = DetectionCli::from_arg_matches(&matches)
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    if matches.value_source("exlr8_manifest") != Some(clap::parser::ValueSource::CommandLine) {
        if let Some(val) = exlr8_manifest_env {
            parsed.exlr8_manifest = Some(val.to_owned());
        }
    }
    if matches.value_source("core_view") != Some(clap::parser::ValueSource::CommandLine) {
        if let Some(val) = core_view_env {
            let env_matches = cmd
                .try_get_matches_from_mut([format!("--core-view={val}")])
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            parsed.attention.core_view = DetectionCli::from_arg_matches(&env_matches)
                .map_err(|err| anyhow::anyhow!("{err}"))?
                .attention
                .core_view;
        }
    }
    Ok((parsed, wants_help))
}

/// The family id of the checkpoint at `snapshot`.
pub(crate) fn detect(snapshot: &Path, exlr8_manifest: Option<&str>) -> Result<&'static str> {
    detect_view(&cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_with_manifest(
        snapshot,
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
        exlr8_manifest,
    )?)
}

fn detect_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<&'static str> {
    let snapshot = view.snapshot();
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::inventory_view(view)
        .with_context(|| format!("reading {}", snapshot.display()))?;
    let family = cuteafd_loader::plan::family_registry::detect(&checkpoint)
        .with_context(|| format!("{}: no supported family (run `cuteafd plan` on it)", snapshot.display()))?;
    Ok(family.id())
}

/// The argv of the family command this `serve`/`golden` invocation stands for,
/// or None after printing help.
pub(crate) struct ResolvedFamily {
    pub argv: Vec<String>,
    pub view: Option<cuteafd_loader_placement::plan::checkpoint::CheckpointView>,
}

pub(crate) fn resolve(kind: Kind, args: FamilyArgs) -> Result<Option<ResolvedFamily>> {
    if args.family.is_some() {
        return resolve_with_env(kind, args, None, None);
    }
    let exlr8_manifest_env = read_env_var("EXLR8_MANIFEST")?;
    let core_view_env = read_env_var("CUTEAFD_CORE_VIEW")?;
    resolve_with_env(kind, args, exlr8_manifest_env.as_deref(), core_view_env.as_deref())
}

fn resolve_with_env(
    kind: Kind,
    args: FamilyArgs,
    exlr8_manifest_env: Option<&str>,
    core_view_env: Option<&str>,
) -> Result<Option<ResolvedFamily>> {
    let (family, view) = if let Some(family) = args.family {
        (family, None)
    } else {
        let (detection, wants_help) =
            parse_detection_with_env(kind, &args.args, exlr8_manifest_env, core_view_env)?;
        match detection.snapshot.as_deref() {
            Some(snapshot) => {
                // Detection and the eventual family command consume this same immutable bundle.
                let view = detection
                    .attention
                    .select_with_manifest(snapshot, detection.exlr8_manifest.as_deref())?;
                detection.attention.validate_view(&view)?;
                let family = detect_view(&view)?.to_string();
                (family, Some(view))
            }
            None if wants_help || args.args.is_empty() => {
                let mut cli = crate::cli::Cli::command();
                cli.find_subcommand_mut(kind.name()).expect("subcommand").print_long_help()?;
                println!("\nFamilies:");
                for (id, serve, golden) in FAMILIES {
                    let command = match kind {
                        Kind::Serve => Some(*serve),
                        Kind::Golden => *golden,
                    };
                    if let Some(command) = command {
                        println!("  {id:<14} {command}");
                    }
                }
                return Ok(None);
            }
            None => bail!("cuteafd {}: pass --snapshot DIR (the family is read from it) or --family ID", kind.name()),
        }
    };
    let Some(&(_, serve, golden)) = FAMILIES.iter().find(|(id, _, _)| *id == family) else {
        bail!("unknown family {family}; known: {}",
            FAMILIES.iter().map(|(id, ..)| *id).collect::<Vec<_>>().join(", "));
    };
    let command = match kind {
        Kind::Serve => serve,
        Kind::Golden => golden.with_context(|| format!("family {family} has no golden comparison"))?,
    };
    tracing::info!(family, command, "cuteafd {}", kind.name());
    Ok(Some(ResolvedFamily { argv: ["cuteafd", command].into_iter().map(String::from).chain(args.args).collect(), view }))
}

/// `--decode-graph-buckets` (`DECODE_GRAPH_BUCKETS`, #300) on every family serve command.
/// A serve command that declares it resolves it itself: the qualified families and the
/// wired ones under qualification. Every other family still accepts it through
/// [`command`], where `auto` and `off` keep its exact-row decode graphs and
/// [`refuse_unresolved_decode_graph_buckets`] refuses `on`. The families of [`records_bucket_graphs`] record their
/// graphs per row bucket and have nothing to choose: there `auto` and `on` say what they do and `off` is refused.
const DECODE_GRAPH_BUCKETS: &str = "decode_graph_buckets";

/// For the serve commands whose decode graphs are only ever per row bucket (`DECODE_GRAPH_BUCKET_ONLY_FAMILIES` of the
/// launcher): whether this launch records graphs, as the family's own options settle it. None for every other command.
fn records_bucket_graphs(command: &Commands) -> Option<bool> {
    match command {
        Commands::ServeGlm54(args) => Some(args.engine.decode_graphs),
        Commands::ServeLing33(args) => Some(args.engine.records_graphs()),
        _ => None,
    }
}

fn resolves_decode_graph_buckets(serve: &clap::Command) -> bool {
    serve.get_arguments().any(|arg| arg.get_id() == DECODE_GRAPH_BUCKETS)
}

/// The families whose serve command resolves `--decode-graph-buckets`, in [`FAMILIES`] order.
pub(crate) fn decode_graph_bucket_families() -> &'static [&'static str] {
    static RESOLVED: OnceLock<Vec<&'static str>> = OnceLock::new();
    RESOLVED.get_or_init(|| {
        let cli = crate::cli::Cli::command();
        FAMILIES.iter()
            .filter(|(_, serve, _)| cli.find_subcommand(serve).is_some_and(resolves_decode_graph_buckets))
            .map(|(id, ..)| *id)
            .collect()
    })
}

/// The command-line definition `cuteafd` parses: [`crate::cli::Cli`] with the shared
/// `--decode-graph-buckets` added to each family serve command that does not resolve it.
pub(crate) fn command() -> clap::Command {
    use crate::shared::decode_graph::DecodeGraphBuckets;
    FAMILIES.iter().fold(crate::cli::Cli::command(), |cli, &(_, serve, _)| cli.mut_subcommand(serve, |sub| {
        if resolves_decode_graph_buckets(&sub) {
            return sub;
        }
        sub.arg(clap::Arg::new(DECODE_GRAPH_BUCKETS)
            .long("decode-graph-buckets")
            .value_parser(clap::builder::EnumValueParser::<DecodeGraphBuckets>::new())
            .default_value("auto")
            .help("Zero-waste decode-graph buckets, which this family does not choose: on is refused where it keeps \
                exact-row graphs, and off where it records its graphs per row bucket (glm54, ling33)"))
    }))
}

/// Refuses `--decode-graph-buckets on` on a family serve command that does not resolve it,
/// whether reached directly or through `cuteafd serve`. `command` is what `matches` parsed to.
pub(crate) fn refuse_unresolved_decode_graph_buckets(matches: &clap::ArgMatches, command: &Commands) -> Result<()> {
    use crate::shared::decode_graph::DecodeGraphBuckets;
    let Some((name, sub)) = matches.subcommand() else { return Ok(()) };
    let Some(&(family, ..)) = FAMILIES.iter().find(|(_, serve, _)| *serve == name) else { return Ok(()) };
    let resolved = decode_graph_bucket_families();
    let asked = sub.try_get_one::<DecodeGraphBuckets>(DECODE_GRAPH_BUCKETS).ok().flatten();
    if let Some(graphs) = records_bucket_graphs(command) {
        // As `release_check_decode_graph_buckets` of the launcher: both say something only of graphs that are recorded.
        ensure!(graphs || asked != Some(&DecodeGraphBuckets::On), "--decode-graph-buckets on requires --decode-graphs true");
        ensure!(!graphs || asked != Some(&DecodeGraphBuckets::Off), "--decode-graph-buckets off: {family} records its decode graphs per row \
            bucket and has no exact-row graphs; use auto or on, or --decode-graphs false");
        return Ok(());
    }
    if resolved.contains(&family) || asked != Some(&DecodeGraphBuckets::On) {
        return Ok(());
    }
    bail!("--decode-graph-buckets on is not yet qualified for {family}: its serve keeps exact-row decode graphs \
        (families that resolve it: {}); use auto or off", resolved.join(", "))
}

#[cfg(test)]
fn argv(kind: Kind, args: FamilyArgs) -> Result<Option<Vec<String>>> {
    resolve_with_env(kind, args, None, None).map(|result| result.map(|resolved| resolved.argv))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(family: Option<&str>, rest: &[&str]) -> FamilyArgs {
        FamilyArgs { family: family.map(String::from), args: rest.iter().map(|s| s.to_string()).collect() }
    }

    #[test]
    fn minimax_public_dispatch_preserves_family_arguments() {
        let golden = argv(Kind::Golden, args(Some("minimax_m3"), &["--nll"])).unwrap().unwrap();
        assert_eq!(golden, ["cuteafd", "minimax-golden", "--nll"]);
        let serve = argv(Kind::Serve, args(Some("minimax_m3"), &["--device", "1"])).unwrap().unwrap();
        assert_eq!(serve, ["cuteafd", "serve-minimax", "--device", "1"]);
    }

    #[test]
    fn inkling_public_dispatch_preserves_family_arguments() {
        assert_eq!(argv(Kind::Golden, args(Some("inkling2"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "inkling2-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("inkling2"), &["--device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-inkling2", "--device", "1"]);
        assert_eq!(argv(Kind::Golden, args(Some("inkling2_mini"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "inkling2-mini-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("inkling2_mini"), &["--device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-inkling2-mini", "--device", "1"]);
    }

    #[test]
    fn ling33_public_dispatch_preserves_family_arguments() {
        assert_eq!(argv(Kind::Golden, args(Some("ling33"), &["--report", "/r"])).unwrap().unwrap(),
            ["cuteafd", "ling33-golden", "--report", "/r"]);
        assert_eq!(argv(Kind::Serve, args(Some("ling33"), &["--decode-graphs", "auto"])).unwrap().unwrap(),
            ["cuteafd", "serve-ling33", "--decode-graphs", "auto"]);
    }

    #[test]
    fn hy4_public_dispatch_preserves_family_arguments() {
        assert_eq!(argv(Kind::Golden, args(Some("hy4_flash"), &["--nll"])).unwrap().unwrap(),
            ["cuteafd", "hy4f-golden", "--nll"]);
        assert_eq!(argv(Kind::Serve, args(Some("hy4_flash"), &["--device", "0", "--split-device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-hy4f", "--device", "0", "--split-device", "1"]);
    }

    #[test]
    fn lfm3_public_dispatch_preserves_family_arguments() {
        assert_eq!(
            argv(Kind::Golden, args(Some("lfm3"), &["--window", "a00"])).unwrap().unwrap(),
            ["cuteafd", "lfm3-golden", "--window", "a00"]
        );
        assert_eq!(
            argv(Kind::Serve, args(Some("lfm3"), &["--device", "0", "--split-device", "1"])).unwrap().unwrap(),
            ["cuteafd", "serve-lfm3", "--device", "0", "--split-device", "1"]
        );
    }

    #[test]
    fn muse_glimmer_public_dispatch_preserves_family_arguments() {
        assert_eq!(
            argv(
                Kind::Golden,
                args(Some("muse_glimmer"), &["--check-headers", "--batch-widths", "17,64"]),
            )
            .unwrap()
            .unwrap(),
            ["cuteafd", "muse-glimmer-golden", "--check-headers", "--batch-widths", "17,64"]
        );
        assert_eq!(
            argv(Kind::Serve, args(Some("muse_glimmer"), &["--device", "0", "--split-device", "1"]))
                .unwrap()
                .unwrap(),
            ["cuteafd", "serve-muse-glimmer", "--device", "0", "--split-device", "1"]
        );
    }

    #[test]
    fn family_flag_selects_the_command_and_forwards_everything_else() {
        let argv = argv(Kind::Serve, args(Some("glm5_flash"), &["--port", "9"])).unwrap().unwrap();
        assert_eq!(argv, ["cuteafd", "serve-glmf", "--port", "9"]);
        let argv = argv_golden("qwen4");
        assert_eq!(argv[1], "qwen4-golden");
        assert_eq!(argv_golden("deepseek_v41")[1], "v41-golden");
        assert_eq!(argv_golden("step5")[1], "step5-golden");
        assert_eq!(argv_golden("qwen3_5")[1], "qwen35-golden");
        assert_eq!(argv_golden("hy4")[1], "hy4-golden");
        assert_eq!(super::argv(Kind::Serve, args(Some("qwen3_5"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-qwen35", "--snapshot", "/m"]);
        assert_eq!(super::argv(Kind::Serve, args(Some("step5"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-step5", "--snapshot", "/m"]);
        assert_eq!(super::argv(Kind::Serve, args(Some("hy4"), &["--snapshot", "/m"]))
            .unwrap().unwrap(), ["cuteafd", "serve-hy4", "--snapshot", "/m"]);
        assert!(super::argv(Kind::Serve, args(Some("nope"), &[])).is_err());
    }

    fn argv_golden(family: &str) -> Vec<String> {
        super::argv(Kind::Golden, args(Some(family), &["--golden", "/g"])).unwrap().unwrap()
    }

    #[test]
    fn memory_policy_is_global_and_survives_family_forwarding() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "--gpu-memory-cap", "32GiB", "--family-reserve", "1GiB",
            "serve", "--family", "qwen4", "--snapshot", "/m"]).unwrap();
        assert_eq!((cli.memory.gpu_memory_cap, cli.memory.family_reserve), (Some(32 << 30), Some(1 << 30)));
        let crate::cli::Commands::Serve(args) = cli.command else { panic!("serve") };
        let argv = argv(Kind::Serve, args).unwrap().unwrap();
        let mut argv = argv;
        argv.extend(["--native-lib".into(), "/lib.so".into(), "--gpu-memory-cap".into(), "32GiB".into()]);
        let forwarded = crate::cli::Cli::try_parse_from(argv).unwrap();
        assert_eq!(forwarded.memory.gpu_memory_cap, Some(32 << 30));
        for (_, serve, _) in FAMILIES {
            let mut argv = serve_argv(serve);
            argv.extend(["--gpu-memory-cap", "32GiB"]);
            let cli = crate::cli::Cli::try_parse_from(argv).unwrap();
            assert_eq!(cli.memory.gpu_memory_cap, Some(32 << 30), "{serve}");
        }
    }

    /// An argv every family serve command parses: snapshot, library and the peers it requires.
    fn serve_argv(serve: &'static str) -> Vec<&'static str> {
        let mut argv = vec!["cuteafd", serve, "--snapshot", "/m", "--native-lib", "/lib.so"];
        if matches!(serve, "serve-native" | "serve-mimo" | "serve-glm" | "serve-dsv4") {
            argv.extend(["--peers", "127.0.0.1:9,127.0.0.1:10"]);
        }
        if matches!(serve, "serve-step5" | "serve-muse") {
            argv.extend(["--peers", "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4"]);
        }
        argv
    }

    #[test]
    fn serve_refuses_decode_graph_buckets_on_where_the_family_does_not_resolve_it() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        let (resolved, buckets_only) = (decode_graph_bucket_families(), buckets_only());
        let unresolved: Vec<_> = FAMILIES.iter().map(|(id, ..)| *id).filter(|id| !resolved.contains(id) && !buckets_only.contains(id)).collect();
        assert!(!unresolved.is_empty() && unresolved.len() < FAMILIES.len(), "{unresolved:?}");
        for &(family, serve, _) in FAMILIES {
            let unset = command().try_get_matches_from(serve_argv(serve)).unwrap();
            assert_eq!(unset.subcommand().unwrap().1.get_one::<DecodeGraphBuckets>(DECODE_GRAPH_BUCKETS),
                Some(&DecodeGraphBuckets::Auto), "{serve}");
            for value in ["auto", "off", "on"] {
                let mut argv = serve_argv(serve);
                argv.extend(["--decode-graph-buckets", value]);
                let matches = command().try_get_matches_from(&argv)
                    .unwrap_or_else(|error| panic!("{serve} {value}: {error}"));
                // The family's own arguments still parse beside the shared option.
                let refused = refusal(&matches);
                if buckets_only.contains(&family) {
                    // Without graphs, their default, only `on` is refused; with them only `off`.
                    assert_eq!(refused.is_err(), value == "on", "{serve} {value}: {refused:?}");
                } else if value == "on" && unresolved.contains(&family) {
                    let error = refused.unwrap_err().to_string();
                    assert!(error.contains(&format!("--decode-graph-buckets on is not yet qualified for {family}")), "{error}");
                    assert!(error.contains(&resolved.join(", ")), "{error}");
                } else {
                    refused.unwrap_or_else(|error| panic!("{serve} {value}: {error}"));
                }
            }
        }
        // `cuteafd serve` dispatches to the same refusal.
        for &(family, serve, _) in FAMILIES.iter().filter(|(id, ..)| unresolved.contains(id)) {
            let mut rest = serve_argv(serve).split_off(2);
            rest.extend(["--decode-graph-buckets", "on"]);
            let matches = command().try_get_matches_from(argv(Kind::Serve, args(Some(family), &rest)).unwrap().unwrap())
                .unwrap();
            assert!(refusal(&matches).is_err(), "{family}");
        }
    }

    /// As at the start: what the parsed command line comes to.
    fn refusal(matches: &clap::ArgMatches) -> Result<()> {
        refuse_unresolved_decode_graph_buckets(matches, &crate::cli::Cli::from_arg_matches(matches)?.command)
    }

    /// The families of [`records_bucket_graphs`], in [`FAMILIES`] order.
    fn buckets_only() -> Vec<&'static str> {
        FAMILIES.iter().filter(|(_, serve, _)| {
            let matches = command().try_get_matches_from(serve_argv(serve)).unwrap();
            records_bucket_graphs(&crate::cli::Cli::from_arg_matches(&matches).unwrap().command).is_some()
        }).map(|(id, ..)| *id).collect()
    }

    /// Each spelling of `--decode-graphs` of the two families, against each of `--decode-graph-buckets`: `on` needs graphs that
    /// are recorded, `off` none, whichever option says so and however the command is reached.
    #[test]
    fn bucket_only_families_judge_the_buckets_by_the_graphs_that_the_launch_records() {
        let glm54: &[(&[&str], bool)] = &[(&[], false), (&["--decode-graphs", "false"], false), (&["--decode-graphs", "true"], true)];
        let ling33: &[(&[&str], bool)] = &[(&[], false), (&["--decode-graphs", "false"], false), (&["--decode-graphs", "true"], true),
            (&["--decode-graphs", "auto"], true)];
        for (family, serve, cases) in [("glm54", "serve-glm54", glm54), ("ling33", "serve-ling33", ling33)] {
            for &(graphs, recorded) in cases {
                for (buckets, message) in [(None, None), (Some("auto"), None),
                    (Some("on"), (!recorded).then(|| "on requires --decode-graphs true".to_owned())),
                    (Some("off"), recorded.then(|| format!("{family} records its decode graphs per row bucket")))] {
                    let mut line = serve_argv(serve);
                    line.extend(graphs);
                    if let Some(value) = buckets { line.extend(["--decode-graph-buckets", value]); }
                    let generic = argv(Kind::Serve, args(Some(family), &line[2..])).unwrap().unwrap();
                    for line in [line.into_iter().map(String::from).collect(), generic] {
                        let refused = refusal(&command().try_get_matches_from(&line).unwrap()).map_err(|error| error.to_string());
                        match &message {
                            None => assert_eq!(refused, Ok(()), "{line:?}"),
                            Some(message) => assert!(refused.as_ref().is_err_and(|error| error.contains(message.as_str())), "{line:?}: {refused:?}"),
                        }
                    }
                }
            }
        }
        // GLM-5.4 has no `auto`.
        let line = [&serve_argv("serve-glm54")[..], &["--decode-graphs", "auto"]].concat();
        assert!(command().try_get_matches_from(line).is_err());
    }

    #[test]
    fn decode_graph_bucket_families_match_the_launcher() {
        // run-family.sh forwards the option to exactly these families' serve commands.
        let launcher = include_str!("../../../../../scripts/lib/family-keys.sh");
        let list = |name: &str| -> Vec<&str> {
            let line = launcher.lines().find_map(|line| line.strip_prefix(&format!("{name}=(")))
                .unwrap_or_else(|| panic!("family-keys.sh has no {name}"));
            line.strip_suffix(')').unwrap().split_whitespace().collect()
        };
        let launcher: std::collections::BTreeSet<_> = list("DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES").into_iter()
            .chain(list("DECODE_GRAPH_BUCKET_WIRED_FAMILIES")).collect();
        let resolved: std::collections::BTreeSet<_> = decode_graph_bucket_families().iter().copied().collect();
        assert_eq!(resolved, launcher);
        let buckets_only = buckets_only();
        assert_eq!(list("DECODE_GRAPH_BUCKET_ONLY_FAMILIES"), buckets_only);
        assert!(buckets_only.iter().all(|family| !resolved.contains(family)));
    }

    #[test]
    fn resident_weight_budget_survives_generic_family_forwarding() {
        use clap::Parser;
        for (command, kind) in [("serve", Kind::Serve), ("golden", Kind::Golden)] {
            let cli = crate::cli::Cli::try_parse_from(["cuteafd", "--coordinator-weight-budget-gib", "73",
                command, "--family", "kimi_k3", "--snapshot", "/m"]).unwrap();
            let initial = cli.coordinator_weight_budget_gib;
            let args = match cli.command {
                crate::cli::Commands::Serve(args) | crate::cli::Commands::Golden(args) => args,
                _ => panic!("generic family command"),
            };
            let mut forwarded = argv(kind, args).unwrap().unwrap();
            forwarded.extend(["--native-lib".into(), "/lib.so".into()]);
            if command == "golden" {
                forwarded.extend(["--nll".into(), "--golden".into(), "/g".into(),
                    "--save-logits".into(), "/logits".into()]);
            }
            let family = crate::cli::Cli::try_parse_from(forwarded.clone()).unwrap();
            assert_eq!(family.coordinator_weight_budget_gib.or(initial), Some(73.0));
            forwarded.extend(["--coordinator-weight-budget-gib".into(), "71".into()]);
            let family = crate::cli::Cli::try_parse_from(forwarded).unwrap();
            assert_eq!(family.coordinator_weight_budget_gib.or(initial), Some(71.0));
        }
    }

    #[test]
    fn snapshot_is_found_in_either_spelling() -> Result<()> {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_detection_with_env(Kind::Serve, &a(&["--port", "1", "--snapshot", "/x"]), None, None)?
                .0
                .snapshot
                .as_deref(),
            Some(Path::new("/x"))
        );
        assert_eq!(
            parse_detection_with_env(Kind::Serve, &a(&["--snapshot=/y"]), None, None)?
                .0
                .snapshot
                .as_deref(),
            Some(Path::new("/y"))
        );
        assert_eq!(
            parse_detection_with_env(Kind::Serve, &a(&["--snapshots", "/z"]), None, None)?
                .0
                .snapshot,
            None
        );
        assert_eq!(
            parse_detection_with_env(Kind::Serve, &a(&["--", "--snapshot", "/ignored"]), None, None)?
                .0
                .snapshot,
            None
        );
        assert!(!parse_detection_with_env(Kind::Serve, &a(&["--", "--help"]), None, None)?.1);
        Ok(())
    }

    #[test]
    fn every_family_command_parses() {
        let cli = crate::cli::Cli::command();
        for (_, serve, golden) in FAMILIES {
            assert!(cli.find_subcommand(serve).is_some(), "{serve}");
            if let Some(golden) = golden {
                assert!(cli.find_subcommand(golden).is_some(), "{golden}");
            }
        }
    }

    #[test]
    fn detection_options_match_family_subcommand_clap_metadata() {
        let cli = crate::cli::Cli::command();
        for &(_, serve, golden) in FAMILIES {
            for sub_name in std::iter::once(serve).chain(golden) {
                let sub = cli
                    .find_subcommand(sub_name)
                    .unwrap_or_else(|| panic!("missing {sub_name}"));
                for opt in ["snapshot", "core-view", "exlr8-manifest"] {
                    let Some(arg) = sub.get_arguments().find(|a| a.get_long() == Some(opt)) else {
                        continue;
                    };
                    let spec = OptionValueSpec::from_arg(arg);
                    assert_eq!(
                        spec,
                        OptionValueSpec {
                            min_separate_values: 1,
                            max_separate_values: 1,
                            allow_hyphen_values: false,
                        },
                        "{sub_name} --{opt} must keep single-value detection contract"
                    );
                    assert!(arg.get_short().is_none(), "{sub_name} --{opt} must not add a short flag without updating detection");
                    assert!(
                        arg.get_all_aliases().is_none_or(|aliases| aliases.is_empty()),
                        "{sub_name} --{opt} must not add an alias without updating detection"
                    );
                }
            }
        }
    }

    #[test]
    fn value_taking_options_skip_sentinel_and_detection_tokens() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;
        let snap = dir.path().to_str().unwrap();
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        // Real serve value-taking options (subcommand + global) whose values are literally
        // `--`, `--snapshot`, `--exlr8-manifest`, `--core-view`, `--help`, or `-h` must be
        // skipped cleanly without terminating scanning or confusing real detection flags.
        for case in [
            vec!["--listen", "--", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id", "--snapshot", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id", "--exlr8-manifest", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id", "--core-view", "--snapshot", snap, "--exlr8-manifest", "k1p5", "--core-view", "original"],
            vec!["--model-id", "--help", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id", "-h", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--gpu-memory-cap", "--", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id=--", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id=--snapshot", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--model-id=--exlr8-manifest", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            // Optional-value `--dspark` (num_args = 0..=1) and boolean global flag `--graph-no-prewarm`
            // must NOT swallow a following `--snapshot`.
            vec!["--dspark", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--dspark", "false", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--graph-no-prewarm", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
        ] {
            let (detection, wants_help) =
                parse_detection_with_env(Kind::Serve, &a(&case), None, None)?;
            assert!(!wants_help, "value token must not trigger help: {case:?}");
            assert_eq!(detection.snapshot.as_deref(), Some(dir.path()), "{case:?}");
            assert_eq!(detection.exlr8_manifest.as_deref(), Some("k1p5"), "{case:?}");

            let resolved = resolve_with_env(Kind::Serve, args(None, &case), None, None)?
                .expect("resolved serve");
            assert_eq!(resolved.argv[1], "serve-kimi", "{case:?}");
            assert_eq!(
                resolved.view.as_ref().and_then(|v| v.exlr8_v4_manifest()).map(|m| m.name.as_str()),
                Some("k1p5"),
                "{case:?}"
            );
        }

        // Real golden value-taking options and boolean `--nll` flag behave identically.
        for case in [
            vec!["--golden", "--", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--window", "--snapshot", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
            vec!["--nll", "--snapshot", snap, "--exlr8-manifest", "k1p5"],
        ] {
            let resolved = resolve_with_env(Kind::Golden, args(None, &case), None, None)?
                .expect("resolved golden");
            assert_eq!(resolved.argv[1], "kimi-golden", "{case:?}");
            assert!(resolved.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));
        }

        // Unattached `--` after a boolean flag still acts as end-of-options.
        let (after_flag_sep, wants_help) = parse_detection_with_env(
            Kind::Serve,
            &a(&["--graph-no-prewarm", "--", "--snapshot", snap, "--help"]),
            None,
            None,
        )?;
        assert_eq!(after_flag_sep.snapshot, None);
        assert!(!wants_help);

        // End-to-end parity against clap's own parser on a command with `allow_hyphen_values`
        // and short options (`-l` / `--label`) taking literal `--`, `--snapshot`, `--exlr8-manifest`, and `-h`.
        let synthetic_cmd = clap::Command::new("synthetic")
            .no_binary_name(true)
            .arg(clap::Arg::new("label").short('l').long("label").allow_hyphen_values(true))
            .arg(clap::Arg::new("verbose").short('v').action(clap::ArgAction::SetTrue))
            .arg(clap::Arg::new("snapshot").long("snapshot"))
            .arg(clap::Arg::new("exlr8_manifest").long("exlr8-manifest"))
            .arg(clap::Arg::new("tail").num_args(0..));
        let mut synthetic_schema = OptionSchema::default();
        synthetic_schema.add_command(&synthetic_cmd, false);

        for case in [
            vec!["--label", "--", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["--label", "--snapshot", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["--label", "--exlr8-manifest", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["--label", "-h", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["-l", "--", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["-vl", "--snapshot", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["-lh", "--snapshot", "/s", "--exlr8-manifest", "k1p5"],
            vec!["--snapshot", "/s", "--", "--exlr8-manifest", "k1p5"],
        ] {
            let clap_matches = synthetic_cmd.clone().try_get_matches_from(&case)?;
            let expected_snap = clap_matches.get_one::<String>("snapshot").map(String::as_str);
            let expected_manifest = clap_matches.get_one::<String>("exlr8_manifest").map(String::as_str);
            let argv_vec = a(&case);
            let (filtered, wants_help) = extract_detection_argv_with_schema(&synthetic_schema, &argv_vec);
            assert!(!wants_help, "synthetic help mismatch on {case:?}");
            let mut det_cmd = DetectionCli::command()
                .mut_arg("exlr8_manifest", |arg| arg.env(None::<&str>))
                .mut_arg("core_view", |arg| arg.env(None::<&str>));
            let det_matches = det_cmd.try_get_matches_from_mut(filtered)?;
            let det = DetectionCli::from_arg_matches(&det_matches)?;
            assert_eq!(det.snapshot.as_deref().and_then(Path::to_str), expected_snap, "{case:?}");
            assert_eq!(det.exlr8_manifest.as_deref(), expected_manifest, "{case:?}");
        }
        Ok(())
    }

    #[test]
    fn native_exlr8_v4_family_autodetect_honors_manifest_and_refuses_omission() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;
        let snap = dir.path().to_str().unwrap();

        // All assertions pass `None, None` env so ambient EXLR8_MANIFEST/CUTEAFD_CORE_VIEW never interferes.
        // Both `--exlr8-manifest k1p5` and `--exlr8-manifest=k1p5` detect kimi_k3 without `--family`.
        let separate = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5"]),
            None,
            None,
        )?
        .expect("resolved serve");
        assert_eq!(separate.argv, ["cuteafd", "serve-kimi", "--snapshot", snap, "--exlr8-manifest", "k1p5"]);
        assert!(separate.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        let equals = resolve_with_env(
            Kind::Serve,
            args(None, &[&format!("--snapshot={snap}"), "--exlr8-manifest=k1p5"]),
            None,
            None,
        )?
        .expect("resolved serve with equals");
        assert_eq!(equals.argv, ["cuteafd", "serve-kimi", &format!("--snapshot={snap}"), "--exlr8-manifest=k1p5"]);
        assert!(equals.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        let golden = resolve_with_env(
            Kind::Golden,
            args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5"]),
            None,
            None,
        )?
        .expect("resolved golden");
        assert_eq!(golden.argv, ["cuteafd", "kimi-golden", "--snapshot", snap, "--exlr8-manifest", "k1p5"]);
        assert!(golden.view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        // Direct `detect` honors manifest and refuses omission.
        assert_eq!(detect(dir.path(), Some("k1p5"))?, "kimi_k3");
        let err = detect(dir.path(), None).unwrap_err();
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Omitting `--exlr8-manifest` still fails closed.
        let err = resolve_with_env(Kind::Serve, args(None, &["--snapshot", snap]), None, None)
            .err()
            .expect("missing manifest must fail");
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Missing value or flag-like value after `--exlr8-manifest` fails with clap's exact error.
        for bad in [
            vec!["--snapshot", snap, "--exlr8-manifest"],
            vec!["--snapshot", snap, "--exlr8-manifest", "--device", "0"],
        ] {
            let err = resolve_with_env(Kind::Serve, args(None, &bad), None, None)
                .err()
                .expect("missing value");
            assert!(err.to_string().contains("a value is required for '--exlr8-manifest"), "{err:#}");
        }

        // End-of-options `--` terminator stops flag scanning: `--exlr8-manifest` after `--` is NOT parsed.
        let err = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--", "--exlr8-manifest", "k1p5"]),
            None,
            None,
        )
        .err()
        .expect("post-terminator --exlr8-manifest must not be parsed as an option");
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");

        // Repeated `--exlr8-manifest` or `--core-view` fails identically to clap's family command parser.
        let err = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--exlr8-manifest", "k1p5", "--exlr8-manifest", "other"]),
            None,
            None,
        )
        .err()
        .expect("repeated --exlr8-manifest must fail");
        assert!(err.to_string().contains("cannot be used multiple times"), "{err:#}");
        let direct_err = crate::cli::Cli::try_parse_from([
            "cuteafd", "serve-kimi", "--snapshot", snap, "--native-lib", "/lib.so",
            "--exlr8-manifest", "k1p5", "--exlr8-manifest", "other",
        ])
        .unwrap_err();
        assert!(direct_err.to_string().contains("cannot be used multiple times"), "{direct_err}");

        let err = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--core-view", "original", "--core-view", "k8-compact"]),
            None,
            None,
        )
        .err()
        .expect("repeated --core-view must fail");
        assert!(err.to_string().contains("cannot be used multiple times"), "{err:#}");
        Ok(())
    }

    #[test]
    fn exlr8_manifest_env_parity_across_family_detection_serve_golden_and_plan() -> Result<()> {
        // 1. Metadata parity: DetectionCli and every EXLR8-capable subcommand bind EXLR8_MANIFEST.
        let detection_cmd = DetectionCli::command();
        assert_eq!(
            detection_cmd
                .get_arguments()
                .find(|a| a.get_id() == "exlr8_manifest")
                .and_then(|a| a.get_env())
                .and_then(|s| s.to_str()),
            Some("EXLR8_MANIFEST")
        );
        assert_eq!(
            detection_cmd
                .get_arguments()
                .find(|a| a.get_id() == "core_view")
                .and_then(|a| a.get_env())
                .and_then(|s| s.to_str()),
            Some("CUTEAFD_CORE_VIEW")
        );
        let cli_cmd = crate::cli::Cli::command();
        for sub in [
            "plan",
            "expertd",
            "expertd-native",
            "serve-kimi",
            "kimi-golden",
            "serve-glm",
            "glm-golden",
            "serve-glmf",
            "glmf-golden",
        ] {
            let cmd = cli_cmd.find_subcommand(sub).unwrap_or_else(|| panic!("missing {sub}"));
            assert_eq!(
                cmd.get_arguments()
                    .find(|a| a.get_id() == "exlr8_manifest")
                    .and_then(|a| a.get_env())
                    .and_then(|s| s.to_str()),
                Some("EXLR8_MANIFEST"),
                "{sub} must bind EXLR8_MANIFEST"
            );
        }

        // 2. Deterministic in-process runtime env parity (immune to ambient shell env and
        //    independent of any test runner CLI flags or test path strings).
        let dir = tempfile::tempdir()?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;
        let snap = dir.path().to_str().unwrap();

        // Injecting EXLR8_MANIFEST=k1p5 resolves both `serve` and `golden` without `--exlr8-manifest`.
        let resolved_serve = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap]),
            Some("k1p5"),
            None,
        )?
        .expect("resolved serve via EXLR8_MANIFEST env");
        assert_eq!(resolved_serve.argv, ["cuteafd", "serve-kimi", "--snapshot", snap]);
        assert_eq!(
            resolved_serve.view.as_ref().and_then(|v| v.exlr8_v4_manifest()).map(|m| m.name.as_str()),
            Some("k1p5")
        );

        let resolved_golden = resolve_with_env(
            Kind::Golden,
            args(None, &["--snapshot", snap]),
            Some("k1p5"),
            None,
        )?
        .expect("resolved golden via EXLR8_MANIFEST env");
        assert_eq!(resolved_golden.argv, ["cuteafd", "kimi-golden", "--snapshot", snap]);
        assert_eq!(
            resolved_golden.view.as_ref().and_then(|v| v.exlr8_v4_manifest()).map(|m| m.name.as_str()),
            Some("k1p5")
        );

        // Helper parsing a `Cli` subcommand with isolated/injected `EXLR8_MANIFEST` and cleared `CUTEAFD_CORE_VIEW`.
        let parse_cli_with_env = |sub: &str, argv: &[String], manifest_env: Option<&'static str>| -> Result<crate::cli::Cli> {
            let mut cmd = crate::cli::Cli::command().mut_subcommand(sub, |mut s| {
                s = s.mut_arg("exlr8_manifest", |arg| {
                    let arg = arg.env(None::<&str>);
                    match manifest_env {
                        Some(val) => arg.default_value(val),
                        None => arg,
                    }
                });
                if s.get_arguments().any(|a| a.get_id() == "core_view") {
                    s = s.mut_arg("core_view", |arg| arg.env(None::<&str>));
                }
                s
            });
            let matches = cmd.try_get_matches_from_mut(argv)?;
            Ok(crate::cli::Cli::from_arg_matches(&matches)?)
        };

        // Reparsing the dispatched `serve-kimi` command with the identical env manifest accepts the
        // pre-selected view in `select_command_attention` without disagreement.
        let mut serve_argv = resolved_serve.argv;
        serve_argv.extend(["--native-lib".into(), "/lib.so".into()]);
        let mut command = parse_cli_with_env("serve-kimi", &serve_argv, Some("k1p5"))?.command;
        crate::select_command_attention(&mut command, resolved_serve.view)?;
        let crate::cli::Commands::ServeKimi(serve_args) = &command else {
            panic!("expected ServeKimi");
        };
        assert_eq!(serve_args.exlr8_manifest.as_deref(), Some("k1p5"));
        assert!(serve_args.attention.selected_view.as_ref().is_some_and(|v| v.is_native_exlr8_v4()));

        // `plan` parses the identical env value when EXLR8_MANIFEST is injected.
        let plan_argv = ["cuteafd", "plan", snap].map(String::from);
        let plan_cli = parse_cli_with_env("plan", &plan_argv, Some("k1p5"))?;
        let crate::cli::Commands::Plan(plan_args) = plan_cli.command else {
            panic!("expected Plan");
        };
        assert_eq!(plan_args.exlr8_manifest.as_deref(), Some("k1p5"));

        // Explicit CLI `--exlr8-manifest` overrides env (and invalid override fails closed).
        let err = resolve_with_env(
            Kind::Serve,
            args(None, &["--snapshot", snap, "--exlr8-manifest", "other"]),
            Some("k1p5"),
            None,
        )
        .err()
        .expect("explicit CLI override must take precedence over env");
        assert!(err.to_string().contains("other"), "{err:#}");

        // Omitting both CLI flag and env fails closed even if the process shell sets EXLR8_MANIFEST.
        let err = resolve_with_env(Kind::Serve, args(None, &["--snapshot", snap]), None, None)
            .err()
            .expect("omitted manifest with None env must fail closed");
        assert!(err.to_string().contains("--exlr8-manifest k1p5"), "{err:#}");
        Ok(())
    }
}
