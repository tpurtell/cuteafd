//! Ling-3.2-flash engine launch options and their one resolution.
//!
//! [`resolve`] is pure: it reads the options, the checkpoint config and the
//! Spark rank count and returns every launch-time decision the engine's
//! owners and program binding consume ([`Resolved`]), or a typed refusal.
//! Serve wiring (snapshot, native library, listener) lives with the serve
//! command and flattens [`Args`].
use crate::shared::{decode_graph::DecodeGraphBuckets, prefix::{PrefixArgs, Toggle}};
use super::rope::{Rope, Yarn};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_ling3::{families::ling3::cache, families::ling3::cache::KdaState, families::ling3::Ling3Config, plan::families::ling3::prefill_limits_for, plan::families::ling3::LING3};
use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillOverrides, serving_capacity::prefill_waves::PrefillPlan};
use cuteafd_loader_plan::{plan::decode_rows, plan::decode_rows::DecodeRowsRequest, plan::decode_rows::DecodeRowsSetting, plan::PlanError};

pub use cuteafd_loader_ling3::plan::families::ling3::MAX_PREFILL_WAVES as MAX_WAVES;
/// YaRN scaling factor of the long-context option (HF `rope_scaling.factor`).
pub const YARN_FACTOR: u64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum RopeScaling {
    /// The checkpoint's RoPE: context up to `max_position_embeddings` (262,144).
    #[default]
    None,
    /// HF YaRN (factor 4 over the original 262,144): 1,048,576 tokens.
    Yarn,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// `DECODE_ROWS`: decode/verify rows per step (`auto` = 64, or 64 / 128). Program
    /// capacities follow this value, never the live batch.
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// `CONCURRENCY`: live requests, each owning one KDA recurrent-state slot.
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// `MLA_KV_CACHE`: MLA latent records (`bf16`, `fp8`, `i8[:i8]`, `i4[:i8]`).
    #[arg(long = "mla-kv-cache", default_value = "fp8", value_parser = parse_kv_cache)]
    pub kv_cache: MlaKvLayout,
    /// KDA recurrent-state precision (`fp32` or `bf16`).
    #[arg(long, default_value = "fp32", value_parser = parse_kda_state)]
    pub kda_state: KdaState,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// A second coordinator GPU: KDA heads split, MLA layers whole-owned in turn (TP2).
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Per-request context cap; unset or `auto` serves the rope's whole window (262,144;
    /// YaRN four times it).
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    #[arg(long, value_enum, default_value_t = RopeScaling::None)]
    pub rope_scaling: RopeScaling,
    /// Prefill unit rows: at most 2752 with Spark experts (their widest program), else 4096;
    /// unset follows the shared wave policy.
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    /// Prefill units in flight; unset follows the shared Spark depth policy.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=3))]
    pub prefill_waves: Option<u8>,
    /// Bounded decode/verify CUDA graph replay; false runs decode eagerly.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*_live` bucketed decode/verify graphs (`auto`, `on`, or `off`).
    #[arg(long, value_enum, default_value = "auto")]
    pub decode_graph_buckets: DecodeGraphBuckets,
    /// Native NextN (MTP) drafts per round; 0 serves without a speculator.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=super::mtp::DRAFTS as i64))]
    pub mtp: u8,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub prefix: PrefixArgs,
}

fn parse_kv_cache(raw: &str) -> Result<MlaKvLayout, String> {
    let record = cuteafd_ffi::ling3::parse_kv_mode(raw).map_err(|error| error.to_string())?;
    if record.is_bms() { return Err("Ling serving has not qualified BMS page writers".into()); }
    Ok(record)
}

fn parse_kda_state(raw: &str) -> Result<KdaState, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fp32" | "f32" => Ok(KdaState::F32),
        "bf16" => Ok(KdaState::Bf16),
        _ => Err(format!("KDA state must be fp32 or bf16, not {raw}")),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OptionError {
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error("Ling decode programs are exported at DECODE_ROWS 64 and 128, not {0}")]
    DecodeRows(u32),
    /// `cache::check_record`: BMS pages need DECODE_ROWS <= 64.
    #[error("{0:#}")]
    Record(anyhow::Error),
    #[error("--split-device {0} must name a second coordinator GPU, not --device")]
    SplitDevice(i32),
    #[error("--max-context-tokens {requested} exceeds the {maximum} tokens {rope} RoPE serves")]
    Context { requested: usize, maximum: usize, rope: &'static str },
    #[error("--rope-scaling yarn: {0:#}")]
    RopeMscale(anyhow::Error),
    #[error("Ling restores exact KDA frontiers only: --prefix-partial must be off")]
    PartialPrefix,
    #[error(transparent)]
    Prefill(#[from] PrefillError),
}

/// Every launch decision the Ling owners, programs and scheduler read.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// Coordinator devices in rank order (one, or a TP2 pair).
    pub devices: Vec<i32>,
    pub decode_rows: usize,
    /// `CONCURRENCY`: live KDA state slots.
    pub concurrency: usize,
    pub record: MlaKvLayout,
    pub kda_state: KdaState,
    pub rope: Rope,
    /// Per-request context cap.
    pub context: usize,
    pub prefill: PrefillPlan,
    pub decode_graphs: bool,
    pub buckets: DecodeGraphBuckets,
    /// Native NextN drafts per round (0: no drafter).
    pub mtp: usize,
}

impl Resolved {
    pub fn ranks(&self) -> usize { self.devices.len() }

    /// Publish the derived launch settings to the run report.
    pub fn publish(&self) {
        cuteafd_bench::context::ResolvedSettings::prefill(self.prefill)
            .value("decode-rows", self.decode_rows)
            .value("max-context-tokens", self.context)
            .value("max-sequences", self.concurrency)
            .value("mla-kv-cache", self.record.label())
            .value("decode-graphs", self.decode_graphs)
            .value("mtp", self.mtp)
            .publish();
    }

    /// Whether decode binds the `*_live` twins (bucketed graphs may run).
    pub fn live_twins(&self) -> bool {
        self.decode_graphs && self.buckets != DecodeGraphBuckets::Off
    }
}

/// Resolve `args` against the checkpoint for `spark_ranks` Spark expert ranks (EXL3 class banks).
pub fn resolve(args: &Args, cfg: &Ling3Config, spark_ranks: usize) -> Result<Resolved, OptionError> {
    resolve_for(args, cfg, spark_ranks, false)
}

/// Resolve `args` against the checkpoint for `spark_ranks` Spark expert ranks and expert format
/// (`fp8_spark = true` bounds Spark prefill units to the fixed m64 FP8 class bank; `false` uses
/// EXL3's wide m2752 class bank).
pub fn resolve_for(args: &Args, cfg: &Ling3Config, spark_ranks: usize, fp8_spark: bool) -> Result<Resolved, OptionError> {
    let mut devices = vec![args.device];
    if let Some(split) = args.split_device {
        if split == args.device { return Err(OptionError::SplitDevice(split)); }
        devices.push(split);
    }
    let requested = decode_rows::resolve(&LING3, DecodeRowsRequest {
        requested: args.decode_rows.as_option(),
        concurrency: u64::from(args.max_sequences),
        decode_lanes: 1,
        rtx_gpus: devices.len(),
        // The family's native NextN draft block (L10a) bounds the verify demand, so
        // DECODE_ROWS 128 admits from CONCURRENCY 32 on, as it will with MTP.
        draft_length: None,
    })?;
    if !matches!(u64::from(requested), cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS) {
        return Err(OptionError::DecodeRows(requested));
    }
    cache::check_record(args.kv_cache, u64::from(requested)).map_err(OptionError::Record)?;
    let native = usize::try_from(cfg.max_position).unwrap_or(usize::MAX);
    let (maximum, rope) = match args.rope_scaling {
        RopeScaling::None => (native, "the checkpoint's"),
        RopeScaling::Yarn => (native.saturating_mul(YARN_FACTOR as usize), "YaRN"),
    };
    // `auto` parses as 0: the rope's whole window.
    let context = args.max_context.filter(|&tokens| tokens > 0).unwrap_or(maximum);
    if context > maximum {
        return Err(OptionError::Context { requested: context, maximum, rope });
    }
    let rope = match args.rope_scaling {
        RopeScaling::None => Rope::Native,
        RopeScaling::Yarn => Rope::Yarn(Yarn::ling3(cfg)),
    };
    rope.mscale().map_err(OptionError::RopeMscale)?;
    if args.prefix.prefix_partial == Toggle::On { return Err(OptionError::PartialPrefix); }
    let prefill = prefill_shape(spark_ranks, prefill_limits_for(spark_ranks, fp8_spark), PrefillOverrides {
        unit_rows: args.prefill_rows.map(|rows| rows as u64),
        waves: args.prefill_waves.map(u64::from),
        span_rows: None,
        reserve_rows: None,
    })?;
    Ok(Resolved {
        devices,
        decode_rows: requested as usize,
        concurrency: usize::from(args.max_sequences),
        record: args.kv_cache,
        kda_state: args.kda_state,
        rope,
        context,
        prefill,
        decode_graphs: args.decode_graphs,
        buckets: args.decode_graph_buckets,
        mtp: usize::from(args.mtp),
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use clap::Parser;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    pub fn config() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap()
    }

    fn args(flags: &[&str]) -> Args {
        Cli::try_parse_from(std::iter::once("ling3").chain(flags.iter().copied())).unwrap().args
    }

    fn resolved(flags: &[&str]) -> Result<Resolved, OptionError> {
        resolve(&args(flags), &config(), 0)
    }

    #[test]
    fn defaults_resolve_to_the_documented_launch() {
        let r = resolved(&[]).unwrap();
        assert_eq!(r.devices, [0]);
        assert_eq!((r.decode_rows, r.concurrency, r.context), (64, 16, 262_144));
        assert_eq!((r.record, r.kda_state), (MlaKvLayout::Fp8, KdaState::F32));
        assert!(r.decode_graphs && r.buckets == DecodeGraphBuckets::Auto && r.live_twins());
        // No Spark ranks: one whole unit at the widest compiled capacity.
        assert_eq!((r.prefill.waves, r.prefill.unit_rows), (1, 4096));
        assert_eq!(r.ranks(), 1);
    }

    #[test]
    fn decode_rows_and_concurrency_resolve_through_the_shared_resolver() {
        let r = resolved(&["--decode-rows", "128", "--max-sequences", "64"]).unwrap();
        assert_eq!((r.decode_rows, r.concurrency), (128, 64));
        assert_eq!(resolved(&["--decode-rows", "64"]).unwrap().decode_rows, 64);
        // Above the exported 128 rows: the shared resolver names the family capacity.
        assert!(matches!(resolved(&["--decode-rows", "256"]), Err(OptionError::Plan(_))));
        // 128 rows exceed the boot verify demand of 16 sequences x (3 drafts + 1).
        assert!(matches!(resolved(&["--decode-rows", "128"]), Err(OptionError::Plan(_))));
        assert_eq!(resolved(&["--decode-rows", "128", "--max-sequences", "32"]).unwrap().decode_rows, 128);
        // Inside the capacity but not an exported program width.
        assert!(matches!(resolved(&["--decode-rows", "96", "--max-sequences", "32"]), Err(OptionError::DecodeRows(96))));
        // As many rows as live sequences.
        assert_eq!(resolved(&["--decode-rows", "64", "--max-sequences", "64"]).unwrap().concurrency, 64);
        assert!(Cli::try_parse_from(["ling3", "--max-sequences", "65"]).is_err());
        assert!(Cli::try_parse_from(["ling3", "--max-sequences", "0"]).is_err());
    }

    #[test]
    fn serve_accepts_only_records_with_bound_writers() {
        for (raw, record) in [("bf16", MlaKvLayout::Bf16), ("fp8", MlaKvLayout::Fp8), ("i8", MlaKvLayout::I8),
            ("i8:i8", MlaKvLayout::I8RopeI8), ("i4", MlaKvLayout::I4), ("i4:i8", MlaKvLayout::I4RopeI8)] {
            let r = resolved(&["--mla-kv-cache", raw]).unwrap();
            assert_eq!(r.record, record, "{raw}");
            let wide = resolved(&["--mla-kv-cache", raw, "--decode-rows", "128", "--max-sequences", "32"]);
            assert_eq!(wide.unwrap().decode_rows, 128, "{raw}");
        }
        for raw in ["i4m", "i4m:i8"] {
            assert!(Cli::try_parse_from(["ling3", "--mla-kv-cache", raw]).is_err());
        }
        assert!(Cli::try_parse_from(["ling3", "--mla-kv-cache", "i4mr"]).is_err());
        assert!(Cli::try_parse_from(["ling3", "--mla-kv-cache", "q3"]).is_err());
    }

    #[test]
    fn kda_state_split_device_and_graph_flags() {
        assert_eq!(resolved(&["--kda-state", "bf16"]).unwrap().kda_state, KdaState::Bf16);
        assert!(Cli::try_parse_from(["ling3", "--kda-state", "fp16"]).is_err());
        let pair = resolved(&["--device", "1", "--split-device", "0"]).unwrap();
        assert_eq!((pair.devices.as_slice(), pair.ranks()), (&[1, 0][..], 2));
        assert!(matches!(resolved(&["--split-device", "0"]), Err(OptionError::SplitDevice(0))));
        let eager = resolved(&["--decode-graphs", "false"]).unwrap();
        assert!(!eager.decode_graphs && !eager.live_twins());
        assert!(!resolved(&["--decode-graph-buckets", "off"]).unwrap().live_twins());
    }

    #[test]
    fn context_defaults_to_max_position_and_yarn_serves_one_million_tokens() {
        assert_eq!(resolved(&["--max-context-tokens", "131072"]).unwrap().context, 131_072);
        let error = resolved(&["--max-context-tokens", "262145"]).unwrap_err();
        assert!(matches!(error, OptionError::Context { requested: 262_145, maximum: 262_144, .. }), "{error}");
        assert_eq!(resolved(&["--max-context-tokens", "auto"]).unwrap().rope, Rope::Native);
        let yarn = Yarn::ling3(&config());
        assert!((yarn.attention_factor - (0.1 * 4f64.ln() + 1.0)).abs() < 1e-12);
        for flags in [&["--rope-scaling", "yarn"][..], &["--rope-scaling", "yarn", "--max-context-tokens", "1048576"]] {
            let launch = resolved(flags).unwrap();
            assert_eq!((launch.context, launch.rope), (1_048_576, Rope::Yarn(yarn)));
            assert_eq!(launch.rope.mscale().unwrap(), yarn.attention_factor as f32);
        }
        assert_eq!(resolved(&["--rope-scaling", "yarn", "--max-context-tokens", "524288"]).unwrap().context, 524_288);
        // The shared token parser bounds every context at 1,048,576.
        assert!(Cli::try_parse_from(["ling3", "--rope-scaling", "yarn", "--max-context-tokens", "1048577"]).is_err());
        assert_eq!(resolved(&["--max-context-tokens", "auto"]).unwrap().context, 262_144);
    }

    #[test]
    fn prefill_shape_follows_the_shared_policy_with_three_waves_at_most() {
        let r = resolve(&args(&[]), &config(), 6).unwrap();
        assert_eq!((r.prefill.waves, r.prefill.unit_rows, r.prefill.span_rows), (3, 2752, 8256));
        let fp8 = resolve_for(&args(&[]), &config(), 6, true).unwrap();
        assert_eq!((fp8.prefill.waves, fp8.prefill.unit_rows, fp8.prefill.span_rows), (3, 64, 192));
        assert!(matches!(resolve_for(&args(&["--prefill-rows", "128", "--prefill-waves", "1"]), &config(), 6, true),
            Err(OptionError::Prefill(_))));
        let pinned = resolve(&args(&["--prefill-rows", "64", "--prefill-waves", "2"]), &config(), 6).unwrap();
        assert_eq!((pinned.prefill.waves, pinned.prefill.unit_rows, pinned.prefill.span_rows), (2, 64, 128));
        for rows in ["2816", "4096", "1000"] {
            assert!(matches!(resolve(&args(&["--prefill-rows", rows, "--prefill-waves", "1"]), &config(), 6),
                Err(OptionError::Prefill(_))), "{rows}");
        }
        let local = resolved(&["--prefill-rows", "1024", "--prefill-waves", "2"]).unwrap();
        assert_eq!((local.prefill.waves, local.prefill.unit_rows), (2, 1024));
        assert!(Cli::try_parse_from(["ling3", "--prefill-waves", "4"]).is_err());
        assert_eq!((prefill_limits_for(0, false).max_waves, prefill_limits_for(4, false).max_waves,
            prefill_limits_for(4, true).max_waves), (3, 3, 3));
    }

    #[test]
    fn partial_prefix_reuse_is_refused() {
        assert!(matches!(resolved(&["--prefix-partial", "on"]), Err(OptionError::PartialPrefix)));
    }
}
