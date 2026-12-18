//! NemoChonk engine launch options and pure CPU option resolution.
use crate::shared::prefix::{PrefixArgs, Toggle};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache,
        config::{CoreNumericsMode, NemoChonkConfig},
    },
    plan::families::nemochonk::{prefill_limits, NEMOCHONK},
};
use cuteafd_loader_placement::{
    family_options::NemoChonkKvFormats,
    plan::checkpoint::CoreView,
    serving_capacity::prefill_waves::{
        prefill_shape, PrefillError, PrefillOverrides, PrefillPlan,
    },
};
use cuteafd_loader_plan::plan::{
    decode_rows::{self, DecodeRowsRequest, DecodeRowsSetting},
    PlanError,
};

/// Maximum native MTP chain depth (`mtp_layers.0` sequential drafting).
pub const MAX_MTP_DEPTH: usize = 3;
/// Maximum prefill wave slots admitted in M4a.
pub const MAX_WAVES: u64 = 3;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Ask #301 Core View (`original` BF16 default, or opt-in `fp8-compact` MXFP8 W8A8 on Nano).
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original", value_parser = parse_core_view)]
    pub core_view: CoreView,
    /// `DECODE_ROWS`: decode/verify rows per step (`auto` = 64, or 64 / 128).
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// `CONCURRENCY`: live requests, each owning one Rank-3 GDP state slot (1..=64).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// `GQA_KV_CACHE`: trunk DSA KV format (`fp8` 528 B default or `bf16` 1024 B in M4a).
    #[arg(long = "gqa-kv-cache", default_value = "fp8", value_parser = parse_dsa_kv)]
    pub dsa_kv: GqaRowServingLayout,
    /// `DRAFT_KV_CACHE`: native MTP DSA KV format (`bf16` 1024 B default or `fp8` 528 B).
    #[arg(long = "draft-kv-cache", default_value = "bf16", value_parser = parse_draft_kv)]
    pub draft_kv: GqaPlaneKvLayout,
    /// Coordinator GPU ordinal.
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Optional second coordinator GPU (reserved for M5-D TP2).
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Per-request context cap; unset or `auto` serves `max_position_embeddings`.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    /// Prefill unit rows (up to 4096).
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    /// Prefill wave slots in flight (1..=3).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=3))]
    pub prefill_waves: Option<u8>,
    /// Decode/verify CUDA graphs (M4a defaults to eager `false` per RFC §3.2 S1).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Native 1-layer MoE MTP draft depth (0 disables speculation; default 3 when MTP present).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=MAX_MTP_DEPTH as i64))]
    pub mtp: Option<u8>,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub prefix: PrefixArgs,
}

fn parse_core_view(raw: &str) -> Result<CoreView, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "original" | "bf16" => Ok(CoreView::Original),
        "fp8-compact" | "fp8_compact" | "mxfp8" => Ok(CoreView::Fp8Compact),
        other => Err(format!(
            "NemoChonk --core-view must be original or fp8-compact, not {other:?}"
        )),
    }
}

fn parse_dsa_kv(raw: &str) -> Result<GqaRowServingLayout, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fp8" => Ok(GqaRowServingLayout::Fp8),
        "bf16" => Ok(GqaRowServingLayout::Bf16),
        other => Err(format!(
            "NemoChonk M4a --gqa-kv-cache supports fp8 (528 B) or bf16 (1024 B), not {other:?}"
        )),
    }
}

fn parse_draft_kv(raw: &str) -> Result<GqaPlaneKvLayout, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(GqaPlaneKvLayout::Bf16),
        "fp8" => Ok(GqaPlaneKvLayout::Fp8),
        other => Err(format!(
            "NemoChonk M4a --draft-kv-cache supports bf16 (1024 B) or fp8 (528 B), not {other:?}"
        )),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OptionError {
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error("NemoChonk decode programs are exported at DECODE_ROWS 64 and 128, not {0}")]
    DecodeRows(u32),
    #[error("--split-device {0} must name a second coordinator GPU, not --device")]
    SplitDevice(i32),
    #[error("NemoChonk M4a runs on 1 coordinator GPU; TP2 follows in M5-D (#962)")]
    Tp2Deferred,
    #[error("--max-context-tokens {requested} exceeds max_position_embeddings {maximum}")]
    Context { requested: usize, maximum: usize },
    #[error("NemoChonk restores exact GDP frontiers only: --prefix-partial must be off")]
    PartialPrefix,
    #[error("NemoChonk M4a runs eager decode (RFC §3.2 S1); full bucketed DECODE_GRAPHS follows in M5-B (#962)")]
    DecodeGraphsDeferred,
    #[error("NemoChonk --mtp {0} requested, but checkpoint has no MTP layer")]
    MissingMtp(usize),
    #[error("{0:#}")]
    CoreView(anyhow::Error),
    #[error(transparent)]
    Prefill(#[from] PrefillError),
}

/// Every resolved launch decision for NemoChonk owners, programs, and scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub devices: Vec<i32>,
    pub core_view: CoreView,
    pub core_mode: CoreNumericsMode,
    pub decode_rows: usize,
    pub concurrency: usize,
    pub kv: NemoChonkKvFormats,
    pub context: usize,
    pub prefill: PrefillPlan,
    pub decode_graphs: bool,
    pub mtp: usize,
}

impl Resolved {
    pub fn ranks(&self) -> usize {
        self.devices.len()
    }

    pub fn publish(&self) {
        cuteafd_bench::context::ResolvedSettings::prefill(self.prefill)
            .value("core-view", self.core_view.name())
            .value("core-numerics", self.core_mode.label())
            .value("decode-rows", self.decode_rows)
            .value("max-context-tokens", self.context)
            .value("max-sequences", self.concurrency)
            .value("gqa-kv-cache", self.kv.dsa.label())
            .value("draft-kv-cache", self.kv.draft.label())
            .value("decode-graphs", self.decode_graphs)
            .value("mtp", self.mtp)
            .publish();
    }
}

pub fn resolve(
    args: &Args,
    cfg: &NemoChonkConfig,
    has_mtp: bool,
    spark_ranks: usize,
) -> Result<Resolved, OptionError> {
    let mut devices = vec![args.device];
    if let Some(split) = args.split_device {
        if split == args.device {
            return Err(OptionError::SplitDevice(split));
        }
        devices.push(split);
    }
    if devices.len() > 1 {
        return Err(OptionError::Tp2Deferred);
    }
    if args.decode_graphs {
        return Err(OptionError::DecodeGraphsDeferred);
    }
    let core_mode =
        CoreNumericsMode::from_core_view(cfg, args.core_view).map_err(OptionError::CoreView)?;
    let mtp = match args.mtp {
        Some(0) => 0,
        Some(depth) => {
            if !has_mtp || cfg.mtp.is_none() {
                return Err(OptionError::MissingMtp(usize::from(depth)));
            }
            usize::from(depth)
        }
        None => {
            if has_mtp && cfg.mtp.is_some() {
                cfg.mtp.as_ref().map_or(MAX_MTP_DEPTH, |m| m.depth.min(MAX_MTP_DEPTH))
            } else {
                0
            }
        }
    };
    let requested = decode_rows::resolve(
        &NEMOCHONK,
        DecodeRowsRequest {
            requested: args.decode_rows.as_option(),
            concurrency: u64::from(args.max_sequences),
            decode_lanes: 1,
            rtx_gpus: devices.len(),
            draft_length: (mtp > 0).then_some(mtp as u32),
        },
    )?;
    if !matches!(u64::from(requested), cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS) {
        return Err(OptionError::DecodeRows(requested));
    }
    let maximum = cfg.max_position_embeddings;
    let context = args.max_context.filter(|&tokens| tokens > 0).unwrap_or(maximum);
    if context > maximum {
        return Err(OptionError::Context { requested: context, maximum });
    }
    if args.prefix.prefix_partial == Toggle::On {
        return Err(OptionError::PartialPrefix);
    }
    let prefill = prefill_shape(
        spark_ranks,
        prefill_limits(),
        PrefillOverrides {
            unit_rows: args.prefill_rows.map(|rows| rows as u64),
            waves: args.prefill_waves.map(u64::from),
            span_rows: None,
            reserve_rows: None,
        },
    )?;
    Ok(Resolved {
        devices,
        core_view: args.core_view,
        core_mode,
        decode_rows: requested as usize,
        concurrency: usize::from(args.max_sequences),
        kv: NemoChonkKvFormats {
            dsa: args.dsa_kv,
            draft: args.draft_kv,
        },
        context,
        prefill,
        decode_graphs: args.decode_graphs,
        mtp,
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

    pub fn nano_config() -> NemoChonkConfig {
        let json = cuteafd_loader_nemochonk::plan::families::nemochonk::tests::nano_params_json();
        NemoChonkConfig::from_params(&json).unwrap()
    }

    pub fn flash_config() -> NemoChonkConfig {
        let json = cuteafd_loader_nemochonk::plan::families::nemochonk::tests::flash_params_json();
        NemoChonkConfig::from_params(&json).unwrap()
    }

    fn parse(flags: &[&str]) -> Args {
        Cli::try_parse_from(std::iter::once("nemochonk").chain(flags.iter().copied()))
            .unwrap()
            .args
    }

    #[test]
    fn defaults_resolve_for_nano_original_and_fp8_compact() {
        let nano = nano_config();
        let r = resolve(&parse(&[]), &nano, true, 0).unwrap();
        assert_eq!(r.core_view, CoreView::Original);
        assert_eq!(r.core_mode, CoreNumericsMode::Bf16);
        assert_eq!((r.decode_rows, r.concurrency, r.mtp), (64, 16, 3));
        assert_eq!(r.kv, NemoChonkKvFormats::DEFAULT);
        assert!(!r.decode_graphs);
        assert_eq!((r.prefill.waves, r.prefill.unit_rows), (1, 4096));

        let compact = resolve(&parse(&["--core-view", "fp8-compact", "--gqa-kv-cache", "bf16"]), &nano, true, 0).unwrap();
        assert_eq!(compact.core_view, CoreView::Fp8Compact);
        assert_eq!(compact.core_mode, CoreNumericsMode::Mxfp8W8A8);
        assert_eq!(compact.kv.dsa, GqaRowServingLayout::Bf16);
    }

    #[test]
    fn flash_refuses_fp8_compact_fail_closed() {
        let flash = flash_config();
        assert!(resolve(&parse(&[]), &flash, true, 0).is_ok());
        assert!(matches!(
            resolve(&parse(&["--core-view", "fp8-compact"]), &flash, true, 0),
            Err(OptionError::CoreView(_))
        ));
    }

    #[test]
    fn deferred_options_refuse_with_typed_errors() {
        let nano = nano_config();
        assert!(matches!(
            resolve(&parse(&["--split-device", "1"]), &nano, true, 0),
            Err(OptionError::Tp2Deferred)
        ));
        assert!(matches!(
            resolve(&parse(&["--decode-graphs", "true"]), &nano, true, 0),
            Err(OptionError::DecodeGraphsDeferred)
        ));
        assert!(matches!(
            resolve(&parse(&["--mtp", "2"]), &nano, false, 0),
            Err(OptionError::MissingMtp(2))
        ));
    }
}
