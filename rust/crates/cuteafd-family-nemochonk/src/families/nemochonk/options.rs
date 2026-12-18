//! NemoChonk engine launch options and pure CPU option resolution.
use crate::shared::prefix::{HostBudget, PrefixArgs, Toggle};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        config::{CoreNumericsMode, NemoChonkConfig},
        weights::RoutedBackend,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk::{
        check_serving_capabilities, host_prefix_enabled, prefill_limits, ServingRefusal,
        ServingRequest, NEMOCHONK,
    },
};
use cuteafd_loader_placement::{
    family_options::NemoChonkKvFormats,
    plan::{checkpoint::CoreView, fitq_prefill},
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
/// Maximum prefill wave slots admitted for NemoChonk.
pub const MAX_WAVES: u64 = 3;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Core View (`original`, `k8-compact`, `k6-compact`, or `fp8-compact`).
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original", value_parser = parse_core_view)]
    pub core_view: CoreView,
    /// `EXL3_PREFILL`: FITQ/EXL3 prefill precision (`auto` selects Spark A16 on NemoChonk, `exact`, or `int8`).
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: fitq_prefill::Request,
    /// `DECODE_ROWS`: decode/verify rows per step (`auto` = 64, or 64 / 128).
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// `CONCURRENCY`: live requests, each owning one Rank-3 GDP state slot (1..=64).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// `GQA_KV_CACHE`: trunk DSA KV format (`fp8` 528 B default or `bf16` 1024 B).
    #[arg(long = "gqa-kv-cache", default_value = "fp8")]
    pub dsa_kv: GqaRowServingLayout,
    /// `DRAFT_KV_CACHE`: native MTP DSA KV format (`bf16` 1024 B default or `fp8` 528 B).
    #[arg(long = "draft-kv-cache", default_value = "bf16")]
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
    /// Decode/verify CUDA graphs (defaults to eager `false` until bucketed graphs land).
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
        "original" => Ok(CoreView::Original),
        "k8-compact" => Ok(CoreView::K8Compact),
        "k6-compact" => Ok(CoreView::K6Compact),
        "fp8-compact" => Ok(CoreView::Fp8Compact),
        other => Err(format!(
            "NemoChonk --core-view must be original, k8-compact, k6-compact, or fp8-compact, not {other:?}"
        )),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum OptionError {
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Capability(#[from] ServingRefusal),
    #[error("--split-device {0} must name a second coordinator GPU, not --device")]
    SplitDevice(i32),
    #[error("--max-context-tokens {requested} exceeds max_position_embeddings {maximum}")]
    Context { requested: usize, maximum: usize },
    #[error("NemoChonk restores exact GDP frontiers only: --prefix-partial must be off")]
    PartialPrefix,
    #[error("NemoChonk --mtp {0} requested, but checkpoint has no MTP layer")]
    MissingMtp(usize),
    #[error("{0:#}")]
    CoreView(anyhow::Error),
    #[error("{0:#}")]
    Exl3Prefill(anyhow::Error),
    #[error(transparent)]
    Prefill(#[from] PrefillError),
}

/// Every resolved launch decision for NemoChonk owners, programs, and scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub devices: Vec<i32>,
    pub core_view: CoreView,
    pub core_mode: CoreNumericsMode,
    pub fitq_prefill: fitq_prefill::Request,
    pub routed_prefill: fitq_prefill::Policy,
    pub decode_rows: usize,
    pub concurrency: usize,
    pub kv: NemoChonkKvFormats,
    pub context: usize,
    pub prefill: PrefillPlan,
    pub decode_graphs: bool,
    pub host_prefix_enabled: bool,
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
            .value("exl3-prefill", self.routed_prefill.to_string())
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
    resolve_for_checkpoint(args, cfg, false, has_mtp, spark_ranks, &RoutedBackend::Mxfp4)
}

pub fn resolve_for_checkpoint(
    args: &Args,
    cfg: &NemoChonkConfig,
    is_mc: bool,
    has_mtp: bool,
    spark_ranks: usize,
    routed: &RoutedBackend,
) -> Result<Resolved, OptionError> {
    let mut devices = vec![args.device];
    if let Some(split) = args.split_device {
        if split == args.device {
            return Err(OptionError::SplitDevice(split));
        }
        devices.push(split);
    }
    let kv = NemoChonkKvFormats {
        dsa: args.dsa_kv,
        draft: args.draft_kv,
    };
    let mut prefix = args.prefix.clone();
    prefix.resolve_entries(usize::from(args.max_sequences));
    let host_bytes = match prefix.host_cache_bytes {
        HostBudget::Auto => None,
        HostBudget::Bytes(bytes) => Some(bytes),
    };
    let host_prefix = host_prefix_enabled(host_bytes, prefix.prefix_cache_entries as u64);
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
    check_serving_capabilities(&ServingRequest {
        gpus: devices.len(),
        sparks: spark_ranks,
        has_vision: false,
        kv,
        decode_rows: u64::from(requested),
        decode_graphs: args.decode_graphs,
        host_prefix_enabled: host_prefix,
        spark_replies: cuteafd_core::spark_reply::SparkReplyFormats::default(),
        prefill_waves: prefill.waves,
    })?;
    let core_mode = CoreNumericsMode::from_checkpoint(cfg, is_mc, args.core_view)
        .map_err(OptionError::CoreView)?;
    let routed_prefill = recipe::check_exl3_prefill(args.fitq_prefill, routed)
        .map_err(OptionError::Exl3Prefill)?;
    let maximum = cfg.max_position_embeddings;
    let context = args.max_context.filter(|&tokens| tokens > 0).unwrap_or(maximum);
    if context > maximum {
        return Err(OptionError::Context { requested: context, maximum });
    }
    if args.prefix.prefix_partial == Toggle::On {
        return Err(OptionError::PartialPrefix);
    }
    Ok(Resolved {
        devices,
        core_view: args.core_view,
        core_mode,
        fitq_prefill: args.fitq_prefill,
        routed_prefill,
        decode_rows: requested as usize,
        concurrency: usize::from(args.max_sequences),
        kv,
        context,
        prefill,
        decode_graphs: args.decode_graphs,
        host_prefix_enabled: host_prefix,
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

    fn try_parse(flags: &[&str]) -> Result<Args, clap::Error> {
        Cli::try_parse_from(std::iter::once("nemochonk").chain(flags.iter().copied())).map(|c| c.args)
    }

    #[test]
    fn defaults_resolve_for_nano_original_and_fp8_compact() {
        let nano = nano_config();
        let r = resolve(&parse(&["--host-cache-bytes", "0"]), &nano, true, 0).unwrap();
        assert_eq!(r.core_view, CoreView::Original);
        assert_eq!(r.core_mode, CoreNumericsMode::Bf16);
        assert_eq!((r.decode_rows, r.concurrency, r.mtp), (64, 16, 3));
        assert_eq!(r.kv, NemoChonkKvFormats::DEFAULT);
        assert!(!r.decode_graphs);
        assert!(!r.host_prefix_enabled);
        assert_eq!((r.prefill.waves, r.prefill.unit_rows), (1, 4096));

        let compact = resolve(
            &parse(&[
                "--host-cache-bytes",
                "0",
                "--core-view",
                "fp8-compact",
                "--gqa-kv-cache",
                "bf16",
            ]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert_eq!(compact.core_view, CoreView::Fp8Compact);
        assert_eq!(compact.core_mode, CoreNumericsMode::Mxfp8W8A8);
        assert_eq!(compact.kv.dsa, GqaRowServingLayout::Bf16);

        // Prefix entries = 0 with default auto host budget also resolves cleanly (matches planner).
        let no_prefix = resolve(&parse(&["--prefix-cache-entries", "0"]), &nano, true, 0).unwrap();
        assert!(!no_prefix.host_prefix_enabled);
    }

    #[test]
    fn flash_refuses_fp8_compact_and_removed_core_view_aliases_fail_closed() {
        let flash = flash_config();
        assert!(resolve(&parse(&["--host-cache-bytes", "0"]), &flash, true, 0).is_ok());
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--core-view", "fp8-compact"]),
                &flash,
                true,
                0,
            ),
            Err(OptionError::CoreView(_))
        ));
        for alias in ["bf16", "mxfp8", "fp8_compact"] {
            assert!(
                try_parse(&["--core-view", alias]).is_err(),
                "removed compat alias --core-view {alias} must be rejected"
            );
        }
    }

    #[test]
    fn deferred_options_and_host_prefix_cache_refuse_via_shared_capability_check() {
        let nano = nano_config();
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--split-device", "1"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::SplitDevice { gpus: 2 }))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--decode-graphs", "true"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::DecodeGraphsDeferred))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--gqa-kv-cache", "i8"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDsaKv(GqaRowServingLayout::I8)))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--gqa-kv-cache", "i8:i4"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDsaKv(GqaRowServingLayout::I8I4)))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--gqa-kv-cache", "i4"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDsaKv(GqaRowServingLayout::I4)))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--draft-kv-cache", "i8"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDraftKv(GqaPlaneKvLayout::I8)))
        ));
        // Default --host-cache-bytes=auto with active prefix entries fails closed.
        assert!(matches!(
            resolve(&parse(&[]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::HostPrefixDeferred))
        ));
        // Explicit non-zero --host-cache-bytes fails closed even when prefix entries = 0.
        assert!(matches!(
            resolve(&parse(&["--prefix-cache-entries", "0", "--host-cache-bytes", "1GiB"]), &nano, true, 0),
            Err(OptionError::Capability(ServingRefusal::HostPrefixDeferred))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--mtp", "2"]), &nano, false, 0),
            Err(OptionError::MissingMtp(2))
        ));
        // Unsupported DECODE_ROWS values (including 32 at CONCURRENCY=16) fail via shared capability check.
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--max-sequences", "16", "--decode-rows", "32"]),
                &nano,
                true,
                0,
            ),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDecodeRows { decode_rows: 32 }))
        ));
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--max-sequences", "16", "--decode-rows", "16"]),
                &nano,
                true,
                0,
            ),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDecodeRows { decode_rows: 16 }))
        ));
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--max-sequences", "32", "--decode-rows", "96"]),
                &nano,
                true,
                0,
            ),
            Err(OptionError::Capability(ServingRefusal::UnsupportedDecodeRows { decode_rows: 96 }))
        ));
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--max-sequences", "64", "--decode-rows", "256"]),
                &nano,
                true,
                0,
            ),
            Err(OptionError::Plan(PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }))
        ));
        // Supported DECODE_ROWS=128 at CONCURRENCY=32 resolves cleanly.
        let wide = resolve(
            &parse(&["--host-cache-bytes", "0", "--max-sequences", "32", "--decode-rows", "128"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert_eq!((wide.decode_rows, wide.concurrency), (128, 32));
    }

    #[test]
    fn mc_four_views_and_exl3_prefill_contract_31367() {
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5};
        use cuteafd_loader_nemochonk::families::nemochonk::weights::RoutedBackend;
        use cuteafd_loader_placement::plan::fitq_prefill;

        let flash = flash_config();
        let nano = nano_config();
        let fitqp = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::Fitq,
            tiers: vec![FITQ_Q3K2P5, FITQ_Q2K3P5],
            input_rotation: 512,
        };

        for (flag, want_view, want_mode) in [
            ("original", CoreView::Original, CoreNumericsMode::Bf16),
            ("fp8-compact", CoreView::Fp8Compact, CoreNumericsMode::Fp8Block128),
            ("k8-compact", CoreView::K8Compact, CoreNumericsMode::Exl3Compact { bits: 8 }),
            ("k6-compact", CoreView::K6Compact, CoreNumericsMode::Exl3Compact { bits: 6 }),
        ] {
            let r = resolve_for_checkpoint(
                &parse(&["--host-cache-bytes", "0", "--core-view", flag]),
                &flash,
                true,
                true,
                2,
                &fitqp,
            )
            .unwrap();
            assert_eq!(r.core_view, want_view);
            assert_eq!(r.core_mode, want_mode);
            assert_eq!(r.fitq_prefill, fitq_prefill::Request::Auto);
            assert_eq!(r.routed_prefill, fitq_prefill::Policy::Exact);
        }

        // Explicit --exl3-prefill exact resolves to Policy::Exact (Spark A16).
        let exact = resolve_for_checkpoint(
            &parse(&["--host-cache-bytes", "0", "--core-view", "k6-compact", "--exl3-prefill", "exact"]),
            &flash,
            true,
            true,
            2,
            &fitqp,
        )
        .unwrap();
        assert_eq!(exact.routed_prefill, fitq_prefill::Policy::Exact);

        // Forced --exl3-prefill int8 fails closed on general FITQ 2.5+3.5 (#31367).
        let err = resolve_for_checkpoint(
            &parse(&["--host-cache-bytes", "0", "--core-view", "k6-compact", "--exl3-prefill", "int8"]),
            &flash,
            true,
            true,
            2,
            &fitqp,
        )
        .unwrap_err();
        assert!(matches!(err, OptionError::Exl3Prefill(_)), "got {err:?}");

        // Plain MXFP4 checkpoints still refuse compact trellis views fail-closed.
        for bad in ["k8-compact", "k6-compact"] {
            assert!(matches!(
                resolve_for_checkpoint(
                    &parse(&["--host-cache-bytes", "0", "--core-view", bad]),
                    &nano,
                    false,
                    true,
                    0,
                    &RoutedBackend::Mxfp4,
                ),
                Err(OptionError::CoreView(_))
            ));
        }
    }
}
