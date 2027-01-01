//! NemoChonk engine launch options and pure CPU option resolution.
use crate::shared::{
    prefill_packing::PackingMode,
    prefix::{PrefixArgs, Toggle},
};
use cuteafd_core::{
    expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary, ExpertSwapBoundaryError},
    GqaKvFormat, KvFormatError, KvPrecision,
};
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        config::{CoreNumericsMode, NemoChonkConfig},
        weights::RoutedBackend,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk::{
        check_serving_capabilities, prefill_limits, ServingRefusal,
        ServingRequest, NEMOCHONK,
    },
};
use cuteafd_loader_placement::{
    family_options::NemoChonkKvFormats,
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_decode, fitq_prefill,
    },
    serving_capacity::prefill_waves::{
        prefill_shape, PrefillError, PrefillOverrides, PrefillPlan,
    },
};
use cuteafd_loader_plan::plan::{
    decode_rows::{self, DecodeRowsRequest, DecodeRowsSetting},
    MediaMode, PlanError,
};

/// Maximum native MTP chain depth (`mtp_layers.0` sequential drafting).
pub const MAX_MTP_DEPTH: usize = 3;
/// Maximum prefill wave slots admitted for NemoChonk.
pub use recipe::MAX_WAVES;

#[derive(Debug, Clone, clap::Args)]
// Match the launcher and planner without changing the shared default for other families.
#[command(mut_arg("host_cache_bytes", |arg| arg.default_value("0")))]
pub struct Args {
    /// Core View (`original`, `k8-compact`, `k6-compact`, or `fp8-compact`).
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original", value_parser = parse_core_view)]
    pub core_view: CoreView,
    /// `EXL3_PREFILL`: `auto` prefills the routed experts of a FITQ 2.0 checkpoint in INT8 on RTX and Sparks where the
    /// build has the programs. Use `exact` for 16 bits, or force `rtx:int8`. Compatible FITQ 2.0 cores default to INT8 on RTX.
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: fitq_prefill::Request,
    /// `EXL3_DECODE`: `auto` uses INT8 where available for the FITQ 2.0 dense core and the experts on RTX and Sparks.
    /// Use `exact` for 16 bits, or force `core:int8`, `rtx:int8` or `int8` (both).
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: fitq_decode::Request,
    /// Partial-layer expert cache swap boundary (`#1520` / `#1574`): `off` (default, v10 whole-layer
    /// placement), `static` (balanced static partial startup fill over ungated `ClampedRelu2`
    /// FITQ 2.0 slots overlapped with masked Spark decode waves),
    /// or `on` (step-boundary lossless online expert swapping over `#1518` pull with Option C3
    /// pinned-map MTP speculative drafting). Unknown values fail closed.
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_expert_swap_boundary)]
    pub expert_swap_boundary: ExpertSwapBoundary,
    /// `EXPERT_PREFILL_ON_CARD`, a test switch: who computes an expert of a partially cached layer in prefill when card and Sparks
    /// hold it: `none` (the Sparks, default) or `all` (the card). Needs `EXPERT_SWAP_BOUNDARY=static` or `on`.
    #[arg(long, env = "EXPERT_PREFILL_ON_CARD", default_value = "none",
        value_parser = |text: &str| text.parse::<ExpertPrefillOnCard>())]
    pub expert_prefill_on_card: ExpertPrefillOnCard,
    /// Diagnostic test-only byte cap on the `EXPERT_SWAP_BOUNDARY=static|on` partial expert cache arena.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_BUDGET_BYTES")]
    pub expert_static_budget_bytes: Option<u64>,
    /// Diagnostic test-only JSON map (`{"<sublayer_id>": [<expert_id>, ...]}`) supplying a per-layer
    /// expert preference permutation for `EXPERT_SWAP_BOUNDARY=static|on`.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_RANKING_JSON")]
    pub expert_static_ranking_json: Option<std::path::PathBuf>,
    /// Where `EXPERT_SWAP_BOUNDARY=on` saves the experts' decode use; from the server's `--usage-dir`.
    #[arg(skip)]
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
    /// `DECODE_ROWS`: decode/verify rows per step (`auto` = 64, or 64 / 128).
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    /// `CONCURRENCY`: live requests, each owning one Rank-3 GDP state slot (1..=64).
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub max_sequences: u8,
    /// `GQA_KV_CACHE`: trunk DSA KV format (`fp8` 528 B default, `bf16` 1024 B, `i8` 544 B, `i8:i4` 416 B or `i4` 288 B).
    #[arg(long = "gqa-kv-cache", default_value = "fp8")]
    pub dsa_kv: GqaKvFormat,
    /// `DRAFT_KV_CACHE`: native MTP DSA KV format (`bf16` 1024 B default, `fp8` 528 B or `i8` 544 B).
    #[arg(long = "draft-kv-cache", default_value = "bf16")]
    pub draft_kv: KvPrecision,
    /// Coordinator GPU ordinal.
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Optional second coordinator GPU for balanced TP2 serving.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Per-request context cap; unset or `auto` serves `max_position_embeddings`.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: Option<usize>,
    /// Prefill unit rows (up to 4096).
    #[arg(long)]
    pub prefill_rows: Option<usize>,
    /// Prefill wave slots in flight (1..=3).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=MAX_WAVES as i64))]
    pub prefill_waves: Option<u8>,
    /// `PREFILL_PACKING`: `unrestricted` (default multi-wave segmented packing) or `exact` (singletons for strict `C1 == C4`).
    #[arg(long, value_enum, default_value_t = PackingMode::Unrestricted)]
    pub prefill_packing: PackingMode,
    /// Decode/verify/MTP CUDA graphs (default `true`; pass `--decode-graphs false` for eager).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Native 1-layer MoE MTP draft depth (0 disables speculation; default 3 when MTP present).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=MAX_MTP_DEPTH as i64))]
    pub mtp: Option<u8>,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub media: crate::shared::vision::still::Options,
    /// Physical Spark ranks matching `--vision-peers` in replica order (from planner).
    #[arg(long)]
    pub vision_peer_ranks: Option<String>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
}

fn parse_expert_swap_boundary(raw: &str) -> Result<ExpertSwapBoundary, String> {
    raw.parse()
        .map_err(|err: ExpertSwapBoundaryError| err.to_string())
}

struct ExpertStaticRankingMap(std::collections::BTreeMap<usize, Vec<usize>>);

impl<'de> serde::Deserialize<'de> for ExpertStaticRankingMap {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = ExpertStaticRankingMap;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object mapping non-negative integer sublayer ids to expert id lists")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut out = std::collections::BTreeMap::new();
                while let Some((k, v)) = access.next_entry::<String, Vec<usize>>()? {
                    let sublayer: usize = k.parse().map_err(|err| {
                        serde::de::Error::custom(format!("invalid sublayer key {k:?}: {err}"))
                    })?;
                    if out.insert(sublayer, v).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate numeric sublayer id {sublayer} (key {k:?})"
                        )));
                    }
                }
                Ok(ExpertStaticRankingMap(out))
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

impl Args {
    /// Optional diagnostic per-sublayer expert preference permutation loaded from JSON when configured.
    pub fn load_expert_static_ranking(
        &self,
    ) -> anyhow::Result<Option<std::collections::BTreeMap<usize, Vec<usize>>>> {
        use anyhow::Context as _;
        let Some(path) = &self.expert_static_ranking_json else {
            return Ok(None);
        };
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
        let parsed: ExpertStaticRankingMap = serde_json::from_str(&raw).map_err(|err| {
            anyhow::anyhow!(
                "parsing --expert-static-ranking-json {}: {err}",
                path.display()
            )
        })?;
        Ok(Some(parsed.0))
    }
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
    #[error(transparent)]
    Kv(#[from] KvFormatError),
    #[error("--split-device {0} must name a second coordinator GPU, not --device")]
    SplitDevice(i32),
    #[error("--max-context-tokens {requested} exceeds max_position_embeddings {maximum}")]
    Context { requested: usize, maximum: usize },
    #[error("NemoChonk restores exact GDP frontiers only: --prefix-partial must be off")]
    PartialPrefix,
    #[error("NemoChonk --mtp {0} requested, but checkpoint has no MTP layer")]
    MissingMtp(usize),
    #[error("NemoChonk explicit --vision requested, but checkpoint has no bundled Pixtral vision tower")]
    MissingVision,
    #[error("NemoChonk --vision-replicas {0} must be in 1..=8")]
    VisionReplicas(usize),
    #[error("{0}")]
    VisionPlacement(String),
    #[error("{0:#}")]
    CoreView(anyhow::Error),
    #[error("{0:#}")]
    Exl3Prefill(anyhow::Error),
    #[error("{0:#}")]
    Exl3Decode(anyhow::Error),
    #[error("{0}")]
    ExpertSwapBoundary(String),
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
    pub default_prefill: fitq_prefill::Request,
    pub dense_a8_prefill: bool,
    pub routed_prefill: fitq_prefill::Policy,
    pub fitq_decode: fitq_decode::Decode,
    pub expert_swap_boundary: ExpertSwapBoundary,
    pub expert_prefill_on_card: ExpertPrefillOnCard,
    pub decode_rows: usize,
    pub concurrency: usize,
    pub kv: NemoChonkKvFormats,
    pub context: usize,
    pub prefill: PrefillPlan,
    pub prefill_packing: PackingMode,
    pub decode_graphs: bool,
    pub mtp: usize,
    pub vision: MediaMode,
    pub vision_replicas: usize,
    pub vision_peer_ranks: Option<Vec<usize>>,
    pub media_cache_bytes: Option<u64>,
}

impl Resolved {
    pub fn ranks(&self) -> usize {
        self.devices.len()
    }

    pub fn has_vision(&self) -> bool {
        self.vision != MediaMode::Off
    }

    pub fn publish(&self, default_decode: fitq_decode::Request) {
        let packing = match self.prefill_packing {
            PackingMode::Unrestricted => "unrestricted",
            PackingMode::Exact => "exact",
        };
        cuteafd_bench::context::ResolvedSettings::prefill(self.prefill)
            .value("ranks", self.ranks())
            .value("core-view", self.core_view.name())
            .value("core-numerics", self.core_mode.label())
            .value("decode-rows", self.decode_rows)
            .value("max-context-tokens", self.context)
            .value("max-sequences", self.concurrency)
            .value("gqa-kv-cache", self.kv.dsa.label())
            .value("draft-kv-cache", self.kv.draft.label())
            .value("prefill-packing", packing)
            .value("decode-graphs", self.decode_graphs)
            .value("mtp", self.mtp)
            .value("vision", vision_mode_label(self.vision))
            .value("expert-swap-boundary", self.expert_swap_boundary.to_string())
            .value("expert-prefill-on-card", self.expert_prefill_on_card.to_string())
            .publish();
        let prefill = if self.core_mode.is_fitq2_native() { self.fitq_prefill } else { fitq_prefill::Request::Exact };
        cuteafd_bench::context::set_resolved_with_default(
            "exl3-prefill",
            &prefill.to_string(),
            &self.default_prefill.to_string(),
        );
        cuteafd_bench::context::set_resolved_with_default(
            "exl3-decode",
            &self.fitq_decode.to_string(),
            &default_decode.to_string(),
        );
    }
}

fn vision_mode_label(mode: MediaMode) -> String {
    match mode {
        MediaMode::Auto => "auto".into(),
        MediaMode::Off => "off".into(),
        MediaMode::Rtx(None) => "rtx".into(),
        MediaMode::Rtx(Some(gpu)) => format!("rtx:{gpu}"),
        MediaMode::Spark(None) => "spark".into(),
        MediaMode::Spark(Some(rank)) => format!("spark:{rank}"),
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
    resolve_inner(args, cfg, None, is_mc, has_mtp, spark_ranks, routed)
}

/// Resolve NemoChonk launch options against a selected [`CheckpointView`], supporting
/// plain MXFP4, Multi-Core (`cuteafd-mc.json`), and native FITQ 2.0 checkpoints (per-matrix
/// core codes, `CORE_VIEW != original` refused, three-state `a8_block_size`, and INT8 prefill of the routed experts
/// where the request names it: `serve::checked` resolves `auto` against the installed bank).
pub fn resolve_for_checkpoint_view(
    args: &Args,
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    has_mtp: bool,
    spark_ranks: usize,
    routed: &RoutedBackend,
) -> Result<Resolved, OptionError> {
    resolve_inner(
        args,
        cfg,
        Some(view),
        view.is_mc(),
        has_mtp,
        spark_ranks,
        routed,
    )
}

fn resolve_inner(
    args: &Args,
    cfg: &NemoChonkConfig,
    view: Option<&CheckpointView>,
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
    let kv = NemoChonkKvFormats::resolve(Some(args.dsa_kv), Some(args.draft_kv))?;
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
    let vision = match args.media.vision {
        MediaMode::Off => MediaMode::Off,
        MediaMode::Auto => {
            if cfg.vision.is_some() {
                MediaMode::Auto
            } else {
                MediaMode::Off
            }
        }
        explicit @ (MediaMode::Rtx(_) | MediaMode::Spark(_)) => {
            if cfg.vision.is_none() {
                return Err(OptionError::MissingVision);
            }
            explicit
        }
    };
    if !(1..=8).contains(&args.media.vision_replicas) {
        return Err(OptionError::VisionReplicas(args.media.vision_replicas));
    }
    if args.media.vision_peers.is_empty()
        && (args.vision_peer_ranks.is_some()
            || args.media.encoder_plan_hash.is_some()
            || args.media.encoder_revision.is_some())
    {
        return Err(OptionError::VisionPlacement(
            "NemoChonk --vision-peer-ranks/--encoder-plan-hash/--encoder-revision require --vision-peers"
                .into(),
        ));
    }
    let parsed_peer_ranks: Option<Vec<usize>> = if let Some(raw) = args.vision_peer_ranks.as_deref() {
        let ranks = raw
            .split(',')
            .map(|entry| {
                entry.trim().parse::<usize>().map_err(|_| {
                    OptionError::VisionPlacement(format!(
                        "NemoChonk --vision-peer-ranks entry {entry:?} must be a physical Spark index"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if ranks.len() != args.media.vision_peers.len() {
            return Err(OptionError::VisionPlacement(format!(
                "NemoChonk --vision-peer-ranks count {} differs from --vision-peers count {}",
                ranks.len(),
                args.media.vision_peers.len()
            )));
        }
        let unique: std::collections::BTreeSet<_> = ranks.iter().copied().collect();
        if unique.len() != ranks.len() || ranks.iter().any(|&r| r >= 8) {
            return Err(OptionError::VisionPlacement(
                "NemoChonk --vision-peer-ranks must be distinct physical Spark indices in 0..8".into(),
            ));
        }
        if ranks.iter().any(|&r| r >= spark_ranks) {
            return Err(OptionError::VisionPlacement(format!(
                "NemoChonk --vision-peer-ranks {ranks:?} outside {spark_ranks} Spark rank(s)"
            )));
        }
        Some(ranks)
    } else {
        None
    };
    let mut vision_replicas = args.media.vision_replicas;
    let vision_peer_ranks = match vision {
        MediaMode::Off => {
            if !args.media.vision_peers.is_empty() {
                return Err(OptionError::VisionPlacement(
                    "NemoChonk --vision off cannot be combined with --vision-peers".into(),
                ));
            }
            vision_replicas = 1;
            None
        }
        MediaMode::Rtx(gpu) => {
            if !args.media.vision_peers.is_empty() {
                return Err(OptionError::VisionPlacement(
                    "NemoChonk local --vision rtx cannot be combined with --vision-peers".into(),
                ));
            }
            if args.media.vision_replicas > 1 {
                return Err(OptionError::VisionPlacement(
                    "NemoChonk --vision rtx supports a single coordinator replica".into(),
                ));
            }
            if let Some(g) = gpu {
                if g >= devices.len() {
                    return Err(OptionError::VisionPlacement(format!(
                        "NemoChonk --vision rtx:{g} outside {} coordinator GPU(s)",
                        devices.len()
                    )));
                }
            }
            None
        }
        MediaMode::Spark(rank) => {
            if spark_ranks == 0 {
                return Err(OptionError::VisionPlacement(
                    "NemoChonk --vision spark requires Spark --peers".into(),
                ));
            }
            if let Some(r) = rank {
                if r >= spark_ranks {
                    return Err(OptionError::VisionPlacement(format!(
                        "NemoChonk --vision spark:{r} outside {spark_ranks} Spark rank(s)"
                    )));
                }
            }
            if args.media.vision_replicas > spark_ranks {
                return Err(OptionError::VisionPlacement(format!(
                    "NemoChonk --vision-replicas {} exceeds {spark_ranks} Spark rank(s)",
                    args.media.vision_replicas
                )));
            }
            if !args.media.vision_peers.is_empty() {
                if args.media.vision_peers.len() != args.media.vision_replicas {
                    return Err(OptionError::VisionPlacement(format!(
                        "NemoChonk --vision-peers count {} differs from --vision-replicas {}",
                        args.media.vision_peers.len(),
                        args.media.vision_replicas
                    )));
                }
                if let Some(ranks) = parsed_peer_ranks {
                    if let Some(primary) = rank {
                        if ranks[0] != primary {
                            return Err(OptionError::VisionPlacement(format!(
                                "NemoChonk --vision spark:{primary} differs from first --vision-peer-ranks entry {}",
                                ranks[0]
                            )));
                        }
                    }
                    Some(ranks)
                } else {
                    match rank {
                        Some(r) if args.media.vision_peers.len() == 1 => Some(vec![r]),
                        Some(_) => {
                            return Err(OptionError::VisionPlacement(
                                "NemoChonk multi-replica Spark vision requires --vision-peer-ranks".into(),
                            ));
                        }
                        None => {
                            return Err(OptionError::VisionPlacement(
                                "NemoChonk remote vision requires planner-resolved physical Spark ranks (--vision-peer-ranks or explicit --vision spark:RANK)".into(),
                            ));
                        }
                    }
                }
            } else {
                None
            }
        }
        MediaMode::Auto => {
            if !args.media.vision_peers.is_empty() {
                if spark_ranks == 0 {
                    return Err(OptionError::VisionPlacement(
                        "NemoChonk --vision-peers requires Spark --peers".into(),
                    ));
                }
                if args.media.vision_peers.len() != args.media.vision_replicas {
                    return Err(OptionError::VisionPlacement(format!(
                        "NemoChonk --vision-peers count {} differs from --vision-replicas {}",
                        args.media.vision_peers.len(),
                        args.media.vision_replicas
                    )));
                }
                match parsed_peer_ranks {
                    Some(ranks) => Some(ranks),
                    None => {
                        return Err(OptionError::VisionPlacement(
                            "NemoChonk remote vision requires planner-resolved physical Spark ranks (--vision-peer-ranks or explicit --vision spark:RANK)".into(),
                        ));
                    }
                }
            } else {
                if spark_ranks == 0 {
                    vision_replicas = 1;
                }
                None
            }
        }
    };
    let has_vision = vision != MediaMode::Off;
    let spark_replies = cuteafd_core::spark_reply::requested();
    if spark_ranks > 0 {
        recipe::check_spark_reply_backend(cfg, routed, spark_replies)?;
    }
    check_serving_capabilities(&ServingRequest {
        gpus: devices.len(),
        sparks: spark_ranks,
        has_vision,
        kv,
        decode_rows: u64::from(requested),
        decode_graphs: args.decode_graphs,
        spark_replies,
        prefill_waves: prefill.waves,
    })?;
    let core_mode = match view {
        Some(v) => CoreNumericsMode::from_checkpoint_view(cfg, v, args.core_view),
        None => CoreNumericsMode::from_checkpoint(cfg, is_mc, args.core_view),
    }
    .map_err(OptionError::CoreView)?;
    let a8_block = view.and_then(|v| v.fitq2()).map(|m| m.a8);
    let routed_prefill = recipe::check_fitq2_prefill(args.fitq_prefill, routed, a8_block)
        .map_err(OptionError::Exl3Prefill)?;
    let is_native_fitq2 = view.and_then(|v| v.fitq2()).is_some();
    let snapshot = view.map_or(std::path::Path::new("nemochonk"), |v| v.snapshot());
    let fitq_decode = recipe::check_fitq2_decode(
        args.fitq_decode,
        snapshot,
        routed,
        is_native_fitq2,
        a8_block,
        requested as usize,
        spark_ranks,
    )
    .map_err(OptionError::Exl3Decode)?;
    if args.expert_swap_boundary.is_enabled() {
        let mode = args.expert_swap_boundary;
        if !is_native_fitq2 || !routed.is_exl3() {
            return Err(OptionError::ExpertSwapBoundary(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY={mode} requires a native FITQ 2.0 checkpoint"
            )));
        }
        if !matches!(devices.len(), 1 | 2) {
            return Err(OptionError::ExpertSwapBoundary(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY={mode} supports 1 or 2 coordinator GPUs (got {})",
                devices.len()
            )));
        }
        if devices.len() > 1 && view.and_then(|v| v.fitq2()).is_some_and(|m| m.ragged.is_some()) {
            return Err(OptionError::ExpertSwapBoundary(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY={mode} on {} coordinator GPUs does not yet support ragged FITQ 2.0 checkpoints; \
                 use 1 coordinator GPU or EXPERT_SWAP_BOUNDARY=off",
                devices.len()
            )));
        }
        if spark_ranks == 0 {
            return Err(OptionError::ExpertSwapBoundary(format!(
                "NemoChonk EXPERT_SWAP_BOUNDARY={mode} requires Spark --peers"
            )));
        }
    } else if args.expert_static_budget_bytes.is_some()
        || args.expert_static_ranking_json.is_some()
        || args.expert_prefill_on_card != ExpertPrefillOnCard::None
    {
        return Err(OptionError::ExpertSwapBoundary(
            "--expert-static-budget-bytes, --expert-static-ranking-json and EXPERT_PREFILL_ON_CARD=all require EXPERT_SWAP_BOUNDARY=static or on"
                .into(),
        ));
    }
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
        default_prefill: if a8_block.is_some() { fitq_prefill::Request::Auto } else { fitq_prefill::Request::Exact },
        dense_a8_prefill: recipe::dense_a8_prefill(args.fitq_prefill, a8_block),
        routed_prefill,
        fitq_decode,
        expert_swap_boundary: args.expert_swap_boundary,
        expert_prefill_on_card: args.expert_prefill_on_card,
        decode_rows: requested as usize,
        concurrency: usize::from(args.max_sequences),
        kv,
        context,
        prefill,
        prefill_packing: args.prefill_packing,
        decode_graphs: args.decode_graphs,
        mtp,
        vision,
        vision_replicas,
        vision_peer_ranks,
        media_cache_bytes: args.media.media_cache_bytes,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_core::GqaRowServingLayout;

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
    fn compressed_replies_resolve_only_for_packaged_nano_mxfp4() {
        use cuteafd_core::spark_reply::{set_requested, SparkReplyFormat, SparkReplyFormats};
        // Reply settings are process-global. Keep other options tests on their defaults.
        const CHILD: &str = "CUTEAFD_TEST_NEMOCHONK_REPLY_OPTIONS";
        if std::env::var_os(CHILD).is_none() {
            let name = format!(
                "{}::compressed_replies_resolve_only_for_packaged_nano_mxfp4",
                module_path!().split_once("::").unwrap().1
            );
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &name, "--nocapture"])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        set_requested(SparkReplyFormats {
            prefill: Some(SparkReplyFormat::Fp8),
            decode: Some(SparkReplyFormat::Nvfp4),
        }).unwrap();
        let args = parse(&["--host-cache-bytes", "0"]);
        let resolve = |cfg: &NemoChonkConfig| {
            resolve_for_checkpoint(&args, cfg, false, true, 2, &RoutedBackend::Mxfp4)
        };
        resolve(&nano_config()).unwrap();
        assert!(matches!(
            resolve(&flash_config()),
            Err(OptionError::Capability(ServingRefusal::UnpackagedSparkReplies))
        ));
    }

    #[test]
    fn defaults_resolve_for_nano_original_and_fp8_compact() {
        let nano = nano_config();
        let r = resolve(&parse(&["--host-cache-bytes", "0"]), &nano, true, 0).unwrap();
        assert_eq!(r.core_view, CoreView::Original);
        assert_eq!(r.core_mode, CoreNumericsMode::Bf16);
        assert_eq!((r.decode_rows, r.concurrency, r.mtp), (64, 16, 3));
        assert_eq!(r.kv, NemoChonkKvFormats::DEFAULT);
        assert!(r.decode_graphs);
        assert_eq!(r.prefill_packing, PackingMode::Unrestricted);
        assert_eq!((r.prefill.waves, r.prefill.unit_rows), (1, 4096));

        // `--prefill-packing exact` resolves cleanly while preserving default multi-wave prefill shape.
        let flash = flash_config();
        let flash_unrestricted = resolve(&parse(&["--host-cache-bytes", "0"]), &flash, true, 2).unwrap();
        let flash_exact = resolve(
            &parse(&["--host-cache-bytes", "0", "--prefill-packing", "exact"]),
            &flash,
            true,
            2,
        )
        .unwrap();
        assert_eq!(flash_unrestricted.prefill_packing, PackingMode::Unrestricted);
        assert_eq!(flash_exact.prefill_packing, PackingMode::Exact);
        assert_eq!(flash_exact.prefill, flash_unrestricted.prefill);
        assert!(try_parse(&["--prefill-packing", "bogus"]).is_err());

        let eager = resolve(
            &parse(&["--host-cache-bytes", "0", "--decode-graphs", "false"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert!(!eager.decode_graphs);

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
    }

    #[test]
    fn host_cache_requires_an_explicit_budget_or_auto() {
        use crate::shared::prefix::HostBudget;
        let nano = nano_config();
        for (flags, expected) in [
            (&[][..], HostBudget::Bytes(0)),
            (&["--host-cache-bytes", "auto"], HostBudget::Auto),
            (&["--host-cache-bytes", "768MiB"], HostBudget::Bytes(768 << 20)),
        ] {
            let args = parse(flags);
            assert_eq!(args.prefix.host_cache_bytes, expected);
            resolve(&args, &nano, true, 0).unwrap();
        }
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
    fn k1_public_cli_refuses_unsupported_target_and_active_draft() {
        for (cfg, sparks) in [(nano_config(), 0), (flash_config(), 2)] {
            for (target, draft) in [
                ("i4", "i4"),
                ("i4m", "bf16"), ("i8:i4m", "bf16"), ("fp8", "i4"),
            ] {
                let args = parse(&[
                    "--host-cache-bytes", "0", "--mtp", "3",
                    "--gqa-kv-cache", target, "--draft-kv-cache", draft,
                ]);
                assert!(
                    matches!(resolve(&args, &cfg, true, sparks),
                        Err(OptionError::Kv(KvFormatError::Unsupported { .. }))),
                    "target={target}, draft={draft}"
                );
            }
        }
    }

    #[test]
    fn kv_options_match_planner_and_reject_unsupported_rows_even_with_mtp_off() {
        let nano = nano_config();
        for target in ["fp8", "bf16:bf16", "i8", "i8:i4", "i4", "i8:i4m", "i4m", "i8:i4mr", "i4mr"] {
            for draft in ["bf16", "fp8", "i8", "i4"] {
                let args = parse(&[
                    "--host-cache-bytes", "0", "--mtp", "0",
                    "--gqa-kv-cache", target, "--draft-kv-cache", draft,
                ]);
                let runtime = resolve(&args, &nano, true, 0);
                if matches!(target, "fp8" | "bf16:bf16" | "i8" | "i8:i4" | "i4") && matches!(draft, "bf16" | "fp8" | "i8") {
                    let kv = runtime.unwrap().kv;
                    assert_eq!(kv.dsa.label(), target.strip_suffix(":bf16").unwrap_or(target));
                    assert_eq!(kv.draft.label(), draft);
                } else {
                    let expected = if matches!(target, "fp8" | "bf16:bf16" | "i8" | "i8:i4" | "i4") {
                        "NemoChonk DRAFT_KV_CACHE"
                    } else {
                        "NemoChonk GQA_KV_CACHE"
                    };
                    assert!(
                        matches!(runtime, Err(OptionError::Kv(KvFormatError::Unsupported { cache, .. }))
                            if cache == expected),
                        "target={target}, draft={draft}: {runtime:?}"
                    );
                }
            }
        }
        // Single-valued draft keys reject page formats and pairs during parsing.
        for draft in ["i4m", "i4mr", "fp8:fp8", "i8:i4"] {
            assert!(try_parse(&["--draft-kv-cache", draft]).is_err());
        }
    }

    #[test]
    fn tp2_and_deferred_options_resolve_and_refuse_via_shared_capability_check() {
        let nano = nano_config();
        let tp2 = resolve(
            &parse(&["--host-cache-bytes", "0", "--device", "0", "--split-device", "1"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert_eq!(tp2.devices, vec![0, 1]);
        assert_eq!(tp2.ranks(), 2);
        assert_eq!(tp2.mtp, 3);
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--device", "0", "--split-device", "0"]), &nano, true, 0),
            Err(OptionError::SplitDevice(0))
        ));
        let with_graphs = resolve(
            &parse(&["--host-cache-bytes", "0", "--decode-graphs", "true"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert!(with_graphs.decode_graphs);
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
        assert_eq!(wide.vision, MediaMode::Auto);
        assert!(wide.has_vision());
    }

    #[test]
    fn vision_options_resolve_auto_rtx_spark_off_and_validate_bounds() {
        let nano = nano_config();
        let flash = flash_config();
        let auto_nano = resolve(&parse(&["--host-cache-bytes", "0"]), &nano, true, 0).unwrap();
        assert_eq!(auto_nano.vision, MediaMode::Auto);
        assert_eq!(auto_nano.vision_replicas, 1);

        let rtx_nano = resolve(
            &parse(&["--host-cache-bytes", "0", "--vision", "rtx:0", "--media-cache-bytes", "512MiB"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert_eq!(rtx_nano.vision, MediaMode::Rtx(Some(0)));
        assert_eq!(rtx_nano.media_cache_bytes, Some(512 << 20));

        let spark_flash = resolve(
            &parse(&["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-replicas", "2"]),
            &flash,
            true,
            2,
        )
        .unwrap();
        assert_eq!(spark_flash.vision, MediaMode::Spark(Some(0)));
        assert_eq!(spark_flash.vision_replicas, 2);

        let off = resolve(&parse(&["--host-cache-bytes", "0", "--vision", "off"]), &nano, true, 0).unwrap();
        assert_eq!(off.vision, MediaMode::Off);
        assert!(!off.has_vision());

        // Invalid placements fail closed.
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--vision", "spark:0"]), &nano, true, 0),
            Err(OptionError::VisionPlacement(_))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--vision", "rtx:1"]), &nano, true, 0),
            Err(OptionError::VisionPlacement(_))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--vision", "off", "--vision-peers", "10.0.0.1:9100"]), &nano, true, 0),
            Err(OptionError::VisionPlacement(_))
        ));
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--vision-replicas", "0"]), &nano, true, 0),
            Err(OptionError::VisionReplicas(0))
        ));

        // Checkpoint without vision_encoder degrades Auto->Off and refuses explicit placement.
        let mut text_only = nano.clone();
        text_only.vision = None;
        let auto_text = resolve(&parse(&["--host-cache-bytes", "0"]), &text_only, true, 0).unwrap();
        assert_eq!(auto_text.vision, MediaMode::Off);
        assert!(matches!(
            resolve(&parse(&["--host-cache-bytes", "0", "--vision", "rtx:0"]), &text_only, true, 0),
            Err(OptionError::MissingVision)
        ));
    }

    #[test]
    fn vision_peer_ranks_binding_and_auto_rtx_replica_normalization() {
        let nano = nano_config();
        let flash = flash_config();

        // Finding #3: VISION=auto + --vision-replicas 2 on 0 Sparks normalizes to 1 (matching
        // planner RTX fallback), while explicit --vision rtx:0 --vision-replicas 2 still refuses.
        let auto_nano = resolve(
            &parse(&["--host-cache-bytes", "0", "--vision", "auto", "--vision-replicas", "2"]),
            &nano,
            true,
            0,
        )
        .unwrap();
        assert_eq!(auto_nano.vision, MediaMode::Auto);
        assert_eq!(auto_nano.vision_replicas, 1);
        assert_eq!(auto_nano.vision_peer_ranks, None);
        assert!(matches!(
            resolve(
                &parse(&["--host-cache-bytes", "0", "--vision", "rtx:0", "--vision-replicas", "2"]),
                &nano,
                true,
                0,
            ),
            Err(OptionError::VisionPlacement(_))
        ));

        // Finding #2: 3-Spark multi-replica remote vision binds exact --vision-peer-ranks.
        let bound = resolve(
            &parse(&[
                "--host-cache-bytes", "0",
                "--vision", "spark:0",
                "--vision-replicas", "2",
                "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442",
                "--vision-peer-ranks", "0,1",
            ]),
            &flash,
            true,
            3,
        )
        .unwrap();
        assert_eq!(bound.vision_peer_ranks, Some(vec![0, 1]));

        // Single-replica explicit --vision spark:2 derives [2] cleanly even without --vision-peer-ranks.
        let single = resolve(
            &parse(&[
                "--host-cache-bytes", "0",
                "--vision", "spark:2",
                "--vision-peers", "10.0.0.3:19442",
            ]),
            &flash,
            true,
            3,
        )
        .unwrap();
        assert_eq!(single.vision_peer_ranks, Some(vec![2]));

        // Multi-replica Spark vision WITHOUT --vision-peer-ranks fails closed!
        assert!(matches!(
            resolve(
                &parse(&[
                    "--host-cache-bytes", "0",
                    "--vision", "spark:0",
                    "--vision-replicas", "2",
                    "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442",
                ]),
                &flash,
                true,
                3,
            ),
            Err(OptionError::VisionPlacement(msg)) if msg.contains("--vision-peer-ranks")
        ));

        // Auto + --vision-peers WITHOUT --vision-peer-ranks fails closed!
        assert!(matches!(
            resolve(
                &parse(&[
                    "--host-cache-bytes", "0",
                    "--vision", "auto",
                    "--vision-peers", "10.0.0.1:19442",
                ]),
                &flash,
                true,
                3,
            ),
            Err(OptionError::VisionPlacement(msg)) if msg.contains("--vision-peer-ranks")
        ));

        // Primary mismatch, duplicate rank, out-of-range rank, count mismatch, and orphan flag all fail closed.
        for bad in [
            vec!["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-replicas", "2", "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442", "--vision-peer-ranks", "1,2"],
            vec!["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-replicas", "2", "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442", "--vision-peer-ranks", "0,0"],
            vec!["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-replicas", "2", "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442", "--vision-peer-ranks", "0,3"],
            vec!["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-replicas", "2", "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442", "--vision-peer-ranks", "0"],
            vec!["--host-cache-bytes", "0", "--vision", "spark:0", "--vision-peer-ranks", "0"],
        ] {
            assert!(
                matches!(resolve(&parse(&bad), &flash, true, 3), Err(OptionError::VisionPlacement(_))),
                "expected VisionPlacement error for {bad:?}"
            );
        }
    }

    #[test]
    fn mc_four_views_and_exl3_prefill_contract_31367() {
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_nemochonk::families::nemochonk::weights::RoutedBackend;
        use cuteafd_loader_placement::plan::fitq_prefill;

        let flash = flash_config();
        let nano = nano_config();
        let mul1 = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::Mul1,
            tiers: vec![3, 4],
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
                &mul1,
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
            &mul1,
        )
        .unwrap();
        assert_eq!(exact.routed_prefill, fitq_prefill::Policy::Exact);

        // Forced --exl3-prefill int8 fails closed on ungated MUL1 experts (#31367).
        let err = resolve_for_checkpoint(
            &parse(&["--host-cache-bytes", "0", "--core-view", "k6-compact", "--exl3-prefill", "int8"]),
            &flash,
            true,
            true,
            2,
            &mul1,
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

    #[test]
    fn fitq2_native_single_core_and_exl3_prefill_a8_block_size_contracts() {
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::weights::RoutedBackend,
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::{checkpoint::CheckpointView, fitq_prefill};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::M.menu().to_vec(),
        };

        for (params, core_code, want_bits, a8_opt) in [
            (nano_params_json(), "fq6", 6u8, None),
            (flash_params_json(), "fq6", 6u8, Some(Some(128))),
            (nano_params_json(), "plain8", 8u8, Some(None)),
            (flash_params_json(), "plain8", 8u8, Some(Some(64))),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let opts = Fitq2FixtureOpts {
                core_code,
                a8_block_size: a8_opt,
                ..Default::default()
            };
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(dir.path(), &params, &opts, &sha);
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();

            // The dense and routed policies resolve independently.
            for prefill_flag in ["auto", "exact"] {
                let r = resolve_for_checkpoint_view(
                    &parse(&["--host-cache-bytes", "0", "--exl3-prefill", prefill_flag]),
                    &cfg,
                    &view,
                    true,
                    2,
                    &fitq2_backend,
                )
                .unwrap_or_else(|e| panic!("core={core_code} a8={a8_opt:?} {prefill_flag}: {e}"));
                assert_eq!(r.core_view, CoreView::Original);
                assert_eq!(r.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(want_bits as usize) });
                assert_eq!(r.routed_prefill, fitq_prefill::Policy::Exact);
                assert_eq!(r.dense_a8_prefill, prefill_flag == "auto" && matches!(a8_opt, None | Some(Some(128))));
            }

            // Non-default CORE_VIEW MUST be refused on native FITQ 2.0 (single quantized core).
            for bad_view in ["k6-compact", "k8-compact", "fp8-compact"] {
                let err = resolve_for_checkpoint_view(
                    &parse(&["--host-cache-bytes", "0", "--core-view", bad_view]),
                    &cfg,
                    &view,
                    true,
                    2,
                    &fitq2_backend,
                )
                .unwrap_err();
                assert!(
                    matches!(err, OptionError::CoreView(_)),
                    "core={core_code} bad_view={bad_view}: expected CoreView refusal, got {err:?}"
                );
            }

            // A named INT8 needs 128-wide activation blocks (`null` and 64 refuse it). With them the routed experts
            // take it, on the cards and on Sparks, independently of the dense core.
            for named in [
                "int8",
                "core:int8,rtx:exact",
                "core:exact,sparks:int8",
                "core:exact,rtx:int8",
            ] {
                let result = resolve_for_checkpoint_view(
                    &parse(&["--host-cache-bytes", "0", "--exl3-prefill", named]),
                    &cfg,
                    &view,
                    true,
                    2,
                    &fitq2_backend,
                );
                let label = format!("core={core_code} a8={a8_opt:?} {named}");
                let refusal = |result: Result<Resolved, OptionError>| match result {
                    Err(OptionError::Exl3Prefill(inner)) => inner.to_string(),
                    other => panic!("{label}: expected Exl3Prefill refusal, got {other:?}"),
                };
                if matches!(a8_opt, Some(None) | Some(Some(64))) {
                    let msg = refusal(result);
                    assert!(msg.contains("A8 requires a8_block_size=128"), "{label}: {msg}");
                } else {
                    let resolved = result.unwrap();
                    assert_eq!(resolved.dense_a8_prefill, !named.starts_with("core:exact"), "{label}");
                    assert_eq!(resolved.routed_prefill == fitq_prefill::Policy::Int8, named != "core:int8,rtx:exact", "{label}");
                }
            }
        }
    }

    #[test]
    fn expert_swap_boundary_cli_options_and_fail_closed_matrix() {
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_loader_io::formats::exl3_storage::{
            Exl3Codebook, FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2,
        };
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            flash_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
        };
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                include_mtp: true,
                ..Default::default()
            },
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let slots_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2],
        };

        // 1. Default is strictly Off.
        let off_args = parse(&["--host-cache-bytes", "0"]);
        assert_eq!(off_args.expert_swap_boundary, ExpertSwapBoundary::Off);
        let off = resolve_for_checkpoint_view(&off_args, &cfg, &view, true, 2, &slots_backend).unwrap();
        assert_eq!(off.expert_swap_boundary, ExpertSwapBoundary::Off);
        assert_eq!(off.mtp, 3);

        // 2. Invalid enum values fail closed at CLI parse.
        for bad in ["cohort", "auto", "step", "dynamic", ""] {
            assert!(
                try_parse(&["--expert-swap-boundary", bad]).is_err(),
                "invalid --expert-swap-boundary {bad:?} must fail closed"
            );
        }

        // 3. Diagnostic overrides without static|on fail closed.
        let budget_off = resolve_for_checkpoint_view(
            &parse(&["--host-cache-bytes", "0", "--expert-static-budget-bytes", "1048576"]),
            &cfg,
            &view,
            true,
            2,
            &slots_backend,
        );
        assert!(matches!(budget_off, Err(OptionError::ExpertSwapBoundary(_))));

        // 3b. Prefill on the card is off by default and needs partial layers.
        for (named, boundary, resolved) in [
            (None, "static", Some(ExpertPrefillOnCard::None)),
            (Some("none"), "off", Some(ExpertPrefillOnCard::None)),
            (Some("all"), "static", Some(ExpertPrefillOnCard::All)),
            (Some("ALL"), "on", Some(ExpertPrefillOnCard::All)),
            (Some("all"), "off", None),
        ] {
            let mut argv = vec!["--host-cache-bytes", "0", "--expert-swap-boundary", boundary];
            argv.extend(named.into_iter().flat_map(|value| ["--expert-prefill-on-card", value]));
            let got = resolve_for_checkpoint_view(&parse(&argv), &cfg, &view, true, 2, &slots_backend);
            assert_eq!(got.ok().map(|r| r.expert_prefill_on_card), resolved, "{argv:?}");
        }
        assert!(try_parse(&["--expert-prefill-on-card", "some"]).is_err());

        // 4. Both `static` and `on` keep default MTP=3 and explicit `--mtp 0..=3` on 1xRTX + 2 Sparks
        //    (`#1520` Step 4 Option C3, Decision #455).
        let st = resolve_for_checkpoint_view(
            &parse(&["--host-cache-bytes", "0", "--expert-swap-boundary", "static"]),
            &cfg,
            &view,
            true,
            2,
            &slots_backend,
        )
        .unwrap();
        assert_eq!(st.expert_swap_boundary, ExpertSwapBoundary::Static);
        assert_eq!(st.mtp, 3);

        let mut online = parse(&["--host-cache-bytes", "0", "--expert-swap-boundary", "on"]);
        let automatic = resolve_for_checkpoint_view(&online, &cfg, &view, true, 2, &slots_backend).unwrap();
        assert_eq!(automatic.expert_swap_boundary, ExpertSwapBoundary::On);
        assert_eq!(automatic.mtp, 3);
        for depth in 1..=3 {
            online.mtp = Some(depth);
            let explicit = resolve_for_checkpoint_view(&online, &cfg, &view, true, 2, &slots_backend).unwrap();
            assert_eq!(explicit.mtp, usize::from(depth), "on mode must permit --mtp {depth}");
        }
        let on_no_mtp = resolve_for_checkpoint_view(
            &parse(&["--host-cache-bytes", "0", "--expert-swap-boundary", "on", "--mtp", "0"]),
            &cfg,
            &view,
            true,
            2,
            &slots_backend,
        )
        .unwrap();
        assert_eq!(on_no_mtp.expert_swap_boundary, ExpertSwapBoundary::On);
        assert_eq!(on_no_mtp.mtp, 0);

        // 5. 2×RTX TP2 (`--split-device 1`) resolves cleanly for both `static` and `on`,
        //    while non-FITQ2 (MXFP4/MC) and 0 Sparks still fail closed.
        for (mode, expected) in [
            ("static", ExpertSwapBoundary::Static),
            ("on", ExpertSwapBoundary::On),
        ] {
            let non_fitq2 = resolve(
                &parse(&["--host-cache-bytes", "0", "--expert-swap-boundary", mode, "--mtp", "0"]),
                &cfg,
                true,
                2,
            );
            assert!(matches!(non_fitq2, Err(OptionError::ExpertSwapBoundary(_))));

            let tp2 = resolve_for_checkpoint_view(
                &parse(&[
                    "--host-cache-bytes", "0", "--expert-swap-boundary", mode, "--mtp", "0",
                    "--split-device", "1",
                ]),
                &cfg,
                &view,
                true,
                2,
                &slots_backend,
            )
            .unwrap();
            assert_eq!(tp2.devices.len(), 2);
            assert_eq!(tp2.expert_swap_boundary, expected);
            assert_eq!(tp2.expert_prefill_on_card, ExpertPrefillOnCard::None);

            let tp2_prefill_all = resolve_for_checkpoint_view(
                &parse(&[
                    "--host-cache-bytes", "0", "--expert-swap-boundary", mode,
                    "--expert-prefill-on-card", "all", "--mtp", "0",
                    "--split-device", "1",
                ]),
                &cfg,
                &view,
                true,
                2,
                &slots_backend,
            )
            .unwrap();
            assert_eq!(tp2_prefill_all.devices.len(), 2);
            assert_eq!(tp2_prefill_all.expert_swap_boundary, expected);
            assert_eq!(tp2_prefill_all.expert_prefill_on_card, ExpertPrefillOnCard::All);

            let no_sparks = resolve_for_checkpoint_view(
                &parse(&["--host-cache-bytes", "0", "--expert-swap-boundary", mode, "--mtp", "0"]),
                &cfg,
                &view,
                true,
                0,
                &slots_backend,
            );
            assert!(matches!(no_sparks, Err(OptionError::ExpertSwapBoundary(_))));
        }

        // 6. `load_expert_static_ranking` parses valid JSON and refuses both repeated identical
        //    JSON keys (`"3"` twice) and numerically duplicate keys (`"3"` vs `"03"`).
        let ok_path = dir.path().join("ranking_ok.json");
        std::fs::write(&ok_path, r#"{"3": [2, 1, 0], "5": [0, 3]}"#).unwrap();
        let ok_args = parse(&[
            "--host-cache-bytes", "0",
            "--expert-swap-boundary", "static",
            "--expert-static-ranking-json", ok_path.to_str().unwrap(),
        ]);
        let parsed = ok_args.load_expert_static_ranking().unwrap().unwrap();
        assert_eq!(parsed.get(&3), Some(&vec![2, 1, 0]));
        assert_eq!(parsed.get(&5), Some(&vec![0, 3]));

        let identical_dup_path = dir.path().join("ranking_dup_identical.json");
        std::fs::write(&identical_dup_path, r#"{"3": [0, 1], "3": [1, 0]}"#).unwrap();
        let identical_dup_args = parse(&[
            "--host-cache-bytes", "0",
            "--expert-swap-boundary", "static",
            "--expert-static-ranking-json", identical_dup_path.to_str().unwrap(),
        ]);
        let identical_dup_err = identical_dup_args
            .load_expert_static_ranking()
            .unwrap_err()
            .to_string();
        assert!(
            identical_dup_err.contains("duplicate numeric sublayer id 3")
                && identical_dup_err.contains(r#"key "3""#),
            "{identical_dup_err}"
        );

        let dup_path = dir.path().join("ranking_dup.json");
        std::fs::write(&dup_path, r#"{"3": [0, 1], "03": [1, 0]}"#).unwrap();
        let dup_args = parse(&[
            "--host-cache-bytes", "0",
            "--expert-swap-boundary", "static",
            "--expert-static-ranking-json", dup_path.to_str().unwrap(),
        ]);
        let dup_err = dup_args.load_expert_static_ranking().unwrap_err().to_string();
        assert!(
            dup_err.contains("duplicate numeric sublayer id 3")
                && dup_err.contains(r#"key "03""#),
            "{dup_err}"
        );

        let invalid_key_path = dir.path().join("ranking_bad_key.json");
        std::fs::write(&invalid_key_path, r#"{"not-a-layer": [0, 1]}"#).unwrap();
        let invalid_key_args = parse(&[
            "--host-cache-bytes", "0",
            "--expert-swap-boundary", "static",
            "--expert-static-ranking-json", invalid_key_path.to_str().unwrap(),
        ]);
        let invalid_key_err = invalid_key_args
            .load_expert_static_ranking()
            .unwrap_err()
            .to_string();
        assert!(
            invalid_key_err.contains(r#"invalid sublayer key "not-a-layer""#),
            "{invalid_key_err}"
        );
    }

    #[test]
    fn ragged_real_package_options_and_fail_closed_guards() {
        use cuteafd_loader_io::formats::exl3_storage::{
            Exl3Codebook, FITQ_FQ1P25, FITQ_Q3K2P5, FITQ_Q3K4P5,
        };
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            tiny_params_json, write_real_package_ragged_nemochonk_snapshot,
        };

        let mut tiny_with_vision = tiny_params_json();
        tiny_with_vision["vision_encoder"] = serde_json::json!({
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 512,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 256,
            "num_channels": 3,
            "image_size": 56,
            "max_image_size": 56,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        });
        let dir = tempfile::tempdir().unwrap();
        let cfg = write_real_package_ragged_nemochonk_snapshot(
            dir.path(),
            &tiny_with_vision,
            &|_sub_opt, e, full_blocks| if e % 2 == 0 { full_blocks - 1 } else { full_blocks },
            true,
            true,
            true,
            &|_| {},
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let routed = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: vec![FITQ_FQ1P25, FITQ_Q3K2P5, FITQ_Q3K4P5],
        };

        // 1. `--mtp 0 --vision off` and `--mtp 0 --vision auto` succeed with an fq6 tower.
        for (vis_flag, mode) in [("off", MediaMode::Off), ("auto", MediaMode::Auto)] {
            let resolved = resolve_for_checkpoint_view(
                &parse(&["--host-cache-bytes", "0", "--mtp", "0", "--vision", vis_flag]),
                &cfg,
                &view,
                true,
                0,
                &routed,
            )
            .unwrap_or_else(|e| panic!("--mtp 0 --vision {vis_flag}: {e}"));
            assert_eq!(resolved.mtp, 0);
            assert_eq!(resolved.vision, mode);
        }

        // 2. Explicit `--vision rtx` (#1616) and `--vision spark` with Sparks (#1615) both resolve;
        //    `--vision spark` without Sparks still fails closed.
        let flags = |vision| parse(&["--host-cache-bytes", "0", "--mtp", "0", "--vision", vision]);
        let on_card = resolve_for_checkpoint_view(&flags("rtx"), &cfg, &view, true, 0, &routed)
            .unwrap_or_else(|e| panic!("--mtp 0 --vision rtx: {e}"));
        assert_eq!(on_card.vision, MediaMode::Rtx(None));
        let on_spark = resolve_for_checkpoint_view(&flags("spark"), &cfg, &view, true, 2, &routed)
            .unwrap_or_else(|e| panic!("--mtp 0 --vision spark (2 sparks): {e}"));
        assert_eq!(on_spark.vision, MediaMode::Spark(None));
        let err = resolve_for_checkpoint_view(&flags("spark"), &cfg, &view, true, 0, &routed).unwrap_err();
        assert!(matches!(err, OptionError::VisionPlacement(_)), "got {err:?}");

        // 3. Omitted `--mtp` defaults to MTP on (`3`) and explicit `--mtp 1|2|3` resolves cleanly
        //    even when `mtp_layers.0` quantizes `indexer.wk` / `routed_expert_down_proj` (#1629).
        for vis_flag in ["off", "auto"] {
            let omitted = resolve_for_checkpoint_view(
                &parse(&["--host-cache-bytes", "0", "--vision", vis_flag]),
                &cfg,
                &view,
                true,
                0,
                &routed,
            )
            .unwrap_or_else(|e| panic!("omitted --mtp with --vision {vis_flag} must succeed: {e}"));
            assert_eq!(omitted.mtp, 3);
            assert_eq!(omitted.vision == MediaMode::Off, vis_flag == "off");
        }
        for depth in [1usize, 2, 3] {
            let depth_s = depth.to_string();
            let resolved = resolve_for_checkpoint_view(
                &parse(&["--host-cache-bytes", "0", "--vision", "off", "--mtp", &depth_s]),
                &cfg,
                &view,
                true,
                0,
                &routed,
            )
            .unwrap_or_else(|e| panic!("explicit --mtp {depth} must succeed: {e}"));
            assert_eq!(resolved.mtp, depth);
        }

        // 4. `EXPERT_SWAP_BOUNDARY=static|on` pages the full-width layers of a ragged checkpoint on 1 card (#1646),
        //    and fails closed on 2 coordinator cards until 2xRTX ragged paging is implemented (#1657).
        for mode in ["static", "on"] {
            let flags = ["--host-cache-bytes", "0", "--mtp", "0", "--vision", "off", "--expert-swap-boundary", mode];
            let resolved = resolve_for_checkpoint_view(&parse(&flags), &cfg, &view, true, 2, &routed)
                .unwrap_or_else(|e| panic!("--expert-swap-boundary {mode}: {e}"));
            assert_eq!(resolved.expert_swap_boundary.to_string(), mode);

            let tp2_flags = [
                "--host-cache-bytes", "0", "--mtp", "0", "--vision", "off",
                "--split-device", "1", "--expert-swap-boundary", mode,
            ];
            let err = resolve_for_checkpoint_view(&parse(&tp2_flags), &cfg, &view, true, 2, &routed)
                .unwrap_err();
            assert!(
                matches!(err, OptionError::ExpertSwapBoundary(ref m) if m.contains("2 coordinator GPUs") && m.contains("ragged")),
                "expected 2-card ragged ExpertSwapBoundary refusal for {mode}, got {err:?}"
            );
        }

        // 5. Mixed Spark and RTX placement stays available with MTP and swap off.
        let spark = resolve_for_checkpoint_view(
            &parse(&["--host-cache-bytes", "0", "--mtp", "0", "--vision", "off"]),
            &cfg,
            &view,
            true,
            2,
            &routed,
        )
        .unwrap();
        assert_eq!(spark.mtp, 0);
    }
}
