//! What a launch of GLM-5.4 can be told. The server and the golden check take the same options.
use super::prefix;
use crate::shared::{
    prefill_packing::PackingMode,
    prefix::{budget::HostBudget, PrefixArgs},
    token_io::{EmbedPlacement, TokenIoArgs},
    vision::still,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_cache::ExpertPrefillOnCard, MlaKvLayout, WindowedPlaneKvLayout};
use cuteafd_loader_glm54::{families::glm54::{draft, launch, routed}, plan::ID};
use cuteafd_loader_placement::{
    placement::{attention, executor_modes, Onboard, OnboardSetting},
    plan::{fitq_decode, fitq_prefill},
    serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides, PrefillPlan},
};
use cuteafd_loader_plan::{draft_representation, plan::{decode_rows::{DecodeRowsRequest, DecodeRowsSetting}, resolve_decode_rows}};
use std::{net::SocketAddr, path::PathBuf};

fn parse_expert_swap_boundary(
    text: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    text.parse()
        .map_err(|err: cuteafd_core::expert_cache::ExpertSwapBoundaryError| err.to_string())
}

#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    /// Snapshot of a FITQ 2.0 package of GLM-5.4.
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    /// The programs of the build; the experts' programs lie beside it.
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// The second RTX card. Each card then holds every other page of the context.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// `auto` is `context` on two cards, the only placement there.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto")]
    pub attention_placement: String,
    /// The 1 to 8 Sparks that hold the experts the cards have no room for (HOST:PORT,...).
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// Served context: `auto` fits the pool, a number pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// KV tokens shared by all requests (default: what the plan finds room for).
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// `MLA_KV_CACHE`: how the KV records are stored.
    #[arg(long, default_value = "fp8", value_parser = MlaKvLayout::parse_with_bms)]
    pub mla_kv_cache: MlaKvLayout,
    /// `EXL3_PREFILL`. `auto` is INT8. Only the dense core can run at 16 bits (`core:exact`).
    #[arg(long, env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub exl3_prefill: fitq_prefill::Request,
    /// `EXL3_DECODE`. `auto` is INT8. Only the dense core can run at 16 bits (`core:exact,rtx:int8`).
    #[arg(long, env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub exl3_decode: fitq_decode::Request,
    /// Expert layers on the cards: `auto`, a number, or `all`.
    #[arg(long, env = "RTX_EXPERT_LAYERS", default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
    /// Partial-layer expert cache swap boundary (`#1520` / `#1567`): `off` (default, v10 whole-layer
    /// placement), `static` (balanced static partial startup fill prioritizing looped layers,
    /// overlapped with masked Spark decode waves; see `EXPERT_PREFILL_ON_CARD` for prefill), or `on`
    /// (step-boundary lossless online expert swapping over `#1518` pull with Option C3 pinned-map
    /// speculative drafting). Unknown values fail closed.
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_expert_swap_boundary)]
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// A test switch: who computes an expert of a partially cached layer in prefill when card and Sparks hold it: `none`
    /// (the Sparks) or `all` (the card). Needs `EXPERT_SWAP_BOUNDARY=static` or `on`.
    #[arg(long, env = "EXPERT_PREFILL_ON_CARD", default_value = "none", value_parser = |text: &str| text.parse::<ExpertPrefillOnCard>())]
    pub expert_prefill_on_card: ExpertPrefillOnCard,
    /// Diagnostic test-only byte cap on the `EXPERT_SWAP_BOUNDARY=static|on` partial expert cache arena.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_BUDGET_BYTES")]
    pub expert_static_budget_bytes: Option<u64>,
    /// Diagnostic test-only JSON map (`{"<layer_id>": [<expert_id>, ...]}`) supplying a per-layer
    /// expert preference permutation for `EXPERT_SWAP_BOUNDARY=static|on`.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_RANKING_JSON")]
    pub expert_static_ranking_json: Option<PathBuf>,
    /// Where `EXPERT_SWAP_BOUNDARY=on` saves the experts' decode use; from the server's `--usage-dir`.
    #[arg(skip)]
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
    /// Requests that decode at once.
    #[arg(long, default_value_t = 16)]
    pub max_sequences: usize,
    #[arg(long, default_value = "auto")]
    pub decode_rows: DecodeRowsSetting,
    #[arg(long)]
    pub prefill_rows: Option<u64>,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub prefill_waves: Option<u8>,
    #[arg(long)]
    pub prefill_span_rows: Option<u64>,
    #[arg(long, value_enum, default_value_t)]
    pub prefill_packing: PackingMode,
    /// Runs decode steps as CUDA graphs. Off until a run with real weights has shown what they gain.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Counts which experts the rows are routed to; `--expert-usage=false` turns that off.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    /// What the console and `/v1/stats` read the counters from.
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// Native NextN proposal limit for private checkpoint qualification.
    #[cfg(feature = "dev-glm54-mtp")]
    #[arg(long, hide = true, conflicts_with = "draft")]
    native_mtp_depth: Option<usize>,
    /// Snapshot of the DFlash2 drafter.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Requests that draft in one batch.
    #[arg(long, default_value_t = draft_representation::DEFAULT_DRAFT_SEQUENCES,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub draft_sequences: usize,
    #[arg(long)]
    pub draft_context_slots: Option<usize>,
    /// The drafter's matrices in FP8 (default), or as the checkpoint has them.
    #[arg(long, action = clap::ArgAction::Set)]
    pub draft_fp8: Option<bool>,
    #[arg(long, default_value = "fp8")]
    pub draft_kv_cache: WindowedPlaneKvLayout,
    #[command(flatten)]
    pub media: still::Options,
    /// Physical Spark ranks in the deployment's vision peer order.
    #[arg(long, value_delimiter = ',', hide = true)]
    pub vision_peer_ranks: Vec<usize>,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub token_io: TokenIoArgs,
}

impl EngineArgs {
    pub fn devices(&self) -> Vec<i32> { std::iter::once(self.device).chain(self.split_device).collect() }

    /// Refuses what no package and no machine could make possible, and settles the options that depend on others.
    pub fn check(&mut self) -> Result<()> {
        let gpus = self.devices().len();
        ensure!(self.device >= 0 && self.split_device.is_none_or(|second| second >= 0 && second != self.device),
            "--split-device must name another card than --device");
        cuteafd_core::concurrency::validate(ID, self.max_sequences as u64)?;
        if self.draft.is_some() {
            draft::resolve_context_slots(self.draft_sequences, self.max_sequences, self.draft_context_slots)?;
        }
        let requested = attention::parse(&self.attention_placement).map_err(anyhow::Error::msg)?;
        let placed = executor_modes::GLM54.check_attention(requested, gpus, gpus == 2)?;
        ensure!(gpus == 1 || placed == executor_modes::GLM54.attention, "GLM-5.4 on two cards splits the context \
            (ATTENTION_PLACEMENT=context); it has no programs for {placed}");
        routed::check_sparks(self.peers.len())?;
        if self.expert_swap_boundary.is_enabled() {
            let mode = self.expert_swap_boundary;
            ensure!(
                self.split_device.is_none(),
                "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} supports 1 coordinator GPU (drop --split-device)"
            );
            ensure!(
                !self.peers.is_empty(),
                "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} requires Spark --peers ({} to {} Sparks)",
                routed::SPARK_WORLDS[0],
                routed::SPARK_WORLDS[routed::SPARK_WORLDS.len() - 1]
            );
            ensure!(
                !matches!(self.rtx_expert_layers, OnboardSetting::All),
                "GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (drop --rtx-expert-layers all)"
            );
            if mode.is_online() {
                routed::check_online_swap_sparks(self.peers.len())?;
            }
        } else {
            ensure!(
                self.expert_static_budget_bytes.is_none() && self.expert_static_ranking_json.is_none()
                    && self.expert_prefill_on_card == ExpertPrefillOnCard::None,
                "--expert-static-budget-bytes, --expert-static-ranking-json and EXPERT_PREFILL_ON_CARD=all require EXPERT_SWAP_BOUNDARY=static or on"
            );
        }
        launch::check_decode_graphs(self.mla_kv_cache, self.decode_graphs)?;
        ensure!(self.token_io.embed_placement == EmbedPlacement::Gpu,
            "GLM-5.4 keeps its embedding on the first card; use --embedding-placement gpu");
        prefix::check_partial(&self.prefix)?;
        self.prefix.check_kv_tier(
            crate::shared::prefix::FamilyPrefixCapabilities::for_family(ID),
            ID,
            "GLM-5.4",
        )?;
        if self.prefix.kv_tier.into_mode().uses_spark() {
            ensure!(
                !self.peers.is_empty(),
                "GLM-5.4 KV_TIER={} requires connected Spark peers (--peers ...; #1521)",
                self.prefix.kv_tier.into_mode().label()
            );
        }
        self.resolved_decode_rows()?;
        self.prefix.resolve_entries(self.max_sequences);
        Ok(())
    }

    pub(super) fn native_depth(&self) -> Option<usize> {
        #[cfg(feature = "dev-glm54-mtp")]
        { self.native_mtp_depth }
        #[cfg(not(feature = "dev-glm54-mtp"))]
        { None }
    }

    pub fn resolved_decode_rows(&self) -> Result<usize> {
        let draft_length = match self.native_depth() {
            Some(depth) => Some(self.draft_length.effective(depth).try_into()?),
            None if self.draft.is_some() => self.draft_length.draft_length.map(u32::try_from).transpose()?,
            None => Some(0),
        };
        let rows = resolve_decode_rows(ID, DecodeRowsRequest { requested: self.decode_rows.as_option(), concurrency: self.max_sequences as u64,
            decode_lanes: 1, rtx_gpus: self.devices().len(), draft_length })?.try_into()?;
        if let Some(depth) = self.native_depth() {
            ensure!((1..rows).contains(&depth), "--native-mtp-depth must leave one anchor in {rows} decode rows");
        }
        Ok(rows)
    }

    /// The expert layers asked for on the cards out of `experts`, and the Sparks that hold the rest.
    pub fn onboard(&self, experts: usize) -> (Onboard, usize) {
        let onboard = self.rtx_expert_layers.resolve(experts);
        (onboard, if onboard == Onboard::Layers(experts) { 0 } else { self.peers.len() })
    }

    pub fn prefill(&self, sparks: usize) -> Result<PrefillPlan> {
        let waves = self.prefill_waves.map(u64::from);
        Ok(prefill_shape(sparks, launch::prefill_limits(self.mla_kv_cache, waves)?, PrefillOverrides { unit_rows: self.prefill_rows, waves, span_rows: self.prefill_span_rows, reserve_rows: None })?)
    }

    pub fn host_cache_bytes(&self) -> Option<u64> {
        match self.prefix.host_cache_bytes { HostBudget::Auto => None, HostBudget::Bytes(bytes) => Some(bytes) }
    }

    pub fn context_slots(&self) -> usize {
        draft_representation::serving_draft_context_slots(self.draft_sequences, self.max_sequences, self.draft_context_slots)
    }

    pub fn mark_budget(&self) -> Result<u64> {
        (self.prefix.prefix_cache_mark_mib as u64).checked_mul(1 << 20).context("--prefix-cache-mark-mib is too large")
    }

    /// Optional diagnostic per-layer expert preference permutation loaded from JSON when configured.
    pub fn load_expert_static_ranking(&self) -> Result<Option<std::collections::BTreeMap<usize, Vec<usize>>>> {
        self.expert_static_ranking_json
            .as_deref()
            .map(cuteafd_loader_placement::placement::expert_cache::load_expert_static_ranking)
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        engine: EngineArgs,
    }

    fn parse_and_check(extra: &[&str]) -> Result<EngineArgs> {
        let base = [
            "serve-glm54",
            "--snapshot",
            "/s",
            "--native-lib",
            "/n.so",
            "--peers",
            "192.0.2.1:19441,192.0.2.2:19441",
        ];
        let mut args = Line::try_parse_from(base.into_iter().chain(extra.iter().copied()))?.engine;
        args.check()?;
        Ok(args)
    }

    #[test]
    fn draft_context_slots_below_concurrency_is_refused_at_startup() {
        for (flags, slots, concurrency) in [
            (&["--draft", "/d", "--max-sequences", "16", "--draft-sequences", "8", "--draft-context-slots", "8"][..], "8", "16"),
            (&["--draft", "/d", "--max-sequences", "16", "--draft-sequences", "8", "--draft-context-slots", "15"][..], "15", "16"),
            (&["--draft", "/d", "--max-sequences", "32", "--draft-context-slots", "20"][..], "20", "32"),
            (&["--draft", "/d", "--max-sequences", "16", "--draft-context-slots", "0"][..], "0", "16"),
        ] {
            let err = parse_and_check(flags).expect_err(&format!("expected refusal for {flags:?}"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("DRAFT_CONTEXT_SLOTS")
                    && msg.contains("--draft-context-slots")
                    && msg.contains(slots)
                    && msg.contains(&format!("at least {concurrency}")),
                "{flags:?}: {msg}"
            );
        }
    }

    #[test]
    fn draft_context_slots_boundary_default_and_drafter_off_are_accepted() -> Result<()> {
        let eq16 = parse_and_check(&["--draft", "/d", "--max-sequences", "16", "--draft-context-slots", "16"])?;
        assert_eq!(eq16.context_slots(), 16);

        let eq32 = parse_and_check(&["--draft", "/d", "--max-sequences", "32", "--draft-context-slots", "32"])?;
        assert_eq!(eq32.context_slots(), 32);

        let default16 = parse_and_check(&["--draft", "/d", "--max-sequences", "16"])?;
        assert_eq!(default16.context_slots(), 20);

        let default32 = parse_and_check(&["--draft", "/d", "--max-sequences", "32"])?;
        assert_eq!(default32.context_slots(), 40);

        let default_wide_batch = parse_and_check(&["--draft", "/d", "--max-sequences", "16", "--draft-sequences", "24"])?;
        assert_eq!(default_wide_batch.context_slots(), 24);

        let drafter_off = parse_and_check(&["--max-sequences", "16", "--draft-context-slots", "8"])?;
        assert!(drafter_off.draft.is_none());
        Ok(())
    }
}

#[cfg(test)]
mod native_tests {
    use super::*;
    use super::super::fixture_tests::options;

    #[test]
    fn native_mtp_requires_a_private_build_and_explicit_depth() -> Result<()> {
        let parse = |args: &[&str]| options(["--native-lib", "none", "--snapshot", "/model", "--decode-rows", "32"]
            .into_iter().chain(args.iter().copied()).map(String::from));
        assert_eq!(parse(&[])?.native_depth(), None);
        let dflash = parse(&["--draft", "/drafter"])?;
        assert_eq!(dflash.native_depth(), None);
        assert!(dflash.draft.is_some());
        let native = parse(&["--native-mtp-depth", "4", "--draft-length", "2"]);
        if cfg!(feature = "dev-glm54-mtp") {
            let args = native?;
            assert_eq!(args.native_depth(), Some(4));
            assert_eq!(args.resolved_decode_rows()?, 32);
            assert_eq!(args.draft_length.effective(4), 2);
            assert!(parse(&["--native-mtp-depth", "0"]).is_err());
            assert!(parse(&["--native-mtp-depth", "32"]).is_err());
            assert!(parse(&["--native-mtp-depth", "4", "--draft", "/drafter"]).is_err());
        } else {
            assert!(native.unwrap_err().to_string().contains("--native-mtp-depth"));
        }
        Ok(())
    }
}
