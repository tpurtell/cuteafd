//! What a launch of Ling-3.3-flash can be told. The server and the golden check take the same options.
use super::prefix;
use crate::shared::{
    prefill_packing::PackingMode,
    prefix::{budget::HostBudget, PrefixArgs},
    token_io::{EmbedPlacement, TokenIoArgs},
    vision::still,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_cache::ExpertPrefillOnCard, MlaKvLayout};
use cuteafd_loader_ling33::{families::ling33::{cache::{self, KdaState}, launch, routed}, plan::ID};
use cuteafd_loader_placement::{
    placement::{attention, executor_modes, Onboard, OnboardSetting},
    plan::{fitq_decode, fitq_prefill},
    serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides, PrefillPlan},
};
use cuteafd_loader_plan::{formats::ling33_dspark::validate_ling33_dspark_kv_layout, plan::{decode_rows::{DecodeRowsRequest, DecodeRowsSetting}, resolve_decode_rows}};
use std::{net::SocketAddr, path::PathBuf};

fn parse_draft_kv(raw: &str) -> Result<MlaKvLayout, String> {
    raw.parse::<MlaKvLayout>().ok().filter(|&rings| validate_ling33_dspark_kv_layout(rings).is_ok())
        .ok_or_else(|| format!("DRAFT_KV_CACHE must be fp8, bf16 or i8, not {raw}"))
}

fn parse_kda_state(raw: &str) -> Result<KdaState, String> {
    match raw {
        "f32" | "fp32" => Ok(KdaState::F32),
        "bf16" => Ok(KdaState::Bf16),
        other => Err(format!("KDA_STATE must be f32 or bf16, not {other}")),
    }
}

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
    /// Snapshot of a FITQ 2.0 package of Ling-3.3-flash.
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    /// The programs of the build; the experts' programs lie beside it.
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// The second RTX card. The cards then share the KDA heads and the MLPs, and each MLA layer is whole on one of them.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// `auto` is `layers` on two cards, the only placement there.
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
    /// `MLA_KV_CACHE`: how the KV records of the MLA layers are stored.
    #[arg(long, default_value = "fp8", value_parser = MlaKvLayout::parse_with_bms)]
    pub mla_kv_cache: MlaKvLayout,
    /// `KDA_STATE`: the recurrent state of the KDA layers, `f32` or `bf16`.
    #[arg(long, default_value = "f32", value_parser = parse_kda_state)]
    pub kda_state: KdaState,
    /// `EXL3_PREFILL`. `auto` is INT8. `exact` is 16 bits, `core:exact` only in the dense core.
    #[arg(long, env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub exl3_prefill: fitq_prefill::Request,
    /// `EXL3_DECODE`. `auto` is INT8. `exact` is 16 bits, `core:exact,rtx:int8` only in the dense core.
    #[arg(long, env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub exl3_decode: fitq_decode::Request,
    /// Expert layers on the cards: `auto`, a number, or `all`.
    #[arg(long, env = "RTX_EXPERT_LAYERS", default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
    /// Partial-layer expert cache swap boundary (`#1520` / `#1570`): `off` (default, v10 whole-layer
    /// placement), `static` (balanced static partial startup fill across non-pinned remote layers,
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
    /// Runs decode steps as CUDA graphs. Off until a run on the cards has shown what they gain. `auto` turns them on where the
    /// KV records have programs for row buckets.
    #[arg(long = "decode-graphs", value_enum, default_value_t)]
    pub graphs: Graphs,
    /// [`Self::records_graphs`], once [`Self::check`] has settled it.
    #[arg(skip)]
    pub decode_graphs: bool,
    /// Counts which experts the rows are routed to; `--expert-usage=false` turns that off.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    /// What the console and `/v1/stats` read the counters from.
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// Snapshot of the dSpark drafter. Without it the launch has no drafter and nothing of one.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// `DRAFT_KV_CACHE`: how the drafter keeps its rings, `fp8`, `bf16` or `i8`, whatever the target's records are.
    #[arg(long, default_value = "fp8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: MlaKvLayout,
    #[command(flatten)]
    pub media: still::Options,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub token_io: TokenIoArgs,
}

/// `--decode-graphs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Graphs {
    #[default]
    False,
    Auto,
    True,
}

impl EngineArgs {
    pub fn devices(&self) -> Vec<i32> { std::iter::once(self.device).chain(self.split_device).collect() }

    /// Whether `--decode-graphs` comes to graphs with the KV records of this launch.
    pub fn records_graphs(&self) -> bool {
        match self.graphs {
            Graphs::False => false,
            Graphs::Auto => !self.mla_kv_cache.is_bms(),
            Graphs::True => true,
        }
    }

    /// Refuses what no package and no machine could make possible, and settles the options that depend on others.
    pub fn check(&mut self) -> Result<()> {
        let gpus = self.devices().len();
        ensure!(self.device >= 0 && self.split_device.is_none_or(|second| second >= 0 && second != self.device),
            "--split-device must name another card than --device");
        cuteafd_core::concurrency::validate(ID, self.max_sequences as u64)?;
        let requested = attention::parse(&self.attention_placement).map_err(anyhow::Error::msg)?;
        let placed = executor_modes::LING33.check_attention(requested, gpus, gpus == 2)?;
        ensure!(gpus == 1 || placed == executor_modes::LING33.attention, "Ling-3.3 on two cards gives each MLA layer to one of them \
            (ATTENTION_PLACEMENT=layers); it has no programs for {placed}");
        if self.expert_swap_boundary.is_enabled() {
            let mode = self.expert_swap_boundary;
            ensure!(
                self.split_device.is_none(),
                "Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} supports 1 coordinator GPU (drop --split-device)"
            );
            ensure!(
                !self.peers.is_empty(),
                "Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} requires Spark --peers (1 to 8 Sparks)"
            );
            routed::check_sparks(self.peers.len())?;
            ensure!(
                !matches!(self.rtx_expert_layers, OnboardSetting::All),
                "Ling-3.3 EXPERT_SWAP_BOUNDARY={mode} requires at least one Spark-backed remote layer (drop --rtx-expert-layers all)"
            );
        } else {
            ensure!(
                self.expert_static_budget_bytes.is_none() && self.expert_static_ranking_json.is_none()
                    && self.expert_prefill_on_card == ExpertPrefillOnCard::None,
                "--expert-static-budget-bytes, --expert-static-ranking-json and EXPERT_PREFILL_ON_CARD=all require EXPERT_SWAP_BOUNDARY=static or on"
            );
        }
        self.decode_graphs = self.records_graphs();
        launch::check_decode_graphs(self.mla_kv_cache, self.decode_graphs)?;
        ensure!(self.token_io.embed_placement == EmbedPlacement::Gpu,
            "Ling-3.3 keeps its embedding on the first card; use --embedding-placement gpu");
        // The plan and the cache count with the same number of snapshots.
        prefix::check_partial(&self.prefix)?;
        self.prefix.check_kv_tier(
            crate::shared::prefix::FamilyPrefixCapabilities::for_family("ling33"),
            "ling33",
            "Ling-3.3-flash",
        )?;
        let kv_tier = self.prefix.kv_tier.into_mode();
        if kv_tier.uses_spark() {
            ensure!(
                !self.peers.is_empty(),
                "Ling-3.3-flash KV_TIER={} requires at least one Spark peer (--peers) (#1521)",
                kv_tier.label()
            );
        }
        self.prefix.resolve_entries(self.max_sequences);
        cache::check_record(self.mla_kv_cache, self.resolved_decode_rows()?)
    }

    /// The rows of a decode step. Their limit counts the drafter's five tokens a request, as Ling-3.2 counts its own, so a
    /// launch keeps its rows when the drafter comes.
    pub fn resolved_decode_rows(&self) -> Result<usize> {
        Ok(resolve_decode_rows(ID, DecodeRowsRequest { requested: self.decode_rows.as_option(), concurrency: self.max_sequences as u64,
            decode_lanes: 1, rtx_gpus: self.devices().len(), draft_length: None })?.try_into()?)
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
        args: EngineArgs,
    }

    fn parsed(flags: &[&str]) -> Result<EngineArgs> {
        let line = ["serve-ling33", "--snapshot", "/s", "--native-lib", "/n.so"];
        Ok(Line::try_parse_from(line.iter().chain(flags))?.args)
    }

    fn checked(flags: &[&str]) -> Result<EngineArgs> {
        let mut args = parsed(flags)?;
        args.check()?;
        Ok(args)
    }

    #[test]
    fn a_plain_launch_takes_the_family_standard() -> Result<()> {
        let args = checked(&[])?;
        assert_eq!((args.max_sequences, args.resolved_decode_rows()?), (16, 64));
        assert_eq!((args.mla_kv_cache, args.kda_state), (MlaKvLayout::Fp8, KdaState::F32));
        // `auto` leaves INT8 or 16 bits to the resolver that every FITQ family shares.
        assert_eq!((args.exl3_decode, args.exl3_prefill), (fitq_decode::Request::AUTO, "auto".parse().map_err(anyhow::Error::msg)?));
        assert!(!args.decode_graphs && args.expert_usage && args.prefill_span_rows.is_none());
        use cuteafd_loader_plan::plan::MediaMode;
        assert_eq!((args.media.vision, args.prefix.prefix_cache_entries), (MediaMode::Auto, cuteafd_core::concurrency::prefix_entries(16) as usize));
        Ok(())
    }

    #[test]
    fn graphs_are_off_until_asked_for() -> Result<()> {
        for (flags, on) in [(&[][..], false), (&["--decode-graphs", "false"], false), (&["--decode-graphs", "auto"], true), (&["--decode-graphs", "true"], true)] {
            assert_eq!(checked(flags)?.decode_graphs, on, "{flags:?}");
        }
        Ok(())
    }

    #[test]
    fn the_widest_supported_launch_is_accepted() -> Result<()> {
        let args = checked(&["--max-sequences", "64", "--decode-rows", "128", "--kda-state", "bf16", "--mla-kv-cache", "i8", "--split-device", "1",
            "--peers", "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441", "--prefill-span-rows", "4096", "--prefill-waves", "2"])?;
        assert_eq!((args.max_sequences, args.resolved_decode_rows()?, args.kda_state, args.devices()), (64, 128, KdaState::Bf16, vec![0, 1]));
        assert_eq!((args.prefill_span_rows, args.prefill_waves, args.peers.len()), (Some(4096), Some(2), 4));
        assert_eq!(parsed(&["--kda-state", "fp32"])?.kda_state, KdaState::F32);
        Ok(())
    }

    /// A launch drafts only if it names a drafter. Its rings have formats of their own.
    #[test]
    fn a_drafter_is_asked_for_by_name() -> Result<()> {
        assert!(checked(&[])?.draft.is_none());
        let args = checked(&["--draft", "/d", "--mla-kv-cache", "i4m"])?;
        assert_eq!((args.draft.as_deref(), args.draft_kv_cache), (Some(std::path::Path::new("/d")), MlaKvLayout::Fp8));
        for rings in ["bf16", "i8"] { assert_eq!(parsed(&["--draft-kv-cache", rings])?.draft_kv_cache.label(), rings); }
        for rings in ["i4", "i4m", "f32"] {
            assert!(parsed(&["--draft-kv-cache", rings]).unwrap_err().to_string().contains("fp8, bf16 or i8"), "{rings}");
        }
        Ok(())
    }

    #[test]
    fn what_ling33_cannot_run_is_refused_by_name() {
        for (flags, message) in [
            (&["--prefix-partial", "on"][..], "--prefix-partial on: a Ling-3.3-flash request can only go on where a snapshot has its recurrent states"),
            (&["--max-sequences", "65"], "requested concurrency 65"),
            (&["--max-sequences", "0"], "requested concurrency 0"),
            (&["--max-sequences", "64", "--decode-rows", "129"], "cover up to 128 rows"),
            // 16 requests with five drafts each never fill more than 96 rows.
            (&["--decode-rows", "128"], "exceeds boot verify demand 96"),
            (&["--split-device", "0"], "--split-device"),
            (&["--split-device", "1", "--attention-placement", "context"], "cannot run attention placement context"),
            (&["--attention-placement", "layers"], "requires two coordinator GPUs"),
            (&["--embedding-placement", "host"], "--embedding-placement gpu"),
            (&["--decode-graphs", "on"], "--decode-graphs"),
        ] {
            let error = checked(flags).err().unwrap_or_else(|| panic!("{flags:?} was accepted"));
            assert!(format!("{error:#}").contains(message), "{flags:?}: {error:#}");
        }
    }

    /// Every record is taken, FP8 without being asked for. BMS pages come with 64 decode rows at most, one unit at a time and
    /// no graphs, which `auto` settles.
    #[test]
    fn bms_pages_are_taken_with_what_their_programs_can_do() -> Result<()> {
        assert_eq!(parsed(&[])?.mla_kv_cache, MlaKvLayout::Fp8);
        for value in ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"] {
            let args = parsed(&["--mla-kv-cache", value, "--decode-graphs", "auto"])?;
            assert_eq!((args.mla_kv_cache.label(), args.records_graphs()), (value, !value.starts_with("i4m")));
        }
        for value in ["i4mr", "i8:i4m"] { assert!(parsed(&["--mla-kv-cache", value]).is_err(), "{value}"); }
        for value in ["i4m", "i4m:i8"] {
            assert_eq!(parsed(&["--mla-kv-cache", value])?.prefill(0)?.waves, 1);
            for (flags, message) in [(&["--prefill-waves", "2"][..], "PREFILL_WAVES=1"), (&["--decode-graphs", "true"], "DECODE_GRAPHS=off"),
                (&["--decode-rows", "128", "--max-sequences", "64"], "DECODE_ROWS 128")] {
                let refused = (|| {
                    let mut args = parsed(&[&["--mla-kv-cache", value], flags].concat())?;
                    args.check()?;
                    args.prefill(0)?;
                    args.resolved_decode_rows()
                })();
                let error = format!("{:#}", refused.err().with_context(|| format!("{value} with {flags:?} was accepted"))?);
                assert!(error.contains(message), "{value} with {flags:?}: {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn options_of_other_families_are_no_options_here() {
        for flags in [&["--mtp", "2"][..], &["--kda-state", "bf16-tile"], &["--draft-fp8", "true"], &["--prefill-waves", "5"]] {
            assert!(parsed(flags).is_err(), "{flags:?}");
        }
    }

    #[test]
    fn all_expert_layers_on_the_cards_need_no_sparks() -> Result<()> {
        let args = parsed(&["--rtx-expert-layers", "all", "--peers", "192.0.2.1:19441,192.0.2.2:19441"])?;
        assert_eq!(args.onboard(68), (Onboard::Layers(68), 0));
        assert_eq!(parsed(&["--peers", "192.0.2.1:19441,192.0.2.2:19441"])?.onboard(68), (Onboard::Auto, 2));
        Ok(())
    }
}
