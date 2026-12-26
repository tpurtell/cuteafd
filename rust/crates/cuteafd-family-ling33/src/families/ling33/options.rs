//! What a launch of Ling-3.3-flash can be told. The server and the golden check take the same options.
use super::prefix;
use crate::shared::{
    prefill_packing::PackingMode,
    prefix::{budget::HostBudget, PrefixArgs},
    token_io::{EmbedPlacement, TokenIoArgs},
    vision::still,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_ling33::{families::ling33::{cache::KdaState, launch, routed}, plan::ID};
use cuteafd_loader_placement::{
    placement::{attention, executor_modes, Onboard, OnboardSetting},
    plan::{fitq_decode, fitq_prefill},
    serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides, PrefillPlan},
};
use cuteafd_loader_plan::plan::{decode_rows::{DecodeRowsRequest, DecodeRowsSetting}, resolve_decode_rows, MediaMode};
use std::{net::SocketAddr, path::PathBuf};

/// `MLA_KV_CACHE` as the server and `cuteafd plan` both read it. BMS pages have open-page seals and tails of their own,
/// which no part of this engine keeps yet, so they are refused here and not at the first sealed page.
pub fn mla_kv_cache(layout: MlaKvLayout) -> Result<MlaKvLayout, String> {
    if layout.is_bms() {
        return Err(format!("Ling-3.3-flash has no BMS pages yet (#1399): MLA_KV_CACHE={layout} is refused; use fp8, bf16, i8, i8:i8, i4 or i4:i8"));
    }
    Ok(layout)
}

fn parse_mla_kv_cache(raw: &str) -> Result<MlaKvLayout, String> {
    mla_kv_cache(MlaKvLayout::parse_with_bms(raw).map_err(|error| error.to_string())?)
}

fn parse_kda_state(raw: &str) -> Result<KdaState, String> {
    match raw {
        "f32" | "fp32" => Ok(KdaState::F32),
        "bf16" => Ok(KdaState::Bf16),
        other => Err(format!("KDA_STATE must be f32 or bf16, not {other}")),
    }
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
    /// The second RTX card. The cards then share the KDA heads and the MLPs, and take the MLA layers by turns.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// `auto` is `layers` on two cards, the only placement there.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto")]
    pub attention_placement: String,
    /// The 1, 2 or 4 Sparks that hold the experts the cards have no room for (HOST:PORT,...).
    #[arg(long, value_delimiter = ',')]
    pub peers: Vec<SocketAddr>,
    /// Served context: `auto` fits the pool, a number pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// KV tokens shared by all requests (default: what the plan finds room for).
    #[arg(long)]
    pub pool_tokens: Option<u64>,
    /// `MLA_KV_CACHE`: how the KV records of the MLA layers are stored.
    #[arg(long, default_value = "fp8", value_parser = parse_mla_kv_cache)]
    pub mla_kv_cache: MlaKvLayout,
    /// `KDA_STATE`: the recurrent state of the KDA layers, `f32` or `bf16`.
    #[arg(long, default_value = "f32", value_parser = parse_kda_state)]
    pub kda_state: KdaState,
    /// `EXL3_PREFILL`. `auto` is INT8. Only the dense core can run at 16 bits (`core:exact`).
    #[arg(long, env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub exl3_prefill: fitq_prefill::Request,
    /// `EXL3_DECODE`. `auto` is INT8. Only the dense core can run at 16 bits (`core:exact,rtx:int8`).
    #[arg(long, env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub exl3_decode: fitq_decode::Request,
    /// Expert layers on the cards: `auto`, a number, or `all`.
    #[arg(long, env = "RTX_EXPERT_LAYERS", default_value = "auto")]
    pub rtx_expert_layers: OnboardSetting,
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
    /// What `--decode-graphs` comes to, once [`Self::check`] has settled it.
    #[arg(skip)]
    pub decode_graphs: bool,
    /// Counts which experts the rows are routed to; `--expert-usage=false` turns that off.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    /// What the console and `/v1/stats` read the counters from.
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// Snapshot of the dSpark drafter.
    #[arg(long)]
    pub draft: Option<PathBuf>,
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
        self.decode_graphs = match self.graphs {
            Graphs::False => false,
            Graphs::Auto => !self.mla_kv_cache.is_bms(),
            Graphs::True => true,
        };
        launch::check_decode_graphs(self.mla_kv_cache, self.decode_graphs)?;
        ensure!(self.token_io.embed_placement == EmbedPlacement::Gpu,
            "Ling-3.3 keeps its embedding on the first card; use --embedding-placement gpu");
        // Nothing drafts or encodes images yet, so the plan must not hold room for either.
        ensure!(self.draft.is_none(), "--draft: serve-ling33 runs without a drafter until Ling-3.3-flash-dspark is built in; leave it out");
        ensure!(matches!(self.media.vision, MediaMode::Auto | MediaMode::Off),
            "--vision: serve-ling33 serves text until its vision tower is built in; set it to off or auto");
        if self.media.vision == MediaMode::Auto {
            tracing::info!("Ling-3.3's vision tower is not wired into this server yet (#1401): VISION=auto serves text only, and requests with images are refused");
        }
        // The plan and the cache count with the same number of snapshots.
        prefix::check_partial(&self.prefix)?;
        self.prefix.resolve_entries(self.max_sequences);
        self.media.vision = MediaMode::Off;
        self.resolved_decode_rows()?;
        Ok(())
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
        // The tower is not built in yet and takes no memory in the plan. The cache keeps the snapshots of 16 requests.
        assert_eq!((args.media.vision, args.prefix.prefix_cache_entries), (MediaMode::Off, cuteafd_core::concurrency::prefix_entries(16) as usize));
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

    #[test]
    fn what_ling33_cannot_run_is_refused_by_name() {
        for (flags, message) in [
            (&["--draft", "/d"][..], "--draft"),
            (&["--vision", "rtx"], "--vision"),
            (&["--vision", "spark:0"], "--vision"),
            (&["--prefix-partial", "on"], "--prefix-partial on: a Ling-3.3-flash request can only go on where a snapshot has its recurrent states"),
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

    /// Every record without BMS pages is taken; the two with them name the ticket they wait for.
    #[test]
    fn bms_pages_are_refused_by_name() -> Result<()> {
        for value in ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"] {
            assert_eq!(parsed(&["--mla-kv-cache", value])?.mla_kv_cache.label(), value);
        }
        for value in ["i4m", "i4m:i8"] {
            let error = parsed(&["--mla-kv-cache", value]).err().unwrap_or_else(|| panic!("{value} was accepted")).to_string();
            assert!(error.contains(&format!("MLA_KV_CACHE={value} is refused")) && error.contains("#1399"), "{error}");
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
