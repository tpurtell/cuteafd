//! MiMo V2 (mimo_v2_flash) on the generic engine: weights, the coordinator
//! programs' layer chain, and the golden comparison command.
mod graph_sites;
pub mod admission;
pub mod bms;
pub mod dflash;
mod decode_inventory;
pub mod engine;
pub mod mtp;
mod packed_check;
mod media;
pub mod prefix;
pub mod serve;
mod serving_owners;
mod serve_failures;
pub mod weights;
mod head;
mod split;
mod teardown;
#[cfg(test)]
mod host_gate;
#[cfg(test)]
#[path = "coordinator_golden_tests.rs"]
mod coordinator_golden_tests;

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoPrefillOutput, families::mimo_v2::MimoV2Config};
use cuteafd_loader_mimo_v2::{families::mimo_v2::draft_representation::MimoDraftCapacity, families::mimo_v2::draft_representation::MimoDraftRepresentation};
use cuteafd_loader_mimo_v2::families::mimo_v2::projection::MimoProjectionRepresentation;
use cuteafd_loader_mimo_v2::{families::mimo_v2::weight_policy, families::mimo_v2::weight_policy::MimoDefaultPolicy};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use std::path::PathBuf;
use std::time::Instant;

/// What every MiMo command needs to stand up the engine.
#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    /// Count executed backbone expert routes by phase (disable with =false).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// Packed prefill arithmetic policy. Unset: unrestricted serving, exact --packed-check.
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// Decode lanes; MiMo runs one (`LaneSupport::One`; the planner reports why).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
    pub decode_lanes: u8,
    /// `DECODE_ROWS`: per-lane decode/verify row budget (`auto` = 64). It resolves through the
    /// shared planner contract, whose MiMo cap stays 64 until the `mimo*_m128` exports are
    /// hardware qualified; the boot capacity ([`engine::MimoDecodeCapacity`]) is `_m64` or `_m128`.
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// `DRAFT_KV_CACHE`: shared GQA drafter-ring storage (independent of weight precision).
    #[arg(long, default_value = "i8", value_parser = parse_draft_kv)]
    pub draft_kv_cache: cuteafd_core::WindowedPlaneKvLayout,
    /// Checkpoint snapshot (XiaomiMiMo/MiMo-V2-Flash).
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Already-loaded local media checkpoint owners, keyed by physical CUDA ordinal.
    #[arg(skip)]
    pub planner_media_weights: Option<(i32, cuteafd_loader_placement::placement::ResidentWeights)>,
    /// Split every layer's attention heads (and the dense MLP) over --device
    /// and this second GPU (MiMo V2.6 Pro: 64 query / 4 KV heads each, KV
    /// partitioned), one hidden all-reduce per layer over peer memory. Routed
    /// experts, the router, LM head and drafters stay on --device.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// Run only the first N layers (layer 0 is the only dense layer).
    #[arg(long)]
    pub layers: Option<usize>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// Tokens the full-attention record pool holds across sequences; 0 sizes
    /// it from what every GPU has left after weights, workspaces, graphs and
    /// the drafter (capacity admission), up to the common 2M-token target.
    #[arg(long, default_value_t = 0)]
    pub pool_tokens: usize,
    /// `GQA_KV_CACHE`: full-attention KV record format, i8 (signed bytes with an
    /// FP32 scale `amax / 127` per 32 dims of each head's key and value: 0.56x the
    /// bytes of BF16) or bf16.
    #[arg(long = "gqa-kv-cache", default_value = "i8", value_parser = parse_full_kv)]
    pub kv_cache: cuteafd_core::MimoServingKvLayout,
    /// `SWA_KV_CACHE`: sliding-attention and native-MTP ring format, independent of full KV.
    #[arg(long, default_value = "i8", value_parser = cuteafd_core::parse_single_kv::<cuteafd_core::MimoKvLayout>)]
    pub swa_kv_cache: cuteafd_core::MimoKvLayout,
    /// Sequences with a sliding-window ring (0 derives from concurrency).
    #[arg(long, default_value_t = 0)]
    pub rings: usize,
    #[arg(long, default_value_t = 0)]
    pub prefill_rows: usize,
    /// Rows one prefill call streams through its continuous units.
    #[arg(long, default_value_t = 16384)]
    pub prefill_span_rows: usize,
    /// Shared topology depth (zero selects the shared default).
    #[arg(long, default_value_t = 0)]
    pub prefill_waves: usize,
    /// Sanity cap for measured selected-module loading before admission.
    /// Modules belong to the measured baseline; this cap is not reserved storage.
    #[arg(long, default_value_t = 1024)]
    pub runtime_reserve_mib: usize,
    /// Spark ranks in TP order (HOST:PORT,...) serving the fp8 expert family, for MoE layers.
    #[arg(long, conflicts_with = "local_experts")]
    pub peers: Option<String>,
    /// Run the MoE layers' routed experts on this GPU (TP1 FP8 package; all
    /// resident layers' experts must fit: 6.4 GiB each).
    #[arg(long)]
    pub local_experts: bool,
    /// RTX expert prefix: auto reserves the KV pool first; all pins every
    /// routed-expert layer of the target model; N pins exactly N.
    #[arg(long, default_value = "auto")]
    pub onboard: cuteafd_loader_placement::placement::OnboardSetting,
    /// DFlash drafter: a directory with dflash_draft_model.safetensors, or a
    /// snapshot with one under dflash/ (MiMo V2.6 Pro); taps the target
    /// layers and drafts on this GPU.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Split DFlash attention and FFN over both RTX ranks (default on with --split-device and --draft).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,
    /// Native MTP drafter: run this many of the checkpoint's MTP stages
    /// (`model.mtp.layers.*`, 0 = off) after each next token.
    #[arg(long, default_value_t = 0)]
    pub mtp: usize,
    /// Maximum number of sequences in one draft batch. Context ring slots
    /// can be larger through --draft-context-slots.
    #[arg(long, default_value_t = cuteafd_loader_mimo_v2::families::mimo_v2::draft_representation::DEFAULT_DRAFT_SEQUENCES,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub draft_sequences: usize,
    /// Drafter context ring slots (default: --draft-sequences; serving also
    /// covers every target ring slot). Does not widen a draft batch.
    #[arg(long)]
    pub draft_context_slots: Option<usize>,
    /// Default resident-weight policy: the qualified V2.6 Pro checkpoint uses
    /// its measured single-copy FP8 head/O/embedded drafter. checkpoint keeps
    /// source formats. Explicit per-weight options take precedence.
    #[arg(long, value_enum, default_value_t = WeightPolicyArg::Auto)]
    pub weight_policy: WeightPolicyArg,
    /// Immutable drafter storage. Default follows --weight-policy;
    /// fp8-only quantizes supported BF16 sources without calibration.
    #[arg(long, value_enum)]
    pub draft_representation: Option<DraftRepresentationArg>,
    /// Explicit drafter conversion (true: FP8-only, false: BF16-only).
    /// With no option, follow --weight-policy for this checkpoint/drafter.
    #[arg(long, action = clap::ArgAction::Set)]
    pub draft_fp8: Option<bool>,
    /// Scale rule of the FP8 values packed from BF16 weights at load: amax /
    /// 448, the smallest power of two >= it (pow2), or per block whichever of
    /// the two leaves the smaller error (best).
    #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Amax)]
    pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    /// With --local-experts: keep only N MoE layers' experts resident and load
    /// each missing layer over the oldest (prefill checks of models whose
    /// experts do not fit one GPU, such as V2.6 Pro).
    #[arg(long, requires = "local_experts")]
    pub expert_window: Option<usize>,
    /// Skip the routed experts (MoE layers add zero): times the coordinator
    /// path alone; logits and cosines are meaningless.
    #[arg(long, conflicts_with_all = ["local_experts", "peers"])]
    pub skip_experts: bool,
    /// TP1 FP8 package layout for --local-experts (default `<libdir>/fp8/fp8-mimo/tp1`).
    #[arg(long)]
    pub fp8_package: Option<PathBuf>,
    /// Select the small-row FP8 decode kernel when the resident projection is
    /// FP8. This does not change its weight representation. The qkv and dense
    /// FFN weights stay checkpoint FP8 with BF16 activation paths above32rows.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub fp8_decode: bool,
    /// Prefill qkv and dense-FFN projections run W8A16 (the FP8 weights widened
    /// to BF16 in-kernel: the former BF16 prefill bit for bit) instead of W8A8
    /// (E4M3 activations per row and 128-K block with FP32 scales, the official
    /// FP8 release's served numerics).
    #[arg(long)]
    pub prefill_w8a16: bool,
    /// Explicit single-copy LM-head conversion: true selects E4M3, false BF16.
    /// Default follows --weight-policy across target/MTP/drafter rows.
    #[arg(long, action = clap::ArgAction::Set)]
    pub fp8_head: Option<bool>,
    /// Explicit single-copy o_proj conversion: true selects E4M3, false BF16.
    /// Default follows --weight-policy; prefill activations stay BF16.
    #[arg(long, action = clap::ArgAction::Set)]
    pub fp8_o_proj: Option<bool>,
    /// Decode and verify steps replay one captured CUDA graph per layer segment
    /// between the Spark exchanges. Startup captures the checked-in prewarm
    /// list for the checkpoint and layout inside one bounded reserve per device;
    /// any other shape captures on a miss or runs eagerly. On by default after
    /// clean adaptive mixed-content qualification; explicit false disables it.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` decode graph buckets (#300, V2.6 Pro only): `on`
    /// preloads the `*_live` twins and keys graphs on the shared ladder, failing
    /// closed when it cannot; `auto` resolves like `on` when everything `on` needs
    /// is present and starts exactly like `off` otherwise; `off` keeps exact-row
    /// graphs.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Expert input rows sent to the Spark ranks: FP8 K32 wire rows, BF16
    /// (the ranks load the `fp8-mimo-bf16` package too), or BF16 for decode
    /// steps only.
    #[arg(long, value_enum, default_value_t = engine::ExpertInput::Fp8)]
    pub expert_input: engine::ExpertInput,
    #[command(flatten)]
    pub token_io: MimoTokenIoArgs,
}

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct MimoTokenIoArgs {
    /// Override automatic placement (host for memory-constrained 32 GB cards).
    #[arg(long = "embedding-placement", alias = "embed-placement", value_enum)]
    pub embed_placement: Option<crate::shared::token_io::EmbedPlacement>,
    #[arg(long, value_enum, default_value_t = crate::shared::token_io::SelectPlacement::Device)]
    pub token_select: crate::shared::token_io::SelectPlacement,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum DraftRepresentationArg {
    Bf16Only,
    Fp8Only,
    /// Preserve this drafter's checkpoint format independently of target policy.
    Checkpoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum WeightPolicyArg { Auto, Checkpoint }

impl EngineArgs {
    /// Whether this launch binds the MiMo `*_live` twins, decided before any module
    /// loads because the preload, the admission charge and the graph sites all follow
    /// it: `on` always binds (and fails closed later if it cannot bucket); `off` never
    /// does; a qualified `auto` binds only when [`engine::decide`] resolves `on` on the
    /// startup [`engine::LiveFacts`], so an `auto` launch that cannot bucket starts
    /// exactly like `off` and loads no twin.
    pub fn binds_live_twins(&self, cfg: &MimoV2Config, ranks: usize, programs: &cuteafd_ffi::programs::Programs<'_>,
        library: &cuteafd_ffi::NativeLibrary) -> Result<bool> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        match engine::effective_mode(self.decode_graph_buckets) {
            DecodeGraphBuckets::Off => Ok(false),
            DecodeGraphBuckets::On => {
                let facts = self.startup_live_facts(cfg, ranks)?;
                if let Some(reason) = facts.ineligible.iter().find(|r| r.contains("rotated BMS")) {
                    anyhow::bail!("DECODE_GRAPH_BUCKETS=on refused: {reason}");
                }
                Ok(true)
            }
            DecodeGraphBuckets::Auto => {
                let facts = self.startup_live_facts(cfg, ranks)?;
                let active = engine::decide(DecodeGraphBuckets::Auto, &facts,
                    |facts| engine::missing_live(facts, programs, library))?;
                if !active && self.kv_cache.bms_layout().is_some_and(cuteafd_core::GqaBmsKvLayout::rotated) {
                    tracing::warn!(
                        kv = self.kv_cache.label(),
                        "DECODE_GRAPH_BUCKETS=auto fell back to exact-row (off): rotated BMS requires live_rows=False"
                    );
                }
                Ok(active)
            }
        }
    }

    /// The [`engine::LiveFacts`] known before any module loads, never weaker than the
    /// placed engine's: the same graph layout and reserve admission charges, every
    /// layer's twins for both o_proj formats and quantized expert input, the embedding
    /// gather symbol, and the debug shapes (layer cap, skipped experts, expert window)
    /// ineligible.
    fn startup_live_facts(&self, cfg: &MimoV2Config, ranks: usize) -> Result<engine::LiveFacts> {
        let layout = admission::graph_layout(cfg, self, ranks)?;
        let decode = self.decode_capacity()?;
        let family = cfg.program_family()?;
        let split_family = if ranks > 1 { Some(cfg.head_split(ranks)?.program_family()?) } else { None };
        let mut ineligible = Vec::new();
        if family != "mimop" {
            ineligible.push("only the MiMo V2.6 Pro geometry exports live programs".to_string());
        }
        if self.layers.is_some_and(|layers| layers < cfg.layers) || self.skip_experts || self.expert_window.is_some() {
            ineligible.push("decode graph needs resident layers and routed experts".to_string());
        }
        if let Some(bms) = self.kv_cache.bms_layout().filter(|b| b.rotated()) {
            ineligible.push(format!(
                "rotated BMS KV format {} requires exact-row execution (live_rows=False)",
                bms.label()
            ));
        }
        ineligible.extend(engine::wide_live_ineligible(decode));
        let layers = (0..cfg.layers).map(|layer| engine::LiveLayer {
            attention: cfg.attention[layer], dense: cfg.dense[layer], split: ranks > 1, o_fp8: None, expert_quant: None,
        }).collect::<Vec<_>>();
        Ok(engine::LiveFacts {
            graphs: crate::shared::decode_graph::DecodeGraphState::effective(layout.enabled, layout.policies.iter().copied()),
            decode,
            ineligible,
            required: engine::required_programs(family, split_family, self.kv_formats(), &layers, ranks > 1, decode),
            abi: cuteafd_ffi::LiveDecodeAbiRequirements {
                router_select: cfg.dense.iter().any(|&dense| !dense), embed_gather_bf16: true, ..Default::default()
            },
        })
    }

    /// The boot decode capacity: `DECODE_ROWS` resolved by the shared planner contract (the
    /// family descriptor's cap and boot demand), then rounded up to the compiled `_m64` /
    /// `_m128` program capacity. Above 128 it is a typed refusal.
    pub fn decode_capacity(&self) -> Result<engine::MimoDecodeCapacity> {
        Ok(engine::MimoDecodeCapacity::for_rows(self.decode_budget()?)?)
    }

    /// The logical `DECODE_ROWS` budget the shared planner resolves: the rows one decode or
    /// verify step schedules. [`Self::decode_capacity`] rounds it up for dispatch and buffers.
    pub fn decode_budget(&self) -> Result<usize> {
        validate_bms_decode_rows(self.kv_cache, self.decode_rows.as_option())?;
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows("mimo_v2",
            cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
                requested: self.decode_rows.as_option(),
                concurrency: self.rings.max(1) as u64,
                decode_lanes: self.decode_lanes,
                rtx_gpus: 1 + usize::from(self.split_device.is_some()),
                draft_length: None,
            })?;
        validate_bms_decode_rows(self.kv_cache, Some(rows))?;
        Ok(usize::try_from(rows)?)
    }

    fn expert_usage_enabled(&self) -> Result<bool> {
        self.expert_usage_reader.configure(self.expert_usage, self.skip_experts).map_err(anyhow::Error::msg)
    }

    fn draft_storage(&self) -> Result<MimoDraftRepresentation> {
        match self.draft_representation {
            Some(DraftRepresentationArg::Checkpoint) => {
                ensure!(self.draft_fp8.is_none(), "--draft-representation checkpoint conflicts with --draft-fp8; choose one source/conversion policy");
                // Header resolution selects the source representation before
                // native loading. The currently supported draft source is BF16.
                Ok(MimoDraftRepresentation::Bf16Only)
            }
            Some(DraftRepresentationArg::Fp8Only) => {
                ensure!(self.draft_fp8 != Some(false), "--draft-representation fp8-only conflicts with --draft-fp8 false; use bf16-only");
                Ok(MimoDraftRepresentation::Fp8Only)
            }
            Some(DraftRepresentationArg::Bf16Only) => {
                ensure!(self.draft_fp8 != Some(true), "--draft-representation bf16-only conflicts with --draft-fp8 true; use fp8-only");
                Ok(MimoDraftRepresentation::Bf16Only)
            }
            None if self.draft_fp8 == Some(true) => Ok(MimoDraftRepresentation::Fp8Only),
            None => Ok(MimoDraftRepresentation::Bf16Only),
        }
    }

    fn draft_capacity(&self, block: usize) -> Result<MimoDraftCapacity> {
        let mut capacity = MimoDraftCapacity::new(self.draft_context_slots.unwrap_or(self.draft_sequences),
            self.draft_sequences, block)?;
        capacity.kv_cache = self.draft_kv_cache;
        Ok(capacity)
    }

    fn validate_draft_replay(&self, replay: bool) -> Result<()> {
        ensure!(!replay || self.draft_storage()? == MimoDraftRepresentation::Bf16Only,
            "--draft-replay compares complete BF16 weights; load --draft-representation bf16-only separately from a candidate with immutable FP8 matrices");
        ensure!(!replay || self.fp8_head != Some(true),
            "--draft-replay requires a separately loaded BF16 target head (--fp8-head false); FP8-only storage has no BF16 fallback");
        Ok(())
    }
}

#[cfg(test)]
mod golden_piece_tests {
    use super::golden_pieces;

    /// Over BMS pages the golden's prefill chunks are legal BMS units and its decode steps stay
    /// in their page; K1 records keep the requested sizes.
    #[test]
    fn golden_chunks_and_steps_respect_bms_page_ends() {
        assert_eq!(golden_pieces(0..200, 100, true, false), [0..100, 100..128, 128..200]);
        assert_eq!(golden_pieces(0..200, 100, false, false), [0..100, 100..200]);
        assert_eq!(golden_pieces(60..70, 4, true, true), [60..64, 64..68, 68..70]);
        assert_eq!(golden_pieces(62..70, 8, true, true), [62..64, 64..70]);
        assert_eq!(golden_pieces(62..70, 8, false, true), [62..70]);
        for piece in golden_pieces(0..300, 100, true, false) {
            assert!(crate::shared::bms_seal::packable(&[(piece.start, piece.len())]), "{piece:?}");
        }
        for piece in golden_pieces(65..400, 16, true, true) {
            assert!(piece.len() <= cuteafd_core::max_verify_drafts(piece.start) + 1, "{piece:?}");
        }
    }
}

#[cfg(test)]
mod draft_storage_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        engine: EngineArgs,
    }

    fn args(extra: &[&str]) -> EngineArgs {
        Command::try_parse_from(["mimo", "--snapshot", "/missing/checkpoint", "--native-lib", "/missing/native.so"]
            .into_iter().chain(extra.iter().copied())).unwrap().engine
    }

    /// `DECODE_ROWS` reaches MiMo through the shared planner contract: `auto` and 1..=64 boot
    /// the shipping `_m64` capacity; the public cap refuses 65, 96 and 128 (naming the missing
    /// `mimo*_m128` export) until the wide route is hardware qualified, and 129 stays refused.
    #[test]
    fn decode_rows_resolve_through_the_public_cap_to_a_boot_capacity() {
        use engine::MimoDecodeCapacity;
        assert_eq!(args(&[]).decode_capacity().unwrap(), MimoDecodeCapacity::M64);
        for rows in ["auto", "1", "64"] {
            assert_eq!(args(&["--decode-rows", rows]).decode_capacity().unwrap(), MimoDecodeCapacity::M64, "{rows}");
        }
        for rows in ["65", "96", "128", "129"] {
            for extra in [&["--rings", "128"][..], &["--rings", "128", "--split-device", "1"]] {
                let mut argv = vec!["--decode-rows", rows];
                argv.extend_from_slice(extra);
                let error = format!("{:#}", args(&argv).decode_capacity().unwrap_err());
                assert!(error.contains(rows) && error.contains("mimo*_m128"), "{rows}: {error}");
            }
        }
        assert!(Command::try_parse_from(["mimo", "--snapshot", "/s", "--native-lib", "/n.so", "--decode-rows", "0"]).is_err());
    }

    #[test]
    fn bms_decode_rows_above_64_refused_at_engine_args_and_open_boundary() {
        use cuteafd_core::{BmsError, GqaBmsKvLayout, MimoKvLayout, MimoServingKvLayout};
        use engine::MimoDecodeCapacity;

        // Shared BMS validator rejects > 64 for BMS layouts while leaving non-BMS i8 / bf16 untouched.
        for layout in [GqaBmsKvLayout::I8I4mr, GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
            let bms = MimoServingKvLayout::Bms(layout);
            assert!(validate_bms_decode_rows(bms, None).is_ok());
            assert!(validate_bms_decode_rows(bms, Some(64)).is_ok());
            for rows in [65u32, 128] {
                let err = validate_bms_decode_rows(bms, Some(rows)).unwrap_err();
                assert_eq!(err.downcast_ref::<BmsError>(), Some(&BmsError::DecodeRows(rows as usize)));
            }
        }
        for legacy in [MimoKvLayout::I8, MimoKvLayout::Bf16] {
            let kv = MimoServingKvLayout::Legacy(legacy);
            assert!(validate_bms_decode_rows(kv, Some(65)).is_ok());
            assert!(validate_bms_decode_rows(kv, Some(128)).is_ok());
        }

        // Direct EngineArgs / decode_budget / decode_capacity / resolve_serving_capacity / open
        // refuse DECODE_ROWS > 64 for i8:i4mr (and unrotated BMS) before snapshot/native load.
        for kv in ["i8:i4mr", "i4m", "i8:i4m"] {
            for (rows_str, rows) in [("65", 65usize), ("128", 128usize)] {
                for extra in [
                    &["--gqa-kv-cache", kv, "--decode-rows", rows_str][..],
                    &["--gqa-kv-cache", kv, "--decode-rows", rows_str, "--rings", "128"],
                    &["--gqa-kv-cache", kv, "--decode-rows", rows_str, "--rings", "128", "--split-device", "1"],
                ] {
                    let mut parsed = args(extra);
                    let err = parsed.decode_budget().unwrap_err();
                    assert_eq!(err.downcast_ref::<BmsError>(), Some(&BmsError::DecodeRows(rows)),
                        "decode_budget({extra:?}): {err:#}");
                    let cap_err = parsed.decode_capacity().unwrap_err();
                    assert_eq!(cap_err.downcast_ref::<BmsError>(), Some(&BmsError::DecodeRows(rows)),
                        "decode_capacity({extra:?}): {cap_err:#}");
                    let open_err = open(&parsed).err().expect("open must fail before reading snapshot");
                    assert_eq!(open_err.downcast_ref::<BmsError>(), Some(&BmsError::DecodeRows(rows)),
                        "open({extra:?}): {open_err:#}");
                    // Captured: parallel tests read the process-wide resolved settings.
                    let cap_res_err = cuteafd_bench::context::capture_resolved(||
                        serve::resolve_serving_capacity(&mut parsed, 16)).0.unwrap_err();
                    assert_eq!(cap_res_err.downcast_ref::<BmsError>(), Some(&BmsError::DecodeRows(rows)),
                        "resolve_serving_capacity({extra:?}): {cap_res_err:#}");
                }
            }
            // auto and <= 64 succeed and keep M64 boot capacity.
            assert_eq!(args(&["--gqa-kv-cache", kv]).decode_budget().unwrap(), 64);
            assert_eq!(args(&["--gqa-kv-cache", kv, "--decode-rows", "auto"]).decode_capacity().unwrap(), MimoDecodeCapacity::M64);
            assert_eq!(args(&["--gqa-kv-cache", kv, "--decode-rows", "32"]).decode_budget().unwrap(), 32);
            assert_eq!(args(&["--gqa-kv-cache", kv, "--decode-rows", "64"]).decode_budget().unwrap(), 64);
            assert_eq!(args(&["--gqa-kv-cache", kv, "--decode-rows", "64"]).decode_capacity().unwrap(), MimoDecodeCapacity::M64);
        }

        // Non-BMS i8 does NOT trip BmsError::DecodeRows (continues to the shared family cap).
        let legacy_err = args(&["--gqa-kv-cache", "i8", "--decode-rows", "128", "--rings", "128"])
            .decode_budget().unwrap_err();
        assert!(legacy_err.downcast_ref::<BmsError>().is_none(), "{legacy_err:#}");
        assert!(format!("{legacy_err:#}").contains("mimo*_m128"), "{legacy_err:#}");
    }

    /// Review #1861 I5: a resolved budget below 64 is kept as the scheduler's row budget on the
    /// `_m64` capacity (published as `decode-rows`), never widened to the capacity; the placed
    /// engine records it, and every serve-loop scheduling site plans within it while only the
    /// sampler's buffers and the startup graph ladder span the capacity.
    #[test]
    fn decode_rows_below_64_keep_their_budget_on_the_m64_capacity() {
        use engine::MimoDecodeCapacity;
        for (rows, sequences) in [(1usize, 1usize), (16, 16), (32, 16), (64, 16)] {
            let mut resolved = args(&["--decode-rows", &rows.to_string()]);
            let (result, facts) = cuteafd_bench::context::capture_resolved(||
                serve::resolve_serving_capacity(&mut resolved, sequences));
            result.unwrap();
            assert_eq!(resolved.decode_budget().unwrap(), rows);
            assert_eq!(resolved.decode_capacity().unwrap(), MimoDecodeCapacity::M64);
            assert!(facts.0.iter().any(|(name, value)| name == "decode-rows" && *value == rows.to_string()),
                "{rows}: {facts:?}");
        }
        // A budget below the lane's members refuses rather than silently widening.
        let mut narrow = args(&["--decode-rows", "8"]);
        assert!(cuteafd_bench::context::capture_resolved(||
            serve::resolve_serving_capacity(&mut narrow, 16)).0.is_err());
        // Startup records the budget on the engine; the serve loop schedules within it.
        assert!(include_str!("mod.rs").contains(concat!("engine.set_decode_budget(", "args.decode_budget()?)?;")));
        let serve = include_str!("serve.rs");
        for site in ["let room = engine.decode_budget().saturating_sub(active.len());",
            "policy.plan(&requests, engine.decode_budget())", "policy.shape(&mut shaped, engine.decode_budget())",
            "prefills.round_steps(limits.rows, engine.decode_budget(),",
            "engine.prefill_capacity(), engine.decode_budget())",
            "TokenSelector::new(engine.library, select, engine.cfg.vocab_size, engine.decode_rows())",
            "engine.capture_decode_graphs(engine.decode_rows())"] {
            assert!(serve.contains(site), "{site}");
        }
        // Only the sampler's buffers and the startup graph ladder (and its log line) use the capacity.
        assert_eq!(serve.matches("engine.decode_rows()").count(), 3);
    }

    #[test]
    fn expert_usage_defaults_on_and_explicit_off_or_skipped_stays_disabled() {
        let default = args(&[]);
        assert!(default.expert_usage);
        assert!(default.expert_usage_enabled().unwrap());
        assert_eq!(default.expert_usage_reader.snapshot()["enabled"], false);
        let off = args(&["--expert-usage=false"]);
        assert!(!off.expert_usage_enabled().unwrap());
        assert!(off.expert_usage_reader.require_enabled().is_err());
        assert_eq!(off.expert_usage_reader.snapshot()["enabled"], false);
        assert!(args(&["--expert-usage"]).expert_usage);
        let skipped = args(&["--skip-experts"]);
        assert!(!skipped.expert_usage_enabled().unwrap());
        assert!(skipped.expert_usage_reader.require_enabled().is_err());
        assert_eq!(skipped.expert_usage_reader.snapshot()["enabled"], false);
    }

    #[test]
    fn second_decode_view_is_refused_before_checkpoint_or_native_loading() {
        let args = args(&["--decode-lanes", "2"]);
        let error = match open(&args) {
            Ok(_) => panic!("second decode view was admitted without runtime owners"),
            Err(error) => error,
        };
        assert!(matches!(error.downcast_ref::<cuteafd_loader_plan::plan::PlanError>(),
            Some(cuteafd_loader_plan::plan::PlanError::UnsupportedOption { option: "--decode-lanes", value: 2, .. })));
    }

    #[test]
    fn absent_conversion_options_leave_selection_to_metadata_policy() {
        let args = args(&[]);
        assert_eq!(args.weight_policy, WeightPolicyArg::Auto);
        assert_eq!(args.fp8_head, None);
        assert_eq!(args.fp8_o_proj, None);
        assert_eq!(args.draft_fp8, None);
        assert_eq!(args.draft_storage().unwrap(), MimoDraftRepresentation::Bf16Only);
        let explicit = self::args(&["--draft-fp8", "true", "--fp8-head", "true", "--fp8-o-proj", "false"]);
        assert_eq!(explicit.draft_storage().unwrap(), MimoDraftRepresentation::Fp8Only);
        assert_eq!((explicit.fp8_head, explicit.fp8_o_proj), (Some(true), Some(false)));
    }

    #[test]
    fn bf16_diagnostics_keep_complete_single_copy_storage() {
        let args = args(&["--draft-fp8", "false", "--fp8-head", "false"]);
        assert_eq!(args.draft_storage().unwrap(), MimoDraftRepresentation::Bf16Only);
        args.validate_draft_replay(true).unwrap();
        let args = self::args(&["--draft-representation", "bf16-only", "--fp8-head", "false"]);
        assert_eq!(args.draft_storage().unwrap(), MimoDraftRepresentation::Bf16Only);
        args.validate_draft_replay(true).unwrap();
    }

    #[test]
    fn fp8_only_rejects_conflicting_math_before_native_load() {
        let args = args(&["--draft-representation", "fp8-only", "--draft-fp8", "false"]);
        assert!(open(&args).err().unwrap().to_string().contains("conflicts with --draft-fp8 false"));
        let args = self::args(&["--draft-representation", "fp8-only"]);
        assert_eq!(args.draft_storage().unwrap(), MimoDraftRepresentation::Fp8Only);
        args.validate_draft_replay(false).unwrap();
        assert!(args.validate_draft_replay(true).unwrap_err().to_string().contains("bf16-only separately"));
    }

    #[test]
    fn serving_defaults_resolve_checkpoint_context_pool_and_embedding_automatically() {
        let automatic = args(&[]);
        assert_eq!(automatic.max_context, 0);
        assert_eq!(automatic.pool_tokens, 0);
        assert_eq!(automatic.prefill_span_rows, 16384);
        assert_eq!(automatic.token_io.embed_placement, None);
        let explicit = args(&["--max-context-tokens", "32768", "--pool-tokens", "131072", "--embed-placement", "gpu"]);
        assert_eq!(explicit.max_context, 32768);
        assert_eq!(explicit.pool_tokens, 131072);
        assert_eq!(explicit.token_io.embed_placement, Some(crate::shared::token_io::EmbedPlacement::Gpu));
        let span = args(&["--prefill-rows", "1024", "--prefill-span-rows", "6144"]);
        assert_eq!((span.prefill_rows, span.prefill_span_rows), (1024, 6144));
    }

    #[test]
    fn packed_mode_cli_preserves_default_and_accepts_both_values() {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(args(&[]).prefill_packing.unwrap_or_default(), PackingMode::Unrestricted);
        assert_eq!(args(&["--prefill-packing", "exact"]).prefill_packing, Some(PackingMode::Exact));
        assert_eq!(args(&["--prefill-packing", "unrestricted"]).prefill_packing, Some(PackingMode::Unrestricted));
    }

    #[test]
    fn packed_check_cli_matches_existing_golden_conventions() {
        use clap::Parser;
        #[derive(Parser)]
        struct Command { #[command(flatten)] golden: GoldenArgs }
        let base = ["mimo-golden", "--snapshot", "/missing/checkpoint", "--native-lib", "/missing/native.so",
            "--golden", "/missing/golden", "--packed-check", "3"];
        assert_eq!(Command::try_parse_from(base).unwrap().golden.packed_check, Some(3));
        assert!(Command::try_parse_from(base.into_iter().chain(["--resume-at", "64"])).is_err());
        assert!(Command::try_parse_from(base.into_iter().chain(["--teacher-force"])).is_err());
    }

    #[test]
    fn golden_logit_dump_requires_unforced_complete_row_scoring() {
        #[derive(Parser)]
        struct GoldenCommand {
            #[command(flatten)]
            golden: GoldenArgs,
        }
        let parse = |extra: &[&str]| GoldenCommand::try_parse_from([
            "mimo-golden", "--snapshot", "/missing/checkpoint", "--native-lib", "/missing/native.so",
            "--golden", "/missing/golden", "--save-logits", "/missing/output",
        ].into_iter().chain(extra.iter().copied()));
        assert!(parse(&[]).is_err());
        assert!(parse(&["--nll"]).unwrap().golden.save_logits.is_some());
        for conflict in ["--timing", "--teacher-force"] {
            assert!(parse(&["--nll", conflict]).is_err());
        }
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("rows");
        let tokens = [0, 1, 0];
        let prefill = [1.0, -0.0, 2.0, 3.0];
        let decode = [4.0, 5.0];
        let mut dump = GoldenDump::new(&dir, &tokens, 2).unwrap();
        for row in prefill.chunks_exact(2) { dump.row(row).unwrap(); }
        assert!(dump.finish().is_err());
        dump.row(&decode).unwrap();
        dump.finish().unwrap();
        assert_eq!(std::fs::read(dir.join("logits.bin")).unwrap(),
            prefill.iter().chain(&decode).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(std::fs::read(dir.join("tokens.bin")).unwrap(),
            tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert!(GoldenDump::new(&dir, &tokens, 2).is_err());
        assert!(dump.row(&decode).is_err());
        let mut bad = GoldenDump::new(&root.path().join("invalid"), &tokens, 2).unwrap();
        assert!(bad.row(&[f32::NAN, 0.0]).is_err());
        assert!(bad.row(&[0.0]).is_err());
        assert_eq!(bad.rows, 0);
    }

    #[test]
    fn token_only_golden_is_allowed_only_for_an_explicit_logits_dump() {
        use crate::shared::golden_scores::ReferenceRows;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logits.bin");
        assert!(ReferenceRows::open(&path, 1, 1, true).unwrap().is_none());
        assert!(ReferenceRows::open(&path, 1, 1, false).is_err());
        std::fs::write(&path, [0u8; 3]).unwrap();
        assert!(ReferenceRows::open(&path, 1, 1, true).is_err());
        std::fs::write(&path, [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        for optional in [false, true] {
            assert_eq!(ReferenceRows::open(&path, 1, 2, optional).unwrap().unwrap().row(0).unwrap(), vec![1.0, 2.0]);
        }
    }

    #[test]
    fn context_slots_do_not_widen_the_admitted_draft_batch() {
        use cuteafd_core::WindowedPlaneKvLayout as GqaPlaneKvLayout;
        for (format, kv_cache) in [("bf16", GqaPlaneKvLayout::Bf16), ("fp8", GqaPlaneKvLayout::Fp8)] {
            let args = args(&["--draft-representation", "fp8-only", "--draft-context-slots", "20",
                "--draft-sequences", "16", "--draft-kv-cache", format]);
            assert_eq!(args.draft_capacity(8).unwrap(), MimoDraftCapacity {
                context_slots: 20, max_batch_sequences: 16, block_rows: 128, kv_cache,
            });
        }
    }

}

#[cfg(test)]
mod source_format_tests {
    use super::*;

    #[test]
    fn push_expert_selection_uses_admitted_whole_and_tp2_bytes_without_fp8_headers() -> Result<()> {
        use cuteafd_loader_placement::{placement::ExpertRange, placement::Tp2Range};
        use crate::shared::experts::rtx::push::CoordinatorExperts;
        let range = ExpertRange { first: 1, layers: 2, peak_bytes: 8192 };
        let Some(CoordinatorExperts::Whole { owners }) = coordinator_push_experts(None,
            &[range], &[1, 2], [4096, 0], 1)? else { panic!("whole push missing") };
        assert_eq!(owners[0].budget, 4096);
        assert_eq!(owners[0].selections.len(), 2);
        let tp2 = Tp2Range { first: 1, layers: 2, peak_bytes: [8192, 9216] };
        let Some(CoordinatorExperts::Tp2 { layers, budgets }) = coordinator_push_experts(Some(tp2),
            &[], &[1, 2], [4096, 5120], 2)? else { panic!("TP2 push missing") };
        assert_eq!(layers, [1, 2]);
        assert_eq!(budgets, [4096, 5120]);
        assert!(coordinator_push_experts(Some(tp2), &[], &[1, 2], [8193, 5120], 2).is_err());
        assert!(coordinator_push_experts(None, &[range], &[2, 3], [4096, 0], 1).is_err());
        Ok(())
    }

    #[test]
    fn dense_only_standalone_push_has_no_expert_destinations() -> Result<()> {
        assert!(coordinator_push_experts(None, &[], &[], [0; 2], 1)?.is_none());
        assert!(coordinator_push_experts(None, &[], &[], [0; 2], 2)?.is_none());
        Ok(())
    }
    use clap::Parser;
    use cuteafd_core::DType;
    use cuteafd_loader_io::SafetensorsTensorMetadata;
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;

    #[derive(Parser)]
    struct Command { #[command(flatten)] engine: EngineArgs }

    fn check_opened_push_catalog(installed: bool) -> Result<()> {
        const CHILD: &str = "CUTEAFD_MIMO_OPEN_PUSH_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = if installed { "installed_open_checked_prepares_admitted_selected_push" }
                else { "open_checked_preserves_selected_expert_catalog" };
            // Expert geometry is process-wide; exercise the real startup in isolation.
            let mut command = std::process::Command::new("timeout");
            command.args(["--kill-after=5s", "300s"]).arg(std::env::current_exe()?)
                .args(["--exact", &format!("families::mimo_v2::source_format_tests::{name}"),
                    "--nocapture", "--test-threads=1"]).env(CHILD, "1");
            if installed { command.arg("--ignored"); }
            let output = command.output()?;
            ensure!(output.status.success(), "MiMo startup catalog regression: {}\n{}\n{}",
                output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let snapshot = if installed {
            PathBuf::from(std::env::var_os("CUTEAFD_PUSH_MIMO").context("set CUTEAFD_PUSH_MIMO")?)
        } else {
            let snapshot = fixture.directory().join("snapshot");
            cuteafd_loader_placement::plan::testing::write_snapshot(&snapshot,
                &cuteafd_loader_placement::plan::testing::mimo_flash_mopd_config(),
                &cuteafd_loader_placement::plan::testing::mimo_flash_mopd_tensors(), Some(4));
            snapshot
        };
        let mut args = Command::try_parse_from(["mimo", "--snapshot", "/missing",
            "--native-lib", "/missing.so", "--mtp", "0"])?.engine;
        args.snapshot = snapshot;
        args.native_lib = fixture.module_path().into();
        let opened = open_checked(&args, false)?;
        let view = opened.checkpoint.view.as_ref().context("selected attention view")?;
        let catalog = opened.catalog.as_ref().context("selected expert catalog")?;
        let selected = catalog.selected_view().context("startup reopened a default expert catalog")?;
        assert_eq!(selected.fingerprint(), view.fingerprint());
        assert_eq!(selected.snapshot(), view.snapshot());
        if installed {
            use crate::shared::experts::rtx::push::CoordinatorPush;
            let (_push, streams, _ranks) = CoordinatorPush::prepare_view(
                view, Some(catalog), 1, None)?;
            assert_eq!(streams.len(), 1);
        }
        Ok(())
    }

    #[test]
    fn open_checked_preserves_selected_expert_catalog() -> Result<()> {
        check_opened_push_catalog(false)
    }

    #[test]
    #[ignore = "requires installed MiMo SparkNest headers via CUTEAFD_PUSH_MIMO; CPU only"]
    fn installed_open_checked_prepares_admitted_selected_push() -> Result<()> {
        check_opened_push_catalog(true)
    }

    fn fixture() -> (EngineArgs, Checkpoint, MimoV2Config) {
        let args = Command::try_parse_from(["mimo", "--snapshot", "/missing", "--native-lib", "/missing.so", "--mtp", "1"])
            .unwrap().engine;
        let cfg = MimoV2Config::from_hf(&serde_json::json!({
            "model_type":"mimo_v2", "vocab_size":256, "hidden_size":128,
            "num_hidden_layers":2, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":128, "v_head_dim":128, "rope_theta":10000.0, "swa_rope_theta":10000.0,
            "sliding_window":128, "intermediate_size":128, "n_routed_experts":1,
            "num_experts_per_tok":1, "moe_intermediate_size":128,
            "hybrid_layer_pattern":[0,1], "moe_layer_freq":[0,1]
        })).unwrap();
        let mut tensors = Vec::new();
        for (name, dtype, shape) in [
            ("lm_head.weight", DType::Bf16, vec![256,128]),
            ("model.layers.0.self_attn.o_proj.weight", DType::Bf16, vec![128,128]),
            ("model.layers.1.self_attn.o_proj.weight", DType::F8E4M3, vec![128,128]),
            ("model.layers.1.self_attn.o_proj.weight_scale_inv", DType::F32, vec![1,1]),
            ("model.mtp.layers.0.self_attn.o_proj.weight", DType::Bf16, vec![128,128]),
            ("model.mtp.layers.0.eh_proj.weight", DType::Bf16, vec![128,256]),
            ("model.mtp.layers.0.enorm.weight", DType::Bf16, vec![128]),
            ("model.mtp.layers.0.hnorm.weight", DType::Bf16, vec![128]),
            ("model.mtp.layers.0.final_layernorm.weight", DType::Bf16, vec![128]),
        ] {
            tensors.push(CheckpointTensor { shard:"header-only.safetensors".into(),
                meta: SafetensorsTensorMetadata { name:name.into(), dtype, shape, byte_offset:0, byte_length:0 } });
        }
        tensors.sort_by(|a,b| a.meta.name.cmp(&b.meta.name));
        let checkpoint = Checkpoint { view: None, snapshot:"/missing".into(), config:serde_json::json!({}),
            quantize_config:None, weight_map: Default::default(), tensors, missing_shards:Vec::new(), shard_bytes:0 };
        (args, checkpoint, cfg)
    }

    fn qualified_fixture() -> (tempfile::TempDir, EngineArgs, Checkpoint, MimoV2Config) {
        let value: serde_json::Value = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/mimo-qualified-pro.json")).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let draft = directory.path().join("dflash");
        std::fs::create_dir(&draft).unwrap();
        std::fs::write(draft.join("config.json"), serde_json::to_vec(&value["draft_config"]).unwrap()).unwrap();
        // A header-only fixture: policy resolution never reads payload or CUDA.
        let mut header = value["draft_headers"].clone();
        for tensor in header.as_object_mut().unwrap().values_mut() {
            tensor["data_offsets"] = serde_json::json!([0,0]);
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut file = (bytes.len() as u64).to_le_bytes().to_vec(); file.extend(bytes);
        std::fs::write(draft.join("dflash_draft_model.safetensors"), file).unwrap();
        let mut args = Command::try_parse_from(["mimo", "--snapshot", "/missing", "--native-lib", "/missing.so"])
            .unwrap().engine;
        args.snapshot = directory.path().into(); args.draft = Some(directory.path().into());
        let mut tensors: Vec<_> = value["target_headers"].as_object().unwrap().iter().map(|(name, tensor)| {
            CheckpointTensor { shard:"header-only.safetensors".into(), meta: SafetensorsTensorMetadata {
                name:name.clone(), dtype:DType::from_safetensors(tensor["dtype"].as_str().unwrap()),
                shape:tensor["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect(),
                byte_offset:0, byte_length:0,
            }}
        }).collect();
        tensors.sort_by(|a,b| a.meta.name.cmp(&b.meta.name));
        let cfg = MimoV2Config::from_hf(&value["target_config"]).unwrap();
        let checkpoint = Checkpoint { view: None, snapshot:directory.path().into(), config:value["target_config"].clone(),
            quantize_config:None, weight_map: Default::default(), tensors, missing_shards:Vec::new(), shard_bytes:0 };
        (directory, args, checkpoint, cfg)
    }

    #[test]
    fn target_defaults_preserve_bf16_and_drafter_fp8_is_independent() {
        let (_directory, mut args, checkpoint, cfg) = qualified_fixture();
        let automatic = crate::commands::bench::assert_resolved_family_seam("mimo_v2",
            &["max-context-tokens", "pool-tokens", "prefill-rows", "prefill-waves", "prefill-span-rows",
                "onboard", "split-device", "embedding-placement"], || {
                crate::commands::bench::fixture_prefix().resolve_entries(16);
                serve::resolve_serving_capacity(&mut args, 16)?;
                serve::serving_queue_depth(None, 16);
                let shape = admission::resolved_prefill_shape(4, 0, 0)?;
                assert!(shape.unit_rows > 0);
                resolve_weight_formats(&args, &checkpoint, &cfg)
            }).unwrap();
        assert_eq!(automatic.default_policy, MimoDefaultPolicy::Checkpoint);
        assert_eq!(automatic.head, MimoProjectionRepresentation::Bf16);
        assert_eq!(automatic.draft, MimoDraftRepresentation::Fp8Only);
        assert_eq!(automatic.output.len(), 70);
        assert!(automatic.output.values().all(|&format| format == MimoProjectionRepresentation::Bf16));
        args.fp8_head = Some(true); args.fp8_o_proj = Some(true); args.draft_fp8 = Some(true);
        let explicit = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(explicit.head, MimoProjectionRepresentation::Fp8);
        assert!(explicit.output.values().all(|&format| format == MimoProjectionRepresentation::Fp8));
        assert!(validate_resolved_replay(&automatic, true).is_err(), "FP8-only drafter has no BF16 replay fallback");
    }

    #[test]
    fn qualified_default_keeps_explicit_checkpoint_and_bf16_overrides() {
        let (_directory, mut args, checkpoint, cfg) = qualified_fixture();
        args.weight_policy = WeightPolicyArg::Checkpoint;
        let native = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(native.head, MimoProjectionRepresentation::Bf16);
        assert_eq!(native.draft, MimoDraftRepresentation::Bf16Only);
        assert!(native.output.values().all(|&format| format == MimoProjectionRepresentation::Bf16));
        validate_resolved_replay(&native, true).unwrap();
        args.fp8_head = Some(true);
        assert_eq!(resolve_weight_formats(&args, &checkpoint, &cfg).unwrap().head, MimoProjectionRepresentation::Fp8);
        args.weight_policy = WeightPolicyArg::Auto; args.fp8_head = Some(false); args.fp8_o_proj = Some(false);
        args.draft_representation = Some(DraftRepresentationArg::Bf16Only);
        let explicit = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!((explicit.head, explicit.draft), (MimoProjectionRepresentation::Bf16, MimoDraftRepresentation::Bf16Only));
        assert!(explicit.output.values().all(|&format| format == MimoProjectionRepresentation::Bf16));
    }

    #[test]
    fn external_or_explicit_checkpoint_draft_does_not_inherit_target_conversion() {
        let (_directory, mut args, checkpoint, cfg) = qualified_fixture();
        args.draft_representation = Some(DraftRepresentationArg::Checkpoint);
        assert_eq!(resolve_weight_formats(&args, &checkpoint, &cfg).unwrap().draft, MimoDraftRepresentation::Bf16Only);
        args.draft_representation = None;
        let external = tempfile::tempdir().unwrap();
        for name in ["config.json", "dflash_draft_model.safetensors"] {
            std::fs::copy(checkpoint.snapshot.join("dflash").join(name), external.path().join(name)).unwrap();
        }
        args.draft = Some(external.path().into());
        let selected = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(selected.head, MimoProjectionRepresentation::Bf16);
        assert_eq!(selected.draft, MimoDraftRepresentation::Fp8Only);
    }

    #[test]
    fn embedded_drafter_alias_keeps_qualified_default_but_mtp_keeps_source() {
        let (directory, mut args, mut checkpoint, cfg) = qualified_fixture();
        let alias = directory.path().join("embedded-draft-alias");
        std::os::unix::fs::symlink(checkpoint.snapshot.join("dflash"), &alias).unwrap();
        args.draft = Some(alias);
        args.mtp = 1;
        for (suffix, shape) in [
            ("self_attn.o_proj", vec![cfg.hidden, cfg.heads * cfg.v_head_dim]),
            ("eh_proj", vec![cfg.hidden, 2 * cfg.hidden]),
            ("enorm", vec![cfg.hidden]), ("hnorm", vec![cfg.hidden]),
            ("final_layernorm", vec![cfg.hidden]),
        ] {
            checkpoint.tensors.push(CheckpointTensor { shard:"header-only.safetensors".into(),
                meta: SafetensorsTensorMetadata { name:format!("model.mtp.layers.0.{suffix}.weight"),
                    dtype:DType::Bf16, shape, byte_offset:0, byte_length:0 } });
        }
        checkpoint.tensors.sort_by(|a,b| a.meta.name.cmp(&b.meta.name));
        let selected = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(selected.draft, MimoDraftRepresentation::Fp8Only);
        assert_eq!(selected.output["model.mtp.layers.0.self_attn.o_proj.weight"], MimoProjectionRepresentation::Bf16);
        assert_eq!(selected.output.values().filter(|&&format| format == MimoProjectionRepresentation::Fp8).count(), 0);
    }

    #[test]
    fn unaligned_head_retains_source_formats() {
        let (_directory, args, mut checkpoint, cfg) = qualified_fixture();
        let at = checkpoint.tensors.iter().position(|t| t.meta.name == "lm_head.weight").unwrap();
        checkpoint.tensors[at].meta.shape[1] = 6100;
        let selected = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(selected.default_policy, MimoDefaultPolicy::Checkpoint);
        assert_eq!((selected.head, selected.draft), (MimoProjectionRepresentation::Bf16, MimoDraftRepresentation::Fp8Only));
        assert!(selected.output.values().all(|&format| format == MimoProjectionRepresentation::Bf16));
    }

    #[test]
    fn full_and_sliding_kv_select_independently_with_i8_swa_default() {
        use cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats;
        use cuteafd_core::MimoKvLayout;
        let args = Command::try_parse_from(["mimo", "--snapshot", "/missing", "--native-lib", "/missing.so"])
            .unwrap().engine;
        assert_eq!(args.kv_formats(), MimoKvFormats::default());
        assert_eq!(args.draft_kv_cache, cuteafd_core::WindowedPlaneKvLayout::I8);
        for (full, full_format) in [("bf16", MimoKvLayout::Bf16), ("i8", MimoKvLayout::I8), ("i8:i8", MimoKvLayout::I8)] {
            for (swa, sliding) in [("bf16", MimoKvLayout::Bf16), ("i8", MimoKvLayout::I8), ("fp8", MimoKvLayout::Fp8)] {
                let args = Command::try_parse_from(["mimo", "--snapshot", "/missing", "--native-lib", "/missing.so",
                    "--gqa-kv-cache", full, "--swa-kv-cache", swa]).unwrap().engine;
                assert_eq!(args.kv_formats(), MimoKvFormats::legacy(full_format, sliding));
            }
        }
        // Opt-in P3-C full records are unlocked; invalid pairs and windowed i4 still fail closed.
        let parse = |flag: &str, value: &str| Command::try_parse_from(["mimo", "--snapshot", "/missing",
            "--native-lib", "/missing.so", flag, value]);
        for value in ["fp8", "i8:i4", "i4"] {
            assert!(parse("--gqa-kv-cache", value).is_ok(), "{value}");
        }
        assert!(parse("--draft-kv-cache", "i8").is_ok());
        assert!(parse("--draft-kv-cache", "i4").is_err());
        for value in ["int8", "i8:bf16", "unknown"] { assert!(parse("--gqa-kv-cache", value).is_err(), "{value}"); }
        for value in ["int8", "i4", "i8:i8", "unknown"] { assert!(parse("--swa-kv-cache", value).is_err(), "{value}"); }
        assert!(parse("--kv-cache", "i8").is_err());
    }

    #[test]
    fn checkpoint_policy_and_draft_source_selector_are_explicit_cli_options() {
        let mut args = Command::try_parse_from(["mimo", "--snapshot", "/missing", "--native-lib", "/missing.so",
            "--weight-policy", "checkpoint", "--draft-representation", "checkpoint"]).unwrap().engine;
        assert_eq!(args.weight_policy, WeightPolicyArg::Checkpoint);
        assert_eq!(args.draft_representation, Some(DraftRepresentationArg::Checkpoint));
        assert_eq!(args.draft_storage().unwrap(), MimoDraftRepresentation::Bf16Only);
        args.draft_fp8 = Some(true);
        assert!(args.draft_storage().unwrap_err().to_string().contains("conflicts with --draft-fp8"));
    }

    #[test]
    fn mixed_target_and_mtp_sources_keep_independent_resident_formats() {
        let (mut args, checkpoint, cfg) = fixture();
        args.weight_policy = WeightPolicyArg::Checkpoint;
        let selected = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap();
        assert_eq!(selected.head, MimoProjectionRepresentation::Bf16);
        assert_eq!(selected.output["model.layers.0.self_attn.o_proj.weight"], MimoProjectionRepresentation::Bf16);
        assert_eq!(selected.output["model.layers.1.self_attn.o_proj.weight"], MimoProjectionRepresentation::Fp8);
        assert_eq!(selected.output["model.mtp.layers.0.self_attn.o_proj.weight"], MimoProjectionRepresentation::Bf16);
        assert!(selected.any_fp8_output());
        assert_eq!(selected.draft, MimoDraftRepresentation::Bf16Only);
        let mut explicit = args;
        explicit.fp8_o_proj = Some(true);
        let selected = resolve_weight_formats(&explicit, &checkpoint, &cfg).unwrap();
        assert!(selected.output.values().all(|&format| format == MimoProjectionRepresentation::Fp8));
    }

    #[test]
    fn unsupported_sources_and_missing_fp8_metadata_are_named_before_native_load() {
        let (args, mut checkpoint, cfg) = fixture();
        checkpoint.tensors.retain(|t| !t.meta.name.ends_with("_scale_inv"));
        let error = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap_err();
        assert!(error.to_string().contains("model.layers.1.self_attn.o_proj.weight_scale_inv"));
        let head = checkpoint.tensors.iter_mut().find(|t| t.meta.name == "lm_head.weight").unwrap();
        head.meta.dtype = DType::F16;
        let error = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap_err();
        assert!(format!("{error:#}").contains("lm_head.weight"));
        assert!(format!("{error:#}").contains("F16"));
    }

    #[test]
    fn mtp_raw_operands_reject_wrong_dtype_shape_and_missing_headers() {
        for suffix in ["eh_proj", "enorm", "hnorm", "final_layernorm"] {
            let name = format!("model.mtp.layers.0.{suffix}.weight");
            for invalid in ["dtype", "shape", "missing"] {
                let (args, mut checkpoint, cfg) = fixture();
                let index = checkpoint.tensors.iter().position(|t| t.meta.name == name).unwrap();
                match invalid {
                    "dtype" => checkpoint.tensors[index].meta.dtype = DType::F8E4M3,
                    "shape" => checkpoint.tensors[index].meta.shape = vec![1],
                    "missing" => { checkpoint.tensors.remove(index); }
                    _ => unreachable!(),
                }
                let error = resolve_weight_formats(&args, &checkpoint, &cfg).unwrap_err();
                assert!(format!("{error:#}").contains(&name), "{invalid}: {error:#}");
                // Unused optional MTP tensors never force a target-only load
                // to reject a checkpoint that it otherwise supports.
                let mut target_only = args;
                target_only.mtp = 0;
                assert!(resolve_weight_formats(&target_only, &checkpoint, &cfg).is_ok());
            }
        }
    }

    #[test]
    fn native_modules_load_inside_the_measured_pre_baseline_window() {
        let source = include_str!("mod.rs");
        // The markers are assembled at compile time: written whole here they
        // would also match this test's own source text, which include_str!
        // reads back.
        let start = concat!("// Load only selected modules, then measure the admission",
            " baseline before tensors.");
        let end = concat!("let preflight = admission", "::preflight");
        let window = source.split_once(start).expect("module window start").1;
        let window = window.split_once(end).expect("module window end").0;
        let sampled = window.find("let after = self.library.cuda_memory_info()").unwrap();
        let native = window.find("crate::shared::inventory::preload_native_modules(&self.library)?").unwrap();
        assert!(native < sampled, "Spark intake native modules must be sampled on TP1 too (#1554)");
        assert_eq!(window.matches("preload_native_modules").count(), 1);
        assert!(crate::shared::source_paths::read_shared_source("inventory.rs").contains("library.tp2_native_initialize()"));
    }

    #[test]
    fn serving_decode_graph_misses_go_through_the_bounded_cache() {
        let source = include_str!("engine.rs");
        let miss = source.split_once("let Some(mut ticket) =")
            .expect("the serving miss asks the bounded cache").1;
        assert!(miss.trim_start().starts_with("graphs.borrow_mut().cache_ticket(&key, pinned, None)"),
            "a miss is admitted by the device cache, not a sealed startup inventory");
        let capture = source.split_once("fn graph(&self, rank: usize, key: GraphKey")
            .expect("graph body").1;
        assert!(capture.contains("cache_ticket_failed(ticket"),
            "every failed capture path cancels its ticket");
        assert!(!source.contains(concat!("note", "_eager(\"mimo_v2\"")),
            "the sealed startup policy and its miss inventory are gone");
    }
}

impl EngineArgs {
    fn kv_formats(&self) -> cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats {
        cuteafd_loader_mimo_v2::families::mimo_v2::MimoKvFormats {
            full: self.kv_cache, sliding: self.swa_kv_cache.into(),
        }
    }
}

fn parse_draft_kv(value: &str) -> Result<cuteafd_core::WindowedPlaneKvLayout, cuteafd_core::KvFormatError> {
    cuteafd_core::require_p3c_kv_serving("mimo_v2", &Default::default(), Some(value))?;
    value.parse()
}

/// Enforce the BMS open-page seal width cap (`KV_BMS_SEAL_ROWS = 64`) at every MiMo public
/// input boundary (`plan`, `EngineArgs::decode_budget`, `serve`, and `open`) before resolving
/// capacity or allocating storage.
pub fn validate_bms_decode_rows(
    kv_cache: cuteafd_core::MimoServingKvLayout,
    decode_rows: Option<u32>,
) -> Result<()> {
    if kv_cache.bms_layout().is_some() {
        if let Some(rows) = decode_rows.filter(|&rows| rows as usize > cuteafd_core::KV_BMS_SEAL_ROWS) {
            return Err(cuteafd_core::BmsError::DecodeRows(rows as usize).into());
        }
    }
    Ok(())
}

fn parse_full_kv(value: &str) -> Result<cuteafd_core::MimoServingKvLayout, cuteafd_core::KvFormatError> {
    cuteafd_core::MimoServingKvLayout::full(value.parse()?)
}

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Directory with tokens.bin, layerNN.bin and logits.bin from
    /// python/reference/families/mimo_v2/mimo_v2/golden.py.
    #[arg(long)]
    pub golden: PathBuf,
    /// Prefill only the first N tokens, then feed the rest through decode
    /// steps of --step-rows rows (teacher-forced), comparing their rows.
    #[arg(long)]
    pub prefill: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub step_rows: usize,
    /// Feed each layer the golden output of the previous one (prefill only),
    /// so every layer's cosine measures that layer alone.
    #[arg(long)]
    pub teacher_force: bool,
    /// Prefill in chunks of this many rows (checks prefill after cached rows).
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    /// Score every prefill row against the golden logits: top-1 agreement,
    /// next-token accuracy and mean NLL of the prompt's next tokens (the
    /// golden's `mean_nll`).
    #[arg(long)]
    pub nll: bool,
    /// Write tokens.bin and complete FP32 logits.bin rows from the served unit
    /// executor to a new directory for same-cut byte-identity qualification.
    #[arg(long, requires = "nll", conflicts_with_all = ["timing", "teacher_force", "resume_at",
        "token_check", "greedy_digest", "draft_oracle", "draft_replay", "mtp_oracle", "packed_check"])]
    pub save_logits: Option<PathBuf>,
    /// Skip the per-layer comparison (each layer's rows are otherwise copied
    /// back), so prefill and decode times are the engine's.
    #[arg(long)]
    pub timing: bool,
    /// Score the decode steps' logits without the per-layer comparison (decode
    /// then runs as served: captured graph segments unless --decode-graphs false).
    #[arg(long, conflicts_with = "timing")]
    pub decode_nll: bool,
    /// Capture every decode segment shape (1..=64 rows) first, as serve-mimo does
    /// before it is ready; reports the time and the graphs captured later anyway.
    #[arg(long)]
    pub capture_graphs: bool,
    /// Then time this many prefills of --bench-prefill-tokens tokens (the
    /// golden prompt repeated, in chunks of --prefill-rows) on fresh sequences.
    #[arg(long, default_value_t = 0)]
    pub bench_prefill: usize,
    #[arg(long, default_value_t = 4096)]
    pub bench_prefill_tokens: usize,
    /// With --draft: run only the drafter on the golden taps at the anchors of
    /// python/reference/families/mimo_v2/mimo_dflash/reference.py's output directory, compare
    /// drafts, and score them against the golden text and greedy targets.
    #[arg(long, requires = "draft")]
    pub draft_oracle: Option<PathBuf>,
    /// With --draft: replay the drafter alone on the golden taps, drafting
    /// after every token from this position on, BF16 and FP8 (acceptance
    /// against the text and the golden greedy picks, draft time).
    #[arg(long)]
    pub draft_replay: Option<usize>,
    /// With --mtp: run only the MTP drafter on the golden's last-layer rows at
    /// the anchors of python/reference/families/mimo_v2/mimo_mtp/reference.py's output
    /// directory, compare with its predictions and score acceptance.
    #[arg(long)]
    pub mtp_oracle: Option<PathBuf>,
    /// Prefix-cache restore check at token P: prefill the first P tokens, capture their
    /// snapshot (shared pages, the copied tail page, the SWA/MTP mark), restore it into a
    /// second sequence with its own ring, prefill the rest in both, and compare every layer's
    /// rows, the logits and the KV state byte for byte (a restore must be exact). Chunks of
    /// --prefill-chunk rows; a straight prefill without the boundary at P is reported too.
    #[arg(long)]
    pub resume_at: Option<usize>,
    /// Compare N (2 to 10) mixed-length packed prefills with independent passes,
    /// then replace one partner at fixed geometry. Checks logits, KV bytes and
    /// frontiers on every rank; requires every layer and enough request rings.
    #[arg(long, conflicts_with_all = ["resume_at", "token_check", "greedy_digest", "teacher_force",
        "draft_oracle", "draft_replay", "mtp_oracle"])]
    pub packed_check: Option<usize>,
    /// Token I/O gate after the golden prompt (--prefill N truncates it),
    /// then stop: the resident embedding table against the shard, device
    /// against host greedy selection over this many decode steps, and device
    /// against host sampling.
    #[arg(long)]
    pub token_check: Option<usize>,
    /// Greedy-decode this many tokens after the golden prompt and print the
    /// tokens and an FNV-1a digest of every step's logits bits (bit-identity
    /// between builds), then stop. With --mtp N also MTP-speculative.
    #[arg(long)]
    pub greedy_digest: Option<usize>,
}

/// Immutable source-header selections shared by admission and allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedWeightFormats {
    pub default_policy: MimoDefaultPolicy,
    pub head: MimoProjectionRepresentation,
    pub output: std::collections::BTreeMap<String, MimoProjectionRepresentation>,
    pub draft: MimoDraftRepresentation,
}

impl ResolvedWeightFormats {
    fn resolved_settings(&self) -> cuteafd_bench::context::ResolvedSettings {
        cuteafd_bench::context::ResolvedSettings::default()
            .value("fp8-head", self.head == MimoProjectionRepresentation::Fp8)
            .value("fp8-o-proj", if self.output.values().all(|v| *v == MimoProjectionRepresentation::Fp8) { "true" }
                else if self.any_fp8_output() { "mixed" } else { "false" })
            .value("draft-fp8", self.draft == MimoDraftRepresentation::Fp8Only)
            .value("draft-representation", if self.draft == MimoDraftRepresentation::Fp8Only { "fp8-only" } else { "bf16-only" })
    }
    pub fn any_fp8_output(&self) -> bool {
        self.output.values().any(|&format| format == MimoProjectionRepresentation::Fp8)
    }
}

fn validate_resolved_replay(formats: &ResolvedWeightFormats, replay: bool) -> Result<()> {
    ensure!(!replay || (formats.head == MimoProjectionRepresentation::Bf16
        && formats.draft == MimoDraftRepresentation::Bf16Only),
        "--draft-replay requires separately loaded BF16 head/drafter; use --weight-policy checkpoint or explicit --fp8-head false --draft-representation bf16-only; FP8-only weights have no BF16 fallback");
    Ok(())
}

fn projection_source(checkpoint: &Checkpoint, name: &str, fp8: Option<bool>) -> Result<MimoProjectionRepresentation> {
    let index = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name))
        .map_err(|_| anyhow::anyhow!("checkpoint has no {name}"))?;
    let source = &checkpoint.tensors[index].meta;
    let selected = MimoProjectionRepresentation::from_source(source.dtype.clone(), fp8)
        .with_context(|| format!("{name}: cannot select a source-faithful projection"))?;
    ensure!(source.shape.len() == 2 && source.shape.iter().all(|&n| n > 0),
        "{name}: projection requires a nonempty [N,K] checkpoint tensor");
    ensure!(selected != MimoProjectionRepresentation::Fp8 || source.shape[1] %128 == 0,
        "{name}: selected FP8 representation requires K divisible by128");
    if source.dtype == cuteafd_core::DType::F8E4M3 {
        let scale_name = format!("{name}_scale_inv");
        let index = checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(&scale_name))
            .map_err(|_| anyhow::anyhow!("{name}: FP8 source requires checkpoint tensor {scale_name}"))?;
        let scale = &checkpoint.tensors[index].meta;
        ensure!(source.shape[1] %128 == 0 && scale.dtype == cuteafd_core::DType::F32
            && scale.shape.len() == 2 && scale.shape[1] == source.shape[1] /128,
            "{name}: FP8 projection needs a supported FP32 block grid in {scale_name}, found {:?} {:?}",
            scale.dtype, scale.shape);
        weights::scale_rows(name, source.shape[0], scale.shape[0])?;
    }
    Ok(selected)
}

fn resolve_weight_formats(args: &EngineArgs, checkpoint: &Checkpoint, cfg: &MimoV2Config) -> Result<ResolvedWeightFormats> {
    let default_policy = if args.weight_policy == WeightPolicyArg::Checkpoint {
        MimoDefaultPolicy::Checkpoint
    } else { weight_policy::default_policy(checkpoint, cfg) };
    let default_fp8 = (default_policy == MimoDefaultPolicy::Fp8).then_some(true);
    let head = projection_source(checkpoint, "lm_head.weight", args.fp8_head.or(default_fp8))?;
    let names = (0..args.layers.unwrap_or(cfg.layers).min(cfg.layers))
        .map(|layer| format!("model.layers.{layer}.self_attn.o_proj.weight"))
        .chain((0..args.mtp).map(|layer| format!("model.mtp.layers.{layer}.self_attn.o_proj.weight")));
    let mut output = std::collections::BTreeMap::new();
    for name in names {
        let selected = projection_source(checkpoint, &name, args.fp8_o_proj.or(default_fp8))?;
        ensure!(args.split_device.is_none() || name.starts_with("model.mtp.") || selected != MimoProjectionRepresentation::Bf16
            || checkpoint.tensors.iter().find(|t| t.meta.name == name)
                .is_some_and(|t| t.meta.dtype == cuteafd_core::DType::Bf16),
            "{name}: explicit FP8-source to BF16 o_proj conversion under head split needs a native sliced dequant loader; checkpoint-format selection preserves FP8 without this conversion");
        output.insert(name, selected);
    }
    // MTP extras are uploaded verbatim into BF16 kernels. Check their source
    // contract even when memory admission is disabled (e.g. golden/oracle
    // commands), before loading the native library or allocating any weights.
    for layer in 0..args.mtp {
        for (suffix, shape) in [
            ("eh_proj", vec![cfg.hidden, 2 * cfg.hidden]),
            ("enorm", vec![cfg.hidden]),
            ("hnorm", vec![cfg.hidden]),
            ("final_layernorm", vec![cfg.hidden]),
        ] {
            let name = format!("model.mtp.layers.{layer}.{suffix}.weight");
            let index = checkpoint.tensors.binary_search_by(|t| t.meta.name.cmp(&name))
                .map_err(|_| anyhow::anyhow!("checkpoint has no {name}"))?;
            let source = &checkpoint.tensors[index].meta;
            ensure!(source.dtype == cuteafd_core::DType::Bf16 && source.shape == shape,
                "{name}: MTP raw operand requires checkpoint BF16 {shape:?}, found {:?} {:?}; add a native-format reader/kernel before using this source",
                source.dtype, source.shape);
        }
    }
    let native_draft = args.draft.as_deref().map(dflash::drafter_dir)
        .map(|dir| dflash::checkpoint_representation(&dir)).transpose()?;
    let draft = if args.draft_representation == Some(DraftRepresentationArg::Checkpoint) {
        args.draft_storage()?;
        native_draft.unwrap_or(MimoDraftRepresentation::Bf16Only)
    } else if args.draft_representation.is_none() && args.draft_fp8.is_none() {
        // Drafter precision cannot change committed tokens; FP8 drafts are faster
        // (measured with the target default above), so BF16 drafters convert.
        match native_draft.unwrap_or(MimoDraftRepresentation::Bf16Only) {
            MimoDraftRepresentation::Bf16Only if args.weight_policy != WeightPolicyArg::Checkpoint
                && weight_policy::default_draft_fp8(cfg) => MimoDraftRepresentation::Fp8Only,
            native => native,
        }
    } else { args.draft_storage()? };
    let selected = ResolvedWeightFormats { default_policy, head, output, draft };
    selected.resolved_settings().publish();
    Ok(selected)
}

pub struct Opened {
    pub catalog: Option<cuteafd_loader_placement::OfficialV41Catalog>,
    pub checkpoint: Checkpoint,
    pub cfg: MimoV2Config,
    pub library: std::sync::Arc<NativeLibrary>,
    pub weight_formats: ResolvedWeightFormats,
}

pub fn open(args: &EngineArgs) -> Result<Opened> {
    open_checked(args, false)
}

fn open_checked(args: &EngineArgs, bf16_replay: bool) -> Result<Opened> {
    cuteafd_loader_plan::plan::resolve_decode_lanes("mimo_v2", Some(args.decode_lanes), args.rings as u64, 1)?;
    validate_bms_decode_rows(args.kv_cache, args.decode_rows.as_option())?;
    // Validate immutable representation, capacity and kernel alignment before
    // the native module or any device allocation is admitted.
    args.draft_storage()?;
    let cfg = MimoV2Config::read(&args.snapshot)?;
    cuteafd_bench::context::set_family(cfg.family_id());
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_mimo_v2::FAMILIES, &args.snapshot,
        args.local_experts && !args.skip_experts, args.mtp > 0)?;
    let weight_formats = resolve_weight_formats(args, &checkpoint, &cfg)?;
    validate_resolved_replay(&weight_formats, bf16_replay)?;
    if let Some(path) = &args.draft {
        let draft = dflash::DflashConfig::read(&dflash::drafter_dir(path))?;
        args.draft_capacity(draft.block)?;
        draft.weight_layout(weight_formats.draft)?;
    }
    tracing::info!(default_policy = ?weight_formats.default_policy,
        head = ?weight_formats.head, draft = ?weight_formats.draft,
        o_fp8_layers = weight_formats.output.values().filter(|&&format| format == MimoProjectionRepresentation::Fp8).count(),
        o_bf16_layers = weight_formats.output.values().filter(|&&format| format == MimoProjectionRepresentation::Bf16).count(),
        "selected resident weight formats");
    // The expert geometry is process-wide and must be fixed before the native
    // library loads (its expert helpers size rows from it).
    let catalog = (!args.skip_experts).then(|| {
        let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(checkpoint.view.as_ref()
            .context("MiMo coordinator checkpoint has no selected view")?, cuteafd_loader_mimo_v2::FAMILIES)?;
        cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_mimo_v2::plan::families::mimo::MIMO_V2, cuteafd_loader_plan::plan::spec::DraftOwnership::selected("mimo_v2",
            if args.mtp > 0 { "mtp" } else { "off" }))?;
        Ok::<_, anyhow::Error>(catalog)
    }).transpose()?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers);
    let shape = cuteafd_loader_io::RoutedExpertShape { layers: cfg.layers, first_layer,
        experts: cfg.experts, topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped };
    cuteafd_core::set_expert_geometry(shape.geometry()?)
        .map_err(|g| anyhow::anyhow!("expert geometry already {g:?}"))?;
    // SAFETY: the library is the cuteafd native shim built for this engine.
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
    library.cuda_set_device(args.device)?;
    Ok(Opened { catalog, checkpoint, cfg, library, weight_formats })
}

impl Opened {
    /// Builds the engine and hands it to `body`.
    pub fn with_engine<T>(&self, args: &EngineArgs, body: impl FnOnce(&engine::MimoEngine<'_>) -> Result<T>) -> Result<T> {
        self.with_engine_output(args, MimoPrefillOutput::AllRows, body)
    }

    /// Output storage is fixed before any workspace is admitted or captured.
    pub fn with_engine_output<T>(&self, args: &EngineArgs, prefill_output: MimoPrefillOutput,
        body: impl FnOnce(&engine::MimoEngine<'_>) -> Result<T>) -> Result<T> {
        self.with_engine_reserved(args, None, prefill_output, |engine, _| body(engine))
    }

    pub fn with_engine_reserved<T>(&self, args: &EngineArgs,
        serving: Option<(&crate::shared::prefix::PrefixArgs, usize)>, prefill_output: MimoPrefillOutput,
        body: impl FnOnce(&engine::MimoEngine<'_>, Option<cuteafd_hostcache::config::Config>) -> Result<T>) -> Result<T> {
        self.with_engine_reserved_media(args, serving, Default::default(), prefill_output, body)
    }
    pub(super) fn with_engine_reserved_media<T>(&self, args: &EngineArgs,
        serving: Option<(&crate::shared::prefix::PrefixArgs, usize)>, media: crate::shared::experts::rtx::dense::Records,
        prefill_output: MimoPrefillOutput,
        body: impl FnOnce(&engine::MimoEngine<'_>, Option<cuteafd_hostcache::config::Config>) -> Result<T>) -> Result<T> {
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let shape = admission::resolved_prefill_shape(usize::from(args.peers.is_some()),
            args.prefill_rows, args.prefill_waves)?;
        let depth = shape.waves as usize;
        let mut resolved = args.clone();
        resolved.rings = cuteafd_core::concurrency::request_slots(
            serving.map_or(1, |(_, concurrency)| concurrency) as u64, resolved.rings as u64) as usize;
        resolved.prefill_rows = shape.unit_rows as usize;
        resolved.prefill_waves = depth;
        engine::prefill_span_rows(resolved.prefill_span_rows, resolved.prefill_rows)?;
        if resolved.max_context == 0 {
            resolved.max_context = cuteafd_loader_placement::serving_capacity::checkpoint_context_limit(&self.checkpoint.config)?
                .context("MiMo checkpoint lacks full-context capability")?.try_into()?;
        }
        if resolved.token_io.embed_placement.is_none() {
            let (_, total) = self.library.cuda_memory_info()?;
            resolved.token_io.embed_placement = Some(if total <= 32usize << 30 {
                crate::shared::token_io::EmbedPlacement::Host
            } else { crate::shared::token_io::EmbedPlacement::Gpu });
            tracing::info!(total, embedding=?resolved.token_io.embed_placement, "selected MiMo automatic embedding placement before admission");
        }
        let args = &resolved;
        let programs = self.library.programs()?.with_manifest(&args.manifest)?;
        let split_device = split::requested_device(&self.cfg, args.device, args.split_device,
            |name| programs.spec(name).is_ok())?;
        let split_device = crate::shared::peer_split::probed_device(&self.library, args.device, split_device)?;
        cuteafd_bench::context::set_resolved("split-device", &split_device.map_or_else(|| "none".into(), |device| device.to_string()));
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&args.manifest)?)?;
        self.cfg.validate_program_manifest(&manifest, if split_device.is_some() { 2 } else { 1 })?;
        if split_device.is_some() {
            self.library.peer_abort_available().context("MiMo head split needs the terminal-abort native ABI")?;
        }
        if args.peers.is_some() && !args.skip_experts && !args.local_experts
            && self.cfg.dense.iter().take(args.layers.unwrap_or(self.cfg.layers)).any(|&dense| !dense) {
            self.library.rdma_rc_endpoint_quiesce_available()
                .context("MiMo Spark terminal ownership needs fallible QP quiescence before allocation")?;
        }
        if self.weight_formats.head == MimoProjectionRepresentation::Fp8 {
            let name = format!("{}_head_fp8", self.cfg.program_family()?);
            let spec = programs.spec(&name).with_context(|| format!(
                "FP8-only MiMo target head requires {name}; export the16-row head program before loading weights"))?;
            ensure!(spec.capacity_rows >= head::FP8_HEAD_ROWS as u32 && spec.pointers == ["x", "w_fp8", "scale", "logits"],
                "{name}: FP8-only head requires capacity16 and x,w_fp8,scale,logits operands");
        }
        if self.weight_formats.any_fp8_output() {
            let mut geometries = vec![self.cfg.program_family()?];
            if split_device.is_some() { geometries.push(self.cfg.head_split(2)?.program_family()?); }
            for geometry in geometries {
                for (cap, scale) in [(args.decode_capacity()?.program_cap(), "w_o_scale"), ("m4096", "w_o_kscale")] {
                    let name = format!("{geometry}_o_w8_{cap}");
                    let spec = programs.spec(&name).with_context(|| format!(
                        "FP8-only MiMo o_proj requires {name}; export fp8_only output siblings before loading weights"))?;
                    ensure!(spec.pointers == ["attn", "w_o_fp8", scale, "out", "scratch"],
                        "{name}: FP8-only output ABI must contain no BF16 w_o operand");
                }
            }
        }
        if args.kv_formats().requires_p3c() {
            let mut families = vec![self.cfg.program_family()?];
            if split_device.is_some() { families.push(self.cfg.head_split(2)?.program_family()?); }
            // BMS pages fail closed first, naming every program this build lacks; the pages a
            // launch seals are its geometry family's (the head-split share under a split).
            let seal_family = *families.last().context("MiMo program families")?;
            bms::require_kernels(args.kv_formats(), &families, seal_family, |name| programs.spec(name).is_ok())?;
            args.kv_formats().validate_p3c_programs(&families, args.decode_capacity()?, |name| programs.spec(name).is_ok())?;
        }
        let mut geometries = vec![self.cfg.program_family()?];
        if split_device.is_some() { geometries.push(self.cfg.head_split(2)?.program_family()?); }
        decode_inventory::require(args.decode_capacity()?, &geometries, args.kv_formats(),
            self.weight_formats.output.values().any(|&format| format == MimoProjectionRepresentation::Bf16),
            self.weight_formats.any_fp8_output(),
            |name| programs.spec(name).ok().map(|spec| spec.capacity_rows))?;
        let prefix_draft = serving.is_some_and(|(prefix, _)| prefix.keeps_draft());
        // Load only selected modules, then measure the admission baseline before tensors.
        // The configured bound remains a sanity cap, not a reserved GiB.
        let module_bound = cuteafd_loader_mimo_v2::families::mimo_v2::admission::tensor_bytes("MiMo module sanity bound", &[args.runtime_reserve_mib, 1 << 20])?;
        let bind_live = args.binds_live_twins(&self.cfg, 1 + usize::from(split_device.is_some()), &programs, &self.library)?;
        for device in std::iter::once(args.device).chain(split_device) {
            crate::shared::peer_split::on_device(&self.library, device, || {
                let before = self.library.cuda_memory_info()?.0;
                let family = self.cfg.program_family()?;
                let split_cfg = self.cfg.head_split(if split_device.is_some() { 2 } else { 1 })?;
                let selected = cuteafd_core::coordinator_programs::CoordinatorPrograms {
                    family, split_family: Some(split_cfg.program_family()?),
                };
                programs.load_matching(|name| selected.contains(name)
                    && args.kv_formats().preloads(name, bind_live))?;
                crate::shared::inventory::preload_native_modules(&self.library)?;
                let after = self.library.cuda_memory_info()?.0;
                let module_bytes = before.saturating_sub(after) as u64;
                ensure!(module_bytes <= module_bound,
                    "MiMo GPU {} module load used {} B, exceeding the module sanity bound {} B before weights",
                    device, module_bytes, module_bound);
                tracing::info!(device, module_bytes, bound_bytes = module_bound,
                    "MiMo measured module allocation; capture/constraint bound remains unqualified");
                Ok(())
            })?;
        }
        let preflight = admission::preflight(self, args, &programs, split_device, bind_live, serving, prefill_output, prefix_draft, cuteafd_loader_placement::placement::planner::Context::resolve(resolved.max_context as u64, requested_context))?;
        resolved.max_context = usize::try_from(preflight.capacity.effective_max_context_tokens)?;
        cuteafd_bench::context::set_rtx_expert_layers(preflight.placement.onboard_layers);
        resolved.prefill_rows = preflight.prefill_rows;
        resolved.prefill_waves = usize::try_from(preflight.working_set.prefill_lanes)?;
        cuteafd_bench::context::ResolvedSettings::placement(&preflight.placement).publish();
        cuteafd_bench::context::ResolvedSettings::default()
            .value("max-context-tokens", resolved.max_context).value("prefill-rows", resolved.prefill_rows)
            .value("prefill-waves", resolved.prefill_waves).value("prefill-span-rows", resolved.prefill_span_rows)
            .value("embedding-placement", format!("{:?}", resolved.token_io.embed_placement.unwrap()).to_lowercase()).publish();
        let args = &resolved;
        let draft_dir = args.draft.as_deref().map(dflash::drafter_dir);
        let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
        let draft_file = draft_dir.as_deref().map(|dir| -> Result<_> {
            Ok(if PushPolicy::for_snapshot(dir)? == PushPolicy::Mount { Some(dflash::prefetch(dir)) } else { None })
        }).transpose()?.flatten();
        let stream_owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
            crate::shared::memory::device::Device { library: &self.library, id: args.device })?);
        let stream = stream_owner.raw;

        let peer_stream_owner = match split_device {
            Some(device) => {
                // Peer access both ways first: the loader slices weights over peer copies.
                self.library.cuda_enable_peer(device)?;
                self.library.cuda_set_device(device)?;
                let peer_enabled = self.library.cuda_enable_peer(args.device);
                self.library.cuda_set_device(args.device)?;
                peer_enabled?;
                let owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
                    crate::shared::memory::device::Device { library: &self.library, id: device })?);
                Some((device, owner))
            }
            None => None,
        };
        let peer_stream = peer_stream_owner.as_ref().map(|(device, owner)| (*device, owner.raw));
        let started = Instant::now();
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let loader = weights::MimoLoader { library: &self.library, checkpoint: &self.checkpoint, stream,
            checkpoint_tp: cuteafd_loader_mimo_v2::families::mimo_v2::checkpoint_tp(&args.snapshot)?,
            fp8_head: self.weight_formats.head == MimoProjectionRepresentation::Fp8,
            output_formats: &self.weight_formats.output,
            fp8_scales: args.fp8_scales, device: args.device,
            peers: peer_stream.iter().map(|&(device, stream)| crate::shared::peer_split::RankDevice { device, stream }).collect(),
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(&self.library)),
            transient: Default::default(), arenas: Default::default() };
        use crate::shared::experts::rtx::push::{CoordinatorPush, PushPolicy};
        let mut pushed_experts = None;
        let embed_placement = args.token_io.embed_placement.context("MiMo embedding placement must resolve before admission")?;
        let prepare_push = |sparks: usize| -> Result<_> {
            let devices: Vec<_> = std::iter::once(args.device).chain(peer_stream.map(|(d, _)| d))
                .map(|id| crate::shared::memory::device::Device { library: &self.library, id }).collect();
            let load = std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::push(&self.library));
            let planning = weights::MimoLoader { dense: load.clone(), ..loader.clone() };
            let (loaded, mut records) = crate::shared::experts::rtx::dense::recording(||
                planning.with_embedding(&self.cfg, layers, args.mtp, self.embed_source()?, embed_placement))?;
            records.extend(load.sink.as_ref().context("push sink")?.take_all());
            records.extend(media.clone());
            let dense = crate::shared::experts::rtx::dense::plan_records(&args.snapshot, records, &devices, sparks)?;
            let experts = coordinator_push_experts(preflight.placement.tp2,
                &preflight.placement.expert_ranges, &preflight.working_set.rtx_layers,
                preflight.expert_resident_bytes, devices.len())?;
            let view = self.checkpoint.view.as_ref().context("MiMo push requires selected checkpoint view")?;
            let prepared = if sparks == 0 {
                (CoordinatorPush::prepare_alone_view(view, self.catalog.as_ref(), devices.len(), experts)?, None)
            } else {
                let (push, streams, ranks) = CoordinatorPush::prepare_view(view,
                    self.catalog.as_ref(), devices.len(), experts)?;
                (push, Some((streams, ranks)))
            };
            Ok((prepared, (loaded, planning.transient.clone(), dense, devices)))
        };
        let mut coordinator_push = None;
        let admission = if args.peers.is_some() {
            let peers = args.peers.as_deref().context("worker admission needs Spark peers")?
                .split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
            let geometry = cuteafd_core::ExpertGeometry { hidden: u32::try_from(self.cfg.hidden)?,
                experts: u32::try_from(self.cfg.experts)?, topk: u32::try_from(self.cfg.topk)?,
                intermediate: u32::try_from(self.cfg.moe_intermediate)?, layers: u32::try_from(self.cfg.layers)?,
                activation: cuteafd_core::ExpertActivation::SiluUnclamped };
            let capacity = u32::try_from(engine::expert_capacity(args.prefill_rows, args.decode_capacity()?))?;
            // Decode and prefill bind distinct endpoints on one owner.
            let catalog = self.catalog.as_ref().context("MiMo Spark admission requires routed expert headers")?;
            let lanes = preflight.working_set.prefill_lanes;
            let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("mimo_v2",
                &cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?.exports(), None,
                u64::from(capacity), lanes)?;
            let model = cuteafd_transport::worker_selection::ModelAdmission::new(
                cuteafd_loader_mimo_v2::families::mimo_v2::admission::spark_endpoints(
                    args.prefill_rows, args.expert_input.into(), args.decode_capacity()?)?.to_vec(),
                crate::shared::placement::spark_rings(64 << 20)?, executions)?;
            let admission = crate::shared::placement::SparkAdmission::plan_view(self.checkpoint.view.as_ref().context("MiMo Spark admission requires selected checkpoint view")?, geometry, self.catalog.as_ref(),
                &preflight.working_set, peers.len(), model)?;
            let ranks = if admission.coordinator_pushes() { push_policy.plan(|| {
                prepare_push(peers.len())
            })? } else { None }.and_then(|((push, ranks), planned)| {
                coordinator_push = Some((push, peers.len(), planned));
                ranks
            });
            Some(admission.start_with(&peers, ranks)?)
        } else { None };
        // Idle peers still acknowledge the model identity. If every routed layer
        // is onboarded, coordinator operands form their own standalone group.
        if coordinator_push.is_none() {
            if let Some(((push, _), planned)) = push_policy.plan(|| prepare_push(0))? {
                coordinator_push = Some((push, 0, planned));
            }
        }
        let (embedding, ((model, mut shares), mtp_weights)) = crate::shared::placement::load_while_admitting(admission, || {
            let Some((push, sparks, (loaded, transient, dense, devices))) = coordinator_push.take() else {
                return loader.with_embedding(&self.cfg, layers, args.mtp, self.embed_source()?, embed_placement);
            };
            let split = crate::shared::memory::load_timing::Split::start();
            let (pushed, ()) = push.receive_with(devices, self.catalog.as_ref(), sparks, Some(Ok(dense)), || ());
            pushed_experts = push_policy.committed(pushed)?;
            // Target, predictor and GPU embedding bytes all commit before their owners publish.
            transient.borrow_mut().clear();
            split.log("mimo dense, MTP and onboarded expert push");
            Ok(loaded)
        })?;
        loader.release_transient();
        if crate::shared::inventory::startup_probe_enabled() {
            let physical = std::iter::once(args.device).chain(peer_stream.map(|(d, _)| d)).collect::<Vec<_>>();
            let devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?;
            let mut census = crate::shared::memory::receipts::Census::default();
            census.owners(model.allocation_receipts(&shares, &mtp_weights, devices)?);
            census.owners(embedding.allocation_receipts(devices, "mimo.embedding")?);
            census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
            crate::shared::inventory::startup_probe(&self.library, &physical, "mimo_v2/weights-loaded",
                crate::shared::inventory::StartupEvidence { census: Some(&census), ..Default::default() })?;
        }
        let mtp = if args.mtp > 0 {
            let started = Instant::now();
            let zeroed = |bytes: usize, tag: crate::shared::memory::Tag| -> Result<crate::shared::memory::DeviceAllocation<'_>> {
                let allocation = crate::shared::memory::DeviceAllocation::new(&self.library, bytes.max(256), tag)?;
                self.library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
                Ok(allocation)
            };
            let scratch = |bytes: usize| zeroed(bytes, crate::shared::memory::Tag::drafter_workspace("mimo/mtp-workspace"));
            let (h, record) = (self.cfg.hidden, self.cfg.record_bytes(cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Sliding,
                args.kv_formats()));
            let stages = mtp_weights.into_iter().map(|weights| -> Result<mtp::MtpStage<'_>> {
                let [eh, enorm, hnorm, final_norm] = weights.extras;
                Ok(mtp::MtpStage { layer: weights.layer, eh, enorm, hnorm, final_norm,
                    ring: zeroed(args.rings * engine::RING_ROWS * record, crate::shared::memory::Tag::drafter_kv("mimo/mtp-rings"))? })
            }).collect::<Result<Vec<_>>>()?;
            let rows = args.decode_capacity()?.rows();
            let drafter = mtp::MtpDrafter { projection: cuteafd_ffi::draft_projection::DraftProjections::load(&programs, &[(2 * h, h)], rows)?, stages,
                hidden: zeroed(args.rings * mtp::HIDDEN_ROWS * h * 2, crate::shared::memory::Tag::drafter_kv("mimo/mtp-hidden-rings"))?,
                embed: scratch(rows * h * 2)?, rows_h: scratch(rows * h * 2)?, normed_e: scratch(rows * h * 2)?,
                normed_h: scratch(rows * h * 2)?, cat: scratch(rows * 2 * h * 2)?,
                ext: std::cell::RefCell::new(vec![vec![0; args.mtp]; args.rings]),
                ids: scratch((1 + args.mtp) * rows * 4)?, index: scratch(rows * 4)? };
            tracing::info!(stages = args.mtp, elapsed_ms = started.elapsed().as_millis() as u64, "MTP drafter resident");
            Some(drafter)
        } else {
            None
        };
        let bytes: usize = model.layers.iter().map(|l| l.bytes()).sum::<usize>() + model.norm.buffer.bytes
            + model.head.bytes();
        let peer_bytes: usize = shares.iter().flatten().map(|l| l.bytes()).sum();
        tracing::info!(layers, elapsed_ms = started.elapsed().as_millis() as u64,
            gib = format!("{:.2}", bytes as f64 / (1u64 << 30) as f64),
            split_gib = format!("{:.2}", peer_bytes as f64 / (1u64 << 30) as f64),
            "MiMo coordinator weights resident after Spark admission (elapsed includes wait)");
        let pages = usize::try_from(preflight.capacity.allocated_gpu_kv_tokens)? / engine::PAGE_ROWS;
        let mut engine = engine::MimoEngine::new(&self.library, &programs, self.cfg.clone(), model, std::rc::Rc::clone(&stream_owner),
            args.max_context, args.prefill_rows, args.prefill_span_rows, pages, args.rings, embedding, args.kv_formats(), prefill_output,
            args.decode_capacity()?)?;
        engine.set_decode_budget(args.decode_budget()?)?;
        engine.max_pool_tokens_no_onboard = preflight.placement.max_pool_tokens_no_onboard;
        engine.prefill_unit_waves = args.prefill_waves;
        // Once an engine exists, setup and body failures share the same terminal
        // retirement path. Pre-engine loader ownership is a separate boundary.
        let result = (|| -> Result<T> {
            engine.expert_usage = preflight.expert_usage.map(|geometry| cuteafd_ffi::expert_usage::ExpertUsage::new(
                &self.library, geometry, &[cuteafd_ffi::expert_usage::UsageDevice { logical: 0, cuda: args.device }],
                args.expert_usage_reader.clone())).transpose()?;
            engine.prefill_w8a8 = !args.prefill_w8a16;
            engine.output_fp8_decode = args.fp8_decode;
            engine.graph_layout = Some(preflight.graph_layout.clone());
            engine.decode_graphs = preflight.graph_layout.enabled;
            {
                use cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention;
                let kv = args.kv_formats();
                let per_token: usize = self.cfg.attention.iter().take(layers).filter(|a| **a == MimoAttention::Full)
                    .map(|_| self.cfg.record_bytes(MimoAttention::Full, kv)).sum();
                let ring_bytes: usize = self.cfg.attention.iter().take(layers).filter(|a| **a == MimoAttention::Sliding)
                    .map(|_| self.cfg.record_bytes(MimoAttention::Sliding, kv) * engine::RING_ROWS).sum();
                tracing::info!(gqa_kv_cache = %args.kv_cache.label(), swa_kv_cache = %args.swa_kv_cache, pool_tokens = pages * engine::PAGE_ROWS,
                    bytes_per_token = per_token, tokens_per_gib = (1usize << 30) / per_token.max(1),
                    ring_mib_per_sequence = format!("{:.2}", ring_bytes as f64 / (1u64 << 20) as f64), "MiMo KV records");
            }
            engine.request_buckets(args.decode_graph_buckets, bind_live);
            if let Some((device, ref peer_owner)) = peer_stream_owner {
                engine.attach_peer(device, std::rc::Rc::clone(peer_owner), shares.pop().context("head-split shares")?,
                    usize::try_from(preflight.working_set.prefill_lanes)?)?;
            }
            engine.bind_bms()?;
            if preflight.graph_layout.enabled {
                engine.configure_graph_cache(&preflight.graph_layout.reserves,
                    &preflight.graph_layout.bootstraps, &preflight.graph_layout.policies)?;
            }
            engine.mtp = mtp;
            if let Some(dir) = &draft_dir {
                let started = Instant::now();
                let cfg = dflash::DflashConfig::read(dir)?;
                ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                    && cfg.taps.iter().all(|&l| l < self.cfg.layers), "the DFlash drafter does not fit this target");
                let file = match draft_file {
                    Some(file) => file.join().map_err(|_| anyhow::anyhow!("drafter prefetch panicked"))??,
                    None => Vec::new(),
                };
                let capacity = args.draft_capacity(cfg.block)?;
                let representation = self.weight_formats.draft;
                let device = crate::shared::memory::device::Device { library: &self.library, id: args.device };
                let exchange = args.tp2_dflash.then(|| engine.draft_exchange()).transpose()?;
                let mut devices = vec![device];
                if let Some(exchange) = &exchange {
                    devices.push(crate::shared::memory::device::Device { library: &self.library, id: exchange.device(1) });
                }
                let drafter = crate::shared::experts::rtx::push::load_alone(dir, &devices, ||
                    dflash::MimoDrafter::load(&self.library, &programs, dir, file, std::rc::Rc::clone(&stream_owner), capacity.context_slots,
                        capacity.max_batch_sequences, representation, self.weight_formats.head == MimoProjectionRepresentation::Bf16,
                        args.fp8_scales, args.draft_kv_cache, exchange))?;
                engine.drafter = Some(drafter);
                tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "DFlash drafter resident");
                if crate::shared::inventory::startup_probe_enabled() {
                    let physical = devices.iter().map(|device| device.id).collect::<Vec<_>>();
                    let mut census = crate::shared::memory::receipts::Census::default();
                    census.owners(engine.drafter.as_ref().context("DFlash drafter just loaded")?
                        .allocation_receipts(cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?)?);
                    census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
                    crate::shared::inventory::startup_probe(&self.library, &physical, "mimo_v2/drafter-loaded",
                        crate::shared::inventory::StartupEvidence { census: Some(&census), ..Default::default() })?;
                }
            }
            let moe_layers = (0..layers).filter(|&l| !self.cfg.dense[l]).collect::<Vec<_>>();
            engine.expert_input = args.expert_input;
            let remote_layers = if args.skip_experts || args.expert_window.is_some() { &moe_layers }
                else { &preflight.working_set.spark_layers };
            if let Some(experts) = self.experts(args, remote_layers, preflight.local_expert_budget,
                usize::try_from(preflight.working_set.prefill_lanes)?)? {
                engine.set_experts(experts);
            }
            if let Some(tp2) = preflight.placement.tp2 {
                use crate::shared::experts::rtx::fp8moe::Fp8MoeTp2;
                use crate::shared::memory::device::Device;
                let peer = peer_stream.context("MiMo TP2 requires two GPUs")?;
                let tensors = self.catalog.as_ref().and_then(|catalog| catalog.fp8()).context("MiMo expert headers")?;
                let devices = [Device { library: &self.library, id: args.device }, Device { library: &self.library, id: peer.0 }];
                let directory = preflight.expert_directory.as_deref().context("MiMo expert package")?;
                let layers = (tp2.first..tp2.first + tp2.layers).collect();
                let rows = engine::expert_capacity(args.prefill_rows, args.decode_capacity()?);
                let budgets = tp2.peak_bytes.map(|bytes| bytes as usize);
                let pair = match pushed_experts.take() {
                    Some(ranks) => {
                        let [left, right]: [_; 2] = ranks.try_into().map_err(|_| anyhow::anyhow!("MiMo requires two pushed ranks"))?;
                        Fp8MoeTp2::pushed_pair(devices, tensors, directory, layers, rows, budgets,
                            [left.fp8()?, right.fp8()?])?
                    }
                    None => Fp8MoeTp2::load_pair(devices, tensors, directory, layers, rows, budgets)?,
                };
                engine.install_tp2(pair)?;
            } else if preflight.placement.onboard_layers > 0 {
                let range = preflight.placement.expert_ranges[0];
                let tensors = self.catalog.as_ref().and_then(|catalog| catalog.fp8()).context("MiMo expert headers")?;
                let layer_ids: Vec<_> = (range.first..range.first + range.layers).collect();
                let coordinator = tensors.for_coordinator();
                let directory = preflight.expert_directory.as_deref().context("MiMo expert package")?;
                let rows = engine::expert_capacity(args.prefill_rows, args.decode_capacity()?);
                let local = match pushed_experts.take() {
                    Some(mut ranks) => {
                        ensure!(ranks.len() == 1, "MiMo whole expert push requires one rank");
                        crate::shared::experts::fp8::Fp8Experts::from_pushed(&self.library, &coordinator,
                            directory, &layer_ids, 1, 0, rows, range.peak_bytes as usize,
                            ranks.pop().context("MiMo pushed rank")?.fp8()?)?
                    }
                    None => crate::shared::experts::fp8::Fp8Experts::load(&self.library, tensors,
                        directory, &layer_ids, 1, 0, rows, range.peak_bytes as usize)?,
                };
                engine.set_rtx_local(local);
            }
                if let Some(budget) = args.l2.budget(&self.library, crate::shared::l2_prefetch::OTHER_DEFAULT)? {
                engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(&self.library, budget, &engine.decode_read_order())?);
            }
            engine.resolve_buckets(&preflight.graph_layout.policies)?;
            engine.configure_packing(args.prefill_packing.unwrap_or_default())?;
            if let Some(drafter) = &engine.drafter { drafter.prepare_workspace()?; }
            if serving.is_some() {
                use crate::shared::draft::report::{self, Kind};
                let physical = std::iter::once(args.device).chain(peer_stream.map(|(id, _)| id)).collect::<Vec<_>>();
                let draft_split = engine.drafter.as_ref().map(|draft| draft.is_split());
                if let Some(mut layout) = drafter_report(draft_split, engine.mtp.is_some(), &physical, &preflight.solved)? {
                    if layout.kind == Kind::Mtp {
                        use cuteafd_loader_mimo_v2::{serving_capacity::mimo_cache_geometry_for, serving_capacity::MIMO_RING_ROWS};
                        use cuteafd_loader_placement::placement::planner::independent_backing_slack;
                        let decode = args.decode_capacity()?;
                        let target = mimo_cache_geometry_for(&self.cfg, layers, physical.len(), args.kv_formats(), 0, decode)?.ranks[0];
                        let full = mimo_cache_geometry_for(&self.cfg, layers, physical.len(), args.kv_formats(), args.mtp, decode)?.ranks[0];
                        let stage = args.rings as u64 * MIMO_RING_ROWS
                            * self.cfg.record_bytes(cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Sliding, args.kv_formats()) as u64;
                        let history = args.rings as u64 * MIMO_RING_ROWS * self.cfg.hidden as u64 * 2;
                        let tail = independent_backing_slack(std::iter::repeat_n(stage, args.mtp).chain([history]))?;
                        layout.arena_bytes[0] += (full.active_state_per_sequence_bytes - target.active_state_per_sequence_bytes)
                            * args.rings as u64 + full.fixed_state_bytes - target.fixed_state_bytes + tail;
                    }
                    report::publish(layout);
                }
            }
            body(&engine, preflight.host_config)
        })();
        let submission_failed = engine.submission_failed();
        let uninstalled_peer = peer_stream.filter(|_| engine.ranks() == 1);
        let shutdown = teardown::retire_engine(uninstalled_peer.is_some(), || engine.terminal_shutdown(), || {
            // attach_peer installs its peer/exchange only after initialization
            // succeeds. Its caller still owns the created peer stream on an
            // earlier failure, so engine-only drainage cannot certify it.
            if let Some((device, peer_owned)) = uninstalled_peer {
                crate::shared::peer_split::on_device(&self.library, device, || {
                    // SAFETY: the stream is still owned by this scope; no peer
                    // wait was submitted before attach_peer installed exchange.
                    unsafe { self.library.cuda_stream_synchronize(peer_owned)?; }
                    Ok(())
                })?;
            }
            Ok(())
        }, || engine.retain_serving_storage());
        let result = match (result,shutdown) {
            (Err(primary),Err(cleanup))=> {
                tracing::error!(error=%format!("{cleanup:#}"),"terminal shutdown also failed; preserving primary body error");
                Err(primary)
            }
            (Ok(_),Err(cleanup))=>Err(cleanup),
            (result,Ok(()))=>result,
        };
        if engine.retain_queued_storage() {
            // The publisher/drain failed. Keep every device, pinned, graph,
            // transport and draft owner plus the native module loaded until
            // process teardown. No sequence counter is rewritten or reset.
            let terminal = engine.terminal_error();
            std::mem::forget(engine);
            std::mem::forget(self.library.clone());
            if let Err(error) = self.library.cuda_set_device(args.device) {
                tracing::error!(%error, "restoring device after terminal owner quarantine");
            }
            return Err(result.err().unwrap_or(terminal));
        }
        let result = body_after_shutdown(result, submission_failed, || engine.terminal_error());
        drop(engine);
        // SAFETY: both stream handles were created here and remain owned here.
        // All native/transport/copy consumers have drained before engine Drop.
        let mut stream_owner = Some(stream_owner);
        let mut peer_stream_owner = peer_stream_owner;
        unsafe {
            teardown::finish(result, peer_stream.is_some(), |step| match step {
                teardown::CleanupStep::LeadStream => {
                    self.library.cuda_set_device(args.device)?;
                    std::rc::Rc::into_inner(stream_owner.take().context("mimo lead stream already destroyed")?)
                        .context("mimo lead stream still referenced")?
                        .destroy()
                }
                teardown::CleanupStep::PeerStream => {
                    if let Some((_, peer_owner)) = peer_stream_owner.take() {
                        std::rc::Rc::into_inner(peer_owner)
                            .context("mimo peer stream still referenced")?
                            .destroy()?;
                    }
                    Ok(())
                }
                teardown::CleanupStep::RestoreDevice => self.library.cuda_set_device(args.device).map_err(Into::into),
            })
        }
    }
}

/// Normal owner retirement closes an engine too. Only a failed submission
/// invalidates a successful body result; an existing typed primary stays intact.
pub(super) fn body_after_shutdown<T>(result: Result<T>, submission_failed: bool,
    terminal_error: impl FnOnce() -> anyhow::Error) -> Result<T> {
    if submission_failed && result.is_ok() { Err(terminal_error()) } else { result }
}

impl Opened {
    /// The routed-expert source for `moe_layers`: Spark ranks (`--peers`,
    /// warmed with a full-capacity request) or the local TP1 package.
    fn experts<'s>(&'s self, args: &EngineArgs, moe_layers: &[usize], local_budget: usize, lanes: usize)
        -> Result<Option<engine::Experts<'s>>> {
        if moe_layers.is_empty() {
            return Ok(None);
        }
        if args.skip_experts {
            return Ok(Some(engine::Experts::Skip));
        }
        if args.local_experts {
            let tensors = self.catalog.as_ref().context("MiMo local expert catalog was not admitted")?
                .fp8().context("MiMo experts are the checkpoint's FP8 tensors")?;
            let directory = args.fp8_package.clone()
                .unwrap_or_else(|| crate::shared::experts::fp8::package_directory(&args.native_lib, 1, tensors.format()));
            if let Some(window) = args.expert_window {
                let experts = crate::shared::experts::fp8::Fp8Experts::load(&self.library, tensors, &directory, &[], 1, 0,
                    engine::expert_capacity(args.prefill_rows, args.decode_capacity()?), local_budget)?;
                return Ok(Some(engine::Experts::Streamed { experts: std::cell::RefCell::new(experts), tensors, window }));
            }
            let started = Instant::now();
            let local = crate::shared::experts::fp8::Fp8Experts::load(&self.library, tensors, &directory,
                &moe_layers, 1, 0, engine::expert_capacity(args.prefill_rows, args.decode_capacity()?),
                local_budget)?;
            tracing::info!(layers = moe_layers.len(), elapsed_ms = started.elapsed().as_millis() as u64,
                "MiMo FP8 experts resident on this GPU");
            return Ok(Some(engine::Experts::Local(local)));
        }
        let Some(peers) = args.peers.as_deref() else { return Ok(None) };
        let peers = peers.split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
        let spark_world = cuteafd_transport::expert::SparkWorld::canonical(peers.len())?;
        let timing = cuteafd_transport::protocol_v2_timing_from_env();
        // Bootstrap each endpoint with its own widest dtype/row shape so ring
        // admission and BF16 package validation finish before serving starts.
        let (h, topk) = (self.cfg.hidden, self.cfg.topk);
        let shape = |rows: usize, bf16: bool| -> Result<cuteafd_transport::SparkSessionShape> {
            let dtype = if bf16 { cuteafd_transport::ExpertV2Dtype::Bf16 }
                else { cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 };
            let mut shape = cuteafd_transport::SparkSessionShape::new(rows as u32, h as u32, topk as u32, dtype)?;
            shape.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(shape)
        };
        let decode = args.decode_capacity()?;
        let endpoints = cuteafd_loader_mimo_v2::families::mimo_v2::admission::spark_endpoints(
            args.prefill_rows, args.expert_input.into(), decode)?;
        let decode_shape = shape(decode.rows(), args.expert_input.bf16(true))?;
        let prefill_shape = shape(engine::expert_capacity(args.prefill_rows, decode), args.expert_input.bf16(false))?;
        let link = |endpoint: u32, waves: usize, request: &cuteafd_transport::SparkSessionShape|
            -> Result<crate::shared::spark_intake::SparkLink<'_>> {
            let capacity = endpoints[endpoint as usize].capacity;
            let label = format!("mimo/transport/endpoint-{endpoint}");
            let _owner = cuteafd_ffi::memory_ledger::owner(&label);
            let config = cuteafd_transport::TcpTransportConfig { timing,
                timeout: std::time::Duration::from_secs(120), max_frame_bytes: 64 << 20 };
            let mut link = if endpoint == 0 {
                crate::shared::spark_intake::SparkLink::new(&self.library, spark_world, &peers,
                    capacity, config, self.cfg.hidden * 2)?
            } else {
                crate::shared::spark_intake::SparkLink::new_waves(&self.library, spark_world, &peers,
                    capacity, config, self.cfg.hidden * 2, waves, capacity)?
            };
            link.bind_model_endpoint(endpoint)?;
            link.enable_terminal_ownership(self.library.clone())?;
            // Bootstrap with this endpoint's widest request, never prefill on decode.
            link.bootstrap(request)?;
            let actual = cuteafd_ffi::memory_ledger::snapshot()
                .by_owner(cuteafd_ffi::memory_ledger::Space::Device, args.device)
                .get(label.as_str()).copied().unwrap_or(0);
            let format = if endpoint == 0 { cuteafd_core::SparkReplyFormat::Bf16 }
                else { cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false) };
            let planned = cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(
                waves as u64, capacity as u64, peers.len() as u64, self.cfg.hidden as u64, format)?;
            anyhow::ensure!(actual as u64 == planned,
                "MiMo {label}: allocated {actual} device bytes != planned {planned}");
            Ok(link)
        };
        crate::shared::memory_report::release_load_staging(&self.library)?;
        // Decode keeps fixed graph-safe planes and the probed landing path;
        // only prefill owns overlapping waves and per-slot GPU landing planes.
        let mut decode = link(0, 1, &decode_shape)?;
        let mut prefill = link(1, lanes, &prefill_shape)?;
        let started = Instant::now();
        decode.warm_experts(&decode_shape, moe_layers[0], self.cfg.experts, cuteafd_transport::ExpertV2SourceKind::Decode)?;
        prefill.warm_experts(&prefill_shape, moe_layers[0], self.cfg.experts, cuteafd_transport::ExpertV2SourceKind::Prefill)?;
        tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "Spark expert transports warm");
        tracing::info!(waves = lanes, rows = args.prefill_rows, "MiMo shared prefill units");
        Ok(Some(engine::Experts::Spark { decode: std::cell::RefCell::new(decode),
            prefill: std::cell::RefCell::new(prefill) }))
    }
}

impl Opened {
    /// The checkpoint's `embed_tokens` (BF16 [vocab, hidden]).
    fn embed_source(&self) -> Result<crate::shared::token_io::EmbedSource> {
        let name = "model.embed_tokens.weight";
        let at = self.checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(name))
            .map_err(|_| anyhow::anyhow!("checkpoint has no {name}"))?;
        let tensor = &self.checkpoint.tensors[at];
        crate::shared::token_io::EmbedSource::new(&self.checkpoint.snapshot, &tensor.shard, &tensor.meta, self.cfg.hidden)
    }
}

fn coordinator_push_experts(tp2: Option<cuteafd_loader_placement::placement::Tp2Range>,
    ranges: &[cuteafd_loader_placement::placement::ExpertRange], layers: &[usize], resident: [usize; 2], ranks: usize)
    -> Result<Option<crate::shared::experts::rtx::push::CoordinatorExperts>> {
    use crate::shared::experts::rtx::push::{CoordinatorExperts, WholeOwner};
    ensure!((1..=2).contains(&ranks), "MiMo push coordinator rank count");
    if layers.is_empty() { return Ok(None); }
    if let Some(tp2) = tp2 {
        ensure!(ranks == 2 && layers.iter().copied().eq(tp2.first..tp2.first + tp2.layers),
            "MiMo pushed TP2 layers differ from admission");
        ensure!(resident.iter().zip(tp2.peak_bytes).all(|(&bytes, peak)| bytes as u64 <= peak),
            "MiMo pushed TP2 residency exceeds admission");
        return Ok(Some(CoordinatorExperts::Tp2 { layers: layers.to_vec(), budgets: resident.to_vec() }));
    }
    let range = ranges.first().context("MiMo whole expert range")?;
    ensure!(ranks == 1 && layers.iter().copied().eq(range.first..range.first + range.layers)
        && resident[0] as u64 <= range.peak_bytes, "MiMo pushed whole experts differ from admission");
    Ok(Some(CoordinatorExperts::Whole { owners: vec![WholeOwner { rank: 0,
        selections: layers.iter().map(|&layer| crate::shared::experts::layer::ExpertLayer::BackboneFull { layer }).collect(),
        budget: resident[0] }] }))
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}

fn similarity(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        diff += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(f64::MIN_POSITIVE), diff.sqrt() / nb.sqrt().max(f64::MIN_POSITIVE))
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || golden(args)).await?
}

fn golden(mut args: GoldenArgs) -> Result<()> {
    args.engine.prefill_packing = Some(crate::shared::prefill_packing::PackingMode::resolve(
        args.engine.prefill_packing, args.packed_check.is_some()));
    if let Some(dir) = &args.save_logits {
        let parent = dir.parent().filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        ensure!(!dir.try_exists()? && parent.is_dir(),
            "--save-logits needs an existing parent and a new output directory");
    }
    args.engine.validate_draft_replay(args.draft_replay.is_some())?;
    let opened = open_checked(&args.engine, args.draft_replay.is_some())?;
    ensure!(args.draft_replay.is_none() || opened.weight_formats.head == MimoProjectionRepresentation::Bf16,
        "--draft-replay requires a separately loaded BF16 target head; checkpoint FP8 has no BF16 resident fallback");
    opened.with_engine_output(&args.engine, MimoPrefillOutput::LastRow,
        |engine| golden_run(&args, &opened, engine))
}

fn golden_run(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>) -> Result<()> {
    if args.capture_graphs || engine.decode_graphs {
        let started = Instant::now();
        let graphs = engine.capture_decode_graphs(engine.decode_rows())?;
        println!("decode graphs: {graphs} captured in {:.2} s", started.elapsed().as_secs_f64());
    }
    engine.check_tp2_routers()?;
    golden_body(args, opened, engine)
}

struct GoldenDump {
    output: std::io::BufWriter<std::fs::File>,
    vocab: usize,
    rows: usize,
    expected: usize,
}

impl GoldenDump {
    fn new(dir: &std::path::Path, tokens: &[u32], vocab: usize) -> Result<Self> {
        ensure!(!tokens.is_empty() && vocab > 0 && tokens.iter().all(|&t| (t as usize) < vocab),
            "MiMo logits dump token/vocabulary mismatch");
        std::fs::create_dir(dir).context("MiMo logits output must be a new directory")?;
        std::fs::write(dir.join("tokens.bin"), tokens.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        Ok(Self { output: std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?),
            vocab, rows: 0, expected: tokens.len() })
    }

    fn row(&mut self, values: &[f32]) -> Result<()> {
        use std::io::Write;
        ensure!(self.rows < self.expected && values.len() == self.vocab && values.iter().all(|v| v.is_finite()),
            "MiMo logits dump row shape/finite mismatch");
        for value in values { self.output.write_all(&value.to_le_bytes())?; }
        self.rows += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        use std::io::Write;
        ensure!(self.rows == self.expected, "MiMo logits dump row coverage differs");
        self.output.flush()?;
        Ok(())
    }
}

/// The golden's calls over `rows`, at most `step` rows each. Over BMS pages (`bms`) a prefill
/// chunk resuming mid-page first finishes its page (one legal BMS unit), and a decode step
/// (`decode`) never crosses a page end (the verify clamp, `max_verify_drafts + 1` rows).
fn golden_pieces(rows: std::ops::Range<usize>, step: usize, bms: bool, decode: bool) -> Vec<std::ops::Range<usize>> {
    let mut pieces = Vec::new();
    let mut first = rows.start;
    while first < rows.end {
        let mut n = step.max(1).min(rows.end - first);
        if bms && (decode || first % cuteafd_core::KV_BMS_SEAL_ROWS != 0) {
            n = n.min(cuteafd_core::max_verify_drafts(first) + 1);
        }
        pieces.push(first..first + n);
        first += n;
    }
    pieces
}

fn golden_body(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>) -> Result<()> {
    if let Some(dir) = &args.draft_oracle {
        return draft_oracle(args, opened, engine, dir);
    }
    if let Some(start) = args.draft_replay {
        let drafter = engine.drafter.as_ref().context("--draft-replay needs --draft")?;
        if opened.weight_formats.draft == MimoDraftRepresentation::Bf16Only {
            println!("DFlash replay: immutable BF16-only storage; one BF16 arithmetic arm, no FP8 comparison");
        }
        let (tokens, greedy) = crate::shared::speculation::dflash::golden_sequence(&args.golden, opened.cfg.vocab_size)?;
        let hidden = opened.cfg.hidden;
        let layers: Vec<Vec<u8>> = drafter.cfg.taps.iter()
            .map(|l| std::fs::read(args.golden.join(format!("layer{l:02}.bin")))).collect::<std::io::Result<_>>()?;
        let row = hidden * 2;
        let taps = |first: usize, n: usize| -> Result<Vec<u8>> {
            let mut taps = vec![0u8; n * layers.len() * row];
            for r in 0..n {
                for (i, layer) in layers.iter().enumerate() {
                    taps[(r * layers.len() + i) * row..][..row].copy_from_slice(&layer[(first + r) * row..][..row]);
                }
            }
            Ok(taps)
        };
        return crate::shared::speculation::dflash::replay(drafter, &tokens, &greedy, &taps,
            &|t| engine.embedding.host_rows(t), engine.weights.head.bf16_ptr()?, start);
    }
    if let Some(dir) = &args.mtp_oracle {
        return mtp_oracle(args, opened, engine, dir);
    }
    let cfg = &opened.cfg;
    let layers = engine.weights.layers.len();
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(members) = args.packed_check {
        return packed_check::run(engine, &tokens, members);
    }
    if let Some(at) = args.resume_at {
        return resume_check(args, engine, &tokens, at);
    }
    if let Some(steps) = args.token_check {
        return token_check(args, opened, engine, &tokens, steps);
    }
    if let Some(count) = args.greedy_digest {
        return greedy_digest(args, opened, engine, &tokens, count);
    }
    let mut placement = engine::Allocator::new(engine.pages, engine.rings).admit(tokens.len())?;
    let row = cfg.hidden * 2;
    let prefill = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    // Rows [first, first + n) of layer `layer`'s golden output.
    let compare = |layer: usize, first: usize, stream: &[u8], worst: &mut Vec<f64>| -> Result<()> {
        let path = args.golden.join(format!("layer{layer:02}.bin"));
        if let Ok(golden) = std::fs::read(&path) {
            ensure!(golden.len() >= (first * row + stream.len()), "golden layer {layer} is short");
            let golden = &golden[first * row..][..stream.len()];
            let (cosine, rel) = similarity(&bf16s(stream), &bf16s(golden));
            if worst.len() <= layer {
                worst.resize(layer + 1, 1.0);
            }
            worst[layer] = worst[layer].min(cosine);
            if first == 0 {
                // Per-row cosines: route flips show as a few bad rows with the
                // median near 1; a systematic error moves the median.
                let (ours, theirs) = (bf16s(stream), bf16s(golden));
                let hidden = row / 2;
                let mut rows: Vec<f64> = ours.chunks_exact(hidden).zip(theirs.chunks_exact(hidden))
                    .map(|(a, b)| similarity(a, b).0).collect();
                rows.sort_by(f64::total_cmp);
                let bad = rows.iter().filter(|&&c| c < 0.999).count();
                println!("layer {layer:2}: cosine {cosine:.6} rel_l2 {rel:.3e} | rows: median {:.6} p1 {:.4} worst {:.4}, \
                    {bad} of {} below 0.999", rows[rows.len() / 2], rows[rows.len() / 100], rows[0], rows.len());
            }
        }
        Ok(())
    };
    let mut worst = Vec::new();
    let started = Instant::now();
    let forced = |layer: usize| -> Option<Vec<u8>> {
        std::fs::read(args.golden.join(format!("layer{layer:02}.bin"))).ok().map(|rows| rows[..prefill * row].to_vec())
    };
    let unit_execution = args.timing || args.decode_nll || args.save_logits.is_some();
    let capacity = if unit_execution { engine.prefill_capacity() } else { engine.prefill_rows };
    let chunk = args.prefill_chunk.unwrap_or(prefill).clamp(1, capacity);
    ensure!(!args.teacher_force || chunk >= prefill, "--teacher-force needs a single prefill chunk");
    use std::io::Write;
    let reference = crate::shared::golden_scores::ReferenceRows::open(
        &args.golden.join("logits.bin"), tokens.len(), cfg.vocab_size, args.save_logits.is_some())?;
    let mut saved = args.save_logits.as_ref().map(|dir| GoldenDump::new(dir, &tokens, cfg.vocab_size)).transpose()?;
    let mut raw_prefill = if args.nll {
        std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
            std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?
    } else { None };
    let mut logits = None;
    let mut prefill_metrics = crate::shared::golden_scores::RowMetrics::default();
    for rows in golden_pieces(0..prefill, chunk, engine.bms_pages(), false) {
        let (first, n) = (rows.start, rows.len());
        let mut prefill_compare = |layer: usize, stream: &[u8]| compare(layer, first, stream, &mut worst);
        let hook = (!unit_execution).then_some(&mut prefill_compare as &mut dyn FnMut(usize, &[u8]) -> Result<()>);
        let forced = args.teacher_force.then_some(&forced as &dyn Fn(usize) -> Option<Vec<u8>>);
        if args.nll {
            let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
                let row = position.checked_sub(1).context("MiMo golden zero score position")?;
                ensure!(row == prefill_metrics.rows && values.len() == cfg.vocab_size,
                    "MiMo golden prefill row order/shape differs");
                let theirs = reference.as_ref().map(|r| r.row(row)).transpose()?;
                prefill_metrics.push(values, theirs.as_deref(), tokens.get(row + 1).copied())?;
                if let Some(writer) = &mut saved { writer.row(values)?; }
                if let Some(writer) = &mut raw_prefill {
                    for value in values { writer.write_all(&value.to_le_bytes())?; }
                }
                logits = Some(values.to_vec());
                Ok(())
            });
            engine.prefill_consumer(&mut placement, &tokens[first..first + n], hook, forced,
                crate::shared::probe::ScoringRows { consumer: &consumer, position: first + 1 })?
                .context("MiMo golden needs every target layer")?;
        } else {
            logits = engine.prefill_forced(&mut placement, &tokens[first..first + n], false, hook, forced)?;
        }
    }
    if args.nll { ensure!(prefill_metrics.rows == prefill, "MiMo golden prefill row coverage differs"); }
    if let Some(writer) = &mut raw_prefill { writer.flush()?; }
    let prefill_seconds = started.elapsed().as_secs_f64();
    if chunk < prefill {
        println!("prefill in chunks of {chunk}: worst cosine per layer {:?}",
            worst.iter().map(|c| format!("{c:.6}")).collect::<Vec<_>>());
    }
    let started = Instant::now();
    let mut decode_worst = Vec::new();
    let mut decode_logits: Vec<f32> = Vec::new();
    let mut step_times = Vec::new();
    for rows in golden_pieces(prefill..tokens.len(), args.step_rows, engine.bms_pages(), true) {
        let step_started = Instant::now();
        let (first, n) = (rows.start, rows.len());
        let mut step_compare = |layer: usize, stream: &[u8]| compare(layer, first, stream, &mut decode_worst);
        if let Some(logits) = engine.verify(&mut [(&mut placement, n)], &tokens[first..first + n],
            (!unit_execution).then_some(&mut step_compare as &mut dyn FnMut(usize, &[u8]) -> Result<()>))? {
            // --timing: step times without the scoring copy of every row's logits.
            if !args.timing {
                decode_logits.extend(logits);
            }
        }
        // Teacher-forced rows are committed: seal the BMS pages they completed.
        engine.seal_committed(&[(&placement, first)])?;
        step_times.push(step_started.elapsed().as_secs_f64());
    }
    if prefill < tokens.len() {
        println!("decode: {} rows in steps of {} in {:.4} s; worst row-block cosine per layer {:?}", tokens.len() - prefill,
            args.step_rows, started.elapsed().as_secs_f64(),
            decode_worst.iter().map(|c| format!("{c:.6}")).collect::<Vec<_>>());
        // Warm step time: the median after the first step (which allocates the decode workspaces).
        let mut warm = step_times[1.min(step_times.len() - 1)..].to_vec();
        warm.sort_by(f64::total_cmp);
        println!("decode steps of {}: warm median {:.3} ms, first {:.3} ms", args.step_rows, 1e3 * warm[warm.len() / 2],
            1e3 * step_times[0]);
    }
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    let report = |label: &str, metrics: &crate::shared::golden_scores::RowMetrics| {
        if reference.is_none() || metrics.rows == 0 { return; }
        println!("{}", metrics.context_only_line(label));
    };
    if let Some(writer) = &mut saved {
        ensure!(prefill_metrics.rows == prefill && decode_logits.len() == (tokens.len() - prefill) * cfg.vocab_size,
            "MiMo logits dump row coverage differs");
        for row in decode_logits.chunks_exact(cfg.vocab_size) { writer.row(row)?; }
        writer.finish()?;
    }
    report("prefill", &prefill_metrics);
    if !decode_logits.is_empty() {
        if let Ok(path) = std::env::var("CUTEAFD_DUMP_DECODE_LOGITS") {
            std::fs::write(path, decode_logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        }
        let mut metrics = crate::shared::golden_scores::RowMetrics::default();
        for (row, values) in decode_logits.chunks_exact(cfg.vocab_size).enumerate() {
            let theirs = reference.as_ref().map(|r| r.row(prefill + row)).transpose()?;
            metrics.push(values, theirs.as_deref(), tokens.get(prefill + row + 1).copied())?;
        }
        report("decode", &metrics);
    }
    println!("prefill: {prefill} tokens through {layers} layers in {prefill_seconds:.2} s");
    if let (Some(logits), Some(golden)) = (logits, reference.as_ref()) {
        let last = golden.row(prefill - 1)?;
        let (cosine, _) = similarity(&logits, &last);
        println!("last-row logits: argmax engine {} golden {} cosine {cosine:.6}", argmax(&logits), argmax(&last));
    }
    {
        let profile = engine.profile.borrow();
        if profile[1] > 0.0 {
            println!("phases: GPU wait before expert requests {:.2} s, expert exchange / streamed loads {:.2} s",
                profile[0], profile[1]);
        }
    }
    if args.bench_prefill > 0 {
        // Fresh sequences on a second allocator over the same pools (timing only).
        let n = args.bench_prefill_tokens;
        let long: Vec<u32> = tokens.iter().copied().cycle().take(n).collect();
        let mut allocator = engine::Allocator::new(engine.pages, engine.rings);
        let mut times = Vec::new();
        for run in 0..=args.bench_prefill {
            let mut fresh = allocator.admit(n)?;
            let started = Instant::now();
            let mut last = None;
            for chunk in long.chunks(engine.prefill_capacity()) {
                last = engine.prefill_forced(&mut fresh, chunk, false, None, None)?;
            }
            let elapsed = started.elapsed().as_secs_f64();
            if run == 0 {
                // The first full shape pays workspace allocation and first-use kernels.
                // Match the serving benchmark's untimed warm batch per shape.
                println!("prefill warm-up: {n} tokens in {:.1} ms", 1e3 * elapsed);
                allocator.release(fresh);
                continue;
            }
            times.push(elapsed);
            // Diagnostics: the first prefill's last-row logits (FP32), e.g. to
            // compare pipelined and serial prefill.
            if let (Ok(path), Some(logits), 1) = (std::env::var("CUTEAFD_MIMO_BENCH_LOGITS"), last, times.len()) {
                std::fs::write(&path, logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
                    .with_context(|| format!("writing {path}"))?;
            }
            if let (Ok(path), 1) = (std::env::var("CUTEAFD_MIMO_BENCH_KV"), times.len()) {
                // Read both ranks only after the timed step. This gate includes every
                // full-attention record and the SWA rows the next decode can read.
                std::fs::write(&path, kv_rows(engine, &fresh, 0, n)?)
                    .with_context(|| format!("writing {path}"))?;
            }
            allocator.release(fresh);
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        println!("prefill bench: {n} tokens through {layers} layers in chunks of {}, median {:.1} ms ({:.0} tok/s), \
            min {:.1} ms", engine.prefill_capacity(), 1e3 * median, n as f64 / median, 1e3 * times[0]);
    }
    Ok(())
}

/// Runs the drafter alone on the golden taps at reference.py's anchors and
/// compares drafts and final-norm rows; scores drafts against the golden text
/// (accepted prefix) and against the target's greedy predictions along the
/// text (`logits.bin` argmax, counted while the text follows the drafts); and
/// times draft steps of 1..=draft_sequences sequences.
fn draft_oracle(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>, dir: &std::path::Path)
    -> Result<()> {
    let drafter = engine.drafter.as_ref().context("--draft-oracle needs --draft")?;
    let (hidden, block, drafts_per, vocab) = (opened.cfg.hidden, drafter.cfg.block, drafter.cfg.drafts(),
        opened.cfg.vocab_size);
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let positions: Vec<usize> = meta["positions"].as_array().context("positions")?.iter()
        .map(|p| p.as_u64().map(|p| p as usize).context("position")).collect::<Result<_>>()?;
    let ref_tokens: Vec<u32> = std::fs::read(dir.join("drafts.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let ref_hidden = bf16s(&std::fs::read(dir.join("hidden.bin"))?);
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let greedy: Vec<u32> = crate::shared::golden_scores::read_reference_logits(&args.golden.join("logits.bin"), vocab)?
        .chunks_exact(vocab).map(|row| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)).collect();
    let layers: Vec<Vec<u8>> = drafter.cfg.taps.iter()
        .map(|l| std::fs::read(args.golden.join(format!("layer{l:02}.bin")))).collect::<std::io::Result<_>>()?;
    let row = hidden * 2;
    let width = layers.len() * row;
    let (mut done, mut exact, mut first, mut matched, mut worst) = (0usize, 0, 0, 0, 1f64);
    let (mut text_accepted, mut greedy_accepted) = (0usize, 0usize);
    let mut histogram = vec![0usize; block];
    let mut draft_seconds = 0f64;
    let update = |from: usize, to: usize, slot: usize| -> Result<()> {
        let mut at = from;
        while at < to {
            let n = (to - at).min(dflash::TAP_ROWS);
            let mut taps = vec![0u8; n * width];
            for r in 0..n {
                for (i, layer) in layers.iter().enumerate() {
                    taps[r * width + i * row..][..row].copy_from_slice(&layer[(at + r) * row..][..row]);
                }
            }
            drafter.put_taps(&taps)?;
            drafter.update(&(0..n).map(|r| dflash::ContextRow { tap_row: r, slot, position: at + r })
                .collect::<Vec<_>>())?;
            // This oracle queues consecutive updates without the serving loop's
            // step drain. Finish the consumers before overwriting their taps,
            // positions and ring-slot tables on the next chunk or sequence.
            // SAFETY: the engine owns the drafter's stream and all its buffers.
            unsafe { opened.library.cuda_stream_synchronize(engine.stream)? };
            at += n;
        }
        Ok(())
    };
    for (index, &position) in positions.iter().enumerate() {
        // Only the last RING positions matter to a draft at `position`.
        update(done.max(position.saturating_sub(dflash::RING)), position, 0)?;
        done = position;
        let anchor = tokens[position];
        let timer = Instant::now();
        let draft = drafter.draft(&[dflash::DraftSeq { slot: 0, anchor, position, valid_from: 0 }],
            &engine.embedding, engine.head())?.remove(0);
        draft_seconds += timer.elapsed().as_secs_f64();
        let reference = &ref_tokens[index * drafts_per..][..drafts_per];
        exact += usize::from(draft.tokens == reference);
        first += usize::from(draft.tokens[0] == reference[0]);
        matched += draft.tokens.iter().zip(reference).take_while(|(a, b)| a == b).count();
        let (cosine, _) = similarity(&bf16s(&drafter.last_hidden(1)?), &ref_hidden[index * block * hidden..][..block * hidden]);
        worst = worst.min(cosine);
        let text = draft.tokens.iter().enumerate()
            .take_while(|&(j, &d)| tokens.get(position + 1 + j) == Some(&d)).count();
        let target = draft.tokens.iter().enumerate().take_while(|&(j, &d)| {
            greedy.get(position + j) == Some(&d) && (j == 0 || tokens.get(position + j) == Some(&draft.tokens[j - 1]))
        }).count();
        text_accepted += text;
        greedy_accepted += target;
        histogram[text] += 1;
        if draft.tokens != reference {
            println!("position {position}: engine {:?} reference {reference:?}", draft.tokens);
        }
    }
    let n = positions.len();
    println!("draft oracle: {n} anchors, identical drafts {exact}/{n}, first draft {first}/{n}, matching prefix \
        {:.2} of {drafts_per}, worst final-norm cosine {worst:.6}, {:.2} ms/draft", matched as f64 / n as f64,
        draft_seconds * 1e3 / n as f64);
    println!("acceptance (teacher-forced on the golden text): accepted prefix vs text {:.2}, vs target greedy \
        {:.2} per draft of {drafts_per}; text histogram {histogram:?}", text_accepted as f64 / n as f64,
        greedy_accepted as f64 / n as f64);
    // Draft-step cost by sequences (every slot holds the same context).
    let position = *positions.last().context("no anchors")?;
    for slot in 1..drafter.slots {
        update(position.saturating_sub(dflash::RING), position, slot)?;
    }
    for sequences in 1..=drafter.max_batch_sequences() {
        let seqs: Vec<_> = (0..sequences).map(|slot| dflash::DraftSeq { slot, anchor: tokens[position], position, valid_from: 0 })
            .collect();
        drafter.draft(&seqs, &engine.embedding, engine.head())?;
        let timer = Instant::now();
        for _ in 0..10 {
            drafter.draft(&seqs, &engine.embedding, engine.head())?;
        }
        let per = timer.elapsed().as_secs_f64() * 1e2;
        let timer = Instant::now();
        for _ in 0..10 {
            update(position - 8, position, 0)?;
        }
        // SAFETY: the engine owns this stream.
        unsafe { opened.library.cuda_stream_synchronize(engine.stream)? };
        println!("draft step, {sequences} sequences: {per:.2} ms; context update of 8 rows {:.2} ms",
            timer.elapsed().as_secs_f64() * 1e2);
    }
    Ok(())
}

/// Runs the MTP drafter alone on the golden's last-layer rows at the
/// reference's anchors (DFlash's convention: the anchor p is the next token,
/// context 0..p-1) and compares stage k's draft with the reference's
/// teacher-forced prediction at row p - 1 while every earlier draft equals
/// the golden token (then the two chains are the same computation).
fn mtp_oracle(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>, dir: &std::path::Path)
    -> Result<()> {
    let mtp = engine.mtp.as_ref().context("--mtp-oracle needs --mtp N")?;
    let (hidden, vocab) = (opened.cfg.hidden, opened.cfg.vocab_size);
    let stages = mtp.stages.len();
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let anchors: Vec<usize> = meta["anchors"].as_array().context("anchors")?.iter()
        .map(|p| p.as_u64().map(|p| p as usize).context("anchor")).collect::<Result<_>>()?;
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let t = tokens.len();
    let predictions: Vec<u32> = std::fs::read(dir.join("predictions.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let ref_stages = meta["stages"].as_u64().unwrap_or(0) as usize;
    ensure!(ref_stages >= stages && predictions.len() == ref_stages * t, "reference predictions do not cover {stages} stages");
    let greedy: Vec<u32> = crate::shared::golden_scores::read_reference_logits(&args.golden.join("logits.bin"), vocab)?
        .chunks_exact(vocab).map(|row| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)).collect();
    let last = std::fs::read(args.golden.join(format!("layer{:02}.bin", opened.cfg.layers - 1)))?;
    let row = hidden * 2;
    engine.mtp_reset(0, anchors[0]);
    let (mut compared, mut matched, mut text, mut target) = (vec![0usize; stages], vec![0usize; stages], 0usize, 0usize);
    let mut seconds = 0f64;
    let mut filled = 0usize;
    for &p in &anchors {
        // Golden last-layer rows of positions < p into ring 0 of the hidden ring.
        for j in filled.max(p.saturating_sub(mtp::HIDDEN_ROWS))..p {
            let at = (j % mtp::HIDDEN_ROWS) * row;
            opened.library.copy_h2d(cuteafd_ffi::CuteafdDeviceBuffer {
                // SAFETY: one row inside the hidden ring.
                ptr: unsafe { mtp.hidden.buffer.ptr.cast::<u8>().add(at) }.cast(), bytes: row, ..mtp.hidden.buffer },
                &last[j * row..(j + 1) * row])?;
        }
        filled = p;
        let timer = Instant::now();
        let drafts = engine.mtp_draft(&[mtp::MtpSeq { ring: 0, len: p, tokens: &tokens[..=p], media: None }], stages)?
            .remove(0);
        seconds += timer.elapsed().as_secs_f64();
        for k in 0..stages {
            if (0..k).all(|m| tokens.get(p + 1 + m) == Some(&drafts[m])) {
                compared[k] += 1;
                matched[k] += usize::from(drafts[k] == predictions[k * t + p - 1]);
            }
        }
        text += drafts.iter().enumerate().take_while(|&(k, &d)| tokens.get(p + 1 + k) == Some(&d)).count();
        target += drafts.iter().enumerate().take_while(|&(k, &d)| {
            greedy.get(p + k) == Some(&d) && (k == 0 || tokens.get(p + k) == Some(&drafts[k - 1]))
        }).count();
    }
    let n = anchors.len();
    println!("MTP oracle: {n} anchors, {stages} stages; drafts equal to the reference (where comparable) {:?} of {:?}; \
        accepted prefix vs text {:.2}, vs target greedy {:.2}; {:.2} ms/draft (incl. true-row catch-up)",
        matched, compared, text as f64 / n as f64, target as f64 / n as f64, seconds * 1e3 / n as f64);
    Ok(())
}

/// Digests of a prefill: each layer's output rows, every row's logits (bits), each row's
/// argmax, and the last row's logits.
struct SuffixRun {
    layers: Vec<u64>,
    logits: u64,
    argmax: Vec<usize>,
    last: Vec<f32>,
}

/// The chunks (call-relative rows) of a digest prefill of `span` rows resuming at `start`, at
/// most `chunk` rows each, every chunk its own prefill call. On BMS pages a chunk resuming
/// inside a page is also capped at that page's end (the BMS seals refuse a call that starts
/// inside a page and runs past it: no later row may overwrite the open page's staged rows
/// before it seals); any positive width still works. Other records: plain `chunk`-row chunks.
fn digest_parts(start: usize, span: usize, chunk: usize, bms: bool) -> Result<Vec<std::ops::Range<usize>>> {
    ensure!(chunk > 0, "digest chunks of 0 rows");
    let page = cuteafd_core::KV_BMS_SEAL_ROWS;
    let mut parts = Vec::new();
    let mut at = 0;
    while at < span {
        let mut end = (at + chunk).min(span);
        if bms && (start + at) % page != 0 {
            end = end.min((start + at).next_multiple_of(page) - start);
        }
        parts.push(at..end);
        at = end;
    }
    Ok(parts)
}

/// Prefill `tokens` into `placement` in chunks, hashing each layer's rows and (with `logits`)
/// every row's logits.
fn prefill_digest(engine: &engine::MimoEngine<'_>, placement: &mut engine::MimoPlacement, tokens: &[u32], chunk: usize,
    logits: bool) -> Result<SuffixRun> {
    use std::hash::{Hash, Hasher};
    let vocab = engine.cfg.vocab_size;
    let mut hashers: Vec<std::collections::hash_map::DefaultHasher> = Vec::new();
    let mut logit_hash = std::collections::hash_map::DefaultHasher::new();
    let (mut argmax, mut last) = (Vec::new(), Vec::new());
    for rows in digest_parts(placement.len, tokens.len(), chunk, engine.bms_pages())? {
        let part = &tokens[rows];
        let end = placement.len + part.len();
        let mut on_layer = |layer: usize, rows: &[u8]| -> Result<()> {
            if hashers.len() <= layer {
                hashers.resize_with(layer + 1, Default::default);
            }
            rows.hash(&mut hashers[layer]);
            Ok(())
        };
        if logits {
            let consumer = crate::shared::probe::CallbackRows::new(|_position, values: &[f32]| {
                ensure!(values.len() == vocab, "resume logits vocabulary differs");
                values.iter().for_each(|v| v.to_bits().hash(&mut logit_hash));
                argmax.push(values.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(i, _)| i));
                last.clear();
                last.extend_from_slice(values);
                Ok(())
            });
            let position = placement.len + 1;
            engine.prefill_consumer(placement, part, Some(&mut on_layer), None,
                crate::shared::probe::ScoringRows { consumer: &consumer, position })?
                .context("the resume check needs every layer")?;
        } else {
            engine.prefill_forced(placement, part, false, Some(&mut on_layer), None)?
                .context("the resume check needs every layer")?;
        }
        if let (Some(drafter), Some(slot)) = (engine.drafter.as_ref(), placement.context) {
            let n = part.len().min(dflash::TAP_ROWS);
            drafter.update(&(0..n).map(|r| dflash::ContextRow { tap_row: r, slot, position: end - n + r }).collect::<Vec<_>>())?;
        }
    }
    Ok(SuffixRun { layers: hashers.iter().map(Hasher::finish).collect(), logits: logit_hash.finish(), argmax, last })
}

/// Rows `[from, to)` of every layer's KV state of `placement` (full layers from its pages,
/// SWA layers the ring rows still held), for byte comparison.
fn kv_rows(engine: &engine::MimoEngine<'_>, placement: &engine::MimoPlacement, from: usize, to: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for rank in 0..engine.ranks() {
        engine.on(rank, || {
            // SAFETY: this engine owns the stream of the rank holding these records.
            // Every head-split wait has its matching push queued before this gate.
            unsafe { engine.library.cuda_stream_synchronize(engine.stream_of(rank))? };
            for layer in 0..engine.weights.layers.len() {
                let (attention, buffer, record) = engine.kv_layer_on(rank, layer);
                let (mut position, run_rows) = match attention {
                    cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Full => (from, engine::PAGE_ROWS),
                    cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Sliding =>
                        (from.max(to.saturating_sub(engine.cfg.window)), engine::RING_ROWS),
                };
                while position < to {
                    // A page or ring run is contiguous even when logical pages are not.
                    let rows = (to - position).min(run_rows - position % run_rows);
                    let offset = match attention {
                        // Records sit at `in_page * record` of their page (BMS headers follow them).
                        cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Full => {
                            let slot = placement.slot(position)? as usize;
                            slot / engine::PAGE_ROWS * engine.kv_page_bytes_on(rank, layer) + slot % engine::PAGE_ROWS * record
                        }
                        cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Sliding => placement.ring_slot(position) as usize * record,
                    };
                    let bytes = rows * record;
                    ensure!(offset + bytes <= buffer.bytes, "KV rows outside their buffer");
                    let start = out.len();
                    out.resize(start + bytes, 0);
                    engine.rank_stream(rank).copy_d2h(&mut out[start..], cuteafd_ffi::CuteafdDeviceBuffer {
                        ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })?;
                    position += rows;
                }
            }
            Ok(())
        })?;
    }
    Ok(out)
}

fn opened_copy(engine: &engine::MimoEngine<'_>, out: &mut [u8], source: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<()> {
    let stream = engine.rank_stream(0);
    stream.drain()?;
    stream.copy_d2h(out, source)
}

fn resume_mtp_check(engine: &engine::MimoEngine<'_>, tokens: &[u32], at: usize,
    original: &engine::MimoPlacement, restored: &engine::MimoPlacement) -> Result<()> {
    let Some(mtp) = &engine.mtp else { return Ok(()) };
    let stages = mtp.stages.len();
    let read_rows = |buffer: cuteafd_ffi::CuteafdDeviceBuffer, ring: usize, row: usize,
        from: usize, to: usize| -> Result<Vec<u8>> {
        ensure!(from <= to && to - from <= engine::RING_ROWS, "MTP comparison exceeds retained ring rows");
        let mut bytes = Vec::with_capacity((to - from) * row);
        let mut position = from;
        while position < to {
            let rows = (to - position).min(engine::RING_ROWS - position % engine::RING_ROWS);
            let offset = (ring * engine::RING_ROWS + position % engine::RING_ROWS) * row;
            let size = rows * row;
            ensure!(offset + size <= buffer.bytes, "MTP comparison outside its allocation");
            let start = bytes.len();
            bytes.resize(start + size, 0);
            opened_copy(engine, &mut bytes[start..], cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes: size, ..buffer })?;
            position += rows;
        }
        Ok(bytes)
    };
    let hidden_from = at.saturating_sub(engine.cfg.window + stages + 1);
    let hidden_a = read_rows(mtp.hidden.buffer, original.ring as usize, engine.cfg.hidden * 2, hidden_from, at)?;
    let hidden_b = read_rows(mtp.hidden.buffer, restored.ring as usize, engine.cfg.hidden * 2, hidden_from, at)?;
    ensure!(hidden_a == hidden_b, "restored MTP BF16 hidden history differs before catch-up at {at}");
    let mut hidden_before = vec![0; mtp.hidden.buffer.bytes];
    opened_copy(engine, &mut hidden_before, mtp.hidden.buffer)?;
    let mut drafts = Vec::new();
    for placement in [original, restored] {
        engine.mtp_reset(placement.ring as usize, at);
        drafts.push(engine.mtp_draft(&[mtp::MtpSeq { ring: placement.ring as usize,
            len: at, tokens: &tokens[..=at], media: None }], stages)?);
    }
    ensure!(drafts[0] == drafts[1], "restored MTP draft IDs differ at {at}: {:?} vs {:?}", drafts[0], drafts[1]);
    let row = engine.cfg.record_bytes(
        cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention::Sliding, engine.kv_cache());
    let mut compared = 0;
    for (stage, state) in mtp.stages.iter().enumerate() {
        // Only true-token rows are committed; later rows contain speculative inputs.
        let end = at.saturating_sub(stage);
        let from = hidden_from.max(end.saturating_sub(engine.cfg.window));
        let a = read_rows(state.ring.buffer, original.ring as usize, row, from, end)?;
        let b = read_rows(state.ring.buffer, restored.ring as usize, row, from, end)?;
        ensure!(a == b, "restored MTP stage {stage} committed record bytes differ at {at}");
        compared += a.len();
    }
    let mut hidden_after = vec![0; hidden_before.len()];
    opened_copy(engine, &mut hidden_after, mtp.hidden.buffer)?;
    ensure!(hidden_before == hidden_after, "MTP catch-up changed BF16 hidden history at {at}");
    println!("resume MTP at {at}: {stages} stages | draft IDs identical | committed records identical ({compared} B) | BF16 hidden history unchanged");
    Ok(())
}

/// What the DFlash drafter proposes after token `at` of `placement`, from the rows that its rings have.
fn resume_drafts(engine: &engine::MimoEngine<'_>, tokens: &[u32], at: usize, placement: &engine::MimoPlacement) -> Result<Vec<u32>> {
    let (Some(drafter), Some(slot)) = (engine.drafter.as_ref(), placement.context) else { return Ok(Vec::new()) };
    let span = drafter.context_span(slot, at).with_context(|| format!("the rings of slot {slot} do not reach row {at}"))?;
    let mut drafts = drafter.draft(&[dflash::DraftSeq { slot, anchor: tokens[at], position: at, valid_from: span.0 }],
        &engine.embedding, engine.head())?;
    Ok(drafts.pop().context("the drafter gave no draft")?.tokens)
}

fn resume_draft_check(engine: &engine::MimoEngine<'_>, tokens: &[u32], at: usize, a: &engine::MimoPlacement, b: &engine::MimoPlacement)
    -> Result<()> {
    if engine.drafter.is_none() { return Ok(()); }
    let drafts = [a, b].map(|placement| resume_drafts(engine, tokens, at, placement));
    let [Ok(a), Ok(b)] = &drafts else { anyhow::bail!("no draft at {at}: {drafts:?}") };
    ensure!(a == b, "the drafter differs at {at}: {a:?} vs {b:?}");
    println!("resume DFlash at {at}: drafts identical {a:?}");
    Ok(())
}

fn resume_check(args: &GoldenArgs, engine: &engine::MimoEngine<'_>, tokens: &[u32], at: usize)
    -> Result<()> {
    use cuteafd_engine::prefix::{MarkSlot, PrefixFamily};
    ensure!(engine.weights.layers.len() == engine.cfg.layers, "--resume-at needs every layer");
    let n = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    ensure!(at > 0 && at < n, "--resume-at {at} must lie inside the {n} prefilled tokens");
    let chunk = args.prefill_chunk.unwrap_or(engine.prefill_rows).clamp(1, engine.prefill_rows);
    let embed = &tokens[..n];
    if let Some(drafter) = &engine.drafter {
        ensure!(drafter.slots >= 2, "--resume-at with a drafter needs two of its slots");
        drafter.prepare_workspace()?;
        (0..2).for_each(|slot| drafter.reset_context(slot));
    }
    let context = |slot| engine.drafter.as_ref().map(|_| slot);
    let family = prefix::MimoPrefix::new(engine, |_| 2, false, engine.drafter.is_some())?;
    let mut allocator = engine::Allocator::new(engine.pages, engine.rings);
    // A: prefill [0, P), capture, continue in place.
    let mut a = allocator.admit(n)?;
    a.context = context(0);
    prefill_digest(engine, &mut a, &embed[..at], chunk, false)?;
    family.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
    let started = Instant::now();
    family.capture(MarkSlot(0), &a, at).map_err(|e| anyhow::anyhow!("{e}"))?;
    let rings = family.rings_of(&a, at)?;
    // B: a second sequence restored from the snapshot (shared full pages, own tail and ring).
    let (mut b, copy) = allocator.fork(&a, at, n)?;
    if let Some(copy) = copy {
        family.copy_rows(copy).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    b.context = context(1);
    family.restore_checked(b.context, at, &rings,
        || family.restore_mark(Some(MarkSlot(0)), rings.0, &mut b, at).map_err(|e| anyhow::anyhow!("{e}")))?;
    family.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
    let capture_s = started.elapsed().as_secs_f64();
    // The restored rings (SWA and MTP hidden rows) read back exactly as the captured ones.
    family.capture(MarkSlot(1), &b, at).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mark = |slot: u32| -> Result<Vec<u8>> {
        let ranges = family.mark_segments(MarkSlot(slot));
        ensure!(ranges.len() == engine.ranks(), "a positional mark must cover every MiMo rank");
        let mut bytes = Vec::with_capacity(family.mark_bytes());
        for (rank, range) in ranges.into_iter().enumerate() {
            let template = engine.kv_layer_on(rank, 0).1;
            let start = bytes.len();
            bytes.resize(start + range.bytes, 0);
            let stream = engine.rank_stream(rank);
            stream.drain()?;
            stream.copy_d2h(&mut bytes[start..], cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: range.addr as *mut std::ffi::c_void, bytes: range.bytes, ..template })?;
        }
        ensure!(bytes.len() == family.mark_bytes(), "positional mark byte coverage differs from its layout");
        Ok(bytes)
    };
    let mark_equal = mark(0)? == mark(1)?;
    resume_mtp_check(engine, tokens, at, &a, &b)?;
    resume_draft_check(engine, tokens, at, &a, &b)?;
    let straight = prefill_digest(engine, &mut a, &embed[at..], chunk, true)?;
    let restored = prefill_digest(engine, &mut b, &embed[at..], chunk, true)?;
    let first_layer = straight.layers.iter().zip(&restored.layers).position(|(x, y)| x != y);
    let logits_equal = straight.logits == restored.logits;
    let max_diff = straight.last.iter().zip(&restored.last).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let kv_equal = kv_rows(engine, &a, at, n)? == kv_rows(engine, &b, at, n)?;
    println!("resume at {at} of {n} (chunks of {chunk}): layers {} | logits {} (last row max |diff| {max_diff:.3e}) | \
        KV rows {at}..{n} {} | mark round trip {} ({} B), capture+restore {:.1} ms",
        first_layer.map_or("identical".to_string(), |l| format!("differ from layer {l}")),
        if logits_equal { "identical" } else { "DIFFER" }, if kv_equal { "identical" } else { "DIFFER" },
        if mark_equal { "identical" } else { "DIFFERS" }, family.mark_bytes(), capture_s * 1e3);
    if n < tokens.len() { resume_draft_check(engine, tokens, n, &a, &b)?; }
    allocator.release(b);
    allocator.release(a);
    // C: one prefill with no boundary at P (chunking changes may round differently; informational).
    let mut c = allocator.admit(n)?;
    let whole = prefill_digest(engine, &mut c, embed, chunk, true)?;
    let x = &whole.argmax[at..];
    let agree = x.iter().zip(&restored.argmax).filter(|(p, q)| p == q).count();
    let last_equal = whole.last.iter().zip(&restored.last).all(|(p, q)| p.to_bits() == q.to_bits());
    println!("vs one straight prefill without the boundary at {at}: suffix top-1 agreement {agree}/{}, last row logits {}",
        x.len(), if last_equal { "identical" } else { "differ" });
    allocator.release(c);
    ensure!(first_layer.is_none() && logits_equal && kv_equal && mark_equal,
        "the restored sequence differs from the straight one");
    Ok(())
}

/// The golden prompt (`--prefill N` truncates it) prefilled into a fresh
/// sequence; returns the placement and the last row's logits.
fn prefill_prompt(args: &GoldenArgs, engine: &engine::MimoEngine<'_>, allocator: &mut engine::Allocator,
    tokens: &[u32], extra: usize) -> Result<(engine::MimoPlacement, Vec<f32>)> {
    let prompt = &tokens[..args.prefill.unwrap_or(tokens.len()).min(tokens.len())];
    let mut placement = allocator.admit(prompt.len() + extra + engine.decode_rows())?;
    let mut last = None;
    for chunk in prompt.chunks(engine.prefill_capacity()) {
        last = engine.prefill_device(&mut placement, chunk, false, None, None)?;
    }
    let last = last.context("the check needs every layer")?.row_host(engine.library, 0)?;
    engine.mtp_reset(placement.ring as usize, placement.len);
    Ok((placement, last))
}

/// `--token-check N`: [`crate::shared::token_io::gate`] over N greedy decode steps after the prompt.
fn token_check(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>, tokens: &[u32], steps: usize)
    -> Result<()> {
    let mut allocator = engine::Allocator::new(engine.pages, engine.rings);
    let (mut placement, last) = prefill_prompt(args, engine, &mut allocator, tokens, steps)?;
    let first = cuteafd_core::TargetSamplingParams::greedy().select_token(&last, None, 0)? as u32;
    let result = crate::shared::token_io::gate(&opened.library, &engine.embedding, first, steps, |token| {
        let logits = engine.verify_device(&mut [(&mut placement, 1)], &[token], None)?
            .ok_or_else(|| anyhow::anyhow!("decode needs every layer"))?;
        engine.seal_committed(&[(&placement, placement.len - 1)])?;
        Ok(logits)
    });
    allocator.release(placement);
    result
}

/// `--greedy-digest N`: N greedy tokens after the prompt, one per step, with
/// an FNV-1a digest of every step's logits; with MTP stages loaded, the same
/// decode speculatively (drafts verified in one step, host argmax) must give
/// the same tokens.
fn greedy_digest(args: &GoldenArgs, opened: &Opened, engine: &engine::MimoEngine<'_>, tokens: &[u32], count: usize)
    -> Result<()> {
    let vocab = opened.cfg.vocab_size;
    let argmax = |l: &[f32]| -> Result<u32> {
        Ok(cuteafd_core::TargetSamplingParams::greedy().select_token(l, None, 0)? as u32)
    };
    let mut allocator = engine::Allocator::new(engine.pages, engine.rings);
    let (mut placement, last) = prefill_prompt(args, engine, &mut allocator, tokens, count)?;
    let mut next = argmax(&last)?;
    let mut plain = vec![next];
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let started = Instant::now();
    while plain.len() < count {
        let logits = engine.verify(&mut [(&mut placement, 1)], &[next], None)?.context("decode needs every layer")?;
        engine.seal_committed(&[(&placement, placement.len - 1)])?;
        for v in &logits {
            digest = (digest ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
        next = argmax(&logits)?;
        plain.push(next);
    }
    let plain_s = started.elapsed().as_secs_f64();
    allocator.release(placement);
    println!("greedy digest: {count} tokens, logits digest {digest:016x}, {:.2} ms/token; tokens {:?}",
        1e3 * plain_s / count as f64, &plain[..plain.len().min(32)]);
    let Some(mtp) = engine.mtp.as_ref() else { return Ok(()) };
    let stages = mtp.stages.len();
    let (mut placement, last) = prefill_prompt(args, engine, &mut allocator, tokens, count)?;
    let mut history: Vec<u32> = tokens[..placement.len].to_vec();
    let mut out = vec![argmax(&last)?];
    history.push(out[0]);
    let (mut cycles, mut accepted, mut all_drafts) = (0usize, 0usize, Vec::new());
    let started = Instant::now();
    let mut draft_s = 0f64;
    while out.len() < count {
        let timer = Instant::now();
        let drafts = engine.mtp_draft(&[mtp::MtpSeq { ring: placement.ring as usize, len: placement.len,
            tokens: &history, media: None }], stages)?.remove(0);
        draft_s += timer.elapsed().as_secs_f64();
        all_drafts.extend_from_slice(&drafts);
        let room = count - out.len();
        // The BMS page clamp after the cut: a verify window never crosses a page end.
        let clamp = crate::shared::draft::length::DraftLength::page_clamp(engine.bms_pages(), placement.len);
        let rows: Vec<u32> = std::iter::once(*history.last().unwrap()).chain(drafts.iter().copied().take(clamp))
            .take(room.max(1)).collect();
        let start = placement.len;
        let logits = engine.verify(&mut [(&mut placement, rows.len())], &rows, None)?
            .context("decode needs every layer")?;
        let mut kept = 0;
        for j in 0..rows.len() {
            let token = argmax(&logits[j * vocab..(j + 1) * vocab])?;
            kept = j + 1;
            out.push(token);
            history.push(token);
            if rows.get(j + 1) != Some(&token) || out.len() >= count {
                break;
            }
        }
        placement.len = start + kept;
        engine.seal_committed(&[(&placement, start)])?;
        cycles += 1;
        accepted += kept - 1;
    }
    out.truncate(count);
    let mut draft_digest = 0xcbf2_9ce4_8422_2325u64;
    for d in &all_drafts {
        draft_digest = (draft_digest ^ u64::from(*d)).wrapping_mul(0x0100_0000_01b3);
    }
    let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
    println!("MTP greedy ({stages} stages): {} | {cycles} cycles, {:.2} tokens/cycle, accepted {accepted} of {} drafts, \
        draft digest {draft_digest:016x}; {:.2} ms/draft cycle, {:.1} tok/s",
        if same == count { "identical to plain greedy".to_string() } else { format!("diverges at token {same}") },
        count as f64 / cycles as f64, all_drafts.len(), 1e3 * draft_s / cycles as f64,
        count as f64 / started.elapsed().as_secs_f64());
    allocator.release(placement);
    Ok(())
}

fn drafter_report(dflash_split: Option<bool>, mtp: bool, devices: &[i32], plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan)
    -> Result<Option<crate::shared::draft::report::DrafterLayout>> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let (kind, placement) = match dflash_split {
        Some(true) => (Kind::Dflash2, Placement::Split),
        Some(false) => (Kind::Dflash2, Placement::Whole),
        None if mtp => (Kind::Mtp, Placement::Whole),
        None => return Ok(None),
    };
    Ok(Some(report::from_plan(kind, placement, 0, devices, plan, |owner| owner.group == "draft.fp8_scratch")?))
}

/// #416: a BMS resume at 65 cut its continuation 65..2817, past the open page's end, which the
/// BMS seals refuse; the digest now caps a chunk resuming mid-page at that page's end.
#[cfg(test)]
#[test]
fn bms_digest_resuming_inside_a_page_finishes_that_page_first() -> Result<()> {
    // Resume at 65 of 8256 in 2752-row chunks: 65..128, then whole chunks from the page boundary.
    assert_eq!(digest_parts(65, 8256 - 65, 2752, true)?, vec![0..63, 63..2815, 2815..5567, 5567..8191]);
    // Narrow diagnostic widths keep their width, capped at each page end.
    assert_eq!(digest_parts(65, 70, 7, true)?.iter().map(|p| (65 + p.start, 65 + p.end)).collect::<Vec<_>>(),
        vec![(65, 72), (72, 79), (79, 86), (86, 93), (93, 100), (100, 107), (107, 114), (114, 121), (121, 128),
            (128, 135)]);
    assert_eq!(digest_parts(65, 130, 63, true)?, vec![0..63, 63..126, 126..127, 127..130]);
    assert_eq!(digest_parts(65, 3, 1, true)?, vec![0..1, 1..2, 2..3]);
    // Page-aligned resumes and other records keep plain chunks.
    assert_eq!(digest_parts(128, 8128, 2752, true)?, vec![0..2752, 2752..5504, 5504..8128]);
    assert_eq!(digest_parts(65, 8191, 2752, false)?, vec![0..2752, 2752..5504, 5504..8191]);
    assert_eq!(digest_parts(60, 10, 7, false)?, vec![0..7, 7..10]);
    Ok(())
}

/// A BMS resume digest's chunks never cross a page end when resuming mid-page, at any width:
/// every chunk (its own call, ending at its own end) that starts inside a page ends by that
/// page's end, the chunks tile the span at most `chunk` rows each, and the BMS seals accept
/// each call.
#[cfg(test)]
#[test]
fn bms_digest_units_never_cross_a_page_end_when_resuming_mid_page() -> Result<()> {
    const PAGE: usize = cuteafd_core::KV_BMS_SEAL_ROWS;
    for start in (1..3 * PAGE).filter(|start| start % PAGE != 0) {
        for span in [1, 2, PAGE - 1, PAGE, PAGE + 1, 2752, 8256 - start] {
            for chunk in [1, 7, PAGE - 1, PAGE, PAGE + 1, 2752] {
                let parts = digest_parts(start, span, chunk, true)?;
                assert_eq!(parts.first().map(|p| p.start), Some(0));
                assert_eq!(parts.last().map(|p| p.end), Some(span));
                assert!(parts.windows(2).all(|w| w[0].end == w[1].start), "{start}+{span}/{chunk}: {parts:?}");
                for part in &parts {
                    let (first, last) = (start + part.start, start + part.end);
                    assert!(!part.is_empty() && part.len() <= chunk);
                    if first % PAGE != 0 {
                        assert!(last <= first.next_multiple_of(PAGE), "{start}+{span}/{chunk}: {first}..{last} crosses a page end");
                    }
                    cuteafd_core::prefill_seals(first..last, last).map_err(|e| anyhow::anyhow!("{first}..{last}: {e}"))?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn mimo_report_matches_bound_dflash_and_native_mtp() -> Result<()> {
    use crate::shared::draft::report::{Kind, Placement, Rank, tests::{owner, plan}};
    let admitted = plan(vec![owner(0, 600), owner(1, 400)]);
    let split = drafter_report(Some(true), false, &[3, 6], &admitted)?.unwrap();
    let mtp = drafter_report(None, true, &[3, 6], &admitted)?.unwrap();
    assert_eq!((split.kind, split.placement, split.ranks), (Kind::Dflash2, Some(Placement::Split), vec![Rank::CudaRank(3), Rank::CudaRank(6)]));
    assert_eq!((mtp.kind, mtp.placement, mtp.arena_bytes), (Kind::Mtp, Some(Placement::Whole), vec![600]));
    assert!(drafter_report(None, false, &[3, 6], &admitted)?.is_none());
    Ok(())
}
