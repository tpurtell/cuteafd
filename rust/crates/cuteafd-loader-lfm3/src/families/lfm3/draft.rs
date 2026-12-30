//! The DFlash2 drafter of LFM3: checked against the target, with everything it allocates.
//!
//! A tap at layer `i` is the residual stream after layer `i`'s FFN, the state the shared drafter names by that layer.
//! The drafter has no mask token of its own: the block's rows after the anchor are the target's pad token. Its
//! positions end at `max_position_embeddings`; an anchor whose block would pass that drafts nothing, and the target
//! goes on alone.
use super::Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::WindowedPlaneKvLayout;
use cuteafd_loader_placement::plan::checkpoint::read_json;
use cuteafd_loader_plan::{
    draft_physical::{gqa_checkpoint_arena_requests_with_config, GlmDflashConfig},
    draft_physical_layout::GlmDflashPhysicalLayout,
    draft_representation::{GlmDraftCapacity, GlmDraftRepresentation},
    plan::families::dflash::NATIVE,
};
use std::path::{Path, PathBuf};

pub const MODEL: &str = "LiquidAI/LFM3-1.7B-DFlash2";
pub const REVISION: &str = "2e5428869729d8afd7824b06d88c531d06593a92";
/// The model the drafter names as its target. Quantized copies of it keep its layers and vocabulary.
pub const TARGET: &str = "LiquidAI/LFM3-1.7B";

/// The engine's name for the drafter's weight arena.
pub const ARENA: &str = "lfm3/draft/0";

/// Most sequences the native DFlash2 draft arena batches in one pass (`draft_workspace_bytes` ceiling).
/// Serving with `CONCURRENCY > 32` retains all `context_slots` and chunks draft calls into passes of at most
/// `MAX_BATCH_SEQUENCES` (`backend.rs::draft`).
pub const MAX_BATCH_SEQUENCES: usize = 32;

/// Native draft batch width for `slots` serving sequences: `slots` up to [`MAX_BATCH_SEQUENCES`], capped at 32.
pub const fn batch_sequences(slots: usize) -> usize {
    if slots > MAX_BATCH_SEQUENCES {
        MAX_BATCH_SEQUENCES
    } else if slots == 0 {
        1
    } else {
        slots
    }
}

/// The record a speculative verify step of `rows` rows keeps of its gated convolution inputs: one BF16 row of the
/// hidden width per step row and conv layer. Accepting commits a prefix of each sequence's rows into its state.
pub fn conv_replay_bytes(target: &Config, rows: usize) -> usize {
    let layers = target.layer_types.iter().filter(|kind| **kind == super::Layer::Conv).count();
    layers * rows * target.hidden_size * 2
}

/// The table that names, per sequence of a step, its conv slot, its first row and the rows it keeps: three i32 for
/// each of `slots` sequences. It is uploaded in order with the step, so the same bytes are pinned on the host.
pub fn conv_commit_bytes(slots: usize) -> usize {
    (3 * slots * 4).max(256)
}

/// Why BMS KV pages serve LFM3 without its drafter.
pub const NO_BMS: &str = "the LFM3 drafter does not run over BMS KV pages (i4m, i8:i4m); set SPECULATOR=off or another \
    GQA_KV_CACHE";

/// Why two cards serve LFM3 without its drafter.
pub const ONE_CARD: &str = "the LFM3 drafter runs on one RTX: on two, the tied embedding and output head are split by \
    vocabulary rows between the cards, and the drafter reads both whole on its own card. Two cards serve LFM3 without \
    a drafter (SPECULATOR=off)";

/// Why `SPECULATOR=auto` serves this layout without the drafter; `None` where it drafts. `bms` is a `GQA_KV_CACHE` of
/// BMS pages. The launcher decides the same way (scripts/launch/run-family.sh).
pub fn auto_without(ranks: usize, bms: bool) -> Option<&'static str> {
    if ranks != 1 { Some("the drafter runs on one RTX") }
    else if bms { Some("the drafter does not run over BMS KV pages (GQA_KV_CACHE=i4m, i8:i4m)") }
    else { None }
}

#[derive(Debug, Clone, Copy)]
pub struct DraftRequest<'a> {
    pub snapshot: &'a Path,
    /// Cards that hold the target.
    pub ranks: usize,
    /// Sequences that keep a context, and the most that draft in one batch.
    pub context_slots: usize,
    pub sequences: usize,
    /// `DRAFT_FP8`: FP8 unless it says no.
    pub fp8: Option<bool>,
    pub kv_cache: WindowedPlaneKvLayout,
    /// Prefix marks hold a request's rings (`--prefix-draft`).
    pub prefix_rings: bool,
    /// SMs of the card.
    pub sms: usize,
}

/// How the drafter's FP8 matrices run, as `Fp8Rows::code` numbers it: `Wide`, one pass per 128 rows. A block has 16
/// rows, so 16 requests take two passes where `W8a16` takes four; the bits are the same.
pub const FP8_ROWS: u8 = 1;

/// A checked drafter. The plan counts it and the start binds it.
#[derive(Debug, Clone)]
pub struct Drafter {
    pub snapshot: PathBuf,
    pub config: GlmDflashConfig,
    /// Positions the drafter was built for: a block lies below this.
    pub positions: usize,
    pub capacity: GlmDraftCapacity,
    pub representation: GlmDraftRepresentation,
    pub kv_cache: WindowedPlaneKvLayout,
    /// Bytes that every prefix mark also holds: the rings of its request, or none.
    pub mark_rings: usize,
    /// On the target's card. The target's embedding and head are not in it.
    pub layout: GlmDflashPhysicalLayout,
    /// The one arena of its weights.
    pub weights: Vec<(String, usize)>,
}

impl Drafter {
    /// `target_raw` is the target's `config.json`, for its pad token.
    /// [`Self::open`] for the target in `target_snapshot`.
    pub fn open_at(target: &Config, target_snapshot: &Path, request: &DraftRequest<'_>) -> Result<Self> {
        Self::open(target, &read_json(&target_snapshot.join("config.json"))?, request)
    }

    pub fn open(target: &Config, target_raw: &serde_json::Value, request: &DraftRequest<'_>) -> Result<Self> {
        ensure!(request.ranks == 1, "{ONE_CARD}");
        let raw = read_json(&request.snapshot.join("config.json"))?;
        ensure!(raw["architectures"].as_array().is_some_and(|names| names.iter().any(|name| name == NATIVE)),
            "LFM3 drafts with {MODEL} ({NATIVE}), not with {}", raw["architectures"]);
        ensure!(raw["target_model"] == TARGET, "the drafter was trained for {}, not for {TARGET}; LFM3 drafts with {MODEL}",
            raw["target_model"]);
        let mask = target_raw["pad_token_id"].as_u64().and_then(|id| u32::try_from(id).ok())
            .context("the LFM3 target names no pad token, which masks the drafter's block")?;
        let config = GlmDflashConfig::from_native_value(&raw, mask)?;
        let layers = target.layer_types.len();
        ensure!(config.hidden == target.hidden_size && config.vocab == target.vocab_size
            && (mask as usize) < target.vocab_size,
            "the drafter has hidden size {} and {} tokens, and LFM3 has {} and {} with pad token {mask}",
            config.hidden, config.vocab, target.hidden_size, target.vocab_size);
        ensure!(!config.taps.is_empty() && config.taps.windows(2).all(|pair| pair[0] < pair[1])
            && config.taps.iter().all(|&layer| layer < layers),
            "the drafter reads the states after layers {:?}, and LFM3 runs {layers} layers, in rising order", config.taps);
        ensure!(!config.causal && config.window == cuteafd_loader_plan::draft_physical::RING,
            "the LFM3 drafter attends its whole block over the last {} context rows",
            cuteafd_loader_plan::draft_physical::RING);
        let positions = raw["max_position_embeddings"].as_u64().and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n >= config.block)
            .context("the drafter names no position range that holds one block")?;
        let representation = GlmDraftRepresentation::resolve_from_config(&raw, request.fp8)?;
        ensure!(representation != GlmDraftRepresentation::Nvfp4W4a16,
            "the LFM3 drafter's q/k rows land in rotation order, which BF16 and FP8 at load do");
        let capacity = GlmDraftCapacity::new(request.context_slots, request.sequences, config.block)?;
        let layout = GlmDflashPhysicalLayout::read_tp_with_config(request.snapshot, &config, representation, capacity,
            request.sms, FP8_ROWS, request.kv_cache, 0, 1)?;
        let weights = gqa_checkpoint_arena_requests_with_config(request.snapshot, &config, representation, 0, 1)?;
        let mark_rings = if request.prefix_rings { usize::try_from(config.ring_bytes(request.kv_cache))? } else { 0 };
        Ok(Self { snapshot: request.snapshot.into(), config, positions, capacity, representation,
            kv_cache: request.kv_cache, mark_rings, layout, weights })
    }

    /// Tokens the drafter proposes after an anchor at `position`: a whole block within its positions, or none.
    pub fn drafts_at(&self, position: usize) -> usize {
        drafts_at(position, self.config.block, self.positions)
    }

    /// Bytes of the weight arena.
    pub fn weight_bytes(&self) -> u64 { self.weights.iter().map(|(_, bytes)| *bytes as u64).sum() }
}

/// See [`Drafter::drafts_at`]. The anchor is the block's first row, so the block covers `position..position + block`.
pub fn drafts_at(position: usize, block: usize, positions: usize) -> usize {
    if position.checked_add(block).is_some_and(|end| end <= positions) { block - 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> (Config, serde_json::Value) {
        let checkpoint = crate::families::lfm3::tests::synthetic_checkpoint();
        let mut raw = checkpoint.config.clone();
        raw["pad_token_id"] = 124893.into();
        (Config::parse(&checkpoint).unwrap(), raw)
    }

    /// Headers and `config.json` of the published drafter; no payload is read.
    fn snapshot(config: &serde_json::Value) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        crate::families::lfm3::testing::write_drafter(dir.path(), config);
        dir
    }

    fn request(snapshot: &Path, ranks: usize, fp8: Option<bool>) -> DraftRequest<'_> {
        DraftRequest { snapshot, ranks, context_slots: 16, sequences: 16, fp8, kv_cache: WindowedPlaneKvLayout::Bf16,
            prefix_rings: false, sms: 188 }
    }

    #[test]
    fn published_drafter_opens_with_the_target_pad_token_and_measured_arenas() -> Result<()> {
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let mib = |bytes: u64| (bytes as f64 / 1048576.0 * 10.0).round() / 10.0;
        let bf16 = Drafter::open(&target, &raw, &request(dir.path(), 1, Some(false)))?;
        assert_eq!((bf16.config.mask_token, bf16.positions, bf16.config.block, bf16.config.taps.as_slice()),
            (124893, 128000, 16, &[2, 6, 10, 18, 22][..]));
        assert!(bf16.config.interleaved_rope);
        assert_eq!((bf16.representation, mib(bf16.weight_bytes())), (GlmDraftRepresentation::Bf16Only, 646.2));
        let fp8 = Drafter::open(&target, &raw, &request(dir.path(), 1, None))?;
        assert_eq!((fp8.representation, mib(fp8.weight_bytes())), (GlmDraftRepresentation::Fp8Only, 393.8));
        Ok(())
    }

    /// A BF16 start binds one program per matrix shape and stops at the first that the export lacks.
    #[test]
    fn the_exporter_makes_every_bf16_program_the_drafter_binds() -> Result<()> {
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let drafter = Drafter::open(&target, &raw, &request(dir.path(), 1, Some(false)))?;
        let output = std::process::Command::new("python3")
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../python/tools/aot"))
            .args(["-B", "-c", "import ast, json\n\
                tree = ast.parse(open('lfm3_programs.py').read())\n\
                tree.body = [node for node in tree.body if getattr(node, 'name', '') == 'draft_bf16_shapes']\n\
                exec(compile(tree, 'lfm3_programs.py', 'exec'))\n\
                print(json.dumps(draft_bf16_shapes()))"])
            .output()?;
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let exported: std::collections::BTreeSet<(usize, usize)> = serde_json::from_slice(&output.stdout)?;
        let bound = drafter.config.bf16_projection_shapes(drafter.representation).into_iter().collect();
        assert_eq!(exported, bound);
        Ok(())
    }

    #[test]
    fn two_cards_and_foreign_drafters_are_refused_by_reason() {
        let (target, raw) = target();
        let published = cuteafd_loader_plan::draft_physical::lfm3_drafter_config();
        let dir = snapshot(&published);
        let error = Drafter::open(&target, &raw, &request(dir.path(), 2, None)).unwrap_err().to_string();
        assert!(error.contains("split by vocabulary rows") && error.contains("SPECULATOR=off"), "{error}");
        let refused = |change: &dyn Fn(&mut serde_json::Value), raw: &serde_json::Value| {
            let mut config = published.clone();
            change(&mut config);
            let dir = snapshot(&config);
            Drafter::open(&target, raw, &request(dir.path(), 1, None)).unwrap_err().to_string()
        };
        assert!(refused(&|c| c["target_model"] = "LiquidAI/LFM3-8B".into(), &raw).contains("not for LiquidAI/LFM3-1.7B"));
        assert!(refused(&|c| c["architectures"] = serde_json::json!(["DFlash2DraftModel"]), &raw).contains(MODEL));
        assert!(refused(&|c| { c["target_layer_ids"] = serde_json::json!([2, 6, 10, 18, 24]);
            c["native_model_kwargs"]["target_layer_ids"] = serde_json::json!([2, 6, 10, 18, 24]); }, &raw)
            .contains("runs 24 layers"));
        assert!(refused(&|c| { c["max_position_embeddings"] = 8.into();
            c["native_model_kwargs"]["max_position_embeddings"] = 8.into(); }, &raw).contains("position range"));
        let mut no_pad = raw.clone();
        no_pad.as_object_mut().unwrap().remove("pad_token_id");
        assert!(refused(&|_| {}, &no_pad).contains("pad token"));
    }

    #[test]
    fn plan_charges_the_drafter_on_one_card_and_leaves_the_target_owners_as_they_were() -> Result<()> {
        use crate::placement::families::lfm3 as placement;
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
        let checkpoint = crate::families::lfm3::tests::synthetic_checkpoint();
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
            id: id.into(), locations, physical_bytes: 32 << 30, logical_bytes: 32 << 30, headroom: 1 << 30,
            baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
        };
        let solve = |world: usize, drafter: Option<&Drafter>| {
            let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
            let mut budgets = (0..world)
                .map(|rank| budget(&format!("rtx{rank}"), vec![p::Location::coordinator(rank as u8)])).collect::<Vec<_>>();
            budgets.push(budget("host", vec![p::Location::HOST, p::Location::PINNED]));
            MemoryPolicy::default().scoped(|| placement::solve(&checkpoint, placement::Settings {
                formats: crate::families::lfm3::cache::KvFormats::default(), context: p::Context::pinned(8192),
                pool: Some(32768), target: None, slots: 4, rows: 4096, head_rows: 64, mark_slots: 4,
                device_sampling: true, peer_diagnostics: false,
                weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX), host_prefix: None,
                kv_tier_host: None,
                graphs: &graphs, drafter }, budgets, 64 << 20))
        };
        let alone = solve(1, None)?;
        let owners = |plan: &p::ResolvedPlan| plan.facts.allocations.iter()
            .map(|owner| (owner.id.clone(), owner.location, owner.bytes)).collect::<Vec<_>>();
        assert!(owners(&alone).iter().all(|(id, ..)| !id.contains("draft") && !id.contains("conv-")));
        // The target alone is what dev cc546afbca planned and bound before the drafter existed: every owner with its
        // place and bytes, the pool, and the programs and scratch of a rank, on one card and on two. The digest was
        // taken there with these lines.
        use sha2::Digest as _;
        let mut pinned = sha2::Sha256::new();
        for world in [1, 2] {
            let plan = solve(world, None)?;
            pinned.update(format!("{world} {:?} {}\n", owners(&plan), plan.pool_tokens));
            let bound = crate::families::lfm3::programs::inventory(
                &crate::families::lfm3::programs::synthetic_fused_manifest(64, 4096), world, Default::default())?;
            pinned.update(format!("{:?} {} {} {}\n", bound.programs.names, bound.rows, bound.head_rows, bound.scratch_bytes));
        }
        assert_eq!(format!("{:x}", pinned.finalize()), "c808b05545385e13405bf0991a38fef280e716bc27caf2477103ea7e5e2c8aa5");
        for fp8 in [Some(false), None] {
            let drafter = Drafter::open(&target, &raw, &DraftRequest { context_slots: 4, sequences: 4,
                ..request(dir.path(), 1, fp8) })?;
            let plan = solve(1, Some(&drafter))?;
            let with = owners(&plan);
            // Every owner of the target alone is there with its bytes; the pool is the pinned one.
            for owner in owners(&alone) { assert!(with.contains(&owner), "{owner:?}"); }
            assert_eq!(plan.pool_tokens, alone.pool_tokens);
            let added: Vec<_> = with.iter().filter(|owner| !owners(&alone).contains(owner)).collect();
            assert!(added.iter().all(|(id, location, _)| id.starts_with("lfm3.draft.") && *location != p::Location::coordinator(1)
                || ["lfm3.r0.conv-replay", "lfm3.r0.conv-commit", "lfm3.r0.upload.conv-commit"].contains(&id.as_str())
                || id.starts_with(ARENA)), "{added:?}");
            // The commit table of four sequences, and the same bytes pinned for its ordered upload.
            assert!(added.contains(&&("lfm3.r0.conv-commit".to_owned(), p::Location::coordinator(0), 256)));
            assert!(added.contains(&&("lfm3.r0.upload.conv-commit".to_owned(), p::Location::PINNED, 256)));
            assert!(added.contains(&&("lfm3.r0.conv-replay".to_owned(), p::Location::coordinator(0), 13 * 64 * 4096)));
            for name in ["layer.0.k_ring", "layer.4.v_ring"] {
                assert!(added.iter().any(|(id, ..)| *id == format!("lfm3.draft.{name}")), "{name} in {added:?}");
            }
            let device: u64 = added.iter().filter(|(_, location, _)| *location == p::Location::coordinator(0))
                .map(|(.., bytes)| bytes).sum();
            assert!(device >= drafter.weight_bytes() + 13 * 64 * 4096, "{device} < arena {}", drafter.weight_bytes());
        }
        let drafter = Drafter::open(&target, &raw, &request(dir.path(), 1, None))?;
        let error = format!("{:#}", solve(2, Some(&drafter)).unwrap_err());
        assert!(error.contains("split by vocabulary rows"), "{error}");
        Ok(())
    }

    /// Rings in the marks change the marks and nothing else (#1583).
    #[test]
    fn only_the_marks_grow_by_the_rings_they_hold() -> Result<()> {
        use crate::placement::families::lfm3 as placement;
        use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
        let checkpoint = crate::families::lfm3::tests::synthetic_checkpoint();
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
            id: id.into(), locations, physical_bytes: 32 << 30, logical_bytes: 32 << 30, headroom: 1 << 30,
            baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
        };
        for (kv_cache, rings) in [(WindowedPlaneKvLayout::Fp8, 10_813_440), (WindowedPlaneKvLayout::Bf16, 20_971_520),
            (WindowedPlaneKvLayout::I8, 11_141_120)] {
            let owners = |prefix_rings: bool| -> Result<_> {
                let drafter = Drafter::open(&target, &raw, &DraftRequest { context_slots: 4, sequences: 4, kv_cache, prefix_rings,
                    ..request(dir.path(), 1, None) })?;
                assert_eq!(drafter.mark_rings, if prefix_rings { rings as usize } else { 0 });
                let plan = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| placement::solve(&checkpoint, placement::Settings {
                    formats: crate::families::lfm3::cache::KvFormats::default(), context: p::Context::pinned(8192),
                    pool: Some(32768), target: None, slots: 4, rows: 4096, head_rows: 64, mark_slots: 3,
                    device_sampling: true, peer_diagnostics: false,
                    weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX), host_prefix: None,
                    kv_tier_host: None,
                    graphs: &[graph_reserve::disabled(0)], drafter: Some(&drafter) },
                    vec![budget("rtx0", vec![p::Location::coordinator(0)]), budget("host", vec![p::Location::HOST, p::Location::PINNED])],
                    64 << 20))?;
                Ok(plan.facts.allocations.iter().map(|owner| (owner.id.clone(), owner.location, owner.bytes)).collect::<Vec<_>>())
            };
            let (without, with) = (owners(false)?, owners(true)?);
            assert_eq!(without.len(), with.len());
            let changed: Vec<_> = without.iter().zip(&with).filter(|(a, b)| a != b).collect();
            assert!(matches!(&changed[..], [(a, b)] if a.0 == "lfm3.r0.marks" && (&a.0, a.1) == (&b.0, b.1) && b.2 == a.2 + 3 * rings),
                "{kv_cache:?}: {changed:?}");
        }
        Ok(())
    }

    #[test]
    fn conv_replay_is_one_hidden_row_per_step_row_and_conv_layer() {
        // 13 conv layers, 4,096 B per row: 3.4 MB at 64 rows, 6.8 MB at 128 rows.
        assert_eq!(conv_replay_bytes(&target().0, 64), 13 * 64 * 4096);
        assert_eq!(conv_replay_bytes(&target().0, 128), 13 * 128 * 4096);
        assert_eq!([1, 16, 64].map(conv_commit_bytes), [256, 256, 768]);
        assert_eq!([0, 1, 16, 32, 33, 64].map(batch_sequences), [1, 1, 16, 32, 32, 32]);
    }

    #[test]
    fn wide_decode_and_concurrency_64_size_replay_commit_and_chunked_draft_arena() -> Result<()> {
        use crate::placement::families::lfm3 as placement;
        use cuteafd_core::memory_policy::MemoryPolicy;
        use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
        let checkpoint = crate::families::lfm3::tests::synthetic_checkpoint();
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        let drafter = Drafter::open(
            &target,
            &raw,
            &DraftRequest {
                context_slots: 64,
                sequences: batch_sequences(64),
                ..request(dir.path(), 1, None)
            },
        )?;
        assert_eq!((drafter.capacity.context_slots, drafter.capacity.max_batch_sequences), (64, 32));
        let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
            id: id.into(), locations, physical_bytes: 96 << 30, logical_bytes: 96 << 30, headroom: 1 << 30,
            baseline: p::Baseline::Sampled { free: 90 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
        };
        let graphs = [graph_reserve::disabled(0)];
        let plan = MemoryPolicy::default().scoped(|| placement::solve(&checkpoint, placement::Settings {
            formats: crate::families::lfm3::cache::KvFormats::default(), context: p::Context::pinned(8192),
            pool: Some(32768), target: None, slots: 64, rows: 4096, head_rows: 128, mark_slots: 80,
            device_sampling: true, peer_diagnostics: false,
            weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX), host_prefix: None,
            kv_tier_host: None,
            graphs: &graphs, drafter: Some(&drafter),
        }, vec![
            budget("rtx0", vec![p::Location::coordinator(0)]),
            budget("host", vec![p::Location::HOST, p::Location::PINNED]),
        ], 64 << 20))?;
        let owner_bytes = |id: &str, loc: p::Location| plan.facts.allocations.iter()
            .find(|a| a.id == id && a.location == loc)
            .map(|a| a.bytes);
        assert_eq!(owner_bytes("lfm3.r0.conv-replay", p::Location::coordinator(0)), Some(13 * 128 * 4096));
        assert_eq!(owner_bytes("lfm3.r0.conv-commit", p::Location::coordinator(0)), Some(768));
        assert_eq!(owner_bytes("lfm3.r0.upload.conv-commit", p::Location::PINNED), Some(768));
        assert_eq!(owner_bytes("lfm3.r0.f32-logits", p::Location::coordinator(0)), Some(128 * 128_000 * 4));
        Ok(())
    }

    #[test]
    fn a_block_that_would_pass_the_last_position_drafts_nothing() {
        // The anchor at 127,984 fills positions 127,984..128,000, the last block.
        assert_eq!([0, 127_983, 127_984].map(|p| drafts_at(p, 16, 128_000)), [15; 3]);
        assert_eq!([127_985, 127_999, 128_000, 262_143, usize::MAX].map(|p| drafts_at(p, 16, 128_000)), [0; 5]);
    }

    /// Every slot keeps its rings; one draft pass takes at most 32 sequences, and the server drafts in such passes.
    #[test]
    fn more_than_32_slots_draft_in_batches_of_32() -> Result<()> {
        let (target, raw) = target();
        let dir = snapshot(&cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
        for (slots, batch) in [(1, 1), (16, 16), (32, 32), (33, 32), (64, 32)] {
            let drafter = Drafter::open(&target, &raw, &DraftRequest { context_slots: slots, sequences: batch_sequences(slots),
                ..request(dir.path(), 1, None) })?;
            assert_eq!((drafter.capacity.context_slots, drafter.capacity.max_batch_sequences), (slots, batch));
        }
        let error = Drafter::open(&target, &raw, &DraftRequest { context_slots: 33, sequences: 33, ..request(dir.path(), 1, None) })
            .err().map(|error| format!("{error:#}")).unwrap_or_default();
        assert!(error.contains("exceeds native arena limits"), "{error}");
        Ok(())
    }
}
