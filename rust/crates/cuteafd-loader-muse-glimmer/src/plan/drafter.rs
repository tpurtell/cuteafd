//! Muse-Glimmer DFlash-2 drafter inventory and contract validation (#1098).
//!
//! Defaults to `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (ModelOpt
//! `W4A16_NVFP4` body linears + BF16 conv/selector/norms/codebooks), and also
//! accepts plain BF16 assistant checkpoints via `SPECULATOR_MODEL_ID` / `--draft`.
//! Borrows the target's un-normalized BF16 `embed_tokens` and row-sharded
//! `lm_head` + `Op::Logits` (softcap + output multiplier), so head scratch is
//! zero and every weight stays in its checkpoint-native representation.
use crate::families::muse_glimmer::Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::WindowedPlaneKvLayout;
use cuteafd_loader_placement::serving_capacity::{
    peer_wait_diagnostics, PeerStorageLayout, WeightArenaLayout,
};
use cuteafd_loader_plan::{
    draft_physical::{
        gqa_checkpoint_arena_requests_with_config, GlmDflashConfig, GlmDflashPhysicalLayout, RING,
    },
    draft_representation::{draft_geometry, GlmDraftCapacity, GlmDraftRepresentation},
};
use std::path::{Path, PathBuf};

/// Official default ModelOpt `W4A16_NVFP4` DFlash-2 assistant checkpoint.
pub const DEFAULT_DRAFTER_MODEL: &str = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
/// Pinned snapshot revision of [`DEFAULT_DRAFTER_MODEL`].
pub const DEFAULT_DRAFTER_REVISION: &str = "29586efd3008f8df8f0c6fd573ec283e3cd85e43";
/// Default max sequences per single DFlash-2 forward batch (larger concurrencies
/// chunk cleanly in `backend::draft` without multiplying draft logit scratch).
pub const DEFAULT_DRAFT_SEQUENCES: usize = 16;

/// Default active DFlash-2 draft block width for Muse-Glimmer (#1117): 1 known
/// anchor + 7 mask positions run through all 5 drafter layers (`DRAFT_BLOCK=8`).
/// Clamped to `checkpoint_block` when a smaller checkpoint is loaded; explicit
/// `DRAFT_BLOCK=2..=checkpoint_block` (including `16`) overrides this default.
pub const DEFAULT_DRAFT_BLOCK: usize = 8;

/// Resolve the active Muse-Glimmer DFlash-2 block size (1 anchor + `block - 1`
/// mask positions run through all 5 drafter layers) against the checkpoint's
/// trained `block_size`. Defaults to `min(DEFAULT_DRAFT_BLOCK, checkpoint_block)`
/// (`8` on block-16 checkpoints) and fails closed outside `2..=checkpoint_block`.
pub fn resolve_draft_block(checkpoint_block: usize, requested: Option<usize>) -> Result<usize> {
    ensure!(
        checkpoint_block >= 2,
        "Glimmer drafter checkpoint block_size {checkpoint_block} must be >= 2"
    );
    let block = requested.unwrap_or(DEFAULT_DRAFT_BLOCK.min(checkpoint_block));
    ensure!(
        (2..=checkpoint_block).contains(&block),
        "Glimmer DRAFT_BLOCK={block} must be in 2..={checkpoint_block} (checkpoint block_size)"
    );
    Ok(block)
}

/// Admitted physical inventory of a Muse-Glimmer DFlash-2 drafter.
#[derive(Debug, Clone)]
pub struct GlimmerDrafter {
    pub snapshot: PathBuf,
    pub representation: GlmDraftRepresentation,
    pub kv_cache: WindowedPlaneKvLayout,
    pub config: GlmDflashConfig,
    pub context_slots: usize,
    pub sequences: usize,
    pub block: usize,
    pub tp2: bool,
    /// Per-draft-rank physical owners (1 entry for whole on rank 0; 2 for `TP2_DFLASH`).
    pub ranks: Vec<GlmDflashPhysicalLayout>,
    /// Per-draft-rank immutable weight arena requests, matching `DflashDrafter::arena_requests`.
    pub arena_requests: Vec<Vec<(String, usize)>>,
    /// Device-driven TP2 peer exchange storage (present iff `tp2 == true`).
    pub peer_exchange: Option<PeerStorageLayout>,
}

impl GlimmerDrafter {
    /// Inspect `snapshot/config.json` and `snapshot/model.safetensors` headers
    /// against the Muse-Glimmer target `cfg` and compute exact per-rank physical
    /// owners for whole (rank 0) or TP2 (`tp2 == true`, ranks 0 and 1) execution.
    pub fn inspect(
        cfg: &Config,
        snapshot: &Path,
        slots: usize,
        sequences: usize,
        sms: &[u64],
        kv_cache: WindowedPlaneKvLayout,
        tp2: bool,
    ) -> Result<Self> {
        Self::inspect_with_block(cfg, snapshot, slots, sequences, sms, kv_cache, tp2, None)
    }

    /// [`Self::inspect`] with an optional `draft_block` override (`2..=checkpoint_block`)
    /// applied to all 5 drafter layers, workspace buffers, and selector capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn inspect_with_block(
        cfg: &Config,
        snapshot: &Path,
        slots: usize,
        sequences: usize,
        sms: &[u64],
        kv_cache: WindowedPlaneKvLayout,
        tp2: bool,
        draft_block: Option<usize>,
    ) -> Result<Self> {
        let config_path = snapshot.join("config.json");
        let raw: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&config_path)
                .with_context(|| format!("read Glimmer drafter config {}", config_path.display()))?,
        )
        .with_context(|| format!("parse Glimmer drafter config {}", config_path.display()))?;
        let (geometry, block) = draft_geometry(&raw)
            .map_err(|error| anyhow::anyhow!("Glimmer drafter geometry: {error}"))?;
        ensure!(
            raw["sliding_window"].as_u64() == Some(RING as u64),
            "Glimmer DFlash-2 sliding_window {} (the ring holds {RING})",
            raw["sliding_window"]
        );
        let dflash = raw
            .get("dflash_config")
            .context("Glimmer drafter config missing dflash_config")?;
        let taps = dflash["target_layer_ids"]
            .as_array()
            .context("Glimmer drafter missing dflash_config.target_layer_ids")?
            .iter()
            .map(|tap| {
                tap.as_u64()
                    .and_then(|t| usize::try_from(t).ok())
                    .context("Glimmer drafter target_layer_ids must be nonnegative integers")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut unique_taps = std::collections::BTreeSet::new();
        ensure!(
            !taps.is_empty()
                && taps
                    .iter()
                    .all(|&tap| tap < cfg.num_hidden_layers && unique_taps.insert(tap)),
            "Glimmer drafter target_layer_ids {taps:?} must be unique and within 0..{}",
            cfg.num_hidden_layers
        );
        ensure!(
            geometry.hidden as usize == cfg.hidden_size && geometry.vocab as usize == cfg.vocab_size,
            "Glimmer drafter hidden/vocab ({}/{}) do not match target ({}/{})",
            geometry.hidden,
            geometry.vocab,
            cfg.hidden_size,
            cfg.vocab_size
        );
        // RFC §3.4: validate softcap/output_multiplier when declared in dflash_config,
        // allow absent (official 29586efd assistant omits them and borrows the target head).
        for (key, target) in [
            ("final_logit_softcapping", cfg.final_logit_softcapping),
            ("output_multiplier", cfg.output_multiplier),
        ] {
            if let Some(value) = dflash.get(key).filter(|v| !v.is_null()) {
                let got = value
                    .as_f64()
                    .with_context(|| format!("Glimmer drafter dflash_config.{key} must be numeric"))?;
                ensure!(
                    (got - target).abs() <= 1e-9 * target.abs(),
                    "Glimmer drafter {key}={got} differs from target ({target}): \
                     its logits would not match the borrowed target head"
                );
            }
        }
        let representation = GlmDraftRepresentation::from_config(&raw)?
            .unwrap_or(GlmDraftRepresentation::Bf16Only);
        ensure!(
            matches!(
                representation,
                GlmDraftRepresentation::Nvfp4W4a16 | GlmDraftRepresentation::Bf16Only
            ),
            "Glimmer DFlash-2 requires W4A16_NVFP4 or BF16 checkpoint weights, got {representation:?}"
        );
        let draft_ranks = if tp2 { 2 } else { 1 };
        ensure!(
            sms.len() >= draft_ranks,
            "Glimmer drafter TP{draft_ranks} needs at least {draft_ranks} GPU SM counts, got {}",
            sms.len()
        );
        let checkpoint_block = usize::try_from(block)?;
        let block = resolve_draft_block(checkpoint_block, draft_block)?;
        let mut config = GlmDflashConfig::from_value(&raw)?;
        config.block = block;
        let capacity = GlmDraftCapacity::new(slots, sequences, block)
            .map_err(|error| anyhow::anyhow!("Glimmer drafter capacity: {error}"))?;
        let mut ranks = Vec::with_capacity(draft_ranks);
        let mut arena_requests = Vec::with_capacity(draft_ranks);
        for rank in 0..draft_ranks {
            let sm = usize::try_from(sms[rank]).context("Glimmer drafter SM count overflow")?;
            ranks.push(GlmDflashPhysicalLayout::read_tp_with_config(
                snapshot,
                &config,
                representation,
                capacity,
                sm,
                2,
                kv_cache,
                rank,
                draft_ranks,
            )?);
            arena_requests.push(gqa_checkpoint_arena_requests_with_config(
                snapshot,
                &config,
                representation,
                rank,
                draft_ranks,
            )?);
        }
        let peer_exchange = if tp2 {
            let reduce_bytes = capacity
                .block_rows
                .checked_mul(cfg.hidden_size)
                .and_then(|n| n.checked_mul(2))
                .context("Glimmer TP2 draft reduce extent overflow")?;
            Some(PeerStorageLayout::new(
                1,
                reduce_bytes,
                peer_wait_diagnostics(),
            )?)
        } else {
            None
        };
        Ok(Self {
            snapshot: snapshot.to_path_buf(),
            representation,
            kv_cache,
            config,
            context_slots: capacity.context_slots,
            sequences: capacity.max_batch_sequences,
            block,
            tp2,
            ranks,
            arena_requests,
            peer_exchange,
        })
    }

    pub fn draft_ranks(&self) -> usize {
        self.ranks.len()
    }

    pub fn arena(&self, rank: usize, gpu: u8) -> Result<WeightArenaLayout> {
        let requests = self
            .arena_requests
            .get(rank)
            .with_context(|| format!("Glimmer drafter rank {rank} outside TP{}", self.draft_ranks()))?;
        WeightArenaLayout::new(format!("glimmer/drafter/{gpu}"), requests.clone())
    }

    pub fn reduce_bytes(&self) -> Result<usize> {
        self.sequences
            .checked_mul(self.block)
            .and_then(|rows| rows.checked_mul(self.config.hidden))
            .and_then(|elems| elems.checked_mul(2))
            .context("Glimmer drafter reduce bytes overflow")
    }

    pub fn required_bf16_shapes(&self) -> Result<Vec<(usize, usize)>> {
        Ok(self
            .config
            .for_tp(self.draft_ranks())?
            .bf16_projection_shapes(self.representation))
    }

    /// Validate that `manifest` (`PROGRAMS.json`) exports every AOT kernel this
    /// drafter binds (`nvfp4_w4a16_linear_bf16` for `Nvfp4W4a16`, plus every
    /// required `draft_bf16_k{k}_n{n}` projection for `representation` and TP).
    pub fn validate_manifest(&self, manifest: &serde_json::Value) -> Result<()> {
        let programs = manifest
            .get("programs")
            .and_then(serde_json::Value::as_array)
            .context("Glimmer drafter manifest lacks programs array")?;
        let names: std::collections::BTreeSet<&str> = programs
            .iter()
            .filter_map(|p| p.get("name").and_then(serde_json::Value::as_str))
            .collect();
        if self.representation == GlmDraftRepresentation::Nvfp4W4a16 {
            ensure!(
                names.contains("nvfp4_w4a16_linear_bf16"),
                "Glimmer W4A16_NVFP4 DFlash-2 requires nvfp4_w4a16_linear_bf16 in PROGRAMS.json \
                 (rebuild with CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON, which exports both \
                 nvfp4_w4a16_linear_bf16 and Glimmer's draft_bf16 projections)"
            );
        }
        for (k, n) in self.required_bf16_shapes()? {
            let stem = format!("draft_bf16_k{k}_n{n}");
            ensure!(
                names.contains(stem.as_str()),
                "Glimmer {:?} DFlash-2 (TP{}) requires {stem} in PROGRAMS.json \
                 (rebuild with CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON so --dense-trellis-families \
                 includes glimmer; the union placement job does not include glimmer yet)",
                self.representation,
                self.draft_ranks()
            );
        }
        Ok(())
    }
}
