//! One launch of a FITQ 2.0 package: its catalog and every program it runs, checked from files.
//!
//! The memory plan and the server both open it, so they refuse the same launches, and what the plan prices is what
//! the server loads.
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{SparkExecutions, SparkReplyFormat};
use cuteafd_loader_placement::formats::fitq2::{dense_batch_peak_transient_bytes, rank_arena_layout, resident_accounting, ResidentAccounting, RoutedLayerStaging};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill::{Mode, Policy, Request}};
use cuteafd_loader_placement::push_load::fitq2_spark_load_suffixes;
use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;

use super::dense::{DenseModes, DensePrograms, DenseRows};
use super::routed::{check_decode_blocks, RoutedBank, RoutedRequest};
use super::{Catalog, Exl3Codebook};
use crate::families::hy4_flash::weight_layout::CoordinatorWeights;
use crate::placement::families::hy4_flash::{layer_modes, LocalBacking, LocalPackage};

#[derive(Debug, Clone, Copy)]
pub struct LaunchRequest<'a> {
    /// The installed `PROGRAMS.json`; the experts' programs lie beside it.
    pub programs: &'a Path,
    pub gpus: usize,
    pub attention: AttentionPlacement,
    /// Sparks that share the experts; 0 when the cards hold every layer.
    pub sparks: usize,
    pub rows: DenseRows,
    /// `EXL3_PREFILL`.
    pub prefill: Request,
    /// `EXL3_DECODE`.
    pub decode: fitq_decode::Request,
    /// `DECODE_GRAPH_BUCKETS`.
    pub buckets: BucketsMode,
    pub prefill_reply: SparkReplyFormat,
}

#[derive(Debug, Clone)]
pub struct Launch {
    pub view: CheckpointView,
    pub catalog: Arc<Catalog>,
    pub dense: DensePrograms,
    pub bank: RoutedBank,
    /// What decode and verify steps run in.
    pub decode: fitq_decode::Decision,
}

/// The dense part under `EXL3_DECODE`, and what that comes to: `auto` decodes the core in INT8 unless this launch has no
/// programs for it. [`Launch::open`] decides on the experts, because the core also runs in INT8 where they can't: with
/// codes that the installed programs don't decode in INT8.
///
/// INT8 decode runs graphs of exactly the live rows, as Hy4-flash does by default: no build has its programs for the
/// padded rows of a bucketed graph.
pub fn dense_programs(checkpoint: &Checkpoint, request: fitq_decode::Request, buckets: BucketsMode, rows: DenseRows,
    resolve: impl Fn(Policy) -> Result<DensePrograms>) -> Result<(DensePrograms, fitq_decode::Decision)> {
    request.check_checkpoint(&checkpoint.snapshot, "hy4_flash", Some(Exl3Codebook::FitqF32))?;
    let ((dense, decode), why_exact) = fitq_decode::Request { routed: Mode::Exact, ..request }.resolve(|decode| {
        if let Err(error) = decode.check_dense_rows(rows.decode) { bail!(fitq_decode::NoInt8(format!("{error:#}"))); }
        check_buckets(decode, buckets)?;
        if decode.int8() { check_decode_blocks(checkpoint.view.as_ref().context("not a FITQ 2.0 package")?)?; }
        Ok((resolve(decode.core)?, decode))
    })?;
    Ok((dense, fitq_decode::Decision { decode, why_exact }))
}

fn check_buckets(decode: fitq_decode::Decode, buckets: BucketsMode) -> Result<()> {
    ensure!(!decode.int8() || buckets != BucketsMode::On, fitq_decode::NoInt8(
        "DECODE_GRAPH_BUCKETS=on needs live-row decode programs, which Hy4-flash has at 16 bits only".into()));
    Ok(())
}

impl Launch {
    pub fn open(checkpoint: &Checkpoint, catalog: Arc<Catalog>, request: &LaunchRequest<'_>) -> Result<Self> {
        let LaunchRequest { programs: path, gpus, attention, sparks, rows, prefill, decode, buckets, prefill_reply } = *request;
        ensure!(matches!(gpus, 1 | 2), "Hy4-flash runs on 1 or 2 cards, not on {gpus}");
        let view = checkpoint.view.as_ref().context("not a FITQ 2.0 package")?;
        let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
        let prefill = prefill.for_a8_block(manifest.a8)?;
        prefill.check_checkpoint(&checkpoint.snapshot, "hy4_flash", Some(Exl3Codebook::FitqF32))?;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let programs = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        let modes = layer_modes(&catalog.cfg, gpus, attention);
        let (dense, core) = dense_programs(checkpoint, decode, buckets, rows, |decode| DensePrograms::resolve(&catalog, manifest,
            &programs, &modes, gpus, rows, DenseModes { prefill: prefill.fitq_core(), decode }))?;
        let ((bank, decode), why_experts) = fitq_decode::Request { core: Mode::Exact, ..decode }.resolve(|experts| {
            let decode = fitq_decode::Decode { routed: experts.routed, ..core.decode };
            decode.check_routed_rows(rows.decode)?;
            check_buckets(experts, buckets)?;
            let bank = RoutedBank::open(view, &catalog, &RoutedRequest { programs: path, cards: gpus, sparks,
                rows: rows.most(), decode_rows: rows.decode, prefill, decode: experts.routed, prefill_reply })?;
            Ok((bank, decode))
        })?;
        let why_exact = match (core.why_exact, why_experts) {
            (Some(core), Some(experts)) if core != experts => Some(format!("{core}; and for the experts, {experts}")),
            (core, experts) => core.or(experts),
        };
        Ok(Self { view: view.clone(), catalog, dense, bank, decode: fitq_decode::Decision { decode, why_exact } })
    }

    /// What the cards allocate for the experts of the first 0, 1, 2, ... routed layers.
    pub fn card_backings(&self) -> Result<LocalPackage> {
        let layers = self.catalog.cfg.routed_layers();
        let [_, output] = self.bank.card_workspace()?;
        let mut workspace: Vec<_> = self.bank.card_scratch()?.into_iter().enumerate()
            .map(|(n, bytes)| (format!("scratch.{n}"), bytes)).collect();
        workspace.push(("output".into(), output as u64));
        let cards = (0..self.bank.cards).map(|rank| self.bank.card_layers(&self.view, &self.catalog, rank, &layers))
            .collect::<Result<Vec<_>>>()?;
        let backings = (0..=layers.len()).map(|count| {
            if count == 0 { return Ok(Vec::new()); }
            cards.iter().enumerate().map(|(gpu, staged)| Ok(LocalBacking {
                gpu,
                layers: layers[..count].to_vec(),
                arena: rank_arena_layout(gpu as i32, "fitq2", &plans(&staged[..count]))?,
                workspace: workspace.clone(),
                // The engine adds the halves of two cards in its own scratch, as for every Hy4-flash checkpoint.
                tp2_rows: None,
            })).collect()
        }).collect::<Result<_>>()?;
        Ok(LocalPackage::Installed { backings })
    }

    /// Host bytes of the lanes that load any card from a mounted package, with every expert layer on the cards.
    pub fn card_staging_bytes(&self) -> Result<u64> {
        let layers = self.catalog.cfg.routed_layers();
        self.dense.cards.iter().enumerate().try_fold(0, |most, (rank, card)| {
            let staged = self.bank.card_layers(&self.view, &self.catalog, rank, &layers)?;
            let mut most = most.max(resident_accounting(&[], &card.staging.native, &plans(&staged))?.peak_transient_staging_bytes);
            for matrix in &card.staging.decoded {
                most = most.max(dense_batch_peak_transient_bytes(std::slice::from_ref(&matrix.source))?);
            }
            Ok(most)
        })
    }

    /// For the last `n` routed layers on Spark `rank`, by `n`: the experts' arena, and what the Spark takes beside it only
    /// while they load, or why it can't load them.
    pub fn spark_experts(&self, rank: usize) -> Result<Vec<(u64, Result<u64, String>)>> {
        let staged = self.bank.spark_layers(&self.view, &self.catalog, rank, &self.catalog.cfg.routed_layers())?;
        fitq2_spark_load_suffixes(self.view.snapshot(), &plans(&staged)).into_iter().enumerate().map(|(n, load)| {
            if n == 0 { return Ok((0, load)); }
            Ok((rank_arena_layout(0, "spark-fitq2", &plans(&staged[staged.len() - n..]))?.bytes() as u64, load))
        }).collect()
    }

    /// What the executions of Spark `rank` allocate.
    pub fn spark_workspace(&self, rank: usize, executions: &SparkExecutions) -> Result<u64> {
        self.bank.spark_workspace(rank, executions)?.total().context("Spark workspace overflow")
    }

    /// The weights of the first card, or with no expert layer on it, those of the first Spark beside its dense part.
    pub fn accounting(&self, target: &CoordinatorWeights, onboard: usize) -> Result<ResidentAccounting> {
        let layers = self.catalog.cfg.routed_layers();
        let staged = if onboard == 0 { self.bank.spark_layers(&self.view, &self.catalog, 0, &layers)? }
            else { self.bank.card_layers(&self.view, &self.catalog, 0, &layers[..onboard])? };
        self.accounting_for(target, &staged)
    }

    /// [`Self::accounting`] for an explicit staged routed layer set (including unified
    /// `#1572` whole-pinned + partial-cached RTX expert layers).
    pub fn accounting_for(&self, target: &CoordinatorWeights, staged: &[(usize, RoutedLayerStaging)])
        -> Result<ResidentAccounting> {
        let mut accounting = resident_accounting(&[], &self.dense.cards[0].staging.native, &plans(staged))?;
        // Everything the arena holds in plain numbers: exact tensors, and matrices decoded while loading.
        let plain = (target.arena.payload_bytes() as u64).checked_sub(accounting.dense_matrix_bytes.total()?)
            .context("the target arena is smaller than its encoded matrices")?;
        let padding = target.arena.padding_bytes() as u64;
        accounting.total_resident_bytes += plain + padding - accounting.dense_arena_alignment_bytes;
        accounting.exact_bytes = plain;
        accounting.dense_arena_alignment_bytes = padding;
        accounting.validate()?;
        Ok(accounting)
    }
}

fn plans(staged: &[(usize, RoutedLayerStaging)]) -> Vec<&RoutedLayerStaging> {
    staged.iter().map(|(_, plan)| plan).collect()
}

#[cfg(test)]
mod tests;

type CardPrice = fn(&Launch, &[CoordinatorWeights]) -> Result<u64>;
static CARD_PRICE: std::sync::OnceLock<CardPrice> = std::sync::OnceLock::new();

/// The daemon installs the price of the receivers it uses for SparkNest packages.
pub fn register_card_price(price: CardPrice) {
    CARD_PRICE.get_or_init(|| price);
}

impl Launch {
    /// The package lies in SparkNest, so its weights are pushed.
    fn pushed(&self) -> Result<bool> {
        use cuteafd_loader_placement::push_load::{namespace, required_namespace};
        let snapshot = self.view.snapshot();
        Ok(required_namespace(snapshot, namespace(snapshot))?.is_some())
    }

    /// What each card takes for the matrices it decodes, only while loading.
    pub fn card_decode_bytes(&self) -> Result<Vec<u64>> {
        let pushed = self.pushed()?;
        self.dense.cards.iter().map(|card| Ok(if pushed { card.pushed_load_bytes()? } else { card.load_bytes } as u64)).collect()
    }

    /// Host bytes that loading the cards takes.
    pub fn card_load_bytes(&self, targets: &[CoordinatorWeights]) -> Result<u64> {
        if self.pushed()? {
            CARD_PRICE.get().context("Hy4-flash FITQ push plan needs the daemon's card receiver")?(self, targets)
        } else {
            self.card_staging_bytes()
        }
    }
}
