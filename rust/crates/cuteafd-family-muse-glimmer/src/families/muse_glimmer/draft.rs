//! Muse-Glimmer DFlash-2 drafter on the shared `DflashDrafter` executor (#1098).
//!
//! - Native weights: defaults to ModelOpt `W4A16_NVFP4` (`Nvfp4W4a16` body
//!   linears via `nvfp4_w4a16_linear_bf16`, BF16 conv/selector/norms/codebooks)
//!   with zero dequantized weight caches; also accepts BF16 assistant checkpoints
//!   (`Bf16Only`).
//! - Lead rank: always rank 0 (where `embed_tokens`, gathered logits, and
//!   `TokenSelector` reside). `TP2_DFLASH=on` splits drafter attention/MLP
//!   across ranks 0 and 1 over a dedicated `PeerExchange`.
//! - Input embedding: borrows raw un-normalized BF16 `embed_tokens.weight`
//!   directly on rank 0 (`draft_raw_table`), matching Meta's official
//!   `modeling_muse_glimmer.py` DFlash embedding contract.
//! - Target head: borrows target `lm_head` + `Op::Logits` (softcap + output
//!   multiplier), chunked by the exported static head program's capacity (TP1
//!   in-place, TP2 parallel half-head bounded by admitted `partial`/`plane`
//!   buffers), requiring zero extra head scratch.
use super::engine::{Engine, Rank};
use crate::shared::{
    fitq2_staging::Fitq2SourceReader,
    fp8_linear::{Fp8Rows, Fp8Scales},
    memory::{
        device::{Device, Stream},
        weight_arena::{weight_allocation, DeviceWeightArena},
    },
    peer_split::{PeerExchange, RankDevice},
    speculation::dflash::{
        ContextRow, DflashConfig, DflashDrafter, Draft, DraftSeq, TargetHead, TargetProjection,
        TAP_ROWS,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::{Checkpoint, Config},
    plan::{admission::Admission, drafter::GlimmerDrafter},
};
pub use cuteafd_loader_muse_glimmer::plan::drafter::{
    DEFAULT_DRAFTER_MODEL, DEFAULT_DRAFTER_REVISION,
};
use cuteafd_loader_placement::{
    formats::fitq2::PhysicalPart, serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
use std::{collections::BTreeMap, path::Path, rc::Rc};

/// Read the raw un-normalized BF16 row of `token_id` from the checkpoint's
/// `model.language_model.embed_tokens.weight` (exact BF16 in both BF16 and
/// FITQ2-K6 checkpoints).
pub(super) fn read_raw_embed_row(
    checkpoint: &Checkpoint,
    token_id: u32,
) -> Result<Vec<u8>> {
    let name = "model.language_model.embed_tokens.weight";
    let cfg = &checkpoint.config;
    ensure!(
        (token_id as usize) < cfg.vocab_size,
        "Glimmer drafter mask_token_id {token_id} exceeds vocab {}",
        cfg.vocab_size
    );
    let source = &checkpoint.source;
    let part = if let Some(view) = source.view.as_ref().and_then(|v| v.fitq2()) {
        let record = view
            .records
            .get(name)
            .with_context(|| format!("missing Glimmer FITQ2 record {name}"))?;
        PhysicalPart::from_record(record, "data")?
    } else {
        let header = source
            .header(name)
            .with_context(|| format!("missing Glimmer BF16 tensor {name}"))?;
        PhysicalPart {
            tensor_name: name.into(),
            shard: source.weight_map[name].clone(),
            byte_offset: header.byte_offset,
            byte_length: header.byte_length,
        }
    };
    let row_bytes = cfg.hidden_size * 2;
    let offset = (token_id as u64)
        .checked_mul(row_bytes as u64)
        .context("Glimmer mask row offset overflow")?;
    let mut row = vec![0u8; row_bytes];
    let mut reader = Fitq2SourceReader::new(&source.snapshot);
    reader.read_exact_at(&part, offset, &mut row)?;
    Ok(row)
}

fn drafter_arenas<'a>(
    device: Device<'a>,
    snapshot: &Path,
    devices: &[i32],
    representation: GlmDraftRepresentation,
) -> Result<BTreeMap<i32, DeviceWeightArena<'a>>> {
    DflashDrafter::arena_requests(snapshot, representation, devices, 0)?
        .into_iter()
        .map(|(id, requests)| {
            let layout = WeightArenaLayout::new(format!("glimmer/drafter/{id}"), requests)?;
            DeviceWeightArena::new(
                Device {
                    library: device.library,
                    id,
                },
                layout,
                ArenaTag::drafter_weights("glimmer/drafter"),
            )
            .map(|arena| (id, arena))
        })
        .collect()
}

pub struct GlimmerDraft<'a> {
    pub drafter: DflashDrafter<'a>,
    /// Retained target streams keep the CUDA streams alive until after
    /// `DflashDrafter` (and its TP2 `PeerExchange`) finishes dropping.
    _streams: Vec<Rc<Stream<'a>>>,
    device: Device<'a>,
    pub block: usize,
    pub max_sequences: usize,
    pub taps_last_layer: bool,
}

impl<'a> GlimmerDraft<'a> {
    /// Load and validate `admitted` on rank 0 (or TP2 across ranks 0 and 1).
    pub fn load(
        programs: &'a Programs<'a>,
        cfg: &Config,
        checkpoint: &Checkpoint,
        ranks: &[Rank<'a>],
        admitted: &GlimmerDrafter,
    ) -> Result<Self> {
        ensure!(!ranks.is_empty(), "Glimmer drafter needs at least one rank");
        let r0 = &ranks[0];
        let device = r0.stream.device;
        let snapshot = &admitted.snapshot;
        let config = DflashConfig::read(snapshot)?;
        ensure!(
            config.hidden == cfg.hidden_size
                && config.vocab == cfg.vocab_size
                && config.block == admitted.block
                && config.taps.iter().all(|&tap| tap < cfg.num_hidden_layers),
            "Glimmer drafter does not fit the admitted target"
        );
        let file = crate::shared::speculation::dflash::prefetch(snapshot)
            .join()
            .map_err(|_| anyhow::anyhow!("Glimmer drafter read panicked"))??;
        let mask_row = read_raw_embed_row(checkpoint, config.mask_token)?;
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let draft_ranks = admitted.draft_ranks();
        ensure!(
            ranks.len() >= draft_ranks,
            "Glimmer drafter TP{draft_ranks} exceeds available ranks ({})",
            ranks.len()
        );
        let devices: Vec<i32> = ranks[..draft_ranks]
            .iter()
            .map(|r| r.stream.device.id)
            .collect();
        let arenas = drafter_arenas(device, snapshot, &devices, admitted.representation)?;
        for (rank, &id) in devices.iter().enumerate() {
            let arena = arenas
                .get(&id)
                .context("Glimmer admitted drafter arena device")?;
            ensure!(
                *arena.layout() == admitted.arena(rank, u8::try_from(id)?)?,
                "Glimmer drafter arena differs from its admitted immutable recipe"
            );
        }
        let allocate = |id, name: &str, bytes| {
            let arena = arenas
                .get(&id)
                .context("Glimmer drafter requested an unplanned physical device")?;
            weight_allocation(
                Device {
                    library: device.library,
                    id,
                },
                Some(arena),
                name,
                bytes,
                ArenaTag::drafter_weights("glimmer/drafter"),
            )
        };
        let drafter = device.run(|| {
            if admitted.tp2 {
                let reduce_bytes = admitted.reduce_bytes()?;
                let exchange = Rc::new(PeerExchange::new(
                    device.library,
                    [
                        RankDevice {
                            device: ranks[0].stream.device.id,
                            stream: ranks[0].stream.raw,
                        },
                        RankDevice {
                            device: ranks[1].stream.device.id,
                            stream: ranks[1].stream.raw,
                        },
                    ],
                    1,
                    reduce_bytes,
                    reduce_bytes,
                )?);
                DflashDrafter::load_tp2_on_with(
                    device.library,
                    programs,
                    TargetProjection::Native,
                    snapshot,
                    file,
                    admitted.context_slots,
                    admitted.sequences,
                    mask_row,
                    true,
                    admitted.representation,
                    Fp8Scales::Amax,
                    Fp8Rows::W8a16,
                    admitted.kv_cache,
                    exchange,
                    0,
                    allocate,
                )
            } else {
                DflashDrafter::load_with(
                    device.library,
                    programs,
                    TargetProjection::Native,
                    snapshot,
                    file,
                    r0.stream.raw,
                    admitted.context_slots,
                    admitted.sequences,
                    mask_row,
                    true,
                    admitted.representation,
                    Fp8Scales::Amax,
                    Fp8Rows::W8a16,
                    admitted.kv_cache,
                    allocate,
                )
            }
        })?;
        let taps_last_layer = config.taps.contains(&(cfg.num_hidden_layers - 1));
        let _streams = ranks[..draft_ranks]
            .iter()
            .map(|r| Rc::clone(&r.stream))
            .collect();
        Ok(Self {
            drafter,
            _streams,
            device,
            block: admitted.block,
            max_sequences: admitted.sequences,
            taps_last_layer,
        })
    }

    pub fn prepare_workspace(&self) -> Result<()> {
        self.device.run(|| self.drafter.prepare_workspace())
    }

    /// Copy rank 0's completed layer `hidden` rows `[first, first + n)` into
    /// tap rows `to..to + n` when `layer` is tapped.
    pub fn tap(&self, layer: usize, hidden: Buffer, first: usize, n: usize, to: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.device
            .run(|| self.drafter.tap_at(layer, hidden.ptr.cast_const(), first, n, to))
    }

    /// Commit tap rows `0..rows` as context positions `first..first + rows` of `slot`.
    pub fn update(&self, slot: usize, first: usize, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            rows <= TAP_ROWS,
            "Glimmer drafter commits at most {TAP_ROWS} tap rows"
        );
        self.device.run(|| {
            self.drafter.update(
                &(0..rows)
                    .map(|r| ContextRow {
                        tap_row: r,
                        slot,
                        position: first + r,
                    })
                    .collect::<Vec<_>>(),
            )
        })
    }

    /// Commit verify or packed-prefill tap rows `tap_row..tap_row + rows` of
    /// `slot` as context positions `first..first + rows`.
    pub fn update_rows(&self, slot: usize, tap_row: usize, first: usize, rows: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            tap_row + rows <= TAP_ROWS,
            "Glimmer drafter tap rows beyond {TAP_ROWS}"
        );
        let batch: Vec<_> = (0..rows)
            .map(|r| ContextRow {
                tap_row: tap_row + r,
                slot,
                position: first + r,
            })
            .collect();
        self.update_batch(&batch)
    }

    /// Commit a multi-sequence batch of kept tap rows in ONE `drafter.update` call
    /// (avoids per-sequence `fc`/`kv` weight re-reads and `copy_h2d_ordered` host stalls).
    pub fn update_batch(&self, rows: &[ContextRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        ensure!(
            rows.iter().all(|row| row.tap_row < TAP_ROWS),
            "Glimmer drafter tap rows beyond {TAP_ROWS}"
        );
        self.device.run(|| self.drafter.update(rows))
    }

    /// Draft one block per sequence, borrowing rank 0's raw BF16 `embed_tokens`
    /// and chunked TP1/TP2 target `lm_head` + `Op::Logits`.
    pub fn draft(&self, engine: &Engine<'a>, sequences: &[DraftSeq]) -> Result<Vec<Draft>> {
        self.draft_inner(engine, sequences, None)
    }

    /// Draft only `depths[i]` verifiable positions per sequence through `lm_head`,
    /// top-k, and candidate selection (bit-identical to full-block drafting on `0..depths[i]`).
    pub fn draft_depths(
        &self,
        engine: &Engine<'a>,
        sequences: &[DraftSeq],
        depths: &[usize],
    ) -> Result<Vec<Draft>> {
        self.draft_inner(engine, sequences, Some(depths))
    }

    fn draft_inner(
        &self,
        engine: &Engine<'a>,
        sequences: &[DraftSeq],
        depths: Option<&[usize]>,
    ) -> Result<Vec<Draft>> {
        ensure!(
            sequences.len() <= self.max_sequences,
            "Glimmer draft batch ({}) exceeds admitted sequences ({})",
            sequences.len(),
            self.max_sequences
        );
        let embed_table = engine.embed_tokens_buffer()?;
        let head = TargetHead::Launch(Box::new(move |x, logits, rows, stream| {
            engine.project_draft_head(x, logits, rows, stream)
        }));
        self.device.run(|| match depths {
            Some(depths) => self
                .drafter
                .draft_raw_table_depths(sequences, depths, embed_table, head),
            None => self.drafter.draft_raw_table(sequences, embed_table, head),
        })
    }
}

/// Build the published `/v1/stats` & `cuteafd-bench` drafter report from admission.
pub(super) fn drafter_report(
    admitted: &Admission,
    devices: &[i32],
) -> Result<Option<crate::shared::draft::report::DrafterLayout>> {
    use crate::shared::draft::report::{self, Kind, Placement};
    let Some(draft) = &admitted.drafter else {
        return Ok(None);
    };
    let placement = if draft.tp2 {
        Placement::Split
    } else {
        Placement::Whole
    };
    Ok(Some(report::from_plan(
        Kind::Dflash2,
        placement,
        0,
        devices,
        &admitted.plan,
        |owner| owner.id.starts_with("glimmer.drafter."),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::receipts::{Census, Inventory};
    use cuteafd_core::{memory_layout::Category, WindowedPlaneKvLayout};
    use cuteafd_loader_muse_glimmer::plan::drafter::{
        DEFAULT_DRAFTER_MODEL, DEFAULT_DRAFTER_REVISION,
    };
    use cuteafd_loader_placement::placement::planner::{
        CoordinatorDevices, Lifetime, Phase, PhaseOrder,
    };

    #[test]
    #[ignore = "requires cached Muse-Glimmer-1.5-30B-NVFP4-assistant snapshot (set CUTEAFD_DEPLOYMENT_TEST_HF_HOME or HF_HOME)"]
    fn installed_glimmer_nvfp4_drafter_arenas_follow_physical_devices_and_match_admission()
    -> Result<()> {
        let hf_home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
            .or_else(|| std::env::var_os("HF_HOME"))
            .context("set CUTEAFD_DEPLOYMENT_TEST_HF_HOME or HF_HOME to run installed drafter arena check")?;
        let snapshot = cuteafd_loader_io::model_cache_dir(Path::new(&hf_home), DEFAULT_DRAFTER_MODEL)
            .join("snapshots")
            .join(DEFAULT_DRAFTER_REVISION);
        ensure!(
            snapshot.join("config.json").is_file(),
            "missing cached Glimmer NVFP4 drafter snapshot at {}",
            snapshot.display()
        );
        let target_cfg = Config::parse(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json"
        ))?)?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.strict_device_free(&library, true)?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 96usize << 30)?;
        }
        for devices in [vec![0], vec![1], vec![0, 1], vec![1, 0]] {
            let tp2 = devices.len() == 2;
            let admitted = GlimmerDrafter::inspect(
                &target_cfg,
                &snapshot,
                16,
                16,
                &vec![188; devices.len()],
                WindowedPlaneKvLayout::Fp8,
                tp2,
            )?;
            assert_eq!(admitted.representation, GlmDraftRepresentation::Nvfp4W4a16);
            let lead = Device {
                library: &library,
                id: devices[0],
            };
            let requests = DflashDrafter::arena_requests(
                &snapshot,
                admitted.representation,
                &devices,
                0,
            )?;
            let arenas = drafter_arenas(lead, &snapshot, &devices, admitted.representation)?;
            let mut views = Vec::new();
            let mut census = Census::default();
            let topology = CoordinatorDevices::new(&devices)?;
            for (rank, &id) in devices.iter().enumerate() {
                let arena = arenas.get(&id).context("missing Glimmer drafter arena")?;
                let planned = admitted.arena(rank, u8::try_from(id)?)?;
                assert_eq!(arena.layout(), &planned);
                let expected_bytes = match (devices.len(), rank) {
                    (1, 0) => 1_870_212_864usize,
                    (2, 0) => 1_213_665_024,
                    (2, 1) => 1_003_360_000,
                    _ => unreachable!(),
                };
                assert_eq!(planned.bytes(), expected_bytes);
                let device = Device {
                    library: &library,
                    id,
                };
                let mut inventory = Inventory::new(
                    topology,
                    &format!("glimmer.drafter.{id}"),
                    Lifetime {
                        first: Phase::DraftLoad,
                        last: Phase::Growth,
                    },
                    Category::Drafter,
                    "Glimmer drafter",
                );
                for (name, bytes) in &requests[&id] {
                    let view = weight_allocation(
                        device,
                        Some(arena),
                        name,
                        *bytes,
                        ArenaTag::drafter_weights("glimmer/drafter"),
                    )?;
                    assert_eq!(view.buffer.device_id, id);
                    assert_eq!(view.buffer.bytes, *bytes);
                    assert_eq!(view.buffer.ptr as usize % 256, 0);
                    view.inventory(&mut inventory, name)?;
                    views.push(view);
                }
                census.owners(inventory.receipts);
            }
            drop(arenas);
            assert!(views.iter().all(|v| v.weight_backing().is_some()));
            census.normalize(PhaseOrder::TARGET_THEN_DRAFT)?;
            assert_eq!(
                census
                    .receipts
                    .iter()
                    .filter(|r| r.allocation.view.is_none())
                    .count(),
                devices.len()
            );
            library.cuda_set_device(0)?;
            drop(views);
            assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        }
        Ok(())
    }
}
