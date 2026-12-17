//! Stream the original checkpoint bytes into the prepared rank arena. Physical
//! unit order and 2-D slices come from the same LayerUnits used for admission.
use super::{ExpertArena, LayerUnits, EXPERTS, HIDDEN, UNIT};
use cuteafd_loader_io::expert_reader::ExpertReader;
use crate::families::qwen4::moe_fp8::Qwen4MoeFp8;
use cuteafd_loader_placement::{formats::fp8_experts::Fp8MatrixSlice, formats::fp8_experts::Fp8Projection};
use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Allocation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::Contract, placement::planner::Device, placement::planner::Lifetime, placement::planner::Location};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::{push_load::builder::Builder, push_load::builder::Destination, push_load::builder::Source};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};
use std::path::Path;

/// One source projection at most, plus one contiguous output unit for a pitched down projection.
pub const SOURCE_STAGING_BYTES: usize = HIDDEN * (4 * UNIT);
pub const UNIT_STAGING_BYTES: usize = HIDDEN * UNIT;

/// Tensor inventory and byte offsets always refer to the same validated checkpoint.
#[derive(Debug)]
pub struct ExpertSources {
    checkpoint: Checkpoint,
    inventory: Qwen4MoeFp8,
}

impl ExpertSources {
    pub fn open(snapshot: &Path) -> Result<Self> {
        let checkpoint = Checkpoint::open_complete_headers(snapshot)?;
        let inventory = Qwen4MoeFp8::from_checkpoint(&checkpoint)?;
        Ok(Self {
            checkpoint,
            inventory,
        })
    }

    pub fn inventory(&self) -> &Qwen4MoeFp8 {
        &self.inventory
    }

    fn member(&self, name: &str) -> Result<Source> {
        let i = self
            .checkpoint
            .tensors
            .binary_search_by(|entry| entry.meta.name.as_str().cmp(name))
            .map_err(|_| anyhow::anyhow!("missing routed expert source {name}"))?;
        let entry = &self.checkpoint.tensors[i];
        Ok(Source {
            path: self.checkpoint.snapshot.join(&entry.shard),
            offset: entry.meta.byte_offset,
            bytes: entry.meta.byte_length,
        })
    }

    /// Offer the same source windows directly to the shared push planner, with the
    /// arena starting at `base` of the destination rank's logical space.
    /// first_unit is generated from the verified rank map on the receiving rank.
    pub fn append_push(
        &self,
        arena: &ExpertArena,
        builder: &mut Builder,
        destination_rank: u32,
        base: u64,
    ) -> Result<()> {
        arena.validate_mount()?;
        for layer in &arena.layers {
            for expert in 0..EXPERTS {
                self.members(arena, layer, expert, |source, windows| {
                    for (offset, image) in windows {
                        builder.fp8_matrix(
                            source,
                            image,
                            Destination {
                                rank: destination_rank,
                                offset: base + offset as u64,
                                bytes: image.destination_bytes as u64,
                            },
                        )?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    /// Synchronous sinks consume borrowed bytes before returning. An error leaves the
    /// caller's unpublished backing incomplete and must discard it.
    pub fn materialize(
        &self,
        arena: &ExpertArena,
        unit: &mut [u8],
        mut write: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        arena.validate_mount()?;
        ensure!(
            unit.len() == UNIT_STAGING_BYTES,
            "wrong expert upload window extent"
        );
        arena.write_first_units(|offset, src| {
            unit[..src.len()].copy_from_slice(src);
            write(offset, &unit[..src.len()])
        })?;
        let mut bank = ReadBank::new()?;
        for layer in &arena.layers {
            for expert in 0..EXPERTS {
                self.members(arena, layer, expert, |source, windows| {
                    bank.copy(source, windows, unit, &mut write)
                })?;
            }
        }
        Ok(())
    }

    fn members(
        &self,
        arena: &ExpertArena,
        layer: &LayerUnits,
        expert: usize,
        mut visit: impl FnMut(&Source, Vec<(usize, Fp8MatrixSlice)>) -> Result<()>,
    ) -> Result<()> {
        let map = layer.map();
        if map.experts[expert].is_empty() {
            return Ok(());
        }
        let layer_num = map.layer;
        let stem = if layer_num < self.inventory.geometry.layers {
            format!("model.language_model.layers.{layer_num}")
        } else {
            ensure!(
                layer_num == self.inventory.geometry.layers,
                "unknown MTP expert layer {layer_num}"
            );
            "mtp.layers.0".to_owned()
        };
        for (projection, label) in [
            (Fp8Projection::Gate, "gate"),
            (Fp8Projection::Up, "up"),
            (Fp8Projection::Down, "down"),
        ] {
            for (index, suffix, region_suffix) in [(0, "weight", ""), (1, "weight_scale_inv", "_scale")] {
                let source = self.member(&format!("{stem}.mlp.experts.{expert}.{label}_proj.{suffix}"))?;
                let region = arena
                    .layout
                    .view(&format!("{layer_num}.{label}{region_suffix}"))
                    .context("missing physical expert plane")?;
                let mut windows = Vec::with_capacity(map.experts[expert].len());
                for (slot, images) in layer.projection_units(expert, projection)? {
                    let image = images[index];
                    ensure!(
                        image.source_offset + (image.rows - 1) * image.source_pitch + image.width
                            <= usize::try_from(source.bytes)?,
                        "unit outside source {label} {suffix}"
                    );
                    windows.push((region.offset() + slot * image.destination_bytes, image));
                }
                visit(&source, windows)?;
            }
        }
        Ok(())
    }
}

impl ExpertArena {
    /// Validate all resident planes and rank identities before uploading or allocating the backing.
    pub fn validate_mount(&self) -> Result<()> {
        let first = self.layers.first().context("empty routed expert arena")?.map();
        ensure!(
            (first.layer == 40 && self.kind == MemoryKind::DrafterWeights)
                || (first.layer < 40 && self.kind == MemoryKind::Experts),
            "expert backing retirement differs from layer set"
        );
        let rank = match self.location.device {
            Device::Coordinator(r) | Device::Spark(r) => usize::from(r),
            Device::Host => anyhow::bail!("routed weights require a device"),
        };
        ensure!(
            self.layout.views().len() == self.layers.len() * 7
                && self
                    .layers
                    .windows(2)
                    .all(|l| l[0].map().layer + 1 == l[1].map().layer),
            "incomplete or noncontiguous routed expert set"
        );
        for layer in &self.layers {
            let map = layer.map();
            ensure!(
                map.rank == rank
                    && map.world == first.world
                    && (map.layer < 40 || (map.layer == 40 && self.layers.len() == 1)),
                "inconsistent target/MTP or physical expert rank"
            );
            let units = map.resident_units();
            for (name, n) in [
                ("first_unit", 512),
                ("gate", units * UNIT * HIDDEN),
                ("gate_scale", units * 64),
                ("up", units * UNIT * HIDDEN),
                ("up_scale", units * 64),
                ("down", units * UNIT * HIDDEN),
                ("down_scale", units * 64),
            ] {
                ensure!(
                    self.layout
                        .view(&format!("{}.{name}", map.layer))
                        .is_some_and(|r| r.bytes() == n),
                    "rank plane extent differs from unit map: {}.{name}",
                    map.layer
                );
            }
        }
        Ok(())
    }

    /// Charge a single serialized direct-mount bank at the phase that mounts this weight set.
    /// A Spark's host vectors use its unified physical memory budget.
    pub fn add_mount_bank(
        &self,
        contract: &mut Contract,
        id: &str,
        lifetime: Lifetime,
        activation: Activation,
    ) {
        let (source, unit) = match self.location.device {
            Device::Spark(_) => (self.location, self.location),
            _ => (Location::HOST, Location::PINNED),
        };
        for (suffix, bytes, location) in [
            ("source", SOURCE_STAGING_BYTES, source),
            ("unit", UNIT_STAGING_BYTES, unit),
        ] {
            add_owner(
                contract,
                format!("{id}.{suffix}"),
                location,
                bytes as u64,
                lifetime,
                activation.clone(),
                Category::Staging,
            );
        }
    }

    /// Price the BF16 destination of selected weights that arrive as F32: the shared router's
    /// on an RTX rank, the shared exchange's on a Spark. The producer owns its F32 input.
    pub fn add_wire_route_owner(
        &self,
        contract: &mut Contract,
        slot: &str,
        capacity: usize,
        lifetime: Lifetime,
        activation: Activation,
    ) -> Result<()> {
        add_owner(
            contract,
            format!("{}.{}.wire_routes_bf16", super::PACKAGE, slot),
            self.location,
            wire_route_bytes(capacity)? as u64,
            lifetime,
            activation,
            Category::Workspace,
        );
        Ok(())
    }

    /// first_unit is always signed little-endian i16 including -1 for an absent expert.
    pub fn write_first_units(&self, mut write: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
        for layer in &self.layers {
            let region = self
                .layout
                .view(&format!("{}.first_unit", layer.map().layer))
                .context("first_unit view")?;
            let mut bytes = [0u8; EXPERTS * 2];
            ensure!(region.bytes() == bytes.len(), "invalid first_unit extent");
            for (dst, value) in bytes.chunks_exact_mut(2).zip(layer.first_unit()) {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            write(region.offset(), &bytes)?;
        }
        Ok(())
    }
}

pub fn wire_route_bytes(capacity: usize) -> Result<usize> {
    ensure!(
        (1..=8192).contains(&capacity),
        "Qwen4 native route capacity outside 1..8192"
    );
    Ok(capacity * super::GEOMETRY.topk as usize * size_of::<u16>())
}

fn add_owner(
    contract: &mut Contract,
    id: String,
    location: Location,
    bytes: u64,
    lifetime: Lifetime,
    activation: Activation,
    category: Category,
) {
    let owner = Allocation::buffer(id, location, bytes, lifetime, category, "routed expert staging");
    let mut component = Component::allocation(
        owner,
        ByteCurve::fixed(bytes, contract.maximum_pages),
        false,
        contract.maximum_pages,
    );
    component.activation = activation;
    contract.components.push(component);
}

struct ReadBank {
    reader: ExpertReader,
    source: Vec<u8>,
    diagnostic_recorded: bool,
}

impl Drop for ReadBank {
    fn drop(&mut self) {
        if self.diagnostic_recorded {
            // The capacity is fixed throughout this bank's entire lifetime.
            // Retire the ledger entry before releasing the heap backing so a
            // concurrent allocation reusing this address keeps its entry.
            let source = std::mem::take(&mut self.source);
            let address = source.as_ptr() as usize;
            cuteafd_ffi::memory_ledger::record_released(address);
            drop(source);
        }
    }
}

impl ReadBank {
    fn new() -> Result<Self> {
        use cuteafd_ffi::memory_ledger::{self, Space, Tag, load_diagnostic};
        let _bound = load_diagnostic::host_request(SOURCE_STAGING_BYTES, Tag::staging("qwen4moe/mount/source"), Space::Host)?;
        let source = Vec::with_capacity(SOURCE_STAGING_BYTES);
        let diagnostic_recorded = load_diagnostic::active();
        if diagnostic_recorded {
            ensure!(source.capacity() == SOURCE_STAGING_BYTES, "expert source bank extent differs from its diagnostic budget");
            memory_ledger::record_tagged(Space::Host, -1, source.as_ptr() as usize,
                source.capacity(), Tag::staging("qwen4moe/mount/source"));
        }
        Ok(Self { reader: ExpertReader::default(), source, diagnostic_recorded })
    }

    fn copy(
        &mut self,
        source: &Source,
        windows: Vec<(usize, Fp8MatrixSlice)>,
        unit: &mut [u8],
        write: &mut impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        // Read one contiguous span covering all owned units of this tensor once. For down,
        // compact across the official K-column pitch using the shared plan's source strides.
        let start = windows.first().context("empty resident expert")?.1.source_offset;
        let end = windows
            .iter()
            .map(|(_, w)| w.source_offset + (w.rows - 1) * w.source_pitch + w.width)
            .max()
            .unwrap();
        ensure!(
            end <= usize::try_from(source.bytes)? && end - start <= SOURCE_STAGING_BYTES,
            "expert read span"
        );
        self.source.resize(end - start, 0);
        self.reader.open(&source.path)?.read_exact_at(
            &mut self.source,
            source
                .offset
                .checked_add(start as u64)
                .context("expert file offset overflow")?,
        )?;
        for (offset, w) in windows {
            ensure!(
                w.width == w.destination_pitch
                    && w.destination_bytes == w.width * w.rows
                    && w.destination_bytes <= UNIT_STAGING_BYTES,
                "unsupported pitched expert output"
            );
            let src = &self.source[w.source_offset - start..];
            let dst_unit = unit
                .get_mut(..w.destination_bytes)
                .context("undersized upload window")?;
            if w.width == w.source_pitch {
                dst_unit.copy_from_slice(&src[..w.destination_bytes]);
            } else {
                for (row, dst) in dst_unit.chunks_exact_mut(w.width).enumerate() {
                    let from = row * w.source_pitch;
                    dst.copy_from_slice(&src[from..from + w.width]);
                }
            }
            write(offset, dst_unit)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ExpertHome, ExpertSet};
    use super::*;
    use crate::families::qwen4::config::Qwen4Config;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    fn geometry() -> Result<Qwen4Config> {
        Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)
    }

    #[test]
    fn signed_lookup_has_the_exact_dense_slot_or_absent_expert() -> Result<()> {
        let mut arena = ExpertArena::build(
            &geometry()?,
            ExpertHome::Spark { world: 8, rank: 2 },
            ExpertSet::Target(0..1),
        )?;
        let mut calls = 0;
        arena.write_first_units(|offset, bytes| {
            assert_eq!(offset, 0);
            let words: Vec<_> = bytes
                .chunks_exact(2)
                .map(|v| i16::from_le_bytes([v[0], v[1]]))
                .collect();
            assert_eq!(words.len(), 256);
            for (e, &v) in words.iter().enumerate() {
                assert_eq!(v, if e % 2 == 0 { (e / 2) as i16 } else { -1 });
            }
            calls += 1;
            Ok(())
        })?;
        assert_eq!(calls, 1);
        arena.layout = WeightArenaLayout::new("underprovisioned", [("0.first_unit".into(), 256)])?;
        assert!(arena
            .write_first_units(|_, _| panic!("invalid lookup reached upload"))
            .is_err());
        Ok(())
    }

    #[test]
    fn staging_and_wire_owners_match_physical_rank_and_capacity() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::PhaseOrder};
        let mut arena = ExpertArena::build(
            &geometry()?,
            ExpertHome::Spark { world: 8, rank: 2 },
            ExpertSet::Target(0..1),
        )?;
        let mut contract = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: None,
            resident_weight_limit: None,
            page_rows: 64,
            pool_page_multiple: 1,
            maximum_pages: 1,
            gpus: 1,
            variables: vec![],
            requires: vec![],
            components: vec![],
        };
        let activation = Activation::choice(1, 2);
        arena.add_mount_bank(&mut contract, "mount", Lifetime::TARGET, activation.clone());
        arena.add_wire_route_owner(&mut contract, "slot0", 64, Lifetime::TARGET, activation.clone())?;
        for (c, (id, bytes, category)) in contract.components.iter().zip([
            ("mount.source", 1_048_576, Category::Staging),
            ("mount.unit", 262_144, Category::Staging),
            ("qwen4moe:fp8.slot0.wire_routes_bf16", 1024, Category::Workspace),
        ]) {
            let ComponentKind::Allocation { template, .. } = &c.kind else {
                panic!("allocation required")
            };
            assert_eq!(
                (template.id.as_str(), template.bytes, template.category),
                (id, bytes, category)
            );
            assert_eq!(
                (template.location, template.lifetime, &c.activation),
                (arena.location, Lifetime::TARGET, &activation)
            );
        }
        assert_eq!(contract.components.len(), 3);
        assert!(wire_route_bytes(0).is_err());
        assert!(wire_route_bytes(8193).is_err());
        assert_eq!(wire_route_bytes(8192)?, 131_072);
        arena.location = Location::coordinator(1);
        assert!(arena.validate_mount().is_err());
        arena.add_wire_route_owner(&mut contract, "slot", 64, Lifetime::TARGET, activation)?;
        let ComponentKind::Allocation { template, .. } = &contract.components.last().unwrap().kind else {
            panic!("allocation required")
        };
        assert_eq!((template.location, template.bytes), (Location::coordinator(1), 1024));
        Ok(())
    }

    #[test]
    #[ignore = "requires official Qwen4 FP8 snapshot"]
    fn official_rank_pack_and_push_footprint() -> Result<()> {
        let oracle: Value = serde_json::from_str(include_str!(
            "../../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_rank_pack_digests.json"
        ))?;
        let snapshot =
            std::path::PathBuf::from(std::env::var_os("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT").context("snapshot")?);
        ensure!(
            snapshot.file_name().unwrap() == oracle["snapshot"].as_str().unwrap(),
            "unexpected fixture snapshot"
        );
        let sources = ExpertSources::open(&snapshot)?;
        let mut target = sources
            .inventory()
            .expert_arenas(ExpertHome::Spark { world: 8, rank: 2 }, 0..1, false)?
            .remove(0);
        let mut bytes = vec![0xad; target.layout.bytes()];
        let mut delivered = 0;
        let mut window = vec![0u8; UNIT_STAGING_BYTES];
        let window_ptr = window.as_ptr();
        assert!(sources
            .materialize(&target, &mut window[1..], |_, _| panic!(
                "short bank reached upload"
            ))
            .is_err());
        sources.materialize(&target, &mut window, |at, src| {
            assert_eq!(src.as_ptr(), window_ptr);
            bytes[at..at + src.len()].copy_from_slice(src);
            delivered += src.len();
            Ok(())
        })?;
        assert_eq!(delivered, target.layout.payload_bytes());
        for label in ["gate", "gate_scale", "up", "up_scale", "down", "down_scale"] {
            let r = target.layout.view(&format!("0.{label}")).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes[r.offset()..r.offset() + r.bytes()])),
                oracle["target"][label]
            );
        }
        let mut builder = Builder::new(&snapshot, vec![target.layout.bytes() as u64]);
        sources.append_push(&target, &mut builder, 0, 0)?;
        let plan = builder.finish()?;
        assert_eq!(plan.plan.entries.len(), 128 * 6);
        let lookup = target.layout.view("0.first_unit").unwrap();
        // Shared Plan::check also rejects overlapping and out-of-bounds destinations.
        assert!(plan
            .plan
            .entries
            .iter()
            .all(|e| e.dst_base >= (lookup.offset() + lookup.bytes()) as u64));
        assert_eq!(plan.totals.rank_bytes, vec![(delivered - lookup.bytes()) as u64]);
        // A set placed later in the rank's logical space shifts every destination, nothing else.
        let base = 1 << 20;
        let mut shifted = Builder::new(&snapshot, vec![base + target.layout.bytes() as u64]);
        sources.append_push(&target, &mut shifted, 0, base)?;
        let shifted = shifted.finish()?;
        assert_eq!(shifted.plan.entries.len(), plan.plan.entries.len());
        assert!(shifted.plan.entries.iter().zip(&plan.plan.entries).all(|(s, e)| s.dst_base == e.dst_base + base));
        // A genuine MTP member has its own source namespace and absolute rotation layer 40.
        let mtp = sources
            .inventory()
            .expert_arenas(ExpertHome::Spark { world: 8, rank: 6 }, 0..0, true)?
            .remove(0);
        let mut bank = ReadBank::new()?;
        let mtp_layer = &mtp.layers[0];
        let mut count = 0;
        sources.members(&mtp, mtp_layer, 255, |source, windows| {
            bank.copy(source, windows, &mut window, &mut |at, data| {
                let name = mtp
                    .layout
                    .views()
                    .iter()
                    .find(|(_, r)| r.offset() <= at && at + data.len() <= r.offset() + r.bytes())
                    .unwrap()
                    .0;
                assert_eq!(
                    format!("{:x}", Sha256::digest(data)),
                    oracle["mtp"][name.strip_prefix("40.").unwrap()]
                );
                count += 1;
                Ok(())
            })
        })?;
        assert_eq!(count, 6);
        // A wrong prepared layout is refused at the first mismatched plane.
        target.layout = mtp.layout;
        assert!(sources
            .materialize(&target, &mut window, |_, _| panic!(
                "invalid layout reached upload"
            ))
            .is_err());
        Ok(())
    }
}
