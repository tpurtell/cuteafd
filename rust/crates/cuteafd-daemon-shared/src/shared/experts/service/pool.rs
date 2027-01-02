//! Capped FITQ staging and private execution from a session-bound rank seal. No Ready authority.
use super::{
    backend::{Execution, Weights},
    push, Experts, LoadPath, NativeExpertServiceConfig,
};
use crate::shared::experts::cache::ExpertCodePair;
use crate::shared::experts::exl3::{
    execution::{Exl3Epilogue, Exl3Execution, Exl3Exports},
    fitq2,
    worker::Exl3Worker,
};
use crate::shared::experts::{load_watch, rtx::push::PushStartupError};
use crate::shared::memory::{device::Device, weight_arena::DeviceWeightArena};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_cache::PULL_STAGING_SLOT_ALIGN_BYTES, Exl3RowPolicy, ExpertPackage};
use cuteafd_ffi::{memory_ledger, thp_arena::ThpSystem, NativeLibrary};
use cuteafd_loader_io::formats::fitq2::Kind;
use cuteafd_loader_placement::{
    formats::fitq2::{spark_pool_layout, NemoChonkRoutedPair, SparkPoolLayout},
    placement::expert_cache::{fitq2_spark_share_bytes_for_codes, Writeback},
    push_load::PushClient,
    serving_capacity::WeightArenaLayout,
    V41Exl3Layer, V41Exl3Residency,
};
use cuteafd_transport::remote_arena::{RemoteArenaResponderDriver, SparkRemoteArenaHost};
use cuteafd_transport::worker_selection::{
    pool::RankLayout, ModelAdmission, WorkerIdentity, WorkerSelection,
};
use std::{collections::BTreeMap, net::TcpStream, sync::Arc};

mod returns;

/// Only the header verifier can construct this. Never reconstruct the layer
/// plans from the selection after verifying the rank digest.
#[derive(Debug)]
pub(super) struct VerifiedRank {
    resident: SparkPoolLayout,
    packages: Vec<ExpertPackage>,
    exports: Exl3Exports,
    model: ModelAdmission,
    repack: WeightArenaLayout,
    writeback: Writeback,
    landing: returns::Landing,
    // Indexed by absolute layer then logical expert, including current
    // residents. A future return must never use the sender's byte count.
    shares: BTreeMap<usize, Vec<(ExpertCodePair, u64)>>,
    selection_digest: String,
    worker_session_id: u64,
    path: LoadPath,
    rank: usize,
    world: usize,
    budget: usize,
}

impl Experts {
    pub(super) fn verify_pool_selection(
        &self,
        config: &NativeExpertServiceConfig,
        selection: &WorkerSelection,
        live_session: u64,
    ) -> Result<VerifiedRank> {
        let pool = selection.fitq_pool().context("missing Spark pool")?;
        let Self::Fitq2(source) = self else {
            anyhow::bail!("Spark pool requires native FITQ 2.0");
        };
        ensure!(
            source.family == "nemochonk",
            "Spark pool requires NemoChonk"
        );
        let identity =
            WorkerIdentity::from_view(&source.view, source.geometry, config.spark_world()?)?;
        ensure!(
            selection.identity() == &identity,
            "Spark pool worker identity mismatch"
        );
        let cold = selection.pool_card_only()?;
        let layers = selection.layers();
        ensure!(
            source
                .layer_prefixes
                .keys()
                .copied()
                .skip(pool.pinned_layers())
                .eq(layers.iter().copied()),
            "Spark pool must select the routed suffix after the pinned prefix"
        );

        // Check the same wire, programs and slot ABI as ordinary admission.
        // Keep the live worker configuration untouched until launch is supported.
        let mut candidate = config.clone();
        self.check_selection(&mut candidate, selection)?;
        ensure!(
            candidate.snapshot == source.view.snapshot(),
            "Spark pool snapshot changed"
        );
        let packages = source.packages(&candidate)?;
        let order = source.validate_packages_and_tile_order(&candidate, &packages, &layers)?;
        ensure!(order == pool.tile_order(), "Spark pool tile order mismatch");
        let g = source.geometry;
        let resident = spark_pool_layout(
            &source.view,
            config.world,
            config.rank,
            order,
            g.experts as usize,
            &layers,
            &cold,
        )?;

        // The coordinator prices the largest eligible RTX overlap, which can
        // still be resident here. The seal identifies only the card-only subset.
        // Cover that subset and require a real uniform pair at the quoted stride.
        // Before an overlap expert becomes card-only, both RTX and Spark must
        // independently reject any rank share larger than the sealed stride.
        let manifest = source.view.fitq2().context("missing FITQ manifest")?;
        let mut writeback = None;
        let mut shares = BTreeMap::new();
        for (&id, layer) in resident.layers() {
            ensure!(
                layer.mount().prefix() == source.layer_prefixes[&id],
                "Spark pool routed prefix mismatch at layer {id}"
            );
            if layer.is_ragged() {
                for p in layer.mount().projections() {
                    ensure!(
                        manifest
                            .records
                            .get(&p.record_name)
                            .is_some_and(|r| r.layer == id as i64),
                        "wrong Spark pool layer for {}",
                        p.record_name
                    );
                }
                continue;
            }
            let mut layer_shares = Vec::with_capacity(g.experts as usize);
            let prefix = &source.layer_prefixes[&id];
            let (up, down) = NemoChonkRoutedPair::detect(manifest, prefix)?.names();
            for e in 0..g.experts as usize {
                let marker = |name: &str| -> Result<u32> {
                    let key = format!("{prefix}.experts.{e}.{name}");
                    let record = manifest
                        .records
                        .get(&key)
                        .with_context(|| format!("missing {key}"))?;
                    ensure!(
                        record.layer == id as i64,
                        "wrong Spark pool layer for {key}"
                    );
                    let Kind::Linear { marker, .. } = record.kind else {
                        anyhow::bail!("expected FITQ linear {key}");
                    };
                    Ok(marker)
                };
                let codes = ExpertCodePair {
                    fc1_marker: marker(up)?,
                    fc2_marker: marker(down)?,
                };
                let bytes = fitq2_spark_share_bytes_for_codes(
                    g.hidden as usize,
                    g.intermediate as usize,
                    config.world,
                    false,
                    codes.fc1_marker,
                    codes.fc2_marker,
                )?;
                layer_shares.push((codes, bytes));
                if writeback.is_none() {
                    let price = Writeback::price(bytes, 1)?;
                    if price.stride == pool.stride() {
                        writeback = Some(price);
                    }
                }
            }
            shares.insert(id, layer_shares);
        }
        let writeback = writeback.context("Spark writeback stride matches no uniform expert")?;
        let prefix = format!(
            "nemochonk.spark{}.experts.{}.migration",
            config.rank,
            pool.pinned_layers()
        );
        let (repack, migration) = writeback.layout(&prefix, config.rank)?;
        let landing = returns::Landing::from_plan(&prefix, &migration, &writeback)?;
        selection.verify_pool_rank(
            config.rank,
            live_session,
            RankLayout {
                resident: &resident,
                repack: &repack,
                writeback: &writeback,
            },
        )?;
        let verified = VerifiedRank {
            resident,
            packages,
            exports: candidate.exl3_exports(cuteafd_loader_io::Exl3Codebook::FitqF32)?,
            model: candidate
                .model_admission
                .context("missing Spark pool model admission")?,
            repack,
            writeback,
            landing,
            shares,
            selection_digest: selection.digest()?,
            worker_session_id: live_session,
            path: if selection.push_weights() {
                LoadPath::Push
            } else {
                LoadPath::Mount
            },
            rank: config.rank,
            world: config.world,
            budget: config.device_budget,
        };
        verified.check_card_only_extents()?;
        Ok(verified)
    }
}

/// The bound views retain the single private backing together with the
/// verified inverse extents. No worker or pull reader may publish them yet.
pub(super) struct LoadedRank<'d> {
    slots: returns::Slots,
    verified: VerifiedRank,
    weights: Weights<'d>,
    device: Device<'d>,
    backing_bytes: usize,
}

/// Drop compute/copy streams first, including on cancellation and unwind.
/// The exclusive borrow prevents a second generation spending the same credit.
pub(super) struct Generation<'w, 'd> {
    owners: Vec<Execution<'w, 'd>>,
    returns: returns::ReturnArena<'d>,
    rank: &'w LoadedRank<'d>,
}

/// The transport owns the mapping from here on. The generation keeps the
/// execution owners, repack and any committed CUDA pin together.
pub(super) struct ArmedGeneration<'w, 'd, D: RemoteArenaResponderDriver> {
    owners: Vec<Execution<'w, 'd>>,
    rank: &'w LoadedRank<'d>,
    repack: crate::shared::memory::device::Allocation<'d>,
    transport: Arc<SparkRemoteArenaHost<D>>,
    address: usize,
    pin: Option<returns::CudaPin<'d, D>>,
}

impl<'w, 'd> Generation<'w, 'd> {
    pub(super) fn arm_writeback<D: RemoteArenaResponderDriver>(
        self,
        transport: SparkRemoteArenaHost<D>,
    ) -> Result<ArmedGeneration<'w, 'd, D>> {
        let rank = &self.rank.verified;
        let returns::ReturnArena { repack, host } = self.returns;
        let address = host.as_ptr() as usize;
        transport
            .arm_expert_writeback(
                rank.worker_session_id,
                rank.rank,
                rank.writeback.landing_bytes.try_into()?,
                host,
            )
            .map_err(|(error, _unregistered)| error)?;
        Ok(ArmedGeneration {
            owners: self.owners,
            rank: self.rank,
            repack,
            transport: Arc::new(transport),
            address,
            pin: None,
        })
    }
}

impl<D: RemoteArenaResponderDriver> ArmedGeneration<'_, '_, D> {
    /// Only a committed landing can be registered for CUDA. Release may race
    /// this operation, so acquire the worker pin before touching the mapping.
    pub(super) fn pin_writeback(&mut self) -> Result<Option<u64>> {
        ensure!(self.pin.is_none(), "Spark writeback already pinned");
        let Some(pin) = self.transport.pin_expert_writeback() else {
            return Ok(None);
        };
        let generation = pin.mr_generation;
        self.pin = Some(returns::CudaPin::register(
            pin,
            &self.rank.verified,
            self.repack.device,
            self.address,
        )?);
        Ok(Some(generation))
    }
}

impl<D: RemoteArenaResponderDriver> Drop for ArmedGeneration<'_, '_, D> {
    fn drop(&mut self) {
        let Some(pin) = self.pin.take() else { return };
        let library = self.repack.device.library;
        if !library.is_quarantined_after_failed_drain() {
            if let Err(error) = self.owners.iter().try_for_each(Execution::synchronize) {
                library.quarantine_module_after_failed_drain();
                tracing::error!(%error, "retaining Spark writeback pin after failed CUDA drain");
            }
        }
        if library.is_quarantined_after_failed_drain() {
            // Retain the streams, programs and packed weights as well as the
            // module's device buffers. Retain the CUDA event and THP pin too.
            self.rank.slots.quarantine();
            std::mem::forget(pin);
            std::mem::forget(std::mem::take(&mut self.owners));
            return;
        }
        // An undelivered grant may still have an active remote writer.
        self.rank.slots.finish(true, pin.retired_after_drain());
        // SAFETY: every copy and compute stream that can use this credit has
        // drained and the exclusive generation cannot queue any further work.
        unsafe { pin.close() };
    }
}

impl<'d> LoadedRank<'d> {
    fn bind(
        verified: VerifiedRank,
        arena: DeviceWeightArena<'d>,
        layouts: Vec<V41Exl3Residency>,
        backing_bytes: usize,
    ) -> Result<Self> {
        let device = arena.allocation().device;
        let library = device.library;
        let layers = fitq2::bind_spark_pool(arena, &verified.resident, layouts)?;
        let weights = Weights::Exl3(std::rc::Rc::new(layers));
        weights.validate_ingress(library, &verified.model)?;
        let (bytes, slices) =
            weights.loaded_residency(library, verified.model.compiled_capacity())?;
        let sealed = verified.resident.layers();
        ensure!(
            bytes == u64::try_from(verified.resident_bytes())?
                && weights.layer_ids()?.into_iter().eq(sealed.keys().copied())
                && slices.len() == sealed.len(),
            "bound Spark pool differs from sealed rank"
        );
        for (slice, (&id, layer)) in slices.iter().zip(sealed) {
            ensure!(
                *slice == layer.spark_slice(id)?,
                "bound Spark pool slice mismatch at layer {id}"
            );
        }
        load_watch::check()?;
        Ok(Self {
            slots: returns::Slots::new(),
            verified,
            weights,
            device,
            backing_bytes,
        })
    }

    /// Keep the verified generation borrowed for the lifetime of every owner.
    /// The workers also retain the same packed Rc through their stream drains.
    pub(super) fn executions(
        &mut self,
        stream: &TcpStream,
        system: &dyn ThpSystem,
    ) -> Result<Generation<'_, 'd>> {
        ensure!(self.slots.available(), "busy or quarantined Spark slots");
        let _watch = load_watch::LoadWatch::new(stream)?;
        ensure!(
            self.device.library.cuda_get_device()? == self.device.id,
            "Spark pool execution device differs from the loaded rank"
        );
        let rank = &*self;
        let result = push::catch_startup("FITQ pool execution", || rank.bind_owners());
        // Both the LUT and slot sentinel use the loader's synchronous staging.
        let released = rank.device.library.release_sync_h2d_staging();
        let owners = result?;
        released?;
        load_watch::check()?;
        // The loader's upload window drains before the return landing.
        // The owner's reserved fallback upload stays live in its workspace.
        let returns = push::catch_startup("FITQ pool return", || {
            returns::ReturnArena::allocate(rank, system)
        })?;
        let generation = Generation {
            owners,
            returns,
            rank,
        };
        generation.returns.check(&generation.rank.verified)?;
        tracing::info!(
            rank = rank.verified.rank,
            owners = generation.owners.len(),
            "bound private FITQ Spark pool generation"
        );
        load_watch::check()?;
        Ok(generation)
    }

    fn workspace(&self) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
        use crate::shared::placement::SparkAdmission;

        let rank = &self.verified;
        let Weights::Exl3(weights) = &self.weights else {
            anyhow::bail!("Spark pool requires FITQ slot weights")
        };
        let ids = self.weights.layer_ids()?;
        let order = weights
            .first()
            .and_then(|w| w.fitq2_tile_order())
            .context("missing Spark pool tile order")?;
        // Price the installed packages and all retained staging slots. Sparse
        // layouts already passed plan_bindings. Each execution checks the
        // sparse descriptors against the same seal when binding the package.
        let mut workspace = SparkAdmission::fitq2_packages_workspace(
            &rank.model,
            &rank.packages,
            &ids,
            rank.world,
            1,
            rank.rank,
            rank.exports.programs(),
            order,
            &[],
        )?;
        let input = Exl3Worker::input_format(Some(&rank.model))?;
        for extent in rank.model.executions.owners() {
            let bytes = Exl3Worker::pool_upload_bytes(&rank.resident, input, extent.staging_rows)?;
            workspace.pinned_bytes = workspace
                .pinned_bytes
                .checked_add(u64::try_from(bytes)?)
                .context("Spark pool pinned workspace overflow")?;
        }
        Ok(workspace)
    }

    fn bind_owners(&self) -> Result<Vec<Execution<'_, 'd>>> {
        load_watch::check()?;
        let rank = &self.verified;
        let library = self.device.library;
        let Weights::Exl3(weights) = &self.weights else {
            anyhow::bail!("Spark pool requires FITQ slot weights")
        };
        let input = Exl3Worker::input_format(Some(&rank.model))?;
        let workspace = self.workspace()?;
        let required =
            usize::try_from(workspace.total().context("Spark pool workspace overflow")?)?
                .checked_add(rank.migration_bytes()?)
                .context("Spark pool retained peak overflow")?;
        ensure!(
            self.backing_bytes
                .checked_add(required)
                .is_some_and(|peak| peak <= rank.budget),
            "Spark pool execution owners exceed rank budget"
        );
        // The live free sample already excludes the loaded backing. Endpoints
        // and full serving admission still have to be settled before Ready.
        super::admit_worker_peak(library, rank.rank, rank.path, 0, required)?;
        let world = cuteafd_transport::expert::SparkWorld::canonical(rank.world)?;
        let mut remaining = usize::try_from(workspace.device_bytes)?;
        let mut owners = Vec::new();
        for extent in rank.model.executions.owners() {
            load_watch::check()?;
            let _scope = memory_ledger::scope(match extent.owner {
                cuteafd_core::ExecutionOwner::Decode(_) => "experts/workspace/decode",
                cuteafd_core::ExecutionOwner::Prefill => "experts/workspace/prefill",
            });
            let worker = Exl3Worker::with_rank_packages(
                library,
                weights.clone(),
                &rank.packages,
                extent.capacity,
                remaining,
                rank.exports,
                Exl3Epilogue::Sum,
                None,
                input,
                Some(extent),
                Some(&rank.resident),
            )?
            .for_rank(world, rank.rank)?;
            remaining = remaining
                .checked_sub(worker.workspace_bytes())
                .context("Spark pool workspace exhausted")?;
            let mut owner = Execution::Exl3(worker);
            owner.defer(
                usize::from(extent.buffered_units),
                extent.staging_rows as usize,
                extent.owner,
            )?;
            owner.prepare_waves(extent)?;
            owners.push(owner);
        }
        ensure!(
            remaining == 0,
            "Spark pool workspace differs from owner plan"
        );
        Ok(owners)
    }

    pub(super) fn reject(result: Result<Self>, stream: &mut TcpStream) -> anyhow::Error {
        let error = match result {
            Ok(loaded) => {
                tracing::info!(
                    rank = loaded.verified.rank,
                    path = loaded.verified.path.name(),
                    resident_bytes = loaded.verified.resident_bytes(),
                    layers = loaded.weights.len(),
                    "discarding unpublished FITQ Spark pool before admission"
                );
                drop(loaded);
                anyhow::anyhow!("capped Spark pool admission is disabled")
            }
            Err(error) => load_watch::cause(error),
        };
        let _ = cuteafd_transport::worker_selection::reject_worker_selection(stream, &error);
        error
    }
}

impl VerifiedRank {
    pub(super) fn resident_bytes(&self) -> usize {
        self.resident.arena().bytes()
    }

    /// Validate the actual sparse layout against each installed capacity
    /// before allocating a backing or accepting a push offer.
    fn plan_bindings(&self) -> Result<Vec<V41Exl3Residency>> {
        let layers = self.resident.layers();
        let ids = layers.keys().copied().collect::<Vec<_>>();
        let mut layouts = Vec::with_capacity(ids.len());
        for (&id, layer) in layers {
            load_watch::check()?;
            let layout = layer.mount().slot_layout(V41Exl3Layer::Backbone(id))?;
            // The row is logical, the word names that projection's packed slot.
            // FC1 and FC2 can use different tiers and different local indices.
            let bits = if layout.experts <= 512 { 9 } else { 10 };
            for p in layer.mount().projections() {
                let word = layer.descriptor_map()[p.kind.slot() * layout.experts + p.expert];
                ensure!(
                    word >= 0
                        && (word as usize >> bits) == p.tier_index
                        && word as usize & ((1 << bits) - 1) == p.tier_slot
                        && layer.tiers()[p.tier_index].marker == p.marker,
                    "Spark pool physical slot mismatch for {}",
                    p.record_name
                );
            }
            layouts.push(layout);
        }
        for (package, members) in ExpertPackage::held(&self.packages, &ids) {
            let selected = members
                .iter()
                .map(|&i| (&layers[&ids[i]], &layouts[i]))
                .collect::<Vec<_>>();
            let policy = Exl3RowPolicy::for_geometry(package.geometry);
            for cap in self
                .exports
                .programs()
                .capacities(policy, self.model.capacity() as usize)?
            {
                load_watch::check()?;
                let directory = self
                    .exports
                    .directory_for(&package.package, cap, package.ragged);
                Exl3Execution::validate_pool_residencies(&directory, &selected, package.geometry)?;
            }
        }
        Ok(layouts)
    }

    // The pending lease is counted by cuda_allocatable_memory_info. Price
    // the whole mapped range against that sample, including its final pad.
    fn admit_live(&self, library: &NativeLibrary, transient: usize, retained: usize) -> Result<()> {
        load_watch::check()?;
        let resident = self.resident_bytes();
        let pending = cuteafd_ffi::attic::pending_bytes();
        let backing = if pending == 0 {
            resident
        } else {
            let mapped = WeightArenaLayout::spark_backing_bytes(resident.try_into()?)?;
            ensure!(
                pending <= mapped,
                "Spark pool cannot use the pending carveout"
            );
            mapped.try_into()?
        };
        super::admit_worker_peak(
            library,
            self.rank,
            self.path,
            backing
                .checked_add(transient)
                .context("Spark pool load peak overflow")?,
            backing
                .checked_add(retained)
                .context("Spark pool retained peak overflow")?,
        )?;
        Ok(())
    }

    pub(super) fn load<'d>(
        self,
        library: &'d NativeLibrary,
        stream: &mut TcpStream,
        client: &PushClient,
    ) -> Result<LoadedRank<'d>> {
        let _watch = load_watch::LoadWatch::new(stream)?;
        load_watch::check()?;
        let owner = format!("experts/spark{}/fitq2-pool", self.rank);
        let _owner = memory_ledger::owner(&owner);
        let (mut arena, layouts) = push::catch_startup("FITQ pool loading", || {
            let planned = push::catch_startup("FITQ pool planning", || {
                library.release_sync_h2d_staging()?;
                Ok((self.plan_staging()?, self.plan_bindings()?))
            });
            match planned {
                Ok((Staging::Mount(plan), layouts)) => Ok((plan.load(library)?, layouts)),
                Ok((Staging::Push(plan), layouts)) => {
                    Ok((plan.load_with(library, stream, client)?, layouts))
                }
                Err(error) if self.path == LoadPath::Push => {
                    // Peers may already be waiting at Begin. A bootstrap error
                    // in place of this rank's offer would break group framing.
                    let reason = push::decline_before_offer(stream, error)?;
                    Err(PushStartupError::Uncommitted(Some(reason)).into())
                }
                Err(error) => Err(error),
            }
        })?;
        load_watch::check()?;
        let backing_bytes = self.check_backing(&mut arena, &owner)?;
        push::catch_startup("FITQ pool binding", || {
            LoadedRank::bind(self, arena, layouts, backing_bytes)
        })
    }

    fn check_backing(&self, arena: &mut DeviceWeightArena<'_>, owner: &str) -> Result<usize> {
        use memory_ledger::Space;
        ensure!(
            arena.layout() == self.resident.arena(),
            "Spark pool resident layout changed"
        );
        let raw = arena.unpublished_owner()?.raw_buffer();
        ensure!(
            raw.bytes == self.resident_bytes(),
            "Spark pool backing size changed"
        );
        // Media and sidecars can hold allocations concurrently. Reconcile only
        // this rank's owner, after the registered ring and upload windows drain.
        let mapped = raw.flags & cuteafd_ffi::DEVICE_BUFFER_FLAG_CARVEOUT != 0;
        let expected = if mapped {
            usize::try_from(WeightArenaLayout::spark_backing_bytes(
                raw.bytes.try_into()?,
            )?)?
        } else {
            raw.bytes
        };
        let mut carveout = 0;
        let mut device = None;
        for row in memory_ledger::allocations()
            .into_iter()
            .filter(|row| row.key.owner == Some(owner))
        {
            ensure!(
                row.key.device == raw.device_id && row.key.scope == "experts/weights",
                "Spark pool retained staging or a foreign device allocation"
            );
            match row.key.space {
                Space::Carveout
                    if mapped
                        && row.address == raw.ptr as usize
                        && row.key.tag.owner == "experts/spark-carveout" =>
                {
                    carveout = row.bytes
                }
                Space::Device if row.key.tag == arena.tag() && device.is_none() => {
                    device = Some(row)
                }
                _ => anyhow::bail!("unexpected Spark pool retained allocation"),
            }
        }
        ensure!(
            mapped == (carveout != 0)
                && match device {
                    Some(row) =>
                        (raw.ptr as usize).checked_add(carveout) == Some(row.address)
                            && carveout.checked_add(row.bytes) == Some(expected),
                    None => carveout == expected,
                },
            "Spark pool retained ledger differs from sealed backing"
        );
        tracing::info!(
            rank = self.rank,
            resident_bytes = raw.bytes,
            carveout_bytes = carveout,
            backing_bytes = expected,
            "reconciled unpublished FITQ Spark pool"
        );
        Ok(expected)
    }
}

enum Staging<'a> {
    Mount(Mount<'a>),
    Push(Box<Push<'a>>),
}

struct Push<'a> {
    verified: &'a VerifiedRank,
    delivery: super::push_fitq2::Delivery<'a>,
    offer: cuteafd_transport::worker_selection::push::Offer,
    root: std::path::PathBuf,
    transient: usize,
    retained: usize,
}

impl Push<'_> {
    fn admit(&self, library: &NativeLibrary) -> Result<()> {
        // Coverage was charged against the configured budget at preflight.
        // It is already resident when sampling live allocatable memory.
        self.verified
            .admit_live(library, self.transient, self.retained)
    }

    fn load_with<'d>(
        self,
        library: &'d NativeLibrary,
        stream: &mut TcpStream,
        client: &PushClient,
    ) -> Result<DeviceWeightArena<'d>> {
        use super::push_fitq2::{tag, Delivery};

        let verified = self.verified;
        let (delivery, credentials) =
            push::plan_offer(verified.resident.snapshot(), stream, |root, host| {
                ensure!(
                    root == self.root && host == self.offer.host,
                    "Spark pool push namespace changed"
                );
                self.admit(library)?;
                Ok((self.delivery, self.offer))
            })?
            .context("Spark pool push requires SparkNest")?;
        let Delivery {
            layout,
            expected,
            routed,
        } = delivery;
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/weights");
        let committed = push::required_receive(push::receive_covered_arena(
            library,
            layout,
            expected,
            verified.rank,
            client,
            stream,
            credentials,
            tag(),
            |owner| {
                push::catch_startup("FITQ pool initialization", || {
                    load_watch::check()?;
                    verified.initialize_push(owner, &routed)
                })
            },
        ))?;
        Ok(committed.expect("required_receive rejects uncommitted groups"))
    }
}

struct Mount<'a> {
    verified: &'a VerifiedRank,
    transient: usize,
    retained: usize,
}

impl Mount<'_> {
    fn load<'d>(self, library: &'d NativeLibrary) -> Result<DeviceWeightArena<'d>> {
        self.verified
            .admit_live(library, self.transient, self.retained)?;
        let device = Device {
            library,
            id: library.cuda_get_device()?,
        };
        let _scope = cuteafd_ffi::memory_ledger::scope("experts/weights");
        let mut arena = DeviceWeightArena::new(
            device,
            self.verified.resident.arena().clone(),
            super::push_fitq2::tag(),
        )?;
        let staged = push::catch_startup("FITQ pool mount", || self.stage_into(&mut arena));
        let released = library.release_sync_h2d_staging();
        let stats = staged?;
        let released = released?;
        tracing::info!(
            rank = self.verified.rank,
            resident_bytes = arena.allocation().raw_buffer().bytes,
            reader_peak_bytes = stats.peak_transient_bytes,
            released_upload_bytes = released,
            "loaded FITQ Spark pool resident weights"
        );
        Ok(arena)
    }

    fn stage_into(
        &self,
        arena: &mut DeviceWeightArena<'_>,
    ) -> Result<crate::shared::fitq2_staging::StagingStats> {
        use crate::shared::fitq2_staging::{stage_spark_pool, DeviceWeightArenaSink};
        ensure!(
            arena.layout() == self.verified.resident.arena(),
            "Spark pool mount arena differs from rank seal"
        );
        let device = arena.unpublished_owner()?.device;
        let mut sink = DeviceWeightArenaSink::new(device, arena)?;
        let stats = stage_spark_pool(&self.verified.resident, &mut sink)?;
        drop(sink.into_allocations()?);
        Ok(stats)
    }
}

fn image_extent(start: u64, bytes: u64, writeback: &Writeback) -> Result<std::ops::Range<u64>> {
    let end = start
        .checked_add(bytes)
        .context("Spark return extent overflow")?;
    ensure!(
        start % PULL_STAGING_SLOT_ALIGN_BYTES == 0,
        "unaligned Spark return image"
    );
    ensure!(
        bytes > 0 && bytes <= writeback.stride && end <= writeback.repack_bytes,
        "Spark return exceeds image payload"
    );
    Ok(start..end)
}

impl VerifiedRank {
    // There is one credit. Its payload ends before the ready word, even
    // when the registered host arena has additional THP padding.
    fn return_extent(&self, layer: usize, expert: usize) -> Result<std::ops::Range<u64>> {
        let (_, bytes) = *self
            .shares
            .get(&layer)
            .and_then(|row| row.get(expert))
            .with_context(|| {
                format!("no uniform Spark return for layer {layer} expert {expert}")
            })?;
        let image = self
            .repack
            .view("image.0")
            .context("missing Spark repack image")?;
        ensure!(
            bytes <= u64::try_from(image.bytes())?,
            "Spark writeback stride cannot hold layer {layer} expert {expert} in repack image"
        );
        let start = u64::try_from(image.offset())?;
        image_extent(start, bytes, &self.writeback).with_context(|| {
            format!("Spark writeback stride cannot hold layer {layer} expert {expert}")
        })
    }

    fn check_card_only_extents(&self) -> Result<()> {
        // Only initial card-only experts need to fit at startup. Check the
        // sealed local mask before planning either loading path. A larger
        // resident is legal but cannot subsequently be returned in this image.
        for (&id, row) in &self.shares {
            let resident = self.resident.layers()[&id].resident();
            for expert in 0..row.len() {
                if resident[expert / 64] & (1 << (expert % 64)) == 0 {
                    self.return_extent(id, expert)?;
                }
            }
        }
        Ok(())
    }

    fn initialize_push<'d>(
        &self,
        owner: crate::shared::memory::weight_arena::DeliveredArena<'d>,
        routed: &crate::shared::memory::push_fitq2::RoutedPush<'_>,
    ) -> Result<DeviceWeightArena<'d>> {
        let ready = routed.initialize(owner, routed.pinned_bytes())?;
        let mut arena = ready.into_weights(super::push_fitq2::tag())?;
        ensure!(
            arena.layout() == self.resident.arena(),
            "Spark pool push arena differs from rank seal"
        );
        arena.unpublished_owner()?;
        load_watch::check()?;
        Ok(arena)
    }

    fn migration_bytes(&self) -> Result<usize> {
        let registration = usize::try_from(self.writeback.registration_bytes)?;
        self.repack
            .bytes()
            .checked_add(usize::try_from(self.writeback.landing_bytes)?)
            .and_then(|n| n.checked_add(registration))
            .context("Spark pool migration budget overflow")
    }

    fn plan_staging(&self) -> Result<Staging<'_>> {
        let retained = self.migration_bytes()?;
        let plan = match self.path {
            LoadPath::Mount => Staging::Mount(Mount {
                verified: self,
                transient: crate::shared::fitq2_staging::spark_pool_mount_bytes(&self.resident)?,
                retained,
            }),
            LoadPath::Push => {
                let (delivery, offer, root) = super::push_fitq2::plan_pool(
                    &self.resident,
                    &self.selection_digest,
                    self.world,
                    self.rank,
                    self.budget,
                )?;
                let transient = delivery
                    .routed
                    .spark_pinned_peak()?
                    .checked_add(delivery.routed.tail_bytes())
                    .context("Spark pool push transient overflow")?;
                Staging::Push(Box::new(Push {
                    verified: self,
                    delivery,
                    offer,
                    root,
                    transient,
                    retained,
                }))
            }
        };
        // A lower bound only. Full launch also needs execution owners, live
        // memory admission and measured registration settlement before Ready.
        let transient = match &plan {
            Staging::Mount(mount) => mount.transient,
            Staging::Push(push) => push
                .transient
                .checked_add(push.delivery.expected.heap_bytes())
                .context("Spark pool push staging overflow")?,
        };
        // Loading and serving have distinct peaks. Check both sums before the
        // plan escapes, without adding migration owners to the loader peak.
        super::super::weight_layout::admit(self.resident.arena(), transient, 0, self.budget)?;
        super::super::weight_layout::admit(self.resident.arena(), 0, retained, self.budget)?;
        Ok(plan)
    }
}

#[cfg(test)]
#[test]
fn return_extent_stops_before_the_ready_word() -> Result<()> {
    let price = Writeback::price(4096, 1)?;
    assert_eq!(
        image_extent(0, price.stride, &price)?,
        0..price.repack_bytes
    );
    assert!(image_extent(0, price.stride + 1, &price).is_err());
    assert!(image_extent(price.stride, 1, &price).is_err());
    assert!(image_extent(1, 1, &price)
        .unwrap_err()
        .to_string()
        .contains("unaligned"));
    assert!(image_extent(0, 0, &price).is_err());
    assert!(image_extent(u64::MAX, 1, &price)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
    Ok(())
}

#[cfg(test)]
#[test]
fn capped_start_reconstructs_the_worker_rank_without_admitting_a_load() -> Result<()> {
    use super::fitq2_service_tests::{test_service_config, write_nemochonk_nano_fitq2_snapshot};
    use crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package;
    use cuteafd_core::{Exl3RowPolicy, ExpertGeometry, SparkEndpoint, SparkIngress};
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_Q2K3P5, FITQ_Q3K2P5},
        fitq2::slots::SlotClass,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill::Policy,
        },
    };
    use cuteafd_transport::worker_selection::ModelAdmission;
    use std::collections::BTreeSet;

    // A pending attic lease can be consumed by any Spark loader in the process.
    // Keep it out of concurrently running tests that do not take the attic lock.
    const CHILD: &str = "CUTEAFD_TEST_CAPPED_SPARK_CARVEOUT";
    const SUCCESS: &str = "CUTEAFD_CAPPED_SPARK_CHILD_COMPLETED";
    if std::env::var_os(CHILD).as_deref() != Some(std::ffi::OsStr::new("1")) {
        let test = "shared::experts::service::pool::capped_start_reconstructs_the_worker_rank_without_admitting_a_load";
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", test, "--nocapture"])
            .env(CHILD, "1")
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        ensure!(
            output.status.success() && stdout.contains(SUCCESS),
            "isolated capped worker test failed: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }

    let g = ExpertGeometry::NEMOCHONK_NANO;
    cuteafd_core::set_expert_geometry(g).map_err(|set| anyhow::anyhow!("geometry {set:?}"))?;
    let root = tempfile::tempdir()?;
    let dir = tempfile::tempdir_in(root.path())?;
    write_nemochonk_nano_fitq2_snapshot(dir.path(), Some(128), "fq3p5")?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let mut config = test_service_config(
        dir.path().to_owned(),
        dir.path().join("libcuteafd_native.so"),
        None,
        2,
        1,
    )?;
    let experts = Experts::open(&config, &view, "nemochonk")?;
    let Experts::Fitq2(source) = &experts else {
        anyhow::bail!("expected native FITQ")
    };
    let order = ExpertTileOrder::InputMajor;
    let mut first = config.clone();
    first.rank = 0;
    for worker in [&first, &config] {
        write_spark_fitq2_slot_package(
            &source.package_directory(worker)?,
            g,
            2,
            1,
            SlotClass::M,
            order,
            &Exl3RowPolicy::for_geometry(g).capacities(64)?,
            "bf16",
            false,
        )?;
    }
    let install = |worker| -> Result<_> {
        let package = source.package_directory(worker)?;
        let dirs = Exl3RowPolicy::for_geometry(g)
            .capacities(64)?
            .into_iter()
            .map(|capacity| package.join(format!("m{capacity}")))
            .collect::<Vec<_>>();
        let modules = crate::shared::experts::rtx::exl3::fitq2::fixture::install_cpu_slot_modules(
            &dirs,
            g,
            2,
            SlotClass::M,
            2,
        )?;
        Ok((dirs, modules))
    };
    let _first = install(&first)?;
    let (dirs, modules) = install(&config)?;
    let model = ModelAdmission::new(
        vec![SparkEndpoint {
            ring_depth: None,
            capacity: 64,
            ingress: SparkIngress::Bf16,
            partial_reply_bytes: None,
        }],
        cuteafd_loader_plan::plan::layout::configured_spark_rings()?,
        cuteafd_core::SparkExecutions::admit(&[64], 64, 32, 2, &cuteafd_core::EXL3_CAPACITIES)?,
    )?;
    let select = |layers: &[usize]| -> Result<WorkerSelection> {
        WorkerSelection::new(
            WorkerIdentity::from_view(&view, g, config.spark_world()?)?,
            layers,
        )?
        .with_model(model.clone())?
        .with_fitq_prefill(Policy::Exact)
        .with_expected_worker_sessions(vec![11, 12])
    };
    let selection = select(&[3])?;
    // Expert 2 lands in physical slot 0. Leave the other tier empty.
    let cold = (0..g.experts as usize)
        .filter(|&e| e != 2)
        .map(|e| (3, e))
        .collect::<BTreeSet<_>>();
    let resident = (0..2)
        .map(|rank| spark_pool_layout(&view, 2, rank, order, g.experts as usize, &[3], &cold))
        .collect::<Result<Vec<_>>>()?;
    let seal_rank = |selection: &WorkerSelection,
                     cold: &BTreeSet<_>,
                     resident: &[SparkPoolLayout],
                     marker: usize,
                     extra: u64|
     -> Result<WorkerSelection> {
        let bytes = fitq2_spark_share_bytes_for_codes(
            g.hidden as usize,
            g.intermediate as usize,
            2,
            false,
            marker as u32,
            marker as u32,
        )?;
        let price = Writeback::price(bytes + extra, 1)?;
        let pinned = source
            .layer_prefixes
            .len()
            .checked_sub(selection.layers().len())
            .context("selected more layers than the routed suffix")?;
        let arenas = (0..2)
            .map(|rank| {
                price.layout(
                    &format!("nemochonk.spark{rank}.experts.{pinned}.migration"),
                    rank,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let ranks = resident
            .iter()
            .zip(&arenas)
            .map(|(resident, (repack, _))| RankLayout {
                resident,
                repack,
                writeback: &price,
            })
            .collect::<Vec<_>>();
        selection
            .clone()
            .with_fitq_pool(pinned, order, cold, &ranks)
    };
    let seal = |marker, extra| seal_rank(&selection, &cold, &resident, marker, extra);
    let valid = seal(FITQ_Q2K3P5, 0)?;
    let mounted = experts.verify_pool_selection(&config, &valid, 12)?;
    assert_eq!(mounted.resident, resident[1]);
    assert!(mounted.return_extent(1, 0).is_err());
    assert!(mounted.return_extent(3, g.experts as usize).is_err());
    assert!(mounted.return_extent(3, 0)?.end < mounted.return_extent(3, 1)?.end);

    // A narrow image covers every card-only expert but not the wider
    // residents. A future return of one of those residents must fail.
    let narrow_cold = BTreeSet::from([(3, 0)]);
    let narrow_layout = (0..2)
        .map(|rank| {
            spark_pool_layout(
                &view,
                2,
                rank,
                order,
                g.experts as usize,
                &[3],
                &narrow_cold,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let narrow = seal_rank(&selection, &narrow_cold, &narrow_layout, FITQ_Q3K2P5, 0)?;
    for sealed in [narrow.clone(), narrow.with_push_weights()] {
        let narrow_rank = experts.verify_pool_selection(&config, &sealed, 12)?;
        if !sealed.push_weights() {
            narrow_rank.plan_staging()?;
            let mut layouts = narrow_rank.plan_bindings()?;
            let map = &layouts[0]
                .buffers
                .iter()
                .find(|b| b.name == "descriptor_map")
                .unwrap()
                .initial_words;
            let e = g.experts as usize;
            for row in [e, 2 * e] {
                // The surviving odd and even experts use different tiers.
                assert_eq!(&map[row..row + 5], &[-1, 1 << 9, 0, (1 << 9) | 1, 1]);
            }
            // Swapping two live slots in the same tier passes bounds and
            // uniqueness checks but points the logical rows at other weights.
            let layout = &mut layouts[0];
            layout
                .buffers
                .iter_mut()
                .find(|b| b.name == "descriptor_map")
                .unwrap()
                .initial_words
                .swap(e + 2, e + 4);
            let package = &narrow_rank.packages[0];
            let cap = Exl3RowPolicy::for_geometry(g).capacities(64)?[0];
            let directory = narrow_rank
                .exports
                .directory_for(&package.package, cap, false);
            let err = Exl3Execution::validate_pool_residencies(
                &directory,
                &[(&narrow_rank.resident.layers()[&3], layout)],
                g,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("differs from sealed pool"),
                "{err:#}"
            );
        }
        assert_eq!(
            narrow_rank.return_extent(3, 0)?,
            mounted.return_extent(3, 0)?
        );
        assert_eq!(
            narrow_rank.return_extent(3, 2)?,
            mounted.return_extent(3, 0)?
        );
        let error = narrow_rank.return_extent(3, 1).unwrap_err();
        assert!(error.to_string().contains("writeback stride"), "{error:#}");
    }
    // No SparkNest namespace exists yet. Both paths must reject the seal
    // before a verified rank escapes to the delivery planner.
    for rejected in [seal(FITQ_Q3K2P5, 0)?, seal(FITQ_Q2K3P5, 4096)?] {
        for sealed in [rejected.clone(), rejected.with_push_weights()] {
            let err = experts
                .verify_pool_selection(&config, &sealed, 12)
                .unwrap_err();
            assert!(err.to_string().contains("writeback stride"), "{err:#}");
        }
    }

    let Staging::Mount(mount) = mounted.plan_staging()? else {
        anyhow::bail!("expected mount")
    };
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    {
        use crate::shared::memory::TEST_ARENA;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let layout = resident[1].arena();
        let other = layout.clone().with_id("different-rank")?;
        let mut wrong = DeviceWeightArena::new(device, other, TEST_ARENA)?;
        let err = mount.stage_into(&mut wrong).unwrap_err();
        assert!(
            err.to_string().contains("differs from rank seal"),
            "{err:#}"
        );
        drop(wrong);

        let mut arena = DeviceWeightArena::new(device, layout.clone(), TEST_ARENA)?;
        let err = mounted
            .check_backing(&mut arena, "experts/spark0/fitq2-pool")
            .unwrap_err();
        assert!(err.to_string().contains("retained ledger"), "{err:#}");
        let (name, region) = layout.views().first_key_value().unwrap();
        let published = arena.view(name, region.bytes())?;
        let err = mount.stage_into(&mut arena).unwrap_err();
        assert!(
            err.to_string().contains("published weight arena"),
            "{err:#}"
        );
        drop(published);
        drop(arena);

        receive::carveout(&experts, &config, &valid, &fixture, &library)?;

        let ring = usize::try_from(resident[1].layers()[&3].mount().staging_bytes())?;
        let upload = resident[1].layers()[&3]
            .mount()
            .projections()
            .iter()
            .map(|p| p.tiles_bytes)
            .max()
            .context("expected resident tiles")?
            .min(cuteafd_ffi::SYNC_H2D_CHUNK_BYTES);
        let peak = layout.bytes() + ring + upload;
        assert_eq!(mount.transient, ring + upload);
        fixture.configure_memory(&library, 0, peak - 1)?;
        let err = mount
            .load(&library)
            .err()
            .context("loaded above live memory")?;
        assert!(
            err.to_string().contains("Spark worker mount needs"),
            "{err:#}"
        );
        assert_eq!(fixture.device_bytes(&library, 0)?, 0);

        // Leave the full load peak free alongside the first backing. Only
        // retained-owner reconciliation should refuse the second load.
        fixture.configure_memory(&library, 0, peak + layout.bytes())?;
        receive::duplicate_backing(&experts, &config, &valid, &fixture, &library)?;

        fixture.configure_memory(&library, 0, peak)?;
        receive::incompatible_program(
            &experts,
            &config,
            &valid,
            &fixture,
            &library,
            dirs.last().unwrap(),
        )?;
        // The original export has been restored. The same selection must load.
        receive::mount(
            &experts,
            &config,
            &valid,
            &resident[1],
            &fixture,
            &library,
            Some(&modules),
        )?;
    }
    // Exercise one packed rank with different membership on either side of
    // the layer boundary. In particular, an all-cold layer keeps its own
    // guards, rotations and maps even when its neighbour fills both tiers.
    let both = select(&[1, 3])?;
    let pick = |first: fn(usize) -> bool, last: fn(usize) -> bool| {
        let n = g.experts as usize;
        (0..n)
            .filter(|&e| first(e))
            .map(|e| (1, e))
            .chain((0..n).filter(|&e| last(e)).map(|e| (3, e)))
            .collect::<BTreeSet<_>>()
    };
    for (case, omitted) in [
        ("partial then cold", pick(|e| e % 3 == 0, |_| true)),
        ("cold then partial", pick(|_| true, |e| e % 5 != 4)),
        ("complete then partial", pick(|_| false, |e| e < 300)),
        ("opposite tiers", pick(|e| e % 2 == 0, |e| e % 2 == 1)),
    ] {
        let plans = (0..2)
            .map(|rank| {
                spark_pool_layout(&view, 2, rank, order, g.experts as usize, &[1, 3], &omitted)
            })
            .collect::<Result<Vec<_>>>()?;
        let sealed = seal_rank(&both, &omitted, &plans, FITQ_Q2K3P5, 0)?;
        let peak = plans[1].arena().bytes()
            + crate::shared::fitq2_staging::spark_pool_mount_bytes(&plans[1])?.max(
                experts
                    .verify_pool_selection(&config, &sealed, 12)?
                    .migration_bytes()?,
            );
        fixture.configure_memory(&library, 0, peak)?;
        receive::mount(
            &experts, &config, &sealed, &plans[1], &fixture, &library, None,
        )
        .with_context(|| format!("two-layer Spark rank: {case}"))?;
    }
    let preflight =
        |config: &NativeExpertServiceConfig, selection: &WorkerSelection| -> Result<()> {
            let rank = experts.verify_pool_selection(config, selection, 12)?;
            rank.plan_staging()?;
            Ok(())
        };
    let push = valid.clone().with_push_weights();
    assert!(preflight(&config, &push).is_err());
    receive::cancel_and_decline(&experts, &config, &valid, &push, &library)?;
    assert_eq!(fixture.device_bytes(&library, 0)?, 0);
    super::tests::sparknest_namespace(dir.path())?;
    let pushed = experts.verify_pool_selection(&config, &push, 12)?;
    let Staging::Push(planned) = pushed.plan_staging()? else {
        anyhow::bail!("expected push")
    };
    let delivery = &planned.delivery;
    assert_eq!(delivery.layout.bytes(), resident[1].arena().bytes());
    assert!(delivery.routed.tail_bytes() > 0);
    let check_peak = |sealed: &WorkerSelection, peak: usize, reason: &str| -> Result<()> {
        let mut bounded = config.clone();
        bounded.device_budget = peak;
        preflight(&bounded, sealed)?;
        bounded.device_budget -= 1;
        let err = preflight(&bounded, sealed).unwrap_err();
        assert!(err.to_string().contains(reason), "{err:#}");
        Ok(())
    };
    let retained = mounted.repack.bytes()
        + usize::try_from(mounted.writeback.landing_bytes + mounted.writeback.registration_bytes)?;
    let staging = crate::shared::fitq2_staging::spark_pool_mount_bytes(&resident[1])?;
    let bytes = resident[1].arena().bytes();
    assert!(staging > retained);
    check_peak(&valid, bytes + staging, "0 workspace bytes")?;
    let push_peak = delivery.layout.logical_bytes()
        + delivery.routed.spark_pinned_peak()?
        + delivery.expected.heap_bytes();
    check_peak(&push, push_peak, "0 workspace bytes")?;

    // With no projection payload the load fits even one byte below the
    // retained peak. Only the migration owners can cause this refusal.
    let all_cold = (0..g.experts as usize)
        .map(|e| (3, e))
        .collect::<BTreeSet<_>>();
    let empty = (0..2)
        .map(|rank| spark_pool_layout(&view, 2, rank, order, g.experts as usize, &[3], &all_cold))
        .collect::<Result<Vec<_>>>()?;
    let cold_selection = seal_rank(&selection, &all_cold, &empty, FITQ_Q2K3P5, 0)?;
    assert_eq!(empty[1].layers()[&3].mount().staging_bytes(), 0);
    let cold_staging = crate::shared::fitq2_staging::spark_pool_mount_bytes(&empty[1])?;
    assert!(cold_staging > 0 && cold_staging < retained);
    check_peak(
        &cold_selection,
        empty[1].arena().bytes() + retained,
        &format!("0 staging + {retained} workspace bytes"),
    )?;
    fixture.configure_memory(&library, 0, empty[1].arena().bytes() + retained)?;
    receive::mount(
        &experts,
        &config,
        &cold_selection,
        &empty[1],
        &fixture,
        &library,
        Some(&modules),
    )?;
    let cold_selection = cold_selection.with_push_weights();
    let cold_push = experts.verify_pool_selection(&config, &cold_selection, 12)?;
    let Staging::Push(cold_planned) = cold_push.plan_staging()? else {
        anyhow::bail!("expected cold push")
    };
    let cold_delivery = &cold_planned.delivery;
    assert_eq!(
        cold_delivery.layout.logical_bytes(),
        empty[1].arena().bytes()
    );
    assert_eq!(cold_delivery.routed.tail_bytes(), 0);

    // The coordinator only has the admitted physical ranks and live sessions.
    // Both workers independently reconstruct their layouts from the headers.
    use super::checked_pool_push;
    for (sealed, layouts, second) in [
        (&push, &resident, planned),
        (&cold_selection, &empty, cold_planned),
    ] {
        let worker = experts.verify_pool_selection(&first, sealed, 11)?;
        let Staging::Push(first_push) = worker.plan_staging()? else {
            anyhow::bail!("expected rank zero push")
        };
        let offers = [first_push.offer.clone(), second.offer.clone()];
        let price = Writeback::price(sealed.fitq_pool().unwrap().stride(), 1)?;
        let arenas = (0..2)
            .map(|rank| price.layout(&format!("nemochonk.spark{rank}.experts.1.migration"), rank))
            .collect::<Result<Vec<_>>>()?;
        let ranks = [0, 1].map(|rank| RankLayout {
            resident: &layouts[rank],
            repack: &arenas[rank].0,
            writeback: &price,
        });
        let check = |offers: &[_]| checked_pool_push(&view, sealed, &ranks, &[11, 12], offers);
        let checked = check(&offers)?;
        check_push_mapping(&checked, &offers, layouts, g)?;
        send::transactions(&view, sealed, &ranks, [&worker, second.verified])?;

        // Live memory already excludes the worker's coverage metadata. Test
        // both sides of the boundary before touching the device.
        let live = |plan: &Push<'_>| -> Result<usize> {
            let load =
                plan.delivery.layout.logical_bytes() + plan.delivery.routed.spark_pinned_peak()?;
            Ok(load.max(plan.delivery.layout.bytes() + retained))
        };
        fixture.configure_memory(&library, 0, live(&first_push)? - 1)?;
        receive::decline(*first_push, &library, "Spark worker push needs")?;
        assert_eq!(fixture.device_bytes(&library, 0)?, 0);
        fixture.configure_memory(&library, 0, live(&second)?)?;
        receive::transactions(
            *second, &checked, &fixture, &library, &experts, &config, sealed, &modules,
        )?;

        let mut swapped = offers.clone();
        swapped.swap(0, 1);
        assert!(check(&swapped).is_err());
        let mut swapped = ranks;
        swapped.swap(0, 1);
        assert!(checked_pool_push(&view, sealed, &swapped, &[11, 12], &offers).is_err());
        assert!(check(&offers[..1]).is_err());
        assert!(checked_pool_push(&view, sealed, &ranks, &[12, 11], &offers).is_err());
        assert!(checked_pool_push(&view, &valid, &ranks, &[11, 12], &offers).is_err());
        let mut changed = offers.clone();
        changed[1].host.clear();
        assert!(check(&changed).is_err());
        let mut changed = offers.clone();
        changed[1].arena_bytes -= 1;
        assert!(check(&changed).is_err());
        changed[1].arena_bytes += 2;
        assert!(check(&changed).is_err());
        let mut changed = offers.clone();
        changed[1].placement[0].fingerprint = offers[0].placement[0].fingerprint.clone();
        assert!(check(&changed).is_err());
        let mut changed = offers.clone();
        changed[1].placement[0].slice.projection_counts.clear();
        assert!(check(&changed).is_err());
    }

    // A stale plan cannot join after losing its namespace or moving to a
    // different SparkNest root, even if that namespace has the same host.
    let Staging::Push(missing) = pushed.plan_staging()? else {
        anyhow::bail!("expected push")
    };
    let Staging::Push(changed) = pushed.plan_staging()? else {
        anyhow::bail!("expected push")
    };
    let saved = root.path().join("saved");
    std::fs::rename(dir.path(), &saved)?;
    std::fs::create_dir(dir.path())?;
    receive::decline(*missing, &library, "requires SparkNest")?;
    super::tests::sparknest_namespace(root.path())?;
    receive::decline(*changed, &library, "namespace changed")?;
    assert_eq!(fixture.device_bytes(&library, 0)?, 0);
    std::fs::rename(saved, dir.path())?;

    let mut wrong_snapshot = config.clone();
    wrong_snapshot.snapshot = dir.path().join("other");
    for sealed in [&valid, &push] {
        preflight(&config, sealed)?;
        assert!(preflight(&wrong_snapshot, sealed).is_err());
    }
    assert!(experts.verify_pool_selection(&config, &valid, 11).is_err());
    for (field, value, reason) in [
        ("pinned_layers", serde_json::json!(0), "routed suffix"),
        (
            "layout_digests",
            serde_json::json!(["a".repeat(64), "b".repeat(64)]),
            "digest mismatch",
        ),
    ] {
        let mut wire = serde_json::to_value(&valid)?;
        wire["fitq_pool"][field] = value;
        let err = experts
            .verify_pool_selection(&config, &serde_json::from_value(wire)?, 12)
            .unwrap_err();
        assert!(err.to_string().contains(reason), "{err:#}");
    }
    let pair = || -> Result<_> {
        Ok([
            experts.verify_pool_selection(&first, &valid, 11)?,
            experts.verify_pool_selection(&config, &valid, 12)?,
        ])
    };
    use returns::delivery::{check, Case};
    check(pair()?, &view, &fixture, &library, Case::LostGrant)?;
    check(pair()?, &view, &fixture, &library, Case::Delivered)?;
    let fault = pair()?;
    for sealed in [valid, push] {
        assert!(experts.admit_selection(&mut config, &sealed).is_err());
        assert!(config.selected_layers.is_none() && config.model_admission.is_none());
    }
    experts.admit_selection(&mut config, &selection)?;
    check(fault, &view, &fixture, &library, Case::FailedDrain)?;
    println!("{SUCCESS}");
    Ok(())
}

#[cfg(test)]
fn check_push_mapping(
    checked: &cuteafd_loader_placement::push_load::builder::CheckedPlan,
    offers: &[cuteafd_transport::worker_selection::push::Offer],
    layouts: &[SparkPoolLayout],
    g: cuteafd_core::ExpertGeometry,
) -> Result<()> {
    for (rank, offer) in offers.iter().enumerate() {
        let slice = &offer.placement[0].slice;
        assert_eq!(slice.layer, 3);
        assert_eq!(slice.width, g.intermediate / 2);
        assert_eq!(slice.first, rank as u32 * slice.width);
        assert_eq!(checked.arenas[rank], offer.arena_bytes);
        let layout = &layouts[rank];
        let layer = &layout.layers()[&3];
        let projections = layer.mount().projections();
        let entries = checked
            .plan
            .entries
            .iter()
            .filter(|entry| entry.rank as usize == rank);
        if projections.is_empty() {
            assert!(entries.count() == 0);
            assert!(slice
                .projection_counts
                .iter()
                .all(|counts| *counts == [0; 3]));
            assert_eq!(offer.arena_bytes, layout.arena().bytes() as u64);
            continue;
        }
        assert_eq!(projections.len(), 2);
        assert!(slice.projection_counts.contains(&[0, 1, 1]));
        assert!(slice.projection_counts.contains(&[0, 0, 0]));
        let mut runs = BTreeMap::new();
        for entry in entries {
            let pattern = &checked.plan.patterns[entry.pattern as usize];
            for (src, dst) in pattern.runs() {
                let dst = entry.dst_base + dst;
                let end = dst + u64::from(pattern.run);
                assert!(end <= offer.arena_bytes);
                assert!(runs.insert(dst, (end, entry.src_base + src)).is_none());
            }
        }
        let source_at = |dst: usize| {
            let dst = dst as u64;
            let (&start, &(end, src)) = runs.range(..=dst).next_back().unwrap();
            assert!(dst < end);
            src + (dst - start)
        };
        // Check the rank's actual input-major tile rows and scale ranges
        // against the resident header descriptors, even for pitched reads.
        for p in projections {
            assert_eq!((p.expert, p.tier_slot), (2, 0));
            let base = |name: &str| {
                layout
                    .arena()
                    .view(&format!("layers.3.{name}"))
                    .unwrap()
                    .offset()
            };
            let tiles = base(&p.tiles_buffer) + p.tiles_offset;
            for (row, k) in p.k_tile_range.clone().enumerate() {
                let offset = (k * (p.global_shape[0] / 16) + p.n_tile_range.start) * p.tile_bytes;
                assert_eq!(
                    source_at(tiles + row * p.n_tile_range.len() * p.tile_bytes),
                    p.weights_part.byte_offset + offset as u64
                );
            }
            assert_eq!(
                source_at(base(&p.srow_buffer) + p.srow_offset),
                p.s_row_part.byte_offset + (p.s_row_range.start * 4) as u64
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod dispatch;

#[cfg(test)]
mod receive;

#[cfg(test)]
mod send;
