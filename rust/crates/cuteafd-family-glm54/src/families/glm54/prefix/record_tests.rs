//! Drive the real owner-thread record scheduler with a one-ticket vault. No
//! network DMA is issued. The native fixture runs the owner stream copy.
use super::*;
use crate::shared::kv_paging::{
    records::{LeasedRecords, RecordSelection},
    *,
};
use crate::shared::prefix::remote_copy::VaultStatus;
use cuteafd_core::{prefix::SnapshotKind, remote_arena::KvVaultLayout};
use std::sync::Arc;

struct Records {
    layout: KvVaultLayout,
    pending: bool,
}

impl ServingVault<HostCopyEngine<'_>> for Records {
    fn backing_tier(&self) -> BackingTier {
        self.tier()
    }
    fn access_vault(
        &mut self,
        _: &mut PrefixCache<HostCopyEngine<'_>>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        f(self);
        Ok(())
    }
}

impl BackingVault for Records {
    fn tier(&self) -> BackingTier {
        BackingTier::SparkRdma
    }
    fn health(&self) -> &TierHealth {
        &TierHealth::Active
    }
    fn vault_count(&self) -> usize {
        1
    }
    fn vault_layout(&self, id: u32) -> Result<KvVaultLayout, KvPagingError> {
        assert_eq!(id, 0);
        Ok(self.layout)
    }
    fn vault_geometry(&self, id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        VaultComponentGeometry::full_density(self.vault_layout(id)?)
    }
    fn vault_capacity(&self, _: u32) -> Result<u32, KvPagingError> {
        Ok(2)
    }
    fn vault_free_slots(&self, _: u32) -> Result<u32, KvPagingError> {
        Ok(0)
    }
    fn destination_address_space(&self, _: u32) -> u64 {
        0
    }
    fn reserve_slot(&mut self, _: u32) -> Result<(u32, u64), KvPagingError> {
        unreachable!()
    }
    fn release_slot(&mut self, _: u32, _: u32, _: u64) -> Result<(), KvPagingError> {
        Ok(())
    }
    fn submit_seal(&mut self, _: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        unreachable!()
    }
    fn submit_fetch(&mut self, _: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        unreachable!()
    }
    fn submit_records(&mut self, _: &LeasedRecords<'_>) -> Result<BackingTicket, KvPagingError> {
        assert!(!self.pending);
        self.pending = true;
        Ok(BackingTicket::Host(1))
    }
    fn drive(&mut self) -> Result<(), KvPagingError> {
        Ok(())
    }
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        assert_eq!(ticket, BackingTicket::Host(1));
        assert!(std::mem::take(&mut self.pending));
        VaultStatus::CompleteGpuVisible
    }
    fn has_pending_work(&self) -> bool {
        self.pending
    }
    fn mark_down(&mut self, _: bool, reason: String) {
        panic!("{reason}")
    }
}

pub(super) async fn check_history(
    prefix: &mut Prefix<'_>,
    mapper: PrefixFamilyPageMapper,
    fixture: &cuteafd_ffi::native_library_lifetime_fixture::Fixture,
    plan: &cuteafd_loader_glm54::families::glm54::placement::RecordScratchPlan,
) -> Result<()> {
    let (banks, page) = mapper.component_specs()[0];
    let vault = Records {
        layout: KvVaultLayout::new(2, banks, page, 1)?,
        pending: false,
    };
    let mut cache = PrefixCache::new(
        prefix.layout(),
        PrefixConfig {
            entries: 2,
            mark_slots: 2,
            keep_logits: false,
            min_tokens: PAGE_ROWS,
        },
        None,
    )?;
    let mut tier = KvTierRuntime::new(
        KvTierConfig {
            mode: KvTierMode::Spark,
            native_unit_rows: PAGE_ROWS as u16,
            ..Default::default()
        },
        Box::new(vault),
        None,
        Box::new(mapper),
        None,
        WakeSignal::new(),
        Arc::default(),
        Arc::default(),
    )?;
    let binding = |idx: usize| VaultSlotBinding {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        slot: idx as u32,
        generation: 1,
        subpage_rows: PAGE_ROWS as u16,
    };
    let spark = BackingTier::SparkRdma;
    let snapshot = tier
        .coordinator_mut()
        .record_vaulted_snapshot(VaultedSnapshot {
            snapshot_id: 0,
            kind: SnapshotKind::Turn,
            last_use: 1,
            tokens: (0..2 * PAGE_ROWS as u32).collect(),
            tier: spark,
            shared_prefix: None,
            units: (0..2)
                .map(|idx| VaultedUnit {
                    logical_unit_idx: idx,
                    native_unit_rows: PAGE_ROWS as u16,
                    tier: spark,
                    legs: vec![binding(idx)],
                })
                .collect(),
            pinned_by_restore: false,
        })?;
    let owners = prefix.caches.len();
    let mut event = tier.pin_gpu_step(0, vec![])?;
    let saved = prefix.caches[0].miss.take();
    assert!(prefix
        .fetch_history_records(
            &mut tier,
            &mut cache,
            0,
            0,
            snapshot,
            event,
            || unreachable!()
        )
        .await
        .is_err());
    prefix.caches[0].miss = saved;
    for (gpu, bank) in [(owners, 0), (0, banks as usize)] {
        assert!(prefix
            .fetch_history_records(
                &mut tier,
                &mut cache,
                gpu,
                bank,
                snapshot,
                event,
                || unreachable!()
            )
            .await
            .is_err());
    }
    for gpu in 0..owners {
        let selection = RecordSelection {
            logical_unit: gpu,
            binding: binding(gpu),
            bank: 0,
            rows: &[2, 63],
        };
        let mut invalid = vec![
            RecordSelection {
                bank: 1,
                ..selection
            },
            RecordSelection {
                binding: VaultSlotBinding {
                    vault_id: 1,
                    ..selection.binding
                },
                ..selection
            },
            RecordSelection {
                binding: VaultSlotBinding {
                    generation: 2,
                    ..selection.binding
                },
                ..selection
            },
        ];
        if owners == 2 {
            invalid.push(RecordSelection {
                logical_unit: 1 - gpu,
                binding: binding(1 - gpu),
                ..selection
            });
        }
        for bad in invalid {
            let mixed = [selection, bad];
            assert!(prefix
                .fetch_history_records(&mut tier, &mut cache, gpu, 0, snapshot, event, || Ok(Some(
                    &mixed
                )))
                .await
                .is_err());
            assert!(!tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
        }
        assert!(prefix
            .fetch_history_records(&mut tier, &mut cache, gpu, 0, snapshot, event, || Ok(Some(
                &[]
            )))
            .await?
            .is_none());
        assert!(!tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
        let stream = &prefix.readers[gpu];
        let device = stream.device;
        let allocation = prefix.caches[gpu].miss.as_ref().unwrap().allocation.buffer;
        let record = page.record_bytes as usize;
        let batch = [selection, selection];
        let bytes = 4 * record;
        let dst = view(allocation, plan.bank_offset(0).unwrap(), bytes + 1)?;
        // A byte pattern per ordered row, including the repeated selection.
        let payload: Vec<_> = batch
            .iter()
            .flat_map(|s| s.rows)
            .flat_map(|&row| (0..record).map(move |i| (row as usize + gpu + i) as u8))
            .collect();
        device.run(|| device.library.copy_h2d(allocation, &payload))?;
        if owners == 1 {
            // The fixture defers copies until their stream drains. Dropping
            // during the wait must finish the copy before step retirement.
            fixture.trace_stream_queries(device.library)?;
            {
                let mut read = std::pin::pin!(prefix.fetch_history_records(
                    &mut tier,
                    &mut cache,
                    gpu,
                    0,
                    snapshot,
                    event,
                    || Ok(Some(&batch))
                ));
                std::future::poll_fn(|cx| {
                    assert!(std::future::Future::poll(read.as_mut(), cx).is_pending());
                    std::task::Poll::Ready(())
                })
                .await;
                assert!(fixture.events()?.contains('q'));
            }
            let mut copied = vec![0; bytes];
            stream.copy_d2h(&mut copied, dst)?;
            assert_eq!(copied, payload);
            assert!(tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
            tier.retire_gpu_step(event);
            event = tier.pin_gpu_step(0, vec![])?;
            fixture.immediate_copies(device.library)?;
        }
        fixture.configure_pack(device.library, 1, 0)?;
        let before = fixture.events()?.len();
        assert!(prefix
            .fetch_history_records(&mut tier, &mut cache, gpu, 0, snapshot, event, || Ok(Some(
                &batch
            )))
            .await
            .is_err());
        assert!(fixture.events()?[before..].contains("CS"));
        assert!(tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
        tier.retire_gpu_step(event);
        event = tier.pin_gpu_step(0, vec![])?;
        fixture.configure_pack(device.library, 0, 0)?;
        for count in [2, 1] {
            let live = count * 2 * record;
            device.run(|| device.library.copy_h2d(dst, &vec![0xac; dst.bytes]))?;
            let landing = prefix
                .fetch_history_records(&mut tier, &mut cache, gpu, 0, snapshot, event, || {
                    Ok(Some(&batch[..count]))
                })
                .await?
                .unwrap();
            assert_eq!(landing.addr, dst.ptr as u64);
            assert_eq!(landing.bytes, live);
            let mut copied = vec![0; dst.bytes];
            stream.copy_d2h(&mut copied, dst)?;
            assert_eq!(&copied[..live], &payload[..live]);
            assert!(copied[live..].iter().all(|&v| v == 0xac));
            assert!(tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
            assert!(prefix
                .fetch_history_records(
                    &mut tier,
                    &mut cache,
                    gpu,
                    0,
                    snapshot,
                    event,
                    || unreachable!()
                )
                .await
                .is_err());
            tier.retire_gpu_step(event);
            assert!(!tier.coordinator().vaulted_snapshots()[&snapshot].pinned_by_restore);
            event = tier.pin_gpu_step(0, vec![])?;
        }
    }
    tier.retire_gpu_step(event);
    tier.shutdown(&mut cache, prefix, vec![])?;
    Ok(())
}
