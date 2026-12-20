//! Eager target decode/verify only. Open pages remain tentative until the
//! existing acceptance path commits the kept rows.
use super::super::{layers::carve_dsa_stage, state::DsaBank, workspace::Workspace};
use super::{bind_target_reader, WriterPackage};
use crate::shared::{bms_kernels::staging_slot_stride, memory::device::Stream, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        NemoChonkMqaMode, NemoChonkSparseMqa, SparseMqaBatch, DECODE_ROWS, INDEX_TOPK,
        MQA_HEAD_DIM, MQA_KV_HEADS,
    },
    programs::{Programs, Scalar},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    config::{BlockMixer, NemoChonkConfig},
    workspace::Phase,
};

pub struct TargetDecode<'a> {
    bank: &'a DsaBank<'a>,
    stream: &'a Stream<'a>,
    cfg: &'a NemoChonkConfig,
    writer: WriterPackage<'a>,
    reader: NemoChonkSparseMqa<'a>,
}

impl<'a> TargetDecode<'a> {
    pub fn bind(
        bank: &'a DsaBank<'a>,
        stream: &'a Stream<'a>,
        cfg: &'a NemoChonkConfig,
        programs: &'a Programs<'a>,
    ) -> Result<Self> {
        let pages = bank.layout();
        let device = stream.device;
        let open = bank.open.as_ref().context("missing BMS staging")?;
        ensure!(
            cfg.n_heads == pages.target_q_heads
                && cfg.head_dim == MQA_HEAD_DIM
                && cfg.n_kv_heads == MQA_KV_HEADS
                && cfg.dsa.topk == INDEX_TOPK,
            "BMS target geometry mismatch"
        );
        let writer = WriterPackage::bind(device, programs, pages)?;
        let reader = bind_target_reader(device, programs, pages, NemoChonkMqaMode::Decode, false)?;
        ensure!(
            open.layout.channels == writer.seals.owner.channels()
                && open.layout.layers == pages.owned_kv_blocks().count()
                && !open.failed.get(),
            "unavailable BMS staging"
        );
        Ok(Self {
            bank,
            stream,
            cfg,
            writer,
            reader,
        })
    }

    /// Run after this step's Q/K/V projections and FP8 index selection.
    ///
    /// # Safety
    /// Retain bank, programs, stream and workspace through drain, including errors.
    /// The workspace must contain this step's projections, indices and uploaded
    /// decode tables on this stream. Physical pages and GDP slot IDs must have
    /// passed the decode batch checks for this bank. Retire the step on error.
    /// Only synchronous dispatch failures are detected here. If drain reports
    /// an asynchronous error, retire the step and discard the failed bank too.
    pub unsafe fn launch(
        &self,
        ws: &Workspace<'_>,
        block: usize,
        rows: usize,
        table_width: usize,
    ) -> Result<Buffer> {
        let open = self.bank.open.as_ref().context("missing BMS staging")?;
        ensure!(!open.failed.get(), "BMS bank failed during prior dispatch");
        ensure!(
            ws.phase == Phase::Decode
                && (1..=DECODE_ROWS).contains(&rows)
                && rows <= ws.rows
                && (1..=i32::MAX as usize).contains(&table_width),
            "invalid BMS decode shape"
        );
        let Some(BlockMixer::Dsa {
            indexer_source_block,
            ..
        }) = self.cfg.blocks.get(block).map(|b| &b.mixer)
        else {
            anyhow::bail!("expected DSA block {block}")
        };
        ensure!(
            ws.last_indexer_block() == Some(*indexer_source_block),
            "missing BMS top-k indices"
        );
        let (pool, staging) = self.bank.bms_layer(block)?;
        let pages = self.bank.layout().pages();
        ensure!(table_width <= pages, "BMS table width exceeds the KV pool");
        ws.require_scratch("sparse_mqa", self.reader.layout.scratch_bytes)?;
        let stage = carve_dsa_stage(ws, self.cfg, self.cfg.dsa.n_heads, rows)?;
        let physical = ws.rows("dsa.slots", 0, rows, 1, 8)?;
        let slots = ws.rows("gdp.slots", 0, rows, 1, 4)?;
        let device = self.stream.device;
        ensure!(
            [pool, staging, physical, slots, stage[1], stage[2]]
                .iter()
                .all(|b| b.device_id == device.id && b.flags == 0 && !b.ptr.is_null()),
            "invalid BMS decode device buffer"
        );
        let batch = SparseMqaBatch {
            rows,
            num_cache_pages: pages,
            table_batch: rows,
            table_width,
            topk_width: INDEX_TOPK,
            sm_scale: NemoChonkSparseMqa::default_sm_scale(),
            query: stage[0],
            kv_cache: pool,
            block_table: view(ws.plane("page_table")?, 0, rows * table_width * 4)?,
            request_ids: ws.rows("request_ids", 0, rows, 1, 4)?,
            topk_indices: Some(ws.rows("topk_indices", 0, rows, INDEX_TOPK, 4)?),
            cache_seqlens: ws.rows("seqlens", 0, rows, 1, 4)?,
            output: stage[3],
            lse_out: None,
            scratch: ws.plane("scratch")?,
        };
        let args = [
            Scalar::I64(staging_slot_stride(open.layout)?),
            Scalar::I64(i64::try_from(pages)?),
            Scalar::I32(i32::try_from(rows)?),
        ];
        // A failed writer or reader may leave partial writes. Rebinding a new
        // reader must not make the underlying bank reusable.
        device.run(|| {
            open.failed.set(true);
            // SAFETY: checked owned layer and workspace extents above. The caller
            // maintains index bounds, stream ordering and allocation lifetimes.
            unsafe {
                self.writer.open.launch(
                    &[
                        stage[1].ptr,
                        stage[2].ptr,
                        pool.ptr,
                        staging.ptr,
                        physical.ptr,
                        slots.ptr,
                    ],
                    &args,
                    self.stream.raw,
                )?;
                self.reader.launch(batch, self.stream.raw)?;
            }
            Ok(())
        })?;
        open.failed.set(false);
        Ok(batch.output)
    }
}
