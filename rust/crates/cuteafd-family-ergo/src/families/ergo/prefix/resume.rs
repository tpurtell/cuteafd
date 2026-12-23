//! Golden-only inspection of live KV, independent of physical slot and page IDs.
use super::{Buffer, ErgoPrefix, PAGE_ROWS, Placement, prefix, tail_ranges};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

/// Complete pages can be shared across slots, so comparing the two after
/// admission would compare an allocation with itself. Fingerprint those pages
/// before capture to avoid retaining a second context-sized KV pool on the
/// host. Keep the bounded, privately copied state verbatim.
pub(in super::super) struct ResumeState {
    len: usize,
    slot: usize,
    tail: Option<u32>,
    sealed: Vec<[u8; 32]>,
    private: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
enum Region {
    Page,
    Records,
    Headers,
    Staging,
    Sliding,
}

impl ErgoPrefix<'_, '_> {
    pub(in super::super) fn resume_state(&self, p: &Placement) -> Result<ResumeState> {
        let mut state = ResumeState {
            len: p.len,
            slot: p.slot,
            tail: None,
            sealed: Vec::new(),
            private: Vec::new(),
        };
        self.read_resume_state(p, |_, _, _, region, bytes| {
            if matches!(region, Region::Page) {
                state.sealed.push(Sha256::digest(bytes).into());
            } else {
                state.private.extend_from_slice(bytes);
            }
            Ok(())
        })?;
        if p.len % PAGE_ROWS as usize != 0 {
            state.tail = Some(p.pages[p.len / PAGE_ROWS as usize]);
        }
        Ok(state)
    }

    /// Return byte counts for direct comparison and SHA-256 verification, respectively.
    pub(in super::super) fn check_resume_state(
        &self,
        before: &ResumeState,
        p: &Placement,
    ) -> Result<(usize, usize)> {
        ensure!(
            p.len == before.len && p.slot != before.slot,
            "Ergo resume requires equal lengths and distinct slots"
        );
        if let Some(tail) = before.tail {
            ensure!(
                p.pages.get(p.len / PAGE_ROWS as usize) != Some(&tail),
                "Ergo resume aliases a writable tail"
            );
        }
        let mut sealed = before.sealed.iter();
        let mut private = before.private.as_slice();
        let mut hashed = 0;
        self.read_resume_state(p, |rank, layer, index, region, bytes| {
            if matches!(region, Region::Page) {
                let expected = sealed.next().context("extra complete page")?;
                hashed += bytes.len();
                let actual: [u8; 32] = Sha256::digest(bytes).into();
                ensure!(&actual == expected,
                    "Ergo resume rank={rank} layer={layer} page={index} complete page differs");
            } else {
                let expected = private.split_off(..bytes.len()).context("extra private prefix bytes")?;
                if let Some(offset) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
                    anyhow::bail!("Ergo resume rank={rank} layer={layer} region={region:?} index={index} byte={offset} differs");
                }
            }
            Ok(())
        })?;
        ensure!(
            sealed.len() == 0 && private.is_empty(),
            "Ergo resume state truncated"
        );
        Ok((before.private.len(), hashed))
    }

    fn read_resume_state(
        &self,
        p: &Placement,
        mut visit: impl FnMut(usize, usize, usize, Region, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let rows = PAGE_ROWS as usize;
        let pages = p
            .pages
            .get(..p.len.div_ceil(rows))
            .context("Ergo resume page table too short")?;
        let visible = self.state.ring.visible(p.len as u64);
        // Join every compute reader and all pending prefix copies. No decode
        // is queued until these synchronous reads on the copy streams finish.
        self.copies.drain()?;
        let mut scratch = Vec::new();
        for (rank, cache) in self.ranks.iter().enumerate() {
            ensure!(p.slot < cache.sequences, "Ergo resume slot out of range");
            let layout = &cache.layout;
            let mut full = 0;
            for (layer, extent) in cache.layers.iter().enumerate() {
                let mut read = |index, region, view: Buffer| -> Result<()> {
                    scratch.resize(view.bytes, 0);
                    self.copies.copy_d2h(rank, &mut scratch, view)?;
                    visit(rank, layer, index, region, &scratch)
                };
                let plane = cache.layer(layer)?;
                if extent.sliding {
                    let stride = layout.sliding_record_bytes as usize;
                    for run in &visible {
                        let row = p.slot * cache.layout_ring_rows() + run.slot as usize;
                        read(
                            run.offset as usize,
                            Region::Sliding,
                            prefix::view(plane, row * stride, run.rows as usize * stride)?,
                        )?;
                    }
                    continue;
                }
                for (index, &page) in pages.iter().enumerate() {
                    ensure!(
                        (page as usize) < cache.pages,
                        "Ergo resume page outside pool"
                    );
                    let start = page as usize * layout.page_bytes;
                    let used = rows.min(p.len - index * rows);
                    for range in tail_ranges(layout, used) {
                        if !range.is_empty() {
                            let region = if used == rows {
                                Region::Page
                            } else if range.start == 0 {
                                Region::Records
                            } else {
                                Region::Headers
                            };
                            read(
                                index,
                                region,
                                prefix::view(plane, start + range.start, range.len())?,
                            )?;
                        }
                    }
                }
                if let Some(bank) = layout.staging.filter(|_| p.len % rows != 0) {
                    let staging = cache
                        .staging
                        .as_ref()
                        .context("Ergo staging absent")?
                        .buffer;
                    let start = bank.offset(p.slot, full).context("Ergo staging offset")?;
                    let bytes = p.len % rows * (bank.layer_bytes()? / rows);
                    read(
                        p.len / rows,
                        Region::Staging,
                        prefix::view(staging, start, bytes)?,
                    )?;
                }
                full += 1;
            }
        }
        Ok(())
    }
}
