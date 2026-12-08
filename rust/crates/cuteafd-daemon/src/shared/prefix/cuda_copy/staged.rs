//! Pinned prefix slabs whose device mapping cost is known before device admission.
use super::*;
use std::sync::Arc;

pub(crate) struct StagedChunks {
    library: Arc<NativeLibrary>,
    before: Vec<(i32, usize)>,
    costs: Vec<u64>,
    /// Each held slab's own measured pin charge, parallel to `buffers` until sealing.
    charges: VecDeque<Vec<u64>>,
    pub(super) buffers: VecDeque<CuteafdHostBuffer>,
    pub(super) chunk_bytes: usize,
    pub(super) mapping: Option<HostMapping>,
}

impl StagedChunks {
    pub(crate) fn new(library: Arc<NativeLibrary>, devices: &[i32]) -> Result<Self> {
        ensure!(!devices.is_empty(), "prefix staging needs a CUDA device");
        let before = devices.iter().map(|&id| {
            Device { library: &library, id }.run(|| Ok((id, library.cuda_physical_memory_info()?.0)))
        }).collect::<Result<_>>()?;
        Ok(Self { library, before, costs: vec![0; devices.len()], charges: VecDeque::new(), buffers: VecDeque::new(), chunk_bytes: 0, mapping: None })
    }

    pub(crate) fn bytes(&self) -> u64 { (self.buffers.len() * self.chunk_bytes) as u64 }

    pub(crate) fn matches(&self, chunk_bytes: usize, count: usize) -> bool {
        self.chunk_bytes == chunk_bytes && self.buffers.len() == count
    }

    /// Release an unused suffix before host admission counts the remaining physical backings.
    pub(crate) fn retain_compatible(&mut self, chunk_bytes: usize, count: usize) -> Result<()> {
        ensure!(chunk_bytes > 0 && count > 0 && self.mapping.is_none(), "invalid staged prefix extent");
        let library = self.library.clone();
        let _lead = Device { library: &library, id: self.before[0].0 }.enter()?;
        // Reuse every compatible backing. A sub-chunk explicit quota has exactly one chunk.
        let keep = if self.chunk_bytes == chunk_bytes { count } else { 0 };
        while self.buffers.len() > keep {
            let before = self.free_bytes()?;
            let buffer = self.buffers.back_mut().context("missing staged prefix backing")?;
            self.library.free_host_buffer(buffer)?;
            self.buffers.pop_back();
            let charge = self.charges.pop_back().context("missing staged prefix charge")?;
            self.release_costs(before, &charge)?;
        }
        self.chunk_bytes = chunk_bytes;
        Ok(())
    }

    pub(crate) fn fill(&mut self, count: usize) -> Result<Vec<(u64, Vec<u64>)>> {
        let library = self.library.clone();
        let _lead = Device { library: &library, id: self.before[0].0 }.enter()?;
        let chunk_bytes = self.chunk_bytes;
        ensure!(self.mapping.is_none() && chunk_bytes > 0 && count >= self.buffers.len(), "invalid staged prefix growth");
        let mut costs = Vec::new();
        while self.buffers.len() < count {
            let (buffer, charge) = measured_pin(|| self.free_bytes(),
                || library.alloc_host_buffer(chunk_bytes, Tag::prefix("shared/prefix-host")),
                |mut buffer| library.free_host_buffer(&mut buffer))?;
            for (cost, &charge) in self.costs.iter_mut().zip(&charge) {
                *cost = cost.checked_add(charge).context("prefix mapping size overflow")?;
            }
            self.buffers.push_back(buffer);
            self.charges.push_back(charge);
            costs.push((self.bytes(), self.costs.clone()));
        }
        if costs.is_empty() { costs.push((self.bytes(), self.costs.clone())); }
        Ok(costs)
    }

    fn free_bytes(&self) -> Result<Vec<usize>> {
        self.before.iter().map(|&(id, _)| {
            Device { library: &self.library, id }.run(|| Ok(self.library.cuda_physical_memory_info()?.0))
        }).collect()
    }

    /// Bracket each individual native free. CUDA reports device-wide free
    /// memory, so exclude time spent solving, host admission, and other slabs.
    fn release_costs(&mut self, before: Vec<usize>, charge: &[u64]) -> Result<()> {
        let after = self.free_bytes()?;
        release(&mut self.costs, &before, &after, charge)
    }

    pub(crate) fn seal(&mut self, costs: &[u64]) -> Result<()> {
        let count = self.buffers.len();
        ensure!(count > 0 && self.mapping.is_none() && costs == self.costs, "prefix mapping sample differs from held slab ownership");
        let bytes = costs.iter().copied().map(usize::try_from).collect::<Result<Vec<_>, _>>()?;
        let owner = MeasuredOwner::PinnedHostMapping { chunks: count };
        for (&(device, _), bytes) in self.before.iter().zip(bytes) {
            memory_ledger::record_unclaimed(Space::Device, device, owner, bytes);
            tracing::info!(target: "cuteafd::memory", device, bytes, chunks = count, "pinned host mapping device cost");
        }
        self.mapping = Some(HostMapping { before: self.before.clone(), owner: Some(owner) });
        Ok(())
    }
}

/// Return one unpinned slab's device charge to `costs`. Another owner
/// allocating between the samples makes a device's free fall, which cannot
/// price the release: that device then returns the slab's own measured pin
/// charge instead.
///
/// Device-wide samples cannot see interference in the same direction as the
/// operation they bracket: another owner allocating during a pin, or freeing
/// during an unpin, enlarges that charge or release by its own bytes. The
/// brackets enclose only the native call to keep that window minimal; the
/// opposite direction is the one a sample can detect, and it is handled.
fn release(costs: &mut [u64], before: &[usize], after: &[usize], charge: &[u64]) -> Result<()> {
    ensure!(before.len() == costs.len() && after.len() == costs.len() && charge.len() == costs.len(),
        "staged prefix release differs in device count");
    for (((cost, &before), &after), &charge) in costs.iter_mut().zip(before).zip(after).zip(charge) {
        let change = match after.checked_sub(before) {
            Some(change) => u64::try_from(change)?,
            None => {
                tracing::warn!(before, after, charge,
                    "device free decreased during prefix unpin (another owner allocated); releasing the slab's pin charge");
                charge
            }
        };
        *cost = cost.checked_sub(change).context("released prefix mapping exceeds its owner")?;
    }
    Ok(())
}

/// Native pins one attempt may retry before admission stops.
const PIN_MEASUREMENTS: usize = 4;

/// Pin one slab and price it from device-free samples bracketing that native
/// pin alone. CUDA reports device-wide free memory, so another owner freeing
/// device memory between the two samples (#492: ERNIE `HOST_CACHE_BYTES=auto`
/// init) makes free rise, and that sample cannot price the pin. Such a pin is
/// unpinned and measured afresh; only a sample in which no device's free rose
/// is charged, so the accounting is never weakened to a guess or a zero.
fn measured_pin<B>(mut sample: impl FnMut() -> Result<Vec<usize>>, mut pin: impl FnMut() -> Result<B>,
    mut unpin: impl FnMut(B) -> Result<()>) -> Result<(B, Vec<u64>)> {
    for attempt in 1..=PIN_MEASUREMENTS {
        let before = sample()?;
        let buffer = pin()?;
        let after = match sample() {
            Ok(after) => after,
            Err(error) => { unpin(buffer)?; return Err(error); }
        };
        if before.len() != after.len() {
            unpin(buffer)?;
            anyhow::bail!("prefix pin samples differ in device count");
        }
        let charge = before.iter().zip(&after).map(|(&before, &after)| before.checked_sub(after).map(|c| c as u64))
            .collect::<Option<Vec<_>>>();
        match charge {
            Some(charge) => return Ok((buffer, charge)),
            None => {
                tracing::warn!(attempt, ?before, ?after,
                    "device free increased during prefix pin (another owner freed memory); measuring a fresh pin");
                unpin(buffer)?;
            }
        }
    }
    anyhow::bail!("device free increased during prefix pin on {PIN_MEASUREMENTS} consecutive measurements")
}

impl Drop for StagedChunks {
    fn drop(&mut self) {
        let lead = Device { library: &self.library, id: self.before[0].0 };
        for buffer in &mut self.buffers {
            if let Err(error) = lead.run(|| self.library.free_host_buffer(buffer)) {
                tracing::error!(%error, "freeing staged prefix slab");
            }
        }
        if let Some(HostMapping { before, owner: Some(owner) }) = self.mapping.take() {
            for (device, _) in before { memory_ledger::release_unclaimed(Space::Device, device, owner); }
        }
    }
}

impl CudaCopyEngine<'_> {
    pub(crate) fn adopt(&mut self, staged: StagedChunks) -> Result<()> {
        ensure!(staged.mapping.is_some() && self.chunks.is_empty() && self.mapping.is_none()
            && self.staged.is_none() && std::ptr::eq(self.library, staged.library.as_ref()),
            "prefix slab adoption requires a fresh copy engine on the allocating library");
        let registered = self.streams.iter().map(|rank| rank[0].device.id).collect::<std::collections::BTreeSet<_>>();
        let sampled = staged.before.iter().map(|(device, _)| *device).collect::<std::collections::BTreeSet<_>>();
        ensure!(sampled == registered, "staged host mapping and cache devices differ");
        self.staged_device = Some(Device { library: self.library, id: staged.before[0].0 });
        self.staged = Some(staged);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{measured_pin, release, PIN_MEASUREMENTS};
    use anyhow::Result;
    use std::cell::RefCell;

    /// Replays device-free samples and records pins and unpins.
    fn run(samples: Vec<Result<Vec<usize>>>) -> (Result<(u32, Vec<u64>)>, u32, Vec<u32>) {
        let samples = RefCell::new(samples.into_iter());
        let (pins, unpinned) = (RefCell::new(0), RefCell::new(Vec::new()));
        let result = measured_pin(|| samples.borrow_mut().next().expect("sample"),
            || { *pins.borrow_mut() += 1; Ok(*pins.borrow()) },
            |pin| { unpinned.borrow_mut().push(pin); Ok(()) });
        (result, pins.into_inner(), unpinned.into_inner())
    }

    #[test]
    fn a_clean_bracket_charges_the_pin() {
        let (result, pins, unpinned) = run(vec![Ok(vec![100, 50]), Ok(vec![90, 50])]);
        assert_eq!(result.unwrap(), (1, vec![10, 0]));
        assert_eq!((pins, unpinned), (1, vec![]));
    }

    /// #492: another owner freed device memory between the samples. That pin is
    /// undone and a fresh one is measured; its clean bracket is the charge.
    #[test]
    fn a_concurrent_free_remeasures_a_fresh_pin() {
        let (result, pins, unpinned) = run(vec![Ok(vec![100, 50]), Ok(vec![90, 70]), Ok(vec![90, 70]), Ok(vec![80, 69])]);
        assert_eq!(result.unwrap(), (2, vec![10, 1]));
        assert_eq!((pins, unpinned), (2, vec![1]));
    }

    #[test]
    fn persistent_rising_free_stops_admission_with_nothing_pinned() {
        let samples = (0..PIN_MEASUREMENTS).flat_map(|i| [Ok(vec![100 + 10 * i]), Ok(vec![105 + 10 * i])]).collect();
        let (result, pins, unpinned) = run(samples);
        assert!(result.unwrap_err().to_string().contains("device free increased during prefix pin"));
        assert_eq!(pins as usize, PIN_MEASUREMENTS);
        assert_eq!(unpinned, (1..=PIN_MEASUREMENTS as u32).collect::<Vec<_>>());
    }

    #[test]
    fn a_device_count_mismatch_unpins_before_refusing() {
        let (result, pins, unpinned) = run(vec![Ok(vec![100, 50]), Ok(vec![90])]);
        assert!(result.unwrap_err().to_string().contains("differ in device count"));
        assert_eq!((pins, unpinned), (1, vec![1]));
    }

    /// Two ranks, three slabs pinned at measured charges, released newest first.
    /// A release bracket that saw another owner allocate on one device returns
    /// that slab's own pin charge on that device and the measured release on the other.
    #[test]
    fn contaminated_unpins_return_each_slabs_own_charge_per_device() -> Result<()> {
        let charges = [vec![10u64, 4], vec![12, 0], vec![8, 6]];
        let mut costs = vec![30u64, 10];
        // Slab 3: clean on both devices (measured release equals its charge).
        release(&mut costs, &[1000, 500], &[1008, 506], &charges[2])?;
        assert_eq!(costs, [22, 4]);
        // Slab 2: rank 0 saw an unrelated 64-byte allocation (free fell); rank 1 clean.
        release(&mut costs, &[1008, 506], &[952, 506], &charges[1])?;
        assert_eq!(costs, [10, 4]);
        // Slab 1: rank 1 contaminated, rank 0 clean.
        release(&mut costs, &[952, 506], &[962, 400], &charges[0])?;
        assert_eq!(costs, [0, 0]);
        // A release larger than the held cost is refused, never wrapped.
        assert!(release(&mut [5, 0], &[0, 0], &[6, 0], &[5, 0]).is_err());
        assert!(release(&mut [5], &[0, 0], &[0, 0], &[5]).is_err());
        Ok(())
    }

    #[test]
    fn a_failed_sample_after_the_pin_unpins_it() {
        let (result, pins, unpinned) = run(vec![Ok(vec![100]), Err(anyhow::anyhow!("memory info"))]);
        assert!(result.is_err());
        assert_eq!((pins, unpinned), (1, vec![1]));
    }
}
