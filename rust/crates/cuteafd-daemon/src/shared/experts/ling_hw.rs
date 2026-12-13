//! Shared support for the ignored Ling (#505) routed-owner hardware gates: the
//! oracle file `scripts/dev/ling505_owner_oracle.py` writes (authentic L1b rows
//! and same-format oracles from the fork's kernel-oracle helpers), the row
//! byte-invariance sweep over live batches 1..=128 in eager and graph modes,
//! the stop-bar metrics, and the clean-teardown check.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{memory_ledger, NativeLibrary};
use std::{collections::BTreeMap, path::{Path, PathBuf}};

pub(crate) const HIDDEN: usize = 4096;
pub(crate) const TOPK: usize = 8;
pub(crate) const ROWS: usize = 128;
pub(crate) const ROW_BYTES: usize = HIDDEN * 2;
/// Layers with authentic rows: 63 (once0), 64 and 71 (post10).
pub(crate) const LAYERS: [usize; 3] = [63, 64, 71];
pub(crate) const REL_L2_BAR: f64 = 0.005;
pub(crate) const LINF_BAR: f64 = 0.02;

pub(crate) fn env(name: &str) -> Result<String> {
    std::env::var(name).with_context(|| format!("{name} is required"))
}

pub(crate) fn env_path(name: &str) -> Result<PathBuf> { env(name).map(PathBuf::from) }

/// One tensor of the oracle file.
pub(crate) struct Tensor { pub dtype: String, pub shape: Vec<usize>, pub bytes: Vec<u8> }

impl Tensor {
    /// The payload must hold exactly the shape's element count of `dtype`.
    fn new(dtype: &str, shape: Vec<usize>, payload: &[u8]) -> Result<Self> {
        let width = match dtype { "BF16" => 2, "F32" | "I32" => 4, "F64" => 8, other => anyhow::bail!("dtype {other}") };
        let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).context("shape overflow")?;
        ensure!(Some(payload.len()) == elements.checked_mul(width),
            "{dtype} {shape:?} needs {elements} elements, payload holds {} bytes", payload.len());
        Ok(Self { dtype: dtype.to_owned(), shape, bytes: payload.to_vec() })
    }
}

pub(crate) struct Oracle { tensors: BTreeMap<String, Tensor>, pub sha256: String }

impl Oracle {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        let size = u64::from_le_bytes(bytes.get(..8).context("short oracle")?.try_into()?) as usize;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(bytes.get(8..8 + size).context("short oracle header")?)?;
        let base = 8 + size;
        let mut tensors = BTreeMap::new();
        for (name, meta) in header {
            if name == "__metadata__" { continue; }
            let offsets = meta["data_offsets"].as_array().context("oracle offsets")?;
            let (start, stop) = (offsets[0].as_u64().context("offset")? as usize, offsets[1].as_u64().context("offset")? as usize);
            let shape = meta["shape"].as_array().context("oracle shape")?.iter()
                .map(|d| d.as_u64().map(|d| d as usize).context("dim")).collect::<Result<Vec<_>>>()?;
            let payload = bytes.get(base + start..base + stop).context("oracle tensor out of range")?;
            let tensor = Tensor::new(meta["dtype"].as_str().context("dtype")?, shape, payload)
                .with_context(|| format!("oracle tensor {name}"))?;
            tensors.insert(name, tensor);
        }
        Ok(Self { tensors, sha256 })
    }

    pub(crate) fn tensor(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&Tensor> {
        let tensor = self.tensors.get(name).with_context(|| format!("oracle lacks {name}"))?;
        ensure!(tensor.dtype == dtype && tensor.shape == shape, "oracle {name} is {} {:?}, expected {dtype} {shape:?}",
            tensor.dtype, tensor.shape);
        Ok(tensor)
    }

    pub(crate) fn rows(&self, layer: usize) -> Result<Rows> {
        let x = self.tensor(&format!("rows/{layer}/x"), "BF16", &[ROWS, HIDDEN])?.bytes.clone();
        let ids = self.tensor(&format!("rows/{layer}/ids"), "I32", &[ROWS, TOPK])?.bytes.chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let weights = self.tensor(&format!("rows/{layer}/weights"), "F32", &[ROWS, TOPK])?.bytes.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Ok(Rows { x, ids, weights })
    }

    /// The reference rows as F64: BF16 (FP8 chain) or F64 (EXL3 forward).
    pub(crate) fn reference(&self, name: &str) -> Result<Vec<f64>> {
        let tensor = self.tensors.get(name).with_context(|| format!("oracle lacks {name}"))?;
        ensure!(tensor.shape == [ROWS, HIDDEN], "oracle {name} shape {:?}", tensor.shape);
        Ok(match tensor.dtype.as_str() {
            "BF16" => bf16_values(&tensor.bytes),
            "F64" => tensor.bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect(),
            other => anyhow::bail!("oracle {name} dtype {other}"),
        })
    }
}

/// Authentic rows of one layer (BF16 x, top-8 ids and F32 route weights).
pub(crate) struct Rows { pub x: Vec<u8>, pub ids: Vec<i32>, pub weights: Vec<f32> }

impl Rows {
    pub(crate) fn x(&self, first: usize, rows: usize) -> &[u8] { &self.x[first * ROW_BYTES..(first + rows) * ROW_BYTES] }
    pub(crate) fn ids_bytes(&self, first: usize, rows: usize) -> Vec<u8> {
        self.ids[first * TOPK..(first + rows) * TOPK].iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    pub(crate) fn weight_bytes(&self, first: usize, rows: usize) -> Vec<u8> {
        self.weights[first * TOPK..(first + rows) * TOPK].iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

pub(crate) fn bf16_values(bytes: &[u8]) -> Vec<f64> {
    bytes.chunks_exact(2).map(|b| f64::from(f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))).collect()
}

/// Relative L2 and normalized L_inf (`||err||inf / ||ref||inf`) in F64, as the fork's `tensor_metrics`.
pub(crate) fn metrics(actual: &[f64], reference: &[f64]) -> Result<serde_json::Value> {
    ensure!(!reference.is_empty() && actual.len() == reference.len(),
        "metric length mismatch: {} owner values vs {} reference values", actual.len(), reference.len());
    let finite = actual.iter().chain(reference).all(|v| v.is_finite());
    let (mut err2, mut ref2, mut err_inf, mut ref_inf) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (a, r) in actual.iter().zip(reference) {
        let e = a - r;
        err2 += e * e;
        ref2 += r * r;
        err_inf = err_inf.max(e.abs());
        ref_inf = ref_inf.max(r.abs());
    }
    let rel_l2 = err2.sqrt() / ref2.sqrt();
    let linf_norm = err_inf / ref_inf;
    Ok(serde_json::json!({"finite": finite, "rel_l2": rel_l2, "linf_norm": linf_norm, "max_abs": err_inf,
        "ref_rms": (ref2 / reference.len() as f64).sqrt(),
        "pass": finite && rel_l2 <= REL_L2_BAR && linf_norm <= LINF_BAR}))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode { Eager, Graph }

/// Every row of every live batch 1..=128, issued as host-guarded `stripe`-row
/// launches exactly as the runtime chunks them, in both modes, against the
/// batch-128 eager reference. `run(first, rows, mode)` returns those rows' BF16 bytes.
pub(crate) fn sweep(stripe: usize, mut run: impl FnMut(usize, usize, Mode) -> Result<Vec<u8>>)
    -> Result<(Vec<u8>, serde_json::Value)> {
    let mut reference = Vec::with_capacity(ROWS * ROW_BYTES);
    for first in (0..ROWS).step_by(stripe) {
        reference.extend(run(first, stripe.min(ROWS - first), Mode::Eager)?);
    }
    ensure!(reference.chunks_exact(2).any(|v| v != [0, 0]), "zero owner output");
    let mut result = serde_json::Map::new();
    for mode in [Mode::Eager, Mode::Graph] {
        let (mut compared, mut mismatched, mut first_mismatch) = (0usize, 0usize, None);
        for batch in 1..=ROWS {
            for first in (0..batch).step_by(stripe) {
                let rows = stripe.min(batch - first);
                let out = run(first, rows, mode)?;
                ensure!(out.len() == rows * ROW_BYTES, "owner returned {} bytes for {rows} rows", out.len());
                for row in 0..rows {
                    compared += 1;
                    let at = (first + row) * ROW_BYTES;
                    if out[row * ROW_BYTES..(row + 1) * ROW_BYTES] != reference[at..at + ROW_BYTES] {
                        mismatched += 1;
                        first_mismatch.get_or_insert((batch, first + row));
                    }
                }
            }
        }
        result.insert(format!("{mode:?}").to_lowercase(), serde_json::json!({"rows_compared": compared,
            "rows_mismatched": mismatched, "first_mismatch": first_mismatch}));
    }
    Ok((reference, serde_json::Value::Object(result)))
}

/// Ledger and driver free bytes before any owner exists on this device.
pub(crate) struct Baseline { device: i32, integrated: bool, ledger: [usize; 2], free: usize, rss: usize,
    live: std::cell::Cell<[usize; 2]> }

impl Baseline {
    pub(crate) fn take(library: &NativeLibrary, device: i32) -> Result<Self> {
        library.cuda_device_synchronize()?;
        let integrated = library.cuda_device_info(device)?.integrated != 0;
        Ok(Self { device, integrated, ledger: Self::ledger(device), free: library.cuda_allocatable_memory_info()?.0,
            rss: rss()?, live: std::cell::Cell::new([0; 2]) })
    }

    fn ledger(device: i32) -> [usize; 2] {
        [memory_ledger::current_bytes(memory_ledger::Space::Device, device),
            // Pinned host allocations are ledgered process-wide (device -1).
            memory_ledger::current_bytes(memory_ledger::Space::Pinned, -1)]
    }

    /// Sample the ledger while the owners are alive, so the teardown record
    /// shows the ledger saw their allocations (largest sample kept).
    pub(crate) fn sample_live(&self) {
        let [device, pinned] = Self::ledger(self.device);
        let [d, p] = self.live.get();
        self.live.set([d.max(device), p.max(pinned)]);
    }

    /// Every owner dropped: the device drains and every ledgered device and
    /// pinned byte is released. A discrete device must also return the memory
    /// to the driver (to 64 MiB). On an integrated device (GB10) the driver
    /// figure is the host's MemAvailable, which page cache moves, so only the
    /// ledger judges; free and RSS are recorded as diagnostics.
    pub(crate) fn teardown(&self, library: &NativeLibrary) -> Result<serde_json::Value> {
        library.cuda_device_synchronize()?;
        // The library's reusable pinned window behind the test's own blocking
        // `copy_h2d` (graph-mode poison) lives with the library, not an owner.
        let staging = library.release_sync_h2d_staging()?;
        let ledger = Self::ledger(self.device);
        let free = library.cuda_allocatable_memory_info()?.0;
        let rss = rss()?;
        let live = self.live.get();
        let driver = self.integrated || free + (64 << 20) >= self.free;
        let clean = ledger == self.ledger && live[0] > self.ledger[0] && driver;
        let record = serde_json::json!({"clean": clean, "integrated": self.integrated, "sync_h2d_staging_released": staging,
            "ledger_device_pinned_before": self.ledger, "ledger_device_pinned_live": live,
            "ledger_device_pinned_after": ledger, "free_before": self.free, "free_after": free,
            "rss_before": self.rss, "rss_after": rss});
        if !clean {
            // Name what is still ledgered on this device or in process pinned memory.
            let held = memory_ledger::allocations().into_iter().filter(|held| matches!((held.key.space, held.key.device),
                (memory_ledger::Space::Device, d) if d == self.device) || held.key.space == memory_ledger::Space::Pinned)
                .map(|held| format!("{:?} {} bytes", held.key, held.bytes)).collect::<Vec<_>>();
            anyhow::bail!("unclean teardown: {record}; still ledgered: {held:#?}");
        }
        Ok(record)
    }
}

/// This process's resident set, bytes (`VmRSS`).
fn rss() -> Result<usize> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let kib = status.lines().find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| value.trim().strip_suffix("kB")).context("VmRSS missing")?.trim().parse::<usize>()?;
    Ok(kib << 10)
}

/// Append one JSON record to `$CUTEAFD_LING_REPORT` (a .jsonl path) when set.
pub(crate) fn report(record: &serde_json::Value) -> Result<()> {
    eprintln!("LING505-HW {record}");
    if let Ok(path) = std::env::var("CUTEAFD_LING_REPORT") {
        use std::io::Write;
        let path = PathBuf::from(path);
        // A bare file name has an empty parent: the current directory.
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        writeln!(std::fs::OpenOptions::new().create(true).append(true).open(&path)?, "{record}")?;
    }
    Ok(())
}

/// The Ling config of an installed snapshot.
pub(crate) fn config(snapshot: &Path) -> Result<cuteafd_loader::families::ling3::Ling3Config> {
    cuteafd_loader::families::ling3::Ling3Config::from_hf(&serde_json::from_slice::<serde_json::Value>(
        &std::fs::read(snapshot.join("config.json"))?)?)
}

/// Every routed layer except the gated ones (the other home of the recipe).
pub(crate) fn other_layers(cfg: &cuteafd_loader::families::ling3::Ling3Config) -> Vec<usize> {
    cfg.routed_layers().into_iter().filter(|layer| !LAYERS.contains(layer)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_oracle(dir: &Path, dtype: &str, shape: &[usize], payload: &[u8]) -> Result<PathBuf> {
        let header = serde_json::json!({"t": {"dtype": dtype, "shape": shape, "data_offsets": [0, payload.len()]}})
            .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(payload);
        let path = dir.join("oracle.safetensors");
        std::fs::write(&path, bytes)?;
        Ok(path)
    }

    #[test]
    fn oracle_refuses_a_payload_whose_length_is_not_the_shapes_element_count() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let exact = Oracle::open(&write_oracle(dir.path(), "F64", &[2, 3], &[0; 48])?)?;
        assert_eq!(exact.tensors["t"].bytes.len(), 48);
        for (dtype, payload) in [("F64", 40), ("F64", 56), ("BF16", 10), ("I32", 20), ("F32", 28)] {
            let error = Oracle::open(&write_oracle(dir.path(), dtype, &[2, 3], &vec![0; payload])?).err()
                .with_context(|| format!("{dtype} with {payload} bytes was accepted"))?;
            assert!(format!("{error:#}").contains("needs 6 elements"), "{error:#}");
        }
        assert!(format!("{:#}", Oracle::open(&write_oracle(dir.path(), "U8", &[6], &[0; 6])?).err()
            .context("unknown dtype accepted")?).contains("dtype U8"));
        Ok(())
    }

    #[test]
    fn metrics_refuse_unequal_or_empty_inputs() -> Result<()> {
        let reference = [1.0, -2.0, 0.5];
        assert_eq!(metrics(&reference, &reference)?["pass"], true);
        for actual in [&reference[..2], &[1.0, -2.0, 0.5, 9.0][..]] {
            assert!(metrics(actual, &reference).unwrap_err().to_string().contains("metric length mismatch"));
        }
        assert!(metrics(&[], &[]).is_err());
        Ok(())
    }
}
