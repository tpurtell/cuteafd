//! Header-native dense trellis inventory and exact TP payload/vector layouts.
use cuteafd_loader_io::formats::exl3_storage::{bits_tag, core_width, dense_program_width, exl3_module, fitq_dense_code, tile_bytes, trellis_bytes};
use crate::plan::{checkpoint::Checkpoint, format};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// How the current TP2 engine owns each eligible projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreSplit { Output, Input, Whole }

#[derive(Debug, Clone)]
pub struct CoreProjection {
    pub stem: String,
    /// The trellis width key: K, or a code's id where two codes share K (FITQ q4k6: 1046).
    /// Program lookups use [`Self::width`], sizes use the tile extent.
    pub bits: usize,
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    /// Logical checkpoint shape [N,K], before any explicit output padding.
    pub shape: [usize; 2],
    pub stored_outputs: usize,
    pub split: CoreSplit,
    pub source_bytes: u64,
}

impl CoreProjection {
    /// Dense selector as stated by the native program manifest.
    pub fn width(&self) -> usize { core_width(self.bits) }

    /// Payload and vectors only; the four-byte codebook marker stays on host.
    pub fn resident_bytes(&self, ranks: usize) -> Result<u64> {
        ensure!(matches!(ranks, 1 | 2), "dense trellis supports one or two coordinator ranks");
        let [_, k] = self.shape;
        let n = self.stored_outputs;
        let payload = trellis_bytes(k, n, self.bits) as u64;
        // A FITQ row scale follows each shard's tiles: sliced with the outputs,
        // repeated on every input shard.
        let row_scale = |outputs: usize| self.codebook.row_scale_bytes(outputs) as u64;
        Ok(match self.split {
            CoreSplit::Whole => payload + 2 * (k + n) as u64 + row_scale(n),
            CoreSplit::Output => {
                ensure!(n % ranks == 0, "{} output cannot split TP{ranks}", self.stem);
                payload / ranks as u64 + 2 * (k + n / ranks) as u64 + row_scale(n / ranks)
            }
            CoreSplit::Input => {
                ensure!(k % ranks == 0, "{} input cannot split TP{ranks}", self.stem);
                payload / ranks as u64 + 2 * (k / ranks + n) as u64 + row_scale(n)
            }
        })
    }

    /// Model residency's split total and replicated amount. A Whole projection
    /// is later assigned to the existing MLA or latent owner, never duplicated.
    pub fn residency(&self) -> (u64, u64) {
        let [_, k] = self.shape;
        let n = self.stored_outputs;
        let payload = trellis_bytes(k, n, self.bits) as u64;
        let row_scale = self.codebook.row_scale_bytes(n) as u64;
        match self.split {
            CoreSplit::Output => (payload + 2 * n as u64 + row_scale, 2 * k as u64),
            CoreSplit::Input => (payload + 2 * k as u64, 2 * n as u64 + row_scale),
            CoreSplit::Whole => (0, payload + 2 * (k + n) as u64 + row_scale),
        }
    }
}

/// Exact compressed payload and H128 vector ownership after TP placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreWeightLayout {
    pub stem: String, pub side: cuteafd_loader_io::formats::dense_trellis::TrellisSide, pub rank: usize, pub ranks: usize,
    pub shape: [usize;2], pub bytes: usize, pub bits: usize,
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
}
impl CoreWeightLayout {
    /// Dense program selector: [`CoreProjection::width`].
    pub fn width(&self) -> usize { core_width(self.bits) }

    /// Bytes of the `trellis` owner: the native tiles, then a FITQ shard's
    /// native row scales for its outputs.
    pub fn payload_bytes(&self) -> Result<usize> {
        let [n, k] = self.shape;
        (n / 16).checked_mul(k / 16).and_then(|v| v.checked_mul(tile_bytes(self.bits)))
            .and_then(|tiles| tiles.checked_add(self.codebook.row_scale_bytes(n)))
            .context("dense trellis payload extent overflow")
    }

    /// Separate cudaMalloc owners used by the shared recorded loader.
    pub fn allocation_extents(&self) -> [u64; 3] {
        let [n, k] = self.shape;
        [(self.bytes - 2 * (n + k)) as u64, (2 * k) as u64, (2 * n) as u64]
    }

    pub fn arena_tensors(&self, prefix: &str) -> Result<Vec<(String, usize)>> {
        let [n, k] = self.shape;
        let payload = self.payload_bytes()?;
        let tensors = vec![(format!("{prefix}.trellis"), payload),
            (format!("{prefix}.suh"), k.checked_mul(2).context("trellis suh overflow")?),
            (format!("{prefix}.svh"), n.checked_mul(2).context("trellis svh overflow")?)];
        ensure!(tensors.iter().try_fold(0usize, |sum, (_, bytes)| sum.checked_add(*bytes)) == Some(self.bytes),
            "dense trellis arena differs from admitted bytes");
        Ok(tensors)
    }

    /// Vocabulary checkpoints may have an odd number of H128 blocks.
    pub fn output_shard(projection: &CoreProjection, rank: usize) -> Result<Self> {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        let n = cuteafd_loader_io::shared::vocabulary::shard(projection.stored_outputs, 128, rank)?.len();
        let mut local = projection.clone();
        local.stored_outputs = n;
        let mut layout = Self::new(&local, TrellisSide::Output, 0, 1)?;
        layout.rank = rank;
        layout.ranks = 2;
        Ok(layout)
    }

    pub fn new(projection: &CoreProjection,
        side: cuteafd_loader_io::formats::dense_trellis::TrellisSide, rank: usize, ranks: usize) -> Result<Self> {
        ensure!(matches!(ranks,1|2) && rank<ranks,"dense trellis native rank geometry");
        let [_,k]=projection.shape;
        let n=projection.stored_outputs;
        ensure!(match side {
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>n%ranks==0,
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>k%ranks==0,
        },"dense trellis dimension does not divide ranks");
        let (n,k)=match side {
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output=>(n/ranks,k),
            cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input=>(n,k/ranks),
        };
        ensure!(
            (if projection.codebook.is_fitq() { fitq_dense_code(projection.bits) } else { matches!(projection.bits, 3 | 4 | 5 | 6 | 8) })
                && n > 0 && k > 0 && n % 128 == 0 && k % 128 == 0,
            "supported dense trellis with local H128 geometry"
        );
        let payload=(n / 16).checked_mul(k / 16).and_then(|v| v.checked_mul(tile_bytes(projection.bits)))
            .and_then(|tiles|tiles.checked_add(projection.codebook.row_scale_bytes(n)))
            .context("dense trellis payload extent overflow")?;
        let vectors=n.checked_add(k).and_then(|v|v.checked_mul(2))
            .context("dense trellis vector extent overflow")?;
        let bytes=payload.checked_add(vectors).context("dense trellis resident extent overflow")?;
        Ok(Self{stem:projection.stem.clone(),side,rank,ranks,shape:[n,k],bytes,bits:projection.bits,codebook:projection.codebook})
    }
}

/// Physical owners and bounded route-exclusive views for serialized projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionStorageLayout {
    pub owners: BTreeMap<&'static str, usize>,
    pub route_offsets: BTreeMap<&'static str, usize>,
}

/// Where the rotated rows start: a core launch of 13 to 16 rows runs up to a sixth slower when they start inside a
/// 64 KiB page. Their owner carries this much slack, since a device allocation is only 256-byte aligned.
pub const ROTATED_ALIGN: usize = 64 << 10;

/// Physical owner name for a fused MUL1 dense decode scratch backing (`x_rot` + `partial`, 64 KiB-aligned).
pub const MUL1_SCRATCH_OWNER: &str = "mul1_scratch";
/// Physical owner name for a fused MUL1 dense decode fixed backing (zero-initialized `counters`).
pub const MUL1_FIXED_OWNER: &str = "mul1_fixed";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionScratchLayout {
    pub extents: BTreeMap<&'static str, usize>,
    pub rows: usize,
}
impl ProjectionScratchLayout {
    /// Whether `(k, n, side, bits)` runs the fused K8 decode route (mirrors
    /// `export_b12x_dense_trellis_k6_aot.py`: K8 except Hy4's `6144x120832` and
    /// `6144x60416` TP2 LM heads).
    pub fn has_fused_k8_route(k: usize, n: usize, side: usize, bits: usize) -> bool {
        bits == 8 && !matches!((k, n, side), (6144, 120832, 1) | (6144, 60416, 1))
    }

    pub fn new(k: usize, n: usize, rows: usize) -> Result<Self> {
        Self::new_with_fused(k, n, rows, false)
    }

    /// Scratch layout adding the `"fused"` route-arena extent only when the
    /// resolved projection actually runs the fused K8 decode program.
    pub fn new_with_fused(k: usize, n: usize, rows: usize, fused: bool) -> Result<Self> {
        Self::with_partial_rows(k, n, rows, fused, rows.min(cuteafd_ffi::dense_trellis::TRELLIS_PARTIAL_ROWS))
    }

    /// Scratch for a slot whose exact core runs at up to `rows` rows with `codebook` weights
    /// (its SparkInfer native name): the split-K partial spans the rows that core writes
    /// ([`cuteafd_ffi::dense_trellis::trellis_partial_rows`]; every row for FITQ K > 1024).
    pub fn for_exact_core(k: usize, n: usize, rows: usize, fused: bool, codebook: &str, bits: usize) -> Result<Self> {
        Self::with_partial_rows(k, n, rows, fused, cuteafd_ffi::dense_trellis::trellis_partial_rows(codebook, bits, k, rows))
    }

    fn with_partial_rows(k: usize, n: usize, rows: usize, fused: bool, split_rows: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0
            && (1..=rows).contains(&split_rows), "dense trellis scratch geometry");
        let product = |values: &[usize]| values.iter().try_fold(1usize, |a, b| a.checked_mul(*b))
            .context("dense trellis scratch overflow");
        // The fused K8 decode route never exceeds the MCG/MUL1 split-K row bound.
        let partial_rows = rows.min(cuteafd_ffi::dense_trellis::TRELLIS_PARTIAL_ROWS);
        let partial = product(&[split_rows, k.div_ceil(1024), n, 4])?;
        let mut extents = BTreeMap::from([
            ("rotated", product(&[rows, k, 2])?), ("table", 8), ("scales", k / 128 * 2),
            ("partial", partial),
            ("accumulator", product(&[rows, n, 4])?),
        ]);
        if fused {
            let fused_bytes = product(&[partial_rows, k.div_ceil(1024), n, 4])?.checked_add(product(&[partial_rows, k, 2])?)
                .context("dense trellis fused scratch overflow")?;
            extents.insert("fused", fused_bytes);
        }
        let layout = Self { extents, rows };
        layout.bytes()?;
        Ok(layout)
    }

    /// Single static native prefill schedule writes the accumulator directly;
    /// no split partial/fused route arena exists.
    pub fn new_static(k: usize, n: usize, rows: usize) -> Result<Self> {
        let mut layout = Self::new(k, n, rows)?;
        layout.extents.remove("partial");
        let accumulator = layout.extents.remove("accumulator").context("missing accumulator")?;
        layout.extents.insert("static accumulator", accumulator);
        layout.bytes()?;
        Ok(layout)
    }

    /// Physical scratch owners for an SM120 fused MUL1 dense decode projection (`ABI v16`):
    /// - `mul1_scratch`: exact `aligned_64k_raw_bytes(scratch_logical)` physical bytes for `x_rot` + `partial`.
    /// - `mul1_fixed`: exact non-aliased zero-initialized `counters` bytes.
    pub fn for_mul1_fused(scratch_raw_bytes: usize, fixed_bytes: usize, rows: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows) && scratch_raw_bytes > 0 && fixed_bytes > 0,
            "fused MUL1 decode scratch geometry"
        );
        let layout = Self {
            extents: BTreeMap::from([
                (MUL1_SCRATCH_OWNER, scratch_raw_bytes),
                (MUL1_FIXED_OWNER, fixed_bytes),
            ]),
            rows,
        };
        layout.bytes()?;
        Ok(layout)
    }

    /// Whether this layout charges the two-owner SM120 fused MUL1 dense decode scratch.
    pub fn is_mul1_fused(&self) -> bool {
        self.extents.len() == 2
            && self.extents.contains_key(MUL1_SCRATCH_OWNER)
            && self.extents.contains_key(MUL1_FIXED_OWNER)
    }

    /// Scratch layout for a resident weight layout, charging `"fused"` only when
    /// its width and geometry run the fused K8 decode route.
    pub fn for_weight(weight: &CoreWeightLayout, rows: usize) -> Result<Self> {
        let side = if weight.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input { 2 } else { 1 };
        Self::new_with_fused(
            weight.shape[1], weight.shape[0], rows,
            Self::has_fused_k8_route(weight.shape[1], weight.shape[0], side, weight.width()),
        )
    }
    /// A grouped native launch (KDA q/k/v/g):
    /// each member uses a fixed quarter of rotated/scales/accumulator, the
    /// table names the quarters, and the core indexes one shared partial.
    pub fn grouped(k: usize, n: usize, rows: usize, groups: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && groups == 4 && k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0,
            "dense trellis grouped scratch geometry");
        let live = rows;
        let product = |values: &[usize]| values.iter().try_fold(1usize, |a, b| a.checked_mul(*b))
            .context("dense trellis grouped scratch overflow");
        let layout = Self { rows, extents: BTreeMap::from([
            ("rotated", product(&[groups, live, k, 2])?), ("table", groups * 8),
            ("scales", groups * k / 128 * 2), ("partial", product(&[groups, live.min(129), k.div_ceil(1024), n, 4])?),
            ("accumulator", product(&[groups, live, n, 4])?),
        ]) };
        layout.bytes()?;
        Ok(layout)
    }
    /// Scratch for a shared prefill+decode slot whose prefill runs fused FITQ A8 at up to
    /// `prefill_rows` while decode/verify/prewarm stay on the exact A16 chain at up to
    /// `decode_rows`:
    /// - Exact-chain scratch (`rotated`, `table`, `scales`, `partial`) is sized for `decode_rows`
    ///   (using [`cuteafd_ffi::dense_trellis::trellis_partial_rows`] — never flat 129 rows).
    /// - `accumulator` is sized for `prefill_rows` (A8 prefill and TP2 reduce egress write it at
    ///   up to `prefill_rows`).
    /// - `a8` is sized to `a8_bytes` (the bound A8 program's compiled capacity scratch).
    #[allow(clippy::too_many_arguments)]
    pub fn for_a8_prefill_exact_decode(
        k: usize,
        n: usize,
        decode_rows: usize,
        prefill_rows: usize,
        fused: bool,
        codebook: &str,
        bits: usize,
        a8_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=prefill_rows).contains(&decode_rows) && prefill_rows <= 4096,
            "dense trellis A8 prefill / exact decode row geometry"
        );
        let mut layout = Self::for_exact_core(k, n, decode_rows, fused, codebook, bits)?;
        let accumulator = prefill_rows
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .context("dense trellis A8 accumulator overflow")?;
        layout.extents.insert("accumulator", accumulator);
        layout.rows = prefill_rows;
        layout.with_a8(a8_bytes)
    }

    /// Scratch for a shared prefill+decode slot whose prefill runs fused FITQ A8 at up to
    /// `prefill_rows` and whose decode/verify runs FITQ A8 decode (`trellis_linear_fitq_a8_decode`)
    /// in 64-row stripes up to `decode_rows`:
    /// - `rotated` is sized to `decode_rows.min(64)` (stripes 1 & 2 reuse offset 0 serially).
    /// - `a8_decode` is sized to `a8_decode_bytes` and shares `"route arena"` at offset 0 with
    ///   `partial` (sized to `decode_rows.min(64)`, strictly `<= a8_decode_bytes` when compiled at 64).
    /// - `accumulator` is sized to `prefill_rows` (A8 prefill and TP2 reduce egress write up to `prefill_rows`).
    /// - `a8` is sized to `a8_bytes` (the bound A8 prefill program's compiled capacity scratch).
    #[allow(clippy::too_many_arguments)]
    pub fn for_a8_prefill_a8_decode(
        k: usize,
        n: usize,
        decode_rows: usize,
        prefill_rows: usize,
        fused: bool,
        codebook: &str,
        bits: usize,
        a8_bytes: usize,
        a8_decode_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=prefill_rows).contains(&decode_rows) && prefill_rows <= 4096,
            "dense trellis A8 prefill / A8 decode row geometry"
        );
        let stripe_rows = decode_rows.min(cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS);
        Self::for_a8_prefill_exact_decode(
            k,
            n,
            stripe_rows,
            prefill_rows,
            fused,
            codebook,
            bits,
            a8_bytes,
        )?
        .with_a8_decode(a8_decode_bytes)
    }

    /// Add the FITQ INT8 scratch (`"a8"`) of the slot's phase: the bound programs' capacity extent, which
    /// is fixed by their compiled row capacity rather than these live rows.
    pub fn with_a8(mut self, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0 && bytes % 256 == 0 && self.extents.contains_key("partial"),
            "FITQ A8 scratch extent");
        self.extents.insert("a8", bytes);
        self.bytes()?;
        Ok(self)
    }
    /// Room for a stacked INT8 decode launch (#1119) of `n` outputs in a slot whose matrices decode in INT8: its F32
    /// rows in the accumulator and its programs' `bytes` of INT8 scratch. It uses no other plane.
    pub fn cover_a8_stack(&mut self, n: usize, bytes: usize) -> Result<()> {
        let accumulator = self.rows.checked_mul(n).and_then(|v| v.checked_mul(4)).context("stacked accumulator overflow")?;
        for (name, bytes) in [("a8", bytes), ("accumulator", accumulator)] {
            let extent = self.extents.get_mut(name).with_context(|| format!("stacked INT8 decode without a slot {name}"))?;
            *extent = (*extent).max(bytes);
        }
        self.bytes()?;
        Ok(())
    }
    /// Decode-only slots need the compiled INT8 workspace and F32 egress
    /// accumulator. There is no A16 rotation table, split-K or fused route.
    pub fn for_a8_decode(rows: usize, n: usize, bytes: usize) -> Result<Self> {
        let sum = rows.checked_mul(n).and_then(|v| v.checked_mul(4)).context("INT8 accumulator overflow")?;
        let layout = Self { rows, extents: BTreeMap::from([("a8_decode", bytes), ("accumulator", sum)]) };
        layout.bytes()?;
        Ok(layout)
    }

    /// Add the FITQ A8 decode scratch (`"a8_decode"`): shares the mutually exclusive
    /// `"route arena"` at offset 0 with `"partial"` (and `"fused"` when present).
    pub fn with_a8_decode(mut self, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0 && bytes % 256 == 0 && self.extents.contains_key("partial"),
            "FITQ A8 decode scratch extent");
        self.extents.insert("a8_decode", bytes);
        self.bytes()?;
        Ok(self)
    }
    /// Room for a stacked INT8 decode launch (`#1148`) of `rows` (`1..=64`) and `n` total outputs
    /// in a shared prefill+decode slot whose INT8 decode scratch lives in `"a8_decode"` (sharing
    /// `"route arena"` with `"partial"`): grows `"a8_decode"` to `bytes` and `"accumulator"` to
    /// `rows * n * 4` without multiplying by the slot's prefill row capacity.
    pub fn cover_a8_decode_stack(&mut self, rows: usize, n: usize, bytes: usize) -> Result<()> {
        ensure!(
            (1..=cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS).contains(&rows)
                && rows <= self.rows
                && n > 0
                && n % 128 == 0
                && bytes > 0
                && bytes % 256 == 0
                && self.extents.contains_key("partial"),
            "stacked FITQ A8 decode scratch geometry"
        );
        let accumulator = rows
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .context("stacked A8 decode accumulator overflow")?;
        let acc = self
            .extents
            .get_mut("accumulator")
            .context("stacked FITQ A8 decode without a slot accumulator")?;
        *acc = (*acc).max(accumulator);
        self.extents
            .entry("a8_decode")
            .and_modify(|v| *v = (*v).max(bytes))
            .or_insert(bytes);
        self.bytes()?;
        Ok(())
    }
    /// [`Self::cover_a8_decode_stack`] for decode steps of up to `rows` rows whose joined output of `n` columns is
    /// copied on to the matrices' own buffers. It waits in the BF16 rotation plane, which is idle during INT8 decode.
    pub fn cover_joined_a8_decode_stack(&mut self, rows: usize, n: usize, bytes: usize) -> Result<()> {
        self.cover_a8_decode_stack(rows.min(cuteafd_ffi::dense_trellis::FITQ_A8_DECODE_MAX_ROWS), n, bytes)?;
        let joined = rows.checked_mul(n).and_then(|v| v.checked_mul(2)).context("stacked INT8 decode output overflow")?;
        let rotated = self.extents.get_mut("rotated").context("stacked INT8 decode without a rotation plane")?;
        *rotated = (*rotated).max(joined);
        self.bytes()?;
        Ok(())
    }
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        ensure!(self.rows == other.rows, "dense trellis scratch row capacities differ");
        ensure!(
            self.is_mul1_fused() == other.is_mul1_fused(),
            "cannot merge fused MUL1 decode scratch with legacy dense trellis scratch"
        );
        for (&name, &bytes) in &other.extents {
            self.extents.entry(name).and_modify(|v| *v = (*v).max(bytes)).or_insert(bytes);
        }
        self.bytes()?;
        Ok(())
    }
    pub fn storage(&self) -> Result<ProjectionStorageLayout> {
        self.storage_inner(true)
    }
    fn storage_inner(&self, rotated_slack: bool) -> Result<ProjectionStorageLayout> {
        let mut owners = self.extents.clone();
        if rotated_slack {
            if let Some(rotated) = owners.get_mut("rotated") {
                *rotated = rotated.checked_add(ROTATED_ALIGN).context("dense trellis rotated extent overflow")?;
            }
        }
        if !owners.contains_key("partial") {
            let decode_only = owners.len() == 2
                && owners.get("a8_decode").is_some_and(|bytes| *bytes > 0 && *bytes % 256 == 0)
                && owners.get("accumulator").is_some_and(|bytes| *bytes > 0 && *bytes % 4 == 0);
            let static_chain = owners.len() == 4 && ["rotated", "table", "scales", "static accumulator"]
                .iter().all(|name| owners.get(name).is_some_and(|bytes| *bytes > 0))
                && owners.get("table") == Some(&8);
            let mul1_fused = owners.len() == 2
                && owners.get(MUL1_SCRATCH_OWNER).is_some_and(|bytes| *bytes > 0)
                && owners.get(MUL1_FIXED_OWNER).is_some_and(|bytes| *bytes > 0);
            ensure!((decode_only || static_chain || mul1_fused || (owners.len() == 1 && owners.get("fp8").is_some_and(|bytes| *bytes == 256)))
                && (1..=4096).contains(&self.rows), "dense trellis native partial absent");
            return Ok(ProjectionStorageLayout { owners, route_offsets: BTreeMap::new() });
        }
        ensure!(!owners.contains_key("static accumulator"), "mixed static and row-selected trellis scratch");
        let partial = owners.remove("partial").context("dense trellis native partial absent")?;
        let fused = owners.remove("fused");
        let a8_decode = owners.remove("a8_decode");
        let arena = [Some(partial), fused, a8_decode].into_iter().flatten().max().unwrap_or(partial);
        let mut route_offsets = BTreeMap::from([("partial", 0)]);
        if fused.is_some() {
            route_offsets.insert("fused", 0);
        }
        if a8_decode.is_some() {
            route_offsets.insert("a8_decode", 0);
        }
        owners.insert("route arena", arena);
        Ok(ProjectionStorageLayout { owners, route_offsets })
    }
    /// One backing with cudaMalloc-equivalent alignment for each live owner.
    /// Mutually exclusive route buffers (partial/fused) share the route arena.
    pub fn packed(&self) -> Result<crate::serving_capacity::PackedWeightRegions> {
        let storage = self.storage()?;
        crate::serving_capacity::PackedWeightRegions::new(storage.owners.values().copied())
    }
    pub fn packed_bytes(&self) -> Result<usize> { Ok(self.packed()?.bytes) }

    /// Owner packing order placing `"rotated"` (the direct activation input to `trellis_linear`)
    /// at offset 0 so a 64 KiB-aligned backing aligns `"rotated"` to 64 KiB with zero internal pad
    /// (omits [`ROTATED_ALIGN`] slack from `"rotated"` because the backing itself is 64 KiB-aligned).
    pub fn rotated_first_owners(&self) -> Result<(ProjectionStorageLayout, Vec<(&'static str, usize)>)> {
        let storage = self.storage_inner(false)?;
        let mut ordered = Vec::with_capacity(storage.owners.len());
        if let Some(&bytes) = storage.owners.get("rotated") {
            ordered.push(("rotated", bytes));
        }
        for (&name, &bytes) in &storage.owners {
            if name != "rotated" {
                ordered.push((name, bytes));
            }
        }
        Ok((storage, ordered))
    }

    /// Packed regions with `"rotated"` at offset 0 (for 64 KiB-aligned V4.1 scratch bindings).
    pub fn packed_rotated_first(&self) -> Result<crate::serving_capacity::PackedWeightRegions> {
        let (_, ordered) = self.rotated_first_owners()?;
        crate::serving_capacity::PackedWeightRegions::new(ordered.into_iter().map(|(_, bytes)| bytes))
    }

    /// Interior view bytes of [`Self::packed_rotated_first`] (used inside an already 64 KiB-aligned arena).
    pub fn packed_rotated_first_bytes(&self) -> Result<usize> {
        Ok(self.packed_rotated_first()?.bytes)
    }

    /// Physical `cudaMalloc` bytes for a standalone 64 KiB-aligned [`Self::packed_rotated_first`]
    /// backing (`aligned_64k_raw_bytes(packed_rotated_first_bytes())`: `+0` for exact 2 MiB
    /// multiples, `+65_536` otherwise).
    pub fn packed_aligned_64k_bytes(&self) -> Result<usize> {
        Ok(cuteafd_core::aligned_device::aligned_64k_raw_bytes(
            self.packed_rotated_first_bytes()?,
        )?)
    }

    pub fn bytes(&self) -> Result<usize> {
        self.storage()?.owners.values().try_fold(0usize, |a, b| a.checked_add(*b))
            .context("dense trellis scratch sum overflow")
    }
}


/// A family's explicit geometry and TP split, never inferred from a side map.
pub struct CoreContract {
    pub family: &'static str,
    pub widths: &'static [usize],
    pub split: CoreSplit,
    pub padded_outputs: bool,
    /// Only target-core widths follow CORE_VIEW; shared fixed-width drafts do not.
    pub view_varying: bool,
}

impl CoreContract {
    pub fn validate_width(&self, stem: &str, bits: usize) -> Result<()> {
        ensure!(self.widths.contains(&bits),
            "{} {stem}: unsupported dense core width K{bits}; shipping widths {}; add a native trellis_linear exporter program and family dispatch before loading this width",
            self.family, shipping_widths(self.widths));
        validate_core_width(stem, bits)
    }
}

/// `widths` for a message, a FITQ code with a width of its own by name: `[4, 6, 8, fq5p5]`.
pub fn shipping_widths(widths: &[usize]) -> String {
    use cuteafd_loader_io::formats::fitq2::slots::code_kind;
    let names = widths.iter().map(|&width| match code_kind(width).filter(|_| width > 8) {
        Some(code) => code.to_owned(),
        None => width.to_string(),
    }).collect::<Vec<_>>();
    format!("[{}]", names.join(", "))
}

/// Dense core rates are independent of the routed-expert kernel inventory.
pub fn validate_core_width(stem: &str, bits: usize) -> Result<()> {
    ensure!(dense_program_width(bits),
        "{stem}: unsupported dense core width K{bits}; add dense_trellis_k6 trellis_linear K{bits} program in python/tools/aot/export_b12x_dense_trellis_k6_aot.py");
    Ok(())
}

/// Read each missing selected shard header once, including index-only role
/// inventories. Companion validation and native/BF16 duplicates fail closed.
pub fn read_projections(
    checkpoint: &Checkpoint,
    expected: &BTreeMap<String, Vec<usize>>,
    select: impl Fn(&str) -> bool,
    contract: impl Fn(&str) -> Option<CoreContract>,
) -> Result<BTreeMap<String, CoreProjection>> {
    if let Some(view) = checkpoint.view.as_ref() {
        if let Some(manifest) = view.fitq2() {
            return super::fitq2::core(view, manifest, expected, select, contract);
        }
    }
    let mut selected = checkpoint.tensors.iter().filter(|t| select(&t.meta.name))
        .cloned().collect::<Vec<_>>();
    let loaded = selected.iter().map(|t| format::split_stem(&t.meta.name).0)
        .collect::<std::collections::BTreeSet<_>>();
    let missing = checkpoint.weight_map.keys().filter(|name| select(name))
        .filter_map(|name| name.strip_suffix(".trellis"))
        .filter(|stem| !loaded.contains(stem)).collect::<std::collections::BTreeSet<_>>();
    let mut shards = BTreeMap::<&str, std::collections::BTreeSet<&str>>::new();
    if !missing.is_empty() {
        for (name, shard) in &checkpoint.weight_map {
            if missing.contains(format::split_stem(name).0) {
                shards.entry(shard).or_default().insert(name);
            }
        }
    }
    for (shard, mut names) in shards {
        let path = checkpoint.snapshot.join(shard);
        if checkpoint.missing_shards.iter().any(|missing| missing == shard) || !path.is_file() {
            continue;
        }
        for meta in cuteafd_loader_io::read_safetensors_metadata(&path)? {
            if names.remove(meta.name.as_str()) {
                selected.push(crate::plan::checkpoint::CheckpointTensor { shard: shard.into(), meta });
            }
        }
        ensure!(names.is_empty(), "core shard {shard} lacks indexed tensors: {}",
            names.into_iter().collect::<Vec<_>>().join(", "));
    }
    let mut projections = BTreeMap::new();
    let mut view_codes = BTreeMap::<usize, &'static str>::new();
    for (stem, members) in format::group_by_stem(&selected) {
        if !members.contains_key("trellis") { continue; }
        let contract = contract(&stem).with_context(|| format!("{stem}: native keep-list forbids core quantization"))?;
        let shape = expected.get(&format!("{stem}.weight"))
            .or_else(|| expected.get(&stem))
            .with_context(|| format!("{stem}: outside the family core tensor geometry"))?;
        ensure!(shape.len() == 2, "{stem}: core projection must be a matrix");
        let suffixes = members.keys().map(String::as_str).collect::<Vec<_>>();
        let module = exl3_module(&stem, &suffixes, |suffix| members.get(suffix).map(|t| &t.meta))?;
        let width = core_width(module.bits);
        contract.validate_width(&stem, width)?;
        if contract.view_varying {
            let code = module.codebook.native_name(module.bits);
            let first = *view_codes.entry(width).or_insert(code);
            ensure!(first == code, "{stem}: the K{width} core mixes trellis codes {first} and {code}");
        }
        if contract.view_varying && checkpoint.view.as_ref().is_some_and(|view| view.is_mc()) {
            let expected_bits = match checkpoint.core_view() {
                crate::plan::checkpoint::CoreView::K6Compact => 6,
                crate::plan::checkpoint::CoreView::K8Compact => 8,
                _ => anyhow::bail!("{stem}: MC original core must be native, not trellis"),
            };
            ensure!(width == expected_bits, "{stem}: selected core view requires K{expected_bits}, found K{}", bits_tag(module.bits));
        }
        let padded = contract.padded_outputs && module.output_features == shape[0].next_multiple_of(128);
        ensure!(module.input_features == shape[1] && (module.output_features == shape[0] || padded),
            "{stem}: core header shape [{},{}], expected {shape:?} (only explicit N128 padding is allowed)",
            module.output_features, module.input_features);
        ensure!(!checkpoint.weight_map.contains_key(&format!("{stem}.weight"))
            && !checkpoint.contains_tensor(&format!("{stem}.weight"))
            && !checkpoint.weight_map.contains_key(&stem)
            && !checkpoint.contains_tensor(&stem),
            "{stem}: checkpoint contains both native and EXL3 storage");
        let projection = CoreProjection { stem: stem.clone(), bits: module.bits, codebook: module.codebook,
            shape: [shape[0], shape[1]], stored_outputs: module.output_features, split: contract.split,
            source_bytes: members.values().map(|t| t.meta.byte_length).sum() };
        projection.resident_bytes(1)?;
        projections.insert(stem, projection);
    }
    Ok(projections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};

    fn projection(n: usize, k: usize, split: CoreSplit) -> CoreProjection {
        CoreProjection { stem: "model.projection".into(), bits: 6, codebook: Exl3Codebook::Mcg,
            shape: [n, k], stored_outputs: n, split, source_bytes: 0 }
    }

    #[test]
    fn a_stacked_int8_launch_widens_only_its_two_planes() -> Result<()> {
        let plain = ProjectionScratchLayout::new_with_fused(2048, 8192, 64, false)?;
        assert!(plain.clone().cover_a8_stack(9856, 512).is_err(), "a slot that decodes at 16 bits");
        let slot = plain.with_a8(1024)?;
        let mut wide = slot.clone();
        wide.cover_a8_stack(9856, 4096)?;
        let mut want = slot.clone();
        want.extents.insert("a8", 4096);
        want.extents.insert("accumulator", 64 * 9856 * 4);
        assert_eq!(wide, want);
        wide.cover_a8_stack(1024, 256)?;
        assert_eq!(wide, want, "a narrower stack fits");
        Ok(())
    }

    #[test]
    fn a_stacked_a8_decode_launch_covers_route_arena_and_decode_accumulator_without_prefill_inflation() -> Result<()> {
        // Prefill-sized shared slot (rows = 4096): 64-row GDP stack (N = 30720) must NOT inflate
        // accumulator to 4096 * 30720 * 4 and must share `"route arena"` with `"partial"`.
        let mut prefill_slot = ProjectionScratchLayout::new_with_fused(5632, 22528, 4096, false)?;
        let before_packed = prefill_slot.packed_bytes()?;
        let stack_bytes = cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes(64, 5632, 30720)?;
        prefill_slot.cover_a8_decode_stack(64, 30720, stack_bytes)?;
        assert_eq!(prefill_slot.extents["a8_decode"], stack_bytes);
        assert_eq!(prefill_slot.extents["accumulator"], 4096 * 22528 * 4);
        let storage = prefill_slot.storage()?;
        assert_eq!(storage.route_offsets["a8_decode"], 0);
        assert_eq!(storage.route_offsets["partial"], 0);
        assert_eq!(prefill_slot.packed_bytes()?, before_packed, "zero prefill-slot overhead");

        // Decode-sized shared slot (rows = 64): widens `"accumulator"` to `64 * 30720 * 4` and
        // `"route arena"` to `max(partial, stack_bytes)`.
        let mut decode_slot = ProjectionScratchLayout::new_with_fused(5632, 22528, 64, false)?;
        decode_slot.cover_a8_decode_stack(64, 30720, stack_bytes)?;
        assert_eq!(decode_slot.extents["a8_decode"], stack_bytes);
        assert_eq!(decode_slot.extents["accumulator"], 64 * 30720 * 4);
        assert_eq!(
            decode_slot.storage()?.owners["route arena"],
            decode_slot.extents["partial"].max(stack_bytes)
        );

        // Narrower stack fits without shrinking.
        let saved = decode_slot.clone();
        decode_slot.cover_a8_decode_stack(32, 1024, 512)?;
        assert_eq!(decode_slot, saved);

        // Invalid rows/alignment/layout fail closed.
        for (rows, n, bytes) in [
            (0usize, 30720, stack_bytes),
            (65, 30720, stack_bytes),
            (64, 0, stack_bytes),
            (64, 100, stack_bytes),
            (64, 30720, 0),
            (64, 30720, 128),
        ] {
            assert!(
                ProjectionScratchLayout::new_with_fused(5632, 22528, 64, false)?
                    .cover_a8_decode_stack(rows, n, bytes)
                    .is_err(),
                "rows={rows} n={n} bytes={bytes}"
            );
        }
        assert!(
            ProjectionScratchLayout::new_with_fused(5632, 22528, 32, false)?
                .cover_a8_decode_stack(64, 30720, stack_bytes)
                .is_err(),
            "rows > self.rows must fail closed"
        );
        assert!(
            ProjectionScratchLayout::new_static(5632, 22528, 64)?
                .cover_a8_decode_stack(64, 30720, stack_bytes)
                .is_err(),
            "static layout lacking partial must fail closed"
        );
        Ok(())
    }
    #[test]
    fn static_scratch_has_no_route_arena_and_cannot_mix_legacy() -> Result<()> {
        let mut fixed = ProjectionScratchLayout::new_static(8192, 262144, 64)?;
        let storage = fixed.storage()?;
        assert_eq!(storage.owners.len(), 4);
        assert!(storage.route_offsets.is_empty());
        assert_eq!(storage.owners["static accumulator"], 64 * 262144 * 4);
        assert!(!storage.owners.contains_key("route arena"));
        assert!(fixed.bytes()? < ProjectionScratchLayout::new(8192, 262144, 64)?.bytes()?);
        let broken = ProjectionScratchLayout::new(8192, 262144, 64)?;
        assert!(fixed.merge(&broken).is_err());
        Ok(())
    }

    #[test]
    fn fp8_only_scratch_has_one_explicit_owner_without_trellis_partial() -> Result<()> {
        // Step body and GLM target/draft FP8 head scratch share the storage
        // inventory contract, including recorded push planning before allocation.
        for family in ["step5", "glm5"] {
            for rows in [1,64,2048,4096] {
                let fp8=ProjectionScratchLayout {rows,extents:BTreeMap::from([("fp8",256)])};
                let storage=fp8.storage()?;
                assert_eq!(storage.owners,BTreeMap::from([("fp8",256)]),"{family}");
                assert!(storage.route_offsets.is_empty());
                assert_eq!(fp8.bytes()?,256);
                assert_eq!(fp8.packed_bytes()?,256);
                let mut mixed=ProjectionScratchLayout::new(4096,4096,rows)?;
                mixed.merge(&fp8)?;
                assert!(mixed.storage()?.route_offsets.contains_key("partial"));
                assert_eq!(mixed.storage()?.owners["fp8"],256);
                let mut broken=mixed;
                broken.extents.remove("partial");
                assert!(broken.storage().is_err(),"{family}: malformed trellis must not pass asFP8");
            }
        }
        for extents in [BTreeMap::new(),BTreeMap::from([("fp8",0)]),BTreeMap::from([("fp8",512)]),
            BTreeMap::from([("rotated",256)])] {
            assert!(ProjectionScratchLayout {rows:64,extents}.storage().is_err());
        }
        Ok(())
    }

    #[test]
    fn native_weight_layout_matches_exact_whole_and_split_residency() -> Result<()> {
        for (n, k) in [(16384, 2048), (6144, 16384), (12288, 6144), (2048, 6144), (154880, 6144)] {
            for (split, side) in [(CoreSplit::Output, TrellisSide::Output), (CoreSplit::Input, TrellisSide::Input)] {
                let p = projection(n, k, split);
                for ranks in [1, 2] {
                    for rank in 0..ranks {
                        let layout = CoreWeightLayout::new(&p, side, rank, ranks)?;
                        assert_eq!(layout.bytes as u64, p.resident_bytes(ranks)?);
                        assert_eq!(layout.shape, match side {
                            TrellisSide::Output => [n / ranks, k], TrellisSide::Input => [n, k / ranks],
                        });
                        assert_eq!(layout.codebook, Exl3Codebook::Mcg);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn header_widths_have_exact_residency_and_actionable_rejection() -> Result<()> {
        for bits in 1..=9 {
            if matches!(bits, 3 | 4 | 5 | 6 | 8) {
                validate_core_width("model.projection", bits)?;
                let mut p = projection(256, 512, CoreSplit::Output);
                p.bits = bits;
                for ranks in [1, 2] {
                    let layout = CoreWeightLayout::new(&p, TrellisSide::Output, 0, ranks)?;
                    assert_eq!(layout.bytes, 512 * 256 * bits / 8 / ranks + 2 * (512 + 256 / ranks));
                    assert_eq!(layout.bytes as u64, p.resident_bytes(ranks)?);
                    assert_eq!(layout.arena_tensors("projection")?.iter().map(|(_, b)| b).sum::<usize>(), layout.bytes);
                }
            } else {
                let error = validate_core_width("model.projection", bits).unwrap_err().to_string();
                assert!(error.contains(&format!("unsupported dense core width K{bits}")), "{error}");
                assert!(error.contains("model.projection") && error.contains("trellis_linear") && error.contains("export_b12x_dense_trellis_k6_aot.py"), "{error}");
            }
        }
        Ok(())
    }

    #[test]
    fn family_shipping_contracts_refuse_nonshipping_widths() -> Result<()> {
        for family in ["GLM 5.3", "GLM Flash", "Muse", "Mistral Large 4", "Step-5"] {
            let contract = CoreContract { family, widths: &[6], split: CoreSplit::Whole, view_varying: true, padded_outputs: false };
            contract.validate_width("model.q_proj", 6)?;
            for bits in [4, 5, 8] {
                let error = contract.validate_width("model.q_proj", bits).unwrap_err().to_string();
                assert!(error.contains(family) && error.contains(&format!("unsupported dense core width K{bits}"))
                    && error.contains("trellis_linear"), "{error}");
            }
        }
        Ok(())
    }

    #[test]
    fn padded_kv_a_layout_keeps_full_transform_extent() -> Result<()> {
        let mut p = projection(576, 6144, CoreSplit::Whole);
        p.stored_outputs = 640;
        let layout = CoreWeightLayout::new(&p, TrellisSide::Output, 0, 1)?;
        assert_eq!(layout.shape, [640, 6144]);
        assert_eq!(layout.bytes as u64, p.resident_bytes(1)?);
        assert_eq!(layout.bytes, 640 * 6144 * 6 / 8 + (640 + 6144) * 2);
        Ok(())
    }

    #[test]
    fn fitq_dense_layout_charges_the_exact_tile_and_native_row_extent() -> Result<()> {
        use cuteafd_loader_io::Exl3Codebook::FitqF32;
        for (bits, words, selector) in [(20050, 8, 20050), (20075, 12, 20075), (20100, 16, 20100),
                                        (20125, 20, 20125), (20150, 24, 20150), (20175, 28, 20175),
                                        (2020, 32, 2020), (10325, 40, 10325), (2030, 48, 2030),
                                        (10235, 56, 10235), (4, 64, 4), (10345, 72, 10345), (1035, 80, 1035),
                                        (10355, 88, 10355), (1046, 96, 6), (8, 128, 8)] {
            {
                let (codebook, row_bytes) = (FitqF32, 4);
                let mut p = projection(256, 256, CoreSplit::Whole);
                p.bits = bits;
                p.codebook = codebook;
                for side in [TrellisSide::Output, TrellisSide::Input] {
                    let layout = CoreWeightLayout::new(&p, side, 1, 2)?;
                    let n = layout.shape[0];
                    let payload = 128 * 256 / 256 * 2 * words + n * row_bytes;
                    assert_eq!(layout.width(), selector);
                    assert_eq!(layout.payload_bytes()?, payload);
                    assert_eq!(layout.bytes, payload + 2 * (128 + 256));
                    layout.arena_tensors("fitq")?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_weight_layout_rejects_invalid_and_overflowing_geometry() -> Result<()> {
        let p = projection(640, 6144, CoreSplit::Whole);
        for (rank, ranks) in [(0, 0), (0, 3), (2, 2)] {
            assert!(CoreWeightLayout::new(&p, TrellisSide::Output, rank, ranks).is_err());
        }
        assert!(CoreWeightLayout::new(&p, TrellisSide::Output, 0, 2).is_err());
        let mut p = projection(128, 128, CoreSplit::Whole);
        for bits in [0, 1, 2, 7, 9, 25] {
            p.bits = bits;
            assert!(CoreWeightLayout::new(&p, TrellisSide::Output, 0, 1).is_err(), "bits={bits}");
        }
        for bits in [3, 4, 5, 6, 8] {
            p.bits = bits;
            assert_eq!(
                CoreWeightLayout::new(&p, TrellisSide::Output, 0, 1)?.bytes,
                128 * 128 * bits / 8 + 256 * 2,
                "bits={bits}"
            );
        }
        p.bits = 6;
        p.stored_outputs = usize::MAX & !127;
        assert!(CoreWeightLayout::new(&p, TrellisSide::Output, 0, 1).unwrap_err().to_string().contains("overflow"));
        Ok(())
    }

    #[test]
    fn serialized_projection_scratch_preserves_bounded_partial_and_route_owner() -> Result<()> {
        let mut layout = ProjectionScratchLayout::new(6144, 640, 4096)?;
        layout.merge(&ProjectionScratchLayout::new(2048, 16384, 4096)?)?;
        assert_eq!(layout.extents["rotated"], 4096 * 6144 * 2);
        assert_eq!(layout.extents["partial"], 129 * 2 * 16384 * 4);
        assert_eq!(layout.extents["accumulator"], 4096 * 16384 * 4);
        let storage = layout.storage()?;
        assert!(!storage.owners.contains_key("partial"));
        assert_eq!(storage.route_offsets["partial"], 0);
        assert_eq!(storage.owners["route arena"], layout.extents["partial"]);
        assert_eq!(layout.bytes()?, layout.extents.values().sum::<usize>() + ROTATED_ALIGN);
        assert!(layout.merge(&ProjectionScratchLayout::new(6144, 640, 64)?).is_err());
        Ok(())
    }

    #[test]
    fn rotated_first_packed_layout_places_rotated_at_offset_zero_and_adds_exact_64k_pad() -> Result<()> {
        use cuteafd_core::aligned_device::aligned_64k_raw_bytes;
        for layout in [
            ProjectionScratchLayout::new(5120, 1152, 64)?,
            ProjectionScratchLayout::new_with_fused(5120, 1152, 64, true)?,
            ProjectionScratchLayout::new(4096, 1024, 64)?,
            ProjectionScratchLayout::new(1280, 32768, 40)?,
        ] {
            let (_, owners) = layout.rotated_first_owners()?;
            assert_eq!(owners[0].0, "rotated");
            let packed = layout.packed_rotated_first()?;
            assert_eq!(packed.regions[0].start, 0);
            assert_eq!(packed.regions[0].len(), layout.extents["rotated"]);
            assert_eq!(layout.packed_rotated_first_bytes()?, packed.bytes);
            assert_eq!(
                layout.packed_aligned_64k_bytes()?,
                aligned_64k_raw_bytes(packed.bytes)?
            );
        }
        Ok(())
    }

    #[test]
    fn rotated_first_omits_rotated_align_slack_while_standard_packed_includes_it() -> Result<()> {
        use cuteafd_core::aligned_device::aligned_64k_raw_bytes;
        for layout in [
            ProjectionScratchLayout::new(5120, 1152, 64)?,
            ProjectionScratchLayout::new_with_fused(5120, 1152, 64, true)?,
            ProjectionScratchLayout::new_static(5120, 1152, 64)?,
            ProjectionScratchLayout::grouped(4096, 1024, 64, 4)?,
        ] {
            let std_storage = layout.storage()?;
            let (rf_storage, rf_owners) = layout.rotated_first_owners()?;
            assert_eq!(std_storage.owners["rotated"], layout.extents["rotated"] + ROTATED_ALIGN);
            assert_eq!(rf_storage.owners["rotated"], layout.extents["rotated"]);
            assert_eq!(rf_owners[0], ("rotated", layout.extents["rotated"]));
            assert_eq!(layout.packed_bytes()?, layout.packed_rotated_first_bytes()? + ROTATED_ALIGN);
            assert_eq!(
                layout.packed_aligned_64k_bytes()?,
                aligned_64k_raw_bytes(layout.packed_rotated_first_bytes()?)?
            );
        }
        Ok(())
    }

    #[test]
    fn fused_k8_scratch_charges_route_arena_once_and_leaves_k6_and_hy4_head_unchanged() -> Result<()> {
        let unfused = ProjectionScratchLayout::new(6144, 120832, 64)?;
        let hy4_head_k8 = CoreWeightLayout {
            stem: "lm_head".into(), side: TrellisSide::Output, rank: 0, ranks: 1,
            shape: [120832, 6144], bytes: 0, bits: 8, codebook: Exl3Codebook::Mul1,
        };
        assert_eq!(ProjectionScratchLayout::for_weight(&hy4_head_k8, 64)?, unfused);
        let unfused_tp2 = ProjectionScratchLayout::new(6144, 60416, 64)?;
        let hy4_head_tp2_k8 = CoreWeightLayout {
            stem: "lm_head".into(), side: TrellisSide::Output, rank: 0, ranks: 2,
            shape: [60416, 6144], bytes: 0, bits: 8, codebook: Exl3Codebook::Mul1,
        };
        assert_eq!(ProjectionScratchLayout::for_weight(&hy4_head_tp2_k8, 64)?, unfused_tp2);
        assert!(!ProjectionScratchLayout::has_fused_k8_route(6144, 60416, 1, 8));
        let k6_body = CoreWeightLayout {
            stem: "q_a".into(), side: TrellisSide::Output, rank: 0, ranks: 1,
            shape: [2048, 6144], bytes: 0, bits: 6, codebook: Exl3Codebook::Mul1,
        };
        assert_eq!(ProjectionScratchLayout::for_weight(&k6_body, 64)?,
            ProjectionScratchLayout::new(6144, 2048, 64)?);
        let k8_body = CoreWeightLayout { bits: 8, ..k6_body };
        let fused = ProjectionScratchLayout::for_weight(&k8_body, 64)?;
        assert_eq!(fused.extents["fused"], 64 * 6 * 2048 * 4 + 64 * 6144 * 2);
        let storage = fused.storage()?;
        assert_eq!(storage.owners.len(), 5);
        assert_eq!(storage.route_offsets["partial"], 0);
        assert_eq!(storage.route_offsets["fused"], 0);
        assert_eq!(storage.owners["route arena"], fused.extents["fused"]);
        assert_eq!(fused.bytes()? - ProjectionScratchLayout::new(6144, 2048, 64)?.bytes()?, 64 * 6144 * 2);
        assert_eq!(fused.packed()?.regions.len(), 5);
        Ok(())
    }

    #[test]
    fn a8_prefill_exact_decode_sizes_exact_chain_at_decode_width_and_accumulator_at_prefill() -> Result<()> {
        let a8 = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, 19968)?;
        let layout = ProjectionScratchLayout::for_a8_prefill_exact_decode(
            19968, 6656, 64, 4096, false, "fitq_q4k6", 6, a8,
        )?;
        assert_eq!(layout.rows, 4096);
        assert_eq!(layout.extents["rotated"], 64 * 19968 * 2);
        assert_eq!(layout.extents["partial"], 64 * 19968usize.div_ceil(1024) * 6656 * 4);
        assert_eq!(layout.extents["accumulator"], 4096 * 6656 * 4);
        assert_eq!(layout.extents["a8"], a8);
        assert_eq!(layout.extents["table"], 8);
        assert_eq!(layout.extents["scales"], 19968 / 128 * 2);
        assert!(ProjectionScratchLayout::for_a8_prefill_exact_decode(
            19968, 6656, 128, 64, false, "fitq_q4k6", 6, a8,
        ).is_err());
        assert!(ProjectionScratchLayout::for_a8_prefill_exact_decode(
            19968, 6656, 0, 4096, false, "fitq_q4k6", 6, a8,
        ).is_err());
        Ok(())
    }
}
