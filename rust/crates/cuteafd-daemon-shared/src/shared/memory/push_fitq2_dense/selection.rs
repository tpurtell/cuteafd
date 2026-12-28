//! Family-selected exact records in the same arena as the FITQ projections.
use super::*;

/// A row range and byte columns within one active physical record.
pub struct Slice {
    pub part: PhysicalPart,
    pub stride: usize,
    pub rows: Range<usize>,
    pub columns: Range<usize>,
}

/// One destination, assembled in order. A local initializer can transform
/// delivered blocks in place, widen them or generate a table without a source.
pub struct Selection {
    pub sources: Vec<Slice>,
    pub initialize: Option<Initializer>,
}

type Fill = dyn Fn(usize, &[u8], &mut [u8]) -> Result<()> + Send + Sync;
pub enum Initializer {
    Blocks { block: usize, fill: Box<Fill> },
    /// The sources are BF16 and the view is FP32.
    WidenBf16,
    /// Concatenate BF16 and F32 slices, expanding only the BF16 pieces.
    F32Pieces,
    /// Validate one aligned F32 slice before selecting rank-local F32 values.
    HostF32 {
        fill: Box<Fill>,
    },
}

impl Initializer {
    pub fn from_host_f32(
        fill: impl Fn(&[u8], &mut [u8]) -> Result<()> + Copy + Send + Sync + 'static,
    ) -> Self {
        Self::HostF32 {
            fill: Box::new(move |_, raw, dst| fill(raw, dst)),
        }
    }

    /// Capture inline parameters only. Scratch for input and output is shared
    /// with row decoding and tile transforms and charged before reception.
    pub fn new(
        block: usize,
        fill: impl Fn(usize, &[u8], &mut [u8]) -> Result<()> + Copy + Send + Sync + 'static,
    ) -> Self {
        Self::Blocks {
            block,
            fill: Box::new(fill),
        }
    }
}

pub(super) struct Local {
    start: usize,
    bytes: usize,
    generated: bool,
    pub(super) host: Option<Box<(Rect, usize)>>,
    block: usize,
    fill: Box<Fill>,
}

impl Recipe {
    pub(super) fn select(
        &mut self,
        view: &CheckpointView,
        layout: &WeightArenaLayout,
        encoded: &HashSet<String>,
        mut selected: BTreeMap<String, Selection>,
        headers: Option<&dyn Fn(&str) -> Option<(PhysicalPart, DType)>>,
    ) -> Result<()> {
        let mut resolve = Builder::new(&namespace(view.snapshot())?.0, vec![layout.bytes() as u64])
            .fitq2_sources(view.snapshot())?;
        let records = match headers {
            Some(_) => Vec::new(),
            None => cuteafd_loader_placement::formats::fitq2::plan_exact_staging(view)?,
        };
        let parts = records
            .into_iter()
            .map(|r| ((r.part.shard.clone(), r.part.byte_offset), (r.part, r.dtype)))
            .collect::<HashMap<_, _>>();
        let stored = |part: &PhysicalPart| {
            match headers {
                Some(headers) => headers(&part.tensor_name),
                None => parts.get(&(part.shard.clone(), part.byte_offset)).cloned(),
            }
            .filter(|(known, _)| known == part)
            .map(|(_, dtype)| dtype)
        };
        for (name, target) in layout.views().iter().filter(|(n, _)| !encoded.contains(*n)) {
            let Selection {
                sources,
                initialize,
            } = selected
                .remove(name)
                .with_context(|| format!("missing FITQ exact selection {name}"))?;
            let from_host = matches!(initialize, Some(Initializer::HostF32 { .. }));
            if from_host {
                ensure!(
                    sources.len() == 1 && target.bytes() % 4 == 0,
                    "expected a single FITQ host source and F32 output for {name}"
                );
            }
            let mut host = None;
            let generated = sources.is_empty();
            let pieces = matches!(initialize, Some(Initializer::F32Pieces));
            let widen = matches!(initialize, Some(Initializer::WidenBf16));
            let wire = target.bytes() / if widen { 2 } else { 1 };
            let mut written = 0usize;
            for Slice {
                part,
                stride,
                rows,
                columns,
            } in sources
            {
                let dtype = stored(&part);
                ensure!(
                    dtype.is_some()
                        && !rows.is_empty()
                        && !columns.is_empty()
                        && columns.end <= stride
                        && rows
                            .end
                            .checked_mul(stride)
                            .is_some_and(|end| end as u64 <= part.byte_length),
                    "invalid FITQ source for {name}"
                );
                let expand = pieces && dtype == Some(DType::Bf16);
                if from_host || (pieces && !expand) {
                    ensure!(
                        dtype == Some(DType::F32)
                            && [stride, columns.start, columns.end]
                                .iter()
                                .all(|at| at % 4 == 0),
                        "{name}: expected whole F32 values"
                    );
                }
                if widen || expand {
                    ensure!(
                        dtype == Some(DType::Bf16),
                        "{name}: only BF16 is widened, {} is {dtype:?}",
                        part.tensor_name
                    );
                    ensure!(
                        [stride, columns.start, columns.end].iter().all(|at| at % 2 == 0),
                        "{name}: a slice of {} cuts BF16 values apart",
                        part.tensor_name
                    );
                }
                let source = resolve(&part)?;
                let rect = Rect {
                    name: name.clone(),
                    path: source.path,
                    base: source.offset,
                    row_bytes: stride,
                    rows,
                    cols: columns,
                };
                if from_host {
                    let at = self.tail;
                    self.tail = at
                        .checked_add(rect.bytes())
                        .context("FITQ host tail overflow")?;
                    host = Some(Box::new((rect, at)));
                    continue;
                }
                let at = target.offset() + written;
                let extent = rect
                    .bytes()
                    .checked_mul(if expand { 2 } else { 1 })
                    .context("FITQ piece overflow")?;
                written = written
                    .checked_add(extent)
                    .context("FITQ selection overflow")?;
                ensure!(written <= wire, "excess FITQ data for {name}");
                if expand {
                    self.pinned = self.pinned.max(extent);
                    self.fixes.push(packed::Fix::widen(at, extent));
                }
                self.exact.push((rect, at));
            }
            ensure!(
                if generated {
                    initialize.is_some() && !widen && !pieces
                } else {
                    from_host || (written == wire && (!widen || target.bytes() % 4 == 0))
                },
                "incomplete FITQ selection {name}"
            );
            match initialize {
                None | Some(Initializer::F32Pieces) => {}
                Some(Initializer::HostF32 { fill }) => {
                    self.pinned = self.pinned.max(target.bytes());
                    self.local.push(Local {
                        start: target.offset(),
                        bytes: target.bytes(),
                        generated: true,
                        block: target.bytes(),
                        host,
                        fill,
                    });
                }
                Some(Initializer::WidenBf16) => {
                    self.pinned = self.pinned.max(target.bytes());
                    self.fixes
                        .push(packed::Fix::widen(target.offset(), target.bytes()));
                }
                Some(Initializer::Blocks { block, fill }) => {
                    ensure!(
                        block > 0 && (generated || target.bytes() % block == 0),
                        "invalid FITQ block for {name}"
                    );
                    let scratch = block
                        .checked_mul(if generated { 1 } else { 2 })
                        .context("FITQ scratch overflow")?;
                    self.pinned = self.pinned.max(scratch);
                    self.local.push(Local {
                        start: target.offset(),
                        bytes: target.bytes(),
                        generated,
                        host: None,
                        block,
                        fill,
                    });
                }
            }
        }
        ensure!(
            selected.is_empty(),
            "unexpected FITQ exact selection ({} extra keys, sample {:?})",
            selected.len(),
            selected.keys().take(4).collect::<Vec<_>>()
        );
        Ok(())
    }

    pub(super) fn local_bytes(&self) -> usize {
        self.local.capacity() * size_of::<Local>()
            + self
                .local
                .iter()
                .map(|l| {
                    std::mem::size_of_val(&*l.fill)
                        + l.host.as_deref().map_or(0, |(r, _)| {
                            size_of::<(Rect, usize)>() + r.name.capacity() + r.path.capacity()
                        })
                })
                .sum::<usize>()
    }
}

impl Local {
    pub(super) fn bytes(&self) -> usize { self.bytes }

    pub(super) fn check(&self, coverage: &ExpectedCoverage) -> Result<()> {
        ensure!(
            !self.generated
                || !coverage.overlaps(self.start as u64, (self.start + self.bytes) as u64),
            "wire data overlaps generated FITQ table"
        );
        Ok(())
    }

    pub(super) fn run(
        &self,
        arena: &super::super::weight_arena::DeliveredArena<'_>,
        stream: &Stream<'_>,
        scratch: &mut [u8],
        upload: &impl Fn(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let block = self.block;
        for offset in (0..self.bytes).step_by(block) {
            let block = block.min(self.bytes - offset);
            let at = self.start + offset;
            let (out, rest) = scratch.split_at_mut(block);
            let input = &mut rest[..if self.generated { 0 } else { block }];
            if !self.generated {
                if let Err(err) = stream.copy_d2h(input, arena.buffer(at..at + block)?) {
                    stream.drain_or_abort("FITQ exact readback");
                    return Err(err);
                }
            }
            let raw: &[u8] = match self.host.as_deref() {
                Some((rect, start)) => &arena.validation()[*start..*start + rect.bytes()],
                None => input,
            };
            (self.fill)(offset, raw, out)?;
            upload(at, block)?;
        }
        Ok(())
    }
}
