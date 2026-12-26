//! Family-selected exact records in the same arena as the FITQ projections.
use super::*;

/// A row range and byte columns within one active physical record.
pub struct Slice {
    pub part: PhysicalPart,
    pub stride: usize,
    pub rows: Range<usize>,
    pub columns: Range<usize>,
}

/// One destination, assembled in order. A local initializer can either
/// transform delivered blocks in place or generate a table without a source.
pub struct Selection {
    pub sources: Vec<Slice>,
    pub initialize: Option<Initializer>,
}

type Fill = dyn Fn(usize, &[u8], &mut [u8]) -> Result<()> + Send + Sync;
pub struct Initializer {
    block: usize,
    fill: Box<Fill>,
}

impl Initializer {
    /// Capture inline parameters only. Scratch for input and output is shared
    /// with row decoding and tile transforms and charged before reception.
    pub fn new(
        block: usize,
        fill: impl Fn(usize, &[u8], &mut [u8]) -> Result<()> + Copy + Send + Sync + 'static,
    ) -> Self {
        Self {
            block,
            fill: Box::new(fill),
        }
    }
}

pub(super) struct Local {
    start: usize,
    bytes: usize,
    generated: bool,
    init: Initializer,
}

impl Recipe {
    pub(super) fn select(
        &mut self,
        view: &CheckpointView,
        layout: &WeightArenaLayout,
        encoded: &HashSet<String>,
        mut selected: BTreeMap<String, Selection>,
    ) -> Result<()> {
        let mut resolve = Builder::new(&namespace(view.snapshot())?.0, vec![layout.bytes() as u64])
            .fitq2_sources(view.snapshot())?;
        let parts = cuteafd_loader_placement::formats::fitq2::plan_exact_staging(view)?
            .into_iter()
            .map(|r| ((r.part.shard.clone(), r.part.byte_offset), r.part))
            .collect::<HashMap<_, _>>();
        for (name, target) in layout.views().iter().filter(|(n, _)| !encoded.contains(*n)) {
            let Selection {
                sources,
                initialize,
            } = selected
                .remove(name)
                .with_context(|| format!("missing FITQ exact selection {name}"))?;
            let generated = sources.is_empty();
            let mut written = 0usize;
            for Slice {
                part,
                stride,
                rows,
                columns,
            } in sources
            {
                ensure!(
                    parts.get(&(part.shard.clone(), part.byte_offset)) == Some(&part)
                        && !rows.is_empty()
                        && !columns.is_empty()
                        && columns.end <= stride
                        && rows
                            .end
                            .checked_mul(stride)
                            .is_some_and(|end| end as u64 <= part.byte_length),
                    "invalid FITQ source for {name}"
                );
                let source = resolve(&part)?;
                let rect = Rect {
                    name: name.clone(),
                    path: source.path,
                    base: source.offset,
                    row_bytes: stride,
                    rows,
                    cols: columns,
                };
                let at = target.offset() + written;
                written = written
                    .checked_add(rect.bytes())
                    .context("FITQ selection overflow")?;
                ensure!(written <= target.bytes(), "excess FITQ data for {name}");
                self.exact.push((rect, at));
            }
            ensure!(
                if generated {
                    initialize.is_some()
                } else {
                    written == target.bytes()
                },
                "incomplete FITQ selection {name}"
            );
            if let Some(init) = initialize {
                ensure!(
                    init.block > 0 && (generated || target.bytes() % init.block == 0),
                    "invalid FITQ block for {name}"
                );
                let scratch = init
                    .block
                    .checked_mul(if generated { 1 } else { 2 })
                    .context("FITQ scratch overflow")?;
                self.pinned = self.pinned.max(scratch);
                self.local.push(Local {
                    start: target.offset(),
                    bytes: target.bytes(),
                    generated,
                    init,
                });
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
                .map(|l| std::mem::size_of_val(&*l.init.fill))
                .sum::<usize>()
    }
}

impl Local {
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
        let block = self.init.block;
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
            (self.init.fill)(offset, input, out)?;
            upload(at, block)?;
        }
        Ok(())
    }
}
