//! Decode steps as CUDA graphs. The launch list says where one can begin and end: a section holds what a GPU does between two
//! points at which the host, the Sparks or the other GPU take part. Its operands lie at the same addresses in every step, and
//! how many rows of the bucket count is read from the card, so a section has one graph for each bucket and width of the page
//! table. What runs without a graph are the same launches with the same programs.
use super::schedule::{Op, Schedule, Shape};
use crate::shared::{decode_graph::{device::{Basis, Cycle, Preference, Site}, sections::{Names, SectionGraphs}, sites::{spans, Scope, Table}}, memory::device::Stream};
use anyhow::Result;
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
#[cfg(test)]
use std::cell::Cell;
use std::ops::{Deref, Range};

const SITE: &str = "glm54.decode";
const DRAFT: &str = "glm54.draft";

pub(super) const SITES: &Table = &[(SITE, Scope::Local,
    "schedule.rs:685 `Schedule::local_ranges`: the launches of one GPU on its own stream between two joins with the host, the Sparks or the other \
     GPU. Pushes, waits and sums of halves are outside, and at the start of a section every wait has its push queued."),
    (DRAFT, Scope::Local, "dflash_graph.rs: gqa_stack runs on the home stream. The bridge delivers input before it and takes hidden rows after it.")];

pub(super) fn draft_names() -> Names {
    let site = Site { name: "glm54.draft", cycle: Cycle::Decode, preference: Preference::Adaptive, bootstrap: 2 << 20,
        basis: Basis::Bytes, spans_devices: spans(SITES, DRAFT, false) };
    Names { family: "glm54", title: "GLM-5.4 draft", site }
}

/// One bank and completion clock for all uses of wave zero. The same local
/// range can bind different weights, KV banks and kernels in each pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Pass { Target, First, Reuse, Update }

/// Launches of one GPU that a graph can hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pass: Pass,
    pub ops: Range<usize>,
    /// Launches on GPU 0 and on GPU 1.
    launches: [usize; 2],
    /// Then the width of the page table is part of the graph.
    pub reads_table: bool,
}

/// The sections of a decode list, in order. The native side makes no graph of one or two launches.
pub fn sections(list: &Schedule) -> Vec<Section> {
    local_sections(Pass::Target, &list.ops)
}

pub(super) fn local_sections(pass: Pass, list: &[Op]) -> Vec<Section> {
    Schedule::local_ranges(list).into_iter().map(|ops| {
        let held = &list[ops.clone()];
        Section { pass, launches: [held.len(), held.iter().filter(|op| !op.lead_only()).count()], reads_table: held.iter().any(|op| op.reads_table()), ops }
    }).filter(|section| section.launches[0] > 2).collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    pass: Pass,
    /// The section's first launch.
    pub first: usize,
    pub rows: usize,
    /// Columns of the page table, or 0 if the section does not read it.
    pub columns: usize,
}

// Preserve the existing target census format. Native keys name the pass
// explicitly so trace generation can separate table readers from catch-up.
impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self.pass {
            Pass::Target => "Key", Pass::First => "MtpFirst", Pass::Reuse => "MtpReuse", Pass::Update => "MtpUpdate",
        };
        f.debug_struct(name).field("first", &self.first).field("rows", &self.rows).field("columns", &self.columns).finish()
    }
}

/// The graphs of a deployment ([`SectionGraphs`]), and the sections they are of.
pub struct Graphs<'a> {
    pub sections: Vec<Section>,
    shared: SectionGraphs<'a, Key>,
    /// The mistake of a graph that outlives the width of its page table: every step takes that of a table with so many columns.
    #[cfg(test)]
    pub narrow: Cell<Option<usize>>,
}

impl<'a> Deref for Graphs<'a> {
    type Target = SectionGraphs<'a, Key>;
    fn deref(&self) -> &Self::Target { &self.shared }
}

impl<'a> Graphs<'a> {
    /// `streams` and `reserves` by GPU; `list` is what a decode step runs.
    pub fn new<'s>(streams: impl Iterator<Item = &'s Stream<'a>> + Clone, reserves: &[Resolved], list: &Schedule) -> Result<Self> where 'a: 's {
        let site = Site { name: "glm54.decode", cycle: Cycle::Decode, preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: spans(SITES, SITE, false) };
        let names = Names { family: "glm54", title: "GLM-5.4", site };
        Ok(Self { sections: sections(list), shared: SectionGraphs::new(names, streams, reserves)?,
            #[cfg(test)]
            narrow: Default::default() })
    }

    fn key(section: &Section, shape: &Shape) -> Key {
        Key { pass: section.pass, first: section.ops.start, rows: shape.rows, columns: if section.reads_table { shape.history.stride } else { 0 } }
    }

    /// Queues `launches`, which are `section` on GPU `n`, as a graph or, if the cache takes none for it now, as they are.
    pub fn run(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, mut launches: impl FnMut() -> Result<()>) -> Result<()> {
        if section.launches[n] <= 2 { return launches(); }
        let key = Self::key(section, shape);
        #[cfg(test)]
        let key = Key { columns: key.columns.min(self.narrow.get().unwrap_or(usize::MAX)), ..key };
        self.shared.run(n, stream, key, launches)
    }

    /// Makes the graph without launching it. Return false only for a deferral
    /// that may clear after the other startup shapes settle.
    pub fn warm(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, launches: impl FnMut() -> Result<()>) -> Result<bool> {
        if section.launches[n] <= 2 { return Ok(true); }
        self.shared.warm(n, stream, Self::key(section, shape), launches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph;

    #[test]
    fn native_mtp_graph_keys_distinguish_passes_and_only_key_table_readers_by_stride() {
        use super::super::schedule::Table;
        let shape = |stride| Shape { first: 0, rows: 4, history: Table { offset: 0, width: stride, stride },
            window: Table { offset: 0, width: 4, stride: 4 } };
        let mut keys = std::collections::HashSet::new();
        for pass in [Pass::Target, Pass::First, Pass::Reuse, Pass::Update] {
            let section = Section { pass, ops: 1..8, launches: [7, 7], reads_table: pass == Pass::First };
            let key = Graphs::key(&section, &shape(64));
            assert!(keys.insert(key));
            assert_eq!(key == Graphs::key(&section, &shape(128)), !section.reads_table);
            if pass == Pass::First { assert_eq!(format!("{key:?}"), "MtpFirst { first: 1, rows: 4, columns: 64 }"); }
        }
    }

    #[test]
    fn the_site_is_classified() {
        decode_graph::sites::testing::assert_classified("glm54", SITES);
        assert!(!decode_graph::sites::spans(SITES, SITE, false));
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, SITE, false));
        assert!(!draft_names().site.spans_devices);
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, DRAFT, false));
        assert!(super::super::draft::draft_clock_available());
    }
}
