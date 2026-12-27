//! Decode steps as CUDA graphs ([`SectionGraphs`]). A section is what one GPU launches between two points at which the host,
//! the experts, the Sparks or the other GPU take part ([`Schedule::sections`]). Its operands lie at the same addresses in every
//! step, the rows of the bucket that count are read from the card, and the two launches that take the widths of the tables
//! are outside. So a section has one graph for each bucket, and two where its launches are told whether the rows may be
//! rejected; none depends on how long a sequence is. What runs without a graph are the same launches with the same programs.
//!
//! The two table readers stay outside on purpose (#1444). Keyed by the tables' power-of-two widths as in GLM-5.4, an MLA layer
//! would be one graph instead of two and lose its two single launches, 27 launches a step on one card. But a context of
//! 131,072 tokens has 15 pairs of widths, which makes about 1,360 graphs at the start instead of 539, or captures at requests
//! (#1265). On two RTX all graphs together gave 1.7% with one request and 0.7% with 16 (#1399, job 38753): the cards are the
//! limit, not the host, so those launches cannot be worth the memory and the start time.
use super::layers::{Schedule, Shape};
use crate::shared::{decode_graph::{device::{Basis, Cycle, Preference, Site}, sections::{Names, SectionGraphs}, sites::{spans, Scope, Table}}, memory::device::Stream};
use anyhow::Result;
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use std::{cell::Cell, collections::BTreeSet, ops::{Deref, Range}};

const SITE: &str = "ling33.decode";

pub(super) const SITES: &Table = &[(SITE, Scope::Local,
    "layers.rs:535 `Schedule::sections`: the launches of one GPU on its own stream between two joins with the host, the experts' owner, the \
     Sparks or the other GPU. Pushes, waits, copies between the GPUs and sums of halves are outside, and so are the index's top-k and \
     expansion, which take the widths of the step's tables.")];

/// Launches of one GPU that a graph can hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub ops: Range<usize>,
    /// By GPU, its launches.
    launches: Vec<usize>,
    /// By GPU, whether one of them is told that the rows may be rejected.
    speculates: Vec<bool>,
}

/// The sections of a decode list on `gpus` GPUs that hold the experts of the layers `on_cards`, in order. The native side makes
/// no graph of one or two launches.
pub fn sections(list: &Schedule, gpus: usize, on_cards: &BTreeSet<usize>) -> Vec<Section> {
    list.sections(on_cards).into_iter().map(|ops| {
        let own = |gpu: usize| ops.clone().filter(move |&at| list.runs_on(at, gpu) && !list.ops[at].joins());
        Section { launches: (0..gpus).map(|gpu| own(gpu).count()).collect(),
            speculates: (0..gpus).map(|gpu| own(gpu).any(|at| list.ops[at].speculates())).collect(), ops }
    }).filter(|section| section.launches.iter().any(|&launches| launches > 2)).collect()
}

/// A GPU's graphs of one bucket: those of steps whose rows are final, and those that steps whose rows may be rejected
/// have besides, with the launches that each set holds. Every bucket has the same.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Census {
    pub graphs: usize,
    pub launches: usize,
    pub spec_graphs: usize,
    pub spec_launches: usize,
}

/// What the graphs of `sections` are on GPU `gpu`. A section has a second graph only where a launch of the GPU is told
/// that rows may be rejected ([`Graphs::key`]).
pub fn census(sections: &[Section], gpu: usize) -> Census {
    let held = |spec: bool| sections.iter().map(|section| section.launches[gpu]).zip(sections.iter().map(|section| section.speculates[gpu]))
        .filter(|&(launches, speculates)| launches > 2 && (speculates || !spec)).fold((0, 0), |(graphs, all), (launches, _)| (graphs + 1, all + launches));
    let ((graphs, launches), (spec_graphs, spec_launches)) = (held(false), held(true));
    Census { graphs, launches, spec_graphs, spec_launches }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Key {
    /// The section's first launch.
    pub first: usize,
    /// The bucket.
    pub rows: usize,
    /// The rows may be rejected; false for a section that no launch tells.
    pub spec: bool,
}

/// The graphs of a deployment, and the sections they are of.
pub struct Graphs<'a> {
    pub sections: Vec<Section>,
    /// Launches of the list the sections were cut from.
    pub cut_from: usize,
    shared: SectionGraphs<'a, Key>,
    /// The steps before the first request run, which count as the start's whatever their rows are.
    pub starting: Cell<bool>,
    /// The mistake of a graph that outlives `spec`: every step takes the graphs of rows that are final.
    #[cfg(test)]
    pub forget_spec: Cell<bool>,
}

impl<'a> Deref for Graphs<'a> {
    type Target = SectionGraphs<'a, Key>;
    fn deref(&self) -> &Self::Target { &self.shared }
}

impl<'a> Graphs<'a> {
    /// `streams` and `reserves` by GPU; `list` is what a decode step runs, with the experts of the layers `on_cards` on them.
    pub fn new<'s>(streams: impl Iterator<Item = &'s Stream<'a>> + Clone, reserves: &[Resolved], list: &Schedule, on_cards: &BTreeSet<usize>)
        -> Result<Self> where 'a: 's {
        let site = Site { name: "ling33.decode", cycle: Cycle::Decode, preference: Preference::Adaptive, bootstrap: 2 << 20, basis: Basis::Bytes,
            spans_devices: spans(SITES, SITE, false) };
        let names = Names { family: "ling33", title: "Ling-3.3", site };
        Ok(Self { sections: sections(list, reserves.len(), on_cards), cut_from: list.ops.len(), shared: SectionGraphs::new(names, streams, reserves)?,
            starting: Default::default(),
            #[cfg(test)]
            forget_spec: Default::default() })
    }

    fn key(&self, n: usize, section: &Section, shape: &Shape) -> Key {
        let spec = shape.spec && section.speculates[n];
        #[cfg(test)]
        let spec = spec && !self.forget_spec.get();
        Key { first: section.ops.start, rows: shape.rows, spec }
    }

    /// A step whose rows may be rejected counts as a verify.
    pub fn count_as(&self, spec: bool) {
        if !self.starting.get() { self.shared.count_as(if spec { Cycle::Verify } else { Cycle::Decode }); }
    }

    /// Queues `launches`, which are `section` on GPU `n`, as a graph or, if the cache takes none for it now, as they are.
    pub fn run(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, mut launches: impl FnMut() -> Result<()>) -> Result<()> {
        if section.launches[n] <= 2 { return launches(); }
        self.shared.run(n, stream, self.key(n, section, shape), launches)
    }

    /// Makes the graph without launching it. False only for a deferral that may clear after the other shapes of the start
    /// have settled.
    pub fn warm(&self, n: usize, stream: &Stream<'a>, section: &Section, shape: &Shape, launches: impl FnMut() -> Result<()>) -> Result<bool> {
        if section.launches[n] <= 2 { return Ok(true); }
        self.shared.warm(n, stream, self.key(n, section, shape), launches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph;

    #[test]
    fn the_site_is_classified() {
        decode_graph::sites::testing::assert_classified("ling33", SITES);
        assert!(!decode_graph::sites::spans(SITES, SITE, false));
        assert!(!decode_graph::sites::testing::assert_off_transitions(SITES, SITE, false));
    }
}
