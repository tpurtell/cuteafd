//! The order GLM-5.4 runs its layers in, and what each run reads and keeps.
//!
//! A physical layer is a set of weights, a logical layer one run of it. The looped layers run once per cycle, so
//! 78 physical layers make 106 logical ones. Tap points of drafters count logical layers.
use super::GlmLoopConfig;
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    Prelude,
    Loop { cycle: usize },
    Coda,
}

/// Where a logical layer gets the positions its sparse attention reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopK {
    /// It runs its indexer, which keeps its keys in index bank `bank`.
    Indexer { bank: usize },
    /// It takes the selection that logical layer `logical` computed.
    From { logical: usize },
}

/// Where a logical layer keeps its own keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBank {
    /// Every position. Banks are numbered by physical layer.
    History { bank: usize },
    /// The last `window` positions, the current one included. The attention also reads the `TopK` positions of
    /// `history`, the bank this physical layer filled in the first cycle, under one softmax: a position in both
    /// counts twice. `window` is no buffer size; a buffer also needs room for uncommitted rows.
    Window { bank: usize, window: usize, history: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicalLayer {
    pub logical: usize,
    pub physical: usize,
    pub region: Region,
    pub topk: TopK,
    pub kv: KvBank,
}

/// One pass over the looped layers. Gate `cycle` reads the hidden state before `logical.start` and blends it with
/// the one after the last layer, so the state at boundary `logical.end` is the blended one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cycle {
    pub cycle: usize,
    pub logical: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    pub layers: Vec<LogicalLayer>,
    pub cycles: Vec<Cycle>,
    /// Banks that keep every position: one per physical layer.
    pub history_banks: usize,
    /// Banks that keep a window: one per looped layer and cycle after the first.
    pub window_banks: usize,
    /// Banks of indexer keys: one per physical layer with an indexer.
    pub index_banks: usize,
}

impl LayerPlan {
    pub fn new(cfg: &GlmLoopConfig) -> Self {
        let l = &cfg.loops;
        let looped = l.prelude..l.prelude + l.layers;
        let mut layers = Vec::<LogicalLayer>::new();
        let mut cycles = Vec::new();
        // The logical layer whose selection a layer without an indexer takes. The coda goes on where the first
        // cycle stopped, so later cycles leave it alone.
        let (mut source, mut index_banks) = (0, 0);
        let mut first = |region, physical: usize, layers: &mut Vec<LogicalLayer>| {
            let logical = layers.len();
            let topk = if cfg.indexer[physical] {
                source = logical;
                index_banks += 1;
                TopK::Indexer { bank: index_banks - 1 }
            } else {
                TopK::From { logical: source }
            };
            layers.push(LogicalLayer { logical, physical, region, topk, kv: KvBank::History { bank: physical } });
        };
        for physical in 0..looped.start { first(Region::Prelude, physical, &mut layers); }
        for cycle in 0..l.cycles {
            let start = layers.len();
            for physical in looped.clone() {
                let region = Region::Loop { cycle };
                if cycle == 0 {
                    first(region, physical, &mut layers);
                    continue;
                }
                let topk = match layers[physical].topk {
                    TopK::Indexer { .. } => TopK::From { logical: physical },
                    from => from,
                };
                let kv = KvBank::Window {
                    bank: (cycle - 1) * l.layers + physical - looped.start,
                    window: l.window,
                    history: physical,
                };
                layers.push(LogicalLayer { logical: layers.len(), physical, region, topk, kv });
            }
            cycles.push(Cycle { cycle, logical: start..layers.len() });
        }
        for physical in looped.end..cfg.layers { first(Region::Coda, physical, &mut layers); }
        Self { layers, cycles, history_banks: cfg.layers, window_banks: (l.cycles - 1) * l.layers, index_banks }
    }

    /// The runs of one physical layer, in order.
    pub fn runs(&self, physical: usize) -> impl Iterator<Item = &LogicalLayer> {
        self.layers.iter().filter(move |layer| layer.physical == physical)
    }
}
