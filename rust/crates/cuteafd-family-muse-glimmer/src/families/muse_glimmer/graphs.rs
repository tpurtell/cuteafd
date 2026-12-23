//! One bank per rank and lane. Persistent operands, per-row split-K SparkInfer
//! attention, and row-invariant body kernels make each bucket key valid for
//! ordinary decode and speculative verify, while the vocabulary head
//! (`lm_head` + softcap) runs outside capture at exact `live_rows`
//! (`BucketedTailCapturePolicy::ExactRowOutsideGraph`).
use crate::shared::{
    decode_graph::{
        self,
        device::{Basis, Cycle, Preference, Site},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::{ensure, Result};
use cuteafd_loader_muse_glimmer::families::muse_glimmer::Layer;
use std::cell::RefCell;

pub const SITE: &str = "muse_glimmer.text";

pub(super) const SITES: &decode_graph::sites::Table = &[(
    SITE,
    decode_graph::sites::Scope::Local,
    "engine.rs: rank-local decode/verify body graphs (TP1 whole-body or TP2 attention/FFN \
     sections) captured on each rank's own stream at (bucket_rows, full_table_stride); \
     prefill, eager score_device, live-row lm_head/Logits tail, token/table/header H2D \
     uploads, and TP2 peer reductions stay outside capture",
)];

pub(super) fn spans() -> bool {
    decode_graph::sites::spans(SITES, SITE, false)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Key {
    /// TP1 whole-body graph (`EmbedPre` + all layers + `PostAddFinal`) at `(rows, table_stride)`.
    Body(usize, usize),
    /// TP2 rank-local attention section for `(layer, rows, table_stride)` (`table_stride = 0` for SWA).
    Attention(usize, usize, usize),
    /// TP2 rank-local feedforward section for `(layer, rows)`.
    FeedForward(usize, usize),
}

pub(super) fn keys_per_step(world: usize, layers: usize) -> usize {
    cuteafd_loader_muse_glimmer::plan::admission::graph_keys_per_rung(world, layers)
}

pub(super) fn bucket_keys(
    world: usize,
    layer_types: &[Layer],
    bucket_rows: usize,
    table_stride: usize,
) -> Vec<Key> {
    if world == 1 {
        vec![Key::Body(bucket_rows, table_stride)]
    } else {
        layer_types
            .iter()
            .enumerate()
            .flat_map(|(l, &kind)| {
                let stride = if kind == Layer::FullAttention {
                    table_stride
                } else {
                    0
                };
                [Key::Attention(l, bucket_rows, stride), Key::FeedForward(l, bucket_rows)]
            })
            .collect()
    }
}

pub(super) fn expected_keys(
    world: usize,
    layer_types: &[Layer],
    rungs: &[usize],
    table_stride: usize,
) -> Vec<Key> {
    rungs
        .iter()
        .flat_map(|&rows| bucket_keys(world, layer_types, rows, table_stride))
        .collect()
}

pub struct Graphs<'a>(pub RefCell<GraphBank<Key, GraphOwner<'a, ()>>>);

impl<'a> Graphs<'a> {
    pub fn new(stream: &Stream<'a>, reserve: u64) -> Result<Self> {
        let mut bank = GraphBank::with_family("muse_glimmer");
        bank.attach_device(
            stream.device.library,
            stream.device.id,
            reserve,
            Site {
                name: SITE,
                cycle: Cycle::Decode,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: spans(),
            },
        )?;
        Ok(Self(RefCell::new(bank)))
    }

    pub fn run(
        &self,
        stream: &Stream<'a>,
        cycle: Cycle,
        capture: bool,
        key: Key,
        mut body: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let mut bank = self.0.borrow_mut();
        bank.cache_cycle(cycle);
        if !capture {
            return body();
        }
        let lib = stream.device.library;
        let raw = if let Some(g) = bank.cached_launch(&key) {
            g.raw
        } else {
            let Some(mut ticket) = bank.cache_ticket(&key, false, None) else {
                return body();
            };
            // SAFETY: only rank-local launches, on this stream with fixed operands.
            let Some((raw, nodes, width, spans, inspection)) =
                (unsafe { decode_graph::capture(lib, stream.raw, &mut ticket, &mut body)? })
            else {
                return body();
            };
            // SAFETY: Rank owns all operands and its stream drains before this bank drops.
            let graph = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
            ensure!(
                !spans,
                "Glimmer rank-local graph capture {key:?} included a cross-device dependency"
            );
            if nodes < 2 || inspection.is_some() {
                drop(graph);
                return body();
            }
            bank.census_capture_device_key(SITE, stream.device.id, &key, raw);
            bank.cache_commit(key, graph, ticket, nodes as u64, width, false);
            raw
        };
        // SAFETY: every replay uses the same stream and the same live operands.
        unsafe { decode_graph::launch(lib, raw, stream.raw, bank.launch_tally()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_layers() -> Vec<Layer> {
        (0..52)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    Layer::FullAttention
                } else {
                    Layer::SlidingAttention
                }
            })
            .collect()
    }

    #[test]
    fn site_table_and_bucket_key_enumeration_match_tp1_and_tp2() {
        let layers = test_layers();
        assert!(!spans());
        assert_eq!(SITES.len(), 1);
        assert_eq!(SITES[0].0, SITE);
        assert_eq!(keys_per_step(1, 52), 1);
        assert_eq!(keys_per_step(2, 52), 104);

        let tp1_fixed = expected_keys(1, &layers, &[64], 64);
        assert_eq!(tp1_fixed, vec![Key::Body(64, 64)]);

        let rungs = [1, 4, 8, 16, 32, 48, 64];
        let tp1_bucketed = expected_keys(1, &layers, &rungs, 64);
        assert_eq!(
            tp1_bucketed,
            rungs.into_iter().map(|r| Key::Body(r, 64)).collect::<Vec<_>>()
        );

        let tp2_single = bucket_keys(2, &layers, 16, 64);
        assert_eq!(tp2_single.len(), 104);
        // Layer 0 is sliding (table_stride = 0); layer 3 is full (table_stride = 64).
        assert_eq!(tp2_single[0], Key::Attention(0, 16, 0));
        assert_eq!(tp2_single[1], Key::FeedForward(0, 16));
        assert_eq!(tp2_single[6], Key::Attention(3, 16, 64));
        assert_eq!(tp2_single[102], Key::Attention(51, 16, 64));
        assert_eq!(tp2_single[103], Key::FeedForward(51, 16));

        let tp2_bucketed = expected_keys(2, &layers, &rungs, 64);
        assert_eq!(tp2_bucketed.len(), 7 * 104);
    }
}
