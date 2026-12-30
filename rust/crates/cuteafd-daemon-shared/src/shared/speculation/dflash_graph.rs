//! One local GQA layer stack. Its owner binds the primed workspace and stream.
//! Positions, ring tables and the block input are refreshed before every replay.
use super::{DflashDrafter, DraftContext, GqaContext, Workspace, RING, TAP_ROWS};
use crate::shared::{
    decode_graph::sections::{Names, SectionGraphs},
    fp8_linear::Fp8Rows,
    memory::device::Stream,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::placement::graph_reserve::Resolved;
use std::ffi::c_void;

// For d64 with 64 queries per KV head the tensor kernel uses one partition
// per 256 keys. Keep the single-pass route and add at most two idle partitions.
// Each row's reduction still uses its own device length (draft_attention.cu).
const BOUNDS: [usize; 4] = [256, 768, 1536, 2056];

fn bound(keys: usize) -> Option<usize> { BOUNDS.into_iter().find(|&bound| keys <= bound) }

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, serde::Serialize)]
pub struct DraftProfile {
    home: usize,
    representation: &'static str,
    kv: &'static str,
    mode: &'static str,
    block: usize,
    max_sequences: usize,
    ladder: [usize; 4],
}

// The profile travels into the shape trace. Within a bank only the two
// geometry fields vary. Sequence count fixes the offsets of lengths and ends.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct DraftKey {
    profile: DraftProfile,
    sequences: usize,
    bound: usize,
}

impl DraftProfile {
    pub fn warm_key(self, sequences: usize, bound: usize) -> Option<DraftKey> {
        ((1..=self.max_sequences).contains(&sequences) && self.ladder.contains(&bound))
            .then_some(DraftKey { profile: self, sequences, bound })
    }

    fn key(self, sequences: usize, keys: usize) -> Result<DraftKey> {
        let bound = bound(keys).context("draft ring exceeds graph ladder")?;
        self.warm_key(sequences, bound).context("draft batch exceeds graph workspace")
    }
}

pub struct DraftGraphs<'a> {
    pub bank: SectionGraphs<'a, DraftKey>,
    pub profile: DraftProfile,
    stream: *mut c_void,
    workspace: *mut c_void,
    taps: *mut c_void,
}

impl<'a> DflashDrafter<'a> {
    /// Live rows after a full GQA graph or eager step, for an ordered golden readback
    /// before the next step. Exclude unused workspace rows and all scratch.
    pub fn gqa_graph_outputs(&self, sequences: usize) -> Result<[(&'static str, cuteafd_ffi::CuteafdDeviceBuffer); 6]> {
        let DraftContext::Gqa(context) = &self.context else { anyhow::bail!("expected GQA context") };
        let profile = context.graph_profile.context("no GQA graph profile")?;
        let work = self.workspace.borrow();
        let work = work.as_ref().context("no draft workspace")?;
        ensure!((1..=work.sequences).contains(&sequences) && work.sequences == profile.max_sequences,
            "draft readback exceeds the graph workspace");
        let head = work.head()?;
        let rows = sequences * self.cfg.block;
        let drafted = sequences * self.cfg.drafts();
        // GQA DFlash2 admits a 16-way selector. Each position produces four FP32 features.
        let top = drafted * 16 * 4;
        Ok([
            ("hidden", super::draft_view(work.n.buffer, 0, rows * self.cfg.hidden * 2)?),
            ("logits", super::draft_view(head.logits.buffer, 0, rows * self.cfg.vocab * 4)?),
            ("candidates", super::draft_view(head.candidates.as_ref().context("missing candidates")?.buffer, 0, top)?),
            ("scores", super::draft_view(head.unary.as_ref().context("missing unary scores")?.buffer, 0, top)?),
            ("features", super::draft_view(head.features.as_ref().context("missing features")?.buffer, 0, drafted * 4 * 4)?),
            ("tokens", super::draft_view(head.tokens.buffer, 0, drafted * 4)?),
        ])
    }

    /// Opt in before either mount or push primes the rank. Other routes keep
    /// eager execution, including per-layer timing with its own event lifetime.
    pub fn enable_gqa_graphs(&mut self, home: usize) {
        let c = &self.cfg;
        if self.head_split.is_some() || self.timing.is_enabled() || self.fp8_rows.get() != Fp8Rows::W8a16
            || (c.head_dim, c.heads, c.kv_heads, c.layers, c.block, c.window) != (64, 96, 12, 5, 8, 2048)
            || RING != c.window || TAP_ROWS != RING || c.causal { return }
        if let DraftContext::Gqa(context) = &mut self.context {
            context.graph_profile = Some(DraftProfile {
                home, representation: self.representation.name(), kv: context.kv_cache.label(),
                mode: "w8a16", block: c.block, max_sequences: self.max_sequences, ladder: BOUNDS,
            });
        }
    }

    pub fn attach_gqa_graphs(&self, names: Names, stream: &Stream<'a>, reserve: Resolved, lane: usize)
        -> Result<Option<DraftGraphs<'a>>> {
        let DraftContext::Gqa(context) = &self.context else { return Ok(None) };
        let Some(profile) = context.graph_profile else { return Ok(None) };
        let work = self.workspace.borrow();
        let work = work.as_ref().context("missing primed draft workspace")?;
        ensure!(self.startup_primed.get() && work.sequences == self.max_sequences && stream.raw == self.stream &&
            stream.device.id == work.h.buffer.device_id && std::ptr::eq(stream.device.library, self.library),
            "draft graph owner differs from the primed rank");
        let bank = SectionGraphs::on_lane(names, std::iter::once(stream), &[reserve], lane)?;
        Ok(Some(DraftGraphs { bank, profile, stream: self.stream, workspace: work.h.buffer.ptr, taps: self.taps.buffer.ptr }))
    }

    fn gqa_stack(&self, w: &Workspace<'a>, context: &GqaContext<'a>, sequences: usize, keys: usize) -> Result<()> {
        for layer in 0..self.layers.len() {
            self.steps.gqa_layer(self, w, context, layer, sequences, keys)?;
        }
        Ok(())
    }
}

impl<'a> DraftGraphs<'a> {
    fn check<'d>(&self, draft: &'d DflashDrafter<'a>, stream: &Stream<'a>, work: &Workspace<'a>) -> Result<&'d GqaContext<'a>> {
        let DraftContext::Gqa(context) = &draft.context else { anyhow::bail!("draft graph requires GQA") };
        ensure!(context.graph_profile == Some(self.profile) && draft.head_split.is_none() &&
            draft.fp8_rows.get() == Fp8Rows::W8a16 && stream.raw == self.stream && draft.stream == self.stream &&
            self.taps == draft.taps.buffer.ptr && self.workspace == work.h.buffer.ptr && work.sequences == self.profile.max_sequences,
            "draft graph lost its captured owner");
        Ok(context)
    }

    pub fn warm(&self, draft: &DflashDrafter<'a>, stream: &Stream<'a>, key: DraftKey) -> Result<bool> {
        ensure!(key.profile == self.profile, "wrong draft graph profile");
        let work = draft.workspace.borrow();
        let work = work.as_ref().context("missing draft graph workspace")?;
        let context = self.check(draft, stream, work)?;
        let mut complete = false;
        self.bank.warm_cycle(|| {
            complete = self.bank.warm(0, stream, key, || draft.gqa_stack(work, context, key.sequences, key.bound))?;
            Ok(())
        })?;
        Ok(complete)
    }

    pub(super) fn run(&self, draft: &DflashDrafter<'a>, stream: &Stream<'a>, work: &Workspace<'a>,
        sequences: usize, keys: usize) -> Result<()> {
        let context = self.check(draft, stream, work)?;
        let key = self.profile.key(sequences, keys)?;
        self.bank.run_with_bound(0, stream, key, |recording| {
            draft.gqa_stack(work, context, sequences, if recording { key.bound } else { keys })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d64_bounds_preserve_single_pass_and_limit_idle_partitions() {
        for keys in 8..=RING + 8 {
            let frozen = bound(keys).unwrap();
            assert!(keys <= frozen && frozen <= RING + 8);
            for cap in 1..=(RING + 8).div_ceil(256) {
                let eager = keys.div_ceil(256).min(cap);
                let replay = frozen.div_ceil(256).min(cap);
                assert_eq!(eager == 1, replay == 1);
                assert!(replay - eager <= 2);
            }
        }
        assert_eq!(bound(RING + 9), None);
    }
}
