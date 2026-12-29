//! Hardware-measured cells for NemoChonk. Every feasible topology/setting proceeds
//! (zero hardcoded per-size topology allowlists); unmeasured cells emit structured
//! `[UNQUALIFIED_WORK]` warnings so bots can harvest and verify them.
use cuteafd_core::spark_reply::SparkReplyFormats;
use cuteafd_core::unqualified_work::{
    checkpoint_label, unmeasured, MeasuredCells, Measurement, UnqualifiedWorkWarning,
};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use cuteafd_loader_placement::plan::{checkpoint::Checkpoint, fitq_decode, fitq_prefill};

use crate::families::nemochonk::NemoChonkConfig;

/// No hardware result yet. The slot INT8 warnings (`Measurement::SlotInt8DecodeOnCards`, `SlotInt8DecodeOnSparks`,
/// `SlotInt8PrefillOnCards` and `SlotInt8PrefillOnSparks`) each end with one passed run: its row names the
/// measurement and no setting, so that it covers every cell.
const MEASURED: &[MeasuredCells] = &[];

#[derive(Debug, Clone, Copy)]
pub struct ServingCell<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub checkpoint: &'a Checkpoint,
    pub rtx: usize,
    pub sparks: usize,
    pub concurrency: u64,
    pub decode_rows: u64,
    pub mtp_depth: usize,
    pub decode_graphs: bool,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub replies: SparkReplyFormats,
    pub fitq_prefill: fitq_prefill::Request,
    pub vision: bool,
    pub kv: NemoChonkKvFormats,
    pub host_prefix: bool,
    pub fitq_decode: fitq_decode::Decode,
    /// Whether routed experts run on the cards: onboarded trunk layers, or the active drafter's FITQ 2.0 experts.
    pub rtx_experts: bool,
    /// Whether trunk layers are onboarded to the cards: they prefill there, and the drafter's experts never do.
    pub rtx_trunk_experts: bool,
    /// Whether routed experts run on Sparks.
    pub spark_experts: bool,
}

impl ServingCell<'_> {
    fn settings(&self) -> Vec<(&'static str, String)> {
        let checkpoint = match self.checkpoint.quantization() {
            Some(quant) => checkpoint_label(quant),
            None if self.cfg.packed_mxfp4_routed_experts => "mxfp4".into(),
            None => "unknown".into(),
        };
        // FITQ packages with different bit allocations share the same method and core view.
        let fingerprint = self
            .checkpoint
            .view
            .as_ref()
            .map_or("unknown", |view| view.fingerprint());
        let enabled = |on: bool| if on { "on" } else { "off" };
        vec![
            ("checkpoint", checkpoint),
            ("view-fingerprint", fingerprint.into()),
            (
                "geometry",
                format!(
                    "b{}d{}e{}",
                    self.cfg.blocks.len(),
                    self.cfg.dim,
                    self.cfg.moe.expert_hidden_dim
                ),
            ),
            ("core", self.checkpoint.core_view().name().into()),
            ("layout", format!("{}xRTX+{}xSpark", self.rtx, self.sparks)),
            ("concurrency", format!("C{}", self.concurrency)),
            ("decode-rows", self.decode_rows.to_string()),
            ("kv", self.kv.dsa.label().into()),
            (
                "host-prefix",
                if self.host_prefix { "local" } else { "off" }.into(),
            ),
            ("vision", enabled(self.vision).into()),
            ("decode-graphs", enabled(self.decode_graphs).into()),
            ("mtp-depth", self.mtp_depth.to_string()),
            (
                "draft-kv",
                if self.mtp_depth > 0 {
                    self.kv.draft.label()
                } else {
                    "off"
                }
                .into(),
            ),
            ("prefill-rows", self.prefill_rows.to_string()),
            ("prefill-waves", self.prefill_waves.to_string()),
            (
                "prefill-replies",
                if self.sparks > 0 {
                    self.replies.prefill(false).to_string()
                } else {
                    "off".into()
                },
            ),
            (
                "decode-replies",
                if self.sparks > 0 {
                    self.replies.decode().to_string()
                } else {
                    "off".into()
                },
            ),
            ("exl3-prefill", self.fitq_prefill.to_string()),
            ("exl3-decode", self.fitq_decode.to_string()),
        ]
    }

    /// Structured `[UNQUALIFIED_WORK]` warnings for every unmeasured hardware bar
    /// of this feasible cell. Never refuses admission.
    pub fn unmeasured(&self) -> Vec<UnqualifiedWorkWarning> {
        let mut wanted = vec![Measurement::Fidelity, Measurement::PrefixCache];
        if self.mtp_depth > 0 {
            wanted.push(Measurement::LosslessSpeculation);
        }
        if self.vision {
            wanted.push(Measurement::Vision);
        }
        // Nothing has run the slot INT8 decode kernel over NemoChonk's ungated experts on hardware: one warning for
        // each place this launch runs them.
        if self.fitq_decode.routed == fitq_decode::Policy::Int8 {
            if self.rtx_experts {
                wanted.push(Measurement::SlotInt8DecodeOnCards);
            }
            if self.spark_experts {
                wanted.push(Measurement::SlotInt8DecodeOnSparks);
            }
        }
        // Nor the slot INT8 prefill kernel: `fitq_prefill` is the resolved request, which names INT8 where it runs.
        if self.fitq_prefill.routed() == fitq_prefill::Request::Int8 {
            if self.rtx_trunk_experts {
                wanted.push(Measurement::SlotInt8PrefillOnCards);
            }
            if self.spark_experts {
                wanted.push(Measurement::SlotInt8PrefillOnSparks);
            }
        }
        unmeasured("nemochonk", &self.settings(), &wanted, MEASURED)
    }
}
