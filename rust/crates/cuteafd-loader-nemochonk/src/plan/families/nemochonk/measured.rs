//! Hardware-measured cells for NemoChonk. Every feasible topology/setting proceeds
//! (zero hardcoded per-size topology allowlists); unmeasured cells emit structured
//! `[UNQUALIFIED_WORK]` warnings so bots can harvest and verify them.
use cuteafd_core::unqualified_work::{unmeasured, MeasuredCells, Measurement, UnqualifiedWorkWarning};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode};

use crate::families::nemochonk::NemoChonkConfig;

const MEASURED: &[MeasuredCells] = &[];

#[derive(Debug, Clone, Copy)]
pub struct ServingCell<'a> {
    pub cfg: &'a NemoChonkConfig,
    pub core: CoreView,
    pub rtx: usize,
    pub sparks: usize,
    pub concurrency: u64,
    pub decode_rows: u64,
    pub drafted: bool,
    pub vision: bool,
    pub kv: NemoChonkKvFormats,
    pub host_prefix: bool,
    pub fitq_decode: fitq_decode::Request,
}

impl ServingCell<'_> {
    fn settings(&self) -> Vec<(&'static str, String)> {
        let mut settings = vec![
            (
                "geometry",
                format!(
                    "b{}d{}e{}",
                    self.cfg.blocks.len(),
                    self.cfg.dim,
                    self.cfg.moe.expert_hidden_dim
                ),
            ),
            ("core", self.core.name().into()),
            ("layout", format!("{}xRTX+{}xSpark", self.rtx, self.sparks)),
            ("concurrency", format!("C{}", self.concurrency)),
            ("decode-rows", self.decode_rows.to_string()),
            ("kv", self.kv.dsa.label().into()),
        ];
        if self.host_prefix {
            settings.push(("host-prefix", "local".into()));
        }
        if self.drafted {
            settings.push(("draft-kv", self.kv.draft.label().into()));
        }
        if self.fitq_decode.int8() {
            settings.push(("exl3-decode", self.fitq_decode.to_string()));
        }
        settings
    }

    /// Structured `[UNQUALIFIED_WORK]` warnings for every unmeasured hardware bar
    /// of this feasible cell. Never refuses admission.
    pub fn unmeasured(&self) -> Vec<UnqualifiedWorkWarning> {
        let mut wanted = vec![Measurement::Fidelity, Measurement::PrefixCache];
        if self.drafted {
            wanted.push(Measurement::LosslessSpeculation);
        }
        if self.vision {
            wanted.push(Measurement::Vision);
        }
        unmeasured("nemochonk", &self.settings(), &wanted, MEASURED)
    }
}
