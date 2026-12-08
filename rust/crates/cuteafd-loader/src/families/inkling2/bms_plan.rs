//! Explicit private BMS solve, never a public plan/serve option. The exact
//! owner substitutions occur before fixed-request and portable driver charges.
use super::bms_admission::{CandidateAdmission, RequestShape, format_pair};
use crate::placement::{
    families::{inkling2::{InklingInputs, AdmittedInkling}, inkling2_mini::{MiniInputs, AdmittedMini}},
    planner::{Contract, Recipe, Refusal, Request, ResolvedPlan},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{GqaBmsKvLayout, GqaRowServingLayout};
use serde_json::Value;

pub fn shape(sequences:u64, context:u64, decode_rows:u32,
    prefill:crate::placement::planner::PrefillShape, marks:usize, pages:u64)->Result<RequestShape> {
    Ok(RequestShape {sequences:usize::try_from(sequences)?, context:usize::try_from(context)?,
        decode_rows:usize::try_from(decode_rows)?,prefill_rows:usize::try_from(prefill.rows)?,
        prefill_waves:usize::try_from(prefill.waves)?, mark_slots:marks,pool_pages:usize::try_from(pages)?})
}

/// Actual full-role manifest, not the diagnostic BMS-only subset. The ordinary
/// unchanged K1/SWA native records must also be present; selection of BMS
/// module charges is done by the fact gatherer with the *actual* BMS format.
pub fn validate_manifest(candidate:&CandidateAdmission, manifest:Option<&Value>,
    revision:&str)->Result<()> {
    ensure!(revision==pinned_revision()?, "private Inkling BMS requires checkout's native pin");
    let manifest=manifest.context("private Inkling BMS requires full pinned native manifest")?;
    candidate.validate_manifest(manifest,revision)?;
    for rank in &candidate.ranks {
        super::validate_integer_target_records(Some(manifest),rank.mini,rank.parts,
            rank.shape.decode_rows,format_pair(rank.layout)?.0,rank.swa_format)?;
    }
    Ok(())
}

pub fn guard(format:GqaRowServingLayout, graphs:bool, draft:bool, media:crate::plan::MediaMode)
    ->Result<GqaBmsKvLayout> {
    ensure!(!graphs && !draft && matches!(media,crate::plan::MediaMode::Off),
        "private Inkling BMS presently requires graphs, draft and media off");
    let layout=format.bms_layout().context("private Inkling request requires a BMS global layout")?;
    format_pair(layout)?;
    Ok(layout)
}

pub fn pinned_revision()->Result<String> {
    let lock:Value=serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"),"/../../../third_party/sparkinfer.lock.json")))?;
    Ok(lock["revision"].as_str().context("native pin lacks revision")?.to_owned())
}
pub fn base_format(layout:GqaBmsKvLayout)->Result<GqaRowServingLayout> {Ok(format_pair(layout)?.0)}

fn refusal(e:anyhow::Error)->Refusal {Refusal::InvalidFact(format!("private Inkling BMS: {e:#}"))}

pub struct PreparedSmall {
    inputs:InklingInputs,
    layout:GqaBmsKvLayout,
    prototype:CandidateAdmission,
}
pub struct PreparedMini {
    inputs:MiniInputs,
    layout:GqaBmsKvLayout,
    prototype:CandidateAdmission,
}

/// Only these solved wrappers cross to daemon request owners. Their candidate
/// cannot be recreated from a guessed page count, independently of admission.
pub struct SolvedSmall {
    inputs:InklingInputs,
    admitted:AdmittedInkling,
    candidate:CandidateAdmission,
}
pub struct SolvedMini {
    inputs:MiniInputs,
    admitted:AdmittedMini,
    candidate:CandidateAdmission,
}

impl PreparedSmall {
    pub(crate) fn new(inputs:InklingInputs, layout:GqaBmsKvLayout)->Result<Self> {
        ensure!(inputs.kv_format==format_pair(layout)?.0 && inputs.drafter.is_none()
            && inputs.vision.is_none() && inputs.graph_reserve.iter().all(|&b| b==0)
            && inputs.placement==crate::placement::AttentionPlacement::Heads,
            "private Inkling base recipe has unsupported execution facts");
        let prototype=CandidateAdmission::small(&inputs.cfg,inputs.gpus,layout,inputs.swa_format,
            shape(inputs.sequences,inputs.context.maximum,inputs.decode_rows,inputs.prefill,
                inputs.prefix_mark_slots,1)?)?;
        Ok(Self {inputs,layout,prototype})
    }

    pub fn inputs(&self)->&InklingInputs {&self.inputs}
    pub fn prototype(&self)->&CandidateAdmission {&self.prototype}

    pub fn apply_spark_budgets(&mut self, bytes:&[u64])->Result<()> {
        crate::serving_capacity::spark_memory::apply_rank_budgets(&mut self.inputs.budgets,bytes)
    }

    pub fn admit(self, request:Request)->Result<SolvedSmall,Refusal> {
        let solved=crate::placement::sampled_baseline::solve_prepared(request,self.inputs.budgets.clone(),&self,
            &self.inputs.pool,"Inkling 2 BMS candidate")?;
        let placement=self.inputs.execution(&solved)?;
        let admitted=AdmittedInkling {onboard:placement.onboard_layers, draft_home:solved.decisions.draft_home,
            encoder:solved.decisions.encoder,placement,solved};
        let candidate=CandidateAdmission::small(&self.inputs.cfg,self.inputs.gpus,self.layout,self.inputs.swa_format,
            shape(self.inputs.sequences,self.inputs.context.maximum,self.inputs.decode_rows,self.inputs.prefill,
                self.inputs.prefix_mark_slots,admitted.solved.pool_tokens.div_ceil(64)).map_err(refusal)?).map_err(refusal)?;
        candidate.validate_solved(&admitted.solved).map_err(refusal)?;
        Ok(SolvedSmall {inputs:self.inputs,admitted,candidate})
    }
}
impl Recipe for PreparedSmall {
    fn prepare(&self,request:&Request)->Result<Contract,Refusal> {
        self.inputs.prepare_target(request,Some(&self.prototype))
    }
}

impl PreparedMini {
    pub(crate) fn new(inputs:MiniInputs, layout:GqaBmsKvLayout)->Result<Self> {
        ensure!(inputs.kv_format==format_pair(layout)?.0 && inputs.drafter.is_none()
            && inputs.dflash.is_none() && inputs.vision.is_none() && inputs.graph_reserve==0,
            "private Mini base recipe has unsupported execution facts");
        let prototype=CandidateAdmission::mini(&inputs.cfg,layout,inputs.swa_format,
            shape(inputs.sequences,inputs.context.maximum,inputs.decode_rows,inputs.prefill,
                inputs.prefix_mark_slots,1)?)?;
        Ok(Self {inputs,layout,prototype})
    }
    pub fn inputs(&self)->&MiniInputs {&self.inputs}
    pub fn prototype(&self)->&CandidateAdmission {&self.prototype}
    pub fn admit(self, request:Request)->Result<SolvedMini,Refusal> {
        let solved=crate::placement::sampled_baseline::solve_prepared(request,self.inputs.budgets.clone(),&self,
            &self.inputs.pool,"Inkling 2 Mini BMS candidate")?;
        let placement=self.inputs.execution(&solved)?;
        let admitted=AdmittedMini {draft_home:solved.decisions.draft_home,encoder:solved.decisions.encoder,placement,solved};
        let candidate=CandidateAdmission::mini(&self.inputs.cfg,self.layout,self.inputs.swa_format,
            shape(self.inputs.sequences,self.inputs.context.maximum,self.inputs.decode_rows,self.inputs.prefill,
                self.inputs.prefix_mark_slots,admitted.solved.pool_tokens.div_ceil(64)).map_err(refusal)?).map_err(refusal)?;
        candidate.validate_solved(&admitted.solved).map_err(refusal)?;
        Ok(SolvedMini {inputs:self.inputs,admitted,candidate})
    }
}
impl Recipe for PreparedMini {
    fn prepare(&self,request:&Request)->Result<Contract,Refusal> {
        self.inputs.prepare_target(request,Some(&self.prototype))
    }
}

impl SolvedSmall {
    pub fn inputs(&self)->&InklingInputs {&self.inputs}
    pub fn admitted(&self)->&AdmittedInkling {&self.admitted}
    pub fn candidate(&self)->&CandidateAdmission {&self.candidate}
    pub fn solved(&self)->&ResolvedPlan {&self.admitted.solved}
}
impl SolvedMini {
    pub fn inputs(&self)->&MiniInputs {&self.inputs}
    pub fn admitted(&self)->&AdmittedMini {&self.admitted}
    pub fn candidate(&self)->&CandidateAdmission {&self.candidate}
    pub fn solved(&self)->&ResolvedPlan {&self.admitted.solved}
}

#[cfg(test)]
pub(crate) fn test_manifest()->Result<std::sync::Arc<Value>> {
    // Both sets are actual exported header/ABI receipts from the same
    // compact pin. This CPU-test combination supplies selected roles only;
    // it is not a publication or DSO.
    let mut bms:Value=serde_json::from_str(include_str!("../../../tests/fixtures/inkling2_bms_records.json"))?;
    let base:Value=serde_json::from_str(include_str!("../../../tests/fixtures/inkling2_bms_base_records.json"))?;
    ensure!(bms["sparkinfer_revision"]==base["sparkinfer_revision"] && bms["capability"]==base["capability"],
        "test native receipts differ in provenance");
    bms["programs"].as_array_mut().context("missing BMS records")?
        .extend(base["programs"].as_array().context("missing ordinary records")?.iter().cloned());
    Ok(std::sync::Arc::new(bms))
}
