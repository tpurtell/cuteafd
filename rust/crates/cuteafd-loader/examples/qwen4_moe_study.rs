//! Price header- and package-bound owners in a private Qwen4-MoE whole-engine study.
use anyhow::{Context, Result};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::{CorePrograms, ExpertPrograms, Model, Shape},
    planner::Budget,
};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Inputs {
    shape: Shape,
    budgets: Vec<Budget>,
}
fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [snapshot, expert_index, expert_root, role_root, core_abi, core_census, core_sm120, inputs] = args.as_slice()
    else {
        anyhow::bail!("usage: qwen4_moe_study SNAPSHOT EXPERT_INDEX EXPERT_ROOT EXPERT_ROLE_ROOT CORE_ABI CORE_CENSUS CORE_SM120 INPUTS")
    };
    let model = Model::open(snapshot)?;
    let core = CorePrograms::open(core_abi, core_census, core_sm120)?;
    let inputs: Vec<Inputs> = serde_json::from_slice(&std::fs::read(inputs)?).context("study inputs")?;
    let expert = ExpertPrograms::open(expert_index, expert_root, role_root, inputs.iter().any(|i| i.shape.sparks > 0))?;
    for item in inputs {
        let study = model.study(&item.shape, item.budgets, &expert, &core)?;
        serde_json::to_writer(std::io::stdout().lock(), &study)?;
        println!();
    }
    Ok(())
}
