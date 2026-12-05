//! Price header- and package-bound owners in a private Qwen4-MoE whole-engine study.
use anyhow::{Context, Result};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::{Model, ProgramKit, Shape},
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
    let [snapshot, manifest, inputs] = args.as_slice() else {
        anyhow::bail!("usage: qwen4_moe_study SNAPSHOT UNION_PROGRAMS_JSON INPUTS")
    };
    let model = Model::open(snapshot)?;
    let inputs: Vec<Inputs> = serde_json::from_slice(&std::fs::read(inputs)?).context("study inputs")?;
    let kit = ProgramKit::beside(manifest).context("no union ProgramKit beside PROGRAMS.json")?;
    let (expert, core) = kit.open(inputs.iter().any(|i| i.shape.sparks > 0))?;
    for item in inputs {
        let study = model.study(&item.shape, item.budgets, &expert, &core)?;
        serde_json::to_writer(std::io::stdout().lock(), &study)?;
        println!();
    }
    Ok(())
}
