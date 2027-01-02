//! Stage A for local V4.1 EXL3. Admission consumes only predicted JSON.
//! The installed resolver sees these same bytes only after an executable solve.
use super::{
    expert_aot::{self, Bundle, Demand},
    PlanArgs, PlanOptions,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    coordinator_programs::{v41_aot_rows, v41_live_rows},
    Exl3RowPolicy,
};
use cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41;
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
use cuteafd_loader_plan::plan::{self, Family, PlanInput};
use std::{
    env, fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

pub(super) struct Prediction {
    _root: tempfile::TempDir,
    bytes: Vec<u8>,
}

impl Prediction {
    pub(super) fn finish(
        self,
        destination: &Path,
        original: &mut PlanOptions,
    ) -> Result<expert_aot::Workspace> {
        let workspace = expert_aot::resolve(&self.bytes, original)?;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(&self.bytes)?;
        file.persist_noclobber(destination)?;
        Ok(workspace)
    }
}

fn capacities(tp: usize, unit: u32) -> Result<Vec<u32>> {
    // Exact decode uses the same ladder. Its widest automatic replay fits
    // inside the minimum live prefill extent, including on a single RTX.
    let rows = match tp {
        1 => v41_aot_rows(unit),
        2 => v41_live_rows(unit),
        _ => None,
    }
    .context("invalid V4.1 expert layout")?;
    let policy = Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::DEEPSEEK_V41);
    Ok(policy.capacities(rows as usize)?)
}

pub(super) fn predict(
    args: &PlanArgs,
    input: &PlanInput,
    options: &mut PlanOptions,
) -> Result<Prediction> {
    ensure!(
        env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() != Some("1".as_ref()),
        "offline planning requires --expert-aot-bundle with the saved prediction"
    );
    ensure!(args.spark_ranks.unwrap_or(args.available_sparks) == 0 && args.speculator == "off"
        && options.fitq_prefill == fitq_prefill::Request::Exact && options.fitq_decode == fitq_decode::Request::EXACT,
        "expert discovery currently requires local RTX, speculator off and exact EXL3 prefill and decode");
    ensure!(
        cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::is_v41_exl3(
            &input.checkpoint().config
        ),
        "expert discovery currently requires V4.1 EXL3"
    );
    let catalog = input.expert_catalog()?;
    let experts = catalog.exl3().context("missing V4.1 EXL3 expert headers")?;
    let geometry = catalog.routed_experts().geometry()?;
    ensure!(
        geometry == cuteafd_core::ExpertGeometry::DEEPSEEK_V41 && !experts.codebook().is_fitq(),
        "expected native V4.1 EXL3 geometry"
    );
    let family = geometry.family().context("missing expert geometry")?;
    let mut report = plan::empty_report(input, options)?;
    let layout = options
        .layout
        .as_mut()
        .context("expert discovery requires layout planning")?;
    let tp = layout.rtx_bytes.len();
    let unit = plan::layout::resolve_prefill(
        input,
        &mut report,
        &mut layout.clone(),
        0,
        DEEPSEEK_V41.prefill_limits(),
    )?
    .unit_rows;
    let ladder = capacities(tp, unit.try_into()?)?;
    let profile = format!("rtx-tp{tp}");
    let mut recipe = vec![
        "--geometry".into(),
        family.into(),
        "--profile".into(),
        profile.clone(),
        "--capacities".into(),
        ladder
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","),
        "--codebook".into(),
        experts.codebook().marker().into(),
        "--bits".into(),
    ];
    recipe.extend(experts.decoder_tiers().iter().map(ToString::to_string));
    let root = expert_aot::private_view(layout)?;
    let output = root.path().join("prediction");
    let tools = Path::new("/opt/cuteafd/python/tools/aot");
    let status = Command::new(env::var_os("PYTHON").unwrap_or_else(|| "python3".into()))
        .current_dir(tools)
        .arg(tools.join("package_exl3_aot.py"))
        .args([
            "build",
            "--role",
            "coordinator",
            "--metadata-only",
            "--installed-prediction",
            "--output",
        ])
        .arg(&output)
        .args(&recipe)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("NVIDIA_VISIBLE_DEVICES", "void")
        .stdout(Stdio::null())
        .status()?;
    ensure!(status.success(), "EXL3 prediction failed ({status})");
    let metadata: serde_json::Value =
        serde_json::from_slice(&fs::read(output.join("exl3.metadata.json"))?)?;
    let package = root
        .path()
        .join("share/exl3")
        .join(experts.package_name(family));
    for capacity in ladder {
        let name = format!("{profile}/m{capacity}");
        let prediction = metadata
            .get(&name)
            .with_context(|| format!("missing Stage A prediction for {name}"))?;
        let dir = package.join(name);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(prediction)?)?;
    }
    let bytes = serde_json::to_vec(&Bundle {
        schema: 1,
        packages: vec![Demand {
            family: "exl3".into(),
            metadata,
            options: recipe,
        }],
    })?;
    Ok(Prediction { _root: root, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_ladder_tracks_tp_and_prefill_buckets() {
        for tp in [1, 2] {
            assert_eq!(capacities(tp, 80).unwrap(), [1, 16, 80, 128, 256]);
            assert!(capacities(tp, 4097).is_err());
        }
        assert_eq!(capacities(1, 2048).unwrap().last(), Some(&4096));
        assert_eq!(capacities(2, 2048).unwrap().last(), Some(&2048));
        assert!(capacities(0, 256).is_err());
    }
}
