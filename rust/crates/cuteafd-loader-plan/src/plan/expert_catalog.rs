//! Generic family-parameterized expert catalog dispatch and draft filtering (Layer 1C).
use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::{is_v41_exl3, read_v41_exl3_catalog}, families::deepseek_v41::v41_catalog::read_official_v41_catalog, families::deepseek_v41::v41_catalog::MissingBundledDspark, families::deepseek_v41::v41_catalog::OfficialV41Catalog};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use crate::{plan::family::Family, plan::spec::DraftOwnership, plan::spec::SpeculatorSpec, plan::Component};
use anyhow::{ensure, Context, Result};
use std::path::Path;

pub fn read_expert_catalog_view_with_families(
    view: &CheckpointView,
    families: &[&'static dyn Family],
) -> Result<OfficialV41Catalog> {
    let (checkpoint, validation) = Checkpoint::open_view_with_header_validation(view)?;
    expert_catalog_from_checkpoint_with_families(&checkpoint, &validation, families)
}

pub fn read_expert_catalog_with_families_snapshot(
    snapshot: &Path,
    families: &[&'static dyn Family],
) -> Result<OfficialV41Catalog> {
    let config = CheckpointView::select_config(snapshot, CoreView::Original)?;
    read_expert_catalog_with_families(snapshot, &config, None, families)
}

pub fn expert_catalog_from_checkpoint_with_families(
    checkpoint: &Checkpoint,
    validation: &Result<(), String>,
    families: &[&'static dyn Family],
) -> Result<OfficialV41Catalog> {
    if checkpoint.config["quantization_config"]["quant_method"] == "exl3"
        || cuteafd_loader_placement::plan::checkpoint::header_policy::detect_family_id(&checkpoint.config)
            .is_some_and(cuteafd_loader_placement::plan::checkpoint::header_policy::is_ling_family)
    {
        validation.as_ref().map_err(|error| anyhow::anyhow!("{error}"))?;
        ensure!(
            checkpoint.missing_shards.is_empty(),
            "expert catalog needs readable shards: {:?}",
            checkpoint.missing_shards
        );
    }
    let mut catalog = read_expert_catalog_with_families(
        &checkpoint.snapshot,
        &checkpoint.config,
        Some(checkpoint),
        families,
    )?;
    if let Some(view) = &checkpoint.view {
        catalog.set_selected_source(view.clone());
    }
    Ok(catalog)
}

pub fn read_expert_catalog_with_families(
    snapshot: &Path,
    config: &serde_json::Value,
    checkpoint: Option<&Checkpoint>,
    families: &[&'static dyn Family],
) -> Result<OfficialV41Catalog> {
    // Check explicit non-fallback families first (matching original precedence before
    // V4.1's generic `text_config` fallback and the trailing model_type match).
    for family in families {
        if matches!(family.id(), "deepseek_v41" | "deepseek_v4" | "glm5" | "mimo_v2") {
            continue;
        }
        if family.matches_expert_catalog_config(config) {
            if let Some(res) = family.read_expert_catalog(snapshot, config, checkpoint) {
                return res;
            }
        }
    }
    if config.get("model_type").and_then(serde_json::Value::as_str) == Some("bailing_moe_v3_vl") {
        use cuteafd_loader_placement::plan::checkpoint::header_policy::{
            ling_model, LingModel, LING33_DRAFTER,
        };
        match ling_model(config) {
            Some(LingModel::Flash33) => {
                if checkpoint.is_some_and(|cp| cp.view.as_ref().is_some_and(|v| v.fitq2().is_some()))
                    || cuteafd_loader_io::formats::fitq2::detected(config)
                {
                    anyhow::bail!(
                        "Ling-3.3-flash FITQ 2.0 checkpoints use their own FITQ catalog rather than the generic Spark expert catalog"
                    );
                }
                anyhow::bail!(
                    "Ling-3.3-flash has no generic Spark expert catalog reader in this family set"
                );
            }
            Some(LingModel::Drafter33) => anyhow::bail!("{LING33_DRAFTER}"),
            None => {
                anyhow::bail!("Ling-3.2-flash is no longer supported; serve inclusionAI/Ling-3.3-flash");
            }
        }
    }
    if config.get("text_config").is_some() {
        return match checkpoint.filter(|_| is_v41_exl3(config)) {
            Some(checkpoint) => read_v41_exl3_catalog(checkpoint),
            None => read_official_v41_catalog(snapshot),
        };
    }
    for family in families {
        if !matches!(family.id(), "deepseek_v4" | "glm5" | "mimo_v2") {
            continue;
        }
        if family.matches_expert_catalog_config(config) {
            if let Some(res) = family.read_expert_catalog(snapshot, config, checkpoint) {
                return res;
            }
        }
    }
    let other = config.get("model_type").and_then(serde_json::Value::as_str);
    anyhow::bail!(
        "the Spark expert service does not know model_type {other:?}; add a family          reader next to read_deepseek_v4_expert_catalog that maps its routed expert          tensors onto the six-region W1,W3,W2,S1,S3,S2 staging plan"
    )
}

pub fn bundled_dspark_ownership_with_family(
    catalog: &OfficialV41Catalog,
    family: &dyn Family,
    requested: bool,
) -> Result<DraftOwnership> {
    if !requested {
        return Ok(DraftOwnership::None);
    }
    let checkpoint = catalog.inventory()?;
    bundled_dspark_ownership_with_inventory(catalog, &checkpoint, family, requested)
}

pub fn bundled_dspark_ownership_with_inventory(
    catalog: &OfficialV41Catalog,
    checkpoint: &Checkpoint,
    family: &dyn Family,
    requested: bool,
) -> Result<DraftOwnership> {
    if !requested {
        return Ok(DraftOwnership::None);
    }
    let model = family.open(checkpoint)?;
    let bundled = matches!(
        model.spec().speculator,
        Some(SpeculatorSpec::BundledDspark { .. } | SpeculatorSpec::Dspark { .. })
    ) && catalog.has_tensor_matching(|name| {
        family
            .classify(model.spec(), name)
            .is_some_and(|role| role.component == Component::Speculator)
    });
    if !bundled {
        return Err(MissingBundledDspark.into());
    }
    Ok(DraftOwnership::BundledDspark)
}

pub fn select_catalog_draft_with_family(
    catalog: &mut OfficialV41Catalog,
    family: &dyn Family,
    ownership: DraftOwnership,
) -> Result<()> {
    catalog.clear_exl3_arena_cache();
    if ownership.uses_checkpoint() {
        return Ok(());
    }
    let checkpoint = catalog.inventory()?;
    select_catalog_draft_with_inventory(catalog, &checkpoint, family, ownership)
}

pub fn select_catalog_draft_with_inventory(
    catalog: &mut OfficialV41Catalog,
    checkpoint: &Checkpoint,
    family: &dyn Family,
    ownership: DraftOwnership,
) -> Result<()> {
    catalog.clear_exl3_arena_cache();
    if ownership.uses_checkpoint() {
        return Ok(());
    }
    let model = family.open(checkpoint)?;
    catalog.retain_non_draft(|name| {
        family
            .classify(model.spec(), name)
            .is_none_or(|role| ownership.includes(role.component))
    })
}

/// Validate every hosted routed operand against `family` and derive one qualified
/// Spark storage recipe without inspecting any installed package tree.
pub fn checkpoint_spark_recipe_with_family(
    checkpoint: &Checkpoint,
    family: &dyn Family,
    world: usize,
    layers: &[usize],
) -> Result<cuteafd_loader_placement::plan::experts_core::SparkRecipe> {
    checkpoint_spark_recipe_impl_with_family(checkpoint, family, world, layers, false)
}

/// Header validation for Ergo's private, source-locked native registry only.
pub fn checkpoint_ergo_native_recipe_with_family(
    checkpoint: &Checkpoint,
    family: &dyn Family,
    world: usize,
    layers: &[usize],
) -> Result<cuteafd_loader_placement::plan::experts_core::SparkRecipe> {
    checkpoint_spark_recipe_impl_with_family(checkpoint, family, world, layers, true)
}

fn checkpoint_spark_recipe_impl_with_family(
    checkpoint: &Checkpoint,
    family: &dyn Family,
    world: usize,
    layers: &[usize],
    ergo_native: bool,
) -> Result<cuteafd_loader_placement::plan::experts_core::SparkRecipe> {
    use cuteafd_loader_placement::{plan::experts_core::spark_recipe, plan::experts_core::spark_serving_recipe, plan::experts_core::SparkRecipe};
    ensure!(!ergo_native || family.id() == "ergo", "native Ergo recipe requires an Ergo checkpoint");
    let model = family.open(checkpoint)?;
    let intermediate = model.spec().moe.as_ref().context("Spark admission: checkpoint has no routed experts")?.intermediate;
    ensure!(!layers.is_empty() && layers.windows(2).all(|pair| pair[0] < pair[1]),
        "Spark admission: hosted layers must be nonempty, sorted and unique");
    let mut spec_layers = Vec::with_capacity(layers.len());
    for &layer in layers {
        let spec_layer = family
            .spark_layer_to_spec_layer(model.spec(), layer)
            .with_context(|| format!("Spark admission: hosted layer {layer} is not a routed target layer"))?;
        ensure!(
            model.spec().layers.get(spec_layer).is_some_and(|spec| spec.ffn == crate::plan::spec::FfnKind::Moe),
            "Spark admission: hosted layer {layer} is not a routed target layer"
        );
        spec_layers.push(spec_layer);
    }
    spec_layers.sort_unstable();
    let modelopt = cuteafd_loader_placement::formats::modelopt::ModelOpt::read(&checkpoint.snapshot, &checkpoint.config)?;
    let required = crate::plan::files::required_tensors_for_family(
        family,
        checkpoint,
        crate::plan::files::ReadRole::Spark { rank: 0, world },
    )?
        .into_iter().filter(|name| family.classify(model.spec(), name)
            .and_then(|role| role.layer).is_some_and(|layer| spec_layers.binary_search(&layer).is_ok()))
        .collect::<std::collections::BTreeSet<_>>();
    for (&spark_layer, &spec_layer) in layers.iter().zip(&spec_layers) {
        ensure!(required.iter().any(|name| family.classify(model.spec(), name)
            .and_then(|role| role.layer) == Some(spec_layer)),
            "Spark admission: hosted layer {spark_layer} (block {spec_layer}) has no routed expert headers");
    }
    let tensors = checkpoint.tensors.iter().filter(|tensor| required.contains(&tensor.meta.name))
        .cloned().collect::<Vec<_>>();
    let present = tensors.iter().map(|tensor| tensor.meta.name.as_str()).collect::<std::collections::BTreeSet<_>>();
    for name in &required {
        ensure!(present.contains(name.as_str()), "Spark admission: missing routed expert tensor header {name}");
    }
    let groups = cuteafd_loader_placement::plan::format::group_by_stem(&tensors);
    ensure!(!groups.is_empty(), "Spark admission: missing routed expert tensor headers");
    let mut selected: Option<(String, SparkRecipe)> = None;
    for (stem, members) in groups {
        let member = members.values().next().context("Spark admission: empty routed operand")?;
        let role = family.classify(model.spec(), &member.meta.name)
            .context("Spark admission: routed operand lost its family role")?;
        let mut operand = cuteafd_loader_placement::plan::format::detect(&members)?;
        if let Some(modelopt) = &modelopt {
            modelopt.check(&stem, &operand).map_err(anyhow::Error::msg)
                .with_context(|| format!("Spark admission tensor {stem}"))?;
        }
        model.accepts(&role, &stem, &mut operand).map_err(anyhow::Error::msg)
            .with_context(|| format!("Spark admission tensor {stem}"))?;
        let contract = model.experts(&operand)
            .with_context(|| format!("Spark admission tensor {stem}: no package for {}", operand.label()))?;
        let recipe = if ergo_native {
            let supported = if operand.is_mxfp4(32) {
                contract.package == "ergo:mxfp4" && cuteafd_loader_placement::family_options::NativeSparkFormat::Mxfp4.supports(world)
            } else {
                operand.exl3_routed() == Some((4, cuteafd_loader_io::Exl3Codebook::Mul1))
                    && contract.package == "ergo:exl3-k45-mul1"
                    && cuteafd_loader_placement::family_options::NativeSparkFormat::Exl3.supports(world)
            };
            ensure!(supported, "Ergo native Spark registry has no exact checkpoint program for {} TP{world}", contract.package);
            spark_recipe(&contract.package, intermediate, world)
        } else {
            spark_serving_recipe(&contract.package, intermediate, world)
        }.with_context(|| format!("Spark admission tensor {stem}"))?;
        ensure!(selected.as_ref().is_none_or(|(previous_pkg, previous)| {
            previous.same_ownership(&recipe)
                && (!previous_pkg.contains(":exl3-") || previous_pkg == &contract.package)
        }), "Spark admission tensor {stem}: routed formats require conflicting Spark recipes");
        selected = Some((contract.package, recipe));
    }
    selected.map(|(_, recipe)| recipe).context("Spark admission: missing routed expert storage recipe")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::family::{ConfigError, Family, FamilyModel, Hint, RuntimeStatus};
    use crate::plan::spec::{ModelSpec, TensorRole};
    use cuteafd_loader_placement::plan::checkpoint::header_policy::{ling_model, LingModel, LING33_DRAFTER};
    use serde_json::{json, Value};

    struct Ling33FitqPassThrough;

    impl Family for Ling33FitqPassThrough {
        fn id(&self) -> &'static str {
            "ling33"
        }
        fn runtime(&self) -> RuntimeStatus {
            RuntimeStatus::Planned
        }
        fn detect(&self, _: &Checkpoint) -> bool {
            false
        }
        fn open(&self, _: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            Err(ConfigError("stub".into()))
        }
        fn classify(&self, _: &ModelSpec, _: &str) -> Option<TensorRole> {
            None
        }
        fn component_hint(&self, _: Component) -> Option<Hint> {
            None
        }
        fn matches_expert_catalog_config(&self, config: &Value) -> bool {
            ling_model(config) == Some(LingModel::Flash33)
        }
        fn read_expert_catalog(
            &self,
            _: &Path,
            _: &Value,
            _: Option<&Checkpoint>,
        ) -> Option<Result<OfficialV41Catalog>> {
            None
        }
    }

    static LING33_STUB: Ling33FitqPassThrough = Ling33FitqPassThrough;

    #[test]
    fn bailing_moe_v3_vl_catalog_distinguishes_ling33_from_retired_ling32_and_guards_v41_fallback() {
        let missing = Path::new("/nonexistent/ling-catalog-test");
        let ling32 = json!({
            "model_type": "bailing_moe_v3_vl",
            "text_config": {"model_type": "bailing_hybrid"}
        });
        let ling33_fitq = json!({
            "model_type": "bailing_moe_v3_vl",
            "text_config": {"model_type": "bailing_hybrid", "index_compress_ratio": 4},
            "quantization_config": {"quant_method": "fitq"}
        });
        let ling33_plain = json!({
            "model_type": "bailing_moe_v3_vl",
            "text_config": {"model_type": "bailing_hybrid", "index_compress_ratio": 4}
        });
        let ling33_drafter = json!({
            "model_type": "bailing_moe_v3_vl",
            "dspark_config": {},
            "text_config": {"model_type": "bailing_hybrid", "index_compress_ratio": 4}
        });
        let v41 = json!({
            "model_type": "deepseek_v41",
            "text_config": {}
        });

        let err32 = read_expert_catalog_with_families(missing, &ling32, None, &[&LING33_STUB])
            .unwrap_err()
            .to_string();
        assert!(
            err32.contains("Ling-3.2-flash is no longer supported"),
            "unexpected Ling-3.2 error: {err32}"
        );

        let err33_fitq = read_expert_catalog_with_families(missing, &ling33_fitq, None, &[&LING33_STUB])
            .unwrap_err()
            .to_string();
        assert!(
            err33_fitq.contains("Ling-3.3-flash FITQ 2.0") && !err33_fitq.contains("Ling-3.2-flash"),
            "Ling-3.3 FITQ mislabeled: {err33_fitq}"
        );

        let err33_plain = read_expert_catalog_with_families(missing, &ling33_plain, None, &[&LING33_STUB])
            .unwrap_err()
            .to_string();
        assert!(
            err33_plain.contains("Ling-3.3-flash")
                && err33_plain.contains("generic Spark expert catalog")
                && !err33_plain.contains("Ling-3.2-flash"),
            "Ling-3.3 generic request mislabeled: {err33_plain}"
        );

        let err_drafter = read_expert_catalog_with_families(missing, &ling33_drafter, None, &[])
            .unwrap_err()
            .to_string();
        assert_eq!(err_drafter, LING33_DRAFTER);

        // Non-bailing `text_config` still reaches both DeepSeek V4.1 fallback paths:
        // 1) Official reader (`checkpoint == None`) returns a real V4.1 catalog.
        let v41_dir = tempfile::tempdir().unwrap();
        cuteafd_loader_placement::plan::testing::write_v41_snapshot(v41_dir.path());
        let catalog = read_expert_catalog_with_families(v41_dir.path(), &v41, None, &[])
            .expect("official V4.1 fallback must open a valid V4.1 snapshot");
        assert_eq!(catalog.engram_row_bytes().unwrap(), 264);

        // 2) EXL3 reader (`is_v41_exl3 && checkpoint.is_some()`) reaches `read_v41_exl3_catalog`.
        let v41_exl3 = json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "text_config": {},
            "quantization_config": {"quant_method": "exl3"}
        });
        let cp = Checkpoint {
            view: None,
            snapshot: missing.to_path_buf(),
            config: v41_exl3.clone(),
            quantize_config: None,
            weight_map: std::collections::BTreeMap::new(),
            tensors: Vec::new(),
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        let err_v41_exl3 = format!(
            "{:#}",
            read_expert_catalog_with_families(missing, &v41_exl3, Some(&cp), &[]).unwrap_err()
        );
        assert!(
            err_v41_exl3.contains("a V4.1 EXL3 catalog needs a selected checkpoint view"),
            "V4.1 EXL3 fallback did not reach read_v41_exl3_catalog: {err_v41_exl3}"
        );
    }
}
