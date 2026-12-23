//! The optional prediction layer is a whole, independently retired RTX weight set.
//! It shares the target embedding and vocabulary projection, never its expert bank.
use super::*;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide, exl3_storage::FITQ_Q4K6, fitq2::Kind,
};
use cuteafd_loader_placement::formats::fitq2::{
    Fitq2RoutedPrograms, PhysicalPart, fitq2_routed_tiers, plan_dense_projection,
    plan_routed_layer_staging_abi,
};
use cuteafd_loader_placement::plan::checkpoint::usize_field;

impl<'a> DenseRank<'a> {
    /// Prepare the single non-mHC MLA drafter for load_dense. Explicit opt-in
    /// only. This does not admit a serving topology or select an executor.
    pub fn mtp(view: &'a CheckpointView, order: ExpertTileOrder) -> Result<Self> {
        let config = view.config()?;
        let cfg = GlmNextConfig::from_hf(&config)?;
        let text = config.get("text_config").unwrap_or(&config);
        ensure!(
            usize_field(text, "num_nextn_predict_layers")? == 1,
            "GLM Flash FITQ requires one MTP layer"
        );
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        ensure!(
            !bf16_head(view),
            "{HEAD}: the GLM Flash FITQ MTP drafter needs a head it can run encoded, not one in BF16"
        );
        let root = format!("model.language_model.layers.{}", cfg.layers);
        let prefix = format!("{root}.");
        let h = cfg.hidden;
        let m = cfg.moe_intermediate;
        let mut expected = BTreeMap::from([
            ("eh_proj.weight", [h, 2 * h]),
            ("self_attn.q_a_proj.weight", [cfg.q_lora_rank, h]),
            ("self_attn.kv_a_proj_with_mqa.weight", [cfg.kv_lora_rank, h]),
            (
                "self_attn.q_b_proj.weight",
                [cfg.heads * cfg.qk_nope_dim, cfg.q_lora_rank],
            ),
            ("self_attn.o_proj.weight", [h, cfg.heads * cfg.v_head_dim]),
            ("mlp.shared_experts.gate_proj.weight", [m, h]),
            ("mlp.shared_experts.up_proj.weight", [m, h]),
            ("mlp.shared_experts.down_proj.weight", [h, m]),
        ]);
        let mut native_eh = false;
        let mut projections = Vec::new();
        let mut remaining = BTreeMap::new();
        for (name, record) in &manifest.records {
            let Some(leaf) = name.strip_prefix(&prefix) else {
                continue;
            };
            ensure!(
                record.layer == cfg.layers as i64,
                "{name}: invalid MTP layer index"
            );
            if matches!(record.kind, Kind::Signs) {
                continue;
            }
            if leaf.starts_with("mlp.experts.") {
                ensure!(
                    matches!(record.kind, Kind::Linear { .. }),
                    "{name}: expected quantized MTP expert"
                );
                continue;
            }
            if let Some(shape) = expected.remove(leaf) {
                if leaf == "eh_proj.weight" && record.kind == Kind::Exact {
                    ensure!(
                        record.parts["data"].dtype == DType::Bf16 && record.shape == shape,
                        "{name}: expected BF16 {shape:?}"
                    );
                    native_eh = true;
                } else {
                    let plan =
                        plan_dense_projection(manifest, name, TrellisSide::Output, 0, 1, None)?;
                    ensure!(
                        plan.marker as usize == FITQ_Q4K6 && plan.global_shape == shape,
                        "{name}: expected fq6 {shape:?}"
                    );
                    projections.push(plan);
                    continue;
                }
            }
            ensure!(
                record.kind == Kind::Exact,
                "{name}: unexpected MTP projection"
            );
            let part = PhysicalPart::from_record(record, "data")?;
            remaining.insert(
                name.clone(),
                ExactTensorStaging {
                    record_name: name.clone(),
                    layer: record.layer,
                    role: record.role.clone(),
                    dtype: record.parts["data"].dtype.clone(),
                    shape: record.shape.clone(),
                    part,
                },
            );
        }
        if let Some(leaf) = expected.keys().next() {
            anyhow::bail!("missing MTP projection {prefix}{leaf}");
        }
        let mut packed = Vec::new();
        let absorption = prepare_mla(&cfg, &config, &root, 0, 1, &mut remaining, &mut packed)?;
        let exact_leaves = [
            "enorm.weight",
            "hnorm.weight",
            "shared_head.norm.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "mlp.gate.weight",
            "mlp.gate.e_score_correction_bias",
        ];
        for leaf in exact_leaves {
            let name = format!("{prefix}{leaf}");
            let t = remaining
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            let (dtype, shape) = match leaf {
                "mlp.gate.weight" => (DType::Bf16, vec![cfg.experts, h]),
                "mlp.gate.e_score_correction_bias" => (DType::F32, vec![cfg.experts]),
                _ => (DType::Bf16, vec![h]),
            };
            ensure!(
                t.dtype == dtype && t.shape == shape,
                "{name}: expected {dtype:?} {shape:?}"
            );
        }
        ensure!(
            remaining.len() == exact_leaves.len() + usize::from(native_eh),
            "unexpected GLM Flash MTP exact tensors"
        );
        let routed_prefix = format!("{root}.mlp");
        let expert_prefix = format!("{routed_prefix}.experts.");
        let codes = manifest
            .records
            .iter()
            .filter(|(name, _)| name.starts_with(&expert_prefix))
            .filter_map(|(_, record)| match record.kind {
                Kind::Linear { marker, .. } => Some(marker as usize),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        let pair = fitq2_routed_tiers(&codes).and_then(|tiers| {
            cuteafd_ffi::FITQ_ROUTED_PAIRS
                .iter()
                .copied()
                .find(|pair| pair.as_slice() == tiers.as_slice())
                .with_context(|| format!("no exported FITQ pair decodes MTP codes {codes:?}"))
        });
        let programs =
            Fitq2RoutedPrograms::resolve(pair, [(routed_prefix.clone(), &codes)], true)
                .and_then(|programs| programs.for_family("glm5_flash"))
                .context("GLM Flash FITQ MTP draft experts")?;
        let routed = plan_routed_layer_staging_abi(
            view,
            &routed_prefix,
            1,
            0,
            1,
            0,
            false,
            false,
            order,
            programs.abi(),
        )?;
        ensure!(
            routed.gated
                && routed.hidden == h
                && routed.experts == cfg.experts
                && routed.global_intermediate == m
                && routed.abi == programs.abi(),
            "invalid GLM Flash FITQ MTP expert geometry or ABI"
        );
        routed.verify_accounting()?;
        Self::assemble(
            view,
            "glmf/fitq2/mtp".into(),
            projections,
            remaining.into_values().collect(),
            Vec::new(),
            packed,
            vec![absorption],
            Some(routed),
        )
    }
}
