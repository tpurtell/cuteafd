//! Fail-closed checkpoint/AOT agreement, before weight or workspace admission.
use cuteafd_loader_qwen3_5::placement::families::qwen3_5::decode::DecodeCapacity;
use super::weights::DenseFormat;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::programs::{ProgramSpec, Programs};
use cuteafd_loader_qwen3_5::families::qwen3_5::Qwen35Config;

pub struct DensePrograms {
    pub kv_format: cuteafd_core::GqaRowServingLayout,
    pub prefix: &'static str,
    pub format: DenseFormat,
    pub norm_dtype: DType,
    pub scratch_bytes: usize,
    pub decode_splits: cuteafd_loader_qwen3_5::placement::families::qwen3_5::FullGqaSplits,
    pub capacity: DecodeCapacity,
    pub required_names: Vec<String>,
}

fn native(spec: &ProgramSpec) -> cuteafd_loader_qwen3_5::placement::families::qwen3_5::NativeProgram {
    cuteafd_loader_qwen3_5::placement::families::qwen3_5::NativeProgram { name: spec.name.clone(),
        geometry: spec.geometry.clone(), capacity_rows: spec.capacity_rows as u64,
        pointers: spec.pointers.clone(), scalar_kinds: spec.scalar_kinds.clone(), scratch: spec.scratch.clone() }
}

fn norm_dtype(spec: &ProgramSpec) -> Result<DType> {
    cuteafd_loader_qwen3_5::placement::families::qwen3_5::norm_dtype(&native(spec))
}

fn validate(cfg: &Qwen35Config, op: &str, rows: usize, format: cuteafd_core::GqaRowServingLayout, spec: &ProgramSpec) -> Result<()> {
    cuteafd_loader_qwen3_5::placement::families::qwen3_5::validate(cfg, op, rows, format, &native(spec))
}

fn validate_abi(op: &str, rows: usize, format: cuteafd_core::GqaRowServingLayout, spec: &ProgramSpec) -> Result<()> {
    cuteafd_loader_qwen3_5::placement::families::qwen3_5::validate_abi(op, rows, &native(spec), format)
}

impl DensePrograms {
    pub fn new(cfg: &Qwen35Config, programs: &Programs<'_>, kv_format: cuteafd_core::GqaRowServingLayout, format: DenseFormat) -> Result<Self> {
        if let Some(bms) = kv_format.bms_layout() {
            let allowed_rotated = cuteafd_loader_qwen3_5::placement::families::qwen3_5::is_public_rht128_i4mr(cfg, kv_format, 1);
            ensure!(!bms.rotated() || allowed_rotated,
                "dense Qwen rotated BMS KV layout {} is not supported yet", bms.label());
        }
        Self::new_inner(cfg, programs, kv_format, format)
    }

    #[cfg(feature = "bms-rht128-candidate")]
    pub fn new_bms_candidate(cfg: &Qwen35Config, programs: &Programs<'_>, kv_format: cuteafd_core::GqaRowServingLayout, format: DenseFormat) -> Result<Self> {
        ensure!(
            kv_format.bms_layout() != Some(cuteafd_core::GqaBmsKvLayout::I8I4mr),
            "dense Qwen rotated BMS KV layout i8:i4mr is not supported yet"
        );
        Self::new_inner(cfg, programs, kv_format, format)
    }

    fn new_inner(cfg: &Qwen35Config, programs: &Programs<'_>, kv_format: cuteafd_core::GqaRowServingLayout, format: DenseFormat) -> Result<Self> {
        // These are actual exported geometries, not aliases for Flash Next.
        let prefix = match (cfg.hidden, cfg.intermediate, cfg.heads, cfg.gdn.value_heads) {
            (4096, 12288, 16, 32) => "qwen35",
            (5120, 17408, 24, 48) => "qwen38",
            _ => anyhow::bail!("dense Qwen H{}/I{}/heads{}/GDN{} has no native BF16 export",
                cfg.hidden, cfg.intermediate, cfg.heads, cfg.gdn.value_heads),
        };
        ensure!(cfg.gdn.key_dim == 128 && cfg.gdn.value_dim == 128 && cfg.gdn.conv_kernel == 4,
            "dense Qwen exports require GDN128 and conv4");
        // Fail closed with BmsKernelsNotExported before touching any non-BMS program or weight.
        super::bms::require_programs(prefix, kv_format, |name| programs.spec(name).is_ok())?;
        let mut scratch_bytes = 0;
        let mut norm = None;
        let mut decode_splits = None;
        let mut required_names = Vec::new();
        for (op, rows) in cuteafd_loader_qwen3_5::placement::families::qwen3_5::native_program_inventory_for_kv(format.fp8(), kv_format) {
            let name = cuteafd_loader_qwen3_5::placement::families::qwen3_5::native_program_name(prefix, op, rows, kv_format, format.fp8());
            required_names.push(name.clone());
            let spec = programs.spec(&name)?;
            let native_spec = native(spec);
            cuteafd_loader_qwen3_5::placement::families::qwen3_5::validate_projection_format(op, format.fp8(), &native_spec)?;
            validate(cfg, op, rows, kv_format, spec)?;
            validate_abi(op, rows, kv_format, spec)?;
            if op == "gdn" {
                let dtype = norm_dtype(spec)?;
                ensure!(norm.as_ref().is_none_or(|previous| *previous == dtype), "decode/prefill GDN norm dtype differs");
                norm = Some(dtype);
            }
            if op == "full_gqa" {
                let splits = cuteafd_loader_qwen3_5::placement::families::qwen3_5::validate_full_gqa_splits_and_scratch(
                    cfg, rows, &native_spec)?;
                if rows == DecodeCapacity::M64.rows() {
                    decode_splits = Some(splits);
                }
            }
            for &bytes in spec.scratch.values() {
                scratch_bytes = scratch_bytes.max(usize::try_from(bytes).context("dense Qwen scratch exceeds usize")?);
            }
        }
        Ok(Self { prefix, kv_format, format, norm_dtype: norm.context("dense Qwen GDN norm ABI missing")?,
            scratch_bytes, decode_splits: decode_splits.context("dense Qwen decode full_gqa split ABI missing")?,
            capacity: DecodeCapacity::M64, required_names })
    }

    // Select the target bank once. Narrow prefill keeps its existing programs.
    pub fn for_target(mut self, cfg: &Qwen35Config, programs: &Programs<'_>, capacity: DecodeCapacity) -> Result<Self> {
        use cuteafd_loader_qwen3_5::placement::families::qwen3_5 as placement;
        if capacity == DecodeCapacity::M128 {
            let (bytes, norm) = placement::validate_wide_decode_specs(cfg, self.prefix, self.kv_format, self.format.fp8(),
                self.decode_splits, |op| {
                    self.required_names.push(op.to_owned());
                    Ok(native(programs.spec(op)?))
                })?;
            ensure!(norm == self.norm_dtype, "M128 GDN norm differs from narrow checkpoint programs");
            self.scratch_bytes = self.scratch_bytes.max(usize::try_from(bytes)?);
            self.capacity = capacity;
        }
        Ok(self)
    }

    pub fn splits_for_capacity(&self, capacity: usize) -> usize {
        if cuteafd_loader_qwen3_5::placement::families::qwen3_5::capacity_allows_decode_splits(capacity, self.capacity) {
            self.decode_splits.max_splits
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate, qwen::HybridAttention};
    use serde_json::json;

    fn cfg() -> Qwen35Config {
        Qwen35Config { hidden: 4096, intermediate: 12288, vocab: 248320, attention: vec![HybridAttention::Gdn],
            heads: 16, kv_heads: 4, head_dim: 256, gdn: GdnGeometry { key_heads: 16, value_heads: 32,
                key_dim: 128, value_dim: 128, conv_kernel: 4, output_gate: GdnOutputGate::Silu },
            rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false }
    }

    #[test]
    fn native_pointer_scalar_and_scratch_contracts_fail_before_allocation() -> Result<()> {
        let mut spec = ProgramSpec { name: "full_gqa".into(),
            pointers: ["query", "kv_cache", "positions", "page_table", "out", "scratch"]
                .map(str::to_owned).to_vec(), scalar_kinds: vec![b'i'; 3],
            scratch: [("scratch".into(), 1024)].into(), capacity_rows: 64, geometry: json!({}) };
        let bf16 = cuteafd_core::GqaRowServingLayout::Bf16;
        validate_abi("full_gqa", 64, bf16, &spec)?;
        spec.pointers.swap(0, 1);
        assert!(validate_abi("full_gqa", 64, bf16, &spec).is_err());
        spec.pointers.swap(0, 1);
        spec.scalar_kinds[1] = b'l';
        assert!(validate_abi("full_gqa", 64, bf16, &spec).is_err());
        spec.scalar_kinds[1] = b'i';
        spec.scratch.insert("scratch".into(), 1023);
        assert!(validate_abi("full_gqa", 64, bf16, &spec).is_err());
        spec.scratch.clear();
        assert!(validate_abi("full_gqa", 64, bf16, &spec).is_err());
        Ok(())
    }

    #[test]
    fn gdn_replay_layout_and_checkpoint_gate_are_an_explicit_contract() -> Result<()> {
        let cfg = cfg();
        let mut spec = ProgramSpec { name: "gdn".into(), pointers: vec![], scalar_kinds: vec![],
            scratch: Default::default(), capacity_rows: 64, geometry: json!({"hidden":4096,"max_rows":64,
                "key_heads":16,"value_heads":32,"head_dim":128,"in_width":12352,"eps":1e-6,
                "output_gate":"silu","fp8_weights":false,"norm_dtype":"torch.float32"}) };
        validate(&cfg, "gdn", 64, cuteafd_core::GqaRowServingLayout::Bf16, &spec)?;
        assert_eq!(norm_dtype(&spec)?, DType::F32);
        for (key, wrong) in [("value_heads", json!(48)), ("output_gate", json!("sigmoid")),
            ("norm_dtype", json!("torch.float16")), ("fp8_weights", json!(true)), ("in_width", json!(16480))] {
            let saved = spec.geometry[key].clone();
            spec.geometry[key] = wrong;
            assert!(validate(&cfg, "gdn", 64, cuteafd_core::GqaRowServingLayout::Bf16, &spec).is_err(), "{key}");
            spec.geometry[key] = saved;
        }
        spec.geometry = json!({"key_heads":16,"value_heads":32,"channels":8192,"replay_rows":64,
            "replay_bytes":crate::shared::qwen::GdnLayout::new(cfg.gdn)?.replay_layer_bytes});
        validate(&cfg, "gdn_commit", 0, cuteafd_core::GqaRowServingLayout::Bf16, &spec)?;
        spec.geometry["replay_bytes"] = json!(0);
        assert!(validate(&cfg, "gdn_commit", 0, cuteafd_core::GqaRowServingLayout::Bf16, &spec).is_err());
        Ok(())
    }

    #[test]
    fn native_fp8_projection_abis_preserve_scales_bf16_gates_and_prefill_threshold() -> Result<()> {
        for rows in [64, 4096] {
            for (op, pointers) in [
                ("gdn", vec!["x", "w_qkvz_fp8", "w_qkvz_scale", "w_ba", "conv_w", "a_log", "dt_bias", "norm_w",
                    "w_out_fp8", "w_out_scale", "conv_state", "state", "slots", "seq_first", "out"]),
                ("attn_projection", vec!["x", "w_in_fp8", "w_in_scale", "scratch"]),
                ("attn_o", vec!["attn", "gate", "w_o_fp8", "w_o_scale", "out", "scratch"]),
                ("ffn", vec!["x", "w_gate_up_fp8", "w_gate_up_scale", "w_down_fp8", "w_down_scale", "out", "scratch"]),
            ] {
                let mut pointers: Vec<String> = pointers.into_iter().map(str::to_owned).collect();
                if op == "gdn" {
                    if rows == 64 { pointers.push("replay".into()); }
                    pointers.push("scratch".into());
                }
                let scalars = if (op == "gdn" && rows == 64) || (op == "attn_o" && rows == 4096) { 2 } else { 1 };
                let mut spec = ProgramSpec { name: format!("{op}_fp8_m{rows}"), pointers,
                    scalar_kinds: vec![b'i'; scalars], scratch: [("scratch".into(), 1024)].into(),
                    capacity_rows: rows as u32, geometry: json!({"fp8_weights":"only"}) };
                let bf16 = cuteafd_core::GqaRowServingLayout::Bf16;
                validate_abi(op, rows, bf16, &spec)?;
                spec.pointers.swap(1, 2);
                assert!(validate_abi(op, rows, bf16, &spec).is_err(), "{op} rows={rows}: reordered native operands");
                spec.pointers.swap(1, 2);
                spec.scalar_kinds.push(b'i');
                assert!(validate_abi(op, rows, bf16, &spec).is_err(), "{op} rows={rows}: wrong threshold scalar");
            }
        }
        Ok(())
    }

    #[test]
    fn stale_attention_or_norm_geometry_is_rejected_before_loading() -> Result<()> {
        let cfg = cfg();
        let mut spec = ProgramSpec { name: "full_gqa".into(), pointers: vec![], scalar_kinds: vec![],
            scratch: Default::default(), capacity_rows: 64, geometry: json!({"max_rows":64,"heads":16,"kv_heads":4,
                "head_dim":256,"record_bytes":4096,"kv_format":"bf16","indexed":false,"page_rows":64,"max_splits":1,
                "causal":true,"empty_rows_zero":true}) };
        validate(&cfg, "full_gqa", 64, cuteafd_core::GqaRowServingLayout::Bf16, &spec)?;
        for (key, wrong) in [("heads", json!(24)), ("record_bytes", json!(2048)), ("indexed", json!(true)),
            ("empty_rows_zero", json!(false)), ("causal", json!(false)), ("max_rows", json!(32)), ("max_splits", json!(32))] {
            let saved = spec.geometry[key].clone();
            spec.geometry[key] = wrong;
            assert!(validate(&cfg, "full_gqa", 64, cuteafd_core::GqaRowServingLayout::Bf16, &spec).is_err(), "{key}");
            spec.geometry[key] = saved;
        }
        let fp8 = cuteafd_core::GqaRowServingLayout::Fp8;
        assert!(validate(&cfg, "full_gqa", 64, fp8, &spec).is_err());
        spec.geometry["record_bytes"] = json!(2080);
        spec.geometry["kv_format"] = json!("fp8");
        validate(&cfg, "full_gqa", 64, fp8, &spec)?;
        assert!(validate(&cfg, "full_gqa", 64, cuteafd_core::GqaRowServingLayout::Bf16, &spec).is_err());
        spec.geometry = json!({"hidden":4096,"eps":1e-6,"zero_centered":true});
        validate(&cfg, "norm", 0, cuteafd_core::GqaRowServingLayout::Bf16, &spec)?;
        spec.geometry["zero_centered"] = json!(false);
        assert!(validate(&cfg, "norm", 0, cuteafd_core::GqaRowServingLayout::Bf16, &spec).is_err());
        assert!(norm_dtype(&spec).is_err());
        Ok(())
    }

    #[test]
    fn bms_program_geometry_and_split_sealer_abi_validate_against_sparkinfer() -> Result<()> {
        let cfg = cfg();
        for (layout, fmt, record_bytes, header_bytes, stride, channels) in [
            (cuteafd_core::GqaRowServingLayout::I4m, "i4m", 1104usize, 1056usize, 74_880usize, 2048usize),
            (cuteafd_core::GqaRowServingLayout::I8I4m, "i8:i4m", 1632, 528, 106_560, 1024),
        ] {
            let post = ProgramSpec {
                name: format!("qwen35_attn_post{}", layout.program_suffix()),
                pointers: ["proj", "q_norm", "k_norm", "rope_positions", "kv_slots", "kv_cache",
                    "query", "gate", "staging", "staging_slots", "launch_rows"]
                    .map(str::to_owned).to_vec(),
                scalar_kinds: b"ill".to_vec(),
                scratch: Default::default(),
                capacity_rows: 4096,
                geometry: json!({
                    "hidden": 4096, "max_rows": 4096, "heads": 16, "kv_heads": 4, "head_dim": 256,
                    "in_width": 10240, "indexed": false,
                    "rope_dim": 64, "rope_theta": 1e7, "eps": 1e-6, "zero_centered": true,
                    "kv_format": fmt, "kv_cache": fmt, "record_bytes": record_bytes, "page_rows": 64,
                    "bms_version": 1, "kv_bms_page_version": 1, "block_rows": 16,
                    "header_bytes": header_bytes, "page_stride_bytes": stride,
                    "staging_channels": channels, "staging_row_bytes": channels * 2
                }),
            };
            validate(&cfg, "attn_post", 4096, layout, &post)?;
            validate_abi("attn_post", 4096, layout, &post)?;
            // Passing a non-BMS layout must reject BMS attn_post ABI even if geometry carries bms_version.
            assert!(validate_abi("attn_post", 4096, cuteafd_core::GqaRowServingLayout::Fp8, &post).is_err());

            let gqa = ProgramSpec {
                name: format!("qwen35_full_gqa{}_m64", layout.program_suffix()),
                pointers: ["query", "kv_cache", "positions", "page_table", "out", "scratch"]
                    .map(str::to_owned).to_vec(),
                scalar_kinds: b"iii".to_vec(),
                scratch: [("scratch".into(), 1024)].into(),
                capacity_rows: 64,
                geometry: json!({
                    "max_rows": 64, "heads": 16, "kv_heads": 4, "head_dim": 256,
                    "record_bytes": record_bytes, "kv_format": fmt, "indexed": false,
                    "page_rows": 64, "max_splits": 1, "causal": true, "empty_rows_zero": true,
                    "bms_version": 1, "kv_bms_page_version": 1, "block_rows": 16,
                    "header_bytes": header_bytes, "page_stride_bytes": stride
                }),
            };
            validate(&cfg, "full_gqa", 64, layout, &gqa)?;
            validate_abi("full_gqa", 64, layout, &gqa)?;

            let seal = ProgramSpec {
                name: format!("qwen35_bms_seal{}", layout.program_suffix()),
                pointers: ["staging", "kv_cache", "source_slots", "page_ids"].map(str::to_owned).to_vec(),
                scalar_kinds: b"lli".to_vec(),
                scratch: Default::default(),
                capacity_rows: 0,
                geometry: json!({
                    "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": fmt, "kv_cache": fmt,
                    "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                    "record_bytes": record_bytes, "header_bytes": header_bytes, "page_stride_bytes": stride,
                    "staging_channels": channels, "staging_row_bytes": channels * 2, "mode": "staging"
                }),
            };
            validate(&cfg, "bms_seal", 0, layout, &seal)?;
            validate_abi("bms_seal", 0, layout, &seal)?;
            assert!(validate_abi("bms_seal", 0, cuteafd_core::GqaRowServingLayout::Fp8, &seal).is_err());

            let seal_from = ProgramSpec {
                name: format!("qwen35_bms_seal_from{}", layout.program_suffix()),
                pointers: ["launch_rows", "kv_cache", "token_starts", "page_ids"].map(str::to_owned).to_vec(),
                scalar_kinds: b"li".to_vec(),
                scratch: Default::default(),
                capacity_rows: 0,
                geometry: json!({
                    "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": fmt, "kv_cache": fmt,
                    "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                    "record_bytes": record_bytes, "header_bytes": header_bytes, "page_stride_bytes": stride,
                    "staging_channels": channels, "staging_row_bytes": channels * 2, "mode": "launch_rows"
                }),
            };
            validate(&cfg, "bms_seal_from", 0, layout, &seal_from)?;
            validate_abi("bms_seal_from", 0, layout, &seal_from)?;
            assert!(validate_abi("bms_seal_from", 0, cuteafd_core::GqaRowServingLayout::Fp8, &seal_from).is_err());
        }
        Ok(())
    }

    #[test]
    fn rht128_i4mr_dense_abi_enforces_single_split_v_signs_and_reused_base_sealer() -> Result<()> {
        let cfg = cfg();
        let i4mr = cuteafd_core::GqaRowServingLayout::I4mr;
        let post = ProgramSpec {
            name: "qwen35_attn_post_kv_i4mr".into(),
            pointers: ["proj", "q_norm", "k_norm", "rope_positions", "kv_slots", "kv_cache",
                "query", "gate", "staging", "staging_slots", "launch_rows", "k_signs", "v_signs"]
                .map(str::to_owned).to_vec(),
            scalar_kinds: b"ill".to_vec(),
            scratch: Default::default(),
            capacity_rows: 4096,
            geometry: json!({
                "hidden": 4096, "max_rows": 4096, "heads": 16, "kv_heads": 4, "head_dim": 256,
                "in_width": 10240, "indexed": false,
                "rope_dim": 64, "rope_theta": 1e7, "eps": 1e-6, "zero_centered": true,
                "kv_format": "i4mr", "kv_cache": "i4mr", "record_bytes": 1104, "page_rows": 64,
                "bms_version": 1, "kv_bms_page_version": 1, "block_rows": 16,
                "header_bytes": 1056, "page_stride_bytes": 74_880,
                "staging_channels": 2048, "staging_row_bytes": 4096,
                "rht_layout_version": 1, "base_layout": "i4m"
            }),
        };
        validate(&cfg, "attn_post", 4096, i4mr, &post)?;
        validate_abi("attn_post", 4096, i4mr, &post)?;
        assert!(validate(&cfg, "attn_post", 4096, cuteafd_core::GqaRowServingLayout::I8I4mr, &post).is_err());

        let gqa = ProgramSpec {
            name: "qwen35_full_gqa_kv_i4mr_m64".into(),
            pointers: ["query", "kv_cache", "positions", "page_table", "out", "scratch", "v_signs"]
                .map(str::to_owned).to_vec(),
            scalar_kinds: b"iii".to_vec(),
            scratch: [("scratch".into(), 1_052_672)].into(),
            capacity_rows: 64,
            geometry: json!({
                "max_rows": 64, "heads": 16, "kv_heads": 4, "head_dim": 256,
                "record_bytes": 1104, "kv_format": "i4mr", "indexed": false,
                "page_rows": 64, "max_splits": 1, "split_chunk": 0, "per_row_splits": false,
                "causal": true, "empty_rows_zero": true,
                "bms_version": 1, "kv_bms_page_version": 1, "block_rows": 16,
                "header_bytes": 1056, "page_stride_bytes": 74_880,
                "rht_layout_version": 1, "base_layout": "i4m"
            }),
        };
        validate(&cfg, "full_gqa", 64, i4mr, &gqa)?;
        validate_abi("full_gqa", 64, i4mr, &gqa)?;

        // Dense rotated i4mr MUST enforce max_splits == 1 (refuses multi-split!).
        let mut multi_split = gqa.clone();
        multi_split.geometry["max_splits"] = json!(8);
        multi_split.geometry["split_chunk"] = json!(512);
        multi_split.geometry["per_row_splits"] = json!(true);
        assert!(validate(&cfg, "full_gqa", 64, i4mr, &multi_split).is_err());

        // Missing v_signs or zero scratch fails closed.
        let mut no_v = gqa.clone();
        no_v.pointers.pop();
        assert!(validate_abi("full_gqa", 64, i4mr, &no_v).is_err());
        let mut zero_scratch = gqa;
        zero_scratch.scratch.clear();
        assert!(validate_abi("full_gqa", 64, i4mr, &zero_scratch).is_err());

        // Reused base i4m sealers validate when layout == I4mr.
        let seal = ProgramSpec {
            name: "qwen35_bms_seal_kv_i4m".into(),
            pointers: ["staging", "kv_cache", "source_slots", "page_ids"].map(str::to_owned).to_vec(),
            scalar_kinds: b"lli".to_vec(),
            scratch: Default::default(),
            capacity_rows: 64,
            geometry: json!({
                "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": "i4m", "kv_cache": "i4m",
                "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                "record_bytes": 1104, "header_bytes": 1056, "page_stride_bytes": 74_880,
                "staging_channels": 2048, "staging_row_bytes": 4096, "mode": "staging"
            }),
        };
        validate(&cfg, "bms_seal", 0, i4mr, &seal)?;
        validate_abi("bms_seal", 0, i4mr, &seal)?;
        assert!(validate(&cfg, "bms_seal", 0, cuteafd_core::GqaRowServingLayout::I8I4mr, &seal).is_err());
        Ok(())
    }
}
