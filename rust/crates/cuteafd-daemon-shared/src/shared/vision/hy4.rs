//! Header-native Hy4-flash ViT on the generic still tower: biased patch-16
//! raster embedding, scale-factor learned positions, separate biased Q/K/V,
//! exact GELU, RMSNorm + conv merger and checkpoint newline rows.
use super::*;
use anyhow::Context;
use cuteafd_ffi::vision::{TowerExtension, TowerNorm, TowerProjector};
use cuteafd_loader_io::media::vision_contracts::hy4_flash::{VisionContract, MAX_MERGED_ROWS, POSITION_EDGE};

/// `geometry_reserved` bit 0 on Hy4-flash ABI v4: native `#1619` packed `fq6` vision GEMMs
/// (162-bit per-matrix mask in `merger_extra[1..=3]`).
const HY4_FITQ2_FQ6: u32 = 1;

impl TowerSpec {
    fn hy4_tower(
        snapshot: &Path,
        max_output_rows: usize,
        family: cuteafd_loader_io::media::ImageFamily,
        contract: VisionContract,
        packed: cuteafd_loader_io::media::vision_contracts::hy4_flash::PackedVision,
        catalog: BTreeMap<String, (PathBuf, cuteafd_loader_io::SafetensorsTensorMetadata)>,
        fitq_sources: Option<Arc<super::ling_fitq::Sources>>,
    ) -> anyhow::Result<Self> {
        let mut reads = Vec::with_capacity(packed.tensors.len());
        for tensor in &packed.tensors {
            let (path, metadata) = catalog.get(&tensor.metadata.name).context("Hy4 tower catalog changed")?;
            reads.push(TensorRead { path: path.clone(), metadata: metadata.clone(),
                destination: usize::try_from(tensor.destination)?, transform: ReadTransform::Direct });
        }
        let at = |name: &str| packed.offset(name);
        let (h, o, m) = (contract.hidden as u32, contract.output as u32, contract.merger_hidden as u32);
        let extension = TowerExtension {
            block_norm_kind: 1,
            activation: 1,
            block_norm_epsilon: contract.eps,
            attention_width: h,
            temporal_patch: 1,
            pixel_layout: 1,
            temporal_input: 0,
            rotary_kind: 0,
            passthrough_dims: (contract.hidden / contract.heads) as u32,
            absolute_kind: 2,
            position_height: POSITION_EDGE as u32,
            position_width: POSITION_EDGE as u32,
            interpolation: 2,
            absolute_position: at("vit.embeddings.position_embedding.weight")?,
            final_norm: TowerNorm { kind: 2, epsilon: contract.eps, weight: at("vit.perceive.norm.weight")?, bias: NO_VISION_OFFSET },
            spatial_merge: 2,
            projection_order: 3,
            projectors: [TowerProjector {
                kind: 1, activation: 1, input_width: 4 * h, hidden_width: m, output_width: o,
                fc1: at("vit.perceive.proj.0.weight")?, fc1_bias: at("vit.perceive.proj.0.bias")?,
                fc2: at("vit.perceive.proj.2.weight")?, fc2_bias: at("vit.perceive.proj.2.bias")?,
                ..Default::default()
            }, Default::default()],
            ..Default::default()
        };
        let mut merger_extra = [NO_VISION_OFFSET; 8];
        merger_extra[0] = at("vit.perceive.image_newline")?;
        let mut geometry_reserved = 0u32;
        if let Some(sources) = fitq_sources.as_deref() {
            let native_fq6 = sources.native_fq6_names();
            if !native_fq6.is_empty() {
                anyhow::ensure!(
                    family == cuteafd_loader_io::media::ImageFamily::Hy4Flash,
                    "native fq6 vision is only supported on Hy4-flash"
                );
                let mut mask = [0u64; 3];
                for name in &native_fq6 {
                    let bit = VisionContract::native_fq6_bit_index(name).with_context(|| {
                        format!("{name}: not an eligible Hy4-flash native fq6 vision GEMM")
                    })?;
                    mask[bit / 64] |= 1u64 << (bit % 64);
                }
                geometry_reserved |= HY4_FITQ2_FQ6;
                merger_extra[1] = mask[0];
                merger_extra[2] = mask[1];
                merger_extra[3] = mask[2];
            }
        }
        let mut native = VisionSpec {
            abi_version: 4,
            max_tokens: u32::try_from(max_output_rows)?,
            output_width: o,
            weight_bytes: packed.arena_bytes,
            patch: at("vit.embeddings.patch_embedding.weight")?,
            patch_bias: at("vit.embeddings.patch_embedding.bias")?,
            hidden: h,
            heads: contract.heads as u32,
            kv_heads: contract.heads as u32,
            head_dim: (contract.hidden / contract.heads) as u32,
            intermediate: contract.intermediate as u32,
            patch_size: 16,
            merger_width: 4 * h,
            norm_eps: contract.eps,
            geometry_reserved,
            pos_embed: NO_VISION_OFFSET,
            inv_freq: NO_VISION_OFFSET,
            merger_norm: NO_VISION_OFFSET,
            merger_norm_bias: NO_VISION_OFFSET,
            merger_fc1: NO_VISION_OFFSET,
            merger_fc1_bias: NO_VISION_OFFSET,
            merger_fc2: NO_VISION_OFFSET,
            merger_fc2_bias: NO_VISION_OFFSET,
            merger_extra,
            tower: Some(extension),
            ..Default::default()
        }.with_depth(contract.layers);
        for layer in 0..contract.layers {
            let field = |suffix: &str| at(&format!("vit.layers.{layer}.{suffix}"));
            // Q/K/V weights and biases are adjacent (checked by the pack); the
            // native tower projects them separately from these base offsets.
            native.blocks[layer] = VisionBlock {
                qkv: field("self_attn.q_proj.weight")?,
                qkv_bias: field("self_attn.q_proj.bias")?,
                proj: field("self_attn.o_proj.weight")?,
                proj_bias: field("self_attn.o_proj.bias")?,
                gate_up: field("mlp.dense_h_to_4h.weight")?,
                gate_up_bias: field("mlp.dense_h_to_4h.bias")?,
                down: field("mlp.dense_4h_to_h.weight")?,
                down_bias: field("mlp.dense_4h_to_h.bias")?,
                norm1: field("input_layernorm.weight")?,
                norm2: field("post_attention_layernorm.weight")?,
                key0_bias: NO_VISION_OFFSET,
                window: 0,
                column_order: 0,
            };
            native.norm1_bias[layer] = field("input_layernorm.bias")?;
            native.norm2_bias[layer] = field("post_attention_layernorm.bias")?;
            native.q_norm[layer] = NO_VISION_OFFSET;
            native.k_norm[layer] = NO_VISION_OFFSET;
        }
        let _ = snapshot;
        let mut spec = Self::from_parts(native, reads)?.with_family(family);
        spec.ling_fitq = fitq_sources;
        Ok(spec)
    }

    pub fn hy4_flash_view(
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        max_output_rows: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=MAX_MERGED_ROWS).contains(&max_output_rows),
            "Hy4-flash vision merged capacity must be 1..={MAX_MERGED_ROWS}"
        );
        let cfg = view.config()?;
        let contract = VisionContract::from_config(&cfg)?;
        let (fitq_sources, catalog, packed) = if let Some(manifest) = view
            .fitq2()
            .filter(|m| m.records.iter().any(|(name, rec)| {
                VisionContract::is_tensor(name)
                    && rec.kind != cuteafd_loader_io::formats::fitq2::Kind::Signs
            }))
        {
            let (sources, catalog) = super::ling_fitq::Sources::open_from_manifest(
                view.snapshot(),
                manifest,
                4304,
                VisionContract::is_tensor,
                VisionContract::is_native_fq6_matrix,
                VisionContract::expected_native_fq6_rot_in,
            )?;
            anyhow::ensure!(
                sources.mount_bytes == 0,
                "Hy4-flash FITQ 2.0 vision must keep weights quantized (no BF16 decode cache)"
            );
            let native_fq6 = sources.native_fq6_names();
            let packed = contract
                .pack_with_native_fq6(catalog.values().map(|(_, metadata)| metadata), &native_fq6)?;
            ((!sources.is_empty()).then(|| Arc::new(sources)), catalog, packed)
        } else {
            let catalog = tower_catalog(view.snapshot(), "vit.")?;
            let packed = contract.pack(catalog.values().map(|(_, metadata)| metadata))?;
            (None, catalog, packed)
        };
        Self::hy4_tower(
            view.snapshot(),
            max_output_rows,
            cuteafd_loader_io::media::ImageFamily::Hy4Flash,
            contract,
            packed,
            catalog,
            fitq_sources,
        )
    }

    pub fn hy4_flash(snapshot: &Path, max_output_rows: usize) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=MAX_MERGED_ROWS).contains(&max_output_rows),
            "Hy4-flash vision merged capacity must be 1..={MAX_MERGED_ROWS}");
        let cfg = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        if cuteafd_loader_io::formats::fitq2::detected(&cfg) {
            let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
                snapshot,
                cuteafd_loader_placement::plan::checkpoint::CoreView::Original,
            )?;
            return Self::hy4_flash_view(&view, max_output_rows);
        }
        let contract = VisionContract::from_config(&cfg)?;
        let catalog = tower_catalog(snapshot, "vit.")?;
        let packed = contract.pack(catalog.values().map(|(_, metadata)| metadata))?;
        Self::hy4_tower(
            snapshot,
            max_output_rows,
            cuteafd_loader_io::media::ImageFamily::Hy4Flash,
            contract,
            packed,
            catalog,
            None,
        )
    }

    pub fn hy4(snapshot: &Path, max_output_rows: usize) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=MAX_MERGED_ROWS).contains(&max_output_rows),
            "Hy4 vision merged capacity must be 1..={MAX_MERGED_ROWS}");
        let cfg = cuteafd_loader_io::read_json_file(&snapshot.join("config.json"))?;
        let contract = cuteafd_loader_io::media::vision_contracts::hy4::vision_contract(&cfg)?;
        let catalog = tower_catalog(snapshot, "vit.")?;
        let packed = cuteafd_loader_io::media::vision_contracts::hy4::pack(
            &contract,
            catalog.values().map(|(_, metadata)| metadata),
        )?;
        Self::hy4_tower(
            snapshot,
            max_output_rows,
            cuteafd_loader_io::media::ImageFamily::Hy4,
            contract,
            packed,
            catalog,
            None,
        )
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::Write;

    /// Header-only Hy4 snapshot: real config, synthetic sparse `vit.*` shard.
    pub fn snapshot() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let cfg: serde_json::Value = serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/hy4_flash/fixtures/vision_config.json")).unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let contract = VisionContract::from_config(&cfg).unwrap();
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        for (name, shape) in contract.tensor_shapes() {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(name, serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}));
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(dir.path().join("vit.safetensors")).unwrap();
        f.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&bytes).unwrap();
        f.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() { map.insert(name.clone(), "vit.safetensors".into()); }
        map.insert("model.layers.0.unread.weight".into(), "absent-lm.safetensors".into());
        std::fs::write(dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap()).unwrap();
        dir
    }

    #[test]
    fn hy4_headers_build_a_valid_generic_tower_without_lm_reads() {
        let dir = snapshot();
        let spec = TowerSpec::from_snapshot(dir.path(), MAX_MERGED_ROWS).unwrap();
        assert_eq!(spec.image_family(), cuteafd_loader_io::media::ImageFamily::Hy4Flash);
        assert_eq!(spec.reads.len(), 441);
        assert!(spec.reads.iter().all(|r| r.destination % 256 == 0 && r.transform == ReadTransform::Direct));
        let tower = spec.native.tower.unwrap();
        assert_eq!((tower.absolute_kind, tower.projection_order, spec.native.head_dim), (2, 3, 72));
        assert_ne!(spec.native.merger_extra[0], NO_VISION_OFFSET);
        assert_eq!(spec.row_markers(), 1);
        assert!(TowerSpec::hy4_flash(dir.path(), MAX_MERGED_ROWS + 1).is_err());
        let mut wrong = spec.native.clone();
        wrong.tower.as_mut().unwrap().projection_order = 1;
        assert!(wrong.tower.unwrap().validate(&wrong).is_err());
        let mut missing = spec.native.clone();
        missing.merger_extra[0] = NO_VISION_OFFSET;
        assert!(missing.tower.unwrap().validate(&missing).is_err());
        assert_ne!(spec.encoder_id("r", 120), spec.encoder_id("r", 121));
    }

    #[test]
    fn native_fq6_hy4_flash_descriptor_mask_mount_and_push_parity() -> anyhow::Result<()> {
        use crate::shared::vision::push::Contribution;
        use cuteafd_loader_io::formats::fitq2::fixture::{
            linear_extents, linear_record, signs_record, write_package, PartSpec,
        };
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, fq6_vision_suh_offset, fq6_vision_tiles_bytes,
            stage_fq6_tiles_into, unpack_signs_f16_range_into, Forms, Manifest, INDEX, MANIFEST,
        };
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};

        // 1. Full 441-tensor Hy4.1-flash FITQ 2.0 `--vision fq6` package (162 packed fq6 + 279 exact BF16).
        let cfg_raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/hy4_flash/fixtures/vision_config.json"
        ))?;
        let mut cfg = cfg_raw.clone();
        cfg["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "version": "2.0.3",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        let contract = VisionContract::from_config(&cfg)?;
        let mut records = Vec::<(String, i64, (serde_json::Value, Vec<PartSpec>))>::new();
        for (name, shape) in contract.tensor_shapes() {
            let record = match shape[..] {
                [n, k] if VisionContract::is_native_fq6_matrix(&name) => {
                    let rot_in = VisionContract::expected_native_fq6_rot_in(&name).unwrap();
                    let sign = format!("VISION.in.{name}");
                    let (srec, mut sparts) = signs_record(k, rot_in, 1);
                    sparts[0].3.clear();
                    records.push((sign.clone(), -1, (srec, sparts)));
                    let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                    rec["role"] = serde_json::json!("vision");
                    (rec, parts)
                }
                _ => (
                    serde_json::json!({"kind":"exact","dtype":"BF16","role":"vision","shape":shape}),
                    vec![PartSpec("data", "BF16", shape, Vec::new())],
                ),
            };
            records.push((name, -1, record));
        }
        let full_dir = tempfile::tempdir()?;
        write_package(full_dir.path(), cfg.clone(), records, |_| {});

        let view = CheckpointView::select(full_dir.path(), CoreView::Original)?;
        let from_view = TowerSpec::from_view(&view, MAX_MERGED_ROWS)?;
        let from_snap = TowerSpec::from_snapshot(full_dir.path(), MAX_MERGED_ROWS)?;
        let bf16_dir = snapshot();
        let bf16_spec = TowerSpec::from_snapshot(bf16_dir.path(), MAX_MERGED_ROWS)?;

        assert_eq!(from_view.native.geometry_reserved, HY4_FITQ2_FQ6);
        assert!(from_view.has_native_fq6());
        assert!(!bf16_spec.has_native_fq6());
        assert_eq!(from_view.native.merger_extra[1], u64::MAX);
        assert_eq!(from_view.native.merger_extra[2], u64::MAX);
        assert_eq!(from_view.native.merger_extra[3], (1u64 << 34) - 1);
        assert_eq!(from_view.decoded_host_bytes(false), 0);
        assert_eq!(from_view.reads.len(), 441);
        assert_eq!(from_view.native.weight_bytes, from_snap.native.weight_bytes);
        assert_eq!(
            from_view.encoder_id("rev-1619", 121),
            from_snap.encoder_id("rev-1619", 121)
        );
        assert_ne!(
            from_view.encoder_id("rev-1619", 120),
            bf16_spec.encoder_id("rev-1619", 120),
            "encoder_id must distinguish native fq6 from BF16"
        );
        // Exact packed arena size (~0.42 GB) matches StillTowerInventory and saves ~488 MiB vs BF16.
        let ckpt = Checkpoint::open_view(&view)?;
        let inv = StillTowerInventory::from_checkpoint(&ckpt, MAX_MERGED_ROWS)?;
        assert_eq!(from_view.native.weight_bytes, inv.arena.bytes() as u64);
        assert_eq!(inv.decoded_host_bytes, 0);
        assert_eq!(bf16_spec.native.weight_bytes - from_view.native.weight_bytes, 512_199_936);

        // Fail-closed validation on invalid masks / flags.
        let mut bad_high_bits = from_view.native.clone();
        bad_high_bits.merger_extra[3] |= 1u64 << 34;
        assert!(bad_high_bits.tower.unwrap().validate(&bad_high_bits).is_err());
        let mut zero_mask = from_view.native.clone();
        zero_mask.merger_extra[1] = 0;
        zero_mask.merger_extra[2] = 0;
        zero_mask.merger_extra[3] = 0;
        assert!(zero_mask.tower.unwrap().validate(&zero_mask).is_err());
        let mut bad_flag = from_view.native.clone();
        bad_flag.geometry_reserved = 3;
        assert!(bad_flag.tower.unwrap().validate(&bad_flag).is_err());

        // 2. Real byte-for-byte mount (`stream_weights`) == SparkNest push (`Contribution::prepare` + replay)
        //    == reference `[staged tiles || f32 s_row || pad256 || f16 suh || pad256]` across all 3 Hy4-flash
        //    shapes: q_proj [1152,1152,r128], dense_h_to_4h [4304,1152,r128], dense_4h_to_h [1152,4304,r16].
        let mini = tempfile::tempdir()?;
        let cases = [
            ("vit.layers.0.self_attn.q_proj.weight", 1152usize, 1152usize, 128usize, 11u32),
            ("vit.layers.0.mlp.dense_h_to_4h.weight", 4304, 1152, 128, 29),
            ("vit.layers.0.mlp.dense_4h_to_h.weight", 1152, 4304, 16, 47),
        ];
        let mut mini_records = Vec::new();
        let mut raw_parts = BTreeMap::new();
        for &(name, rows, cols, rot_in, seed) in &cases {
            let sign_name = format!("VISION.in.{name}");
            let (srec, sparts) = signs_record(cols, rot_in, seed);
            let (mut lrec, lparts) = linear_record("fq6", [rows, cols], [rot_in, 1], &sign_name, seed + 1);
            lrec["role"] = serde_json::json!("vision");
            let raw_streams = lparts.iter().find(|p| p.0 == "streams").unwrap().3.clone();
            let raw_s_row = lparts.iter().find(|p| p.0 == "s_row").unwrap().3.clone();
            let raw_sign_bits = sparts[0].3.clone();
            raw_parts.insert(name, (rows, cols, raw_streams, raw_s_row, raw_sign_bits));
            mini_records.push((sign_name, -1i64, (srec, sparts)));
            mini_records.push((name.to_owned(), -1, (lrec, lparts)));
        }
        write_package(mini.path(), cfg.clone(), mini_records, |_| {});
        let manifest = Manifest::read(
            mini.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(mini.path().join(MANIFEST))?,
            &std::fs::read(mini.path().join(INDEX))?,
            None,
        )?;
        let (source, catalog) = super::ling_fitq::Sources::open_from_manifest(
            mini.path(),
            &manifest,
            4304,
            VisionContract::is_tensor,
            VisionContract::is_native_fq6_matrix,
            VisionContract::expected_native_fq6_rot_in,
        )?;
        assert_eq!(source.mount_bytes, 0);

        let mut reads = Vec::new();
        let mut expected = Vec::new();
        for &(name, rows, cols, _, _) in &cases {
            let (path, meta) = catalog.get(name).unwrap().clone();
            let region = fq6_vision_region_bytes(cols, rows)?;
            let tiles_len = fq6_vision_tiles_bytes(cols, rows)?;
            let suh_off = fq6_vision_suh_offset(cols, rows)?;
            assert_eq!(meta.byte_length as usize, region);
            let (_, _, raw_streams, raw_s_row, raw_sign_bits) = &raw_parts[name];
            let dst = expected.len();
            expected.resize(dst + region, 0);
            stage_fq6_tiles_into(raw_streams, &mut expected[dst..dst + tiles_len])?;
            expected[dst + tiles_len..dst + tiles_len + rows * 4].copy_from_slice(raw_s_row);
            unpack_signs_f16_range_into(
                raw_sign_bits,
                cols,
                0..cols,
                &mut expected[dst + suh_off..dst + suh_off + cols * 2],
            )?;
            reads.push(TensorRead { path, metadata: meta, destination: dst, transform: ReadTransform::Direct });
        }
        let mut spec = TowerSpec::from_parts(
            VisionSpec { weight_bytes: expected.len() as u64, ..Default::default() },
            reads,
        )?;
        spec.ling_fitq = Some(Arc::new(source));

        let mut mounted = vec![0xA5u8; expected.len()];
        spec.stream_weights(256 * 1024, |offset, bytes| {
            let start = offset as usize;
            mounted[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        assert_eq!(mounted, expected, "mounted Hy4-flash native fq6 regions differ from reference layout");

        // SparkNest push replay parity over 0xA5-poisoned device buffer.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let alloc = crate::shared::memory::DeviceAllocation::new(
            &library,
            expected.len(),
            crate::shared::memory::TEST,
        )?;
        library.copy_h2d(alloc.buffer, &vec![0xA5u8; expected.len()])?;
        let records = Contribution::prepare(
            0,
            Some((&spec, alloc.buffer.ptr as usize)),
            None,
            None,
            None,
        )?
        .records();
        let layout = crate::shared::experts::rtx::dense::RankLayout::new(
            records.operands,
            records.steps,
            0,
        )?
        .with_media(&records.media)?;
        assert_eq!(spec.push_host_staging()?, layout.host_staging);
        crate::shared::experts::rtx::dense::testing::replay(device, layout, mini.path(), 1, 0)?;
        let mut pushed = vec![0x5Au8; expected.len()];
        library.copy_d2h_quiescent(&mut pushed, alloc.buffer)?;
        assert_eq!(pushed, expected, "pushed Hy4-flash native fq6 regions differ from reference layout");
        assert_eq!(pushed, mounted, "pushed Hy4-flash native fq6 regions differ from mounted bytes");

        // 3. Fail-closed on rot_in mismatch (e.g. dense_4h_to_h with rot_in=128 or q_proj with rot_in=16)
        //    and non-finite s_row.
        let bad_rot = tempfile::tempdir()?;
        let (srec, sparts) = signs_record(1152, 16, 5);
        let (mut lrec, lparts) = linear_record("fq6", [1152, 1152], [16, 1], "VISION.in.q", 6);
        lrec["role"] = serde_json::json!("vision");
        write_package(
            bad_rot.path(),
            cfg.clone(),
            vec![
                ("VISION.in.q", -1, (srec, sparts)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (lrec, lparts)),
            ],
            |_| {},
        );
        let bad_manifest = Manifest::read(
            bad_rot.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(bad_rot.path().join(MANIFEST))?,
            &std::fs::read(bad_rot.path().join(INDEX))?,
            None,
        )?;
        let err = super::ling_fitq::Sources::open_from_manifest(
            bad_rot.path(),
            &bad_manifest,
            4304,
            VisionContract::is_tensor,
            VisionContract::is_native_fq6_matrix,
            VisionContract::expected_native_fq6_rot_in,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("expected rot_in=128, got rot_in=16"), "{err}");

        let nan_dir = tempfile::tempdir()?;
        let (srec, sparts) = signs_record(1152, 128, 7);
        let (mut lrec, mut lparts) = linear_record("fq6", [1152, 1152], [128, 1], "VISION.in.q", 8);
        lrec["role"] = serde_json::json!("vision");
        let s_row = lparts.iter_mut().find(|p| p.0 == "s_row").unwrap();
        s_row.3[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        write_package(
            nan_dir.path(),
            cfg,
            vec![
                ("VISION.in.q", -1, (srec, sparts)),
                ("vit.layers.0.self_attn.q_proj.weight", -1, (lrec, lparts)),
            ],
            |_| {},
        );
        let nan_manifest = Manifest::read(
            nan_dir.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(nan_dir.path().join(MANIFEST))?,
            &std::fs::read(nan_dir.path().join(INDEX))?,
            None,
        )?;
        let (nan_source, nan_catalog) = super::ling_fitq::Sources::open_from_manifest(
            nan_dir.path(),
            &nan_manifest,
            4304,
            VisionContract::is_tensor,
            VisionContract::is_native_fq6_matrix,
            VisionContract::expected_native_fq6_rot_in,
        )?;
        let (path, meta) = nan_catalog.get("vit.layers.0.self_attn.q_proj.weight").unwrap().clone();
        let region = meta.byte_length as usize;
        let mut nan_spec = TowerSpec::from_parts(
            VisionSpec { weight_bytes: region as u64, ..Default::default() },
            vec![TensorRead { path, metadata: meta, destination: 0, transform: ReadTransform::Direct }],
        )?;
        nan_spec.ling_fitq = Some(Arc::new(nan_source));
        let mount_err = nan_spec.stream_weights(256 * 1024, |_, _| Ok(())).unwrap_err().to_string();
        assert!(mount_err.contains("non-finite"), "{mount_err}");
        Ok(())
    }

    /// OCR #5571 Finding #1: Mixed BF16/fq6 fixture through `TowerSpec::from_view`, asserting
    /// literal non-uniform mask bits in `merger_extra[1..=3]` (spanning all 6 per-layer slots and
    /// both 64-bit word boundaries) plus exact per-matrix Q/K/V/O/MLP offsets so any swapped Q/K
    /// bit or wrong per-matrix offset fails immediately.
    #[test]
    fn native_fq6_hy4_flash_mixed_mask_bits_and_exact_qkv_offsets() -> anyhow::Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_extents, signs_record, write_package, PartSpec};
        use cuteafd_loader_io::formats::fitq2::fq6_vision_region_bytes;
        use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};

        let cfg_raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/hy4_flash/fixtures/vision_config.json"
        ))?;
        let mut cfg = cfg_raw.clone();
        cfg["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "version": "2.0.3",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        let contract = VisionContract::from_config(&cfg)?;

        // Asymmetric mixed subset covering all 6 per-layer slots, both 64-bit boundaries,
        // and the highest valid bit (bit 161):
        // - Layer  0: q_proj (bit   0), v_proj (bit   2), dense_4h_to_h (bit   5)  [K stays BF16]
        // - Layer  1: k_proj (bit   7), o_proj (bit   9), dense_h_to_4h (bit  10)  [Q, V stay BF16]
        // - Layer 10: o_proj (bit  63 = word0 bit 63), dense_h_to_4h (bit 64 = word1 bit 0)
        // - Layer 21: k_proj (bit 127 = word1 bit 63), v_proj (bit 128 = word2 bit 0) [Q stays BF16]
        // - Layer 26: dense_4h_to_h (bit 161 = word2 bit 33)
        let fq6_set: BTreeSet<&str> = BTreeSet::from([
            "vit.layers.0.self_attn.q_proj.weight",
            "vit.layers.0.self_attn.v_proj.weight",
            "vit.layers.0.mlp.dense_4h_to_h.weight",
            "vit.layers.1.self_attn.k_proj.weight",
            "vit.layers.1.self_attn.o_proj.weight",
            "vit.layers.1.mlp.dense_h_to_4h.weight",
            "vit.layers.10.self_attn.o_proj.weight",
            "vit.layers.10.mlp.dense_h_to_4h.weight",
            "vit.layers.21.self_attn.k_proj.weight",
            "vit.layers.21.self_attn.v_proj.weight",
            "vit.layers.26.mlp.dense_4h_to_h.weight",
        ]);
        let mut records = Vec::<(String, i64, (serde_json::Value, Vec<PartSpec>))>::new();
        for (name, shape) in contract.tensor_shapes() {
            let record = match shape[..] {
                [n, k] if fq6_set.contains(name.as_str()) => {
                    let rot_in = VisionContract::expected_native_fq6_rot_in(&name).unwrap();
                    let sign = format!("VISION.in.{name}");
                    let (srec, mut sparts) = signs_record(k, rot_in, 1);
                    sparts[0].3.clear();
                    records.push((sign.clone(), -1, (srec, sparts)));
                    let (mut rec, parts) = linear_extents("fq6", [n, k], [rot_in, 1], &sign);
                    rec["role"] = serde_json::json!("vision");
                    (rec, parts)
                }
                _ => (
                    serde_json::json!({"kind":"exact","dtype":"BF16","role":"vision","shape":shape}),
                    vec![PartSpec("data", "BF16", shape, Vec::new())],
                ),
            };
            records.push((name, -1, record));
        }
        let dir = tempfile::tempdir()?;
        write_package(dir.path(), cfg, records, |_| {});

        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let spec = TowerSpec::from_view(&view, MAX_MERGED_ROWS)?;
        let ckpt = Checkpoint::open_view(&view)?;
        let inv = StillTowerInventory::from_checkpoint(&ckpt, MAX_MERGED_ROWS)?;

        assert_eq!(spec.native.geometry_reserved, HY4_FITQ2_FQ6);
        assert!(spec.has_native_fq6());
        assert_eq!(spec.decoded_host_bytes(false), 0);
        assert_eq!(inv.decoded_host_bytes, 0);
        assert_eq!(spec.native.weight_bytes, inv.arena.bytes() as u64);

        // Literal expected mask bits across all 3 words (no helper reuse!):
        // word 0 = (1<<0)|(1<<2)|(1<<5)|(1<<7)|(1<<9)|(1<<10)|(1<<63) = 0x8000_0000_0000_06A5
        // word 1 = (1<<0)|(1<<63)                                      = 0x8000_0000_0000_0001
        // word 2 = (1<<0)|(1<<33)                                      = 0x0000_0002_0000_0001
        assert_eq!(spec.native.merger_extra[1], 0x8000_0000_0000_06A5);
        assert_eq!(spec.native.merger_extra[2], 0x8000_0000_0000_0001);
        assert_eq!(spec.native.merger_extra[3], 0x0000_0002_0000_0001);
        spec.native.tower.unwrap().validate(&spec.native)?;

        let read_off = |name: &str| -> u64 {
            spec.reads
                .iter()
                .find(|r| r.metadata.name == name)
                .unwrap_or_else(|| panic!("missing read {name}"))
                .destination as u64
        };
        let fq6_hh = fq6_vision_region_bytes(1152, 1152)? as u64;
        let bf16_hh = (1152 * 1152 * 2) as u64;
        let fq6_hi = fq6_vision_region_bytes(1152, 4304)? as u64;
        let bf16_hi = (4304 * 1152 * 2) as u64;
        let fq6_ih = fq6_vision_region_bytes(4304, 1152)? as u64;
        let bf16_ih = (1152 * 4304 * 2) as u64;
        assert_ne!(fq6_hh, bf16_hh);
        assert_ne!(fq6_hi, bf16_hi);
        assert_ne!(fq6_ih, bf16_ih);

        // Layer 0: Q=fq6, K=BF16, V=fq6, O=BF16, fc1=BF16, fc2=fq6.
        let b0 = &spec.native.blocks[0];
        let q0 = read_off("vit.layers.0.self_attn.q_proj.weight");
        let k0 = read_off("vit.layers.0.self_attn.k_proj.weight");
        let v0 = read_off("vit.layers.0.self_attn.v_proj.weight");
        assert_eq!(q0, b0.qkv);
        assert_eq!(k0, q0 + fq6_hh, "layer 0 K must follow fq6 Q");
        assert_eq!(v0, k0 + bf16_hh, "layer 0 V must follow BF16 K");
        assert_eq!(b0.qkv_bias, v0 + fq6_hh, "layer 0 q_bias must follow fq6 V");
        assert_eq!(b0.proj_bias, b0.proj + bf16_hh, "layer 0 O is BF16");
        assert_eq!(b0.gate_up_bias, b0.gate_up + bf16_hi, "layer 0 fc1 is BF16");
        assert_eq!(b0.down_bias, b0.down + fq6_ih, "layer 0 fc2 is fq6");

        // Layer 1: Q=BF16, K=fq6, V=BF16, O=fq6, fc1=fq6, fc2=BF16.
        let b1 = &spec.native.blocks[1];
        let q1 = read_off("vit.layers.1.self_attn.q_proj.weight");
        let k1 = read_off("vit.layers.1.self_attn.k_proj.weight");
        let v1 = read_off("vit.layers.1.self_attn.v_proj.weight");
        assert_eq!(q1, b1.qkv);
        assert_eq!(k1, q1 + bf16_hh, "layer 1 K must follow BF16 Q");
        assert_eq!(v1, k1 + fq6_hh, "layer 1 V must follow fq6 K");
        assert_eq!(b1.qkv_bias, v1 + bf16_hh, "layer 1 q_bias must follow BF16 V");
        assert_eq!(b1.proj_bias, b1.proj + fq6_hh, "layer 1 O is fq6");
        assert_eq!(b1.gate_up_bias, b1.gate_up + fq6_hi, "layer 1 fc1 is fq6");
        assert_eq!(b1.down_bias, b1.down + bf16_ih, "layer 1 fc2 is BF16");

        // Layer 2: all BF16.
        let b2 = &spec.native.blocks[2];
        assert_eq!(read_off("vit.layers.2.self_attn.k_proj.weight"), b2.qkv + bf16_hh);
        assert_eq!(read_off("vit.layers.2.self_attn.v_proj.weight"), b2.qkv + 2 * bf16_hh);
        assert_eq!(b2.qkv_bias, b2.qkv + 3 * bf16_hh);

        // Layer 10 (word 0/1 boundary): O=fq6 (bit 63), fc1=fq6 (bit 64).
        let b10 = &spec.native.blocks[10];
        assert_eq!(b10.proj_bias, b10.proj + fq6_hh);
        assert_eq!(b10.gate_up_bias, b10.gate_up + fq6_hi);
        assert_eq!(b10.down_bias, b10.down + bf16_ih);

        // Layer 21 (word 1/2 boundary): Q=BF16, K=fq6 (bit 127), V=fq6 (bit 128).
        let b21 = &spec.native.blocks[21];
        let q21 = read_off("vit.layers.21.self_attn.q_proj.weight");
        let k21 = read_off("vit.layers.21.self_attn.k_proj.weight");
        let v21 = read_off("vit.layers.21.self_attn.v_proj.weight");
        assert_eq!(q21, b21.qkv);
        assert_eq!(k21, q21 + bf16_hh, "layer 21 K must follow BF16 Q");
        assert_eq!(v21, k21 + fq6_hh, "layer 21 V must follow fq6 K");
        assert_eq!(b21.qkv_bias, v21 + fq6_hh, "layer 21 q_bias must follow fq6 V");

        // Layer 26 (highest bit 161): fc2=fq6.
        let b26 = &spec.native.blocks[26];
        assert_eq!(b26.down_bias, b26.down + fq6_ih);

        // Mixed encoder_id differs from plain BF16.
        let bf16_dir = snapshot();
        let bf16_spec = TowerSpec::from_snapshot(bf16_dir.path(), MAX_MERGED_ROWS)?;
        assert_ne!(spec.encoder_id("rev-1619", 120), bf16_spec.encoder_id("rev-1619", 120));
        Ok(())
    }

    /// Host-only (no CUDA): the native validator admits the real Hy4 spec.
    #[test]
    #[ignore = "requires VISION_SNAPSHOT and VISION_LIBRARY (no CUDA initialization)"]
    fn hy4_native_validator_admits_the_real_tower() {
        let snapshot = std::path::PathBuf::from(std::env::var("VISION_SNAPSHOT").unwrap());
        let library = std::path::PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let spec = TowerSpec::hy4_flash(&snapshot, MAX_MERGED_ROWS).unwrap();
        let ledger = NativeVision::required(&library, &spec.native).unwrap();
        assert_eq!(ledger.weights, spec.native.weight_bytes);
        println!("hy4 tower ledger {ledger:?}");
    }

    fn read_f32(path: &Path) -> Vec<f32> {
        std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    fn bf16(bits: u16) -> f32 { f32::from_bits(u32::from(bits) << 16) }
    /// (cosine, max-abs, relative L2) of engine rows against the oracle stage.
    fn compare(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
        assert_eq!(actual.len(), expected.len(), "stage extent differs");
        let (mut dot, mut aa, mut ee, mut diff, mut worst) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&a, &e) in actual.iter().zip(expected) {
            let (a, e) = (f64::from(a), f64::from(e));
            dot += a * e; aa += a * a; ee += e * e; diff += (a - e) * (a - e);
            worst = worst.max((a - e).abs());
        }
        (dot / (aa.sqrt() * ee.sqrt()).max(f64::MIN_POSITIVE), worst, (diff / ee.max(f64::MIN_POSITIVE)).sqrt())
    }

    /// Hardware (coordinator dev container): the real `vit.*` tower against the
    /// independent serving-mode oracle, per stage, per fixture, single and batched.
    /// `HY4_VISION_GOLDEN` holds `vision/<fixture>/{rgb.u8,meta.json,stage_*.f32}`;
    /// writes `HY4_VISION_REPORT` (JSON) when set.
    #[test]
    #[ignore = "requires VISION_SNAPSHOT, VISION_LIBRARY, HY4_VISION_GOLDEN and a SM120/SM121 GPU"]
    fn hy4_tower_matches_the_serving_oracle_per_stage() {
        let snapshot = std::path::PathBuf::from(std::env::var("VISION_SNAPSHOT").unwrap());
        let library = std::path::PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let golden = std::path::PathBuf::from(std::env::var("HY4_VISION_GOLDEN").unwrap()).join("vision");
        let processor = cuteafd_loader_io::media::ProcessorConfig::from_snapshot(&snapshot,
            cuteafd_loader_io::media::ImageFamily::Hy4Flash).unwrap();
        let lut = normalization_lut(&processor);
        let spec = TowerSpec::hy4_flash(&snapshot, MAX_MERGED_ROWS).unwrap();
        let depth = spec.native.depth as i32;
        let required = NativeVision::required(&library, &spec.native).unwrap();
        let mut runtime = VitRuntime::load(spec, &library, 0, required.total_bytes()).unwrap();
        // SAFETY: the same trusted native library the tower owner loaded.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(&library) }.unwrap();
        // Per-image fixtures carry `grid`; `batch/` is the reference's own batched turn.
        let meta_of = |p: &Path| -> Option<serde_json::Value> { serde_json::from_slice(&std::fs::read(p.join("meta.json")).ok()?).ok() };
        let mut fixtures: Vec<_> = std::fs::read_dir(&golden).unwrap().map(|e| e.unwrap().path())
            .filter(|p| meta_of(p).is_some_and(|m| m.get("grid").is_some())).collect();
        fixtures.sort();
        assert!(!fixtures.is_empty(), "no Hy4 vision fixtures under {}", golden.display());
        let mut report = serde_json::Map::new();
        let mut batch_rgb = Vec::new();
        let mut batch_grids = Vec::new();
        let mut singles = Vec::new();
        let (mut worst_cos, mut worst_out) = (1f64, 0f64);
        for fixture in &fixtures {
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture.join("meta.json")).unwrap()).unwrap();
            let grid: [usize; 2] = serde_json::from_value(meta["grid"].clone()).unwrap();
            let rgb = std::fs::read(fixture.join("rgb.u8")).unwrap();
            let rows = cuteafd_ffi::vision::output_rows(grid, true);
            let mut output = vec![0u16; rows * 3072];
            let mut stages: Vec<(String, Vec<f32>)> = Vec::new();
            runtime.native.encode_batch_observed(&rgb, &[grid], &lut, &mut output, &mut |stage, data, rows, width| {
                let extent = rows * width * 2;
                let mut bytes = vec![0u8; extent];
                native.copy_d2h_quiescent(&mut bytes, cuteafd_ffi::CuteafdDeviceBuffer { ptr: data as *mut _, bytes: extent,
                    device_id: 0, flags: 0 }).map_err(|e| cuteafd_ffi::vision::VisionError::Runtime(e.to_string()))?;
                let name = match stage { 0 => "0".to_string(), -1 => "pos".into(), s if s == depth + 1 => "28".into(),
                    s if s == depth + 2 => "out".into(), s => s.to_string() };
                stages.push((name, bytes.chunks_exact(2).map(|b| bf16(u16::from_le_bytes([b[0], b[1]]))).collect()));
                Ok(())
            }).unwrap();
            let mut entry = serde_json::Map::new();
            for (name, actual) in &stages {
                let path = fixture.join(format!("stage_{name}.f32"));
                if !path.is_file() { continue; }
                let (cos, max_abs, rel) = compare(actual, &read_f32(&path));
                if name == "out" { worst_out = worst_out.max(rel); }
                worst_cos = worst_cos.min(cos);
                entry.insert(name.clone(), serde_json::json!({"cosine": cos, "max_abs": max_abs, "rel_l2": rel}));
            }
            report.insert(fixture.file_name().unwrap().to_string_lossy().into(), entry.into());
            batch_rgb.extend_from_slice(&rgb);
            batch_grids.push(grid);
            singles.extend(output);
        }
        // Batched owner turn must equal the single-image encodes exactly.
        let mut batched = vec![0u16; singles.len()];
        runtime.native.encode_batch_into(&batch_rgb, &batch_grids, &lut, &mut batched).unwrap();
        let identical = batched == singles;
        report.insert("batch_equals_singles".into(), identical.into());
        if let Some(meta) = meta_of(&golden.join("batch")) {
            let order: Vec<String> = serde_json::from_value(meta["order"].clone()).unwrap();
            let names: Vec<String> = fixtures.iter().map(|f| f.file_name().unwrap().to_string_lossy().into()).collect();
            // The reference batched its members in its own order; compare each member's slice.
            let rows: Vec<usize> = serde_json::from_value(meta["rows"].clone()).unwrap();
            let reference = read_f32(&golden.join("batch/stage_out.f32"));
            let mut ours_start = std::collections::BTreeMap::new();
            let mut at = 0;
            for (name, grid) in names.iter().zip(&batch_grids) {
                let n = cuteafd_ffi::vision::output_rows(*grid, true) * 3072;
                ours_start.insert(name.clone(), (at, n)); at += n;
            }
            let (mut cursor, mut worst_batch) = (0usize, 1f64);
            for (name, r) in order.iter().zip(&rows) {
                let n = r * 3072;
                let (start, len) = ours_start[name];
                assert_eq!(len, n, "{name}: batch rows differ from the reference");
                let ours: Vec<f32> = batched[start..start + len].iter().map(|v| bf16(*v)).collect();
                worst_batch = worst_batch.min(compare(&ours, &reference[cursor..cursor + n]).0);
                cursor += n;
            }
            report.insert("batch_vs_reference_worst_cosine".into(), worst_batch.into());
            worst_cos = worst_cos.min(worst_batch);
        }
        report.insert("worst_cosine".into(), worst_cos.into());
        report.insert("worst_output_rel_l2".into(), worst_out.into());
        let text = serde_json::to_string_pretty(&report).unwrap();
        println!("{text}");
        if let Some(path) = std::env::var_os("HY4_VISION_REPORT") { std::fs::write(path, &text).unwrap(); }
        assert!(identical, "batched Hy4 tower output differs from single-image encodes");
        assert!(worst_cos > 0.999, "Hy4 tower stage cosine {worst_cos} below 0.999");
    }

    #[test]
    fn hy4_full_40_layer_headers_build_a_valid_generic_tower() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = serde_json::json!({
            "model_type": "hy_v4_vl",
            "image_token_id": 120120,
            "image_start_token_id": 120118,
            "image_end_token_id": 120119,
            "text_config": {
                "hidden_size": 6144,
                "qk_rope_head_dim": 64,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000000,
                    "rope_type": "default"
                }
            },
            "vision_config": {
                "hidden_size": 1536,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 16,
                "intermediate_size": 6144,
                "out_hidden_size": 6144,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 1,
                "spatial_patch_size": 1,
                "num_channels": 3,
                "max_image_size": 2048,
                "cat_extra_token": 0,
                "learnable_mlp_pooling_size": 0,
                "hidden_act": "gelu",
                "interpolate_mode": "bilinear",
                "projector_type": "rmsnorm_mlp_adapter",
                "rms_norm_eps": 1e-5,
                "perceive_post_norm": false,
                "vision_full_attention": false
            }
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        let contract = cuteafd_loader_io::media::vision_contracts::hy4::vision_contract(&cfg).unwrap();
        let mut header = serde_json::Map::new();
        let mut end = 0u64;
        for (name, shape) in contract.tensor_shapes() {
            let start = end;
            end += shape.iter().product::<usize>() as u64 * 2;
            header.insert(name, serde_json::json!({"dtype":"BF16","shape":shape,"data_offsets":[start,end]}));
        }
        let bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(dir.path().join("vit.safetensors")).unwrap();
        f.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&bytes).unwrap();
        f.set_len(8 + bytes.len() as u64 + end).unwrap();
        let mut map = serde_json::Map::new();
        for name in header.keys() { map.insert(name.clone(), "vit.safetensors".into()); }
        std::fs::write(dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap()).unwrap();

        let spec = TowerSpec::from_snapshot(dir.path(), MAX_MERGED_ROWS).unwrap();
        assert_eq!(spec.image_family(), cuteafd_loader_io::media::ImageFamily::Hy4);
        assert_eq!(spec.reads.len(), 649);
        assert_eq!(
            (spec.native.hidden, spec.native.depth, spec.native.head_dim, spec.native.output_width),
            (1536, 40, 96, 6144)
        );
        assert_eq!(spec.row_markers(), 1);
    }

    #[test]
    #[ignore = "requires VISION_SNAPSHOT, VISION_LIBRARY, HY4_VISION_GOLDEN and a SM120/SM121 GPU"]
    fn hy4_full_tower_matches_the_serving_oracle_per_stage() {
        let snapshot = std::path::PathBuf::from(std::env::var("VISION_SNAPSHOT").unwrap());
        let library = std::path::PathBuf::from(std::env::var("VISION_LIBRARY").unwrap());
        let golden = std::path::PathBuf::from(std::env::var("HY4_VISION_GOLDEN").unwrap()).join("vision");
        let processor = cuteafd_loader_io::media::ProcessorConfig::from_snapshot(&snapshot,
            cuteafd_loader_io::media::ImageFamily::Hy4).unwrap();
        let lut = normalization_lut(&processor);
        let spec = TowerSpec::hy4(&snapshot, MAX_MERGED_ROWS).unwrap();
        let depth = spec.native.depth as i32;
        let out_width = spec.native.output_width as usize;
        let required = NativeVision::required(&library, &spec.native).unwrap();
        let mut runtime = VitRuntime::load(spec, &library, 0, required.total_bytes()).unwrap();
        // SAFETY: the same trusted native library the tower owner loaded.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(&library) }.unwrap();
        let meta_of = |p: &Path| -> Option<serde_json::Value> { serde_json::from_slice(&std::fs::read(p.join("meta.json")).ok()?).ok() };
        let mut fixtures: Vec<_> = std::fs::read_dir(&golden).unwrap().map(|e| e.unwrap().path())
            .filter(|p| meta_of(p).is_some_and(|m| m.get("grid").is_some())).collect();
        fixtures.sort();
        assert!(!fixtures.is_empty(), "no Hy4 vision fixtures under {}", golden.display());
        let mut report = serde_json::Map::new();
        let mut batch_rgb = Vec::new();
        let mut batch_grids = Vec::new();
        let mut singles = Vec::new();
        let (mut worst_free_cos, mut worst_free_out_rel) = (1f64, 0f64);
        let (mut worst_teacher_cos, mut worst_teacher_rel) = (1f64, 0f64);
        let (mut worst_engine_vs_f32_out, mut worst_serving_vs_f32_out) = (1f64, 1f64);
        let read_bf16 = |path: &Path| -> Vec<u16> {
            std::fs::read(path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        };
        for fixture in &fixtures {
            let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture.join("meta.json")).unwrap()).unwrap();
            let grid: [usize; 2] = serde_json::from_value(meta["grid"].clone()).unwrap();
            let rgb = std::fs::read(fixture.join("rgb.u8")).unwrap();
            let rows = cuteafd_ffi::vision::output_rows(grid, true);
            let mut output = vec![0u16; rows * out_width];
            let mut stages: Vec<(String, Vec<f32>)> = Vec::new();
            runtime.native.encode_batch_observed(&rgb, &[grid], &lut, &mut output, &mut |stage, data, rows, width| {
                let extent = rows * width * 2;
                let mut bytes = vec![0u8; extent];
                // encode_batch_observed drains the vision stream before invoking the observer callback.
                native.copy_d2h_quiescent(&mut bytes, cuteafd_ffi::CuteafdDeviceBuffer { ptr: data as *mut _, bytes: extent,
                    device_id: 0, flags: 0 }).map_err(|e| cuteafd_ffi::vision::VisionError::Runtime(e.to_string()))?;
                let name = match stage { 0 => "0".to_string(), -1 => "pos".into(), s if s == depth + 1 => format!("{}", depth + 1),
                    s if s == depth + 2 => "out".into(), s => s.to_string() };
                stages.push((name, bytes.chunks_exact(2).map(|b| bf16(u16::from_le_bytes([b[0], b[1]]))).collect()));
                Ok(())
            }).unwrap();
            let mut entry = serde_json::Map::new();
            let mut free_map = serde_json::Map::new();
            for (name, actual) in &stages {
                let path = fixture.join(format!("stage_{name}.f32"));
                if !path.is_file() { continue; }
                let (cos, max_abs, rel) = compare(actual, &read_f32(&path));
                if name == "out" {
                    worst_free_out_rel = worst_free_out_rel.max(rel);
                    let f32_path = fixture.join("stage_out_f32.f32");
                    if f32_path.is_file() {
                        let (cos_f32, max_f32, rel_f32) = compare(actual, &read_f32(&f32_path));
                        worst_engine_vs_f32_out = worst_engine_vs_f32_out.min(cos_f32);
                        entry.insert("engine_vs_f32_out".into(), serde_json::json!({
                            "cosine": cos_f32, "max_abs": max_f32, "rel_l2": rel_f32
                        }));
                    }
                }
                worst_free_cos = worst_free_cos.min(cos);
                free_map.insert(name.clone(), serde_json::json!({"cosine": cos, "max_abs": max_abs, "rel_l2": rel}));
            }
            if let Some(sv_f32) = meta.get("serving_vs_f32") {
                if let Some(c) = sv_f32.get("out").and_then(|v| v.get("cosine")).and_then(|v| v.as_f64()) {
                    worst_serving_vs_f32_out = worst_serving_vs_f32_out.min(c);
                }
                entry.insert("serving_vs_f32_out".into(), sv_f32["out"].clone());
            }
            entry.insert("free_running".into(), free_map.into());

            // Teacher-forced per-layer pass: feeds the exact serving BF16 boundary
            // tensor before each of the 40 transformer blocks to isolate per-layer
            // kernel accuracy from 40-layer BF16 residual-cancellation drift.
            let teacher_inputs: Vec<Vec<u16>> = (0..depth)
                .map(|layer| read_bf16(&fixture.join(format!("teacher_{layer}.bf16"))))
                .collect();
            let mut teacher_output = vec![0u16; rows * out_width];
            let mut teacher_stages: Vec<(String, Vec<f32>)> = Vec::new();
            runtime.native.encode_batch_teacher_observed(
                &rgb,
                &[grid],
                &lut,
                &mut teacher_output,
                &mut |next_layer, rows, width| {
                    let buf = teacher_inputs.get(usize::try_from(next_layer).ok()?)?;
                    (buf.len() == rows * width).then_some(buf.as_ptr())
                },
                &mut |stage, data, rows, width| {
                    let extent = rows * width * 2;
                    let mut bytes = vec![0u8; extent];
                    // encode_batch_teacher_observed delegates to encode_batch_observed, which drains before each callback.
                    native.copy_d2h_quiescent(&mut bytes, cuteafd_ffi::CuteafdDeviceBuffer { ptr: data as *mut _, bytes: extent,
                        device_id: 0, flags: 0 }).map_err(|e| cuteafd_ffi::vision::VisionError::Runtime(e.to_string()))?;
                    let name = match stage { 0 => "0".to_string(), -1 => "pos".into(), s if s == depth + 1 => format!("{}", depth + 1),
                        s if s == depth + 2 => "out".into(), s => s.to_string() };
                    teacher_stages.push((name, bytes.chunks_exact(2).map(|b| bf16(u16::from_le_bytes([b[0], b[1]]))).collect()));
                    Ok(())
                },
            ).unwrap();
            let mut teacher_map = serde_json::Map::new();
            let mut fixture_worst_teacher = 1f64;
            for (name, actual) in &teacher_stages {
                let path = fixture.join(format!("stage_{name}.f32"));
                if !path.is_file() { continue; }
                let (cos, max_abs, rel) = compare(actual, &read_f32(&path));
                fixture_worst_teacher = fixture_worst_teacher.min(cos);
                worst_teacher_cos = worst_teacher_cos.min(cos);
                worst_teacher_rel = worst_teacher_rel.max(rel);
                teacher_map.insert(name.clone(), serde_json::json!({"cosine": cos, "max_abs": max_abs, "rel_l2": rel}));
            }
            entry.insert("teacher_forced_worst_cosine".into(), fixture_worst_teacher.into());
            entry.insert("teacher_forced".into(), teacher_map.into());

            report.insert(fixture.file_name().unwrap().to_string_lossy().into(), entry.into());
            batch_rgb.extend_from_slice(&rgb);
            batch_grids.push(grid);
            singles.extend(output);
        }
        let mut batched = vec![0u16; singles.len()];
        runtime.native.encode_batch_into(&batch_rgb, &batch_grids, &lut, &mut batched).unwrap();
        let identical = batched == singles;
        report.insert("batch_equals_singles".into(), identical.into());
        if let Some(meta) = meta_of(&golden.join("batch")) {
            let order: Vec<String> = serde_json::from_value(meta["order"].clone()).unwrap();
            let names: Vec<String> = fixtures.iter().map(|f| f.file_name().unwrap().to_string_lossy().into()).collect();
            let rows: Vec<usize> = serde_json::from_value(meta["rows"].clone()).unwrap();
            let reference = read_f32(&golden.join("batch/stage_out.f32"));
            let mut ours_start = std::collections::BTreeMap::new();
            let mut at = 0;
            for (name, grid) in names.iter().zip(&batch_grids) {
                let n = cuteafd_ffi::vision::output_rows(*grid, true) * out_width;
                ours_start.insert(name.clone(), (at, n)); at += n;
            }
            let (mut cursor, mut worst_batch) = (0usize, 1f64);
            for (name, r) in order.iter().zip(&rows) {
                let n = r * out_width;
                let (start, len) = ours_start[name];
                assert_eq!(len, n, "{name}: batch rows differ from the reference");
                let ours: Vec<f32> = batched[start..start + len].iter().map(|v| bf16(*v)).collect();
                worst_batch = worst_batch.min(compare(&ours, &reference[cursor..cursor + n]).0);
                cursor += n;
            }
            report.insert("batch_vs_reference_worst_cosine".into(), worst_batch.into());
            worst_free_cos = worst_free_cos.min(worst_batch);
        }
        report.insert("teacher_forced_worst_cosine".into(), worst_teacher_cos.into());
        report.insert("teacher_forced_worst_rel_l2".into(), worst_teacher_rel.into());
        report.insert("free_running_worst_cosine".into(), worst_free_cos.into());
        report.insert("free_running_worst_output_rel_l2".into(), worst_free_out_rel.into());
        report.insert("engine_vs_f32_worst_output_cosine".into(), worst_engine_vs_f32_out.into());
        report.insert("serving_vs_f32_worst_output_cosine".into(), worst_serving_vs_f32_out.into());
        let text = serde_json::to_string_pretty(&report).unwrap();
        println!("{text}");
        if let Some(path) = std::env::var_os("HY4_VISION_REPORT") { std::fs::write(path, &text).unwrap(); }
        assert!(identical, "batched Hy4 tower output differs from single-image encodes");
        assert!(
            worst_teacher_cos > 0.999,
            "Hy4 40-layer teacher-forced per-layer cosine {worst_teacher_cos} below 0.999"
        );
        assert!(
            worst_engine_vs_f32_out >= worst_serving_vs_f32_out - 0.015,
            "Hy4 40-layer free-running engine_vs_f32 cosine {worst_engine_vs_f32_out} lags serving_vs_f32 {worst_serving_vs_f32_out}"
        );
    }
}
