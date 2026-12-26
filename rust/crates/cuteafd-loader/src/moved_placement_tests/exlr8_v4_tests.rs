#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::checkpoint::Exlr8Codec};

    fn write_safetensors(
        path: &Path,
        metadata: BTreeMap<String, String>,
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        for (k, v) in metadata {
            meta.insert(k, serde_json::Value::String(v));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let mut offset = 0u64;
        let mut body = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = start + bytes.len() as u64;
            header.insert(
                name.into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            body.extend_from_slice(bytes);
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + body.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&body);
        std::fs::write(path, out)?;
        Ok(())
    }

    fn write_synthetic_manifest(snapshot: &Path, name: &str, routed_w: f64, shared_w: f64) -> Result<()> {
        let dir = snapshot.join("manifests");
        std::fs::create_dir_all(&dir)?;
        let routed_row = vec![routed_w; super::super::pmul1x::UNITS];
        let gate_up = vec![routed_row; super::super::pmul1x::EXPERTS];
        let down = vec![routed_w; super::super::pmul1x::EXPERTS];
        let shared_gu = vec![shared_w; SHARED_UNITS];
        let mut layers = serde_json::Map::new();
        for layer in FIRST_MOE_LAYER..LAYERS {
            layers.insert(
                layer.to_string(),
                serde_json::json!({
                    "gate": &gate_up,
                    "up": &gate_up,
                    "down": &down,
                    "shared": {
                        "gate": &shared_gu,
                        "up": &shared_gu,
                        "down": shared_w,
                    },
                }),
            );
        }
        let manifest = serde_json::json!({
            "format": MANIFEST_FORMAT,
            "name": name,
            "version": "1",
            "source": "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
            "requires": {
                "trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"],
                "stores": [],
                "mixing": "none",
            },
            "layers": layers,
        });
        std::fs::write(
            dir.join(format!("exlr8-manifest-{name}.json")),
            serde_json::to_vec(&manifest)?,
        )?;
        Ok(())
    }

    fn seed_v4_marker(snapshot: &Path) -> Result<()> {
        let mut cfg = cuteafd_loader_placement::plan::testing::kimi_k3_config();
        cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
        let full_attn = cfg["text_config"]["linear_attn_config"]["full_attn_layers"].clone();
        cfg["text_config"]["dsa_config"] = serde_json::json!({
            "dsa_layers": full_attn,
            "index_num_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "index_rope_dim": 0,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        });
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&cfg)?)?;
        let mut meta = BTreeMap::new();
        meta.insert("format".into(), FORMAT.into());
        meta.insert("scheme".into(), SCHEME.into());
        meta.insert("model".into(), MODEL.into());
        write_safetensors(
            &snapshot.join("experts/exlr8-layer-001.index.safetensors"),
            meta,
            &[],
        )?;
        Ok(())
    }

    #[test]
    fn shared_pmul_k2_layout_tp1_and_tp2_exact_bytes_and_zero_expansion() -> Result<()> {
        let tp1 = SharedPmulK2Layout::for_rank(0, 1)?;
        assert_eq!(tp1.units, 0..48);
        assert_eq!(tp1.packed_bytes(), 48 * 229_376);
        assert_eq!(tp1.channel_scale_bytes(), 48 * 256);
        assert_eq!(tp1.block_scale_bytes(), 112);
        assert_eq!(tp1.sign_bytes(), 7168);
        assert_eq!(tp1.operands().len(), 11);
        assert_eq!(tp1.bytes(), 33_081_680);
        assert!(tp1.operands().iter().all(|(_, b)| b % 16 == 0));

        for rank in 0..2 {
            let tp2 = SharedPmulK2Layout::for_rank(rank, 2)?;
            assert_eq!(tp2.units, if rank == 0 { 0..24 } else { 24..48 });
            assert_eq!(tp2.packed_bytes(), 24 * 229_376);
            assert_eq!(tp2.bytes(), 16_548_176);
            assert_eq!(tp2.operands().len(), 11);
            assert!(tp2.operands().iter().all(|(_, b)| b % 16 == 0));
            // Verify zero BF16 expansion: 92 layers packed K2 = 1.418 GiB/rank vs 11.32 GiB/rank BF16.
            assert_eq!(tp2.bytes() * MOE_LAYERS, 1_522_432_192);
        }
        assert_eq!(shared_k2_trellis_file_range(0, 0, 2)?, 65_536..65_536 + 24 * 229_376);
        assert_eq!(
            shared_k2_trellis_file_range(0, 1, 2)?,
            65_536 + 24 * 229_376..65_536 + 48 * 229_376
        );
        assert_eq!(
            shared_k2_trellis_file_range(2, 1, 2)?,
            65_536 + 2 * SHARED_PROJECTION_BYTES + 24 * 229_376
                ..65_536 + 3 * SHARED_PROJECTION_BYTES
        );
        for (rank, ranks) in [(0, 0), (1, 1), (2, 2), (0, 3)] {
            assert!(SharedPmulK2Layout::for_rank(rank, ranks).is_err());
        }
        Ok(())
    }

    #[test]
    fn validate_manifest_accepts_valid_and_rejects_tamper_and_traversal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        write_synthetic_manifest(dir.path(), "k1p5", 1.5, 2.0)?;
        let id = validate_manifest(dir.path(), "k1p5")?;
        assert_eq!(id.name, "k1p5");
        assert_eq!(id.source_repo(), "moonshotai/Kimi-K3.1-Pro");
        assert_eq!(id.sha256.len(), 64);

        for bad in ["", "../k1p5", "a/b", "k1p5.json", "k1p5;true", "missing"] {
            assert!(validate_manifest(dir.path(), bad).is_err(), "accepted {bad:?}");
        }
        // Tampered routed width must fail closed.
        let bad_routed = tempfile::tempdir()?;
        write_synthetic_manifest(bad_routed.path(), "k1p5", 2.0, 2.0)?;
        assert!(validate_manifest(bad_routed.path(), "k1p5").is_err());
        // Tampered shared width must fail closed.
        let bad_shared = tempfile::tempdir()?;
        write_synthetic_manifest(bad_shared.path(), "k1p5", 1.5, 3.0)?;
        assert!(validate_manifest(bad_shared.path(), "k1p5").is_err());
        // Tampered requirements must fail closed.
        let path = dir.path().join("manifests/exlr8-manifest-k1p5.json");
        let mut raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        raw["requires"]["mixing"] = serde_json::json!("mixed");
        std::fs::write(&path, serde_json::to_vec(&raw)?)?;
        assert!(validate_manifest(dir.path(), "k1p5").is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_view_exlr8_v4_requires_manifest_and_original_view() -> Result<()> {
        let dir = tempfile::tempdir()?;
        seed_v4_marker(dir.path())?;
        write_synthetic_manifest(dir.path(), "k1p5", 1.5, 2.0)?;
        assert!(recognizes(dir.path())?);
        assert!(
            CheckpointView::select(dir.path(), CoreView::Original)
                .unwrap_err()
                .to_string()
                .contains("--exlr8-manifest k1p5")
        );
        assert!(
            CheckpointView::select_with_manifest(dir.path(), CoreView::K8Compact, Some("k1p5"))
                .is_err()
        );
        let view = CheckpointView::select_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))?;
        assert!(view.is_native_exlr8_v4());
        assert_eq!(view.hybrid_codec(), Some(Exlr8Codec::Pmul1xF16K1p5));
        assert_eq!(view.exlr8_v4_manifest().map(|m| m.name.as_str()), Some("k1p5"));

        // Wrong or missing text_config.model_type must fail closed on native EXLR8 v4.
        let base_cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("config.json"))?)?;
        for (label, mutated) in [
            ("wrong text_config.model_type", {
                let mut c = base_cfg.clone();
                c["text_config"]["model_type"] = serde_json::json!("qwen3_5");
                c
            }),
            ("missing text_config.model_type", {
                let mut c = base_cfg.clone();
                c["text_config"].as_object_mut().unwrap().remove("model_type");
                c
            }),
        ] {
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&mutated)?)?;
            let err = CheckpointView::select_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))
                .unwrap_err();
            assert!(
                err.to_string().contains("text_config.model_type=kimi_linear"),
                "select_with_manifest {label}: {err:#}"
            );
            let err = CheckpointView::select_config_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))
                .unwrap_err();
            assert!(
                err.to_string().contains("text_config.model_type=kimi_linear"),
                "select_config_with_manifest {label}: {err:#}"
            );
        }

        // Non-EXLR8 checkpoint refuses --exlr8-manifest.
        let plain = tempfile::tempdir()?;
        std::fs::write(
            plain.path().join("config.json"),
            serde_json::to_vec(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?,
        )?;
        assert!(!recognizes(plain.path())?);
        assert!(
            CheckpointView::select_with_manifest(plain.path(), CoreView::Original, Some("k1p5"))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn dense_block_checksum_verifies_real_xxh64_and_rejects_corrupted_byte() -> Result<()> {
        let rows = 160usize; // 1 full 128-row block + 32-row tail block
        let cols = 64usize;
        let row_bytes = cols * 2;
        let mut payload = Vec::with_capacity(rows * row_bytes);
        for i in 0..(rows * cols) {
            let bits = (0x3c00u16).wrapping_add((i as u16).wrapping_mul(17));
            payload.extend_from_slice(&bits.to_le_bytes());
        }
        let block0_bytes = 128 * row_bytes;
        let cs0 = xxhash_rust::xxh64::xxh64(&payload[..block0_bytes], 0);
        let cs1 = xxhash_rust::xxh64::xxh64(&payload[block0_bytes..], 0);
        let checksums = std::sync::Arc::new(DenseBlockChecksums::new(
            "dense/exlr8-dense-000.safetensors".into(),
            "self_attn.q_proj".into(),
            DATA_START,
            rows,
            row_bytes,
            vec![cs0, cs1],
        )?);

        // Single-shot whole-matrix verification passes.
        checksums.verify_rows(0, &payload)?;
        assert_eq!(checksums.enclosing_row_range(10..48)?, 0..128);
        assert_eq!(checksums.enclosing_row_range(130..160)?, 128..160);

        // Multi-chunk streaming across non-128-aligned chunk boundaries (e.g. 50 rows at a time).
        let mut stream = checksums.stream_verifier(0, rows)?;
        for start in (0..rows).step_by(50) {
            let end = (start + 50).min(rows);
            stream.update_rows(start..end, &payload[start * row_bytes..end * row_bytes])?;
        }
        stream.finish()?;

        // Incremental byte-fragment verifier (push ring slots).
        let mut byte_hasher = DenseBlockByteHasher::new(checksums.clone(), 0)?;
        for (i, chunk) in payload[..block0_bytes].chunks(4096).enumerate() {
            let done = byte_hasher.update(chunk)?;
            assert_eq!(done, (i + 1) * 4096 >= block0_bytes);
        }

        // Flip one bit in block 0 and in tail block 1 -> fail-closed xxh64 mismatch on every verifier.
        for flip_at in [13usize, block0_bytes + 7] {
            let mut corrupted = payload.clone();
            corrupted[flip_at] ^= 0x01;
            let err = checksums.verify_rows(0, &corrupted).unwrap_err();
            assert!(err.to_string().contains("xxh64 mismatch"), "{err}");

            let mut stream = checksums.stream_verifier(0, rows)?;
            let mut failed = false;
            for start in (0..rows).step_by(37) {
                let end = (start + 37).min(rows);
                if let Err(err) =
                    stream.update_rows(start..end, &corrupted[start * row_bytes..end * row_bytes])
                {
                    assert!(err.to_string().contains("xxh64 mismatch"), "{err}");
                    failed = true;
                    break;
                }
            }
            assert!(failed, "streaming verifier must fail on flipped byte at {flip_at}");
        }

        let mut bad_block0 = payload[..block0_bytes].to_vec();
        bad_block0[13] ^= 0x01;
        let mut byte_hasher = DenseBlockByteHasher::new(checksums.clone(), 0)?;
        let mut failed = false;
        for chunk in bad_block0.chunks(4096) {
            if let Err(err) = byte_hasher.update(chunk) {
                assert!(err.to_string().contains("xxh64 mismatch"), "{err}");
                failed = true;
                break;
            }
        }
        assert!(failed, "byte-level hasher must fail closed on 1-bit flip");
        Ok(())
    }

    #[test]
    fn dense_block_checksums_rejects_mismatched_table_length_without_panicking() -> Result<()> {
        assert!(DenseBlockChecksums::new(
            "dense/exlr8-dense-000.safetensors".into(),
            "self_attn.q_proj".into(),
            DATA_START,
            160,
            128,
            vec![0xdeadbeef], // needs 2 entries for 160 rows
        )
        .is_err());

        // Even if constructed directly via public struct fields, all entry points fail closed.
        let malformed = std::sync::Arc::new(DenseBlockChecksums {
            shard: "dense/exlr8-dense-000.safetensors".into(),
            stem: "self_attn.q_proj".into(),
            byte_offset: DATA_START,
            total_rows: 160,
            row_bytes: 128,
            checksums: vec![0xdeadbeef],
        });
        assert!(malformed.verify_block(0, &vec![0u8; 128 * 128]).is_err());
        assert!(malformed.stream_verifier(0, 160).is_err());
        assert!(DenseBlockByteHasher::new(malformed.clone(), 0).is_err());
        let mut idx = DenseChecksumIndex::default();
        assert!(idx.insert(PathBuf::from("/snap/dense/exlr8-dense-000.safetensors"), malformed).is_err());
        Ok(())
    }

    #[test]
    fn dense_checksum_index_lookup_required_fails_closed_on_unknown_dense_offset_or_path() -> Result<()> {
        let matrix_path = PathBuf::from("/snap/dense/exlr8-dense-000.safetensors");
        let expert_path = PathBuf::from("/snap/experts/exlr8-layer-001.k2.safetensors");
        let cs = std::sync::Arc::new(DenseBlockChecksums::new(
            "dense/exlr8-dense-000.safetensors".into(),
            "self_attn.q_proj".into(),
            DATA_START,
            128,
            64,
            vec![0x1234],
        )?);
        let mut index = DenseChecksumIndex::default();
        index.insert(matrix_path.clone(), cs.clone())?;
        let norm_offset = DATA_START + 8192;
        index.insert_non_matrix(matrix_path.clone(), norm_offset)?;
        assert_eq!(index.len(), 1);
        assert!(!index.is_empty());

        // Known 2D BF16 matrix -> Ok(Some(cs)).
        assert_eq!(index.lookup_required(&matrix_path, DATA_START)?, Some(&cs));
        // Explicitly recorded non-matrix tensor (e.g. 1D norm) in dense/ shard -> Ok(None).
        assert_eq!(index.lookup_required(&matrix_path, norm_offset)?, None);
        // Non-dense shard (experts/) -> Ok(None).
        assert_eq!(index.lookup_required(&expert_path, DATA_START)?, None);

        // Unknown offset in a dense/ shard -> FAIL CLOSED!
        let err = index.lookup_required(&matrix_path, DATA_START + 4096).unwrap_err();
        assert!(
            err.to_string().contains("unrecognized native EXLR8 v4 dense tensor location"),
            "{err:#}"
        );

        // Relative vs absolute path mismatch pointing into a dense/ shard -> FAIL CLOSED!
        for mismatched in [
            Path::new("dense/exlr8-dense-000.safetensors"),
            Path::new("/other-snap/dense/exlr8-dense-000.safetensors"),
        ] {
            let err = index.lookup_required(mismatched, DATA_START).unwrap_err();
            assert!(
                err.to_string().contains("unrecognized native EXLR8 v4 dense tensor location"),
                "{}: {err:#}",
                mismatched.display()
            );
        }

        // Conflict between matrix and non-matrix at the same offset -> FAIL CLOSED!
        assert!(index.insert_non_matrix(matrix_path.clone(), DATA_START).is_err());
        let conflicting = std::sync::Arc::new(DenseBlockChecksums::new(
            "dense/exlr8-dense-000.safetensors".into(),
            "other".into(),
            norm_offset,
            128,
            64,
            vec![0x5678],
        )?);
        assert!(index.insert(matrix_path, conflicting).is_err());
        Ok(())
    }
}
