use super::*;

#[test]
fn native_geometry_addresses_last_down_unit_past_four_gib() {
    let last = unit_offset(895, 2, 23).unwrap();
    assert!(last > u32::MAX as u64);
    assert_eq!(last + UNIT_BYTES as u64, START + 3 * 1_849_688_064);
    for (e, p, u) in [(896, 0, 0), (0, 3, 0), (0, 0, 24)] {
        assert!(unit_offset(e, p, u).is_err());
    }
}

#[test]
fn duplicate_tensor_and_metadata_keys_are_refused() {
    for header in [
        r#"{"__metadata__":{},"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#,
        r#"{"__metadata__":{"widths":"2","widths":"1.5"}}"#,
    ] {
        assert!(serde_json::from_str::<Header>(header).is_err());
    }
}

// Layer 1 header records are from kindlingai/Kimi-K3.1-Pro-exlr8-k1p5@84b2e312,
// rewritten by repack_k1p5.py at a9458826. The common metadata is stored only once.
const COMMON: &str = r#"{"codebook":"pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16","down_order":"item128","encoder_commit":"03309dcd391881c4f2c54f7f91127fecaaabd78e","error_inputs":"none: no error tables","error_reference":"bf16 (one unit swapped in, every other unit BF16); the release's FP4/FP8 weights, dequantized","exllamav3_version":"0.0.43","expert_names":"{\"gate\":\"block_sparse_moe.experts.{e}.w1\",\"up\":\"block_sparse_moe.experts.{e}.w3\",\"down\":\"block_sparse_moe.experts.{e}.w2\"}","first_moe_layer":"1","format":"exlr8-v4","gate_up_order":"grouped","hessian":"kimi-k31-calib-v1","hessian_rule":"shrink 8000 tokens: H_gu' = (n H_gu + tau mlp_in/count) / (n + tau), H_down' = (n H_down + tau diag(H_down)) / (n + tau), then sigma_reg 0.025; not for experts whose damped H_gu has an entropy rank under 200, which take sigma_reg 0.025 (scaled by 2000/tokens under 2000 tokens, identity under 500); no expert in layers 3-6","hidden_size":"3584","layer":"1","max_heldout":"32768","min_heldout":"64","model":"KimiK31ForConditionalGeneration","moe_intermediate_size":"3072","n_routed_experts":"896","num_hidden_layers":"93","pad_halves":"false","rotation":"had 128 both sides; gate/up input and down output: layer signs x 128-block scales; intermediate side: expert signs x channel scales; global scale per (projection, width) by gss","routed_experts":"896","scheme":"exlr8-trellis-v4","shared_hidden_size":"7168","shared_intermediate_size":"6144","shrink":"8000","sign_seed":"layer: 1234 + layer (3584 input signs, then 3584 output signs); intermediate: 100003 * layer + 1009 * expert + {gate 1, up 2, down 3}; shared expert = 896","tensor_namespace":"language_model.model.layers.1.block_sparse_moe.experts.exlr8.","tensor_prefix":"language_model.model.layers.","writer_commit":"assemble_kimi_exlr8_v4-0.1.0"}"#;
const INDEX_METADATA: &str = r#"{"checksum":"xxhash64 seed 0 per (expert, projection, unit) over the unit's B trellis bytes || its 128 channel F16 values (gate/up svh, down suh) || the projection's H/128 F16 block scales (gate/up su_block, down sv_block)","contents":"index","experts":"0-895","sharding":"unit u of expert e at TP=N goes to rank (24*e + u + L) mod N","trellis_files":"pmul1x-k1p5-layer-001-trellis.safetensors","widths":"1.5"}"#;
const TRELLIS_METADATA: &str =
    r#"{"contents":"trellis","index_file":"pmul1x-k1p5-layer-001-index.safetensors","k":"1.5"}"#;
const INDEX_TENSORS: &str = r#"{"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.checksum":{"data_offsets":[1039360,1555456],"dtype":"U64","shape":[896,3,24]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.down.suh":{"data_offsets":[12665856,18170880],"dtype":"F16","shape":[896,3072]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.down.sv_block":{"data_offsets":[18170880,18221056],"dtype":"F16","shape":[896,28]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.gate.su_block":{"data_offsets":[7060480,7110656],"dtype":"F16","shape":[896,28]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.gate.svh":{"data_offsets":[1555456,7060480],"dtype":"F16","shape":[896,3072]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.index":{"data_offsets":[7168,1039360],"dtype":"I64","shape":[896,3,24,2]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.up.su_block":{"data_offsets":[12615680,12665856],"dtype":"F16","shape":[896,28]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.k1p5.up.svh":{"data_offsets":[7110656,12615680],"dtype":"F16","shape":[896,3072]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.signs.in":{"data_offsets":[0,3584],"dtype":"I8","shape":[3584]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.signs.out":{"data_offsets":[3584,7168],"dtype":"I8","shape":[3584]}}"#;
const TRELLIS_TENSORS: &str = r#"{"language_model.model.layers.1.block_sparse_moe.experts.exlr8.trellis.down.pmul1x-f16":{"data_offsets":[3699376128,5549064192],"dtype":"U8","shape":[1849688064]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.trellis.gate.pmul1x-f16":{"data_offsets":[0,1849688064],"dtype":"U8","shape":[1849688064]},"language_model.model.layers.1.block_sparse_moe.experts.exlr8.trellis.up.pmul1x-f16":{"data_offsets":[1849688064,3699376128],"dtype":"U8","shape":[1849688064]}}"#;

/// Reconstruct only the captured headers and their declared file size. No weight data is read.
fn published_shard(role: &str) -> Shard {
    let (records, extra, data_start, payload_len) = if role == "index" {
        (INDEX_TENSORS, INDEX_METADATA, 3656, 18_221_056)
    } else {
        (TRELLIS_TENSORS, TRELLIS_METADATA, 65536, 5_549_064_192)
    };
    let mut records: serde_json::Value = serde_json::from_str(records).unwrap();
    let mut metadata: BTreeMap<String, String> = serde_json::from_str(COMMON).unwrap();
    metadata.extend(serde_json::from_str::<BTreeMap<String, String>>(extra).unwrap());
    records["__metadata__"] = serde_json::to_value(metadata).unwrap();
    let mut header = serde_json::to_vec(&records).unwrap();
    assert!(header.len() <= data_start - 8);
    header.resize(data_start - 8, b' ');
    use std::io::Write;
    let mut temp = tempfile::NamedTempFile::new().unwrap();
    temp.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    temp.write_all(&header).unwrap();
    let mut shard = Shard::open(temp.path()).unwrap();
    // Only header validation consumes the captured file extent in these structural tests.
    assert_eq!(shard.payload_len, 0);
    shard.payload_len = payload_len;
    shard
}

#[test]
fn published_header_witness_rejects_cross_codec_and_wrong_role() {
    let mut index = published_shard("index");
    assert_eq!(index.index_ranges(1).unwrap().len(), 10);
    assert!(index.validate_trellis(1).is_err());
    assert!(index.index_ranges(2).is_err());
    let mut trellis = published_shard("trellis");
    trellis.validate_trellis(1).unwrap();
    assert!(trellis.index_ranges(1).is_err());
    for (key, wrong) in [
        ("format", "exlr8-v2"),
        ("scheme", "exlr8-e4m3-v2"),
        ("codebook", "mcg"),
        ("k", "2"),
        ("pad_halves", "true"),
        ("index_file", "x.safetensors"),
        ("routed_experts", "512"),
        ("tensor_namespace", "model.layers.1.experts."),
    ] {
        let original = trellis
            .header
            .metadata
            .insert(key.into(), wrong.into())
            .unwrap();
        assert!(trellis.validate_trellis(1).is_err(), "{key}");
        trellis.header.metadata.insert(key.into(), original);
    }
    let original = index.header.metadata.remove("trellis_files").unwrap();
    assert!(index.index_ranges(1).is_err());
    index
        .header
        .metadata
        .insert("trellis_files".into(), original);
    let down = format!("{}{}", namespace(1), trellis_name("down"));
    let record = trellis.header.tensors.remove(&down).unwrap();
    trellis
        .header
        .tensors
        .insert(down.replace("pmul1x-f16", "e4m3"), record);
    assert!(trellis.validate_trellis(1).is_err());
}

#[test]
fn malformed_native_extents_are_rejected() {
    let mut trellis = published_shard("trellis");
    let name = format!("{}{}", namespace(1), trellis_name("down"));
    let extent = trellis.header.tensors[&name].data_offsets;
    for invalid in [
        [extent[0] - 1, extent[1] - 1],
        [u64::MAX, 0],
        [extent[0], extent[1] + 1],
    ] {
        trellis.header.tensors.get_mut(&name).unwrap().data_offsets = invalid;
        assert!(trellis.validate_trellis(1).is_err());
    }
    trellis.header.tensors.get_mut(&name).unwrap().data_offsets = extent;
    trellis.data_start -= 8;
    assert!(trellis.validate_trellis(1).is_err());
    let mut index = published_shard("index");
    let name = format!("{}k1p5.index", namespace(1));
    let record = index.header.tensors.get_mut(&name).unwrap();
    record.dtype = "U64".into();
    assert!(index.index_ranges(1).is_err());
    let record = index.header.tensors.get_mut(&name).unwrap();
    record.dtype = "I64".into();
    record.data_offsets[0] -= 8;
    record.data_offsets[1] -= 8;
    assert!(index.index_ranges(1).is_err());
}

#[test]
fn published_signed_scales_and_absolute_unit_bytes() {
    // First eight bytes of signs.in and gate.su_block and final index entry from the pinned layer 1 source.
    let signs = [255, 255, 1, 1, 1, 255, 255, 255];
    let scales = [224, 165, 228, 165, 223, 165, 222, 165];
    let mut entry = [0, 176, 191, 74, 1, 0, 0, 0, 0, 80, 1, 0, 0, 0, 0, 0];
    let last = EXPERTS * 3 * UNITS - 1;
    validate_index_tensor("signs.in", "I8", &signs).unwrap();
    validate_index_tensor("k1p5.gate.su_block", "F16", &scales).unwrap();
    validate_unit_entry(last, &entry).unwrap();
    assert!(validate_index_tensor("signs.in", "I8", &[0]).is_err());
    for bits in [0x7c00u16, 0xfc00, 0x7e00] {
        assert!(validate_index_tensor("k1p5.gate.su_block", "F16", &bits.to_le_bytes()).is_err());
    }
    assert!(validate_unit_entry(last - 1, &entry).is_err());
    entry[4] = 0;
    assert!(validate_unit_entry(last, &entry).is_err());
    entry[4] = 1;
    entry[8..].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(validate_unit_entry(last, &entry).is_err());
}

#[test]
fn native_map_refuses_names_on_different_shards_or_outside_namespace() {
    let mut map = routed_mapping();
    assert_eq!(map.len(), 92 * 13);
    validate_mapping(&map).unwrap();
    let name = format!("{}k1p5.checksum", namespace(92));
    let file = map.remove(&name).unwrap();
    assert!(validate_mapping(&map).is_err());
    map.insert(name.clone(), filename(91, "index"));
    assert!(validate_mapping(&map).is_err());
    map.insert(name, file.clone());
    map.insert("unrelated.weight".into(), file);
    assert!(validate_mapping(&map).is_err());
}

#[test]
fn shared_k2_checksums_bind_trellis_channel_and_block_bytes() -> Result<()> {
    use super::super::v4::{SHARED_BLOCK_SCALE_BYTES as BLOCK, SHARED_UNITS, SHARED_UNIT_BYTES};
    use std::os::unix::fs::FileExt;
    let trellis = tempfile::NamedTempFile::new()?;
    // Sparse zeros, with one marked byte in unit 1 of each projection.
    trellis.as_file().set_len(shared_k2_unit_offset(2, SHARED_UNITS - 1)? + SHARED_UNIT_BYTES as u64)?;
    let channel = |projection: usize| projection * SHARED_UNITS * 256;
    let blocks = channel(3);
    let checksums = blocks + 3 * BLOCK;
    let mut data = vec![0u8; checksums + 3 * SHARED_UNITS * 8];
    for projection in 0..3 {
        let mark = projection as u8 + 1;
        trellis.as_file().write_all_at(&[mark], shared_k2_unit_offset(projection, 1)?)?;
        data[channel(projection) + 256] = mark;
        data[blocks + projection * BLOCK] = mark;
        for unit in 0..2 {
            let mut bytes = vec![0u8; SHARED_UNIT_BYTES + 256 + BLOCK];
            if unit == 1 {
                bytes[0] = mark;
                bytes[SHARED_UNIT_BYTES] = mark;
            }
            bytes[SHARED_UNIT_BYTES + 256] = mark;
            let at = checksums + (projection * SHARED_UNITS + unit) * 8;
            data[at..at + 8].copy_from_slice(&xxhash_rust::xxh64::xxh64(&bytes, 0).to_le_bytes());
        }
    }
    let empty = || std::array::from_fn(|_| 0..0);
    let mut layer = Pmul1xLayer {
        layer: 1,
        seal: [0; 32],
        trellis_path: PathBuf::new(),
        index_path: PathBuf::new(),
        data_start: 0,
        data,
        signs: [0..0, 0..0],
        channels: empty(),
        blocks: empty(),
        checksums: 0..0,
        shared_k2: Some(SharedK2LayerRanges {
            k2_path: trellis.path().to_owned(),
            signs: [0..0, 0..0],
            channels: std::array::from_fn(|p| channel(p)..channel(p + 1)),
            blocks: std::array::from_fn(|p| blocks + p * BLOCK..blocks + (p + 1) * BLOCK),
            checksums: checksums..checksums + 3 * SHARED_UNITS * 8,
        }),
    };
    layer.verify_shared_k2(0..2)?;
    assert!(layer.verify_shared_k2(0..SHARED_UNITS + 1).is_err());
    for at in [channel(1) + 256, blocks + BLOCK] {
        layer.data[at] ^= 1;
        assert!(format!("{:#}", layer.verify_shared_k2(0..2).unwrap_err()).contains("proj 1"));
        layer.data[at] ^= 1;
    }
    trellis.as_file().write_all_at(&[0], shared_k2_unit_offset(2, 1)?)?;
    layer.verify_shared_k2(0..1)?;
    assert!(format!("{:#}", layer.verify_shared_k2(0..2).unwrap_err()).contains("proj 2 unit 1 xxh64 mismatch"));
    layer.shared_k2 = None;
    assert!(layer.verify_shared_k2(0..1).is_err());
    Ok(())
}

/// Exercise the unpublished writer's emitted L1 metadata over the unchanged source trellis.
/// The receipt and full compact index are produced by the bounded interoperability runner.
#[test]
#[ignore = "requires explicit L1 writer receipt and authenticated community index"]
fn bounded_real_layer_one() -> Result<()> {
    use crate::plan::exlr8::residency::pmul1x::PmulRankData;
    use std::io::Write;
    #[derive(Deserialize)]
    struct Sample {
        expert: usize,
        projection: usize,
        unit: usize,
        offset: u64,
        checksum: u64,
        sha256: String,
        channel_offset: u64,
        block_offset: u64,
    }
    #[derive(Deserialize)]
    struct Receipt {
        trellis_source: PathBuf,
        compact_index: PathBuf,
        rewritten_header: PathBuf,
        signs_sha256: [String; 2],
        layer_seal: String,
        samples: Vec<Sample>,
    }
    let path = std::env::var_os("CUTEAFD_PMUL1X_L1_RECEIPT").context("L1 writer receipt path")?;
    let receipt: Receipt = serde_json::from_reader(File::open(path)?)?;
    // The writer rewrites 65,536 header bytes only. Get data extents and bytes from the actual blob.
    let source = Shard::open(&receipt.trellis_source)?;
    let mut rewritten = Shard::open(&receipt.rewritten_header)?;
    ensure!(
        source.data_start == rewritten.data_start && rewritten.payload_len == 0,
        "invalid header witness"
    );
    rewritten.payload_len = source.payload_len;
    rewritten.file = source.file;
    let (layer, seal) = Pmul1xLayer::from_trellis_header(
        1,
        receipt.compact_index,
        receipt.trellis_source.clone(),
        rewritten,
    )?;
    ensure!(
        format!("{:x}", sha2::digest::Output::<Sha256>::from(seal)) == receipt.layer_seal,
        "layer seal differs"
    );
    ensure!(
        layer.signs().map(|s| format!("{:x}", Sha256::digest(s))) == receipt.signs_sha256,
        "signed vectors differ"
    );
    ensure!(receipt.samples.len() == 12, "incomplete L1 sample census");
    // Validate all nine affine push entries against the same live unit descriptors on
    // whole RTX, TP2 RTX and TP6 Spark. Resolving addresses here reads no trellis bytes.
    use crate::push_load::builder::{Builder, Destination, PmulSources};
    let sources = PmulSources::from_layer(&layer)?;
    let other = PmulRankData::layout(2, 1, 0)?;
    let bytes = other.resident_bytes() as u64;
    ensure!(
        sources
            .append(
                &mut Builder::new(Path::new("/"), vec![bytes]),
                &other,
                Destination {
                    rank: 0,
                    offset: 0,
                    bytes
                }
            )
            .is_err(),
        "PMUL push accepted a different layer"
    );
    for world in [1, 2, 6] {
        for rank in 0..world {
            let layout = PmulRankData::layout(1, world, rank)?;
            let region = layout.resident_bytes() as u64;
            let mut arenas = vec![0; world];
            arenas[rank] = region;
            let mut builder = Builder::new(Path::new("/"), arenas);
            sources.append(
                &mut builder,
                &layout,
                Destination {
                    rank: rank as u32,
                    offset: 0,
                    bytes: region,
                },
            )?;
            let checked = builder.finish()?;
            ensure!(
                checked.plan.entries.len() == 9,
                "PMUL projected push plan must have nine entries"
            );
            let owned = layout.loads(&layer)?;
            for sample in &receipt.samples {
                let Some(load) = owned.iter().find(|l| {
                    l.expert == sample.expert
                        && l.projection == sample.projection
                        && l.unit == sample.unit
                }) else {
                    continue;
                };
                for (component, dst) in load.source.iter().zip(load.destination) {
                    let mut matches = 0;
                    for entry in &checked.plan.entries {
                        if Path::new("/").join(&checked.plan.files[entry.file as usize])
                            != component.path
                        {
                            continue;
                        }
                        let pattern = &checked.plan.patterns[entry.pattern as usize];
                        for (src_off, dst_off) in pattern.runs() {
                            let start = entry.src_base + src_off;
                            if component.offset >= start
                                && component.offset + component.bytes as u64
                                    <= start + u64::from(pattern.run)
                                && entry.dst_base + dst_off + (component.offset - start)
                                    == dst as u64
                            {
                                matches += 1;
                            }
                        }
                    }
                    ensure!(
                        matches == 1,
                        "PMUL push source or destination differs from mount at rank {rank} TP{world}"
                    );
                }
            }
        }
    }
    let mut verified = 0;
    for rank in 0..6 {
        let layout = PmulRankData::layout(1, 6, rank)?;
        let plan = PmulRankData::bounded_layer(layout, &layer, &receipt.layer_seal)?;
        let budget = plan.mount_budget();
        ensure!(
            budget.host_peak()? == plan.host_bytes()? + budget.index_bytes,
            "L1 rank host peak differs"
        );
        for sample in &receipt.samples {
            let Some(load) = plan.loads.iter().find(|l| {
                l.expert == sample.expert
                    && l.unit == sample.unit
                    && l.projection == sample.projection
            }) else {
                continue;
            };
            ensure!(
                load.source[0].offset == sample.offset
                    && load.source[1].offset == sample.channel_offset
                    && load.source[2].offset == sample.block_offset
                    && load.format.checksum == sample.checksum,
                "L1 residency descriptors differ"
            );
            let mut staged = vec![0; load.staging_bytes()];
            load.read(&mut staged)?;
            ensure!(
                format!("{:x}", Sha256::digest(&staged)) == sample.sha256,
                "L1 staged source or scales differ"
            );
            if verified == 0 {
                // Flip a single bit in a private copy of this genuine trellis unit.
                let mut changed =
                    tempfile::NamedTempFile::new_in(layer.index_path.parent().unwrap())?;
                staged[0] ^= 1;
                changed.write_all(&staged[..UNIT_BYTES])?;
                let mut bad = load.clone();
                bad.source[0].path = changed.path().to_owned();
                bad.source[0].offset = 0;
                let err = bad.read(&mut staged).unwrap_err();
                ensure!(
                    err.to_string().contains("checksum differs"),
                    "unexpected corrupt-unit refusal: {err}"
                );
            }
            verified += 1;
        }
    }
    ensure!(
        verified == receipt.samples.len(),
        "rank maps did not cover every sampled source unit exactly once"
    );
    eprintln!(
        "L1 native layer seal {} matched {} source unit/scale digests",
        receipt.layer_seal,
        receipt.samples.len()
    );
    Ok(())
}
