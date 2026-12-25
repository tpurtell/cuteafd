use super::*;
fn rgb(width: u32, height: u32) -> RgbImage {
    RgbImage {
        width,
        height,
        data: (0..width as usize * height as usize * 3)
            .map(|i| (i % 251) as u8)
            .collect(),
    }
}
#[test]
fn padding_content_identity_does_not_collide_with_black_pixels() {
    let encoder=EncoderId([0;32]);let processor=PreprocessId([1;32]);
    let grid=ImageGrid {t:1,h:2,w:2};let rgb=vec![0;40*40*3];
    let full=cuteafd_core::media::ImagePixels::full(40,40);
    let legacy=PreparedImage::key_for(encoder,processor,grid,&rgb);
    assert_eq!(PreparedImage::key_for_pixels(encoder,processor,grid,&rgb,full).unwrap(),legacy);
    let padded=cuteafd_core::media::ImagePixels {source:[39,39],content:[0,0,39,39],..full};
    let key=PreparedImage::key_for_pixels(encoder,processor,grid,&rgb,padded).unwrap();assert_ne!(key,legacy);
    let shifted=cuteafd_core::media::ImagePixels {content:[1,1,39,39],..padded};
    assert_ne!(PreparedImage::key_for_pixels(encoder,processor,grid,&rgb,shifted).unwrap(),key);
}

#[test]
fn keys_cover_pixels_geometry_policy_revision_numerics_and_arch() {
    let config = ProcessorConfig::for_family(ImageFamily::Mimo);
    let headers = std::collections::BTreeMap::from([(
        "visual.w".into(),
        serde_json::json!({"dtype":"BF16","shape":[4,8]}),
    )]);
    let encoder = EncoderId::derive("mimo", "rev", &headers, 1, 120);
    let a = config.prepare_rgb(rgb(64, 64), encoder).unwrap();
    assert_eq!(a.key, config.prepare_rgb(rgb(64, 64), encoder).unwrap().key);
    for other in [
        EncoderId::derive("mimo", "other", &headers, 1, 120),
        EncoderId::derive("mimo", "rev", &headers, 2, 120),
        EncoderId::derive("mimo", "rev", &headers, 1, 121),
    ] {
        assert_ne!(a.key, config.prepare_rgb(rgb(64, 64), other).unwrap().key);
    }
    let mut changed = rgb(64, 64);
    changed.data[0] ^= 1;
    assert_ne!(a.key, config.prepare_rgb(changed, encoder).unwrap().key);
    assert_ne!(
        a.key,
        config
            .with_detail(true)
            .prepare_rgb(rgb(64, 64), encoder)
            .unwrap()
            .key
    );
    assert_ne!(
        config.id(),
        ProcessorConfig {
            decode: DecodePolicy {
                exif_transpose: false,
                ..Default::default()
            },
            ..config.clone()
        }
        .id()
    );
    assert_ne!(
        a.key,
        config.prepare_rgb(rgb(32, 128), encoder).unwrap().key
    );
}
#[test]
fn ling_still_matches_bailingmm2_pil_patch_bytes() {
    // inclusionAI/Ling-3.2-flash e3042e5f, BailingMM2ImageProcessor._preprocess
    // on rgb(95, 65), Pillow 12.3 bicubic and pinned Transformers normalization.
    let config = ProcessorConfig::for_family(ImageFamily::LingStill);
    let image = config.prepare_rgb(rgb(95, 65), EncoderId([0; 32])).unwrap();
    assert_eq!((image.grid.t, image.grid.h, image.grid.w), (1, 4, 6));
    assert_eq!(image.tokens, 6);
    let mut hash = Sha256::new();
    for value in image.patches(&config).unwrap() {
        hash.update(value.to_le_bytes());
    }
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "10821f15536537afb9b111ed91a69d8a46b3e12dd2845aa557aa6149f5e66808"
    );
}

#[test]
fn official_budgets_caps_and_patch_layout() {
    for family in [ImageFamily::Mimo, ImageFamily::Qwen, ImageFamily::LingStill, ImageFamily::GlmFlash, ImageFamily::Glm54] {
        let config = ProcessorConfig::for_family(family);
        let image = config
            .prepare_rgb(rgb(6000, 4000), EncoderId([0; 32]))
            .unwrap();
        assert!(image.tokens <= config.max_image_tokens);
        let low = config
            .with_detail(true)
            .prepare_rgb(rgb(1000, 600), EncoderId([0; 32]))
            .unwrap();
        assert!(low.tokens <= 256);
        let patches = low.patches(&config).unwrap();
        assert_eq!(
            patches.len(),
            low.grid.h as usize * low.grid.w as usize * 3 * 2 * config.patch.pow(2) as usize
        );
        let p2 = config.patch.pow(2) as usize;
        assert_eq!(&patches[..p2], &patches[p2..2 * p2]);
    }
    assert!(ProcessorConfig::for_family(ImageFamily::Qwen)
        .resize_shape(1, 201)
        .is_err());
    assert!(ProcessorConfig::for_family(ImageFamily::Mimo)
        .resize_shape(0, 1)
        .is_err());
}
#[test]
fn qwen_snapshot_pixel_budget_cannot_raise_the_family_cap() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("preprocessor_config.json"),
        r#"{"min_pixels":65536,"max_pixels":16777216}"#).unwrap();
    let config = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Qwen).unwrap();
    assert_eq!(config.max_image_tokens, QWEN_MAX_IMAGE_TOKENS);
    assert_eq!(config.effective_max(), 1024 * 32 * 32);
    let low = config.with_detail(true);
    assert_eq!(low.max_image_tokens, 256);
    assert_eq!(low.effective_max(), 256 * 32 * 32);
    let mut old = config.clone();
    old.max_image_tokens = 4096;
    assert_ne!(old.id(), config.id());
    assert_eq!(ProcessorConfig::for_family(ImageFamily::Mimo).max_image_tokens, 4096);
    assert_eq!(ProcessorConfig::for_family(ImageFamily::GlmFlash).max_image_tokens, 4096);
}
#[test]
fn snapshot_processor_overrides_defaults_and_rejects_bad_config() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"processor_config":{"min_pixels":8192}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("preprocessor_config.json"),
        r#"{"min_pixels":3136,"max_pixels":12845056}"#,
    )
    .unwrap();
    let config = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mimo).unwrap();
    assert_eq!(config.min_pixels, 3136);
    std::fs::write(
        dir.path().join("preprocessor_config.json"),
        r#"{"patch_size":0}"#,
    )
    .unwrap();
    assert!(ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mimo).is_err());
}
#[test]
fn glm_reads_standard_nested_image_processor_without_video_parameters() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), r#"{
        "image_processor":{"patch_size":14,"temporal_patch_size":2,"merge_size":2,
            "min_image_tokens":32,"max_image_tokens":2000,"image_mean":[0.1,0.2,0.3]},
        "video_processor":{"patch_size":99,"max_image_tokens":240000}
    }"#).unwrap();
    let config = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::GlmFlash).unwrap();
    assert_eq!((config.patch, config.temporal, config.merge), (14, 2, 2));
    assert_eq!((config.min_pixels, config.max_pixels), (32, 2000));
    assert_eq!(config.mean, [0.1, 0.2, 0.3]);
    assert!(ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mimo).is_err());
    for invalid in [r#"{}"#, r#"{"image_processor":[]}"#,
        r#"{"image_processor":{"patch_size":0}}"#] {
        std::fs::write(dir.path().join("processor_config.json"), invalid).unwrap();
        assert!(ProcessorConfig::from_snapshot(dir.path(), ImageFamily::GlmFlash).is_err());
    }
}
/// GLM-5.4 ships GLM Flash's processor_config.json byte for byte. Only the budget we admit differs.
#[test]
fn glm54_prepares_like_flash_and_admits_the_whole_budget() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), r#"{"image_processor":{
        "patch_size":14,"temporal_patch_size":2,"merge_size":2,"min_image_tokens":16,"max_image_tokens":8000}}"#).unwrap();
    let load = |family| ProcessorConfig::from_snapshot(dir.path(), family).unwrap();
    let (flash, glm54) = (load(ImageFamily::GlmFlash), load(ImageFamily::Glm54));
    assert_eq!((flash.max_image_tokens, glm54.max_image_tokens), (4096, 8000));
    let id = EncoderId([0; 32]);
    for (width, height) in [(640, 480), (31, 900), (1, 1), (1500, 2000)] {
        let (a, b) = (flash.prepare_rgb(rgb(width, height), id).unwrap(), glm54.prepare_rgb(rgb(width, height), id).unwrap());
        assert_eq!((a.grid, a.pixels, a.tokens), (b.grid, b.pixels, b.tokens), "{width}x{height}");
        assert_eq!(a.rgb8, b.rgb8, "{width}x{height}");
        assert_eq!(a.patches(&flash).unwrap(), b.patches(&glm54).unwrap(), "{width}x{height}");
    }
    // 6000x4000 needs shrinking under both budgets.
    let (a, b) = (flash.prepare_rgb(rgb(6000, 4000), id).unwrap(), glm54.prepare_rgb(rgb(6000, 4000), id).unwrap());
    assert!(a.tokens <= 4096 && b.tokens > 7600 && b.tokens <= 8000, "{} {}", a.tokens, b.tokens);
}
#[test]
fn muse_processor_reads_native_config_and_temporal_raster_patches() {
    let dir = tempfile::tempdir().unwrap();
    let document = serde_json::json!({"image_processor": {
        "patch_size":14, "merge_size":2, "temporal_patch_size":2,
        "max_image_tokens":4096, "resample":1, "image_mean":[0.5,0.5,0.5],
        "image_std":[0.5,0.5,0.5], "do_rescale":true, "rescale_factor":1.0/255.0
    }});
    std::fs::write(dir.path().join("processor_config.json"), serde_json::to_vec(&document).unwrap()).unwrap();
    let config = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Muse).unwrap();
    assert_eq!(config.resample, Resample::Lanczos);
    assert_eq!(config.resize_shape(55, 55).unwrap(), (28, 28));
    assert_eq!(config.resize_shape(57, 57).unwrap(), (84, 84));
    assert_eq!(config.resize_shape(100, 100).unwrap(), (112, 112));
    let image = config.prepare_rgb(rgb(84, 56), EncoderId([0; 32])).unwrap();
    assert_eq!((image.grid.h, image.grid.w, image.tokens), (4, 6, 6));
    let patches = image.patches(&config).unwrap();
    for row in 0..4usize {
        for column in 0..6usize {
            for temporal in 0..2 {
                for channel in 0..3 {
                    for py in 0..14 {
                        for px in 0..14 {
                            let input = image.rgb8[(((row*14+py)*84+column*14+px)*3)+channel];
                            let value = (f64::from(input) / 255.0) as f32;
                            let at = (((row*6+column)*2+temporal)*3+channel)*196+py*14+px;
                            assert_eq!(patches[at], (value-0.5)/0.5);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(config.with_detail(true).effective_max(), 256);
    // Match the official fallback geometry, but reject its unsupported output
    // before resize or encoder allocation for pathological aspect ratios.
    assert!(config.prepare_rgb(rgb(1_000_000, 1), EncoderId([0; 32])).is_err());
    let mut bad = document;
    bad["image_processor"]["do_rescale"] = serde_json::json!(false);
    std::fs::write(dir.path().join("processor_config.json"), serde_json::to_vec(&bad).unwrap()).unwrap();
    assert!(ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Muse).is_err());
}

#[test]
fn span_expansion_rejects_literal_markers_and_preserves_native_ids() {
    let config = serde_json::json!({"image_token_id":12,"vision_start_token_id":11,"vision_end_token_id":13});
    let expander = SpanExpander::from_config(&config, 100).unwrap();
    let glm_config = serde_json::json!({"image_token_id":12,"image_start_token_id":11,"image_end_token_id":13});
    let glm = SpanExpander::from_config(&glm_config, 100).unwrap();
    assert_eq!((glm.placeholder, glm.start, glm.end), (12, 11, 13));
    let image = ProcessorConfig::for_family(ImageFamily::Mimo)
        .prepare_rgb(rgb(64, 64), EncoderId([0; 32]))
        .unwrap();
    let expanded = expander
        .expand(&[1, 11, 12, 13, 2], &[image.clone()], 128)
        .unwrap();
    assert_eq!(expanded.tokens, [1, 11, 12, 12, 12, 12, 13, 2]);
    assert_eq!(
        expanded.media,
        [MediaSpan {
            start: 2,
            len: 4,
            key: image.key.into()
        }]
    );
    assert!(expander.expand(&[1, 12, 2], &[image.clone()], 128).is_err());
    assert!(expander.expand(&[11, 12, 13], &[], 128).is_err());
    let full = expander.expand(&[11, 12, 13], &[image.clone()], 128).unwrap().tokens.len();
    refuses_past(full, |context| expander.expand(&[11, 12, 13], &[image.clone()], context));
    assert!(expander.expand(&[101, 11, 12, 13], &[image], 128).is_err());
    assert!(SpanExpander {
        placeholder: 101,
        ..expander
    }
    .expand(&[], &[], 128)
    .is_err());
    assert!(SpanExpander {
        start: 12,
        ..expander
    }
    .expand(&[], &[], 128)
    .is_err());
}

#[test]
fn mixed_audio_image_spans_use_final_offsets_and_checkpoint_markers() {
    use super::audio::prepare_pcm;
    let config = serde_json::json!({"image_token_id":12,"vision_start_token_id":11,"vision_end_token_id":13,
        "audio_token_id":22,"audio_start_token_id":21,"audio_end_token_id":23});
    let image = ProcessorConfig::for_family(ImageFamily::Mimo)
        .prepare_rgb(rgb(64, 64), EncoderId([0; 32])).unwrap();
    let clip = prepare_pcm(vec![0.0; 4800], EncoderId([0; 32])).unwrap();
    let native = [1, 21, 22, 23, 11, 12, 13, 21, 22, 23, 2];
    let expanded = SpanExpander::expand_media(&config, 100, &native, &[image.clone()], &[clip.clone(), clip.clone()], 32).unwrap();
    assert_eq!(expanded.tokens, [1, 21, 22, 22, 23, 11, 12, 12, 12, 12, 13, 21, 22, 22, 23, 2]);
    assert_eq!(expanded.media, [MediaSpan { start: 2, len: 2, key: clip.key.into() },
        MediaSpan { start: 6, len: 4, key: image.key.into() }, MediaSpan { start: 12, len: 2, key: clip.key.into() }]);
    assert!(SpanExpander::expand_media(&config, 100, &native, &[image.clone()], &[clip.clone()], 32).is_err());
    refuses_past(expanded.tokens.len(), |context|
        SpanExpander::expand_media(&config, 100, &native, &[image.clone()], &[clip.clone(), clip.clone()], context));
    assert!(SpanExpander::expand_media(&config, 100, &[22], &[], &[clip.clone()], 32).is_err());
    let mut bad = clip.clone(); bad.geometry.tokens += 1;
    assert!(SpanExpander::expand_media(&config, 100, &[21,22,23], &[], &[bad], 32).is_err());
    let old = SpanExpander::from_config(&config, 100).unwrap().expand(&[11,12,13], &[image.clone()], 32).unwrap();
    let new = SpanExpander::expand_media(&config, 100, &[11,12,13], &[image], &[], 32).unwrap();
    assert_eq!(old.tokens, new.tokens); assert_eq!(old.media, new.media);
    let text = SpanExpander::expand_media(&config, 100, &[1,2,3], &[], &[], 32).unwrap();
    assert_eq!(text.tokens, [1,2,3]); assert!(text.media.is_empty());
}

#[test]
fn decode_policy_and_header_admission() {
    let rgba = image::RgbaImage::from_raw(2, 1, vec![10, 20, 30, 0, 100, 150, 200, 128]).unwrap();
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(rgba)
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let encoded = encoded.into_inner();
    assert_eq!(
        decode(&encoded, DecodePolicy::default()).unwrap().data,
        [10, 20, 30, 100, 150, 200]
    );
    assert_eq!(
        decode(
            &encoded,
            DecodePolicy {
                alpha: AlphaPolicy::White,
                ..Default::default()
            }
        )
        .unwrap()
        .data,
        [255, 255, 255, 177, 202, 227]
    );
    assert!(decode_bounded(&encoded, DecodePolicy::default(), 5).is_err());
    assert!(decode_bounded(&encoded, DecodePolicy::default(), 6).is_ok());
}

#[test]
fn alpha_preserving_decode_charges_rgba_and_defers_composite() {
    let data=vec![10,20,30,0,100,150,200,128];
    let image=image::RgbaImage::from_raw(2,1,data.clone()).unwrap();
    let mut encoded=std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(image).write_to(&mut encoded,image::ImageFormat::Png).unwrap();
    let encoded=encoded.into_inner();
    assert!(decode_pixels_bounded(&encoded,DecodePolicy::default(),7).is_err());
    let decoded=decode_pixels_bounded(&encoded,DecodePolicy::default(),8).unwrap();
    assert_eq!(decoded.dimensions(),[2,1]);assert_eq!(decoded.bytes(),8);
    assert_eq!(decoded,DecodedPixels::Rgba {width:2,height:1,data});
    assert_eq!(decoded.clone().into_rgb(AlphaPolicy::Drop),decode(&encoded,DecodePolicy::default()).unwrap());
    assert_eq!(decoded.clone().into_rgb(AlphaPolicy::White),decode(&encoded,DecodePolicy {alpha:AlphaPolicy::White,..Default::default()}).unwrap());
    assert_eq!(decoded.checkerboard().data,[204,204,204,152,177,202]);
}

#[test]
fn png_xmp_orientation_matches_pillow_fallback() {
    let image = image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let mut encoded = encoded.into_inner();
    let payload = b"XML:com.adobe.xmp\0\0\0\0\0<tiff:Orientation>6</tiff:Orientation>";
    let mut chunk = (payload.len() as u32).to_be_bytes().to_vec();
    chunk.extend_from_slice(b"iTXt");
    chunk.extend_from_slice(payload);
    let mut crc = !0u32;
    for byte in &chunk[4..] {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    chunk.extend_from_slice(&(!crc).to_be_bytes());
    // Insert metadata before IDAT, after the fixed-length IHDR chunk.
    encoded.splice(33..33, chunk);
    let decoded = decode(&encoded, DecodePolicy::default()).unwrap();
    assert_eq!((decoded.width, decoded.height), (1, 2));
    assert_eq!(decoded.data, [1, 2, 3, 4, 5, 6]);
    let unrotated = decode(&encoded, DecodePolicy { exif_transpose: false, ..Default::default() }).unwrap();
    assert_eq!((unrotated.width, unrotated.height), (2, 1));
}


#[test]
fn legacy_processor_serialization_and_ids_stay_bicubic() {
    for family in [ImageFamily::Mimo, ImageFamily::Qwen, ImageFamily::GlmFlash] {
        let config = ProcessorConfig::for_family(family);
        let serialized = serde_json::to_vec(&config).unwrap();
        assert!(!String::from_utf8_lossy(&serialized).contains("resample"));
        let mut legacy = Sha256::new();
        legacy.update(b"cuteafd-preprocess-v1:pillow-bicubic");
        legacy.update(&serialized);
        assert_eq!(config.id(), PreprocessId(legacy.finalize().into()));
        let restored: ProcessorConfig = serde_json::from_slice(&serialized).unwrap();
        assert_eq!(restored.resample, Resample::Bicubic);
        assert_eq!(restored.id(), config.id());
        let mut lanczos = config.clone();
        lanczos.resample = Resample::Lanczos;
        assert_ne!(lanczos.id(), config.id());
        assert!(String::from_utf8_lossy(&serde_json::to_vec(&lanczos).unwrap()).contains("Lanczos"));
    }
}

fn mistral_processor() -> ProcessorConfig {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), include_str!(
        "../../../cuteafd-loader/src/families/mistral_large4/official-processor-config.json")).unwrap();
    ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mistral).unwrap()
}

/// The checkpoint's own processor_config.json (@f12dabdc): PixtralImageProcessor,
/// patch 14, spatial merge 2, longest edge 1540, CLIP mean/std, bicubic.
#[test]
fn mistral_processor_reads_the_checkpoint_pixtral_config() {
    let config = mistral_processor();
    assert_eq!((config.family, config.patch, config.merge, config.max_pixels), (ImageFamily::Mistral, 14, 2, 1540));
    assert_eq!(config.max_image_tokens, 55 * 56);
    assert_eq!(config.resample, Resample::Bicubic);
    assert_eq!(config.mean, CLIP_MEAN);
    let low = config.with_detail(true);
    assert_eq!((low.max_pixels, low.max_image_tokens), (15 * 28, 15 * 16));
    assert!(low.max_image_tokens <= 256);
    let image = low.prepare_rgb(rgb(4000, 3000), EncoderId([0; 32])).unwrap();
    assert!(image.tokens <= 256);
}

#[test]
fn mistral_processor_reads_consolidated_nemochonk_params_without_processor_config() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("params.json"),
        serde_json::json!({
            "dim": 3072,
            "vision_encoder": {
                "patch_size": 14,
                "spatial_merge_size": 2,
                "image_size": 1540,
                "max_image_size": 1540
            }
        })
        .to_string(),
    )
    .unwrap();
    let from_params = ProcessorConfig::from_snapshot(dir.path(), ImageFamily::Mistral).unwrap();
    let official = mistral_processor();
    assert_eq!(from_params.family, official.family);
    assert_eq!(from_params.patch, official.patch);
    assert_eq!(from_params.merge, official.merge);
    assert_eq!(from_params.max_pixels, official.max_pixels);
    assert_eq!(from_params.max_image_tokens, official.max_image_tokens);
    assert_eq!(from_params.resample, official.resample);
    assert_eq!(from_params.mean, official.mean);
    assert_eq!(from_params.std, official.std);
    assert_eq!(from_params.id(), official.id());
}

/// Token layout against mistral_common 1.13.0's ImageEncoder (`([img] * w +
/// [img_break]) * h`, last -> img_end) for 264 sizes; grids follow HF's
/// Pixtral resize (floor on downscale), which differs from mistral_common's
/// round on some oversized images, so those use the HF grid and the
/// mistral_common layout rule.
#[test]
fn mistral_spans_match_mistral_common_layout_on_hf_grids() {
    use sha2::{Digest, Sha256};
    let oracle: serde_json::Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/media/mistral-span-oracle.json")).unwrap();
    let config = mistral_processor();
    let expander = MistralSpanExpander { image: 10, row_break: 12, end: 13, merge: 2, vocabulary: 100 };
    let (mut checked, mut divergent) = (0, 0);
    for (index, case) in oracle["cases"].as_array().unwrap().iter().enumerate() {
        let [h, w, mc, hf, digest] = case.as_array().unwrap().as_slice() else { panic!() };
        let (h, w) = (h.as_u64().unwrap() as u32, w.as_u64().unwrap() as u32);
        let grid = |g: &serde_json::Value| (g[0].as_u64().unwrap() as u32, g[1].as_u64().unwrap() as u32);
        let (hf, mc) = (grid(hf), grid(mc));
        // HF floors a 1-pixel side to 0 at extreme aspect; the engine clamps to one cell as mistral_common does.
        let expected = (hf.0.max(1), hf.1.max(1));
        let (rh, rw) = config.resize_shape(h, w).unwrap();
        assert_eq!((rh / 28, rw / 28), expected, "{h}x{w}");
        let image = if index == 0 || index == 132 || index + 1 == oracle["cases"].as_array().unwrap().len() {
            config.prepare_rgb(rgb(w, h), EncoderId([0; 32])).unwrap()
        } else {
            PreparedImage { key: cuteafd_core::ImageKey([0; 32]), encoder: EncoderId([0; 32]),
                processor: PreprocessId([0; 32]), grid: ImageGrid { t: 1, h: rh / config.patch, w: rw / config.patch },
                rgb8: std::sync::Arc::from([]), pixels:cuteafd_core::media::ImagePixels::full(rw,rh), tokens: (expected.0 * (expected.1 + 1)) as usize }
        };
        let expanded = expander.expand(&[1, 10, 2], std::slice::from_ref(&image), 1 << 20).unwrap();
        let span = &expanded.tokens[1..expanded.tokens.len() - 1];
        assert_eq!(expanded.media[0].len, span.len());
        if expected == mc {
            let text = format!("[{}]", span.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
            assert_eq!(hex(&Sha256::digest(text.as_bytes())[..8]), digest.as_str().unwrap(), "{h}x{w}");
            checked += 1;
        } else {
            divergent += 1;
        }
    }
    assert!(checked >= 250, "{checked} checked, {divergent} divergent");
}

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

#[test]
fn mistral_expansion_refuses_bare_markers_and_mismatched_spans() {
    let config = mistral_processor();
    let image = config.prepare_rgb(rgb(56, 84), EncoderId([0; 32])).unwrap();
    assert_eq!((image.grid.h, image.grid.w, image.tokens), (6, 4, 3 * 3));
    let expander = MistralSpanExpander { image: 10, row_break: 12, end: 13, merge: 2, vocabulary: 100 };
    let expanded = expander.expand(&[1, 10, 2, 10], &[image.clone(), image.clone()], 64).unwrap();
    assert_eq!(expanded.tokens, [1, 10, 10, 12, 10, 10, 12, 10, 10, 13, 2, 10, 10, 12, 10, 10, 12, 10, 10, 13]);
    assert_eq!(expanded.media.iter().map(|m| (m.start, m.len)).collect::<Vec<_>>(), [(1, 9), (11, 9)]);
    for bad in [&[1, 12, 10][..], &[13, 10]] {
        assert!(expander.expand(bad, std::slice::from_ref(&image), 64).is_err());
    }
    assert!(expander.expand(&[10], &[], 64).is_err());
    let full = expander.expand(&[10], std::slice::from_ref(&image), 64).unwrap().tokens.len();
    refuses_past(full, |context| expander.expand(&[10], std::slice::from_ref(&image), context));
    let mut wrong = image.clone();
    wrong.tokens += 1;
    assert!(expander.expand(&[10], &[wrong], 64).is_err());
}

#[test]
fn every_family_resolves_default_and_explicit_span_without_raising_ceiling() {
    for (family,default,ceiling) in [
        (ImageFamily::Mimo,4096,None),(ImageFamily::Qwen,1024,Some(1024)),
        (ImageFamily::LingStill,4096,Some(4096)),
        (ImageFamily::GlmFlash,4096,None),(ImageFamily::Glm54,8000,Some(8000)),(ImageFamily::Muse,4096,None),
        (ImageFamily::Mistral,3080,Some(3080)),(ImageFamily::Inkling2,4096,None),
        (ImageFamily::Step5,4096,None),(ImageFamily::MiniMax,576,Some(576)),
        (ImageFamily::Kimi,16698,Some(16698))] {
        let config=ProcessorConfig::for_family(family);
        assert_eq!(config.resolved_span_cap(None).unwrap(),default);
        assert_eq!(config.architectural_span_ceiling(),ceiling);
        assert_eq!(config.resolved_span_cap(Some(64)).unwrap(),64);
        assert_eq!(config.resolved_span_cap(Some(20000)).unwrap(),ceiling.unwrap_or(20000));
        assert!(config.resolved_span_cap(Some(0)).is_err());
    }
}

#[test]
fn ling_span_policy_cannot_raise_the_admitted_tower_capacity() {
    let mut config = ProcessorConfig::for_family(ImageFamily::LingStill);
    config.max_image_tokens = 64;
    assert_eq!(config.architectural_span_ceiling(), Some(64));
    assert_eq!(config.resolved_span_cap(None).unwrap(), 64);
    assert_eq!(config.resolved_span_cap(Some(4096)).unwrap(), 64);
    assert_eq!(config.resolved_span_cap(Some(32)).unwrap(), 32);
}

#[test]
fn pe_normalization_identity_keys_both_inkling_round_boundaries() {
    let inkling=ProcessorConfig::for_family(ImageFamily::Inkling2);
    let parameters=inkling.normalization_parameters();
    assert_eq!(parameters[..3].iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        [0x3ef6813a,0x3eea685e,0x3ed100ff]);
    assert_eq!(parameters[3..6].iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        [0x3e8989d0,0x3e85c974,0x3e8d32a8]);
    assert_eq!(parameters[6..9].iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        [0x3e8989d0,0x3e85c974,0x3e8d32a8]);
    // Both decimal std blocks round to identical f32 values. Keep both: the
    // native owner normalizes, rounds to BF16, then applies the encoder remap.
    assert_eq!(&parameters[3..6],&parameters[6..9]);
    assert!(parameters[9..].iter().all(|v|v.to_bits()==0));
    assert!(inkling.normalization_source().unwrap().contains("sha256="));
    let step=ProcessorConfig::for_family(ImageFamily::Step5);
    assert_eq!(step.merge,4);assert_eq!(step.resample,Resample::Bilinear);
    assert_eq!(&step.normalization_parameters()[..3],&parameters[..3]);
    assert_ne!(inkling.id(),step.id());
    for family in [ImageFamily::Mimo,ImageFamily::Qwen,ImageFamily::GlmFlash,ImageFamily::Muse,ImageFamily::Mistral] {
        let config=ProcessorConfig::for_family(family);let table=config.normalization_parameters();
        for i in 0..768 {let c=i/256;let value=((i%256) as f64*(1.0/255.0)) as f32;
            assert_eq!(table[i].to_bits(),((value-config.mean[c] as f32)/config.std[c] as f32).to_bits());}
    }
}

#[test]
fn every_family_has_one_span_geometry_for_serving_and_probes() {
    use ImageFamily::*;
    for family in [Mimo, Qwen, LingStill, GlmFlash, Glm54, Muse, Mistral, Inkling2, Step5, Kimi, MiniMax, Hy4Flash] {
        let geometry = family.token_geometry();
        assert_eq!(ProcessorConfig::for_family(family).token_geometry(), geometry, "{family:?}");
        assert_eq!(geometry.row_markers == 1, matches!(family, Mistral | Hy4Flash), "{family:?}");
    }
    // Hy4's 32x32 patch grid is 16 merged rows of 16 tokens plus a newline each.
    assert_eq!(Hy4Flash.token_geometry().extent([1, 32, 32]).map(|(_, _, rows)| rows), Some(272));
}

/// A prompt expanding to `full` tokens may fill the context. One token less is refused with the
/// whole length and the longest prompt that still leaves room for output.
pub(super) fn refuses_past(full: usize, expand: impl Fn(usize) -> Result<ExpandedMediaPrompt>) {
    assert_eq!(expand(full).unwrap().tokens.len(), full);
    for context in [full - 1, full - 2] {
        let Err(MediaError::TooLong(long)) = expand(context) else { panic!("context {context} accepts {full} tokens") };
        assert_eq!((long.tokens, long.maximum), (full, context - 1));
    }
}
