use serde_json::Value;
    fn lithos() -> Value {
        serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/kimi_k3/fixtures/lithos-dspark-config.json")).unwrap()
    }

    fn qwen() -> Value {
        json!({"architectures":["DSparkDraftModel"], "hidden_size":5120, "intermediate_size":10240,
            "num_hidden_layers":5,"num_attention_heads":40,"num_key_value_heads":8,"head_dim":128,
            "rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"yarn","rope_theta":10000000.0,
                "factor":32.0,"original_max_position_embeddings":8192,"beta_fast":32.0,"beta_slow":1.0},
            "vocab_size":248320,"hidden_act":"silu","layer_types":["full_attention","full_attention",
                "full_attention","full_attention","full_attention"],"sliding_window":null,"block_size":7,
            "markov_rank":256,"markov_head_type":"vanilla","enable_confidence_head":true,
            "confidence_head_with_markov":true,"num_target_layers":64,
            "dflash_config":{"projector_type":"dspark","mask_token_id":248077,"target_layer_ids":[4,16,28,40,52]}})
    }

use cuteafd_loader_plan::formats::block_dspark::*;
use serde_json::json;

    #[test]
    fn shared_window_runtime_has_exact_named_buffers_and_one_arena() -> anyhow::Result<()> {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};
        let root = tempfile::tempdir()?;
        let mut raw = qwen();
        raw["layer_types"] = json!(vec!["sliding_attention";5]);
        raw["sliding_window"] = json!(2048);
        raw["markov_rank"] = json!(512);
        std::fs::write(root.path().join("config.json"),serde_json::to_vec(&raw)?)?;
        let cfg = BlockDsparkConfig::read(root.path())?;
        let shapes = std::cell::RefCell::new(Vec::new());
        block_dspark_weight_recipe(&cfg, |name, shape| {
            shapes.borrow_mut().push(t(name,"BF16",shape)); Ok::<_,anyhow::Error>(())
        }, |parts, cols| { for (name, rows) in parts {
            shapes.borrow_mut().push(t(*name,"BF16",&[*rows,cols])); } Ok(()) })?;
        write_safetensors(&root.path().join("model.safetensors"),&shapes.into_inner());
        let one = BlockDsparkRuntimeLayout::new(root.path(),1,1,188,"test/draft")?;
        let two = BlockDsparkRuntimeLayout::new(root.path(),2,1,188,"test/draft")?;
        assert_eq!(one.weights.views(),two.weights.views());
        assert_eq!(one.buffers.len(),two.buffers.len());
        let total = |layout: &BlockDsparkRuntimeLayout| layout.buffers.iter().map(|(_,n)| *n).sum::<usize>();
        assert_eq!(total(&two)-total(&one),5*2*2048*8*128*2);
        assert_eq!(one.window_mark_bytes()?,(16usize+5*2*2048*8*128*2).div_ceil(256)*256);
        let fp8=BlockDsparkRuntimeLayout::with_kv(root.path(),1,1,188,"test/draft",
            cuteafd_core::GqaPlaneKvLayout::Fp8)?;
        let plane=cuteafd_core::GqaPlaneKvLayout::Fp8.plane_record_bytes(8,128);
        assert_eq!(total(&one)-total(&fp8),5*2*2048*(8*128*2-plane));
        assert_eq!(fp8.window_mark_bytes()?,(16usize+5*2*2048*plane).div_ceil(256)*256);
        assert_eq!(one.weights,fp8.weights);
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        let quant=BlockDsparkRuntimeLayout::with_representation(root.path(),1,1,188,"test/quant",
            cuteafd_core::GqaPlaneKvLayout::Bf16,GlmDraftRepresentation::Fp8Only)?;
        assert!(quant.weights.payload_bytes() < one.weights.payload_bytes());
        assert_eq!(quant.window_mark_bytes()?,one.window_mark_bytes()?);
        assert!(quant.buffers.iter().any(|(name,bytes)|name=="workspace.fp8-linear" && *bytes>0));
        for rank in 0..2 {
            let quant=BlockDsparkRuntimeLayout::for_rank_representation(root.path(),1,1,188,"test/quant",
                cuteafd_core::GqaPlaneKvLayout::Fp8,rank,2,0,GlmDraftRepresentation::Fp8Only)?;
            let native=BlockDsparkRuntimeLayout::for_rank(root.path(),1,1,188,"test/native",
                cuteafd_core::GqaPlaneKvLayout::Fp8,rank,2,0)?;
            assert!(quant.weights.payload_bytes()<native.weights.payload_bytes());
            assert_eq!(quant.weight_requests.iter().filter(|(name,_)|name.ends_with(".payload")).count(),21);
            assert_eq!(quant.window_mark_bytes()?,native.window_mark_bytes()?);
            assert!(quant.buffers.iter().any(|(name,_)|name=="workspace.fp8-linear"));
        }
        let lead=BlockDsparkRuntimeLayout::for_rank(root.path(),1,1,188,"test/draft/1",
            cuteafd_core::GqaPlaneKvLayout::Bf16,0,2,0)?;
        let peer=BlockDsparkRuntimeLayout::for_rank(root.path(),1,1,188,"test/draft/0",
            cuteafd_core::GqaPlaneKvLayout::Bf16,1,2,0)?;
        assert_eq!((lead.config.heads,lead.config.kv_heads,lead.config.intermediate),(20,4,5120));
        assert!(lead.weights.view("markov_head.markov_w1.weight").is_some());
        assert!(peer.weights.view("markov_head.markov_w1.weight").is_none());
        assert!(peer.buffers.iter().all(|(name,_)|!matches!(name.as_str(),"workspace.logits"|"workspace.markov")));
        assert_eq!(lead.weights.view("fc.weight").unwrap().bytes(),one.weights.view("fc.weight").unwrap().bytes());
        assert_eq!(peer.weights.view("fc.weight").unwrap().bytes(),one.weights.view("fc.weight").unwrap().bytes());
        let qkv="layers.0.self_attn.q_proj.weight+layers.0.self_attn.k_proj.weight+layers.0.self_attn.v_proj.weight";
        assert_eq!(lead.weights.view(qkv).unwrap().bytes()*2,one.weights.view(qkv).unwrap().bytes());
        assert_eq!(peer.weights.view("layers.0.self_attn.o_proj.weight").unwrap().bytes()*2,
            one.weights.view("layers.0.self_attn.o_proj.weight").unwrap().bytes());
        for local in [&lead,&peer] {
            let reduction=local.capacity.block_rows*local.config.hidden*2;
            assert_eq!(local.reduction_bytes,reduction);
            assert!(!local.buffers.iter().any(|(name,_)|name.contains("reduc")));
            let demands=local.demands(1);
            assert_eq!(demands.iter().filter(|d|d.group=="block dSpark shared TP2 reduction").count(),1);
            assert_eq!(demands.iter().map(|d|d.bytes).sum::<u64>(),
                local.buffers.iter().map(|(_,n)|*n as u64).sum::<u64>()+reduction as u64
                    +local.exchange_buffers.iter().map(|(_,n)|*n as u64).sum::<u64>());
        }
        for physical_lead in [0,1] {
            for rank in 0..2 {
                let local=BlockDsparkRuntimeLayout::for_rank(root.path(),1,1,188,&format!("test/draft/{rank}"),
                    cuteafd_core::GqaPlaneKvLayout::Bf16,rank,2,physical_lead)?;
                assert_eq!(local.weights.view("markov_head.markov_w1.weight").is_some(),rank==physical_lead);
                assert_eq!(local.buffers.iter().any(|(n,_)|n=="workspace.logits"),rank==physical_lead);
            }
        }
        let paired=cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout::BlockTp2 {
            ranks:Box::new([peer.clone(),lead.clone()]),lead:1 };
        let marks=paired.window_mark_demands(1)?;
        assert_eq!(marks.len(),2);
        assert_eq!(marks[0].gpu,0); assert_eq!(marks[1].gpu,1);
        assert_eq!(marks[0].bytes,peer.window_mark_bytes()? as u64);
        assert_eq!(marks[1].bytes,lead.window_mark_bytes()? as u64);
        assert_eq!(marks.iter().map(|m|m.bytes).sum::<u64>(),paired.window_mark_bytes()? as u64);
        use cuteafd_loader_plan::draft_physical::ShardAxis;
        for rank in 0..2 {
            let mut parts=std::collections::BTreeMap::new();
            block_dspark_rank_recipe(&cfg,rank,2,1,|_,_|Ok(()),|source,cols,axis| {
                for &(name,rows) in source { parts.insert(name.to_owned(),block_dspark_part_ranges(rows,cols,axis,rank,2)?); }
                Ok(())
            })?;
            assert_eq!(parts["layers.0.self_attn.q_proj.weight"].0,rank*2560..(rank+1)*2560);
            for name in ["k_proj","v_proj"] {
                assert_eq!(parts[&format!("layers.0.self_attn.{name}.weight")].0,rank*512..(rank+1)*512);
            }
            for name in ["gate_proj","up_proj"] {
                assert_eq!(parts[&format!("layers.0.mlp.{name}.weight")].0,rank*5120..(rank+1)*5120);
            }
            assert_eq!(parts["layers.0.self_attn.o_proj.weight"].1,rank*2560..(rank+1)*2560);
            assert!(block_dspark_part_ranges(3,4,Some(ShardAxis::Rows),rank,2).is_err());
        }
        assert!(one.demands(1).iter().all(|d| d.gpu == 1 && d.resident_weights.0 == 0));
        assert_eq!(one.buffers.iter().map(|(n,_)| n).collect::<std::collections::BTreeSet<_>>().len(),one.buffers.len());
        assert!(BlockDsparkRuntimeLayout::new(root.path(),1,2,188,"test/draft").is_err());
        Ok(())
    }
    #[test]
    fn lithos_full_pool_and_window_owners_charge_once_in_both_formats() -> anyhow::Result<()> {
        use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
        use cuteafd_core::GqaPlaneKvLayout;
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};
        let root=tempfile::tempdir()?;
        let raw=lithos();
        std::fs::write(root.path().join("config.json"),serde_json::to_vec(&raw)?)?;
        let cfg=BlockDsparkConfig::from_json(&raw)?;
        let tensors=std::cell::RefCell::new(Vec::new());
        block_dspark_weight_recipe(&cfg,|name,shape| {
            tensors.borrow_mut().push(t(name,"BF16",shape));Ok::<_,anyhow::Error>(())
        },|parts,cols| { for (name,rows) in parts { tensors.borrow_mut().push(t(*name,"BF16",&[*rows,cols])); } Ok(()) })?;
        write_safetensors(&root.path().join("model.safetensors"),&tensors.into_inner());
        let body=std::cell::RefCell::new(Vec::new());
        let native=std::cell::RefCell::new(Vec::new());
        block_dspark_weight_recipe(&cfg,|name,shape| {
            native.borrow_mut().push((name.to_owned(),shape.iter().product::<usize>()*2));
            Ok::<_,anyhow::Error>(())
        },|parts,cols| {
            body.borrow_mut().push((parts.iter().map(|(name,_)|*name).collect::<Vec<_>>().join("+"),
                parts.iter().map(|(_,rows)|rows*cols).sum::<usize>()));
            Ok(())
        })?;
        let bf16=block_dspark_arena_requests(root.path(),GlmDraftRepresentation::Bf16Only)?
            .into_iter().collect::<std::collections::BTreeMap<_,_>>();
        let fp8=block_dspark_arena_requests(root.path(),GlmDraftRepresentation::Fp8Only)?
            .into_iter().collect::<std::collections::BTreeMap<_,_>>();
        // The real recipe identifies body matrices; prediction heads never pass
        // through the matrix callback, regardless of their two-dimensional shape.
        assert_eq!(body.borrow().len(),1+cfg.layers*4);
        assert_eq!(body.borrow().iter().map(|(_,n)|n*2).sum::<usize>(),4_330_618_880);
        for (name,elements) in body.borrow().iter() {
            assert_eq!(bf16.get(name),Some(&(elements*2)));
            assert!(!fp8.contains_key(name),"retained BF16 body {name}");
            assert_eq!(fp8.get(&format!("{name}.payload")),Some(elements));
            assert_eq!(fp8.get(&format!("{name}.scales")),Some(&(elements/128*4)));
        }
        for (name,bytes) in native.borrow().iter() {
            assert_eq!(bf16.get(name),Some(&(*bytes).max(256)));
            assert_eq!(fp8.get(name),bf16.get(name),"native auxiliary changed {name}");
            assert!(!fp8.contains_key(&format!("{name}.payload")));
            assert!(!fp8.contains_key(&format!("{name}.scales")));
        }
        for name in ["markov_head.markov_w1.weight","markov_head.markov_w2.weight",
            "confidence_head.proj.weight","confidence_head.proj.bias","markov_norms","inv_freq"] {
            assert!(fp8.contains_key(name),"missing native prediction/derived owner {name}");
            assert_eq!(fp8.get(name),bf16.get(name));
        }
        assert_eq!(fp8.len(),bf16.len()+body.borrow().len());
        for representation in [GlmDraftRepresentation::Bf16Only,GlmDraftRepresentation::Fp8Only] {
            for (kv,per_token) in [(GqaPlaneKvLayout::Bf16,20480),(GqaPlaneKvLayout::Fp8,10880)] {
                let full=BlockDsparkRuntimeLayout::with_context(root.path(),16,8,188,"kimi/draft/1",
                    kv,representation,8192,1<<21,0)?;
                assert_eq!(full.window_mark_bytes()?,0);
                assert!(full.weight_requests.iter().any(|(name,_)|name=="inv_freq"));
                let rings=|l:&BlockDsparkRuntimeLayout|l.buffers.iter().filter(|(name,_)|
                    name.ends_with(".k_ring")||name.ends_with(".v_ring")).map(|(_,n)|n).sum::<usize>();
                assert_eq!(rings(&full),per_token*(1<<21));
                let small=full.with_pool_tokens(64)?;
                assert_eq!(rings(&small),per_token*64);
                assert_eq!(small.weights,full.weights);
                assert_eq!(small.capacity,full.capacity);
                let facts=cuteafd_loader_kimi_k3::placement::families::kimi::draft_layout_facts(
                    &cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftLayout::Block(full.clone()),64,(1<<21)/64,1)?;
                assert_eq!(facts.arenas.len(),1);
                assert_eq!(facts.owners.iter().map(|o|o.bytes_per_page).sum::<u64>(),(per_token*64) as u64);
                assert!(facts.owners.iter().all(|o|o.weights_at_first==0&&o.weights_per_page==0));
                let window=BlockDsparkRuntimeLayout::with_context(root.path(),16,8,188,"kimi/draft/1",
                    kv,representation,8192,1<<21,2048)?;
                assert_eq!(rings(&window),16*2048*per_token);
                assert_eq!(window.with_pool_tokens(64)?,window);
                assert!(window.window_mark_bytes()?>2048*per_token);
                assert!(!window.buffers.iter().any(|(name,_)|name=="context.page-table"));
            }
        }
        Ok(())
    }
