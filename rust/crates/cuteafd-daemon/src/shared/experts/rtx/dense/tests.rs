use crate::shared::experts::rtx::dense::*;
use cuteafd_daemon_shared::shared::experts::rtx::dense::testing::{FakeRank, write_padded_v4_dense_shard};
use anyhow::Result;

    #[test]
    fn native_exlr8_v4_dense_loader_verifies_xxh64_inline_and_fails_closed_on_1byte_flip() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader::plan::{
            checkpoint::{Checkpoint, CheckpointView, CoreView},
            exlr8::v4::{FORMAT, MODEL, SCHEME, TENSOR_PREFIX},
        };
        use std::collections::BTreeMap;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 128 << 20)?;
        }

        let dir = tempfile::tempdir_in(fixture.directory())?;
        crate::test_support::seed_synthetic_kimi_exlr8_v4(dir.path())?;

        let pattern = |seed: u16, rows: usize, cols: usize| -> Vec<u8> {
            (0..rows * cols)
                .flat_map(|i| seed.wrapping_add((i as u16).wrapping_mul(31)).to_le_bytes())
                .collect()
        };
        let embed = pattern(0x3c00, 160, 32); // whole + 32-row tail block (GPU operand + host operand)
        let res_proj = pattern(0x3d00, 1, 32); // Step (block-aligned transform step)
        let q_proj = pattern(0x3e00, 256, 32); // TP2 row-sharded (0..128 / 128..256)
        let o_proj = pattern(0x3f00, 256, 64); // TP2 column-sharded (cols 0..64 / 64..128)
        let b_proj = pattern(0x4000, 96, 32); // TP2 sub-block row-sharded (0..48 / 48..96)
        let step_col = pattern(0x4100, 256, 64); // TP2 partial-width transform Step
        let step_sub = pattern(0x4200, 96, 32); // TP2 sub-block transform Step
        let step_upload_split = pattern(0x4300, 96, 32); // TP2 sub-block pure-Upload Step
        let host_split = pattern(0x4400, 96, 32); // TP2 sub-block host-staged operand
        let norm_1d = pattern(0x4500, 1, 32); // 1D non-matrix tensor in dense/ shard

        let vocab_meta = BTreeMap::from([
            ("format".into(), FORMAT.into()),
            ("scheme".into(), SCHEME.into()),
            ("model".into(), MODEL.into()),
            ("contents".into(), "vocab".into()),
            (
                "hf_names".into(),
                serde_json::json!({
                    "embed_tokens": "language_model.model.embed_tokens",
                    "output_attn_res_proj": "language_model.model.output_attn_res_proj",
                    "norm.weight": "language_model.model.norm.weight",
                })
                .to_string(),
            ),
        ]);
        write_padded_v4_dense_shard(
            &dir.path().join("dense/exlr8-vocab.safetensors"),
            vocab_meta,
            &[
                ("embed_tokens", 160, 32, &embed),
                ("output_attn_res_proj", 1, 32, &res_proj),
            ],
            &[("norm.weight", "BF16", &[32], &norm_1d)],
        )?;
        let dense0_meta = BTreeMap::from([
            ("format".into(), FORMAT.into()),
            ("scheme".into(), SCHEME.into()),
            ("model".into(), MODEL.into()),
            ("contents".into(), "dense".into()),
            ("layer".into(), "0".into()),
            ("tensor_prefix".into(), TENSOR_PREFIX.into()),
        ]);
        write_padded_v4_dense_shard(
            &dir.path().join("dense/exlr8-dense-000.safetensors"),
            dense0_meta,
            &[
                ("self_attn.q_proj", 256, 32, &q_proj),
                ("self_attn.o_proj", 256, 64, &o_proj),
                ("self_attn.b_proj", 96, 32, &b_proj),
                ("self_attn.k_proj", 256, 64, &step_col),
                ("self_attn.v_proj", 96, 32, &step_sub),
                ("self_attn.g_proj", 96, 32, &step_upload_split),
                ("self_attn.f_b_proj", 96, 32, &host_split),
            ],
            &[],
        )?;

        let view = CheckpointView::select_with_manifest(dir.path(), CoreView::Original, Some("k1p5"))?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let checksum_index = checkpoint
            .dense_checksum_index()?
            .expect("native EXLR8 v4 checksum index");
        assert_eq!(checksum_index.len(), 9);

        let dev0 = crate::shared::memory::device::Device { library: &library, id: 0 };
        let dev1 = crate::shared::memory::device::Device { library: &library, id: 1 };
        let devices = [dev0, dev1];
        fn alloc<'a>(dev: crate::shared::memory::device::Device<'a>, bytes: usize) -> Result<Allocation<'a>> {
            Allocation::new(dev, bytes, crate::shared::memory::TEST)
        }

        let embed_name = "language_model.model.embed_tokens.weight";
        let res_name = "language_model.model.output_attn_res_proj.weight";
        let norm_name = "language_model.model.norm.weight";
        let q_name = "language_model.model.layers.0.self_attn.q_proj.weight";
        let o_name = "language_model.model.layers.0.self_attn.o_proj.weight";
        let b_name = "language_model.model.layers.0.self_attn.b_proj.weight";
        let step_col_name = "language_model.model.layers.0.self_attn.k_proj.weight";
        let step_sub_name = "language_model.model.layers.0.self_attn.v_proj.weight";
        let step_upload_name = "language_model.model.layers.0.self_attn.g_proj.weight";
        let host_split_name = "language_model.model.layers.0.self_attn.f_b_proj.weight";

        let build_records = |load: &crate::shared::experts::rtx::dense::DenseLoad<'_>| -> Result<Vec<Allocation<'_>>> {
            let mut owners = Vec::new();
            // Whole matrix with partial tail block.
            let r_embed = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, embed_name, None, None)?;
            let a_embed = alloc(dev0, r_embed.bytes())?;
            load.operand(crate::shared::experts::rtx::dense::Operand {
                device: 0,
                buffer: a_embed.buffer,
                lands: vec![(r_embed, 0)],
                bytes: a_embed.buffer.bytes,
            })?;
            owners.push(a_embed);
            // Explicitly recorded 1D non-matrix tensor inside dense/ shard.
            let r_norm = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, norm_name, None, None)?;
            let a_norm = alloc(dev0, r_norm.bytes())?;
            load.operand(crate::shared::experts::rtx::dense::Operand {
                device: 0,
                buffer: a_norm.buffer,
                lands: vec![(r_norm, 0)],
                bytes: a_norm.buffer.bytes,
            })?;
            owners.push(a_norm);
            // Step matrix (stays class-3 in RankLayout::new so DenseArena::copy_validation runs).
            let r_res = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, res_name, None, None)?;
            let a_res = alloc(dev0, r_res.bytes())?;
            load.step(
                crate::shared::experts::rtx::dense::Step {
                    device: 0,
                    rects: vec![r_res],
                    jobs: vec![
                        crate::shared::experts::rtx::dense::Job::Equal { at: 0, with: 0, bytes: a_res.buffer.bytes },
                        crate::shared::experts::rtx::dense::Job::Upload { at: 0, bytes: a_res.buffer.bytes, dst: a_res.buffer },
                    ],
                },
                std::ptr::null_mut(),
            )?;
            owners.push(a_res);
            // TP2 row-sharded q_proj.
            for (rank, dev) in devices.iter().enumerate() {
                let r_q = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, q_name, Some(rank * 128..(rank + 1) * 128), None)?;
                let a_q = alloc(*dev, r_q.bytes())?;
                load.operand(crate::shared::experts::rtx::dense::Operand {
                    device: dev.id,
                    buffer: a_q.buffer,
                    lands: vec![(r_q, 0)],
                    bytes: a_q.buffer.bytes,
                })?;
                owners.push(a_q);
            }
            // TP2 column-sharded o_proj.
            for (rank, dev) in devices.iter().enumerate() {
                let r_o = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, o_name, None, Some(rank * 64..(rank + 1) * 64))?;
                let a_o = alloc(*dev, r_o.bytes())?;
                load.operand(crate::shared::experts::rtx::dense::Operand {
                    device: dev.id,
                    buffer: a_o.buffer,
                    lands: vec![(r_o, 0)],
                    bytes: a_o.buffer.bytes,
                })?;
                owners.push(a_o);
            }
            // TP2 sub-block row-sharded b_proj (0..48 on rank 0, 48..96 on rank 1).
            for (rank, dev) in devices.iter().enumerate() {
                let r_b = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, b_name, Some(rank * 48..(rank + 1) * 48), None)?;
                let a_b = alloc(*dev, r_b.bytes())?;
                load.operand(crate::shared::experts::rtx::dense::Operand {
                    device: dev.id,
                    buffer: a_b.buffer,
                    lands: vec![(r_b, 0)],
                    bytes: a_b.buffer.bytes,
                })?;
                owners.push(a_b);
            }
            // TP2 partial-width transform Step (cols 0..64 on rank 0, 64..128 on rank 1).
            for (rank, dev) in devices.iter().enumerate() {
                let r_sc = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, step_col_name, None, Some(rank * 64..(rank + 1) * 64))?;
                let a_sc = alloc(*dev, r_sc.bytes())?;
                load.step(
                    crate::shared::experts::rtx::dense::Step {
                        device: dev.id,
                        rects: vec![r_sc],
                        jobs: vec![
                            crate::shared::experts::rtx::dense::Job::Equal { at: 0, with: 0, bytes: a_sc.buffer.bytes },
                            crate::shared::experts::rtx::dense::Job::Upload { at: 0, bytes: a_sc.buffer.bytes, dst: a_sc.buffer },
                        ],
                    },
                    std::ptr::null_mut(),
                )?;
                owners.push(a_sc);
            }
            // TP2 sub-block transform Step (rows 0..48 on rank 0, 48..96 on rank 1).
            for (rank, dev) in devices.iter().enumerate() {
                let r_ss = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, step_sub_name, Some(rank * 48..(rank + 1) * 48), None)?;
                let a_ss = alloc(*dev, r_ss.bytes())?;
                load.step(
                    crate::shared::experts::rtx::dense::Step {
                        device: dev.id,
                        rects: vec![r_ss],
                        jobs: vec![
                            crate::shared::experts::rtx::dense::Job::Equal { at: 0, with: 0, bytes: a_ss.buffer.bytes },
                            crate::shared::experts::rtx::dense::Job::Upload { at: 0, bytes: a_ss.buffer.bytes, dst: a_ss.buffer },
                        ],
                    },
                    std::ptr::null_mut(),
                )?;
                owners.push(a_ss);
            }
            // TP2 sub-block pure-Upload Step (promoted to device operand by RankLayout::new).
            for (rank, dev) in devices.iter().enumerate() {
                let r_su = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, step_upload_name, Some(rank * 48..(rank + 1) * 48), None)?;
                let a_su = alloc(*dev, r_su.bytes())?;
                load.step(
                    crate::shared::experts::rtx::dense::Step {
                        device: dev.id,
                        rects: vec![r_su],
                        jobs: vec![crate::shared::experts::rtx::dense::Job::Upload { at: 0, bytes: a_su.buffer.bytes, dst: a_su.buffer }],
                    },
                    std::ptr::null_mut(),
                )?;
                owners.push(a_su);
            }
            Ok(owners)
        };

        // Helper to replay a recorded push plan (including host operands) through
        // DenseArena + FakeRank + SplitPushCollector + verify_split_pushed_dense_blocks.
        let run_push = |reverse_slots: bool| -> Result<()> {
            let load = crate::shared::experts::rtx::dense::DenseLoad::push(&library).with_dense_checksums(&checkpoint)?;
            let _owners = build_records(&load)?;
            let mut records = load.sink.as_ref().unwrap().take_all();

            // Attach both a block-aligned host operand (embed_tokens) and TP2 split host operands (f_b_proj).
            let r_host_embed = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, embed_name, None, None)?;
            let mut h_embed = crate::shared::memory::HostAllocation::new(&library, r_host_embed.bytes(), crate::shared::memory::TEST)?;
            records.host_operands.push(crate::shared::experts::rtx::dense::HostOperand {
                device: 0,
                landing: crate::shared::memory::HostLanding::new(&mut h_embed),
                rect: r_host_embed,
            });
            let mut host_split_owners = Vec::new();
            for (rank, dev) in devices.iter().enumerate() {
                let r_hs = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, host_split_name, Some(rank * 48..(rank + 1) * 48), None)?;
                let mut h_alloc = crate::shared::memory::HostAllocation::new(&library, r_hs.bytes(), crate::shared::memory::TEST)?;
                records.host_operands.push(crate::shared::experts::rtx::dense::HostOperand {
                    device: dev.id,
                    landing: crate::shared::memory::HostLanding::new(&mut h_alloc),
                    rect: r_hs,
                });
                host_split_owners.push(h_alloc);
            }

            let split_collector = std::sync::Arc::new(crate::shared::experts::rtx::dense::SplitPushCollector::default());
            let mut operands = records.operands.clone();
            let mut steps = records.steps.clone();
            let mut hosts = records.host_operands.clone();
            for (rank, dev) in devices.iter().enumerate() {
                let (mine, rest): (Vec<_>, Vec<_>) = operands.into_iter().partition(|o| o.device == dev.id);
                operands = rest;
                let (my_steps, rest): (Vec<_>, Vec<_>) = steps.into_iter().partition(|s| s.device == dev.id);
                steps = rest;
                let (my_hosts, rest): (Vec<_>, Vec<_>) = hosts.into_iter().partition(|h| h.device == dev.id);
                hosts = rest;
                let layout = crate::shared::experts::rtx::dense::RankLayout::new(mine, my_steps, dev.id)?.with_hosts(my_hosts)?;
                let checked = layout.checked(dir.path(), 2, rank)?;
                let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(&checked, rank as u32)?;
                dev.run(|| -> Result<()> {
                    let ring = cuteafd_ffi::push_ring::RegisteredRing::new(
                        dev.library,
                        8,
                        cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES,
                        crate::shared::memory::TEST,
                    )?;
                    let mut fake = FakeRank::new(&checked, dir.path(), rank as u32, &ring)?;
                    if reverse_slots {
                        fake.slots.reverse();
                    }
                    let arena = crate::shared::experts::rtx::dense::DenseArena::new_with_checksums(
                        *dev,
                        layout,
                        expected,
                        Some(checksum_index.clone()),
                        Some(split_collector.clone()),
                        true,
                    )?;
                    let host_ready = crate::shared::memory::push_consumer::PushDestination::host_ready(&arena);
                    crate::shared::memory::push_consumer::consume(*dev, arena, ring, fake, 8)?;
                    for ready in host_ready {
                        ready.store(true, std::sync::atomic::Ordering::Release);
                    }
                    Ok(())
                })?;
            }
            crate::shared::experts::rtx::dense::verify_split_pushed_dense_blocks(
                &devices,
                &records,
                &checksum_index,
                Some(split_collector.as_ref()),
            )?;
            // Verify host-staged bytes landed intact alongside GPU operands.
            assert_eq!(h_embed.bytes(), embed.as_slice());
            assert_eq!(host_split_owners[0].bytes(), &host_split[..48 * 64]);
            assert_eq!(host_split_owners[1].bytes(), &host_split[48 * 64..]);
            Ok(())
        };

        // 1. Clean payloads pass on Mount, direct read_tensor, Push (in-order), and Push (reversed).
        {
            let load = crate::shared::experts::rtx::dense::DenseLoad::mount(&library).with_dense_checksums(&checkpoint)?;
            let owners = build_records(&load)?;
            let mut got_embed = vec![0u8; embed.len()];
            dev0.run(|| library.copy_d2h_quiescent(&mut got_embed, owners[0].buffer))?;
            assert_eq!(got_embed, embed);
            let mut got_b1 = vec![0u8; 48 * 64];
            dev1.run(|| library.copy_d2h_quiescent(&mut got_b1, owners[8].buffer))?;
            assert_eq!(got_b1, &b_proj[48 * 64..]);
        }
        assert_eq!(
            crate::shared::checkpoint_read::read_tensor(&checkpoint, embed_name)?.bytes,
            embed
        );
        run_push(false)?;
        run_push(true)?;

        // 2. Flip 1 byte in each matrix payload (leaving all headers & checksums intact)
        //    and assert EVERY production loader fails closed with `xxh64 mismatch`.
        let flip_byte_at = |path: &std::path::Path, file_offset: u64| -> Result<u8> {
            use std::io::{Read, Seek, SeekFrom, Write};
            let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
            file.seek(SeekFrom::Start(file_offset))?;
            let mut b = [0u8; 1];
            file.read_exact(&mut b)?;
            let orig = b[0];
            b[0] ^= 0x01;
            file.seek(SeekFrom::Start(file_offset))?;
            file.write_all(&b)?;
            Ok(orig)
        };
        let restore_byte_at = |path: &std::path::Path, file_offset: u64, orig: u8| -> Result<()> {
            use std::io::{Seek, SeekFrom, Write};
            let mut file = std::fs::OpenOptions::new().write(true).open(path)?;
            file.seek(SeekFrom::Start(file_offset))?;
            file.write_all(&[orig])?;
            Ok(())
        };

        let cases = [
            // Whole matrix tail block (block 1, row 135)
            (embed_name, 135 * 64 + 7, true),
            // Block-aligned transform Step matrix (row 0)
            (res_name, 11, true),
            // Row-sharded rank 1 block (row 200)
            (q_name, 200 * 64 + 5, true),
            // Column-sharded rank 1 column half (row 140, col byte 90 inside cols 64..128)
            (o_name, 140 * 128 + 90, true),
            // Sub-block row-sharded rank 1 slice (row 70 inside 48..96)
            (b_name, 70 * 64 + 13, true),
            // Partial-width transform Step rank 1 slice (row 140, col byte 90 inside cols 64..128)
            (step_col_name, 140 * 128 + 90, true),
            // Sub-block transform Step rank 1 slice (row 70 inside 48..96)
            (step_sub_name, 70 * 64 + 13, true),
            // Sub-block pure-Upload Step rank 1 slice (row 70 inside 48..96)
            (step_upload_name, 70 * 64 + 13, true),
            // Split host-staged operand rank 1 slice (row 70 inside 48..96; exercised via push + host mount)
            (host_split_name, 70 * 64 + 13, false),
        ];
        for (tensor_name, rel_offset, in_gpu_records) in cases {
            let cs = checkpoint.dense_block_checksums(tensor_name)?.unwrap();
            let shard_path = dir.path().join(&cs.shard);
            let abs_offset = cs.byte_offset + rel_offset as u64;
            let orig = flip_byte_at(&shard_path, abs_offset)?;

            if in_gpu_records {
                // Production Mount path must fail closed.
                let mount_res = (|| -> Result<()> {
                    let load = crate::shared::experts::rtx::dense::DenseLoad::mount(&library).with_dense_checksums(&checkpoint)?;
                    let _owners = build_records(&load)?;
                    Ok(())
                })();
                let mount_err = mount_res.unwrap_err();
                assert!(
                    format!("{mount_err:#}").contains("xxh64 mismatch"),
                    "mount {tensor_name}: {mount_err:#}"
                );
            }

            // Production Push path (both in-order and reversed slots) must fail closed.
            for reverse in [false, true] {
                let push_err = run_push(reverse).unwrap_err();
                assert!(
                    format!("{push_err:#}").contains("xxh64 mismatch"),
                    "push(reverse={reverse}) {tensor_name}: {push_err:#}"
                );
            }

            // Direct checkpoint_read::read_tensor must fail closed.
            let read_err = crate::shared::checkpoint_read::read_tensor(&checkpoint, tensor_name).unwrap_err();
            assert!(
                format!("{read_err:#}").contains("xxh64 mismatch"),
                "read_tensor {tensor_name}: {read_err:#}"
            );

            restore_byte_at(&shard_path, abs_offset, orig)?;
        }

        // 3. Dedicated host-staged dense BF16 operand tests (both block-aligned and split):
        //    proves host operands alone (without any GPU operand touching the same matrix) fail closed on 1-byte flip!
        {
            let run_host_only_push = |name: &str, split: bool| -> Result<()> {
                let mut records = crate::shared::experts::rtx::dense::Records::default();
                let mut host_owners = Vec::new();
                if split {
                    for (rank, dev) in devices.iter().enumerate() {
                        let r = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, name, Some(rank * 48..(rank + 1) * 48), None)?;
                        let mut h = crate::shared::memory::HostAllocation::new(&library, r.bytes(), crate::shared::memory::TEST)?;
                        records.host_operands.push(crate::shared::experts::rtx::dense::HostOperand {
                            device: dev.id,
                            landing: crate::shared::memory::HostLanding::new(&mut h),
                            rect: r,
                        });
                        host_owners.push(h);
                    }
                } else {
                    let r = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, name, None, None)?;
                    let mut h = crate::shared::memory::HostAllocation::new(&library, r.bytes(), crate::shared::memory::TEST)?;
                    records.host_operands.push(crate::shared::experts::rtx::dense::HostOperand {
                        device: 0,
                        landing: crate::shared::memory::HostLanding::new(&mut h),
                        rect: r,
                    });
                    host_owners.push(h);
                }
                let ranks = if split { 2 } else { 1 };
                let mut hosts = records.host_operands.clone();
                for (rank, dev) in devices[..ranks].iter().enumerate() {
                    let (my_hosts, rest): (Vec<_>, Vec<_>) = hosts.into_iter().partition(|h| h.device == dev.id);
                    hosts = rest;
                    let layout = crate::shared::experts::rtx::dense::RankLayout::new(Vec::new(), Vec::new(), dev.id)?.with_hosts(my_hosts)?;
                    let checked = layout.checked(dir.path(), ranks, rank)?;
                    let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(&checked, rank as u32)?;
                    dev.run(|| -> Result<()> {
                        let ring = cuteafd_ffi::push_ring::RegisteredRing::new(
                            dev.library,
                            8,
                            cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES,
                            crate::shared::memory::TEST,
                        )?;
                        let fake = FakeRank::new(&checked, dir.path(), rank as u32, &ring)?;
                        let arena = crate::shared::experts::rtx::dense::DenseArena::new_with_checksums(
                            *dev,
                            layout,
                            expected,
                            Some(checksum_index.clone()),
                            None,
                            split,
                        )?;
                        let host_ready = crate::shared::memory::push_consumer::PushDestination::host_ready(&arena);
                        crate::shared::memory::push_consumer::consume(*dev, arena, ring, fake, 8)?;
                        for ready in host_ready {
                            ready.store(true, std::sync::atomic::Ordering::Release);
                        }
                        Ok(())
                    })?;
                }
                if split {
                    crate::shared::experts::rtx::dense::verify_split_pushed_dense_blocks(&devices, &records, &checksum_index, None)?;
                }
                Ok(())
            };
            // Clean host-only push passes for both block-aligned and split host operands.
            run_host_only_push(embed_name, false)?;
            run_host_only_push(host_split_name, true)?;
            // 1-byte flip fails closed on single-rank block-aligned host operand (in DenseArena::done).
            let cs_embed = checkpoint.dense_block_checksums(embed_name)?.unwrap();
            let orig = flip_byte_at(&dir.path().join(&cs_embed.shard), cs_embed.byte_offset + 135 * 64 + 3)?;
            let err = run_host_only_push(embed_name, false).unwrap_err();
            assert!(format!("{err:#}").contains("xxh64 mismatch"), "host-only block-aligned: {err:#}");
            // Mounted host operand also fails closed with checksums.
            let r_host = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, embed_name, None, None)?;
            let mut h_mount = crate::shared::memory::HostAllocation::new(&library, r_host.bytes(), crate::shared::memory::TEST)?;
            let hop = crate::shared::experts::rtx::dense::HostOperand {
                device: 0,
                landing: crate::shared::memory::HostLanding::new(&mut h_mount),
                rect: r_host,
            };
            let mount_err = hop.mount_with_checksums(Some(&checksum_index)).unwrap_err();
            assert!(format!("{mount_err:#}").contains("xxh64 mismatch"), "host mount: {mount_err:#}");
            restore_byte_at(&dir.path().join(&cs_embed.shard), cs_embed.byte_offset + 135 * 64 + 3, orig)?;
            // 1-byte flip fails closed on split host operand (in verify_split_pushed_dense_blocks).
            let cs_hs = checkpoint.dense_block_checksums(host_split_name)?.unwrap();
            let orig = flip_byte_at(&dir.path().join(&cs_hs.shard), cs_hs.byte_offset + 70 * 64 + 3)?;
            let err = run_host_only_push(host_split_name, true).unwrap_err();
            assert!(format!("{err:#}").contains("xxh64 mismatch"), "host-only split: {err:#}");
            restore_byte_at(&dir.path().join(&cs_hs.shard), cs_hs.byte_offset + 70 * 64 + 3, orig)?;
        }

        // 4. Mount::operand verifies each block BEFORE copy_h2d: corrupt block 0 never enters GPU memory.
        {
            let cs_embed = checkpoint.dense_block_checksums(embed_name)?.unwrap();
            let r_embed = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, embed_name, None, None)?;
            let a_poison = alloc(dev0, r_embed.bytes())?;
            let poison = vec![0xa5u8; r_embed.bytes()];
            dev0.run(|| library.copy_h2d(a_poison.buffer, &poison))?;
            let orig = flip_byte_at(&dir.path().join(&cs_embed.shard), cs_embed.byte_offset + 19)?;
            let load = crate::shared::experts::rtx::dense::DenseLoad::mount(&library).with_dense_checksums(&checkpoint)?;
            let err = load
                .operand(crate::shared::experts::rtx::dense::Operand {
                    device: 0,
                    buffer: a_poison.buffer,
                    lands: vec![(r_embed, 0)],
                    bytes: a_poison.buffer.bytes,
                })
                .unwrap_err();
            assert!(format!("{err:#}").contains("xxh64 mismatch"), "{err:#}");
            let mut after = vec![0u8; poison.len()];
            dev0.run(|| library.copy_d2h_quiescent(&mut after, a_poison.buffer))?;
            assert_eq!(after, poison, "corrupt dense block must fail before any H2D copy");
            restore_byte_at(&dir.path().join(&cs_embed.shard), cs_embed.byte_offset + 19, orig)?;
        }

        // 5. Unrecognized offset inside a dense/ shard fails closed in BOTH Mount and Push.
        {
            let mut bad_rect = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, embed_name, None, None)?;
            bad_rect.base += 16; // unrecognized offset inside dense/exlr8-vocab.safetensors
            let a_bad = alloc(dev0, bad_rect.bytes())?;
            let bad_op = crate::shared::experts::rtx::dense::Operand {
                device: 0,
                buffer: a_bad.buffer,
                lands: vec![(bad_rect, 0)],
                bytes: a_bad.buffer.bytes,
            };
            let mount_err = crate::shared::experts::rtx::dense::DenseLoad::mount(&library)
                .with_dense_checksums(&checkpoint)?
                .operand(bad_op.clone())
                .unwrap_err();
            assert!(
                format!("{mount_err:#}").contains("unrecognized native EXLR8 v4 dense tensor location"),
                "mount unknown dense offset: {mount_err:#}"
            );
            let layout = crate::shared::experts::rtx::dense::RankLayout::new(vec![bad_op], Vec::new(), 0)?;
            let checked = layout.checked(dir.path(), 1, 0)?;
            let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(&checked, 0)?;
            let push_err = crate::shared::experts::rtx::dense::DenseArena::new_with_checksums(
                dev0,
                layout,
                expected,
                Some(checksum_index.clone()),
                None,
                false,
            )
            .err()
            .expect("push unknown dense offset must fail closed");
            assert!(
                format!("{push_err:#}").contains("unrecognized native EXLR8 v4 dense tensor location"),
                "push unknown dense offset: {push_err:#}"
            );
        }

        // 6. Incomplete split transform step (only rows 0..48 pushed, missing 48..96) fails closed.
        {
            let r_half = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, step_sub_name, Some(0..48), None)?;
            let a_half = alloc(dev0, r_half.bytes())?;
            let step_half = crate::shared::experts::rtx::dense::Step {
                device: 0,
                rects: vec![r_half],
                jobs: vec![
                    crate::shared::experts::rtx::dense::Job::Equal { at: 0, with: 0, bytes: a_half.buffer.bytes },
                    crate::shared::experts::rtx::dense::Job::Upload { at: 0, bytes: a_half.buffer.bytes, dst: a_half.buffer },
                ],
            };
            let records = crate::shared::experts::rtx::dense::Records {
                steps: vec![step_half.clone()],
                ..Default::default()
            };
            let collector = std::sync::Arc::new(crate::shared::experts::rtx::dense::SplitPushCollector::default());
            let layout = crate::shared::experts::rtx::dense::RankLayout::new(Vec::new(), vec![step_half], 0)?;
            let checked = layout.checked(dir.path(), 1, 0)?;
            let expected = crate::shared::memory::weight_arena::ExpectedCoverage::from_plan(&checked, 0)?;
            dev0.run(|| -> Result<()> {
                let ring = cuteafd_ffi::push_ring::RegisteredRing::new(
                    dev0.library,
                    8,
                    cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES,
                    crate::shared::memory::TEST,
                )?;
                let fake = FakeRank::new(&checked, dir.path(), 0, &ring)?;
                let arena = crate::shared::experts::rtx::dense::DenseArena::new_with_checksums(
                    dev0,
                    layout,
                    expected,
                    Some(checksum_index.clone()),
                    Some(collector.clone()),
                    true,
                )?;
                crate::shared::memory::push_consumer::consume(dev0, arena, ring, fake, 8)
            })?;
            let err = crate::shared::experts::rtx::dense::verify_split_pushed_dense_blocks(
                &[dev0],
                &records,
                &checksum_index,
                Some(collector.as_ref()),
            )
            .unwrap_err();
            assert!(format!("{err:#}").contains("incomplete"), "incomplete split step: {err:#}");
        }

        // Clean again after restoring all bytes.
        run_push(false)?;

        // Fail closed if a native EXLR8 v4 Kimi load forgets `.with_dense_checksums(&checkpoint)`.
        let cfg = cuteafd_loader::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader::families::kimi_k3::core::CoreInventory {
            shared_pmul_k2: true,
            ..Default::default()
        };
        let globals = crate::families::kimi_k3::weights::GlobalLayout::ranks_with_core(&cfg, &core, 2)?;
        let unchecked_load = crate::shared::experts::rtx::dense::DenseLoad::mount(&library);
        let unchecked_records = crate::families::kimi_k3::weights::records::KimiRecords::new(
            &checkpoint,
            &cfg,
            &core,
            &unchecked_load,
            vec![(0, std::ptr::null_mut()), (1, std::ptr::null_mut())],
        );
        let err = unchecked_records
            .global(dev0, &globals[0])
            .err()
            .expect("native v4 KimiRecords without dense checksums must fail closed");
        assert!(
            err.to_string().contains("dense block checksum verification"),
            "{err:#}"
        );

        // 7. HostLanding safety contracts:
        //    (a) Duplicate/shared HostLanding on the same rank is rejected by RankLayout::with_hosts.
        //    (b) Duplicate/shared HostLanding across ranks is rejected by verify_split_pushed_dense_blocks
        //        and plan_records_with_checksums.
        //    (c) Uncommitted (ready == false) HostLanding is rejected by verify_split_pushed_dense_blocks.
        {
            let r0 = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, host_split_name, Some(0..48), None)?;
            let r1 = crate::shared::experts::rtx::dense::Rect::tensor(&checkpoint, host_split_name, Some(48..96), None)?;
            let mut h_shared = crate::shared::memory::HostAllocation::new(&library, r0.bytes(), crate::shared::memory::TEST)?;
            let shared_landing = crate::shared::memory::HostLanding::new(&mut h_shared);
            let same_rank_err = crate::shared::experts::rtx::dense::RankLayout::new(Vec::new(), Vec::new(), 0)?
                .with_hosts(vec![
                    crate::shared::experts::rtx::dense::HostOperand { device: 0, landing: shared_landing.clone(), rect: r0.clone() },
                    crate::shared::experts::rtx::dense::HostOperand { device: 0, landing: shared_landing.clone(), rect: r1.clone() },
                ])
                .err()
                .expect("shared HostLanding on same rank must fail closed");
            assert!(
                same_rank_err.to_string().contains("shares or overlaps"),
                "{same_rank_err:#}"
            );

            let cross_rank_records = crate::shared::experts::rtx::dense::Records {
                host_operands: vec![
                    crate::shared::experts::rtx::dense::HostOperand { device: 0, landing: shared_landing.clone(), rect: r0.clone() },
                    crate::shared::experts::rtx::dense::HostOperand { device: 1, landing: shared_landing.clone(), rect: r1.clone() },
                ],
                ..Default::default()
            };
            let cross_rank_plan_err = crate::shared::experts::rtx::dense::plan_records_with_checksums(
                dir.path(),
                cross_rank_records.clone(),
                &devices,
                0,
                Some(checksum_index.clone()),
                None,
            )
            .err()
            .expect("shared HostLanding across ranks must fail closed in plan_records_with_checksums");
            assert!(
                cross_rank_plan_err.to_string().contains("shares or overlaps"),
                "{cross_rank_plan_err:#}"
            );
            let cross_rank_verify_err = crate::shared::experts::rtx::dense::verify_split_pushed_dense_blocks(
                &devices,
                &cross_rank_records,
                &checksum_index,
                None,
            )
            .err()
            .expect("shared HostLanding across ranks must fail closed in verify_split_pushed_dense_blocks");
            assert!(
                cross_rank_verify_err.to_string().contains("shares or overlaps"),
                "{cross_rank_verify_err:#}"
            );

            // Distinct landings that have not yet committed (`ready == false`) must fail closed.
            let mut h_unready = crate::shared::memory::HostAllocation::new(&library, r0.bytes(), crate::shared::memory::TEST)?;
            let unready_records = crate::shared::experts::rtx::dense::Records {
                host_operands: vec![crate::shared::experts::rtx::dense::HostOperand {
                    device: 0,
                    landing: crate::shared::memory::HostLanding::new(&mut h_unready),
                    rect: r0,
                }],
                ..Default::default()
            };
            let unready_err = crate::shared::experts::rtx::dense::verify_split_pushed_dense_blocks(
                &devices,
                &unready_records,
                &checksum_index,
                None,
            )
            .err()
            .expect("uncommitted HostLanding must fail closed");
            assert!(
                unready_err.to_string().contains("not ready"),
                "{unready_err:#}"
            );
        }
        Ok(())
    }
